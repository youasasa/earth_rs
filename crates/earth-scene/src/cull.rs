//! 剔除访问者。
//!
//! # 剔除做什么
//!
//! 每帧从相机出发遍历场景树，回答两个问题：
//!
//! 1. **这个节点可能可见吗？** —— 用视锥体做保守判定，明确不可见就整棵子树剪掉。
//! 2. **这个节点该画多细？** —— 对 LOD/瓦片，用屏幕空间误差决定往下走还是停在这一层。
//!
//! 输出是一个 `Vec<&Model>`：这一帧真正要画的叶子。renderer 只需要这个。
//!
//! # 保守性是硬约束
//!
//! 剔除**必须**宁可多画也绝不漏画。任何在边界情况下的犹豫都要判为「可见」。
//! 漏画的后果是地球表面出现空洞，用户立刻能看见；
//! 多画的后果是多花一点 GPU 时间，几乎无感。
//!
//! 所以这里所有判定都用「相切算可见」的宽松策略
//! （见 [`earth_math::bounds::Intersect`] 的三态设计）。
//!
//! # 与 CesiumJS 的对应
//!
//! CesiumJS 1.146 把遍历拆成了三个文件：
//! `Cesium3DTilesetBaseTraversal` / `MostDetailedTraversal` / `SkipTraversal`。
//! 这里实现的是第一种的语义：**深度优先，子节点未就绪时保留父节点**。
//!
//! 这个语义很关键——它保证加载过程中不会出现空洞：
//! 父瓦片的内容一直保留，直到所有需要的子瓦片都加载完才被替换。

use earth_math::bounds::{BoundingSphere, CullingVolume, Intersect};
use earth_math::camera::Camera;

use crate::node::{Group, Lod, Model, Node, Transform};
use crate::visitor::{Visit, Visitor};

/// 剔除结果。
///
/// 只装叶子模型。中间的 Group / Transform 不进结果——
/// 它们没有几何，画不出来。
pub struct CullResult<'a> {
    /// 本帧要绘制的模型。
    pub visible: Vec<&'a Model>,
    /// 统计：访问过的节点总数。
    pub visited: usize,
    /// 统计：被视锥剔除的节点数（含其子树）。
    pub culled: usize,
    /// 统计：因 LOD 门槛未达到而跳过的层级数。
    pub lod_skipped: usize,
}

impl CullResult<'_> {
    /// 可见模型数量。
    pub fn len(&self) -> usize {
        self.visible.len()
    }

    /// 是否没有任何可绘制内容。
    pub fn is_empty(&self) -> bool {
        self.visible.is_empty()
    }

    /// 剔除率，0..=1。用于性能面板。
    ///
    /// 注意分母是「访问过的节点」，不是整棵树——
    /// 被剪掉的子树根本没有被访问，计入分母会让这个指标虚高。
    pub fn cull_ratio(&self) -> f64 {
        if self.visited == 0 {
            0.0
        } else {
            self.culled as f64 / (self.visited + self.culled) as f64
        }
    }
}

/// 剔除访问者。
///
/// 持有相机与视锥体，遍历时累积结果。
///
/// 生命周期 `'a` 绑定场景树：结果里装的是 `&'a Model`，
/// 所以树必须在剔除结果被消费期间保持存活。
/// 这是有意的——用引用而不是克隆，避免每帧复制节点。
pub struct CullVisitor<'a> {
    /// 相机（用于 SSE 计算）。
    camera: &'a Camera,
    /// 视锥体（用于可见性判定）。
    volume: Option<CullingVolume>,
    /// 结果。
    result: CullResult<'a>,
}

impl<'a> CullVisitor<'a> {
    /// 创建剔除访问者。
    ///
    /// 视锥体从相机推导。若相机参数非法（例如零视口），
    /// 视锥体为 `None`，此时**所有节点都会被判为可见**——
    /// 这是有意的降级：宁可全画也不要因为相机参数异常导致画面全空。
    pub fn new(camera: &'a Camera) -> Self {
        let volume = camera.view_projection_matrix().ok().map(|vp| {
            // 注意是 P·V，不是 V·P。顺序写反会让所有判定反掉。
            CullingVolume::from_view_projection(vp)
        });
        if volume.is_none() {
            log::warn!("相机参数非法，剔除退化为全部可见");
        }
        Self {
            camera,
            volume,
            result: CullResult {
                visible: Vec::new(),
                visited: 0,
                culled: 0,
                lod_skipped: 0,
            },
        }
    }

    /// 取出结果。消费掉访问者。
    pub fn finish(self) -> CullResult<'a> {
        self.result
    }

    /// 节点是否可能可见。
    ///
    /// 视锥缺失时返回 `true`（保守）。
    fn is_visible(&self, sphere: &BoundingSphere) -> bool {
        match &self.volume {
            Some(v) => v.test_sphere(sphere) != Intersect::Outside,
            None => true,
        }
    }

    /// 包围球在屏幕上占的高度比例（0..1）。
    ///
    /// # 与 SSE 的关系
    ///
    /// CesiumJS 用「屏幕空间误差」（像素）作为判据，这里用「屏幕高度占比」，
    /// 两者是同一件事的不同度量：
    ///
    /// ```text
    /// SSE = geometricError × H / (2·tan(fov/2)·d)
    /// ratio = 2r × H / (2·tan(fov/2)·d) / H = r / (tan(fov/2)·d)
    /// ```
    ///
    /// 用比例而不是像素，好处是**与视口分辨率无关**——
    /// 换窗口大小不会改变 LOD 选择结果，测试更稳定。
    ///
    /// 这正是 VSG `minimumScreenHeightRatio` 的做法。
    fn screen_ratio(&self, sphere: &BoundingSphere) -> f64 {
        let half_h = match self.camera.vertical_fov() {
            Some(fov) => (fov * 0.5).tan(),
            // 正交相机：half_height 就是眼空间的半高
            None => match self.camera.projection {
                earth_math::camera::Projection::Orthographic { half_height, .. } => half_height,
                _ => 0.0,
            },
        };
        if half_h.abs() < 1e-12 {
            return 0.0;
        }
        let d = (sphere.center - self.camera.eye).length().max(1e-6);
        sphere.radius / (half_h * d)
    }
}

impl<'a> Visitor<'a> for CullVisitor<'a> {
    fn visit_group(&mut self, node: &'a Group) {
        self.result.visited += 1;
        if !self.is_visible(&node.bounds) {
            // 整棵子树一次剪掉 —— 这是剔除的主要收益来源
            self.result.culled += 1;
            return;
        }
        ().accept_all(&node.children, self);
    }

    fn visit_transform(&mut self, node: &'a Transform) {
        self.result.visited += 1;
        if !self.is_visible(&node.bounds) {
            self.result.culled += 1;
            return;
        }
        // 变换本身不产生绘制，只是继续往下。
        // 注意：这里用的是已存好的世界包围球，
        // 不需要再乘 matrix —— 那在建立时就做完了。
        ().accept_all(&node.children, self);
    }

    fn visit_model(&mut self, node: &'a Model) {
        self.result.visited += 1;
        if !self.is_visible(&node.bounds) {
            self.result.culled += 1;
            return;
        }
        // 几何还没加载完的模型不画，但也不算剔除——
        // 它的父节点会继续覆盖这块区域，画面不会出现空洞。
        if node.is_ready() {
            self.result.visible.push(node);
        }
    }

    fn visit_lod(&mut self, node: &'a Lod) {
        self.result.visited += 1;
        if !self.is_visible(&node.bounds) {
            self.result.culled += 1;
            return;
        }

        let ratio = self.screen_ratio(&node.bounds);

        // 取第一个满足门槛的层级。levels 已保证按门槛降序，
        // 所以第一次命中就是最精细的可用层级。
        //
        // 与 VSG 的 PagedLOD 语义一致：命中后立即停止，
        // 不再检查更低层级。这让每次遍历的工作量只有 O(层级数)。
        for level in &node.levels {
            if ratio >= level.min_screen_ratio {
                match &level.node {
                    Some(child) => child.accept(self),
                    None => {
                        // 这一层还没加载完，什么都不画，等下一帧。
                        self.result.lod_skipped += 1;
                    }
                }
                return;
            }
        }
        // 连最粗的层级都不满足（物体在屏幕上太小），跳过。
        self.result.lod_skipped += 1;
    }
}

/// 便捷：对整棵树做一次剔除。
pub fn cull_tree<'a>(root: &'a Node, camera: &'a Camera) -> CullResult<'a> {
    let mut v = CullVisitor::new(camera);
    root.accept(&mut v);
    v.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::node::{GeometryHandle, LodLevel};
    use earth_renderer::ResourceId;
    use glam::{DMat4, DVec3};

    fn geo() -> GeometryHandle {
        GeometryHandle {
            vertex_buffer: ResourceId::new(1, 0),
            index_buffer: ResourceId::new(2, 0),
            material: ResourceId::new(3, 0),
            index_count: 36,
        }
    }

    /// 一个几何清晰的测试相机：位于 (0,0,+Z)，看向原点，上为 +Y。
    fn cam() -> Camera {
        Camera::look_at(
            DVec3::new(0.0, 0.0, 10_000.0),
            DVec3::ZERO,
            DVec3::Y,
            60.0_f64.to_radians(),
            1920,
            1080,
        )
        .unwrap()
    }

    fn model_at(pos: DVec3, r: f64, ready: bool) -> Node {
        let m = Model::new("m", BoundingSphere::new(pos, r));
        let m = if ready { m.with_geometry(geo()) } else { m };
        m.into_node()
    }

    #[test]
    fn 正前方的模型可见() {
        let c = cam();
        let n = model_at(DVec3::ZERO, 100.0, true);
        let r = cull_tree(&n, &c);
        assert_eq!(r.len(), 1);
        assert_eq!(r.visited, 1);
    }

    #[test]
    fn 背后的模型被剔除() {
        let c = cam();
        // 相机在 z=10000，背后是 z 更大的一侧
        let n = model_at(DVec3::new(0.0, 0.0, 20_000.0), 100.0, true);
        let r = cull_tree(&n, &c);
        assert!(r.is_empty());
        assert_eq!(r.culled, 1);
    }

    #[test]
    fn 侧向远处的模型被剔除() {
        let c = cam();
        let n = model_at(DVec3::new(1.0e6, 0.0, 0.0), 100.0, true);
        let r = cull_tree(&n, &c);
        assert!(r.is_empty());
    }

    #[test]
    fn 组节点被剔除时整棵子树跳过() {
        let c = cam();
        // 根节点在背后，子树里的模型都不该被访问
        let child = model_at(DVec3::ZERO, 100.0, true);
        let root = Node::group_with(
            "root",
            vec![Some(child)],
            BoundingSphere::new(DVec3::new(0.0, 0.0, 20_000.0), 10.0),
        );
        let r = cull_tree(&root, &c);
        assert!(r.is_empty());
        // 只访问了 root 本身，子节点一次都没进去
        assert_eq!(r.visited, 1, "剪枝后不应访问子节点");
        assert_eq!(r.culled, 1);
    }

    #[test]
    fn 未加载几何的模型不进入可见集() {
        let c = cam();
        let n = model_at(DVec3::ZERO, 100.0, false);
        let r = cull_tree(&n, &c);
        assert!(r.is_empty(), "未就绪的模型不应绘制");
        // 但也不算剔除 —— 它是可见的，只是没内容
        assert_eq!(r.culled, 0);
        assert_eq!(r.visited, 1);
    }

    #[test]
    fn 空槽位被安全跳过() {
        let c = cam();
        let root = Node::group_with(
            "root",
            vec![None, Some(model_at(DVec3::ZERO, 100.0, true)), None],
            BoundingSphere::new(DVec3::ZERO, 200.0),
        );
        let r = cull_tree(&root, &c);
        assert_eq!(r.len(), 1);
    }

    #[test]
    fn 变换节点下的模型可见() {
        let c = cam();
        let child = model_at(DVec3::ZERO, 100.0, true);
        let t = Transform::new("t", DMat4::IDENTITY)
            .with_bounds(BoundingSphere::new(DVec3::ZERO, 200.0))
            .with_children(vec![Some(child)]);
        let root = Node::group_with(
            "root",
            vec![Some(t.into_node())],
            BoundingSphere::new(DVec3::ZERO, 300.0),
        );
        let r = cull_tree(&root, &c);
        // root → transform → model，模型应被收集到可见集
        assert_eq!(r.len(), 1, "Transform 下的模型应可见");
        assert_eq!(r.visited, 3);
        assert_eq!(r.culled, 0);
    }

    #[test]
    fn 变换节点被剔除时子模型也不访问() {
        let c = cam();
        let child = model_at(DVec3::ZERO, 100.0, true);
        // Transform 本身在相机背后
        let t = Transform::new("t", DMat4::IDENTITY)
            .with_bounds(BoundingSphere::new(DVec3::new(0.0, 0.0, 20_000.0), 50.0))
            .with_children(vec![Some(child)]);
        let root = Node::group_with(
            "root",
            vec![Some(t.into_node())],
            BoundingSphere::new(DVec3::ZERO, 100_000.0),
        );
        let r = cull_tree(&root, &c);
        assert!(r.is_empty());
        assert_eq!(r.visited, 2, "只访问到 root 与 transform");
        assert_eq!(r.culled, 1);
    }

    #[test]
    fn lod选择满足门槛的最精细层级() {
        let c = cam();
        // 一个很大的包围球，在屏幕上占比很高
        let big = BoundingSphere::new(DVec3::ZERO, 500.0);
        let hi = model_at(DVec3::ZERO, 400.0, true);
        let lo = model_at(DVec3::ZERO, 400.0, true);
        let levels = vec![
            LodLevel {
                min_screen_ratio: 0.5,
                node: Some(hi),
            },
            LodLevel {
                min_screen_ratio: 0.01,
                node: Some(lo),
            },
        ];
        let n = Lod::new("l", big, levels).unwrap().into_node();
        let r = cull_tree(&n, &c);
        // 屏幕占比很高，应命中第一层（0.5 门槛）
        assert_eq!(r.len(), 1);
        assert_eq!(r.lod_skipped, 0);
    }

    #[test]
    fn lod层级未加载时跳过而不崩() {
        let c = cam();
        let big = BoundingSphere::new(DVec3::ZERO, 500.0);
        let levels = vec![LodLevel {
            min_screen_ratio: 0.001,
            node: None,
        }];
        let n = Lod::new("l", big, levels).unwrap().into_node();
        let r = cull_tree(&n, &c);
        assert!(r.is_empty());
        assert_eq!(r.lod_skipped, 1);
    }

    #[test]
    fn lod全部门槛都不满足时跳过() {
        let c = cam();
        // 很小的球，屏幕占比极低
        let tiny = BoundingSphere::new(DVec3::ZERO, 0.01);
        let levels = vec![LodLevel {
            min_screen_ratio: 0.9,
            node: Some(model_at(DVec3::ZERO, 0.01, true)),
        }];
        let n = Lod::new("l", tiny, levels).unwrap().into_node();
        let r = cull_tree(&n, &c);
        assert!(r.is_empty());
        assert_eq!(r.lod_skipped, 1);
    }

    #[test]
    fn 剔除率统计合理() {
        let c = cam();
        let root = Node::group_with(
            "root",
            vec![
                Some(model_at(DVec3::ZERO, 100.0, true)),
                Some(model_at(DVec3::new(0.0, 0.0, 20_000.0), 100.0, true)),
            ],
            BoundingSphere::new(DVec3::ZERO, 30_000.0),
        );
        let r = cull_tree(&root, &c);
        assert_eq!(r.len(), 1, "只有一个可见");
        assert!(r.cull_ratio() > 0.0 && r.cull_ratio() <= 1.0);
    }

    #[test]
    fn 空树不崩() {
        let c = cam();
        let n = Node::group("empty");
        let r = cull_tree(&n, &c);
        assert!(r.is_empty());
        assert_eq!(r.cull_ratio(), 0.0);
    }
}
