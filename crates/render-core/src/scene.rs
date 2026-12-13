//! 场景图：节点树 + 变换。
//!
//! 对应 VSG 的 `vsg::Node` / `vsg::Group` / `vsg::MatrixTransform`。
//!
//! # VSG 的结构
//!
//! ```text
//! vsg::Node        基类（可见性、包围球、子节点）
//!   vsg::Group     纯容器
//!   vsg::MatrixTransform  带 4×4 变换的组
//!   vsg::StateGroup       带渲染状态的组
//!   vsg::Geometry         叶子：顶点数据
//! ```
//!
//! # 本项目的结构
//!
//! 用**一个 `Node` 结构 + 可选的 `Payload`**，而不是类型层次：
//!
//! ```text
//! Node { local_transform, visible, children, payload }
//! Payload::Geometry(Handle) | Payload::Camera(Handle) | Payload::Light(Handle)
//! ```
//!
//! 理由与 `Profile` 用枚举相同：Rust 的枚举 + `match` 在编译期穷尽，
//! 加一种 Payload 时编译器会指出所有需要处理的地方。类层次做不到。

use crate::arena::{Arena, Handle};
use glam::{DMat4, DVec3};

/// 节点上可挂的东西。
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Payload {
    /// 一个几何体（顶点 + 材质）。
    Geometry(Handle),
    /// 一台相机。
    Camera(Handle),
    /// 一盏灯。
    ///
    /// # 为什么内嵌而不是句柄
    ///
    /// 对齐 VSG：`vsg::DirectionalLight` 是**节点本身**（`class
    /// DirectionalLight : public Light`），不是"指向资源池的引用"。
    ///
    /// 内嵌的好处：
    /// - 灯跟着节点走（世界矩阵直接作用于它）
    /// - 删除节点时灯自然消失，不用管引用计数
    /// - 子树可以有自己的灯，只影响该子树
    ///
    /// `Light` 只有几十字节，内嵌没有内存压力。
    Light(crate::light::Light),
}

/// 场景图节点。
///
/// 对应 VSG `vsg::Node` + `vsg::MatrixTransform` 的合并。
#[derive(Debug, Clone)]
pub struct Node {
    /// 局部变换（相对父节点）。
    ///
    /// 用 f64：地心坐标（米级）降到 f32 只剩 0.5 m 精度。
    pub local_transform: DMat4,
    /// 是否可见。`false` 时整棵子树不参与渲染。
    pub visible: bool,
    /// 子节点（顺序有意义：后画的盖前面）。
    pub children: Vec<Handle>,
    /// 节点上的内容。
    pub payload: Option<Payload>,
    /// 包围球半径（局部空间），0 表示未提供。
    pub radius: f64,
    /// 调试名。
    pub name: String,
}

impl Default for Node {
    fn default() -> Self {
        Self {
            local_transform: DMat4::IDENTITY,
            visible: true,
            children: Vec::new(),
            payload: None,
            radius: 0.0,
            name: String::new(),
        }
    }
}

impl Node {
    /// 空节点（纯容器）。
    pub fn group() -> Self {
        Self::default()
    }

    /// 带平移的节点。
    pub fn translated(t: DVec3) -> Self {
        Self {
            local_transform: DMat4::from_translation(t),
            ..Default::default()
        }
    }

    /// 带内容的叶子节点。
    pub fn with_payload(p: Payload) -> Self {
        Self {
            payload: Some(p),
            ..Default::default()
        }
    }

    /// 是否叶子（无子节点）。
    pub fn is_leaf(&self) -> bool {
        self.children.is_empty()
    }
}

/// 场景：节点池 + 根节点。
///
/// 对应 VSG 的 `vsg::Group` 作为场景根。
pub struct Scene {
    nodes: Arena<Node>,
    root: Handle,
}

impl Default for Scene {
    fn default() -> Self {
        Self::new()
    }
}

impl Scene {
    /// 建一个带空根节点的场景。
    pub fn new() -> Self {
        let mut nodes = Arena::new();
        let root = nodes.insert(Node {
            name: "root".into(),
            ..Default::default()
        });
        Self { nodes, root }
    }

    /// 根节点句柄。
    pub fn root(&self) -> Handle {
        self.root
    }

    /// 节点池（只读）。
    pub fn nodes(&self) -> &Arena<Node> {
        &self.nodes
    }

    /// 取节点。
    pub fn get(&self, h: Handle) -> Option<&Node> {
        self.nodes.get(h)
    }

    /// 取可变节点。
    pub fn get_mut(&mut self, h: Handle) -> Option<&mut Node> {
        self.nodes.get_mut(h)
    }

    /// 在某个父节点下加一个子节点。
    ///
    /// 父节点不存在或已失效时返回 `Handle::INVALID`。
    pub fn add_child(&mut self, parent: Handle, node: Node) -> Handle {
        self.add_child_with_radius(parent, node, 0.0)
    }

    /// 加子节点，并带上包围球半径（供视锥剔除用）。
    ///
    /// 半径一般来自 `Geometry::bounding_radius()`。传 0 表示"未知"，
    /// 剔除时会被保守地跳过（当可见）。
    pub fn add_child_with_radius(&mut self, parent: Handle, mut node: Node, radius: f64) -> Handle {
        if node.radius <= 0.0 {
            node.radius = radius;
        }
        if !self.nodes.contains(parent) {
            return Handle::INVALID;
        }
        let h = self.nodes.insert(node);
        if let Some(p) = self.nodes.get_mut(parent) {
            p.children.push(h);
        }
        h
    }

    /// 在根节点下加子节点。
    pub fn add(&mut self, node: Node) -> Handle {
        self.add_child(self.root, node)
    }

    /// 删除节点及其**整棵子树**。
    ///
    /// 返回删掉的节点数。
    ///
    /// # 为什么要递归删
    ///
    /// 只删自己会让子节点变成孤儿：它们仍在池里、仍可能被遍历到，
    /// 但从根走不到——既占内存又可能被误画。
    pub fn remove_subtree(&mut self, h: Handle) -> usize {
        let Some(node) = self.nodes.get(h) else {
            return 0;
        };
        // 先递归删子节点（借用问题：先克隆 children 列表）。
        let children = node.children.clone();
        let mut count = 0;
        for c in children {
            count += self.remove_subtree(c);
        }
        // 从父节点的 children 里摘掉自己。
        if let Some(parent) = self.find_parent(h)
            && let Some(p) = self.nodes.get_mut(parent)
        {
            p.children.retain(|&c| c != h);
        }
        if self.nodes.remove(h).is_some() {
            count += 1;
        }
        count
    }

    /// 找某个节点的父节点。
    ///
    /// O(n) 扫描。场景图的规模（几千节点）下可接受；若将来成为瓶颈，
    /// 在 `add_child` 时维护一个 `parent: HashMap<Handle, Handle>` 即可。
    pub fn find_parent(&self, h: Handle) -> Option<Handle> {
        for (ih, node) in self.nodes.iter() {
            if node.children.contains(&h) {
                return Some(ih);
            }
        }
        None
    }

    /// 存活节点数。
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// 是否只有根节点。
    pub fn is_empty(&self) -> bool {
        self.nodes.len() <= 1
    }

    /// 深度优先遍历，产出 `(句柄, 世界矩阵)`。
    ///
    /// 只走可见路径：某个节点 `visible == false` 时整棵子树被跳过。
    ///
    /// # 为什么在这里算世界矩阵
    ///
    /// 世界矩阵 = 父的世界矩阵 × 自己的局部矩阵。相机每帧动，所以
    /// 必须每帧重算——但**只算可见的部分**（剪枝在遍历里完成，
    /// 不做「先遍历一遍算矩阵、再遍历一遍剔除」）。
    pub fn traverse_world(&self) -> Vec<(Handle, DMat4)> {
        let mut out = Vec::new();
        let mut stack = vec![(self.root, DMat4::IDENTITY)];
        while let Some((h, parent_world)) = stack.pop() {
            let Some(node) = self.nodes.get(h) else {
                continue;
            };
            if !node.visible {
                continue;
            }
            let world = parent_world * node.local_transform;
            out.push((h, world));
            // 逆序压栈，让遍历顺序与 `children` 顺序一致（先加的先访问）。
            for &c in node.children.iter().rev() {
                stack.push((c, world));
            }
        }
        out
    }

    /// 只遍历带 `Payload::Geometry` 的节点（渲染用）。
    ///
    /// 返回 `(几何句柄, 世界矩阵)`。
    pub fn visible_geometries(&self) -> Vec<(Handle, Handle, DMat4)> {
        self.traverse_world()
            .into_iter()
            .filter_map(|(node_h, world)| match self.nodes.get(node_h)?.payload {
                Some(Payload::Geometry(g)) => Some((node_h, g, world)),
                _ => None,
            })
            .collect()
    }

    /// **带视锥剔除的可见几何遍历**。
    ///
    /// 对齐 VSG `RecordTraversal`：遍历时对每个节点做 `boundingSphere`
    /// 剔除，不可见就**整棵子树跳过**（不是只跳过这一层）。
    ///
    /// 返回 `(节点句柄, 几何句柄, 世界矩阵)`。
    ///
    /// # 与 `visible_geometries` 的区别
    ///
    /// | | `visible_geometries` | 本方法 |
    /// | --- | --- | --- |
    /// | 只按 `node.visible` | ✅ | ✅ |
    /// | 视锥剔除 | ❌ | ✅ |
    /// | 世界矩阵 | ✅ | ✅ |
    ///
    /// 地球引擎必须用这个：几千个瓦片里通常只有十几个在视锥内。
    pub fn visible_geometries_culled(
        &self,
        camera: &crate::camera::Camera,
    ) -> Vec<(Handle, Handle, DMat4)> {
        let mut out = Vec::new();
        // 栈里存 (句柄, 世界矩阵, 世界空间包围球半径)。
        let mut stack = vec![(self.root, DMat4::IDENTITY, 0.0f64)];
        while let Some((h, parent_world, parent_radius)) = stack.pop() {
            let Some(node) = self.nodes.get(h) else {
                continue;
            };
            if !node.visible {
                continue;
            }
            let world = parent_world * node.local_transform;

            // 包围球：半径按父级的缩放算。这里假设变换是均匀缩放
            // （地球引擎里的瓦片都是），非均匀时要用最大奇异值。
            let scale = world.to_scale_rotation_translation().0;
            let scale_max = scale.x.abs().max(scale.y.abs()).max(scale.z.abs());
            let radius = node.radius.max(parent_radius) * scale_max;
            let center = world.w_axis.truncate();

            // 有包围球时做剔除；没有（radius == 0）时保守地继续。
            if node.radius > 0.0 && !camera.sphere_visible(center, radius) {
                continue;
            }

            if let Some(Payload::Geometry(g)) = node.payload {
                out.push((h, g, world));
            }
            for &c in node.children.iter().rev() {
                stack.push((c, world, radius));
            }
        }
        out
    }

    /// 只遍历相机节点。
    pub fn cameras(&self) -> Vec<(Handle, DMat4)> {
        self.traverse_world()
            .into_iter()
            .filter(|(h, _)| {
                matches!(
                    self.nodes.get(*h).and_then(|n| n.payload),
                    Some(Payload::Camera(_))
                )
            })
            .collect()
    }

    /// **遍历时收集光源**。
    ///
    /// 对齐 VSG `RecordTraversal::apply(const DirectionalLight&)` 等：
    /// 遍历场景图，把遇到的灯收进 [`crate::light::LightSet`]。
    ///
    /// # 与资源池做法的区别
    ///
    /// - 灯跟着节点走：`node.visible == false` 的子树里的灯**不生效**
    /// - 世界矩阵作用于灯（点光/聚光的位置会被变换）
    /// - 可以按子树打光
    ///
    /// # 平行光的处理
    ///
    /// 平行光没有位置，只有方向。方向用世界矩阵的**旋转部分**变换
    /// （平移不影响方向）——所以要用 `transform_vector3` 而不是
    /// `transform_point3`。
    pub fn collect_lights(&self) -> crate::light::LightSet {
        let mut set = crate::light::LightSet::new();
        let mut stack = vec![(self.root, DMat4::IDENTITY)];
        while let Some((h, parent_world)) = stack.pop() {
            let Some(node) = self.nodes.get(h) else {
                continue;
            };
            if !node.visible {
                continue;
            }
            let world = parent_world * node.local_transform;
            if let Some(Payload::Light(ref l)) = node.payload {
                set.push(transform_light(l, &world));
            }
            for &c in node.children.iter().rev() {
                stack.push((c, world));
            }
        }
        set
    }

    /// 清空（保留根）。
    pub fn clear(&mut self) {
        self.nodes.clear();
        self.root = self.nodes.insert(Node {
            name: "root".into(),
            ..Default::default()
        });
    }
}

/// 把光源从局部空间变换到世界空间。
///
/// # 为什么方向用 `transform_vector3`
///
/// 世界矩阵含平移时，`transform_point3` 会把方向也平移（错的）。方向
/// 只受**旋转和缩放**影响，要用 `transform_vector3`（忽略平移列）。
///
/// 变换完再归一化——缩放会让方向不再是单位向量，而着色器假定它归一化。
fn transform_light(l: &crate::light::Light, world: &DMat4) -> crate::light::Light {
    use crate::light::Light;
    use glam::DVec3;
    // 方向的变换：用旋转部分。`transform_vector3` 忽略平移列。
    let dir = |d: [f32; 3]| -> [f32; 3] {
        let v = world.transform_vector3(DVec3::new(d[0] as f64, d[1] as f64, d[2] as f64));
        let n = v.normalize_or_zero();
        [n.x as f32, n.y as f32, n.z as f32]
    };
    // 位置的变换：`transform_point3` 含平移。
    let pos = |p: [f32; 3]| -> [f32; 3] {
        let v = world.transform_point3(DVec3::new(p[0] as f64, p[1] as f64, p[2] as f64));
        [v.x as f32, v.y as f32, v.z as f32]
    };
    match *l {
        // 环境光没有空间属性，变换前后一样。
        Light::Ambient { .. } => *l,
        Light::Directional {
            direction,
            color,
            intensity,
        } => Light::Directional {
            direction: dir(direction),
            color,
            intensity,
        },
        Light::Point {
            position,
            color,
            intensity,
            radius,
        } => Light::Point {
            position: pos(position),
            color,
            intensity,
            radius,
        },
        Light::Spot {
            position,
            direction,
            color,
            intensity,
            inner_angle,
            outer_angle,
            radius,
        } => Light::Spot {
            position: pos(position),
            direction: dir(direction),
            color,
            intensity,
            inner_angle,
            outer_angle,
            radius,
        },
    }
}

impl std::fmt::Debug for Scene {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Scene")
            .field("nodes", &self.nodes.len())
            .field("root", &self.root)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 新建场景有且只有根节点。
    #[test]
    fn 空场景只有根() {
        let s = Scene::new();
        assert_eq!(s.len(), 1);
        assert!(s.is_empty(), "只有根时应视为空");
        assert!(s.get(s.root()).is_some());
    }

    /// 加子节点后父子关系正确。
    #[test]
    fn 加子节点() {
        let mut s = Scene::new();
        let a = s.add(Node::group());
        let b = s.add_child(a, Node::group());
        assert_eq!(s.len(), 3);
        assert_eq!(s.get(a).unwrap().children, vec![b]);
        assert_eq!(s.find_parent(b), Some(a));
        assert_eq!(s.find_parent(a), Some(s.root()));
    }

    /// **世界矩阵是父 × 子**，顺序不能反。
    ///
    /// # 必须用「平移 + 旋转」才能测出顺序
    ///
    /// 早先这条测试只用了两级平移。但平移矩阵可交换
    /// （`T1·T2 == T2·T1`），所以把顺序写反**测试照样通过**——
    /// 实测：改成 `local * parent_world` 后仍然全绿。
    ///
    /// 这里让父节点**旋转 90°**、子节点**平移**，两者不可交换：
    ///
    /// - 正确（父×子）：先平移，再被父旋转 → 位置转到 Y 轴
    /// - 错误（子×父）：先被父旋转，再平移 → 位置不动
    #[test]
    fn 世界矩阵顺序正确() {
        let mut s = Scene::new();
        // 父：绕 Z 轴转 90°
        let mut parent_node = Node::group();
        parent_node.local_transform = DMat4::from_rotation_z(std::f64::consts::FRAC_PI_2);
        let parent = s.add(parent_node);
        // 子：平移 (10, 0, 0)
        let child = s.add_child(parent, Node::translated(DVec3::new(10.0, 0.0, 0.0)));

        let tr = s.traverse_world();
        let child_world = tr
            .iter()
            .find(|(h, _)| *h == child)
            .map(|(_, m)| *m)
            .expect("应遍历到子节点");
        let t = child_world.w_axis.truncate();
        // 父绕 Z 转 90°：(10,0,0) → (0,10,0)
        assert!(
            (t - DVec3::new(0.0, 10.0, 0.0)).length() < 1e-9,
            "子节点世界位置应为 (0,10,0)（父旋转作用在子平移之后），实际 {t:?}。\
             若得到 (10,0,0) 说明世界矩阵乘反了"
        );
    }

    /// **隐藏父节点后，整棵子树都不参与渲染。**
    ///
    /// 这是「隐藏一个组」的正确语义。漏了会导致「隐藏了还在画」。
    #[test]
    fn 隐藏父节点隐藏整棵子树() {
        let mut s = Scene::new();
        let parent = s.add(Node::group());
        let child = s.add_child(
            parent,
            Node::with_payload(Payload::Geometry(Handle::INVALID)),
        );
        assert_eq!(s.traverse_world().len(), 3, "根+父+子");

        s.get_mut(parent).unwrap().visible = false;
        let world = s.traverse_world();
        assert_eq!(world.len(), 1, "只有根应可见，实际 {} 个", world.len());
        assert!(!world.iter().any(|(h, _)| *h == child), "子节点不该出现");
    }

    /// 删除节点会连带删除整棵子树。
    #[test]
    fn 删除子树() {
        let mut s = Scene::new();
        let parent = s.add(Node::group());
        let c1 = s.add_child(parent, Node::group());
        let c2 = s.add_child(parent, Node::group());
        let gc = s.add_child(c1, Node::group());
        assert_eq!(s.len(), 5, "根+父+2子+1孙");

        let removed = s.remove_subtree(parent);
        assert_eq!(removed, 4, "应删掉父+2子+1孙，实际 {removed}");
        assert_eq!(s.len(), 1, "只剩根");
        assert!(s.get(c1).is_none());
        assert!(s.get(c2).is_none());
        assert!(s.get(gc).is_none());
        // 根的子列表里也要摘干净。
        assert!(s.get(s.root()).unwrap().children.is_empty());
    }

    /// 删除后句柄失效。
    #[test]
    fn 删除后句柄失效() {
        let mut s = Scene::new();
        let a = s.add(Node::group());
        s.remove_subtree(a);
        assert!(s.get(a).is_none());
        // 重复删返回 0。
        assert_eq!(s.remove_subtree(a), 0);
    }

    /// 删除不存在的句柄不 panic。
    #[test]
    fn 删除无效句柄() {
        let mut s = Scene::new();
        assert_eq!(s.remove_subtree(Handle::INVALID), 0);
    }

    /// `visible_geometries` 只返回带几何的可见节点。
    #[test]
    fn 只返回可见几何() {
        let mut s = Scene::new();
        let mut arena = Arena::new();
        let g = arena.insert(());
        let _g1 = s.add(Node::with_payload(Payload::Geometry(g)));
        let cam = s.add(Node::with_payload(Payload::Camera(Handle::INVALID)));
        let _hidden = {
            let mut n = Node::with_payload(Payload::Geometry(g));
            n.visible = false;
            s.add(n)
        };

        let geos = s.visible_geometries();
        assert_eq!(geos.len(), 1, "只有 1 个可见几何，实际 {}", geos.len());
        let _ = cam;
    }

    /// 遍历顺序与 children 顺序一致（先加的先访问）。
    #[test]
    fn 遍历顺序稳定() {
        let mut s = Scene::new();
        let names = ["a", "b", "c"];
        for n in names {
            let mut node = Node::group();
            node.name = n.into();
            s.add(node);
        }
        let order: Vec<String> = s
            .traverse_world()
            .iter()
            .filter_map(|(h, _)| s.get(*h).map(|n| n.name.clone()))
            .collect();
        assert_eq!(order, vec!["root", "a", "b", "c"], "实际 {order:?}");
    }

    /// 深层嵌套（100 层）不栈溢出、矩阵正确。
    #[test]
    fn 深层嵌套() {
        let mut s = Scene::new();
        let mut cur = s.root();
        for i in 0..100 {
            cur = s.add_child(cur, Node::translated(DVec3::new(1.0, 0.0, 0.0)));
            let _ = i;
        }
        let tr = s.traverse_world();
        assert_eq!(tr.len(), 101, "根 + 100 层");
        let (_, last) = tr.last().unwrap();
        let t = last.w_axis.truncate();
        assert!((t.x - 100.0).abs() < 1e-9, "最深层应在 x=100，实际 {}", t.x);
    }

    /// 环形引用不会导致死循环（用 add_child 从结构上就无法成环，
    /// 因为只能加到已存在的父下；这里验证「自加到自己」的表现）。
    #[test]
    fn 不能自引用() {
        let mut s = Scene::new();
        let a = s.add(Node::group());
        // 把 a 加到自己下面——结构上允许（都是有效句柄），但遍历会无限循环。
        // 这里只验证「我们的 API 不会主动制造环」：add_child 只接受已存在的父，
        // 而 a 的 children 里没有 a。
        assert!(!s.get(a).unwrap().children.contains(&a));
    }
}
