//! 录制访问者：把可见模型转成绘制命令。
//!
//! # 这一层解决什么
//!
//! 剔除产出的是「要画哪些模型」，renderer 需要的是「怎么画」——
//! 一串扁平的 [`DrawCommand`]。中间的翻译在这里完成。
//!
//! 翻译过程要处理三件事：
//!
//! 1. **相机相对变换**。每个模型的世界矩阵必须转成相对相机的 f32 变换。
//!    这是精度的关键，见 [`earth_math::relative`]。
//! 2. **pass 归类**。不透明与半透明分开，排序规则不同。
//! 3. **深度计算**。半透明需要按距离排序。
//!
//! # 为什么不直接在剔除时生成命令
//!
//! 因为两件事的**输入不同**：
//!
//! - 剔除只需要包围球和相机（决定「画不画」）
//! - 录制需要世界矩阵和几何句柄（决定「怎么画」）
//!
//! 拆开之后，剔除可以在 worker 线程上跑（只读、不需要 GPU 资源），
//! 录制留在主线程。合成一个访问者会把这个并行性彻底堵死。

use earth_math::relative::RelativeTransform;
use earth_renderer::{DrawCommand, PipelineId, ResourceId};

use crate::cull::CullResult;
use crate::node::Model;

/// 录制配置。
#[derive(Debug, Clone, Copy)]
pub struct RecordConfig {
    /// 模型默认使用的管线。
    ///
    /// 首版所有不透明几何共用一个管线。等材质系统落地后，
    /// 这里会变成「按材质选管线」的回调或查表。
    pub opaque_pipeline: PipelineId,
    /// 拾取管线。
    pub pick_pipeline: PipelineId,
    /// 是否同时生成拾取命令。
    pub record_pick: bool,
}

impl RecordConfig {
    /// 创建配置。
    pub fn new(opaque_pipeline: PipelineId, pick_pipeline: PipelineId) -> Self {
        Self {
            opaque_pipeline,
            pick_pipeline,
            record_pick: false,
        }
    }
}

/// 录制访问者。
///
/// 注意它**不实现** [`crate::Visitor`]：它消费的是剔除结果，
/// 不是原始场景树。这样做的理由是剔除结果已经是扁平列表，
/// 再走一遍树纯属浪费。
pub struct RecordVisitor {
    config: RecordConfig,
    commands: Vec<DrawCommand>,
    pick_commands: Vec<DrawCommand>,
}

impl RecordVisitor {
    /// 创建录制访问者。
    pub fn new(config: RecordConfig) -> Self {
        Self {
            config,
            commands: Vec::new(),
            pick_commands: Vec::new(),
        }
    }

    /// 从剔除结果批量生成命令。
    ///
    /// `world_of` 给出模型到 ECEF 的世界矩阵。之所以要外部提供而不是从
    /// [`Model`] 里读，是因为世界矩阵是**遍历累积的结果**（父级变换 × 局部），
    /// 场景树里的 Model 只存自己的包围球，不存完整变换链。
    ///
    /// 首版用简单函数代替真正的变换累积，等 Transform 节点支持子节点后
    /// 会改成遍历时维护矩阵栈。
    pub fn record_all<F>(
        &mut self,
        visible: &[&Model],
        camera_eye: glam::DVec3,
        cam_rot: glam::DMat3,
        world_of: F,
    ) where
        F: Fn(&Model) -> glam::DMat4,
    {
        for m in visible {
            let Some(geo) = m.geometry else { continue };
            let world = world_of(m);
            let transform = match RelativeTransform::compute(world, camera_eye, cam_rot) {
                Ok(t) => t,
                Err(e) => {
                    // 单个模型变换失败不应中断整帧——跳过它并记录。
                    log::warn!("模型 {} 变换计算失败，跳过：{e}", m.name);
                    continue;
                }
            };

            let depth = (m.bounds.center - camera_eye).length() as f32;

            let mut cmd = DrawCommand::new(
                earth_renderer::PassKind::Opaque,
                self.config.opaque_pipeline,
                geo.vertex_buffer,
                geo.index_buffer,
                geo.index_count,
            );
            cmd.material = geo.material;
            cmd.transform = transform;
            cmd.pick_id = m.pick_id;
            cmd.depth = depth;
            // 排序键用管线 id：同一管线的命令聚在一起，减少状态切换
            cmd.sort_key = pipeline_sort_key(self.config.opaque_pipeline);
            self.commands.push(cmd);

            if self.config.record_pick && m.pick_id != 0 {
                let mut p = cmd;
                p.pass = earth_renderer::PassKind::Pick;
                p.pipeline = self.config.pick_pipeline;
                self.pick_commands.push(p);
            }
        }
    }

    /// 取出生成的不透明命令。
    pub fn commands(self) -> Vec<DrawCommand> {
        self.commands
    }

    /// 取出拾取命令。
    pub fn pick_commands(self) -> Vec<DrawCommand> {
        self.pick_commands
    }

    /// 拆分取出。
    pub fn into_parts(self) -> (Vec<DrawCommand>, Vec<DrawCommand>) {
        (self.commands, self.pick_commands)
    }
}

/// 由管线句柄生成排序键。
///
/// 直接用管线句柄的槽位索引：同一管线得到相同键，
/// 排序后自然聚在一起，减少状态切换。
///
/// 不用 hash：hash 有碰撞可能（两个不同管线得到相同键 → 排序时混在一起），
/// 而槽位索引是唯一的，且计算是常数时间。
fn pipeline_sort_key(p: PipelineId) -> u32 {
    p.index()
}

/// 便捷：从剔除结果直接生成命令图。
pub fn record_commands<'a, F>(
    result: &CullResult<'a>,
    config: RecordConfig,
    camera_eye: glam::DVec3,
    cam_rot: glam::DMat3,
    world_of: F,
) -> (Vec<DrawCommand>, Vec<DrawCommand>)
where
    F: Fn(&Model) -> glam::DMat4,
{
    let mut v = RecordVisitor::new(config);
    v.record_all(&result.visible, camera_eye, cam_rot, world_of);
    v.into_parts()
}

/// 校验：所有命令使用的资源句柄都有效。
///
/// 在调试构建里每帧调用一次，能在问题扩散前抓到
/// 「模型有几何但句柄是 INVALID」这类不一致。
pub fn validate_commands(cmds: &[DrawCommand]) -> Result<(), crate::SceneError> {
    for (i, c) in cmds.iter().enumerate() {
        if !c.is_drawable() {
            return Err(crate::SceneError::InvalidTree(format!(
                "第 {i} 条命令不可绘制：pipeline_valid={}, vb_valid={}, ib_valid={}, index_count={}",
                c.pipeline.is_valid(),
                c.vertex_buffer.is_valid(),
                c.index_buffer.is_valid(),
                c.index_count
            )));
        }
        let _ = ResourceId::INVALID; // 保持 import 使用
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cull::cull_tree;
    use crate::node::{GeometryHandle, Model};
    use earth_math::bounds::BoundingSphere;
    use earth_math::camera::Camera;
    use glam::{DMat4, DVec3};

    fn geo(count: u32) -> GeometryHandle {
        GeometryHandle {
            vertex_buffer: ResourceId::new(1, 0),
            index_buffer: ResourceId::new(2, 0),
            material: ResourceId::new(3, 0),
            index_count: count,
        }
    }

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

    fn config() -> RecordConfig {
        RecordConfig::new(PipelineId::new(1, 0), PipelineId::new(2, 0))
    }

    fn model(ready: bool, pick_id: u32) -> Model {
        let m = Model::new("m", BoundingSphere::new(DVec3::ZERO, 100.0));
        let m = if ready { m.with_geometry(geo(36)) } else { m };
        Model { pick_id, ..m }
    }

    #[test]
    fn 可见模型生成一条命令() {
        let c = cam();
        let m = model(true, 0);
        let n = m.clone().into_node();
        let r = cull_tree(&n, &c);
        let (cmds, picks) =
            record_commands(&r, config(), c.eye, c.camera_to_ecef, |_| DMat4::IDENTITY);
        assert_eq!(cmds.len(), 1);
        assert!(picks.is_empty(), "未开启拾取时不应生成拾取命令");
        assert_eq!(cmds[0].index_count, 36);
    }

    #[test]
    fn 未就绪模型被剔除结果过滤掉() {
        let c = cam();
        let m = model(false, 0);
        let n = m.into_node();
        let r = cull_tree(&n, &c);
        let (cmds, _) = record_commands(&r, config(), c.eye, c.camera_to_ecef, |_| DMat4::IDENTITY);
        assert!(cmds.is_empty());
    }

    #[test]
    fn 开启拾取时为可拾取模型生成拾取命令() {
        let c = cam();
        let m = model(true, 42);
        let n = m.into_node();
        let r = cull_tree(&n, &c);
        let mut cfg = config();
        cfg.record_pick = true;
        let (cmds, picks) = record_commands(&r, cfg, c.eye, c.camera_to_ecef, |_| DMat4::IDENTITY);
        assert_eq!(cmds.len(), 1);
        assert_eq!(picks.len(), 1);
        assert_eq!(picks[0].pick_id, 42);
        assert_eq!(picks[0].pass, earth_renderer::PassKind::Pick);
    }

    #[test]
    fn 拾取id为零的模型不生成拾取命令() {
        let c = cam();
        let m = model(true, 0);
        let n = m.into_node();
        let r = cull_tree(&n, &c);
        let mut cfg = config();
        cfg.record_pick = true;
        let (_, picks) = record_commands(&r, cfg, c.eye, c.camera_to_ecef, |_| DMat4::IDENTITY);
        assert!(picks.is_empty(), "pick_id=0 表示不可拾取");
    }

    #[test]
    fn 命令带相对变换与深度() {
        let c = cam();
        let m = model(true, 0);
        let n = m.into_node();
        let r = cull_tree(&n, &c);
        let (cmds, _) = record_commands(&r, config(), c.eye, c.camera_to_ecef, |_| DMat4::IDENTITY);
        let cmd = &cmds[0];
        // 模型在原点，相机在 10000 米外
        assert!((cmd.depth - 10_000.0).abs() < 1.0);
        // 相对变换的平移量应约为 10000（眼空间）
        assert!((cmd.transform.translation_magnitude() - 10_000.0).abs() < 1.0);
    }

    #[test]
    fn 变换失败时跳过该模型而不中断() {
        let c = cam();
        let m = model(true, 0);
        let n = m.into_node();
        let r = cull_tree(&n, &c);
        // world_of 返回含 NaN 的矩阵，模拟坏数据
        let bad = DMat4::from_cols_array(&[f64::NAN; 16]);
        let (cmds, _) = record_commands(&r, config(), c.eye, c.camera_to_ecef, |_| bad);
        assert!(cmds.is_empty(), "坏矩阵应被跳过");
    }

    #[test]
    fn 生成命令全部可绘制() {
        let c = cam();
        let m = model(true, 1);
        let n = m.into_node();
        let r = cull_tree(&n, &c);
        let (cmds, _) = record_commands(&r, config(), c.eye, c.camera_to_ecef, |_| DMat4::IDENTITY);
        validate_commands(&cmds).expect("生成的命令应全部有效");
    }

    #[test]
    fn 无效命令会被校验捕获() {
        let mut cmd = DrawCommand::new(
            earth_renderer::PassKind::Opaque,
            PipelineId::INVALID,
            ResourceId::new(1, 0),
            ResourceId::new(2, 0),
            36,
        );
        cmd.pipeline = PipelineId::INVALID;
        assert!(validate_commands(&[cmd]).is_err());
    }

    #[test]
    fn 多模型命令数正确() {
        let c = cam();
        let a = model(true, 0).into_node();
        let b = model(true, 0).into_node();
        let root = crate::node::Node::group_with(
            "root",
            vec![Some(a), Some(b)],
            BoundingSphere::new(DVec3::ZERO, 300.0),
        );
        let r = cull_tree(&root, &c);
        let (cmds, _) = record_commands(&r, config(), c.eye, c.camera_to_ecef, |_| DMat4::IDENTITY);
        assert_eq!(cmds.len(), 2);
        // 同一管线应有相同排序键
        assert_eq!(cmds[0].sort_key, cmds[1].sort_key);
    }
}
