//! 绘制命令与命令图。
//!
//! # 这是 scene 与 renderer 之间唯一的契约
//!
//! [`DrawCommand`] 只含**怎么画**的信息：哪个缓冲、哪个管线、多少个索引。
//! 它不知道这个缓冲来自 GLB 还是程序化生成的球面网格，
//! 也不知道包围球在哪个椭球坐标系里。
//!
//! 这样做的直接收益：新增一种内容格式时，renderer 一行都不用改。
//!
//! # 为什么不用 trait object 而是数据
//!
//! 让 scene 直接实现 `impl Draw for X` 看起来更灵活，但有两个实际代价：
//!
//! 1. **无法排序**。渲染需要按管线分组以减少状态切换，
//!    trait object 拿不到可比较的 key。
//! 2. **无法并行录制**。数据可以 `Send` 到多个录制线程，
//!    trait object 带生命周期后很难做到。
//!
//! 所以命令是纯数据（`Copy`），排序和分发都在 renderer 内部完成。

use earth_math::relative::RelativeTransform;

/// 渲染 pass 的类型。
///
/// 顺序即执行顺序：不透明 → 半透明 → 拾取。
/// 拾取放在最后是因为它需要独立的目标缓冲，且只在不透明几何上进行。
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PassKind {
    /// 不透明几何，写入深度，从近到远绘制。
    Opaque,
    /// 半透明几何，写入深度但不写颜色冲突，从远到近绘制。
    Translucent,
    /// 拾取 pass，把物体 ID 写入 `R32Uint` 目标。
    Pick,
}

impl PassKind {
    /// 可读名称。
    pub fn label(self) -> &'static str {
        match self {
            Self::Opaque => "opaque",
            Self::Translucent => "translucent",
            Self::Pick => "pick",
        }
    }
}

/// 一次绘制的完整描述。
///
/// 全部字段都是值类型或轻量 id，可 `Copy`。
/// 这样命令图可以整块传给渲染线程，不涉及所有权转移。
#[derive(Debug, Clone, Copy)]
pub struct DrawCommand {
    /// 所属 pass。
    pub pass: PassKind,
    /// 顶点缓冲句柄。
    pub vertex_buffer: ResourceId,
    /// 索引缓冲句柄。
    pub index_buffer: ResourceId,
    /// 索引数量。
    pub index_count: u32,
    /// 索引起始偏移（单位：索引个数，不是字节）。
    pub first_index: u32,
    /// 顶点基础偏移（加到每个索引上）。
    pub base_vertex: i32,
    /// 管线键。
    pub pipeline: PipelineId,
    /// 材质绑定组句柄。
    pub material: ResourceId,
    /// 这段几何相对当前相机的变换。
    ///
    /// **注意**：这里存的是已经降精度到 f32 的相对变换，
    /// 不是 f64 的世界矩阵。详见 [`earth_math::relative`]。
    pub transform: RelativeTransform,
    /// 拾取用的对象 ID。`0` 表示不可拾取。
    pub pick_id: u32,
    /// 绘制顺序键，越小越先画。
    ///
    /// 不透明 pass 用它做前端到后端排序，
    /// 半透明 pass 取反做后端到前端排序。
    pub sort_key: u32,
    /// 深度排序用的相机距离（米，f32 即可）。
    pub depth: f32,
}

impl DrawCommand {
    /// 构造一条只有基本字段的命令，其余取默认值。
    ///
    /// 便于测试与渐进式填充。
    pub fn new(
        pass: PassKind,
        pipeline: PipelineId,
        vertex_buffer: ResourceId,
        index_buffer: ResourceId,
        index_count: u32,
    ) -> Self {
        Self {
            pass,
            vertex_buffer,
            index_buffer,
            index_count,
            first_index: 0,
            base_vertex: 0,
            pipeline,
            material: ResourceId::INVALID,
            transform: RelativeTransform::IDENTITY,
            pick_id: 0,
            sort_key: 0,
            depth: 0.0,
        }
    }

    /// 该命令是否产生实际绘制。
    pub fn is_drawable(&self) -> bool {
        self.index_count > 0
            && self.pipeline.is_valid()
            && self.vertex_buffer.is_valid()
            && self.index_buffer.is_valid()
    }
}

/// 资源句柄。
///
/// 用一个带代数（generation）的索引而不是裸指针或 `Arc`：
/// - 可以在 renderer 内部集中管理生命周期
/// - 删除后即使旧句柄还在，也只会变成无效而不会悬垂
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ResourceId {
    /// 槽位索引。
    index: u32,
    /// 代数，每复用一次槽位递增。
    generation: u32,
}

impl ResourceId {
    /// 无效句柄。
    pub const INVALID: Self = Self {
        index: u32::MAX,
        generation: 0,
    };

    /// 由槽位与代数构造。
    pub fn new(index: u32, generation: u32) -> Self {
        Self { index, generation }
    }

    /// 是否有效。
    pub fn is_valid(self) -> bool {
        self.index != u32::MAX
    }

    /// 槽位索引。
    pub fn index(self) -> u32 {
        self.index
    }

    /// 代数。
    pub fn generation(self) -> u32 {
        self.generation
    }
}

/// 管线句柄。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PipelineId {
    index: u32,
    generation: u32,
}

impl PipelineId {
    /// 无效句柄。
    pub const INVALID: Self = Self {
        index: u32::MAX,
        generation: 0,
    };

    /// 由槽位与代数构造。
    pub fn new(index: u32, generation: u32) -> Self {
        Self { index, generation }
    }

    /// 是否有效。
    pub fn is_valid(self) -> bool {
        self.index != u32::MAX
    }

    /// 槽位索引，可直接用作排序键。
    ///
    /// 同一管线的命令得到相同索引，排序后自然聚在一起，
    /// 这正是渲染阶段减少状态切换的依据。
    pub fn index(self) -> u32 {
        self.index
    }
}

/// 一帧的命令图。
///
/// 按 pass 分组存放，renderer 按 [`PassKind`] 顺序消费。
#[derive(Debug, Default)]
pub struct CommandGraph {
    /// 不透明 pass 的命令。
    pub opaque: Vec<DrawCommand>,
    /// 半透明 pass 的命令。
    pub translucent: Vec<DrawCommand>,
    /// 拾取 pass 的命令。
    pub pick: Vec<DrawCommand>,
}

impl CommandGraph {
    /// 空命令图。
    pub fn new() -> Self {
        Self::default()
    }

    /// 清空，准备下一帧。
    pub fn clear(&mut self) {
        self.opaque.clear();
        self.translucent.clear();
        self.pick.clear();
    }

    /// 推入一条命令，按其 `pass` 自动归组。
    pub fn push(&mut self, cmd: DrawCommand) {
        match cmd.pass {
            PassKind::Opaque => self.opaque.push(cmd),
            PassKind::Translucent => self.translucent.push(cmd),
            PassKind::Pick => self.pick.push(cmd),
        }
    }

    /// 一条命令都没推过。
    pub fn is_empty(&self) -> bool {
        self.opaque.is_empty() && self.translucent.is_empty() && self.pick.is_empty()
    }

    /// 总命令数。
    pub fn len(&self) -> usize {
        self.opaque.len() + self.translucent.len() + self.pick.len()
    }

    /// 排序。
    ///
    /// - 不透明：按 `sort_key` 升序（一般设成管线 id，减少状态切换）
    /// - 半透明：按 `depth` **降序**（远的先画，近的后画）
    /// - 拾取：按 `sort_key` 升序
    ///
    /// 用 `sort_unstable_by` 而非 `sort_by`：命令里没有需要保持相对顺序的
    /// 等价元素（同一管线的先后不影响结果），稳定排序只是白花时间。
    pub fn sort(&mut self) {
        self.opaque.sort_unstable_by_key(|a| a.sort_key);
        // 半透明反序：depth 大（远）的先画
        self.translucent.sort_unstable_by(|a, b| {
            b.depth
                .partial_cmp(&a.depth)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        self.pick.sort_unstable_by_key(|a| a.sort_key);
    }

    /// 剔除不可绘制命令（索引为 0 或句柄无效）。
    ///
    /// 在排序前调用。这类命令通常是异步加载中途产生的，
    /// 保留它们会让渲染线程做无用判断。
    pub fn retain_drawable(&mut self) {
        self.opaque.retain(DrawCommand::is_drawable);
        self.translucent.retain(DrawCommand::is_drawable);
        self.pick.retain(DrawCommand::is_drawable);
    }

    /// 统计每个 pass 的命令数，用于调试与性能面板。
    pub fn stats(&self) -> (usize, usize, usize) {
        (self.opaque.len(), self.translucent.len(), self.pick.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cmd(pass: PassKind, sort_key: u32, depth: f32) -> DrawCommand {
        let mut c = DrawCommand::new(
            pass,
            PipelineId::new(1, 0),
            ResourceId::new(1, 0),
            ResourceId::new(2, 0),
            3,
        );
        c.sort_key = sort_key;
        c.depth = depth;
        c
    }

    #[test]
    fn 无效句柄不可绘制() {
        let c = DrawCommand::new(
            PassKind::Opaque,
            PipelineId::INVALID,
            ResourceId::new(1, 0),
            ResourceId::new(2, 0),
            3,
        );
        assert!(!c.is_drawable());
    }

    #[test]
    fn 零索引不可绘制() {
        let c = DrawCommand::new(
            PassKind::Opaque,
            PipelineId::new(1, 0),
            ResourceId::new(1, 0),
            ResourceId::new(2, 0),
            0,
        );
        assert!(!c.is_drawable());
    }

    #[test]
    fn 命令按pass自动归组() {
        let mut g = CommandGraph::new();
        g.push(cmd(PassKind::Opaque, 1, 0.0));
        g.push(cmd(PassKind::Translucent, 2, 10.0));
        g.push(cmd(PassKind::Pick, 3, 0.0));
        assert_eq!(g.stats(), (1, 1, 1));
        assert_eq!(g.len(), 3);
        assert!(!g.is_empty());
    }

    #[test]
    fn 半透明按距离降序排列() {
        let mut g = CommandGraph::new();
        g.push(cmd(PassKind::Translucent, 0, 5.0));
        g.push(cmd(PassKind::Translucent, 0, 100.0));
        g.push(cmd(PassKind::Translucent, 0, 20.0));
        g.sort();
        let depths: Vec<f32> = g.translucent.iter().map(|c| c.depth).collect();
        assert_eq!(depths, vec![100.0, 20.0, 5.0], "远的应先画");
    }

    #[test]
    fn 不透明按sort_key升序() {
        let mut g = CommandGraph::new();
        g.push(cmd(PassKind::Opaque, 30, 0.0));
        g.push(cmd(PassKind::Opaque, 10, 0.0));
        g.push(cmd(PassKind::Opaque, 20, 0.0));
        g.sort();
        let keys: Vec<u32> = g.opaque.iter().map(|c| c.sort_key).collect();
        assert_eq!(keys, vec![10, 20, 30]);
    }

    #[test]
    fn 清除后为空() {
        let mut g = CommandGraph::new();
        g.push(cmd(PassKind::Opaque, 1, 0.0));
        g.clear();
        assert!(g.is_empty());
        assert_eq!(g.len(), 0);
    }

    #[test]
    fn 剔除不可绘制命令() {
        let mut g = CommandGraph::new();
        g.push(cmd(PassKind::Opaque, 1, 0.0));
        let mut bad = cmd(PassKind::Opaque, 2, 0.0);
        bad.index_count = 0;
        g.push(bad);
        g.retain_drawable();
        assert_eq!(g.opaque.len(), 1);
    }

    #[test]
    fn 句柄有效性判定() {
        assert!(!ResourceId::INVALID.is_valid());
        assert!(ResourceId::new(0, 0).is_valid());
        assert!(!PipelineId::INVALID.is_valid());
        assert!(PipelineId::new(0, 0).is_valid());
    }
}
