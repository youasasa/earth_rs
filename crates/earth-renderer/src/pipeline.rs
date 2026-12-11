//! 管线键与缓存。
//!
//! # 为什么要一个「键」而不是动态切换状态
//!
//! WebGL 时代常见做法是每帧改 `gl.depthMask`、`gl.blendFunc` 等状态。
//! WebGPU 把这些状态**烘焙进管线对象**，创建管线代价高（要编译着色器），
//! 但切换管线几乎免费。
//!
//! 所以正确策略是：
//!
//! 1. 用一组离散的属性组合成 [`PipelineKey`]
//! 2. 按 key 缓存已创建的管线
//! 3. 每帧按 key 排序命令，把同 key 的绘制聚在一起
//!
//! 这就是 [`crate::command::CommandGraph::sort`] 按 `sort_key` 排序的原因。

use std::collections::HashMap;

use crate::error::RenderError;

/// 混合模式。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BlendMode {
    /// 不透明，关闭混合。
    None,
    /// 常规 alpha 混合（半透明瓦片、水面）。
    Alpha,
    /// 预乘 alpha。
    Premultiplied,
    /// 加性混合（大气、光晕）。
    Additive,
}

/// 顶点属性布局标识。
///
/// 用枚举而不是裸 `Vec<VertexAttribute>`，因为地球引擎里顶点格式是**有限且固定**的：
/// 位置+法线+UV、位置+UV、位置+颜色、点云格式……
/// 每种都对应一个具名布局，能让管线键可哈希，也让 shader 与布局的对应关系明确。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VertexLayout {
    /// 位置 + 法线 + UV（标准地形 / 模型）。
    PositionNormalUv,
    /// 位置 + UV（影像瓦片、全屏四边形）。
    PositionUv,
    /// 位置 + 颜色（点云、简易几何）。
    PositionColor,
    /// 位置 + 法线 + UV + 水印（地形 provider 的水面着色）。
    ///
    /// 36 字节，前 32 字节与 [`Self::PositionNormalUv`] 逐位相同，
    /// 所以拾取 pass 可以直接沿用 32 字节步长读取同一块缓冲。
    PositionNormalUvWater,
    /// 位置 + 法线 + UV + 切线（法线贴图、PBR）。
    PositionNormalUvTangent,
}

impl VertexLayout {
    /// 每个顶点的字节数（f32 布局）。
    ///
    /// 必须与 WGSL 的 `@location` 声明顺序严格一致，
    /// 否则会出现「看起来能画但颜色错位」这类诡异 bug。
    pub fn stride(self) -> u64 {
        match self {
            Self::PositionNormalUv => 8 * 4,         // 3 + 3 + 2
            Self::PositionUv => 5 * 4,               // 3 + 2
            Self::PositionColor => 7 * 4,            // 3 + 4
            Self::PositionNormalUvWater => 9 * 4,    // 3 + 3 + 2 + 1
            Self::PositionNormalUvTangent => 12 * 4, // 3 + 3 + 2 + 4
        }
    }

    /// 属性个数，用于校验。
    pub fn attribute_count(self) -> u32 {
        match self {
            Self::PositionNormalUv => 3,
            Self::PositionUv => 2,
            Self::PositionColor => 2,
            Self::PositionNormalUvWater => 4,
            Self::PositionNormalUvTangent => 4,
        }
    }
}

/// 管线缓存的键。
///
/// 所有影响管线对象的因素都必须出现在这里。
/// 漏掉一项的后果是**静默的错误渲染**——两个本该不同的管线共用了缓存项。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PipelineKey {
    /// 着色器程序标识。
    pub shader: u32,
    /// 顶点布局。
    pub layout: VertexLayout,
    /// 混合模式。
    pub blend: BlendMode,
    /// 是否写深度。
    pub depth_write: bool,
    /// 深度比较函数（Reverse-Z 下通常为 Greater）。
    pub depth_compare: DepthCompare,
    /// 是否背面剔除。
    pub cull_backface: bool,
    /// 图元类型。
    pub topology: Topology,
    /// 渲染目标格式标识（不同格式的管线不能共用）。
    pub color_format: u32,
    /// 是否用于拾取（写 R32Uint）。
    pub picking: bool,
}

/// 深度比较函数。
///
/// 与 `wgpu::CompareFunction` 分开定义，是为了让这一层不依赖 wgpu，
/// 从而可以用纯 `cargo test` 验证排序与缓存逻辑。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DepthCompare {
    /// 从不通过（用于模板遮罩）。
    Never,
    /// 更近则通过（普通深度）。
    Less,
    /// **Reverse-Z 用这个**：深度值更大表示更近。
    Greater,
    /// 总是通过（半透明阶段可关闭深度测试）。
    Always,
}

impl DepthCompare {
    /// 转为 wgpu 的比较函数。
    ///
    /// 这是本模块**唯一**接触 wgpu 的地方，保持隔离。
    pub fn to_wgpu(self) -> wgpu::CompareFunction {
        match self {
            Self::Never => wgpu::CompareFunction::Never,
            Self::Less => wgpu::CompareFunction::Less,
            Self::Greater => wgpu::CompareFunction::Greater,
            Self::Always => wgpu::CompareFunction::Always,
        }
    }

    /// 地球引擎默认值。
    ///
    /// 项目统一采用 Reverse-Z（见 `earth_core::conventions::axes`），
    /// 所以默认就是 `Greater` 而不是 `Less`。
    pub const fn reverse_z_default() -> Self {
        Self::Greater
    }
}

/// 图元类型。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Topology {
    /// 三角形列表（绝大多数几何）。
    TriangleList,
    /// 三角形带（地形网格可以省三分之一索引）。
    TriangleStrip,
    /// 线列表（边界、路径）。
    LineList,
    /// 点（点云）。
    PointList,
}

impl Topology {
    /// 转为 wgpu 图元类型。
    pub fn to_wgpu(self) -> wgpu::PrimitiveTopology {
        match self {
            Self::TriangleList => wgpu::PrimitiveTopology::TriangleList,
            Self::TriangleStrip => wgpu::PrimitiveTopology::TriangleStrip,
            Self::LineList => wgpu::PrimitiveTopology::LineList,
            Self::PointList => wgpu::PrimitiveTopology::PointList,
        }
    }
}

impl PipelineKey {
    /// 不透明地形管线的典型配置。
    pub const fn terrain_opaque(shader: u32, color_format: u32) -> Self {
        Self {
            shader,
            layout: VertexLayout::PositionNormalUv,
            blend: BlendMode::None,
            depth_write: true,
            depth_compare: DepthCompare::Greater, // Reverse-Z
            cull_backface: false,                 // 地球表面从内外都可能看到
            topology: Topology::TriangleList,
            color_format,
            picking: false,
        }
    }

    /// 拾取管线的典型配置。
    ///
    /// 拾取要关掉混合与背面剔除：
    /// 半透明的窗户也应当能被点中，双击穿过的面也不该漏。
    pub const fn pick(shader: u32, color_format: u32) -> Self {
        Self {
            shader,
            layout: VertexLayout::PositionNormalUv,
            blend: BlendMode::None,
            depth_write: true,
            depth_compare: DepthCompare::Greater,
            cull_backface: false,
            topology: Topology::TriangleList,
            color_format,
            picking: true,
        }
    }
}

/// 管线缓存统计。
#[derive(Debug, Clone, Copy, Default)]
pub struct PipelineStats {
    /// 缓存项数量。
    pub count: usize,
    /// 命中次数。
    pub hits: u64,
    /// 未命中次数（触发创建）。
    pub misses: u64,
}

impl PipelineStats {
    /// 命中率，0..=1。无请求时返回 0。
    pub fn hit_rate(&self) -> f64 {
        let total = self.hits + self.misses;
        if total == 0 {
            0.0
        } else {
            self.hits as f64 / total as f64
        }
    }
}

/// 管线缓存。
///
/// # 为什么不用 `HashMap<PipelineKey, RenderPipeline>` 直接暴露
///
/// 因为需要统计命中率。管线未命中意味着着色器编译（可能几十毫秒），
/// 如果每帧都有未命中，说明 [`PipelineKey`] 设计有问题——
/// 有某个每次都变的值混进了键里。
///
/// 这个统计是把「静默卡顿」变成「可观测指标」的关键。
#[derive(Debug, Default)]
pub struct PipelineCache {
    entries: HashMap<PipelineKey, u64>,
    stats: PipelineStats,
    next_id: u64,
}

impl PipelineCache {
    /// 空缓存。
    pub fn new() -> Self {
        Self::default()
    }

    /// 取得管线 id，未命中则记录并分配新 id。
    ///
    /// 实际创建 `wgpu::RenderPipeline` 的职责在 `RenderContext`，
    /// 这里只管理键→id 的映射与统计。
    ///
    /// 这样拆分的好处：缓存逻辑可以纯 CPU 单测，
    /// 不需要创建真实的 GPU 设备。
    pub fn get_or_insert(&mut self, key: PipelineKey) -> u64 {
        if let Some(&id) = self.entries.get(&key) {
            self.stats.hits += 1;
            return id;
        }
        let id = self.next_id;
        self.next_id += 1;
        self.entries.insert(key, id);
        self.stats.misses += 1;
        self.stats.count = self.entries.len();
        id
    }

    /// 统计快照。
    pub fn stats(&self) -> PipelineStats {
        self.stats
    }

    /// 已缓存的键数量。
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// 缓存是否为空。
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// 校验：命中率过低说明键里有易变字段。
    ///
    /// 在调试构建里每帧调用一次即可。
    pub fn check_health(&self) -> Result<(), RenderError> {
        let s = self.stats;
        if s.misses > 32 && s.hit_rate() < 0.9 {
            return Err(RenderError::Init {
                stage: crate::error::InitStage::Configure,
                reason: format!(
                    "管线命中率仅 {:.1}%（{}/{}），检查 PipelineKey 是否含每帧变化的字段",
                    s.hit_rate() * 100.0,
                    s.hits,
                    s.hits + s.misses
                ),
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(shader: u32) -> PipelineKey {
        PipelineKey::terrain_opaque(shader, 1)
    }

    #[test]
    fn 相同键返回相同id() {
        let mut c = PipelineCache::new();
        let a = c.get_or_insert(key(1));
        let b = c.get_or_insert(key(1));
        assert_eq!(a, b);
        assert_eq!(c.len(), 1);
    }

    #[test]
    fn 不同键返回不同id() {
        let mut c = PipelineCache::new();
        let a = c.get_or_insert(key(1));
        let b = c.get_or_insert(key(2));
        assert_ne!(a, b);
        assert_eq!(c.len(), 2);
    }

    #[test]
    fn 命中率统计正确() {
        let mut c = PipelineCache::new();
        c.get_or_insert(key(1)); // miss
        c.get_or_insert(key(1)); // hit
        c.get_or_insert(key(1)); // hit
        let s = c.stats();
        assert_eq!(s.hits, 2);
        assert_eq!(s.misses, 1);
        assert!((s.hit_rate() - 2.0 / 3.0).abs() < 1e-9);
    }

    #[test]
    fn 无请求时命中率为零不除零() {
        let c = PipelineCache::new();
        assert_eq!(c.stats().hit_rate(), 0.0);
    }

    #[test]
    fn 键的每个字段都影响哈希() {
        // 这是最关键的测试：漏掉一个字段会让本该不同的管线共用缓存项。
        use std::collections::HashSet;
        let base = key(1);
        let mut set = HashSet::new();
        set.insert(base);

        let mut k = base;
        k.layout = VertexLayout::PositionUv;
        assert!(set.insert(k), "layout 应区分");

        let mut k = base;
        k.blend = BlendMode::Alpha;
        assert!(set.insert(k), "blend 应区分");

        let mut k = base;
        k.depth_write = !k.depth_write;
        assert!(set.insert(k), "depth_write 应区分");

        let mut k = base;
        k.depth_compare = DepthCompare::Less;
        assert!(set.insert(k), "depth_compare 应区分");

        let mut k = base;
        k.cull_backface = !k.cull_backface;
        assert!(set.insert(k), "cull_backface 应区分");

        let mut k = base;
        k.topology = Topology::LineList;
        assert!(set.insert(k), "topology 应区分");

        let mut k = base;
        k.color_format = 2;
        assert!(set.insert(k), "color_format 应区分");

        let mut k = base;
        k.picking = true;
        assert!(set.insert(k), "picking 应区分");

        let mut k = base;
        k.shader = 2;
        assert!(set.insert(k), "shader 应区分");

        // base 本身 + 9 个各改一个字段的变体
        assert_eq!(set.len(), 10);
    }

    #[test]
    fn 顶点步长与属性数一致() {
        for l in [
            VertexLayout::PositionNormalUv,
            VertexLayout::PositionUv,
            VertexLayout::PositionColor,
            VertexLayout::PositionNormalUvTangent,
        ] {
            assert!(l.stride() > 0);
            assert!(l.attribute_count() >= 2);
            // 每个属性至少 2 个 f32（位置 3 个），步长不能小于 attr*2*4
            assert!(l.stride() >= l.attribute_count() as u64 * 2 * 4);
        }
    }

    #[test]
    fn 拾取管线关闭背面剔除() {
        let k = PipelineKey::pick(1, 0);
        assert!(!k.cull_backface, "拾取不应剔除背面");
        assert!(k.picking);
    }

    #[test]
    fn 地形管线使用反z() {
        let k = PipelineKey::terrain_opaque(1, 0);
        assert_eq!(k.depth_compare, DepthCompare::Greater, "应为 Reverse-Z");
        assert!(k.depth_write);
        assert_eq!(k.blend, BlendMode::None);
    }

    #[test]
    fn 健康检查能发现低命中率() {
        let mut c = PipelineCache::new();
        // 制造 40 次全部未命中
        for i in 0..40 {
            c.get_or_insert(key(i));
        }
        assert!(c.check_health().is_err(), "100% 未命中应被报告");
    }

    #[test]
    fn 高命中率通过健康检查() {
        let mut c = PipelineCache::new();
        c.get_or_insert(key(1));
        for _ in 0..100 {
            c.get_or_insert(key(1));
        }
        assert!(c.check_health().is_ok());
    }
}
