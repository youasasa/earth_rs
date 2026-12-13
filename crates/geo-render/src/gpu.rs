//! GPU 抽象：**不绑定 wgpu**，只给出三端（原生 / Web / Android）都要建的那份
//! 「数据契约」。
//!
//! # 为什么是数据而不是 trait 方法
//!
//! `docs/design/v2-architecture.md` 要求核心 crate 平台无关：不 import
//! `wgpu`、不 import `winit`、不 import `web-sys`。但渲染层总得告诉 app
//! 「管线长什么样」。一开始想抽象成 `trait GpuBackend { fn create_pipeline(..) }`，
//! 结果每个方法的参数都变成 wgpu 类型的近义词（`TextureFormat`、`VertexFormat`
//! ……），抽象本身比 wgpu 还长。
//!
//! 现在的做法：
//!
//! - 用**纯数据结构**描述一次绘制需要什么（顶点布局、绑定布局、深度状态、
//!   纹理格式），app 逐字段翻译成自己那套 API（wgpu 的
//!   `VertexBufferLayout` / `BindGroupLayoutDescriptor` / `DepthStencilState`）；
//! - 用 [`GpuBackend`] 这个**只有关联类型**的 trait 标出「资源句柄」的槽位，
//!   让上层写 `Renderer<B: GpuBackend>` 时不必知道句柄是 `wgpu::Texture`
//!   还是别的什么。
//!
//! 好处：`geo-render` 里一个 wgpu 符号都没有（有测试扫），而 app 侧仍然只有
//! 「一次机械翻译」的样板，没有逻辑分叉。
//!
//! # 本文件同时是三条 v1 教训的落点（都有测试）
//!
//! - **Reverse-Z 三件套**（[`DEPTH_CLEAR`] / [`CompareFunction::Greater`] /
//!   [`DEPTH_RANGE`]）：清屏 0.0、比较 `Greater`、投影矩阵输出 0..1。缺一不可。
//! - **贴图必须 sRGB**（[`TextureFormat::Rgba8UnormSrgb`]）：用 Unorm 时采样
//!   值停在编码空间，与线性 `base_color` 相乘后整体偏亮（实测 128 贴图：
//!   sRGB→94，Unorm→139）。
//! - **星空几何的深度必须 > 0**（[`SKYBOX_DEPTH`]）：清屏值是 0.0，
//!   `0 > 0` 为假会把整片星空剔除掉。

/// 顶点属性格式。只列本项目用得到的几种，够用且能挡住「随手加一个 f64」。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VertexFormat {
    /// 1 × f32（4 字节）。
    Float32,
    /// 2 × f32（8 字节）。
    Float32x2,
    /// 3 × f32（12 字节）。
    Float32x3,
    /// 4 × f32（16 字节）。
    Float32x4,
}

impl VertexFormat {
    /// 该格式在显存里的字节数。
    pub fn size(self) -> u64 {
        match self {
            VertexFormat::Float32 => 4,
            VertexFormat::Float32x2 => 8,
            VertexFormat::Float32x3 => 12,
            VertexFormat::Float32x4 => 16,
        }
    }
}

/// 一个顶点属性：着色器位置 + 格式 + 在顶点内的字节偏移。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VertexAttribute {
    /// 对应 WGSL 的 `@location(n)`。
    pub location: u32,
    /// 分量格式。
    pub format: VertexFormat,
    /// 相对顶点起始的字节偏移。
    pub offset: u64,
}

/// 顶点属性是按顶点步进还是按实例步进。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VertexStepMode {
    /// 每个顶点前进一次（本项目的地球网格）。
    Vertex,
    /// 每个实例前进一次（将来的广告牌/标注）。
    Instance,
}

/// 一条顶点缓冲的布局。
///
/// 与 wgpu 的 `VertexBufferLayout` 一一对应（`array_stride` / `step_mode` /
/// `attributes`），app 侧只是换个类型名。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VertexBufferLayout {
    /// 相邻两个顶点之间的字节跨度。
    pub array_stride: u64,
    /// 步进方式。
    pub step_mode: VertexStepMode,
    /// 属性表。
    pub attributes: &'static [VertexAttribute],
}

/// 纹理格式（只列与色彩空间有关的两种）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TextureFormat {
    /// sRGB 编码的 8 位 RGBA。**贴图必须用它**。
    ///
    /// 解码曲线由**格式**决定（不是 color_space）：硬件采样时把 sRGB 值
    /// 转成线性，着色器里的乘法才是物理意义的乘法。用 `Rgba8Unorm`
    /// 时 128 的贴图会被当成线性 0.502，与线性 base_color 相乘后偏亮
    /// （实测 sRGB→94，Unorm→139）。
    Rgba8UnormSrgb,
    /// 线性 8 位 RGBA。只用于已经是线性数据的遮罩/法线贴图。
    Rgba8Unorm,
}

/// 深度缓冲格式。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DepthFormat {
    /// 32 位浮点深度。Reverse-Z 下精度分布最好的一种。
    Depth32Float,
}

/// 深度比较函数。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompareFunction {
    /// 新值大于旧值才通过。**Reverse-Z 必须用它**。
    Greater,
    /// 新值小于旧值才通过。传统的正 Z，本项目不用。
    Less,
}

/// 深度状态。
///
/// 与 [`DEPTH_CLEAR`]、[`DEPTH_RANGE`] 合起来才是完整的 Reverse-Z：
/// 清屏 0.0 + `Greater` + 投影矩阵输出 0..1，三者缺一不可。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DepthState {
    /// 深度格式。
    pub format: DepthFormat,
    /// 比较函数。
    pub compare: CompareFunction,
    /// 是否写深度。地球本体要写；星空不写。
    pub write_enabled: bool,
}

/// 面剔除模式。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CullMode {
    /// 不剔除（诊断画面用）。
    None,
    /// 剔除背面。网格按逆时针（从球外看）缠绕，所以正面朝外。
    Back,
}

/// 着色器阶段。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShaderStage {
    /// 顶点阶段。
    Vertex,
    /// 片元阶段。
    Fragment,
}

/// 绑定资源的种类。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BindingKind {
    /// uniform 缓冲（WGSL 里是 `var<uniform>`）。
    Uniform,
    /// 2D 纹理，采样时按 sRGB 解码。
    Texture2dSrgb,
    /// 过滤采样器。
    SamplerFiltering,
}

/// 一条绑定表项。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BindGroupEntry {
    /// 对应 WGSL 的 `@binding(n)`。
    pub binding: u32,
    /// 哪些阶段可见。
    pub visibility: ShaderStage,
    /// 资源种类。
    pub kind: BindingKind,
}

/// 一次绘制的完整描述。
///
/// app 拿它逐字段翻译成 wgpu（或别的后端）的管线对象；`geo-render` 自己
/// 不认识任何一种 GPU API。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PipelineDesc {
    /// 调试标签。
    pub label: &'static str,
    /// WGSL 源码。
    pub wgsl: &'static str,
    /// 顶点入口函数名。
    pub vertex_entry: &'static str,
    /// 片元入口函数名。
    pub fragment_entry: &'static str,
    /// 顶点缓冲布局。
    pub vertex_buffer: VertexBufferLayout,
    /// 绑定表（`@group(0)` 的全部 binding）。
    pub bind_group: &'static [BindGroupEntry],
    /// 深度状态。
    pub depth: DepthState,
    /// 面剔除。
    pub cull_mode: CullMode,
    /// 片元着色器输出的目标格式。
    pub target_format: TextureFormat,
}

/// 平台无关的 GPU 后端句柄集合。
///
/// 具体实现（wgpu 原生 / wgpu WebGPU / wgpu Vulkan）在各 app 里。这里只标出
/// 「上层需要哪几种句柄」，让 `Renderer<B: GpuBackend>` 能持有它们而不认识
/// `wgpu` 类型。
pub trait GpuBackend {
    /// 纹理句柄（每瓦片一张，不做图集）。
    type Texture;
    /// 缓冲句柄（顶点 / 索引 / uniform）。
    type Buffer;
    /// 管线句柄。
    type Pipeline;
    /// 绑定组句柄。
    type BindGroup;
    /// 后端错误类型。
    type Error;
}

/// 清屏时的深度值。
///
/// Reverse-Z 的第一件事：**清 0.0**（近平面是 1，远平面是 0）。
/// 写成 1.0 会让所有 `Greater` 测试直接失败，画面全空。
pub const DEPTH_CLEAR: f32 = 0.0;

/// 深度范围。
///
/// WebGPU 的 NDC 深度固定是 `0..1`（不像 GL 可以用 -1..1），所以投影矩阵
/// 必须用 `perspective_rh`（wgpu 的 `OPENGL_TO_WGPU_MATRIX` 那种 0..1 变体）。
/// 用错成 -1..1 的话，近处几何会被裁掉、Reverse-Z 也不再单调。
pub const DEPTH_RANGE: [f32; 2] = [0.0, 1.0];

/// 星空（全屏三角形 / 天空盒）写入的深度值。
///
/// 必须 **> 0**：清屏值是 [`DEPTH_CLEAR`]（0.0），深度测试是
/// [`CompareFunction::Greater`]，`0 > 0` 为假 → 整片星空被剔除。
/// 实测 1e-6 / 0.999 / 1.0 三种取值画出来逐像素相同，取最小的那个给地球
/// 留最多深度余量。
///
/// 这条约束同时写成**编译期断言**（见文件末尾的 `const _` 块）与运行期测试，
/// 因为改错它的表现是「星空整片消失」而不是编译错误。
pub const SKYBOX_DEPTH: f32 = 1e-6;

/// 地球瓦片管线的绑定表（`@group(0)`）。
///
/// 顺序必须与 `shaders/earth.wgsl` 的声明一致 —— 独立 WGSL 模块如果漏了
/// `@group/@binding` 声明，naga 会报 "no definition in scope"（v1 踩过，
/// 且因为没装 logger 完全看不见）。
pub const EARTH_BINDINGS: [BindGroupEntry; 4] = [
    BindGroupEntry {
        binding: 0,
        visibility: ShaderStage::Vertex,
        kind: BindingKind::Uniform,
    },
    BindGroupEntry {
        binding: 1,
        visibility: ShaderStage::Fragment,
        kind: BindingKind::Uniform,
    },
    BindGroupEntry {
        binding: 2,
        visibility: ShaderStage::Fragment,
        kind: BindingKind::SamplerFiltering,
    },
    BindGroupEntry {
        binding: 3,
        visibility: ShaderStage::Fragment,
        kind: BindingKind::Texture2dSrgb,
    },
];

/// 地球瓦片管线的深度状态（Reverse-Z 的中段）。
pub const EARTH_DEPTH: DepthState = DepthState {
    format: DepthFormat::Depth32Float,
    compare: CompareFunction::Greater,
    write_enabled: true,
};

/// 地球瓦片管线的完整描述。
///
/// app 侧用法：
///
/// ```text
/// let desc = geo_render::gpu::earth_pipeline();
/// // wgpu: 把 desc.vertex_buffer 翻成 VertexBufferLayout、
/// //       desc.bind_group 翻成 BindGroupLayoutDescriptor、
/// //       desc.depth 翻成 DepthStencilState，再 create_render_pipeline。
/// ```
pub fn earth_pipeline() -> PipelineDesc {
    PipelineDesc {
        label: "earth-tiles",
        wgsl: crate::EARTH_WGSL,
        vertex_entry: "vs_main",
        fragment_entry: "fs_main",
        vertex_buffer: crate::mesh::VERTEX_BUFFER_LAYOUT,
        bind_group: &EARTH_BINDINGS,
        depth: EARTH_DEPTH,
        cull_mode: CullMode::Back,
        target_format: TextureFormat::Rgba8UnormSrgb,
    }
}

/// **编译期断言**：Reverse-Z 与星空深度是「改错就整片消失」的参数，
/// 不值得等运行期才发现。真正的判据在下面的测试里（带数值与解释），
/// 这里只是让**编译**先把明显错误挡掉。
const _: () = assert!(
    SKYBOX_DEPTH > 0.0,
    "SKYBOX_DEPTH 必须 > 0：清屏 0.0 下 0 > 0 为假会剔除整片星空"
);
const _: () = assert!(
    SKYBOX_DEPTH < 1.0,
    "SKYBOX_DEPTH 应远小于 1.0，给地球留深度余量"
);
const _: () = assert!(
    DEPTH_RANGE[0] == 0.0 && DEPTH_RANGE[1] == 1.0,
    "WebGPU 的 NDC 深度是 0..1"
);

#[cfg(test)]
mod tests {
    use super::*;

    /// **Reverse-Z 三件套缺一不可**（v1-lessons 第二节）。
    ///
    /// 判据是量化的：清屏值必须**恰好** 0.0，比较函数必须是 `Greater`，
    /// 深度范围必须恰好 [0.0, 1.0]。任何一项换成常规值，画面就会整片
    /// 消失或深度反了 —— 而且这种错不会 panic，只会「看起来什么都没有」。
    #[test]
    fn reverse_z三件套() {
        assert_eq!(
            DEPTH_CLEAR.to_bits(),
            0.0f32.to_bits(),
            "清屏深度必须是 0.0（Reverse-Z 的远平面）"
        );
        assert_eq!(
            EARTH_DEPTH.compare,
            CompareFunction::Greater,
            "Reverse-Z 必须用 Greater 比较，用 Less 等于把所有几何剔掉"
        );
        // 通过局部变量比较，避免 clippy::assertions_on_constants（编译期断言
        // 已经在模块级写过一遍，这里保留是为了让失败信息出现在测试输出里）。
        let range = DEPTH_RANGE;
        assert_eq!(
            range,
            [0.0, 1.0],
            "WebGPU 的 NDC 深度是 0..1，投影矩阵必须按这个范围生成"
        );
        assert_eq!(EARTH_DEPTH.format, DepthFormat::Depth32Float);
        let writes = EARTH_DEPTH.write_enabled;
        assert!(writes, "地球本体必须写深度");
    }

    /// **贴图纹理必须是 sRGB 格式**（v1 实测 128 贴图：sRGB→94，Unorm→139）。
    ///
    /// 用 Unorm 时采样值停在编码空间，与线性 base_color 相乘后整体偏亮。
    /// 这条测试锁死管线的目标格式与纹理绑定的解码方式。
    #[test]
    fn 贴图必须是srgb() {
        let p = earth_pipeline();
        assert_eq!(
            p.target_format,
            TextureFormat::Rgba8UnormSrgb,
            "管线目标格式必须是 sRGB 变体，否则输出偏亮"
        );
        let tex = EARTH_BINDINGS
            .iter()
            .find(|b| b.binding == 3)
            .expect("binding 3 必须是瓦片纹理");
        assert_eq!(
            tex.kind,
            BindingKind::Texture2dSrgb,
            "瓦片纹理必须声明为 sRGB，否则采样不做解码"
        );
    }

    /// **星空深度必须 > 0**。
    ///
    /// 清屏值是 0.0，`Greater` 下 `0 > 0` 为假 → 整片星空被剔除。
    /// 这条判据只有「> 0」这一个要求，但必须钉住，因为它太容易被写成 0.0。
    #[test]
    fn 星空深度必须大于0() {
        let d: f32 = SKYBOX_DEPTH;
        assert!(
            d > 0.0,
            "SKYBOX_DEPTH={d} 必须 > 0：清屏是 0.0，0 > 0 为假会整片剔除"
        );
        assert!(
            d < 1.0,
            "取 1.0 也画得出来，但会把深度余量吃光，给地球留点空间"
        );
    }

    /// 绑定表必须是 0..=3 连续且不重复，否则 app 侧建 BindGroupLayout 会漏项。
    #[test]
    fn 绑定表连续() {
        for (i, e) in EARTH_BINDINGS.iter().enumerate() {
            assert_eq!(e.binding as usize, i, "绑定号必须从 0 开始连续递增");
        }
        // WGSL 侧必须真的声明了这 4 条（漏了就是 naga 的 "no definition in scope"）。
        for (n, expect) in [
            (0, "@group(0) @binding(0) var<uniform>"),
            (1, "@group(0) @binding(1) var<uniform>"),
            (2, "@group(0) @binding(2) var"),
            (3, "@group(0) @binding(3) var"),
        ] {
            assert!(
                crate::EARTH_WGSL.contains(expect),
                "earth.wgsl 缺少 @binding({n}) 的声明"
            );
        }
    }

    /// 顶点布局必须与 `Vertex` 的真实大小一致，且属性之间没有空隙。
    #[test]
    fn 顶点布局与vertex逐字节一致() {
        let v = earth_pipeline().vertex_buffer;
        assert_eq!(
            v.array_stride,
            std::mem::size_of::<crate::mesh::Vertex>() as u64
        );
        let mut cursor = 0;
        for a in v.attributes {
            assert_eq!(a.offset, cursor, "@location({}) 偏移不符", a.location);
            cursor += a.format.size();
        }
        assert_eq!(
            cursor, v.array_stride,
            "属性总长必须等于步长（无隐式 padding）"
        );
        let locs: Vec<u32> = v.attributes.iter().map(|a| a.location).collect();
        assert_eq!(locs, vec![0, 1, 2], "位置 / 法线 / uv 的 @location 顺序");
    }

    /// 管线描述里的入口函数必须真的存在于 WGSL 里。
    #[test]
    fn 入口函数存在于wgsl() {
        let p = earth_pipeline();
        assert!(
            p.wgsl.contains(&format!("fn {}(", p.vertex_entry)),
            "WGSL 里找不到顶点入口 {}",
            p.vertex_entry
        );
        assert!(
            p.wgsl.contains(&format!("fn {}(", p.fragment_entry)),
            "WGSL 里找不到片元入口 {}",
            p.fragment_entry
        );
    }
}
