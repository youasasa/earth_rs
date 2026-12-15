//! 资源描述：**与后端无关**的「要创建什么」。
//!
//! # 这一层的边界在哪
//!
//! 这一层只说「我要一个 1024×1024 的 RGBA8 纹理、可采样」，**不说**
//! 「用 `wgpu::TextureDescriptor`」。后者是 `render-wgpu` 的事。
//!
//! 好处：
//!
//! - 换后端（Vulkan 原生 / Metal / DX12）时，这一层一行不改
//! - 描述可以在**没有 GPU 的环境**里构造和校验（测试友好）
//! - 描述可以被序列化、被工具分析
//!
//! # 枚举为什么不用 `#[non_exhaustive]`
//!
//! 这些枚举是**内部封闭集合**：`TextureFormat` 就是那么几种，
//! 加一种时编译器应该强迫所有 `match` 更新。用 `#[non_exhaustive]`
//! 反而让下游写出「遇到未知就 panic」的代码。

use bytemuck::{Pod, Zeroable};

/// 纹理格式。
///
/// 与 `wgpu::TextureFormat` 一一对应，但**这里不依赖 wgpu**。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TextureFormat {
    /// 8 位 RGBA，**线性**空间。用于数据纹理（法线、遮罩）。
    Rgba8Unorm,
    /// 8 位 RGBA，**sRGB** 编码。用于颜色纹理（影像、贴图）。
    ///
    /// # 用错了会整体偏亮
    ///
    /// 颜色纹理必须是 sRGB 格式：采样时由硬件转回线性，再与线性光照
    /// 相乘。用 `Rgba8Unorm` 的话采样值停在编码空间，与线性值相乘后
    /// 整体偏亮（v1 实测：128 的贴图，sRGB→94，Unorm→139）。
    Rgba8UnormSrgb,
    /// 8 位 BGRA。**浏览器给的首选格式**之一。
    Bgra8Unorm,
    /// 8 位 BGRA，sRGB。
    Bgra8UnormSrgb,
    /// 深度 32 位浮点。Reverse-Z 需要浮点深度。
    Depth32Float,
    /// 深度 24 位 + 模板 8 位。
    Depth24PlusStencil8,
}

impl TextureFormat {
    /// 是否 sRGB 编码。
    pub fn is_srgb(&self) -> bool {
        matches!(
            self,
            TextureFormat::Rgba8UnormSrgb | TextureFormat::Bgra8UnormSrgb
        )
    }

    /// 是否深度格式。
    pub fn is_depth(&self) -> bool {
        matches!(
            self,
            TextureFormat::Depth32Float | TextureFormat::Depth24PlusStencil8
        )
    }

    /// 是否可用于**渲染目标**（颜色附件）。
    ///
    /// 深度格式不能作为颜色附件，反之亦然。
    pub fn is_color_renderable(&self) -> bool {
        !self.is_depth()
    }
}

/// 纹理用途。可组合。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TextureUsage {
    /// 可作为纹理采样。
    pub sampled: bool,
    /// 可作为渲染目标（颜色或深度附件）。
    pub render_target: bool,
    /// 可作为深度附件。
    pub depth_stencil: bool,
    /// 可从 CPU 写入（上传数据）。**默认关闭**——开着会让 GPU 选更慢的
    /// 内存布局。
    pub copy_dst: bool,
}

impl TextureUsage {
    /// 纹理：采样 + **可上传**（最常见的影像瓦片用法）。
    ///
    /// # 为什么默认带 `copy_dst`
    ///
    /// 「采样纹理」几乎总要先把数据传上去。不给 `COPY_DST` 时
    /// `write_texture` 会报
    /// `Usage flags ... do not contain required usage flags COPY_DST`
    /// ——而构造这个描述时完全看不出缺了什么。
    ///
    /// 实测：最初的版本只给 `sampled`，headless 集成测试立刻炸在这个
    /// 校验错误上（单测抓不到，因为它只比对结构体字段）。
    pub fn sampled() -> Self {
        Self {
            sampled: true,
            copy_dst: true,
            ..Default::default()
        }
    }

    /// 渲染目标，可采样（后处理/镜像用）。
    pub fn render_target() -> Self {
        Self {
            sampled: true,
            render_target: true,
            ..Default::default()
        }
    }

    /// 深度附件。
    pub fn depth() -> Self {
        Self {
            depth_stencil: true,
            ..Default::default()
        }
    }

    /// 加上「可上传」。
    pub fn with_upload(mut self) -> Self {
        self.copy_dst = true;
        self
    }
}

/// 纹理描述。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextureDesc {
    /// 宽（像素）。
    pub width: u32,
    /// 高（像素）。
    pub height: u32,
    /// 格式。
    pub format: TextureFormat,
    /// 用途。
    pub usage: TextureUsage,
    /// 是否生成 mipmap 链。
    ///
    /// 在线瓦片**需要**：一张 256 的瓦片在远距离只占几个像素，没有
    /// mipmap 会闪烁。
    pub mip_levels: u32,
    /// 调试名（可选）。
    pub label: &'static str,
}

impl TextureDesc {
    /// 单张采样纹理，无 mipmap（最简形式）。
    pub fn sampled_2d(width: u32, height: u32, format: TextureFormat) -> Self {
        Self {
            width,
            height,
            format,
            usage: TextureUsage::sampled(),
            mip_levels: 1,
            label: "",
        }
    }

    /// 带完整 mip 链的采样纹理。
    ///
    /// mip 层数 = `floor(log2(max(w,h))) + 1`，与 WebGPU 规范一致。
    pub fn sampled_with_mips(width: u32, height: u32, format: TextureFormat) -> Self {
        Self {
            mip_levels: mip_level_count(width, height),
            ..Self::sampled_2d(width, height, format)
        }
    }

    /// 校验。
    pub fn validate(&self) -> Result<(), GpuError> {
        if self.width == 0 || self.height == 0 {
            return Err(GpuError::InvalidDesc(format!(
                "纹理尺寸为 0：{}×{}",
                self.width, self.height
            )));
        }
        let max_mips = mip_level_count(self.width, self.height);
        if self.mip_levels == 0 || self.mip_levels > max_mips {
            return Err(GpuError::InvalidDesc(format!(
                "mip 层数 {} 非法（{}×{} 最多 {max_mips} 层）",
                self.mip_levels, self.width, self.height
            )));
        }
        // 标了 depth_stencil 用途，格式就必须是深度格式。
        if self.usage.depth_stencil && !self.format.is_depth() {
            return Err(GpuError::InvalidDesc(format!(
                "用途标了 depth_stencil 但格式 {:?} 不是深度格式",
                self.format
            )));
        }
        // 深度格式要当渲染目标，必须同时标 depth_stencil
        // （只标 render_target 会被后端拒绝，且错误信息很隐晦）。
        if self.format.is_depth() && self.usage.render_target && !self.usage.depth_stencil {
            return Err(GpuError::InvalidDesc(
                "深度格式作为渲染目标时必须同时标 depth_stencil".into(),
            ));
        }
        Ok(())
    }

    /// 上传一帧数据所需的字节数（仅 mip 0）。
    pub fn bytes_per_level0(&self) -> usize {
        (self.width as usize) * (self.height as usize) * bytes_per_pixel(self.format)
    }
}

/// 格式的单像素字节数。
///
/// 深度 24+8 按 4 字节算（对齐后的实际占用）。
pub fn bytes_per_pixel(format: TextureFormat) -> usize {
    match format {
        TextureFormat::Rgba8Unorm
        | TextureFormat::Rgba8UnormSrgb
        | TextureFormat::Bgra8Unorm
        | TextureFormat::Bgra8UnormSrgb
        | TextureFormat::Depth32Float
        | TextureFormat::Depth24PlusStencil8 => 4,
    }
}

/// `width×height` 纹理的完整 mip 链层数。
///
/// `floor(log2(max(w,h))) + 1`。
pub fn mip_level_count(width: u32, height: u32) -> u32 {
    let m = width.max(height).max(1);
    32 - m.leading_zeros()
}

/// 缓冲区用途。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BufferUsage {
    /// 顶点缓冲。
    pub vertex: bool,
    /// 索引缓冲。
    pub index: bool,
    /// uniform（只读、小、频繁更新）。
    pub uniform: bool,
    /// 可从 CPU 写入。
    pub copy_dst: bool,
}

impl BufferUsage {
    /// 顶点缓冲（静态，可上传）。
    pub fn vertex() -> Self {
        Self {
            vertex: true,
            copy_dst: true,
            ..Default::default()
        }
    }

    /// 索引缓冲。
    pub fn index() -> Self {
        Self {
            index: true,
            copy_dst: true,
            ..Default::default()
        }
    }

    /// uniform 缓冲。
    pub fn uniform() -> Self {
        Self {
            uniform: true,
            copy_dst: true,
            ..Default::default()
        }
    }
}

/// 缓冲区描述。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BufferDesc {
    /// 字节数。
    pub size: u64,
    /// 用途。
    pub usage: BufferUsage,
    /// 调试名。
    pub label: &'static str,
}

impl BufferDesc {
    /// 校验。
    pub fn validate(&self) -> Result<(), GpuError> {
        if self.size == 0 {
            return Err(GpuError::InvalidDesc("缓冲区大小为 0".into()));
        }
        // uniform 缓冲在多数后端有 64 KB 上限（WebGPU 限制）。
        // 这里不硬卡——具体上限由后端报告。
        Ok(())
    }
}

/// 顶点属性格式。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VertexFormat {
    /// 3 个 f32。
    Float32x3,
    /// 2 个 f32。
    Float32x2,
    /// 4 个 f32。
    Float32x4,
}

impl VertexFormat {
    /// 字节数。
    pub fn size(&self) -> u64 {
        match self {
            VertexFormat::Float32x3 => 12,
            VertexFormat::Float32x2 => 8,
            VertexFormat::Float32x4 => 16,
        }
    }

    /// 分量数。
    pub fn components(&self) -> u32 {
        match self {
            VertexFormat::Float32x3 => 3,
            VertexFormat::Float32x2 => 2,
            VertexFormat::Float32x4 => 4,
        }
    }

    /// 转换为 WGSL 里的类型名（供着色器生成/校验用）。
    pub fn wgsl_type(&self) -> &'static str {
        match self {
            VertexFormat::Float32x3 => "vec3<f32>",
            VertexFormat::Float32x2 => "vec2<f32>",
            VertexFormat::Float32x4 => "vec4<f32>",
        }
    }
}

/// 顶点属性：位置 + 格式 + 在哪个 location。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VertexAttribute {
    /// 着色器里的 `@location(N)`。
    pub location: u32,
    /// 格式。
    pub format: VertexFormat,
    /// 相对顶点起始的字节偏移。
    pub offset: u64,
}

/// 顶点缓冲的步进方式（每顶点 / 每实例）。
///
/// 对应 Vulkan 的 `VkVertexInputBindingDescription.inputRate`
/// （`VertexInputState.h` 里的 `VkVertexInputBindingDescription`），
/// wgpu 里是 `VertexStepMode`。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VertexStepMode {
    /// 每顶点前进一次（默认）。
    #[default]
    Vertex,
    /// 每实例前进一次（GPU instancing）。
    Instance,
}

/// 顶点缓冲布局。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VertexLayout {
    /// 单个顶点/实例的字节数（步长）。
    pub stride: u64,
    /// 属性列表。
    pub attributes: Vec<VertexAttribute>,
    /// 步进方式（顶点 / 实例）。
    pub step_mode: VertexStepMode,
}

impl VertexLayout {
    /// **实例变换矩阵**的布局（GPU instancing）。
    ///
    /// 每个实例一个 **4×4 矩阵**（64 字节，4 个 Float32x4 属性）：
    /// - location 4/5/6/7 = 矩阵的第 0/1/2/3 列（列主序，与 glam 一致）
    /// - `step_mode = Instance`：每个实例前进一条（而不是每个顶点）
    ///
    /// 对应 VSG 的 `VSG_INSTANCE_TRANSLATION/ROTATION/SCALE`（三个
    /// 实例数组，location 7/8/9）——我们用**一个 4×4 矩阵**统一表达
    /// 「缩放 × 旋转 × 平移」。
    pub fn instance_matrix() -> VertexLayout {
        VertexLayout {
            stride: 64,
            attributes: vec![
                VertexAttribute {
                    location: 4,
                    format: VertexFormat::Float32x4,
                    offset: 0,
                },
                VertexAttribute {
                    location: 5,
                    format: VertexFormat::Float32x4,
                    offset: 16,
                },
                VertexAttribute {
                    location: 6,
                    format: VertexFormat::Float32x4,
                    offset: 32,
                },
                VertexAttribute {
                    location: 7,
                    format: VertexFormat::Float32x4,
                    offset: 48,
                },
            ],
            step_mode: VertexStepMode::Instance,
        }
    }
}

impl VertexLayout {
    /// 校验：偏移 + 大小不能超过步长。
    pub fn validate(&self) -> Result<(), GpuError> {
        if self.stride == 0 {
            return Err(GpuError::InvalidDesc("顶点步长为 0".into()));
        }
        for a in &self.attributes {
            let end = a.offset + a.format.size();
            if end > self.stride {
                return Err(GpuError::InvalidDesc(format!(
                    "属性 location={} 结束于 {} 字节，超过步长 {}",
                    a.location, end, self.stride
                )));
            }
        }
        Ok(())
    }
}

/// GPU 相关错误。
#[derive(Debug, thiserror::Error)]
pub enum GpuError {
    /// 描述非法。
    #[error("GPU 描述非法：{0}")]
    InvalidDesc(String),
    /// 后端不支持该能力。
    #[error("后端不支持：{0}")]
    Unsupported(String),
    /// 设备丢失。
    #[error("GPU 设备丢失：{0}")]
    DeviceLost(String),
    /// 着色器编译失败。
    #[error("着色器编译失败：{0}")]
    Shader(String),
}

/// 泛型顶点数据（供 `bytemuck` 上传）。
///
/// 各 crate 定义自己的具体顶点结构，只要满足 `Pod + Zeroable`。
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct RawVertex {
    /// 位置。
    pub position: [f32; 3],
    /// 法线。
    pub normal: [f32; 3],
    /// UV。
    pub uv: [f32; 2],
    /// **顶点色**（RGBA，0..1）。
    ///
    /// 用来给顶点单独上色——点云（pnts）每个点有 RGB(A)，
    /// 它不属于「材质」而是「几何数据」。
    ///
    /// 默认是白色 `[1, 1, 1, 1]`：与材质色**相乘**时不改变本色，
    /// 对没用顶点色的几何（地球、glTF 模型）无影响。
    ///
    /// 不放进 `Material` 的原因：材质是「整块几何共享」的，
    /// 而顶点色是**逐顶点**的——同一块点云的 512 个点颜色各不相同。
    pub color: [f32; 4],
}

impl RawVertex {
    /// 这个顶点的缓冲布局。
    pub fn layout() -> VertexLayout {
        VertexLayout {
            stride: std::mem::size_of::<Self>() as u64,
            step_mode: VertexStepMode::Vertex,
            attributes: vec![
                VertexAttribute {
                    location: 0,
                    format: VertexFormat::Float32x3,
                    offset: 0,
                },
                VertexAttribute {
                    location: 1,
                    format: VertexFormat::Float32x3,
                    offset: 12,
                },
                VertexAttribute {
                    location: 2,
                    format: VertexFormat::Float32x2,
                    offset: 24,
                },
                // 顶点色（RGBA）：偏移 32，16 字节。
                VertexAttribute {
                    location: 3,
                    format: VertexFormat::Float32x4,
                    offset: 32,
                },
            ],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **mip 层数必须与 WebGPU 规范一致**：`floor(log2(max))+1`。
    ///
    /// 算少了会缺 mip（远处闪烁），算多了创建纹理失败。
    #[test]
    fn mip层数正确() {
        assert_eq!(mip_level_count(1, 1), 1, "1×1 只有 1 层");
        assert_eq!(mip_level_count(2, 2), 2, "2×2 有 2 层");
        assert_eq!(mip_level_count(4, 4), 3);
        assert_eq!(mip_level_count(256, 256), 9, "256 应有 9 层（2^8 + 1）");
        assert_eq!(mip_level_count(1024, 1024), 11);
        // 非正方形取大的那边。
        assert_eq!(mip_level_count(8, 2), 4, "8×2 由宽决定");
        assert_eq!(mip_level_count(2, 8), 4);
        assert_eq!(mip_level_count(0, 0), 1, "退化输入不应 panic");
    }

    /// sRGB 判定。
    #[test]
    fn srgb判定() {
        assert!(TextureFormat::Rgba8UnormSrgb.is_srgb());
        assert!(TextureFormat::Bgra8UnormSrgb.is_srgb());
        assert!(!TextureFormat::Rgba8Unorm.is_srgb());
        assert!(!TextureFormat::Depth32Float.is_srgb());
    }

    /// 深度与颜色格式互斥。
    #[test]
    fn 深度格式不能作颜色目标() {
        assert!(!TextureFormat::Depth32Float.is_color_renderable());
        assert!(TextureFormat::Rgba8Unorm.is_color_renderable());
    }

    /// **深度格式标了 `render_target` 但没标 `depth_stencil` 必须报错。**
    ///
    /// 这是常见的配置错误：以为「渲染到深度」= 加 `render_target`，
    /// 结果后端拒绝，错误信息隐晦。
    #[test]
    fn 深度格式用途校验() {
        let bad = TextureDesc {
            width: 100,
            height: 100,
            format: TextureFormat::Depth32Float,
            usage: TextureUsage::render_target(),
            mip_levels: 1,
            label: "",
        };
        assert!(
            bad.validate().is_err(),
            "深度格式标 render_target 而不标 depth_stencil 应报错"
        );

        let good = TextureDesc {
            width: 100,
            height: 100,
            format: TextureFormat::Depth32Float,
            usage: TextureUsage::depth(),
            mip_levels: 1,
            label: "",
        };
        assert!(good.validate().is_ok());
    }

    /// 颜色格式标了 `depth_stencil` 必须报错。
    #[test]
    fn 颜色格式不能标深度用途() {
        let bad = TextureDesc {
            width: 10,
            height: 10,
            format: TextureFormat::Rgba8UnormSrgb,
            usage: TextureUsage::depth(),
            mip_levels: 1,
            label: "",
        };
        assert!(bad.validate().is_err(), "颜色格式标 depth_stencil 应报错");
    }

    /// 零尺寸纹理必须被拒绝（不同后端行为不一致，早拦早好）。
    #[test]
    fn 零尺寸纹理被拒() {
        let d = TextureDesc::sampled_2d(0, 10, TextureFormat::Rgba8UnormSrgb);
        assert!(d.validate().is_err());
        let d = TextureDesc::sampled_2d(10, 0, TextureFormat::Rgba8UnormSrgb);
        assert!(d.validate().is_err());
    }

    /// mip 层数超上限被拒。
    #[test]
    fn mip超上限被拒() {
        let mut d = TextureDesc::sampled_2d(4, 4, TextureFormat::Rgba8UnormSrgb);
        d.mip_levels = 99;
        assert!(d.validate().is_err(), "4×4 最多 3 层 mip");
        d.mip_levels = 0;
        assert!(d.validate().is_err(), "0 层 mip 非法");
    }

    /// `sampled_with_mips` 自动算出正确层数。
    #[test]
    fn 自动mip层数() {
        let d = TextureDesc::sampled_with_mips(256, 256, TextureFormat::Rgba8UnormSrgb);
        assert_eq!(d.mip_levels, 9);
        assert!(d.validate().is_ok());
    }

    /// 每级字节数。
    #[test]
    fn 每级字节数() {
        let d = TextureDesc::sampled_2d(256, 256, TextureFormat::Rgba8UnormSrgb);
        assert_eq!(d.bytes_per_level0(), 256 * 256 * 4);
        assert_eq!(bytes_per_pixel(TextureFormat::Depth32Float), 4);
    }

    /// `RawVertex` 的布局与 `mem::size_of` 一致。
    ///
    /// # 为什么必须有这条
    ///
    /// 顶点步长算错时：轻则属性错位（颜色跑到位置上），重则越界读。
    /// 而且**不同后端行为不同**——原生可能容忍，Web 严格拒绝。
    #[test]
    fn 顶点布局自洽() {
        let layout = RawVertex::layout();
        assert_eq!(
            layout.stride,
            std::mem::size_of::<RawVertex>() as u64,
            "步长必须等于结构体大小"
        );
        // 3+3+2 个 f32（position/normal/uv = 32 字节）+ **4 个 f32 顶点色**
        // （16 字节）= 48 字节。
        assert_eq!(layout.stride, 48, "3+3+2+4 个 f32 = 48 字节");
        layout.validate().expect("布局应合法");
        // 属性偏移与字段布局一致。
        assert_eq!(layout.attributes[0].offset, 0, "position 在 0");
        assert_eq!(layout.attributes[1].offset, 12, "normal 在 12");
        assert_eq!(layout.attributes[2].offset, 24, "uv 在 24");
        assert_eq!(layout.attributes[3].offset, 32, "color 在 32");
        assert_eq!(layout.attributes.len(), 4, "4 个属性（含顶点色）");
    }

    /// 属性越界的布局被拒。
    #[test]
    fn 越界属性被拒() {
        let bad = VertexLayout {
            stride: 16,
            attributes: vec![VertexAttribute {
                location: 0,
                format: VertexFormat::Float32x3,
                offset: 8, // 8 + 12 = 20 > 16
            }],
            step_mode: VertexStepMode::Vertex,
        };
        assert!(bad.validate().is_err(), "20 > 16 应被拒绝");
    }

    /// 零大小缓冲被拒。
    #[test]
    fn 零大小缓冲被拒() {
        let d = BufferDesc {
            size: 0,
            usage: BufferUsage::uniform(),
            label: "",
        };
        assert!(d.validate().is_err());
    }
}
