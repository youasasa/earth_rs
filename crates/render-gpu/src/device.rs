//! `Gpu` trait：后端无关的设备接口。
//!
//! # 设计原则
//!
//! 1. **只说"要什么"，不说"怎么做"**。方法参数一律是 [`crate::desc`] 里
//!    的描述结构，不出现任何 wgpu 类型。
//! 2. **资源用不透明句柄**。`Buffer` / `Texture` 是关联类型，具体是什么
//!    由实现决定（wgpu 后端就是它的 `Buffer`）。
//! 3. **所有可能失败的操作返回 `Result`**。GPU 操作会失败（显存不足、
//!    格式不支持、设备丢失），不允许 panic。
//!
//! # 为什么用 trait 而不是直接在 wgpu 上加一层函数
//!
//! 因为**将来可能会有第二个后端**。这不是假想的可能性：
//!
//! - Web 端 WebGPU 的严格性比原生高（`textureSampleLevel`、uniform 对齐），
//!   有些优化只能在后端里做
//! - Android 上 wgpu 的 Vulkan 后端有已知问题（v1 实测：SwiftShader 合成层
//!   不送交换链）
//! - 某些平台可能需要原生 Vulkan/Metal 才能做到零拷贝
//!
//! trait 的成本是一层虚调用，收益是**渲染逻辑（`render-core`）一份代码
//! 跑所有后端**。值。

use crate::desc::{BufferDesc, GpuError, TextureDesc, VertexAttribute, VertexFormat, VertexLayout};

/// 适配器信息：这台机器上有什么 GPU。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdapterInfo {
    /// 后端名字（"wgpu-vulkan" / "wgpu-metal" / "wgpu-webgpu"…）。
    pub backend: String,
    /// 显卡 / 芯片名。
    pub device: String,
    /// 单张纹理的最大边长。
    pub max_texture_size: u32,
    /// uniform 缓冲最大字节数。
    pub max_uniform_buffer_size: u64,
    /// **该设备支持的最高 MSAA 采样数**（1 = 不支持多重采样）。
    ///
    /// # 为什么必须运行时探测
    ///
    /// 4x MSAA 不是「有 GPU 就有」。实测环境差异：
    ///
    /// - 桌面独显（Vulkan/DX12）：通常 4 甚至 8
    /// - 浏览器 WebGPU：多数实现只到 4，部分移动端只到 **1**
    /// - 低端 Android / 软件渲染（SwiftShader）：**1**
    ///
    /// 写死 4 会在这些设备上创建纹理失败，症状是**整帧空白**。
    pub max_sample_count: u32,
}

/// GPU 设备。
///
/// 一个 `Gpu` 实例对应**一个逻辑设备**，所有资源都由它创建、由它销毁。
///
/// # 生命周期
///
/// 资源的释放由实现负责（wgpu 用 `Arc` 引用计数）。trait 不暴露
/// `destroy()`——那会强迫调用方管理生命周期，而这正是后端最擅长的事。
pub trait Gpu {
    /// 缓冲区句柄。
    type Buffer;
    /// 纹理句柄。
    type Texture;
    /// 纹理视图（采样/渲染时用）。
    type TextureView;
    /// 采样器。
    type Sampler;
    /// 渲染管线。
    type RenderPipeline;
    /// 绑定组（一组资源的集合）。
    type BindGroup;
    /// 命令编码器（录制绘制命令）。
    ///
    /// 注意是**编码器**而不是「已提交的命令缓冲」：渲染需要往里写
    /// render pass，所以必须能继续操作。
    type CommandEncoder;
    /// 交换链/表面（窗口贴图）。
    type Surface;

    /// 适配器信息。
    fn adapter_info(&self) -> &AdapterInfo;

    /// 创建缓冲区。
    fn create_buffer(&mut self, desc: &BufferDesc) -> Result<Self::Buffer, GpuError>;

    /// 写入缓冲区数据（`copy_dst` 用途）。
    ///
    /// `offset` 必须 4 字节对齐（后端普遍要求）。`data` 长度必须让
    /// `offset + len` 不超过缓冲大小。
    fn write_buffer(
        &mut self,
        buffer: &Self::Buffer,
        offset: u64,
        data: &[u8],
    ) -> Result<(), GpuError>;

    /// 创建纹理。
    fn create_texture(&mut self, desc: &TextureDesc) -> Result<Self::Texture, GpuError>;

    /// 从 CPU 上传一整个 mip 层。
    ///
    /// `data.len()` 必须等于 `bytes_per_pixel × width × height`（该层）。
    fn write_texture(
        &mut self,
        texture: &Self::Texture,
        mip_level: u32,
        width: u32,
        height: u32,
        data: &[u8],
    ) -> Result<(), GpuError>;

    /// 为纹理创建采样视图。
    fn create_view(&mut self, texture: &Self::Texture) -> Result<Self::TextureView, GpuError>;

    /// 创建渲染管线。
    fn create_render_pipeline(
        &mut self,
        desc: &RenderPipelineDesc,
    ) -> Result<Self::RenderPipeline, GpuError>;

    /// 开始录制一帧。
    ///
    /// 返回**可继续写入**的编码器（往里加 render pass / copy）。
    fn begin_frame(&mut self) -> Result<Self::CommandEncoder, GpuError>;

    /// 结束录制并提交。
    fn submit(&mut self, encoder: Self::CommandEncoder) -> Result<(), GpuError>;
}

/// 渲染管线描述。
///
/// 一个管线 = 顶点布局 + 着色器 + 目标格式 + 深度状态 + 图元状态。
#[derive(Debug, Clone)]
pub struct RenderPipelineDesc {
    /// 调试名。
    pub label: &'static str,
    /// WGSL 源码。
    pub shader: String,
    /// 顶点着色器入口名。
    pub vs_entry: String,
    /// 片元着色器入口名。
    pub fs_entry: String,
    /// 顶点布局。
    pub vertex_layout: VertexLayout,
    /// **实例布局**（可选，GPU instancing）。
    ///
    /// 对应 VSG 的 `VSG_INSTANCE_TRANSLATION/ROTATION/SCALE` 顶点属性
    /// （instance 步进）。`Some` 时管线多了第二个 vertex buffer
    /// （binding 1，`step_mode: Instance`）——**每次 draw 必须绑它**。
    pub instance_layout: Option<VertexLayout>,
    /// 颜色目标格式。
    pub color_format: crate::desc::TextureFormat,
    /// 深度状态。
    pub depth: DepthState,
    /// 图元类型。
    pub topology: PrimitiveTopology,
    /// 光栅化状态。
    pub cull: CullMode,
}

impl RenderPipelineDesc {
    /// 校验。
    pub fn validate(&self) -> Result<(), GpuError> {
        self.vertex_layout.validate()?;
        if self.shader.trim().is_empty() {
            return Err(GpuError::InvalidDesc("着色器源码为空".into()));
        }
        if self.vs_entry.is_empty() || self.fs_entry.is_empty() {
            return Err(GpuError::InvalidDesc("着色器入口名为空".into()));
        }
        if self.color_format.is_depth() {
            return Err(GpuError::InvalidDesc(format!(
                "颜色目标格式 {:?} 是深度格式",
                self.color_format
            )));
        }
        if self.depth.enabled && !self.depth.format.is_depth() {
            return Err(GpuError::InvalidDesc(format!(
                "深度已启用但格式 {:?} 不是深度格式",
                self.depth.format
            )));
        }
        Ok(())
    }

    /// **源码扫描：查裸 `textureSample(`。**
    ///
    /// 见 [`DepthState`] 上方关于 WebGPU 严格性的说明。这里只查不报错，
    /// 由调用方决定（通常 `render-core` 会在测试里断言）。
    pub fn has_implicit_texture_sample(&self) -> bool {
        self.shader
            .lines()
            .any(|l| !l.trim_start().starts_with("//") && l.contains("textureSample("))
    }
}

/// 深度状态。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DepthState {
    /// 是否启用深度测试。
    pub enabled: bool,
    /// 是否写深度。
    pub write: bool,
    /// 比较函数。
    pub compare: CompareFunction,
    /// 深度格式。
    pub format: crate::desc::TextureFormat,
}

/// 比较函数。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompareFunction {
    /// 小于。
    Less,
    /// 小于等于。
    LessEqual,
    /// 大于。
    Greater,
    /// 大于等于。
    GreaterEqual,
    /// 总通过。
    Always,
    /// 总失败。
    Never,
}

impl DepthState {
    /// **Reverse-Z 的标准配置**。
    ///
    /// # 三件套缺一不可
    ///
    /// 1. 清屏深度 = **0.0**（不是 1.0）
    /// 2. 比较函数 = **`Greater`**（不是 `Less`）
    /// 3. 深度范围 0..1（WebGPU 固定，无需设置）
    ///
    /// 换掉任何一个，画面要么全黑要么深度完全错乱，且**不报任何错**。
    /// v1 实测踩过。
    ///
    /// # 为什么用 Reverse-Z
    ///
    /// 浮点精度在 0 附近最密。把「远处」映射到 0（而不是 1），近处细节
    /// 保留更多有效位，解决「几万米外闪烁/z-fighting」。
    pub fn reverse_z() -> Self {
        Self {
            enabled: true,
            write: true,
            compare: CompareFunction::Greater,
            format: crate::desc::TextureFormat::Depth32Float,
        }
    }

    /// 不用深度。
    pub fn disabled() -> Self {
        Self {
            enabled: false,
            write: false,
            compare: CompareFunction::Always,
            format: crate::desc::TextureFormat::Depth32Float,
        }
    }

    /// **清屏时应该写入的深度值**。
    ///
    /// Reverse-Z 下是 **0.0**，普通 Z 下是 1.0。
    pub fn clear_value(&self) -> f32 {
        match self.compare {
            // Reverse-Z：远处 = 0，近处 = 1；清屏填最远。
            CompareFunction::Greater | CompareFunction::GreaterEqual => 0.0,
            _ => 1.0,
        }
    }
}

/// 图元类型。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrimitiveTopology {
    /// 三角形列表。
    TriangleList,
    /// 三角形带。
    TriangleStrip,
    /// 线列表。
    LineList,
    /// 线带。
    LineStrip,
    /// 点。
    PointList,
}

/// 面剔除。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CullMode {
    /// 不剔除。
    None,
    /// 剔除背面。
    Back,
    /// 剔除正面。
    Front,
}

/// 便捷：从 f32 数组构造 `VertexAttribute`。
pub fn attr(location: u32, format: VertexFormat, offset: u64) -> VertexAttribute {
    VertexAttribute {
        location,
        format,
        offset,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::desc::{TextureFormat, VertexAttribute, VertexStepMode};

    fn simple_layout() -> VertexLayout {
        VertexLayout {
            stride: 32,
            attributes: vec![
                attr(0, VertexFormat::Float32x3, 0),
                attr(1, VertexFormat::Float32x3, 12),
                attr(2, VertexFormat::Float32x2, 24),
            ],
            step_mode: VertexStepMode::Vertex,
        }
    }

    fn simple_pipeline() -> RenderPipelineDesc {
        RenderPipelineDesc {
            label: "test",
            shader:
                "@vertex fn vs_main() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }"
                    .into(),
            vs_entry: "vs_main".into(),
            fs_entry: "fs_main".into(),
            vertex_layout: simple_layout(),
            instance_layout: None,
            color_format: TextureFormat::Bgra8UnormSrgb,
            depth: DepthState::reverse_z(),
            topology: PrimitiveTopology::TriangleList,
            cull: CullMode::Back,
        }
    }

    /// **Reverse-Z 清屏值必须是 0.0。**
    ///
    /// 清成 1.0 的话，`Greater` 比较下「所有片元都不通过」，画面全空，
    /// 而且**不报错**。这是 v1 实测踩过的坑。
    #[test]
    fn reverse_z清屏值是0() {
        let d = DepthState::reverse_z();
        assert_eq!(d.clear_value(), 0.0, "Reverse-Z 清屏深度必须是 0.0");
        assert_eq!(d.compare, CompareFunction::Greater, "必须用 Greater");
        assert!(d.enabled && d.write);
    }

    /// 普通 Z 的清屏值是 1.0（对照）。
    #[test]
    fn 普通z清屏值是1() {
        let d = DepthState {
            enabled: true,
            write: true,
            compare: CompareFunction::Less,
            format: TextureFormat::Depth32Float,
        };
        assert_eq!(d.clear_value(), 1.0);
    }

    /// 合法管线通过校验。
    #[test]
    fn 合法管线通过() {
        simple_pipeline().validate().expect("应合法");
    }

    /// 空着色器被拒。
    #[test]
    fn 空着色器被拒() {
        let mut p = simple_pipeline();
        p.shader = "   \n ".into();
        assert!(p.validate().is_err());
    }

    /// **颜色目标不能是深度格式**。
    ///
    /// 配置错了后端会拒绝，但错误信息往往只说「格式不匹配」，
    /// 很难定位到「我把深度格式当颜色目标了」。
    #[test]
    fn 颜色目标不能是深度格式() {
        let mut p = simple_pipeline();
        p.color_format = TextureFormat::Depth32Float;
        let err = p.validate().unwrap_err();
        assert!(
            err.to_string().contains("深度格式"),
            "错误信息应说清楚，实际 {err}"
        );
    }

    /// 启用深度但格式不是深度格式 → 报错。
    #[test]
    fn 深度格式必须匹配() {
        let mut p = simple_pipeline();
        p.depth.format = TextureFormat::Rgba8UnormSrgb;
        assert!(p.validate().is_err());
    }

    /// 关闭深度时不校验格式。
    #[test]
    fn 关闭深度不校验格式() {
        let mut p = simple_pipeline();
        p.depth = DepthState::disabled();
        p.depth.format = TextureFormat::Rgba8Unorm;
        assert!(p.validate().is_ok(), "深度关闭时格式无关");
    }

    /// **能识别裸 `textureSample(`（WebGPU 严格性问题）。**
    ///
    /// 这条对应 v1 最贵的坑之一：原生跑得通、Web 全黑。防线必须包含
    /// 「源码扫描」——实测 naga 31 不拦这种写法。
    #[test]
    fn 识别裸texturesample() {
        let mut p = simple_pipeline();
        p.shader = "@fragment fn fs() -> vec4<f32> { return textureSample(t, s, uv); }".into();
        assert!(p.has_implicit_texture_sample(), "应识别出裸 textureSample");

        p.shader =
            "@fragment fn fs() -> vec4<f32> { return textureSampleLevel(t, s, uv, 0.0); }".into();
        assert!(
            !p.has_implicit_texture_sample(),
            "textureSampleLevel 不应被误报（它不含 textureSample( 子串）"
        );
    }

    /// 注释里的 `textureSample(` 不算。
    #[test]
    fn 注释里的不算() {
        let mut p = simple_pipeline();
        p.shader =
            "// 不要用 textureSample(t, s, uv)\n@vertex fn vs_main() -> vec4<f32> { return vec4<f32>(); }"
                .into();
        assert!(!p.has_implicit_texture_sample(), "注释行应被跳过");
    }

    /// 管线描述里的标签不影响校验。
    #[test]
    fn 空标签可以接受() {
        let mut p = simple_pipeline();
        p.label = "";
        assert!(p.validate().is_ok(), "标签只是调试用");
    }

    /// `attr` 便捷函数字段正确。
    #[test]
    fn attr便捷函数() {
        let a = attr(3, VertexFormat::Float32x4, 16);
        assert_eq!(
            a,
            VertexAttribute {
                location: 3,
                format: VertexFormat::Float32x4,
                offset: 16
            }
        );
    }
}
