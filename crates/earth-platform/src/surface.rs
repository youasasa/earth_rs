//! Surface 配置：把窗口与 GPU 管线对齐。
//!
//! # 最容易踩的坑：颜色格式
//!
//! `wgpu::RenderPipeline` 创建时绑定了固定的 color attachment 格式。
//! 若窗口 Surface 配成另一种格式（例如 Linux 上常见的 `Rgba8UnormSrgb`，
//! 而管线是 `Bgra8UnormSrgb`），第一次绘制就会验证失败或颜色错乱。
//!
//! 因此这里**不**用 `caps.formats[0]`（wgpu 的「首选」），
//! 而是强制选 [`earth_renderer::globe::COLOR_FORMAT`]，
//! 并在设备不支持时明确报错。两处共用同一个常量，避免各自硬编码后漂移。
//!
//! # Reverse-Z 与 Surface 无关
//!
//! 深度约定由 `GlobeRenderer` 自己创建的深度附件决定，
//! Surface 只提供颜色附件，所以窗口渲染与离屏渲染用的是同一套深度设置。
//! 这也是「离屏出图正确 = 窗口出图正确」的保证。

use earth_renderer::RenderContext;
use earth_renderer::globe::COLOR_FORMAT;

use crate::PlatformError;

/// Surface 配置选项。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SurfaceOptions {
    /// 是否启用垂直同步。
    pub vsync: bool,
    /// 期望的最大帧延迟（frames in flight）。
    pub max_frame_latency: u32,
}

impl SurfaceOptions {
    /// 由窗口配置生成。
    pub fn from_window(config: &crate::WindowConfig) -> Self {
        Self {
            vsync: config.vsync,
            max_frame_latency: 2,
        }
    }
}

impl Default for SurfaceOptions {
    fn default() -> Self {
        Self {
            vsync: true,
            max_frame_latency: 2,
        }
    }
}

/// 一次 Surface 配置的快照，用于诊断与 resize 比对。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SurfaceInfo {
    /// 颜色格式。
    pub format: wgpu::TextureFormat,
    /// 宽（物理像素）。
    pub width: u32,
    /// 高（物理像素）。
    pub height: u32,
    /// 呈现模式。
    pub present_mode: wgpu::PresentMode,
    /// Alpha 合成模式。
    pub alpha_mode: wgpu::CompositeAlphaMode,
}

/// 从设备支持的格式列表中挑出一个可用的颜色格式。
///
/// # 选择顺序
///
/// 1. [`COLOR_FORMAT`]（`Bgra8UnormSrgb`）—— 首选，Gamma 正确；
/// 2. 其他任何 `*Srgb` 格式 —— 颜色空间语义一致，只是通道顺序/位深不同；
/// 3. `Bgra8Unorm` / `Rgba8Unorm` —— **没有 sRGB 编码**，WebGPU 在部分
///    浏览器/显卡组合上只提供这些；
/// 4. 其余任意格式（例如只有 `Rgba16Float` 的 HDR 环境）。
///
/// # 为什么第 3、4 步必须存在
///
/// 早期版本在缺少 sRGB 格式时直接报错退回。实测某些浏览器的
/// `getCapabilities().formats` 是 `[Bgra8Unorm, Rgba8Unorm, Rgba16Float]`，
/// 一个 sRGB 都没有 —— 直接报错等于「这类机器永远打不开页面」。
/// 格式不理想（线性空间直写会让画面偏暗）远好于完全画不出来，
/// 所以这里降级而不是拒绝。调用方负责根据是否 sRGB 做必要的补偿。
///
/// 纯函数，可在无 GPU 环境下测试。
pub fn choose_surface_format(
    available: &[wgpu::TextureFormat],
) -> Result<wgpu::TextureFormat, PlatformError> {
    if available.is_empty() {
        return Err(PlatformError::NoCompatibleFormat);
    }
    if available.contains(&COLOR_FORMAT) {
        return Ok(COLOR_FORMAT);
    }
    // 其他 sRGB 格式：颜色语义与首选一致。
    if let Some(&f) = available
        .iter()
        .find(|f| earth_renderer::globe::format_is_srgb(**f))
    {
        return Ok(f);
    }
    // 8 位非 sRGB：最常见的降级目标，通道顺序要么 BGRA 要么 RGBA。
    for want in [
        wgpu::TextureFormat::Bgra8Unorm,
        wgpu::TextureFormat::Rgba8Unorm,
    ] {
        if available.contains(&want) {
            return Ok(want);
        }
    }
    // 只剩 HDR / 其他格式（例如仅 Rgba16Float）。
    Ok(available[0])
}

/// 选择呈现模式。
///
/// `Fifo` 是唯一被所有后端保证支持的模式，因此 vsync 关闭时也只在
/// 设备明确支持 `Immediate` / `Mailbox` 时才切换，否则退回 `Fifo`，
/// 不会因为请求了不支持的模式而崩溃。
pub fn choose_present_mode(available: &[wgpu::PresentMode], vsync: bool) -> wgpu::PresentMode {
    if vsync {
        return wgpu::PresentMode::Fifo;
    }
    available
        .iter()
        .copied()
        .find(|m| matches!(m, wgpu::PresentMode::Immediate | wgpu::PresentMode::Mailbox))
        .unwrap_or(wgpu::PresentMode::Fifo)
}

/// 选择合成 alpha 模式。
///
/// # 为什么必须显式指定
///
/// 不指定时走 `CompositeAlphaMode::Auto`，由后端挑一个。**Android 上
/// 很多驱动（含模拟器的 SwiftShader）会挑 `Premultiplied`**——而我们的
/// 着色器输出 `alpha = 1.0`，预乘模式下看起来没问题，但合成器仍按
/// 「带 alpha 的层」处理，部分组合下整层被判为透明，结果是**全黑画面
/// 却稳定 60 fps**。这类问题没有任何报错，日志也完全正常。
///
/// 引擎从不做透明合成（地球总是填满整个视口），所以直接要 `Opaque`。
/// 设备不提供 `Opaque` 时退回能力列表的第一个，而不是报错——总比打不开
/// 强，而且那种设备本来就很少。
pub fn choose_alpha_mode(available: &[wgpu::CompositeAlphaMode]) -> wgpu::CompositeAlphaMode {
    if available.contains(&wgpu::CompositeAlphaMode::Opaque) {
        return wgpu::CompositeAlphaMode::Opaque;
    }
    // 能力列表里**没有** `Opaque` 时，只能用列出来的那个。
    //
    // 实测：Android 模拟器（goldfish Vulkan）只给 `Inherit`。若硬要
    // `Opaque`，`surface.configure` 不报错但实际没配成功，随后
    // `get_current_texture` 直接 panic：
    //   "Surface is not configured for presentation"
    // 所以这里必须回退，不能「引擎从不透明合成所以要 Opaque」想当然。
    available
        .first()
        .copied()
        .unwrap_or(wgpu::CompositeAlphaMode::Auto)
}

/// 校验 Surface 尺寸（纯函数，便于无 GPU 测试）。
pub fn validate_surface_size(width: u32, height: u32) -> Result<(), PlatformError> {
    if width == 0 || height == 0 {
        return Err(PlatformError::ZeroSurfaceSize(width, height));
    }
    Ok(())
}

/// 配置 Surface 并上传网格。
///
/// 用 `get_default_config` 拿一份合法默认配置，再覆盖我们关心的三个字段
/// （格式、呈现模式、帧延迟）。这样 wgpu 升级时新增的字段
/// （例如 `color_space`）由上游默认值处理，不会因逐字段手写而漏填。
pub fn configure_surface(
    ctx: &RenderContext,
    surface: &wgpu::Surface<'_>,
    width: u32,
    height: u32,
    options: SurfaceOptions,
) -> Result<SurfaceInfo, PlatformError> {
    validate_surface_size(width, height)?;
    let caps = surface.get_capabilities(ctx.adapter());
    let format = choose_surface_format(&caps.formats)?;
    let present_mode = choose_present_mode(&caps.present_modes, options.vsync);

    let mut config = surface
        .get_default_config(ctx.adapter(), width, height)
        .ok_or(PlatformError::NoCompatibleFormat)?;
    config.format = format;
    config.present_mode = present_mode;
    config.desired_maximum_frame_latency = options.max_frame_latency.max(1);
    // 显式指定合成方式，不留给 `Auto`：见 `choose_alpha_mode` 的说明。
    config.alpha_mode = choose_alpha_mode(&caps.alpha_modes);
    surface.configure(ctx.device(), &config);

    Ok(SurfaceInfo {
        format: config.format,
        width: config.width,
        height: config.height,
        present_mode: config.present_mode,
        alpha_mode: config.alpha_mode,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 必须主动要 `Opaque`，不能把选择留给后端。
    ///
    /// Android 上 `Auto` 常落到 `Premultiplied`，表现为**全黑画面但
    /// 稳定 60 fps**，且没有任何报错。这条测试是那个 bug 的回归锚点：
    /// 一旦有人把 `alpha_mode` 那行删掉，这里会因为「构造配置的逻辑
    /// 不再显式指定」而失去保护——所以同时验证「能力列表含 Opaque 时
    /// 一定选它」。
    #[test]
    fn 合成模式优先opaque() {
        use wgpu::CompositeAlphaMode as M;
        // 模拟器 SwiftShader 的典型能力列表：只有带 alpha 的模式。
        assert_eq!(
            choose_alpha_mode(&[M::PreMultiplied, M::PostMultiplied]),
            M::PreMultiplied
        );
        // 有 Opaque 时必须选它，即使排在后面。
        assert_eq!(
            choose_alpha_mode(&[M::PreMultiplied, M::Opaque, M::Auto]),
            M::Opaque
        );
        // 空列表（不该发生）不能 panic。
        assert_eq!(choose_alpha_mode(&[]), M::Auto);
    }

    #[test]
    fn 优先选srgb格式() {
        assert!(choose_surface_format(&[]).is_err());
        // 首选格式在场时一定选它。
        let f =
            choose_surface_format(&[wgpu::TextureFormat::Rgba8UnormSrgb, COLOR_FORMAT]).unwrap();
        assert_eq!(f, COLOR_FORMAT);
        assert_eq!(f, wgpu::TextureFormat::Bgra8UnormSrgb);
        // 首选不在，但有别的 sRGB：选它，而不是报错。
        assert_eq!(
            choose_surface_format(&[wgpu::TextureFormat::Rgba8UnormSrgb]).unwrap(),
            wgpu::TextureFormat::Rgba8UnormSrgb
        );
    }

    #[test]
    fn 没有srgb格式时降级而不是报错() {
        // 实测的浏览器组合：一个 sRGB 都没有。早期版本在这里直接 Err，
        // 等于「这类机器永远打不开页面」。
        let browser = [
            wgpu::TextureFormat::Bgra8Unorm,
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureFormat::Rgba16Float,
        ];
        let f = choose_surface_format(&browser).expect("必须降级成功");
        assert_eq!(f, wgpu::TextureFormat::Bgra8Unorm);
        assert!(!earth_renderer::globe::format_is_srgb(f));
    }

    #[test]
    fn 只剩hdr格式时也给出可用结果() {
        let f = choose_surface_format(&[wgpu::TextureFormat::Rgba16Float]).unwrap();
        assert_eq!(f, wgpu::TextureFormat::Rgba16Float);
    }

    #[test]
    fn vsync恒用fifo() {
        assert_eq!(
            choose_present_mode(&[wgpu::PresentMode::Immediate], true),
            wgpu::PresentMode::Fifo
        );
    }

    #[test]
    fn 关闭vsync只在支持时切换() {
        assert_eq!(
            choose_present_mode(
                &[wgpu::PresentMode::Fifo, wgpu::PresentMode::Mailbox],
                false
            ),
            wgpu::PresentMode::Mailbox
        );
        assert_eq!(
            choose_present_mode(&[wgpu::PresentMode::Fifo], false),
            wgpu::PresentMode::Fifo,
            "不支持时应安全退回 Fifo"
        );
        assert_eq!(choose_present_mode(&[], false), wgpu::PresentMode::Fifo);
    }

    #[test]
    fn 选项来自窗口配置() {
        let mut c = crate::WindowConfig::desktop();
        c.vsync = false;
        let o = SurfaceOptions::from_window(&c);
        assert!(!o.vsync);
        assert_eq!(o.max_frame_latency, 2);
    }

    #[test]
    fn 零尺寸被拒绝() {
        assert!(matches!(
            validate_surface_size(0, 100),
            Err(PlatformError::ZeroSurfaceSize(0, 100))
        ));
        assert!(validate_surface_size(100, 0).is_err());
        assert!(validate_surface_size(800, 600).is_ok());
    }
}
