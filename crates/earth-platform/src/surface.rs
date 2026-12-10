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

/// 从设备支持的格式列表中挑出管线要求的那个。
///
/// 纯函数，可在无 GPU 环境下测试。
pub fn choose_surface_format(
    available: &[wgpu::TextureFormat],
) -> Result<wgpu::TextureFormat, PlatformError> {
    if available.is_empty() {
        return Err(PlatformError::NoCompatibleFormat);
    }
    if !available.contains(&COLOR_FORMAT) {
        return Err(PlatformError::UnsupportedSurfaceFormat(COLOR_FORMAT));
    }
    Ok(COLOR_FORMAT)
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

    #[test]
    fn 只接受管线要求的格式() {
        assert!(choose_surface_format(&[]).is_err());
        assert!(matches!(
            choose_surface_format(&[wgpu::TextureFormat::Rgba8UnormSrgb]),
            Err(PlatformError::UnsupportedSurfaceFormat(_))
        ));
        let f =
            choose_surface_format(&[wgpu::TextureFormat::Rgba8UnormSrgb, COLOR_FORMAT]).unwrap();
        assert_eq!(f, COLOR_FORMAT);
        assert_eq!(f, wgpu::TextureFormat::Bgra8UnormSrgb);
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
