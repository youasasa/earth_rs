//! # earth-platform
//!
//! 平台适配：**窗口、Surface、任务执行器**。
//!
//! # 边界
//!
//! 这一层把「操作系统怎么开窗口、怎么呈现」挡在外面。
//! 上层（`Engine` / viewer）只认 [`WindowConfig`]、[`AppEvent`]、
//! [`TaskExecutor`] 和 [`run_window`]，不需要写任何 `#[cfg(target_os)]`。
//!
//! ```text
//! winit 事件 ──► native::WindowApp ──► Engine::update() ──► FrameState
//!                     │                                       │
//!                     └──► Surface::get_current_texture() ◄────┘
//!                                      │
//!                          RenderSession::render_to_view
//!                                      │
//!                             Queue::present
//! ```
//!
//! # 安全性：全项目零 unsafe 在这里最关键
//!
//! 窗口与 GPU 的交界处是 `unsafe` 最容易冒出来的地方。本项目采用
//! `Arc<winit::window::Window>` → `Instance::create_surface` 的安全路径：
//! wgpu 把 `Arc` 存进 `Surface::_handle_source`，Surface 因此拥有
//! `'static` 生命周期，**无需 `create_surface_unsafe`**。
//!
//! 全 crate 继承 `unsafe_code = "deny"`，所有公开接口都是安全的。
//! 窗口初始化失败通过 [`PlatformError`] 返回，不会 panic。
//!
//! # 平台状态
//!
//! | 平台 | 状态 |
//! |---|---|
//! | Windows / macOS / X11 | ✅ 原生窗口 |
//! | Wayland | ⚠️ 需要 display handle，尚未接入 |
//! | Web (WASM + WebGPU) | ⬜ 仅保证类型检查通过，运行入口待接入 |
//! | Android | ⬜ 待接入 |
//!
//! # 模块
//!
//! | 模块 | 职责 |
//! |---|---|
//! | [`window`] | 窗口配置与平台无关事件、输入换算 |
//! | [`surface`] | Surface 格式/呈现模式选择与配置 |
//! | [`executor`] | 任务执行器 trait 与内联/线程实现 |
//! | [`tiles`] | 在线影像瓦片磁盘缓存与 `TileDataSource` 实现 |
//! | [`native`]（仅非 wasm） | winit 事件循环与窗口渲染 |
//! | [`web`]（仅 wasm） | Web 后端状态占位 |

pub mod executor;
pub mod surface;
pub mod tile_fetch;
pub mod tiles;
pub mod window;

/// Android 运行后端（只在 `target_os = "android"` 下编译）。
#[cfg(target_os = "android")]
pub mod android;
pub mod delivered_content;
pub mod delivered_source;
#[cfg(not(target_arch = "wasm32"))]
pub mod native;
#[cfg(target_os = "android")]
pub use android::run_android_window;
#[cfg(target_arch = "wasm32")]
pub mod web;
#[cfg(target_arch = "wasm32")]
pub mod web_log;

pub use executor::{InlineExecutor, Task, TaskExecutor, ThreadExecutor};
pub use surface::{
    SurfaceInfo, SurfaceOptions, choose_present_mode, choose_surface_format, configure_surface,
    validate_surface_size,
};
#[cfg(not(target_arch = "wasm32"))]
pub use tile_fetch::HttpsTransport;
pub use tile_fetch::{
    DefaultTransport, FetchJob, FetchResult, FetcherConfig, HttpUrl, LoopbackTransport,
    TcpHttpTransport, TileFetcher, Transport, TransportError,
};
pub use tiles::{DiskMosaicTileSource, DiskTileCache, POLAR_ICE};
pub use window::{
    AppEvent, DRAG_ROTATION_PER_PIXEL, WindowConfig, ZOOM_BASE, drag_deltas, drag_to_rotation,
    orbit_deltas, pan_deltas, scroll_to_zoom_factor, surface_rad_per_pixel,
};

use earth_engine::{EngineConfig, EngineError};
use earth_renderer::RenderError;
use thiserror::Error;

/// 平台种类。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PlatformKind {
    /// Windows 桌面。
    Windows,
    /// Linux 桌面（X11 / Wayland）。
    Linux,
    /// macOS 桌面。
    Macos,
    /// Web（WASM）。
    Web,
    /// Android。
    Android,
    /// 其它 / 未识别。
    Unknown,
}

impl PlatformKind {
    /// 当前编译目标对应的平台。
    pub fn current() -> Self {
        if cfg!(target_arch = "wasm32") {
            Self::Web
        } else if cfg!(target_os = "windows") {
            Self::Windows
        } else if cfg!(target_os = "macos") {
            Self::Macos
        } else if cfg!(target_os = "android") {
            Self::Android
        } else if cfg!(target_os = "linux") {
            Self::Linux
        } else {
            Self::Unknown
        }
    }

    /// 可读名称。
    pub fn label(self) -> &'static str {
        match self {
            Self::Windows => "windows",
            Self::Linux => "linux",
            Self::Macos => "macos",
            Self::Web => "web",
            Self::Android => "android",
            Self::Unknown => "unknown",
        }
    }

    /// 该平台是否提供原生窗口后端。
    pub fn supports_native_window(self) -> bool {
        matches!(self, Self::Windows | Self::Linux | Self::Macos)
    }

    /// 是否为 Web。
    pub fn is_web(self) -> bool {
        matches!(self, Self::Web)
    }
}

/// 当前平台信息。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Platform {
    kind: PlatformKind,
}

impl Platform {
    /// 探测当前平台。
    pub fn current() -> Self {
        Self {
            kind: PlatformKind::current(),
        }
    }

    /// 平台种类。
    pub fn kind(self) -> PlatformKind {
        self.kind
    }

    /// 是否 Web。
    pub fn is_web(self) -> bool {
        self.kind.is_web()
    }

    /// 是否支持原生窗口。
    pub fn supports_native_window(self) -> bool {
        self.kind.supports_native_window()
    }
}

/// 启动窗口应用（阻塞直到窗口关闭）。
///
/// 在 Web 目标上返回 [`PlatformError::WebBackendNotReady`]，
/// 保证 API 在所有平台一致，而不是让函数消失。
#[cfg(not(target_arch = "wasm32"))]
pub fn run_window(
    config: WindowConfig,
    engine_config: EngineConfig,
    source: Option<std::sync::Arc<dyn earth_engine::TileDataSource>>,
) -> Result<(), PlatformError> {
    native::run_window(config, engine_config, source)
}

/// Web 目标上的窗口入口。
///
/// 与原生不同，Web 没有「同步启动窗口」这回事：GPU 初始化是异步的，
/// 帧循环由 `requestAnimationFrame` 驱动，两者都不能塞进一个同步函数。
/// 所以这里返回 [`PlatformError::WebBackendNotReady`] 并带上指引，
/// 真正的启动在 `earth-viewer` 的 wasm 入口（`start()`）。
///
/// `web` 模块本身是**完整可用**的（canvas / 异步 GPU / fetch），
/// 只是入口签名不同——这是 WebGPU 编程模型的要求，不是功能缺口。
#[cfg(target_arch = "wasm32")]
pub fn run_window(
    _config: WindowConfig,
    _engine_config: EngineConfig,
    _source: Option<std::sync::Arc<dyn earth_engine::TileDataSource>>,
) -> Result<(), PlatformError> {
    let _ = &web::status;
    Err(PlatformError::WebBackendNotReady)
}

/// 平台层错误。
#[derive(Debug, Error)]
pub enum PlatformError {
    /// 窗口配置非法。
    #[error("窗口配置非法：{0}")]
    InvalidWindowConfig(String),

    /// 事件循环创建 / 运行失败。
    #[error("事件循环错误：{0}")]
    EventLoop(String),

    /// 窗口创建失败。
    #[error("窗口创建失败：{0}")]
    WindowCreation(String),

    /// Surface 创建失败（来自渲染层，含初始化阶段信息）。
    #[error("Surface 创建失败：{0}")]
    Surface(#[from] RenderError),

    /// 引擎装配或一帧更新失败。
    #[error("引擎错误：{0}")]
    Engine(#[from] EngineError),

    /// Surface 尺寸为零。
    #[error("Surface 尺寸为零：{0}×{1}")]
    ZeroSurfaceSize(u32, u32),

    /// 设备没有提供任何可用的 Surface 颜色格式。
    #[error("设备没有提供可用的 Surface 颜色格式")]
    NoCompatibleFormat,

    /// Surface 不支持渲染管线要求的格式。
    #[error("Surface 不支持渲染管线要求的颜色格式 {0:?}")]
    UnsupportedSurfaceFormat(wgpu::TextureFormat),

    /// Surface 已丢失，需要重建。
    #[error("Surface 已丢失，需要重建设备或重新创建 Surface")]
    SurfaceLost,

    /// Web 后端尚未接入。
    #[error("Web 后端尚未接入：需要 wasm-bindgen 入口与异步 GPU 初始化")]
    WebBackendNotReady,

    /// 任务投递失败。
    #[error("任务投递失败：{0}")]
    Executor(String),

    /// 瓦片缓存 I/O 失败。
    #[error("瓦片缓存 I/O 失败：{0}")]
    TileIo(String),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn 平台探测与编译目标一致() {
        let k = PlatformKind::current();
        assert!(!k.label().is_empty());
        #[cfg(target_arch = "wasm32")]
        assert_eq!(k, PlatformKind::Web);
        #[cfg(target_os = "windows")]
        assert_eq!(k, PlatformKind::Windows);
        #[cfg(target_os = "linux")]
        assert_eq!(k, PlatformKind::Linux);
        #[cfg(target_os = "macos")]
        assert_eq!(k, PlatformKind::Macos);
    }

    #[test]
    fn web平台没有原生窗口() {
        assert!(!PlatformKind::Web.supports_native_window());
        assert!(PlatformKind::Web.is_web());
        assert!(!PlatformKind::Windows.is_web());
        assert!(PlatformKind::Windows.supports_native_window());
    }

    #[test]
    fn 平台包装器一致() {
        let p = Platform::current();
        assert_eq!(p.kind(), PlatformKind::current());
        assert_eq!(p.is_web(), p.kind().is_web());
        assert_eq!(
            p.supports_native_window(),
            p.kind().supports_native_window()
        );
    }

    #[test]
    fn 错误都能显示() {
        let errors = [
            PlatformError::InvalidWindowConfig("尺寸为零".into()),
            PlatformError::EventLoop("初始化失败".into()),
            PlatformError::WindowCreation("无显示器".into()),
            PlatformError::ZeroSurfaceSize(0, 100),
            PlatformError::NoCompatibleFormat,
            PlatformError::UnsupportedSurfaceFormat(wgpu::TextureFormat::Bgra8UnormSrgb),
            PlatformError::SurfaceLost,
            PlatformError::WebBackendNotReady,
            PlatformError::Executor("线程池已满".into()),
        ];
        for e in &errors {
            assert!(!e.to_string().is_empty());
        }
        assert!(errors[5].to_string().contains("Bgra8UnormSrgb"));
    }

    #[cfg(target_arch = "wasm32")]
    #[test]
    fn web上没有同步窗口入口() {
        // Web 的启动是异步的（GPU 初始化 + rAF 循环），同步入口只能报错。
        // 但 `web` 模块自身必须可用——用 `status()` 是否有内容来验证。
        let r = run_window(WindowConfig::desktop(), EngineConfig::desktop(), None);
        assert!(matches!(r, Err(PlatformError::WebBackendNotReady)));
        assert!(crate::web::status().contains("canvas"));
    }
}
