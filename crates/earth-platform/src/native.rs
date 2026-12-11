//! 原生桌面窗口后端（Windows / Linux / macOS）。
//!
//! # 为什么可以完全不用 unsafe
//!
//! wgpu 的 `Instance::create_surface` 接受 `impl Into<SurfaceTarget<'w>>`，
//! 而 `Arc<winit::window::Window>` 同时实现了
//! `HasWindowHandle + HasDisplayHandle`。wgpu 会把这个 `Arc` 存进
//! `Surface::_handle_source`，于是得到 `Surface<'static>` ——
//! **Surface 自己持有窗口的所有权**，生命周期由所有权关系表达。
//!
//! 这就是 `earth-core` 文档里承诺的方案：不用 `create_surface_unsafe`
//! 造 `Surface<'static>`，代价是 `RenderContext` 不能做成全局单例。
//! 这里正好满足：`RenderSession` 与 `Arc<Window>` 一起被 `WindowApp` 持有。
//!
//! # 已知边界
//!
//! `RenderContext` 用 `InstanceDescriptor::new_without_display_handle()` 创建
//! Instance。在 Windows / macOS / X11 上可以正常创建 Surface；
//! **Wayland 需要 display handle**，该路径尚未接入，会在
//! `create_surface` 处返回明确错误而不是崩溃。
//!
//! # 重绘策略
//!
//! 采用「按需重绘」：只在初始化、resize、拖拽、滚轮后请求一次 redraw，
//! 其余时间事件循环处于 Wait 状态，静态画面不占 CPU。
//! 未来接入动画 / 瓦片加载时，需要在数据就绪回调里补一次 `request_redraw`。

use std::sync::Arc;

use earth_engine::{Engine, EngineConfig, RenderSession};
use earth_renderer::RenderContext;
use winit::application::ApplicationHandler;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::keyboard::{Key, NamedKey};
use winit::window::{Window, WindowId};

use crate::{
    PlatformError, WindowConfig,
    surface::{SurfaceInfo, SurfaceOptions, configure_surface},
    window::{orbit_deltas, pan_deltas, scroll_to_zoom_factor},
};

/// 启动原生窗口应用，阻塞直到窗口关闭。
pub fn run_window(
    config: WindowConfig,
    engine_config: EngineConfig,
    source: Option<std::sync::Arc<dyn earth_engine::TileDataSource>>,
) -> Result<(), PlatformError> {
    let event_loop = EventLoop::new().map_err(|e| PlatformError::EventLoop(e.to_string()))?;
    run_window_with_event_loop(event_loop, config, engine_config, source)
}

/// 用一个**已构造好的** `EventLoop` 启动窗口。
///
/// 抽出来的原因是 Android：那里的 `EventLoop` 必须先绑定 `AndroidApp`
/// （`with_android_app`）才能创建，不能像桌面那样直接 `EventLoop::new()`。
/// 除构造方式外，后续流程（引擎装配 → `RenderSession` → 事件循环）两个
/// 平台完全一致，没有理由复制一遍。
pub fn run_window_with_event_loop(
    event_loop: EventLoop<()>,
    config: WindowConfig,
    engine_config: EngineConfig,
    source: Option<std::sync::Arc<dyn earth_engine::TileDataSource>>,
) -> Result<(), PlatformError> {
    config
        .validate()
        .map_err(PlatformError::InvalidWindowConfig)?;

    eprintln!("[earth] 创建 Engine（wgpu 适配器 + 设备）");
    let mut engine = Engine::new(engine_config)?;
    if let Some(s) = source {
        engine = engine.with_tile_source(s);
    }
    eprintln!("[earth] 启动事件循环");
    // **不在这里创建 RenderSession**。
    //
    // 管线必须按 Surface 的**实际**颜色格式创建。Surface 要到
    // `initialize()` 里 `create_surface` 之后才知道格式，而格式因平台而异：
    // 桌面常见 `Bgra8UnormSrgb`，Android 实测是 `Rgba8UnormSrgb`。
    // 用错格式时 GPU 校验会**静默丢弃整个 draw**——画面全黑、零报错，
    // 但离屏渲染（用自己的格式）完全正常。这个坑 Web 端踩过一次，
    // 原生窗口路径是第二次。
    let mut app = WindowApp::new(config, engine);
    event_loop
        .run_app(&mut app)
        .map_err(|e| PlatformError::EventLoop(e.to_string()))
}

/// winit 事件循环适配器。
struct WindowApp {
    config: WindowConfig,
    engine: Engine,
    /// 渲染会话。**延迟到拿到 Surface 格式之后**创建，见 `initialize`。
    session: Option<RenderSession>,
    window: Option<Arc<Window>>,
    surface: Option<wgpu::Surface<'static>>,
    surface_info: Option<SurfaceInfo>,
    cursor: Option<(f64, f64)>,
    /// 当前按下的拖拽按键：左键旋转地球，右键调整倾角/方位。
    drag_button: Option<MouseButton>,
    pending_resize: Option<(u32, u32)>,
    frames: u64,
    /// 是否已做过离屏自检（只做一次，避免每 60 帧都读回一张全屏图）。
    ///
    /// 只在 Android 上用：桌面端有窗口截图与自动化测试，不需要它。
    #[cfg(target_os = "android")]
    self_checked: bool,
}

impl WindowApp {
    fn new(config: WindowConfig, engine: Engine) -> Self {
        Self {
            config,
            engine,
            session: None,
            window: None,
            surface: None,
            surface_info: None,
            cursor: None,
            drag_button: None,
            pending_resize: None,
            frames: 0,
            #[cfg(target_os = "android")]
            self_checked: false,
        }
    }

    /// 首次 `resumed` 时创建窗口与 Surface。
    fn initialize(&mut self, event_loop: &ActiveEventLoop) -> Result<(), PlatformError> {
        // 这里用 `eprintln!` 而不是 `log`：Android 上 `log` 需要额外装后端，
        // 而 stdout/stderr 已被系统重定向到 logcat（tag=StdoutStderr），
        // 零依赖就能看到进度。桌面端这些行也只在开窗时打印一次，不吵。
        eprintln!("[earth] initialize: 创建窗口");
        let attrs = Window::default_attributes()
            .with_title(self.config.title.clone())
            .with_inner_size(winit::dpi::LogicalSize::new(
                self.config.width,
                self.config.height,
            ))
            .with_resizable(self.config.resizable);
        let window = Arc::new(
            event_loop
                .create_window(attrs)
                .map_err(|e| PlatformError::WindowCreation(e.to_string()))?,
        );

        eprintln!("[earth] initialize: 创建 Surface");
        // **RenderSession 必须在这里、拿到 Surface 之后创建**。
        //
        // 管线的颜色目标格式要与 Surface 完全一致，否则 GPU 校验会静默
        // 丢弃整个 draw：画面全黑、零报错，而离屏渲染（用自己的格式）
        // 完全正常。桌面端恰好 Surface 也是 `Bgra8UnormSrgb`（与
        // `GlobeRenderer::new` 里写死的首选格式相同），所以一直没暴露；
        // Android 实测 Surface 是 `Rgba8UnormSrgb`，于是整个画面被丢弃。
        let ctx = RenderContext::new_headless(self.engine.config().capability_tier)?;
        let surface: wgpu::Surface<'static> = ctx.create_surface(Arc::clone(&window))?;
        // **用窗口的实际尺寸，而不是配置里的初值**。
        //
        // Android 上 `WindowConfig::new(title, 1080, 1920)` 只是「建议尺寸」，
        // 系统给的真实 Surface 由 Activity 决定（本机模拟器是 720×1280）。
        // 若这里用配置值配置 Surface，会先按 1080×1920 建一张 buffer，
        // 而系统只认 720×1280 那一块——`Resized` 事件随后到达才纠正。
        // 那第一帧就被写到了错误的尺寸上，部分驱动会直接丢弃整帧
        // （表现为「首帧已呈现」但画面全黑）。
        //
        // `inner_size()` 在 Android 上返回的是物理像素，与 Surface 一致。
        let physical = window.inner_size();
        let (init_w, init_h) = if physical.width > 0 && physical.height > 0 {
            (physical.width, physical.height)
        } else {
            (self.config.width, self.config.height)
        };
        eprintln!("[earth] initialize: 配置 Surface");
        let info = configure_surface(
            &ctx,
            &surface,
            init_w,
            init_h,
            SurfaceOptions::from_window(&self.config),
        )?;
        // 按 Surface 的**真实格式**建管线与会话。
        let mut session = RenderSession::with_context(
            ctx,
            self.engine.config(),
            info.width,
            info.height,
            info.format,
        )?;
        eprintln!(
            "[earth] 会话就绪：格式 {:?}，{}×{}",
            info.format, info.width, info.height
        );
        eprintln!("[earth] initialize: 上传资源");
        session.upload(&self.engine)?;
        self.session = Some(session);
        eprintln!("[earth] initialize: 完成，请求首帧");

        self.window = Some(window);
        self.surface = Some(surface);
        self.surface_info = Some(info);
        self.request_redraw();
        Ok(())
    }

    fn request_redraw(&self) {
        if let Some(w) = &self.window {
            w.request_redraw();
        }
    }

    /// 当前视口像素尺寸。
    ///
    /// 优先用 `surface_info`（已按 `devicePixelRatio` 换算过的实际渲染尺寸），
    /// 还没建 Surface 时退回配置尺寸。拖拽灵敏度需要它——同样是「拖 100 px」，
    /// 在 4K 屏和 1080p 屏上占的比例不同，必须按真实像素算。
    fn viewport(&self) -> (u32, u32) {
        self.surface_info
            .map(|i| (i.width, i.height))
            .unwrap_or((self.config.width, self.config.height))
    }

    /// 绘制一帧。返回 `Ok` 但什么都没画是允许的（窗口最小化、被遮挡）。
    fn draw(&mut self) -> Result<(), PlatformError> {
        let options = SurfaceOptions::from_window(&self.config);
        let (width, height) = self.viewport();

        let Some(surface) = self.surface.as_ref() else {
            return Ok(());
        };

        if let Some((w, h)) = self.pending_resize.take() {
            if w == 0 || h == 0 {
                // 最小化：不重建 Surface，等恢复时再处理
                return Ok(());
            }
            self.session
                .as_mut()
                .expect("initialize 已创建会话")
                .resize(w, h)?;
            let info = configure_surface(
                self.session.as_ref().expect("initialize 已创建会话").ctx(),
                surface,
                w,
                h,
                options,
            )?;
            self.surface_info = Some(info);
        }

        let frame = self.engine.update(width, height)?;

        let texture = match surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(t)
            | wgpu::CurrentSurfaceTexture::Suboptimal(t) => t,
            wgpu::CurrentSurfaceTexture::Outdated => {
                // Surface 配置过期，重新配置后下一帧再画
                let info = configure_surface(
                    self.session.as_ref().expect("initialize 已创建会话").ctx(),
                    surface,
                    width,
                    height,
                    options,
                )?;
                self.surface_info = Some(info);
                self.request_redraw();
                return Ok(());
            }
            wgpu::CurrentSurfaceTexture::Lost => return Err(PlatformError::SurfaceLost),
            _ => return Ok(()), // Timeout / Occluded / Validation：跳过这一帧
        };

        let view = texture
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let session = self.session.as_mut().expect("initialize 已创建会话");
        session.render_to_view(&self.engine, &frame, &view)?;
        session.ctx().queue().present(texture);
        self.frames += 1;
        log::trace!("已呈现第 {} 帧（{}×{}）", self.frames, width, height);
        Ok(())
    }
}

impl ApplicationHandler for WindowApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        if let Err(e) = self.initialize(event_loop) {
            log::error!("窗口初始化失败：{e}");
            event_loop.exit();
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        match event {
            WindowEvent::Resized(size) => {
                self.pending_resize = Some((size.width, size.height));
                self.request_redraw();
            }
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::RedrawRequested => {
                // `frames` 由 `draw()` 递增，这里读「画之前」的值判断首帧。
                let first = self.frames == 0;
                if let Err(e) = self.draw() {
                    log::error!("绘制失败：{e}");
                    event_loop.exit();
                }
                if first && self.frames > 0 {
                    // 首帧成功呈现在屏幕上：Android 上用它确认整条
                    // Vulkan 交换链真的工作了（而不只是初始化成功）。
                    eprintln!("[earth] 首帧已呈现");
                }
                // 每 60 帧报一次进度。Android 上 `log::trace!` 没有后端
                // （没装 android_logger），所以用 stderr 直接打——它会被
                // 系统重定向进 logcat，tag 是 `StdoutStderr`。
                #[cfg(target_os = "android")]
                if self.frames > 0 && self.frames.is_multiple_of(60) {
                    eprintln!("[earth] 已呈现 {} 帧", self.frames);
                }
                // **一次性自检**：渲染到离屏纹理并读回，报告亮度统计。
                //
                // 为什么需要：Android 上出现「稳定 60 fps + 画面全黑」时，
                // 无法从日志区分两种情况——GPU 根本没画出内容，还是画对了
                // 但合成器没显示。离屏读回绕开 Surface 交换链，能直接看
                // 到 GPU 的输出。若离屏图正常而屏幕全黑，问题必然在合成层。
                #[cfg(target_os = "android")]
                if self.frames == 60 && !self.self_checked {
                    self.self_checked = true;
                    let (w, h) = self.viewport();
                    match self.engine.update(w, h) {
                        Ok(frame) => match self
                            .session
                            .as_mut()
                            .expect("initialize 已创建会话")
                            .render_offscreen(&self.engine, &frame)
                        {
                            Ok(px) => {
                                let n = px.len() / 4;
                                let mut sum = 0u64;
                                let mut nonbg = 0usize;
                                for p in px.as_chunks::<4>().0 {
                                    let l =
                                        (u32::from(p[0]) + u32::from(p[1]) + u32::from(p[2])) / 3;
                                    sum += u64::from(l);
                                    // 清屏色 BGRA=(69,48,39)；偏离它就算有内容。
                                    let d = (i32::from(p[0]) - 69).abs()
                                        + (i32::from(p[1]) - 48).abs()
                                        + (i32::from(p[2]) - 39).abs();
                                    if d > 18 {
                                        nonbg += 1;
                                    }
                                }
                                let avg = sum as f64 / n.max(1) as f64;
                                eprintln!(
                                    "[earth] 离屏自检：{w}×{h} 平均亮度 {avg:.1}，非背景 {nonbg}/{n} ({:.1}%)",
                                    nonbg as f64 * 100.0 / n.max(1) as f64
                                );
                            }
                            Err(e) => eprintln!("[earth] 离屏自检读回失败：{e}"),
                        },
                        Err(e) => eprintln!("[earth] 离屏自检取帧失败：{e}"),
                    }
                }
                // **Android 必须主动续帧**。
                //
                // 桌面端的重绘是「事件驱动」的：鼠标拖拽/滚轮/resize 才
                // 请求下一帧，静止时零功耗。Android 没有鼠标，用户不点
                // 屏幕就**永远不会有事件**——只画完首帧就静止在地球初始
                // 视角上，看起来像"卡死"。
                //
                // 这里的续帧是无条件的，暂时没做「只在动画中续帧」的优化：
                // 地球目前没有持续动画（云层/光照变化），但持续渲染也让
                // 瓦片加载的渐进细化能立刻反映到画面上。等加入按需渲染
                // 时再改成「有变化才续帧」。
                #[cfg(target_os = "android")]
                self.request_redraw();
            }
            WindowEvent::CursorMoved { position, .. } => {
                let current = (position.x, position.y);
                if let Some(button) = self.drag_button
                    && let Some(prev) = self.cursor
                {
                    let (dx, dy) = (current.0 - prev.0, current.1 - prev.1);
                    // 灵敏度按视口尺寸与相机距离换算，与 Web 端同一套函数。
                    // 早期两侧都直接用固定角速度（`drag_to_pan` /
                    // `drag_to_rotation`），全球视图下看着还行，一拉近
                    // 拖 100 px 就把相机甩出几十公里。
                    let (w, h) = self.viewport();
                    let range = self.engine.camera().range;
                    match button {
                        // 左键：旋转地球——移动视线中心，看到不同大陆。
                        // 早期只改 heading/pitch 会让北极一直钉在画面上方。
                        MouseButton::Left => {
                            let (dlon, dlat) = pan_deltas(w, h, range, dx, dy);
                            self.engine.camera_mut().pan(dlon, dlat);
                        }
                        // 右键：调整相机的方位与俯仰（倾斜视角）。
                        MouseButton::Right => {
                            let (dh, dp) = orbit_deltas(w, h, range, dx, dy);
                            self.engine.camera_mut().rotate(dh, dp);
                        }
                        _ => {}
                    }
                    self.request_redraw();
                }
                self.cursor = Some(current);
            }
            WindowEvent::MouseInput { state, button, .. }
                if matches!(button, MouseButton::Left | MouseButton::Right) =>
            {
                self.drag_button = if state == ElementState::Pressed {
                    Some(button)
                } else {
                    None
                };
                if self.drag_button.is_none() {
                    self.cursor = None;
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let ticks = match delta {
                    MouseScrollDelta::LineDelta(_, y) => f64::from(y),
                    MouseScrollDelta::PixelDelta(p) => p.y / 100.0,
                };
                self.engine.camera_mut().zoom(scroll_to_zoom_factor(ticks));
                self.request_redraw();
            }
            WindowEvent::KeyboardInput { event, .. }
                if event.state == ElementState::Pressed
                    && event.logical_key == Key::Named(NamedKey::Escape) =>
            {
                event_loop.exit();
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn 窗口配置在启动前被校验() {
        let bad = WindowConfig {
            width: 0,
            ..WindowConfig::desktop()
        };
        // 不真正开窗口：只验证配置校验在 EventLoop 创建之前生效
        assert!(bad.validate().is_err());
    }

    #[test]
    fn 拖拽与滚轮换算可用于相机() {
        let cam0 = earth_engine::OrbitCamera::beijing_overview();
        let (dh, dp) = orbit_deltas(1280, 720, cam0.range, 20.0, 10.0);
        let mut cam = cam0;
        let before = (cam.heading, cam.pitch);
        cam.rotate(dh, dp);
        assert_ne!((cam.heading, cam.pitch), before);
        let r0 = cam.range;
        cam.zoom(scroll_to_zoom_factor(1.0));
        assert!(cam.range < r0);
    }

    #[test]
    fn 错误类型可区分() {
        assert!(matches!(
            PlatformError::SurfaceLost,
            PlatformError::SurfaceLost
        ));
        assert!(!PlatformError::SurfaceLost.to_string().is_empty());
    }

    #[test]
    fn 左键拖拽换算能旋转地球() {
        let cam0 = earth_engine::OrbitCamera::beijing_overview();
        let (dlon, dlat) = pan_deltas(1280, 720, cam0.range, 200.0, 0.0);
        let mut cam = cam0;
        let lon0 = cam.center.longitude;
        cam.pan(dlon, dlat);
        assert!(
            (cam.center.longitude - lon0).abs() > 0.1,
            "拖动 200 像素应明显改变视线中心，而不是只改 heading"
        );
    }
}
