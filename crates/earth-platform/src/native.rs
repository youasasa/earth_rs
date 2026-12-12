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
use earth_runtime::controller::TouchPhase as RuntimeTouchPhase;
use earth_runtime::input::MouseButtonKind;
use earth_runtime::{CameraDelta, DragKind, InputController, InputEvent, ViewContext};
use winit::application::ApplicationHandler;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, TouchPhase, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::keyboard::{Key, NamedKey};
use winit::window::{Window, WindowId};

use crate::{
    PlatformError, WindowConfig,
    surface::{SurfaceInfo, SurfaceOptions, configure_surface},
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

/// winit 的鼠标按键 → SDK 的抽象按键。
///
/// 只是一个翻译函数：语义（左键转视角、中/右键平移）的**决定权在 SDK**
/// （[`DragKind::for_mouse_button`]），平台层不解这个业务问题。
///
/// # 为什么这层翻译不能省
///
/// `earth-runtime` 不能依赖 winit（它要能编到任意平台），所以 `winit::MouseButton`
/// 与 `MouseButtonKind` 必须由平台层转一次。这是 SDK 里唯一为「跨平台」
/// 付出的接口成本。
fn mouse_kind(button: MouseButton) -> MouseButtonKind {
    match button {
        MouseButton::Left => MouseButtonKind::Left,
        MouseButton::Middle => MouseButtonKind::Middle,
        MouseButton::Right => MouseButtonKind::Right,
        MouseButton::Back | MouseButton::Forward | MouseButton::Other(_) => MouseButtonKind::Other,
    }
}

/// winit 的触摸阶段 → SDK 的阶段。
fn touch_phase(phase: TouchPhase) -> RuntimeTouchPhase {
    match phase {
        TouchPhase::Started => RuntimeTouchPhase::Down,
        TouchPhase::Moved => RuntimeTouchPhase::Move,
        TouchPhase::Ended => RuntimeTouchPhase::Up,
        TouchPhase::Cancelled => RuntimeTouchPhase::Cancel,
    }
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
    /// 输入状态机。**拖拽语义、手势拆分、捏合换算全部在 SDK 里**。
    ///
    /// # 为什么这里只剩一个字段
    ///
    /// 早先这个结构体里有 `drag_button`、`touch: TouchTracker`、
    /// `apply_drag()` 三份状态与换算（约 120 行），而 `earth-runtime` 里
    /// 又有一份等价实现——两套并行，改一处忘另一处，Web 端的手感就是
    /// 这么走偏的。现在只保留 `InputController`，平台层做**纯翻译**：
    /// winit 事件 → `InputEvent` / `touch()`。
    input: InputController,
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
            input: InputController::new(),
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

    /// 处理一个触摸事件：**全部委托给 SDK 的状态机**。
    ///
    /// # 这里应该始终保持这么薄
    ///
    /// 平台层只做两件事：把 `winit::event::Touch` 拆成 `(id, x, y, phase)`
    /// 四个标量，再调 `Runtime` 的触摸入口。手势判定（单指平移 / 双指捏合 /
    /// 三指忽略 / 手势重启重置基线 / 单帧增量上限）全部在
    /// `earth_runtime::InputController` 里，那边有 12 条测试覆盖。
    ///
    /// 一旦想把「这个手势该怎么解释」写在这里，就说明那件事属于 SDK。
    fn handle_touch(&mut self, touch: winit::event::Touch) {
        let (w, h) = self.viewport();
        self.input.handle_touch(
            touch.id,
            glam::DVec2::new(touch.location.x, touch.location.y),
            touch_phase(touch.phase),
            ViewContext {
                width: w,
                height: h,
                range: self.engine.camera().range,
            },
        );
        // 无法从 `CameraDelta` 直接知道「有没有变化」（它已被 apply 消费），
        // 所以这里无条件请求重绘。触摸事件频率远低于鼠标移动，
        // 多请求几次的代价可以忽略；漏掉一次的表现是「拖着不走」。
        self.request_redraw();
    }

    /// 把一次 [`CameraDelta`] 施加到相机上。
    ///
    /// 平台层不认识 pan / rotate / zoom 的语义，只负责调用相机方法。
    fn apply_camera(&mut self, delta: CameraDelta) {
        if delta.is_noop() {
            return;
        }
        let cam = self.engine.camera_mut();
        if let Some(p) = delta.pan {
            cam.pan(p.x, p.y);
        }
        if let Some(r) = delta.rotate {
            cam.rotate(r.x, r.y);
        }
        if let Some(z) = delta.zoom {
            cam.zoom(z);
        }
        self.request_redraw();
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
                // 鼠标移动一律转发给 SDK：它自己判断「有没有按下」。
                // 平台层不维护「现在在拖吗」——那份状态在 SDK 里只有一份。
                let (w, h) = self.viewport();
                let delta = self.input.handle(
                    InputEvent::drag_move(position.x, position.y),
                    ViewContext {
                        width: w,
                        height: h,
                        range: self.engine.camera().range,
                    },
                );
                self.apply_camera(delta);
                self.cursor = Some((position.x, position.y));
            }
            WindowEvent::MouseInput { state, button, .. } => {
                // 中键等其他按键不参与拖拽，但**不能**无视它们把状态清掉：
                // 按着左键拖的同时点一下中键，拖拽应当继续。SDK 的
                // `InputController` 只在收到 `DragEnd` 时结束手势，
                // 所以这里对未映射的按键直接返回即可。
                let Some(kind) = DragKind::for_mouse_button(mouse_kind(button)) else {
                    return;
                };
                let (w, h) = self.viewport();
                let ctx = ViewContext {
                    width: w,
                    height: h,
                    range: self.engine.camera().range,
                };
                let (dx, dy) = self.cursor.unwrap_or((0.0, 0.0));
                let event = if state == ElementState::Pressed {
                    InputEvent::drag_start(kind, dx, dy)
                } else {
                    InputEvent::DragEnd
                };
                let delta = self.input.handle(event, ctx);
                self.apply_camera(delta);
                if state != ElementState::Pressed {
                    self.cursor = None;
                }
            }
            // --- 触摸（Android、触摸屏笔记本）------------------------------
            //
            // **这一分支是 Android 能交互的唯一来源**：winit 在 Android 上
            // 只派发 `WindowEvent::Touch`，不会合成 `CursorMoved` /
            // `MouseInput`（winit 源码里写着 `_ => None // TODO mouse events`）。
            // 早先只处理鼠标，于是手机上画面能看、完全不能操作。
            WindowEvent::MouseWheel { delta, .. } => {
                let ticks = match delta {
                    MouseScrollDelta::LineDelta(_, y) => f64::from(y),
                    MouseScrollDelta::PixelDelta(p) => p.y / 100.0,
                };
                // 换算成刻度后交给 SDK：`deltaMode` 的差异（像素/行/页）
                // 是平台知识，缩放曲线（指数）是 SDK 知识。
                let (w, h) = self.viewport();
                let delta = self.input.handle(
                    InputEvent::Zoom { delta: ticks },
                    ViewContext {
                        width: w,
                        height: h,
                        range: self.engine.camera().range,
                    },
                );
                self.apply_camera(delta);
            }
            WindowEvent::Touch(touch) => {
                self.handle_touch(touch);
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
    use earth_runtime::{Runtime, RuntimeConfig};

    #[test]
    fn 窗口配置在启动前被校验() {
        let bad = WindowConfig {
            width: 0,
            ..WindowConfig::desktop()
        };
        // 不真正开窗口：只验证配置校验在 EventLoop 创建之前生效
        assert!(bad.validate().is_err());
    }

    /// 鼠标按键翻译要覆盖所有分支，尤其 `Back`/`Forward`/`Other` 必须落到
    /// `Other` 而不是被映射成某个拖拽语义。
    ///
    /// # 为什么要单独测这层翻译
    ///
    /// 语义的决定权在 SDK（`DragKind::for_mouse_button`），平台层只翻译。
    /// 翻译写错（例如把 Middle 写成 Left）在 SDK 那边看起来完全正常，
    /// 只有真机上「按中键却在转视角」——而这条路径没有任何自动化覆盖。
    #[test]
    fn 鼠标按键翻译完整映射() {
        assert_eq!(mouse_kind(MouseButton::Left), MouseButtonKind::Left);
        assert_eq!(mouse_kind(MouseButton::Middle), MouseButtonKind::Middle);
        assert_eq!(mouse_kind(MouseButton::Right), MouseButtonKind::Right);
        // 这几个不参与拖拽，必须映射成 Other，再由 SDK 返回 None
        for b in [
            MouseButton::Back,
            MouseButton::Forward,
            MouseButton::Other(7),
        ] {
            assert_eq!(mouse_kind(b), MouseButtonKind::Other);
            assert_eq!(
                DragKind::for_mouse_button(mouse_kind(b)),
                None,
                "{b:?} 不该产生拖拽语义"
            );
        }
    }

    /// 触摸阶段翻译不能丢、不能错位。
    ///
    /// 错位的后果很具体：`Cancelled` 若翻成 `Move`，抬手时会被当成一次
    /// 移动，屏幕上地球会在松手瞬间跳一下。
    #[test]
    fn 触摸阶段翻译不丢不错位() {
        assert_eq!(touch_phase(TouchPhase::Started), RuntimeTouchPhase::Down);
        assert_eq!(touch_phase(TouchPhase::Moved), RuntimeTouchPhase::Move);
        assert_eq!(touch_phase(TouchPhase::Ended), RuntimeTouchPhase::Up);
        assert_eq!(
            touch_phase(TouchPhase::Cancelled),
            RuntimeTouchPhase::Cancel
        );
    }

    /// **端到端：平台层的翻译 + SDK 状态机，走一遍完整的鼠标拖拽**。
    ///
    /// 这条测的是「删掉 native.rs 那 120 行之后功能没丢」：左键拖拽要改
    /// heading 而不动 center，中键拖拽要移动 center。
    ///
    /// 用 `Runtime` 而不是裸 `InputController`：只有这样才能同时覆盖
    /// 「翻译出来的事件被正确施加到相机上」这一步。裸控制器只返回
    /// `CameraDelta`，测不到 `apply_camera` 的符号。
    #[test]
    fn 鼠标事件经sdk驱动相机() {
        let mut rt = Runtime::offline(RuntimeConfig::default()).expect("默认配置应合法");
        let view = (1200u32, 600u32);

        // --- 左键（Orbit）---
        let h0 = rt.camera().heading;
        let lon0 = rt.camera().center.longitude;
        let kind = DragKind::for_mouse_button(mouse_kind(MouseButton::Left)).expect("左键应可拖拽");
        rt.input(InputEvent::drag_start(kind, 100.0, 100.0), view);
        rt.input(InputEvent::drag_move(160.0, 100.0), view);
        assert!(
            (rt.camera().heading - h0).abs() > 1e-9,
            "左键拖拽应改变 heading"
        );
        assert_eq!(rt.camera().center.longitude, lon0, "左键不该移动 center");
        rt.input(InputEvent::DragEnd, view);

        // --- 中键（Tilt）---
        //
        // Cesium 的 `tiltEventTypes = [MIDDLE_DRAG, ...]`：中键**改俯仰**，
        // 不绕地心转、也不移动视线中心。早先这里是 Pan（VSG 惯例），
        // 与 Cesium 不一致，已按准则「行为学 Cesium」改掉。
        let h1 = rt.camera().heading;
        let lon1 = rt.camera().center.longitude;
        let p1 = rt.camera().pitch;
        let kind =
            DragKind::for_mouse_button(mouse_kind(MouseButton::Middle)).expect("中键应可拖拽");
        rt.input(InputEvent::drag_start(kind, 100.0, 100.0), view);
        rt.input(InputEvent::drag_move(100.0, 160.0), view);
        assert!(
            (rt.camera().pitch - p1).abs() > 1e-12,
            "中键纵向拖拽应改变 pitch（倾斜）"
        );
        assert!(
            (rt.camera().heading - h1).abs() < 1e-12,
            "中键不该改 heading（tilt 不绕地心转）"
        );
        assert_eq!(rt.camera().center.longitude, lon1, "中键不该移动视线中心");
        rt.input(InputEvent::DragEnd, view);

        // --- 右键（Zoom）---
        //
        // Cesium 的 `zoomEventTypes = [RIGHT_DRAG, WHEEL, PINCH]`：
        // 右键纵向拖动改变相机到地表的距离。
        let r1 = rt.camera().range;
        let kind =
            DragKind::for_mouse_button(mouse_kind(MouseButton::Right)).expect("右键应可拖拽");
        rt.input(InputEvent::drag_start(kind, 100.0, 300.0), view);
        rt.input(InputEvent::drag_move(100.0, 200.0), view);
        assert!(
            rt.camera().range < r1,
            "右键向上拖应拉近（range 变小）：{} → {}",
            r1,
            rt.camera().range
        );
    }

    /// 触摸经 SDK 驱动相机：单指平移、双指捏合缩放。
    #[test]
    fn 触摸事件经sdk驱动相机() {
        let mut rt = Runtime::offline(RuntimeConfig::default()).expect("默认配置应合法");
        let view = (1200u32, 600u32);

        let lon0 = rt.camera().center.longitude;
        rt.touch(0, 100.0, 100.0, RuntimeTouchPhase::Down, view);
        rt.touch(0, 160.0, 100.0, RuntimeTouchPhase::Move, view);
        assert_ne!(rt.camera().center.longitude, lon0, "单指应平移");

        let r0 = rt.camera().range;
        rt.touch(1, 300.0, 100.0, RuntimeTouchPhase::Down, view);
        rt.touch(1, 400.0, 100.0, RuntimeTouchPhase::Move, view);
        assert!(rt.camera().range < r0, "双指张开应拉近");
    }

    /// 滚轮刻度换算与 SDK 的缩放曲线一致（向上滚拉近）。
    #[test]
    fn 滚轮经sdk缩放() {
        let mut rt = Runtime::offline(RuntimeConfig::default()).expect("默认配置应合法");
        let r0 = rt.camera().range;
        rt.zoom_ticks(1.0, (1200, 600));
        assert!(rt.camera().range < r0, "向上滚应拉近");
        rt.zoom_ticks(-2.0, (1200, 600));
        assert!(rt.camera().range > r0 * 0.9, "向下滚应拉远");
    }

    #[test]
    fn 错误类型可区分() {
        assert!(matches!(
            PlatformError::SurfaceLost,
            PlatformError::SurfaceLost
        ));
        assert!(!PlatformError::SurfaceLost.to_string().is_empty());
    }
}
