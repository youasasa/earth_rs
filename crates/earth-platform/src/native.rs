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
use winit::event::{ElementState, MouseButton, MouseScrollDelta, TouchPhase, WindowEvent};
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

/// 一次拖拽的**语义**，与产生它的输入设备无关。
///
/// 鼠标按键和触摸手势都映射到这里，绘制侧只认这一个枚举。
/// 新增输入设备（手写笔、轨迹球）时只需给出映射，不必碰相机换算。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DragButton {
    /// 水平拖拽：移动视线中心（看到不同大陆）。
    Pan,
    /// 垂直拖拽：调整相机方位与俯仰（倾斜视角）。
    Orbit,
}

impl DragButton {
    /// 鼠标按键映射，**按 VSG 的默认惯例**。
    ///
    /// | 按键 | 动作 |
    /// |---|---|
    /// | 左键拖拽 | 旋转视角（heading / pitch） |
    /// | 中键拖拽 | 平移（移动视线中心） |
    /// | 右键拖拽 | 平移 |
    /// | 滚轮 | 缩放 |
    ///
    /// 这与 Cesium 的默认相反（Cesium 左键平移、中/右键倾斜），也与
    /// 本项目早期的实现相反。统一到 VSG 是因为它是本项目在结构上的
    /// 对标对象，且「左键转视角」在三维查看器里更接近直觉——
    /// 拿起来就是在转物体，而不是在拖动地图。
    fn from_mouse(button: MouseButton) -> Option<Self> {
        match button {
            MouseButton::Left => Some(Self::Orbit),
            MouseButton::Middle | MouseButton::Right => Some(Self::Pan),
            _ => None,
        }
    }

    /// 触摸手势映射。
    ///
    /// # 为什么不照搬鼠标的映射
    ///
    /// 鼠标按 VSG 惯例是「左键 = `Orbit`（原地转视角）」。但触摸用户的
    /// 心理模型是「**拖动地球本身**」——手指往右划，地球就往右走，看到
    /// 西边的陆地。那对应的是 `Pan`（移动视线中心），不是 `Orbit`。
    ///
    /// 实测对比：同样滑 400 px，`Orbit` 只让地球转了一个很小的角度
    /// （`orbit_deltas` 的角速度本就比 `pan_deltas` 小），手感像「推不动」；
    /// 换 `Pan` 之后位移量与手指位移直观对应。
    ///
    /// 所以两种设备各用各的默认，不做强行统一：
    /// - 鼠标：左键 `Orbit`、中/右键 `Pan`（VSG 惯例）
    /// - 触摸：单指 `Pan`；双指捏合缩放
    ///
    /// 这也和 Cesium 的触摸行为一致（单指拖拽平移地球）。
    ///
    /// 保留方向判定是因为将来要区分「双指旋转」等手势，且阈值逻辑
    /// 已有测试覆盖；当前一律返回 `Pan`。
    fn from_touch_direction(dx: f64, dy: f64) -> Option<Self> {
        const MIN_LOCK_PX: f64 = 8.0;
        if dx.abs().max(dy.abs()) < MIN_LOCK_PX {
            return None;
        }
        // 单指拖拽统一按「拖着地球走」处理。
        Some(Self::Pan)
    }
}

/// 捏合缩放的倍率换算：两指张开＝拉近，收拢＝拉远。
///
/// # 为什么开方
///
/// 直接用 `prev / cur` 时，两指张开一倍就是缩放 2 倍，手感过于敏感。
/// 开方后是 `sqrt(2) ≈ 1.41`，与滚轮一格的量级接近，两种输入的手感
/// 才能一致。
///
/// # 为什么夹住单帧幅度
///
/// Android 在第二根手指刚加入时会给出一次距离突变（上一帧还是单指、
/// 没有捏合距离）。不夹的话地球会一瞬间飞到地表或外太空。
///
/// 返回 1.0 表示「不缩放」，调用方据此跳过多余的 redraw 请求。
fn pinch_zoom_factor(prev: f64, cur: f64) -> f64 {
    if prev <= 1.0 || cur <= 1.0 {
        return 1.0;
    }
    ((prev / cur).sqrt()).clamp(0.5, 2.0)
}

/// 触摸手势状态机（多指）。
///
/// # 为什么需要它
///
/// winit 在 Android 上**只**派发 `WindowEvent::Touch`，没有 `MouseWheel`、
/// 更没有捏合手势——`MouseWheel` 在 `platform_impl/android` 里一次都没出现。
/// 也就是说，触摸设备上的缩放必须自己从多指位置算出来。
///
/// `TouchPhase::Moved` 会把**每个**指针各派发一次事件（winit 源码里是
/// `Box::new(motion_event.pointers())`），所以这里按 `id → 位置` 记账，
/// 而不是假设「一次事件只有一根手指」。
#[derive(Debug, Default)]
struct TouchTracker {
    /// 当前按下的所有指针：`id → (x, y)`。
    points: std::collections::HashMap<u64, (f64, f64)>,
    /// 上一帧两指间距（像素）。`None` 表示还没进入捏合状态。
    pinch_prev_distance: Option<f64>,
}

impl TouchTracker {
    fn clear(&mut self) {
        self.points.clear();
        self.pinch_prev_distance = None;
    }

    /// 单指平移/倾斜用的那个 id：取**最早按下**的（`HashMap` 无序，
    /// 用最小 id 近似——Android 的 pointer id 单调递增）。
    fn primary_id(&self) -> Option<u64> {
        self.points.keys().copied().min()
    }

    /// 当前是否为捏合态（恰好两指），给出两指间距。
    ///
    /// 三指及以上返回 `None`：那既不是平移也不是捏合，最安全的做法是
    /// 什么都不做，而不是用其中两根手指算出抖动很大的距离。
    fn pinch_distance(&self) -> Option<f64> {
        if self.points.len() != 2 {
            return None;
        }
        let mut it = self.points.values();
        let (a, b) = (it.next()?, it.next()?);
        let dx = a.0 - b.0;
        let dy = a.1 - b.1;
        Some((dx * dx + dy * dy).sqrt())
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
    /// 当前拖拽的**语义**（旋转地球 / 倾斜视角），与事件源无关。
    ///
    /// 鼠标和触摸都归到这里：鼠标用左右键区分，触摸只有一种手势，
    /// 按移动方向区分（水平=旋转地球，垂直=倾斜视角，见
    /// [`DragButton::from_touch_direction`]）。把「语义」和「事件源」
    /// 分开是这套统一方案的关键——否则每加一种输入设备就要复制一遍
    /// 相机换算逻辑。
    drag_button: Option<DragButton>,
    /// 触摸手势状态（多指记账 + 捏合距离）。
    touch: TouchTracker,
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
            touch: TouchTracker::default(),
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

    /// 处理一个触摸事件（单指拖拽 + 双指捏合缩放）。
    ///
    /// # 手势判定
    ///
    /// - **单指**：首次有效移动的方向决定这次手势是旋转视角（水平为主）
    ///   还是平移（垂直为主），之后锁定到抬手。
    /// - **双指**：两指间距变化 → 缩放。此时单指拖拽暂停，否则捏合时
    ///   会同时触发平移，画面会「一边缩一边飘」。
    /// - **三指及以上**：什么都不做。用其中两指算出来的距离抖动极大。
    fn handle_touch(&mut self, touch: winit::event::Touch) {
        let pos = (touch.location.x, touch.location.y);
        match touch.phase {
            TouchPhase::Started => {
                // **同一个 id 再次 `Started` 意味着手势被重启**。
                //
                // 实测（Android 模拟器 + `input swipe`）：一次滑动会被
                // 拆成十几个 `Started`/`Ended` 组，而且中间还会出现
                // 「上一个 id 没 End 就来了新 Started」。若不在这里
                // 强制重置，`cursor` 会停留在上一次手势的末尾，下一次
                // `Moved` 就会算出一个几百像素的假增量——地球瞬间飞走。
                //
                // 判据：只要还在「上一段手势未正常结束」的状态，就先清空。
                if self.touch.points.contains_key(&touch.id) {
                    self.touch.clear();
                }
                self.touch.points.insert(touch.id, pos);

                // 从单指变双指：进入捏合态，丢掉单指拖拽状态。
                if self.touch.points.len() == 2 {
                    self.touch.pinch_prev_distance = self.touch.pinch_distance();
                    self.drag_button = None;
                    self.cursor = None;
                }
                // 首指按下：记下起点，等第一次 `Moved` 定手势性质。
                if self.touch.points.len() == 1 {
                    self.cursor = Some(pos);
                    self.drag_button = None;
                }
            }
            TouchPhase::Moved => {
                self.touch.points.insert(touch.id, pos);

                // --- 双指捏合 --------------------------------------------
                if let Some(dist) = self.touch.pinch_distance() {
                    if let Some(prev) = self.touch.pinch_prev_distance {
                        // 距离变大＝放大（拉近），变小＝缩小。
                        //
                        // 比率取倒数后开方：直接 `prev/cur` 会让两指张开
                        // 一倍就缩放 2 倍，手感过于敏感；开方后是 sqrt(2)，
                        // 与滚轮一格的量级接近，两种输入的手感才能一致。
                        let factor = pinch_zoom_factor(prev, dist);
                        if factor != 1.0 {
                            self.engine.camera_mut().zoom(factor);
                            self.request_redraw();
                        }
                    }
                    self.touch.pinch_prev_distance = Some(dist);
                    return;
                }
                // 单指离开后残留的捏合距离要清掉，否则返回单指时
                // 第一帧会拿一个过期距离算出巨大增量。
                self.touch.pinch_prev_distance = None;

                // --- 单指拖拽 --------------------------------------------
                if self.touch.primary_id() != Some(touch.id) {
                    return;
                }
                let Some(prev) = self.cursor else {
                    self.cursor = Some(pos);
                    return;
                };
                let (dx, dy) = (pos.0 - prev.0, pos.1 - prev.1);
                if self.drag_button.is_none() {
                    self.drag_button = DragButton::from_touch_direction(dx, dy);
                }
                if let Some(kind) = self.drag_button {
                    self.apply_drag(kind, dx, dy);
                }
                self.cursor = Some(pos);
            }
            TouchPhase::Ended | TouchPhase::Cancelled => {
                self.touch.points.remove(&touch.id);
                if self.touch.points.is_empty() {
                    self.touch.clear();
                    self.drag_button = None;
                    self.cursor = None;
                } else if self.touch.points.len() < 2 {
                    // 从双指回到单指：重新以剩下那根手指为起点，
                    // 不重置的话会算出一段跨越两指的假位移。
                    self.touch.pinch_prev_distance = None;
                    self.cursor = self.touch.points.get(&touch.id).copied();
                    if self.cursor.is_none()
                        && let Some(id) = self.touch.primary_id()
                    {
                        self.cursor = self.touch.points.get(&id).copied();
                    }
                    self.drag_button = None;
                } else {
                    // 三指里抬起一指：继续按两指捏合处理。
                    self.touch.pinch_prev_distance = self.touch.pinch_distance();
                }
            }
        }
    }

    /// 施加一次拖拽增量（**鼠标与触摸共用**）。
    ///
    /// 早期这段换算直接写在 `CursorMoved` 分支里，于是 Android 的触摸
    /// 事件完全用不上——它派发的是 `WindowEvent::Touch`，压根不进那个
    /// 分支。抽出来之后，`dx`/`dy` 从哪来不再重要。
    ///
    /// 灵敏度按视口尺寸与相机距离换算，与 Web 端同一套函数
    /// （`pan_deltas` / `orbit_deltas`）。早先三端都用固定角速度，
    /// 全球视图下看着还行，一拉近拖 100 px 就把相机甩出几十公里。
    fn apply_drag(&mut self, kind: DragButton, dx: f64, dy: f64) {
        if dx == 0.0 && dy == 0.0 {
            return;
        }
        // **单帧增量上限**（兜底，不是主要防线）。
        //
        // 实测 Android 上出现过单帧 `dy = 573 px` 的增量——正常手指
        // 不可能一帧移动这么多，那是手势拆分（一次 swipe 被拆成十几个
        // Started/Ended 组）留下的假增量。主防线是 `handle_touch` 里的
        // 状态重置，但输入源千奇百怪，这里再夹一道。
        //
        // 视口短边的 1/4 作为上限：正常快速滑动单帧也就几十像素，
        // 而 573 px 这种幅度会被压到这里。取四分之一而不是固定值，
        // 是为了在小窗口和大屏上都保持同样的手感。
        let (vw, vh) = self.viewport();
        let cap = (vw.min(vh) as f64 * 0.25).max(32.0);
        let (dx, dy) = (dx.clamp(-cap, cap), dy.clamp(-cap, cap));
        let (w, h) = self.viewport();
        let range = self.engine.camera().range;
        match kind {
            DragButton::Pan => {
                let (dlon, dlat) = pan_deltas(w, h, range, dx, dy);
                self.engine.camera_mut().pan(dlon, dlat);
            }
            DragButton::Orbit => {
                let (dh, dp) = orbit_deltas(w, h, range, dx, dy);
                self.engine.camera_mut().rotate(dh, dp);
            }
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
                let current = (position.x, position.y);
                if let Some(kind) = self.drag_button
                    && let Some(prev) = self.cursor
                {
                    let (dx, dy) = (current.0 - prev.0, current.1 - prev.1);
                    self.apply_drag(kind, dx, dy);
                }
                self.cursor = Some(current);
            }
            WindowEvent::MouseInput { state, button, .. } => {
                // 中键等其他按键不参与拖拽，但**不能**无视它们把状态清掉：
                // 按着左键拖的同时点一下中键，拖拽应当继续。
                if let Some(kind) = DragButton::from_mouse(button) {
                    if state == ElementState::Pressed {
                        self.drag_button = Some(kind);
                    } else {
                        self.drag_button = None;
                        self.cursor = None;
                    }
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
                self.engine.camera_mut().zoom(scroll_to_zoom_factor(ticks));
                self.request_redraw();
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

    #[test]
    fn 窗口配置在启动前被校验() {
        let bad = WindowConfig {
            width: 0,
            ..WindowConfig::desktop()
        };
        // 不真正开窗口：只验证配置校验在 EventLoop 创建之前生效
        assert!(bad.validate().is_err());
    }

    /// 鼠标映射按 VSG 惯例：左键转视角、中/右键平移。
    ///
    /// 这条曾经是反的（左键平移、右键倾斜）。改回 VSG 是因为它是本项目
    /// 在结构上的对标对象，且「左键转物体」更接近三维查看器的直觉。
    #[test]
    fn 鼠标映射遵循vsg惯例() {
        assert_eq!(
            DragButton::from_mouse(MouseButton::Left),
            Some(DragButton::Orbit)
        );
        assert_eq!(
            DragButton::from_mouse(MouseButton::Middle),
            Some(DragButton::Pan)
        );
        assert_eq!(
            DragButton::from_mouse(MouseButton::Right),
            Some(DragButton::Pan)
        );
        // 其余按键不参与拖拽，必须返回 None 而不是猜一个。
        assert_eq!(DragButton::from_mouse(MouseButton::Back), None);
        assert_eq!(DragButton::from_mouse(MouseButton::Forward), None);
    }

    /// 触摸手势的判定：阈值 + 语义。
    ///
    /// # 阈值
    ///
    /// 手指刚按下时的 1~2 px 抖动不该决定手势性质，阈值以下必须返回
    /// `None`（本次手势还没定性质，等更大位移）。
    ///
    /// # 语义
    ///
    /// 触摸**不**照搬鼠标的「左键 = Orbit」，而是统一 `Pan`：手指往右划，
    /// 地球就往右走。实测 `Orbit` 下滑 400 px 只转一个很小的角度，
    /// 手感像「推不动」。这条测试把这个决定钉住——以后若有人想改回
    /// 「与左键一致」，会先看到这里写明的原因。
    #[test]
    fn 触摸方向判定有抖动阈值且统一为平移() {
        // 阈值内：不判定
        assert_eq!(DragButton::from_touch_direction(3.0, 2.0), None);
        assert_eq!(DragButton::from_touch_direction(-1.0, 4.0), None);
        assert_eq!(DragButton::from_touch_direction(7.9, 7.9), None);
        // 任意方向、超过阈值 → 一律平移（拖动地球）
        for (dx, dy) in [
            (40.0, 10.0),
            (10.0, 40.0),
            (-40.0, -5.0),
            (5.0, -40.0),
            (-50.0, 50.0),
        ] {
            assert_eq!(
                DragButton::from_touch_direction(dx, dy),
                Some(DragButton::Pan),
                "触摸 ({dx},{dy}) 应统一为平移"
            );
        }
    }

    /// 捏合距离只认「恰好两指」。
    ///
    /// 三指时返回 None 是刻意的：用其中两指算出的距离在两指交替接触的
    /// 情况下会剧烈跳变，缩放会变成抽搐。
    #[test]
    fn 捏合距离只在两指时有效() {
        let mut t = TouchTracker::default();
        // 没有手指
        assert_eq!(t.pinch_distance(), None);
        // 一根手指
        t.points.insert(0, (100.0, 100.0));
        assert_eq!(t.pinch_distance(), None);
        // 两根手指：3-4-5 直角三角形，距离恰为 50
        t.points.insert(1, (130.0, 140.0));
        assert_eq!(t.pinch_distance(), Some(50.0));
        // 三根手指
        t.points.insert(2, (0.0, 0.0));
        assert_eq!(t.pinch_distance(), None);
        // 清空后归零
        t.clear();
        assert_eq!(t.pinch_distance(), None);
        assert!(t.points.is_empty());
    }

    #[test]
    fn 捏合张开是拉近收拢是拉远() {
        // 间距变大（张开）→ 倍率 < 1 → range 变小 → 拉近
        let f = pinch_zoom_factor(100.0, 200.0);
        assert!(f < 1.0, "张开应拉近，实际倍率 {f}");
        // sqrt(100/200) = sqrt(1/2) = FRAC_1_SQRT_2 ≈ 0.7071
        assert!((f - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-9);

        // 间距变小（收拢）→ 倍率 > 1 → range 变大 → 拉远
        let f = pinch_zoom_factor(200.0, 100.0);
        assert!(f > 1.0, "收拢应拉远，实际倍率 {f}");

        // 没动 → 不变
        assert!((pinch_zoom_factor(150.0, 150.0) - 1.0).abs() < 1e-9);
    }

    /// 单帧幅度必须被夹住。
    ///
    /// Android 在第二根手指刚加入时会给出一次距离突变（上一帧是单指、
    /// 没有捏合距离，这一帧突然是两指的完整间距）。不夹的话地球会
    /// 一瞬间飞到地表或外太空。
    #[test]
    fn 捏合单帧幅度有上限() {
        // 极端跳变也要落在 [0.5, 2.0]
        assert_eq!(pinch_zoom_factor(10.0, 1000.0), 0.5);
        assert_eq!(pinch_zoom_factor(1000.0, 10.0), 2.0);
        // 非法输入不改变状态
        assert_eq!(pinch_zoom_factor(0.0, 100.0), 1.0);
        assert_eq!(pinch_zoom_factor(100.0, 0.0), 1.0);
    }

    /// 主指针取最小 id（Android 的 pointer id 单调递增，最小即最早按下）。
    #[test]
    fn 主指针取最早按下的() {
        let mut t = TouchTracker::default();
        assert_eq!(t.primary_id(), None);
        t.points.insert(7, (0.0, 0.0));
        t.points.insert(3, (0.0, 0.0));
        t.points.insert(9, (0.0, 0.0));
        assert_eq!(t.primary_id(), Some(3));
    }

    /// `HashMap` 无序，捏合距离不能依赖迭代顺序。
    #[test]
    fn 捏合距离与插入顺序无关() {
        let mut a = TouchTracker::default();
        a.points.insert(1, (0.0, 0.0));
        a.points.insert(2, (0.0, 120.0));
        let mut b = TouchTracker::default();
        b.points.insert(9, (0.0, 120.0));
        b.points.insert(4, (0.0, 0.0));
        assert_eq!(a.pinch_distance(), b.pinch_distance());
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
