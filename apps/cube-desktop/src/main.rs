//! 第一个可跑的渲染示例：旋转立方体。
//!
//! # 验证什么
//!
//! 整条链路：
//!
//! ```text
//! winit 窗口 → wgpu Surface → SceneRenderer
//!                                 ↓
//!                       render_core::Scene + Camera
//! ```
//!
//! 如果这个能跑出画面，说明场景图、相机、管线、深度、交换链都对。
//! 这是渲染引擎的第一个**肉眼可见**的里程碑。
//!
//! # 为什么先做桌面
//!
//! 桌面有真实堆栈和调试器。等这里稳了，Web/Android 只差「拿交换链
//! 纹理」的方式不同——那部分在各自 app 里。

use glam::{DMat4, DVec3};
use render_core::{Camera, Handle, Resources, Scene};
// `adapter_info` / `raw_*` 是 `Gpu` trait 的方法，必须导入 trait。
use render_gpu::Gpu;
use render_scene::SceneRenderer;
use std::sync::Arc;
use winit::application::ApplicationHandler;
use winit::event::{ElementState, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

mod scenes;
mod tiles_runtime;

/// 立方体绕 Y 轴的旋转速度（弧度/秒）。
const SPIN_SPEED: f64 = 0.7;

fn main() {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();

    // `--screenshot <路径>`：渲染若干帧后存 PNG 并退出。
    //
    // # 为什么要有这个
    //
    // 「进程跑起来了」证明不了画对了。截图是最直接的证据，而外部截图
    // 工具在受限环境里用不了（本机实测：脚本被安全策略拦）。让 app
    // 自己把帧写出来，既能人工看，也能进 CI 做像素比对。
    let args: Vec<String> = std::env::args().collect();
    let screenshot = args
        .iter()
        .position(|a| a == "--screenshot")
        .and_then(|i| args.get(i + 1))
        .cloned();
    // `--no-msaa`：关掉抗锯齿，用来做对照（观察边缘差异）。
    let no_msaa = args.iter().any(|a| a == "--no-msaa");
    // `--scene <名字>`：切换阶段示例场景（见 `scenes.rs`）。
    let scene_name = args
        .iter()
        .position(|a| a == "--scene")
        .and_then(|i| args.get(i + 1))
        .cloned()
        .unwrap_or_else(|| "cube".to_string());
    // `--model <路径>`：加载一个 glTF/GLB 文件（替代 `--scene`）。
    //
    // 存在的意义：用**真实模型**验证加载器 + 渲染链路，而不是只靠
    // 我们自己拼的测试数据。
    let model = args
        .iter()
        .position(|a| a == "--model")
        .and_then(|i| args.get(i + 1))
        .cloned();

    // `--tiles <tileset 目录>`：加载 3D Tiles（替代 `--scene` / `--model`）。
    let tiles = args
        .iter()
        .position(|a| a == "--tiles")
        .and_then(|i| args.get(i + 1))
        .cloned();

    // `--orbit <帧数> <前缀>`：绕一圈截 N 张图，用来自查各角度下画得对不对。
    let orbit = args.iter().position(|a| a == "--orbit").and_then(|i| {
        Some((
            args.get(i + 1)?.parse::<u32>().ok()?,
            args.get(i + 2)?.clone(),
        ))
    });
    // `--window-check <前缀>`：**从真实交换链读回画面**，验证窗口路径。
    //
    // 与 `--orbit`/`--interact` 的区别：那两个用**离屏纹理**渲染再拷贝。
    // 真实窗口走的是 `surface.get_current_texture()` → 交换链纹理，中间
    // 涉及 surface 配置（格式/alpha_mode/color_space）、MSAA resolve、
    // 以及 present 之后内存的内容。离屏测试**完全覆盖不到这些**。
    let window_check = args
        .iter()
        .position(|a| a == "--window-check")
        .and_then(|i| args.get(i + 1)?.clone().into());
    // `--interact <前缀>`：**程序化驱动鼠标事件**，每步截一张。
    //
    // 与 `--orbit`/`--orbit-cam` 的区别：那两个直接改 `controller`，
    // 绕过了「事件 → App 处理 → controller」这条链路。而真正的用户
    // 交互走的是 `on_cursor_moved` / `on_wheel` 那一串——**那条链路
    // 一直没被测过**。
    let interact = args
        .iter()
        .position(|a| a == "--interact")
        .and_then(|i| args.get(i + 1)?.clone().into());
    // `--orbit-cam <帧数> <前缀>`：**相机绕物体转一圈**截图。
    //
    // 与 `--orbit`（物体自转）互补：
    // - `--orbit` 只能看到"绕 Y 轴"的姿态
    // - `--orbit-cam` 会从**上下左右各个方向**看，能覆盖底面朝向相机的
    //   情形（那里是补光 bug 的现场）
    let orbit_cam = args.iter().position(|a| a == "--orbit-cam").and_then(|i| {
        Some((
            args.get(i + 1)?.parse::<u32>().ok()?,
            args.get(i + 2)?.clone(),
        ))
    });

    let event_loop = EventLoop::new().expect("创建事件循环");
    // 持续重绘：立方体在转，每帧都要画。
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = App {
        state: None,
        screenshot,
        frame_count: 0,
        no_msaa,
        scene_name,
        model,
        tiles,
        orbit,
        orbit_cam,
        interact,
        window_check,
    };
    event_loop.run_app(&mut app).expect("事件循环运行");
}

/// 应用状态。
#[derive(Default)]
struct App {
    state: Option<State>,
    /// `--screenshot` 给的目标路径。
    screenshot: Option<String>,
    /// 已画帧数（截屏模式下用来等画面稳定）。
    frame_count: u32,
    /// 是否禁用 MSAA（`--no-msaa`，仅用于对照）。
    no_msaa: bool,
    /// 要加载的场景名（`--scene`）。
    scene_name: String,
    model: Option<String>,
    tiles: Option<String>,
    /// `--orbit N 前缀`：物体自转绕一圈截 N 张（自查用）。
    orbit: Option<(u32, String)>,
    /// `--orbit-cam N 前缀`：相机绕物体一圈截 N 张（自查用）。
    orbit_cam: Option<(u32, String)>,
    /// `--interact 前缀`：程序化驱动鼠标事件（自查用）。
    interact: Option<String>,
    /// `--window-check 前缀`：从真实交换链读回画面（自查用）。
    window_check: Option<String>,
}

/// 有窗口之后的状态。
struct State {
    window: Arc<Window>,
    // **字段顺序决定 drop 顺序**：surface 必须在 device 之前 drop，
    // 否则 wgpu 报「surface 仍被引用」。
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    renderer: SceneRenderer,
    scene: Scene,
    resources: Resources,
    /// 需要自转的节点（每个场景不同）。
    spinners: Vec<Handle>,
    /// 每个 spinner 的初始相位偏移（弧度），避免同步自转。
    spin_offsets: Vec<f64>,
    /// 相机看向的目标（场景可能不在原点）。
    camera_target: DVec3,
    /// 初始相机位置（按 R 复位用）。
    home_eye: DVec3,
    spin: f64,
    /// 上一帧时间（算 dt）。
    last_frame: std::time::Instant,
    /// 最近一次测得的帧率（每秒更新一次）。
    fps: f32,
    fps_frames: u32,
    fps_timer: std::time::Instant,
    /// 上一帧拿到的是 `Suboptimal`，下帧前要重配交换链。
    pending_reconfigure: bool,
    /// 相机操控器。
    controller: render_core::CameraController,
    /// 拖拽状态：上一次光标位置（物理像素）。
    /// 拖拽/滚轮状态（三端共用 `render_core::interaction::InputState`）。
    input: render_core::interaction::InputState,
    /// 相机是否在转（有交互时立方体不自动旋转，方便观察）。
    interacting: bool,
    /// `--window-check` 的读回目标（一次性，读完置 None）。
    window_check_path: Option<String>,
    /// 3D Tiles 运行时（`--tiles` 时才有）。
    ///
    /// 调度器 + 瓦片↔节点映射。每帧 `update` 一次：
    /// 按 SSE 决定可见集、加载新瓦片、切换节点 `visible`。
    tiles: Option<tiles_runtime::TilesRuntime>,
}

/// 拖拽与滚轮的**统一实现**在 `render_core::interaction::InputState`。
///
/// # 早先这里有一份自己的 `DragState`
///
/// 逻辑和 `InputState` 几乎逐行相同（inside / button / last / normalize），
/// 只有两处差异：
///
/// 1. 这里把中键也算作平移；`InputState` 只认 Primary/Secondary
/// 2. 这里没有双指捏合（桌面用不上，但 Web 和 Android 需要）
///
/// 两份并存意味着**改手感要改两处，而 Web/Android 又会各自再写一份**。
/// 这是 v1 的老路（`earth_platform` 抽了一层，结果平台分支反而进了
/// 核心库）。所以直接把这一份删掉，三端共用 `InputState`。
///
impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.state.is_some() {
            return;
        }
        let window = Arc::new(
            event_loop
                .create_window(
                    Window::default_attributes()
                        .with_title("earth_rs — 旋转立方体")
                        .with_inner_size(winit::dpi::LogicalSize::new(1000, 700)),
                )
                .expect("创建窗口"),
        );

        let size = window.inner_size();
        let state = pollster::block_on(State::new(
            window,
            (size.width, size.height),
            self.no_msaa,
            self.scene_name.clone(),
            self.model.clone(),
            self.tiles.clone(),
            self.window_check.clone(),
        ))
        .expect("初始化 GPU");
        self.state = Some(state);
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(state) = self.state.as_mut() else {
            return;
        };
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::KeyboardInput { event, .. } => {
                if event.state == ElementState::Pressed
                    && matches!(event.physical_key, PhysicalKey::Code(KeyCode::Escape))
                {
                    event_loop.exit();
                }
                // 键盘：WASD / 方向键平移，Q/E 旋转，R 复位。
                if event.state == ElementState::Pressed
                    && let PhysicalKey::Code(code) = event.physical_key
                {
                    state.on_key(code);
                }
            }
            // 鼠标拖拽 / 滚轮 / 触摸。
            WindowEvent::MouseInput {
                state: btn_state,
                button,
                ..
            } => {
                state.on_mouse_button_kind(button, btn_state);
            }
            WindowEvent::CursorMoved { position, .. } => {
                state.on_cursor_moved(position.x, position.y);
            }
            WindowEvent::MouseWheel { delta, .. } => {
                state.on_wheel(delta);
            }
            WindowEvent::CursorLeft { .. } => {
                state.on_cursor_left();
            }
            WindowEvent::Resized(new_size) => {
                state.resize((new_size.width, new_size.height));
            }
            WindowEvent::RedrawRequested => {
                // interact 模式：**程序化驱动鼠标事件**，每步截一张。
                //
                // 这条路径覆盖的是「WindowEvent -> on_* -> controller ->
                // 画面」全链路——`--orbit` 那两个模式直接改 controller，
                // 完全绕过了事件处理。
                if let Some(ref prefix) = self.interact {
                    self.frame_count += 1;
                    if self.frame_count < 8 {
                        state.window.request_redraw();
                        return;
                    }
                    // 只在第 8 帧跑一次脚本（它是同步的）。
                    if self.frame_count == 8 {
                        state.run_interact_script(prefix);
                        event_loop.exit();
                        return;
                    }
                    state.window.request_redraw();
                    return;
                }

                // orbit-cam 模式：**相机绕物体转一圈**，每帧截一张。
                //
                // 用球面参数绕：方位角 0..360°，仰角在 -60°..+70° 之间
                // 做两段扫描（只在 0..N/2 扫方位，后半段扫仰角）。
                // 这样比单纯绕赤道一圈覆盖更全——底面朝向相机的情形
                // （补光 bug 的现场）只有仰角为负时才出现。
                if let Some((n, ref prefix)) = self.orbit_cam {
                    self.frame_count += 1;
                    if self.frame_count < 8 {
                        state.window.request_redraw();
                        return;
                    }
                    let i = self.frame_count - 8;
                    if i >= n {
                        event_loop.exit();
                        return;
                    }
                    let t = i as f64 / n as f64;
                    // 方位角转两圈、仰角在 -70°..+70° 之间往返。
                    //
                    // **上限 70° 不是 75°**：75° 时相机几乎正上方俯视，
                    // 立方体只露出一个顶面——画面是一块纯色，作为"自查
                    // 各角度"没意义（而且会被验收脚本判成失败）。
                    //
                    // 70° 时仍能看到一条侧边，有结构。
                    let azimuth = t * std::f64::consts::TAU * 2.0;
                    let elevation = (t * std::f64::consts::TAU).sin() * 70f64.to_radians();
                    let dist = (state.controller.eye() - state.camera_target).length();
                    let horiz = dist * elevation.cos();
                    let eye = state.camera_target
                        + DVec3::new(
                            horiz * azimuth.sin(),
                            dist * elevation.sin(),
                            horiz * azimuth.cos(),
                        );
                    state.controller =
                        render_core::CameraController::new(eye, state.camera_target, DVec3::Y);
                    let _ = state.render();
                    let path = format!("{prefix}_{i:03}.png");
                    state.save_screenshot(&path);
                    state.window.request_redraw();
                    return;
                }

                // orbit 模式：每帧设一个固定 spin 并截一张，绕满一圈后退出。
                if let Some((n, ref prefix)) = self.orbit {
                    self.frame_count += 1;
                    if self.frame_count < 8 {
                        state.window.request_redraw();
                        return;
                    }
                    let i = self.frame_count - 8;
                    if i >= n {
                        event_loop.exit();
                        return;
                    }
                    // 绕一圈：spin 从 0 到 2π。
                    let spin = i as f64 / n as f64 * std::f64::consts::TAU;
                    state.set_spin(spin);
                    let _ = state.render();
                    let path = format!("{prefix}_{i:02}.png");
                    state.save_screenshot(&path);
                    state.window.request_redraw();
                    return;
                }

                if state.render() {
                    event_loop.exit();
                    return;
                }
                // 截屏模式：等几帧让交换链稳定，然后存图退出。
                if let Some(path) = self.screenshot.clone() {
                    self.frame_count += 1;
                    if self.frame_count >= 8 {
                        state.save_screenshot(&path);
                        event_loop.exit();
                        return;
                    }
                }
                // 连续重绘（立方体在转）。
                state.window.request_redraw();
            }
            _ => {}
        }
    }
}

impl State {
    async fn new(
        window: Arc<Window>,
        size: (u32, u32),
        no_msaa: bool,
        scene_name: String,
        model: Option<String>,
        tiles: Option<String>,
        window_check: Option<String>,
    ) -> Result<Self, String> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::all(),
            flags: wgpu::InstanceFlags::default(),
            memory_budget_thresholds: wgpu::MemoryBudgetThresholds::default(),
            backend_options: wgpu::BackendOptions::default(),
            display: None,
        });
        let surface = instance
            .create_surface(window.clone())
            .map_err(|e| format!("创建 surface 失败：{e}"))?;

        let gpu = render_wgpu::WgpuGpu::new_device(&instance, Some(&surface))
            .await
            .map_err(|e| format!("初始化 GPU 失败：{e}"))?;
        let device = gpu.raw_device().clone();
        let queue = gpu.raw_queue().clone();
        let adapter = gpu.raw_adapter();

        // **用窗口真实尺寸**，不是配置里的初值：
        // Android/iOS 上配置值只是「建议」，首帧会写到错误尺寸。
        let size = (size.0.max(1), size.1.max(1));
        // `--window-check` 需要从交换链纹理拷贝，所以要申请 COPY_SRC。
        let config = render_wgpu::WgpuGpu::choose_surface_config_with(
            &surface,
            adapter,
            size.0,
            size.1,
            window_check.is_some(),
        );
        surface.configure(&device, &config);
        log::info!(
            "surface: {:?} {}×{} (sRGB={})",
            config.format,
            config.width,
            config.height,
            render_wgpu::format::wgpu_format_is_srgb(config.format)
        );

        // 用设备探测到的最高 MSAA（不是写死 4）。
        let info = gpu.adapter_info();
        let want_samples = if no_msaa { 1 } else { info.max_sample_count };
        let mut renderer = SceneRenderer::new(&device, &queue, config.format, size, want_samples);
        log::info!(
            "抗锯齿：{}x MSAA（设备最高支持 {}x{}）",
            renderer.sample_count(),
            info.max_sample_count,
            if no_msaa {
                "，本帧被 --no-msaa 关闭"
            } else {
                ""
            }
        );

        // 按 `--scene` 搭场景（见 `scenes.rs`，每个 VSG 阶段一个）。
        let scenes::DemoScene {
            scene,
            resources,
            spinners,
            spin_offsets,
            eye,
            target,
            description,
        } = if let Some(dir) = &tiles {
            // **--tiles 走调度器**：只建空场景，瓦片由
            // `TilesRuntime::update` 每帧按 SSE 加载。
            scenes::empty_tiles_scene(dir).unwrap_or_else(|| {
                log::error!("3D Tiles 场景初始化失败，退回默认场景");
                scenes::build(&scene_name)
            })
        } else if let Some(path) = &model {
            scenes::load_model(path).unwrap_or_else(|| {
                log::error!("模型加载失败，退回默认场景");
                scenes::build(&scene_name)
            })
        } else {
            scenes::build(&scene_name)
        };
        log::info!("{description}");

        // **3D Tiles 运行时**：只建调度器（不加载任何瓦片）。
        // 真正的瓦片加载发生在每帧 `render()` 里的 `tiles.update(...)`。
        let tiles_runtime = tiles.as_ref().and_then(|dir| {
            tiles_runtime::TilesRuntime::new(
                std::path::Path::new(dir),
                render_tiles3d::SchedulerConfig::default(),
            )
        });
        if tiles_runtime.is_some() {
            log::info!("3D Tiles 调度器已就绪（按 SSE 按需加载）");
        } else if tiles.is_some() {
            // `--tiles` 给了但调度器建不起来：场景是空的，**明确告知**
            // 并说明原因（否则用户只看到一片黑）。
            log::error!("3D Tiles 调度器初始化失败 —— 场景为空（检查 tileset.json 是否存在）");
        }
        log::info!(
            "场景就绪：{} 个节点、{} 个几何、{} 个材质",
            scene.len(),
            resources.geometry_count(),
            resources.material_count()
        );

        // **把所有纹理一次性传到 GPU**（对应 VSG 的 `TransferTask` 阶段）。
        //
        // 放在这里而不是 `draw` 里：上传是昂贵的一次性动作（分配 GPU
        // 内存 + 拷贝像素），放进每帧路径会让漫游时反复检查几千个几何。
        //
        // 上传失败**只记日志不中断**：一张瓦片纹理失败不该让整个场景
        // 起不来（那张图会退化成白色兜底）。
        for (handle, meta) in resources.textures_iter() {
            if let Err(e) = renderer.upload_texture(&device, &queue, handle, meta) {
                log::error!("纹理上传失败（句柄 {:?}）：{e}", handle);
            }
        }
        if resources.texture_count() > 0 {
            log::info!(
                "纹理：{} 张，已上传 {} 张",
                resources.texture_count(),
                renderer.cached_textures()
            );
        }

        Ok(Self {
            window,
            surface,
            device,
            queue,
            config,
            renderer,
            scene,
            resources,
            spinners,
            spin_offsets,
            camera_target: target,
            home_eye: eye,
            spin: 0.0,
            last_frame: std::time::Instant::now(),
            fps: 0.0,
            fps_frames: 0,
            fps_timer: std::time::Instant::now(),
            pending_reconfigure: false,
            controller: render_core::CameraController::new(eye, target, DVec3::Y),
            input: render_core::interaction::InputState::new((size.0, size.1)),
            interacting: false,
            window_check_path: window_check,
            tiles: tiles_runtime,
        })
    }

    /// 像素位移 → 归一化增量。
    ///
    /// # 为什么除以视口高度而不是宽度
    ///
    /// 旋转/平移的手感应该是「拖过整个高度 = 转半圈」。用高度做基准，
    /// 宽屏上水平拖同样的比例也能对应同样的角度——用宽度会让宽屏的
    /// 水平转动变得过于灵敏。
    /// 按下了具体哪个鼠标键。
    ///
    /// 中间键按平移处理——与早先的实现一致（`InputState` 只认
    /// Primary/Secondary，这里补一个映射）。
    fn on_mouse_button_kind(&mut self, button: winit::event::MouseButton, state: ElementState) {
        use render_core::interaction::PointerButton;
        if state == ElementState::Released {
            self.input.pointer_up();
            self.interacting = false;
            return;
        }
        let p = match button {
            winit::event::MouseButton::Left => PointerButton::Primary,
            winit::event::MouseButton::Right | winit::event::MouseButton::Middle => {
                PointerButton::Secondary
            }
            _ => return,
        };
        // 用 `InputState` 记的上一次光标位置——按下事件本身不带坐标。
        let (x, y) = self.input.last_cursor();
        self.input.pointer_down(p, x, y);
        self.interacting = true;
    }

    /// 光标移动（拖拽换算在 `InputState` 里）。
    fn on_cursor_moved(&mut self, x: f64, y: f64) {
        self.input.pointer_moved(&mut self.controller, x, y);
    }

    /// 光标离开窗口。
    fn on_cursor_left(&mut self) {
        self.input.pointer_left();
    }

    /// 滚轮。
    ///
    /// `LineDelta` 的一格约等于 1 行；像素级滚动按 120 px ≈ 1 格换算。
    /// 系数与钳制都在 `InputState::wheel` 里（三端共用）。
    fn on_wheel(&mut self, delta: winit::event::MouseScrollDelta) {
        use winit::event::MouseScrollDelta;
        let lines = match delta {
            MouseScrollDelta::LineDelta(_, y) => y as f64,
            // 像素级滚动（触控板）：120 像素 ≈ 1 格。
            MouseScrollDelta::PixelDelta(p) => p.y / 120.0,
        };
        self.input.wheel(&mut self.controller, lines);
        self.interacting = true;
    }

    fn on_key(&mut self, code: KeyCode) {
        // 键盘平移步长：视距的 5%（与鼠标拖动同量级）。
        let step = 0.05;
        match code {
            KeyCode::KeyW | KeyCode::ArrowUp => self.controller.pan(0.0, -step),
            KeyCode::KeyS | KeyCode::ArrowDown => self.controller.pan(0.0, step),
            KeyCode::KeyA | KeyCode::ArrowLeft => self.controller.pan(-step, 0.0),
            KeyCode::KeyD | KeyCode::ArrowRight => self.controller.pan(step, 0.0),
            KeyCode::KeyQ => self.controller.rotate(-step, 0.0),
            KeyCode::KeyE => self.controller.rotate(step, 0.0),
            // 键盘缩放：一次 0.08，约 1.09 倍（与滚轮一格 1.11 倍相近）。
            KeyCode::KeyZ => self.controller.zoom(0.08),
            KeyCode::KeyX => self.controller.zoom(-0.08),
            KeyCode::KeyR => {
                // 复位到**场景的**初始视角（不是固定的原点）。
                self.controller =
                    render_core::CameraController::new(self.home_eye, self.camera_target, DVec3::Y);
            }
            _ => {}
        }
    }

    /// **程序化交互脚本**：模拟真实鼠标事件序列，每步截图 + 记录相机状态。
    ///
    /// # 这个方法存在的理由
    ///
    /// `--orbit` / `--orbit-cam` 直接构造 `CameraController`，**绕过了
    /// `on_cursor_moved` / `on_mouse_button_kind` / `on_wheel` 这一整条
    /// 事件处理链路**。而用户真正操作走的就是那条链路——里面任何一环
    /// 写错（按钮映射反了、增量符号错了、归一化用错视口），自动旋转
    /// 测试都发现不了。
    ///
    /// 这里直接调这些 `on_*` 方法（它们本来就接收裸数值，不依赖
    /// winit 的事件对象），模拟：
    ///
    /// | 步骤 | 事件 | 期望 |
    /// | --- | --- | --- |
    /// | 0 | 初始 | 基准图 |
    /// | 1 | 左键按下 + 水平拖 200 px | heading 变化，距离不变 |
    /// | 2 | 继续拖到 400 px | heading 继续同方向变 |
    /// | 3 | 右键按下 + 垂直拖 150 px | 相机位置平移，朝向不变 |
    /// | 4 | 滚轮上滚 3 格 | 距离变小（约 1.35 倍） |
    /// | 5 | 滚轮下滚 6 格 | 距离变大 |
    /// | 6 | 左键垂直拖 -800 px | pitch 撞到钳制边界但不 NaN |
    fn run_interact_script(&mut self, prefix: &str) {
        let (w, h) = (self.config.width as f64, self.config.height as f64);
        let mut step = 0usize;
        let shot = |this: &mut Self, step: usize, label: &str, log: &mut Vec<String>| {
            let _ = this.render();
            let path = format!("{prefix}_{step:02}_{label}.png");
            this.save_screenshot(&path);
            let e = this.controller.eye();
            let d = (e - this.camera_target).length();
            log.push(format!(
                "{step:02} {label:16} eye=({:.2},{:.2},{:.2}) dist={d:.3} heading={:.3} pitch={:.3}",
                e.x, e.y, e.z, this.controller.heading, this.controller.pitch
            ));
        };
        let mut log = Vec::new();

        shot(self, step, "00_initial", &mut log);
        step += 1;

        // 光标从窗口外移入（只记位置，不算增量）。
        self.on_cursor_moved(w * 0.5, h * 0.5);

        // **左键拖拽 200 px**（分 10 步，模拟真实移动）。
        self.on_mouse_button_kind(
            winit::event::MouseButton::Left,
            winit::event::ElementState::Pressed,
        );
        for i in 1..=10 {
            self.on_cursor_moved(w * 0.5 + (i as f64) * 20.0, h * 0.5);
        }
        shot(self, step, "01_drag_orbit", &mut log);
        step += 1;

        // 再拖 200 px（总共 400）。
        for i in 11..=20 {
            self.on_cursor_moved(w * 0.5 + (i as f64) * 20.0, h * 0.5);
        }
        shot(self, step, "02_drag_more", &mut log);
        step += 1;
        self.on_mouse_button_kind(
            winit::event::MouseButton::Left,
            winit::event::ElementState::Released,
        );

        // **右键平移** 150 px（垂直）。
        let (lx, ly) = self.input.last_cursor();
        self.on_mouse_button_kind(
            winit::event::MouseButton::Right,
            winit::event::ElementState::Pressed,
        );
        for i in 1..=10 {
            self.on_cursor_moved(lx, ly + (i as f64) * 15.0);
        }
        shot(self, step, "03_drag_pan", &mut log);
        step += 1;
        self.on_mouse_button_kind(
            winit::event::MouseButton::Right,
            winit::event::ElementState::Released,
        );

        // **滚轮缩放**：上滚 3 格（拉近）。
        for _ in 0..3 {
            self.on_wheel(winit::event::MouseScrollDelta::LineDelta(0.0, 1.0));
        }
        shot(self, step, "04_zoom_in", &mut log);
        step += 1;

        // 下滚 6 格（拉远）。
        for _ in 0..6 {
            self.on_wheel(winit::event::MouseScrollDelta::LineDelta(0.0, -1.0));
        }
        shot(self, step, "05_zoom_out", &mut log);
        step += 1;

        // **垂直拖到 pitch 钳制**：左键向下拖 800 px。
        let (lx, ly) = self.input.last_cursor();
        self.on_mouse_button_kind(
            winit::event::MouseButton::Left,
            winit::event::ElementState::Pressed,
        );
        for i in 1..=40 {
            self.on_cursor_moved(lx, ly + (i as f64) * 20.0);
        }
        shot(self, step, "06_pitch_clamp", &mut log);
        self.on_mouse_button_kind(
            winit::event::MouseButton::Left,
            winit::event::ElementState::Released,
        );

        for line in &log {
            log::info!("[interact] {line}");
        }
    }

    /// 设置自转角度（orbit 自查用）。
    fn set_spin(&mut self, spin: f64) {
        self.spin = spin;
        self.apply_spin();
    }

    /// 把当前 `spin` 应用到所有自转节点。
    fn apply_spin(&mut self) {
        for (i, &h) in self.spinners.iter().enumerate() {
            // 每个物体用各自的相位，避免"全部同姿态"。
            let phase = self.spin_offsets.get(i).copied().unwrap_or(0.0);
            if let Some(node) = self.scene.get_mut(h) {
                let base = node.local_transform.w_axis.truncate();
                // **只绕 Y 轴转**，不做 X 轴翻滚。
                //
                // 早先是 `Ry(spin) * Rx(spin*0.6)`，翻滚会让立方体在某些
                // 角度**底面几乎正对相机**（实测 72 帧里 #17/#18），侧面
                // 被压成一条线，画面看起来是纯色四边形。
                //
                // 那种姿态在物理上是正确的（就是一整面朝你），但作为
                // 展示旋转毫无意义——用鼠标拖相机永远不会停在那儿。
                // 只绕 Y 轴是标准的"转台"式展示，任何角度都有 2~3 个面
                // 清晰可见。
                node.local_transform =
                    DMat4::from_translation(base) * DMat4::from_rotation_y(self.spin + phase);
            }
        }
    }

    fn resize(&mut self, size: (u32, u32)) {
        if size.0 == 0 || size.1 == 0 {
            // 最小化：窗口尺寸为 0 时不能 configure（会 panic）。
            return;
        }
        self.config.width = size.0;
        self.config.height = size.1;
        self.surface.configure(&self.device, &self.config);
        self.renderer.resize(&self.device, size);
    }

    /// 离屏渲染一帧并存成 PNG。
    ///
    /// 不复用交换链的纹理：交换链纹理往往没有 `COPY_SRC` 用途，直接拷
    /// 会失败。这里单独建一张可读回的纹理，用**同一套渲染路径**画，
    /// 存完就丢——所以截图能证明「真实渲染路径是对的」，不是另写一条。
    fn save_screenshot(&mut self, path: &str) {
        let (w, h) = (self.config.width.max(1), self.config.height.max(1));
        // 截屏时把调度器状态打出来——验证「按 SSE 只加载可见瓦片」
        // 真的在工作（可见数 / 已加载数 / 累计请求）。
        if let Some(t) = &self.tiles {
            log::info!(
                "3D Tiles 状态：可见 {} 个 / 已加载 {} 个 / 累计请求 {} 次",
                t.visible_count(),
                t.loaded_count(),
                t.scheduler().stats().requests_total
            );
        }
        // **必须用与管线相同的格式**：管线按 surface 的格式建好，
        // 用不同格式的纹理当颜色目标会被 wgpu 拒绝（错误信息是
        // "Render pipeline targets are incompatible with render pass"）。
        //
        // 早先这里写死 `Rgba8UnormSrgb`，surface 是 `Bgra8UnormSrgb`，
        // 一跑就 panic——恰好证明了「管线格式与目标格式必须一致」这条。
        let format = self.config.format;
        let tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("screenshot"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());

        let viewport = (w, h);
        // **必须用同一个 controller**，不能另造一台相机。
        //
        // 早先这里写死了 `Camera::new(DVec3::new(2.2, 1.6, 3.0), ..)`，
        // 结果截图和实际运行看到的**完全是两个机位**——用截图验证画面
        // 时结论全错（比如"物体在画面外"其实是截图相机的问题）。
        let camera = self.controller.camera(
            Camera::fov_y_from_horizontal(90f64.to_radians(), viewport),
            viewport,
        );

        // **3D Tiles 调度也要在截图路径里跑**——否则 `--screenshot`
        // 截到的是「什么都没加载」的空场景。
        if let Some(tiles) = &mut self.tiles {
            tiles.update(
                camera.eye,
                viewport.1 as f64,
                camera.fov_y,
                &mut self.scene,
                &mut self.resources,
            );
        }

        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("shot"),
            });
        self.renderer.draw(&mut render_scene::FrameContext {
            device: &self.device,
            queue: &self.queue,
            scene: &self.scene,
            resources: &self.resources,
            camera: &camera,
            target: &view,
            encoder: &mut enc,
        });

        let unpadded = w * 4;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded = unpadded.div_ceil(align) * align;
        let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("shot readback"),
            size: (padded * h) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit([enc.finish()]);

        let slice = buf.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        if let Err(e) = self.device.poll(wgpu::PollType::wait_indefinitely()) {
            log::error!("等待 GPU 失败：{e}");
            return;
        }
        let data = match slice.get_mapped_range() {
            Ok(d) => d,
            Err(e) => {
                log::error!("映射失败：{e}");
                return;
            }
        };
        // 去掉行 padding。
        let mut pixels = Vec::with_capacity((unpadded * h) as usize);
        for row in 0..h {
            let start = (row * padded) as usize;
            pixels.extend_from_slice(&data[start..start + unpadded as usize]);
        }
        drop(data);
        buf.unmap();

        // **BGRA → RGBA**：surface 格式是 `Bgra8UnormSrgb`，读回来是 BGRA
        // 字节序。直接当 RGBA 写 PNG 会得到「红蓝互换」的图（人脸变蓝）。
        // 这条在 v1 里踩过：离屏读回纹理格式是 BGRA，不是 RGBA。
        if format == wgpu::TextureFormat::Bgra8UnormSrgb
            || format == wgpu::TextureFormat::Bgra8Unorm
        {
            for px in pixels.as_chunks_mut::<4>().0 {
                px.swap(0, 2);
            }
        }

        let file = match std::fs::File::create(path) {
            Ok(f) => f,
            Err(e) => {
                log::error!("创建 {path} 失败：{e}");
                return;
            }
        };
        let mut png_encoder = png::Encoder::new(std::io::BufWriter::new(file), w, h);
        png_encoder.set_color(png::ColorType::Rgba);
        png_encoder.set_depth(png::BitDepth::Eight);
        match png_encoder.write_header() {
            Ok(mut writer) => match writer.write_image_data(&pixels) {
                Ok(()) => log::info!("已保存截图 {path}（{w}×{h}）"),
                Err(e) => log::error!("写 PNG 失败：{e}"),
            },
            Err(e) => log::error!("PNG 头写入失败：{e}"),
        }
    }

    /// **从真实交换链纹理读回像素**，存成 PNG。
    ///
    /// # 与 `save_screenshot` 的区别
    ///
    /// | | `save_screenshot` | 本方法 |
    /// | --- | --- | --- |
    /// | 渲染目标 | 自建的离屏纹理 | **真实交换链纹理** |
    /// | 覆盖 surface 配置问题 | ❌ | ✅ |
    /// | 覆盖 MSAA resolve | 部分 | ✅ |
    /// | 覆盖 present 前的内容 | ❌ | ✅ |
    ///
    /// 离屏测试造一个格式正确的纹理就能过，但真实窗口里 surface 的
    /// `alpha_mode` / `color_space` / `usage` 任何一个配错都会让画面全黑。
    ///
    /// # 为什么要按 256 对齐行距
    ///
    /// `copy_texture_to_buffer` 要求每行字节数是 `COPY_BYTES_PER_ROW_ALIGNMENT`
    /// （256）的倍数。宽度不是 64 的倍数时（Bgra8 每像素 4 字节），
    /// 实际行距会大于 `width*4`，读回后要**逐行去掉尾部填充**。
    fn readback_surface(&mut self, tex: &wgpu::Texture, path: &str) {
        let (w, h) = (self.config.width.max(1), self.config.height.max(1));
        let bpp = 4u32;
        let unpadded = w * bpp;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded = unpadded.div_ceil(align) * align;

        let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("surface readback"),
            size: (padded * h) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("readback"),
            });
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit([enc.finish()]);

        // 映射并等待（原生 wgpu 支持阻塞等待）。
        let slice = buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = self.device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
        match rx.recv() {
            Ok(Ok(())) => {}
            other => {
                log::error!("读回失败：{other:?}");
                return;
            }
        }

        let data = match slice.get_mapped_range() {
            Ok(d) => d,
            Err(e) => {
                log::error!("map 读取失败：{e:?}");
                return;
            }
        };
        // 去掉行尾填充，并处理 BGRA -> RGBA。
        let mut pixels = Vec::with_capacity((unpadded * h) as usize);
        for row in 0..h {
            let start = (row * padded) as usize;
            let end = start + unpadded as usize;
            // **必须交换 B/R**：读出来是 BGRA 字节序。
            //
            // 与 `save_screenshot`（离屏）一致——那里也有同样的交换。
            // 两条路径格式都是 `Bgra8UnormSrgb`，不换就会得到红蓝互换的图。
            //
            // # 实测证据（同一场景，两版对比）
            //
            // | 版本 | 角落（应 39,48,63）| 中心（应暖褐 R>B）|
            // | --- | --- | --- |
            // | 带交换 | **(39,48,63)** | **(175,144,104)** |
            // | 不交换 | **(63,48,39)** | **(104,144,175)** 蓝紫 |
            //
            // # 这里踩过的坑
            //
            // 1. 初版两个分支写同一段代码（clippy 报 `identical blocks`），
            //    等于没交换。
            // 2. 我改成"不交换"，并「验证」通过——因为 `verify_window` 的
            //    判据只有 `mean_R > mean_B`，而蓝紫背景 `(63,48,39)` 的
            //    R=63 > B=39 照样成立。**判据太弱，抓不住通道错乱。**
            // 3. 随后我打印首像素看到 `[39,48,63]` 就断定"不用交换"——
            //    但那段打印代码放在**交换之后**，看到的是交换后的值。
            //
            // 教训：**验证颜色要用「两条路径产出逐像素对比」**，
            // 不要用单通道大小关系。
            for px in data[start..end].as_chunks::<4>().0 {
                pixels.extend_from_slice(&[px[2], px[1], px[0], px[3]]);
            }
        }
        drop(data);
        buf.unmap();

        log::info!(
            "读回格式 {:?}，is_bgra={}，首像素 {},{},{},{} = {:?}",
            self.config.format,
            matches!(
                self.config.format,
                wgpu::TextureFormat::Bgra8UnormSrgb | wgpu::TextureFormat::Bgra8Unorm
            ),
            pixels[0],
            pixels[1],
            pixels[2],
            pixels[3],
            &pixels[0..4]
        );
        let file = match std::fs::File::create(path) {
            Ok(f) => f,
            Err(e) => {
                log::error!("创建 {path} 失败：{e}");
                return;
            }
        };
        let mut enc = png::Encoder::new(std::io::BufWriter::new(file), w, h);
        enc.set_color(png::ColorType::Rgba);
        enc.set_depth(png::BitDepth::Eight);
        match enc.write_header() {
            Ok(mut wr) => match wr.write_image_data(&pixels) {
                Ok(()) => log::info!("已从交换链读回 {path}（{w}×{h}）"),
                Err(e) => log::error!("写 PNG 失败：{e}"),
            },
            Err(e) => log::error!("PNG 头写入失败：{e}"),
        }
    }

    /// 画一帧。返回 `true` 表示「读回完成，可以退出」（`--window-check`）。
    fn render(&mut self) -> bool {
        if self.pending_reconfigure {
            self.pending_reconfigure = false;
            self.surface.configure(&self.device, &self.config);
        }
        let now = std::time::Instant::now();
        let dt = (now - self.last_frame).as_secs_f64().min(0.1);
        self.last_frame = now;

        // 自动旋转：**只在没有交互时**进行。
        //
        // 交互时物体还在转会很难观察——用户拖动相机是为了看清某个面，
        // 结果物体自己转走了。停下自动旋转，松手后继续。
        if !self.interacting {
            self.spin += dt * SPIN_SPEED;
        }
        // 应用自转（逻辑在 `apply_spin`，orbit 自查也走同一个函数）。
        self.apply_spin();

        // 取交换链纹理。
        //
        // **wgpu 31 的 `get_current_texture` 返回枚举而不是 `Result`**
        // （v1 时代是 `Result<SurfaceTexture, SurfaceError>`）。变体：
        // `Success` / `Suboptimal` / `Timeout` / `Occluded` / `Outdated` /
        // `Lost` / `Validation`。
        let frame = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(f) => f,
            wgpu::CurrentSurfaceTexture::Suboptimal(f) => {
                // 尺寸/格式虽已过时但仍可画：先画这一帧，下一帧重配。
                self.pending_reconfigure = true;
                f
            }
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                // 交换链失效：重新配置后再试一次（不递归，避免死循环）。
                self.surface.configure(&self.device, &self.config);
                match self.surface.get_current_texture() {
                    wgpu::CurrentSurfaceTexture::Success(f)
                    | wgpu::CurrentSurfaceTexture::Suboptimal(f) => f,
                    other => {
                        log::warn!("重新配置后仍取不到纹理：{other:?}");
                        return false;
                    }
                }
            }
            wgpu::CurrentSurfaceTexture::Timeout => {
                log::warn!("取纹理超时");
                return false;
            }
            wgpu::CurrentSurfaceTexture::Occluded => {
                // 窗口被遮挡：什么都不做，等下一帧。
                return false;
            }
            wgpu::CurrentSurfaceTexture::Validation => {
                log::error!("交换链校验失败（配置与窗口不匹配）");
                return false;
            }
        };

        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        // 相机由操控器生成（可被鼠标/键盘改变）。
        let viewport = (self.config.width.max(1), self.config.height.max(1));
        let camera = self.controller.camera(
            // 用垂直 fov；按宽高比把「90° 水平 fov」换算过来。
            // 直接写 90° 会因为 fov 定义在宽侧而让画面畸变（v1 踩过）。
            Camera::fov_y_from_horizontal(90f64.to_radians(), viewport),
            viewport,
        );

        // **3D Tiles 调度**：每帧按相机算可见集、加载新瓦片、
        // 切换节点 `visible`。
        //
        // 放在相机算好之后（要用最新的 eye/fov），渲染之前（要立刻生效）。
        if let Some(tiles) = &mut self.tiles {
            tiles.update(
                camera.eye,
                viewport.1 as f64,
                camera.fov_y,
                &mut self.scene,
                &mut self.resources,
            );
        }

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("frame"),
            });
        self.renderer.draw(&mut render_scene::FrameContext {
            device: &self.device,
            queue: &self.queue,
            scene: &self.scene,
            resources: &self.resources,
            camera: &camera,
            target: &view,
            encoder: &mut encoder,
        });
        self.queue.submit([encoder.finish()]);

        // **从真实交换链读回画面**（`--window-check`）。
        //
        // 必须在 `present()` **之前**：present 之后纹理内容归系统管，
        // 再拷贝是未定义行为（可能全黑）。
        let mut done = false;
        if let Some(path) = self.window_check_path.clone() {
            self.readback_surface(&frame.texture, &path);
            self.window_check_path = None;
            // 读回完成即退出（验收用，不该一直开着窗口）。
            done = true;
        }

        // **wgpu 31：`present()` 从 `SurfaceTexture` 移到了 `Queue` 上。**
        // v1 时代是 `frame.present()`。
        self.queue.present(frame);

        // 帧率统计（每秒刷新一次标题）。
        self.fps_frames += 1;
        let elapsed = now - self.fps_timer;
        if elapsed.as_secs_f32() >= 1.0 {
            self.fps = self.fps_frames as f32 / elapsed.as_secs_f32();
            self.fps_frames = 0;
            self.fps_timer = now;
            self.window.set_title(&format!(
                "earth_rs | {:.0} fps | {} draw / {} tri | 左键拖=旋转 右键/中键=平移 滚轮=缩放 WASD/方向键=平移 QE=旋转 ZX=缩放 R=复位",
                self.fps, self.renderer.draw_calls, self.renderer.triangles
            ));
        }
        done
    }
}
