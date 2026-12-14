//! Android 端：`NativeActivity` + wgpu。
//!
//! # 与 desktop / web 的关系
//!
//! 渲染和相机逻辑**一行都不重写**，全部来自 `render-*` crate。三端的差别
//! 只在于「怎么拿到一个能画的 surface」和「怎么收到输入」：
//!
//! | 端 | 窗口 | 输入 |
//! | --- | --- | --- |
//! | desktop | `winit::Window` | `winit::WindowEvent` |
//! | web | `<canvas>` | DOM 事件 |
//! | **android** | **`winit::Window`** | **`winit::WindowEvent`** |
//!
//! **Android 和桌面的窗口/输入是同一套 winit API**——只有入口函数不同
//! （`main()` vs `android_main()`）。
//!
//! # 为什么不能复用 `cube-desktop` 的 `App`
//!
//! `cube-desktop` 的 `App` 里塞了十来个 `--screenshot` / `--orbit-cam` /
//! `--window-check` 自查参数，那是**桌面上跑自动化**才需要的。Android 上
//! 这些参数既传不进去（没有命令行），也用不上（截图要 `adb screencap`）。
//!
//! 硬要复用就得给每个参数加 `cfg(target_os)`——那正是准则 6 禁止的
//! 「平台分支进核心」。所以这里写一份精简的：窗口 + GPU + 场景 + 输入，
//! 约 200 行，**不含任何平台条件编译**（整个文件只在 android 上编译）。
//!
//! # 入口
//!
//! Android 上没有 `main()`。`NativeActivity` 通过 `android_main(app)`
//! 进入，`app` 是 `AndroidApp`。winit 在 0.30 里把它接进
//! `EventLoop::new()`，之后就是标准的 `ApplicationHandler`。

#![cfg(target_os = "android")]

use glam::DVec3;
use render_core::interaction::{InputState, PointerButton};
use render_core::{CameraController, Material, Payload, Resources, Scene};
use render_scene::SceneRenderer;
use std::sync::Arc;
use winit::application::ApplicationHandler;
use winit::event::{ElementState, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::platform::android::activity::AndroidApp;
use winit::window::{Window, WindowId};

/// 应用。
struct App {
    /// 有窗口之后的状态。
    state: Option<State>,
}

/// 有窗口之后的状态。
struct State {
    window: Arc<Window>,
    // **字段顺序决定 drop 顺序**：surface 必须在 device 之前 drop，
    // 否则 wgpu 报「surface 仍被引用」。与 desktop 的 `State` 同理。
    _surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    renderer: SceneRenderer,
    scene: Scene,
    resources: Resources,
    cube: render_core::Handle,
    controller: CameraController,
    input: InputState,
    size: (u32, u32),
    spin: f64,
    /// 交换链超时计数（用于日志去重）。
    timeouts: u32,
}

impl State {
    fn new(window: Arc<Window>, size: (u32, u32)) -> Result<Self, String> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            // **Android 上 Vulkan 是主路径**，GLES 兜底（老设备 / 模拟器）。
            backends: wgpu::Backends::VULKAN | wgpu::Backends::GL,
            flags: wgpu::InstanceFlags::default(),
            memory_budget_thresholds: wgpu::MemoryBudgetThresholds::default(),
            backend_options: wgpu::BackendOptions::default(),
            display: None,
        });
        let surface = instance
            .create_surface(window.clone())
            .map_err(|e| format!("创建 surface 失败：{e}"))?;

        let gpu = pollster::block_on(render_wgpu::WgpuGpu::new_device(&instance, Some(&surface)))
            .map_err(|e| format!("初始化 GPU 失败：{e}"))?;
        let device = gpu.raw_device().clone();
        let queue = gpu.raw_queue().clone();
        let adapter = gpu.raw_adapter();

        // **用窗口的真实尺寸**，不是配置里的初值：Android 上配置值只是
        // 「建议」，首帧会写到错误尺寸。
        let size = (size.0.max(1), size.1.max(1));
        let config = render_wgpu::WgpuGpu::choose_surface_config(&surface, adapter, size.0, size.1);
        surface.configure(&device, &config);
        // 把 surface 的**完整**配置打出来：真机上报「取纹理超时」时，
        // 这三项是首要排查对象（present_mode 是否被接受、alpha_mode
        // 有没有降级、frame_latency 是否过大）。
        log::info!(
            "Android surface: {:?} {}×{} present={:?} alpha={:?} latency={}",
            config.format,
            config.width,
            config.height,
            config.present_mode,
            config.alpha_mode,
            config.desired_maximum_frame_latency
        );

        let renderer = SceneRenderer::new(&device, &queue, config.format, size, 4);

        // 场景：与 desktop 的 `--scene cube` 一致。
        let mut scene = Scene::new();
        let mut resources = Resources::new();
        let mat = resources.add_material(Material::Phong(render_core::PhongMaterial::default()));
        let geo = resources
            .add_geometry(render_core::Geometry {
                material: mat,
                ..render_core::unit_cube()
            })
            .map_err(|e| format!("几何非法：{e:?}"))?;
        let cube = scene.add(render_core::Node {
            payload: Some(Payload::Geometry(geo)),
            radius: render_core::unit_cube().bounding_radius(),
            name: "cube".into(),
            ..Default::default()
        });

        Ok(Self {
            window,
            _surface: surface,
            device,
            queue,
            config,
            renderer,
            scene,
            resources,
            cube,
            controller: CameraController::new(DVec3::new(2.2, 1.6, 3.0), DVec3::ZERO, DVec3::Y),
            input: InputState::new(size),
            size,
            spin: 0.0,
            timeouts: 0,
        })
    }

    fn resize(&mut self, size: (u32, u32)) {
        let size = (size.0.max(1), size.1.max(1));
        if size == self.size {
            return;
        }
        self.size = size;
        self.input.set_viewport(size);
        self.config.width = size.0;
        self.config.height = size.1;
        self._surface.configure(&self.device, &self.config);
        self.renderer.resize(&self.device, size);
    }

    /// **离屏自检**：不走交换链，直接渲染到一张纹理再读回像素。
    ///
    /// # 为什么需要它
    ///
    /// Android 模拟器用 `SwiftShader`（软件 Vulkan），`adb screencap`
    /// 拿到的合成层**永远是纯黑**——那是模拟器的合成器问题，不代表
    /// GPU 没画。离屏渲染绕过合成层，能拿到真实像素。
    ///
    /// 这是 Android 端唯一能验证「画面确实画出来了」的办法。
    ///
    /// # 判据
    ///
    /// 立方体应占画面约 20%~70%（相机在 `(2.2, 1.6, 3.0)` 看原点，
    /// 60° fov），非背景占比明显大于 0。**只要不是全黑/全背景就算通过**，
    /// 具体数值只做记录、不做精确断言——不同 Vulkan 驱动的光照实现
    /// 会有微小差异。
    fn self_check(&self) -> String {
        let size = (256u32, 256u32);
        let camera = self.controller.camera(
            render_core::Camera::fov_y_from_horizontal(60f64.to_radians(), size),
            size,
        );
        let px = render_scene::render_to_buffer(
            &self.device,
            &self.queue,
            &self.scene,
            &self.resources,
            &camera,
            size,
        );
        log::info!("[自检] render_to_buffer 返回 {} 字节", px.len());
        let m = render_scene::frame_metrics(&px);
        format!(
            "离屏自检：{}×{} 非背景 {:.1}%（{} px）平均亮度 {:.1} 背景 {:?}",
            size.0,
            size.1,
            m.coverage * 100.0,
            m.non_bg,
            m.mean_luma,
            m.bg
        )
    }

    fn draw(&mut self) {
        // 自转（`dt` 用帧推进，与三端一致）。
        self.spin += 0.01;
        if let Some(node) = self.scene.get_mut(self.cube) {
            node.local_transform = glam::DMat4::from_rotation_y(self.spin);
        }

        let frame = match self._surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(f) => f,
            wgpu::CurrentSurfaceTexture::Suboptimal(f) => f,
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                self._surface.configure(&self.device, &self.config);
                match self._surface.get_current_texture() {
                    wgpu::CurrentSurfaceTexture::Success(f)
                    | wgpu::CurrentSurfaceTexture::Suboptimal(f) => f,
                    other => {
                        log::warn!("重新配置后仍取不到纹理：{other:?}");
                        return;
                    }
                }
            }
            wgpu::CurrentSurfaceTexture::Timeout => {
                // **去重**：模拟器上会每秒一次无限刷屏，把真正有用的日志
                // 挤出缓冲区。前 3 次提示，之后静默。
                //
                // 已知：Android 模拟器（SwiftShader 或 -gpu host）的
                // SurfaceFlinger 拿不到交换链 buffer，screencap 也是纯黑。
                // 这是模拟器限制，不是代码问题（桌面/Web 都正常）。
                self.timeouts += 1;
                if self.timeouts <= 3 {
                    log::warn!("取纹理超时（第 {} 次）—— 模拟器上属已知限制", self.timeouts);
                }
                return;
            }
            wgpu::CurrentSurfaceTexture::Occluded => return,
            wgpu::CurrentSurfaceTexture::Validation => {
                log::error!("交换链校验失败（配置与窗口不匹配）");
                return;
            }
        };
        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("android frame"),
            });
        let camera = self.controller.camera(
            render_core::Camera::fov_y_from_horizontal(60f64.to_radians(), self.size),
            self.size,
        );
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
        drop(frame);
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.state.is_some() {
            return;
        }
        // Android 上 `resumed` 会在切回前台时再次触发，但 `state` 已存在
        // 时直接返回——surface 还在。
        let window = Arc::new(
            event_loop
                .create_window(Window::default_attributes().with_title("earth_rs"))
                .expect("创建窗口"),
        );
        let size = window.inner_size();
        match State::new(window, (size.width, size.height)) {
            Ok(s) => {
                // **启动时跑一次离屏自检**，把结果打进 logcat。
                //
                // 这是模拟器上唯一能确认「GPU 真的画出了东西」的途径：
                // `screencap` 拿到的合成层是纯黑（SwiftShader 限制）。
                let report = s.self_check();
                log::info!("{report}");
                self.state = Some(s);
            }
            Err(e) => {
                log::error!("初始化失败：{e}");
                event_loop.exit();
            }
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(state) = self.state.as_mut() else {
            return;
        };
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(new_size) => {
                state.resize((new_size.width, new_size.height));
            }
            // --- 输入：映射到共用的 `InputState`（与 desktop 同源）---
            WindowEvent::MouseInput {
                state: btn, button, ..
            } => {
                if btn == ElementState::Released {
                    state.input.pointer_up();
                    return;
                }
                let p = match button {
                    winit::event::MouseButton::Left => PointerButton::Primary,
                    winit::event::MouseButton::Right | winit::event::MouseButton::Middle => {
                        PointerButton::Secondary
                    }
                    _ => return,
                };
                let (x, y) = state.input.last_cursor();
                state.input.pointer_down(p, x, y);
            }
            WindowEvent::CursorMoved { position, .. } => {
                state
                    .input
                    .pointer_moved(&mut state.controller, position.x, position.y);
            }
            WindowEvent::CursorLeft { .. } => state.input.pointer_left(),
            WindowEvent::MouseWheel { delta, .. } => {
                let lines = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y as f64,
                    MouseScrollDelta::PixelDelta(p) => p.y / 120.0,
                };
                state.input.wheel(&mut state.controller, lines);
            }
            // 键盘：Android 软键盘/物理键盘都走这条。
            WindowEvent::KeyboardInput { event, .. } => {
                if event.state != ElementState::Pressed {
                    return;
                }
                if let PhysicalKey::Code(code) = event.physical_key {
                    match code {
                        KeyCode::Escape => event_loop.exit(),
                        KeyCode::KeyR => {
                            state.controller = CameraController::new(
                                DVec3::new(2.2, 1.6, 3.0),
                                DVec3::ZERO,
                                DVec3::Y,
                            );
                        }
                        _ => {}
                    }
                }
            }
            WindowEvent::RedrawRequested => {
                state.draw();
                // Android 的 `NativeActivity` 没有自动重绘，必须自己续帧。
                state.window.request_redraw();
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        // 主动请求下一帧：Android 上 `RedrawRequested` 不会自己循环。
        if let Some(state) = self.state.as_ref() {
            state.window.request_redraw();
        }
    }
}

/// **Android 的入口。**
///
/// `NativeActivity` 通过 `dlopen` 找到这个符号并调用它，而不是 `main()`。
/// `#[unsafe(no_mangle)]` 保证符号名不被混淆。
///
/// # 为什么这里必须单点豁免 `unsafe_code = "deny"`
///
/// 项目的硬约束是 `unsafe_code = "deny"`（全 workspace），规则原文允许
/// 「在该 crate 内用 `allow` 单点豁免并写明理由」。
///
/// **这个 `unsafe` 不是可选的**：Android 的 `NativeActivity` 通过
/// `dlsym(lib, "android_main")` 找入口，要求符号名**不经 Rust 混淆**。
/// `#[no_mangle]` 在 2024 edition 里被归为 unsafe attribute（因为多个
/// crate 导出同名符号时链接器行为未定义），但这里是 `cdylib` 唯一入口，
/// 不存在冲突。
///
/// **没有任何安全替代**：不写它，`dlopen` 就找不到符号，应用启动即崩，
/// 且 logcat 里只有一句 `Unable to find native code for android_main`。
/// 相比之下 `main()` 由 C 运行时调用、符号名固定，不需要这个属性。
///
/// # 为什么**不加** `extern "C"`
///
/// 加了会被 clippy 判为：
///
/// ```text
/// `extern` fn uses type `AndroidApp`, which is not FFI-safe
/// ```
///
/// 因为 `AndroidApp` 是 `android-activity` 的 Rust 包装类型（内部是
/// `ANativeActivity*` 加引用计数），不是 `repr(C)` 结构。
///
/// 而**调用方也是 Rust**——`android-activity` 的 glue 代码在
/// `ANativeActivity_onCreate` 里通过 `dlsym` 拿到这个函数指针再调用它。
/// 双方都是 Rust，用 Rust ABI 是对的；写 `extern "C"` 反而错（ABI 不符）。
///
/// 这也是 `android-activity` 文档里的标准写法。
///
/// # 为什么参数是 `AndroidApp` 而不是 `&str` 之类
///
/// `android-activity` 用它在 Rust 侧持有 `ANativeActivity` 的引用，
/// `EventLoop::new()` 需要它才能创建窗口。
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub fn android_main(app: AndroidApp) {
    android_logger_init();
    log::info!("cube-android 启动");

    // **Android 上必须用 `EventLoop::builder().with_android_app(app)`。**
    //
    // `EventLoop::new()` 无参版本会直接 panic：
    //
    // ```text
    // panicked at winit/src/platform_impl/android/mod.rs:166
    // An `AndroidApp` as passed to android_main() is required to create an
    // `EventLoop` on Android
    // ```
    //
    // 源码里是 `attributes.android_app.as_ref().expect(...)`——Android 的
    // 事件循环**离不开** `AndroidApp`（它持有 `ANativeActivity` 与
    // `ALooper`，窗口/输入/生命周期全靠它）。
    //
    // 桌面上 `EventLoop::new()` 就够，所以这条**只有 Android 会踩**。
    use winit::platform::android::EventLoopBuilderExtAndroid;
    let mut builder = EventLoop::builder();
    builder.with_android_app(app);
    let event_loop = match builder.build() {
        Ok(e) => e,
        Err(e) => {
            log::error!("创建 EventLoop 失败：{e}");
            return;
        }
    };
    // `Poll`：每帧都重绘（本引擎的动画按帧推进，没有「空闲」概念）。
    event_loop.set_control_flow(winit::event_loop::ControlFlow::Poll);

    let mut app_state = App { state: None };
    // `run_app` 在 Android 上不会返回（直到 Activity 销毁）。
    if let Err(e) = event_loop.run_app(&mut app_state) {
        log::error!("事件循环退出：{e}");
    }
}

/// 把 `log` 输出接到 logcat。
///
/// # 为什么必须装
///
/// `log::error!` 在**没有 logger 时是空操作**。Android 上看不到 stdout，
/// 不装 logger 等于所有错误都被吞掉——和 Web 端那个坑一样。
fn android_logger_init() {
    struct Logcat;
    impl log::Log for Logcat {
        fn enabled(&self, _: &log::Metadata) -> bool {
            true
        }
        fn log(&self, record: &log::Record) {
            // Android NDK 的 `__android_log_write` 通过 libc 可用，但为了
            // 不引第三方 crate，这里走 `std::io::stderr`——`adb logcat`
            // 能收到（`NativeActivity` 会把 stderr 转到 logcat）。
            eprintln!("[{}] {}", record.level(), record.args());
        }
        fn flush(&self) {}
    }
    static LOGGER: Logcat = Logcat;
    let _ = log::set_logger(&LOGGER);
    log::set_max_level(log::LevelFilter::Info);
}
