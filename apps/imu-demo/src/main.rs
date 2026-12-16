//! **示例：串口 IMU（MPU-6050）驱动 3D 实时渲染**。
//!
//! # 用法
//!
//! ```text
//! cargo run -p imu-demo -- --imu COM3      # 串口 IMU 驱动立方体姿态
//! cargo run -p imu-demo -- --imu demo      # 不连硬件：模拟旋转，验证链路
//! ```
//!
//! # 它验证什么
//!
//! ```text
//! STM32 + MPU-6050 ──串口──▶ 后台线程读行 ──channel──▶ 主线程取最新姿态
//!                                                        │
//!                                                        ▼
//!                                   节点 local_transform = 旋转四元数
//!                                                        │
//!                                                        ▼
//!                                        winit 窗口 + wgpu → 渲染
//! ```
//!
//! 这是「用现有引擎做的一个具体应用」，所以放在 `apps/` 示例目录里，
//! 不是渲染引擎的一部分——引擎（`render-*`）不知道 IMU、串口、姿态
//! 这些概念。
//!
//! # 串口数据格式
//!
//! 见 [`imu::parse_line`]：支持 `q,w,x,y,z`（四元数）、`pitch,roll,yaw`
//! （欧拉角）、`a,ax,ay,az`（加速度计）、**`ACC ax ay az | GYRO gx gy gz`**
//! （STM32 固件实测格式）。每行一条，换行结尾。
//!
//! # 画面里有什么
//!
//! - 一个被姿态驱动的立方体
//! - **三根坐标轴**（红 X / 绿 Y / 蓝 Z）：从立方体表面沿 +轴伸出，
//!   跟着立方体一起转（轴是立方体的子节点，不用每帧单独设姿态）
//! - 地面参考平面
//! - stdout **每 250ms 打一行**：`q`、三轴在世界里的方向、原始 acc/gyro

use glam::{DMat4, DQuat, DVec3, Vec4};
use render_core::{Camera, Geometry, Handle, Light, Material, Node, Payload, Resources, Scene};
use render_gpu::Gpu;
use render_scene::SceneRenderer;
use std::sync::Arc;
use winit::application::ApplicationHandler;
use winit::event::{ElementState, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

mod hud;
mod imu;

/// 命令行给的 IMU 目标（`--imu COM3` / `--imu demo`）。
struct App {
    state: Option<State>,
    imu_target: Option<String>,
    /// `--screenshot <路径>`：画若干帧后存图退出（无头验证用，可选）。
    screenshot: Option<String>,
    frame_count: u32,
    /// 陀螺仪换算系数（`--gyro-scale`）。
    gyro_scale: f64,
    /// 程序启动时刻（`--screenshot` 要等够时间再截）。
    start_time: std::time::Instant,
}

/// 有窗口之后的状态。
struct State {
    window: Arc<Window>,
    // 字段顺序：surface 必须在 device 之前 drop。
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    renderer: SceneRenderer,
    scene: Scene,
    resources: Resources,
    /// 被 IMU 驱动的节点（立方体）。
    imu_node: Handle,
    /// 相机（固定机位，看立方体）。
    camera: Camera,
    /// IMU 姿态源。
    imu: ImuSource,
    /// 上一帧时间（算 dt / 帧率）。
    last_frame: std::time::Instant,
    /// 上一次打印姿态的时间（每 250ms 打一行）。
    last_print: std::time::Instant,
    /// 最近一次姿态（写进标题栏，方便无屏幕时看日志）。
    last_quat: imu::Quat,
    /// **屏幕 HUD**（IMU 数据的实时文字显示）。
    hud: hud::HudRenderer,
    /// 第一次填 HUD 文字之前（避免一上来 250ms 空白）。
    hud_ready: bool,
    /// 校准用的基准姿态的逆（C 键设）：显示 = 基准逆 × 当前姿态。
    ///
    /// 板子竖放时，不校准的话立方体会转 150°（它的「上」是传感器的
    /// -Y 而不是世界 Y）。按 C 把当前姿态当基准后，画面立刻「正放」。
    calib: imu::Quat,
}

/// 串口 IMU 的姿态源。
///
/// 后台线程阻塞读串口，主线程只 `try_recv` 取**最新**一个姿态；
/// 读不到就保持上一帧姿态（不卡渲染）。
struct ImuSource {
    /// 后台线程读到的「加速度 + 角速度」对（STM32 每行一对）。
    rx: std::sync::mpsc::Receiver<([f64; 3], [f64; 3])>,
    /// 最近一次的加速度（算绝对倾角用）。
    last_acc: [f64; 3],
    /// 最近一次的陀螺仪（积分用）。
    last_gyro: [f64; 3],
    /// 陀螺仪积分器（每帧 step 一次，得到平滑姿态）。
    integrator: imu::GyroIntegrator,
    /// `demo` 模式：不读串口，用模拟旋转。
    demo: Option<imu::DemoImu>,
    demo_last: std::time::Instant,
}

impl ImuSource {
    fn start(target: &str) -> Result<Self, String> {
        if target == "demo" {
            return Ok(Self {
                rx: std::sync::mpsc::channel().1,
                last_acc: [0.0, 0.0, 0.0],
                last_gyro: [0.0, 0.0, 0.0],
                integrator: imu::GyroIntegrator::new(16.4),
                demo: Some(imu::DemoImu::new(60.0)),
                demo_last: std::time::Instant::now(),
            });
        }
        // **用 serialport 打开**（它会在内部设置 DCB 波特率）。
        //
        // # 为什么不用 `std::fs::File::open`
        //
        // 实测：`File::open("\\.\COM6")` 打开后**没设波特率**，Windows
        // 默认 9600，而 STM32 发的是 115200 → 读到的是乱码/EOF，数据
        // 全丢（立方体不动）。`serialport` 会 SetCommState 把波特率
        // 设成 115200（并配 8N1 无流控）。
        let path = if target.starts_with(r"\\.\") || target.contains(':') {
            target.to_string()
        } else {
            format!(r"\\.\{target}")
        };
        let mut port = serialport::new(&path, 115_200)
            .timeout(std::time::Duration::from_millis(200))
            // 不动 DTR：很多 CH340 板把 DTR 接 STM32 的 NRST（一键下载
            // 电路），拉低会复位板子 → 一打开就把它弄停了。
            .dtr_on_open(false)
            .open()
            .map_err(|e| format!("打开串口 {path} 失败：{e}"))?;
        let (tx, rx) = std::sync::mpsc::channel::<([f64; 3], [f64; 3])>();
        std::thread::spawn(move || {
            use std::io::{BufRead, BufReader};
            let mut reader = BufReader::new(&mut port);
            let mut line = String::new();
            loop {
                line.clear();
                match reader.read_line(&mut line) {
                    Ok(0) => {
                        // 超时（200ms 没数据）或 EOF：继续等，不退出。
                        // （串口有超时时 read_line 返回 Ok(0)，不能当拔线。）
                        continue;
                    }
                    Ok(_) => {
                        // 优先按 STM32 格式（acc + gyro）解析；
                        // 解析出别的姿态格式（q / 欧拉角 / 加速度单值）
                        // 时，用 acc=(0,0,1)、gyro=0 占位并且**不积分**——
                        // 这种「纯姿态」源走 parse_line 直接出四元数。
                        if let Some(pair) = imu::split_acc_gyro(&line) {
                            let _ = tx.send(pair);
                        } else if let Some(q) = imu::parse_line(&line) {
                            // 把四元数也塞进通道：约定 gyro=NaN 表示「这是
                            // 直接给出的姿态，别再积分」。
                            let _ = tx.send(([q.w, q.x, q.y], [f64::NAN, f64::NAN, f64::NAN]));
                        }
                    }
                    Err(_) => std::thread::sleep(std::time::Duration::from_millis(5)),
                }
            }
        });
        Ok(Self {
            rx,
            last_acc: [0.0, 0.0, 0.0],
            last_gyro: [0.0, 0.0, 0.0],
            integrator: imu::GyroIntegrator::new(16.4), // MPU-6050 ±2000dps 常见灵敏度
            demo: None,
            demo_last: std::time::Instant::now(),
        })
    }

    /// 每帧取一次**姿态**（`dt` = 距上一帧秒数）。
    ///
    /// 串口 5 Hz 的数据每次来一对 (acc, gyro)：加速度给绝对倾角，
    /// 陀螺仪给角速度；用 `GyroIntegrator` 按帧积分出平滑姿态，
    /// 中间帧不会「卡住 200ms 再跳」。
    fn step(&mut self, dt: f64) -> imu::Quat {
        if let Some(demo) = &mut self.demo {
            let now = std::time::Instant::now();
            let dt = now.duration_since(self.demo_last).as_secs_f64().min(0.1);
            self.demo_last = now;
            return demo.step(dt);
        }
        // 清空积压，只留最后一个。
        while let Ok((acc, gyro)) = self.rx.try_recv() {
            if gyro[0].is_nan() {
                // 「纯姿态」源（四元数）：acc 三元素其实是 (w,x,y)
                // 不是加速度，无法转成倾角。这里把它当「零 gyro + 无倾角」，
                // 直接不更新（等价于保持上一帧）——纯姿态格式不该走串口
                // 通道，而是 parse_line 直出。实际影响：这条分支只在用户
                // 混用格式时出现。
                continue;
            }
            self.last_acc = acc;
            self.last_gyro = gyro;
        }
        // 要等真的有数据（acc 非零）才算「拿到第一帧」；否则首帧的
        // 零向量会被当成姿态，把 initialized 设成 true，后面的真数据
        // 就只能靠 0.02 的 correction 慢慢漂过来。
        let accel_quat =
            imu::Quat::from_accel(self.last_acc[0], self.last_acc[1], self.last_acc[2]);
        match accel_quat {
            Some(q) => self.integrator.step(self.last_gyro, q, dt),
            None => self.integrator.attitude, // 还没有数据：保持现状
        }
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.state.is_some() {
            return;
        }
        let window = Arc::new(
            event_loop
                .create_window(
                    Window::default_attributes()
                        .with_title("earth_rs — IMU 姿态（--imu <COM口|demo>）")
                        .with_inner_size(winit::dpi::LogicalSize::new(1000, 700)),
                )
                .expect("创建窗口"),
        );
        let size = window.inner_size();
        let state = pollster::block_on(State::new(
            window,
            (size.width, size.height),
            self.imu_target.clone(),
            self.gyro_scale,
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
                // C 键：**校准**——把当前姿态记作「基准」，之后的姿态相对它
                // 显示。（板子竖着放时也能让屏幕上的立方体正放。）
                if event.state == ElementState::Pressed
                    && matches!(event.physical_key, PhysicalKey::Code(KeyCode::KeyC))
                {
                    state.calibrate();
                }
            }
            WindowEvent::Resized(new_size) => {
                state.resize((new_size.width, new_size.height));
            }
            WindowEvent::RedrawRequested => {
                state.render();
                if let Some(path) = &self.screenshot {
                    self.frame_count += 1;
                    // 等够时间再截图：串口 5 Hz，30 帧在现代 GPU 上不到 0.2s
                    // ——还没收到数据就退出了（截图里立方体是初始姿态）。
                    // 所以要求「至少 40 帧 **且** 已过 1.2 秒」。
                    if self.frame_count >= 40 && self.start_time.elapsed().as_millis() >= 1200 {
                        let axes = imu::axes_world(state.last_quat);
                        println!(
                            "截图前姿态 q=({:+.3},{:+.3},{:+.3},{:+.3}) | X{:?} Y{:?} Z{:?}",
                            state.last_quat.w,
                            state.last_quat.x,
                            state.last_quat.y,
                            state.last_quat.z,
                            axes[0].map(|v| (v * 100.0).round() / 100.0),
                            axes[1].map(|v| (v * 100.0).round() / 100.0),
                            axes[2].map(|v| (v * 100.0).round() / 100.0),
                        );
                        state.save_screenshot(path);
                        event_loop.exit();
                        return;
                    }
                }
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
        imu_target: Option<String>,
        gyro_scale: f64,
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

        let size = (size.0.max(1), size.1.max(1));
        let config = render_wgpu::WgpuGpu::choose_surface_config(&surface, adapter, size.0, size.1);
        surface.configure(&device, &config);
        log::info!(
            "surface: {:?} {}×{}",
            config.format,
            config.width,
            config.height
        );

        let info = gpu.adapter_info();
        let renderer =
            SceneRenderer::new(&device, &queue, config.format, size, info.max_sample_count);

        // 场景：受 IMU 驱动的立方体 + 参考地平面。
        let mut scene = Scene::new();
        let mut resources = Resources::new();
        scene.add(Node {
            payload: Some(Payload::Light(Light::sun())),
            name: "sun".into(),
            ..Default::default()
        });
        scene.add(Node {
            payload: Some(Payload::Light(Light::ambient())),
            name: "ambient".into(),
            ..Default::default()
        });

        let cube_mat = resources.add_material(Material::solid(Vec4::new(0.85, 0.55, 0.28, 1.0)));
        let cube_geo = resources
            .add_geometry(Geometry {
                material: cube_mat,
                ..render_core::unit_cube()
            })
            .expect("立方体几何合法");
        let imu_node = scene.add_child_with_radius(
            scene.root(),
            Node {
                local_transform: DMat4::IDENTITY,
                payload: Some(Payload::Geometry(cube_geo)),
                name: "imu-cube".into(),
                ..Default::default()
            },
            render_core::unit_cube().bounding_radius(),
        );

        // **3 个坐标轴**（红 X / 绿 Y / 蓝 Z）：细长的杆，从原点伸出。
        // 用 `unit_cube()` 缩放得到（沿各轴 1.8 长、0.06 粗）。用 unlit
        // 材质，否则背光面会发黑看不清。
        // **世界坐标轴**（红 X / 绿 Y / 蓝 Z）：粗 0.16、长 2.2，从原点
        // 向外伸。挂在 `scene.root()` 上（**不跟立方体转**）——它们是
        // 「世界参考方向」，立方体转的时候轴不动，方便对比。
        // （之前挂在 imu_node 下会跟着转，且 0.08 太细看不清。）
        let axis_specs: [(Vec4, [f64; 3], f64, &str); 3] = [
            (
                Vec4::new(1.0, 0.15, 0.15, 1.0),
                [2.2, 0.16, 0.16],
                1.1,
                "axis-x",
            ),
            (
                Vec4::new(0.15, 1.0, 0.15, 1.0),
                [0.16, 2.2, 0.16],
                1.1,
                "axis-y",
            ),
            (
                Vec4::new(0.2, 0.45, 1.0, 1.0),
                [0.16, 0.16, 2.2],
                1.1,
                "axis-z",
            ),
        ];
        for (color, scale, along, name) in axis_specs {
            let s = DVec3::new(scale[0], scale[1], scale[2]);
            let t = match name {
                "axis-x" => DVec3::new(along, 0.0, 0.0),
                "axis-y" => DVec3::new(0.0, along, 0.0),
                _ => DVec3::new(0.0, 0.0, along),
            };
            // 每根轴用两条：一条沿轴、一条在原点补一个小方块（原点标记）？
            // 简化：就一根细杆。
            let mat = resources.add_material(Material::unlit(color));
            let geo = resources
                .add_geometry(Geometry {
                    material: mat,
                    ..render_core::unit_cube()
                })
                .expect("轴几何合法");
            // 挂在 **scene.root()**（世界坐标，不跟立方体转）。
            scene.add_child_with_radius(
                scene.root(),
                Node {
                    local_transform: DMat4::from_scale_rotation_translation(s, DQuat::IDENTITY, t),
                    payload: Some(Payload::Geometry(geo)),
                    name: name.into(),
                    ..Default::default()
                },
                render_core::unit_cube().bounding_radius() * 2.0,
            );
        }

        let ground_mat = resources.add_material(Material::solid(Vec4::new(0.22, 0.42, 0.55, 1.0)));
        let ground_geo = resources
            .add_geometry(Geometry {
                material: ground_mat,
                ..render_core::unit_cube()
            })
            .expect("地面几何合法");
        scene.add_child_with_radius(
            scene.root(),
            Node {
                local_transform: DMat4::from_scale_rotation_translation(
                    DVec3::new(6.0, 0.08, 6.0),
                    DQuat::IDENTITY,
                    DVec3::new(0.0, -1.6, 0.0),
                ),
                payload: Some(Payload::Geometry(ground_geo)),
                name: "ground".into(),
                ..Default::default()
            },
            render_core::unit_cube().bounding_radius() * 6.0,
        );

        // 相机：固定机位看立方体 + 三根世界轴（俯视一点，能同时看到
        // 红 X / 绿 Y / 蓝 Z 三根轴）。
        let eye = DVec3::new(4.2, 3.6, 5.6);
        let target = DVec3::new(0.2, 0.7, 0.0);
        let camera = Camera::new(
            eye,
            target,
            DVec3::Y,
            Camera::fov_y_from_horizontal(60f64.to_radians(), size),
            size,
        );

        // IMU 源。
        let mut imu = match &imu_target {
            Some(t) => ImuSource::start(t)?,
            None => ImuSource::start("demo")?,
        };
        imu.integrator.lsb_per_dps = gyro_scale;
        log::info!("陀螺仪换算系数：{gyro_scale}（°/s → 读数 的除数）");
        log::info!(
            "IMU 源：{}",
            imu_target
                .as_deref()
                .unwrap_or("demo（未指定 --imu，默认模拟）")
        );

        let hud = hud::HudRenderer::new(&device, &queue, config.format);

        Ok(Self {
            window,
            surface,
            device,
            queue,
            config,
            renderer,
            scene,
            resources,
            imu_node,
            camera,
            imu,
            last_frame: std::time::Instant::now(),
            last_print: std::time::Instant::now(),
            last_quat: imu::Quat::IDENTITY,
            calib: imu::Quat::IDENTITY,
            hud,
            hud_ready: false,
        })
    }

    /// 校准：把当前姿态记为基准（之后显示相对它）。
    fn calibrate(&mut self) {
        // calib = current⁻¹（共轭）。
        let q = self.last_quat;
        self.calib = imu::Quat::new(q.w, -q.x, -q.y, -q.z);
        log::info!("已校准：当前姿态记作基准（C 键）");
    }

    fn resize(&mut self, size: (u32, u32)) {
        let w = size.0.max(1);
        let h = size.1.max(1);
        self.config.width = w;
        self.config.height = h;
        self.surface.configure(&self.device, &self.config);
        self.renderer.resize(&self.device, (w, h));
        self.camera.viewport = (w, h);
        self.camera.fov_y = Camera::fov_y_from_horizontal(60f64.to_radians(), (w, h));
    }

    fn render(&mut self) {
        // 1) 每帧取一次姿态（陀螺仪积分 + 加速度计校正）并写进节点。
        let now = std::time::Instant::now();
        let dt = now.duration_since(self.last_frame).as_secs_f64().min(0.1);
        self.last_frame = now;
        let q = self.imu.step(dt);
        self.last_quat = q;
        // 显示姿态 = 校准逆 × 当前姿态（校准前 calib = 单位四元数，不改变）。
        let shown = imu::mul_quat(self.calib, q);
        if let Some(node) = self.scene.get_mut(self.imu_node) {
            // 立方体只改旋转、不改位置。
            node.local_transform = DMat4::from_quat(shown.to_glam());
        }

        // 2) 画一帧。
        let frame = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(f)
            | wgpu::CurrentSurfaceTexture::Suboptimal(f) => f,
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                self.surface.configure(&self.device, &self.config);
                match self.surface.get_current_texture() {
                    wgpu::CurrentSurfaceTexture::Success(f)
                    | wgpu::CurrentSurfaceTexture::Suboptimal(f) => f,
                    other => {
                        log::warn!("取不到纹理：{other:?}");
                        return;
                    }
                }
            }
            wgpu::CurrentSurfaceTexture::Timeout => return,
            wgpu::CurrentSurfaceTexture::Occluded => return,
            wgpu::CurrentSurfaceTexture::Validation => return,
        };
        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("imu-demo"),
            });
        self.renderer.draw(&mut render_scene::FrameContext {
            device: &self.device,
            queue: &self.queue,
            scene: &self.scene,
            resources: &self.resources,
            camera: &self.camera,
            target: &view,
            encoder: &mut encoder,
        });

        // 2.5) **屏幕 HUD**：把 IMU 数据实时画到左上角（LoadOp::Load，
        // 叠在 3D 画面之上）。每隔 250ms 更新一次文字。
        if self.last_print.elapsed().as_millis() >= 250 || !self.hud_ready {
            self.hud_ready = true;
            let axes = imu::axes_world(shown);
            let fmt = |a: [f64; 3]| format!("{:+.2},{:+.2},{:+.2}", a[0], a[1], a[2]);
            let a = self.imu.last_acc;
            let g = self.imu.last_gyro;
            self.hud.set_lines(&[
                format!(
                    "COM6  acc({:+.2},{:+.2},{:+.2})  gyro({:+.2},{:+.2},{:+.2})",
                    a[0], a[1], a[2], g[0], g[1], g[2]
                ),
                format!(
                    "q=({:+.3},{:+.3},{:+.3},{:+.3})",
                    shown.w, shown.x, shown.y, shown.z
                ),
                format!(
                    "X({}) Y({}) Z({})",
                    fmt(axes[0]),
                    fmt(axes[1]),
                    fmt(axes[2])
                ),
            ]);
        }
        self.hud.prepare(&self.queue);
        self.hud.draw(&mut encoder, &view);

        self.queue.submit([encoder.finish()]);
        self.queue.present(frame);

        // 3) 标题栏显示姿态（无屏幕看日志也能确认数据在变）。
        let now = std::time::Instant::now();
        let dt = now.duration_since(self.last_print);
        if dt.as_millis() >= 250 {
            self.last_print = now;
            // **实时打印 XYZ 轴**（每 250ms 一次，直接写 stdout，不需要
            // 额外开关）：三个轴（传感器本地 X/Y/Z）在世界里指哪。
            let axes = imu::axes_world(shown);
            let fmt = |a: [f64; 3]| format!("({:+.2},{:+.2},{:+.2})", a[0], a[1], a[2]);
            println!(
                "IMU q=({:+.3},{:+.3},{:+.3},{:+.3}) | X{} Y{} Z{} | acc{} gyro{}",
                self.last_quat.w,
                self.last_quat.x,
                self.last_quat.y,
                self.last_quat.z,
                fmt(axes[0]),
                fmt(axes[1]),
                fmt(axes[2]),
                fmt(self.imu.last_acc),
                fmt(self.imu.last_gyro),
            );
            self.window.set_title(&format!(
                "earth_rs — IMU 姿态 | q=({:.3},{:.3},{:.3},{:.3})",
                self.last_quat.w, self.last_quat.x, self.last_quat.y, self.last_quat.z
            ));
        }
    }

    /// 把当前画面存成 PNG（`--screenshot` 用，无头验证）。
    fn save_screenshot(&mut self, path: &str) {
        let w = self.config.width;
        let h = self.config.height;
        let tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("shot"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.config.format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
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
            camera: &self.camera,
            target: &view,
            encoder: &mut enc,
        });
        // 截图路径也要叠 HUD（与窗口里看到的一致）。
        self.hud.prepare(&self.queue);
        self.hud.draw(&mut enc, &view);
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
        let mut pixels = Vec::with_capacity((w * h * 4) as usize);
        let row = w * 4;
        for y in 0..h {
            pixels.extend_from_slice(&data[(y * padded) as usize..(y * padded + row) as usize]);
        }
        drop(data);
        buf.unmap();
        // 交换链格式可能是 BGRA，转成 RGBA 再写 PNG。
        if matches!(
            self.config.format,
            wgpu::TextureFormat::Bgra8UnormSrgb | wgpu::TextureFormat::Bgra8Unorm
        ) {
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
            Ok(mut wr) => match wr.write_image_data(&pixels) {
                Ok(()) => log::info!("已存 {path}（{w}×{h}）"),
                Err(e) => log::error!("写 PNG 失败：{e}"),
            },
            Err(e) => log::error!("PNG 头失败：{e}"),
        }
    }
}

fn main() {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();
    let args: Vec<String> = std::env::args().collect();
    let imu_target = args
        .iter()
        .position(|a| a == "--imu")
        .and_then(|i| args.get(i + 1).cloned())
        .or_else(|| {
            // `imu-demo COM3` 这种位置参数也接受。
            args.iter().skip(1).find(|a| !a.starts_with("--")).cloned()
        });
    let screenshot = args
        .iter()
        .position(|a| a == "--screenshot")
        .and_then(|i| args.get(i + 1).cloned());
    // `--gyro-scale <f>`：陀螺仪读数是「每度/秒多少原始单位」。
    // 固件若已输出 °/s，传 1（默认）；若是 LSB（MPU-6050 ±2000dps
    // 常见 16.4），传 16.4。
    let gyro_scale = args
        .iter()
        .position(|a| a == "--gyro-scale")
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse::<f64>().ok())
        .unwrap_or(1.0);

    let event_loop = EventLoop::new().expect("创建事件循环");
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = App {
        state: None,
        imu_target,
        screenshot,
        frame_count: 0,
        gyro_scale,
        start_time: std::time::Instant::now(),
    };
    event_loop.run_app(&mut app).expect("事件循环运行");
}
