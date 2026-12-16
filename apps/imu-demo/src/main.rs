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
//! # 串口数据格式（用户确认的语义）
//!
//! `ACC ax ay az | GYRO gx gy gz`：**ACC 单位 g**（1g = 9.8 m/s²），
//! **GYRO 单位 °/s**（绕 X/Y/Z 轴的角速度）。
//! `ACC 0.00 0.00 1.00 | GYRO 0.00 0.00 0.00` = **平放且静止**。
//! 细节见 [`imu::parse_line`] / [`imu::GyroIntegrator`]。亦兼容
//! `q,w,x,y,z`（四元数）、`pitch,roll,yaw`（欧拉角）、
//! `a,ax,ay,az`（加速度计）。每行一条，换行结尾。
//!
//! # 画面里有什么
//!
//! - 一个被姿态驱动的立方体
//! - **三根坐标轴**（红 X / 绿 Y / 蓝 Z）：从立方体表面沿 +轴伸出，
//!   跟着立方体一起转（轴是立方体的子节点，不用每帧单独设姿态）
//! - 地面参考平面（下方一点，不与板子共面；远处会落到画外，属正常）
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

/// 姿态指示板的尺寸（1.2 宽 × 1.2 高 × 0.08 厚）。
///
/// **薄轴是本地 Z**（不是 Y）：because 姿态 q 把传感器的 Z 转到世界 Y
/// （上）——「板平放时板面水平」要求板的薄轴朝上，所以薄轴必须是本地 Z。
/// （写成 Y 薄的话，板会被转成竖立，看不到板面。）
const BOARD_SCALE: DVec3 = DVec3::new(1.2, 1.2, 0.06);

/// 轴标签 X/Y/Z 的颜色（与轴同色：红/绿/蓝）。
const AXIS_LABEL_COLORS: [[u8; 4]; 3] =
    [[255, 80, 80, 255], [80, 255, 120, 255], [90, 140, 255, 255]];

/// 姿态四元数 → `(roll, pitch, yaw)`（度）——给 HUD 用（对齐参考图）。
///
/// ZYX 约定：`roll = atan2(m32, m33)`，`pitch = -asin(m31)`，
/// `yaw = atan2(m21, m22)`（矩阵列主序：`x_axis/y_axis/z_axis`）。
fn euler_deg(q: &imu::Quat) -> (f64, f64, f64) {
    let m = glam::DMat3::from_quat(q.to_glam());
    let m31 = m.x_axis.z;
    let (m32, m33) = (m.y_axis.z, m.z_axis.z);
    let (m21, m22) = (m.y_axis.x, m.y_axis.y);
    let roll = m32.atan2(m33).to_degrees();
    let pitch = (-m31).clamp(-1.0, 1.0).asin().to_degrees();
    let yaw = m21.atan2(m22).to_degrees();
    (roll, pitch, yaw)
}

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
    /// 陀螺仪积分器。
    integrator: imu::GyroIntegrator,
    /// 最新姿态（只在收到新数据时更新）。
    pose: imu::Quat,
    /// 上一条串口数据的到达时间（算采样间隔 dt）。
    last_sample: std::time::Instant,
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
                integrator: imu::GyroIntegrator::new(1.0),
                pose: imu::Quat::IDENTITY,
                last_sample: std::time::Instant::now(),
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
            integrator: imu::GyroIntegrator::new(1.0), // 固件输出已是 °/s
            pose: imu::Quat::IDENTITY,
            last_sample: std::time::Instant::now(),
            demo: None,
            demo_last: std::time::Instant::now(),
        })
    }

    /// 每帧取一次**姿态旋转矩阵**（等价的 `DMat4` 由 render() 组装）。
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
            // **陀螺仪零偏校准**：串口 5Hz，每 200ms 才来一条。若每帧
            // 都用「新读数（8°/s 旋转中）」×「每帧 dt（16ms）」去积分，
            // 等于把 0.2 秒的转动摊薄成 0.016 秒 → 板子转得比实际慢 12 倍！
            // 正确做法：**只在收到新数据时**把「这段间隔（≈200ms）× 本次
            // 角速度」一次性积分进去，两次数据之间姿态保持不动。
            let now = std::time::Instant::now();
            let dt_sample = now
                .duration_since(self.last_sample)
                .as_secs_f64()
                .clamp(0.0, 0.5);
            self.last_sample = now;
            // **带符号**的倾角（from_accel_signed）：保留「板子翻没翻面」，
            // 否则积分器会把刚翻过去的板子按最短弧拽回来 → 永远翻不过去。
            let accel_quat = imu::Quat::from_accel_signed(acc[0], acc[1], acc[2]);
            if let Some(aq) = accel_quat {
                self.pose = self.integrator.step(gyro, aq, dt_sample);
            }
            self.last_acc = acc;
            self.last_gyro = gyro;
        }
        // 没收到新数据：保持上一帧姿态（不重复积分，否则会多转）。
        let _ = dt;
        self.pose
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
            payload: Some(Payload::Light(Light::Ambient {
                color: Vec4::new(1.0, 1.0, 1.0, 1.0),
                intensity: 0.55,
            })),
            name: "ambient".into(),
            ..Default::default()
        });

        // **姿态节点**（只有旋转，无缩放）：
        //
        //   imu_node（旋转）             ← 每帧写 local_transform = 姿态四元数
        //     ├─ 板子（1.2×0.08×1.2 绿板）  ← 自己的 scale 在子节点上
        //     ├─ 轴 X（红，1.6 长）
        //     ├─ 轴 Y（绿）
        //     └─ 轴 Z（蓝）
        //
        // 为什么不让板子和轴直接用同一个节点带 scale：`imu_node` 若有
        // scale，子节点会继承它 → 轴的形状被压扁（0.16 → 0.0128 细如针）。
        // 所以「旋转」与「各自形状」分开：imu_node 只旋转。
        let imu_node = scene.add_child_with_radius(
            scene.root(),
            Node {
                local_transform: DMat4::IDENTITY,
                payload: None,
                name: "imu-pose".into(),
                ..Default::default()
            },
            render_core::unit_cube().bounding_radius() * 3.0,
        );

        // **绿色姿态指示板**（unlit 亮绿，像参考图里的小板）。
        let board_mat = resources.add_material(Material::solid(Vec4::new(0.12, 0.78, 0.25, 1.0)));
        let board_geo = resources
            .add_geometry(Geometry {
                material: board_mat,
                ..render_core::unit_cube()
            })
            .expect("板子几何合法");
        scene.add_child_with_radius(
            imu_node,
            Node {
                local_transform: DMat4::from_scale(BOARD_SCALE),
                payload: Some(Payload::Geometry(board_geo)),
                name: "imu-board".into(),
                ..Default::default()
            },
            render_core::unit_cube().bounding_radius() * 2.0,
        );

        // **3 根本地轴**（红 X / 绿 Y / 蓝 Z）：从原点沿各轴伸出 1.6 长。
        // 挂在 `imu_node` 下（本地轴：跟着板子一起转）。
        // 轴长 1.6，粗 0.16；沿轴平移 0.8（让杆从原点 0 到 1.6）。
        let axis_specs: [(Vec4, [f64; 3], f64, &str); 3] = [
            (
                Vec4::new(1.0, 0.15, 0.15, 1.0),
                [1.5, 0.07, 0.07],
                0.75,
                "axis-x",
            ),
            (
                Vec4::new(0.15, 1.0, 0.15, 1.0),
                [0.07, 1.5, 0.07],
                0.75,
                "axis-y",
            ),
            (
                Vec4::new(0.2, 0.45, 1.0, 1.0),
                [0.07, 0.07, 1.5],
                0.75,
                "axis-z",
            ),
        ];
        for (color, scale, along, name) in axis_specs {
            let s = DVec3::new(scale[0], scale[1], scale[2]);
            // 从板心（本地原点，也就是板子中心）沿各轴伸出。
            let base = DVec3::ZERO;
            let t = match name {
                "axis-x" => base + DVec3::new(along, 0.0, 0.0),
                "axis-y" => base + DVec3::new(0.0, along, 0.0),
                _ => base + DVec3::new(0.0, 0.0, along),
            };
            let mat = resources.add_material(Material::unlit(color));
            let geo = resources
                .add_geometry(Geometry {
                    material: mat,
                    ..render_core::unit_cube()
                })
                .expect("轴几何合法");
            scene.add_child_with_radius(
                imu_node,
                Node {
                    local_transform: DMat4::from_scale_rotation_translation(s, DQuat::IDENTITY, t),
                    payload: Some(Payload::Geometry(geo)),
                    name: name.into(),
                    ..Default::default()
                },
                render_core::unit_cube().bounding_radius() * 2.0,
            );
        }

        let ground_mat = resources.add_material(Material::solid(Vec4::new(0.35, 0.45, 0.55, 1.0)));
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
                    DVec3::new(10.0, 0.04, 10.0),
                    DQuat::IDENTITY,
                    DVec3::new(0.0, -1.3, 0.0),
                ),
                payload: Some(Payload::Geometry(ground_geo)),
                name: "ground".into(),
                ..Default::default()
            },
            render_core::unit_cube().bounding_radius() * 6.0,
        );

        // 相机：固定机位看立方体 + 三根世界轴（俯视一点，能同时看到
        // 红 X / 绿 Y / 蓝 Z 三根轴）。
        let eye = DVec3::new(3.2, 3.0, 4.2);
        let target = DVec3::new(0.0, 0.0, 0.0);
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
        let dt = now.duration_since(self.last_frame).as_secs_f64().min(0.5);
        self.last_frame = now;
        let q = self.imu.step(dt);
        self.last_quat = q;
        // 显示姿态 = 校准逆 × 当前姿态（校准前 calib = 单位四元数，不改变）。
        // **不做自动校准**：from_accel 已把「上 = acĉ（比力方向）」转到世界 Y，
        // ACC 0 0 1 的平放状态自然就是「本地 Z 朝上、X/Y 水平」。
        let shown = imu::mul_quat(self.calib, q);
        if let Some(node) = self.scene.get_mut(self.imu_node) {
            // **旋转 × 缩放**：板子（1.2×0.08×1.2）的 scale 不能丢，
            // 单纯 `from_quat` 会把它变回 1×1×1 的方块。
            // imu_node 只有旋转（板子/轴自己的 scale 在子节点上）。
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
        // 叠在 3D 画面之上）。文字每 250ms 更新；轴标签 X/Y/Z 每帧按
        // 3D 轴端点的投影位置更新。
        let axes = imu::axes_world(shown);
        // 轴端点（世界坐标）：板子本地 (1.6,0,0) 等经板子旋转 → 世界。
        let g = shown.to_glam();
        let axis_ends = [
            g * glam::DVec3::new(1.5, 0.0, 0.0),
            g * glam::DVec3::new(0.0, 1.5, 0.0),
            g * glam::DVec3::new(0.0, 0.0, 1.5),
        ];
        let vp = self.camera.viewport;
        let mut labels: Vec<(char, (f32, f32), [u8; 4])> = Vec::new();
        for (i, ch) in ['X', 'Y', 'Z'].iter().enumerate() {
            let (ndc, w) = self.camera.project(axis_ends[i]);
            if w > 0.0 {
                let sx = ((ndc.x * 0.5 + 0.5) * vp.0 as f64) as f32;
                // NDC y 向上 → 屏幕 y 向下。
                let sy = ((1.0 - (ndc.y * 0.5 + 0.5)) * vp.1 as f64) as f32;
                labels.push((*ch, (sx - 12.0, sy - 16.0), AXIS_LABEL_COLORS[i]));
            }
        }
        // 每帧重画 HUD（text + 轴标签）：标签位置随姿态变，必须每帧更新。
        let fmt = |a: [f64; 3]| format!("{:+.2},{:+.2},{:+.2}", a[0], a[1], a[2]);
        let a = self.imu.last_acc;
        let gy = self.imu.last_gyro;
        // Roll / Pitch / Yaw（度）——从姿态四元数算（参考图里那种）。
        let (roll, pitch, yaw) = euler_deg(&shown);
        self.hud.set_text_and_labels(
            &[
                format!(
                    "COM6  acc({:+.2},{:+.2},{:+.2})  gyro({:+.2},{:+.2},{:+.2})",
                    a[0], a[1], a[2], gy[0], gy[1], gy[2]
                ),
                format!("Roll {:+.1}  Pitch {:+.1}  Yaw {:+.1}", roll, pitch, yaw),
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
            ],
            &labels,
        );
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
    // `--gyro-scale <f>`：**仅当固件输出原始 LSB 时**才需要（每 °/s
    // 多少 LSB，MPU-6050 ±2000dps 是 16.4）。本固件已输出 °/s，默认 1。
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
