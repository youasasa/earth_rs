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

use glam::{DMat4, DVec3, Vec4};
use render_core::{Camera, Geometry, Handle, Material, Node, Payload, Resources, Scene};
// `adapter_info` / `raw_*` 是 `Gpu` trait 的方法，必须导入 trait。
use render_gpu::Gpu;
use render_scene::SceneRenderer;
use std::sync::Arc;
use winit::application::ApplicationHandler;
use winit::event::{ElementState, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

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

    let event_loop = EventLoop::new().expect("创建事件循环");
    // 持续重绘：立方体在转，每帧都要画。
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = App {
        state: None,
        screenshot,
        frame_count: 0,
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
    cube: Handle,
    spin: f64,
    /// 上一帧时间（算 dt）。
    last_frame: std::time::Instant,
    /// 最近一次测得的帧率（每秒更新一次）。
    fps: f32,
    fps_frames: u32,
    fps_timer: std::time::Instant,
    /// 上一帧拿到的是 `Suboptimal`，下帧前要重配交换链。
    pending_reconfigure: bool,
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
                        .with_title("earth_rs — 旋转立方体")
                        .with_inner_size(winit::dpi::LogicalSize::new(1000, 700)),
                )
                .expect("创建窗口"),
        );

        let size = window.inner_size();
        let state =
            pollster::block_on(State::new(window, (size.width, size.height))).expect("初始化 GPU");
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
            }
            WindowEvent::Resized(new_size) => {
                state.resize((new_size.width, new_size.height));
            }
            WindowEvent::RedrawRequested => {
                state.render();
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
    async fn new(window: Arc<Window>, size: (u32, u32)) -> Result<Self, String> {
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
        let config = render_wgpu::WgpuGpu::choose_surface_config(&surface, adapter, size.0, size.1);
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
        let renderer = SceneRenderer::new(&device, config.format, size, info.max_sample_count);
        log::info!(
            "抗锯齿：{}x MSAA（设备最高支持 {}x）",
            renderer.sample_count(),
            info.max_sample_count
        );

        // 搭场景：一个立方体 + 一盏太阳光。
        let mut scene = Scene::new();
        let mut resources = Resources::new();
        let mat = resources.add_material(Material::solid(Vec4::new(0.85, 0.55, 0.28, 1.0)));
        let mut cube = Geometry {
            material: mat,
            ..render_core::unit_cube()
        };
        cube.name = "cube".into();
        let geo = resources
            .add_geometry(cube)
            .map_err(|e| format!("立方体几何非法：{e}"))?;
        resources.add_light(render_core::Light::sun());

        let cube = scene.add(Node {
            payload: Some(Payload::Geometry(geo)),
            name: "cube".into(),
            ..Default::default()
        });
        log::info!(
            "场景就绪：{} 个节点、{} 个几何、{} 个材质",
            scene.len(),
            resources.geometry_count(),
            resources.material_count()
        );

        Ok(Self {
            window,
            surface,
            device,
            queue,
            config,
            renderer,
            scene,
            resources,
            cube,
            spin: 0.0,
            last_frame: std::time::Instant::now(),
            fps: 0.0,
            fps_frames: 0,
            fps_timer: std::time::Instant::now(),
            pending_reconfigure: false,
        })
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
        let camera = Camera::new(
            DVec3::new(2.2, 1.6, 3.0),
            DVec3::ZERO,
            DVec3::Y,
            Camera::fov_y_from_horizontal(90f64.to_radians(), viewport),
            viewport,
        );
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

    fn render(&mut self) {
        if self.pending_reconfigure {
            self.pending_reconfigure = false;
            self.surface.configure(&self.device, &self.config);
        }
        let now = std::time::Instant::now();
        let dt = (now - self.last_frame).as_secs_f64().min(0.1);
        self.last_frame = now;

        // 转起来。
        self.spin += dt * SPIN_SPEED;
        if let Some(node) = self.scene.get_mut(self.cube) {
            node.local_transform =
                DMat4::from_rotation_y(self.spin) * DMat4::from_rotation_x(self.spin * 0.6);
        }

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
                        return;
                    }
                }
            }
            wgpu::CurrentSurfaceTexture::Timeout => {
                log::warn!("取纹理超时");
                return;
            }
            wgpu::CurrentSurfaceTexture::Occluded => {
                // 窗口被遮挡：什么都不做，等下一帧。
                return;
            }
            wgpu::CurrentSurfaceTexture::Validation => {
                log::error!("交换链校验失败（配置与窗口不匹配）");
                return;
            }
        };

        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        // 相机：站在斜上方看原点。
        let viewport = (self.config.width.max(1), self.config.height.max(1));
        let camera = Camera::new(
            DVec3::new(2.2, 1.6, 3.0),
            DVec3::ZERO,
            DVec3::Y,
            // 用垂直 fov；按宽高比把「90° 水平 fov」换算过来。
            // 直接写 90° 会因为 fov 定义在宽侧而让画面畸变（v1 踩过）。
            Camera::fov_y_from_horizontal(90f64.to_radians(), viewport),
            viewport,
        );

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
                "earth_rs — 立方体 | {:.0} fps | {} draw / {} tri",
                self.fps, self.renderer.draw_calls, self.renderer.triangles
            ));
        }
    }
}
