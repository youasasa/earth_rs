//! Web 端（wasm32）：`<canvas>` + WebGPU。
//!
//! # 与 desktop 的关系
//!
//! **渲染和相机逻辑一行都不重写**——全部来自 `render-*` crate：
//!
//! | 职责 | 谁做 |
//! | --- | --- |
//! | 场景图 / 遍历 / bins / Command | `render-core` + `render-scene` |
//! | 拖拽 / 滚轮 / 捏合的手感 | `render-core::interaction::InputState` |
//! | GPU 后端 | `render-wgpu`（wgpu 自己处理 WebGPU/WebGL 差异）|
//! | **canvas、DOM 事件、requestAnimationFrame** | **本文件** |
//!
//! # 为什么桌面那份事件代码不能直接复用
//!
//! winit 的 `WindowEvent` 是 winit 私有类型，浏览器里拿不到——浏览器给
//! 的是 `pointerdown` / `pointermove` / `wheel` 等 DOM 事件。两者到
//! `InputState` 的**映射**不同，这是必要的平台差异，无法再削。
//!
//! 但**映射之后的每一步（归一化、首次进入、钳制、相机公式）完全共用**，
//! 所以三端手感一致。
//!
//! # 异步
//!
//! Web 上 `request_adapter` / `request_device` 都是异步的，单线程 wasm
//! 里没有阻塞等待的办法。所以初始化写成 `async`，由
//! `wasm_bindgen_futures::spawn_local` 驱动。

#![cfg(target_arch = "wasm32")]

use glam::DVec3;
use render_core::interaction::PointerButton;
use render_core::{CameraController, Material, Payload, Resources, Scene};
use render_scene::SceneRenderer;
use std::cell::RefCell;
use std::rc::Rc;
use wasm_bindgen::prelude::*;
use web_sys::{HtmlCanvasElement, WheelEvent};

/// 引擎状态。
///
/// 生命周期由 JS 侧持有的 [`WebApp`] 管：init 时建、`requestAnimationFrame`
/// 回调里更新。
struct WebState {
    device: wgpu::Device,
    queue: wgpu::Queue,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    renderer: SceneRenderer,
    scene: Scene,
    resources: Resources,
    controller: CameraController,
    input: render_core::interaction::InputState,
    /// 窗口尺寸（物理像素）。
    size: (u32, u32),
    /// 立方体节点（每帧转一点）。
    cube: render_core::Handle,
    /// 是否在拖拽（拖拽时暂停自动旋转，方便观察）。
    interacting: bool,
    /// 帧计数。
    frame: u64,
}

impl WebState {
    fn draw(&mut self) {
        // 自动旋转（用户交互时暂停）。
        let angle = self.frame_angle();
        if !self.interacting
            && let Some(node) = self.scene.get_mut(self.cube)
        {
            node.local_transform = glam::DMat4::from_rotation_y(angle);
        }

        // wgpu 31 的 `get_current_texture` 返回枚举（不是 `Result`）。
        // 分支处理与 `cube-desktop` 完全一致——两处不该有差异。
        let frame = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(f) => f,
            // 过时但仍可画：画完这一帧，下一帧重配。
            wgpu::CurrentSurfaceTexture::Suboptimal(f) => f,
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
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
            // 被遮挡：什么都不做，等下一帧。
            wgpu::CurrentSurfaceTexture::Occluded => return,
            wgpu::CurrentSurfaceTexture::Validation => {
                log::error!("交换链校验失败（配置与 canvas 不匹配）");
                return;
            }
        };
        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("web frame"),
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
        // wgpu 31 里 `SurfaceTexture` 没有 `present()`——**drop 时呈现**。
        // 显式写一句说明，免得以后有人以为漏了。
        drop(frame);
        self.frame += 1;
    }

    fn frame_angle(&self) -> f64 {
        // 每帧 0.01 弧度。`requestAnimationFrame` 在 60fps 下大约
        // 0.6 弧度/秒——比 desktop 的固定步长更慢一点，因为浏览器
        // 刷新率不固定，用帧数就够了（本引擎的动画都按帧推进）。
        self.frame as f64 * 0.01
    }
}

/// JS 侧持有的应用句柄。
#[wasm_bindgen]
pub struct WebApp {
    state: Rc<RefCell<Option<WebState>>>,
}

#[wasm_bindgen]
impl WebApp {
    /// 初始化：拿 canvas、要 GPU 设备、建场景。
    ///
    /// # 为什么是 `async`
    ///
    /// Web 上 `request_adapter` / `request_device` 都是 Promise。
    /// 单线程 wasm 里没有任何阻塞等待的手段，只能 `await`。
    #[wasm_bindgen(constructor)]
    pub async fn new(canvas_id: &str) -> Result<WebApp, JsValue> {
        // **用裸 `console.log` 打第一条**——此时 `log` 还没装好，
        // 它里面所有 `log::info!` 都是空操作。
        //
        // 这条日志的作用是「证明 `new()` 真的进来了」。如果控制台里连它
        // 都没有，说明失败发生在构造函数的 JS 胶水层（类型转换 / Promise
        // 拒绝），不在 Rust 代码里。
        // 装 logger——早于任何 GPU 调用。
        init_logger();

        let window = web_sys::window().ok_or_else(|| JsValue::from_str("没有 window"))?;
        let document = window
            .document()
            .ok_or_else(|| JsValue::from_str("没有 document"))?;
        let canvas = document
            .get_element_by_id(canvas_id)
            .ok_or_else(|| JsValue::from_str(&format!("找不到 #{canvas_id}")))?
            .dyn_into::<HtmlCanvasElement>()?;

        // 尺寸：用 `clientWidth/Height`（CSS 像素）乘 devicePixelRatio
        // 才是物理像素。**不能用 `width/height`**——那是渲染分辨率，
        // 会被下面的赋值覆盖。
        let dpr = window.device_pixel_ratio();
        let css_w = canvas.client_width().max(1) as u32;
        let css_h = canvas.client_height().max(1) as u32;
        let size = (
            ((css_w as f64 * dpr) as u32).max(1),
            ((css_h as f64 * dpr) as u32).max(1),
        );
        canvas.set_width(size.0);
        canvas.set_height(size.1);

        // **用 `render-wgpu` 的 `new_device`，不要自己建 instance/adapter/device。**
        //
        // 那一层已经把「选后端 / 要设备 / 选限制」封装好了，桌面和 Web
        // 走同一条路径——写两遍必然在某个 wgpu 版本升级时分叉。
        //
        // Web 上 `new_device` 内部会走 `request_adapter` + `request_device`
        // （都是 Promise），所以这里是 `.await`。
        // 与 desktop 同一套字段（wgpu 31 的 `InstanceDescriptor` 没有
        // `Default`，也没有 `from_env_or_default`）。
        // Web 上只留 BROWSER_WEBGPU / GL 两个后端——Vulkan/DX12 在浏览器
        // 里不存在，列上反而让 `request_adapter` 多试几轮。
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::BROWSER_WEBGPU | wgpu::Backends::GL,
            flags: wgpu::InstanceFlags::default(),
            memory_budget_thresholds: wgpu::MemoryBudgetThresholds::default(),
            backend_options: wgpu::BackendOptions::default(),
            display: None,
        });
        let surface = instance
            .create_surface(wgpu::SurfaceTarget::Canvas(canvas.clone()))
            .map_err(|e| JsValue::from_str(&format!("create_surface 失败：{e}")))?;

        let gpu = render_wgpu::WgpuGpu::new_device(&instance, Some(&surface))
            .await
            .map_err(|e| JsValue::from_str(&format!("初始化 GPU 失败：{e}")))?;
        let device = gpu.raw_device().clone();
        let queue = gpu.raw_queue().clone();
        let adapter = gpu.raw_adapter();

        // **surface 配置必须从 caps 里挑**，不能写死格式。
        //
        // 浏览器 WebGPU 在部分机器上只给 `[Bgra8Unorm, Rgba8Unorm,
        // Rgba16Float]`，一个 sRGB 都没有。写死 sRGB 会让 configure
        // 静默失败，表现为纯黑且不报错（v1 踩过）。
        let config = render_wgpu::WgpuGpu::choose_surface_config(&surface, adapter, size.0, size.1);
        surface.configure(&device, &config);

        let surface_format = config.format;
        let renderer = SceneRenderer::new(&device, &queue, surface_format, size, 4);

        // 场景：与 desktop 的 `--scene cube` 完全一致。
        let mut scene = Scene::new();
        let mut resources = Resources::new();
        let mat = resources.add_material(Material::Phong(render_core::PhongMaterial::default()));
        let geo = resources
            .add_geometry(render_core::Geometry {
                material: mat,
                ..render_core::unit_cube()
            })
            .map_err(|e| JsValue::from_str(&format!("几何非法：{e:?}")))?;
        let cube = scene.add(render_core::Node {
            payload: Some(Payload::Geometry(geo)),
            radius: render_core::unit_cube().bounding_radius(),
            name: "cube".into(),
            ..Default::default()
        });

        let controller = CameraController::new(DVec3::new(2.2, 1.6, 3.0), DVec3::ZERO, DVec3::Y);

        let state = WebState {
            device,
            queue,
            surface,
            config,
            renderer,
            scene,
            resources,
            controller,
            input: render_core::interaction::InputState::new(size),
            size,
            cube,
            frame: 0,
            interacting: false,
        };

        log::info!(
            "cube-web 就绪：{}×{} px，surface {:?}",
            size.0,
            size.1,
            surface_format
        );
        Ok(WebApp {
            state: Rc::new(RefCell::new(Some(state))),
        })
    }

    /// 启动渲染循环。
    pub fn start(&self) {
        let state = self.state.clone();
        let f = Rc::new(RefCell::new(None::<Closure<dyn FnMut()>>));
        let g = f.clone();
        *g.borrow_mut() = Some(Closure::wrap(Box::new(move || {
            if let Some(s) = state.borrow_mut().as_mut() {
                s.draw();
            }
            request_animation_frame(f.borrow().as_ref().unwrap());
        }) as Box<dyn FnMut()>));
        request_animation_frame(g.borrow().as_ref().unwrap());
    }

    /// 手动推进一帧（自动化测试用；正常路径走 `start`）。
    pub fn tick(&self) {
        if let Some(s) = self.state.borrow_mut().as_mut() {
            s.draw();
        }
    }

    // --- 输入（DOM 事件 → InputState）---
    //
    // **映射之后的逻辑全部在 `InputState` 里**，这里只做类型转换。

    /// 指针按下。
    pub fn pointer_down(&self, button: i16, x: f64, y: f64) {
        if let Some(s) = self.state.borrow_mut().as_mut() {
            // DOM `MouseEvent.button`：0=左 1=中 2=右。
            let p = match button {
                0 => PointerButton::Primary,
                1 | 2 => PointerButton::Secondary,
                _ => return,
            };
            s.input.pointer_down(p, x, y);
            s.interacting = true;
        }
    }

    /// 指针抬起。
    pub fn pointer_up(&self) {
        if let Some(s) = self.state.borrow_mut().as_mut() {
            s.input.pointer_up();
            s.interacting = false;
        }
    }

    /// 指针移动。
    pub fn pointer_move(&self, x: f64, y: f64) {
        if let Some(s) = self.state.borrow_mut().as_mut() {
            s.input.pointer_moved(&mut s.controller, x, y);
        }
    }

    /// 指针离开 canvas。
    pub fn pointer_leave(&self) {
        if let Some(s) = self.state.borrow_mut().as_mut() {
            s.input.pointer_left();
        }
    }

    /// 滚轮。`delta_y` 是 DOM `WheelEvent.deltaY`（像素，正值 = 向下 = 拉远）。
    pub fn wheel(&self, ev: &WheelEvent) {
        if let Some(s) = self.state.borrow_mut().as_mut() {
            // DOM 是像素，`InputState` 要「行」。120 px ≈ 1 行（与
            // desktop 的触控板分支同一换算）。
            // **符号取反**：DOM 向下为正 = 拉远，而 `wheel` 的 `lines`
            // 正值为「向前推 = 拉近」。
            let lines = -ev.delta_y() / 120.0;
            s.input.wheel(&mut s.controller, lines);
        }
    }

    /// 复位相机到初始视角（键盘 `R`）。
    ///
    /// # 为什么单独开一个方法而不是复用按键事件
    ///
    /// 桌面端的 `R` 走 winit 的 `KeyCode`，Web 走 DOM `keydown`——两者都
    /// 只是**触发源**，真正要做的事（把 controller 设回初始 viewpoint）
    /// 是一样的。这里直接在 `WebApp` 上提供，省掉在 Rust 侧再造一套
    /// 中立 `Key` 枚举（那层没有第二处使用者）。
    pub fn key_reset(&self) {
        let mut guard = self.state.borrow_mut();
        if let Some(s) = guard.as_mut() {
            // 初始视角 = 创建时用的 (2.2, 1.6, 3.0) → 原点。
            s.controller = CameraController::new(DVec3::new(2.2, 1.6, 3.0), DVec3::ZERO, DVec3::Y);
        }
    }

    /// 尺寸变化（CSS 变化后由 JS 调）。
    pub fn resize(&self, css_w: u32, css_h: u32, dpr: f64) {
        // `RefCell::borrow_mut()` 的 guard 必须先绑到变量，否则临时值在
        // `let Some(...) = ... else` 结束时就 drop 了。
        let mut guard = self.state.borrow_mut();
        let Some(s) = guard.as_mut() else {
            return;
        };
        let size = (
            ((css_w as f64 * dpr) as u32).max(1),
            ((css_h as f64 * dpr) as u32).max(1),
        );
        s.size = size;
        s.input.set_viewport(size);
        s.config.width = size.0;
        s.config.height = size.1;
        s.surface.configure(&s.device, &s.config);
        s.renderer.resize(&s.device, size);
    }

    /// 当前帧号（自动化测试用）。
    ///
    /// # 为什么返回 `f64` 而不是 `u64`
    ///
    /// wasm-bindgen 把 `u64`/`i64` 映射成 **JS `BigInt`**，而页面里
    /// 写的 `n - frames`（两个 number 相减）会直接抛：
    ///
    /// ```text
    /// TypeError: Cannot mix BigInt and other types, use explicit conversions
    /// ```
    ///
    /// 而且这个错误发生在 `setInterval` 回调里，**只打 console，不报
    /// 到 `window.onerror`**——表现为「画面不刷新 + fps 一直是 —」，
    /// 极难定位。改用 `f64`：帧数远达不到 2^53，精度足够。
    pub fn frame_count(&self) -> f64 {
        self.state
            .borrow()
            .as_ref()
            .map(|s| s.frame as f64)
            .unwrap_or(0.0)
    }

    /// 相机状态（自动化测试读取）。
    pub fn camera_state(&self) -> String {
        let guard = self.state.borrow();
        let Some(s) = guard.as_ref() else {
            return String::new();
        };
        let vp = s.controller.viewpoint();
        format!(
            "eye=({:.2},{:.2},{:.2}) center=({:.2},{:.2},{:.2}) heading={:.3} pitch={:.3} dist={:.3}",
            s.controller.eye().x,
            s.controller.eye().y,
            s.controller.eye().z,
            vp.center[0],
            vp.center[1],
            vp.center[2],
            vp.heading,
            vp.pitch,
            vp.distance
        )
    }
}

/// 把 `log` 的输出接到浏览器 console。
///
/// # 为什么必须装
///
/// `log::warn!` / `log::error!` 在**没有 logger 时是空操作**。v1 踩过
/// 最惨的一次：Web 端整幅黑屏，因为所有 `log::error!` 都没输出端，
/// 真实的管线校验错误被完全吞掉，查了两天。
///
/// 所以这里用 `web-sys` 自建一个最小 logger（不引入
/// `console_log` 依赖），并且**在 `new()` 最开头就装**——早于任何
/// GPU 调用。
struct ConsoleLogger;

impl log::Log for ConsoleLogger {
    fn enabled(&self, _: &log::Metadata) -> bool {
        true
    }
    fn log(&self, record: &log::Record) {
        let msg = format!("[{}] {}", record.level(), record.args());
        match record.level() {
            log::Level::Error => web_sys::console::error_1(&msg.into()),
            log::Level::Warn => web_sys::console::warn_1(&msg.into()),
            log::Level::Info => web_sys::console::log_1(&msg.into()),
            _ => web_sys::console::debug_1(&msg.into()),
        }
    }
    fn flush(&self) {}
}

static LOGGER: ConsoleLogger = ConsoleLogger;

/// 装 logger（幂等：`set_logger` 第二次会失败，忽略即可）。
fn init_logger() {
    let _ = log::set_logger(&LOGGER);
    log::set_max_level(log::LevelFilter::Info);
}

fn request_animation_frame(f: &Closure<dyn FnMut()>) {
    web_sys::window()
        .expect("有 window")
        .request_animation_frame(f.as_ref().unchecked_ref())
        .expect("requestAnimationFrame 成功");
}
