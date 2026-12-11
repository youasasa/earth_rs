//! Web 入口（`wasm32-unknown-unknown`）。
//!
//! # 它做什么
//!
//! 1. 从 `<canvas id="earth">` 拿到 surface；
//! 2. **异步**初始化 `wgpu`（不能用 `pollster::block_on`，会卡死主线程）；
//! 3. 建 `GlobeRenderer`，用 `requestAnimationFrame` 驱动渲染循环；
//! 4. 把状态写回页面（帧号、FPS、错误），并暴露一个 `earth_selftest()`
//!    给页面按钮调，用于验证 GPU 与渲染链路。
//!
//! # 为什么渲染循环用 `requestAnimationFrame` 而不是 Rust `spawn_local`
//!
//! 浏览器只在 `rAF` 里允许提交帧（否则会被节流到 1 fps 甚至丢弃）。
//! 所以循环的"泵"必须是 JS 的 `rAF`，Rust 侧每次回调渲染一帧。
//! 这与 Cesium 的 `CesiumWidget.render` 由 `requestAnimationFrame` 驱动一致。
//!
//! # 与原生入口的关系
//!
//! 原生走 `src/main.rs`（clap 风格子命令 + winit 窗口）；这里走 `cdylib`。
//! 两者共用 `earth-engine` / `earth-renderer`，差异只在"谁驱动帧循环"。

#![cfg(target_arch = "wasm32")]

use std::cell::RefCell;

use wasm_bindgen::prelude::*;

use earth_engine::{Engine, EngineConfig};
use earth_platform::web::{self, WebConfig};
use earth_renderer::RenderContext;

// 浏览器端的全局状态。
//
// 用 `thread_local` 而不是 `static mut`：wasm 单线程，`thread_local`
// 既能避免 `unsafe`（本项目全 workspace `unsafe_code = "deny"`），
// 也保证生命周期清晰。
thread_local! {
    static EARTH: RefCell<Option<EarthApp>> = const { RefCell::new(None) };
}

struct EarthApp {
    engine: Engine,
    ctx: RenderContext,
    renderer: earth_renderer::GlobeRenderer,
    surface: wgpu::Surface<'static>,
    surface_config: wgpu::SurfaceConfiguration,
    size: (u32, u32),
    started_ms: f64,
    frames: u64,
}

/// 日志入口：统一打到浏览器控制台。
///
/// 这里直接调 `console.log` 而不是 `log::info!`，因为它在 `start` 里
/// 安装 logger 之前就可能被调用（例如适配器信息）。两者都写会让
/// 控制台出现重复行，所以「安装前」用这条，「安装后」用 `log` 宏。
fn console(msg: &str) {
    web_sys::console::log_1(&msg.into());
}

// 初始化引擎并返回一段可显示的说明文本。
///
/// 这是页面调用的主入口（`await init()`）。返回 `Result<(), JsValue>`
/// 而不是 panic：浏览器里 panic 只会留下一行难以理解的 wasm trap，
/// 返回 Err 能让页面把原因显示出来。
#[wasm_bindgen]
pub async fn start(canvas_id: &str, width: u32, height: u32) -> Result<String, JsValue> {
    // **第一件事就是装日志后端**。
    //
    // 之前全项目的 `log::info!` / `log::error!` 都因为没人 `set_logger`
    // 而被静默丢弃，浏览器控制台一片空白。画面全黑时没有任何线索，
    // 只能靠猜。这一行让「能力探测摘要」「GPU 未捕获错误」「降级警告」
    // 全部出现在控制台里。
    earth_platform::web_log::init(log::LevelFilter::Info);

    let cfg = WebConfig {
        canvas_id: canvas_id.to_owned(),
        css_width: width.max(1),
        css_height: height.max(1),
    };

    let canvas = web::canvas_from_document(&cfg.canvas_id).map_err(err_to_js)?;
    let (px_w, px_h) =
        web::size_canvas(&canvas, f64::from(cfg.css_width), f64::from(cfg.css_height));

    // 异步取 GPU：浏览器主线程不能被阻塞，所以这里真的 await。
    // 注意 adapter 必须带 `compatible_surface` 请求，否则可能选到
    // 无法呈现到 canvas 的 GPU。
    let instance = wgpu::Instance::new({
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
        // 先试浏览器原生 WebGPU；不可用时 wgpu 会退到 WebGL2。
        desc.backends = wgpu::Backends::BROWSER_WEBGPU | wgpu::Backends::GL;
        desc
    });
    let surface = instance
        .create_surface(wgpu::SurfaceTarget::Canvas(canvas))
        .map_err(|e| JsValue::from_str(&format!("创建 canvas surface 失败：{e}")))?;
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        })
        .await
        .map_err(|e| {
            JsValue::from_str(&format!(
                "请求 GPU 适配器失败：{e}（浏览器需支持 WebGPU：Chrome 113+ / Edge）"
            ))
        })?;
    let info = adapter.get_info();
    console(&format!(
        "earth_rs: adapter = {} / {:?}",
        info.name, info.backend
    ));

    let caps = surface.get_capabilities(&adapter);
    // **必须**用 `choose_surface_format` 而不是 `caps.formats.first()`。
    //
    // `RenderPipeline` 的 color target 格式在创建时就固定为
    // `COLOR_FORMAT`（Bgra8UnormSrgb）。而浏览器给的 `caps.formats`
    // 首选值在不同平台上可能是 `Rgba8Unorm` / `Bgra8Unorm`（不带 sRGB）。
    // 一旦 surface 配成另一种格式，render pass 的颜色附件与管线不一致，
    // WebGPU 会把整个 pass 判为无效 —— 表现是**整幅画面全黑、控制台只
    // 有一行容易被忽略的 validation error**。这正是 Web 端第一次打开
    // 页面全黑的根因。
    let format = earth_platform::surface::choose_surface_format(&caps.formats).map_err(|e| {
        JsValue::from_str(&format!(
            "surface 不支持项目要求的颜色格式：{e}（浏览器给出的格式：{:?}）",
            caps.formats
        ))
    })?;
    console(&format!("earth_rs: surface format = {format:?}"));

    let ctx = RenderContext::from_adapter(instance, adapter, earth_renderer::CapabilityTier::Basic)
        .await
        .map_err(|e| JsValue::from_str(&format!("创建渲染上下文失败：{e}")))?;

    let surface_config = wgpu::SurfaceConfiguration {
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        format,
        width: px_w,
        height: px_h,
        // 固定 `Fifo`：这是 WebGPU 规范里唯一保证支持的模式。
        // 取 `caps.present_modes.first()` 在某些驱动上会给 `Immediate`，
        // 那意味着不做垂直同步、且可能整帧被丢弃。
        present_mode: wgpu::PresentMode::Fifo,
        alpha_mode: caps
            .alpha_modes
            .first()
            .copied()
            .unwrap_or(wgpu::CompositeAlphaMode::Auto),
        // wgpu 31 新增：surface 色彩空间。`Auto` 会按格式选 Srgb
        // （fp16 时选线性），与本项目的 sRGB 管线一致。
        color_space: wgpu::SurfaceColorSpace::Auto,
        view_formats: vec![],
        desired_maximum_frame_latency: 2,
    };
    surface.configure(ctx.device(), &surface_config);

    let engine = Engine::new(EngineConfig::desktop())
        .map_err(|e| JsValue::from_str(&format!("引擎初始化失败：{e}")))?;
    let mut renderer = earth_renderer::GlobeRenderer::new_with_format(&ctx, px_w, px_h, format)
        .map_err(|e| JsValue::from_str(&format!("渲染器初始化失败：{e}")))?;
    // 上传整球网格作为首帧内容（与原生 `session.upload` 等价）。
    renderer
        .upload_mesh(&ctx, engine.mesh(), [0.25, 0.5, 0.85, 1.0])
        .map_err(|e| JsValue::from_str(&format!("上传网格失败：{e}")))?;

    let now = js_sys::Date::now();
    EARTH.with(|cell| {
        *cell.borrow_mut() = Some(EarthApp {
            engine,
            ctx,
            renderer,
            surface,
            surface_config,
            size: (px_w, px_h),
            started_ms: now,
            frames: 0,
        });
    });

    let text = format!(
        "Web 后端就绪：{} / {:?} / canvas {}×{}",
        info.name, info.backend, px_w, px_h
    );
    log::info!("{text}");
    Ok(text)
}

/// 渲染一帧并把统计写回页面元素 `#fps`。
///
/// 由 JS 的 `requestAnimationFrame` 调用。返回 `false` 表示已停止
/// （例如 surface 丢失），页面据此停掉 rAF 循环。
#[wasm_bindgen]
pub fn render_frame() -> bool {
    EARTH.with(|cell| {
        let mut guard = cell.borrow_mut();
        let Some(app) = guard.as_mut() else {
            return false;
        };

        let frame = match app.engine.update(app.size.0, app.size.1) {
            Ok(f) => f,
            Err(e) => {
                console(&format!("update 失败：{e}"));
                return false;
            }
        };

        // 相机与前两帧一致：整球网格模式下 `relative` 是全项目的相对变换。
        app.renderer.set_camera(&app.ctx, frame.projection);
        app.renderer
            .set_object(&app.ctx, &frame.relative, [0.25, 0.5, 0.85, 1.0]);

        // wgpu 31 的 `get_current_texture` 返回枚举而不是 `Result`：
        // `Success`/`Suboptimal` 可直接画，`Outdated` 需要重新 configure，
        // 其余（Timeout/Occluded/Lost/Validation）本帧跳过。
        let output = match app.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(t) => t,
            wgpu::CurrentSurfaceTexture::Suboptimal(t) => t,
            wgpu::CurrentSurfaceTexture::Outdated => {
                app.surface.configure(app.ctx.device(), &app.surface_config);
                return true;
            }
            other => {
                console(&format!("本帧跳过：surface 状态 {other:?}"));
                return true;
            }
        };
        let view = output
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        if let Err(e) = app.renderer.render(&app.ctx, &view) {
            console(&format!("render 失败：{e}"));
            return false;
        }
        // wgpu 31 把 `present` 从 `SurfaceTexture` 移到了 `Queue` 上。
        app.ctx.queue().present(output);

        app.frames += 1;
        let elapsed = (js_sys::Date::now() - app.started_ms) / 1000.0;
        if elapsed > 0.0 && app.frames.is_multiple_of(15) {
            let fps = app.frames as f64 / elapsed;
            set_text(
                "fps",
                &format!(
                    "{:.0} fps | 帧 {} | 三角形 {}",
                    fps,
                    frame.frame,
                    app.renderer.total_index_count() / 3
                ),
            );
        }
        true
    })
}

/// 浏览器端自检：不需要画一帧，只验证 GPU 能力与关键常量。
///
/// 返回 JSON 字符串，页面直接显示。这是 CI 之外**唯一**能验证
/// "wasm 真的能创建渲染管线"的手段——Rust 单测在原生跑，覆盖不到
/// 浏览器特有的失败模式（缺 feature、WebGL 回退、surface 格式）。
#[wasm_bindgen]
pub fn selftest() -> String {
    let mut parts = Vec::new();
    parts.push(format!("\"status\":\"{}\"", web::status()));
    parts.push(format!(
        "\"depth_reverse_z\":{}",
        earth_core::conventions::axes::DEPTH_REVERSE_Z
    ));
    parts.push(format!(
        "\"ellipsoid_a\":{:.3}",
        earth_math::ellipsoid::Ellipsoid::WGS84.semi_major
    ));
    parts.push(format!(
        "\"canvas_ready\":{}",
        EARTH.with(|c| c.borrow().is_some())
    ));
    format!("{{{}}}", parts.join(","))
}

/// 释放资源（页面卸载时调用）。
#[wasm_bindgen]
pub fn shutdown() {
    EARTH.with(|cell| {
        *cell.borrow_mut() = None;
    });
    console("earth_rs: 已释放");
}

fn set_text(id: &str, text: &str) {
    if let Some(doc) = web_sys::window().and_then(|w| w.document())
        && let Some(el) = doc.get_element_by_id(id)
    {
        el.set_text_content(Some(text));
    }
}

fn err_to_js(e: earth_platform::PlatformError) -> JsValue {
    JsValue::from_str(&e.to_string())
}

// `render_frame` 里用到的 `is_multiple_of` 在 u64 上可用；这里做个
// 形态检查，避免将来改成 u32 时静默失去节流。
#[allow(dead_code)]
fn _throttle_ok(frames: u64) -> bool {
    frames.is_multiple_of(15)
}
