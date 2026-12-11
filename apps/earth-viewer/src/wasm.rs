//! Web 入口（`wasm32-unknown-unknown`）。
//!
//! # 它做什么
//!
//! 1. 装日志后端（否则所有 `log::xxx!` 都被静默丢弃）；
//! 2. 从 `<canvas id="earth">` 拿到 surface，**异步**初始化 `wgpu`
//!    （不能用 `pollster::block_on`，会卡死主线程）；
//! 3. 建 `Engine` + `RenderSession`，用 `requestAnimationFrame` 驱动；
//! 4. 接鼠标拖拽/滚轮，驱动 `OrbitCamera`；
//! 5. 把状态写回页面（FPS、帧号、三角形数），暴露 `selftest()`。
//!
//! # 为什么走 `RenderSession` 而不是自己拼渲染循环
//!
//! `RenderSession::prepare` 里做的是「按当前可见瓦片集同步几何 + 同步影像
//! 图集 + 设置相机与物体变换」。手写这套逻辑意味着 Web 与原生（离屏/
//! 窗口）各有一份，任何一处改动都要同步两遍——而这恰是 bug 的温床。
//! 走同一个会话，Web 端就自动获得分块 LOD、地形、3D Tiles、影像图集。
//!
//! # 为什么渲染循环用 JS 的 `requestAnimationFrame`
//!
//! 浏览器只在 `rAF` 里允许提交帧（否则会被节流到 1 fps 甚至丢弃）。
//! 所以循环的"泵"必须是 JS 的 `rAF`，Rust 侧每次回调渲染一帧。
//! 这与 Cesium 的 `CesiumWidget.render` 由 `requestAnimationFrame` 驱动一致。

#![cfg(target_arch = "wasm32")]

use std::cell::RefCell;

use wasm_bindgen::prelude::*;

use earth_engine::{Engine, EngineConfig, RenderSession};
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
    session: RenderSession,
    surface: wgpu::Surface<'static>,
    surface_config: wgpu::SurfaceConfiguration,
    size: (u32, u32),
    started_ms: f64,
    frames: u64,
    /// 上一帧的时间戳（毫秒），用于把鼠标增量换算成稳定的转速。
    last_pointer: Option<(f64, f64)>,
    /// 最近一次 `render_frame` 的错误，供 `status()` 读出来显示在页面上。
    last_error: Option<String>,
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
    start_with_imagery(canvas_id, width, height, None).await
}

/// 带影像 URL 的启动入口。
///
/// 影像在**建引擎之前**加载：`Engine::new` 会根据影像尺寸切图集、算 UV，
/// 事后替换要重算所有瓦片网格，复杂度远超收益（影像只加载一次）。
/// 加载失败不致命——回退程序化底图，页面照常显示，只是没有真实地表。
#[wasm_bindgen]
pub async fn start_with_imagery(
    canvas_id: &str,
    width: u32,
    height: u32,
    imagery_url: Option<String>,
) -> Result<String, JsValue> {
    // **第一件事就是装日志后端**。
    //
    // 之前全项目的 `log::info!` / `log::error!` 都因为没人 `set_logger`
    // 而被静默丢弃，浏览器控制台一片空白。画面全黑时没有任何线索，
    // 只能靠猜。这一行让「能力探测摘要」「GPU 未捕获错误」「降级警告」
    // 全部出现在控制台里。
    earth_platform::web_log::init(log::LevelFilter::Info);

    // 影像先取（网络请求，最慢的一步），与 GPU 初始化无依赖关系；
    // 但为了代码简单与错误提示清晰，这里串行做。
    let imagery = match imagery_url {
        Some(url) if !url.is_empty() => load_imagery_from_url(&url).await,
        _ => None,
    };
    let imagery_note = match &imagery {
        Some(img) => format!("影像 {}×{}（在线）", img.width(), img.height()),
        None => "程序化离线底图".to_owned(),
    };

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
    // `RenderPipeline` 的 color target 格式创建时就固定了。浏览器给的
    // `caps.formats` 在部分机器上可能是 `[Bgra8Unorm, Rgba8Unorm,
    // Rgba16Float]` —— 连一个 sRGB 都没有。一旦 surface 配成另一种格式，
    // render pass 的颜色附件与管线不一致，WebGPU 会把整个 pass 判为
    // 无效 —— 表现是**整幅画面全黑**。这个函数会按 sRGB 优先分级降级。
    let format = earth_platform::surface::choose_surface_format(&caps.formats).map_err(|e| {
        JsValue::from_str(&format!(
            "surface 不支持任何可用颜色格式：{e}（浏览器给出的格式：{:?}）",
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

    let mut engine_config = EngineConfig::desktop();
    if let Some(img) = &imagery {
        engine_config = engine_config.with_imagery(img.clone());
    }
    let engine = Engine::new(engine_config)
        .map_err(|e| JsValue::from_str(&format!("引擎初始化失败：{e}")))?;
    let mut session = RenderSession::with_context(ctx, engine.config(), px_w, px_h, format)
        .map_err(|e| JsValue::from_str(&format!("渲染会话初始化失败：{e}")))?;
    // 上传整球网格 + 首帧影像（图集模式下是拼好的图集）。
    // 第一帧 `prepare` 会按 LOD 可见集把它替换成分块网格。
    session
        .upload(&engine)
        .map_err(|e| JsValue::from_str(&format!("上传资源失败：{e}")))?;

    let now = js_sys::Date::now();
    EARTH.with(|cell| {
        *cell.borrow_mut() = Some(EarthApp {
            engine,
            session,
            surface,
            surface_config,
            size: (px_w, px_h),
            started_ms: now,
            frames: 0,
            last_pointer: None,
            last_error: None,
        });
    });

    let text = format!(
        "Web 后端就绪：{} / {:?} / {:?} / canvas {}×{} / {}",
        info.name, info.backend, format, px_w, px_h, imagery_note
    );
    log::info!("{text}");
    Ok(text)
}

/// 取回影像并解码。返回 `None` 表示「没有或失败」，调用方回退底图。
///
/// # 支持的格式
///
/// - **PNG**：项目自带的 `decode_png`（纯 Rust，无 unsafe，可 wasm）。
/// - **PPM（P6）**：`tools/fetch_imagery.py` 产出的格式。
///
/// 不支持 JPEG：需要引入解码库（C 依赖或额外数百 KB wasm），而这条路径
/// 只是给页面一个可替换的地表贴图，PNG 已经够用。
async fn load_imagery_from_url(
    url: &str,
) -> Option<std::sync::Arc<earth_formats::imagery::RgbaImage>> {
    // 上限 64 MB：4096×2048 的 RGBA PNG 约 5~15 MB，留足余量。
    // 不设上限的话，一个错误 URL 指向大文件会把标签页内存吃光。
    const MAX_BYTES: usize = 64 << 20;

    let bytes = match earth_platform::web::fetch_bytes(url, MAX_BYTES).await {
        Ok(b) => b,
        Err(e) => {
            log::warn!("影像下载失败：{e}；回退程序化底图");
            return None;
        }
    };

    // 按魔数判格式，不依赖 URL 后缀（服务端返回的 Content-Type 常常不可信）。
    let decoded = if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        earth_formats::png::decode_png(&bytes)
    } else if bytes.starts_with(b"P6") {
        earth_formats::imagery::parse_ppm(&bytes)
    } else {
        log::warn!(
            "影像格式无法识别（前 8 字节：{:02x?}）；仅支持 PNG / PPM",
            &bytes[..bytes.len().min(8)]
        );
        return None;
    };

    match decoded {
        Ok(img) => {
            log::info!("影像已解码：{}×{}", img.width(), img.height());
            Some(std::sync::Arc::new(img))
        }
        Err(e) => {
            log::warn!("影像解码失败：{e}；回退程序化底图");
            None
        }
    }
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

        if let Err(msg) = app.render_one() {
            // 记录并继续：单帧失败（surface 过期、尺寸为零）不该让
            // 整个循环停掉。真正致命的错误会让每一帧都失败，页面
            // 的「两秒多帧数不足」提示会把它暴露出来。
            log::error!("渲染失败：{msg}");
            app.last_error = Some(msg);
            return true;
        }
        true
    })
}

impl EarthApp {
    fn render_one(&mut self) -> Result<(), String> {
        let frame = self
            .engine
            .update(self.size.0, self.size.1)
            .map_err(|e| e.to_string())?;

        // wgpu 31 的 `get_current_texture` 返回枚举而不是 `Result`：
        // `Success`/`Suboptimal` 可直接画，`Outdated` 需要重新 configure，
        // 其余（Timeout/Occluded/Lost/Validation）本帧跳过。
        let output = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(t) => t,
            wgpu::CurrentSurfaceTexture::Suboptimal(t) => t,
            wgpu::CurrentSurfaceTexture::Outdated => {
                self.surface
                    .configure(self.session.ctx().device(), &self.surface_config);
                return Ok(());
            }
            other => {
                log::warn!("本帧跳过：surface 状态 {other:?}");
                return Ok(());
            }
        };
        let view = output
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        // `prepare` 内部完成：分块 LOD 几何同步 + 影像图集同步 +
        // 相机 / 物体 uniform 上传。与原生路径完全同一条链路。
        self.session
            .prepare(&self.engine, &frame)
            .map_err(|e| e.to_string())?;
        self.session
            .renderer()
            .render(self.session.ctx(), &view)
            .map_err(|e| e.to_string())?;

        // wgpu 31 把 `present` 从 `SurfaceTexture` 移到了 `Queue` 上。
        self.session.ctx().queue().present(output);

        self.frames += 1;
        if self.frames.is_multiple_of(15) {
            let elapsed = (js_sys::Date::now() - self.started_ms) / 1000.0;
            if elapsed > 0.0 {
                let fps = self.frames as f64 / elapsed;
                set_text(
                    "fps",
                    &format!(
                        "{:.0} fps | 帧 {} | 三角形 {} | 瓦片 {}",
                        fps,
                        frame.frame,
                        self.session.total_index_count() / 3,
                        self.session.tile_count()
                    ),
                );
            }
        }
        Ok(())
    }

    /// 拖动：按屏幕像素增量旋转相机。
    ///
    /// 复用 `earth-platform` 的换算函数，保证 Web 与原生窗口的手感一致
    /// （同一个 `DRAG_ROTATION_PER_PIXEL`），不会出现「网页上转得飞快、
    /// 桌面版正常」这种分化。
    fn drag(&mut self, dx: f64, dy: f64) {
        let (dh, dp) = earth_platform::window::drag_to_rotation(dx, dy);
        self.engine.camera_mut().rotate(dh, dp);
    }

    /// 滚轮：`ticks` 为正表示放大。
    fn zoom(&mut self, ticks: f64) {
        let factor = earth_platform::window::scroll_to_zoom_factor(ticks);
        self.engine.camera_mut().zoom(factor);
    }
}

// ---------------------------------------------------------------------------
// 交互（由页面的 JS 事件转发进来）
// ---------------------------------------------------------------------------

/// 鼠标按下开始拖动。
#[wasm_bindgen]
pub fn pointer_down(x: f64, y: f64) {
    EARTH.with(|cell| {
        if let Some(app) = cell.borrow_mut().as_mut() {
            app.last_pointer = Some((x, y));
        }
    });
}

/// 鼠标移动。只在拖动状态下生效（`pointer_down` 之后）。
#[wasm_bindgen]
pub fn pointer_move(x: f64, y: f64) {
    EARTH.with(|cell| {
        let mut guard = cell.borrow_mut();
        let Some(app) = guard.as_mut() else { return };
        let Some((px, py)) = app.last_pointer else {
            return;
        };
        app.last_pointer = Some((x, y));
        app.drag(x - px, y - py);
    });
}

/// 鼠标抬起，结束拖动。
#[wasm_bindgen]
pub fn pointer_up() {
    EARTH.with(|cell| {
        if let Some(app) = cell.borrow_mut().as_mut() {
            app.last_pointer = None;
        }
    });
}

/// 滚轮。`delta` 为正表示向上滚（放大）。
#[wasm_bindgen]
pub fn wheel(delta: f64) {
    EARTH.with(|cell| {
        if let Some(app) = cell.borrow_mut().as_mut() {
            // 浏览器给的是像素或行，量级差异很大（触控板一次几个像素，
            // 鼠标滚轮一行约 100px）。统一除以 100 换算成「格数」，
            // 与 winit 的 `LineDelta` 语义对齐。
            app.zoom(delta / 100.0);
        }
    });
}

/// 画布尺寸变化（窗口拉伸 / 设备像素比变化）。
#[wasm_bindgen]
pub fn resize(width: u32, height: u32) {
    EARTH.with(|cell| {
        let mut guard = cell.borrow_mut();
        let Some(app) = guard.as_mut() else { return };
        let canvas = match web::canvas_from_document("earth") {
            Ok(c) => c,
            Err(e) => {
                log::error!("resize 找不到 canvas：{e}");
                return;
            }
        };
        let (pw, ph) = web::size_canvas(&canvas, f64::from(width), f64::from(height));
        if (pw, ph) == app.size {
            return;
        }
        app.size = (pw, ph);
        app.surface_config.width = pw;
        app.surface_config.height = ph;
        app.surface
            .configure(app.session.ctx().device(), &app.surface_config);
        if let Err(e) = app.session.resize(pw, ph) {
            log::error!("会话 resize 失败：{e}");
        }
        log::info!("canvas 尺寸变为 {pw}×{ph}");
    });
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
    // 把运行期状态也带出来：帧号、瓦片数、最近错误。排查时这三个
    // 数字比任何日志都快——0 帧说明根本没跑，1 瓦片说明 LOD 没生效。
    EARTH.with(|c| {
        let guard = c.borrow();
        if let Some(app) = guard.as_ref() {
            parts.push(format!("\"frames\":{}", app.frames));
            parts.push(format!("\"tiles\":{}", app.session.tile_count()));
            parts.push(format!(
                "\"surface_format\":\"{:?}\"",
                app.surface_config.format
            ));
            parts.push(format!("\"canvas\":\"{}x{}\"", app.size.0, app.size.1));
            if let Some(e) = &app.last_error {
                // JSON 字符串转义：错误文本里常有引号和反斜杠
                // （wgpu 的报错会贴出着色器源码片段）。
                parts.push(format!("\"last_error\":\"{}\"", json_escape(e)));
            }
        }
        format!("{{{}}}", parts.join(","))
    })
}

/// 最小 JSON 字符串转义。
fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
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
