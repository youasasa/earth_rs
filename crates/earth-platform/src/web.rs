//! Web 平台适配：`<canvas>` 获取、异步 GPU 初始化、浏览器 `fetch` 传输层。
//!
//! # 为什么这件事必须真做，不能只留 `#[cfg]` 分支
//!
//! 浏览器主线程不能阻塞，而原生路径用 `pollster::block_on` 会把主线程
//! 卡死、页面直接假死。所以 Web 上的 GPU 初始化必须**异步**：
//! `wgpu::Instance::request_adapter` 返回 `Future`，在浏览器里它由
//! microtask 驱动，只有让出控制权才会完成。
//!
//! # 关于 `wasm-bindgen-futures`
//!
//! 最初打算手写 Promise 桥以避免该依赖，理由是「0.4.80 要求
//! `js-sys =0.3.97`」。**这个判断是错的**：`wasm-bindgen-futures 0.4.80`
//! 要求的恰好是 `js-sys =0.3.107` + `wasm-bindgen =0.2.130`，与
//! `web-sys 0.3.107` 完全一致。核对版本应该直接读 crate 的 Cargo.toml，
//! 而不是凭印象——写一个几百行的手写执行器只为绕开一个并不存在的冲突，
//! 是这次最该避免的浪费。
//!
//! # 与 Cesium 的对应
//!
//! | 本项目 | CesiumJS |
//! |---|---|
//! | [`canvas_from_document`] | `CesiumWidget` 里 `document.getElementById` |
//! | [`spawn_local`] | `when()` / `Promise` 链 |
//! | [`fetch_bytes`] | `Resource.fetchArrayBuffer` |
//! | [`init_web_gpu`] | `Viewer` 的初始化序列 |

#![cfg(target_arch = "wasm32")]

use js_sys::Reflect;
use wasm_bindgen::JsCast;
use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::JsFuture;
use web_sys::HtmlCanvasElement;

use crate::PlatformError;
use crate::tile_fetch::{Transport, TransportError};

/// Web 后端状态说明。
pub fn status() -> &'static str {
    "Web 后端：canvas surface + 异步 GPU 初始化 + fetch 传输层已就绪"
}

// ---------------------------------------------------------------------------
// DOM
// ---------------------------------------------------------------------------

/// 从 `document` 里取 `<canvas>`：先按 `id`，找不到再取第一个 canvas。
///
/// 两条路径都失败时返回错误而不是 panic：页面作者可能忘了放 canvas，
/// 让控制台看到一条明确的 Rust 错误比 `unreachable` 好得多。
pub fn canvas_from_document(id: &str) -> Result<HtmlCanvasElement, PlatformError> {
    let window = web_sys::window()
        .ok_or_else(|| PlatformError::TileIo("没有 window（不在浏览器里运行？）".into()))?;
    let document = window
        .document()
        .ok_or_else(|| PlatformError::TileIo("没有 document".into()))?;

    if !id.is_empty()
        && let Some(el) = document.get_element_by_id(id)
        && let Ok(canvas) = el.dyn_into::<HtmlCanvasElement>()
    {
        return Ok(canvas);
    }

    // 退路：页面上第一个 canvas。
    // `get_elements_by_tag_name` 直接返回 `HtmlCollection`（不是 Result）。
    let list = document.get_elements_by_tag_name("canvas");
    // `HtmlCollection` 的取值方法叫 `item`，不是 `get`。
    if let Some(node) = list.item(0) {
        node.dyn_into::<HtmlCanvasElement>()
            .map_err(|_| PlatformError::TileIo("第一个 canvas 元素类型不对".into()))
    } else {
        Err(PlatformError::TileIo(
            "页面上没有 <canvas>：请在 HTML 里放一个 <canvas id=\"earth\">".into(),
        ))
    }
}

/// 按 CSS 尺寸设置 canvas 的像素尺寸并返回 `(width, height)`。
///
/// 浏览器里 canvas 有**两套尺寸**：`width/height` 属性（像素）与 CSS
/// 显示尺寸。只设 CSS 会让画布被拉伸模糊；只设属性会让它撑破布局。
/// 这里把两者设成同一逻辑尺寸，并按 `devicePixelRatio` 放大像素尺寸，
/// 避免高分屏糊成一片。
pub fn size_canvas(canvas: &HtmlCanvasElement, css_w: f64, css_h: f64) -> (u32, u32) {
    let dpr = web_sys::window()
        .map(|w| w.device_pixel_ratio().max(1.0))
        .unwrap_or(1.0);
    let w = (css_w * dpr).round().max(1.0) as u32;
    let h = (css_h * dpr).round().max(1.0) as u32;
    canvas.set_width(w);
    canvas.set_height(h);
    let style = canvas.style();
    let _ = style.set_property("width", &format!("{css_w}px"));
    let _ = style.set_property("height", &format!("{css_h}px"));
    (w, h)
}

// ---------------------------------------------------------------------------
// fetch 传输层
// ---------------------------------------------------------------------------

/// 浏览器 `fetch` 实现的 [`Transport`]。
///
/// # 为什么 `get` 直接报错
///
/// [`Transport::get`] 是同步签名（原生线程池里每个线程阻塞等待很自然），
/// 而 `fetch` 必须异步。在**单线程** wasm 里忙等会让 Promise 永远没有
/// 机会完成 → 死锁。所以 Web 上不要用同步 `get`，改用 [`fetch_bytes`]。
/// 这里返回明确错误而不是伪装成功或静默卡死。
///
/// # 天然支持 HTTPS
///
/// 浏览器自己处理 TLS，所以原生后端「不支持 https」的限制在这里不存在。
#[derive(Debug, Clone, Copy, Default)]
pub struct WebFetchTransport;

impl Transport for WebFetchTransport {
    fn get(
        &self,
        _url: &str,
        _max_bytes: usize,
        _timeout: std::time::Duration,
    ) -> Result<Vec<u8>, TransportError> {
        Err(TransportError::Io(
            "Web 上用 fetch_bytes() 异步取；同步 get() 在单线程 wasm 里会死锁".into(),
        ))
    }

    fn name(&self) -> &str {
        "web-fetch"
    }
}

/// 异步 `fetch`：返回字节。这是 Web 上获取瓦片的**正确入口**。
pub async fn fetch_bytes(url: &str, max_bytes: usize) -> Result<Vec<u8>, TransportError> {
    let window = web_sys::window().ok_or_else(|| TransportError::Connect("没有 window".into()))?;
    let resp_val = window
        .fetch_with_str(url)
        .await
        .map_err(|e| TransportError::Connect(format!("fetch 失败：{}", js_err(&e))))?;
    let resp: web_sys::Response = resp_val
        .dyn_into()
        .map_err(|_| TransportError::Malformed("fetch 返回的不是 Response".into()))?;

    if !resp.ok() {
        return Err(TransportError::Status(resp.status()));
    }
    // 先看 Content-Length，避免下载一个超大文件到内存才发现。
    if let Some(len) = resp
        .headers()
        .get("content-length")
        .ok()
        .flatten()
        .and_then(|s| s.parse::<usize>().ok())
        && len > max_bytes
    {
        return Err(TransportError::TooLarge(len));
    }

    let buf_promise = resp
        .array_buffer()
        .map_err(|e| TransportError::Io(format!("arrayBuffer 调用失败：{}", js_err(&e))))?;
    let buf_val = JsFuture::from(buf_promise)
        .await
        .map_err(|e| TransportError::Io(format!("读取响应体失败：{}", js_err(&e))))?;
    let buf: js_sys::ArrayBuffer = buf_val
        .dyn_into()
        .map_err(|_| TransportError::Malformed("arrayBuffer 结果类型不对".into()))?;
    let bytes = js_sys::Uint8Array::new(&buf).to_vec();
    if bytes.len() > max_bytes {
        return Err(TransportError::TooLarge(bytes.len()));
    }
    Ok(bytes)
}

fn js_err(e: &JsValue) -> String {
    e.as_string()
        .or_else(|| {
            Reflect::get(e, &JsValue::from_str("message"))
                .ok()
                .and_then(|m| m.as_string())
        })
        .unwrap_or_else(|| format!("{e:?}"))
}

// ---------------------------------------------------------------------------
// 入口
// ---------------------------------------------------------------------------

/// Web 后端初始化参数。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WebConfig {
    /// canvas 的 id（空字符串表示取页面上第一个 canvas）。
    pub canvas_id: String,
    /// CSS 宽度（像素）。
    pub css_width: u32,
    /// CSS 高度（像素）。
    pub css_height: u32,
}

impl Default for WebConfig {
    fn default() -> Self {
        Self {
            canvas_id: "earth".to_owned(),
            css_width: 1280,
            css_height: 720,
        }
    }
}

/// 异步初始化 Web GPU：返回 `(Instance, Surface, Adapter)`。
///
/// 之所以单独拆出来，是因为 `RenderContext::new_headless` 内部用
/// `pollster::block_on`，在浏览器里会直接卡死主线程。
pub async fn init_web_gpu(
    config: &WebConfig,
) -> Result<(wgpu::Instance, wgpu::Surface<'static>, wgpu::Adapter), PlatformError> {
    let canvas = canvas_from_document(&config.canvas_id)?;
    let (w, h) = size_canvas(
        &canvas,
        f64::from(config.css_width),
        f64::from(config.css_height),
    );
    web_sys::console::log_1(&format!("earth_rs: canvas {w}×{h}").into());

    // wgpu 31 的 `InstanceDescriptor` 没有 `Default`（它需要区分
    // 「带 display handle」与「不带」两种构造），用它的关联构造函数。
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    // 先试 WebGPU，失败时 wgpu 会退到 WebGL2（需要 wasm 的 `webgl` feature）。
    desc.backends = wgpu::Backends::BROWSER_WEBGPU | wgpu::Backends::GL;
    let instance = wgpu::Instance::new(desc);

    let surface = instance
        .create_surface(wgpu::SurfaceTarget::Canvas(canvas))
        .map_err(|e| PlatformError::TileIo(format!("创建 canvas surface 失败：{e}")))?;

    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
            // wgpu 31 新增：按 limit bucket 申请适配器限制。
            // false = 请求适配器的完整能力（本项目需要较高纹理上限）。
            apply_limit_buckets: false,
        })
        .await
        .map_err(|e| {
            PlatformError::TileIo(format!(
                "请求 GPU 适配器失败：{e}（浏览器是否支持 WebGPU？Chrome 113+ / Edge）"
            ))
        })?;

    Ok((instance, surface, adapter))
}

/// Web 入口：初始化并返回一段说明。
///
/// 这里不跑 `request_animation_frame` 循环：循环要同时持有引擎与渲染会话，
/// 属于 `earth-viewer` 的职责。平台层只提供「拿到 GPU 与 surface」这一步。
pub async fn run_web(config: WebConfig) -> Result<String, PlatformError> {
    let (_instance, surface, adapter) = init_web_gpu(&config).await?;
    let caps = surface.get_capabilities(&adapter);
    let info = adapter.get_info();
    Ok(format!(
        "Web 后端就绪：{} / {:?} / surface 格式 {} 种",
        info.name,
        info.backend,
        caps.formats.len()
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn 状态说明提到三件事() {
        let s = status();
        assert!(s.contains("canvas"));
        assert!(s.contains("异步"));
        assert!(s.contains("fetch"));
    }

    #[test]
    fn 同步fetch明确报错而不是死锁() {
        let err = WebFetchTransport
            .get(
                "https://example.com/x",
                1024,
                std::time::Duration::from_secs(1),
            )
            .unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("fetch_bytes"), "{msg}");
        assert!(msg.contains("死锁"), "{msg}");
    }

    #[test]
    fn 默认配置指向earth画布() {
        let c = WebConfig::default();
        assert_eq!(c.canvas_id, "earth");
        assert!(c.css_width > 0 && c.css_height > 0);
    }

    #[test]
    fn 错误提取优先取message字段() {
        let obj = js_sys::Object::new();
        let _ = Reflect::set(
            &obj,
            &JsValue::from_str("message"),
            &JsValue::from_str("boom"),
        );
        assert_eq!(js_err(&obj), "boom");
        assert_eq!(js_err(&JsValue::from_str("plain")), "plain");
    }

    #[test]
    fn wasm依赖版本三者自洽() {
        // 这三行是 Web 后端能编译的前提，钉成断言：
        // web-sys 0.3.107 与 wasm-bindgen-futures 0.4.80 都要求
        // `wasm-bindgen =0.2.130` + `js-sys =0.3.107`。
        // 任何一处浮动（比如有人把 wasm-bindgen 改成 "0.2"）都会
        // 让解析概率性失败，且错误信息极其难懂。
        let manifest = include_str!("../../../Cargo.toml");
        for needle in [
            "wasm-bindgen = \"=0.2.130\"",
            "js-sys = \"=0.3.107\"",
            "web-sys = { version = \"=0.3.107\"",
            "wasm-bindgen-futures = \"=0.4.80\"",
        ] {
            assert!(
                manifest.contains(needle),
                "工作区清单缺少精确版本：{needle}"
            );
        }
    }
}
