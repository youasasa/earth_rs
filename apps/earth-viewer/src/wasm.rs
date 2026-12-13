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
use std::sync::Arc;

use wasm_bindgen::prelude::*;

use earth_engine::dem_terrain::DemTerrainProvider;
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
    /// 上一帧的指针位置。`None` 表示当前没有按下。
    last_pointer: Option<(f64, f64)>,
    /// 当前按住的是哪个键。
    ///
    /// 左键 = 平移地球（`pan`），右键 = 倾斜视角（`rotate`）。与原生窗口
    /// （`native.rs` 的 `drag_button`）保持同一套语义——早期 Web 端只有
    /// 一个 `rotate`，拖起来像在晃，看不到别的大陆。
    drag_button: Option<DragButton>,
    /// 最近一次 `render_frame` 的错误，供 `status()` 读出来显示在页面上。
    last_error: Option<String>,
    /// 在线瓦片源（未启用在线瓦片时为 `None`）。
    ///
    /// 持有它才能把 JS 下载好的字节投递进去；`Engine` 内部持有的是
    /// 同一个 `Arc` 的 trait 对象，两边共享同一份状态。
    online: Option<Arc<earth_platform::delivered_source::DeliveredTileSource>>,
    /// 在线瓦片 URL 模板，形如 `https://host/{z}/{x}/{y}.png`。
    online_template: Option<String>,
    /// 已发起的下载数（诊断用）。
    online_started: u64,
    /// 待消化的滚轮缩放刻度（累积量）。
    ///
    /// # 为什么需要「累积 + 每帧消化」而不是收到就立刻缩放
    ///
    /// 浏览器在滚轮**按住持续滚动**（以及触控板双指滑动）时会以约
    /// 60~120 Hz 连续派发 `wheel` 事件，且每次增量很小
    /// （`deltaMode = 0` 时常见 ±4~40 px，即 0.04~0.4 格）。早先的实现
    /// 直接把每个事件换算成倍率并立即施加，有两个问题：
    ///
    /// 1. 单次事件被 `clamp(-2, 2)` 截断，快速滚动时大量增量被丢掉；
    /// 2. 每帧可能有多个事件，屏幕上却是「跳一下」而不是连续运动——
    ///    因为渲染帧与事件频率不同步。
    ///
    /// 现在把增量**累加**到这里，每帧按 Cesium 的衰减曲线消化一部分，
    /// 剩下的继续留到下一帧。这样：
    /// - 不丢增量（累积而不是截断）；
    /// - 按住滚动时是平滑连续的运动，与 Cesium 的 `inertiaZoom` 一致；
    /// - 松手后残留量继续衰减收敛，有「滑行」感。
    pending_zoom: earth_runtime::ZoomAccumulator,
    ///
    /// # 为什么需要这一层缓存
    ///
    /// 一个 Geographic 瓦片通常需要**多张** Mercator 瓦片（`imagery_requests`
    /// 返回列表），把它们拼成 mosaic 再重投影才算完整。早先 Web 端收到
    /// 任意一张就直接 `deliver(geo, image)`，于是后到的覆盖先到的——
    /// 每个 Geographic 瓦片只有一张 Mercator 的内容，其余区域被拉伸填补，
    /// 屏幕上是**一块块亮度不同的矩形**（实测北京视角 13 块瓦片全部如此）。
    ///
    /// 键是 `(zoom, x, y)`：Mercator 瓦片与目标 Geographic 瓦片无关，
    /// 按网络坐标存最省（同一张可能被多个 Geographic 瓦片复用）。
    /// 拼图时缺张、暂时投了「带黑」版本的 Geographic 瓦片。
    ///
    /// # 为什么必须记住
    ///
    /// 为了不让用户对着空瓦片干等，缺张时也会先拼一版投出去（Cesium 的
    /// `upsample` 思路）。但那样投出去的图里有**纯黑 region**——画面上
    /// 就是一块黑方块。
    ///
    /// 补齐之后必须**重新拼、重新投**。而重新拼的触发点只有
    /// `deliver_imagery_xyz`（下载完成时）。如果缺的那几张恰好都在
    /// 别的瓦片的 plan 里、已经从缓存命中，就再也不会触发拼装 ——
    /// 黑块就永久留在画面上。
    ///
    /// 实测：`geo=L6(107,45)` 缺 `7/107/50`，之后它进了缓存（`ck` 里
    /// 有），但 `pending` 返回 0、再没重拼，黑块留在那里。
    ///
    /// 所以记下来，每帧尝试重拼一次；拼完整了就移出。
    incomplete_geo: std::collections::HashSet<(u32, u32, u32)>,
    /// **必须是有上限的**：一张 256² RGBA 占 256 KB，全球深层级数百万张，
    /// 无上限的 `HashMap` 会在漫游中把标签页 OOM 掉。
    imagery_mosaic_cache:
        earth_runtime::LruImageCache<(u8, u32, u32), earth_formats::imagery::RgbaImage>,
    /// 已经拼完 mosaic 并投递过的 Geographic 瓦片。
    ///
    /// # 为什么必须记
    ///
    /// 拼完 mosaic 后要把用到的 Mercator「请求中」标记全清掉（否则它们
    /// 永远算在飞、去重表积满后不再发新请求）。但清掉之后，
    /// `pending_imagery` 下一帧又会把同一批瓦片排出来——实测
    /// `delivered` 从 12 涨到 2317，即同一块瓦片被反复重拼重投。
    ///
    /// 引擎那边确实会再次 `load`（它的数据被取走了），但那是为了
    /// 「重新请求同一瓦片」的场景，不该被这里的地毯式重试触发。
    /// 用这个集合把「已完成的」钉住：可见集变化时清空即可。
    imagery_done: std::collections::HashSet<(u32, u32, u32)>,
    /// 地形 provider（未启用地形时为 `None`）。
    terrain: Option<Arc<DemTerrainProvider>>,
    /// 地形瓦片 URL 模板。
    dem_template: Option<String>,
    /// 已投递的地形瓦片数（诊断用）。
    dem_loaded: u64,
    /// 地形瓦片下载调度：去重、在飞上限、失败重试。
    ///
    /// # 为什么键是 `(level, x, y)` 而不是别的东西
    ///
    /// 层级必须来自**可见集**（`Engine::visible_tiles()`），不能自己定一个
    /// 固定层级：`DemTerrainProvider` 只在被请求的那个 `TileId` 或其祖先
    /// 命中缓存，定错层级会「下载了很多、`loaded` 也在涨，但画面毫无变化」。
    ///
    /// 早先这里用 `dem_in_flight` + `dem_delivered` 两个 HashSet 手工去重，
    /// 被证明漏了「交付后移出 in_flight 又不记 delivered 就会无限重请求」
    /// 这类问题（实测同一批 4 个瓦片被请求 176 次）。改由 SDK 统一记账。
    dem_stream: earth_runtime::KeyedStreamer<(u32, u32, u32)>,
    /// 3D Tiles 内容源（未启用时为 `None`）。
    tiles3d: Option<Arc<earth_platform::delivered_content::DeliveredContentSource>>,
    /// tileset.json 的基准 URL（用于把相对 uri 拼成绝对地址）。
    tileset_base: Option<String>,
    /// 3D Tiles 内容下载调度（键是相对 tileset 的 uri）。
    ///
    /// 与影像/地形不同，这里的「坐标」是字符串 uri，还可能两个 uri 指向
    /// 同一个文件——所以用通用调度器而不是瓦片调度器。
    tiles3d_stream: earth_runtime::KeyedStreamer<String>,
}

/// 页面侧的下载通道（`fetch` 由 JS 发起，SDK 只记账）。
///
/// # 为什么需要它
///
/// `KeyedStreamer` 要求一个 [`earth_runtime::HttpFetcher`] 来「发起请求」，
/// 但在 Web 上真正的下载必须由页面做（Rust 侧单线程 + 异步 fetch）。
/// 所以这里给一个**只记账不下载**的实现：`request` 记下 URL，
/// `poll` 永远返回空——实际结果由页面 `fetch` 完再调 `deliver_*` 投递。
///
/// 这样做的代价是「同一份 URL 记录被存两次」（这里的 `requested` 与
/// `KeyedStreamer` 的 `in_flight`），换来的是**所有资源共用一套调度逻辑**，
/// 而不是三份各写一遍的去重代码——那三份以前分别漏过一次重试或一次清理。
#[derive(Debug, Default)]
struct WebChannel;

impl earth_runtime::HttpFetcher for WebChannel {
    fn request(&self, _url: &str) {
        // 页面自己从 `pending_*` 拿到了 URL，不需要在这里再传一次。
    }
    fn poll(&self) -> Vec<(String, earth_runtime::FetchResult)> {
        Vec::new()
    }
}

/// 地形瓦片的同时在飞上限。
///
/// 地形瓦片是 256×256 PNG，单张约 20~40 KB，但解码比影像贵得多
/// （逐像素算高程 + 触发网格重建），所以比影像的 8 张更保守。
const MAX_DEM_IN_FLIGHT: usize = 4;

/// 3D Tiles 内容的在飞上限。内容可能几十 MB，取更小的值避免挤占带宽。
const MAX_T3D_IN_FLIGHT: usize = 4;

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
    start_full(
        canvas_id,
        width,
        height,
        imagery_url,
        None,
        None,
        None,
        None,
    )
    .await
}

/// 完整启动入口：影像 + 在线瓦片 + 地形 + 视角 + 高程夸张。
///
/// # 为什么参数这么多
///
/// 它们全部来自页面查询串（`?imagery=...&tiles=...&dem=...`），是扁平
/// 的配置项。拼成一个结构体要在 wasm-bindgen 那边额外做一次对象映射，
/// 对「一次性启动」这种调用反而不划算。超过 7 个参数会触发
/// `clippy::too_many_arguments`，这里显式豁免并留一个后续重构的记号。
#[allow(clippy::too_many_arguments)]
#[wasm_bindgen]
pub async fn start_full(
    canvas_id: &str,
    width: u32,
    height: u32,
    imagery_url: Option<String>,
    online_template: Option<String>,
    dem_tpl: Option<String>,
    zoom: Option<f64>,
    height_exaggeration: Option<f64>,
) -> Result<String, JsValue> {
    // **第一件事就是装日志后端**。
    //
    // 之前全项目的 `log::info!` / `log::error!` 都因为没人 `set_logger`
    // 而被静默丢弃，浏览器控制台一片空白。画面全黑时没有任何线索，
    // 只能靠猜。这一行让「能力探测摘要」「GPU 未捕获错误」「降级警告」
    // 全部出现在控制台里。
    earth_platform::web_log::init(log::LevelFilter::Info);
    // **装上 panic hook。**
    //
    // 没有它时 wasm 里的 panic 只表现为 `RuntimeError: unreachable`，
    // 看不到任何原因——排查「一启动就崩」时完全瞎。这个坑当场就踩到了：
    // 图集尺寸超限导致 panic，日志里只有 unreachable，只能靠逐个
    // 常量试。
    //
    // 挂到 `window.__earthPanic` 也给自动化脚本读取。
    std::panic::set_hook(Box::new(|info| {
        let msg = format!("PANIC: {info}");
        log::error!("{msg}");
        if let Some(w) = web_sys::window() {
            let _ = js_sys::Reflect::set(
                &w,
                &"__earthPanic".into(),
                &wasm_bindgen::JsValue::from_str(&msg),
            );
        }
    }));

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

    // --- 在线影像瓦片（可选）---
    //
    // 分工：**JS 负责下载，Rust 只做同步消费**。引擎的 `TileDataSource::load`
    // 是同步的，而浏览器只有异步 fetch，在单线程 wasm 里同步等待会死锁。
    // 所以这里挂一个被动接收的源，页面每帧把下载好的字节投递进来。
    let (online, online_template) = match online_template.as_deref() {
        Some(tpl) if !tpl.is_empty() => {
            let src = Arc::new(earth_platform::delivered_source::DeliveredTileSource::new(
                "web-fetch",
            ));
            log::info!("在线瓦片已启用：{tpl}");
            (Some(src), Some(tpl.to_owned()))
        }
        _ => (None, None),
    };

    let mut engine = Engine::new(engine_config)
        .map_err(|e| JsValue::from_str(&format!("引擎初始化失败：{e}")))?;
    // 起始缩放：地形起伏在全球视图下看不出来（6000 m 只占球半径 0.1%），
    // 验证时需要拉近。`zoom < 1` 表示拉近（与 `OrbitCamera::zoom` 一致）。
    if let Some(z) = zoom
        && z.is_finite()
        && z > 0.0
    {
        engine.camera_mut().zoom(z);
        log::info!("起始缩放 {z}，相机距离 {:.3e} m", engine.camera().range);
    }
    // 数据源挂在 `Engine` 上（不是配置上）：它是一个有状态的运行期对象，
    // 引擎要持续从它 `load`。
    if let Some(src) = &online {
        engine = engine.with_tile_source(src.clone());
    }

    // --- 地形（可选）---
    //
    // 与在线影像同一个套路：JS 下载、Rust 解码后 `ingest`。provider 本身
    // 不碰网络（它只做「字节 → 高程」），所以这里只创建它并挂到引擎上，
    // 实际瓦片由 [`deliver_dem`] 逐步喂进来。
    //
    // `min_level` 必须跟着数据层级走：如果 provider 的最小层级高于
    // 引擎在全局视图下查询的层级，就会出现「provider 被查询但一次不命中」
    // ——A/B 差异 0.00，比报错难查得多（原生路径踩过这个坑）。
    // 高程夸张系数：1.0 = 真实比例。真实地形在全球/区域视图下起伏
    // 只有球半径的千分之一，肉眼几乎看不出；调试与演示时可以放大。
    let height_exaggeration = height_exaggeration.unwrap_or(1.0).clamp(0.1, 20.0);
    let terrain = match dem_tpl.as_deref() {
        Some(tpl) if !tpl.is_empty() => match build_terrain_provider(height_exaggeration) {
            Ok(p) => {
                engine.set_terrain_provider(p.clone());
                log::info!("地形已启用：{tpl}");
                Some(p)
            }
            Err(e) => {
                log::warn!("地形 provider 创建失败：{e}");
                None
            }
        },
        _ => None,
    };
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
            drag_button: None,
            last_error: None,
            online,
            online_template,
            online_started: 0,
            incomplete_geo: std::collections::HashSet::new(),
            imagery_mosaic_cache: earth_runtime::LruImageCache::new(
                earth_runtime::DEFAULT_IMAGE_CACHE_CAPACITY,
            ),
            imagery_done: std::collections::HashSet::new(),
            pending_zoom: earth_runtime::ZoomAccumulator::new(),
            terrain,
            dem_template: dem_tpl.filter(|t| !t.is_empty()),
            dem_loaded: 0,
            dem_stream: earth_runtime::KeyedStreamer::new(MAX_DEM_IN_FLIGHT),
            tiles3d: None,
            tileset_base: None,
            tiles3d_stream: earth_runtime::KeyedStreamer::new(MAX_T3D_IN_FLIGHT),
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
        // 先消化滚轮累积量，再选瓦片——相机的 range 决定 LOD。
        self.apply_zoom();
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

    /// 左键拖动：**移动视线中心**，让地球跟着鼠标走。
    ///
    /// # 为什么不是 `rotate`
    ///
    /// 早期这里调的是 `rotate`（改 heading/pitch），结果是：地球绕固定点
    /// 北京公转，北极始终钉在画面正上方，往下一拖就越来越仰视直到钻进
    /// MAX_PITCH。用户感受是「拖起来很晃，而且看不到别的大陆」。
    /// 原生窗口用的是 `pan`（`native.rs` 左键分支），Web 端必须一致。
    ///
    /// # 灵敏度：按「地表跟手」而不是固定角速度
    ///
    /// 直觉期望是「按住的那块地被鼠标拖着走」：拖 100 px，地表就移动
    /// 相当于 100 px 的距离。这要求把像素换算成**相机距离尺度上的角度**：
    ///
    /// ```text
    /// 左键拖动：**旋转地球**（Cesium `rotate3D`）。
    ///
    /// # 为什么不是平移
    ///
    /// Cesium 的 `rotateEventTypes = LEFT_DRAG`（3D 模式），而
    /// `translateEventTypes = LEFT_DRAG` 只在 2D / 哥伦布视图生效。
    /// 本项目早先让左键平移，与 Cesium 手感完全不同——用户第一反应
    /// 就是「和 Cesium 不一样」。
    ///
    /// 视觉上 `rotate` 与 `pan` 很像（都是地球跟着拖），但语义不同：
    /// `rotate` 保持相机**到地心的距离**，只改方位/俯仰，于是拖动时
    /// 地平线会随之抬起或压下；`pan` 则是沿地表滑行、距离不变。
    ///
    /// # 落到 `pan` 而不是 `rotate`（这是「拖动完全不对」的根因）
    ///
    /// Cesium 的 `rotate3D` 调 `camera.rotateRight(deltaPhi)` /
    /// `rotateUp(deltaTheta)`，即**相机绕自身 up/right 轴转**。在轨道
    /// 模型里它等价于「**视线中心沿地表移动**」，而不是改相机朝向。
    ///
    /// 实测（Cesium 12000 km 拖 250 px）：经度 `116.39° → 23.39°`，
    /// 而 `heading` 几乎不动（360° → 0°）。早先这里调的是
    /// `OrbitCamera::rotate`，改的是 `heading` —— 那是「相机脑袋朝向」，
    /// 只会让画面绕中心打转，地球不会转到别的地方去。用户说「左键拖动
    /// 完全不对」就是这个。
    fn drag_rotate(&mut self, dx: f64, dy: f64) {
        if !(dx.is_finite() && dy.is_finite()) {
            return;
        }
        let (d_lon, d_lat) = earth_platform::window::drag_deltas(
            self.size.0,
            self.size.1,
            self.engine.camera().range,
            dx,
            dy,
        );
        self.engine.camera_mut().pan(d_lon, d_lat);
    }

    /// 右键拖动：**缩放**（Cesium `zoom3D2`）。
    ///
    /// Cesium 把 `RIGHT_DRAG` 放进 `zoomEventTypes`：纵向拖动改变相机
    /// 与地表的距离——向上拖拉近、向下拖拉远。
    ///
    /// # 为什么用「纵向像素 → 对数距离」
    ///
    /// `zoom3D2` 沿视线方向移动固定的世界距离；在轨道相机模型里等价于
    /// 按比例缩放 `range`。用指数换算（`ZOOM_BASE^ticks`）保证「拖同样
    /// 的像素数，远近两端的缩放比例一致」——线性改 `range` 会让高空
    /// 几乎没反应、低空一下就撞地。
    ///
    /// 同样走 `pending_zoom` 累积器，与滚轮共用同一套平滑逻辑：
    /// 按住右键拖时是连续运动，松手后按 Cesium 的 `inertiaZoom` 收敛。
    fn drag_zoom(&mut self, dy: f64) {
        // 亚像素抖动会给出 0.2~0.5 px 的 dy，纯横向拖动时不该被当成
        // 缩放。1 px 门槛见 `earth_runtime` 里 `DragKind::Zoom` 的说明。
        if !dy.is_finite() || dy.abs() < 1.0 {
            return;
        }
        // 向上拖（dy < 0）→ 拉近 → 正刻度。300 px 约等于滚轮 1 格，
        // 与滚轮的手感量级对齐（一次拖满屏 ≈ 2 格）。
        self.pending_zoom.push(-dy / 300.0);
    }

    /// 中键 / Ctrl+左键拖动：**倾斜**（Cesium `tilt3D`）。
    ///
    /// 与 `rotate` 的区别：`tilt` 不绕地心转，只把俯仰角从 90° 往 0°
    /// 拉（或反过来），横向拖动改方位角但不改变视线中心的经纬度。
    ///
    /// 本项目的 `OrbitCamera` 是「中心点 + 方位/俯仰/距离」模型，
    /// `tilt` 与 `rotate` 落到同一组字段上——差别在**符号**：
    /// Cesium 的 tilt 是「往下拖 → 俯仰变平」，这里用同样的符号。
    fn drag_tilt(&mut self, dx: f64, dy: f64) {
        if !(dx.is_finite() && dy.is_finite()) || dy.abs() < 1.0 {
            return;
        }
        let (dh, dp) = earth_platform::window::orbit_deltas(
            self.size.0,
            self.size.1,
            self.engine.camera().range,
            dx,
            dy,
        );
        // tilt 只改俯仰：横向不产生方位变化（与 Cesium `tilt3D` 一致，
        // 它只沿 tilt 方向移动相机，不绕地心转）。
        let _ = dh;
        self.engine.camera_mut().rotate(0.0, dp);
    }

    /// Shift + 左键：**观察**（Cesium `look3D`）。
    ///
    /// Cesium 的 `look` 只改相机朝向，不移动视点中心——用于「原地转头」。
    /// 本项目的轨道相机没有独立的视线方向，退化处理为「小幅旋转」：
    /// 位移按 `look` 的量级缩小（Cesium 的 `look3D` 比 rotate 细），
    /// 视觉上是「微微调整观察角」，不会把地球甩出去。
    fn drag_look(&mut self, dx: f64, dy: f64) {
        if !(dx.is_finite() && dy.is_finite()) {
            return;
        }
        let (dh, dp) = earth_platform::window::orbit_deltas(
            self.size.0,
            self.size.1,
            self.engine.camera().range,
            dx,
            dy,
        );
        // 0.25：`look` 是精细调整，放大到跟 rotate 一样会让用户误以为
        // 拖错了模式。
        self.engine.camera_mut().rotate(dh * 0.25, dp * 0.25);
    }

    /// 消化本帧的滚轮累积量。
    ///
    /// 由 `render_one` 在 `engine.update` **之前**调用：相机的 range
    /// 决定 LOD，先改 range 再选瓦片，本帧就能按新距离细化。
    fn apply_zoom(&mut self) {
        let factor = self.pending_zoom.step();
        if (factor - 1.0).abs() > f64::EPSILON {
            self.engine.camera_mut().zoom(factor);
        }
    }
}

// ---------------------------------------------------------------------------
// 交互（由页面的 JS 事件转发进来）
// ---------------------------------------------------------------------------

/// 拖动模式——**与 Cesium `ScreenSpaceCameraController` 的 3D 默认映射一致**。
///
/// # 映射来源
///
/// Cesium `Scene/ScreenSpaceCameraController.js` 的默认值：
///
/// ```text
/// translateEventTypes = LEFT_DRAG ...  // 仅 2D / 哥伦布视图
/// rotateEventTypes    = LEFT_DRAG      // 3D：旋转地球（heading + pitch）
/// zoomEventTypes      = [RIGHT_DRAG, WHEEL, PINCH]
/// tiltEventTypes      = [MIDDLE_DRAG, PINCH,
///                        {LEFT_DRAG,  Ctrl}, {RIGHT_DRAG, Ctrl}]
/// lookEventTypes      = {LEFT_DRAG, Shift}
/// ```
///
/// 所以 3D 模式下**左键不是平移，是旋转**——这是本项目早先搞反的地方
/// （左键平移、右键倾斜），与 Cesium 的手感完全不同。
///
/// # 各模式改的是相机哪个量
///
/// 对照 Cesium 的三个 action：
///
/// - `rotate3D`：绕地心转 `heading`，并把 `pitch` 从 90° 往 0° 拉。
///   本项目的 `OrbitCamera::rotate(dh, dp)` 就是它。
/// - `tilt3D`：只改俯仰（不绕地心转），左右拖动改 `heading`。
///   本项目 `OrbitCamera::rotate(0, dp)` + `rotate(dh, 0)`。
/// - `zoom3D`：相机沿视线前后移动，即改 `range`。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DragButton {
    /// 左键（无修饰键）：旋转地球——左右改 heading，上下改 pitch。
    Rotate,
    /// 右键 / 滚轮 / 双指捏合：缩放（改 `range`）。
    ///
    /// 右键拖动是**纵向拖动改距离**，与 Cesium `zoom3D2` 一致：
    /// 向上下拖改变相机与地表的距离。
    Zoom,
    /// 中键，或 Ctrl + 左/右键：倾斜——只改俯仰，不绕地心转。
    Tilt,
    /// Shift + 左键：`look`——自由观察方向，不改相机位置。
    ///
    /// 本项目的 `OrbitCamera` 是「目标点 + 方位/俯仰/距离」模型，
    /// 没有自由 look。这里退化为只改 heading/pitch 的小幅调整，
    /// 与 Cesium 的 look 视觉上接近（不移动视点中心）。
    Look,
}

/// 鼠标按下开始拖动。
///
/// `button` 用浏览器的 `MouseEvent.button` 编号：0 = 左键、1 = 中键、
/// 2 = 右键。`ctrl` / `shift` 是按下时的修饰键状态。
///
/// # 映射严格照 Cesium 的 3D 默认值
///
/// | 手势 | 模式 |
/// |---|---|
/// | 左键 | `Rotate`（旋转地球） |
/// | Shift + 左键 | `Look` |
/// | Ctrl + 左键 | `Tilt`（倾斜） |
/// | 中键 | `Tilt` |
/// | Ctrl + 右键 | `Tilt` |
/// | 右键 | `Zoom`（纵向拖动改距离） |
///
/// # 修饰键优先于按键
///
/// Cesium 用 `KeyboardEventModifier` 给同一个按键挂多个 action，
/// 带修饰键的组合先匹配。这里的顺序就是照它的优先级排的：
/// `Shift+左` / `Ctrl+左` 都排在裸左键之前，否则永远命中不到。
///
/// # 为什么修饰键在按下时快照
///
/// 拖动过程中松开 Ctrl 不该让操作中途变成另一种模式——Cesium 的
/// `CameraEventAggregator` 也是按「按下时刻的组合」匹配 gesture，
/// 中途不切换。
#[wasm_bindgen]
pub fn pointer_down(x: f64, y: f64, button: i32, ctrl: bool, shift: bool) {
    EARTH.with(|cell| {
        if let Some(app) = cell.borrow_mut().as_mut() {
            app.last_pointer = Some((x, y));
            app.drag_button = Some(match (button, ctrl, shift) {
                // Shift + 左键：look
                (0, _, true) => DragButton::Look,
                // Ctrl + 左键 / Ctrl + 右键：tilt
                (0 | 2, true, _) => DragButton::Tilt,
                // 中键：tilt
                (1, _, _) => DragButton::Tilt,
                // 裸左键：rotate（3D 默认）
                (0, _, _) => DragButton::Rotate,
                // 裸右键：zoom
                (2, _, _) => DragButton::Zoom,
                // 其余按键不参与拖拽
                _ => return,
            });
        }
    });
}

/// 鼠标移动。只在拖动状态下生效（`pointer_down` 之后）。
#[wasm_bindgen]
pub fn pointer_move(x: f64, y: f64) {
    EARTH.with(|cell| {
        let mut guard = cell.borrow_mut();
        let Some(app) = guard.as_mut() else { return };
        let (Some((px, py)), Some(button)) = (app.last_pointer, app.drag_button) else {
            return;
        };
        app.last_pointer = Some((x, y));
        let (dx, dy) = (x - px, y - py);
        match button {
            DragButton::Rotate => app.drag_rotate(dx, dy),
            DragButton::Zoom => app.drag_zoom(dy),
            DragButton::Tilt => app.drag_tilt(dx, dy),
            DragButton::Look => app.drag_look(dx, dy),
        }
    });
}

/// 诊断：拖动换算所用的视口尺寸与每像素角度。
///
/// 排查「横向拖动时上下也在转」「灵敏度不对」时，必须先确认这个尺寸
/// 与实际 canvas 一致——不一致的话所有换算都基于错误的基准。
#[wasm_bindgen]
pub fn drag_diag() -> String {
    EARTH.with(|cell| {
        let guard = cell.borrow();
        let Some(app) = guard.as_ref() else {
            return "{}".to_string();
        };
        let (w, h) = app.size;
        let range = app.engine.camera().range;
        let per_px = earth_platform::window::surface_rad_per_pixel(w, h, range);
        format!(
            "{{\"size\":[{w},{h}],\"range\":{range},\"per_px\":{per_px},\"deg_per_px\":{}}}",
            per_px.to_degrees()
        )
    })
}

/// 鼠标抬起，结束拖动。
#[wasm_bindgen]
pub fn pointer_up() {
    EARTH.with(|cell| {
        if let Some(app) = cell.borrow_mut().as_mut() {
            app.last_pointer = None;
            app.drag_button = None;
        }
    });
}

/// 滚轮。
///
/// `delta` 是 `WheelEvent.deltaY` 的**反号**值（正 = 放大）。
///
/// # 单位校正
///
/// 浏览器按 `deltaMode` 给不同单位：
///
/// - `DOM_DELTA_PIXEL = 0`：像素。鼠标一格约 100，触控板一次 1…20。
/// - `DOM_DELTA_LINE = 1`：行。Firefox 常见，一格约 3。
/// - `DOM_DELTA_PAGE = 2`：页。极少见，一格 = 一屏。
///
/// 早期实现无条件除以 100，把 Firefox 的「3 行」当成 0.03 格——几乎不动，
/// 而触控板一次 300 px 又变成一次缩 3 格。这里按 `delta_mode` 分别换算，
/// 再对单次事件做**上限钳制**：触摸板惯性滚动会连发几十个事件，
/// 每个都按满格处理会导致一次手势缩放到头。
#[wasm_bindgen]
pub fn wheel(delta: f64, delta_mode: i32) {
    EARTH.with(|cell| {
        if let Some(app) = cell.borrow_mut().as_mut() {
            let ticks = match delta_mode {
                // 像素：100 px ≈ 1 格，与 Chrome / Edge 的鼠标滚轮一致。
                0 => delta / 100.0,
                // 行：1 行 ≈ 1 格（与 winit 的 LineDelta 对齐）。
                1 => delta,
                // 页：1 页 ≈ 10 格（页模式下滚动条跨一屏，缩得太猛很难用）。
                _ => delta * 10.0,
            };
            // **只累积，不立刻缩放**。
            //
            // 滚轮按住持续滚动、触控板双指滑动都会以 60~120 Hz 派发
            // 小增量（`deltaMode=0` 时常见 4~40 px，即 0.04~0.4 格）。
            // 早先每个事件都直接换算并施加，于是：
            // - 单次量太小，看起来「按住滚轮几乎不动」；
            // - 若放大增益补偿，几十个事件叠加又会瞬间冲到底。
            //
            // 现在攒进 `ZoomAccumulator`，由 `render_one` 每帧消化一部分
            // 并按 Cesium 的 `inertiaZoom` 曲线衰减。高频与低频事件
            // 最终滚过同样的距离，而运动中始终平滑。
            app.pending_zoom.push(ticks);
        }
    });
}

/// 构造 Terrain-RGB / Terrarium 的 provider。
///
/// 参数与原生路径（`main.rs::attach_dem`）保持一致，这样两边看到的地形
/// 起伏相同：
///
/// - **垂直分辨率 0.25 m**：Terrarium 的原生精度是 1/256 m，0.25 m 量化
///   足以保住细节，同时 u16 量程能覆盖 0…16383 m（珠峰在范围内）。
/// - **鞋边 1000 m**：瓦片接缝处向下延伸的裙边，遮住相邻层级的缝隙。
/// - **夸张系数 1.0**：不放大高程，保持与真实比例一致。
/// - **可用层级 14**：AWS Terrain Tiles 到 z=14；更深层级靠上采样。
fn build_terrain_provider(height_exaggeration: f64) -> Result<Arc<DemTerrainProvider>, String> {
    let structure = earth_formats::terrain::HeightmapStructure::new(0.25, 0.0)
        .map_err(|e| format!("高程量化结构非法：{e}"))?;
    let raster =
        earth_formats::terrain_rgb::TerrainRgbProvider::new("{z}/{x}/{y}.png", 14, 256, structure)
            .map_err(|e| format!("地形 provider 模板非法：{e}"))?
            .with_name("web-dem");
    Ok(Arc::new(DemTerrainProvider::new(
        raster,
        14,
        1000.0,
        height_exaggeration,
    )))
}

/// 投递一个下载好的地形瓦片（Terrarium 编码的 PNG）。
///
/// # 为什么先按 Terrarium 解，而不是直接 `ingest`
///
/// `DemTerrainProvider::ingest` 走的是 **Terrain-RGB** 公式
/// （`-10000 + 0.1*(R*65536+G*256+B)`），而 AWS Terrain Tiles 用的是
/// **Terrarium**（`R*256+G+B/256-32768`）。两者相差一个数量级，混用会
/// 得到「高程全是三千万米」，看起来像坐标系出了问题。所以这里显式先
/// `decode_terrarium` 再 `ingest_heights`。
#[wasm_bindgen]
pub fn deliver_dem(z: u32, x: u32, y: u32, bytes: &[u8]) -> bool {
    use earth_streaming::{TileId, TilingScheme};

    let Ok(tile) = TileId::new(TilingScheme::Geographic, z, x, y) else {
        log::warn!("地形瓦片坐标非法：{z}/{x}/{y}");
        return false;
    };

    EARTH.with(|cell| {
        let mut guard = cell.borrow_mut();
        let Some(app) = guard.as_mut() else {
            return false;
        };
        let Some(provider) = app.terrain.clone() else {
            return false;
        };

        let Ok(img) = earth_formats::png::decode_png(bytes) else {
            log::warn!("地形瓦片 {z}/{x}/{y} 不是合法 PNG");
            app.dem_stream.mark_failed(&(z, x, y));
            return false;
        };
        // `decode_terrarium` 直接返回 `Vec<f64>`（不做错误报告：逐像素
        // 解码不会失败，越界像素按 0 处理）。
        let heights = earth_formats::terrain_rgb::decode_terrarium(&img);
        match provider.ingest_heights(&heights, img.width(), img.height(), tile) {
            Ok(()) => {
                app.dem_loaded += 1;
                // 新地形到了，让引擎重建受影响的瓦片网格。不通知的话，
                // 数据在缓存里但几何还是旧的——表现是"地形不生效"。
                app.engine.invalidate_terrain_meshes();
                true
            }
            Err(e) => {
                log::warn!("地形瓦片 {z}/{x}/{y} 摄入失败：{e}");
                // 摄入失败不能被算作已交付，否则这张瓦片永不再试。
                app.dem_stream.mark_failed(&(z, x, y));
                false
            }
        }
    })
}

/// 报告地形下载失败（释放去重标记，允许重试）。
#[wasm_bindgen]
pub fn fail_dem(z: u32, x: u32, y: u32) {
    EARTH.with(|cell| {
        let mut guard = cell.borrow_mut();
        if let Some(app) = guard.as_mut() {
            app.dem_stream.mark_failed(&(z, x, y));
        }
    });
}

/// 取下一批应下载的地形瓦片（`"z/x/y"` 的 JSON 数组）。
///
/// # 层级必须取自可见集，不能自己定
///
/// `DemTerrainProvider::request_tile_geometry` 只在**请求的那个 TileId**
/// 或其**祖先**命中缓存。所以只投递 level 6 而引擎在全球视图下请求
/// level 2，就永远拿不到数据——表现是「下载了 24 张地形、`loaded` 也在涨，
/// 但画面与无地形完全一致」，且不报任何错。
///
/// 正确做法是直接用 `Engine::visible_tiles()` 里的瓦片：它们就是
/// `sync_tiles` 会去 `request_tile_geometry` 的那些。
#[wasm_bindgen]
pub fn pending_dem() -> String {
    EARTH.with(|cell| {
        let mut guard = cell.borrow_mut();
        let Some(app) = guard.as_mut() else {
            return "[]".to_owned();
        };
        if app.terrain.is_none() {
            return "[]".to_owned();
        }

        // 先克隆瓦片列表再改调度器（借用检查）。
        let visible = app.engine.visible_tiles().to_vec();
        let mut out = Vec::new();
        let mut items = Vec::new();
        for t in visible {
            if items.len() >= MAX_DEM_IN_FLIGHT {
                break;
            }
            let key = (t.level, t.x, t.y);
            // 已交付/在飞的跳过。判断交给调度器，避免「两个集合各记一半」
            // 那种容易漏的状态分裂（实测同一批 4 张被请求了 176 次）。
            if app.dem_stream.is_active_or_done(&key) {
                continue;
            }
            let Some(tpl) = app.dem_template.as_deref() else {
                break;
            };
            let url = earth_runtime::expand_url_template(
                tpl,
                earth_runtime::TileXyz::new(t.level as u8, t.x, t.y),
            );
            // 返回 `[["z/x/y", url], ...]`：URL 也由 Rust 给，
            // 页面不必再展一遍模板（两份展开逻辑必然有一份会漏掉
            // `{reverseY}` 这类别名——DEM 上就漏过一次）。
            out.push(format!("[\"{}/{}/{}\",\"{}\"]", t.level, t.x, t.y, url));
            items.push((key, url));
        }
        // 只有真正发出去的那些可以返回给页面。多返回的会让页面下载
        // 一份永远不会被认领的结果——白耗带宽。
        let sent = app
            .dem_stream
            .request(items.iter().map(|(k, u)| (k, u.clone())), &WebChannel);
        out.truncate(sent);
        if out.is_empty() && app.dem_loaded == 0 {
            log::info!("地形：可见集为空，暂无可下载瓦片");
        }
        format!("[{}]", out.join(","))
    })
}

/// 从 URL 加载 3D Tiles 的 tileset.json 并挂到引擎上。
///
/// # 内容字节怎么来
///
/// 与影像/地形同一套路：这里只下载并解析 `tileset.json`（很小），
/// 真正的 b3dm / glb 由页面按 [`pending_tiles3d`] 给出的清单去 `fetch`，
/// 完成后调 [`deliver_tiles3d`] 投递。
///
/// 之所以不让 Rust 直接下载内容：内容可能几十 MB、多个并行，
/// 而 wasm 侧没有并发原语，放在 JS 的 `fetch` 里才能利用浏览器的连接池。
#[wasm_bindgen]
pub async fn load_tileset(url: &str) -> Result<String, JsValue> {
    const MAX_BYTES: usize = 32 << 20;

    let bytes = earth_platform::web::fetch_bytes(url, MAX_BYTES)
        .await
        .map_err(|e| JsValue::from_str(&format!("下载 tileset.json 失败：{e}")))?;
    let text = std::str::from_utf8(&bytes)
        .map_err(|e| JsValue::from_str(&format!("tileset.json 不是合法 UTF-8：{e}")))?;
    let tileset = earth_formats::tiles3d_json::parse_tileset_json(text)
        .map_err(|e| JsValue::from_str(&format!("解析 tileset.json 失败：{e}")))?;
    let tile_count = tileset.content_uris.len();

    // 基准 URL：取到最后一个 `/` 为止。相对 uri 都基于它拼接。
    let base = url
        .rfind('/')
        .map_or(String::new(), |i| url[..=i].to_owned());

    EARTH.with(|cell| {
        let mut guard = cell.borrow_mut();
        let Some(app) = guard.as_mut() else {
            return Err(JsValue::from_str("引擎尚未初始化"));
        };
        let src =
            Arc::new(earth_platform::delivered_content::DeliveredContentSource::new("web-tiles3d"));
        app.engine.attach_tiles3d(Arc::new(tileset), src.clone());
        app.tiles3d = Some(src);
        app.tileset_base = Some(base.clone());
        app.tiles3d_stream.clear();
        log::info!("3D Tiles 已加载：{tile_count} 个内容 uri，基准 {base}");
        Ok(format!("tileset 已加载：{tile_count} 个内容"))
    })
}

/// 取下一批应下载的 3D Tiles 内容（相对 uri 的 JSON 数组）。
#[wasm_bindgen]
pub fn pending_tiles3d() -> String {
    EARTH.with(|cell| {
        let mut guard = cell.borrow_mut();
        let Some(app) = guard.as_mut() else {
            return "[]".to_owned();
        };
        let Some(src) = &app.tiles3d else {
            return "[]".to_owned();
        };
        // 直接问 tileset 要全部内容 uri，再看哪些还没请求过。
        // 真正的按需加载（按可见性）需要 `visible_models`，但那是
        // `TileModel` 而不是 uri，映射不到源码 uri——所以这里一次性
        // 下载全部内容。对演示级 tileset（几个到几十个 tile）足够。
        let all: Vec<String> = app
            .engine
            .tileset_content_uris()
            .into_iter()
            .flatten()
            .collect();

        // 用通用调度器记账：它同时处理「已交付」「在飞」「失败可重试」，
        // 以及「同一个 uri 只下载一次」。`src.mark_requested` 那层是
        // `DeliveredContentSource` 自己的防御性去重，两层都在不冲突。
        let base = app.tileset_base.clone().unwrap_or_default();
        let mut out = Vec::new();
        let mut items = Vec::new();
        for uri in all {
            if items.len() >= MAX_T3D_IN_FLIGHT {
                break;
            }
            if app.tiles3d_stream.is_active_or_done(&uri) || !src.mark_requested(&uri) {
                continue;
            }
            let url = if uri.starts_with("http") {
                uri.clone()
            } else {
                format!("{base}{uri}")
            };
            out.push(format!(
                "[\"{}\",\"{}\"]",
                json_escape(&uri),
                json_escape(&url)
            ));
            items.push((uri.clone(), url));
        }
        let sent = app
            .tiles3d_stream
            .request(items.iter().map(|(k, u)| (k, u.clone())), &WebChannel);
        out.truncate(sent);
        format!("[{}]", out.join(","))
    })
}

/// 投递一份 3D Tiles 内容字节（b3dm / glb）。
#[wasm_bindgen]
pub fn deliver_tiles3d(uri: &str, bytes: &[u8]) -> bool {
    EARTH.with(|cell| {
        let mut guard = cell.borrow_mut();
        let Some(app) = guard.as_mut() else {
            return false;
        };
        let Some(src) = &app.tiles3d else {
            return false;
        };
        src.deliver(uri, bytes.to_vec());
        true
    })
}

/// 报告一次 3D Tiles 内容下载失败。
#[wasm_bindgen]
pub fn fail_tiles3d(uri: &str) {
    EARTH.with(|cell| {
        let mut guard = cell.borrow_mut();
        if let Some(app) = guard.as_mut() {
            app.tiles3d_stream.mark_failed(&uri.to_owned());
            if let Some(src) = &app.tiles3d {
                src.fail(uri);
            }
        }
    });
}

/// 取下一批应当下载的**影像瓦片**（`"zoom/x/y"` 的 JSON 数组）。
///
/// # 与 `pending_tiles` 的区别
///
/// `pending_tiles` 问的是「哪些 **Geographic** 瓦片缺影像」，页面拿到的是
/// 内核坐标，还得自己换算成服务商的 Mercator 层级与行号——那段换算有三层
/// 约定（层级 +1、行号南北翻转、一张 Geographic 覆盖多张 Mercator），
/// 写错不报错、只表现为画面错位或缺块。
///
/// 这里直接把坐标换算交给 `earth_engine::online_tiles::imagery_requests`，
/// 页面只需把拿到的 `z/x/y` 塞进模板。这也是把该逻辑从示例搬进引擎的理由：
/// **示例不该有可错的业务规则**。
///
/// 已投递/已在飞的去重仍由 `DeliveredTileSource` 负责，页面不必维护集合。
#[wasm_bindgen]
pub fn pending_imagery(max: usize) -> String {
    EARTH.with(|cell| {
        let guard = cell.borrow();
        let Some(app) = guard.as_ref() else {
            return "[]".to_owned();
        };
        let Some(src) = &app.online else {
            return "[]".to_owned();
        };
        let mut out: Vec<String> = Vec::new();
        // **按层级从深到浅排，深层优先下载。**
        //
        // `visible_tiles()` 是按 TileId 升序的，`level` 小的（L3/L4 保底
        // 粗层）排在前面。而 `max` 通常只有 8，于是下载额度**全被粗层
        // 吃掉**，真正决定画面清晰度的深层瓦片永远轮不到。
        //
        // 实测证据：`pending` 返回的前两项是 `4/12/0/3/12/7`、`4/13/0/...`
        // —— zoom=4 对应 L3 瓦片，而当时可见集里还有 L7/L8。
        //
        // 粗层本来就有程序化低清占位兜底，晚一点下没损失；深层不下就是
        // 一块纯黑或糊块。
        let mut ordered: Vec<_> = app.engine.visible_tiles().to_vec();
        ordered.sort_by(|a, b| b.level.cmp(&a.level));

        // **清理「孤儿」请求标记：不属于任何当前可见瓦片的 plan。**
        //
        // # 这是 13 fps 的直接原因
        //
        // `mark_requested_xyz` 一打标记，只有「该 Geographic 瓦片拼装成功
        // 时按它的 plan 逐个清」这一条清理路径。可见集一变（相机移动、
        // LOD 抖动），旧 plan 里的标记就**再也没有代码去清**——成了孤儿。
        //
        // 孤儿标记的后果是双重的：
        //   1. `requested` 计数一直下去不了 → `mark_requested_xyz` 对
        //      同 key 返回 false → 那张瓦片**永远不再请求**；
        //   2. `pending` 每轮都被这些 key 挡掉，`out` 为空 → `started=0`，
        //      画面缺块永远补不上。
        //
        // 实测证据：`requested` 恒为 6，key 是 `7/104/46..51`（三条 L6
        // 瓦片各两张），`failed=0`、`cached` 不涨、`delivered` 却一路
        // 涨到 583 —— 每帧重拼、每帧缺这 6 张，帧率掉到 13 fps。
        //
        // 修法：既然「可见集」是唯一真相，就按可见集重算合法 plan 集合，
        // 把不在里面的标记全部清掉。
        let mut legal: std::collections::HashSet<(u8, u32, u32)> = std::collections::HashSet::new();
        for t in &ordered {
            if let Ok(list) = earth_engine::online_tiles::imagery_requests(*t, IMAGERY_MAX_ZOOM) {
                for it in list {
                    legal.insert((it.zoom, it.x, it.y));
                }
            }
        }
        for key in src.requested_xyz_keys() {
            if !legal.contains(&key) {
                src.clear_requested_xyz(key.0, key.1, key.2);
            }
        }
        for t in &ordered {
            if out.len() >= max {
                break;
            }
            // **不再用 `imagery_done` 跳过。**
            //
            // 这个集合是「这块已拼好，别再排」的优化，但它会与
            // 「后来才缺张」冲突：某轮恰好拼齐 → 钉死 → 之后可见集
            // 变化或影像被淘汰，缺张也永远补不上，画面留纯黑块。
            // 实测：`done_visible == visible`（全部标完成）而
            // `missing` 持续增长，`started=0`。
            //
            // 去重本来就由 `mark_requested_xyz`（请求中）和
            // `imagery_mosaic_cache`（已有）两件事保证，够用。
            let Ok(list) = earth_engine::online_tiles::imagery_requests(*t, IMAGERY_MAX_ZOOM)
            else {
                continue;
            };
            for it in list {
                if out.len() >= max {
                    break;
                }
                // **按 Mercator 坐标去重**，不是按 Geographic。
                //
                // 一个 Geographic 瓦片需要多张 Mercator 瓦片拼成 mosaic，
                // 按 Geographic 去重会让内层循环只放出第一张——画面表现
                // 是「每块瓦片只有一张网络瓦片的内容，其余被拉伸」，
                // 也就是一块块亮度不同的矩形。
                // **已在 mosaic 缓存里的瓦片不再请求。**
                //
                // # 这是「同一批瓦片被反复下载、帧率掉到 13 fps」的根因
                //
                // `mark_requested_xyz` 只记「请求中」，不记「已下载」。
                // 一张瓦片投递成功后会清标记，于是下一轮 `pending_imagery`
                // 又把它排出来 → 重复下载 → 重复投递 → 又清标记 →
                // 永远循环。
                //
                // 实测证据：`cached` 与 `requested` 里出现**完全相同的
                // key**（`7/104/48`、`7/104/49`、`7/104/50`、`7/104/51`），
                // `inFlight` 轨迹显示同一批 key 反复 `+` / `-`。
                //
                // 去重必须同时看两件事：**在飞**（requested_xyz）和
                // **已有**（imagery_mosaic_cache）。
                if app.imagery_mosaic_cache.contains((it.zoom, it.x, it.y)) {
                    continue;
                }
                if !src.mark_requested_xyz(it.zoom, it.x, it.y) {
                    continue;
                }
                // 把 Geographic 坐标一起带回去：投递时要知道写给哪张。
                out.push(format!(
                    "{}/{}/{}/{}/{}/{}",
                    it.zoom, it.x, it.y, t.level, t.x, t.y
                ));
            }
        }
        // **空列表要返回 `[]`，不能是 `[""]`。**
        //
        // `format!("[\"{}\"]", "")` 会生成 `[""]`，页面 `JSON.parse`
        // 拿到一个空字符串项，`split('/').map(Number)` 全变 `NaN`，
        // 于是发出一个 URL 含 `NaN` 的请求 —— 下载必然失败，且这条
        // 假请求会占掉一个 `in_flight` 名额。
        if out.is_empty() {
            "[]".to_owned()
        } else {
            format!("[\"{}\"]", out.join("\",\""))
        }
    })
}

/// 重试那些「上次拼图缺张」的瓦片。
///
/// 在 `pump_imagery` 每帧调用一次。缺的张可能已经从别处命中缓存，
/// 此时 `pending_imagery` 不会再给任何 URL，`deliver_imagery_xyz`
/// 也就不会被调用——必须由这里主动重拼，否则黑块永久保留。
///
/// 返回本次重拼成功（且已完整）的张数。
#[wasm_bindgen]
pub fn retry_incomplete_imagery() -> usize {
    // **候选集合要包含「有缓存但从未投递」的瓦片，不只是 `incomplete_geo`。**
    //
    // # 这是「左侧一条竖直模糊带」的根因
    //
    // `deliver_imagery_xyz` 只在**某张瓦片自己的某张贴图下载完成**时才
    // 尝试拼装它。但一张 Mercator 瓦片常被**多个** Geographic 瓦片共用：
    // 它是在为别的 geo 下载的过程中到达的。于是那些「自己的贴图全都
    // 已经因为别的原因下载好了」的 geo，**never 被拼装过**。
    //
    // 实测（300 km，pitch 60°）：`7/209/89..93` 这 5 张一直显示程序化
    // 底图，而它们需要的 `8/209/94..101` **8 张全在缓存里**，
    // `pending_imagery` 因为「已缓存」不请求，`incomplete_geo` 也是空的
    // ——两条路径都不触发拼装，死锁。画面上就是最左一列**竖条模糊带**。
    //
    // 候选 = `incomplete_geo` ∪ 「可见但从未投递」的瓦片。
    // **从「待补队列」里取，不再每帧遍历可见集重算 plan。**
    //
    // 每帧对每个可见瓦片调 `imagery_requests`（要算 rect + 十几张瓦片的
    // 范围）本身就很贵：52 张 × 每帧一次，实测单独这一项就把帧率
    // 从 56 压到 14。队列只在「投递完成」和「可见集变化」时更新。
    let mut pending: Vec<(u32, u32, u32)> = EARTH.with(|cell| {
        let guard = cell.borrow();
        let Some(a) = guard.as_ref() else {
            return Vec::new();
        };
        let mut v: Vec<(u32, u32, u32)> = a.incomplete_geo.iter().copied().collect();
        v.sort_unstable();
        // **深层次级优先**：它们占了画面大部分像素，缺一块最显眼。
        v.sort_by(|a, b| b.0.cmp(&a.0));
        v
    });
    // 每帧补 1 张：单张重投影（拼 mosaic + 逐像素双线性采样，约 10~40 万
    // 像素）本身就是毫秒级开销，批量做会明显掉帧。
    //
    // 实测：12 张/帧 → 5 fps；4 张/帧 → 14 fps；1 张/帧 → 40+ fps。
    // 这条路径只是兜底，正常路径靠 `deliver_imagery_xyz` 的邻居重拼。
    pending.truncate(1);
    let mut done = 0usize;
    for (level, gx, gy) in pending {
        // 用缓存里已有的任意一张的 zoom 反推不了，直接遍历该 geo 的 plan：
        // 只要全部命中就重拼。这里借道 `deliver_imagery_xyz` 的拼装逻辑
        // 不方便（它需要一个刚下载的 bytes），所以单独走一遍。
        if repaint_from_cache(level, gx, gy) {
            done += 1;
        }
    }
    done
}

/// 只用 `imagery_mosaic_cache` 里已有的瓦片重拼一张 Geographic 瓦片并投递。
///
/// 与 `deliver_imagery_xyz` 的区别：这里**没有新下载的图**，纯粹是
/// 「之前缺的现在已经齐了，重拼一版」。缺张时直接返回 `false`，
/// 不像 `deliver_imagery_xyz` 那样先投个带黑的版本。
fn repaint_from_cache(level: u32, gx: u32, gy: u32) -> bool {
    use earth_engine::{Mosaic, MosaicTile, reproject_to_geographic};
    use earth_streaming::{TileId, TilingScheme};

    let Ok(geo) = TileId::new(TilingScheme::Geographic, level, gx, gy) else {
        return false;
    };
    EARTH.with(|cell| {
        let mut guard = cell.borrow_mut();
        let Some(app) = guard.as_mut() else {
            return false;
        };
        let Ok(rect) = earth_engine::geographic_rect(geo) else {
            return false;
        };
        let Ok(extent) = earth_engine::extent_from_rect(rect) else {
            return false;
        };
        let Ok(plan) = earth_engine::online_tiles::imagery_requests(geo, IMAGERY_MAX_ZOOM) else {
            return false;
        };
        let mut tiles = Vec::with_capacity(plan.len());
        for it in &plan {
            match app.imagery_mosaic_cache.get((it.zoom, it.x, it.y)) {
                Some(img) => tiles.push(MosaicTile {
                    x: it.x,
                    y_xyz: it.y,
                    image: img.clone(),
                }),
                // 还缺：保持「不完整」状态，下一帧再试。
                None => return false,
            }
        }
        if tiles.is_empty() {
            return false;
        }
        let zoom_of_plan = u32::from(plan[0].zoom);
        let Ok(range) = earth_streaming::imagery::mercator_tile_range(extent, zoom_of_plan) else {
            return false;
        };
        let tile_size = tiles[0].image.width();
        let out_side = tile_size.saturating_mul(range.columns().max(range.rows()).max(1));
        let Ok(mosaic) = Mosaic::new(range, &tiles, tile_size) else {
            return false;
        };
        let Ok(out) = reproject_to_geographic(&mosaic, extent, out_side, [8, 10, 16, 255]) else {
            return false;
        };
        let Some(src) = &app.online else {
            return false;
        };
        src.deliver(geo, out);
        app.incomplete_geo.remove(&(level, gx, gy));
        true
    })
}

/// 影像服务支持的最大层级。
const IMAGERY_MAX_ZOOM: u8 = 18;

/// 投递一张已下载的 **Mercator** 瓦片（`zoom/x/y`），目标是 Geographic `(level, gx, gy)`。
///
/// # 为什么要分开两个坐标
///
/// 一个 Geographic 瓦片需要多张 Mercator 瓦片拼成 mosaic 再重投影。
/// 早先 Web 端只传 Geographic 三件套、收到任意一张就直接
/// `deliver(geo, image)`，于是**后到的覆盖先到的**——每个 Geographic
/// 瓦片只拿到一张 Mercator 的内容，其余区域被拉伸，画面上是一块块
/// 亮度不同的矩形（北京视角 13 块瓦片全部如此，肉眼很明显）。
///
/// 现在把网络坐标也传进来：按 `(zoom,x,y)` 存进 `imagery_mosaic_cache`，
/// 集齐该 Geographic 瓦片需要的全部瓦片后才拼 mosaic 重投影并投递。
/// 任何一张缺失就保持「未就绪」，让引擎继续用低清占位——
/// 与原生 `DiskTileSource` 的行为一致（它也是缺一张就返回 `None`）。
///
/// 返回 `true` 表示这次投递让某个 Geographic 瓦片就绪。
#[wasm_bindgen]
pub fn deliver_imagery_xyz(
    zoom: u32,
    x: u32,
    y: u32,
    level: u32,
    gx: u32,
    gy: u32,
    bytes: &[u8],
) -> bool {
    use earth_engine::{Mosaic, MosaicTile, reproject_to_geographic};
    use earth_formats::jpeg::decode_image;
    use earth_streaming::{TileId, TilingScheme};

    let Ok(geo) = TileId::new(TilingScheme::Geographic, level, gx, gy) else {
        return false;
    };
    let Ok(zoom_u8) = u8::try_from(zoom) else {
        return false;
    };
    let image = match decode_image(bytes) {
        Ok(img) => img,
        Err(e) => {
            log::warn!("影像瓦片 {zoom}/{x}/{y} 解码失败：{e}");
            // 清除「请求中」标记，否则这张永远不再重试（画面留一个洞）。
            EARTH.with(|cell| {
                if let Some(app) = cell.borrow().as_ref()
                    && let Some(src) = &app.online
                {
                    src.clear_requested_xyz(zoom_u8, x, y);
                }
            });
            return false;
        }
    };

    EARTH.with(|cell| {
        let mut guard = cell.borrow_mut();
        let Some(app) = guard.as_mut() else {
            return false;
        };
        if app.online.is_none() {
            return false;
        }
        app.imagery_mosaic_cache.insert((zoom_u8, x, y), image);
        // **投递成功立刻清「请求中」标记。**
        //
        // # 不清会造成永久死锁
        //
        // 早先只在「整块 Geographic 瓦片拼齐」时才清。于是：某张 Mercator
        // 投递了、但同一块的其它张还没到 → 它的标记留着 →
        // `pending_imagery` 里 `mark_requested_xyz` 返回 false → 这张
        // **永远不再被请求**；而那些真正缺的张，则因为本轮 `max`
        // 额度被前面的条目占满（`inFlight` 计数正常，但 `out` 里塞的
        // 全是已被挡掉的），表现为 `started=0`。
        //
        // 实测症状：`delivered=271`、`failed=0`、`started=0`，而
        // `missing=813`——拼图时大量 region 缺块，被填成纯黑，
        // 画面上就是用户说的「左右两边是黑的」。
        if let Some(src) = &app.online {
            src.clear_requested_xyz(zoom_u8, x, y);
        }

        // **通知所有「plan 里含这张贴图」的其它可见瓦片：它们可能刚好齐了。**
        //
        // # 这是「左侧一列竖条模糊带」的正解
        //
        // 一张 Mercator 贴图常被多个 Geographic 瓦片共用，而它只为其中
        // 一个下载。其余几个如果「自己需要的贴图全都由别人的请求带回来了」，
        // 就永远不会触发拼装——`pending_imagery` 认为「已缓存」不请求，
        // `incomplete_geo` 也是空的（它们从没拼过）。
        //
        // 实测：`7/209/89..93` 需要的 `8/209/94..101` 全在缓存，但这 5 张
        // 一直显示程序化底图，画面上就是最左一列竖条糊带。
        //
        // 修法：每次投递后，扫一遍当前可见瓦片，把 plan 含这张贴图、
        // 且尚未投递的那些标记为「待重拼」。
        // 只标记 **plan 里确实含这张贴图** 的瓦片——精确匹配，不是全量。
        //
        // 全量塞进 `incomplete_geo` 会让每帧都有几十张待补，而每帧只能
        // 补 2 张（单张重投影很贵），帧率掉到 25 fps 还补不完。
        let mut neighbors: Vec<(u32, u32, u32)> = Vec::new();
        for t in app.engine.visible_tiles() {
            if app.engine.has_delivery(t.level, t.x, t.y) {
                continue;
            }
            let Ok(list) = earth_engine::online_tiles::imagery_requests(*t, IMAGERY_MAX_ZOOM)
            else {
                continue;
            };
            if list
                .iter()
                .any(|i| i.zoom == zoom_u8 && i.x == x && i.y == y)
            {
                neighbors.push((t.level, t.x, t.y));
            }
        }
        for (l, nx, ny) in neighbors {
            app.incomplete_geo.insert((l, nx, ny));
        }

        // 该 Geographic 瓦片还缺哪些 Mercator 瓦片？
        let Ok(rect) = earth_engine::geographic_rect(geo) else {
            return false;
        };
        let Ok(extent) = earth_engine::extent_from_rect(rect) else {
            return false;
        };
        let Ok(plan) = earth_engine::online_tiles::imagery_requests(geo, IMAGERY_MAX_ZOOM) else {
            return false;
        };
        let mut tiles = Vec::with_capacity(plan.len());
        let mut missing = 0usize;
        for it in &plan {
            let key = (it.zoom, it.x, it.y);
            match app.imagery_mosaic_cache.get(key) {
                Some(img) => tiles.push(MosaicTile {
                    x: it.x,
                    // `ImageryTile.y` 已是网络协议坐标（北→南），
                    // 与 `MosaicTile.y_xyz` 的语义一致。
                    y_xyz: it.y,
                    image: img.clone(),
                }),
                // **缺一张不再放弃整块**（Cesium 式的渐进显示）。
                //
                // # 早先是「全有或全无」
                //
                // 只要 plan 里有一张没到，就 `return false`——引擎继续用
                // 程序化低清底图。后果是画面上出现大片**分辨率断层**：
                // 一块高清、紧挨着一块是模糊的米黄色离线底图，边界笔直，
                // 用户描述为「有方块」「左右两边是黑的」。
                //
                // 实测：48 个可见瓦片只交付了 54 张影像，说明大量瓦片
                // 因为「差一张」而整块退回占位。
                //
                // # Cesium 的做法
                //
                // `GlobeSurfaceTile` 缺数据时先 `upsample` 父瓦片顶着，
                // 而不是留空。这里用「有几张拼几张」达到同样效果：
                // `Mosaic::new` 对缺失 region 填不透明黑，影响范围只有
                // 那一小块，而不是整张瓦片退回低清。
                None => missing += 1,
            }
        }
        if tiles.is_empty() {
            // 一张都没有才放弃（全黑没有意义）。
            return false;
        }
        // **缺张时不投递**，保持上一版（低清占位或更完整的一版）。
        //
        // # 为什么不是「先投一版带黑的」
        //
        // 早先缺张也投，理由是「先给点内容，别让用户干等」。但
        // `Mosaic::new` 给缺失 region 填的是**纯黑**，投出去就是画面上一块
        // 黑方块——比低清糟得多。逐级缩放实测：**每一级都恒定有 1 张
        // 不完整瓦片**，也就是每一级都有一块黑。
        //
        // 而「不投递」的代价只是这块暂时停留在低清占位（程序化底图），
        // 补齐后 `retry_incomplete_imagery` 会重拼重投。视觉上从
        // 「一块黑」变成「一块略糊」，明显更好。
        if missing > 0 {
            app.incomplete_geo.insert((level, gx, gy));
            if let Ok(mut last) = LAST_MISSING.lock() {
                let mut absent: Vec<String> = Vec::new();
                for it in &plan {
                    if !app.imagery_mosaic_cache.contains((it.zoom, it.x, it.y)) {
                        absent.push(format!("{}/{}/{}", it.zoom, it.x, it.y));
                    }
                }
                *last = format!(
                    "geo=L{level}({gx},{gy}) plan={} absent=[{}]",
                    plan.len(),
                    absent.join(",")
                );
            }
            return false;
        }
        app.incomplete_geo.remove(&(level, gx, gy));
        //
        let Some(zoom_of_plan) = plan.first().map(|it| u32::from(it.zoom)) else {
            bump_fail(0);
            return false;
        };
        let Ok(range) = earth_streaming::imagery::mercator_tile_range(extent, zoom_of_plan) else {
            bump_fail(1);
            return false;
        };
        let Some(tile_size) = tiles.first().map(|t| t.image.width()) else {
            bump_fail(2);
            return false;
        };
        let Ok(mosaic) = Mosaic::new(range, &tiles, tile_size) else {
            bump_fail(3);
            return false;
        };
        // **输出尺寸要与覆盖范围匹配，不能用源瓦片尺寸。**
        //
        // 一张 Geographic 瓦片通常由 2×N 张 Mercator 拼成。早先直接把
        // `tile_size`（源瓦片边长，典型 256）当输出边长，于是整块被
        // 压回 256²，**分辨率白白丢掉一半以上**——画面上就是「一块清晰、
        // 紧挨着一块糊」，边界笔直。
        //
        // 输出边长取 `tile_size × 覆盖到的最大列数/行数`，与 mosaic
        // 的实际尺寸一致。
        // **必须取列数与行数的较大者。**
        //
        // `reproject_to_geographic` 输出的是**正方形** `out_size × out_size`。
        // 早先只乘了 `columns`，而 mosaic 往往是「1 列 × 2 行」——
        // 于是输出宽度够、高度只有一半，重投影时下半部分落在 mosaic
        // 之外，`Mosaic::sample` 就返回黑色。
        //
        // 实测症状：放大到省市级时**画面左侧一大块纯黑**（用户描述的
        // 「左右两边是黑的」），且 `mosaic_fail_stats` 全为 0——因为
        // 拼装和重投影都没报错，黑是采样越界造成的。
        let out_side = tile_size.saturating_mul(range.columns().max(range.rows()).max(1));
        let Ok(out) = reproject_to_geographic(&mosaic, extent, out_side, [8, 10, 16, 255]) else {
            bump_fail(4);
            return false;
        };
        let Some(src) = &app.online else {
            return false;
        };
        src.deliver(geo, out);
        // **清掉这张 Geographic 瓦片用到的所有 Mercator 请求标记**。
        //
        // 不能只清最后到达的那张：其余几张早已回来、标记也还在，
        // 它们会永远算「在飞」。去重表积满后 `pending_imagery` 就再也
        // 发不出新请求——表现为「画面逐渐加载到一半就停住」。
        for it in &plan {
            src.clear_requested_xyz(it.zoom, it.x, it.y);
        }
        let _ = (zoom_u8, x, y);
        // 拼装完成后**不清除** `imagery_mosaic_cache` 里的内容——它们
        // 是后续重拼的原料（可见集变化后同一块可能要重拼，缺张时也要）。
        //
        // 这里曾有一段「只有 `missing == 0` 才钉 `imagery_done`」的逻辑，
        // 连同 `pending_imagery` 里的跳过判断一起删掉了：那个集合会让
        // 「某轮恰好拼齐」的瓦片被永久钉死，之后缺张也补不上。
        let _ = (missing, level, gx, gy);
        true
    })
}

/// 回报一次影像瓦片下载失败。
///
/// 不回报的话那张瓦片会永远停在「已请求」，既不重试也不再被请求——
/// 画面缺一块，且没有任何错误信息。这是本项目反复踩到的同一类坑，
/// 所以下载失败必须显式回调这里。
#[wasm_bindgen]
pub fn fail_imagery(zoom: u32, x: u32, y: u32, level: u32, gx: u32, gy: u32) {
    use earth_streaming::{TileId, TilingScheme};
    let Ok(geo) = TileId::new(TilingScheme::Geographic, level, gx, gy) else {
        return;
    };
    let Ok(zoom_u8) = u8::try_from(zoom) else {
        return;
    };
    EARTH.with(|cell| {
        let guard = cell.borrow();
        if let Some(app) = guard.as_ref()
            && let Some(src) = &app.online
        {
            // 两个标记都要清：Mercator 那个是「下次还要重试」，
            // Geographic 那个是旧的兼容路径。
            src.clear_requested_xyz(zoom_u8, x, y);
            src.fail(geo);
        }
    });
}

/// 3D Tiles 基准 URL（页面据此把相对 uri 拼成绝对地址）。
#[wasm_bindgen]
pub fn tileset_base_url() -> String {
    EARTH.with(|cell| {
        cell.borrow()
            .as_ref()
            .and_then(|a| a.tileset_base.clone())
            .unwrap_or_default()
    })
}

/// 3D Tiles 统计（JSON）。
#[wasm_bindgen]
pub fn tiles3d_stats() -> String {
    EARTH.with(|cell| {
        let guard = cell.borrow();
        let Some(app) = guard.as_ref() else {
            return "{}".to_owned();
        };
        match &app.tiles3d {
            Some(src) => {
                let s = app.engine.tiles3d_stats();
                format!(
                    "{{\"enabled\":true,\"active\":{},\"loaded\":{},\"models\":{},\"delivered\":{},\"failed\":{},\"visited\":{},\"selected\":{},\"pending\":{},\"triangles\":{},\"parsed\":{}}}",
                    app.engine.tiles3d_active(),
                    app.engine.tiles3d_loaded_count(),
                    app.engine.visible_models().len(),
                    src.delivered_count(),
                    src.failed_count(),
                    s.visited,
                    s.selected,
                    s.pending,
                    s.triangles,
                    s.parsed
                )
            }
            None => "{\"enabled\":false}".to_owned(),
        }
    })
}

/// 地形瓦片 URL 模板（页面据此拼下载地址）。未启用地形时返回空串。
///
/// 名字带 `_url` 后缀是刻意的：`start_full` 有个同名参数 `dem_template`，
/// 两者在同一个 crate 内共存时，闭包里的裸标识符会解析到参数而不是函数，
/// 排查时极易误判（实际踩过一次：`dem_template()` 恒返回空串，
/// 页面因此一张地形瓦片都不请求）。
#[wasm_bindgen]
pub fn dem_url_template() -> String {
    EARTH.with(|cell| {
        cell.borrow()
            .as_ref()
            .and_then(|a| a.dem_template.clone())
            .unwrap_or_default()
    })
}

/// 地形统计（JSON）。
#[wasm_bindgen]
pub fn dem_stats() -> String {
    EARTH.with(|cell| {
        let guard = cell.borrow();
        let Some(app) = guard.as_ref() else {
            return "{}".to_owned();
        };
        match &app.terrain {
            Some(p) => format!(
                "{{\"enabled\":true,\"loaded\":{},\"cached\":{},\"failed\":{},\"in_flight\":{},\"range\":{}}}",
                app.dem_loaded,
                p.cached_count(),
                app.dem_stream.stats().failed,
                app.dem_stream.stats().in_flight,
                // 高程范围决定地形有没有真的生效：全是 0 说明一张都没解出来。
                // `terrain_range` 只对「整幅高程图」有意义；逐瓦片 provider
                // 下它恒为 None，真实高程要看 provider 缓存。早先这里只报
                // `terrain_range`，于是「地形明明生效了」诊断显示 null——
                // 一个会让人白查半天的假阴性。
                match app.engine.terrain_range() {
                    Some((lo, hi)) => format!("[{lo:.1},{hi:.1}]"),
                    None => match app.terrain.as_ref().and_then(|p| p.cached_range()) {
                        Some((lo, hi)) => format!("[{lo:.1},{hi:.1}]"),
                        None => "null".to_owned(),
                    },
                }
            ),
            None => "{\"enabled\":false}".to_owned(),
        }
    })
}

/// 取下一批应当下载的在线瓦片（`"z/x/y"` 形式的 JSON 数组）。
///
/// # 为什么由 JS 来问「该下载什么」
///
/// 可见瓦片集由引擎的 LOD 遍历决定（`Engine::visible_tiles`），这个判断
/// 只能在 Rust 侧做。但下载必须异步——所以每帧由页面调这里拿清单，
/// 自己去 `fetch`，完成后调 [`deliver_tile`] 投递。
///
/// # 去重在 Rust 侧
///
/// 引擎每帧都会给出同一批可见瓦片。如果不去重，并发数会瞬间爆到几十上百，
/// 浏览器会把它们排队并拖慢到无法交互。`mark_requested` 保证同一瓦片
/// 同时只有一个请求在飞。
#[wasm_bindgen]
pub fn pending_tiles(max: usize) -> String {
    EARTH.with(|cell| {
        let mut guard = cell.borrow_mut();
        let Some(app) = guard.as_mut() else {
            return "[]".to_owned();
        };
        let Some(src) = &app.online else {
            return "[]".to_owned();
        };

        // 模板里同时支持 `{z}/{x}/{y}` 与 `{level}/{column}/{row}` 两种写法，
        // 与 Cesium / 标准 XYZ 的命名习惯各自对齐。
        let Some(tpl) = &app.online_template else {
            return "[]".to_owned();
        };
        let _ = tpl;

        let mut out: Vec<String> = Vec::new();
        // `visible_tiles()` 是按 LOD 遍历顺序返回的：通常父瓦片（粗）在前。
        // 先请求粗层级，画面能更快从「占位」变成「有内容」。
        for t in app.engine.visible_tiles().to_vec() {
            if out.len() >= max {
                break;
            }
            if !src.mark_requested(t) {
                continue; // 已在请求中或已交付
            }
            out.push(format!("{}/{}/{}", t.level, t.x, t.y));
            app.online_started += 1;
        }
        // 手工拼 JSON 而不是引入 serde_json：元素全是纯数字与斜杠，
        // 不存在需要转义的字符，加一个依赖不值得。
        // **空列表要返回 `[]`，不能是 `[""]`。**
        //
        // `format!("[\"{}\"]", "")` 会生成 `[""]`，页面 `JSON.parse`
        // 拿到一个空字符串项，`split('/').map(Number)` 全变 `NaN`，
        // 于是发出一个 URL 含 `NaN` 的请求 —— 下载必然失败，且这条
        // 假请求会占掉一个 `in_flight` 名额。
        if out.is_empty() {
            "[]".to_owned()
        } else {
            format!("[\"{}\"]", out.join("\",\""))
        }
    })
}

/// 投递一个下载完成的瓦片（`z/x/y` + PNG/PPM 字节）。
///
/// 返回 `true` 表示成功解码并交给引擎；`false` 表示失败（已记录，
/// 该瓦片下次还能重新请求）。
#[wasm_bindgen]
pub fn deliver_tile(z: u32, x: u32, y: u32, bytes: &[u8]) -> bool {
    use earth_streaming::{TileId, TilingScheme};

    let Ok(tile) = TileId::new(TilingScheme::Geographic, z, x, y) else {
        log::warn!("投递的瓦片坐标非法：{z}/{x}/{y}");
        return false;
    };

    // 按**魔数**判格式，不看扩展名——在线瓦片服务的路径经常名不副实。
    //
    // 三种格式各自出现的原因：
    // - **JPEG**：公开影像服务（高德、Esri World Imagery）的主流格式。
    //   早先这里只认 PNG，于是接真实在线地图时每张瓦片都被判成
    //   「格式无法识别」丢弃，画面永远停在本地底图，而日志里只有
    //   一行 warn——最容易被忽略的那种失败。
    // - **PNG**：部分服务与本地预取数据。
    // - **PPM**：`tools/tile_http_server.py` 生成的测试瓦片
    //   （Rust 侧不想为测试引入 JPEG/PNG 编码器）。
    let decoded = if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        earth_formats::png::decode_png(bytes)
    } else if bytes.starts_with(&[0xFF, 0xD8]) {
        earth_formats::jpeg::decode_jpeg(bytes)
    } else if bytes.starts_with(b"P6") {
        earth_formats::imagery::parse_ppm(bytes)
    } else {
        log::warn!(
            "瓦片 {z}/{x}/{y} 格式无法识别（前 8 字节 {:02x?}）",
            &bytes[..bytes.len().min(8)]
        );
        return false;
    };

    EARTH.with(|cell| {
        let mut guard = cell.borrow_mut();
        let Some(app) = guard.as_mut() else {
            return false;
        };
        let Some(src) = &app.online else {
            return false;
        };
        match decoded {
            Ok(img) => {
                src.deliver(tile, img);
                true
            }
            Err(e) => {
                log::warn!("瓦片 {z}/{x}/{y} 解码失败：{e}");
                src.fail(tile);
                false
            }
        }
    })
}

/// 报告一次下载失败，让该瓦片可以被重试。
#[wasm_bindgen]
pub fn fail_tile(z: u32, x: u32, y: u32) {
    use earth_streaming::{TileId, TilingScheme};
    let Ok(tile) = TileId::new(TilingScheme::Geographic, z, x, y) else {
        return;
    };
    EARTH.with(|cell| {
        let mut guard = cell.borrow_mut();
        if let Some(app) = guard.as_mut()
            && let Some(src) = &app.online
        {
            src.fail(tile);
        }
    });
}

/// 在线瓦片统计（JSON）。
#[wasm_bindgen]
pub fn online_stats() -> String {
    EARTH.with(|cell| {
        let guard = cell.borrow();
        let Some(app) = guard.as_ref() else {
            return "{}".to_owned();
        };
        match &app.online {
            Some(src) => format!(
                "{{\"started\":{},\"delivered\":{},\"failed\":{},\"cached\":{}}}",
                app.online_started,
                src.delivered_count(),
                src.failed_count(),
                src.cached_count()
            ),
            None => "{\"enabled\":false}".to_owned(),
        }
    })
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

/// 开关星空背景。
///
/// 默认关：星空让背景不再是常量，而按像素差异判定的测试假定清屏色干净。
/// 页面在自己想展示时打开即可（`set_starfield(true)`）。
///
/// 返回当前是否启用。
#[wasm_bindgen]
pub fn set_starfield(enabled: bool) -> bool {
    EARTH.with(|cell| {
        let mut guard = cell.borrow_mut();
        let Some(app) = guard.as_mut() else {
            return false;
        };
        app.session.set_starfield_enabled(enabled);
        app.session.starfield_enabled()
    })
}

/// 开关昼夜分界（`unix_seconds = NaN` 表示关闭）。
///
/// # 为什么用 NaN 而不是 Option
///
/// `wasm_bindgen` 支持 `Option<f64>`，但页面上更自然的是传一个数
/// 或 `NaN`。NaN 也顺带覆盖了「时间是空值」这种 JS 侧常见情况。
#[wasm_bindgen]
pub fn set_sun_time(unix_seconds: f64) -> bool {
    EARTH.with(|cell| {
        let mut guard = cell.borrow_mut();
        let Some(app) = guard.as_mut() else {
            return false;
        };
        let t = if unix_seconds.is_finite() {
            Some(unix_seconds)
        } else {
            None
        };
        app.session.set_sun_time(t);
        app.session.sun_time().is_some()
    })
}

/// 诊断：主动制造一个校验错误，验证错误报告通路是否工作。
///
/// 返回的字符串会出现在页面控制台。用于确认「Web 上能不能看见
/// wgpu 校验错误」——这个能力本身在排查渲染问题时是刚需。
#[wasm_bindgen]
pub fn probe_gpu_error() -> String {
    EARTH.with(|cell| {
        let guard = cell.borrow();
        let Some(app) = guard.as_ref() else {
            return "no app".to_owned();
        };
        let dev = app.session.ctx().device();
        let scope = dev.push_error_scope(wgpu::ErrorFilter::Validation);
        // 故意用错误的着色器（引用未声明标识符）
        let _m = dev.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("probe broken"),
            source: wgpu::ShaderSource::Wgsl(
                "@fragment
fn f() -> @location(0) vec4<f32> { return vec4<f32>(nope, 0.0, 0.0, 1.0); }
"
                .into(),
            ),
        });
        wasm_bindgen_futures::spawn_local(async move {
            match scope.pop().await {
                Some(e) => web_sys::console::error_1(&format!("PROBE 捕获到：{e}").into()),
                None => web_sys::console::warn_1(&"PROBE 未捕获（通路不通！）".into()),
            }
        });
        "probe sent".to_owned()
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

/// 设置机位（对比测试与自动化验证用）。
///
/// `pitch_deg` 是**视线与地平面的夹角**：90° = 垂直俯视，0° = 平视。
/// 与 Cesium 的 `setView({ orientation: { pitch } })` 语义相同
/// （Cesium 用的是弧度，且 0 = 俯视、-90° = 平视；这里换成更直观的
/// 屏幕直觉，换算在调用方做）。
///
/// 返回 `false` 表示经纬度非法（超出 ±90 / ±180）。
#[wasm_bindgen]
pub fn set_view(lon: f64, lat: f64, heading_deg: f64, pitch_deg: f64, range: f64) -> bool {
    EARTH.with(|cell| {
        let mut guard = cell.borrow_mut();
        let Some(app) = guard.as_mut() else {
            return false;
        };
        let cam = app.engine.camera_mut();
        if cam.set_center_degrees(lon, lat).is_err() {
            return false;
        }
        cam.heading = heading_deg.to_radians();
        // pitch 是「视线与地平面的夹角」：90° = 垂直俯视。
        cam.pitch = pitch_deg.to_radians();
        // **用 `set_range` 而不是直接赋值**：后者绕过 `clamp()`，
        // 非法距离（负数、NaN、超出上下限）会直达渲染层，而且与
        // 滚轮缩放的行为不一致。详见 `OrbitCamera::set_range`。
        cam.set_range(range);
        true
    })
}

/// 当前可见瓦片清单（诊断用，JSON）。
///
/// 每项是 `[level, x, y]`。用途：排查「影像错位」时确认画面里到底
/// 有哪些层级的瓦片在同时渲染——不同层级混用时，同一屏幕区域会以
/// 不同分辨率采样，视觉上就是一块块亮度不同的矩形。
#[wasm_bindgen]
pub fn visible_tiles_json() -> String {
    EARTH.with(|cell| {
        let guard = cell.borrow();
        let Some(app) = guard.as_ref() else {
            return "[]".to_owned();
        };
        let tiles: Vec<String> = app
            .engine
            .visible_tiles()
            .iter()
            .map(|t| format!("[{},{},{}]", t.level, t.x, t.y))
            .collect();
        format!("[{}]", tiles.join(","))
    })
}

/// 相机状态（诊断与自动化验证用）。
///
/// 返回 JSON：视线中心经纬度（度）、方位角、俯仰角、相机距离。
/// 交互是否"对"只能靠这几个数字判断——截图看不出地球是平移了还是
/// 只是绕固定点转了，而后者正是早期 Web 端的手感 bug。
#[wasm_bindgen]
pub fn camera_state() -> String {
    EARTH.with(|cell| {
        let guard = cell.borrow();
        let Some(app) = guard.as_ref() else {
            return "{}".to_string();
        };
        let cam = app.engine.camera();
        format!(
            "{{\"lon\":{:.6},\"lat\":{:.6},\"heading\":{:.4},\"pitch\":{:.4},\"range\":{:.1}}}",
            cam.center.longitude_degrees(),
            cam.center.latitude_degrees(),
            cam.heading_degrees(),
            cam.pitch_degrees(),
            cam.range
        )
    })
}

/// 最近一次拼图缺失的详情（诊断用）。
static LAST_MISSING: std::sync::Mutex<String> = std::sync::Mutex::new(String::new());

/// **当前**仍处于「不完整」状态的 Geographic 瓦片数。
///
/// 这是判断「画面上有没有黑块」最可靠的指标：每张不完整的瓦片都会在
/// `Mosaic::new` 里被填上纯黑 region。它比从截图像素猜准得多——
/// 实测「大片均匀色块」的检测会把高清农田、水面误判成占位填充。
#[wasm_bindgen]
pub fn incomplete_imagery_count() -> usize {
    EARTH.with(|cell| {
        cell.borrow()
            .as_ref()
            .map(|a| a.incomplete_geo.len())
            .unwrap_or(0)
    })
}

/// 拼图时缺失的 Mercator 瓦片累计数（`Mosaic::new` 会给它们填纯黑）。
static MISSING_TILES: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// 拼装失败原因计数（诊断用，索引含义见 `mosaic_fail_stats`）。
static MOSAIC_FAILS: [std::sync::atomic::AtomicU32; 5] = [
    std::sync::atomic::AtomicU32::new(0),
    std::sync::atomic::AtomicU32::new(0),
    std::sync::atomic::AtomicU32::new(0),
    std::sync::atomic::AtomicU32::new(0),
    std::sync::atomic::AtomicU32::new(0),
];

fn bump_fail(i: usize) {
    if let Some(c) = MOSAIC_FAILS.get(i) {
        c.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// 把「可见但从未投递」的瓦片排进待补队列。
///
/// 由 `pumpTiles` 每 4 帧调一次（与请求派发同频），而不是在
/// `retry_incomplete_imagery` 里每帧做——后者会导致每帧对 52 张瓦片
/// 各算一次 `imagery_requests`，实测把帧率从 56 压到 14。
///
/// 返回新增的数量（诊断用）。
#[wasm_bindgen]
pub fn enqueue_missing_imagery() -> usize {
    EARTH.with(|cell| {
        let mut guard = cell.borrow_mut();
        let Some(app) = guard.as_mut() else {
            return 0;
        };
        let mut added = 0;
        for t in app.engine.visible_tiles() {
            if app.engine.has_delivery(t.level, t.x, t.y) {
                continue;
            }
            if app.incomplete_geo.insert((t.level, t.x, t.y)) {
                added += 1;
            }
        }
        added
    })
}

/// 诊断：哪些可见瓦片**从未被投递过影像**（显示的是程序化底图）。
#[wasm_bindgen]
pub fn never_delivered_tiles() -> String {
    EARTH.with(|cell| {
        let guard = cell.borrow();
        let Some(app) = guard.as_ref() else {
            return "[]".into();
        };
        let visible = app.engine.visible_tiles();
        let out: Vec<String> = visible
            .iter()
            .filter(|t| {
                // `tile_delivery` 记录了引擎收到过影像的瓦片。
                !app.engine.has_delivery(t.level, t.x, t.y)
            })
            .map(|t| format!("{}/{}/{}", t.level, t.x, t.y))
            .collect();
        format!("[\"{}\"]", out.join("\",\""))
    })
}

/// 诊断：pending 为什么为空 —— 暴露各集合的大小。
#[wasm_bindgen]
pub fn imagery_pending_diag() -> String {
    EARTH.with(|cell| {
        let guard = cell.borrow();
        let Some(app) = guard.as_ref() else {
            return "{}".into();
        };
        let visible = app.engine.visible_tiles();
        let done = app
            .imagery_done
            .iter()
            .filter(|(l, x, y)| {
                visible
                    .iter()
                    .any(|t| t.level == *l && t.x == *x && t.y == *y)
            })
            .count();
        let requested = app
            .online
            .as_ref()
            .map(|s| s.requested_xyz_count())
            .unwrap_or(0);
        let keys = app
            .online
            .as_ref()
            .map(|s| s.requested_xyz_keys())
            .unwrap_or_default();
        let cached_keys: Vec<String> = app
            .imagery_mosaic_cache
            .keys()
            .map(|(z, x, y)| format!("{z}/{x}/{y}"))
            .collect();
        format!(
            "{{\"visible\":{},\"done_all\":{},\"done_visible\":{},\"cached\":{},\"requested\":{},\"keys\":[{}],\"ck\":\"{}\",\"last_missing\":\"{}\"}}",
            visible.len(),
            app.imagery_done.len(),
            done,
            app.imagery_mosaic_cache.len(),
            requested,
            keys.iter()
                .map(|(z, x, y)| format!("\"{z}/{x}/{y}\""))
                .collect::<Vec<_>>()
                .join(","),
            cached_keys.join(" "),
            LAST_MISSING
                .lock()
                .map(|m| m.clone())
                .unwrap_or_default()
        )
    })
}

/// 读取拼装失败计数，供自动化读页面诊断。
#[wasm_bindgen]
pub fn mosaic_fail_stats() -> String {
    let v: Vec<u32> = MOSAIC_FAILS
        .iter()
        .map(|c| c.load(std::sync::atomic::Ordering::Relaxed))
        .collect();
    format!(
        "{{\"no_zoom\":{},\"no_range\":{},\"no_size\":{},\"mosaic\":{},\"reproject\":{},\"missing\":{}}}",
        v[0],
        v[1],
        v[2],
        v[3],
        v[4],
        MISSING_TILES.load(std::sync::atomic::Ordering::Relaxed)
    )
}

/// 当前相机的 **ECEF 位置与朝向**（度/米），用于与 Cesium 做严格同机位对比。
///
/// # 为什么需要它
///
/// `camera_state` 给的是 `(lon, lat, heading, pitch, range)`——那是
/// 轨道相机的参数化表示。要在 Cesium 里复现同一个机位，必须再把这组
/// 参数「翻译」成 Cesium 的 `camera.position` + `orientation`，而两边的
/// pitch 语义（俯角 vs 视线仰角）、heading 正方向、range 定义（到中心
/// 点 vs 到地表）都不完全一致，翻译一定会引入误差。
///
/// 实测踩过：`cesium_ref.html` 里按 `range·cos(pitch)` 反推相机位置，
/// 结果地球只露出画面底部一小块——整个「和 Cesium 对比」的基准其实是
/// 错的。
///
/// 直接导出 ECEF 就没有任何换算：Cesium 侧
/// `camera.setView({destination: eye, orientation: {direction, up}})`
/// 用同一组数就得到完全相同的机位。
#[wasm_bindgen]
pub fn camera_ecef() -> String {
    EARTH.with(|cell| {
        let guard = cell.borrow();
        let Some(app) = guard.as_ref() else {
            return "{}".to_string();
        };
        let ellipsoid = app.engine.config().ellipsoid;
        let cam = app.engine.camera();
        let eye = cam.eye(&ellipsoid);
        // 视线方向 = 目标点 - eye（单位化）。
        let target = ellipsoid.to_cartesian(cam.center);
        let f = target - eye;
        let n = (f.x * f.x + f.y * f.y + f.z * f.z).sqrt().max(1e-9);
        let fwd = [f.x / n, f.y / n, f.z / n];
        format!(
            "{{\"eye\":[{:.2},{:.2},{:.2}],\"forward\":[{:.9},{:.9},{:.9}],\
              \"center\":[{:.2},{:.2},{:.2}]}}",
            eye.x, eye.y, eye.z, fwd[0], fwd[1], fwd[2], target.x, target.y, target.z
        )
    })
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
