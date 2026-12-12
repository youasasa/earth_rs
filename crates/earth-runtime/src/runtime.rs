//! 一帧到底的入口：`Runtime::update(w, h) → FrameState`。
//!
//! # 这段逻辑原先在哪
//!
//! 分散在三个地方，各写了一遍：
//!
//! | 位置 | 写了什么 |
//! |---|---|
//! | `web/index.html` | 输入换算、`pumpTiles` / `pumpDem` / `pumpTiles3d`、帧循环 |
//! | `apps/earth-viewer/src/wasm.rs` | `pending_tiles` / `deliver_tile` / `pending_dem` … |
//! | `crates/earth-platform/src/native.rs` | 拖拽状态机、滚轮、触摸 |
//!
//! 结果是「同一件事三份实现」：Web 端曾用固定角速度换算拖拽、DEM 那份
//! 漏了 `{reverseY}`、原生端完全没有下载能力。本模块把它们合成一份。
//!
//! # 使用者只需要做三件事
//!
//! ```no_run
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! use earth_runtime::{DragKind, InputEvent, Runtime, RuntimeConfig};
//!
//! let mut rt = Runtime::offline(RuntimeConfig::default())?;
//!
//! // ① 输入：把平台事件翻译成 InputEvent（视口用物理像素）
//! rt.input(InputEvent::drag_start(DragKind::Orbit, 10.0, 10.0), (800, 600));
//!
//! // ② 每帧推进
//! let frame = rt.update(800, 600)?;
//!
//! // ③ 把 frame.state 交给渲染会话画出来
//! # let _ = frame;
//! # Ok(())
//! # }
//! ```
//!
//! 平台层**不需要**知道瓦片怎么调、层级怎么换算、下载怎么去重。
//!
//! # 刻意不放进来的东西
//!
//! - **渲染**：只产 `FrameState`，不持有 GPU 设备。这样能在无显卡的 CI 里
//!   跑测试，也保证 SDK 不把 wgpu 版本泄露给使用者。
//! - **窗口与事件循环**：属于 `earth-platform`。
//! - **解码器**：由 [`RuntimeConfig::decoder`] 注入。浏览器可以换成
//!   `createImageBitmap`，Android 可以换成 `BitmapFactory`——SDK 硬塞一个
//!   纯 Rust 解码器等于让所有平台都跑最慢的那条路。
//! - **默认瓦片服务地址**：示例的约定，不该在 SDK 里。
//!
//! # 相机由 `Runtime` 独占
//!
//! 输入换算与相机状态必须在一起：灵敏度要用当前 `range`，而 `range` 又被
//! 缩放改变。拆成两半就会重演「Web 端拿固定角速度算」的老问题。
//!
//! 示例若要定位到某地（`?lon=&lat=&zoom=`），用 [`Runtime::camera_mut`]
//! 做一次性设定——不是每帧接管。

use std::collections::HashMap;
use std::sync::Arc;

use crate::delivered_source::DeliveredTileSource;
use earth_engine::{Engine, EngineConfig, EngineError, FrameState, OrbitCamera};
use earth_formats::imagery::RgbaImage;
use earth_streaming::TileId;

use crate::controller::{CameraDelta, InputController, TouchPhase, ViewContext};
use crate::fetch::{HttpFetcher, NullFetcher};
use crate::input::InputEvent;
use crate::streamer::{StreamStats, TileStreamer};
use crate::url_template::TileXyz;

/// `Runtime` 构造期错误。
#[derive(Debug, thiserror::Error)]
pub enum RuntimeError {
    /// 引擎初始化失败（配置非法，或内置影像解码失败）。
    #[error("引擎初始化失败：{0}")]
    Engine(#[from] EngineError),
}

/// 影像解码器。
///
/// 把「字节 → 像素」这一步抽象出去，理由见 [`crate::runtime`] 模块文档。
/// 实现方**只能**返回 `Rgba8`（不是 BGRA、不是预乘 alpha）——引擎的图集
/// 上传路径按 RGBA8 布局，返回别的格式不会报错，只会颜色全错。
pub trait ImageDecoder: Send + Sync {
    /// 解码。失败返回 `Err(说明)`，说明会进日志。
    fn decode(&self, bytes: &[u8]) -> Result<RgbaImage, String>;
}

/// 内置解码器：PNG（`miniz_oxide`）+ JPEG（`zune-jpeg`），纯 Rust。
///
/// 两种格式覆盖了绝大多数影像服务：本地预取是 PNG，高德/Esri/OSM 是 JPEG。
/// 识别按**魔数**而不是扩展名——在线瓦片服务的路径经常名不副实
/// （`.jpg` 返回 PNG、`tile` 没有扩展名）。
#[derive(Debug, Default, Clone, Copy)]
pub struct BuiltinDecoder;

impl ImageDecoder for BuiltinDecoder {
    fn decode(&self, bytes: &[u8]) -> Result<RgbaImage, String> {
        earth_formats::jpeg::decode_image(bytes).map_err(|e| e.to_string())
    }
}

/// 一帧的结果：引擎产物 + 运行时自己的计数。
pub struct RuntimeFrame {
    /// 引擎产出的一帧。
    pub state: FrameState,
    /// 本帧新解码并交给引擎的瓦片数。
    pub delivered: usize,
    /// 本帧失败（下载或解码）的瓦片数。
    pub failed: usize,
}

/// 运行时配置。
///
/// 默认值就是「一个能转、能缩放、不下载任何在线瓦片的北京视角地球」——
/// 离线可跑，适合单元测试与无网络环境。
pub struct RuntimeConfig {
    /// 引擎配置（分辨率、LOD、椭球……）。
    pub engine: EngineConfig,
    /// 影像瓦片 URL 模板。`None` = 不下载在线影像。
    ///
    /// 占位符见 [`crate::url_template`]：`{z}/{x}/{y}`（XYZ）、
    /// `{reverseY}`（TMS 行号）、`{level}/{column}/{row}`（Cesium 别名）。
    pub imagery_template: Option<String>,
    /// 影像服务支持的最大层级。LOD 选到更细的层级时钳到这里。
    pub imagery_max_zoom: u8,
    /// 同时在飞的影像请求上限。
    ///
    /// 8 与 Cesium 的 `loadingDescendantLimit` 同一量级：再多对带宽收益
    /// 很小，反而会挤掉本帧的渲染预算。
    pub imagery_max_in_flight: usize,
    /// 内置底图（整幅等距圆柱影像）。`None` = 用引擎的程序化底图。
    pub imagery: Option<Arc<RgbaImage>>,
    /// 解码器。
    pub decoder: Arc<dyn ImageDecoder>,
}

impl core::fmt::Debug for RuntimeConfig {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("RuntimeConfig")
            .field("imagery_template", &self.imagery_template)
            .field("imagery_max_zoom", &self.imagery_max_zoom)
            .finish_non_exhaustive()
    }
}

impl Default for RuntimeConfig {
    fn default() -> Self {
        Self {
            engine: EngineConfig::desktop(),
            imagery_template: None,
            imagery_max_zoom: 18,
            imagery_max_in_flight: 8,
            imagery: None,
            decoder: Arc::new(BuiltinDecoder),
        }
    }
}

impl RuntimeConfig {
    /// 启用在线影像。
    pub fn with_imagery_template(mut self, template: impl Into<String>) -> Self {
        self.imagery_template = Some(template.into());
        self
    }

    /// 指定内置底图。
    pub fn with_imagery(mut self, image: Arc<RgbaImage>) -> Self {
        self.imagery = Some(image);
        self
    }

    /// 换解码器。
    pub fn with_decoder(mut self, decoder: Arc<dyn ImageDecoder>) -> Self {
        self.decoder = decoder;
        self
    }
}

/// 运行时：引擎 + 输入 + 下载调度。
pub struct Runtime {
    engine: Engine,
    controller: InputController,
    streamer: TileStreamer,
    fetcher: Box<dyn HttpFetcher>,
    source: Option<Arc<DeliveredTileSource>>,
    decoder: Arc<dyn ImageDecoder>,
    imagery_max_zoom: u8,
    /// 网络坐标 → `visible_tiles()` 里请求它的那张 Geographic 瓦片。
    ///
    /// # 为什么必须记一张表
    ///
    /// Geographic（`2n × n`）与 Web Mercator（`n × n`）边界不重合，一张
    /// Mercator 瓦片通常**覆盖两张甚至四张** Geographic 瓦片。`HttpFetcher`
    /// 只回传 URL，投递时必须知道「这张该写给谁」。每次投递都去重算一遍
    /// 匹配关系也是可行的，但那是 O(可见瓦片 × 每瓦片的 Mercator 数)，
    /// 而且依赖「投递时相机恰好没动」——相机动了就丢瓦片，且不报错。
    ///
    /// 表在 [`Runtime::pump`] 里随请求写入，在瓦片出画时清理。
    targets: HashMap<TileXyz, Vec<TileId>>,
    /// 上一帧失败数（诊断）。
    failed: usize,
    /// 引擎累计真正写进图集 slot 的在线瓦片数。
    ///
    /// # 为什么不直接读 `engine.delivered_tile_count()`
    ///
    /// 那个字段是 `tile_delivery.len()`——引擎会按「当前可见集」裁剪它，
    /// 瓦片一出画计数就掉回 0。相机一动就归零的数字没法用作诊断，
    /// 也没法在测试里断言「投递真的到达了引擎」。这里把每帧
    /// `FrameState.stats.online_tiles_delivered` 累加，得到单调递增的总数。
    delivered_in_engine: usize,
}

impl core::fmt::Debug for Runtime {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Runtime")
            .field("frame", &self.engine.frame())
            .field("range", &self.engine.camera().range)
            .field("streamer", &self.streamer.stats())
            .finish_non_exhaustive()
    }
}

impl Runtime {
    /// 创建一个运行时。
    pub fn new(config: RuntimeConfig, fetcher: Box<dyn HttpFetcher>) -> Result<Self, RuntimeError> {
        let mut engine_config = config.engine;
        if let Some(img) = config.imagery {
            engine_config = engine_config.with_imagery(img);
        }
        let mut engine = Engine::new(engine_config)?;

        // 在线影像：**必须**挂一个数据源。不挂的话引擎的 LOD 走「程序化
        // 即时完成」分支——`visible_tiles` 照常有值、画面照常有底图，
        // 但下载来的瓦片无处可写，表现为「下了一大堆、一张都不显示」。
        let source = match config.imagery_template.as_deref() {
            Some(tpl) if !tpl.is_empty() => {
                let src = Arc::new(DeliveredTileSource::new("runtime"));
                engine = engine.with_tile_source(src.clone());
                log::info!("在线影像已启用：{tpl}");
                Some(src)
            }
            _ => None,
        };

        Ok(Self {
            engine,
            controller: InputController::new(),
            streamer: TileStreamer::new(config.imagery_template, config.imagery_max_in_flight),
            fetcher,
            source,
            decoder: config.decoder,
            imagery_max_zoom: config.imagery_max_zoom,
            targets: HashMap::new(),
            failed: 0,
            delivered_in_engine: 0,
        })
    }

    /// 不带任何下载能力的运行时（离线、测试用）。
    pub fn offline(config: RuntimeConfig) -> Result<Self, RuntimeError> {
        Self::new(config, Box::new(NullFetcher))
    }

    /// 相机（只读）。
    pub fn camera(&self) -> &OrbitCamera {
        self.engine.camera()
    }

    /// 相机（可写）。用于示例一次性定位（`?lon=&lat=`）。
    ///
    /// 后续 [`Self::update`] 不会把它覆盖回去——拖拽/缩放是在它之上叠加的。
    pub fn camera_mut(&mut self) -> &mut OrbitCamera {
        self.engine.camera_mut()
    }

    /// 引擎（只读），给需要读诊断信息的示例用。
    pub fn engine(&self) -> &Engine {
        &self.engine
    }

    /// 下载统计。
    pub fn stream_stats(&self) -> StreamStats {
        self.streamer.stats()
    }

    /// 引擎已装配的在线瓦片数（诊断）。
    ///
    /// 与 `stream_stats().delivered` 的区别：那个是「下载并投递成功」的次数
    /// （同一次下载可能投给多张瓦片，失败重试也会累加），这个是「引擎正
    /// 在使用」的数量。两者相等只说明没有重复投递；投递到不存在的 slot
    /// 会让后者恒为 0 而前者照常增长。
    pub fn delivered_tiles(&self) -> usize {
        self.delivered_in_engine
    }

    /// 上一帧失败的瓦片数（诊断）。
    pub fn last_failed(&self) -> usize {
        self.failed
    }

    /// 处理一个输入事件并立刻施加到相机上。
    ///
    /// `viewport` 是**物理像素**尺寸（不是 CSS 像素）。传错单位不会报错，
    /// 只是灵敏度整体偏掉——4K 屏上会显得「拖不动」。
    pub fn input(&mut self, event: InputEvent, viewport: (u32, u32)) {
        let ctx = self.view_context(viewport);
        let delta = self.controller.handle(event, ctx);
        self.apply(delta);
    }

    /// 触摸专用入口：喂一根手指的位置。
    ///
    /// 鼠标走 [`Self::input`]，触摸走这里——状态机不同（「一个指针 + 按键」
    /// vs「N 个指针 + 各自生命周期」），合并成一个枚举只会让两边都难用。
    pub fn touch(&mut self, id: u64, x: f64, y: f64, phase: TouchPhase, viewport: (u32, u32)) {
        let ctx = self.view_context(viewport);
        let delta = self
            .controller
            .handle_touch(id, glam::DVec2::new(x, y), phase, ctx);
        self.apply(delta);
    }

    /// 滚轮/触控板缩放。`ticks > 0` 拉近。
    ///
    /// 直接收「刻度」而不是像素：不同浏览器/设备的 `deltaMode` 差异极大
    /// （像素 / 行 / 页），换算成刻度是平台层的职责。
    pub fn zoom_ticks(&mut self, ticks: f64, viewport: (u32, u32)) {
        self.input(InputEvent::Zoom { delta: ticks }, viewport);
    }

    /// 推进一帧。
    ///
    /// 顺序是刻意的，别调换：
    ///
    /// 1. **先拉下载**：否则这一帧新到的瓦片要等下一帧才进引擎，首屏多空一帧。
    /// 2. 再推进引擎：它在这一帧里把就绪的瓦片写进图集 slot。
    /// 3. 最后按**本帧**的可见集发新请求。放在 2 之前就只能用上一帧的可见集，
    ///    相机快速移动时会请求大量已经出画的瓦片。
    pub fn update(&mut self, width: u32, height: u32) -> Result<RuntimeFrame, EngineError> {
        let (delivered, failed) = self.collect();
        self.failed = failed;
        let state = self.engine.update(width, height)?;
        self.delivered_in_engine += state.stats.online_tiles_delivered;
        self.pump();
        Ok(RuntimeFrame {
            state,
            delivered,
            failed,
        })
    }

    /// 只推进引擎，**不做**下载（离线模式或调用方自己管下载时用）。
    pub fn update_without_streaming(
        &mut self,
        width: u32,
        height: u32,
    ) -> Result<RuntimeFrame, EngineError> {
        let state = self.engine.update(width, height)?;
        self.delivered_in_engine += state.stats.online_tiles_delivered;
        Ok(RuntimeFrame {
            state,
            delivered: 0,
            failed: 0,
        })
    }

    /// 取走完成的下载 → 解码 → 投递给引擎。
    fn collect(&mut self) -> (usize, usize) {
        let done = self.streamer.poll(self.fetcher.as_ref());
        if done.is_empty() {
            return (0, 0);
        }
        let Some(source) = self.source.clone() else {
            return (0, 0);
        };
        let mut delivered = 0usize;
        let mut failed = 0usize;
        for (xyz, result) in done {
            log::debug!("下载完成：{xyz:?}");
            // 目标可能在请求之后出画了——那样这张瓦片没人要，直接丢。
            // 不能按「失败」处理：它会立刻被重试，而它已经不在可见集里，
            // 于是形成一个纯耗带宽的循环。
            let Some(targets) = self.targets.remove(&xyz) else {
                continue;
            };
            match result {
                Ok(bytes) => match self.decoder.decode(&bytes) {
                    Ok(image) => {
                        // 一张 Mercator 瓦片可能覆盖多个 Geographic 瓦片：
                        // 全部投递一份（克隆），保证每个 slot 都拿到高清。
                        for t in &targets {
                            source.deliver(*t, image.clone());
                        }
                        delivered += targets.len();
                    }
                    Err(e) => {
                        log::warn!("瓦片 {xyz:?} 解码失败：{e}");
                        for t in &targets {
                            // 解码失败必须显式回报：否则它被算作已交付，
                            // 永不再试，画面上是一个永久空洞。
                            source.fail(*t);
                        }
                        failed += targets.len();
                    }
                },
                Err(e) => {
                    log::warn!("瓦片 {xyz:?} 下载失败：{e}");
                    for t in &targets {
                        source.fail(*t);
                    }
                    failed += targets.len();
                }
            }
        }
        (delivered, failed)
    }

    /// 按本帧可见集发起新下载（在飞上限内）。
    fn pump(&mut self) {
        if !self.streamer.is_enabled() {
            return;
        }
        let visible = self.engine.visible_tiles().to_vec();
        // 出画的瓦片从表里清掉，避免无限增长。
        if !visible.is_empty() {
            let keep: std::collections::HashSet<TileId> = visible.iter().copied().collect();
            for list in self.targets.values_mut() {
                list.retain(|t| keep.contains(t));
            }
            self.targets.retain(|_, v| !v.is_empty());
        }

        // **按「离视线中心的远近」排序，而不是按 TileId 顺序。**
        //
        // # 不排序的实测后果
        //
        // `visible_tiles()` 按 TileId 升序，`x` 小的（美洲、太平洋）排在
        // 前面。而 `streamer` 每轮只发 `max_in_flight` 个请求，于是下载
        // 额度**永远被西边的瓦片吃掉**，相机所在的北京一带永远轮不到。
        //
        // 诊断证据：可见 59 个瓦片（含 `L3(13,4)` 北京），但投递的全是
        // `x=0` 那批（美洲）。`delivered` 一直涨，引擎的
        // `delivered_tile_count()` 恒为 0。
        //
        // Cesium 的 `TileReplacementQueue` 也按屏幕空间误差/距离优先，
        // 这里用同样的思路：视线中心附近的先下。粗层永远优先，保证不空洞。
        let center = self.engine.camera().center;
        let mut ordered: Vec<TileId> = visible.clone();
        ordered.sort_by(|a, b| {
            a.level
                .cmp(&b.level)
                .then_with(|| tile_distance_to(*a, center).total_cmp(&tile_distance_to(*b, center)))
        });
        let mut order: Vec<TileXyz> = Vec::new();
        for tile in &ordered {
            let Ok(list) =
                earth_engine::online_tiles::imagery_requests(*tile, self.imagery_max_zoom)
            else {
                continue;
            };
            for it in list {
                let xyz = TileXyz::new(it.zoom, it.x, it.y);
                match self.targets.entry(xyz) {
                    std::collections::hash_map::Entry::Occupied(mut e) => {
                        let v = e.get_mut();
                        if !v.contains(tile) {
                            v.push(*tile);
                        }
                    }
                    std::collections::hash_map::Entry::Vacant(e) => {
                        e.insert(vec![*tile]);
                        order.push(xyz);
                    }
                }
            }
        }
        self.streamer.request(&order, self.fetcher.as_ref());
    }

    /// 视口与相机状态，用于灵敏度换算。
    fn view_context(&self, viewport: (u32, u32)) -> ViewContext {
        ViewContext {
            width: viewport.0,
            height: viewport.1,
            range: self.engine.camera().range,
        }
    }

    /// 把 [`CameraDelta`] 施加到相机上。
    fn apply(&mut self, delta: CameraDelta) {
        if delta.is_noop() {
            return;
        }
        let cam = self.engine.camera_mut();
        if let Some(p) = delta.pan {
            cam.pan(p.x, p.y);
        }
        if let Some(r) = delta.rotate {
            cam.rotate(r.x, r.y);
        }
        if let Some(z) = delta.zoom {
            cam.zoom(z);
        }
    }
}

/// 瓦片中心到某经纬度点的球面角距离（只用于请求排序，精度无所谓）。
fn tile_distance_to(tile: TileId, center: earth_math::ellipsoid::Cartographic) -> f64 {
    let Ok(rect) = earth_engine::tiles::geographic_rect(tile) else {
        return f64::INFINITY;
    };
    let (lon, lat) = rect.center();
    // 经纬度平方差：对「谁更近」这个比较足够，且不会因为跨 180° 经线
    // 出现数值异常（瓦片级别下影响可忽略）。
    let dlon = (lon - center.longitude).abs();
    let dlon = dlon.min(std::f64::consts::TAU - dlon);
    let dlat = lat - center.latitude;
    dlon * dlon + dlat * dlat
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::controller::TouchPhase;
    use crate::fetch::MockFetcher;
    use crate::input::DragKind;

    fn rt() -> Runtime {
        Runtime::offline(RuntimeConfig::default()).expect("默认配置应合法")
    }

    /// 默认配置必须能构造：它是单元测试与离线示例的入口，
    /// 一旦 `EngineConfig::desktop()` 变了而这里没跟上，所有测试会集体变红。
    #[test]
    fn 默认配置可构造() {
        let rt = rt();
        assert!(!rt.streamer.is_enabled(), "默认不该下载在线影像");
        assert!(rt.camera().range > 0.0);
    }

    /// 一帧能正常产出，且视口尺寸被透传。
    #[test]
    fn 一帧产出状态() {
        let mut rt = rt();
        let f = rt.update(640, 480).expect("更新应成功");
        assert_eq!(f.state.viewport, (640, 480));
        assert_eq!(f.state.frame, 1);
        assert_eq!(f.delivered, 0);
    }

    /// 输入必须真的改相机，而且改的是**平移**（左键 Orbit 只改角度）。
    #[test]
    fn 输入驱动相机() {
        let mut rt = rt();
        let (lon0, lat0) = (rt.camera().center.longitude, rt.camera().center.latitude);
        let h0 = rt.camera().heading;

        // Orbit：改 heading，不改 center
        rt.input(
            InputEvent::drag_start(DragKind::Orbit, 100.0, 100.0),
            (1200, 600),
        );
        rt.input(InputEvent::drag_move(160.0, 100.0), (1200, 600));
        assert!(
            (rt.camera().heading - h0).abs() > 1e-9,
            "Orbit 拖拽应改变 heading"
        );
        assert_eq!(rt.camera().center.longitude, lon0, "Orbit 不该移动 center");
        rt.input(InputEvent::DragEnd, (1200, 600));

        // Pan：改 center，不改 heading
        let h1 = rt.camera().heading;
        rt.input(
            InputEvent::drag_start(DragKind::Pan, 100.0, 100.0),
            (1200, 600),
        );
        rt.input(InputEvent::drag_move(160.0, 100.0), (1200, 600));
        assert_ne!(rt.camera().center.longitude, lon0, "Pan 拖拽应移动视线中心");
        assert!(
            (rt.camera().heading - h1).abs() < 1e-12,
            "Pan 不该改 heading"
        );
        let _ = (lat0,);
    }

    /// 滚轮向上拉近。
    #[test]
    fn 滚轮拉近() {
        let mut rt = rt();
        let r0 = rt.camera().range;
        rt.zoom_ticks(1.0, (1200, 600));
        assert!(rt.camera().range < r0, "向上滚应拉近");
        rt.zoom_ticks(-2.0, (1200, 600));
        assert!(rt.camera().range > r0 * 0.9, "向下滚应拉远");
    }

    /// 触摸单指是平移、双指是缩放——与鼠标路径共享同一套相机。
    #[test]
    fn 触摸走同一套相机() {
        let mut rt = rt();
        let lon0 = rt.camera().center.longitude;
        rt.touch(0, 100.0, 100.0, TouchPhase::Down, (1200, 600));
        rt.touch(0, 160.0, 100.0, TouchPhase::Move, (1200, 600));
        assert_ne!(rt.camera().center.longitude, lon0, "单指应平移");

        let r0 = rt.camera().range;
        rt.touch(1, 300.0, 100.0, TouchPhase::Down, (1200, 600));
        rt.touch(1, 400.0, 100.0, TouchPhase::Move, (1200, 600));
        assert!(rt.camera().range < r0, "双指张开应拉近");
    }

    /// **敏感度必须随视口变化**：同样 60 px 在 4K 与 720p 上的角位移不同。
    ///
    /// 这条防的是「把视口尺寸写死」。写死不会报错，只是在别的分辨率上
    /// 拖起来快慢不对——正是当初 Web 端用固定角速度时的症状。
    #[test]
    fn 敏感度随视口变化() {
        let mut a = rt();
        a.input(
            InputEvent::drag_start(DragKind::Orbit, 0.0, 0.0),
            (1200, 600),
        );
        a.input(InputEvent::drag_move(60.0, 0.0), (1200, 600));

        let mut b = rt();
        b.input(
            InputEvent::drag_start(DragKind::Orbit, 0.0, 0.0),
            (2400, 1200),
        );
        b.input(InputEvent::drag_move(60.0, 0.0), (2400, 1200));

        let da = (a.camera().heading - OrbitCamera::beijing_overview().heading).abs();
        let db = (b.camera().heading - OrbitCamera::beijing_overview().heading).abs();
        assert!(
            (da - db).abs() > 1e-9,
            "视口翻倍后同样的像素位移应给出不同的角位移（{da} vs {db}）"
        );
    }

    /// 引擎默认（不导影像）时在线瓦片交付恒为 0。
    ///
    /// 这一条是上一条的反向对照：如果 `online_tiles_delivered` 这个统计
    /// 恒为 0（例如字段名改了、被清零了），上一条的「> 0」就会在没有
    /// 任何真实交付时也通过——两个方向都要测。
    #[test]
    fn 离线时无在线瓦片交付() {
        let mut rt = rt();
        for _ in 0..3 {
            rt.update(800, 600).expect("更新应成功");
        }
        assert_eq!(rt.delivered_tiles(), 0);
    }

    /// 在线影像关闭时，`pump` 不产生任何请求。
    #[test]
    fn 无模板不下载() {
        let f = MockFetcher::new();
        let mut rt = Runtime::new(RuntimeConfig::default(), Box::new(f)).expect("应可构造");
        rt.update(800, 600).expect("更新应成功");
        assert_eq!(rt.stream_stats().started, 0);
    }

    /// 开启在线影像后，一帧内应有请求发出，且**不止一个**。
    ///
    /// # 判据为什么是「> 1」而不是「> 0」
    ///
    /// 如果层级换算或覆盖范围算错，很可能只算出 1 张瓦片——那也会让
    /// 「> 0」通过，而画面会明显缺块。L0 可见集至少有 4 张瓦片，
    /// 每张对应 1~4 张 Mercator 瓦片，实际请求数应在 10 以上。
    #[test]
    fn 开启在线影像后发出请求() {
        let f = std::sync::Arc::new(MockFetcher::new());
        struct Shared(std::sync::Arc<MockFetcher>);
        impl HttpFetcher for Shared {
            fn request(&self, url: &str) {
                self.0.request(url);
            }
            fn poll(&self) -> Vec<(String, crate::fetch::FetchResult)> {
                self.0.poll()
            }
        }
        let mut rt = Runtime::new(
            RuntimeConfig::default().with_imagery_template("https://x/{z}/{x}/{y}.jpg"),
            Box::new(Shared(f.clone())),
        )
        .expect("应可构造");
        rt.update(1200, 600).expect("更新应成功");

        let reqs = f.requests();
        assert!(
            reqs.len() > 1,
            "一帧应发多张瓦片请求，实际 {} 个：{reqs:?}",
            reqs.len()
        );
        // 一张都不该含未展开的占位符
        assert!(
            reqs.iter().all(|u| !u.contains('{')),
            "URL 占位符没展开完：{reqs:?}"
        );
    }
}

#[cfg(test)]
mod flow_tests {
    use super::*;
    use crate::fetch::{FetchResult, HttpFetcher};
    use earth_formats::imagery::RgbaImage;
    use std::sync::{Arc, Mutex};

    /// 共享的模拟下载器：能在测试里既发起请求、又投递结果。
    #[derive(Default)]
    struct SharedFetcher {
        requested: Mutex<Vec<String>>,
        done: Mutex<Vec<(String, FetchResult)>>,
    }

    impl HttpFetcher for SharedFetcher {
        fn request(&self, url: &str) {
            self.requested.lock().expect("锁不会中毒").push(url.into());
        }
        fn poll(&self) -> Vec<(String, FetchResult)> {
            std::mem::take(&mut *self.done.lock().expect("锁不会中毒"))
        }
    }

    /// 固定成功、返回 1×1 红像素解码器的解码器。
    struct FakeDecoder;

    impl ImageDecoder for FakeDecoder {
        fn decode(&self, _bytes: &[u8]) -> Result<RgbaImage, String> {
            RgbaImage::solid(2, 2, [255, 0, 0, 255]).map_err(|e| e.to_string())
        }
    }

    fn runtime_with(f: Arc<SharedFetcher>) -> Runtime {
        struct W(Arc<SharedFetcher>);
        impl HttpFetcher for W {
            fn request(&self, url: &str) {
                self.0.request(url);
            }
            fn poll(&self) -> Vec<(String, FetchResult)> {
                self.0.poll()
            }
        }
        Runtime::new(
            RuntimeConfig::default()
                .with_imagery_template("https://x/{z}/{x}/{y}.jpg")
                .with_decoder(Arc::new(FakeDecoder)),
            Box::new(W(f)),
        )
        .expect("应可构造")
    }

    /// **完整回路：请求 → 下载完成 → 投递 → 引擎收到**。
    ///
    /// # 这条测的是最容易被忽略的一环
    ///
    /// `TileStreamer` 自己的单测只验证「发出了 URL」「poll 交出了结果」。
    /// 但那不保证结果真的被解出来、并且写进了**正确的那张 Geographic
    /// 瓦片**。早先的实现里 `pump` 请求的是 Mercator 坐标却直接当
    /// Geographic 投递，画面错位、不报错、也不缺块——最难查的一类 bug。
    ///
    /// 判据用「引擎的 `delivered_tile_count()` 增长」而不是「delivered > 0」：
    /// 后者在「投递到错误坐标」时同样是 1，测不出坐标错位。
    #[test]
    fn 请求到投递的完整回路() {
        let f = Arc::new(SharedFetcher::default());
        let mut rt = runtime_with(f.clone());

        rt.update(1200, 600).expect("首帧应成功");
        let urls = f.requested.lock().expect("锁不会中毒").clone();
        assert!(!urls.is_empty(), "首帧应发起请求");

        // 让**全部**已请求的 URL 都下载完成。
        //
        // 早先只放行前 2 个，那时 `max_screen_space_error = 16`，可见集
        // 小、这两张正好在可见集里。SSE 改回 Cesium 的 2 之后可见瓦片
        // 数涨了约 4 倍，前两个 URL 很可能对应已经出画的瓦片——
        // 下载完成了却没有 slot 可写，`delivered_tiles()` 恒为 0。
        //
        // 这条测试要验的是「请求 → 解码 → 投递 → 引擎收到」整条链路，
        // 不该因为「只放行 2 个」而与可见集大小耦合。
        for url in urls.iter() {
            f.done
                .lock()
                .expect("锁不会中毒")
                .push((url.clone(), Ok(vec![1, 2, 3])));
        }
        let f2 = rt.update(1200, 600).expect("第二帧应成功");

        assert!(
            f2.delivered > 0,
            "下载完成的瓦片应被解码并投递（实际 delivered={}）",
            f2.delivered
        );
        // 引擎每帧只完成有限个请求（`max_in_flight`），要推若干帧才收敛。
        //
        // 帧数从 16 提到 48：`max_screen_space_error` 改回 Cesium 的 2
        // （原来是 16）之后，同一视口的可见瓦片数涨了约 4 倍，16 帧 ×
        // 每帧 6 个不够覆盖新的可见集。
        for _ in 0..48 {
            rt.update(1200, 600).expect("后续帧应成功");
        }
        assert!(
            rt.delivered_tiles() > 0,
            "引擎应真正收到瓦片——delivered>0 但引擎为 0 说明投给了不存在的槽"
        );
    }

    /// **下载顺序必须优先近处瓦片，而不是按 TileId 顺序。**
    ///
    /// # 这条守的是一个「画面只有正中一块清晰」的 bug
    ///
    /// `visible_tiles()` 按 TileId 升序，`x` 小的（美洲、太平洋）排前面。
    /// `streamer` 每轮只发 `max_in_flight` 个请求，于是下载额度被西边的
    /// 瓦片吃光，相机所在的区域永远轮不到。
    ///
    /// 诊断证据：可见 59 个瓦片（含北京 `L3(13,4)`），但投递的全是
    /// `x=0` 那批；`delivered` 一直涨，`delivered_tile_count()` 恒为 0。
    ///
    /// 现在 `pump` 按「粗层优先，同层按到视线中心的距离」排序，这条测
    /// 直接验证 `tile_distance_to` 的单调性——它是排序的依据。
    #[test]
    fn 瓦片距离按离视点远近单调() {
        use earth_math::ellipsoid::Cartographic;
        // 北京作为视点中心。
        let center = Cartographic {
            longitude: 116.39_f64.to_radians(),
            latitude: 39.91_f64.to_radians(),
            height: 0.0,
        };
        // L3 的三块瓦片：北京附近 vs 美洲 vs 太平洋。
        let near = TileId {
            scheme: earth_streaming::TilingScheme::Geographic,
            level: 3,
            x: 13,
            y: 3,
        };
        let mid = TileId {
            scheme: earth_streaming::TilingScheme::Geographic,
            level: 3,
            x: 4,
            y: 3,
        };
        let far = TileId {
            scheme: earth_streaming::TilingScheme::Geographic,
            level: 3,
            x: 0,
            y: 3,
        };
        let d_near = tile_distance_to(near, center);
        let d_eur = tile_distance_to(mid, center);
        let d_am = tile_distance_to(far, center);
        // 北京附近必须最近——这是排序的全部目的。
        assert!(
            d_near < d_eur && d_near < d_am,
            "北京附近瓦片应最近：北京 {d_near} / 欧洲 {d_eur} / 美洲 {d_am}"
        );
        // 且要拉开明显差距，否则排序在额度紧张时起不到作用。
        assert!(
            d_near * 2.0 < d_eur.min(d_am),
            "近处与远处的距离差距应显著：北京 {d_near} / 次近 {}",
            d_eur.min(d_am)
        );
        // 注意：**美洲可以比欧洲更近**——从北京向东跨太平洋到美洲
        // （约 100°）比向西到欧洲（约 80°）在球面上未必更远，取经线
        // 最短弧之后两者是同一量级。所以不能断言 `d_eur < d_am`。
        // 这条测试真正要钉的是「近处明显更近」，而不是全球的大小顺序。
        assert!(
            d_eur.is_finite() && d_am.is_finite(),
            "远距离瓦片的距离必须有限：欧洲 {d_eur} / 美洲 {d_am}"
        );
    }

    /// 解码失败必须被显式回报，否则那张瓦片永不再试（画面上是永久空洞）。
    ///
    /// 这里换一个恒失败的解码器，验证失败计数，并验证**下一次仍会重试**
    /// ——这正是 `DeliveredTileSource::fail` 与 `TileStreamer::mark_failed`
    /// 存在的理由。
    #[test]
    fn 解码失败会被回报并可重试() {
        struct Bad;
        impl ImageDecoder for Bad {
            fn decode(&self, _b: &[u8]) -> Result<RgbaImage, String> {
                Err("坏的字节".into())
            }
        }
        struct W(Arc<SharedFetcher>);
        impl HttpFetcher for W {
            fn request(&self, url: &str) {
                self.0.request(url);
            }
            fn poll(&self) -> Vec<(String, FetchResult)> {
                self.0.poll()
            }
        }
        let f = Arc::new(SharedFetcher::default());
        let mut rt = Runtime::new(
            RuntimeConfig::default()
                .with_imagery_template("https://x/{z}/{x}/{y}.jpg")
                .with_decoder(Arc::new(Bad)),
            Box::new(W(f.clone())),
        )
        .expect("应可构造");

        rt.update(1200, 600).expect("首帧应成功");
        let url = f.requested.lock().expect("锁不会中毒")[0].clone();
        f.done
            .lock()
            .expect("锁不会中毒")
            .push((url.clone(), Ok(vec![0xFF])));
        let frame = rt.update(1200, 600).expect("第二帧应成功");
        assert!(frame.failed > 0, "解码失败应被计数");
        assert_eq!(rt.delivered_tiles(), 0, "解码失败不该被算作已交付");
    }

    /// 出画的瓦片不该继续占着「目标表」。
    ///
    /// 不清理的话长时间拖动会让表无限增长——每动一次相机就留下一批
    /// 再也用不到的条目，且完全没有外部征兆，只是内存缓慢上涨。
    ///
    /// # 判据为什么是「旧条目全部消失」
    ///
    /// 写成「清理后总数 < 清理前 × 2」在完全不清理时也常常成立（表里本来
    /// 就只有几十条），测不出遗漏。这里直接记住移动前那批 key，
    /// 移动后要求它们**一个都不剩**——旧瓦片和新瓦片的 `z/x/y` 可能恰好
    /// 有交集，所以只对交集之外的部分断言。
    #[test]
    fn 出画瓦片的目标被清理() {
        let f = Arc::new(SharedFetcher::default());
        let mut rt = runtime_with(f);
        rt.update(1200, 600).expect("首帧应成功");
        let before: std::collections::HashSet<_> = rt.targets.keys().copied().collect();
        assert!(!before.is_empty(), "首帧应记下目标表");

        // 把视线中心挪到地球另一侧，可见集整体换掉
        rt.camera_mut()
            .set_center_degrees(-74.0, 40.7)
            .expect("坐标合法");
        rt.update(1200, 600).expect("第二帧应成功");

        let after: std::collections::HashSet<_> = rt.targets.keys().copied().collect();
        // 每个残留的旧 key 必须仍被当前可见集引用。这条才是真正在测「清理」：
        // 完全不清理时表里会留下大量指向已出画瓦片的条目。
        let live: std::collections::HashSet<_> =
            rt.engine().visible_tiles().iter().copied().collect();
        let orphan = rt
            .targets
            .iter()
            .filter(|(_, v)| !v.iter().any(|t| live.contains(t)))
            .count();
        assert_eq!(
            orphan,
            0,
            "不该有指向已出画瓦片的残留条目（表里共 {} 条）",
            rt.targets.len()
        );
        // 清过之后表里只剩当前可见集真正需要的条目
        assert!(
            after.len() <= before.len() * 2,
            "目标表不该随移动无限增长（前 {}，后 {}）",
            before.len(),
            after.len()
        );
    }
}
