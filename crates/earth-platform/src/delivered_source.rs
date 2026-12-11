//! 由**外部投递**字节的瓦片数据源（Web 专用，但实现与平台无关）。
//!
//! # 为什么需要它
//!
//! 引擎的 [`TileDataSource`] 是**同步** trait（`load` 返回 `Option`），
//! 因为原生路径可以用线程池阻塞等待。但在 wasm 里：
//!
//! - 单线程，忙等会让 Promise 永远没机会完成 → **死锁**；
//! - 浏览器只提供异步 `fetch`，没有同步网络原语。
//!
//! 所以浏览器端的正确分工是：**JS 侧负责并发下载，Rust 侧只做同步消费**。
//! JS 每帧把已完成的字节推进 [`DeliveredTileSource::deliver`]，引擎照常
//! `load`——它是同步的，但数据已经在内存里了。
//!
//! 这与 `AsyncTileSource`（原生线程池版）职责相同、机制不同：那个是自己
//! 起线程去下载，这个是被动接收。两者都实现同一个 trait，上层无感知。
//!
//! 模块本身**不依赖 wasm**（只用 std 的 Muex/Atomic），所以原生构建也能
//! 编译、也能跑单测——只在 wasm 下被 `earth-viewer` 实际使用。
//!
//! # 为什么不用 `wasm_bindgen_futures::spawn_local` 在 Rust 侧发起 fetch
//!
//! 也可以，但那会把「并发数控制、重试、优先级」分散到 Rust 与 JS 两处。
//! 现在这套分工里，下载策略完全在 JS（`web/index.html` 里几十行），
//! Rust 只当「收货方」，边界干净、调试直观。

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use earth_engine::online_tiles::TileDataSource;
use earth_formats::imagery::RgbaImage;
use earth_streaming::{GeoExtent, TileId};

/// 一个瓦片槽：就绪数据 + 版本号。
///
/// 版本号用「交付序号」，因为它必须单调递增：引擎靠它判断「这张图是不是
/// 比图集里那份新」。用时间戳会在同一毫秒内交付多个瓦片时撞号。
type Slot = (RgbaImage, u64);

/// 外部投递型瓦片源。
#[derive(Debug)]
pub struct DeliveredTileSource {
    /// 已就绪、等待 `load` 取走的瓦片。
    ready: Mutex<HashMap<TileId, Slot>>,
    name: String,
    delivered: AtomicU64,
    failed: AtomicU64,
    /// 单调递增的交付序号，用作瓦片版本号。
    seq: AtomicU64,
    /// 已请求但还没回来的瓦片（JS 侧回报，用于避免重复请求与统计）。
    requested: Mutex<HashMap<TileId, u8>>,
}

impl DeliveredTileSource {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            ready: Mutex::new(HashMap::new()),
            name: name.into(),
            delivered: AtomicU64::new(0),
            failed: AtomicU64::new(0),
            seq: AtomicU64::new(1),
            requested: Mutex::new(HashMap::new()),
        }
    }

    /// 投递一个已解码的瓦片。
    pub fn deliver(&self, tile: TileId, image: RgbaImage) {
        let version = self.seq.fetch_add(1, Ordering::Relaxed);
        if let Ok(mut m) = self.ready.lock() {
            m.insert(tile, (image, version));
        }
        if let Ok(mut r) = self.requested.lock() {
            r.remove(&tile);
        }
        self.delivered.fetch_add(1, Ordering::Relaxed);
    }

    /// 报告一次失败，并清除「进行中」标记以便下次重试。
    pub fn fail(&self, tile: TileId) {
        if let Ok(mut r) = self.requested.lock() {
            r.remove(&tile);
        }
        self.failed.fetch_add(1, Ordering::Relaxed);
    }

    /// 标记某瓦片已发起请求。返回 `false` 表示已在请求中，JS 应跳过。
    ///
    /// 这个判断必须在这里做（而不是 JS 侧维护一份 Set）：引擎每帧都会
    /// 请求同一批可见瓦片，没有去重的话并发数会瞬间爆到几十上百。
    pub fn mark_requested(&self, tile: TileId) -> bool {
        if let Ok(mut r) = self.requested.lock() {
            if r.contains_key(&tile) {
                return false;
            }
            r.insert(tile, 1);
            return true;
        }
        false
    }

    /// 已成功交付总数。
    pub fn delivered_count(&self) -> u64 {
        self.delivered.load(Ordering::Relaxed)
    }

    /// 失败总数。
    pub fn failed_count(&self) -> u64 {
        self.failed.load(Ordering::Relaxed)
    }

    /// 已缓存瓦片数（含已交付但还没被 `load` 消费的）。
    pub fn cached_count(&self) -> usize {
        self.ready.lock().map(|m| m.len()).unwrap_or(0)
    }
}

impl TileDataSource for DeliveredTileSource {
    fn name(&self) -> &str {
        &self.name
    }

    /// 同步取走已就绪的瓦片。
    ///
    /// 取走而非克隆：图集上传后这份 CPU 数据就没用了，留着只会吃内存。
    /// 引擎若需要重绘同一瓦片，会重新请求——而 JS 侧的去重表已经清空，
    /// 会重新下载。这与 Cesium 的 `ImageryCache` 行为一致。
    fn load(&self, tile: TileId, _extent: GeoExtent) -> Option<Slot> {
        self.ready.lock().ok()?.remove(&tile)
    }

    /// 被动接收型：没有自己的后台线程，不需要泵。
    ///
    /// 返回 0 是对的——数据由 `deliver` 直接写进 `ready`，
    /// 不存在「在别处等搬运」的结果。
    fn poll(&self) -> usize {
        0
    }

    /// 声明为异步源：让上层知道「首帧 `load` 必然为 None，要多推进几帧」。
    fn is_async(&self) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use earth_streaming::TilingScheme;

    fn tile(z: u32, x: u32, y: u32) -> TileId {
        TileId::new(TilingScheme::Geographic, z, x, y).expect("测试坐标应合法")
    }

    fn img() -> RgbaImage {
        RgbaImage::solid(2, 2, [255, 0, 0, 255]).unwrap()
    }

    #[test]
    fn 投递后可被取走且只取一次() {
        let src = DeliveredTileSource::new("test");
        let t = tile(3, 1, 2);
        src.deliver(t, img());
        assert_eq!(src.cached_count(), 1);
        assert!(src.load(t, extent()).is_some());
        // 第二次必须为空：取走语义，避免同一份数据被反复上传。
        assert!(src.load(t, extent()).is_none());
        assert_eq!(src.delivered_count(), 1);
    }

    #[test]
    fn 版本号单调递增() {
        let src = DeliveredTileSource::new("test");
        let a = tile(1, 0, 0);
        let b = tile(1, 1, 0);
        src.deliver(a, img());
        src.deliver(b, img());
        let va = src.load(a, extent()).unwrap().1;
        let vb = src.load(b, extent()).unwrap().1;
        assert!(vb > va, "版本号必须递增：{va} vs {vb}");
    }

    #[test]
    fn 进行中的瓦片不重复请求() {
        let src = DeliveredTileSource::new("test");
        let t = tile(2, 1, 1);
        assert!(src.mark_requested(t), "首次应允许");
        assert!(!src.mark_requested(t), "进行中应拒绝");
        src.deliver(t, img());
        assert!(src.mark_requested(t), "交付后应允许重新请求");
    }

    #[test]
    fn 失败后允许重试() {
        let src = DeliveredTileSource::new("test");
        let t = tile(2, 0, 1);
        assert!(src.mark_requested(t));
        src.fail(t);
        assert_eq!(src.failed_count(), 1);
        assert!(src.mark_requested(t), "失败后应该可以重试");
    }

    #[test]
    fn 声明为异步源() {
        // 这个断言看起来啰嗦，但它防的是一个具体的静默 bug：
        // 若返回 false，上层会以为「第一帧 load 就该有数据」，
        // 于是只推进一帧就放弃——表现是一张瓦片都不出图。
        assert!(DeliveredTileSource::new("test").is_async());
    }

    fn extent() -> GeoExtent {
        GeoExtent::new(
            -std::f64::consts::PI,
            -std::f64::consts::FRAC_PI_2,
            std::f64::consts::PI,
            std::f64::consts::FRAC_PI_2,
        )
        .expect("全球范围应合法")
    }
}
