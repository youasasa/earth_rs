//! 由**外部投递**字节的瓦片数据源。
//!
//! # 为什么需要它
//!
//! 引擎的 [`TileDataSource`] 是**同步** trait（`load` 返回 `Option`），
//! 因为原生路径可以用线程池阻塞等待。但浏览器里：
//!
//! - 单线程，忙等会让 Promise 永远没机会完成 → **死锁**；
//! - 只提供异步 `fetch`，没有同步网络原语。
//!
//! 所以浏览器端的正确分工是：**外部负责并发下载，本类型只做同步接收**。
//! 下载完成后调用 [`DeliveredTileSource::deliver`]，引擎照常 `load`——
//! 它是同步的，但数据已经在内存里了。
//!
//! 这与「自带线程池的下载器」职责相同、机制不同：那个是自己起线程去下载，
//! 这个是被动接收。两者都实现同一个 trait，上层无感知。
//!
//! # 为什么从 `earth-platform` 搬到 `earth-runtime`
//!
//! 它原先住在平台 crate 里，但实现**一行平台代码都没有**（只用 std 的
//! Mutex/Atomic）。留在平台层的后果是：`earth-runtime` 想用它就得反向
//! 依赖平台 crate，而平台 crate 依赖 winit/web-sys/jni——SDK 立刻变成
//! 不可跨平台。搬过来之后，`earth-runtime` 只依赖纯数据与逻辑层。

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
    /// 已请求但还没回来的 **Mercator** 瓦片（`(z, x, y)`）。
    ///
    /// # 为什么不能只用 `requested`（Geographic 粒度）
    ///
    /// 一个 Geographic 瓦片需要**多张** Mercator 瓦片拼成 mosaic。
    /// 早先按 Geographic 去重，于是内层循环只放出第一张，其余全被挡住——
    /// 表现为「每块瓦片只有一张 Mercator 的内容，画面上是一块块
    /// 亮度不同的矩形」。而把去重挪到 Mercator 粒度后，同一张网络瓦片
    /// 也不会被两个相邻 Geographic 瓦片重复下载（它们经常共享）。
    requested_xyz: Mutex<HashMap<(u8, u32, u32), u8>>,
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
            requested_xyz: Mutex::new(HashMap::new()),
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

    /// 按 **Mercator 坐标**标记已发起请求。返回 `false` 表示请求中，应跳过。
    ///
    /// 与 [`Self::mark_requested`] 的区别见 `requested_xyz` 的说明：
    /// 拼 mosaic 时必须用这个粒度，否则每块 Geographic 瓦片只会下载到
    /// 一张网络瓦片。
    pub fn mark_requested_xyz(&self, zoom: u8, x: u32, y: u32) -> bool {
        if let Ok(mut r) = self.requested_xyz.lock() {
            let key = (zoom, x, y);
            if r.contains_key(&key) {
                return false;
            }
            r.insert(key, 1);
            return true;
        }
        false
    }

    /// 清除某张 Mercator 瓦片的「请求中」标记（投递或失败后调用）。
    pub fn clear_requested_xyz(&self, zoom: u8, x: u32, y: u32) {
        if let Ok(mut r) = self.requested_xyz.lock() {
            r.remove(&(zoom, x, y));
        }
    }

    /// 这张 Mercator 瓦片是否已在「请求中」（不发请求、只查询）。
    pub fn is_requested_xyz(&self, zoom: u8, x: u32, y: u32) -> bool {
        self.requested_xyz
            .lock()
            .map(|r| r.contains_key(&(zoom, x, y)))
            .unwrap_or(false)
    }

    /// 当前「请求中」标记的数量（诊断用）。
    ///
    /// 这个数长期不降说明有请求发出去了但既没投递也没失败——标记
    /// 清不掉，`mark_requested_xyz` 会一直返回 `false`，新请求发不出去。
    /// 表现为 `started=0` 且画面缺块，无任何报错。
    pub fn requested_xyz_count(&self) -> usize {
        self.requested_xyz.lock().map(|r| r.len()).unwrap_or(0)
    }

    /// 当前「请求中」的 key 列表（诊断用）。
    pub fn requested_xyz_keys(&self) -> Vec<(u8, u32, u32)> {
        self.requested_xyz
            .lock()
            .map(|r| r.keys().copied().collect())
            .unwrap_or_default()
    }

    /// 清空全部「请求中」标记（诊断/兜底用）。
    pub fn clear_all_requested_xyz(&self) {
        if let Ok(mut r) = self.requested_xyz.lock() {
            r.clear();
        }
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
