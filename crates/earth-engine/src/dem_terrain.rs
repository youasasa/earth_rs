//! 真实 DEM 的地形 provider：把 Terrain-RGB 瓦片接进 `TerrainProvider`。
//!
//! # 核心矛盾：同步接口 vs 异步下载
//!
//! `TerrainProvider::request_tile_geometry` 是**同步**的（引擎在遍历里逐帧
//! 调用），而真实 DEM 要走网络。桥接方式与在线影像一致：
//!
//! ```text
//! request_tile_geometry(id)
//!   ├─ 缓存命中 → 立即返回 TerrainTile（热路径）
//!   └─ 未命中   → 提交下载、返回 None（本帧用椭球面兜底）
//! poll() 每帧一次
//!   └─ 把已完成的下载解码成 HeightmapTerrainData 塞进缓存
//! ```
//!
//! 关键是**未命中时返回 `None` 而不是造一张假数据**：Cesium 的
//! `TerrainProvider` 同样在数据未到时返回 undefined，由 `Globe` 用
//! 低精度祖先顶替。造一张「全零高程」会让地表出现一块平地，
//! 比短暂缺数据难看得多。
//!
//! # 与程序化 provider 的区别
//!
//! | | `ProceduralTerrainProvider` | [`DemTerrainProvider`] |
//! |---|---|---|
//! | 数据来源 | 解析函数就地算 | URL 下载 + Terrain-RGB 解码 |
//! | 首帧是否有数据 | 有 | 无（要等下载） |
//! | `childTileMask` | 按 level 规则生成 | 恒为全开（远端无此信息） |
//! | 用途 | 离线演示、CI | 真实地形 |

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use earth_formats::heightmap_terrain::HeightmapTerrainData;
use earth_formats::imagery::RgbaImage;
use earth_formats::terrain::HeightmapStructure;
use earth_formats::terrain_rgb::{TerrainRgbProvider, to_terrain_data};
use earth_math::ellipsoid::Ellipsoid;
use earth_streaming::{TileId, TilingScheme};

use crate::tiles::geographic_rect;

use crate::terrain::{
    TerrainProvider, TerrainTile, child_tile_bit, estimated_level_zero_geometric_error,
};

/// 一次待解码的 DEM 瓦片。
#[derive(Debug, Clone)]
pub struct DemTile {
    /// 瓦片。
    pub id: TileId,
    /// 已下载的图片（Terrain-RGB 编码）。
    pub image: RgbaImage,
}

/// 真实 DEM 地形 provider。
pub struct DemTerrainProvider {
    raster: TerrainRgbProvider,
    /// 已解码的瓦片。
    ready: Mutex<HashMap<TileId, Arc<HeightmapTerrainData>>>,
    /// 量化结构（与 raster 一致，单独存一份避免锁内访问）。
    structure: HeightmapStructure,
    skirt_height: f64,
    /// 高程夸张系数。
    ///
    /// 用 `AtomicU64`（存 `to_bits`）而不是普通 `f64`：provider 挂在
    /// `Arc<dyn TerrainProvider>` 后面，`Engine` 拿到的只是共享引用，
    /// 无法 `&mut`。而「运行时调夸张」是 Cesium `Globe.terrainExaggeration`
    /// 的标准用法，必须支持。
    ///
    /// 精度说明：`f64::to_bits` / `from_bits` 是**逐位无损**的往返，
    /// 不存在「用整数原子存浮点会丢精度」的问题（那是把浮点当定点存时
    /// 才会发生的事）。
    height_exaggeration: std::sync::atomic::AtomicU64,
    /// 每层是否有独立数据的判定（远端不可知，默认全开）。
    available_levels: u32,
    /// 统计：已解码瓦片数。
    decoded: std::sync::atomic::AtomicU64,
}

impl std::fmt::Debug for DemTerrainProvider {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DemTerrainProvider")
            .field("name", &self.raster.name())
            .field("max_level", &self.raster.max_level())
            .field("tile_size", &self.raster.tile_size())
            .field("cached", &self.cached_count())
            .field("decoded", &self.decoded)
            .finish()
    }
}

impl DemTerrainProvider {
    /// 用 Terrain-RGB 数据源构造。
    ///
    /// `available_levels` 是「远端有独立数据的最深层级」。超过它的层级
    /// 会被判定为需要上采样——Cesium 的 `layer.json` 里有 `available`
    /// 数组表达这件事，这里用单一数字近似。
    pub fn new(
        raster: TerrainRgbProvider,
        available_levels: u32,
        skirt_height: f64,
        height_exaggeration: f64,
    ) -> Self {
        let structure = raster.structure();
        Self {
            raster,
            ready: Mutex::new(HashMap::new()),
            structure,
            skirt_height,
            height_exaggeration: std::sync::atomic::AtomicU64::new(height_exaggeration.to_bits()),
            available_levels,
            decoded: std::sync::atomic::AtomicU64::new(0),
        }
    }

    /// 运行时调整高程夸张系数（对标 Cesium `Globe.terrainExaggeration`）。
    ///
    /// # 调用之后必须重建网格
    ///
    /// 夸张系数只影响**顶点位置**，已生成的网格不会自己变。调用方应当
    /// 在改完之后调 `Engine::invalidate_terrain_meshes()`，否则画面
    /// 一动不动——这个坑的形状与「地形数据到了但几何是旧的」完全一样。
    ///
    /// 非法值（非有限、≤0）被忽略并返回 `false`，而不是写入后再报错：
    /// 夸大系数来自 UI 滑块，抖出一个 NaN 不该让整个地形失效。
    pub fn set_height_exaggeration_value(&self, factor: f64) -> bool {
        if !factor.is_finite() || factor <= 0.0 {
            return false;
        }
        self.height_exaggeration
            .store(factor.to_bits(), std::sync::atomic::Ordering::Relaxed);
        true
    }

    /// 已缓存瓦片数。
    pub fn cached_count(&self) -> usize {
        self.ready.lock().map(|m| m.len()).unwrap_or(0)
    }

    /// 缓存里的高程范围 `(min, max)`，米。空缓存返回 `None`。
    ///
    /// # 为什么必须单独提供
    ///
    /// 诊断面板原先读 `Engine::terrain_range()`，但那个只对「整幅高程图」
    /// （`with_terrain`）有意义，逐瓦片 provider 下**恒为 `None`**。
    /// 于是地形明明生效了，面板却显示 `null`——一个会让人白查半天的
    /// 假阴性。真实高程范围只能从 provider 缓存里算。
    ///
    /// 逐帧调用会遍历全部缓存瓦片，所以这里只适合诊断接口（面板刷新
    /// 频率远低于帧率）。
    pub fn cached_range(&self) -> Option<(f64, f64)> {
        let guard = self.ready.lock().ok()?;
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for data in guard.values() {
            lo = lo.min(data.min_height());
            hi = hi.max(data.max_height());
        }
        (lo.is_finite() && hi.is_finite()).then_some((lo, hi))
    }

    /// 已解码瓦片数（累计）。
    pub fn decoded_count(&self) -> u64 {
        self.decoded.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// 内部数据源（取 URL 模板等）。
    pub fn raster(&self) -> &TerrainRgbProvider {
        &self.raster
    }

    /// 把一张已下载的 Terrain-RGB 图解码并缓存。
    ///
    /// 下载由调用方负责（复用 `earth-platform::tile_fetch`）：provider
    /// 只做「字节 → 高程数据」，不碰网络，这样它能在纯 CPU 测试里跑。
    pub fn ingest(&self, image: &RgbaImage, id: TileId) -> Result<(), earth_formats::FormatError> {
        let data = to_terrain_data(image, self.structure, true)?;
        if let Ok(mut m) = self.ready.lock() {
            m.insert(id, Arc::new(data));
        }
        self.decoded
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok(())
    }

    /// 直接摄入一张已解码的高程图（不经过 Terrain-RGB 公式）。
    ///
    /// 用于 **Terrarium** 编码的瓦片（AWS Terrain Tiles 的默认格式），
    /// 它的公式与 Terrain-RGB 差一个数量级，必须先由调用方
    /// `decode_terrarium` 再按 `structure` 量化。把两条编码分开是刻意的：
    /// 混用会得到「高程全是三千万米」，而且看起来像坐标问题。
    pub fn ingest_heights(
        &self,
        heights: &[f64],
        width: u32,
        height: u32,
        id: TileId,
    ) -> Result<(), earth_formats::FormatError> {
        let expected = (width as usize) * (height as usize);
        if heights.len() != expected {
            return Err(earth_formats::FormatError::Malformed(format!(
                "高程数组长度 {} 与 {width}×{height} 不符",
                heights.len()
            )));
        }
        let s = self.structure;
        let max_q = f64::from(u16::MAX);
        let mut samples = Vec::with_capacity(expected);
        for &h in heights {
            if !h.is_finite() {
                return Err(earth_formats::FormatError::Malformed(
                    "高程含非有限数".into(),
                ));
            }
            samples.push(
                ((h - s.height_offset) / s.height_scale)
                    .round()
                    .clamp(0.0, max_q) as u16,
            );
        }
        let data = HeightmapTerrainData::new(width, height, samples, s)?;
        if let Ok(mut m) = self.ready.lock() {
            m.insert(id, Arc::new(data));
        }
        self.decoded
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok(())
    }

    /// 清空缓存（数据源变更时）。
    pub fn clear(&self) {
        if let Ok(mut m) = self.ready.lock() {
            m.clear();
        }
    }

    /// 从最近的已缓存祖先上采样。
    ///
    /// 与 `ProceduralTerrainProvider` 同口径：把祖先的 `u/v` 按比例
    /// 偏移到后代矩形内重采样。这样「粗层先到、细层后到」时地表
    /// 不会出现空洞，只是暂时模糊。
    fn upsample_from_ancestor(
        &self,
        id: TileId,
        rect: earth_formats::tile_mesh::GeoRect,
    ) -> Option<TerrainTile> {
        let cache = self.ready.lock().ok()?;
        // 从父往上找最近的已缓存祖先。
        let mut level = id.level.checked_sub(1)?;
        let mut x = id.x >> 1;
        let mut y = id.y >> 1;
        loop {
            let ancestor = TileId::new(TilingScheme::Geographic, level, x, y).ok()?;
            if let Some(data) = cache.get(&ancestor) {
                let anchor_rect = geographic_rect(ancestor).ok()?;
                // 输出尺寸与源一致：上采样只改变覆盖范围，不提高分辨率。
                let up = data
                    .upsample(anchor_rect, rect, data.width(), data.height())
                    .ok()?;
                return Some(TerrainTile {
                    id,
                    rect,
                    data: Arc::new(up),
                    upsampled: true,
                });
            }
            if level == 0 {
                return None;
            }
            level -= 1;
            x >>= 1;
            y >>= 1;
        }
    }
}

impl TerrainProvider for DemTerrainProvider {
    fn name(&self) -> &str {
        self.raster.name()
    }

    fn tiling_scheme(&self) -> TilingScheme {
        // Terrain-RGB 是 Web Mercator 剖分，但本项目的地形网格生成按
        // Geographic 矩形走。两者的 level 依赖关系不同，这里显式声明
        // Geographic：**下载时**由调用方把 Geographic 矩形映射到
        // Mercator 瓦片（与在线影像同一条 `tile_fetch_plan`）。
        //
        // 为什么不直接声明 WebMercator：`request_tile_geometry` 的
        // `id` 来自 Globe 的四叉树，那个树是 Geographic 的；声明不一致
        // 会让所有请求在开头的 `id.scheme` 检查处被拒绝，
        // 表现为「地形永远不加载」且没有任何日志。
        TilingScheme::Geographic
    }

    fn has_water_mask(&self) -> bool {
        // Terrain-RGB 不带水印（Terrarium 也不带）。水印要靠单独的
        // 水体数据，本 provider 不提供。
        false
    }

    fn has_vertex_normals(&self) -> bool {
        true
    }

    fn max_level(&self) -> u32 {
        self.raster.max_level()
    }

    fn skirt_height(&self) -> f64 {
        // **裙边随高程夸张同比放大**。
        //
        // 裙边的作用是遮住相邻瓦片之间因高度不一致产生的缝隙。缝隙的
        // 高度差本身就随 `height_exaggeration` 放大——`exaggerate=8` 时
        // 100 m 的真实高差变成 800 m。若裙边仍是 1000 m 不变，缝隙就
        // 遮不住了，表现为画面上一条竖直的黑线（实测 `?exaggerate=8`
        // 时出现）。
        //
        // 乘上夸张系数后，裙边与地形起伏始终成固定比例，两种夸张倍数下
        // 都刚好够用，也不会在 `exaggeration=1` 时多画无用几何。
        self.skirt_height * self.height_exaggeration().max(1.0)
    }

    fn height_exaggeration(&self) -> f64 {
        f64::from_bits(
            self.height_exaggeration
                .load(std::sync::atomic::Ordering::Relaxed),
        )
    }

    fn set_height_exaggeration(&self, factor: f64) -> bool {
        self.set_height_exaggeration_value(factor)
    }

    fn level_maximum_geometric_error(&self, level: u32) -> f64 {
        // 与程序化 provider 同一公式，保证换数据源时 LOD 行为不变。
        let level_zero =
            estimated_level_zero_geometric_error(&Ellipsoid::WGS84, self.raster.tile_size(), 1.0);
        level_zero / 2.0_f64.powi(level.min(60) as i32)
    }

    fn get_tile_data_available(&self, id: TileId) -> bool {
        if id.scheme != TilingScheme::Geographic || id.level > self.max_level() {
            return false;
        }
        // 远端 `available` 信息被近似成「available_levels 以上靠上采样」。
        id.level <= self.available_levels
    }

    fn fingerprint(&self) -> u64 {
        // 指纹只需「换数据源时变化」，不需要密码学强度。
        // 折进：名称、最大层级、瓦片边长、裙边、夸张系数、可用层级。
        let mut h = 0xcbf2_9ce4_8422_2325_u64;
        for b in self.raster.name().as_bytes() {
            h ^= u64::from(*b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        for v in [
            u64::from(self.raster.max_level()),
            u64::from(self.raster.tile_size()),
            u64::from(self.available_levels),
        ] {
            h ^= v;
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        for f in [self.skirt_height, self.height_exaggeration()] {
            h ^= f.to_bits();
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        h
    }

    fn request_tile_geometry(&self, id: TileId) -> Option<TerrainTile> {
        if id.scheme != TilingScheme::Geographic || id.level > self.max_level() {
            return None;
        }
        let rect = geographic_rect(id).ok()?;

        if let Ok(cache) = self.ready.lock()
            && let Some(data) = cache.get(&id)
        {
            return Some(TerrainTile {
                id,
                rect,
                data: Arc::clone(data),
                upsampled: false,
            });
        }
        // 未命中：尝试从已缓存的祖先上采样，避免地表空洞。
        // 完全没有祖先数据时返回 None，由引擎用椭球面兜底。
        self.upsample_from_ancestor(id, rect)
    }
}

/// 一条可下载的 DEM 请求（供 `tile_fetch` 使用）。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DemRequest {
    /// 本项目四叉树的瓦片（Geographic）。
    pub tile: TileId,
    /// 远端 DEM 瓦片坐标（Web Mercator）与 URL。
    pub url: String,
}

/// 把一串 DEM 请求按优先级排序：粗层优先，同层按 x+y 稳定排序。
///
/// 与在线影像的优先级一致：粗层先到能让地表先有整体起伏，
/// 而不是随机一块块鼓起来。
pub fn sort_requests(reqs: &mut [DemRequest]) {
    reqs.sort_by_key(|r| (r.tile.level, r.tile.x + r.tile.y, r.tile.x, r.tile.y));
}

/// 由 Geographic 瓦片与图幅边界算 childTileMask 的位值（诊断用）。
///
/// 远端 DEM 不给这个信息，所以 `DemTerrainProvider` 恒返回全开。
/// 保留这个函数是为了让「如果将来接 Cesium quantized-mesh 的
/// `childTileMask`」时有现成的映射。
pub fn mask_bit_for_child(parent: TileId, child_x: u32, child_y: u32) -> u8 {
    child_tile_bit(parent.x, parent.y, child_x, child_y)
}

#[cfg(test)]
mod exaggeration_tests {
    use super::*;
    use earth_formats::terrain::HeightmapStructure;

    fn provider() -> DemTerrainProvider {
        let s = HeightmapStructure::new(0.1, -1000.0).unwrap();
        let r = TerrainRgbProvider::new("http://h/{z}/{x}/{y}.png", 12, 4, s).unwrap();
        DemTerrainProvider::new(r, 6, 1000.0, 1.0)
    }

    /// 运行时改夸张系数必须真的生效（往返无损）。
    ///
    /// # 这条测的是 `AtomicU64` 存 `f64::to_bits`
    ///
    /// 用整数原子存浮点是常见做法，但把 `f64` 当定点存会丢精度；
    /// `to_bits`/`from_bits` 才是逐位无损的。这条断言用**不可被
    /// 定点表示整除**的值（8.25、0.1）来区分两种实现。
    #[test]
    fn 运行时改夸张系数生效() {
        let p = provider();
        assert_eq!(p.height_exaggeration(), 1.0);
        assert!(p.set_height_exaggeration(8.25));
        assert_eq!(p.height_exaggeration(), 8.25);
        assert!(p.set_height_exaggeration(0.1));
        assert_eq!(p.height_exaggeration(), 0.1);
    }

    /// 非法值被拒绝，且**不改变**当前值。
    ///
    /// 夸大系数来自 UI 滑块，抖出一个 NaN 不该让整个地形失效。
    #[test]
    fn 非法夸张系数被拒绝() {
        let p = provider();
        p.set_height_exaggeration(3.0);
        for bad in [f64::NAN, f64::INFINITY, 0.0, -2.0] {
            assert!(!p.set_height_exaggeration(bad), "{bad} 应被拒绝");
            assert_eq!(p.height_exaggeration(), 3.0, "{bad} 不该改变已有值");
        }
    }

    /// 裙边高度随夸张系数放大（否则夸张后会露出黑色缝隙）。
    ///
    /// 这是一条真实踩过的坑：`exaggerate=8` 时地形起伏放大 8 倍，
    /// 而裙边仍是 1000 m，相邻瓦片之间会出现竖直黑线。
    #[test]
    fn 裙边随夸张放大() {
        let p = provider();
        let base = p.skirt_height();
        assert_eq!(base, 1000.0);
        p.set_height_exaggeration(8.0);
        assert_eq!(p.skirt_height(), 8000.0, "夸张 8 倍时裙边也该是 8 倍");
        // 小于 1 的夸张不缩小裙边（`max(1.0)`）。
        p.set_height_exaggeration(0.5);
        assert_eq!(p.skirt_height(), 1000.0);
    }
}

#[cfg(test)]
mod cached_range_tests {
    use super::*;
    use earth_formats::terrain::HeightmapStructure;

    fn provider() -> DemTerrainProvider {
        let s = HeightmapStructure::new(0.1, 0.0).unwrap();
        let r = TerrainRgbProvider::new("http://h/{z}/{x}/{y}.png", 12, 4, s).unwrap();
        DemTerrainProvider::new(r, 6, 1000.0, 1.0)
    }

    /// 空缓存返回 `None`，不能返回 `(0, 0)`。
    ///
    /// 返回 `(0,0)` 会被面板显示成「高程范围 0~0」，看起来像
    /// 「地形数据全是 0」，而真相是「一张都还没到」——两种问题查法
    /// 完全不同，所以必须能区分。
    #[test]
    fn 空缓存返回none() {
        assert_eq!(provider().cached_range(), None);
    }

    /// 摄入一张真实高程后，范围应反映出数据。
    #[test]
    fn 摄入后给出高程范围() {
        let p = provider();
        // 用 `ingest_heights` 直接给已知高程（绕开 RGB 编码），
        // 4×4 的瓦片里放进 100 m 与 900 m 两个极值。
        let mut heights = vec![500.0_f64; 16];
        heights[3] = 900.0;
        heights[12] = 100.0;
        let id = TileId::new(earth_streaming::TilingScheme::Geographic, 2, 3, 1).unwrap();
        p.ingest_heights(&heights, 4, 4, id).expect("应能摄入");

        let (lo, hi) = p.cached_range().expect("应有范围");
        assert!((lo - 100.0).abs() < 0.2, "最低高程应约 100，实际 {lo}");
        assert!((hi - 900.0).abs() < 0.2, "最高高程应约 900，实际 {hi}");
    }

    /// 多张瓦片合并取全局极值。
    #[test]
    fn 多瓦片合并取极值() {
        let id1 = TileId::new(earth_streaming::TilingScheme::Geographic, 2, 0, 0).unwrap();
        let id2 = TileId::new(earth_streaming::TilingScheme::Geographic, 2, 1, 0).unwrap();
        // 用显式结构参数而不是 `new(0.1, 0.0)`：后者的 offset 为 0，
        // `(h-0)/0.1` 把负高程钳到 0，测不出「负高程」这条路径。
        // `new(0.1, -1000.0)` 才是真正覆盖 [-1000, 5553.5] 的那套映射
        // （也是 `to_terrain_data` 解码 Terrain-RGB 时用的映射）。
        let s = HeightmapStructure::new(0.1, -1000.0).unwrap();
        let r = TerrainRgbProvider::new("http://h/{z}/{x}/{y}.png", 12, 4, s).unwrap();
        let p = DemTerrainProvider::new(r, 6, 1000.0, 1.0);
        p.ingest_heights(&[200.0; 4], 2, 2, id1).unwrap();
        p.ingest_heights(&[-100.0; 4], 2, 2, id2).unwrap();
        let (lo, hi) = p.cached_range().expect("应有范围");
        assert!((lo + 100.0).abs() < 0.3, "应包含负高程，实际 {lo}");
        assert!((hi - 200.0).abs() < 0.3, "应包含正高程，实际 {hi}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use earth_formats::terrain::HeightmapStructure;

    fn provider() -> DemTerrainProvider {
        let s = HeightmapStructure::new(0.1, 0.0).unwrap();
        let r = TerrainRgbProvider::new("http://h/{z}/{x}/{y}.png", 12, 4, s)
            .unwrap()
            .with_name("test-dem");
        DemTerrainProvider::new(r, 6, 1000.0, 1.0)
    }

    /// 造一张 `size×size` 的 Terrain-RGB 图，高程由 `f(x,y)` 给出。
    fn dem_image(size: u32, f: impl Fn(u32, u32) -> f64) -> RgbaImage {
        let mut data = Vec::with_capacity((size * size * 4) as usize);
        for y in 0..size {
            for x in 0..size {
                let h = f(x, y);
                let n = ((h + 10000.0) / 0.1).round().clamp(0.0, 16_777_215.0) as u32;
                data.push((n >> 16) as u8);
                data.push(((n >> 8) & 0xFF) as u8);
                data.push((n & 0xFF) as u8);
                data.push(255);
            }
        }
        RgbaImage::new(size, size, data).unwrap()
    }

    fn tile(level: u32, x: u32, y: u32) -> TileId {
        TileId::new(TilingScheme::Geographic, level, x, y).unwrap()
    }

    #[test]
    fn 未下载时返回none而不是假数据() {
        let p = provider();
        // level 0 也没数据：必须返回 None，让引擎用椭球面兜底。
        assert!(p.request_tile_geometry(tile(0, 0, 0)).is_none());
        assert_eq!(p.cached_count(), 0);
    }

    #[test]
    fn 摄入后能取到且标记为非上采样() {
        let p = provider();
        let id = tile(0, 0, 0);
        p.ingest(&dem_image(4, |_, _| 100.0), id).unwrap();
        let t = p.request_tile_geometry(id).expect("应命中缓存");
        assert!(!t.upsampled);
        assert_eq!(t.id, id);
        // 反量化后约 100 m（0.1 m 精度）
        let s = p.structure;
        let q = t.data.samples()[0];
        assert!((s.height_offset + f64::from(q) * s.height_scale - 100.0).abs() <= 0.1);
    }

    #[test]
    fn 细层未到时从祖先上采样而不是留空() {
        let p = provider();
        p.ingest(&dem_image(4, |_, _| 500.0), tile(0, 0, 0))
            .unwrap();
        // level 1 没数据，但 level 0 有 → 应上采样出非空瓦片。
        let t = p
            .request_tile_geometry(tile(1, 0, 0))
            .expect("应从祖先上采样");
        assert!(t.upsampled, "上采样应被标记");
        assert_eq!(t.id, tile(1, 0, 0));
        // 上采样出的高程应接近源值（常数场，任何位置都是 500）
        let s = p.structure;
        let q = t.data.samples()[0];
        assert!(
            (s.height_offset + f64::from(q) * s.height_scale - 500.0).abs() < 5.0,
            "上采样应保持量级"
        );
    }

    #[test]
    fn 超出最大层级返回none() {
        let p = provider();
        let id = TileId::new(TilingScheme::Geographic, 13, 0, 0).unwrap();
        assert!(p.request_tile_geometry(id).is_none());
        assert!(!p.get_tile_data_available(id));
    }

    #[test]
    fn 剖分不一致返回none() {
        let p = provider();
        let id = TileId::new(TilingScheme::WebMercator, 1, 0, 0).unwrap();
        // 这是关键防护：声明 Geographic 后，WebMercator 请求必须被拒，
        // 否则会按错误的矩形生成网格。
        assert!(p.request_tile_geometry(id).is_none());
        assert!(!p.get_tile_data_available(id));
    }

    #[test]
    fn 可用层级上限之后判定为需上采样() {
        let p = provider(); // available_levels = 6
        assert!(p.get_tile_data_available(tile(6, 0, 0)));
        assert!(!p.get_tile_data_available(tile(7, 0, 0)));
    }

    #[test]
    fn 几何误差按层级减半() {
        let p = provider();
        let e0 = p.level_maximum_geometric_error(0);
        let e1 = p.level_maximum_geometric_error(1);
        assert!(e0 > 0.0);
        assert!((e1 - e0 / 2.0).abs() < 1e-6);
    }

    #[test]
    fn 清空缓存后回到未加载状态() {
        let p = provider();
        p.ingest(&dem_image(4, |_, _| 1.0), tile(0, 0, 0)).unwrap();
        assert_eq!(p.cached_count(), 1);
        p.clear();
        assert_eq!(p.cached_count(), 0);
        assert!(p.request_tile_geometry(tile(0, 0, 0)).is_none());
    }

    #[test]
    fn 请求排序粗层优先() {
        let mut reqs = vec![
            DemRequest {
                tile: tile(3, 5, 5),
                url: "c".into(),
            },
            DemRequest {
                tile: tile(1, 0, 0),
                url: "a".into(),
            },
            DemRequest {
                tile: tile(3, 0, 0),
                url: "b".into(),
            },
        ];
        sort_requests(&mut reqs);
        assert_eq!(reqs[0].tile.level, 1, "粗层应在前");
        assert_eq!(reqs[1].url, "b", "同层按 x+y 排序");
        assert_eq!(reqs[2].url, "c");
    }

    #[test]
    fn 直接摄入高程数组用于terrarium() {
        let p = provider();
        let id = tile(0, 0, 0);
        // 4×4 常数场 250 m（Terrarium 解码后再喂进来）
        let heights = vec![250.0f64; 16];
        p.ingest_heights(&heights, 4, 4, id).unwrap();
        let t = p.request_tile_geometry(id).expect("应命中");
        let s = p.structure;
        let q = t.data.samples()[0];
        assert!((s.height_offset + f64::from(q) * s.height_scale - 250.0).abs() <= 0.1);
    }

    #[test]
    fn 摄入长度不符被拒绝() {
        let p = provider();
        let err = p
            .ingest_heights(&[0.0; 9], 4, 4, tile(0, 0, 0))
            .unwrap_err();
        assert!(err.to_string().contains("不符"), "{err}");
    }

    #[test]
    fn 解码计数与缓存计数分离() {
        let p = provider();
        let id = tile(0, 0, 0);
        p.ingest(&dem_image(4, |_, _| 0.0), id).unwrap();
        p.ingest(&dem_image(4, |_, _| 0.0), id).unwrap();
        // 同一瓦片摄入两次：缓存 1 条，计数 2 次（反映真实解码开销）。
        assert_eq!(p.cached_count(), 1);
        assert_eq!(p.decoded_count(), 2);
    }

    #[test]
    fn 裙边随高程夸张同比放大() {
        // 裙边的职责是遮住相邻瓦片之间的高度缝。缝隙随夸张放大，
        // 裙边不跟着放大会在 exaggerated 视图里露出黑色竖线
        // （实测 `?exaggerate=8` 时出现）。
        let s = HeightmapStructure::new(0.1, 0.0).unwrap();
        let r = TerrainRgbProvider::new("http://h/{z}/{x}/{y}.png", 12, 4, s)
            .unwrap()
            .with_name("test-dem");

        for exag in [1.0, 2.0, 4.0, 8.0] {
            let p = DemTerrainProvider::new(r.clone(), 6, 1000.0, exag);
            assert!(
                (p.skirt_height() - 1000.0 * exag).abs() < 1e-6,
                "夸张 {exag} 倍时裙边应为 {}，实际 {}",
                1000.0 * exag,
                p.skirt_height()
            );
        }
    }

    #[test]
    fn 夸张小于一时裙边不缩小() {
        // `exaggerate < 1`（压平地形）时裙边不该跟着变短：地形虽然变平，
        // 相邻瓦片边缘像素的采样差异依然存在，裙边仍需覆盖。
        let s = HeightmapStructure::new(0.1, 0.0).unwrap();
        let r = TerrainRgbProvider::new("http://h/{z}/{x}/{y}.png", 12, 4, s)
            .unwrap()
            .with_name("test-dem");
        let p = DemTerrainProvider::new(r, 6, 1000.0, 0.5);
        assert!(
            p.skirt_height() >= 1000.0,
            "压平地形的裙边不该缩短，实际 {}",
            p.skirt_height()
        );
    }
}
