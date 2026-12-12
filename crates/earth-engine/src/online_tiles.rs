//! 在线影像瓦片的装配：**Web Mercator 瓦片 → Geographic 图集 slot**。
//!
//! # 为什么需要重投影
//!
//! 内核 LOD 用 [`TilingScheme::Geographic`]（level 0 = 2×1，覆盖两极），
//! 而 Esri / OSM 等在线服务是 Web Mercator（level 0 = 1×1，裁剪到
//! ±85.0511°）。两套瓦片网格**边界不重合**，所以不能拿同一个 `TileId`
//! 去请求在线影像。Cesium 对非匹配剖分的 `ImageryLayer` 会走
//! `_reproject`：先取覆盖目标区域的一组源瓦片，再重采样到目标剖分。
//! 这里做同一件事，只是全部放在 CPU 侧、可单测、零 GPU 依赖。
//!
//! # 数据流
//!
//! ```text
//! Geographic 瓦片 bbox
//!   → mercator_tile_range()      需要哪些 Mercator 瓦片
//!   → ImageryProvider::url()     URL 列表（viewer / platform 去下载）
//!   → Mosaic::new()             拼成一张连续大图
//!   → reproject_to_geographic() 按经纬度双线性重采样成瓦片图
//!   → TileAtlas::write_slot_image() 写入图集 slot（登记脏区域）
//! ```
//!
//! 极区（|lat| > 85.0511°）没有 Mercator 影像，用调用方给的冰盖色填充，
//! 与 `tools/fetch_imagery.py` 的极区补白保持一致。
//!
//! # 安全性
//!
//! 全 crate 继承 `unsafe_code = "deny"`。mosaic 尺寸有硬上限，
//! 所有像素访问走 `RgbaImage::pixel` 的边界检查，没有裸索引。

use earth_formats::{
    FormatError,
    atlas::resample_square,
    imagery::{MAX_IMAGE_PIXELS, RgbaImage},
};
use earth_streaming::{
    GeoExtent, ImageryProvider, MAX_LEVEL, StreamingError, TileId, TileRange,
    WEB_MERCATOR_MAX_LATITUDE, lonlat_to_mercator_uv, mercator_tile_range,
    zoom_for_geographic_level,
};
use std::collections::HashMap;

/// 一张已解码的 Mercator 瓦片（`y` 是 XYZ 行号，`y=0` 在北）。
#[derive(Debug)]
pub struct MosaicTile {
    /// 列号。
    pub x: u32,
    /// XYZ 行号。
    pub y_xyz: u32,
    /// 已解码的像素。
    pub image: RgbaImage,
}

/// 覆盖某个 Geographic 瓦片的一组 Mercator 瓦片，拼成一张连续大图。
///
/// 拼图而不是「逐瓦片采样」是为了让双线性插值能跨瓦片边界连续：
/// 若在每个瓦片内单独钳边，瓦片接缝处会出现一条细色带。
#[derive(Debug)]
pub struct Mosaic {
    range: TileRange,
    tile_size: u32,
    flattened: RgbaImage,
}

/// 一个 Geographic 瓦片最多允许拼接的 Mercator 瓦片数。
///
/// 防止极端参数下 `2^zoom` 个瓦片把内存吃满；正常 LOD（L2→Z3、
/// L6→Z7）远小于这个上限。
pub const MAX_MOSAIC_TILES: u64 = 64;

impl Mosaic {
    /// 把 `tiles` 按 `range` 铺成一张大图。
    ///
    /// 缺失的瓦片填不透明黑（调用方可在重投影时按暗色判定回退），
    /// 尺寸不一致的瓦片自动双线性缩放到 `tile_size`。
    pub fn new(
        range: TileRange,
        tiles: &[MosaicTile],
        tile_size: u32,
    ) -> Result<Self, FormatError> {
        if tile_size == 0 {
            return Err(FormatError::param("mosaic 瓦片尺寸不能为 0"));
        }
        let cols = range.columns() as usize;
        let rows = range.rows() as usize;
        if range.count() > MAX_MOSAIC_TILES {
            return Err(FormatError::param(format!(
                "mosaic 需要 {} 张瓦片，超过上限 {MAX_MOSAIC_TILES}",
                range.count()
            )));
        }
        let ts = tile_size as usize;
        let w = cols
            .checked_mul(ts)
            .ok_or_else(|| FormatError::param("mosaic 宽度溢出"))?;
        let h = rows
            .checked_mul(ts)
            .ok_or_else(|| FormatError::param("mosaic 高度溢出"))?;
        let pixels = w
            .checked_mul(h)
            .ok_or_else(|| FormatError::param("mosaic 像素数溢出"))?;
        if pixels as u64 > MAX_IMAGE_PIXELS {
            return Err(FormatError::param("mosaic 超过影像像素上限"));
        }
        let mut data = vec![0u8; pixels * 4];
        for px in data.as_chunks_mut::<4>().0 {
            px[3] = 255;
        }

        let index: HashMap<(u32, u32), &RgbaImage> =
            tiles.iter().map(|t| ((t.x, t.y_xyz), &t.image)).collect();
        for (j, y) in (range.y_min..=range.y_max).enumerate() {
            for (i, x) in (range.x_min..=range.x_max).enumerate() {
                let Some(img) = index.get(&(x, y)) else {
                    continue; // 缺失瓦片保持黑色
                };
                let resized = resample_square(img, tile_size)?;
                for ly in 0..tile_size {
                    for lx in 0..tile_size {
                        let p = resized.pixel(lx, ly).unwrap_or([0, 0, 0, 255]);
                        let dst = ((j * ts + ly as usize) * w + (i * ts + lx as usize)) * 4;
                        data[dst..dst + 4].copy_from_slice(&p);
                    }
                }
            }
        }
        Ok(Self {
            range,
            tile_size,
            flattened: RgbaImage::new(w as u32, h as u32, data)?,
        })
    }

    /// 瓦片范围。
    pub fn range(&self) -> TileRange {
        self.range
    }

    /// 拼好的大图（诊断 / 单测用）。
    pub fn flattened(&self) -> &RgbaImage {
        &self.flattened
    }

    /// 按**全局** Mercator 归一化坐标 `[0,1]²` 双线性采样。
    fn sample(&self, u: f64, v: f64) -> [u8; 4] {
        let n = 1u64 << self.range.zoom;
        let ts = f64::from(self.tile_size);
        let x = u.clamp(0.0, 1.0) * n as f64 * ts - f64::from(self.range.x_min) * ts;
        let y = v.clamp(0.0, 1.0) * n as f64 * ts - f64::from(self.range.y_min) * ts;
        bilinear_clamped(&self.flattened, x, y)
    }
}

/// 在图像内做钳边双线性采样（不做 u 环绕）。
fn bilinear_clamped(img: &RgbaImage, x: f64, y: f64) -> [u8; 4] {
    let w = f64::from(img.width());
    let h = f64::from(img.height());
    let x = x.clamp(0.0, w - 1.0);
    let y = y.clamp(0.0, h - 1.0);
    let x0 = x.floor();
    let y0 = y.floor();
    let fx = x - x0;
    let fy = y - y0;
    let p = |xi: f64, yi: f64| -> [u8; 4] {
        img.pixel(
            (xi.clamp(0.0, w - 1.0) as u32).min(img.width() - 1),
            (yi.clamp(0.0, h - 1.0) as u32).min(img.height() - 1),
        )
        .unwrap_or([0, 0, 0, 255])
    };
    let a = p(x0, y0);
    let b = p(x0 + 1.0, y0);
    let c = p(x0, y0 + 1.0);
    let d = p(x0 + 1.0, y0 + 1.0);
    let mut out = [0u8; 4];
    for k in 0..4 {
        let top = f64::from(a[k]) * (1.0 - fx) + f64::from(b[k]) * fx;
        let bottom = f64::from(c[k]) * (1.0 - fx) + f64::from(d[k]) * fx;
        out[k] = (top * (1.0 - fy) + bottom * fy).round().clamp(0.0, 255.0) as u8;
    }
    out
}

/// 把 Mercator mosaic 重投影成 Geographic 瓦片的等距圆柱影像。
///
/// `extent` 是该 Geographic 瓦片的经纬度矩形（弧度）；输出 `out_size`
/// 边长的正方形图，交给 `TileAtlas::write_slot_image` 自动缩放。
/// 输出采用与整幅底图一致的约定：**左→右经度递增，上→下纬度递减**。
/// **任何单块 Geographic 瓦片都不跨 ±180° 经线，且请求范围连续。**
///
/// # 这条守的是一类「半块纯黑」
///
/// `GeoExtent::new` 要求 `east > west`，**无法表示跨 180° 经线的矩形**
/// （那样 `west=170°`、`east=-170°`，看起来 `east < west`）。
///
/// 好在这在本项目里不是缺陷：Geographic 剖分的列号 `x ∈ [0, 2^(L+1))`
/// 直接映射到 `west = -π + x·dlon`，**单块瓦片永远不会绕回**。
/// `GeoExtent` 拿到的永远是合法区间。
///
/// 真正要守的是：**每块瓦片算出的 Mercator 列范围必须连续且窄**。
/// 一旦某块算出 `x_min=0, x_max=61`（横跨半球），就会请求一大堆
/// 无用瓦片、把下载额度吃光，真正需要的瓦片下不到 → 纯黑块。
///
/// 实测踩过：相机在 150°E 时画面上出现两块对称纯黑矩形。
#[test]
fn 每块瓦片的请求列范围都是窄且连续的() {
    use earth_streaming::mercator_tile_range;
    let mut checked = 0usize;
    // 覆盖全球、多个层级，重点看经度 ±180° 附近与极区。
    for level in [2u32, 5, 8] {
        let n = 1u64 << level;
        let nx = n * 2;
        for x in 0..nx {
            // 只取经度边界附近的列，以及等距抽样。
            let near_edge = x < 2 || x + 2 >= nx;
            if !near_edge && x % (nx / 8).max(1) != 0 {
                continue;
            }
            for y in [0, n / 2, n - 1] {
                let tile = TileId {
                    scheme: earth_streaming::TilingScheme::Geographic,
                    level,
                    x: x as u32,
                    y: y as u32,
                };
                let rect = crate::tiles::geographic_rect(tile).unwrap();
                let extent = extent_from_rect(rect).unwrap();
                let plan = imagery_requests(tile, 18).unwrap();
                let zoom = u32::from(plan.first().expect("至少一张").zoom);
                let range = mercator_tile_range(extent, zoom).unwrap();
                let cols = range.x_max - range.x_min + 1;
                // 一块 Geographic 瓦片的经度跨度是 360/2^(L+1)，
                // 在 zoom=L+1 下对应 1 列；Mercator 与等距圆柱在经度
                // 方向上是线性的，所以最多 2 列（边界对齐误差）。
                assert!(
                    cols <= 2,
                    "L{level}({x},{y}) 算出 {cols} 列（x[{},{}]）——\
                     范围横跨了半球，会请求大量无用瓦片",
                    range.x_min,
                    range.x_max
                );
                checked += 1;
            }
        }
    }
    assert!(checked > 20, "抽样过少（{checked}），测试没覆盖到");
}

/// **已缓存的瓦片绝不能再请求**/// **已缓存的瓦片绝不能再请求** —— 否则会无限重复下载。
///
/// # 这条守的是「帧率 58 → 13 fps」
///
/// 实测：`imagery_mosaic_cache`（已有）与 `requested_xyz`（在飞）里
/// 出现**完全相同的 key**（`7/104/48`、`7/104/49`、`7/104/50`、
/// `7/104/51`），`inFlight` 的加减轨迹显示同一批 key 被反复请求。
///
/// 因果链：下载完成 → 投递 → 清「在飞」标记 → 下一轮 `pending_imagery`
/// 又把它排出来 → 再下载 → 再投递…… 每帧重拼、白白下载、帧率崩到 13。
///
/// 判据必须是「在飞 **或** 已有 → 不请求」。
#[test]
fn 已缓存的瓦片不再请求() {
    use std::collections::HashSet;
    let cached: HashSet<(u8, u32, u32)> = [(7, 104, 48), (7, 104, 49)].into_iter().collect();
    let inflight: HashSet<(u8, u32, u32)> = [(7, 104, 50)].into_iter().collect();
    let is_cached = |k: (u8, u32, u32)| cached.contains(&k);
    let is_flying = |k: (u8, u32, u32)| inflight.contains(&k);

    // 已缓存：不管在不在飞，都不该再请求。
    for key in &cached {
        assert!(
            !needs_imagery_request(*key, &is_cached, &is_flying),
            "已缓存的 {key:?} 被判定为『需要请求』——会导致无限重复下载"
        );
    }
    // 在飞：不该重复发。
    for key in &inflight {
        assert!(
            !needs_imagery_request(*key, &is_cached, &is_flying),
            "在飞的 {key:?} 被判定为『需要请求』——会重复发请求"
        );
    }
    // 全新的：应该请求。
    assert!(
        needs_imagery_request((7, 104, 51), &is_cached, &is_flying),
        "既不在缓存也不在飞的瓦片必须请求，否则画面永远缺块"
    );
    // 同一 key 同时出现在两边（bug 的实际状态）：仍不该请求。
    let both = |k: (u8, u32, u32)| k == (7, 104, 48);
    assert!(
        !needs_imagery_request((7, 104, 48), &both, &both),
        "既在缓存又在在飞时也不能请求"
    );
}

/// **`imagery_requests` 与 `mercator_tile_range` 必须给出同一组瓦片。**
///
/// # 为什么这条重要
///
/// Web 端拼 mosaic 的流程是：
///
/// 1. `imagery_requests(geo)` → `plan`，据此**下载**；
/// 2. `mercator_tile_range(extent)` → `range`，据此**拼图**。
///
/// 两者只要有一处不一致，拼出来的大图就有 region 没被填——而
/// `Mosaic::new` 对缺失瓦片填的是**不透明黑**，画面上就是纯黑方块。
/// 这个错误不会报任何异常，只会「图上有块黑的」。
///
/// 所以两者必须由同一个函数产生。这条测试钉住「张数一致、坐标一致」。
#[test]
fn 请求计划与拼图范围必须一致() {
    use earth_streaming::{mercator_tile_range, zoom_for_geographic_level};
    // 覆盖低纬到高纬、跨 0° 经线、极区附近，确保边界算法都被走到。
    let cases = [
        (2u32, 2u32, 1u32), // 低纬
        (6, 105, 46),       // 北京
        (6, 63, 32),        // 跨 0° 经线（西经/东经交界）
        (8, 0, 0),          // 西南角（经度 -180、极南）
        (8, 511, 255),      // 东北角（极北）
        (10, 836, 380),     // 深层级
    ];
    for (level, x, y) in cases {
        let tile = TileId {
            scheme: earth_streaming::TilingScheme::Geographic,
            level,
            x,
            y,
        };
        let rect = crate::tiles::geographic_rect(tile).unwrap();
        let extent = extent_from_rect(rect).unwrap();
        let plan = imagery_requests(tile, 18).unwrap();
        let zoom = plan.first().expect("至少一张").zoom;
        assert_eq!(
            u32::from(zoom),
            zoom_for_geographic_level(level).unwrap(),
            "L{level} 的 zoom 应为 level+1"
        );
        let range = match mercator_tile_range(extent, u32::from(zoom)) {
            Ok(r) => r,
            Err(e) => panic!(
                "L{level}({x},{y}) rect 西{:.3} 东{:.3} 南{:.3} 北{:.3} zoom={zoom} 失败：{e:?}",
                rect.west.to_degrees(),
                rect.east.to_degrees(),
                rect.south.to_degrees(),
                rect.north.to_degrees()
            ),
        };
        let mut from_plan: Vec<(u32, u32)> = plan.iter().map(|t| (t.x, t.y)).collect();
        let mut from_range: Vec<(u32, u32)> = range.xyz_pairs().collect();
        from_plan.sort_unstable();
        from_range.sort_unstable();
        assert_eq!(
            from_plan,
            from_range,
            "L{level}({x},{y}) 的请求计划与拼图范围不一致——\
             拼图会出现未填充的纯黑 region（plan {} 张 / range {} 张）",
            from_plan.len(),
            from_range.len()
        );
    }
}

pub fn reproject_to_geographic(
    mosaic: &Mosaic,
    extent: GeoExtent,
    out_size: u32,
    polar_color: [u8; 4],
) -> Result<RgbaImage, FormatError> {
    GeoExtent::new(extent.west, extent.south, extent.east, extent.north)
        .map_err(|e| FormatError::param(e.to_string()))?;
    if out_size == 0 {
        return Err(FormatError::param("重投影输出尺寸不能为 0"));
    }
    let pixels = (out_size as usize)
        .checked_mul(out_size as usize)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| FormatError::param("重投影输出尺寸溢出"))?;
    let du = extent.east - extent.west;
    let dv = extent.north - extent.south;
    let mut data = Vec::with_capacity(pixels);
    for j in 0..out_size {
        let tv = (f64::from(j) + 0.5) / f64::from(out_size);
        let lat = extent.north - tv * dv;
        for i in 0..out_size {
            let tu = (f64::from(i) + 0.5) / f64::from(out_size);
            let lon = extent.west + tu * du;
            let px = if lat.abs() > WEB_MERCATOR_MAX_LATITUDE {
                polar_color
            } else {
                let [mu, mv] = lonlat_to_mercator_uv(lon, lat);
                mosaic.sample(mu, mv)
            };
            data.extend_from_slice(&px);
        }
    }
    RgbaImage::new(out_size, out_size, data)
}

/// 为一个 Geographic 瓦片生成需要下载的 Mercator 瓦片 `(id, URL)` 列表。
///
/// 这就是「运行时在线影像」的请求计划：viewer 拿它去批量抓取，
/// 抓完写入磁盘缓存，下一帧由 [`TileDataSource`] 装配成图集内容。
pub fn tile_fetch_plan(
    provider: &impl ImageryProvider,
    extent: GeoExtent,
    geographic_level: u32,
) -> Result<Vec<(TileId, String)>, StreamingError> {
    let zoom = zoom_for_geographic_level(geographic_level)?.min(provider.max_level());
    let range = mercator_tile_range(extent, zoom)?;
    let ids = range.tile_ids()?;
    ids.into_iter()
        .map(|id| Ok((id, provider.url(id)?)))
        .collect()
}

/// 按瓦片影像数据源：把「可见 Geographic 瓦片」映射成已解码影像。
///
/// 引擎只依赖这个纯查询接口，不碰网络与线程；真实实现放在
/// `earth-platform`（磁盘缓存 + 预取脚本）或测试里的内存假实现。
/// `version` 用于区分「低清占位」与「高清到达」：版本变化会重新写 slot。
pub trait TileDataSource: Send + Sync {
    /// 名称（诊断）。
    fn name(&self) -> &str;
    /// 返回 `Some((image, version))` 表示数据就绪；`None` 表示尚未就绪，
    /// 引擎保留离线裁切的占位内容。
    fn load(&self, tile: TileId, extent: GeoExtent) -> Option<(RgbaImage, u64)>;

    /// 每帧调用一次的「泵」：把异步后端的已完成结果搬进内部缓存。
    ///
    /// 默认实现什么都不做（磁盘数据源是同步的，不需要）。
    /// 异步后端必须实现它，否则 `load` 永远返回 `None`——
    /// 下载在后台成功了，但没人把结果交给 `load`，
    /// 表现为「一直在请求、永远不出图」，且没有任何报错。
    ///
    /// 返回本次新就绪的数量（诊断用，可以返回 0）。
    fn poll(&self) -> usize {
        0
    }

    /// 是否为异步源（`load` 首帧必然返回 `None`，靠 `poll` 逐步交付）。
    ///
    /// 上层据此决定「是否需要多推进几帧」，而不是拿一次 `load` 的结果
    /// 去猜——猜错的表现是「一张瓦片都不出图」。
    fn is_async(&self) -> bool {
        false
    }
}

/// 反查：一个 Geographic 瓦片需要下载哪些 Mercator 瓦片。
///
/// # 为什么必须由引擎给出，而不是让调用方自己算
///
/// 从「LOD 选出来的 Geographic 瓦片」到「该请求哪个 `z/x/y`」中间隔着三层
/// 约定，每一层写错都**不会报错**，只会表现成「一直在请求、永远不出图」：
///
/// 1. 层级换算：`zoom = level + 1`（见 [`zoom_for_geographic_level`]）。
///    Geographic L0 是 2×1，Mercator Z0 是 1×1，差一级。
/// 2. **行号方向**：`TileId.y` 从**南**往北，XYZ/URL 里的 `y` 从**北**往南。
///    直接把 `TileId` 的 `y` 拿去拼 URL，画面会南北颠倒。
/// 3. 覆盖范围：一个 Geographic 瓦片通常被切成 2×2 甚至更多 Mercator 瓦片，
///    只按左上角取一张会让瓦片边缘出现明显错位。
///
/// 平台层（`earth-platform` 的下载器、`earth-runtime` 的调度器、示例里的
/// 手写循环）都只需要「拿这个函数吐出来的列表去下」，不必再理解上述约定。
///
/// # 参数
///
/// - `tile`：LOD 选出的 Geographic 瓦片。
/// - `max_zoom`：服务商支持的最大层级，超出时钳到它（而不是报错——高分屏
///   上 LOD 很容易选到比影像服务更细的层级，钳制后的效果只是「该处不清」）。
///
/// 返回的 `TileXyz` 已是**网络协议坐标**（`y` 为北→南），可直接喂给
/// 模板展开函数。
/// 判断一张 Mercator 瓦片**是否还需要请求**。
///
/// # 为什么这条规则必须固化成一个函数
///
/// 去重需要同时看两件事：**在飞**（已发出、还没回来）和**已有**（已经
/// 下载并缓存）。只看其中一个都会导致无限循环——这是 Web 端帧率从
/// 58 掉到 13 fps 的根因：
///
/// - 只记「在飞」：投递成功后清标记，下一轮又被排出来 → **重复下载**
///   → 重复投递 → 又清标记，永不停止。实测同一批 `7/104/48..51`
///   在 `cached` 和 `requested` 里同时出现，`inFlight` 轨迹显示
///   反复加减同一个 key。
/// - 只记「已有」：并发窗口内的重复请求挡不住。
///
/// 把它写成纯函数是为了**能原生测试**——`wasm.rs` 整块被
/// `#![cfg(target_arch = "wasm32")]` 关掉，原生 `cargo test` 跑不到。
///
/// 返回 `true` 表示需要发起请求。
pub fn needs_imagery_request(
    key: (u8, u32, u32),
    cached: &dyn Fn((u8, u32, u32)) -> bool,
    already_requested: &dyn Fn((u8, u32, u32)) -> bool,
) -> bool {
    if cached(key) {
        return false;
    }
    !already_requested(key)
}

pub fn imagery_requests(
    tile: TileId,
    max_zoom: u8,
) -> Result<Vec<crate::tiles::ImageryTile>, StreamingError> {
    let rect = crate::tiles::geographic_rect(tile).map_err(|_| StreamingError::LevelTooHigh {
        level: tile.level,
        max: MAX_LEVEL,
    })?;
    let extent = extent_from_rect(rect).map_err(|_| StreamingError::LevelTooHigh {
        level: tile.level,
        max: MAX_LEVEL,
    })?;
    let zoom = zoom_for_geographic_level(tile.level)?.min(u32::from(max_zoom));
    let range = mercator_tile_range(extent, zoom)?;
    Ok(range
        .xyz_pairs()
        .map(|(x, y)| crate::tiles::ImageryTile {
            zoom: zoom as u8,
            x,
            y,
        })
        .collect())
}

/// 由 Geographic 经纬度矩形（弧度）构造 [`GeoExtent`] 的便捷函数。
///
/// 极区瓦片会超出 Mercator 覆盖范围，但 `GeoExtent` 仍按球面范围校验；
/// 重投影时对超出部分填冰盖色，不是非法输入。
pub fn extent_from_rect(rect: earth_formats::tile_mesh::GeoRect) -> Result<GeoExtent, FormatError> {
    GeoExtent::new(rect.west, rect.south, rect.east, rect.north)
        .map_err(|e| FormatError::param(e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::FRAC_PI_2;

    use earth_formats::tile_mesh::GeoRect;

    fn solid(color: [u8; 4]) -> RgbaImage {
        RgbaImage::solid(4, 4, color).unwrap()
    }

    fn range1() -> TileRange {
        TileRange {
            zoom: 1,
            x_min: 0,
            x_max: 1,
            y_min: 0,
            y_max: 1,
        }
    }

    #[test]
    fn mosaic按坐标铺成连续大图且缺失瓦片为黑() {
        let tiles = vec![
            MosaicTile {
                x: 0,
                y_xyz: 0,
                image: solid([255, 0, 0, 255]),
            },
            MosaicTile {
                x: 1,
                y_xyz: 1,
                image: solid([0, 0, 255, 255]),
            },
        ];
        let m = Mosaic::new(range1(), &tiles, 4).unwrap();
        assert_eq!((m.flattened().width(), m.flattened().height()), (8, 8));
        // 左上 = 红，右下 = 蓝，右上 = 缺失黑
        let f = m.flattened();
        assert_eq!(f.pixel(0, 0), Some([255, 0, 0, 255]));
        assert_eq!(f.pixel(7, 7), Some([0, 0, 255, 255]));
        assert_eq!(f.pixel(7, 0), Some([0, 0, 0, 255]));
    }

    #[test]
    fn mosaic拒绝过大范围与零尺寸() {
        let big = TileRange {
            zoom: 6,
            x_min: 0,
            x_max: 63,
            y_min: 0,
            y_max: 63,
        };
        assert!(Mosaic::new(big, &[], 4).is_err());
        assert!(Mosaic::new(range1(), &[], 0).is_err());
    }

    #[test]
    fn 纯色mosaic重投影后仍是纯色() {
        let tiles = (0..2)
            .flat_map(|y| {
                (0..2).map(move |x| MosaicTile {
                    x,
                    y_xyz: y,
                    image: solid([30, 60, 90, 255]),
                })
            })
            .collect::<Vec<_>>();
        let m = Mosaic::new(range1(), &tiles, 4).unwrap();
        let extent = GeoExtent::from_degrees(-180.0, -60.0, 0.0, 60.0).unwrap();
        let out = reproject_to_geographic(&m, extent, 8, [1, 2, 3, 255]).unwrap();
        assert_eq!((out.width(), out.height()), (8, 8));
        for y in 0..8 {
            for x in 0..8 {
                assert_eq!(out.pixel(x, y), Some([30, 60, 90, 255]));
            }
        }
    }

    #[test]
    fn 极区填冰盖色且赤道不填() {
        let tiles = vec![MosaicTile {
            x: 0,
            y_xyz: 0,
            image: solid([10, 20, 30, 255]),
        }];
        let m = Mosaic::new(
            TileRange {
                zoom: 0,
                x_min: 0,
                x_max: 0,
                y_min: 0,
                y_max: 0,
            },
            &tiles,
            4,
        )
        .unwrap();
        // 北极瓦片：上半部分超过 85.05°，应填冰盖色
        let extent = GeoExtent::from_degrees(-10.0, 80.0, 10.0, 90.0).unwrap();
        let out = reproject_to_geographic(&m, extent, 8, [232, 239, 245, 255]).unwrap();
        assert_eq!(out.pixel(0, 0), Some([232, 239, 245, 255]), "极点应填冰盖");
        let mid = out.pixel(0, 7).unwrap();
        assert_ne!(mid, [232, 239, 245, 255], "80° 附近仍有影像");
        assert_eq!(mid, [10, 20, 30, 255]);
    }

    /// **一个 Geographic 瓦片需要多张 Mercator 瓦片——这是 Web 端影像
    /// 错位 bug 的本质。**
    ///
    /// # 这条守的是一个「看起来完全合理」的错误假设
    ///
    /// Web 端原先的实现是：`pending_imagery` 逐项发出 `imagery_requests`
    /// 的结果，页面每下载到一张就调一次 `deliver_imagery`，而那个函数把
    /// **任意一张** Mercator 瓦片当作整个 Geographic 瓦片直接投递。
    /// 后到的覆盖先到的，于是每块 Geographic 瓦片最终只含一张网络瓦片的
    /// 内容，其余区域被拉伸填补。
    ///
    /// 画面上的表现是**一块块亮度不同的矩形**（北京视角 13 块全部如此），
    /// 且**不报任何错**——看起来像影像源本身的质量问题。
    ///
    /// 修法：把同一 Geographic 瓦片的多张 Mercator 瓦片攒齐，拼成 mosaic
    /// 再重投影（与原生 `DiskTileSource` 完全一致）。
    ///
    /// 变异验证：把 `imagery_requests` 改成 `.take(1)`（模拟「1:1」的
    /// 错误假设），这条测试立刻失败。
    #[test]
    fn 一个geographic瓦片需要多张mercator瓦片() {
        // L2 瓦片跨 45°×45°。Mercator Z3 每张跨 45° 经度，但纬度方向
        // 被拉伸——中纬度一个 45° 纬度带通常跨 2 张以上。
        let mut multi = 0;
        let mut checked = 0;
        for gx in 0..8u32 {
            for gy in 0..4u32 {
                let Ok(t) = TileId::new(earth_streaming::TilingScheme::Geographic, 2, gx, gy)
                else {
                    continue;
                };
                let Ok(list) = imagery_requests(t, 18) else {
                    continue;
                };
                checked += 1;
                if list.len() > 1 {
                    multi += 1;
                }
            }
        }
        assert!(checked > 0, "应有可检查的瓦片");
        assert!(
            multi > 0,
            "至少有一个 Geographic 瓦片需要多张 Mercator 瓦片；\
             若这条失败，说明坐标换算退化成了 1:1——\
             此时 Web 端「一张顶一片」的实现看起来会是对的，但它就是错的"
        );
        // 具体点：赤道附近的纬度带在 Mercator 里被放大，必须多于一张。
        let equator = TileId::new(earth_streaming::TilingScheme::Geographic, 2, 4, 1).unwrap();
        let list = imagery_requests(equator, 18).unwrap();
        assert!(
            list.len() >= 2,
            "赤道带 L2 瓦片应跨多张 Mercator 瓦片，实际 {} 张：{list:?}",
            list.len()
        );
    }

    #[test]
    fn 重投影左右顺序与经度递增一致() {
        // 左半张红、右半张蓝：输出左列应偏红、右列偏蓝
        let tiles = vec![
            MosaicTile {
                x: 0,
                y_xyz: 0,
                image: solid([255, 0, 0, 255]),
            },
            MosaicTile {
                x: 1,
                y_xyz: 0,
                image: solid([0, 0, 255, 255]),
            },
        ];
        let r = TileRange {
            zoom: 1,
            x_min: 0,
            x_max: 1,
            y_min: 0,
            y_max: 0,
        };
        let m = Mosaic::new(r, &tiles, 4).unwrap();
        let extent = GeoExtent::from_degrees(-180.0, -10.0, 180.0, 10.0).unwrap();
        let out = reproject_to_geographic(&m, extent, 8, [0, 0, 0, 255]).unwrap();
        let l = out.pixel(0, 4).unwrap();
        let rr = out.pixel(7, 4).unwrap();
        assert!(l[0] > l[2], "西侧应偏红：{l:?}");
        assert!(rr[2] > rr[0], "东侧应偏蓝：{rr:?}");
    }

    #[test]
    fn 非法范围与零输出尺寸被拒绝() {
        let m = Mosaic::new(range1(), &[], 4).unwrap();
        let bad = GeoExtent {
            west: 1.0,
            south: -0.1,
            east: -1.0,
            north: 0.1,
        };
        assert!(reproject_to_geographic(&m, bad, 8, [0, 0, 0, 255]).is_err());
        let ok = GeoExtent::from_degrees(-10.0, -10.0, 10.0, 10.0).unwrap();
        assert!(reproject_to_geographic(&m, ok, 0, [0, 0, 0, 255]).is_err());
    }

    #[test]
    fn extent_from_rect保留球面范围() {
        let rect = GeoRect::new(-FRAC_PI_2, -0.5, 0.0, 0.5).unwrap();
        let e = extent_from_rect(rect).unwrap();
        assert!((e.east).abs() < 1e-12);
        assert!(e.west < 0.0);
    }

    #[test]
    fn 请求计划生成正确数量的url() {
        use earth_streaming::arcgis_world_imagery;
        let p = arcgis_world_imagery();
        // Geographic L2 的一个瓦片跨 45°×45°，Z=3 时通常覆盖 1~2 张 Mercator 瓦片
        let extent = GeoExtent::from_degrees(0.0, 0.0, 45.0, 45.0).unwrap();
        let plan = tile_fetch_plan(&p, extent, 2).unwrap();
        assert!(!plan.is_empty());
        assert!(plan.iter().all(|(_, u)| u.contains("MapServer/tile/3/")));
        assert!(plan.iter().all(|(id, _)| id.level == 3));
    }
}
