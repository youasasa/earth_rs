//! 影像数据源：**URL 模板、瓦片坐标、Web Mercator 重投影范围**。
//!
//! # 对标 CesiumJS 1.146
//!
//! Cesium 的 `ImageryProvider` 把「瓦片坐标 → URL」这件事从渲染里抽出来，
//! 于是 `UrlTemplateImageryProvider` / `ArcGisMapServerImageryProvider` /
//! `WebMapTileServiceImageryProvider` 可以互换，Globe 一行不改。这里用同样的
//! 边界：本模块**纯 CPU**，只生成 URL 与瓦片范围，不发起任何网络请求、
//! 不碰 GPU、不碰线程。真正的 HTTP 与解码属于 `earth-platform`。
//!
//! # 两个必须显式处理的坐标差异
//!
//! 1. **y 方向**：内核所有 `TileId.y` 都是「南→北」（`y=0` 在最南行），
//!    而 XYZ / ArcGIS HTTP 服务的 `y=0` 在**北**行。模板里的 `{y}` 已经
//!    是翻转后的 XYZ 行号；需要内核行号（TMS）时用 `{southY}`。
//!    翻转只在这里发生，内核不做隐式转换。
//! 2. **剖分不同**：内核 LOD 用 [`TilingScheme::Geographic`]（level 0 为
//!    2×1、覆盖两极），而 Esri / OSM 等在线服务是 Web Mercator（level 0
//!    为 1×1、裁剪到 ±85.0511°）。两者瓦片边界**不重合**，所以在线影像
//!    不能按同一个 `TileId` 直接请求；必须先用 [`mercator_tile_range`]
//!    算出覆盖 Geographic 瓦片的 Mercator 瓦片集合，再做重投影。
//!    这正是 Cesium `ImageryLayer` 对非匹配剖分做 `_reproject` 的原因。
//!
//! # 安全性
//!
//! 全 crate 继承 `unsafe_code = "deny"`。模板展开是纯字符串拼接，
//! 所有越界 / 未知占位符都返回 [`StreamingError`]，不会 panic。

use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI, TAU};

use crate::{MAX_LEVEL, StreamingError, TileId, TilingScheme, WEB_MERCATOR_MAX_LATITUDE};

/// 经纬度矩形（弧度）。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GeoExtent {
    /// 西边界经度。
    pub west: f64,
    /// 南边界纬度。
    pub south: f64,
    /// 东边界经度。
    pub east: f64,
    /// 北边界纬度。
    pub north: f64,
}

impl GeoExtent {
    /// 构造并校验（弧度）。
    pub fn new(west: f64, south: f64, east: f64, north: f64) -> Result<Self, StreamingError> {
        let all = [west, south, east, north];
        if all.iter().any(|v| !v.is_finite()) {
            return Err(StreamingError::InvalidImageryExtent(
                "含非有限数（NaN / ∞）".into(),
            ));
        }
        if east <= west || north <= south {
            return Err(StreamingError::InvalidImageryExtent(format!(
                "区间倒置：west={west} east={east} south={south} north={north}"
            )));
        }
        let eps = 1e-9;
        if west < -PI - eps
            || east > PI + eps
            || south < -FRAC_PI_2 - eps
            || north > FRAC_PI_2 + eps
        {
            return Err(StreamingError::InvalidImageryExtent(
                "超出 [-180°,180°] × [-90°,90°]".into(),
            ));
        }
        Ok(Self {
            west,
            south,
            east,
            north,
        })
    }

    /// 用角度构造（更贴近 WMTS / WMS 的 bbox 习惯）。
    pub fn from_degrees(
        west: f64,
        south: f64,
        east: f64,
        north: f64,
    ) -> Result<Self, StreamingError> {
        Self::new(
            west.to_radians(),
            south.to_radians(),
            east.to_radians(),
            north.to_radians(),
        )
    }

    /// 以角度形式返回 `[west, south, east, north]`，供 bbox 模板使用。
    pub fn to_degrees(self) -> [f64; 4] {
        [
            self.west.to_degrees(),
            self.south.to_degrees(),
            self.east.to_degrees(),
            self.north.to_degrees(),
        ]
    }
}

/// 经纬度（弧度）→ Web Mercator 全局归一化坐标 `[u, v]`，`v=0` 在北。
///
/// `u = (lon + π)/2π`，`v = (π − ln(tan(π/4 + lat/2)))/2π`。纬度在
/// ±[`WEB_MERCATOR_MAX_LATITUDE`] 处钳制——墨卡托在极点发散，Cesium 也
/// 是这么裁剪的；调用方对极区单独填冰盖色。
pub fn lonlat_to_mercator_uv(lon: f64, lat: f64) -> [f64; 2] {
    let lat = lat.clamp(-WEB_MERCATOR_MAX_LATITUDE, WEB_MERCATOR_MAX_LATITUDE);
    let u = (lon + PI) / TAU;
    let merc = (FRAC_PI_4 + lat / 2.0).tan().ln();
    let v = (PI - merc) / TAU;
    [u.clamp(0.0, 1.0), v.clamp(0.0, 1.0)]
}

/// 覆盖某个经纬度矩形的一组 Web Mercator 瓦片（**闭区间**）。
///
/// `y_min/y_max` 是 XYZ 行号（`y=0` 在北），可直接拼进 HTTP URL。
/// 用 `ceil` 而不是 `round`：宁可多取一行/一列，也不能让边缘像素
/// 落在 mosaic 之外形成黑边。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TileRange {
    /// Mercator zoom。
    pub zoom: u32,
    /// 最小列号。
    pub x_min: u32,
    /// 最大列号（含）。
    pub x_max: u32,
    /// 最小行号（含，北侧）。
    pub y_min: u32,
    /// 最大行号（含，南侧）。
    pub y_max: u32,
}

impl TileRange {
    /// 列数。
    pub fn columns(&self) -> u32 {
        self.x_max.saturating_sub(self.x_min).saturating_add(1)
    }

    /// 行数。
    pub fn rows(&self) -> u32 {
        self.y_max.saturating_sub(self.y_min).saturating_add(1)
    }

    /// 瓦片总数。
    pub fn count(&self) -> u64 {
        u64::from(self.columns()).saturating_mul(u64::from(self.rows()))
    }

    /// 按 `(x, y_xyz)` 遍历，直接用于生成 URL。
    pub fn xyz_pairs(&self) -> impl Iterator<Item = (u32, u32)> + '_ {
        (self.y_min..=self.y_max).flat_map(move |y| (self.x_min..=self.x_max).map(move |x| (x, y)))
    }

    /// 转成内核 `TileId`（自动把 XYZ 行号翻回「南→北」）。
    pub fn tile_ids(&self) -> Result<Vec<TileId>, StreamingError> {
        let (nx, ny) = TilingScheme::WebMercator.tiles_at_level(self.zoom)?;
        let mut out = Vec::with_capacity(self.count().min(4096) as usize);
        for (x, y_xyz) in self.xyz_pairs() {
            let y_south = (ny - 1 - u64::from(y_xyz)) as u32;
            out.push(TileId::new(
                TilingScheme::WebMercator,
                self.zoom,
                x,
                y_south,
            )?);
        }
        let _ = nx;
        Ok(out)
    }
}

/// 计算覆盖 `extent` 的 Web Mercator 瓦片范围。
pub fn mercator_tile_range(extent: GeoExtent, zoom: u32) -> Result<TileRange, StreamingError> {
    let _ = GeoExtent::new(extent.west, extent.south, extent.east, extent.north)?;
    if zoom > MAX_LEVEL {
        return Err(StreamingError::LevelTooHigh {
            level: zoom,
            max: MAX_LEVEL,
        });
    }
    let n = 1u64 << zoom;
    let nf = n as f64;
    let [u0, v_north] = lonlat_to_mercator_uv(extent.west, extent.north);
    let [u1, v_south] = lonlat_to_mercator_uv(extent.east, extent.south);

    // 上界用 ceil(x)-1：例如 u=1.0 时取到最后一列 n-1，而不是越界的 n。
    let upper = |value: f64| -> u32 { ((value.ceil() as i64 - 1).clamp(0, n as i64 - 1)) as u32 };
    // **下界也必须钳到 n-1，不能钳到 n。**
    //
    // 早先写的是 `.min(nf)`，于是 `value == 1.0` 时 `floor(512) = 512`，
    // 而 `upper` 给 511 —— `y_max < y_min` 成立，函数报
    // 「矩形退化为零面积瓦片范围」。
    //
    // 触发条件：瓦片贴近 Web Mercator 的边界（南北极 ±85.05° 或
    // 经度 ±180°）。实测 `L8(0,0)`（西南角，南纬 90°）必然失败。
    //
    // 后果不是崩溃，而是该瓦片**永远拿不到影像**：`imagery_requests`
    // 返回 Err，wasm 侧 `let Ok(...) else { return false }` 直接放弃，
    // 瓦片保持占位色 —— 画面上就是一块块**绿色方块**，且无论如何
    // 缩放到那一级都会出现。这就是用户反馈的「每一级都有绿方块」。
    let lower = |value: f64| -> u32 { value.floor().max(0.0).min(nf - 1.0) as u32 };

    let x_min = lower(u0 * nf);
    let x_max = upper(u1 * nf);
    let y_min = lower(v_north * nf);
    let y_max = upper(v_south * nf);
    if x_max < x_min || y_max < y_min {
        return Err(StreamingError::InvalidImageryExtent(format!(
            "矩形退化为零面积瓦片范围：zoom={zoom} x[{x_min},{x_max}] y[{y_min},{y_max}]"
        )));
    }
    Ok(TileRange {
        zoom,
        x_min,
        x_max,
        y_min,
        y_max,
    })
}

/// 为 Geographic 剖分的某个层级挑一个分辨率匹配的 Mercator zoom。
///
/// Geographic level `L` 每瓦片跨 `360° / 2^(L+1)`，Mercator zoom `Z`
/// 每瓦片跨 `360° / 2^Z`，令两者相等得 `Z = L + 1`。取小了会糊，
/// 取大了请求量平方级增长。
pub fn zoom_for_geographic_level(level: u32) -> Result<u32, StreamingError> {
    let zoom = level.checked_add(1).ok_or(StreamingError::LevelTooHigh {
        level,
        max: MAX_LEVEL,
    })?;
    if zoom > MAX_LEVEL {
        return Err(StreamingError::LevelTooHigh {
            level: zoom,
            max: MAX_LEVEL,
        });
    }
    Ok(zoom)
}

/// 影像数据源的元数据与 URL 生成。
///
/// 参照 Cesium `ImageryProvider`：`Globe` 只依赖这个接口，不关心数据是
/// 来自 ArcGIS、WMTS 还是本地磁盘。实现**必须**是纯查询，不能有 I/O。
pub trait ImageryProvider {
    /// 名称（日志 / 诊断）。
    fn name(&self) -> &str;
    /// 署名文本。在线服务通常要求保留。
    fn attribution(&self) -> &str;
    /// 服务端的剖分方案。
    fn tiling_scheme(&self) -> TilingScheme;
    /// 最大层级。
    fn max_level(&self) -> u32;
    /// 单张瓦片的像素边长。
    fn tile_size(&self) -> u32;
    /// 为服务端瓦片生成 URL。`tile.scheme` 必须等于 [`Self::tiling_scheme`]。
    fn url(&self, tile: TileId) -> Result<String, StreamingError>;
}

/// URL 模板影像源，对标 Cesium `UrlTemplateImageryProvider`。
///
/// 支持的占位符：
///
/// | 占位符 | 含义 |
/// |---|---|
/// | `{z}` | 层级 |
/// | `{x}` | 列号 |
/// | `{y}` | **XYZ 行号**（`y=0` 在北，绝大多数 HTTP 服务） |
/// | `{southY}` | 内核行号（`y=0` 在南，TMS） |
/// | `{s}` | 子域（轮询 `{subdomains}`） |
/// | `{west}` `{south}` `{east}` `{north}` | 瓦片 bbox，单位**度** |
/// | `{width}` `{height}` | 瓦片像素尺寸 |
///
/// 未知占位符在构造时就被拒绝，避免运行时拼出一个「看起来像 URL、
/// 实际永远是 404」的字符串——这类错误不会崩溃，只会让影像静默缺失。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UrlTemplateImageryProvider {
    template: String,
    scheme: TilingScheme,
    max_level: u32,
    tile_size: u32,
    subdomains: Vec<String>,
    name: String,
    attribution: String,
}

/// 模板里合法的占位符。
const TEMPLATE_KEYS: &[&str] = &[
    "z", "x", "y", "southY", "s", "west", "south", "east", "north", "width", "height",
];

/// 扫描模板，返回所有占位符；遇到未闭合或未知占位符报错。
fn scan_template(template: &str) -> Result<Vec<&str>, StreamingError> {
    let mut keys = Vec::new();
    let mut rest = template;
    while let Some(open) = rest.find('{') {
        let after = &rest[open + 1..];
        let close = after
            .find('}')
            .ok_or_else(|| StreamingError::InvalidImageryTemplate("占位符缺少右花括号".into()))?;
        let key = &after[..close];
        if !TEMPLATE_KEYS.contains(&key) {
            return Err(StreamingError::InvalidImageryTemplate(format!(
                "未知占位符 {{{key}}}"
            )));
        }
        keys.push(key);
        rest = &after[close + 1..];
    }
    Ok(keys)
}

impl UrlTemplateImageryProvider {
    /// 构造并校验模板。
    pub fn new(
        template: impl Into<String>,
        scheme: TilingScheme,
        max_level: u32,
        tile_size: u32,
    ) -> Result<Self, StreamingError> {
        let template = template.into();
        if template.is_empty() || max_level > MAX_LEVEL || tile_size == 0 {
            return Err(StreamingError::InvalidImageryTemplate(
                "模板为空 / 层级越界 / 瓦片尺寸为零".into(),
            ));
        }
        let keys = scan_template(&template)?;
        if keys.is_empty() {
            return Err(StreamingError::InvalidImageryTemplate(
                "模板没有任何占位符，所有瓦片会请求同一个 URL".into(),
            ));
        }
        if !keys.iter().any(|k| ["z", "x", "y", "southY"].contains(k)) {
            return Err(StreamingError::InvalidImageryTemplate(
                "模板至少需要一个坐标占位符（{z}/{x}/{y}/{southY}）".into(),
            ));
        }
        Ok(Self {
            template,
            scheme,
            max_level,
            tile_size,
            subdomains: Vec::new(),
            name: "url-template".into(),
            attribution: String::new(),
        })
    }

    /// 配置子域轮询（启用 `{s}`）。
    pub fn with_subdomains(mut self, subdomains: &[&str]) -> Result<Self, StreamingError> {
        if subdomains.is_empty() {
            return Err(StreamingError::InvalidImageryTemplate(
                "子域列表不能为空".into(),
            ));
        }
        self.subdomains = subdomains.iter().map(|s| (*s).to_string()).collect();
        Ok(self)
    }

    /// 设置名称。
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    /// 设置署名。
    pub fn with_attribution(mut self, attribution: impl Into<String>) -> Self {
        self.attribution = attribution.into();
        self
    }

    /// 原始模板。
    pub fn template(&self) -> &str {
        &self.template
    }

    /// 为瓦片展开模板（纯字符串计算，可独立单测）。
    pub fn expand(&self, tile: TileId) -> Result<String, StreamingError> {
        if tile.scheme != self.scheme {
            return Err(StreamingError::InvalidImageryTemplate(format!(
                "瓦片剖分 {:?} 与 provider 的 {:?} 不匹配",
                tile.scheme, self.scheme
            )));
        }
        if tile.level > self.max_level {
            return Err(StreamingError::LevelTooHigh {
                level: tile.level,
                max: self.max_level,
            });
        }
        let rect = tile.rect()?;
        let xyz_y = tile.xyz_y()?;
        let sub = if self.subdomains.is_empty() {
            ""
        } else {
            let i =
                (tile.x as usize + xyz_y as usize + tile.level as usize) % self.subdomains.len();
            self.subdomains[i].as_str()
        };

        let mut out = String::with_capacity(self.template.len() + 48);
        let mut rest = self.template.as_str();
        while let Some(open) = rest.find('{') {
            out.push_str(&rest[..open]);
            let after = &rest[open + 1..];
            let close = after.find('}').ok_or_else(|| {
                StreamingError::InvalidImageryTemplate("占位符缺少右花括号".into())
            })?;
            let key = &after[..close];
            let value: String = match key {
                "z" => tile.level.to_string(),
                "x" => tile.x.to_string(),
                "y" => xyz_y.to_string(),
                "southY" => tile.y.to_string(),
                "s" => {
                    if self.subdomains.is_empty() {
                        return Err(StreamingError::InvalidImageryTemplate(
                            "模板用了 {s} 但没有配置子域".into(),
                        ));
                    }
                    sub.to_string()
                }
                "west" => rect.west.to_degrees().to_string(),
                "south" => rect.south.to_degrees().to_string(),
                "east" => rect.east.to_degrees().to_string(),
                "north" => rect.north.to_degrees().to_string(),
                "width" => self.tile_size.to_string(),
                "height" => self.tile_size.to_string(),
                _ => {
                    return Err(StreamingError::InvalidImageryTemplate(format!(
                        "未知占位符 {{{key}}}"
                    )));
                }
            };
            out.push_str(&value);
            rest = &after[close + 1..];
        }
        out.push_str(rest);
        Ok(out)
    }
}

impl ImageryProvider for UrlTemplateImageryProvider {
    fn name(&self) -> &str {
        &self.name
    }

    fn attribution(&self) -> &str {
        &self.attribution
    }

    fn tiling_scheme(&self) -> TilingScheme {
        self.scheme
    }

    fn max_level(&self) -> u32 {
        self.max_level
    }

    fn tile_size(&self) -> u32 {
        self.tile_size
    }

    fn url(&self, tile: TileId) -> Result<String, StreamingError> {
        self.expand(tile)
    }
}

/// Esri World Imagery 的 ArcGIS `MapServer/tile` 端点。
///
/// URL 顺序是 `/tile/{z}/{y}/{x}`（**先行后列**），这是 ArcGIS 的约定，
/// 与常见 XYZ 的 `/{z}/{x}/{y}` 相反，写错会拿到地球另一侧的图像。
/// 服务公开、无需 API key；请保持低请求量并保留署名。
pub const ARCGIS_WORLD_IMAGERY_TEMPLATE: &str =
    "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}";
/// Esri World Imagery 的署名。
pub const ARCGIS_WORLD_IMAGERY_ATTRIBUTION: &str =
    "Imagery © Esri, Maxar, Earthstar Geographics, and the GIS User Community";

/// 构造 Esri World Imagery provider（Web Mercator，19 级，256px 瓦片）。
pub fn arcgis_world_imagery() -> UrlTemplateImageryProvider {
    UrlTemplateImageryProvider::new(
        ARCGIS_WORLD_IMAGERY_TEMPLATE,
        TilingScheme::WebMercator,
        19,
        256,
    )
    .expect("内置模板恒合法")
    .with_name("Esri World Imagery")
    .with_attribution(ARCGIS_WORLD_IMAGERY_ATTRIBUTION)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn xyz(level: u32, x: u32, y_south: u32) -> TileId {
        TileId::new(TilingScheme::WebMercator, level, x, y_south).unwrap()
    }

    #[test]
    fn 经纬度矩形校验拒绝非法输入() {
        assert!(GeoExtent::new(-1.0, -0.5, 1.0, 0.5).is_ok());
        assert!(GeoExtent::new(1.0, -0.5, -1.0, 0.5).is_err(), "东西倒置");
        assert!(GeoExtent::new(-1.0, 0.5, 1.0, -0.5).is_err(), "南北倒置");
        assert!(GeoExtent::new(f64::NAN, -0.5, 1.0, 0.5).is_err());
        assert!(
            GeoExtent::new(-4.0, -2.0, 4.0, 2.0).is_err(),
            "超出球面范围"
        );
        let d = GeoExtent::from_degrees(-180.0, -90.0, 180.0, 90.0).unwrap();
        let deg = d.to_degrees();
        assert!((deg[0] + 180.0).abs() < 1e-9);
        assert!((deg[3] - 90.0).abs() < 1e-9);
    }

    #[test]
    fn 墨卡托归一化坐标端点正确() {
        let equator = lonlat_to_mercator_uv(0.0, 0.0);
        assert!((equator[0] - 0.5).abs() < 1e-12);
        assert!((equator[1] - 0.5).abs() < 1e-12);
        let north = lonlat_to_mercator_uv(0.0, WEB_MERCATOR_MAX_LATITUDE);
        assert!(north[1] < 1e-9, "墨卡托北界应映射到 v=0");
        let south = lonlat_to_mercator_uv(0.0, -WEB_MERCATOR_MAX_LATITUDE);
        assert!((south[1] - 1.0).abs() < 1e-9, "墨卡托南界应映射到 v=1");
        // 极区被钳制，不会发散
        let pole = lonlat_to_mercator_uv(0.0, FRAC_PI_2);
        assert!(pole[1] >= 0.0 && pole[1] <= 1.0);
        let west = lonlat_to_mercator_uv(-PI, 0.0);
        assert!(west[0].abs() < 1e-12);
        let east = lonlat_to_mercator_uv(PI, 0.0);
        assert!((east[0] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn 全球范围在z1覆盖全部四张瓦片() {
        let extent = GeoExtent::from_degrees(-180.0, -85.0, 180.0, 85.0).unwrap();
        let r = mercator_tile_range(extent, 1).unwrap();
        assert_eq!((r.x_min, r.x_max, r.y_min, r.y_max), (0, 1, 0, 1));
        assert_eq!(r.count(), 4);
        assert_eq!(r.xyz_pairs().count(), 4);
    }

    #[test]
    fn 单瓦片范围不越界且东经180落在最后一列() {
        // 右上角 1/4 球面，z=2 时应落在 x=2..3, y=0..1
        let extent = GeoExtent::from_degrees(0.0, 0.0, 180.0, 85.0).unwrap();
        let r = mercator_tile_range(extent, 2).unwrap();
        assert_eq!(r.x_min, 2);
        assert_eq!(r.x_max, 3);
        assert_eq!(r.y_min, 0);
        assert!(r.y_max <= 1);
        assert!(r.x_max < 4 && r.y_max < 4, "不能取到 n 这一越界索引");
    }

    #[test]
    fn 极区纬度被钳制不产生负行号() {
        let extent = GeoExtent::from_degrees(-10.0, 80.0, 10.0, 90.0).unwrap();
        let r = mercator_tile_range(extent, 4).unwrap();
        assert_eq!(r.y_min, 0, "北极之上应钳到第 0 行");
        assert!(r.y_max >= r.y_min);
    }

    #[test]
    fn 层级超出上限与非法zoom被拒绝() {
        let extent = GeoExtent::from_degrees(-10.0, -10.0, 10.0, 10.0).unwrap();
        assert!(mercator_tile_range(extent, MAX_LEVEL + 1).is_err());
        assert!(zoom_for_geographic_level(MAX_LEVEL).is_err());
        assert_eq!(zoom_for_geographic_level(2).unwrap(), 3);
    }

    #[test]
    fn 瓦片范围转成内核id会翻转y() {
        let r = TileRange {
            zoom: 2,
            x_min: 0,
            x_max: 3,
            y_min: 0,
            y_max: 3,
        };
        let ids = r.tile_ids().unwrap();
        assert_eq!(ids.len(), 16);
        // XYZ y=0（最北）对应内核 y = ny-1 = 3
        let north = ids.iter().find(|t| t.x == 0 && t.y == 3).unwrap();
        assert_eq!(north.xyz_y().unwrap(), 0);
    }

    #[test]
    fn url模板展开xyz行号翻转() {
        let p = UrlTemplateImageryProvider::new(
            "https://example.com/{z}/{x}/{y}",
            TilingScheme::WebMercator,
            5,
            256,
        )
        .unwrap();
        // z=2 有 4 行；内核 y=0（最南）→ XYZ y=3
        let t = xyz(2, 1, 0);
        assert_eq!(p.url(t).unwrap(), "https://example.com/2/1/3");
        // 内核 y=3（最北）→ XYZ y=0
        let t2 = xyz(2, 1, 3);
        assert_eq!(p.url(t2).unwrap(), "https://example.com/2/1/0");
    }

    #[test]
    fn 南向行号与bbox单位为度() {
        let p = UrlTemplateImageryProvider::new(
            "https://x/{z}/{x}/{southY}?bbox={west},{south},{east},{north}&size={width}",
            TilingScheme::WebMercator,
            5,
            256,
        )
        .unwrap();
        let t = xyz(1, 1, 0); // 东南象限：lon 0..180, lat -85..0
        let url = p.url(t).unwrap();
        assert!(url.contains("/1/1/0?"), "{{southY}} 应为内核行号 0：{url}");
        assert!(url.contains("size=256"));
        assert!(url.contains("bbox=0,"), "bbox 应为度：{url}");
        assert!(url.contains("180,"));
    }

    #[test]
    fn 子域轮询与未知占位符校验() {
        let p = UrlTemplateImageryProvider::new(
            "https://{s}.example.com/{z}/{x}/{y}",
            TilingScheme::WebMercator,
            5,
            256,
        )
        .unwrap()
        .with_subdomains(&["a", "b", "c"])
        .unwrap();
        let a = p.url(xyz(1, 0, 0)).unwrap();
        let b = p.url(xyz(1, 1, 0)).unwrap();
        assert!(a.starts_with("https://") && a.contains(".example.com/"));
        assert_ne!(a, b, "不同瓦片应轮询到不同子域");
        assert!(
            UrlTemplateImageryProvider::new(
                "https://x/{z}/{x}/{y}",
                TilingScheme::WebMercator,
                5,
                256
            )
            .unwrap()
            .with_subdomains(&[])
            .is_err()
        );
    }

    #[test]
    fn 非法模板在构造时拒绝() {
        assert!(
            UrlTemplateImageryProvider::new(
                "https://x/{unknown}/{z}",
                TilingScheme::WebMercator,
                5,
                256
            )
            .is_err()
        );
        let no_sub = UrlTemplateImageryProvider::new(
            "https://{s}.x/{z}/{x}/{y}",
            TilingScheme::WebMercator,
            5,
            256,
        )
        .unwrap();
        assert!(no_sub.url(xyz(1, 0, 0)).is_err(), "用 {{s}} 但没子域");
        assert!(
            UrlTemplateImageryProvider::new(
                "https://x/static.jpg",
                TilingScheme::WebMercator,
                5,
                256
            )
            .is_err(),
            "没有占位符"
        );
        assert!(
            UrlTemplateImageryProvider::new("https://x/{z", TilingScheme::WebMercator, 5, 256)
                .is_err(),
            "未闭合"
        );
    }

    #[test]
    fn 剖分不匹配与层级越界在展开时拒绝() {
        let p = arcgis_world_imagery();
        let geo = TileId::new(TilingScheme::Geographic, 2, 0, 0).unwrap();
        assert!(
            p.url(geo).is_err(),
            "Geographic id 不能喂给 Mercator provider"
        );
        let too_deep = xyz(20, 0, 0);
        assert!(p.url(too_deep).is_err());
        assert_eq!(p.tile_size(), 256);
        assert!(p.attribution().contains("Esri"));
    }

    #[test]
    fn arcgis预设生成可用url() {
        let p = arcgis_world_imagery();
        let url = p.url(xyz(2, 2, 3)).unwrap();
        assert_eq!(
            url,
            "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/2/0/2"
        );
        assert_eq!(p.tiling_scheme(), TilingScheme::WebMercator);
        assert_eq!(p.name(), "Esri World Imagery");
    }
}
