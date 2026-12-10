//! 瓦片坐标与剖分方案。
//!
//! # 为什么单独一层
//!
//! 流式加载的第一道 bug 几乎都出在**坐标约定**：y 轴朝南还是朝北、
//! level 0 有几个瓦片、Web Mercator 的纬度上限是多少。这些错误不会崩溃，
//! 只会让瓦片「整体错位一格」或「两极缺一块」，且随层级变化，极难定位。
//!
//! 所以把剖分规则写死在这里，并且**用测试钉住**，上层只调 API。
//!
//! # 与 CesiumJS 1.146 对齐的地方
//!
//! - [`TilingScheme::Geographic`] 的 level 0 是 **2×1** 个瓦片（东西半球各一个），
//!   [`TilingScheme::WebMercator`] 的 level 0 是 **1×1**。这个差异来自
//!   Cesium `GeographicTilingScheme` 的默认 `numberOfLevelZeroTilesX = 2`。
//!   统一按 1×1 处理会让 Geographic 方案的经度整体偏 180°。
//! - 瓦片 `y` **从南向北递增**（`y=0` 在最南行）。Cesium 的
//!   `TilingScheme.positionToTileXY` 就是这个方向；而常见的 XYZ / TMS
//!   HTTP 瓦片服务 `y=0` 在**北**行。[`TileId::xyz_y`] 负责这个翻转，
//!   转换只在 provider 层发生，内核不做隐式翻转。
//! - Web Mercator 的纬度上限为 ±85.0511287798°，超出部分被裁剪。
//!   这不是「偷懒」，而是墨卡托投影在极点发散；Cesium 同样如此。
//!
//! # 为什么 `TileId` 自带 scheme
//!
//! 同一个 `(level=2, x=1, y=1)` 在两种剖分下对应完全不同的地理范围。
//! 若坐标不带 scheme，调用方迟早会把 WebMercator 的 id 传给 Geographic 的
//! provider——编译能过、画面错半个地球。把 scheme 放进 id 让这种混用
//! 在类型层面就无法静默发生。

use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI, TAU};

use crate::StreamingError;

/// Web Mercator 的纬度上限（弧度），约 85.0511287798°。
///
/// 推导：`φ_max = atan(sinh(π))`。墨卡托的 y 坐标在纬度趋于 ±90° 时发散，
/// 把正方形世界地图裁剪到 `[-π, π] × [-π, π]` 即得到这个纬度。
/// 这里写成字面量是因为 `atan` / `sinh` 不是 `const fn`，但推导与测试都在。
pub const WEB_MERCATOR_MAX_LATITUDE: f64 = 1.484_422_229_745_332_4;

/// 支持的最大层级。
///
/// 24 级时每行列数是 2²⁴ ≈ 1677 万，赤道分辨率约 2.4 米。
/// 再往上对地理影像已无意义，且 `u32` 行列号会在 32 级溢出。
/// 显式设上限让「层级失控」变成可诊断的错误，而不是静默的坐标回绕。
pub const MAX_LEVEL: u32 = 24;

/// 瓦片剖分方案。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum TilingScheme {
    /// 等距圆柱（经纬度线性剖分），level 0 为 2×1。
    Geographic,
    /// Web Mercator，level 0 为 1×1，纬度裁剪到 ±[`WEB_MERCATOR_MAX_LATITUDE`]。
    WebMercator,
}

impl TilingScheme {
    /// 该层级下 `(列数, 行数)`，用 `u64` 避免高位溢出。
    pub fn tiles_at_level(self, level: u32) -> Result<(u64, u64), StreamingError> {
        if level > MAX_LEVEL {
            return Err(StreamingError::LevelTooHigh {
                level,
                max: MAX_LEVEL,
            });
        }
        let n = 1u64 << level;
        match self {
            Self::Geographic => Ok((n * 2, n)),
            Self::WebMercator => Ok((n, n)),
        }
    }

    /// 该方案覆盖的最大纬度（弧度）。
    pub fn max_latitude(self) -> f64 {
        match self {
            Self::Geographic => FRAC_PI_2,
            Self::WebMercator => WEB_MERCATOR_MAX_LATITUDE,
        }
    }

    /// level 0 的全部根瓦片。
    ///
    /// Geographic 方案返回 2 个，这是最容易漏掉的一点。
    pub fn roots(self) -> Result<Vec<TileId>, StreamingError> {
        let (nx, ny) = self.tiles_at_level(0)?;
        let mut out = Vec::with_capacity((nx * ny) as usize);
        for y in 0..ny {
            for x in 0..nx {
                out.push(TileId::new(self, 0, x as u32, y as u32)?);
            }
        }
        Ok(out)
    }

    /// 人类可读名称。
    pub fn label(self) -> &'static str {
        match self {
            Self::Geographic => "geographic",
            Self::WebMercator => "web-mercator",
        }
    }
}

/// 一个瓦片坐标。
///
/// 自带 [`TilingScheme`]，因此不可能把两种剖分的 id 混用。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TileId {
    /// 剖分方案。
    pub scheme: TilingScheme,
    /// 层级，0 为根。
    pub level: u32,
    /// 列号，从西向东。
    pub x: u32,
    /// 行号，**从南向北**。
    pub y: u32,
}

impl TileId {
    /// 创建并校验坐标在该层合法范围内。
    pub fn new(scheme: TilingScheme, level: u32, x: u32, y: u32) -> Result<Self, StreamingError> {
        let (nx, ny) = scheme.tiles_at_level(level)?;
        if u64::from(x) >= nx {
            return Err(StreamingError::TileOutOfRange {
                what: "x",
                value: x,
                limit: nx,
            });
        }
        if u64::from(y) >= ny {
            return Err(StreamingError::TileOutOfRange {
                what: "y",
                value: y,
                limit: ny,
            });
        }
        Ok(Self {
            scheme,
            level,
            x,
            y,
        })
    }

    /// 父瓦片。根瓦片返回 `None`。
    pub fn parent(self) -> Option<Self> {
        if self.level == 0 {
            return None;
        }
        // 除 2 之后必然仍在上一层合法范围内，构造不会失败。
        Some(Self {
            scheme: self.scheme,
            level: self.level - 1,
            x: self.x / 2,
            y: self.y / 2,
        })
    }

    /// 四个子瓦片（四叉树剖分）。
    ///
    /// 到达 [`MAX_LEVEL`] 时返回错误，而不是静默停止细分——
    /// 静默停止会让上层以为「没有更多瓦片了」，画面糊掉却查不出原因。
    pub fn children(self) -> Result<Vec<Self>, StreamingError> {
        let level = self.level + 1;
        // 先校验层级，避免构造时逐条报错
        self.scheme.tiles_at_level(level)?;
        let mut out = Vec::with_capacity(4);
        for dy in 0..=1 {
            for dx in 0..=1 {
                out.push(Self::new(
                    self.scheme,
                    level,
                    self.x * 2 + dx,
                    self.y * 2 + dy,
                )?);
            }
        }
        Ok(out)
    }

    /// 该瓦片覆盖的经纬度矩形（弧度）。
    pub fn rect(self) -> Result<TileRect, StreamingError> {
        let (nx, ny) = self.scheme.tiles_at_level(self.level)?;
        let dlon = TAU / nx as f64;
        let west = -PI + self.x as f64 * dlon;
        let east = west + dlon;

        let (south, north) = match self.scheme {
            TilingScheme::Geographic => {
                let dlat = PI / ny as f64;
                let south = -FRAC_PI_2 + self.y as f64 * dlat;
                (south, south + dlat)
            }
            TilingScheme::WebMercator => {
                // 墨卡托 y ∈ [-π, π]，线性等分；再反投影回纬度。
                let dmerc = TAU / ny as f64;
                let m_south = -PI + self.y as f64 * dmerc;
                (
                    latitude_from_mercator_y(m_south),
                    latitude_from_mercator_y(m_south + dmerc),
                )
            }
        };
        Ok(TileRect {
            west,
            south,
            east,
            north,
        })
    }

    /// 转换成常见 XYZ / TMS HTTP 服务的行号（`y=0` 在北）。
    ///
    /// 这是**唯一**允许发生 y 翻转的地方。内核里所有 y 都是「南→北」。
    pub fn xyz_y(self) -> Result<u32, StreamingError> {
        let (_, ny) = self.scheme.tiles_at_level(self.level)?;
        Ok((ny - 1 - u64::from(self.y)) as u32)
    }

    /// 稳定的缓存键 / 相对路径，形如 `geographic/L3/X2/Y1`。
    pub fn to_path(self) -> String {
        format!(
            "{}/L{}/X{}/Y{}",
            self.scheme.label(),
            self.level,
            self.x,
            self.y
        )
    }
}

/// 经纬度矩形，单位为弧度。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TileRect {
    /// 西边界经度。
    pub west: f64,
    /// 南边界纬度。
    pub south: f64,
    /// 东边界经度。
    pub east: f64,
    /// 北边界纬度。
    pub north: f64,
}

impl TileRect {
    /// 经度跨度。
    pub fn width(self) -> f64 {
        self.east - self.west
    }

    /// 纬度跨度。
    pub fn height(self) -> f64 {
        self.north - self.south
    }

    /// 中心点 `(经度, 纬度)`。
    pub fn center(self) -> (f64, f64) {
        (
            (self.west + self.east) * 0.5,
            (self.south + self.north) * 0.5,
        )
    }

    /// 是否包含某点（含边界）。
    pub fn contains(self, lon: f64, lat: f64) -> bool {
        lon >= self.west && lon <= self.east && lat >= self.south && lat <= self.north
    }
}

/// 由经纬度定位瓦片（对齐 Cesium `positionToTileXY` 的行为）。
///
/// - 经度超出 `[-π, π]` 时按周期回绕（跨 180° 经线是正常情况）。
/// - 纬度超出方案覆盖范围时**裁剪**到边界，而不是报错。
///   相机在极区时这是常态；报错会让整幅底图消失。
pub fn tile_at(
    scheme: TilingScheme,
    lon: f64,
    lat: f64,
    level: u32,
) -> Result<TileId, StreamingError> {
    if !lon.is_finite() || !lat.is_finite() {
        return Err(StreamingError::NonFiniteCoordinate { lon, lat });
    }
    let (nx, ny) = scheme.tiles_at_level(level)?;

    // 经度回绕到 [-π, π)
    let mut lon_wrapped = lon.rem_euclid(TAU);
    if lon_wrapped >= PI {
        lon_wrapped -= TAU;
    }
    let u = (lon_wrapped + PI) / TAU;
    let x = ((u * nx as f64).floor() as u64).min(nx - 1);

    let max_lat = scheme.max_latitude();
    let lat_clamped = lat.clamp(-max_lat, max_lat);
    let v = match scheme {
        TilingScheme::Geographic => (lat_clamped + FRAC_PI_2) / PI,
        TilingScheme::WebMercator => (mercator_y(lat_clamped) + PI) / TAU,
    };
    let y = ((v * ny as f64).floor() as u64).min(ny - 1);

    TileId::new(scheme, level, x as u32, y as u32)
}

/// 纬度 → 墨卡托 y（`y = ln(tan(π/4 + φ/2))`）。
fn mercator_y(lat: f64) -> f64 {
    (FRAC_PI_4 + lat * 0.5).tan().ln()
}

/// 墨卡托 y → 纬度（`φ = 2·atan(e^y) − π/2`）。
fn latitude_from_mercator_y(y: f64) -> f64 {
    2.0 * y.exp().atan() - FRAC_PI_2
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn 墨卡托极限纬度推导正确() {
        // φ_max = atan(sinh(π))
        let derived = PI.sinh().atan();
        assert!((derived - WEB_MERCATOR_MAX_LATITUDE).abs() < 1e-12);
        // 且对应墨卡托 y = π
        assert!((mercator_y(WEB_MERCATOR_MAX_LATITUDE) - PI).abs() < 1e-12);
    }

    #[test]
    fn 墨卡托正反变换互逆() {
        for deg in [-80.0_f64, -45.0, -10.0, 0.0, 10.0, 45.0, 80.0] {
            let lat = deg.to_radians();
            let back = latitude_from_mercator_y(mercator_y(lat));
            assert!((back - lat).abs() < 1e-12, "{deg}° 往返误差 {}", back - lat);
        }
        assert!(mercator_y(0.0).abs() < 1e-15);
    }

    #[test]
    fn level0根瓦片数量符合cesium() {
        // Geographic 是 2×1，WebMercator 是 1×1 —— 最易漏的差异
        assert_eq!(TilingScheme::Geographic.roots().unwrap().len(), 2);
        assert_eq!(TilingScheme::WebMercator.roots().unwrap().len(), 1);
    }

    #[test]
    fn 每层行列数按四叉树增长() {
        assert_eq!(TilingScheme::Geographic.tiles_at_level(0).unwrap(), (2, 1));
        assert_eq!(TilingScheme::Geographic.tiles_at_level(3).unwrap(), (16, 8));
        assert_eq!(TilingScheme::WebMercator.tiles_at_level(0).unwrap(), (1, 1));
        assert_eq!(TilingScheme::WebMercator.tiles_at_level(3).unwrap(), (8, 8));
    }

    #[test]
    fn 超最大层级报错而不是回绕() {
        assert!(
            TilingScheme::Geographic
                .tiles_at_level(MAX_LEVEL + 1)
                .is_err()
        );
        assert!(matches!(
            TilingScheme::WebMercator.tiles_at_level(40),
            Err(StreamingError::LevelTooHigh { .. })
        ));
    }

    #[test]
    fn 越界坐标被拒绝() {
        assert!(TileId::new(TilingScheme::Geographic, 3, 16, 0).is_err());
        assert!(TileId::new(TilingScheme::Geographic, 3, 0, 8).is_err());
        assert!(TileId::new(TilingScheme::Geographic, 3, 15, 7).is_ok());
    }

    #[test]
    fn geographic根瓦片拼起来正好覆盖全球() {
        let roots = TilingScheme::Geographic.roots().unwrap();
        let a = roots[0].rect().unwrap();
        let b = roots[1].rect().unwrap();
        assert!((a.west + PI).abs() < 1e-15);
        assert!(a.east.abs() < 1e-15, "0° 经线应是两半球的接缝");
        assert!((b.west).abs() < 1e-15);
        assert!((b.east - PI).abs() < 1e-15);
        assert!((a.south + FRAC_PI_2).abs() < 1e-15);
        assert!((a.north - FRAC_PI_2).abs() < 1e-15);
        assert!((a.width() + b.width() - TAU).abs() < 1e-15);
    }

    #[test]
    fn webmercator纬度被裁剪到极限() {
        let root = TilingScheme::WebMercator.roots().unwrap()[0];
        let r = root.rect().unwrap();
        assert!((r.south + WEB_MERCATOR_MAX_LATITUDE).abs() < 1e-9);
        assert!((r.north - WEB_MERCATOR_MAX_LATITUDE).abs() < 1e-9);
        assert!((r.west + PI).abs() < 1e-15);
        assert!((r.east - PI).abs() < 1e-15);
    }

    #[test]
    fn 子瓦片覆盖父瓦片且无重叠() {
        let parent = TileId::new(TilingScheme::WebMercator, 2, 1, 1).unwrap();
        let pr = parent.rect().unwrap();
        let children = parent.children().unwrap();
        assert_eq!(children.len(), 4);
        let mut area = 0.0;
        for c in &children {
            let cr = c.rect().unwrap();
            area += cr.width() * cr.height();
            assert!(pr.contains(cr.center().0, cr.center().1));
            assert_eq!(c.parent(), Some(parent));
        }
        assert!((area - pr.width() * pr.height()).abs() < 1e-12);
    }

    #[test]
    fn 根瓦片没有父且最大层不能再分() {
        let root = TilingScheme::WebMercator.roots().unwrap()[0];
        assert_eq!(root.parent(), None);
        let deepest = TileId::new(TilingScheme::WebMercator, MAX_LEVEL, 0, 0).unwrap();
        assert!(deepest.children().is_err());
    }

    #[test]
    fn 经纬度定位与矩形自洽() {
        for scheme in [TilingScheme::Geographic, TilingScheme::WebMercator] {
            for level in [0, 1, 3, 8] {
                let (nx, ny) = scheme.tiles_at_level(level).unwrap();
                for (x, y) in [(0, 0), (nx / 2, ny / 2), (nx - 1, ny - 1)] {
                    let id = TileId::new(scheme, level, x as u32, y as u32).unwrap();
                    let (lon, lat) = id.rect().unwrap().center();
                    let back = tile_at(scheme, lon, lat, level).unwrap();
                    assert_eq!(back, id, "{scheme:?} L{level} ({x},{y}) 中心点未落回本瓦片");
                }
            }
        }
    }

    #[test]
    fn 极区纬度裁剪不报错() {
        // 相机在北极上方是常态，裁剪后应落到最北一行
        let t = tile_at(TilingScheme::WebMercator, 0.0, FRAC_PI_2, 3).unwrap();
        let (_, ny) = TilingScheme::WebMercator.tiles_at_level(3).unwrap();
        assert_eq!(u64::from(t.y), ny - 1);
        let south = tile_at(TilingScheme::WebMercator, 0.0, -FRAC_PI_2, 3).unwrap();
        assert_eq!(south.y, 0);
    }

    #[test]
    fn 经度跨180度回绕() {
        let a = tile_at(TilingScheme::Geographic, PI + 0.01, 0.0, 2).unwrap();
        let b = tile_at(TilingScheme::Geographic, -PI + 0.01, 0.0, 2).unwrap();
        assert_eq!(a.x, b.x, "±180° 应落在同一列");
    }

    #[test]
    fn 非有限坐标被拒绝() {
        assert!(tile_at(TilingScheme::Geographic, f64::NAN, 0.0, 2).is_err());
        assert!(tile_at(TilingScheme::Geographic, 0.0, f64::INFINITY, 2).is_err());
    }

    #[test]
    fn xyz行号是内核行号的翻转() {
        let t = TileId::new(TilingScheme::WebMercator, 3, 2, 1).unwrap();
        let (_, ny) = TilingScheme::WebMercator.tiles_at_level(3).unwrap();
        assert_eq!(u64::from(t.xyz_y().unwrap()), ny - 1 - u64::from(t.y));
        // 最北一行对应 XYZ 的 y=0
        let north = TileId::new(TilingScheme::WebMercator, 3, 2, (ny - 1) as u32).unwrap();
        assert_eq!(north.xyz_y().unwrap(), 0);
    }

    #[test]
    fn 路径键包含方案且稳定() {
        let a = TileId::new(TilingScheme::Geographic, 3, 2, 1).unwrap();
        let b = TileId::new(TilingScheme::WebMercator, 3, 2, 1).unwrap();
        assert_ne!(a.to_path(), b.to_path(), "不同方案不能共用缓存键");
        assert!(a.to_path().contains("geographic/L3/X2/Y1"));
    }
}
