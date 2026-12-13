//! 剖分方式（Profile）。
//!
//! 对应 rocky `src/rocky/Profile.h`。
//!
//! # rocky 的设计
//!
//! rocky 的 `Profile` 是一个类，由四样东西定义：
//!
//! ```text
//! Profile(SRS srs, Box bounds, unsigned x_tiles_at_root,
//!         unsigned y_tiles_at_root, Box geodeticBounds, subprofiles)
//! ```
//!
//! 并提供 `tileExtent(lod, x, y)`、`levelOfDetailForHorizResolution`、
//! `rootKeys()` 等。核心思想是**「剖分方式」是一等公民，可以传参、可以比较**
//! ——而不是一个隐式的全局约定。
//!
//! # 本项目的取舍
//!
//! 只做两种剖分（Geographic / WebMercator），用枚举而非类层次。
//! 理由：
//!
//! - 整块枚举 `Copy`、可 `Hash`、可比较，能直接放进 `TileKey`；
//! - 枚举的 `match` 是编译期穷尽的，加一种剖分时编译器会指出所有
//!   需要处理的地方——类层次做不到这一点。
//!
//! # `x_tiles_at_root` / `y_tiles_at_root` 的语义（照抄 rocky）
//!
//! **第 0 层的瓦片数**。每深一层，两个方向都 ×2。
//!
//! - Geographic：`(2, 1)` —— 第 0 层是 2×1，`L6` 就是 128×64。
//! - WebMercator：`(1, 1)` —— 第 0 层 1×1，`z=6` 是 64×64。
//!
//! 这个「根层不是 1×1」的设计是 Geographic 与 XYZ 最大的差别，
//! v1 曾因为按 `1 << z` 校验而把合法坐标判成越界。

use crate::extent::GeoExtent;
use std::f64::consts::{FRAC_PI_2, PI};

/// 剖分方式。
///
/// `PartialEq`/`Hash` 都按**变体**比较——同一种剖分只有一个实例，
/// 不存在「参数不同但看起来相同」的情况。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default)]
pub enum Profile {
    /// 等距圆柱（Plate Carrée / EPSG:4326）。
    ///
    /// 根层 2×1，经度与纬度**线性**映射。瓦片是正方形角度块，
    /// 所以极区不会退化——这是它比 WebMercator 更适合极区的原因。
    #[default]
    Geographic,
    /// Web Mercator（EPSG:3857），即 OSM/Google/高德 的 XYZ 剖分。
    ///
    /// 根层 1×1，纬度经 `asinh(tan(φ))` 非线性映射，覆盖 `±85.0511°`。
    WebMercator,
}

/// Web Mercator 的纬度上限（弧度）。
///
/// `atan(sinh(π))` = 85.0511287798066°。超过它的区域在墨卡托投影里
/// 位于无穷远，所以 Web Mercator 剖分**不覆盖两极**。
///
/// # 数值必须精确
///
/// 早先写的是 `1.484_422_887_349_104_5`，比真值大 `6.58e-7` rad
/// （约 7 厘米）。影响虽小，但它是一个**没有任何理由写错**的常量，
/// 且会出现在极区瓦片的边界比较里。正确值：
/// `atan(sinh(π)) = 1.484_422_229_745_332_4`。
pub const MERCATOR_MAX_LAT: f64 = 1.484_422_229_745_332_4;

impl Profile {
    /// 第 `level` 层的瓦片数 `(x, y)`。
    ///
    /// `L0` 是 `(2,1)` 或 `(1,1)`，每层两个方向都翻倍。
    pub fn tiles_at(&self, level: u32) -> (u64, u64) {
        let (rx, ry) = self.root_tiles();
        let s = 1u64
            .checked_shl(level)
            .expect("level 超过 63，瓦片数溢出 u64");
        (rx * s, ry * s)
    }

    /// 第 0 层的瓦片数。
    pub fn root_tiles(&self) -> (u64, u64) {
        match self {
            Profile::Geographic => (2, 1),
            Profile::WebMercator => (1, 1),
        }
    }

    /// 剖分覆盖的经纬度范围（弧度）。
    ///
    /// Web Mercator 只覆盖 `±85.05°`，Geographic 覆盖全极。
    pub fn extent(&self) -> GeoExtent {
        match self {
            Profile::Geographic => GeoExtent::whole_earth(),
            Profile::WebMercator => GeoExtent::new(-PI, -MERCATOR_MAX_LAT, PI, MERCATOR_MAX_LAT),
        }
    }

    /// 某层某瓦片的经纬度矩形。
    ///
    /// # 行号方向
    ///
    /// **`y` 从南往北**（与 rocky / Cesium 一致）。
    /// 网络协议（XYZ）的 `y` 从北往南，换算只发生在**拼 URL 的边界**，
    /// 见 `crate::mercator::to_xyz_y`。
    ///
    /// `x` 或 `y` 越界时返回 `None`（不 panic，因为输入来自网络/用户）。
    pub fn tile_extent(&self, level: u32, x: u64, y: u64) -> Option<GeoExtent> {
        let (nx, ny) = self.tiles_at(level);
        if x >= nx || y >= ny {
            return None;
        }
        if matches!(self, Profile::WebMercator) {
            // 墨卡托的纬度是非线性的，要经逆投影。
            //
            // **行号方向必须翻转**：本项目的 `y` 从**南**往北，而
            // `mercator_y_to_lat` 的入参是「归一化 y，0 = 北」。
            // 直接传 `y / ny` 会把南北镜像（实测：南界算出 +79°）。
            //
            // 官方公式：`y_from_north = 1 - (本项目 y 占比)`。
            // 逐块看：第 `y` 块覆盖 `[1 - (y+1)/ny, 1 - y/ny]`（北起算），
            // 换算回南起算就是 `[y/ny, (y+1)/ny]`。
            let lon_w = -PI + TAU_OVER * (x as f64) / (nx as f64);
            let lon_e = -PI + TAU_OVER * ((x + 1) as f64) / (nx as f64);
            // **本项目的 `y` 从南往北，墨卡托的行号从北往南。**
            //
            // 先翻转：`y_nb = ny - 1 - y` 是这块在「北起算」体系里的行号。
            // 然后它覆盖「从北起算」的 `[y_nb/ny, (y_nb+1)/ny]`。
            //
            // 实测踩坑：不翻转时 `y=0`（最南）算出 `85°→79°`（最北），
            // 南北整体镜像；且 `south > north`，`from_raw` 的 clamp 兜不住。
            let y_nb = ny - 1 - y;
            let f_north_from_north = (y_nb as f64) / (ny as f64);
            let f_south_from_north = ((y_nb + 1) as f64) / (ny as f64);
            let lat_s = mercator_y_to_lat(f_south_from_north);
            let lat_n = mercator_y_to_lat(f_north_from_north);
            // 同 Geographic：瓦片相邻，东边界可以正好是 +180°，不能归一化。
            return Some(GeoExtent::from_raw(lon_w, lat_s, lon_e, lat_n));
        }
        // 等距圆柱：经纬度都是线性。
        let lon_w = -PI + TAU_OVER * (x as f64) / (nx as f64);
        let lon_e = -PI + TAU_OVER * ((x + 1) as f64) / (nx as f64);
        let lat_s = -FRAC_PI_2 + PI * (y as f64) / (ny as f64);
        let lat_n = -FRAC_PI_2 + PI * ((y + 1) as f64) / (ny as f64);
        // **不要用 `GeoExtent::new`**：它会把 `east=+180°` 归一化成
        // `-180°`，让最东一列看起来是「跨经线」——实测 `L2(7,0)` 因此
        // 算出 `x_max < x_min` 而失败。
        //
        // 瓦片是**相邻**的，不跨线。这里直接给定值，跳过归一化。
        Some(GeoExtent::from_raw(lon_w, lat_s, lon_e, lat_n))
    }

    /// 整体覆盖的经纬度范围。
    pub fn geodetic_extent(&self) -> GeoExtent {
        self.extent()
    }
}

const TAU_OVER: f64 = std::f64::consts::TAU;

/// 墨卡托归一化 y（**0 = 北，1 = 南**）→ 纬度（弧度）。
///
/// `φ = atan(sinh(π(1 - 2y)))`。这是 Web Mercator 的逆投影，
/// 与 Cesium `WebMercatorProjection.unproject` 一致。
///
/// # 方向（别弄反）
///
/// **0 是北（+85.05°）、1 是南（-85.05°）** —— 与 XYZ 瓦片的行号方向一致
/// （也是北起算）。实测：`y=0 → +85.05°`、`y=1 → -85.05°`。
///
/// 本项目的 `TileKey.y` 是**南起算**，两者差一次翻转，见
/// [`crate::mercator::to_xyz_y`]。
pub fn mercator_y_to_lat(y01: f64) -> f64 {
    let n = PI * (1.0 - 2.0 * y01);
    n.sinh().atan()
}

/// 纬度（弧度）→ 墨卡托归一化 y（**0 = 北，1 = 南**）。
///
/// `y = (1 - asinh(tan φ)/π) / 2`。实测：`+85° → 0.0016`、`-85° → 0.9984`。
pub fn lat_to_mercator_y(lat_rad: f64) -> f64 {
    let lat = lat_rad.clamp(-MERCATOR_MAX_LAT, MERCATOR_MAX_LAT);
    (1.0 - lat.tan().asinh() / PI) * 0.5
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mercator::to_xyz_y;

    /// **Geographic 的根层是 2×1，不是 1×1。**
    ///
    /// 这条守的是 v1 的「按 `1<<z` 校验坐标，把合法的 x=2048 判成越界」。
    /// 在 z=10 时 Geographic 有 2048 列，上限是 `2^(10+1)-1 = 2047`。
    #[test]
    fn geographic根层是2乘1() {
        let p = Profile::Geographic;
        assert_eq!(p.root_tiles(), (2, 1), "Geographic 第 0 层必须是 2×1");
        assert_eq!(p.tiles_at(0), (2, 1));
        assert_eq!(p.tiles_at(1), (4, 2));
        assert_eq!(p.tiles_at(6), (128, 64), "L6 应是 128×64");
        assert_eq!(p.tiles_at(10), (2048, 1024), "L10 应是 2048×1024");
        // 关键：L10 的合法 x 上限是 2047，而 1<<10 = 1024。
        assert!(p.tile_extent(10, 2047, 0).is_some(), "x=2047 必须合法");
        assert!(p.tile_extent(10, 2048, 0).is_none(), "x=2048 必须越界");
    }

    /// Web Mercator 的根层是 1×1。
    #[test]
    fn webmercator根层是1乘1() {
        let p = Profile::WebMercator;
        assert_eq!(p.root_tiles(), (1, 1));
        assert_eq!(p.tiles_at(6), (64, 64));
    }

    /// **瓦片矩形必须与剖分边界吻合**。
    ///
    /// 第一块瓦片的西边界 = -180°，最后一块的东边界 = +180°；
    /// 相邻两块必须首尾相接（不留缝、不重叠）。
    #[test]
    fn 瓦片矩形首尾相接() {
        for profile in [Profile::Geographic, Profile::WebMercator] {
            let (nx, ny) = profile.tiles_at(4);
            for x in 0..nx {
                let a = profile.tile_extent(4, x, 0).expect("合法");
                if x + 1 < nx {
                    let b = profile.tile_extent(4, x + 1, 0).expect("合法");
                    assert!(
                        (a.east().to_degrees() - b.west().to_degrees()).abs() < 1e-9,
                        "{profile:?} level4 第 {x} 块东界 {} 与第 {} 块西界 {} 不接",
                        a.east().to_degrees(),
                        x + 1,
                        b.west().to_degrees()
                    );
                }
            }
            // 南北方向同理。
            for y in 0..ny {
                let a = profile.tile_extent(4, 0, y).expect("合法");
                if y + 1 < ny {
                    let b = profile.tile_extent(4, 0, y + 1).expect("合法");
                    assert!(
                        (a.north().to_degrees() - b.south().to_degrees()).abs() < 1e-9,
                        "{profile:?} level4 第 {y} 块北界与第 {} 块南界不接",
                        y + 1
                    );
                }
            }
        }
    }

    /// Geographic 的最南一块覆盖到 -90°，最北覆盖到 +90°。
    #[test]
    fn geographic覆盖全极() {
        let p = Profile::Geographic;
        let (nx, ny) = p.tiles_at(3);
        let south = p.tile_extent(3, 0, 0).expect("合法");
        let north = p.tile_extent(3, nx - 1, ny - 1).expect("合法");
        assert!(
            (south.south().to_degrees() + 90.0).abs() < 1e-9,
            "最南应到 -90°，实际 {}",
            south.south().to_degrees()
        );
        assert!(
            (north.north().to_degrees() - 90.0).abs() < 1e-9,
            "最北应到 +90°，实际 {}",
            north.north().to_degrees()
        );
    }

    /// **`MERCATOR_MAX_LAT` 必须与 `atan(sinh(π))` 完全一致。**
    ///
    /// 早先写死了一个偏大 6.6e-7 rad 的值（约 7 厘米），没有任何理由。
    /// 这条测试用公式现算，杜绝手抄误差。
    #[test]
    fn 墨卡托纬度上限精确() {
        let exact = (std::f64::consts::PI).sinh().atan();
        assert_eq!(
            MERCATOR_MAX_LAT, exact,
            "MERCATOR_MAX_LAT 必须是 atan(sinh(π))={exact:?}，实际 {MERCATOR_MAX_LAT:?}"
        );
    }

    /// Web Mercator 覆盖到 ±85.0511°，不是 ±90°。
    #[test]
    fn webmercator覆盖到85度() {
        let p = Profile::WebMercator;
        let (nx, ny) = p.tiles_at(3);
        let south = p.tile_extent(3, 0, 0).expect("合法");
        let north = p.tile_extent(3, nx - 1, ny - 1).expect("合法");
        assert!(
            (south.south().to_degrees() + 85.051_128_779_806_6).abs() < 1e-6,
            "南界应为 -85.0511°，实际 {}",
            south.south().to_degrees()
        );
        assert!(
            (north.north().to_degrees() - 85.051_128_779_806_6).abs() < 1e-6,
            "北界应为 +85.0511°，实际 {}",
            north.north().to_degrees()
        );
    }

    /// 越界返回 `None` 而不是 panic（输入来自网络，不能崩）。
    #[test]
    fn 越界返回none() {
        let p = Profile::Geographic;
        assert!(p.tile_extent(0, 2, 0).is_none(), "L0 只有 2 列");
        assert!(p.tile_extent(0, 0, 1).is_none(), "L0 只有 1 行");
        assert!(p.tile_extent(0, u64::MAX, 0).is_none());
    }

    /// 墨卡托 y 往返一致。
    #[test]
    fn 墨卡托y往返() {
        for lat_d in [-85.0_f64, -45.0, 0.0, 30.0, 60.0, 85.0] {
            let lat = lat_d.to_radians();
            let y = lat_to_mercator_y(lat);
            let back = mercator_y_to_lat(y);
            assert!(
                (lat - back).abs() < 1e-12,
                "{lat_d}° 往返不一致：{lat} vs {back}"
            );
        }
    }

    /// **`y` 从南往北，转成 XYZ 后从北往南** —— 这是 v1 踩过的翻转坑。
    #[test]
    fn 行号南北翻转正确() {
        let p = Profile::Geographic;
        let (_, ny) = p.tiles_at(6);
        // 第 0 行（最南）转成 XYZ 之后应是最大行号。
        assert_eq!(to_xyz_y(6, 0), Some(ny - 1), "最南一行应映射到 XYZ 最大 y");
        // 最后一行（最北）转成 XYZ 之后应是 0。
        assert_eq!(to_xyz_y(6, ny - 1), Some(0), "最北一行应映射到 XYZ 的 y=0");
    }
}
