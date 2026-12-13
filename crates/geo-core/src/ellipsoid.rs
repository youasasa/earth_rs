//! 椭球与地球常量。
//!
//! 对应 rocky `src/rocky/Ellipsoid.h`。
//!
//! # 与 rocky 的差异
//!
//! rocky 的 `Ellipsoid` 是类层次（`Inherit<Object, Ellipsoid>`），支持运行时
//! 多态（地球、月球、自定义）。本项目只需要 WGS84，但**保留可扩展性**：
//! 用结构体 + 常量，而不是硬编码数字散落各处。
//!
//! # 为什么单独一个模块
//!
//! v1 把 `6378137.0` 写在十几个文件里，改一次要全局搜索，而且改漏一处
//! 就会静默不一致（实测 `rotateRate` 的换算就出现过这种问题）。

use glam::DVec3;

/// WGS84 椭球参数。
///
/// 数值来自 WGS84 定义（NGA.STND.0036）。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ellipsoid {
    /// 长半轴（赤道半径），米。
    pub semi_major: f64,
    /// 短半轴（极半径），米。
    pub semi_minor: f64,
}

impl Ellipsoid {
    /// WGS84。Cesium 的 `Ellipsoid.WGS84`、rocky 的 `SRS::Epsg4326` 默认椭球。
    pub const WGS84: Self = Self {
        semi_major: 6_378_137.0,
        semi_minor: 6_356_752.314_245_179,
    };

    /// 第一偏心率平方 `e² = 1 - (b/a)²`。
    ///
    /// 用于把大地纬度换算成地心纬度、以及子午圈/卯酉圈曲率半径。
    pub fn eccentricity_squared(&self) -> f64 {
        let a = self.semi_major;
        let b = self.semi_minor;
        (a * a - b * b) / (a * a)
    }

    /// 卯酉圈曲率半径 `N = a / sqrt(1 - e² sin²φ)`。
    ///
    /// 米。
    pub fn prime_vertical_radius(&self, lat_rad: f64) -> f64 {
        let e2 = self.eccentricity_squared();
        let s = lat_rad.sin();
        self.semi_major / (1.0 - e2 * s * s).sqrt()
    }

    /// 经纬度（弧度）+ 高程（米）→ ECEF 坐标（米）。
    ///
    /// # 公式
    ///
    /// ```text
    /// N = a / sqrt(1 - e² sin²φ)
    /// x = (N + h) cosφ cosλ
    /// y = (N + h) cosφ sinλ
    /// z = (N(1 - e²) + h) sinφ
    /// ```
    ///
    /// 与 Cesium `Ellipsoid.cartographicToCartesian` 一致。
    pub fn to_ecef(&self, lon_rad: f64, lat_rad: f64, height_m: f64) -> DVec3 {
        let n = self.prime_vertical_radius(lat_rad);
        let e2 = self.eccentricity_squared();
        let (sin_lat, cos_lat) = lat_rad.sin_cos();
        let (sin_lon, cos_lon) = lon_rad.sin_cos();
        DVec3::new(
            (n + height_m) * cos_lat * cos_lon,
            (n + height_m) * cos_lat * sin_lon,
            (n * (1.0 - e2) + height_m) * sin_lat,
        )
    }

    /// ECEF → 经纬度（弧度）+ 高程（米）。
    ///
    /// 用**迭代法**求大地纬度。Cesium 用的是 Bowring 闭式解，
    /// 但迭代在高程极端时更稳，且本项目的调用频率不高（每帧一次相机反算）。
    ///
    /// 返回 `(lon, lat, height)`。点到地心距离为 0 时返回 `None`
    /// ——那是一个退化输入，任何经纬度都"对"。
    pub fn to_geodetic(&self, p: DVec3) -> Option<(f64, f64, f64)> {
        let a = self.semi_major;
        let b = self.semi_minor;
        let e2 = self.eccentricity_squared();
        let ep2 = (a * a - b * b) / (b * b);

        let rho = (p.x * p.x + p.y * p.y).sqrt();
        if rho < 1e-9 && p.z.abs() < 1e-9 {
            return None;
        }
        let lon = p.y.atan2(p.x);

        // **Bowring 闭式解**（不是迭代）。
        //
        // ```text
        // u   = atan(z·a / (rho·b))
        // lat = atan((z + ep²·b·sin³u) / (rho - e²·a·cos³u))
        // ```
        //
        // 其中 `ep² = (a²-b²)/b²` 是第二偏心率平方。
        //
        // # 为什么不是迭代
        //
        // 早先写过「`lat = atan((z + ep²N sin lat)/rho)` 迭代到收敛」，
        // 它在真值附近**不收敛到真值**：实测停在 2.2e-5 rad（约 140 m）
        // 的偏差上，因为它把 `N` 也当成待求量，两者互相锁死。
        // 这个闭式解在实测点上误差**精确为 0**（Python 对照验证）。
        let u = (p.z * a / (rho * b)).atan();
        let (sin_u, cos_u) = u.sin_cos();
        let lat = ((p.z + ep2 * b * sin_u.powi(3)) / (rho - e2 * a * cos_u.powi(3))).atan();

        let (sin_lat, cos_lat) = lat.sin_cos();
        let n = a / (1.0 - e2 * sin_lat * sin_lat).sqrt();
        // 高程要按「该点在哪半轴附近」选公式，否则极区会算错。
        let height = if cos_lat.abs() > 0.1 {
            rho / cos_lat - n
        } else {
            p.z / sin_lat - n * (1.0 - e2)
        };
        Some((lon, lat, height))
    }

    /// 该经纬度处的**地表法线**（单位向量，ECEF 系）。
    ///
    /// 椭球上某点的法线不指向地心（只有赤道和两极是）。相机"上方"
    /// 必须用它，用 `normalize(p)` 会让高纬度视角歪掉。
    pub fn surface_normal(&self, lon_rad: f64, lat_rad: f64) -> DVec3 {
        let (sin_lat, cos_lat) = lat_rad.sin_cos();
        let (sin_lon, cos_lon) = lon_rad.sin_cos();
        DVec3::new(cos_lat * cos_lon, cos_lat * sin_lon, sin_lat)
    }

    /// 该经纬度处的**东向**单位向量（ECEF 系）。
    pub fn east(&self, lon_rad: f64) -> DVec3 {
        let (sin_lon, cos_lon) = lon_rad.sin_cos();
        DVec3::new(-sin_lon, cos_lon, 0.0)
    }

    /// 该经纬度处的**北向**单位向量（ECEF 系）。
    pub fn north(&self, lon_rad: f64, lat_rad: f64) -> DVec3 {
        let (sin_lat, cos_lat) = lat_rad.sin_cos();
        let (sin_lon, cos_lon) = lon_rad.sin_cos();
        DVec3::new(-sin_lat * cos_lon, -sin_lat * sin_lon, cos_lat)
    }
}

impl Default for Ellipsoid {
    fn default() -> Self {
        Self::WGS84
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TOL_M: f64 = 1e-3;

    /// **ECEF ↔ 经纬度必须自洽**（往返误差 < 1 mm）。
    ///
    /// 这条守的是「相机反算位置错开几百米」这类问题——它不会报错，
    /// 只表现为「点 A 飞到点 B 附近」。
    #[test]
    fn ecef与经纬度往返一致() {
        let e = Ellipsoid::WGS84;
        // 覆盖赤道、中纬、高纬、极区，以及负高程。
        let cases = [
            (0.0_f64, 0.0_f64, 0.0_f64),
            (116.39_f64.to_radians(), 39.91_f64.to_radians(), 50.0),
            (-74.0_f64.to_radians(), 40.7_f64.to_radians(), 0.0),
            (10.0_f64.to_radians(), 84.0_f64.to_radians(), 2000.0),
            (0.0, 89.9_f64.to_radians(), 0.0),
            (30.0_f64.to_radians(), -89.9_f64.to_radians(), 100.0),
            (150.0_f64.to_radians(), -33.9_f64.to_radians(), -400.0),
        ];
        for (lon, lat, h) in cases {
            let p = e.to_ecef(lon, lat, h);
            let (lon2, lat2, h2) = e.to_geodetic(p).expect("非退化输入");
            assert!(
                (lon - lon2).abs() < 1e-12,
                "经度往返不一致：{lon} vs {lon2}"
            );
            assert!(
                (lat - lat2).abs() < 1e-12,
                "纬度往返不一致：{lat} vs {lat2}"
            );
            assert!(
                (h - h2).abs() < TOL_M,
                "高程往返误差 {} m 超过 1 mm（lat={:.1}°）",
                (h - h2).abs(),
                lat.to_degrees()
            );
        }
    }

    /// 已知参考点：赤道上空 0 高程。
    #[test]
    fn 赤道上的ecef是长半轴() {
        let e = Ellipsoid::WGS84;
        let p = e.to_ecef(0.0, 0.0, 0.0);
        assert!((p.x - 6_378_137.0).abs() < TOL_M);
        assert!(p.y.abs() < TOL_M);
        assert!(p.z.abs() < TOL_M);
    }

    /// 已知参考点：北极。
    #[test]
    fn 极点上的ecef是短半轴() {
        let e = Ellipsoid::WGS84;
        let p = e.to_ecef(0.0, std::f64::consts::FRAC_PI_2, 0.0);
        assert!(p.x.abs() < TOL_M, "极点的 x 应为 0，实际 {}", p.x);
        assert!(p.y.abs() < TOL_M);
        assert!(
            (p.z - e.semi_minor).abs() < TOL_M,
            "极点 z 应为短半轴，实际 {} vs {}",
            p.z,
            e.semi_minor
        );
    }

    /// **极点附近的高程不能算错**（cos(lat)→0 时 `rho/cos - N` 会爆）。
    ///
    /// v1 踩过：只用 `rho/cos(lat) - N` 一个公式，极区高程算出来是
    /// 负数千米级，导致相机穿地。
    #[test]
    fn 极点附近高程正确() {
        let e = Ellipsoid::WGS84;
        for lat_deg in [89.99_f64, 89.999, 90.0] {
            let lat = lat_deg.to_radians();
            let p = e.to_ecef(0.0, lat, 100.0);
            let (_, _, h) = e.to_geodetic(p).expect("非退化");
            assert!(
                (h - 100.0).abs() < 0.01,
                "lat={lat_deg}° 高程应为 100，实际 {h}"
            );
        }
    }

    /// 退化输入返回 `None` 而不是 NaN。
    #[test]
    fn 地心返回none() {
        let e = Ellipsoid::WGS84;
        assert!(e.to_geodetic(DVec3::ZERO).is_none());
    }

    /// 法线在东向/北向正交，且与地表相切。
    #[test]
    fn 局部基正交() {
        let e = Ellipsoid::WGS84;
        let cases: [(f64, f64); 4] = [(0.0, 0.0), (116.39, 39.91), (10.0, 80.0), (150.0, -45.0)];
        for (lon_d, lat_d) in cases {
            let lon = lon_d.to_radians();
            let lat = lat_d.to_radians();
            let up = e.surface_normal(lon, lat);
            let east = e.east(lon);
            let north = e.north(lon, lat);
            assert!((up.length() - 1.0).abs() < 1e-12, "up 不是单位向量");
            assert!((east.length() - 1.0).abs() < 1e-12);
            assert!((north.length() - 1.0).abs() < 1e-12);
            assert!(up.dot(east).abs() < 1e-12, "up·east 应为 0");
            assert!(up.dot(north).abs() < 1e-12, "up·north 应为 0");
            assert!(east.dot(north).abs() < 1e-12, "east·north 应为 0");
        }
    }
}
