//! WGS84 椭球、经纬高 ↔ 地心地固、ENU 局部框架、射线求交。
//!
//! # 关键点的取舍
//!
//! **这里全部用 f64。** 理由不是“精度洁癖”，而是地心反算在极区和高海拔
//! 对输入扰动极其敏感：f32 的 1e-7 相对误差，在 6.4e6 米上就是 0.6 米的高程误差。
//! 一旦这里用 f32，后面再怎么补救都没用。
//!
//! # 与 CesiumJS 的对应关系
//!
//! | 本模块 | CesiumJS 1.146 |
//! |---|---|
//! | [`Cartographic`] | `Cartographic` |
//! | [`Ellipsoid::to_cartesian`] | `Ellipsoid.prototype.cartographicToCartesian` |
//! | [`Ellipsoid::from_cartesian`] | `Ellipsoid.prototype.cartesianToCartographic` |
//! | [`Ellipsoid::east_north_up`] | `Transforms.eastNorthUpToFixedFrame` |
//!
//! # 一个容易踩的坑
//!
//! `cartesianToCartographic` 在 CesiumJS 里，对**地心附近的点**会返回
//! `undefined`（而不是抛错），因为那里经纬度无定义。我们必须同样显式
//! 返回 [`Option`]，而不是给个看似合理的假值。

use glam::{DMat3, DMat4, DVec3};

use crate::MathError;

use earth_core::conventions::ellipsoid as wgs84;

/// 地理坐标：经度、纬度（弧度）与椭球高（米）。
///
/// 字段顺序刻意与 CesiumJS 保持一致（longitude, latitude, height），
/// 减少对照源码时的认知负担。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Cartographic {
    /// 经度，弧度，范围 `[-π, π]`。
    pub longitude: f64,
    /// 纬度，弧度，范围 `[-π/2, π/2]`。
    pub latitude: f64,
    /// 椭球高，米。可为负（低于椭球面）。
    pub height: f64,
}

impl Cartographic {
    /// 以**度数**构造。这是给用户代码用的便捷入口。
    ///
    /// 经度会被规范到 `[-π, π]`，纬度超出 `[-90, 90]` 会返回错误
    /// （而不是默默 clamp，因为静默修正会掩盖上游数据错误）。
    pub fn from_degrees(
        longitude_deg: f64,
        latitude_deg: f64,
        height: f64,
    ) -> Result<Self, MathError> {
        for (what, v) in [
            ("longitude", longitude_deg),
            ("latitude", latitude_deg),
            ("height", height),
        ] {
            if !v.is_finite() {
                return Err(MathError::NotFinite { what });
            }
        }
        if !(-90.0..=90.0).contains(&latitude_deg) {
            return Err(MathError::OutOfDomain {
                what: "latitude_degrees",
                value: latitude_deg,
            });
        }
        Ok(Self {
            longitude: normalize_longitude(longitude_deg.to_radians()),
            latitude: latitude_deg.to_radians(),
            height,
        })
    }

    /// 以**弧度**构造。
    ///
    /// 同样校验范围，不做静默 clamp。
    pub fn from_radians(longitude: f64, latitude: f64, height: f64) -> Result<Self, MathError> {
        for (what, v) in [
            ("longitude", longitude),
            ("latitude", latitude),
            ("height", height),
        ] {
            if !v.is_finite() {
                return Err(MathError::NotFinite { what });
            }
        }
        let half_pi = std::f64::consts::FRAC_PI_2;
        if !(-half_pi..=half_pi).contains(&latitude) {
            return Err(MathError::OutOfDomain {
                what: "latitude_radians",
                value: latitude,
            });
        }
        Ok(Self {
            longitude: normalize_longitude(longitude),
            latitude,
            height,
        })
    }

    /// 经度转度数。
    pub fn longitude_degrees(self) -> f64 {
        self.longitude.to_degrees()
    }

    /// 纬度转度数。
    pub fn latitude_degrees(self) -> f64 {
        self.latitude.to_degrees()
    }

    /// 是否为合法椭球高（排除 NaN 与荒谬值）。
    ///
    /// CesiumJS 的 `isValidHeight` 上界是 `Number.MAX_VALUE`，
    /// 这里收紧到 ±1e8 米（十万公里），因为更大范围在业务上没有意义，
    /// 而且能在早期抓到单位错误（有人把毫米当米传）。
    pub fn has_sane_height(self) -> bool {
        self.height.is_finite() && self.height.abs() < 1e8
    }
}

/// 把经度规范到 `[-π, π]`。
///
/// 用 `rem_euclid` 而不是简单取模，避免负数经度落到错误区间。
fn normalize_longitude(lon: f64) -> f64 {
    let two_pi = std::f64::consts::TAU;
    let mut r = (lon + std::f64::consts::PI).rem_euclid(two_pi) - std::f64::consts::PI;
    // rem_euclid 在恰好 -π 时可能给出接近 +π 的值，统一到闭区间端点
    if r <= -std::f64::consts::PI {
        r += two_pi;
    }
    r
}

/// 参考椭球。
///
/// 默认用 WGS84。保留结构体而不是全常量，是为了将来支持
/// 其它椭球（CGCS2000 与 WGS84 差异在厘米级，但球体/月球需要）。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ellipsoid {
    /// 长半轴，米。
    pub semi_major: f64,
    /// 短半轴，米。
    pub semi_minor: f64,
}

impl Default for Ellipsoid {
    fn default() -> Self {
        Self::WGS84
    }
}

impl Ellipsoid {
    /// WGS84 椭球，与 CesiumJS `Ellipsoid.WGS84` 数值一致。
    pub const WGS84: Self = Self {
        semi_major: wgs84::SEMI_MAJOR_AXIS,
        semi_minor: wgs84::SEMI_MINOR_AXIS,
    };

    /// 第一偏心率的平方 e² = (a² - b²) / a²。
    ///
    /// 对 WGS84 直接返回 [`earth_core::conventions::ellipsoid::eccentricity_squared`]
    /// 的编译期常量；对自定义椭球用 `a`、`b` 现场算。
    /// 两条路径共用同一公式，不会出现两套逻辑各自漂移。
    pub fn eccentricity_squared(&self) -> f64 {
        if self.semi_major == wgs84::SEMI_MAJOR_AXIS && self.semi_minor == wgs84::SEMI_MINOR_AXIS {
            return wgs84::eccentricity_squared();
        }
        let a = self.semi_major;
        let b = self.semi_minor;
        (a * a - b * b) / (a * a)
    }

    /// 地理坐标 → 地心地固直角坐标（ECEF），单位米。
    ///
    /// 采用标准的**地理位置纬度**（geodetic latitude）公式：
    ///
    /// ```text
    /// N = a / sqrt(1 - e² sin²φ)
    /// x = (N + h) cosφ cosλ
    /// y = (N + h) cosφ sinλ
    /// z = (N(1 - e²) + h) sinφ
    /// ```
    ///
    /// 注意 `N` 是卯酉圈曲率半径，不是“法线长度”的近似值。
    /// 用 `z = (N + h) sinφ` 是个常见错误，在两极会偏出 20 公里以上。
    pub fn to_cartesian(&self, carto: Cartographic) -> DVec3 {
        let a = self.semi_major;
        let e2 = self.eccentricity_squared();
        let (sin_lat, cos_lat) = carto.latitude.sin_cos();
        let (sin_lon, cos_lon) = carto.longitude.sin_cos();

        let n = a / (1.0 - e2 * sin_lat * sin_lat).sqrt();
        let h = carto.height;

        DVec3::new(
            (n + h) * cos_lat * cos_lon,
            (n + h) * cos_lat * sin_lon,
            (n * (1.0 - e2) + h) * sin_lat,
        )
    }

    /// 地心地固直角坐标 → 地理坐标。
    ///
    /// 返回 [`Option`]：地心附近经纬度无定义（CesiumJS 同样返回 `undefined`），
    /// 我们用 `None` 显式表达，逼迫调用方处理，而不是给假值。
    ///
    /// 算法用 Bowring 闭式解，比迭代快且精度足够（亚毫米级）。
    /// 在两极 `cosφ ≈ 0` 时退化为直接取 `z` 的符号，需要单独处理避免除零。
    pub fn from_cartesian(&self, p: DVec3) -> Option<Cartographic> {
        let a = self.semi_major;
        let b = self.semi_minor;
        let e2 = self.eccentricity_squared();
        let ep2 = e2 / (1.0 - e2);

        let x = p.x;
        let y = p.y;
        let z = p.z;
        let r2 = x * x + y * y;

        if !p.is_finite() {
            return None;
        }

        // 极点：径向分量为零，经度无定义，直接给 0
        if r2 < 1e-12 {
            if z.abs() < 1e-12 {
                // 恰好在地心
                return None;
            }
            let latitude = if z > 0.0 {
                std::f64::consts::FRAC_PI_2
            } else {
                -std::f64::consts::FRAC_PI_2
            };
            let height = z.abs() - b;
            return Some(Cartographic {
                longitude: 0.0,
                latitude,
                height,
            });
        }

        let r = r2.sqrt();
        let lon = y.atan2(x);

        // Bowring 辅助角
        let u = (a * z).atan2(b * r);
        let (sin_u, cos_u) = u.sin_cos();

        let lat = (z + ep2 * b * sin_u * sin_u * sin_u).atan2(r - e2 * a * cos_u * cos_u * cos_u);

        // 由纬度回算高程：沿法线方向投影
        let (sin_lat, cos_lat) = lat.sin_cos();
        let n = a / (1.0 - e2 * sin_lat * sin_lat).sqrt();

        // 两个等价公式取更稳的那个，避免在极点附近相减导致的有效位损失
        let h = if cos_lat.abs() > 0.5 {
            r / cos_lat - n
        } else {
            z / sin_lat - n * (1.0 - e2)
        };

        Some(Cartographic {
            longitude: lon,
            latitude: lat,
            height: h,
        })
    }

    /// 给定地理位置的**东-北-天**（ENU）局部框架，返回 `local_to_ecef` 变换。
    ///
    /// 矩阵各列为东、北、天三个基向量，平移为原点位置。
    /// 与 CesiumJS `Transforms.eastNorthUpToFixedFrame` 语义一致。
    ///
    /// 这是所有局部模型（建筑、车辆、3D Tiles 的 RTC）挂到地球上的标准入口。
    pub fn east_north_up(&self, origin: Cartographic) -> DMat4 {
        let o = self.to_cartesian(origin);
        let (sin_lat, cos_lat) = origin.latitude.sin_cos();
        let (sin_lon, cos_lon) = origin.longitude.sin_cos();

        // 东：经度方向切向
        let east = DVec3::new(-sin_lon, cos_lon, 0.0);
        // 北：朝向北极的切向
        let north = DVec3::new(-sin_lat * cos_lon, -sin_lat * sin_lon, cos_lat);
        // 天：椭球法线
        let up = DVec3::new(cos_lat * cos_lon, cos_lat * sin_lon, sin_lat);

        DMat4::from_cols(
            east.extend(0.0),
            north.extend(0.0),
            up.extend(0.0),
            o.extend(1.0),
        )
    }

    /// ENU 的旋转部分（3x3），不含平移。
    pub fn east_north_up_rotation(&self, origin: Cartographic) -> DMat3 {
        let m = self.east_north_up(origin);
        DMat3::from_cols(
            m.x_axis.truncate(),
            m.y_axis.truncate(),
            m.z_axis.truncate(),
        )
    }

    /// 某点处的椭球面法线（单位向量）。
    pub fn geodetic_surface_normal(&self, carto: Cartographic) -> DVec3 {
        let (sin_lat, cos_lat) = carto.latitude.sin_cos();
        let (sin_lon, cos_lon) = carto.longitude.sin_cos();
        DVec3::new(cos_lat * cos_lon, cos_lat * sin_lon, sin_lat)
    }

    /// 椭球面上方某点的表面法线（严格解）。
    ///
    /// 对**椭球**而言，面上任意点的法线就是上面的公式；
    /// 但带高程的点，其法线与该点投影到椭球面处的法线**相同**（法线沿椭球法向延伸）。
    /// 这个函数名保留是为了语义清晰。
    pub fn surface_normal_at(&self, carto: Cartographic) -> DVec3 {
        self.geodetic_surface_normal(carto)
    }

    /// 射线与椭球求交，返回最近的正向 t 值（即交点距离）。
    ///
    /// 用于拾取：把屏幕射线打到地球表面。
    /// 无交点（射线背离地球或擦过）时返回 [`None`]。
    ///
    /// 实现把椭球按 `1/a`、`1/b` 缩放成单位球，避免求解三元二次方程时
    /// 出现 `1e14` 量级的系数，保证数值稳定。
    pub fn ray_intersection(&self, origin: DVec3, direction: DVec3) -> Option<f64> {
        let a = self.semi_major;
        let b = self.semi_minor;

        // 缩放到单位球空间
        let inv = DVec3::new(1.0 / a, 1.0 / a, 1.0 / b);
        let o = origin * inv;
        let d = direction * inv;

        let qa = d.dot(d);
        if qa < f64::EPSILON {
            return None;
        }
        let qb = 2.0 * o.dot(d);
        let qc = o.dot(o) - 1.0;

        let disc = qb * qb - 4.0 * qa * qc;
        if disc < 0.0 {
            return None;
        }
        let sq = disc.sqrt();

        // 两个根，优先取较近的正根
        let t0 = (-qb - sq) / (2.0 * qa);
        let t1 = (-qb + sq) / (2.0 * qa);

        if t0 > 0.0 {
            Some(t0)
        } else if t1 > 0.0 {
            Some(t1)
        } else {
            None
        }
    }

    /// 射线与椭球求交，返回进入/离开区间的两个 t。
    ///
    /// 相机在地球内部时（地下视角）需要这个：近根为负。
    pub fn ray_intersection_interval(&self, origin: DVec3, direction: DVec3) -> Option<(f64, f64)> {
        let a = self.semi_major;
        let b = self.semi_minor;
        let inv = DVec3::new(1.0 / a, 1.0 / a, 1.0 / b);
        let o = origin * inv;
        let d = direction * inv;

        let qa = d.dot(d);
        if qa < f64::EPSILON {
            return None;
        }
        let qb = 2.0 * o.dot(d);
        let qc = o.dot(o) - 1.0;
        let disc = qb * qb - 4.0 * qa * qc;
        if disc < 0.0 {
            return None;
        }
        let sq = disc.sqrt();
        let t0 = (-qb - sq) / (2.0 * qa);
        let t1 = (-qb + sq) / (2.0 * qa);
        Some((t0.min(t1), t0.max(t1)))
    }

    /// 某点的椭球面切平面法线是否朝向给定方向（用于地平线剔除）。
    pub fn is_point_visible_from(&self, point: DVec3, eye: DVec3) -> bool {
        // 椭球上点 p 处的切平面：p 的“椭球法线”与 (eye - p) 同向则可见
        let carto = match self.from_cartesian(point) {
            Some(c) => c,
            None => return false,
        };
        let normal = self.geodetic_surface_normal(carto);
        normal.dot(eye - point) >= 0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    const EPS_M: f64 = 1e-4; // 0.1 毫米

    #[test]
    fn 本初子午线与赤道交点() {
        let e = Ellipsoid::WGS84;
        let c = Cartographic::from_degrees(0.0, 0.0, 0.0).unwrap();
        let p = e.to_cartesian(c);
        assert!((p.x - e.semi_major).abs() < EPS_M);
        assert!(p.y.abs() < EPS_M);
        assert!(p.z.abs() < EPS_M);
    }

    #[test]
    fn 北极点() {
        let e = Ellipsoid::WGS84;
        let c = Cartographic::from_degrees(0.0, 90.0, 0.0).unwrap();
        let p = e.to_cartesian(c);
        assert!((p.z - e.semi_minor).abs() < EPS_M);
        assert!(p.x.abs() < EPS_M);
        assert!(p.y.abs() < EPS_M);
    }

    #[test]
    fn 往返精度在地表优于毫米() {
        let e = Ellipsoid::WGS84;
        // 覆盖极区、赤道、日界线、高海拔
        let samples = [
            (0.0, 0.0, 0.0),
            (116.39, 39.91, 50.0),
            (-122.42, 37.77, 0.0),
            (0.0, 89.9, 0.0),
            (0.0, -89.9, 3000.0),
            (179.99, 0.0, 0.0),
            (-179.99, 45.0, 8848.0),
            (45.0, 60.0, -400.0),
        ];
        for (lon, lat, h) in samples {
            let c = Cartographic::from_degrees(lon, lat, h).unwrap();
            let p = e.to_cartesian(c);
            let back = e.from_cartesian(p).expect("应能反算");
            let p2 = e.to_cartesian(back);
            let err = (p2 - p).length();
            assert!(err < EPS_M, "({lon},{lat},{h}) 往返误差 {err} 米");
        }
    }

    #[test]
    fn 地心反算返回none() {
        let e = Ellipsoid::WGS84;
        assert!(e.from_cartesian(DVec3::ZERO).is_none());
    }

    #[test]
    fn 极点反算经度置零不除零() {
        let e = Ellipsoid::WGS84;
        let c = e
            .from_cartesian(DVec3::new(0.0, 0.0, e.semi_minor))
            .expect("极点应有解");
        assert!((c.latitude - PI / 2.0).abs() < 1e-9);
        assert!(c.height.abs() < 1.0);
        assert!(c.longitude.is_finite());
    }

    #[test]
    fn enu基向量正交且右手() {
        let e = Ellipsoid::WGS84;
        let c = Cartographic::from_degrees(116.39, 39.91, 0.0).unwrap();
        let m = e.east_north_up(c);
        let east = m.x_axis.truncate();
        let north = m.y_axis.truncate();
        let up = m.z_axis.truncate();

        for v in [east, north, up] {
            assert!((v.length() - 1.0).abs() < 1e-12, "基向量应为单位长度");
        }
        assert!(east.dot(north).abs() < 1e-12);
        assert!(east.dot(up).abs() < 1e-12);
        assert!(north.dot(up).abs() < 1e-12);
        // 右手系：east × north == up
        assert!((east.cross(north) - up).length() < 1e-12);
        // 平移应为地表原点
        assert!((m.w_axis.truncate() - e.to_cartesian(c)).length() < EPS_M);
    }

    #[test]
    fn enu的天向等于椭球法线() {
        let e = Ellipsoid::WGS84;
        for (lon, lat) in [(0.0, 0.0), (116.39, 39.91), (0.0, 89.0), (-100.0, -45.0)] {
            let c = Cartographic::from_degrees(lon, lat, 0.0).unwrap();
            let up = e.east_north_up(c).z_axis.truncate();
            let n = e.geodetic_surface_normal(c);
            assert!((up - n).length() < 1e-12);
        }
    }

    #[test]
    fn 法线不是简单的径向() {
        // 椭球上，法线与位置向量不平行（这是最常见的实现错误）
        let e = Ellipsoid::WGS84;
        let c = Cartographic::from_degrees(0.0, 45.0, 0.0).unwrap();
        let p = e.to_cartesian(c).normalize();
        let n = e.geodetic_surface_normal(c);
        let angle = p.dot(n).acos().to_degrees();
        // 45° 纬度处约 0.19° 偏差
        assert!(angle > 0.1, "应存在法线偏差，实际 {angle}°");
    }

    #[test]
    fn 射线从太空打向地心() {
        let e = Ellipsoid::WGS84;
        let origin = DVec3::new(0.0, 0.0, 1e7);
        let dir = DVec3::new(0.0, 0.0, -1.0);
        let t = e.ray_intersection(origin, dir).expect("应命中");
        // 交点应在北极附近
        let hit = origin + dir * t;
        assert!((hit.z - e.semi_minor).abs() < 1.0);
    }

    #[test]
    fn 射线背离地球无交点() {
        let e = Ellipsoid::WGS84;
        let origin = DVec3::new(0.0, 0.0, 1e7);
        assert!(
            e.ray_intersection(origin, DVec3::new(0.0, 0.0, 1.0))
                .is_none()
        );
    }

    #[test]
    fn 射线上视的地平线判定() {
        let e = Ellipsoid::WGS84;
        let ground = e.to_cartesian(Cartographic::from_degrees(0.0, 0.0, 0.0).unwrap());
        let high = e.to_cartesian(Cartographic::from_degrees(0.0, 0.0, 4.0e7).unwrap());
        // 正上方可见
        assert!(e.is_point_visible_from(ground, high));
        // 从地球另一侧看不见
        let opposite = e.to_cartesian(Cartographic::from_degrees(180.0, 0.0, 4.0e7).unwrap());
        assert!(!e.is_point_visible_from(ground, opposite));
    }

    #[test]
    fn 纬度越界应报错而不是静默修正() {
        assert!(Cartographic::from_degrees(0.0, 91.0, 0.0).is_err());
        assert!(Cartographic::from_degrees(0.0, -90.5, 0.0).is_err());
        assert!(Cartographic::from_degrees(f64::NAN, 0.0, 0.0).is_err());
    }

    #[test]
    fn 经度规范到闭区间() {
        let c = Cartographic::from_degrees(370.0, 0.0, 0.0).unwrap();
        assert!((c.longitude_degrees() - 10.0).abs() < 1e-9);
        let c = Cartographic::from_degrees(-190.0, 0.0, 0.0).unwrap();
        assert!((c.longitude_degrees() - 170.0).abs() < 1e-9);
    }
}
