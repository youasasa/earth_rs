//! 经纬度矩形，**支持跨 180° 经线**。
//!
//! 对应 rocky `src/rocky/GeoExtent.h`。
//!
//! # 为什么要专门处理「绕回」
//!
//! v1 的 `GeoExtent::new` 硬约束 `east > west`，于是 `west=170°, east=-170°`
//! 直接报错——**白令海峡、斐济、新西兰以西**这些区域的矩形无法表示。
//!
//! 本项目里它曾不是致命缺陷（Geographic 剖分的列号不绕回），但只要有人
//! 想表达「一块跨经线的区域」（框选、视锥包围盒、自定义图层范围），
//! 就会撞上。
//!
//! # 约定
//!
//! - 经度单位**弧度**，范围 `[-π, π]`。
//! - `east > west` → 普通矩形。
//! - `east < west` → **绕回**（跨 180° 线），宽度为 `east + 2π - west`。
//! - `east == west` → 零宽度（退化，`is_empty` 为真）。
//!
//! 纬度不绕回，`south <= north`。

use std::f64::consts::{PI, TAU};

/// 经纬度矩形（弧度）。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GeoExtent {
    west: f64,
    south: f64,
    east: f64,
    north: f64,
    /// 经度是否覆盖整整一圈。
    ///
    /// 单独一个标记是因为「-180° .. 180°」归一化后 `west == east == -π`，
    /// 与「零宽度矩形」在数值上无法区分。用标记区分，避免 `width()`
    /// 给出错误答案。
    whole_lon: bool,
}

impl GeoExtent {
    /// 整个地球。
    ///
    /// # 经度边界是 `-π .. -π + TAU`
    ///
    /// 归一化把 `+π` 变成 `-π`，若直接写 `east: PI`，`width()` 会算出
    /// **0**（绕回公式 `east + 2π - west = -π + 2π + π = 2π`？不——两者
    /// 相等时走非绕回分支得 0）。实测「整球不含任何点」正是这个。
    ///
    /// 所以这里用 `width() == TAU` 的显式标记：`east` 存 `-π`，
    /// 但 `is_whole` 为真时 `width()` 直接给 `TAU`。
    pub fn whole_earth() -> Self {
        Self {
            west: -PI,
            south: -PI / 2.0,
            east: -PI,
            north: PI / 2.0,
            whole_lon: true,
        }
    }

    /// 构造并归一化经度。
    ///
    /// - 经度会被归一化到 `[-π, π]`。
    /// - **不**交换 west/east：`east < west` 是有意义的「绕回」。
    /// - 纬度会被钳到 `[-π/2, π/2]`；若 `south > north` 则交换
    ///   （纬度没有绕回语义，写反了只能是笔误）。
    pub fn new(west: f64, south: f64, east: f64, north: f64) -> Self {
        let (south, north) = if south <= north {
            (south, north)
        } else {
            (north, south)
        };
        Self {
            west: normalize_lon(west),
            south: south.clamp(-PI / 2.0, PI / 2.0),
            east: normalize_lon(east),
            north: north.clamp(-PI / 2.0, PI / 2.0),
            whole_lon: false,
        }
    }

    /// **不归一化**地构造，用于「已知不跨线」的相邻瓦片。
    ///
    /// `east` 可以正好是 `+π`，此时 `width()` 仍正确给出 `east - west`，
    /// 且不被判为「跨经线」。
    ///
    /// 只应在内部确定相邻、不跨线的场景使用（如 `Profile::tile_extent`）。
    pub(crate) fn from_raw(west: f64, south: f64, east: f64, north: f64) -> Self {
        Self {
            west,
            south: south.clamp(-PI / 2.0, PI / 2.0),
            east,
            north: north.clamp(-PI / 2.0, PI / 2.0),
            whole_lon: false,
        }
    }

    /// 只替换纬度范围，经度保持整圈。
    ///
    /// 用于「多个图层的纬度并集」——经度并集在跨线时会复杂化（可能
    /// 退化成整圈），而纬度可以安全取并集。
    pub fn with_lat_range(&self, south: f64, north: f64) -> Self {
        Self {
            west: self.west,
            south: south.clamp(-PI / 2.0, PI / 2.0),
            east: self.east,
            north: north.clamp(-PI / 2.0, PI / 2.0),
            whole_lon: self.whole_lon,
        }
    }

    /// 用度数构造。
    pub fn from_degrees(west: f64, south: f64, east: f64, north: f64) -> Self {
        Self::new(
            west.to_radians(),
            south.to_radians(),
            east.to_radians(),
            north.to_radians(),
        )
    }

    /// 从西南角和东北角构造（顺序乱了也对）。
    pub fn from_corners(lon_a: f64, lat_a: f64, lon_b: f64, lat_b: f64) -> Self {
        Self::new(
            lon_a.min(lon_b),
            lat_a.min(lat_b),
            lon_a.max(lon_b),
            lat_a.max(lat_b),
        )
    }

    /// 西边界（弧度，已归一化到 `[-π, π)`）。
    pub fn west(&self) -> f64 {
        self.west
    }
    /// 南边界（弧度）。
    pub fn south(&self) -> f64 {
        self.south
    }
    /// 东边界（弧度，已归一化）。**可能小于 `west`** —— 那是跨经线。
    pub fn east(&self) -> f64 {
        self.east
    }
    /// 北边界（弧度）。
    pub fn north(&self) -> f64 {
        self.north
    }

    /// 是否跨 180° 经线。
    pub fn crosses_antimeridian(&self) -> bool {
        self.east < self.west
    }

    /// 经度跨度（弧度），绕回时为 `east + 2π - west`。
    pub fn width(&self) -> f64 {
        if self.whole_lon {
            return TAU;
        }
        if self.crosses_antimeridian() {
            self.east + TAU - self.west
        } else {
            self.east - self.west
        }
    }

    /// 是否覆盖完整一圈经度。
    pub fn is_whole_longitude(&self) -> bool {
        self.whole_lon
    }

    /// 纬度跨度（弧度）。
    pub fn height(&self) -> f64 {
        self.north - self.south
    }

    /// 宽或高为 0。
    pub fn is_empty(&self) -> bool {
        self.width() <= 0.0 || self.height() <= 0.0
    }

    /// 经度中心（绕回时正确取平均）。
    pub fn center_lon(&self) -> f64 {
        normalize_lon(self.west + self.width() * 0.5)
    }

    /// 纬度中心。
    pub fn center_lat(&self) -> f64 {
        (self.south + self.north) * 0.5
    }

    /// 点是否在此矩形内（含边界）。
    ///
    /// 绕回时把经度差按「从 west 起算的正向距离」比较，避免
    /// `lon >= west && lon <= east` 在跨线时失效。
    pub fn contains(&self, lon: f64, lat: f64) -> bool {
        if lat < self.south || lat > self.north {
            return false;
        }
        if self.whole_lon {
            return true;
        }
        let d = normalize_lon(lon - self.west);
        // d ∈ [-π, π]；"在矩形内" 等价于 d 落在 [0, width] 且 width < 2π。
        // 注意 d 为负时表示该点在 west 的西侧，绕回矩形里它可能仍在内
        // （例如 west=170°, lon=-175° → d = 15°）。
        d >= 0.0 && d <= self.width()
    }

    /// 与另一矩形是否相交（含边界）。
    pub fn intersects(&self, other: &Self) -> bool {
        if self.north < other.south || other.north < self.south {
            return false;
        }
        // 经度：在「以自身 west 为原点」的展开坐标里判重叠。
        let a_w = 0.0;
        let a_e = self.width();
        let b_w = normalize_lon(other.west - self.west);
        // other 可能跨线，拆成至多两段判断。
        let b_e = b_w + other.width();
        // 处理绕回：若 b_w 为负，说明 other 的起点在 self.west 西侧，
        // 把它平移到 [0, 2π) 再判。
        let (b_w, b_e) = if b_w < 0.0 {
            (b_w + TAU, b_e + TAU)
        } else {
            (b_w, b_e)
        };
        // self 也可能被 other 绕过来覆盖，检查两个方向。
        let hit = (b_w <= a_e && a_w <= b_e) || (b_w - TAU <= a_e && a_w <= b_e - TAU);
        hit || self.whole_lon || other.whole_lon
    }
}

/// 把经度归一化到 `[-π, π)`。
///
/// 用 `rem_euclid` 而不是 `%`：后者对负数给负结果，会让
/// `normalize_lon(-190°)` 得到 `-190°` 而不是 `170°`。
fn normalize_lon(lon: f64) -> f64 {
    if !lon.is_finite() {
        return 0.0;
    }
    let mut x = lon.rem_euclid(TAU);
    if x >= PI {
        x -= TAU;
    }
    x
}

#[cfg(test)]
mod tests {
    use super::*;

    fn deg(e: &GeoExtent) -> (f64, f64, f64, f64) {
        (
            e.west().to_degrees(),
            e.south().to_degrees(),
            e.east().to_degrees(),
            e.north().to_degrees(),
        )
    }

    #[test]
    fn 普通矩形() {
        let e = GeoExtent::from_degrees(116.0, 39.0, 117.0, 40.0);
        assert!(!e.crosses_antimeridian());
        assert!((e.width().to_degrees() - 1.0).abs() < 1e-9);
        assert!((e.height().to_degrees() - 1.0).abs() < 1e-9);
        assert!(e.contains(116.5_f64.to_radians(), 39.5_f64.to_radians()));
        assert!(!e.contains(118.0_f64.to_radians(), 39.5_f64.to_radians()));
    }

    /// **跨 180° 经线的矩形必须能构造** —— v1 在这里直接报错。
    ///
    /// 典型场景：白令海峡（170°E ~ 170°W）。
    #[test]
    fn 跨经线矩形() {
        let e = GeoExtent::from_degrees(170.0, -10.0, -170.0, 10.0);
        assert!(
            e.crosses_antimeridian(),
            "170°E→170°W 应被识别为跨线，实际 west={} east={}",
            e.west().to_degrees(),
            e.east().to_degrees()
        );
        // 跨度 20°（170→180 是 10°，-180→-170 是 10°）。
        assert!(
            (e.width().to_degrees() - 20.0).abs() < 1e-9,
            "跨度应为 20°，实际 {}",
            e.width().to_degrees()
        );
        // 线两侧的点都在内。
        assert!(e.contains(175.0_f64.to_radians(), 0.0), "175°E 应在内");
        assert!(e.contains(-175.0_f64.to_radians(), 0.0), "-175° 应在内");
        assert!(e.contains(180.0_f64.to_radians(), 0.0), "180° 应在内");
        // 中心应在 180° 附近，而不是 0°。
        assert!(
            e.center_lon().to_degrees().abs() > 170.0,
            "中心应在 ±180 附近，实际 {}",
            e.center_lon().to_degrees()
        );
        // 线外的不在。
        assert!(!e.contains(0.0, 0.0), "0° 不应在内");
        assert!(!e.contains(160.0_f64.to_radians(), 0.0), "160°E 不应在内");
    }

    /// 不跨线的矩形不能因为「看起来绕回」而误判。
    #[test]
    fn 负经度普通矩形() {
        let e = GeoExtent::from_degrees(-74.0, 40.0, -73.0, 41.0);
        assert!(!e.crosses_antimeridian());
        assert!((e.width().to_degrees() - 1.0).abs() < 1e-9);
        assert!(e.contains(-73.5_f64.to_radians(), 40.5_f64.to_radians()));
    }

    /// 整球的 contains 对任何点都成立。
    #[test]
    fn 整球包含任意点() {
        let e = GeoExtent::whole_earth();
        for lon_d in [-180.0_f64, -90.0, 0.0, 90.0, 179.9] {
            for lat_d in [-89.9_f64, -45.0, 0.0, 45.0, 89.9] {
                assert!(
                    e.contains(lon_d.to_radians(), lat_d.to_radians()),
                    "整球应包含 ({lon_d}, {lat_d})"
                );
            }
        }
    }

    /// 纬度写反时自动交换（纬度没有绕回语义）。
    #[test]
    fn 纬度写反被交换() {
        let e = GeoExtent::from_degrees(0.0, 40.0, 10.0, 30.0);
        let (_, s, _, n) = deg(&e);
        assert!((s - 30.0).abs() < 1e-9, "south 应为 30，实际 {s}");
        assert!((n - 40.0).abs() < 1e-9, "north 应为 40，实际 {n}");
    }

    /// 相交判定：普通、相邻、分离、跨线。
    #[test]
    fn 相交判定() {
        let a = GeoExtent::from_degrees(0.0, 0.0, 10.0, 10.0);
        let b = GeoExtent::from_degrees(5.0, 5.0, 15.0, 15.0);
        assert!(a.intersects(&b), "重叠应相交");
        assert!(b.intersects(&a), "相交应对称");

        let c = GeoExtent::from_degrees(20.0, 0.0, 30.0, 10.0);
        assert!(!a.intersects(&c), "分离不应相交");

        // 跨线矩形与「靠近 180°」的普通矩形相交。
        let d = GeoExtent::from_degrees(170.0, -10.0, -170.0, 10.0);
        let e = GeoExtent::from_degrees(175.0, 0.0, 179.0, 5.0);
        assert!(d.intersects(&e), "跨线矩形应与 175~179°E 相交");
        assert!(e.intersects(&d), "相交判定必须对称");

        // 跨线矩形与远在 0° 附近的矩形不相交。
        assert!(!d.intersects(&a), "跨线矩形不应与 0~10°E 相交");
    }

    /// `with_lat_range` 只改纬度，经度保持整圈。
    #[test]
    fn 只改纬度范围() {
        let e = GeoExtent::whole_earth().with_lat_range(-30_f64.to_radians(), 50_f64.to_radians());
        assert!(e.is_whole_longitude(), "经度应仍是整圈");
        assert!((e.width().to_degrees() - 360.0).abs() < 1e-9);
        assert!((e.south().to_degrees() + 30.0).abs() < 1e-9);
        assert!((e.north().to_degrees() - 50.0).abs() < 1e-9);
        // 纬度之外的纬度不在内，之内的一定在内（经度全通）。
        assert!(e.contains(0.0, 0.0));
        assert!(e.contains(179.0_f64.to_radians(), 49.0_f64.to_radians()));
        assert!(!e.contains(0.0, 60.0_f64.to_radians()));
    }

    #[test]
    fn 经度归一化() {
        // -190° 应归一化成 170°
        assert!((normalize_lon(-190_f64.to_radians()).to_degrees() - 170.0).abs() < 1e-9);
        // 190° 应归一化成 -170°
        assert!((normalize_lon(190_f64.to_radians()).to_degrees() + 170.0).abs() < 1e-9);
        // 180° 归一化成 -180（闭区间左端）
        assert!((normalize_lon(PI).to_degrees() + 180.0).abs() < 1e-9);
        // 非有限值不产生 NaN
        assert_eq!(normalize_lon(f64::NAN), 0.0);
    }
}
