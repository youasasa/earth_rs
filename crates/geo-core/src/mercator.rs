//! Web Mercator 与经纬度的换算。
//!
//! # 为什么单独一个模块
//!
//! v1 的坐标换算分散在三处（拼 URL、算请求范围、投递时反算），并且
//! 混用了两种行号方向。**任何一处写错都是「错位或缺块且不报错」**。
//!
//! 现在所有换算只在这个模块里，且每个函数都写明方向。
//!
//! # 两套行号
//!
//! | 称呼 | 方向上 | 用途 |
//! | --- | --- | --- |
//! | `y`（本项目 TileKey） | 南 → 北 | 内部一律用它 |
//! | `y`（XYZ 协议） | 北 → 南 | 只在拼 URL 和解析网络数据时 |
//!
//! [`to_xyz_y`] / [`from_xyz_y`] 是两者之间唯一的桥。

use crate::profile::Profile;

/// 本项目行号（南→北）→ XYZ 行号（北→南）。
///
/// `xyz_y = rows - 1 - y`。
///
/// 层级越界时返回 `None`（不 panic，输入可能来自网络）。
///
/// # 为什么需要它
///
/// 高德、OSM、Google 的 URL 模板里 `{y}` 都是北起算。直接用本项目的
/// `y` 去拼 URL，会在南北方向上**整体镜像**——中低纬看起来"只是
/// 位置不对"，接近极区则完全错乱。
pub fn to_xyz_y(level: u32, y: u64) -> Option<u64> {
    let (_, rows) = Profile::Geographic.tiles_at(level);
    // WebMercator 的根层是 1×1，但行数在任一层都是 2^level；
    // 这里用 Geographic 的 `rows` 会得到 2^level * 1，两者等价。
    // 为了不依赖具体 profile，直接用 1<<level 更准确：
    let n = 1u64.checked_shl(level)?;
    let _ = rows;
    if y >= n {
        return None;
    }
    Some(n - 1 - y)
}

/// XYZ 行号（北→南）→ 本项目行号（南→北）。
///
/// 是 [`to_xyz_y`] 的逆，同样自逆（`f(f(x)) == x`）。
pub fn from_xyz_y(level: u32, xyz_y: u64) -> Option<u64> {
    to_xyz_y(level, xyz_y)
}

/// 经纬度 → XYZ 的 `(x, y)` 浮点值（未取整，`y` 北→南）。
///
/// 用于算「一个点落在哪个瓦片」以及「瓦片范围」。
///
/// 返回 `(col_f, row_f)`，`row_f` 已经按 XYZ 方向（北→南）。
pub fn lon_lat_to_xyz(lon_rad: f64, lat_rad: f64) -> (f64, f64) {
    let x = (lon_rad + std::f64::consts::PI) / std::f64::consts::TAU;
    let y = crate::profile::lat_to_mercator_y(lat_rad);
    (x, y)
}

/// XYZ 的归一化 `(x, y)` → 经纬度（弧度）。
///
/// 是 [`lon_lat_to_xyz`] 的逆。
pub fn xyz_to_lon_lat(x: f64, y: f64) -> (f64, f64) {
    let lon = x * std::f64::consts::TAU - std::f64::consts::PI;
    let lat = crate::profile::mercator_y_to_lat(y);
    (lon, lat)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profile::Profile;

    /// **行号翻转必须自逆，且首尾对应。**
    ///
    /// 这是 v1 踩过两次的坑：直接用本项目的 `y` 拼 URL，画面南北镜像。
    #[test]
    fn xyz行号翻转自逆() {
        for level in [0u32, 1, 6, 10] {
            let n = 1u64 << level;
            for y in [0, n / 2, n - 1] {
                let xyz = to_xyz_y(level, y).expect("合法");
                let back = from_xyz_y(level, xyz).expect("合法");
                assert_eq!(back, y, "level={level} y={y} 往返不一致");
            }
            // 最南（y=0）→ XYZ 最大行号；最北（y=n-1）→ XYZ 的 0。
            assert_eq!(to_xyz_y(level, 0), Some(n - 1));
            assert_eq!(to_xyz_y(level, n - 1), Some(0));
        }
    }

    #[test]
    fn xyz行号越界返回none() {
        assert!(to_xyz_y(0, 1).is_none(), "L0 只有 1 行（1<<0 = 1）");
        assert!(to_xyz_y(2, 4).is_none(), "L2 只有 4 行，y=4 越界");
        assert!(to_xyz_y(2, 3).is_some());
    }

    /// 经纬度 ↔ XYZ 往返一致。
    #[test]
    fn 经纬度与xyz往返() {
        for lon_d in [-179.0_f64, -90.0, 0.0, 45.0, 116.39, 179.0] {
            for lat_d in [-84.0_f64, -45.0, 0.0, 39.91, 60.0, 84.0] {
                let (x, y) = lon_lat_to_xyz(lon_d.to_radians(), lat_d.to_radians());
                let (lon2, lat2) = xyz_to_lon_lat(x, y);
                assert!(
                    (lon_d.to_radians() - lon2).abs() < 1e-12,
                    "经度往返不一致：{lon_d}"
                );
                assert!(
                    (lat_d.to_radians() - lat2).abs() < 1e-12,
                    "纬度往返不一致：{lat_d}"
                );
            }
        }
    }

    /// **北京落在正确的 XYZ 瓦片**——这是外部可验证的锚点。
    ///
    /// 北京 116.39°E, 39.91°N 在 z=7 落在 `x=105, y=48`。
    ///
    /// 期望值的来历（不是抄"当前实现的输出"）：
    ///
    /// ```text
    /// x = (116.39° + 180°) / 360° × 128 = 105.383 → 105
    /// y = (1 - asinh(tan 39.91°)/π) / 2 × 128 = 48.4999 → 48
    /// ```
    ///
    /// 这是标准 Web Mercator，可与任何在线地图（OSM/高德）的同缩放级别
    /// 对照。v1 的记忆里记的是 47，那是**另一个纬度**下的值，不改代码。
    #[test]
    fn 北京落在正确的xyz瓦片() {
        let (x, y) = lon_lat_to_xyz(116.39_f64.to_radians(), 39.91_f64.to_radians());
        let z = 7u32;
        let n = 1u64 << z;
        let col = (x * n as f64).floor() as u64;
        let row = (y * n as f64).floor() as u64;
        assert_eq!(col, 105, "北京在 z=7 的列号应为 105，实际 {col}");
        assert_eq!(
            row, 48,
            "北京在 z=7 的行号（XYZ）应为 48（asinh(tan 39.91°)/π 换算），实际 {row}"
        );
    }

    /// Web Mercator 的南北极会被钳到 ±85.0511°，不能算出 ±inf。
    #[test]
    fn 极点在墨卡托里被钳制() {
        let (_, y_north) = lon_lat_to_xyz(0.0, std::f64::consts::FRAC_PI_2);
        let (_, y_south) = lon_lat_to_xyz(0.0, -std::f64::consts::FRAC_PI_2);
        assert!(y_north.is_finite(), "北极的墨卡托 y 不能是 inf");
        assert!(y_south.is_finite(), "南极的墨卡托 y 不能是 inf");
        // 1e-5 的容差：`asinh(tan(π/2))` 在 π/2 处是 ±inf，
        // 钳到 85.05° 后再换算会留下 1e-6 量级的浮点残差。
        assert!(
            y_north.abs() < 1e-5,
            "北极 y 应接近 0（±1e-5），实际 {y_north}"
        );
        assert!(
            (y_south - 1.0).abs() < 1e-5,
            "南极 y 应接近 1（±1e-5），实际 {y_south}"
        );
    }

    /// `TileKey::xyz_range` 与 `to_xyz_y` 的行号方向必须一致。
    #[test]
    fn 与tile_key的行号方向一致() {
        use crate::tile_key::TileKey;
        let level = 6u32;
        // Geographic 最南一行。
        let south = TileKey::new(Profile::Geographic, level, 0, 0).expect("合法");
        let r = south.xyz_range(level + 1).expect("合法");
        // 最南的瓦片，在 XYZ（北起算）里应是**较大**的行号。
        let n = 1u64 << (level + 1);
        assert!(
            r.y_min > n / 2,
            "最南瓦片的 XYZ 行号应在下半（{}..{}），实际 y_min={}",
            n / 2,
            n,
            r.y_min
        );
    }
}
