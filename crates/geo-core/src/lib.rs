//! `geo-core` — 纯计算基础层。
//!
//! 对应 rocky：`TileKey.h`、`Profile.h`、`GeoExtent.h`、`Ellipsoid.h`、`SRS.h`、
//! `GeoPoint.h`、`Math.h`。
//!
//! # 硬约束
//!
//! 本 crate **只依赖 `glam`**。不许 import：
//!
//! - 任何 GPU（`wgpu`）
//! - 任何窗口（`winit`、`web-sys`）
//! - 任何 IO（网络、文件）
//!
//! 理由见 `docs/design/v2-architecture.md`：本项目要 **Windows / macOS /
//! Linux / Web / Android 同步跑通**，底层一旦沾上平台，上层就没法共用。
//! 有 `#[cfg(target_arch)]` 出现在本 crate 即视为设计错误。
//!
//! # 模块
//!
//! - [`ellipsoid`] — WGS84 椭球、ECEF 互转、局部基（东/北/天）
//! - [`extent`] — 经纬度矩形，**支持跨 180° 经线**
//! - [`profile`] — 剖分方式（Geographic / WebMercator）
//! - [`tile_key`] — `TileKey = (level, x, y, profile)`
//! - [`mercator`] — XYZ 坐标与行号翻转

#![deny(missing_docs)]

pub mod ellipsoid;
pub mod extent;
pub mod mercator;
pub mod profile;
pub mod tile_key;

pub use ellipsoid::Ellipsoid;
pub use extent::GeoExtent;
pub use mercator::{from_xyz_y, lon_lat_to_xyz, to_xyz_y, xyz_to_lon_lat};
pub use profile::{MERCATOR_MAX_LAT, Profile, lat_to_mercator_y, mercator_y_to_lat};
pub use tile_key::{TileKey, XyzRange};

/// 本层可能返回的错误。
#[derive(Debug, thiserror::Error)]
pub enum CoreError {
    /// 层级超出剖分支持的范围。
    #[error("层级 {level} 超出范围（上限 {max}）")]
    LevelTooHigh {
        /// 请求的层级。
        level: u32,
        /// 支持的上限。
        max: u32,
    },
    /// 瓦片坐标越界。
    #[error("瓦片坐标越界：L{level} ({x}, {y})")]
    TileOutOfRange {
        /// 层级。
        level: u32,
        /// 列号。
        x: u64,
        /// 行号。
        y: u64,
    },
    /// 输入不是有限数。
    #[error("输入不是有限数：{0}")]
    NotFinite(&'static str),
}

/// 剖分支持的最大层级。
///
/// 理由：`tiles_at` 用 `1u64 << level`，level = 63 会溢出；同时瓦片数
/// 达到 `2^63` 时任何实际数据源都不可能提供。取 30 是实测可用的上限
/// （L30 瓦片跨约 0.3 米，已远超任何影像分辨率）。
pub const MAX_LEVEL: u32 = 30;

#[cfg(test)]
mod platform_purity {
    /// **本 crate 必须完全平台无关。**
    ///
    /// 这条测试扫源码，确保没有意外引入平台相关代码。它不是形式主义：
    /// 一旦 `geo-core` 里出现 `cfg(target_arch)`，就意味着上层也要跟着
    /// 分叉，"三端共用同一份逻辑"的约束就破了。
    #[test]
    fn 不得出现平台条件编译() {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/src");
        let mut offenders = Vec::new();
        for entry in std::fs::read_dir(dir).expect("读 src 目录") {
            let path = entry.expect("目录项").path();
            if path.extension().is_some_and(|e| e == "rs") {
                let text = std::fs::read_to_string(&path).expect("读文件");
                // 跳过 `lib.rs` 里的这个测试模块本身（它的字符串字面量
                // 里必然出现被查的关键词）。
                let mut in_test_mod = false;
                for (i, line) in text.lines().enumerate() {
                    let code = line.trim_start();
                    if code.starts_with("mod platform_purity") {
                        in_test_mod = true;
                    }
                    if in_test_mod {
                        continue;
                    }
                    // 只查代码行，跳过注释（注释里会写到这些字样）。
                    if code.starts_with("//") {
                        continue;
                    }
                    if code.contains("cfg(target_") || code.contains("cfg(not(target_") {
                        offenders.push(format!("{}:{}: {}", path.display(), i + 1, line.trim()));
                    }
                }
            }
        }
        assert!(
            offenders.is_empty(),
            "geo-core 不得有平台条件编译（它会破坏三端共用）：\n{}",
            offenders.join("\n")
        );
    }
}
