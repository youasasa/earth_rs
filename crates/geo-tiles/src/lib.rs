//! `geo-tiles` — LOD 瓦片遍历。
//!
//! 对应 rocky：`src/rocky/TileLayer.h`（图层与瓦片键的职责划分）、VSG 的
//! visitor 双分派（「遍历」是一次纯访问，不改数据）。
//!
//! # 职责边界
//!
//! **输入**：相机（[`CameraView`]）、配置（[`LodConfig`]）、只读的缓存状态
//! （[`TileStatus`]）。
//!
//! **输出**：[`FramePlan`] —— 本帧要画哪些瓦片、要请求哪些瓦片。
//!
//! **不做**：不发网络请求、不读文件、不碰 GPU、不持有缓存。
//! [`traverse`] 是纯函数：同样的输入必须给出逐字节相同的输出。
//! （v1 把 LOD 与缓存状态机缠在 `Engine::deliver_imagery_xyz` 里，
//! 导致「LOD 行为」根本无法单测。）
//!
//! # 行为对标 Cesium（准则 2/6）
//!
//! 屏幕空间误差（SSE）公式、默认阈值、几何误差，全部取自
//! `node_modules/cesium/Build/CesiumUnminified/Cesium.js`：
//!
//! ```text
//! 211008-211016  sse = maxGeometricError * drawingBufferHeight / (distance * sseDenominator)
//!   52826        sseDenominator = 2 * tan(0.5 * fovy)
//!   52823        fovy = aspect <= 1 ? fov : 2*atan(tan(fov/2)/aspect)
//! 210320        QuadtreePrimitive: maximumScreenSpaceError 默认 2
//! 210658        meetsSse = sse < maximumScreenSpaceError（否则细化）
//! 153043        L0 几何误差 = R * 2π * 0.25 / (tileImageWidth * numberOfTilesAtLevelZero)
//!   153041      heightmapTerrainQuality = 0.25
//! 203252-203253 getLevelMaximumGeometricError(L) = L0 / 2^L
//! 207594-207596 computeTileVisibility 先算 `distance`（到瓦片**区域**的距离，
//!               不是到中心点），SSE 用的就是它
//! 210747-210761 子瓦片没齐时**回退画父瓦片**（不留洞、不重叠）
//! 210797-210900 四个子瓦片按「近→远」顺序访问（预算先给近处）
//! ```
//!
//! # 平台无关（硬约束）
//!
//! 本 crate 不许出现 `#[cfg(target_*)]`。LOD 逻辑必须三端（原生 / Web /
//! Android）共用同一份代码，`cfg(target_*)` 出现即视为分层错误。
//! `../geo-tiles` 与 `geo-core` 一样有一条测试扫源码兜底。
//!
//! # 已知的行为取舍（与 v1 的差异）
//!
//! - `visible` 的瓦片**互不重叠**：绝不出现「父瓦片与它的子瓦片同时可见」。
//! - `level < min_level` 的瓦片**只做中间节点**，只请求、不进 `visible`
//!   （v1 让粗层既可见又细分，背面粗瓦片吃光预算，近距时可见集归零）。
//! - 视锥剔除用**旋转不变的圆锥**（半张角 = 屏幕对角线），因为
//!   [`CameraView`] 不含 `heading`，任何朝向的矩形视锥都装在这个圆锥里。
//!   代价是屏幕四角多算少量瓦片，收益是「不因猜错朝向而漏块」。

#![deny(missing_docs)]

pub mod camera;
pub mod config;
pub mod geometry;
pub mod traverse;

pub use camera::{CameraDerived, CameraView};
pub use config::{ConfigError, FramePlan, LodConfig, TileStatus};
pub use geometry::{
    TERRAIN_QUALITY, TILE_SAMPLES_PER_AXIS, TileGeometry, geometric_error,
    level_zero_geometric_error, screen_space_error, tile_geometry,
};
pub use traverse::traverse;

// 重新导出遍历的输入/输出类型，让上层的 `use geo_tiles::...` 一行到位，
// 不必再同时依赖 `geo_core`（减少「两个 crate 各有一份 TileKey 认知」的机会）。
pub use geo_core::{Profile, TileKey};

#[cfg(test)]
mod platform_purity {
    /// **本 crate 必须完全平台无关。**
    ///
    /// 守的 bug：v1 的 LOD 逻辑被 `#[cfg(target_arch = "wasm32")]` 分叉成两份，
    /// 于是「Web 上层级对、原生上层级错」这类差异永远无法用同一组测试覆盖。
    /// 三端同步的硬约束要求核心层零平台条件编译。
    #[test]
    fn 不得出现平台条件编译() {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/src");
        let mut offenders = Vec::new();
        for entry in std::fs::read_dir(dir).expect("读 src 目录") {
            let path = entry.expect("目录项").path();
            if path.extension().is_some_and(|e| e == "rs") {
                let text = std::fs::read_to_string(&path).expect("读文件");
                // 本测试模块自身（`lib.rs` 末尾）必然含被查的关键词，整段跳过。
                let mut in_test_mod = false;
                for (i, line) in text.lines().enumerate() {
                    let code = line.trim_start();
                    if code.starts_with("mod platform_purity") {
                        in_test_mod = true;
                    }
                    if in_test_mod {
                        continue;
                    }
                    // 跳过注释：注释里会写到被查的关键词（本文件顶部就有）。
                    if code.starts_with("//") || code.starts_with("*") {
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
            "geo-tiles 不得有平台条件编译（它会破坏三端共用）：\n{}",
            offenders.join("\n")
        );
    }
}
