//! `render-tiles3d` — 3D Tiles 1.0 加载器（纯 CPU，不碰 GPU）。
//!
//! # 对应 vsgXchange
//!
//! `vsgXchange-1.1.13/src/3DTiles/`（共 2546 行）：
//!
//! | 文件 | 职责 | 这里 |
//! | --- | --- | --- |
//! | `3DTiles.cpp`（909 行） | tileset JSON 数据模型 | [`tileset`] |
//! | `b3dm.cpp`（201 行） | b3dm 容器 | [`b3dm`] |
//! | `i3dm.cpp`（497 行） | i3dm 容器 | [`i3dm`] |
//! | `cmpt.cpp`（137 行） | cmpt 容器 | [`cmpt`] |
//! | `Builder.cpp`（480 行） | 转场景 + LOD | [`lod`] + [`loader`] |
//!
//! # 分层
//!
//! `render-tiles3d` → `render-gltf` → `render-core`
//!
//! 与 VSG 同构：`vsgXchange` 的 3DTiles 依赖它的 gltf（b3dm 里包着 glTF）。
//! **不依赖 `geo-*`**（render 层不许有地理概念）。
//!
//! # 已支持 / 未支持
//!
//! **已支持**：
//! - `tileset.json`：`root` / `children` / `boundingVolume`（box/region/sphere）/
//!   `geometricError` / `refine`（ADD/REPLACE）/ `content.uri` /
//!   `transform`（**4×4 列主序，平移+旋转+缩放，按子树累积**）
//! - **b3dm**：28 字节头 + feature table（`RTC_CENTER` / `BATCH_LENGTH`）+
//!   内嵌 GLB
//! - **i3dm**：32 字节头，解析出**全部实例**（`INSTANCES_LENGTH` / `POSITION` /
//!   `SCALE` / `NORMAL_UP` / `NORMAL_RIGHT`）；**GPU instancing**
//!   （几何 `instances` = 每实例 4×4 矩阵）
//! - **cmpt**：16 字节头 + 内嵌 b3dm
//! - **pnts 点云**：28 字节头 + feature table（`POINTS_LENGTH` / `POSITION` /
//!   `RGBA` / `RTC_CENTER` / `BATCH_ID`）+ batch table JSON → **点精灵 quad**
//!   （WebGPU 没有 gl_PointSize → 每点展开 4 顶点 quad + 着色器屏幕偏移）；
//!   点大小按 Cesium 的衰减公式 `min(geometricError/depth * depthMultiplier,
//!   maxSize)`；颜色走**顶点色**
//! - **`3DTILES_multiple_contents`**：瓦片的 `contents`（多个内容）都加载
//! - **`3DTILES_metadata`**：tileset / tile / content 的 metadata 进数据模型；
//!   **语义处理**（[`metadata`]：schema/class/属性查询/default 回退/语义查询/
//!   继承链）+ **styling**（[`styling`]：`show` / `color` 表达式、
//!   `conditions`、CSS 颜色、`color()`）
//! - **3D Tiles 1.1 `3DTILES_implicit_tiling`**（[`implicit`]）：解析
//!   `subdivisionScheme` / `subtreeLevels` / `maximumLevel` / subtree URI 模板；
//!   `TileCoords` 的 Morton / tile_index / child / subtree_coords（对齐 Cesium）；
//!   解析 subtree JSON + 可用性位流（tile / content / childSubtree；
//!   `bitstream` / `constant` / `bufferViews`）；URI 模板替换
//! - **`3DTILES_bounding_volume_S2`**（[`s2`]）：token→cellId、level、
//!   Hilbert、cell 中心/顶点/保守包围球；`BoundingVolume::to_sphere` 优先走 S2
//! - **`viewerRequestVolume`**：相机不在该体积内 → 瓦片不可见、不细化
//!   （Cesium 的 `isVisible = _visible && _inRequestVolume`）
//! - **boundingVolume 应用瓦片 transform**（Cesium 的 `computedTransform`：
//!   boundingVolume 在瓦片局部空间，不乘 transform 会算错距离/SSE）
//! - **SSE 屏幕空间误差**（Cesium 公式）
//!
//! **瓦片调度（按需加载）**：
//! - [`TileScheduler`]：按 SSE 只请求「可见但要细化」的子瓦片、
//!   带宽限速（`max_requests_per_frame`）、LRU 缓存释放（`max_cached_tiles`）
//! - 状态机：`NotRequested` → `Loading` → `Loaded` / `Failed`
//! - 「子瓦片没加载就回退画父」（见 [`lod::traverse`] 的 `TileStatus`）
//!
//! **未支持**（明确记录，不假装有）：
//! - **`3DTILES_implicit_tiling` 的「展开成瓦片树」**：解析/可用性查询已做，
//!   但把 implicit 展开成 `Tile` 树交给 LOD 遍历还没接（需要读 subtree +
//!   生成 boundingVolume；Cesium 的 `deriveBoundingVolume`）
//! - **`3DTILES_metadata` 的 styling 全量**：只做了 `show`/`color`（表达式 /
//!   conditions / color()），`pointSize` / `label*` / `distanceDisplayCondition`
//!   等字段未解析（解析不报错，但不会用）
//! - **`3DTILES_boundary_volume_cylinder`** 等其余扩展

#![deny(missing_docs)]

pub mod b3dm;
pub mod cmpt;
pub mod i3dm;
pub mod implicit;
pub mod loader;
pub mod lod;
pub mod metadata;
pub mod pnts;
pub mod s2;
pub mod scheduler;
pub mod styling;
pub mod tileset;

pub use loader::{
    LoadError, LoadedTileset, Stats, load_content_to_scene, load_tileset, read_tileset_root_sphere,
};
pub use lod::{
    AllLoaded, CameraState, TileStatus, TraverseConfig, VisibleTile, screen_space_error, traverse,
};
pub use scheduler::{FrameUpdate, SchedulerConfig, SchedulerStats, TileScheduler, TileState};
pub use tileset::{BoundingVolume, Refine, Tile, Tileset};

/// WGS84 椭球参数。
///
/// 3D Tiles 的 `region` 包围体用经纬度（弧度）描述，要转成 ECEF 才能
/// 和其他部分比较。这里放一份最小的 WGS84 转换——**不依赖 `geo-core`**
/// （render 层不许有地理概念），公式是公开标准。
pub mod wgs84 {
    /// WGS84 长半轴（赤道半径，米）。
    pub const A: f64 = 6378137.0;
    /// WGS84 扁率。
    pub const F: f64 = 1.0 / 298.257223563;
    /// 第一偏心率平方：`e² = 2f - f²`。
    pub const E2: f64 = F * (2.0 - F);

    /// 经纬度（**弧度**）→ ECEF（米）。
    ///
    /// 这是 3D Tiles 规范附录里的标准公式（也是 Cesium 的
    /// `Ellipsoid.cartographicToCartesian`）。
    pub fn geodetic_to_ecef(lon: f64, lat: f64, height: f64) -> [f64; 3] {
        let (sin_lat, cos_lat) = lat.sin_cos();
        let (sin_lon, cos_lon) = lon.sin_cos();

        // 卯酉圈曲率半径 N = a / sqrt(1 - e² sin²φ)
        let n = A / (1.0 - E2 * sin_lat * sin_lat).sqrt();

        let x = (n + height) * cos_lat * cos_lon;
        let y = (n + height) * cos_lat * sin_lon;
        let z = (n * (1.0 - E2) + height) * sin_lat;
        [x, y, z]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **WGS84 转换的基本核对**：
    /// - 赤道本初子午线 (0,0,0) → (a, 0, 0)
    /// - 赤道东经 90° → (0, a, 0)
    /// - 北极 (0, π/2, 0) → (0, 0, b)，其中 b = a(1-f)
    #[test]
    fn wgs84基本点() {
        let p = wgs84::geodetic_to_ecef(0.0, 0.0, 0.0);
        assert!((p[0] - 6378137.0).abs() < 1e-3, "赤道点 x 应等于长半轴");
        assert!(p[1].abs() < 1e-6 && p[2].abs() < 1e-6);

        let p = wgs84::geodetic_to_ecef(std::f64::consts::FRAC_PI_2, 0.0, 0.0);
        assert!(p[1] > 6.3e6 && p[1] < 6.4e6, "东经 90° 应在 y 轴上");

        // 北极：z = b = a(1-f)
        let p = wgs84::geodetic_to_ecef(0.0, std::f64::consts::FRAC_PI_2, 0.5);
        let b = wgs84::A * (1.0 - wgs84::F);
        assert!(
            (p[2] - (b + 0.5)).abs() < 1e-3,
            "北极 z 应约等于 b，实际 {}",
            p[2]
        );
    }

    /// 海拔升高 100 米 → 点沿法线外移约 100 米（在赤道处是 +x 方向）。
    #[test]
    fn 海拔增加沿法线外移() {
        let p0 = wgs84::geodetic_to_ecef(0.0, 0.0, 0.0);
        let p1 = wgs84::geodetic_to_ecef(0.0, 0.0, 100.0);
        assert!(
            (p1[0] - p0[0] - 100.0).abs() < 1e-3,
            "赤道处海拔 +100 应使 x +100"
        );
    }
}
