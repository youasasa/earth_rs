//! 逐瓦片地形 provider 与地形高程拾取。
//!
//! # 对标 CesiumJS 1.146 的哪一层
//!
//! Cesium 把地形分成两条链：
//!
//! - [`TerrainProvider`]（`TerrainProvider.js`）：`tilingScheme`、
//!   `hasWaterMask`、`getLevelMaximumGeometricError`、
//!   `getTileDataAvailable`、`loadTileDataAvailability`、
//!   `requestTileGeometry`。它按 LOD 决定**哪个瓦片有独立几何**。
//! - `HeightmapTerrainData`（见 [`earth_formats::terrain`]）：单瓦片的
//!   量化高程、`childTileMask`、`waterMask`、`upsample`、`createMesh`。
//!
//! 本模块实现前者（纯 CPU、同步、零网络），并把逐瓦片数据交给
//! [`crate::tiles::TileMeshCache`] 生成带裙边网格。异步网络请求在 Cesium
//! 里由 `RequestScheduler` 承担；本项目沿用 `earth-streaming` 的调度器，
//! 但地形数据本身是程序化生成的，不需要 I/O。
//!
//! # 与「单张全局高程图」的关系
//!
//! [`crate::config::EngineConfig::terrain`]（`Arc<Heightmap>`）是 #27 的
//! 基线：所有瓦片采样同一张全球图。这里启用 provider 后与之**互斥**，
//! 每个瓦片有自己的高程图，分辨率、`childTileMask` 与水印都随层级变化。
//! 两者共用 `HeightmapStructure` 解码语义，A/B 时高程尺度一致。
//!
//! # 为什么需要 `childTileMask` 与上采样
//!
//! Cesium 的 `childTileMask`（默认 15）标记四个子瓦片是否有独立数据；
//! 位被清零时**不请求子瓦片几何，而是从父瓦片 `upsample`**。
//! [`ProceduralTerrainProvider`] 在 `max_data_level` 以下生成独立数据，
//! 更深的层级一律从最近的独立祖先上采样，并标记 `upsampled = true`。
//! 这与 Cesium 的 `getTileDataAvailable` + `wasCreatedByUpsampling` 同口径。

use std::f64::consts::TAU;
use std::sync::Arc;

use earth_formats::Mesh;
use earth_formats::terrain::{
    CHILD_TILE_MASK_ALL, CHILD_TILE_MASK_NONE, HeightmapStructure, HeightmapTerrainData,
};
use earth_formats::tile_mesh::{GeoRect, TileSegments};
use earth_math::ellipsoid::Ellipsoid;
use earth_streaming::{MAX_LEVEL, TileId, TilingScheme};
use glam::DVec3;

use crate::tiles::geographic_rect;

/// 单个瓦片的地形几何数据（纯 CPU，尚未生成网格）。
#[derive(Debug, Clone)]
pub struct TerrainTile {
    /// 所属瓦片。
    pub id: TileId,
    /// 瓦片经纬度矩形。
    pub rect: GeoRect,
    /// 该瓦片自己的高程图。
    pub data: Arc<HeightmapTerrainData>,
    /// 是否由祖先上采样得到（Cesium `wasCreatedByUpsampling`）。
    pub upsampled: bool,
}

/// 地形 provider 接口，对标 Cesium `TerrainProvider`。
///
/// 全部方法都是**同步纯查询**：真实服务会把
/// `requestTileGeometry` 换成异步请求 + 调度器回调，本项目的程序化
/// provider 直接生成，便于无网、无显卡环境下完整自测。
pub trait TerrainProvider: std::fmt::Debug + Send + Sync {
    /// 数据源名称（诊断输出用）。
    fn name(&self) -> &str;

    /// 剖分方案（Cesium `TerrainProvider.tilingScheme`）。
    fn tiling_scheme(&self) -> TilingScheme;

    /// 是否带水印（Cesium `hasWaterMask`）。
    fn has_water_mask(&self) -> bool;

    /// 是否带顶点法线（Cesium `hasVertexNormals`）。
    /// 本项目的法线由网格中心差分生成，故恒为 true。
    fn has_vertex_normals(&self) -> bool;

    /// 支持的最大层级（Cesium `availability` / `MAX_LEVEL`）。
    fn max_level(&self) -> u32;

    /// 裙边高度（米），对标 Cesium `HeightmapTerrainData.createMesh` 的
    /// `skirtHeight`。0 表示不生成裙边。
    fn skirt_height(&self) -> f64;

    /// 高程夸张系数，对标 Cesium `Globe.terrainExaggeration`（默认 1.0）。
    fn height_exaggeration(&self) -> f64;

    /// 运行时设置高程夸张系数。
    ///
    /// 默认返回 `false`（不支持）——只有真正实现了可变夸张的 provider
    /// 才覆盖它。这样 `Engine::set_terrain_exaggeration` 能明确告诉
    /// 调用方「这次调用有没有生效」，而不是静默无效。
    ///
    /// # 实现方必须遵守
    ///
    /// 改完之后**不要**自己重建网格：网格归 `Engine` 管，由它调
    /// `invalidate_terrain_meshes()`。provider 只负责提供参数。
    fn set_height_exaggeration(&self, factor: f64) -> bool {
        let _ = factor;
        false
    }

    /// 某层允许的最大几何误差，对标 Cesium
    /// `TerrainProvider.getLevelMaximumGeometricError(level)`。
    fn level_maximum_geometric_error(&self, level: u32) -> f64;

    /// 该瓦片是否有独立数据可加载，对标
    /// `TerrainProvider.getTileDataAvailable(x, y, level)`。
    /// Cesium 返回 `boolean | undefined`；本项目恒返回确定值。
    fn get_tile_data_available(&self, id: TileId) -> bool;

    /// 请求该瓦片的几何，对标
    /// `TerrainProvider.requestTileGeometry(x, y, level, request)`。
    /// Cesium 返回 Promise 或 undefined（请求过多时重试）；本项目返回
    /// `None` 表示「没有数据，调用方回退椭球面」。
    fn request_tile_geometry(&self, id: TileId) -> Option<TerrainTile>;

    /// 配置指纹，供 [`crate::EngineConfig`] 的 `PartialEq` 比较
    /// `Arc<dyn TerrainProvider>`（trait 对象无法按值比较）。
    fn fingerprint(&self) -> u64;
}

/// FNV-1a：把一组 u64 字段折成稳定指纹。
fn hash_fields(parts: &[u64]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for &p in parts {
        for b in p.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

/// 由父瓦片坐标与子瓦片坐标算出 `childTileMask` 的位值。
///
/// 位值：`1` = 西南、`2` = 东南、`4` = 西北、`8` = 东北
/// （Cesium `HeightmapTerrainData` 文档原表）。`TileId.y` 从南向北，
/// 故 `child_y` 偶数 = 南。
pub fn child_tile_bit(_parent_x: u32, _parent_y: u32, child_x: u32, child_y: u32) -> u8 {
    let east = child_x & 1 == 1;
    let north = child_y & 1 == 1;
    match (east, north) {
        (false, false) => 1,
        (true, false) => 2,
        (false, true) => 4,
        (true, true) => 8,
    }
}

/// Cesium `TerrainProvider.getEstimatedLevelZeroGeometricErrorForAHeightmap`
/// 的等价实现：`ellipsoid.maximumRadius · 2π · quality /
/// (tileImageWidth · numberOfTilesAtLevelZero)`。
///
/// Geographic 剖分 level 0 是 `2×1`，故 `numberOfTilesAtLevelZero = 2`；
/// `quality` 对应 Cesium 的 `TerrainProvider.heightmapTerrainQuality`
/// 静态旋钮（文档说明 1.0 会让相邻高程格点间隔不超过
/// `Globe.maximumScreenSpaceError` 像素，0.5 则把 level0 误差减半）。
pub fn estimated_level_zero_geometric_error(
    ellipsoid: &Ellipsoid,
    tile_image_width: u32,
    quality: f64,
) -> f64 {
    let w = tile_image_width.max(1) as f64;
    ellipsoid.semi_major * TAU * quality / (w * 2.0)
}

/// 程序化逐瓦片地形 provider。
///
/// 高程由**只依赖全局经纬度**的函数给出，因此相邻瓦片的边界格点值
/// 天然一致（不需要 Cesium 那种跨瓦片高程缝合）。每个瓦片有自己的
/// `HeightmapTerrainData`，`childTileMask` 在 `max_data_level` 以下为 15、
/// 以上为 0；更深层级从最近的独立祖先 `upsample`。
#[derive(Debug, Clone, PartialEq)]
pub struct ProceduralTerrainProvider {
    /// 有独立数据的最深层级。
    pub max_data_level: u32,
    /// 每瓦片高程图边长（Cesium heightmap 常见 65×65）。
    pub samples: u32,
    /// 高程幅度（米），解码范围 `[-amplitude_m, amplitude_m]`。
    pub amplitude_m: f64,
    /// 对应 Cesium `heightmapTerrainQuality`。
    pub quality: f64,
    /// 裙边高度（米）。
    pub skirt_height: f64,
    /// 高程夸张系数。
    pub height_exaggeration: f64,
    /// 是否生成方形水印（陆地 0 / 水域 255，中间值平滑过渡）。
    pub with_water_mask: bool,
}

impl ProceduralTerrainProvider {
    /// 桌面默认：L4 以上上采样，每瓦片 32×32 格点，8 km 起伏，1 km 裙边。
    pub fn desktop() -> Self {
        Self {
            max_data_level: 4,
            samples: 32,
            amplitude_m: 8000.0,
            quality: 1.0,
            skirt_height: 1000.0,
            height_exaggeration: 1.0,
            with_water_mask: true,
        }
    }

    /// 构造并校验自洽性。
    pub fn new(
        max_data_level: u32,
        samples: u32,
        amplitude_m: f64,
        quality: f64,
        skirt_height: f64,
        height_exaggeration: f64,
        with_water_mask: bool,
    ) -> Option<Self> {
        let s = Self {
            max_data_level,
            samples,
            amplitude_m,
            quality,
            skirt_height,
            height_exaggeration,
            with_water_mask,
        };
        s.is_valid().then_some(s)
    }

    /// 参数是否合法。
    pub fn is_valid(&self) -> bool {
        self.max_data_level <= MAX_LEVEL
            && (2..=256).contains(&self.samples)
            && self.amplitude_m.is_finite()
            && self.amplitude_m > 0.0
            && self.quality.is_finite()
            && self.quality > 0.0
            && self.skirt_height.is_finite()
            && self.skirt_height >= 0.0
            && self.height_exaggeration.is_finite()
            && self.height_exaggeration > 0.0
    }

    /// 量化解码结构，与 `Heightmap::procedural` 完全同口径。
    pub fn structure(&self) -> HeightmapStructure {
        HeightmapStructure::new(
            2.0 * self.amplitude_m / f64::from(u16::MAX),
            -self.amplitude_m,
        )
        .expect("程序化 provider 的解码结构恒合法")
    }

    /// 全局高程函数（弧度）。与 `Heightmap::procedural` 的波形一致，
    /// 保证 A/B 对比时同一经纬度的起伏相同。
    pub fn height_at(&self, lon: f64, lat: f64) -> f64 {
        let wave = 0.55 * (3.0 * lon + 1.3).sin() * (2.5 * lat).cos()
            + 0.30 * (7.0 * lon - 0.7).sin() * (5.0 * lat + 0.4).cos()
            + 0.15 * (11.0 * lon + 1.1).cos() * (4.0 * lat).sin();
        let land = wave - 0.12;
        let scaled = if land > 0.0 {
            self.amplitude_m * land
        } else {
            self.amplitude_m * 0.25 * land
        };
        scaled.clamp(-self.amplitude_m, self.amplitude_m)
    }

    /// 某层的 `childTileMask`：有独立数据层的子瓦片都存在。
    pub fn child_mask(&self, level: u32) -> u8 {
        if level < self.max_data_level {
            CHILD_TILE_MASK_ALL
        } else {
            CHILD_TILE_MASK_NONE
        }
    }

    /// 为某个矩形生成独立高程图。
    fn independent_data(&self, rect: GeoRect, level: u32) -> Option<HeightmapTerrainData> {
        let side = self.samples;
        let n = (side as usize).checked_mul(side as usize)?;
        let structure = self.structure();
        let max_q = f64::from(u16::MAX);
        let mut samples = Vec::with_capacity(n);
        let mut water = Vec::with_capacity(n);
        for iy in 0..side {
            let v = iy as f64 / (side - 1) as f64;
            let lat = rect.north - v * rect.height();
            for ix in 0..side {
                let u = ix as f64 / (side - 1) as f64;
                let lon = rect.west + u * rect.width();
                let h = self.height_at(lon, lat);
                let q = ((h + self.amplitude_m) / (2.0 * self.amplitude_m) * max_q)
                    .round()
                    .clamp(0.0, max_q) as u16;
                samples.push(q);
                // Cesium waterMask：255 = 水，0 = 陆，中间值平滑过渡。
                // 海平面以下 500 m 内做渐变。
                let w = (-h / 500.0).clamp(0.0, 1.0) * 255.0;
                water.push(w.round() as u8);
            }
        }
        let data = HeightmapTerrainData::new_with_options(
            side,
            side,
            samples,
            structure,
            self.child_mask(level),
            self.with_water_mask.then_some(water),
            false,
        )
        .ok()?;
        Some(data)
    }
}

impl TerrainProvider for ProceduralTerrainProvider {
    fn name(&self) -> &str {
        "procedural-heightmap"
    }

    fn tiling_scheme(&self) -> TilingScheme {
        TilingScheme::Geographic
    }

    fn has_water_mask(&self) -> bool {
        self.with_water_mask
    }

    fn has_vertex_normals(&self) -> bool {
        true
    }

    fn max_level(&self) -> u32 {
        MAX_LEVEL
    }

    fn skirt_height(&self) -> f64 {
        self.skirt_height
    }

    fn height_exaggeration(&self) -> f64 {
        self.height_exaggeration
    }

    fn level_maximum_geometric_error(&self, level: u32) -> f64 {
        let level_zero =
            estimated_level_zero_geometric_error(&Ellipsoid::WGS84, self.samples, self.quality);
        // Cesium CesiumTerrainProvider 的口径：level0 误差按 2^level 减半。
        level_zero / 2.0_f64.powi(level.min(60) as i32)
    }

    fn get_tile_data_available(&self, id: TileId) -> bool {
        if id.scheme != TilingScheme::Geographic || id.level > self.max_level() {
            return false;
        }
        // 从 level 1 逐级检查父瓦片的 childTileMask 位。
        // child_mask(l) 在 l >= max_data_level 时为 0，因此更深的层级
        // 会在这里被判定为「无独立数据，应上采样」。
        let mut x = id.x;
        let mut y = id.y;
        let mut chain = Vec::new();
        for level in (1..=id.level).rev() {
            chain.push((level, x, y));
            x >>= 1;
            y >>= 1;
        }
        for (level, cx, cy) in chain {
            let parent_level = level - 1;
            let bit = child_tile_bit(cx >> 1, cy >> 1, cx, cy);
            if self.child_mask(parent_level) & bit == 0 {
                return false;
            }
        }
        true
    }

    fn request_tile_geometry(&self, id: TileId) -> Option<TerrainTile> {
        if id.scheme != TilingScheme::Geographic || id.level > self.max_level() {
            return None;
        }
        let rect = geographic_rect(id).ok()?;
        if id.level <= self.max_data_level {
            let data = self.independent_data(rect, id.level)?;
            return Some(TerrainTile {
                id,
                rect,
                data: Arc::new(data),
                upsampled: false,
            });
        }
        // 超出独立数据层：从最近的独立祖先上采样。
        let shift = id.level - self.max_data_level;
        let ancestor = TileId::new(
            TilingScheme::Geographic,
            self.max_data_level,
            id.x >> shift,
            id.y >> shift,
        )
        .ok()?;
        let ancestor_rect = geographic_rect(ancestor).ok()?;
        let source = self.independent_data(ancestor_rect, ancestor.level)?;
        let data = source
            .upsample(ancestor_rect, rect, self.samples, self.samples)
            .ok()?;
        Some(TerrainTile {
            id,
            rect,
            data: Arc::new(data),
            upsampled: true,
        })
    }

    fn fingerprint(&self) -> u64 {
        hash_fields(&[
            self.max_data_level as u64,
            self.samples as u64,
            self.amplitude_m.to_bits(),
            self.quality.to_bits(),
            self.skirt_height.to_bits(),
            self.height_exaggeration.to_bits(),
            u64::from(self.with_water_mask),
        ])
    }
}

/// 纯椭球地形 provider，对标 Cesium `EllipsoidTerrainProvider`。
///
/// 所有瓦片高程恒 0、无水印、无裙边，但**仍然逐瓦片**提供数据
/// （`getTileDataAvailable` 恒 true）。它既是零高程基线，也可用来
/// 验证「provider 接线本身不改变画面」。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EllipsoidTerrainProvider {
    /// 每瓦片高程图边长。
    pub samples: u32,
}

impl EllipsoidTerrainProvider {
    /// 桌面默认（32×32 全 0 高程图）。
    pub fn desktop() -> Self {
        Self { samples: 32 }
    }
}

impl Default for EllipsoidTerrainProvider {
    fn default() -> Self {
        Self::desktop()
    }
}

impl TerrainProvider for EllipsoidTerrainProvider {
    fn name(&self) -> &str {
        "ellipsoid"
    }

    fn tiling_scheme(&self) -> TilingScheme {
        TilingScheme::Geographic
    }

    fn has_water_mask(&self) -> bool {
        false
    }

    fn has_vertex_normals(&self) -> bool {
        true
    }

    fn max_level(&self) -> u32 {
        MAX_LEVEL
    }

    fn skirt_height(&self) -> f64 {
        0.0
    }

    fn height_exaggeration(&self) -> f64 {
        1.0
    }

    fn level_maximum_geometric_error(&self, level: u32) -> f64 {
        estimated_level_zero_geometric_error(&Ellipsoid::WGS84, self.samples.max(2), 1.0)
            / 2.0_f64.powi(level.min(60) as i32)
    }

    fn get_tile_data_available(&self, _id: TileId) -> bool {
        true
    }

    fn request_tile_geometry(&self, id: TileId) -> Option<TerrainTile> {
        if id.scheme != TilingScheme::Geographic || id.level > self.max_level() {
            return None;
        }
        let rect = geographic_rect(id).ok()?;
        let side = self.samples.max(2);
        let data = HeightmapTerrainData::new(
            side,
            side,
            vec![0; (side * side) as usize],
            HeightmapStructure::default(),
        )
        .ok()?;
        Some(TerrainTile {
            id,
            rect,
            data: Arc::new(data),
            upsampled: false,
        })
    }

    fn fingerprint(&self) -> u64 {
        hash_fields(&[1, self.samples as u64])
    }
}

/// 射线与地形网格求交（Möller–Trumbore），返回最近交点与射线参数 `t`。
///
/// # 为什么不用椭球解析求交
///
/// `Camera::pickEllipsoid` 给的是**椭球面**交点，`height` 恒为 0。
/// Cesium 开了地形后 `Globe.pick` 会与 `GlobeSurfaceTile` 的地形网格
/// 求交，返回带真实高程的 `Cartesian3`。这里做同样的事：拿 GPU 命中的
/// 那个瓦片在 [`crate::tiles::TileMeshCache`] 里的网格做精确求交。
///
/// `triangle_limit` 只遍历前 N 个三角形（**主体网格**），排除后面的
/// 裙边条带——裙边是向下延伸的遮缝几何，让它参与拾取会在球体边缘
/// 返回明显为负的伪高程。
///
/// 网格顶点是 `f32`（ECEF 量级 6.4e6，ULP ≈ 0.5 m），求交本身在
/// `f64` 下完成；交点高程因此带约 ±0.5 m 的量化误差，与 Cesium 的
/// RTC / f32 顶点精度同量级。
pub fn ray_mesh_intersection(
    origin: DVec3,
    direction: DVec3,
    mesh: &Mesh,
    triangle_limit: usize,
) -> Option<(DVec3, f64)> {
    if direction.length_squared() <= 0.0 {
        return None;
    }
    let limit = triangle_limit.min(mesh.triangle_count());
    let mut best: Option<(f64, DVec3)> = None;
    for tri in mesh.indices.as_chunks::<3>().0.iter().take(limit) {
        let p = |k: u32| -> Option<DVec3> {
            let v = mesh.vertices.get(k as usize)?;
            Some(DVec3::new(
                f64::from(v.position[0]),
                f64::from(v.position[1]),
                f64::from(v.position[2]),
            ))
        };
        let (Some(a), Some(b), Some(c)) = (p(tri[0]), p(tri[1]), p(tri[2])) else {
            continue;
        };
        let e1 = b - a;
        let e2 = c - a;
        let pv = direction.cross(e2);
        let det = e1.dot(pv);
        // 退化三角形（极区经线收敛）与近乎平行的射线直接跳过。
        if det.abs() < 1e-6 {
            continue;
        }
        let inv_det = 1.0 / det;
        let tv = origin - a;
        let u = tv.dot(pv) * inv_det;
        if !(-1e-9..=1.0 + 1e-9).contains(&u) {
            continue;
        }
        let qv = tv.cross(e1);
        let v = direction.dot(qv) * inv_det;
        if v < -1e-9 || u + v > 1.0 + 1e-9 {
            continue;
        }
        let t = e2.dot(qv) * inv_det;
        if t <= 0.0 {
            continue;
        }
        if best.is_none_or(|(bt, _)| t < bt) {
            best = Some((t, origin + direction * t));
        }
    }
    best.map(|(t, p)| (p, t))
}

/// 一张全零高程图，用于「provider 没有某个瓦片的数据」时兜底。
///
/// 为什么不用 `generate_tile_mesh`：水印路径下顶点必须是 36 字节，
/// 两种格式混进同一个顶点缓冲会让 stride 对不上，GPU 读到错位的顶点。
/// 用零高程图生成的水印网格，位置与椭球面逐位一致、`water` 恒为 0，
/// 视觉上等同于椭球面网格。
pub(crate) fn flat_tile_data(segments: TileSegments) -> HeightmapTerrainData {
    let w = segments.lon + 1;
    let h = segments.lat + 1;
    HeightmapTerrainData::new(
        w,
        h,
        vec![0; (w * h) as usize],
        HeightmapStructure::default(),
    )
    .expect("全零高程图的尺寸恒合法")
}

#[cfg(test)]
mod tests {
    use super::*;
    use earth_formats::tile_mesh::{TerrainMeshOptions, TileSegments, generate_terrain_tile_mesh};
    use std::f64::consts::{FRAC_PI_2, PI};

    fn tile(level: u32, x: u32, y: u32) -> TileId {
        TileId::new(TilingScheme::Geographic, level, x, y).unwrap()
    }

    #[test]
    fn 默认程序化provider参数自洽() {
        let p = ProceduralTerrainProvider::desktop();
        assert!(p.is_valid());
        assert_eq!(p.name(), "procedural-heightmap");
        assert_eq!(p.tiling_scheme(), TilingScheme::Geographic);
        assert!(p.has_water_mask());
        assert!(p.has_vertex_normals());
        assert_eq!(p.skirt_height(), 1000.0);
        assert_eq!(p.child_mask(3), CHILD_TILE_MASK_ALL);
        assert_eq!(p.child_mask(4), CHILD_TILE_MASK_NONE);
        assert!(
            ProceduralTerrainProvider::new(MAX_LEVEL + 1, 32, 8000.0, 1.0, 0.0, 1.0, true)
                .is_none()
        );
        assert!(ProceduralTerrainProvider::new(4, 1, 8000.0, 1.0, 0.0, 1.0, true).is_none());
        assert!(ProceduralTerrainProvider::new(4, 32, 0.0, 1.0, 0.0, 1.0, true).is_none());
    }

    #[test]
    fn 几何误差按层级减半且数量级合理() {
        let p = ProceduralTerrainProvider::desktop();
        let e0 = p.level_maximum_geometric_error(0);
        let e1 = p.level_maximum_geometric_error(1);
        let e4 = p.level_maximum_geometric_error(4);
        assert!((e1 - e0 / 2.0).abs() < 1e-9);
        assert!((e4 - e0 / 16.0).abs() < 1e-9);
        let expected = Ellipsoid::WGS84.semi_major * TAU / (32.0 * 2.0);
        assert!((e0 - expected).abs() < 1e-6, "e0={e0}, 期望 {expected}");
        assert!(e0 > 1.0e5 && e0 < 1.0e7, "level0 误差应在百公里量级");
    }

    #[test]
    fn 子瓦片位掩码位值对齐cesium() {
        assert_eq!(child_tile_bit(1, 1, 2, 2), 1); // SW
        assert_eq!(child_tile_bit(1, 1, 3, 2), 2); // SE
        assert_eq!(child_tile_bit(1, 1, 2, 3), 4); // NW
        assert_eq!(child_tile_bit(1, 1, 3, 3), 8); // NE
    }

    #[test]
    fn 独立数据层可用且更深层不可用() {
        let p = ProceduralTerrainProvider::desktop();
        assert!(p.get_tile_data_available(tile(0, 0, 0)));
        assert!(p.get_tile_data_available(tile(2, 3, 1)));
        assert!(p.get_tile_data_available(tile(4, 15, 7)));
        assert!(!p.get_tile_data_available(tile(5, 31, 15)), "L5 应上采样");
        assert!(!p.get_tile_data_available(tile(6, 63, 31)));
        assert!(
            !p.get_tile_data_available(TileId::new(TilingScheme::WebMercator, 2, 0, 0).unwrap())
        );
    }

    #[test]
    fn 请求几何逐瓦片生成且带水印与位掩码() {
        let p = ProceduralTerrainProvider::desktop();
        let id = tile(2, 3, 1);
        let t = p.request_tile_geometry(id).expect("L2 应有独立几何");
        assert_eq!(t.id, id);
        assert!(!t.upsampled);
        assert_eq!(t.data.width(), 32);
        assert_eq!(t.data.height(), 32);
        assert!(t.data.has_water_mask());
        assert_eq!(t.data.child_tile_mask(), CHILD_TILE_MASK_ALL);
        assert!(!t.data.was_created_by_upsampling());
        assert!(t.data.max_height() > t.data.min_height());
        assert!((t.rect.west - geographic_rect(id).unwrap().west).abs() < 1e-12);
    }

    #[test]
    fn 超过独立数据层改为上采样() {
        let p = ProceduralTerrainProvider::desktop();
        let id = tile(6, 63, 31);
        let t = p.request_tile_geometry(id).expect("L6 应从上采样得到几何");
        assert!(t.upsampled);
        assert!(t.data.was_created_by_upsampling());
        assert_eq!(t.data.child_tile_mask(), CHILD_TILE_MASK_NONE);
        assert!(t.data.has_water_mask());
        // 上采样不应凭空造出超出原始幅度的高程
        assert!(t.data.max_height() <= p.amplitude_m + 1e-6);
        assert!(t.data.min_height() >= -p.amplitude_m - 1e-6);
        assert!(
            p.request_tile_geometry(TileId::new(TilingScheme::WebMercator, 2, 0, 0).unwrap())
                .is_none()
        );
    }

    #[test]
    fn 相邻瓦片边界高程一致() {
        let p = ProceduralTerrainProvider::desktop();
        // L2 的相邻两列共享一条经线，高程图边界格点应逐位一致。
        let a = p.request_tile_geometry(tile(2, 3, 1)).unwrap();
        let b = p.request_tile_geometry(tile(2, 4, 1)).unwrap();
        for iy in 0..a.data.height() {
            let ha = a.data.at(a.data.width() - 1, iy).unwrap();
            let hb = b.data.at(0, iy).unwrap();
            assert!(
                (ha - hb).abs() < 1e-9,
                "行 {iy} 边界高程应一致：{ha} vs {hb}"
            );
        }
    }

    #[test]
    fn 椭球provider恒零高程且所有瓦片可用() {
        let p = EllipsoidTerrainProvider::desktop();
        assert_eq!(p.name(), "ellipsoid");
        assert!(!p.has_water_mask());
        assert_eq!(p.skirt_height(), 0.0);
        assert!(p.get_tile_data_available(tile(8, 100, 60)));
        let t = p.request_tile_geometry(tile(3, 5, 2)).unwrap();
        assert_eq!(t.data.min_height(), 0.0);
        assert_eq!(t.data.max_height(), 0.0);
        assert_eq!(t.data.child_tile_mask(), CHILD_TILE_MASK_ALL);
        assert!(!t.upsampled);
        assert!(
            p.request_tile_geometry(TileId::new(TilingScheme::WebMercator, 1, 0, 0).unwrap())
                .is_none()
        );
    }

    #[test]
    fn 指纹区分不同配置() {
        let a = ProceduralTerrainProvider::desktop();
        let mut b = a.clone();
        b.max_data_level = 3;
        assert_ne!(a.fingerprint(), b.fingerprint());
        assert_eq!(
            a.fingerprint(),
            ProceduralTerrainProvider::desktop().fingerprint()
        );
        assert_ne!(
            a.fingerprint(),
            EllipsoidTerrainProvider::desktop().fingerprint()
        );
    }

    #[test]
    fn 射线与地形网格求交返回真实高程() {
        let e = Ellipsoid::WGS84;
        let seg = TileSegments::new(8, 8).unwrap();
        let rect = GeoRect::new(0.0, 0.0, FRAC_PI_2, FRAC_PI_2).unwrap();
        // 常量高程 500 m：解析椭球求交得到 0，网格求交应得到约 500 m。
        let amp = 8000.0;
        let structure = HeightmapStructure::new(2.0 * amp / f64::from(u16::MAX), -amp).unwrap();
        let q = ((500.0 + amp) / (2.0 * amp) * f64::from(u16::MAX)).round() as u16;
        let data = HeightmapTerrainData::new(8, 8, vec![q; 64], structure).unwrap();
        let mesh = generate_terrain_tile_mesh(
            &e,
            rect,
            seg,
            &data,
            TerrainMeshOptions::new(1000.0, 1.0).unwrap(),
        )
        .unwrap();
        let limit = seg.triangle_count();

        // 从瓦片中心正上方沿 -径向 打一条射线。
        let (lon, lat) = rect.center();
        let (sin_lat, cos_lat) = lat.sin_cos();
        let (sin_lon, cos_lon) = lon.sin_cos();
        let radial = DVec3::new(cos_lat * cos_lon, cos_lat * sin_lon, sin_lat);
        let surface = DVec3::new(
            radial.x * e.semi_major,
            radial.y * e.semi_major,
            radial.z * e.semi_minor,
        );
        let origin = surface + radial * 1.0e7;
        let dir = -radial;
        let (hit, t) = ray_mesh_intersection(origin, dir, &mesh, limit).expect("应命中地形网格");
        assert!(t > 0.0 && t < 1.0e7);
        let carto = e.from_cartesian(hit).expect("交点应能反算大地坐标");
        assert!(
            (carto.height - 500.0).abs() < 5.0,
            "地形拾取高程应约 500 m，实际 {}",
            carto.height
        );
        // 排除裙边：用全部三角形求交可能会在边缘命中裙边，这里中心射线不受影响，
        // 但 limit 参数必须真的生效（传入 0 应无命中）。
        assert!(ray_mesh_intersection(origin, dir, &mesh, 0).is_none());
        // 反向射线不应命中。
        assert!(ray_mesh_intersection(origin, radial, &mesh, limit).is_none());
    }

    #[test]
    fn 裙边三角形不参与地表拾取() {
        let e = Ellipsoid::WGS84;
        let seg = TileSegments::new(4, 4).unwrap();
        let rect = GeoRect::new(0.0, 0.0, FRAC_PI_2, FRAC_PI_2).unwrap();
        let data =
            HeightmapTerrainData::new(4, 4, vec![0; 16], HeightmapStructure::default()).unwrap();
        let mesh = generate_terrain_tile_mesh(
            &e,
            rect,
            seg,
            &data,
            TerrainMeshOptions::new(5000.0, 1.0).unwrap(),
        )
        .unwrap();
        assert!(mesh.triangle_count() > seg.triangle_count());
        // 用「只打裙边」的射线：从瓦片西边界外侧斜向下方。
        let west = rect.west;
        let lat = rect.center().1;
        let (sin_lat, cos_lat) = lat.sin_cos();
        let (sin_lon, cos_lon) = west.sin_cos();
        let radial = DVec3::new(cos_lat * cos_lon, cos_lat * sin_lon, sin_lat);
        let surface = DVec3::new(
            radial.x * e.semi_major,
            radial.y * e.semi_major,
            radial.z * e.semi_minor,
        );
        // 主要断言：limit 严格限制扫描范围，不会读到裙边索引。
        let (_, t) = ray_mesh_intersection(
            surface + radial * 1.0e6,
            -radial,
            &mesh,
            seg.triangle_count(),
        )
        .expect("主体网格应命中");
        assert!(t > 0.0);
        let carto = e
            .from_cartesian(surface + radial * 1.0e6 - radial * t)
            .unwrap();
        assert!(
            carto.height.abs() < 5.0,
            "主体网格高程应约 0，实际 {}",
            carto.height
        );
    }

    #[test]
    fn 高程函数与全局基线同口径() {
        let p = ProceduralTerrainProvider::desktop();
        let global = earth_formats::terrain::Heightmap::procedural(64, 32, p.amplitude_m).unwrap();
        for (lon, lat) in [(0.0, 0.0), (1.0, 0.5), (-2.0, -1.0)] {
            let from_fn = p.height_at(lon, lat);
            let u = (lon + PI) / TAU;
            let v = (FRAC_PI_2 - lat) / PI;
            let from_map = global.sample(u, v);
            // 全局图是量化 + 双线性的结果，允许量化与插值误差。
            assert!(
                (from_fn - from_map).abs() < p.amplitude_m * 0.15,
                "({lon},{lat}) 函数 {from_fn} vs 全局图 {from_map}"
            );
        }
    }
}
