//! 逐瓦片高程数据：对标 CesiumJS 1.146 的 `HeightmapTerrainData`。
//!
//! # 与 [`crate::terrain::Heightmap`] 的区别（这是本模块存在的理由）
//!
//! `Heightmap` 是**一张覆盖全球的高程图**，所有瓦片按全局经纬度查询
//! 同一张图；这里的数据是**每个瓦片一张**，瓦片只按局部 `u`/`v ∈ [0,1]`
//! 采样自己的格点：
//!
//! | | `Heightmap`（全局图） | `HeightmapTerrainData`（逐瓦片） |
//! |---|---|---|
//! | `u` 方向 | **环绕**（`u=1` 回到 `u=0`） | **钳制**（`u=1` 是最后一列） |
//! | 边界连续 | 天然连续 | 靠相邻瓦片共享格点值 + 裙边 |
//! | 分辨率 | 全球固定 | 随瓦片层级变化 |
//! | 子瓦片 | 不适用 | `child_tile_mask` 决定是否有独立数据 |
//! | 水印 | 无 | 可选方形 `water_mask` |
//!
//! Cesium 的 heightmap 是"row-major order from north to south and west to
//! east"，即 `v=0` 在北、`u=0` 在西；本模块与之逐字一致。
//!
//! # `childTileMask` 语义
//!
//! 默认 `15`，四个子瓦片都存在。位值：`1` = 西南、`2` = 东南、
//! `4` = 西北、`8` = 东北（Cesium 文档原表）。某位清零时，该子瓦片
//! **不请求独立几何，而是从父瓦片 `upsample`**。这就是 Cesium 的
//! `TerrainProvider.getTileDataAvailable` 与 `heightmapTerrainQuality`
//! 之外的另一条 LOD 控制链，也是"完整逐瓦片 provider"区别于
//! "单张全局图"的核心。
//!
//! # 上采样
//!
//! [`HeightmapTerrainData::upsample`] 对标 Cesium 的
//! `upsample(tilingScheme, thisX, thisY, thisLevel, descendantX,
//! descendantY, descendantLevel)`：Cesium 用瓦片坐标算后代在祖先里的
//! 归一化偏移，这里直接接收祖先与后代的经纬度矩形（等价，且不把
//! `TilingScheme` 的细节拖进纯格式层）。结果 `createdByUpsampling = true`、
//! `childTileMask = 0`，表示更深的层级继续上采样。

use crate::FormatError;
use crate::terrain::HeightmapStructure;
use crate::tile_mesh::GeoRect;

/// 四个子瓦片都存在（Cesium `HeightmapTerrainData` 的默认 `childTileMask`）。
pub const CHILD_TILE_MASK_ALL: u8 = 15;
/// 四个子瓦片都没有独立数据（全部从父级上采样）。
pub const CHILD_TILE_MASK_NONE: u8 = 0;

/// 水印方形边长上限，防止误传超大数组把内存打满。
const MAX_WATER_MASK_SIDE: usize = 512;

/// 单个瓦片的量化高程图。
#[derive(Debug, Clone, PartialEq)]
pub struct HeightmapTerrainData {
    width: u32,
    height: u32,
    samples: Vec<u16>,
    structure: HeightmapStructure,
    child_tile_mask: u8,
    /// 方形水印，`water_side × water_side`，行优先（北 → 南）。
    water_mask: Option<Vec<u8>>,
    water_side: u32,
    created_by_upsampling: bool,
    min_height: f64,
    max_height: f64,
}

impl HeightmapTerrainData {
    /// 由量化样本构造，使用 Cesium 默认 `childTileMask = 15`、无水印。
    pub fn new(
        width: u32,
        height: u32,
        samples: Vec<u16>,
        structure: HeightmapStructure,
    ) -> Result<Self, FormatError> {
        Self::new_with_options(
            width,
            height,
            samples,
            structure,
            CHILD_TILE_MASK_ALL,
            None,
            false,
        )
    }

    /// 完整构造，可指定子瓦片位掩码、水印与"上采样产生"标记。
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_options(
        width: u32,
        height: u32,
        samples: Vec<u16>,
        structure: HeightmapStructure,
        child_tile_mask: u8,
        water_mask: Option<Vec<u8>>,
        created_by_upsampling: bool,
    ) -> Result<Self, FormatError> {
        if width < 2 || height < 2 {
            return Err(FormatError::param("高程图宽高至少为 2"));
        }
        let expected = (width as usize)
            .checked_mul(height as usize)
            .ok_or_else(|| FormatError::param("高程图尺寸溢出"))?;
        if samples.len() != expected {
            return Err(FormatError::param(format!(
                "样本数 {} 与 {}×{} 不匹配",
                samples.len(),
                width,
                height
            )));
        }
        // 结构体字面量可绕过 HeightmapStructure::new，这里重新校验。
        HeightmapStructure::new(structure.height_scale, structure.height_offset)?;
        if child_tile_mask > CHILD_TILE_MASK_ALL {
            return Err(FormatError::param("childTileMask 只能是低 4 位"));
        }
        let (water_side, water) = validate_water_mask(water_mask)?;

        let mut min_height = f64::INFINITY;
        let mut max_height = f64::NEG_INFINITY;
        for &q in &samples {
            let h = structure.decode(q);
            if !h.is_finite() {
                return Err(FormatError::param("解码高程非有限数"));
            }
            min_height = min_height.min(h);
            max_height = max_height.max(h);
        }

        Ok(Self {
            width,
            height,
            samples,
            structure,
            child_tile_mask,
            water_mask: water,
            water_side,
            created_by_upsampling,
            min_height,
            max_height,
        })
    }

    /// 设置子瓦片位掩码。
    pub fn with_child_tile_mask(mut self, mask: u8) -> Result<Self, FormatError> {
        if mask > CHILD_TILE_MASK_ALL {
            return Err(FormatError::param("childTileMask 只能是低 4 位"));
        }
        self.child_tile_mask = mask;
        Ok(self)
    }

    /// 设置方形水印（255 = 水，0 = 陆，中间值平滑过渡）。
    pub fn with_water_mask(mut self, mask: Vec<u8>) -> Result<Self, FormatError> {
        let (side, water) = validate_water_mask(Some(mask))?;
        self.water_side = side;
        self.water_mask = water;
        Ok(self)
    }

    /// 列数（西 → 东）。
    pub fn width(&self) -> u32 {
        self.width
    }

    /// 行数（北 → 南）。
    pub fn height(&self) -> u32 {
        self.height
    }

    /// 解码结构。
    pub fn structure(&self) -> HeightmapStructure {
        self.structure
    }

    /// 原始量化样本（行优先，北 → 南）。
    ///
    /// 给需要自己做反量化/统计的调用方（例如把真实 DEM 与程序化高程
    /// 逐点比较）。返回切片而不是复制：样本可能有 65×65×瓦片数那么多。
    pub fn samples(&self) -> &[u16] {
        &self.samples
    }

    /// 子瓦片位掩码。
    pub fn child_tile_mask(&self) -> u8 {
        self.child_tile_mask
    }

    /// 是否带水印（Cesium `TerrainProvider.hasWaterMask` 的逐瓦片来源）。
    pub fn has_water_mask(&self) -> bool {
        self.water_mask.is_some()
    }

    /// 水印方形边长；无水印时为 0。
    pub fn water_side(&self) -> u32 {
        self.water_side
    }

    /// 是否由上采样产生（Cesium `wasCreatedByUpsampling`）。
    pub fn was_created_by_upsampling(&self) -> bool {
        self.created_by_upsampling
    }

    /// 最低 / 最高高程（米）。
    pub fn min_height(&self) -> f64 {
        self.min_height
    }

    /// 最高高程（米）。
    pub fn max_height(&self) -> f64 {
        self.max_height
    }

    /// 读取格点 `(x, y)` 的解码高程，不插值。
    pub fn at(&self, x: u32, y: u32) -> Option<f64> {
        if x >= self.width || y >= self.height {
            return None;
        }
        let idx = y as usize * self.width as usize + x as usize;
        self.samples.get(idx).map(|&q| self.structure.decode(q))
    }

    /// 瓦片局部双线性采样：`u` 西→东、`v` 北→南，两端**钳制不环绕**。
    ///
    /// 格点是端点格点（`u=0` 第一列、`u=1` 最后一列），与 Cesium
    /// `interpolateHeight` 在瓦片矩形内插值的语义一致。相邻瓦片共享
    /// 边界格点值，因此不会出现高程跳变；这也是本项目不用 Cesium
    /// `skirtHeight` 之外的额外缝合手段仍能连续的原因。
    pub fn sample(&self, u: f64, v: f64) -> f64 {
        if !(u.is_finite() && v.is_finite()) {
            return f64::NAN;
        }
        let x = u.clamp(0.0, 1.0) * (self.width - 1) as f64;
        let y = v.clamp(0.0, 1.0) * (self.height - 1) as f64;
        let x0 = x.floor() as u32;
        let y0 = y.floor() as u32;
        let fx = x - x0 as f64;
        let fy = y - y0 as f64;
        let x1 = (x0 + 1).min(self.width - 1);
        let y1 = (y0 + 1).min(self.height - 1);
        let h00 = self.at(x0, y0).unwrap_or(0.0);
        let h10 = self.at(x1, y0).unwrap_or(0.0);
        let h01 = self.at(x0, y1).unwrap_or(0.0);
        let h11 = self.at(x1, y1).unwrap_or(0.0);
        let top = h00 + (h10 - h00) * fx;
        let bottom = h01 + (h11 - h01) * fx;
        top + (bottom - top) * fy
    }

    /// 按经纬度插值高程，对标 Cesium `interpolateHeight(rectangle, lon, lat)`。
    ///
    /// Cesium 在矩形外会**外推**（文档明确说"likely wildly incorrect"）；
    /// 本项目用 [`Self::sample`] 的钳制语义，越界返回边界高程，避免
    /// 拾取/网格生成时产生飞出去的顶点。这是有意的安全差异。
    pub fn interpolate_height(&self, rect: GeoRect, lon: f64, lat: f64) -> f64 {
        let u = (lon - rect.west) / rect.width();
        let v = (rect.north - lat) / rect.height();
        self.sample(u, v)
    }

    /// 采样方形水印（255 = 水，0 = 陆），无水印时恒返回 0（陆地）。
    pub fn water_at(&self, u: f64, v: f64) -> u8 {
        let Some(mask) = &self.water_mask else {
            return 0;
        };
        let side = self.water_side;
        let x = (u.clamp(0.0, 1.0) * (side - 1) as f64).round() as u32;
        let y = (v.clamp(0.0, 1.0) * (side - 1) as f64).round() as u32;
        mask.get((y * side + x) as usize).copied().unwrap_or(0)
    }

    /// 判断某个子瓦片是否有独立数据，对标 Cesium `isChildAvailable`。
    ///
    /// `child_x`/`child_y` 应是 `this_x`/`this_y` 的四个直接子瓦片坐标；
    /// 非子坐标时按 Cesium 语义返回**东南**子瓦片的可用性。
    /// 本项目 `TileId.y` 从南向北，因此 `child_y` 偶数 = 南。
    pub fn is_child_available(&self, this_x: u32, this_y: u32, child_x: u32, child_y: u32) -> bool {
        let is_child = match (this_x.checked_mul(2), this_y.checked_mul(2)) {
            (Some(bx), Some(by)) => {
                (child_x == bx || child_x == bx + 1) && (child_y == by || child_y == by + 1)
            }
            _ => false,
        };
        let bit = if !is_child {
            2 // 东南，与 Cesium 文档一致
        } else {
            let east = child_x & 1 == 1;
            let north = child_y & 1 == 1;
            match (east, north) {
                (false, false) => 1, // 西南
                (true, false) => 2,  // 东南
                (false, true) => 4,  // 西北
                (true, true) => 8,   // 东北
            }
        };
        self.child_tile_mask & bit != 0
    }

    /// 上采样出后代瓦片的高程数据，对标 Cesium `HeightmapTerrainData.upsample`。
    ///
    /// `parent` 是本数据覆盖的瓦片矩形，`descendant` 是后代瓦片矩形
    /// （必须是 `parent` 的子矩形）。对每个输出格点计算全局经纬度，
    /// 反算回 `parent` 的局部 `u`/`v`，用 [`Self::sample`] 双线性取值，
    /// 再量化回 `u16`。结果的 `childTileMask = 0`、
    /// `createdByUpsampling = true`，表示更深层继续上采样。
    ///
    /// 水印按同样的局部映射最近邻重采样，边长沿用父级方形边长。
    pub fn upsample(
        &self,
        parent: GeoRect,
        descendant: GeoRect,
        out_width: u32,
        out_height: u32,
    ) -> Result<Self, FormatError> {
        if out_width < 2 || out_height < 2 {
            return Err(FormatError::param("上采样输出宽高至少为 2"));
        }
        parent.validate()?;
        descendant.validate()?;
        if descendant.west < parent.west - 1e-9
            || descendant.east > parent.east + 1e-9
            || descendant.south < parent.south - 1e-9
            || descendant.north > parent.north + 1e-9
        {
            return Err(FormatError::param("后代矩形必须落在祖先矩形内"));
        }
        let expected = (out_width as usize)
            .checked_mul(out_height as usize)
            .ok_or_else(|| FormatError::param("上采样尺寸溢出"))?;
        let max_q = f64::from(u16::MAX);
        let mut samples = Vec::with_capacity(expected);

        for iy in 0..out_height {
            let v = iy as f64 / (out_height - 1) as f64;
            let lat = descendant.north - v * descendant.height();
            for ix in 0..out_width {
                let u = ix as f64 / (out_width - 1) as f64;
                let lon = descendant.west + u * descendant.width();
                let up = (lon - parent.west) / parent.width();
                let vp = (parent.north - lat) / parent.height();
                let h = self.sample(up, vp);
                if !h.is_finite() {
                    return Err(FormatError::param("上采样得到非有限高程"));
                }
                let q = ((h - self.structure.height_offset) / self.structure.height_scale)
                    .round()
                    .clamp(0.0, max_q) as u16;
                samples.push(q);
            }
        }

        let water = self.water_mask.as_ref().map(|_| {
            let side = self.water_side.max(2);
            let mut out = Vec::with_capacity((side * side) as usize);
            for iy in 0..side {
                let v = iy as f64 / (side - 1) as f64;
                let lat = descendant.north - v * descendant.height();
                for ix in 0..side {
                    let u = ix as f64 / (side - 1) as f64;
                    let lon = descendant.west + u * descendant.width();
                    let up = (lon - parent.west) / parent.width();
                    let vp = (parent.north - lat) / parent.height();
                    out.push(self.water_at(up, vp));
                }
            }
            out
        });

        Self::new_with_options(
            out_width,
            out_height,
            samples,
            self.structure,
            CHILD_TILE_MASK_NONE,
            water,
            true,
        )
    }
}

/// 校验水印是方形数组，返回 `(边长, 数据)`。
fn validate_water_mask(mask: Option<Vec<u8>>) -> Result<(u32, Option<Vec<u8>>), FormatError> {
    let Some(m) = mask else {
        return Ok((0, None));
    };
    let len = m.len();
    let side = (len as f64).sqrt() as usize;
    if len < 4 || side * side != len || side > MAX_WATER_MASK_SIDE {
        return Err(FormatError::param("waterMask 必须是边长 ≥2 的方形数组"));
    }
    Ok((side as u32, Some(m)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::{FRAC_PI_2, PI};

    fn ramp() -> HeightmapTerrainData {
        // 3×2：第一行 0,100,200；第二行 300,400,500
        HeightmapTerrainData::new(
            3,
            2,
            vec![0, 100, 200, 300, 400, 500],
            HeightmapStructure::default(),
        )
        .unwrap()
    }

    fn rect(w: f64, s: f64, e: f64, n: f64) -> GeoRect {
        GeoRect::new(w, s, e, n).unwrap()
    }

    #[test]
    fn 默认值与cesium一致() {
        let d = ramp();
        assert_eq!(d.child_tile_mask(), CHILD_TILE_MASK_ALL);
        assert!(!d.has_water_mask());
        assert!(!d.was_created_by_upsampling());
        assert_eq!(d.min_height(), 0.0);
        assert_eq!(d.max_height(), 500.0);
        assert_eq!(d.width(), 3);
        assert_eq!(d.height(), 2);
    }

    #[test]
    fn 局部采样钳制且不环绕() {
        let d = ramp();
        assert!((d.sample(0.0, 0.0) - 0.0).abs() < 1e-12);
        assert!((d.sample(1.0, 0.0) - 200.0).abs() < 1e-12, "u=1 是最后一列");
        assert!((d.sample(0.0, 1.0) - 300.0).abs() < 1e-12);
        assert!((d.sample(1.0, 1.0) - 500.0).abs() < 1e-12);
        assert!((d.sample(0.5, 0.5) - 250.0).abs() < 1e-9);
        // 越界钳制，不外推、不环绕
        assert!((d.sample(-1.0, 0.0) - 0.0).abs() < 1e-12);
        assert!((d.sample(3.0, 0.0) - 200.0).abs() < 1e-12);
        assert!(d.sample(f64::NAN, 0.0).is_nan());
        assert!(d.at(3, 0).is_none());
    }

    #[test]
    fn 经纬度插值与局部uv一致且越界不外推() {
        let d = ramp();
        let r = rect(0.0, 0.0, FRAC_PI_2, FRAC_PI_2);
        assert!((d.interpolate_height(r, 0.0, FRAC_PI_2) - d.sample(0.0, 0.0)).abs() < 1e-9);
        assert!(
            (d.interpolate_height(r, FRAC_PI_2 / 2.0, FRAC_PI_2 / 2.0) - d.sample(0.5, 0.5)).abs()
                < 1e-9
        );
        // Cesium 在矩形外会外推；本项目钳制到边界值
        assert!((d.interpolate_height(r, PI, FRAC_PI_2) - 200.0).abs() < 1e-9);
    }

    #[test]
    fn 子瓦片位掩码语义() {
        let d = ramp().with_child_tile_mask(1 | 8).unwrap(); // 只有 SW 与 NE
        assert!(d.is_child_available(1, 1, 2, 2)); // SW
        assert!(!d.is_child_available(1, 1, 3, 2)); // SE
        assert!(!d.is_child_available(1, 1, 2, 3)); // NW
        assert!(d.is_child_available(1, 1, 3, 3)); // NE
        // 非子坐标返回 SE 位的可用性
        assert!(!d.is_child_available(1, 1, 99, 99));
        let all = ramp();
        for (x, y) in [(2, 2), (3, 2), (2, 3), (3, 3)] {
            assert!(all.is_child_available(1, 1, x, y));
        }
        assert!(ramp().with_child_tile_mask(16).is_err());
    }

    #[test]
    fn 方形水印采样() {
        // 2×2 水印：左上陆(0)、右上水(255)、左下陆(0)、右下水(255)
        let d = ramp().with_water_mask(vec![0, 255, 0, 255]).unwrap();
        assert!(d.has_water_mask());
        assert_eq!(d.water_side(), 2);
        assert_eq!(d.water_at(0.0, 0.0), 0);
        assert_eq!(d.water_at(1.0, 0.0), 255);
        assert_eq!(d.water_at(1.0, 1.0), 255);
        assert_eq!(d.water_at(0.0, 1.0), 0);
        assert_eq!(d.water_at(-5.0, 0.0), 0);
        assert!(ramp().with_water_mask(vec![0, 1, 2]).is_err());
        assert!(ramp().with_water_mask(vec![0; 7]).is_err());
        assert!(ramp().with_water_mask(vec![0; 9]).is_ok(), "3×3 是合法方形");
    }

    #[test]
    fn 常量高程上采样仍是常量且标记为上采样() {
        let c =
            HeightmapTerrainData::new(4, 4, vec![100; 16], HeightmapStructure::default()).unwrap();
        let parent = rect(0.0, 0.0, FRAC_PI_2, FRAC_PI_2);
        let child = rect(0.0, 0.0, FRAC_PI_2 / 2.0, FRAC_PI_2 / 2.0);
        let up = c.upsample(parent, child, 8, 8).unwrap();
        assert!(up.was_created_by_upsampling());
        assert_eq!(up.child_tile_mask(), CHILD_TILE_MASK_NONE);
        assert_eq!(up.width(), 8);
        assert_eq!(up.height(), 8);
        assert_eq!(up.min_height(), 100.0);
        assert_eq!(up.max_height(), 100.0);
        for q in &up.samples {
            assert_eq!(*q, 100);
        }
    }

    #[test]
    fn 斜坡上采样子图端点与祖先对应位置一致() {
        let parent = rect(0.0, 0.0, FRAC_PI_2, FRAC_PI_2);
        // 子矩形取父的西南 1/4（注意 y 从南到北，SW 是 y 较小）
        let child = rect(0.0, 0.0, FRAC_PI_2 / 2.0, FRAC_PI_2 / 2.0);
        let up = ramp().upsample(parent, child, 5, 5).unwrap();
        // 子图 u=0,v=1（西南角）→ 父 up=0, vp=1 → 300
        assert!((up.at(0, 4).unwrap() - 300.0).abs() < 1e-9);
        // 子图 u=1,v=0（东北角）→ 父 up=0.5, vp=0.5 → 250
        assert!((up.at(4, 0).unwrap() - 250.0).abs() < 1e-9);
        // 上采样不应凭空产生超出祖先范围的高程
        assert!(up.min_height() >= ramp().min_height() - 1e-9);
        assert!(up.max_height() <= ramp().max_height() + 1e-9);
    }

    #[test]
    fn 水印随上采样重采样() {
        let d = ramp().with_water_mask(vec![0, 255, 0, 255]).unwrap();
        let parent = rect(0.0, 0.0, FRAC_PI_2, FRAC_PI_2);
        let child = rect(0.0, 0.0, FRAC_PI_2 / 2.0, FRAC_PI_2 / 2.0);
        let up = d.upsample(parent, child, 4, 4).unwrap();
        assert!(up.has_water_mask());
        assert_eq!(up.water_side(), 2);
        // 子矩形落在父的左半（up ∈ [0,0.5]）。父水印右列是水，
        // 上采样按局部映射重采样后，子图右列仍带水标记。
        assert_eq!(up.water_at(0.0, 0.0), 0);
        assert_eq!(up.water_at(0.0, 1.0), 0);
        assert_eq!(up.water_at(1.0, 1.0), 255);
    }

    #[test]
    fn 上采样拒绝越界后代与非法尺寸() {
        let d = ramp();
        let parent = rect(0.0, 0.0, FRAC_PI_2, FRAC_PI_2);
        // 完全落在父矩形西侧（不跨 0° 接缝，故能通过 GeoRect 校验），
        // 由「后代必须落在祖先内」这条拒绝。
        assert!(
            d.upsample(parent, rect(-0.5, 0.0, -0.1, 0.4), 4, 4)
                .is_err()
        );
        assert!(d.upsample(parent, parent, 1, 4).is_err());
        assert!(d.upsample(parent, parent, 4, 1).is_err());
    }

    #[test]
    fn 构造校验与全局高程图的差异() {
        assert!(HeightmapTerrainData::new(1, 4, vec![0; 4], Default::default()).is_err());
        assert!(HeightmapTerrainData::new(4, 4, vec![0; 15], Default::default()).is_err());
        assert!(
            HeightmapTerrainData::new_with_options(
                4,
                4,
                vec![0; 16],
                HeightmapStructure::default(),
                16,
                None,
                false,
            )
            .is_err()
        );
        // 全局图 u=0 与 u=1 相同（环绕）；逐瓦片图 u=1 是最后一列
        let global = crate::terrain::Heightmap::new(
            4,
            2,
            vec![0, 10, 20, 30, 40, 50, 60, 70],
            Default::default(),
        )
        .unwrap();
        let per_tile = HeightmapTerrainData::new(
            4,
            2,
            vec![0, 10, 20, 30, 40, 50, 60, 70],
            HeightmapStructure::default(),
        )
        .unwrap();
        assert!((global.sample(0.0, 0.0) - global.sample(1.0, 0.0)).abs() < 1e-9);
        assert!((per_tile.sample(0.0, 0.0) - per_tile.sample(1.0, 0.0)).abs() > 1e-9);
    }
}
