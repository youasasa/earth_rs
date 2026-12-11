//! 地形高程数据层：对标 CesiumJS 1.146 的 `HeightmapTerrainData`。
//!
//! # 为什么是「量化高程 + 双线性采样」
//!
//! Cesium 的 `HeightmapTerrainData` 接收一个整型 `TypedArray`（通常
//! `Uint16Array`），配合 `structure` 里的 `heightScale` / `heightOffset`
//! 还原成米制高程：
//!
//! ```text
//! height = sample * heightScale + heightOffset
//! ```
//!
//! 这样做的原因是地形瓦片要在网络上传输，量化后体积只有浮点的一半；
//! 而且 `heightOffset` 让 `Uint16Array` 也能表达海沟等负高程。本模块沿用
//! 完全相同的语义，只是省掉了 Cesium 的 `stride` / `elementsPerHeight` /
//! `isBigEndian`（Rust 侧直接用 `u16`，字节序由 PPM/磁盘层负责）。
//!
//! # 本模块与逐瓦片版本的分工
//!
//! Cesium 的高程图是**每个地形瓦片一张**，瓦片之间靠边界顶点共享 +
//! `skirtHeight` 裙边消除裂缝，并由 `TerrainProvider` 按 LOD 拉取、
//! `childTileMask` 控制上采样。
//!
//! - [`Heightmap`]（本文件）是一张**覆盖全球的单张高程图**：所有
//!   Geographic 瓦片按经纬度查询同一张图，经度环绕、纬度钳制。好处是
//!   边界天然连续、不需要裙边、纯 CPU 零网络依赖；代价是分辨率全局固定，
//!   拉近时不会换更细的地形瓦片。它是「地形位移能力」的基线。
//! - [`HeightmapTerrainData`]（[`crate::heightmap_terrain`]）才是逐瓦片版本，
//!   带 `childTileMask` / `waterMask` / `upsample`，由
//!   `earth-engine::terrain::TerrainProvider` 按 LOD 拉取并生成带裙边网格。
//!
//! 两者共用 [`HeightmapStructure`] 的解码语义，因此 A/B 对比时高程尺度一致。
//!
//! 经度方向按 `u` 环绕采样（`-π` 与 `π` 是同一条经线），纬度方向钳制，
//! 这样 0° 经线与 ±180° 处都不会出现高程不连续带。
//!
//! # 典型 Cesium 参数口径
//!
//! `HeightmapTerrainData` 默认 `heightScale = 1.0`、`heightOffset = 0.0`；
//! 真实地形服务（如 `CesiumTerrainProvider` 的 quantized-mesh）会把
//! 高程量化到 `[-1000, 9000]` 米量级，并带 `waterMask` 标记水域。
//! 本模块的 [`Heightmap::procedural`] 用 `amplitude_m` 显式给出高程范围，
//! 便于在 A/B 出图里控制起伏幅度。

use std::f64::consts::{FRAC_PI_2, PI, TAU};

use crate::FormatError;

// 逐瓦片高程数据与全局高程图同属地基层；放在 `terrain` 命名空间下，
// 让上层只需要认 `earth_formats::terrain::*`。
pub use crate::heightmap_terrain::{
    CHILD_TILE_MASK_ALL, CHILD_TILE_MASK_NONE, HeightmapTerrainData,
};

/// 量化高程的解码结构，对标 Cesium `HeightmapTerrainData.structure`。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeightmapStructure {
    /// 每个量化单位代表的米数。
    pub height_scale: f64,
    /// 解码后叠加的基准高程（米），用于表达负高程。
    pub height_offset: f64,
}

impl HeightmapStructure {
    /// 构造并校验：`height_scale` 必须为正的有限数。
    pub fn new(height_scale: f64, height_offset: f64) -> Result<Self, FormatError> {
        if !height_scale.is_finite() || !height_offset.is_finite() || height_scale <= 0.0 {
            return Err(FormatError::param(
                "height_scale 必须为正的有限数，height_offset 必须为有限数",
            ));
        }
        Ok(Self {
            height_scale,
            height_offset,
        })
    }

    /// 解码单个量化样本为米制高程。
    pub fn decode(&self, sample: u16) -> f64 {
        f64::from(sample) * self.height_scale + self.height_offset
    }
}

impl Default for HeightmapStructure {
    /// 与 Cesium 的默认 `structure` 一致（1 米 / 单位，无偏移）。
    fn default() -> Self {
        Self {
            height_scale: 1.0,
            height_offset: 0.0,
        }
    }
}

/// 覆盖全球的量化高程图。
///
/// `u ∈ [0, 1]` 对应经度 `-π → π`（环绕），`v ∈ [0, 1]` 对应纬度
/// `π/2 → -π/2`（北 → 南，与 Cesium heightmap 的行序一致）。
#[derive(Debug, Clone, PartialEq)]
pub struct Heightmap {
    width: u32,
    height: u32,
    samples: Vec<u16>,
    structure: HeightmapStructure,
    min_height: f64,
    max_height: f64,
}

impl Heightmap {
    /// 由量化样本构造。
    ///
    /// 要求 `width, height ≥ 2` 且 `samples.len() == width * height`。
    /// 用 `usize::checked_mul` 防止超大尺寸溢出后误判长度合法。
    pub fn new(
        width: u32,
        height: u32,
        samples: Vec<u16>,
        structure: HeightmapStructure,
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
            min_height,
            max_height,
        })
    }

    /// 列数（经度方向样本数）。
    pub fn width(&self) -> u32 {
        self.width
    }

    /// 行数（纬度方向样本数）。
    pub fn height(&self) -> u32 {
        self.height
    }

    /// 解码结构。
    pub fn structure(&self) -> HeightmapStructure {
        self.structure
    }

    /// 最低高程（米）。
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

    /// 双线性采样。
    ///
    /// `u` 环绕（经度周期），`v` 钳制到 `[0, 1]`（南北极不环绕）。
    /// 非有限的 `u` / `v` 直接返回 `NaN`，由调用方负责拒绝非有限顶点，
    /// 这里不做静默修正。
    pub fn sample(&self, u: f64, v: f64) -> f64 {
        if !(u.is_finite() && v.is_finite()) {
            return f64::NAN;
        }
        let w = self.width;
        let h = self.height;

        // 经度方向把样本当成周期性格点：u=1 与 u=0 采到同一个值。
        let x = u.rem_euclid(1.0) * w as f64;
        let x0 = x.floor() as u32;
        let fx = x - x0 as f64;
        let x1 = (x0 + 1) % w;

        // 纬度方向把样本当成端点格点：v=0 是第一行，v=1 是最后一行。
        let y = v.clamp(0.0, 1.0) * (h - 1) as f64;
        let y0 = y.floor() as u32;
        let fy = y - y0 as f64;
        let y1 = (y0 + 1).min(h - 1);

        let h00 = self.at(x0, y0).unwrap_or(0.0);
        let h10 = self.at(x1, y0).unwrap_or(0.0);
        let h01 = self.at(x0, y1).unwrap_or(0.0);
        let h11 = self.at(x1, y1).unwrap_or(0.0);
        let top = h00 + (h10 - h00) * fx;
        let bottom = h01 + (h11 - h01) * fx;
        top + (bottom - top) * fy
    }

    /// 按经纬度（弧度）采样，内部转换成全局 `u` / `v`。
    pub fn sample_lonlat(&self, lon: f64, lat: f64) -> f64 {
        let u = (lon + PI) / TAU;
        let v = (FRAC_PI_2 - lat) / PI;
        self.sample(u, v)
    }

    /// 生成一张**程序化**高程图，用于 A/B 出图与自测，不依赖外部数据。
    ///
    /// 高程由几个不同频率的经纬正弦叠加，海平面以上按 `amplitude_m`
    /// 缩放、以下压成浅海盆；最终量化到 `u16`，解码后落在
    /// `[-amplitude_m, amplitude_m]`。
    pub fn procedural(width: u32, height: u32, amplitude_m: f64) -> Result<Self, FormatError> {
        if !(amplitude_m.is_finite() && amplitude_m > 0.0) {
            return Err(FormatError::param("高程幅度必须为正的有限数"));
        }
        if width < 2 || height < 2 {
            return Err(FormatError::param("高程图宽高至少为 2"));
        }
        let expected = (width as usize)
            .checked_mul(height as usize)
            .ok_or_else(|| FormatError::param("高程图尺寸溢出"))?;
        let max_q = f64::from(u16::MAX);
        let structure = HeightmapStructure::new(2.0 * amplitude_m / max_q, -amplitude_m)?;

        let mut samples = Vec::with_capacity(expected);
        for iy in 0..height {
            let lat = FRAC_PI_2 - PI * (iy as f64 / (height - 1) as f64);
            for ix in 0..width {
                let lon = -PI + TAU * (ix as f64 / width as f64);
                let wave = 0.55 * (3.0 * lon + 1.3).sin() * (2.5 * lat).cos()
                    + 0.30 * (7.0 * lon - 0.7).sin() * (5.0 * lat + 0.4).cos()
                    + 0.15 * (11.0 * lon + 1.1).cos() * (4.0 * lat).sin();
                let land = wave - 0.12;
                let h = if land > 0.0 {
                    amplitude_m * land
                } else {
                    amplitude_m * 0.25 * land
                }
                .clamp(-amplitude_m, amplitude_m);
                let q = ((h + amplitude_m) / (2.0 * amplitude_m) * max_q)
                    .round()
                    .clamp(0.0, max_q) as u16;
                samples.push(q);
            }
        }
        Self::new(width, height, samples, structure)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn 解码结构默认值对齐基线() {
        let s = HeightmapStructure::default();
        assert_eq!(s.height_scale, 1.0);
        assert_eq!(s.height_offset, 0.0);
        assert_eq!(s.decode(100), 100.0);
        assert!(HeightmapStructure::new(0.0, 0.0).is_err());
        assert!(HeightmapStructure::new(f64::NAN, 0.0).is_err());
        assert!(HeightmapStructure::new(1.0, f64::INFINITY).is_err());
    }

    #[test]
    fn 量化偏移能表达负高程() {
        // 1 单位 = 2 米，偏移 -1000 米 → 0 对应 -1000，1000 对应 +1000。
        let s = HeightmapStructure::new(2.0, -1000.0).unwrap();
        assert_eq!(s.decode(0), -1000.0);
        assert_eq!(s.decode(500), 0.0);
        assert_eq!(s.decode(1000), 1000.0);
    }

    #[test]
    fn 构造校验尺寸与样本数() {
        assert!(Heightmap::new(1, 4, vec![0; 4], Default::default()).is_err());
        assert!(Heightmap::new(4, 1, vec![0; 4], Default::default()).is_err());
        assert!(Heightmap::new(4, 4, vec![0; 15], Default::default()).is_err());
        assert!(Heightmap::new(4, 4, vec![0; 16], Default::default()).is_ok());
        let bad = HeightmapStructure {
            height_scale: 0.0,
            height_offset: 0.0,
        };
        assert!(Heightmap::new(4, 4, vec![0; 16], bad).is_err());
    }

    #[test]
    fn 格点读取与极值() {
        // 2×2：0, 100, 200, 300（行优先，第一行在北）。
        let hm = Heightmap::new(2, 2, vec![0, 100, 200, 300], Default::default()).unwrap();
        assert_eq!(hm.at(0, 0), Some(0.0));
        assert_eq!(hm.at(1, 0), Some(100.0));
        assert_eq!(hm.at(0, 1), Some(200.0));
        assert_eq!(hm.at(1, 1), Some(300.0));
        assert!(hm.at(2, 0).is_none());
        assert_eq!(hm.min_height(), 0.0);
        assert_eq!(hm.max_height(), 300.0);
        assert_eq!(hm.width(), 2);
        assert_eq!(hm.height(), 2);
    }

    #[test]
    fn 双线性插值取中点和边缘() {
        let hm = Heightmap::new(2, 2, vec![0, 100, 200, 300], Default::default()).unwrap();
        // u 维度是周期性格点：u=0 → x0=0, fx=0；u=0.5 → x0=1, fx=0 → 100（第一行）。
        assert!((hm.sample(0.0, 0.0) - 0.0).abs() < 1e-12);
        assert!((hm.sample(0.5, 0.0) - 100.0).abs() < 1e-12);
        assert!((hm.sample(0.0, 1.0) - 200.0).abs() < 1e-12);
        assert!((hm.sample(0.5, 1.0) - 300.0).abs() < 1e-12);
        // 中间点：u=0.25 → 0 与 100 的中间 50；v=0.5 → 上下行中间。
        let mid = hm.sample(0.25, 0.5);
        assert!((mid - 150.0).abs() < 1e-9, "中点={mid}");
        // 超出 v 范围钳制，不会返回 NaN 或越界 panic。
        assert!((hm.sample(0.0, 2.0) - 200.0).abs() < 1e-12);
        assert!((hm.sample(0.0, -1.0) - 0.0).abs() < 1e-12);
    }

    #[test]
    fn 经度方向环绕连续() {
        let hm = Heightmap::new(
            4,
            2,
            vec![0, 10, 20, 30, 40, 50, 60, 70],
            Default::default(),
        )
        .unwrap();
        let at_zero = hm.sample(0.0, 0.3);
        let at_one = hm.sample(1.0, 0.3);
        let near_one = hm.sample(1.0 - 1e-12, 0.3);
        assert!((at_zero - at_one).abs() < 1e-9, "u=0 与 u=1 应相同");
        assert!((at_zero - near_one).abs() < 1e-6, "接缝处不应跳变");
        assert!(hm.sample(f64::NAN, 0.5).is_nan());
    }

    #[test]
    fn 经纬度采样与uv采样一致() {
        let hm = Heightmap::procedural(16, 8, 3000.0).unwrap();
        for (lon_deg, lat_deg) in [
            (0.0_f64, 0.0_f64),
            (90.0, 45.0),
            (-180.0, -60.0),
            (179.0, 80.0),
        ] {
            let lon = lon_deg.to_radians();
            let lat = lat_deg.to_radians();
            let u = (lon + PI) / TAU;
            let v = (FRAC_PI_2 - lat) / PI;
            assert!((hm.sample_lonlat(lon, lat) - hm.sample(u, v)).abs() < 1e-9);
        }
    }

    #[test]
    fn 程序化高程落在预期范围且非恒定() {
        let hm = Heightmap::procedural(64, 32, 8000.0).unwrap();
        assert!(hm.min_height() >= -8000.0 - 1e-6);
        assert!(hm.max_height() <= 8000.0 + 1e-6);
        assert!(
            hm.max_height() - hm.min_height() > 1000.0,
            "程序化地形应有明显起伏"
        );
        // 海平面以下有相当比例的样本（海洋），以上也有（陆地）。
        let below = (0..hm.height())
            .flat_map(|y| (0..hm.width()).map(move |x| (x, y)))
            .filter(|&(x, y)| hm.at(x, y).unwrap() < 0.0)
            .count();
        let total = (hm.width() * hm.height()) as usize;
        assert!(below > 0 && below < total, "应同时存在海盆与陆地");
    }

    #[test]
    fn 程序化高程非法参数被拒绝() {
        assert!(Heightmap::procedural(8, 8, 0.0).is_err());
        assert!(Heightmap::procedural(8, 8, -1.0).is_err());
        assert!(Heightmap::procedural(8, 8, f64::NAN).is_err());
        assert!(Heightmap::procedural(1, 8, 100.0).is_err());
    }
}
