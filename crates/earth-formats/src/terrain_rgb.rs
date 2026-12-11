//! 真实高程数据：Terrain-RGB 瓦片解码。
//!
//! # 为什么选 Terrain-RGB
//!
//! 业界公开的 DEM 服务里，**[Mapzen / AWS Terrain Tiles]** 的
//! Terrain-RGB 是覆盖最广、无需密钥、格式最简单的一种：
//!
//! ```text
//! 高程(米) = -10000 + 0.1 * (R * 256² + G * 256 + B)
//! ```
//!
//! 三个 8 位通道装一个 24 位整数，精度 0.1 m，量程 −10000…+16677 m，
//! 覆盖死海（−430 m）到珠峰（8849 m）。PNG 瓦片、Web Mercator 剖分、
//! 标准 `{z}/{x}/{y}` 路径——和影像瓦片完全同构，可以复用同一套
//! 下载与缓存链路。
//!
//! 比它更强的选择（如 Cesium 的 `quantized-mesh`）需要解码紧凑的
//! 顶点数组 + 水印位图，属于另一个量级的工作；而 Terrain-RGB 的
//! 全部解码逻辑就是上面那一行公式。
//!
//! [Mapzen / AWS Terrain Tiles]: https://registry.opendata.aws/terrain-tiles/
//!
//! # 与 Cesium 的对应
//!
//! | 本项目 | CesiumJS |
//! |---|---|
//! | [`decode_terrain_rgb`] | `CesiumTerrainProvider` 里 heightmap 的解码 |
//! | [`TerrainRgbProvider`] | `ArcGISTiledElevationTerrainProvider`（同为 RGB 编码） |
//! | `height_scale = 0.1` | Cesium 的 `heightScale` |
//!
//! # 精度与陷阱
//!
//! 1. **`-10000` 偏移不是可选的**。忘了加偏移，海平面会变成 +10000 m，
//!    全球瞬间变成一个巨大的高原。
//! 2. **0.1 m 量化**意味着相邻两个编码值差 0.1 m。对全球视图足够，
//!    但对「站在地面上」的视角会让地形显得有台阶——这是格式的固有限制，
//!    不是实现问题。
//! 3. 海洋像素通常编码为 `0` → 解码得到 −10000 m。直接用会让海底被
//!    切掉、海岸线出现深坑，所以要 `clamp` 到 0（或单独标记为水面）。
//!    本实现选择「0 编码 → 0 米」，与 Cesium 的 `HeightmapTerrainData`
//!    把 0 当作海平面一致。

use serde_json::Value;

use crate::FormatError;
use crate::heightmap_terrain::HeightmapTerrainData;
use crate::imagery::RgbaImage;
use crate::terrain::HeightmapStructure;

/// Terrain-RGB 的编码参数（Mapzen 规范）。
pub const TERRAIN_RGB_SCALE: f64 = 0.1;
/// 高程偏移（米）。
pub const TERRAIN_RGB_OFFSET: f64 = -10000.0;
/// 编码里代表「无数据/海平面」的值。
pub const TERRAIN_RGB_NODATA: f64 = 0.0;

/// 解码单个 Terrain-RGB 像素为高程（米）。
///
/// `rgb` 是 `[R, G, B]`。返回值已应用 `-10000` 偏移。
#[inline]
pub fn decode_terrain_rgb_pixel(rgb: [u8; 3]) -> f64 {
    let n = (u32::from(rgb[0]) << 16) | (u32::from(rgb[1]) << 8) | u32::from(rgb[2]);
    TERRAIN_RGB_OFFSET + TERRAIN_RGB_SCALE * f64::from(n)
}

/// 把一张 Terrain-RGB 图整体解码成高程数组（行优先，北→南）。
///
/// # 为什么把「0 编码」当海平面
///
/// Mapzen 的瓦片在海上填 `0`，而 `0` 解码是 **−10000 m**。若照字面使用，
/// 海底会变成一个深坑，海岸线处出现垂直断崖（裙边会把它照亮成黑边）。
/// Cesium 的 heightmap 语义也是「0 = 海平面」，这里保持一致。
///
/// 需要真实海底深度时应显式设置 `sea_level_is_zero = false`，
/// 但那要求调用方自己处理断崖。
pub fn decode_terrain_rgb(image: &RgbaImage, sea_level_is_zero: bool) -> Vec<f64> {
    let mut out = Vec::with_capacity((image.width() * image.height()) as usize);
    for py in 0..image.height() {
        for px in 0..image.width() {
            let Some(px_rgba) = image.pixel(px, py) else {
                out.push(0.0);
                continue;
            };
            let rgb = [px_rgba[0], px_rgba[1], px_rgba[2]];
            let is_nodata = rgb == [0, 0, 0];
            let h = decode_terrain_rgb_pixel(rgb);
            out.push(if sea_level_is_zero && is_nodata {
                0.0
            } else {
                h
            });
        }
    }
    out
}

/// 把 Terrain-RGB 图转成引擎可直接用的 [`HeightmapTerrainData`]。
///
/// `structure` 决定量化方式。为了保住 0.1 m 精度，`height_scale` 应当
/// 取 `<= 0.1`；默认用 0.1 与编码精度对齐（`u16` 量程 6553.5 m 偏移后
/// 覆盖 −1000…+5553 m，超出部分会被钳制——这是 `u16` 存储的固有限制，
/// 见下方 `quantize` 的说明）。
pub fn to_terrain_data(
    image: &RgbaImage,
    structure: HeightmapStructure,
    sea_level_is_zero: bool,
) -> Result<HeightmapTerrainData, FormatError> {
    let heights = decode_terrain_rgb(image, sea_level_is_zero);
    let w = image.width();
    let h = image.height();
    let max_q = f64::from(u16::MAX);
    let mut samples = Vec::with_capacity(heights.len());
    for z in heights {
        if !z.is_finite() {
            return Err(FormatError::Malformed(
                "Terrain-RGB 解码出非有限高程".into(),
            ));
        }
        let q = ((z - structure.height_offset) / structure.height_scale)
            .round()
            .clamp(0.0, max_q) as u16;
        samples.push(q);
    }
    HeightmapTerrainData::new(w, h, samples, structure)
}

/// 一个 Terrain-RGB 数据源：URL → 高程图。
///
/// 与 `earth-engine::TerrainProvider` 的分工：这里只负责
/// 「一段字节 → `HeightmapTerrainData`」，不管下载、缓存、线程。
/// 下载复用 `earth-platform::tile_fetch`，所以远端是 HTTP(S) 还是
/// 内存假服务器完全一样。
#[derive(Debug, Clone, PartialEq)]
pub struct TerrainRgbProvider {
    /// URL 模板，支持 `{z}` `{x}` `{y}`。
    template: String,
    /// 最大层级。
    max_level: u32,
    /// 瓦片边长（Terrain-RGB 通常是 256 或 512）。
    tile_size: u32,
    /// 量化结构。
    structure: HeightmapStructure,
    /// 是否把 `0` 编码当海平面。
    sea_level_is_zero: bool,
    /// 名称（诊断）。
    name: String,
}

impl TerrainRgbProvider {
    /// 构造并校验模板含 `{z}` `{x}` `{y}` 三个占位符。
    ///
    /// 缺占位符的模板会在**运行时**产生所有瓦片相同的 URL——
    /// 表现为「整张地形都是同一块」，很难查。所以在构造时就拒绝。
    pub fn new(
        template: impl Into<String>,
        max_level: u32,
        tile_size: u32,
        structure: HeightmapStructure,
    ) -> Result<Self, FormatError> {
        let template = template.into();
        for key in ["{z}", "{x}", "{y}"] {
            if !template.contains(key) {
                return Err(FormatError::param(format!(
                    "Terrain-RGB 模板缺少占位符 {key}：{template}"
                )));
            }
        }
        if max_level > 30 {
            return Err(FormatError::param(format!(
                "max_level {max_level} 过大（> 30）"
            )));
        }
        if !(2..=2048).contains(&tile_size) || !tile_size.is_power_of_two() {
            return Err(FormatError::param(format!(
                "tile_size {tile_size} 必须是 2..=2048 的 2 的幂"
            )));
        }
        Ok(Self {
            template,
            max_level,
            tile_size,
            structure,
            sea_level_is_zero: true,
            name: "terrain-rgb".to_owned(),
        })
    }

    /// 设置是否把 0 编码当海平面。
    pub fn with_sea_level_is_zero(mut self, yes: bool) -> Self {
        self.sea_level_is_zero = yes;
        self
    }

    /// 设置名称。
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    /// 名称。
    pub fn name(&self) -> &str {
        &self.name
    }

    /// 最大层级。
    pub fn max_level(&self) -> u32 {
        self.max_level
    }

    /// 瓦片边长。
    pub fn tile_size(&self) -> u32 {
        self.tile_size
    }

    /// 量化结构。
    pub fn structure(&self) -> HeightmapStructure {
        self.structure
    }

    /// 展开 URL。
    pub fn url_for(&self, level: u32, x: u32, y: u32) -> String {
        self.template
            .replace("{z}", &level.to_string())
            .replace("{x}", &x.to_string())
            .replace("{y}", &y.to_string())
    }

    /// 从一张 Terrain-RGB 图构造瓦片数据。
    pub fn to_data(&self, image: &RgbaImage) -> Result<HeightmapTerrainData, FormatError> {
        to_terrain_data(image, self.structure, self.sea_level_is_zero)
    }
}

/// AWS Terrain Tiles 的公开模板（无需密钥）。
///
/// 注意它走 **HTTPS**：原生后端的自写 HTTP 客户端不支持 TLS，
/// 所以要配合前置代理或改用 Web 端 `fetch`。
pub const AWS_TERRAIN_TEMPLATE: &str =
    "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png";

/// 解析 Mapzen **Terrarium** 变体的元数据（备用编码）。
///
/// Terrarium 与 Terrain-RGB 都是三通道，但公式不同：
/// `高程 = (R * 256 + G + B / 256) - 32768`。这里提供给
/// [`TerrariumProvider`] 用，不混进 `decode_terrain_rgb`——
/// 两种编码的公式差一个数量级，混用会得到「高程全部是 3000 万米」，
/// 而且看起来像坐标问题，极难定位。
pub fn decode_terrarium_pixel(rgb: [u8; 3]) -> f64 {
    f64::from(rgb[0]) * 256.0 + f64::from(rgb[1]) + f64::from(rgb[2]) / 256.0 - 32768.0
}

/// Terrarium（AWS Terrain Tiles 的默认编码）解码。
pub fn decode_terrarium(image: &RgbaImage) -> Vec<f64> {
    let mut out = Vec::with_capacity((image.width() * image.height()) as usize);
    for py in 0..image.height() {
        for px in 0..image.width() {
            match image.pixel(px, py) {
                Some(p) => out.push(decode_terrarium_pixel([p[0], p[1], p[2]])),
                None => out.push(0.0),
            }
        }
    }
    out
}

/// 从一段 JSON 元数据里读高程范围（用于诊断「数据是否合理」）。
///
/// 真实 DEM 的 `tileset.json` / `layer.json` 常带 `bounds` 与 `available`，
/// 这里只做一个宽松的提取，缺字段时返回 `None` 而不是报错。
pub fn parse_bounds(meta: &str) -> Option<[f64; 4]> {
    let v: Value = serde_json::from_str(meta).ok()?;
    let b = v.get("bounds").or_else(|| v.get("bounds_degrees"))?;
    let arr = b.as_array()?;
    if arr.len() != 4 {
        return None;
    }
    let mut out = [0.0; 4];
    for (i, x) in arr.iter().enumerate() {
        let f = x.as_f64()?;
        if !f.is_finite() {
            return None;
        }
        out[i] = f;
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 单行像素数组 → `1×N` 图。
    ///
    /// 注意 `HeightmapTerrainData` 要求宽高都 ≥ 2（插值需要相邻格点），
    /// 所以下面直接构造地形数据的测试都用 `img_grid` 而不是这个。
    fn img_of(px: &[[u8; 3]]) -> RgbaImage {
        let mut data = Vec::with_capacity(px.len() * 4);
        for p in px {
            data.extend_from_slice(&[p[0], p[1], p[2], 255]);
        }
        RgbaImage::new(px.len() as u32, 1, data).unwrap()
    }

    /// `2×2` 图，按行优先给四个像素。
    fn img_grid(px: [[u8; 3]; 4]) -> RgbaImage {
        let mut data = Vec::with_capacity(16);
        for p in px {
            data.extend_from_slice(&[p[0], p[1], p[2], 255]);
        }
        RgbaImage::new(2, 2, data).unwrap()
    }

    #[test]
    fn 海平面编码解码为零米() {
        // 编码 10000/0.1 = 100000 = 0x0186A0 → R=1,G=134,B=160
        let n = 100_000u32;
        let rgb = [(n >> 16) as u8, ((n >> 8) & 0xFF) as u8, (n & 0xFF) as u8];
        assert_eq!(decode_terrain_rgb_pixel(rgb), 0.0);
    }

    #[test]
    fn 珠峰与死海量程() {
        // 珠峰 8849 m → n = (8849 + 10000) / 0.1 = 188490
        let enc = |m: f64| {
            let n = ((m + 10000.0) / 0.1).round() as u32;
            [(n >> 16) as u8, ((n >> 8) & 0xFF) as u8, (n & 0xFF) as u8]
        };
        assert!((decode_terrain_rgb_pixel(enc(8849.0)) - 8849.0).abs() < 0.11);
        assert!((decode_terrain_rgb_pixel(enc(-430.0)) + 430.0).abs() < 0.11);
    }

    #[test]
    fn 全零编码默认当海平面() {
        let img = img_of(&[[0, 0, 0], [0, 0, 0]]);
        let heights = decode_terrain_rgb(&img, true);
        assert_eq!(heights, vec![0.0, 0.0], "0 编码应被解释为海平面");

        // 关掉这个语义则按字面解码成 -10000
        let raw = decode_terrain_rgb(&img, false);
        assert!((raw[0] + 10000.0).abs() < 1e-9);
    }

    #[test]
    fn 解码保持行优先与尺寸() {
        let img = RgbaImage::new(2, 2, vec![0u8; 16]).unwrap();
        let heights = decode_terrain_rgb(&img, true);
        assert_eq!(heights.len(), 4);
    }

    #[test]
    fn 转成地形数据保留零点一米精度() {
        let enc = |m: f64| {
            let n = ((m + 10000.0) / 0.1).round() as u32;
            [(n >> 16) as u8, ((n >> 8) & 0xFF) as u8, (n & 0xFF) as u8]
        };
        let img = img_grid([enc(1234.5), enc(0.0), enc(-100.0), enc(500.0)]);
        let s = HeightmapStructure::new(0.1, 0.0).unwrap();
        let data = to_terrain_data(&img, s, true).unwrap();
        assert_eq!(data.width(), 2);
        assert_eq!(data.height(), 2);
        // 反量化后应与原值差不超过一个量化步长
        let back = |q: u16| s.height_offset + f64::from(q) * s.height_scale;
        assert!((back(data.samples()[0]) - 1234.5).abs() <= 0.1);
        // 索引 1 是 0 编码 → 海平面
        assert!(back(data.samples()[1]).abs() <= 0.1);
        // 索引 2 是 -100 m，但 `u16` 存储 + offset=0 无法表达负数，
        // 会被钳到 0（即海平面）。这是量化存储的固有限制：要表达
        // 负高程必须把 `height_offset` 设成负值（例如 -1000）。
        assert_eq!(data.samples()[2], 0, "负高程在 offset=0 时被钳到海平面");
    }

    #[test]
    fn 超出u16量程被钳制而不是溢出() {
        let enc = |m: f64| {
            let n = ((m + 10000.0) / 0.1).round() as u32;
            [(n >> 16) as u8, ((n >> 8) & 0xFF) as u8, (n & 0xFF) as u8]
        };
        // 9000 m 在 scale=0.1 下需要 90000 个量化单位，仍在 u16 内；
        // 但用 scale=1.0 时 9000 → 9000，也合法。这里测极端值：
        // scale=0.01 时 9000/0.01 = 900000 > 65535 → 应被钳到最大值。
        let img = img_grid([enc(9000.0), enc(9000.0), enc(9000.0), enc(9000.0)]);
        let s = HeightmapStructure::new(0.01, 0.0).unwrap();
        let data = to_terrain_data(&img, s, true).unwrap();
        assert_eq!(data.samples()[0], u16::MAX, "应钳到 u16 上限");
    }

    #[test]
    fn terrarium公式与terrain_rgb不同() {
        // 同一个字节三元组，两种编码结果差一个数量级——这正是不能混用的理由。
        let rgb = [128u8, 80, 0];
        let a = decode_terrain_rgb_pixel(rgb);
        let b = decode_terrarium_pixel(rgb);
        assert!((a - b).abs() > 1000.0, "两种编码结果应显著不同：{a} vs {b}");
        // terrarium: 128*256 + 80 + 0 - 32768 = 80
        assert!((b - 80.0).abs() < 1e-9);
    }

    #[test]
    fn 模板缺占位符在构造时被拒绝() {
        let s = HeightmapStructure::new(0.1, 0.0).unwrap();
        assert!(TerrainRgbProvider::new("http://h/{z}/{x}.png", 10, 256, s).is_err());
        assert!(TerrainRgbProvider::new("http://h/{z}/{y}.png", 10, 256, s).is_err());
        assert!(TerrainRgbProvider::new("http://h/static.png", 10, 256, s).is_err());
        assert!(TerrainRgbProvider::new("http://h/{z}/{x}/{y}.png", 10, 256, s).is_ok());
    }

    #[test]
    fn 非2的幂瓦片尺寸被拒绝() {
        let s = HeightmapStructure::new(0.1, 0.0).unwrap();
        assert!(TerrainRgbProvider::new("http://h/{z}/{x}/{y}", 10, 255, s).is_err());
        assert!(TerrainRgbProvider::new("http://h/{z}/{x}/{y}", 10, 1, s).is_err());
        assert!(TerrainRgbProvider::new("http://h/{z}/{x}/{y}", 10, 512, s).is_ok());
    }

    #[test]
    fn url展开替换三个占位符() {
        let s = HeightmapStructure::new(0.1, 0.0).unwrap();
        let p = TerrainRgbProvider::new("http://h/{z}/{x}/{y}.png", 14, 256, s).unwrap();
        assert_eq!(p.url_for(3, 5, 7), "http://h/3/5/7.png");
        assert_eq!(p.max_level(), 14);
        assert_eq!(p.tile_size(), 256);
    }

    #[test]
    fn 元数据bounds解析宽松() {
        assert_eq!(
            parse_bounds(r#"{"bounds":[-180,-90,180,90]}"#),
            Some([-180.0, -90.0, 180.0, 90.0])
        );
        assert_eq!(parse_bounds(r#"{"tilejson":"2.1.0"}"#), None);
        assert_eq!(parse_bounds("not json"), None);
        assert_eq!(parse_bounds(r#"{"bounds":[1,2,3]}"#), None);
    }
}
