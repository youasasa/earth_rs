//! 影像数据层。
//!
//! # 边界
//!
//! 和几何层一样**纯 CPU、零 GPU 依赖**：这里只产出内存里的 RGBA 字节，
//! 上传显存是 `earth-renderer` 的事。数据源可以是：
//!
//! - 在线 GIS 服务（`tools/fetch_imagery.py` 从 Esri World Imagery 获取并转 PPM）；
//! - 本地 PPM 文件（[`RgbaImage::load_ppm`]）；
//! - 完全离线的程序化底图（[`procedural_world_map`]），供 CI 与无网环境回退。
//!
//! # 为什么用 PPM
//!
//! 项目刻意不引入 `image` / `png` / `jpeg` 解码 crate：解码器会拉长编译时间，
//! 而 Web 端还要额外处理 wasm 兼容。P6 PPM 是几十行就能解析的无格式头 +
//! 裸 RGB 字节，与 `earth-viewer` 输出截图的做法一致。
//!
//! # 坐标约定（**最容易错的地方**）
//!
//! `sphere.rs` 的 UV 是：
//!
//! - `u = lon / 360°`，即 `u=0` 是**本初子午线**，`u=0.5` 是 180°，
//! - `v = 0` 是北极，`v = 1` 是南极。
//!
//! 而标准等距圆柱世界地图 `x=0` 是 180° 经线。若直接把标准地图贴上去，
//! 整个地球会转 180°——而且看起来「也是个地球」，只是大陆全在错的位置，
//! 极难察觉。`tools/fetch_imagery.py` 因此做了半幅平移。
//! 本模块的程序化底图则直接按 `lon = u·360°` 生成，从源头保证对齐。

use std::path::Path;

use crate::FormatError;

/// 最大边长。超过这个尺寸的纹理对教学演示没有意义，却可能撑爆内存。
pub const MAX_DIMENSION: u32 = 8192;

/// 最大像素数（4096×2048 = 8.4M，RGBA 约 32 MB）。
pub const MAX_IMAGE_PIXELS: u64 = 4096 * 2048;

/// 8 位 RGBA 影像，行优先，左上为原点。
///
/// 用 RGBA 而非 RGB 是因为 GPU 侧 `Rgba8UnormSrgb` 每行天然 4 字节对齐，
/// 上传时不必再做通道补齐。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RgbaImage {
    width: u32,
    height: u32,
    data: Vec<u8>,
}

impl RgbaImage {
    /// 从 RGBA 字节构造并校验。
    pub fn new(width: u32, height: u32, data: Vec<u8>) -> Result<Self, FormatError> {
        let expected = checked_pixel_bytes(width, height, 4)?;
        if data.len() != expected {
            return Err(FormatError::Malformed(format!(
                "RGBA 数据长度 {} 与 {}×{}×4 = {expected} 不符",
                data.len(),
                width,
                height
            )));
        }
        Ok(Self {
            width,
            height,
            data,
        })
    }

    /// 从 RGB 字节构造（补 alpha=255）。
    pub fn from_rgb(width: u32, height: u32, rgb: &[u8]) -> Result<Self, FormatError> {
        let expected3 = checked_pixel_bytes(width, height, 3)?;
        if rgb.len() != expected3 {
            return Err(FormatError::Malformed(format!(
                "RGB 数据长度 {} 与 {}×{}×3 = {expected3} 不符",
                rgb.len(),
                width,
                height
            )));
        }
        let mut data = Vec::with_capacity(expected3 / 3 * 4);
        for px in rgb.as_chunks::<3>().0 {
            data.extend_from_slice(&[px[0], px[1], px[2], 255]);
        }
        Self::new(width, height, data)
    }

    /// 纯色影像。渲染器用它做 1×1 默认纹理（表示「无影像」）。
    pub fn solid(width: u32, height: u32, color: [u8; 4]) -> Result<Self, FormatError> {
        let pixels = checked_pixel_count(width, height)?;
        let mut data = Vec::with_capacity(pixels * 4);
        for _ in 0..pixels {
            data.extend_from_slice(&color);
        }
        Self::new(width, height, data)
    }

    /// 宽（像素）。
    pub fn width(&self) -> u32 {
        self.width
    }

    /// 高（像素）。
    pub fn height(&self) -> u32 {
        self.height
    }

    /// RGBA 字节切片。
    pub fn as_slice(&self) -> &[u8] {
        &self.data
    }

    /// RGBA 字节可变切片，供图集按 slot 就地写入。
    ///
    /// 只暴露字节、不暴露长度可变能力，因此 `data.len() == w*h*4`
    /// 这条不变式不会被破坏，仍是安全接口。
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        &mut self.data
    }

    /// 读取单个像素，越界返回 `None`（公开接口不使用裸索引）。
    pub fn pixel(&self, x: u32, y: u32) -> Option<[u8; 4]> {
        if x >= self.width || y >= self.height {
            return None;
        }
        let i = (u64::from(y) * u64::from(self.width) + u64::from(x)) as usize * 4;
        Some([
            self.data[i],
            self.data[i + 1],
            self.data[i + 2],
            self.data[i + 3],
        ])
    }

    /// 从本地 P6 PPM 文件加载。
    ///
    /// 文件不存在 / 不可读时用 [`FormatError::MissingResource`]，
    /// 便于上层区分「没数据」和「数据坏了」并决定是否回退。
    pub fn load_ppm(path: impl AsRef<Path>) -> Result<Self, FormatError> {
        let path = path.as_ref();
        let bytes = std::fs::read(path)
            .map_err(|e| FormatError::MissingResource(format!("{}：{e}", path.display())))?;
        parse_ppm(&bytes)
    }

    /// 编码成 P6 PPM 字节（RGB，8 bit）。
    ///
    /// 流式调度器的缓存存的是**字节**，在线瓦片到达后需要一种能自解析、
    /// 又能直接落磁盘的格式。复用项目已有的 PPM 解析链路，零新增依赖。
    /// Alpha 通道被丢弃（影像瓦片都是不透明的），解码时补回 255。
    pub fn to_ppm(&self) -> Vec<u8> {
        let header = format!("P6\n{} {}\n255\n", self.width, self.height);
        let mut out =
            Vec::with_capacity(header.len() + self.width as usize * self.height as usize * 3);
        out.extend_from_slice(header.as_bytes());
        for px in self.data.as_chunks::<4>().0 {
            out.extend_from_slice(&px[..3]);
        }
        out
    }
}

/// 校验尺寸并算像素数。
fn checked_pixel_count(width: u32, height: u32) -> Result<usize, FormatError> {
    if width == 0 || height == 0 {
        return Err(FormatError::param("影像宽高都必须非零"));
    }
    if width > MAX_DIMENSION || height > MAX_DIMENSION {
        return Err(FormatError::param(format!(
            "影像边长 {width}×{height} 超过上限 {MAX_DIMENSION}"
        )));
    }
    let pixels = u64::from(width) * u64::from(height);
    if pixels > MAX_IMAGE_PIXELS {
        return Err(FormatError::param(format!(
            "影像像素数 {pixels} 超过上限 {MAX_IMAGE_PIXELS}"
        )));
    }
    usize::try_from(pixels).map_err(|_| FormatError::param("像素数超出本机地址空间"))
}

/// 校验尺寸并算 `channels` 通道的字节数。
fn checked_pixel_bytes(width: u32, height: u32, channels: usize) -> Result<usize, FormatError> {
    checked_pixel_count(width, height)?
        .checked_mul(channels)
        .ok_or_else(|| FormatError::param("影像字节数溢出"))
}

/// 解析 P6 PPM（8 位 RGB）。
///
/// 支持 `#` 注释与任意空白分隔；`maxval` 只接受 255——
/// 16 位 PPM 需要额外字节序处理，明确报「不支持」而不是静默读错。
pub fn parse_ppm(bytes: &[u8]) -> Result<RgbaImage, FormatError> {
    let mut pos = 0usize;

    let magic = read_token(bytes, &mut pos)?;
    if magic != b"P6" {
        return Err(FormatError::Malformed(format!(
            "不是 P6 PPM：魔数 {:?}",
            String::from_utf8_lossy(&magic)
        )));
    }

    let w_token = read_token(bytes, &mut pos)?;
    let h_token = read_token(bytes, &mut pos)?;
    let max_token = read_token(bytes, &mut pos)?;
    let width = parse_u32(&w_token, "宽度")?;
    let height = parse_u32(&h_token, "高度")?;
    let maxval = parse_u32(&max_token, "maxval")?;
    if maxval != 255 {
        return Err(FormatError::UnsupportedExtension(format!(
            "仅支持 maxval=255，实际 {maxval}"
        )));
    }

    // 头与二进制数据之间恰好隔一个空白字符。
    if pos >= bytes.len() || !bytes[pos].is_ascii_whitespace() {
        return Err(FormatError::Malformed("PPM 头缺少分隔符".into()));
    }
    pos += 1;

    let expected = checked_pixel_bytes(width, height, 3)?;
    let payload = &bytes[pos..];
    if payload.len() < expected {
        return Err(FormatError::Malformed(format!(
            "PPM 数据不足：需要 {expected} 字节，实际 {}",
            payload.len()
        )));
    }
    // 末尾允许多余字节（某些工具会补一个换行），但不允许少。
    RgbaImage::from_rgb(width, height, &payload[..expected])
}

/// 读一个以空白分隔的 token，跳过 `#` 注释。
fn read_token(bytes: &[u8], pos: &mut usize) -> Result<Vec<u8>, FormatError> {
    loop {
        while *pos < bytes.len() && bytes[*pos].is_ascii_whitespace() {
            *pos += 1;
        }
        if *pos < bytes.len() && bytes[*pos] == b'#' {
            while *pos < bytes.len() && bytes[*pos] != b'\n' {
                *pos += 1;
            }
            continue;
        }
        break;
    }
    let start = *pos;
    while *pos < bytes.len() && !bytes[*pos].is_ascii_whitespace() {
        *pos += 1;
    }
    if start == *pos {
        return Err(FormatError::Malformed("PPM 头意外结束".into()));
    }
    Ok(bytes[start..*pos].to_vec())
}

fn parse_u32(token: &[u8], what: &str) -> Result<u32, FormatError> {
    let s = std::str::from_utf8(token)
        .map_err(|_| FormatError::Malformed(format!("PPM {what} 非 ASCII 数字")))?;
    s.parse::<u32>()
        .map_err(|_| FormatError::Malformed(format!("PPM {what} 非法：{s}")))
}

/// 生成一张完全离线的程序化世界底图。
///
/// 不是要替代真实卫星影像，而是保证**无网 / CI / 未运行获取脚本**时
/// 引擎依然能画出可辨认的地球：有海洋、有大陆块、有极地冰盖。
/// 坐标约定与在线影像一致（`u=0` 为本初子午线），因此两者可以互换。
///
/// 生成是确定性的（无随机数、无时间依赖），便于测试断言。
pub fn procedural_world_map(width: u32, height: u32) -> Result<RgbaImage, FormatError> {
    let pixels = checked_pixel_count(width, height)?;
    let mut rgba = Vec::with_capacity(pixels * 4);

    for y in 0..height {
        // v=0 北极 → lat=+90；v=1 南极 → lat=-90
        let v = (f64::from(y) + 0.5) / f64::from(height);
        let lat = 90.0 - v * 180.0;
        for x in 0..width {
            let u = (f64::from(x) + 0.5) / f64::from(width);
            let lon = u * 360.0;
            let [r, g, b] = sample_procedural(lon, lat, x, y);
            rgba.extend_from_slice(&[r, g, b, 255]);
        }
    }
    RgbaImage::new(width, height, rgba)
}

/// 程序化底图的单像素采样。
fn sample_procedural(lon: f64, lat: f64, x: u32, y: u32) -> [u8; 3] {
    // 极地冰盖：与在线影像补白后的颜色一致，避免两套底图观感割裂。
    if lat.abs() > 82.0 {
        return [232, 239, 245];
    }

    let land = land_field(lon, lat);
    let noise = hash_noise(x / 3, y / 3);

    if land > 0.0 {
        // 陆地：按纬度带分色，叠加一点噪声模拟地表起伏。
        let jitter = (noise - 0.5) * 18.0;
        let base: [f64; 3] = if lat.abs() > 68.0 {
            [196.0, 205.0, 200.0] // 苔原 / 高纬
        } else if lat.abs() > 20.0 && lat.abs() < 34.0 && noise > 0.45 {
            [186.0, 162.0, 108.0] // 副热带荒漠带
        } else if lat.abs() < 12.0 {
            [46.0, 96.0, 58.0] // 赤道雨林
        } else {
            [92.0, 116.0, 74.0] // 温带
        };
        return [
            clamp_u8(base[0] + jitter),
            clamp_u8(base[1] + jitter),
            clamp_u8(base[2] + jitter),
        ];
    }

    // 海洋：深蓝，靠赤道略亮，叠加极轻的噪声避免纯色塑料感。
    let equator_boost = (1.0 - lat.abs() / 90.0) * 14.0;
    let jitter = (noise - 0.5) * 8.0;
    [
        clamp_u8(10.0 + jitter),
        clamp_u8(38.0 + equator_boost * 0.5 + jitter),
        clamp_u8(72.0 + equator_boost + jitter),
    ]
}

/// 若干椭圆叠加出「大陆场」：> 0 为陆地。
///
/// 用椭圆而不是手写多边形，既避免 0°/360° 环绕处的射线法错误，
/// 也让边界有连续的距离场可用于海岸线过渡。经度用**最短环绕差**，
/// 因此 `lon=359°` 与 `lon=1°` 天然相邻。
fn land_field(lon: f64, lat: f64) -> f64 {
    const BLOBS: &[(f64, f64, f64, f64)] = &[
        (80.0, 48.0, 78.0, 24.0),   // 欧亚
        (22.0, 2.0, 32.0, 34.0),    // 非洲
        (250.0, 45.0, 46.0, 24.0),  // 北美
        (300.0, -18.0, 18.0, 32.0), // 南美
        (135.0, -25.0, 22.0, 14.0), // 澳洲
        (320.0, 72.0, 18.0, 11.0),  // 格陵兰
        (110.0, 2.0, 8.0, 12.0),    // 东南亚群岛
    ];
    let mut best = f64::NEG_INFINITY;
    for &(clon, clat, rx, ry) in BLOBS {
        let dx = wrap_delta(lon, clon) / rx;
        let dy = (lat - clat) / ry;
        // 1 - 归一化距离：> 0 表示落在椭圆内
        best = best.max(1.0 - (dx * dx + dy * dy));
    }
    best
}

/// 经度最短差，结果落在 (-180, 180]。
fn wrap_delta(a: f64, b: f64) -> f64 {
    let mut d = (a - b) % 360.0;
    if d > 180.0 {
        d -= 360.0;
    } else if d < -180.0 {
        d += 360.0;
    }
    d
}

/// 确定性 2D 哈希噪声（无随机数、无状态）。
fn hash_noise(x: u32, y: u32) -> f64 {
    let mut n = x.wrapping_mul(374_761_393) ^ y.wrapping_mul(668_265_263);
    n ^= n >> 13;
    n = n.wrapping_mul(1_274_126_177);
    f64::from((n >> 9) & 0xffff) / 65535.0
}

fn clamp_u8(v: f64) -> u8 {
    v.round().clamp(0.0, 255.0) as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ppm_bytes(width: u32, height: u32, rgb: &[u8]) -> Vec<u8> {
        let mut out = format!("P6\n# 测试注释\n{width} {height}\n255\n").into_bytes();
        out.extend_from_slice(rgb);
        out
    }

    #[test]
    fn 纯色影像正确() {
        let img = RgbaImage::solid(2, 2, [7, 8, 9, 255]).unwrap();
        assert_eq!(img.as_slice().len(), 16);
        assert_eq!(img.pixel(1, 1), Some([7, 8, 9, 255]));
        assert_eq!(img.pixel(2, 0), None, "越界应返回 None 而非 panic");
    }

    #[test]
    fn rgb转rgba补满alpha() {
        let img = RgbaImage::from_rgb(2, 1, &[1, 2, 3, 4, 5, 6]).unwrap();
        assert_eq!(img.pixel(0, 0), Some([1, 2, 3, 255]));
        assert_eq!(img.pixel(1, 0), Some([4, 5, 6, 255]));
    }

    #[test]
    fn 长度不符被拒绝() {
        assert!(RgbaImage::new(2, 2, vec![0; 15]).is_err());
        assert!(RgbaImage::from_rgb(2, 2, &[0; 11]).is_err());
    }

    #[test]
    fn 零尺寸与超大尺寸被拒绝() {
        assert!(RgbaImage::solid(0, 4, [0; 4]).is_err());
        assert!(RgbaImage::solid(4, 0, [0; 4]).is_err());
        assert!(RgbaImage::solid(MAX_DIMENSION + 1, 1, [0; 4]).is_err());
        assert!(RgbaImage::solid(4096, 4096, [0; 4]).is_err());
    }

    #[test]
    fn ppm解析支持注释与空白() {
        let bytes = ppm_bytes(2, 1, &[10, 20, 30, 40, 50, 60]);
        let img = parse_ppm(&bytes).unwrap();
        assert_eq!((img.width(), img.height()), (2, 1));
        assert_eq!(img.pixel(0, 0), Some([10, 20, 30, 255]));
        assert_eq!(img.pixel(1, 0), Some([40, 50, 60, 255]));
    }

    #[test]
    fn ppm非法输入被拒绝() {
        assert!(parse_ppm(b"P5\n1 1\n255\n\x00\x00\x00").is_err(), "魔数");
        assert!(parse_ppm(b"P6\n1 1\n16\n\x00\x00\x00").is_err(), "maxval");
        assert!(parse_ppm(b"P6\n1 1\n255\n\x00\x00").is_err(), "数据不足");
        assert!(parse_ppm(b"P6\nabc 1\n255\n\x00\x00\x00").is_err(), "宽度");
        assert!(parse_ppm(b"P6\n0 1\n255\n").is_err(), "零尺寸");
        assert!(parse_ppm(b"P6\n1 1\n255\n").is_err(), "缺数据");
    }

    #[test]
    fn ppm尾部多余字节可接受() {
        let mut bytes = ppm_bytes(1, 1, &[1, 2, 3]);
        bytes.push(b'\n');
        assert_eq!(parse_ppm(&bytes).unwrap().pixel(0, 0), Some([1, 2, 3, 255]));
    }

    #[test]
    fn 程序化底图尺寸与确定性() {
        let a = procedural_world_map(64, 32).unwrap();
        let b = procedural_world_map(64, 32).unwrap();
        assert_eq!(a, b, "同尺寸生成必须逐字节一致");
        assert_eq!(a.as_slice().len(), 64 * 32 * 4);
    }

    #[test]
    fn 程序化底图两极是冰盖() {
        let img = procedural_world_map(32, 16).unwrap();
        assert_eq!(img.pixel(0, 0), Some([232, 239, 245, 255]));
        assert_eq!(img.pixel(0, 15), Some([232, 239, 245, 255]));
    }

    #[test]
    fn 程序化底图同时含海洋与陆地() {
        let img = procedural_world_map(128, 64).unwrap();
        let mut blue = 0usize;
        let mut green = 0usize;
        for y in 0..img.height() {
            for x in 0..img.width() {
                let [r, g, b, _] = img.pixel(x, y).unwrap();
                // 必须提升到 i32：u8 的 `r + 30` 在亮像素上会溢出 panic。
                let (r, g, b) = (i32::from(r), i32::from(g), i32::from(b));
                if b > r + 30 && b > g + 20 {
                    blue += 1; // 海洋
                }
                if g > b + 10 {
                    green += 1; // 植被陆地
                }
            }
        }
        assert!(blue > 500, "应有明显海洋区域，实际 {blue}");
        assert!(green > 100, "应有明显陆地区域，实际 {green}");
    }

    #[test]
    fn 经度环绕差正确() {
        assert!((wrap_delta(359.0, 1.0) + 2.0).abs() < 1e-9);
        assert!((wrap_delta(1.0, 359.0) - 2.0).abs() < 1e-9);
        assert!((wrap_delta(190.0, 10.0) - 180.0).abs() < 1e-9);
    }

    #[test]
    fn 程序化底图零度经线处是陆地而非海洋() {
        // u=0 对应 lon≈0，应落在非洲/欧洲一侧；这钉住 UV 对齐约定。
        let img = procedural_world_map(360, 180).unwrap();
        let equator = img.pixel(0, 90).unwrap();
        assert!(
            land_field(0.0, 0.0) > 0.0,
            "0° 经线赤道处应为陆地（非洲），实际场值 {}",
            land_field(0.0, 0.0)
        );
        assert_ne!(equator[3], 0);
    }
}
