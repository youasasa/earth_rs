//! 最小 PNG 解码器：只支持 Terrain-RGB / Terrarium 瓦片实际用到的子集。
//!
//! # 为什么自己写
//!
//! 公开 DEM 瓦片（Mapzen / AWS Terrain Tiles、Mapbox Terrain-RGB）都是 PNG。
//! 完整 PNG 支持要处理调色板、`tRNS`、隔行扫描、γ 校正、16 位深度……
//! 但真实瓦片全部是**8 位、非隔行、RGB 或 RGBA**，所以这里只实现这一条路径：
//!
//! ```text
//! PNG 签名 → IHDR → (tRNS 跳过) → IDAT 拼接 → inflate → 反滤波 → RGBA
//! ```
//!
//! inflate 用 `miniz_oxide`（纯 Rust、无 unsafe、能编译到 wasm）。
//!
//! # 五个必须逐字对齐规范的点
//!
//! 1. **chunk 长度是大端 u32，且 `length` 不含自身的 8 字节头与 4 字节 CRC**。
//! 2. **IDAT 可以有多块**，必须按顺序拼接后一次性 inflate。逐块 inflate
//!    会在第二块处失败（因为 deflate 流是连续的）。
//! 3. **滤波要逐行做，且 `filter type` 是每行的第一个字节**。`bpp` 是
//!    **每像素字节数**（RGB=3，RGBA=4），不是位数。
//! 4. **Paeth 预测器**的 `p` 判定必须用「最近的那个」，写错会得到整体
//!    偏移的图——看起来像「地形整体倾斜」而不是解码失败。
//! 5. **`color_type` 与 `bit_depth` 的组合**决定了每像素字节数：
//!    0=灰度, 2=RGB, 3=调色板, 4=灰度+A, 6=RGBA。本项目只支持 2 与 6
//!    （外加 0，当灰度高程图用）。
//!
//! # 与 Cesium 的对应
//!
//! Cesium 用浏览器 `createImageBitmap` / `Image` 解码，本项目要离线可测，
//! 所以在 CPU 侧自己解。

use crate::FormatError;
use crate::imagery::RgbaImage;

/// PNG 签名。
const PNG_SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];

/// 解一张 PNG 成 RGBA。
///
/// 支持：8 位深、非隔行、color type 0（灰度）/ 2（RGB）/ 6（RGBA）。
/// 其它组合返回 [`FormatError::UnsupportedExtension`]，让调用方明确知道
/// 「不是文件坏了，是我们不支持」。
pub fn decode_png(bytes: &[u8]) -> Result<RgbaImage, FormatError> {
    if bytes.len() < 8 || bytes[..8] != PNG_SIGNATURE {
        return Err(FormatError::Malformed("PNG 签名错误".into()));
    }

    let mut pos = 8usize;
    let mut width = 0u32;
    let mut height = 0u32;
    let mut bit_depth = 0u8;
    let mut color_type = 0u8;
    let mut interlace = 0u8;
    let mut idat: Vec<u8> = Vec::new();
    // 调色板（color_type=3 时需要）。本项目不解，但保留检测以便报错准确。
    let mut palette_len = 0usize;

    while pos + 8 <= bytes.len() {
        let len = u32::from_be_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]])
            as usize;
        let kind = &bytes[pos + 4..pos + 8];
        let data_start = pos + 8;
        let data_end = data_start
            .checked_add(len)
            .ok_or_else(|| FormatError::Malformed("PNG chunk 长度溢出".into()))?;
        // CRC 4 字节；缺失时容忍（有些工具会截断尾部 CRC）。
        let next = data_end.saturating_add(4).min(bytes.len());
        if data_end > bytes.len() {
            return Err(FormatError::Malformed(format!(
                "PNG chunk {} 越界：{data_start}..{data_end} > {}",
                String::from_utf8_lossy(kind),
                bytes.len()
            )));
        }
        let data = &bytes[data_start..data_end];

        match kind {
            b"IHDR" => {
                if data.len() != 13 {
                    return Err(FormatError::Malformed(format!(
                        "IHDR 长度应为 13，实际 {}",
                        data.len()
                    )));
                }
                width = u32::from_be_bytes([data[0], data[1], data[2], data[3]]);
                height = u32::from_be_bytes([data[4], data[5], data[6], data[7]]);
                bit_depth = data[8];
                color_type = data[9];
                interlace = data[12];
            }
            b"IDAT" => idat.extend_from_slice(data),
            b"PLTE" => palette_len = data.len() / 3,
            b"IEND" => break,
            _ => {}
        }
        pos = next;
    }

    if width == 0 || height == 0 {
        return Err(FormatError::Malformed("PNG 缺少 IHDR 或尺寸为零".into()));
    }
    if interlace != 0 {
        return Err(FormatError::UnsupportedExtension(
            "不支持隔行扫描（Adam7）".into(),
        ));
    }
    if bit_depth != 8 {
        return Err(FormatError::UnsupportedExtension(format!(
            "只支持 8 位深度，实际 {bit_depth}"
        )));
    }
    let channels = match color_type {
        0 => 1,
        2 => 3,
        4 => 2,
        6 => 4,
        3 => {
            return Err(FormatError::UnsupportedExtension(format!(
                "不支持调色板 PNG（PLTE {palette_len} 色）；瓦片应为 RGB/RGBA"
            )));
        }
        other => {
            return Err(FormatError::Malformed(format!("未知 color_type {other}")));
        }
    };
    if idat.is_empty() {
        return Err(FormatError::Malformed("PNG 没有 IDAT 数据".into()));
    }

    let raw = miniz_oxide::inflate::decompress_to_vec_zlib(&idat)
        .map_err(|e| FormatError::Malformed(format!("PNG zlib 解压失败：{e:?}")))?;

    let bpp = channels;
    let stride = (width as usize) * bpp;
    let expected = (stride + 1) * height as usize;
    if raw.len() < expected {
        return Err(FormatError::Malformed(format!(
            "PNG 解压后 {} 字节，不足期望的 {expected}",
            raw.len()
        )));
    }

    let pixels = unfilter(&raw, width as usize, height as usize, bpp, stride)?;

    // 统一转 RGBA。
    let mut out = Vec::with_capacity((width * height * 4) as usize);
    for i in 0..(width as usize * height as usize) {
        let p = &pixels[i * bpp..i * bpp + bpp];
        match channels {
            1 => out.extend_from_slice(&[p[0], p[0], p[0], 255]),
            2 => out.extend_from_slice(&[p[0], p[0], p[0], p[1]]),
            3 => out.extend_from_slice(&[p[0], p[1], p[2], 255]),
            _ => out.extend_from_slice(&[p[0], p[1], p[2], p[3]]),
        }
    }
    RgbaImage::new(width, height, out)
}

/// 反滤波。`raw` 是「每行前多一个滤波器字节」的布局。
fn unfilter(
    raw: &[u8],
    width: usize,
    height: usize,
    bpp: usize,
    stride: usize,
) -> Result<Vec<u8>, FormatError> {
    let mut out = vec![0u8; stride * height];
    for y in 0..height {
        let filter = raw[y * (stride + 1)];
        let src = &raw[y * (stride + 1) + 1..y * (stride + 1) + 1 + stride];
        let (above_start, cur_start) = (y.saturating_sub(1) * stride, y * stride);
        for x in 0..stride {
            let a = if x >= bpp {
                out[cur_start + x - bpp]
            } else {
                0
            };
            let b = if y > 0 { out[above_start + x] } else { 0 };
            let c = if y > 0 && x >= bpp {
                out[above_start + x - bpp]
            } else {
                0
            };
            let val = match filter {
                0 => src[x],
                1 => src[x].wrapping_add(a),
                2 => src[x].wrapping_add(b),
                3 => src[x].wrapping_add(((u16::from(a) + u16::from(b)) / 2) as u8),
                4 => src[x].wrapping_add(paeth(a, b, c)),
                other => {
                    return Err(FormatError::Malformed(format!(
                        "未知 PNG 滤波器 {other}（第 {y} 行）"
                    )));
                }
            };
            out[cur_start + x] = val;
        }
    }
    let _ = width;
    Ok(out)
}

/// Paeth 预测器（PNG 规范 §9.4）。
///
/// 选 `a`、`b`、`c` 中与 `p = a + b - c` 最接近的那个。
/// 距离用**绝对值**，且平局时按 a → b → c 的优先顺序——这个顺序是规范
/// 规定的，改了会让某些图整体偏移。
#[inline]
fn paeth(a: u8, b: u8, c: u8) -> u8 {
    let p = i32::from(a) + i32::from(b) - i32::from(c);
    let pa = (p - i32::from(a)).abs();
    let pb = (p - i32::from(b)).abs();
    let pc = (p - i32::from(c)).abs();
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 用最小 deflate（stored 块）构造 PNG，避免测试依赖压缩库的正确性。
    ///
    /// 这正是「测试夹具自己可控」的价值：手工构造的 PNG 每个字节都清楚，
    /// 出问题能立刻定位到解码器而不是夹具。
    fn build_png(width: u32, height: u32, color_type: u8, raw_rows: &[Vec<u8>]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&PNG_SIGNATURE);

        // IHDR
        let mut ihdr = Vec::new();
        ihdr.extend_from_slice(&width.to_be_bytes());
        ihdr.extend_from_slice(&height.to_be_bytes());
        ihdr.extend_from_slice(&[8, color_type, 0, 0, 0]); // 8 位、无隔行
        push_chunk(&mut out, b"IHDR", &ihdr);

        // 原始扫描线：每行前置 filter=0
        let mut raw = Vec::new();
        for row in raw_rows {
            raw.push(0u8);
            raw.extend_from_slice(row);
        }
        // zlib: 头 0x78 0x01 + 若干 stored deflate 块 + adler32
        let mut zlib = vec![0x78, 0x01];
        for chunk in raw.chunks(65535) {
            let last = chunk.len() <= 65535
                && std::ptr::eq(chunk.as_ptr(), raw[raw.len() - chunk.len()..].as_ptr());
            zlib.push(if last { 1 } else { 0 });
            let len = chunk.len() as u16;
            zlib.extend_from_slice(&len.to_le_bytes());
            zlib.extend_from_slice(&(!len).to_le_bytes());
            zlib.extend_from_slice(chunk);
        }
        zlib.extend_from_slice(&adler32(&raw).to_be_bytes());
        push_chunk(&mut out, b"IDAT", &zlib);
        push_chunk(&mut out, b"IEND", &[]);
        out
    }

    fn push_chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        out.extend_from_slice(kind);
        out.extend_from_slice(data);
        out.extend_from_slice(&[0, 0, 0, 0]); // CRC 不校验
    }

    fn adler32(data: &[u8]) -> u32 {
        let (mut a, mut b) = (1u32, 0u32);
        for &x in data {
            a = (a + u32::from(x)) % 65521;
            b = (b + a) % 65521;
        }
        (b << 16) | a
    }

    #[test]
    fn 解码rgb_png() {
        // 2×2 RGB：红/绿/蓝/白
        let rows = vec![vec![255, 0, 0, 0, 255, 0], vec![0, 0, 255, 255, 255, 255]];
        let png = build_png(2, 2, 2, &rows);
        let img = decode_png(&png).expect("应解码成功");
        assert_eq!((img.width(), img.height()), (2, 2));
        assert_eq!(img.pixel(0, 0).unwrap(), [255, 0, 0, 255]);
        assert_eq!(img.pixel(1, 0).unwrap(), [0, 255, 0, 255]);
        assert_eq!(img.pixel(0, 1).unwrap(), [0, 0, 255, 255]);
        assert_eq!(img.pixel(1, 1).unwrap(), [255, 255, 255, 255]);
    }

    #[test]
    fn 解码rgba_png保留alpha() {
        let rows = vec![vec![10, 20, 30, 40, 50, 60, 70, 80]];
        let png = build_png(2, 1, 6, &rows);
        let img = decode_png(&png).unwrap();
        assert_eq!(img.pixel(0, 0).unwrap(), [10, 20, 30, 40]);
        assert_eq!(img.pixel(1, 0).unwrap(), [50, 60, 70, 80]);
    }

    #[test]
    fn 解码灰度png() {
        let rows = vec![vec![7u8, 200]];
        let png = build_png(2, 1, 0, &rows);
        let img = decode_png(&png).unwrap();
        assert_eq!(img.pixel(0, 0).unwrap(), [7, 7, 7, 255]);
        assert_eq!(img.pixel(1, 0).unwrap(), [200, 200, 200, 255]);
    }

    #[test]
    fn 签名错误被拒绝() {
        let mut png = build_png(1, 1, 0, &[vec![0]]);
        png[1] = b'X';
        let err = decode_png(&png).unwrap_err();
        assert!(err.to_string().contains("签名"), "{err}");
    }

    #[test]
    fn 隔行与调色板明确报不支持() {
        let mut rows = vec![vec![0u8]];
        let mut png = build_png(1, 1, 0, &rows);
        // 把 IHDR 的 interlace 字节改成 1（位置：8(签名)+8(头)+8+12）
        let ihdr = 8 + 8;
        png[ihdr + 12] = 1;
        assert!(decode_png(&png).is_err());

        // 调色板
        rows = vec![vec![0u8]];
        let png = build_png(1, 1, 3, &rows);
        let err = decode_png(&png).unwrap_err();
        assert!(matches!(err, FormatError::UnsupportedExtension(_)), "{err}");
    }

    #[test]
    fn 缺idat被拒绝() {
        let mut out = Vec::new();
        out.extend_from_slice(&PNG_SIGNATURE);
        let mut ihdr = Vec::new();
        ihdr.extend_from_slice(&1u32.to_be_bytes());
        ihdr.extend_from_slice(&1u32.to_be_bytes());
        ihdr.extend_from_slice(&[8, 0, 0, 0, 0]);
        push_chunk(&mut out, b"IHDR", &ihdr);
        push_chunk(&mut out, b"IEND", &[]);
        let err = decode_png(&out).unwrap_err();
        assert!(err.to_string().contains("IDAT"), "{err}");
    }

    #[test]
    fn 多块idat需拼接() {
        // 手工把 zlib 数据切成两个 IDAT，验证拼接逻辑。
        let rows = vec![vec![1u8, 2, 3]];
        let full = build_png(1, 1, 2, &rows);
        // 找到唯一的 IDAT 并重新切分
        let mut pos = 8;
        let mut rebuilt = Vec::new();
        rebuilt.extend_from_slice(&PNG_SIGNATURE);
        while pos + 8 <= full.len() {
            let len = u32::from_be_bytes([full[pos], full[pos + 1], full[pos + 2], full[pos + 3]])
                as usize;
            let kind = &full[pos + 4..pos + 8];
            let data = &full[pos + 8..pos + 8 + len];
            if kind == b"IDAT" && len > 2 {
                let mid = len / 2;
                push_chunk(&mut rebuilt, b"IDAT", &data[..mid]);
                push_chunk(&mut rebuilt, b"IDAT", &data[mid..]);
            } else {
                push_chunk(&mut rebuilt, kind.try_into().unwrap(), data);
            }
            pos += 8 + len + 4;
        }
        let img = decode_png(&rebuilt).expect("多块 IDAT 应可解码");
        assert_eq!(img.pixel(0, 0).unwrap(), [1, 2, 3, 255]);
    }

    #[test]
    fn paeth预测器边界() {
        // a=b=c → 任意都相等，返回 a
        assert_eq!(paeth(5, 5, 5), 5);
        // p = 10+20-15 = 15，距 a 5、b 5、c 0 → 选 c
        assert_eq!(paeth(10, 20, 15), 15);
        // p = 0+0-0 = 0 全等 → a
        assert_eq!(paeth(0, 0, 0), 0);
    }

    #[test]
    fn 各种滤波器都能反算() {
        // 构造 2×2 RGB，第二行用 Paeth，验证能还原出与 filter=0 相同的结果。
        let base = [10u8, 20, 30, 40, 50, 60];
        let mut out = Vec::new();
        out.extend_from_slice(&PNG_SIGNATURE);
        let mut ihdr = Vec::new();
        ihdr.extend_from_slice(&2u32.to_be_bytes());
        ihdr.extend_from_slice(&2u32.to_be_bytes());
        ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
        push_chunk(&mut out, b"IHDR", &ihdr);

        // 第一行 filter=0
        let mut raw = vec![0u8];
        raw.extend_from_slice(&base);
        // 第二行 filter=4 (Paeth)，其「原始」值等于 base，因此预测残差
        // = base - paeth(左, 上, 左上)
        raw.push(4);
        let bpp = 3;
        for x in 0..base.len() {
            let a = if x >= bpp { base[x - bpp] } else { 0 };
            let b = base[x];
            let c = if x >= bpp { base[x - bpp] } else { 0 };
            raw.push(base[x].wrapping_sub(paeth(a, b, c)));
        }
        let mut zlib = vec![0x78, 0x01, 1];
        let len = raw.len() as u16;
        zlib.extend_from_slice(&len.to_le_bytes());
        zlib.extend_from_slice(&(!len).to_le_bytes());
        zlib.extend_from_slice(&raw);
        zlib.extend_from_slice(&adler32(&raw).to_be_bytes());
        push_chunk(&mut out, b"IDAT", &zlib);
        push_chunk(&mut out, b"IEND", &[]);

        let img = decode_png(&out).expect("Paeth 行应可还原");
        assert_eq!(img.pixel(0, 1).unwrap(), [10, 20, 30, 255]);
        assert_eq!(img.pixel(1, 1).unwrap(), [40, 50, 60, 255]);
    }

    #[test]
    fn 未知滤波器报错而不是静默出错() {
        let mut out = Vec::new();
        out.extend_from_slice(&PNG_SIGNATURE);
        let mut ihdr = Vec::new();
        ihdr.extend_from_slice(&1u32.to_be_bytes());
        ihdr.extend_from_slice(&1u32.to_be_bytes());
        ihdr.extend_from_slice(&[8, 0, 0, 0, 0]);
        push_chunk(&mut out, b"IHDR", &ihdr);
        let raw = vec![9u8, 0]; // filter=9 非法
        let mut zlib = vec![0x78, 0x01, 1];
        let len = raw.len() as u16;
        zlib.extend_from_slice(&len.to_le_bytes());
        zlib.extend_from_slice(&(!len).to_le_bytes());
        zlib.extend_from_slice(&raw);
        zlib.extend_from_slice(&adler32(&raw).to_be_bytes());
        push_chunk(&mut out, b"IDAT", &zlib);
        push_chunk(&mut out, b"IEND", &[]);
        let err = decode_png(&out).unwrap_err();
        assert!(err.to_string().contains("滤波器"), "{err}");
    }
}
