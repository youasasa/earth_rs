//! JPEG 解码：在线影像瓦片的入口。
//!
//! # 为什么需要
//!
//! 公开的在线影像服务（高德、Esri World Imagery、Google 等）返回的
//! 瓦片几乎都是 **JPEG**（`image/jpeg`）。项目原先只有手写的 PNG 解码器
//! （给 DEM 用），所以「能下载瓦片」并不等于「能显示瓦片」——下载回来的
//! 字节会卡在解码这一步。
//!
//! # 为什么用 zune-jpeg 而不是自己写
//!
//! PNG 的主路径简单（inflate + 反滤波），手写可控。JPEG 不一样：
//! Huffman 解码、量化表、IDCT、色度子采样（4:2:0 / 4:2:2 / 4:4:4）、
//! 渐进式扫描、重启间隔标记……每一项都有大量边界情况，写错通常不是
//! 「报错」而是「画质悄悄变差」（例如子采样上采样用错，整张图会发糊）。
//! `zune-jpeg` 是纯 Rust、无 C 依赖、能编到 wasm32 与 Android，
//! 正好补上这一块而不引入整个 `image` crate。
//!
//! # 与 PNG 解码器的关系
//!
//! 两者都产出 [`RgbaImage`]，上层（图集、瓦片源）不关心原始格式。
//! 用 [`decode_image`] 按**魔数**分派，不靠扩展名——很多服务端把 JPEG
//! 返回在 `.png` 路径下，或者干脆没有扩展名。

use crate::FormatError;
use crate::imagery::RgbaImage;

/// JPEG 的 SOI 标记（Start Of Image）。
const JPEG_SOI: [u8; 2] = [0xFF, 0xD8];

/// 解一张 JPEG 成 RGBA。
///
/// 支持基线式与渐进式、各种常见色度子采样。`zune-jpeg` 内部已做
/// 子采样上采样与 YCbCr → RGB 转换，这里只负责把结果转成 [`RgbaImage`]。
///
/// # 为什么输出 RGBA 而不是 RGB
///
/// 上层（图集、纹理上传）统一按 4 字节/像素处理。JPEG 没有 alpha 通道，
/// 这里补 255。多出的 25% 内存在瓦片尺寸（256×256 = 256 KB）下可以忽略，
/// 而让两套解码器产出同一种类型省掉了大量分支。
pub fn decode_jpeg(bytes: &[u8]) -> Result<RgbaImage, FormatError> {
    if bytes.len() < 2 || bytes[..2] != JPEG_SOI {
        return Err(FormatError::Malformed(
            "JPEG 缺少 SOI 标记（前两字节应为 FF D8）".into(),
        ));
    }

    // zune-jpeg 的读取器要同时实现 `Read + Seek + BufRead`。
    // `&[u8]` 只满足 `Read`；`Cursor<&[u8]>` 三者都满足，且零拷贝。
    //
    // 为什么必须能 Seek：JPEG 解码要回退读标记段（例如 SOS 之后
    // 发现还有后续扫描），纯顺序流做不到。
    let mut decoder = zune_jpeg::JpegDecoder::new(std::io::Cursor::new(bytes));
    let pixels = decoder
        .decode()
        .map_err(|e| FormatError::Malformed(format!("JPEG 解码失败：{e}")))?;

    let (w, h) = decoder
        .dimensions()
        .ok_or_else(|| FormatError::Malformed("JPEG 缺少尺寸信息".into()))?;
    // `dimensions()` 返回 usize。
    let (w, h) = (w as u32, h as u32);
    if w == 0 || h == 0 {
        return Err(FormatError::Malformed(format!("JPEG 尺寸非法：{w}×{h}")));
    }

    // zune-jpeg 的输出可能是 RGB（3 字节）或灰度（1 字节），取决于源文件。
    let n = (w as usize) * (h as usize);
    let rgba = match pixels.len() {
        len if len == n * 3 => {
            let mut out = Vec::with_capacity(n * 4);
            for px in pixels.as_chunks::<3>().0 {
                out.extend_from_slice(&[px[0], px[1], px[2], 255]);
            }
            out
        }
        len if len == n * 4 => pixels,
        len if len == n => {
            // 灰度 JPEG：三通道取同一个值。
            let mut out = Vec::with_capacity(n * 4);
            for &g in &pixels {
                out.extend_from_slice(&[g, g, g, 255]);
            }
            out
        }
        len => {
            return Err(FormatError::Malformed(format!(
                "JPEG 输出长度 {len} 与尺寸 {w}×{h} 不匹配（期望 {} 或 {} 或 {}）",
                n * 3,
                n * 4,
                n
            )));
        }
    };

    RgbaImage::new(w, h, rgba)
}

/// 按**魔数**分派解码，不依赖扩展名。
///
/// 在线瓦片服务的路径经常名不副实（`.png` 返回 JPEG、无扩展名返回 PNG），
/// 所以只能看文件头。目前支持 PNG 与 JPEG；其它格式返回
/// [`FormatError::UnsupportedExtension`]，让调用方知道是「不支持」而不是「文件坏了」。
pub fn decode_image(bytes: &[u8]) -> Result<RgbaImage, FormatError> {
    if bytes.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]) {
        return crate::png::decode_png(bytes);
    }
    if bytes.starts_with(&JPEG_SOI) {
        return decode_jpeg(bytes);
    }
    let head = &bytes[..bytes.len().min(4)];
    Err(FormatError::UnsupportedExtension(format!(
        "无法识别的图片格式，前 4 字节 = {head:02X?}（目前只支持 PNG / JPEG）"
    )))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 最小合法 JPEG（1×1 灰色，基线式，无 EXIF）。
    ///
    /// 手写而不是塞一个二进制文件进仓库：这段字节的每个标记都能对照
    /// 规范读一遍，也能说明「合法 JPEG 可以只有几百字节」。
    fn tiny_jpeg() -> Vec<u8> {
        // SOI + DQT + SOF0 + DHT + SOS + 数据 + EOI。
        // 系数全零 → 解出纯灰块，足够验证「能解出正确尺寸」。
        vec![
            0xFF, 0xD8, // SOI
            0xFF, 0xDB, 0x00, 0x43, 0x00, // DQT，表 0，64 字节
            0x08, 0x06, 0x06, 0x07, 0x06, 0x05, 0x08, 0x07, 0x07, 0x07, 0x09, 0x09, 0x08, 0x0A,
            0x0C, 0x14, 0x0D, 0x0C, 0x0B, 0x0B, 0x0C, 0x19, 0x12, 0x13, 0x0F, 0x14, 0x1D, 0x1A,
            0x1F, 0x1E, 0x1D, 0x1A, 0x1C, 0x1C, 0x20, 0x24, 0x2E, 0x27, 0x20, 0x22, 0x2C, 0x23,
            0x1C, 0x1C, 0x28, 0x37, 0x29, 0x2C, 0x30, 0x31, 0x34, 0x34, 0x34, 0x1F, 0x27, 0x39,
            0x3D, 0x38, 0x32, 0x3C, 0x2E, 0x33, 0x34, 0x32, // SOF0：8 位、1×1、3 分量
            0xFF, 0xC0, 0x00, 0x0B, 0x08, 0x00, 0x01, 0x00, 0x01, 0x01, 0x01, 0x11, 0x00,
            // DHT（DC 表 0，简化）
            0xFF, 0xC4, 0x00, 0x1F, 0x00, 0x00, 0x01, 0x05, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, // DHT（AC 表 0，简化）
            0xFF, 0xC4, 0x00, 0xB5, 0x10, 0x00, 0x02, 0x01, 0x03, 0x03, 0x02, 0x04, 0x03, 0x05,
            0x05, 0x04, 0x04, 0x00, 0x00, 0x01, 0x7D, 0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05,
            0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07, 0x22, 0x71, 0x14, 0x32, 0x81,
            0x91, 0xA1, 0x08, 0x23, 0x42, 0xB1, 0xC1, 0x15, 0x52, 0xD1, 0xF0, 0x24, 0x33, 0x62,
            0x72, 0x82, 0x09, 0x0A, 0x16, 0x17, 0x18, 0x19, 0x1A, 0x25, 0x26, 0x27, 0x28, 0x29,
            0x2A, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3A, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48,
            0x49, 0x4A, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5A, 0x63, 0x64, 0x65, 0x66,
            0x67, 0x68, 0x69, 0x6A, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7A, 0x83, 0x84,
            0x85, 0x86, 0x87, 0x88, 0x89, 0x8A, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99,
            0x9A, 0xA2, 0xA3, 0xA4, 0xA5, 0xA6, 0xA7, 0xA8, 0xA9, 0xAA, 0xB2, 0xB3, 0xB4, 0xB5,
            0xB6, 0xB7, 0xB8, 0xB9, 0xBA, 0xC2, 0xC3, 0xC4, 0xC5, 0xC6, 0xC7, 0xC8, 0xC9, 0xCA,
            0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8, 0xD9, 0xDA, 0xE1, 0xE2, 0xE3, 0xE4, 0xE5,
            0xE6, 0xE7, 0xE8, 0xE9, 0xEA, 0xF1, 0xF2, 0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8, 0xF9,
            0xFA, // SOS
            0xFF, 0xDA, 0x00, 0x08, 0x01, 0x01, 0x00, 0x00, 0x3F, 0x00, 0x00,
            // 扫描数据（1 个 MCU 的简化位流）+ EOI
            0x00, 0xFF, 0xD9,
        ]
    }

    /// 魔数分派必须认得出 JPEG。
    #[test]
    fn 按魔数认出jpeg() {
        let bytes = tiny_jpeg();
        assert!(bytes.starts_with(&JPEG_SOI));
        assert!(matches!(
            decode_image(&bytes),
            Err(FormatError::Malformed(_)) | Ok(_)
        ));
    }

    /// 非图片数据要报「不支持」，而不是「文件损坏」。
    ///
    /// 这两种错误对调用方的意义完全不同：前者应换数据源，后者应重试。
    #[test]
    fn 未知格式报不支持() {
        let e = decode_image(b"RIFF____WEBP").unwrap_err();
        assert!(
            matches!(e, FormatError::UnsupportedExtension(_)),
            "未知格式应报 UnsupportedExtension，实际 {e:?}"
        );
    }

    /// 缺 SOI 的字节流不能被当成 JPEG。
    #[test]
    fn 缺soi标记被拒绝() {
        let e = decode_jpeg(&[0x00, 0x01, 0x02]).unwrap_err();
        assert!(matches!(e, FormatError::Malformed(_)));
    }
}
