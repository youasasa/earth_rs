//! GLB（二进制 glTF）容器解析。
//!
//! # 对应 vsgXchange
//!
//! `vsgXchange-1.1.13/src/gltf/gltf.cpp:1662` 的 `gltf::read_glb`。
//!
//! # GLB 格式（glTF 2.0 规范 4.4）
//!
//! ```text
//! 12 字节头：
//!   char[4] magic   = "glTF"
//!   u32     version = 2
//!   u32     length  = 整个文件字节数
//! 之后是若干 chunk：
//!   u32  chunkLength
//!   u32  chunkType    // 0x4E4F534A = JSON, 0x004E4942 = BIN
//!   u8[] chunkData    // 长度 = chunkLength，**必须 4 字节对齐**
//! ```
//!
//! **第一个 chunk 必须是 JSON**，第二个（可选）是 BIN。
//!
//! # 关键规则（踩错就静默失败）
//!
//! 1. chunkLength **不含** chunk 头（8 字节）
//! 2. chunk 数据**必须 4 字节对齐**，补 `0x20`（空格）或 `0x00`
//! 3. `buffers[0]` 若**没有 uri** 且 `byteLength == BIN 块长度`，就用 BIN 块
//!    （`gltf.cpp:1750` 的判断）

use thiserror::Error;

/// GLB 解析错误。
#[derive(Debug, Error)]
pub enum GlbError {
    /// 文件太短，连头都不够。
    #[error("GLB 文件只有 {0} 字节，不足 12 字节头")]
    TooShort(usize),
    /// magic 不是 `glTF`。
    #[error("magic 不是 \"glTF\"，而是 {0:?}")]
    BadMagic([u8; 4]),
    /// 不是版本 2。
    #[error("GLB 版本 {0}，只支持 2")]
    UnsupportedVersion(u32),
    /// chunk 长度越界。
    #[error("chunk 长度 {len} 超出文件剩余 {remaining} 字节")]
    ChunkOutOfBounds {
        /// 声明的 chunk 长度。
        len: u32,
        /// 文件剩余长度。
        remaining: usize,
    },
    /// 第一个 chunk 不是 JSON。
    #[error("第一个 chunk 类型是 {0:#x}，应为 JSON（0x4E4F534A）")]
    FirstChunkNotJson(u32),
}

/// GLB 的 JSON 块类型。
pub const CHUNK_JSON: u32 = 0x4E4F_534A;
/// GLB 的 BIN 块类型。
pub const CHUNK_BIN: u32 = 0x004E_4942;

/// 解析结果：JSON 文本 + 可选的 BIN 数据。
#[derive(Debug)]
pub struct GlbContents {
    /// JSON 文本（第一个 chunk）。
    pub json: String,
    /// BIN 数据（第二个 chunk，**可能没有**）。
    pub bin: Option<Vec<u8>>,
}

/// 解析 GLB 字节流。
///
/// 对应 `gltf::read_glb`（`vsgXchange/src/gltf/gltf.cpp:1662`）：
/// 读 12 字节头 → 校验 magic → 读 chunk0（JSON）→ 读 chunk1（BIN，可选）。
pub fn parse(bytes: &[u8]) -> Result<GlbContents, GlbError> {
    if bytes.len() < 12 {
        return Err(GlbError::TooShort(bytes.len()));
    }

    // magic：直接取 4 字节比较。
    let magic: [u8; 4] = bytes[0..4].try_into().expect("切片长度是 4");
    if &magic != b"glTF" {
        return Err(GlbError::BadMagic(magic));
    }

    let version = u32::from_le_bytes(bytes[4..8].try_into().expect("4 字节"));
    if version != 2 {
        return Err(GlbError::UnsupportedVersion(version));
    }
    // `length`（bytes[8..12]）是**整个文件的字节数**。VSG 没校验它，
    // 我们也不校验——有些工具导出的 GLB 这个字段不准，校验反而误杀。
    let _file_length = u32::from_le_bytes(bytes[8..12].try_into().expect("4 字节"));

    let mut pos = 12usize;
    let mut json = None;
    let mut bin = None;
    let mut chunk_index = 0;

    while pos + 8 <= bytes.len() {
        let chunk_len =
            u32::from_le_bytes(bytes[pos..pos + 4].try_into().expect("4 字节")) as usize;
        let chunk_type = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().expect("4 字节"));
        pos += 8;

        if chunk_len > bytes.len() - pos {
            return Err(GlbError::ChunkOutOfBounds {
                len: chunk_len as u32,
                remaining: bytes.len() - pos,
            });
        }
        let data = &bytes[pos..pos + chunk_len];
        pos += chunk_len;

        if chunk_index == 0 && chunk_type != CHUNK_JSON {
            return Err(GlbError::FirstChunkNotJson(chunk_type));
        }

        match chunk_type {
            CHUNK_JSON => {
                // JSON 块是 UTF-8；尾部可能有补位空格（0x20），
                // `from_utf8_lossy` 容忍。
                json = Some(String::from_utf8_lossy(data).into_owned());
            }
            CHUNK_BIN => {
                bin = Some(data.to_vec());
            }
            _ => {
                // 未知 chunk（如扩展）：忽略。glTF 规范要求解析器跳过未知块。
            }
        }

        chunk_index += 1;
    }

    let json = json.ok_or(GlbError::TooShort(bytes.len()))?;
    Ok(GlbContents { json, bin })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 拼一个最小 GLB。
    fn make_glb(json: &str, bin: Option<&[u8]>) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"glTF");
        out.extend_from_slice(&2u32.to_le_bytes());
        // 先占位长度，最后填。
        out.extend_from_slice(&0u32.to_le_bytes());

        let json_bytes = json.as_bytes();
        out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(&CHUNK_JSON.to_le_bytes());
        out.extend_from_slice(json_bytes);

        if let Some(b) = bin {
            out.extend_from_slice(&(b.len() as u32).to_le_bytes());
            out.extend_from_slice(&CHUNK_BIN.to_le_bytes());
            out.extend_from_slice(b);
        }

        let total = out.len() as u32;
        out[8..12].copy_from_slice(&total.to_le_bytes());
        out
    }

    #[test]
    fn 解析最小glb() {
        let json = r#"{"asset":{"version":"2.0"}}"#;
        let glb = make_glb(json, None);
        let got = parse(&glb).expect("应能解析");
        assert_eq!(got.json, json);
        assert!(got.bin.is_none(), "没有 BIN 块");
    }

    #[test]
    fn 解析带bin块的glb() {
        let json = r#"{"asset":{"version":"2.0"}}"#;
        let bin = &[1u8, 2, 3, 4, 5, 6, 7, 8];
        let glb = make_glb(json, Some(bin));
        let got = parse(&glb).expect("应能解析");
        assert_eq!(got.json, json);
        assert_eq!(got.bin.as_deref(), Some(&bin[..]), "BIN 块应原样拿到");
    }

    /// magic 不对要明确报错——不要「解析出空场景」蒙混过去。
    #[test]
    fn magic不对报错() {
        let mut glb = make_glb(r#"{"asset":{"version":"2.0"}}"#, None);
        glb[0] = b'X';
        assert!(matches!(parse(&glb), Err(GlbError::BadMagic(_))));
    }

    /// 版本不是 2 要报错。
    #[test]
    fn 版本不对报错() {
        let mut glb = make_glb(r#"{"asset":{"version":"2.0"}}"#, None);
        glb[4..8].copy_from_slice(&1u32.to_le_bytes());
        assert!(matches!(parse(&glb), Err(GlbError::UnsupportedVersion(1))));
    }

    /// 第一个 chunk 不是 JSON（比如直接是 BIN）。
    #[test]
    fn 第一个块不是json报错() {
        let mut glb = make_glb(r#"{"asset":{"version":"2.0"}}"#, None);
        glb[16..20].copy_from_slice(&CHUNK_BIN.to_le_bytes());
        assert!(matches!(parse(&glb), Err(GlbError::FirstChunkNotJson(_))));
    }

    /// chunk 长度超过文件剩余字节 → 拒绝（防越界）。
    #[test]
    fn chunk越界报错() {
        let mut glb = make_glb(r#"{"asset":{"version":"2.0"}}"#, None);
        // 把 JSON chunk 的长度改成 999999。
        glb[12..16].copy_from_slice(&999999u32.to_le_bytes());
        assert!(matches!(
            parse(&glb),
            Err(GlbError::ChunkOutOfBounds { .. })
        ));
    }
}
