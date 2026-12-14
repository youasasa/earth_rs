//! cmpt（Composite）容器解析。
//!
//! # 对应 vsgXchange
//!
//! `vsgXchange-1.1.13/src/3DTiles/cmpt.cpp` 的 `Tiles3D::read_cmpt`（第 31 行起）。
//!
//! # 格式（3D Tiles 1.0，Composite）
//!
//! ```text
//! 16 字节头：
//!   char[4] magic       = "cmpt"
//!   u32     version     = 1
//!   u32     byteLength  = 整个文件字节数
//!   u32     tilesLength = 内嵌瓦片的总字节数
//! 之后：**若干个内嵌瓦片**，每个自己带完整头
//!   （b3dm / i3dm / pnts，或另一个 cmpt——可嵌套）
//! ```
//!
//! 内嵌瓦片之间**没有长度前缀**——要靠读每个瓦片自己的头部
//! （`byteLength` 字段）来知道它是多长。这就是 `tilesLength` 存在的原因：
//! 它是所有内嵌瓦片的总长，用来判断什么时候读完了。

use thiserror::Error;

/// cmpt 解析错误。
#[derive(Debug, Error)]
pub enum CmptError {
    /// 文件太短。
    #[error("cmpt 文件只有 {0} 字节，不足 16 字节头")]
    TooShort(usize),
    /// magic 不对。
    #[error("magic 不是 \"cmpt\"，而是 {0:?}")]
    BadMagic([u8; 4]),
    /// 声明的长度越界。
    #[error("cmpt 声明的 byteLength {declared} 超过实际 {actual}")]
    LengthOutOfRange {
        /// 声明的长度。
        declared: u32,
        /// 实际长度。
        actual: usize,
    },
    /// 内嵌瓦片的头读不出来（截断）。
    #[error("内嵌瓦片在偏移 {offset} 处截断")]
    TruncatedInner {
        /// 出问题的偏移。
        offset: usize,
    },
}

/// cmpt 的 16 字节头。
#[derive(Debug, Clone, Copy, Default)]
pub struct Header {
    /// 版本。
    pub version: u32,
    /// 整个文件字节数。
    pub byte_length: u32,
    /// 内嵌瓦片总字节数。
    pub tiles_length: u32,
}

impl Header {
    /// 头部字节数（4 个 u32 = 16）。
    pub const SIZE: usize = 16;
}

/// 一个内嵌瓦片（字节切片）。
#[derive(Debug, Clone)]
pub struct InnerTile {
    /// 内嵌瓦片的**整段字节**（含它自己的头）。可以直接交给
    /// `b3dm::parse` / `i3dm::parse` / `cmpt::parse` 递归处理。
    pub bytes: Vec<u8>,
    /// 它的 magic（4 字节），方便判断是什么格式。
    pub magic: [u8; 4],
}

/// 解析 cmpt。
pub fn parse(bytes: &[u8]) -> Result<(Header, Vec<InnerTile>), CmptError> {
    if bytes.len() < Header::SIZE {
        return Err(CmptError::TooShort(bytes.len()));
    }

    let magic: [u8; 4] = bytes[0..4].try_into().expect("4 字节");
    if &magic != b"cmpt" {
        return Err(CmptError::BadMagic(magic));
    }

    let header = Header {
        version: u32::from_le_bytes(bytes[4..8].try_into().expect("4 字节")),
        byte_length: u32::from_le_bytes(bytes[8..12].try_into().expect("4 字节")),
        tiles_length: u32::from_le_bytes(bytes[12..16].try_into().expect("4 字节")),
    };

    if header.byte_length as usize > bytes.len() {
        return Err(CmptError::LengthOutOfRange {
            declared: header.byte_length,
            actual: bytes.len(),
        });
    }

    // 逐个读内嵌瓦片。
    //
    // **没有长度前缀**：每个内嵌瓦片靠自己的 `byteLength` 字段定长。
    // 三种格式的 `byteLength` 都在 **偏移 8..12**（magic 4 + version 4）。
    // 这点从 b3dm/i3dm 的头结构可以直接看出（都是同构的前三字段）。
    let mut tiles = Vec::new();
    let mut pos = Header::SIZE;
    let end = (Header::SIZE + header.tiles_length as usize).min(bytes.len());

    while pos + 12 <= end {
        let inner_magic: [u8; 4] = bytes[pos..pos + 4].try_into().expect("4 字节");
        let inner_len =
            u32::from_le_bytes(bytes[pos + 8..pos + 12].try_into().expect("4 字节")) as usize;

        if inner_len < 12 || pos + inner_len > end {
            return Err(CmptError::TruncatedInner { offset: pos });
        }

        tiles.push(InnerTile {
            bytes: bytes[pos..pos + inner_len].to_vec(),
            magic: inner_magic,
        });
        pos += inner_len;
    }

    Ok((header, tiles))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 造一个最小的「假 b3dm」：magic + version + byteLength。
    fn fake_b3dm(len: usize) -> Vec<u8> {
        let mut v = vec![0u8; len];
        v[0..4].copy_from_slice(b"b3dm");
        v[4..8].copy_from_slice(&1u32.to_le_bytes());
        v[8..12].copy_from_slice(&(len as u32).to_le_bytes());
        v
    }

    fn make_cmpt(inner: &[Vec<u8>]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"cmpt");
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes()); // byteLength 占位
        let tiles_len: usize = inner.iter().map(|v| v.len()).sum();
        out.extend_from_slice(&(tiles_len as u32).to_le_bytes());
        for v in inner {
            out.extend_from_slice(v);
        }
        let total = out.len() as u32;
        out[8..12].copy_from_slice(&total.to_le_bytes());
        out
    }

    #[test]
    fn 解析两个内嵌瓦片() {
        let a = fake_b3dm(40);
        let b = fake_b3dm(60);
        let c = make_cmpt(&[a.clone(), b.clone()]);
        let (h, tiles) = parse(&c).expect("应能解析");
        assert_eq!(h.tiles_length, 100, "两片总长 40+60");
        assert_eq!(tiles.len(), 2, "两片");
        assert_eq!(tiles[0].bytes.len(), 40);
        assert_eq!(tiles[1].bytes.len(), 60);
        // magic 也是各自文件的。
        assert_eq!(&tiles[0].magic, b"b3dm");
        assert_eq!(&tiles[1].magic, b"b3dm");
    }

    /// 内嵌瓦片长度不一致时要按各自的 byteLength 跳。
    #[test]
    fn 变长内嵌瓦片() {
        let c = make_cmpt(&[fake_b3dm(24), fake_b3dm(16), fake_b3dm(32)]);
        let (_, tiles) = parse(&c).expect("应能解析");
        assert_eq!(tiles.len(), 3);
        assert_eq!(tiles[0].bytes.len(), 24);
        assert_eq!(tiles[1].bytes.len(), 16);
        assert_eq!(tiles[2].bytes.len(), 32);
    }

    #[test]
    fn magic不对报错() {
        let mut c = make_cmpt(&[fake_b3dm(24)]);
        c[0] = b'Z';
        assert!(matches!(parse(&c), Err(CmptError::BadMagic(_))));
    }

    /// 内嵌瓦片长度超出 cmpt 范围 → 报错，不越界读。
    #[test]
    fn 内嵌瓦片越界报错() {
        let mut c = make_cmpt(&[fake_b3dm(24)]);
        // 把内嵌瓦片的 length 改大。
        let inner_start = Header::SIZE;
        c[inner_start + 8..inner_start + 12].copy_from_slice(&9999u32.to_le_bytes());
        assert!(matches!(parse(&c), Err(CmptError::TruncatedInner { .. })));
    }
}
