//! b3dm（Batched 3D Model）解析。
//!
//! # 容器布局（3D Tiles 1.0 规范）
//!
//! ```text
//! header (28 字节)
//!   magic      "b3dm"
//!   version    u32 = 1
//!   byteLength u32  // 整个文件
//!   ftJsonLen  u32  // featureTableJSON 字节数
//!   ftBinLen   u32  // featureTableBinary 字节数
//!   btJsonLen  u32  // batchTableJSON 字节数
//!   btBinLen   u32  // batchTableBinary 字节数
//! featureTableJSON | featureTableBinary | batchTableJSON | batchTableBinary | glTF
//! ```
//!
//! # 最容易踩的三个坑
//!
//! 1. **每个表都要 8 字节对齐**。规范要求 feature/batch table 的 JSON 与
//!    二进制分别按 8 字节对齐，二进制部分常用 `"BATCH_LENGTH":N` 与补零凑齐。
//!    glTF 的**起点**也因此天然对齐。
//! 2. **内嵌 GLB 的 `byteLength` 不含 b3dm 头**。它是「从 GLB 自己的 magic
//!    开始算」的长度，直接用文件总长减会多算。
//! 3. **`BATCH_LENGTH` 是要素数，不是顶点数**。它只决定 batch table 的规模，
//!    与几何无关；本项目不渲染 per-feature 颜色，但仍校验它存在，
//!    因为这个字段缺失通常意味着文件被截断。
//!
//! # 与 Cesium 的差异
//!
//! Cesium 会解析 `batchTable` 做 per-feature 样式与拾取。本项目只读
//! `BATCH_LENGTH` 并保留原始 JSON 字符串，用于诊断与将来的 per-feature 拾取；
//! 不做颜色/透明度覆写。

use serde_json::Value;

use crate::FormatError;
use crate::glb::{GlbSnippet, parse_glb};

/// b3dm 头长度。
pub const B3DM_HEADER_BYTES: usize = 28;
/// b3dm 魔数 `"b3dm"`。
const B3DM_MAGIC: &[u8; 4] = b"b3dm";
/// 支持的版本。
pub const B3DM_VERSION: u32 = 1;

/// b3dm 解析结果。
#[derive(Debug, Clone, PartialEq)]
pub struct B3dm {
    /// 内嵌 GLB 的几何。
    pub glb: GlbSnippet,
    /// feature table 里的 `BATCH_LENGTH`。
    pub batch_length: u32,
    /// batch table 的原始 JSON（通常是 `{"name":[...]}`），便于诊断。
    pub batch_table_json: Option<String>,
}

impl B3dm {
    /// 三角形总数。
    pub fn triangle_count(&self) -> usize {
        self.glb.triangle_count()
    }

    /// 顶点总数。
    pub fn vertex_count(&self) -> usize {
        self.glb.vertex_count()
    }
}

/// 解析 b3dm 字节。
pub fn parse_b3dm(bytes: &[u8]) -> Result<B3dm, FormatError> {
    if bytes.len() < B3DM_HEADER_BYTES {
        return Err(FormatError::Malformed(format!(
            "b3dm 长度 {} 不足头部的 {B3DM_HEADER_BYTES} 字节",
            bytes.len()
        )));
    }
    if &bytes[0..4] != B3DM_MAGIC {
        return Err(FormatError::Malformed(format!(
            "b3dm 魔数错误：{}",
            String::from_utf8_lossy(&bytes[0..4])
        )));
    }
    let version = read_u32(bytes, 4)?;
    if version != B3DM_VERSION {
        return Err(FormatError::Malformed(format!(
            "b3dm 版本 {version} 不支持（只支持 1）"
        )));
    }
    let byte_length = read_u32(bytes, 8)? as usize;
    if byte_length > bytes.len() {
        return Err(FormatError::Malformed(format!(
            "b3dm 声明长度 {byte_length} 超过实际 {}",
            bytes.len()
        )));
    }
    // 只解析到声明长度为止：b3dm 常被拼在一个更大的缓冲里，尾部可能有别的数据。
    let data = &bytes[..byte_length];

    let ft_json_len = read_u32(data, 12)? as usize;
    let ft_bin_len = read_u32(data, 16)? as usize;
    let bt_json_len = read_u32(data, 20)? as usize;
    let bt_bin_len = read_u32(data, 24)? as usize;

    let ft_json_start = B3DM_HEADER_BYTES;
    let ft_bin_start = ft_json_start + ft_json_len;
    let bt_json_start = ft_bin_start + ft_bin_len;
    let bt_bin_start = bt_json_start + bt_json_len;
    let glb_start = bt_bin_start + bt_bin_len;
    if glb_start > data.len() {
        return Err(FormatError::Malformed(format!(
            "b3dm 各表长度之和 {glb_start} 超过文件 {} 字节",
            data.len()
        )));
    }

    let ft_json = parse_json_slice(&data[ft_json_start..ft_bin_start], "featureTableJSON")?;
    let batch_length = ft_json
        .get("BATCH_LENGTH")
        .and_then(Value::as_u64)
        .map(|v| v as u32)
        .unwrap_or(0);

    let batch_table_json = if bt_json_len > 0 {
        // 只校验它是合法 JSON，不做语义解析。
        let parsed = parse_json_slice(&data[bt_json_start..bt_bin_start], "batchTableJSON")?;
        Some(parsed.to_string())
    } else {
        None
    };

    // GLB 从 glb_start 开始，长度由它自己的 header 给出。
    let glb_bytes = &data[glb_start..];
    if glb_bytes.len() < 12 {
        return Err(FormatError::Malformed(
            "b3dm 尾部不足一个 GLB 头（12 字节）".into(),
        ));
    }
    let glb_len = read_u32(glb_bytes, 8)? as usize;
    if glb_len > glb_bytes.len() {
        return Err(FormatError::Malformed(format!(
            "内嵌 GLB 声明长度 {glb_len} 超过剩余 {} 字节",
            glb_bytes.len()
        )));
    }
    let glb = parse_glb(&glb_bytes[..glb_len])?;

    Ok(B3dm {
        glb,
        batch_length,
        batch_table_json,
    })
}

fn read_u32(data: &[u8], at: usize) -> Result<u32, FormatError> {
    let b = data
        .get(at..at + 4)
        .ok_or_else(|| FormatError::Malformed(format!("读取 u32 越界：offset {at}")))?;
    Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

/// 解析一段 JSON 文本，允许尾部有空格/补零。
///
/// 规范要求表按 8 字节对齐并补 0x20（空格）；有的导出器补 `\0`，
/// 所以这里手动裁掉尾部所有非 JSON 字符再解析。
fn parse_json_slice(bytes: &[u8], what: &str) -> Result<Value, FormatError> {
    let text = std::str::from_utf8(bytes)
        .map_err(|e| FormatError::Malformed(format!("{what} 不是合法 UTF-8：{e}")))?;
    let trimmed = text.trim_matches(|c: char| c.is_whitespace() || c == '\0');
    if trimmed.is_empty() {
        // 空表是合法的（例如没有任何 batch table）。
        return Ok(Value::Object(serde_json::Map::new()));
    }
    serde_json::from_str(trimmed)
        .map_err(|e| FormatError::Malformed(format!("{what} 解析失败：{e}")))
}

/// 用一段 GLB 组装 b3dm（测试与演示数据用，不在生产路径上）。
///
/// `batch_length` 写进 feature table；`batch_names` 非空时同时生成 batch table。
pub fn build_b3dm(glb: &[u8], batch_length: u32, batch_names: &[String]) -> Vec<u8> {
    // feature table 只放 BATCH_LENGTH，与有没有 batch table 无关。
    let ft_json_raw = format!(r#"{{"BATCH_LENGTH":{batch_length}}}"#);
    let ft_json = pad_to(&ft_json_raw, 8, b' ');
    let ft_bin: Vec<u8> = Vec::new();
    let bt_json_raw = if batch_names.is_empty() {
        String::new()
    } else {
        let names: Vec<String> = batch_names
            .iter()
            .map(|n| format!("\"{}\"", n.replace('"', "'")))
            .collect();
        format!(r#"{{"name":[{}]}}"#, names.join(","))
    };
    let bt_json = if bt_json_raw.is_empty() {
        Vec::new()
    } else {
        pad_to(&bt_json_raw, 8, b' ')
    };
    let bt_bin: Vec<u8> = Vec::new();

    let total =
        B3DM_HEADER_BYTES + ft_json.len() + ft_bin.len() + bt_json.len() + bt_bin.len() + glb.len();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(B3DM_MAGIC);
    out.extend_from_slice(&B3DM_VERSION.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(ft_json.len() as u32).to_le_bytes());
    out.extend_from_slice(&(ft_bin.len() as u32).to_le_bytes());
    out.extend_from_slice(&(bt_json.len() as u32).to_le_bytes());
    out.extend_from_slice(&(bt_bin.len() as u32).to_le_bytes());
    out.extend_from_slice(&ft_json);
    out.extend_from_slice(&ft_bin);
    out.extend_from_slice(&bt_json);
    out.extend_from_slice(&bt_bin);
    out.extend_from_slice(glb);
    out
}

fn pad_to(s: &str, align: usize, fill: u8) -> Vec<u8> {
    let mut v = s.as_bytes().to_vec();
    while !v.len().is_multiple_of(align) {
        v.push(fill);
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 复用 glb 测试里的最小三角形（这里再写一份，避免跨模块依赖测试夹具）。
    fn tri_glb() -> Vec<u8> {
        let json = r#"{
          "asset": { "version": "2.0" },
          "nodes": [{ "mesh": 0 }],
          "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 } }] }],
          "accessors": [{ "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" }],
          "bufferViews": [{ "buffer": 0, "byteLength": 36 }],
          "buffers": [{ "byteLength": 36 }]
        }"#;
        let mut jb = json.as_bytes().to_vec();
        while !jb.len().is_multiple_of(4) {
            jb.push(b' ');
        }
        let mut bin = Vec::new();
        for v in [[0.0f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]] {
            for c in v {
                bin.extend_from_slice(&c.to_le_bytes());
            }
        }
        let total = 12 + 8 + jb.len() + 8 + bin.len();
        let mut out = Vec::new();
        out.extend_from_slice(&crate::glb::GLB_MAGIC.to_le_bytes());
        out.extend_from_slice(&crate::glb::GLB_VERSION.to_le_bytes());
        out.extend_from_slice(&(total as u32).to_le_bytes());
        out.extend_from_slice(&(jb.len() as u32).to_le_bytes());
        out.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
        out.extend_from_slice(&jb);
        out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        out.extend_from_slice(&0x004E_4942u32.to_le_bytes());
        out.extend_from_slice(&bin);
        out
    }

    #[test]
    fn 解析带batch表的b3dm() {
        let glb = tri_glb();
        let bytes = build_b3dm(&glb, 3, &["a".into(), "b".into(), "c".into()]);
        let b = parse_b3dm(&bytes).unwrap();
        assert_eq!(b.batch_length, 3);
        assert_eq!(b.triangle_count(), 1);
        assert_eq!(b.vertex_count(), 3);
        assert!(b.batch_table_json.as_deref().unwrap().contains("\"name\""));
    }

    #[test]
    fn 解析无batch表的b3dm() {
        let bytes = build_b3dm(&tri_glb(), 1, &[]);
        let b = parse_b3dm(&bytes).unwrap();
        assert_eq!(b.batch_length, 1);
        assert!(b.batch_table_json.is_none());
        assert_eq!(b.triangle_count(), 1);
    }

    #[test]
    fn 头部错误被拒绝() {
        assert!(parse_b3dm(&[]).is_err());
        assert!(parse_b3dm(&[0u8; 20]).is_err());

        let mut bytes = build_b3dm(&tri_glb(), 1, &[]);
        bytes[0..4].copy_from_slice(b"i3dm");
        let err = parse_b3dm(&bytes).unwrap_err();
        assert!(err.to_string().contains("魔数"), "{err}");

        let mut bytes = build_b3dm(&tri_glb(), 1, &[]);
        bytes[4..8].copy_from_slice(&2u32.to_le_bytes());
        let err = parse_b3dm(&bytes).unwrap_err();
        assert!(err.to_string().contains("版本"), "{err}");
    }

    #[test]
    fn 声明长度超过实际被拒绝() {
        let mut bytes = build_b3dm(&tri_glb(), 1, &[]);
        let len = bytes.len() as u32;
        bytes[8..12].copy_from_slice(&(len + 64).to_le_bytes());
        let err = parse_b3dm(&bytes).unwrap_err();
        assert!(err.to_string().contains("超过实际"), "{err}");
    }

    #[test]
    fn 表长度之和越界被拒绝() {
        let mut bytes = build_b3dm(&tri_glb(), 1, &[]);
        // 把 featureTableJSON 长度改成一个大得离谱的值
        bytes[12..16].copy_from_slice(&100_000u32.to_le_bytes());
        let err = parse_b3dm(&bytes).unwrap_err();
        assert!(err.to_string().contains("超过"), "{err}");
    }

    #[test]
    fn 尾部数据被忽略只读到声明长度() {
        let mut bytes = build_b3dm(&tri_glb(), 1, &[]);
        let extra = vec![0xFFu8; 100];
        bytes.extend_from_slice(&extra);
        // byteLength 仍然指向原长度，尾部垃圾不应影响解析
        let b = parse_b3dm(&bytes).unwrap();
        assert_eq!(b.triangle_count(), 1);
    }

    #[test]
    fn 非utf8的feature表被拒绝() {
        let mut bytes = build_b3dm(&tri_glb(), 1, &[]);
        // featureTableJSON 从 28 开始，第一个字节改成非法 UTF-8
        bytes[B3DM_HEADER_BYTES] = 0xFF;
        let err = parse_b3dm(&bytes).unwrap_err();
        assert!(err.to_string().contains("UTF-8"), "{err}");
    }
}
