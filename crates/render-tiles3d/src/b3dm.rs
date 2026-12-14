//! b3dm（Batched 3D Model）容器解析。
//!
//! # 对应 vsgXchange
//!
//! `vsgXchange-1.1.13/src/3DTiles/b3dm.cpp`：
//! `Tiles3D::read_b3dm`（第 73 行起）。
//!
//! # 格式（3D Tiles 1.0 规范，Batched 3D Model）
//!
//! ```text
//! 28 字节头（7 个字段，全是 u32）：
//!   char[4] magic                       = "b3dm"
//!   u32     version                     = 1
//!   u32     byteLength                  = 整个文件字节数
//!   u32     featureTableJSONByteLength
//!   u32     featureTableBinaryByteLength
//!   u32     batchTableJSONByteLength
//!   u32     batchTableBinaryByteLength
//! 之后依次是：
//!   featureTable JSON / binary
//!   batchTable   JSON / binary
//!   **glb**（一个完整的 GLB 字节流）
//! ```
//!
//! # 两处容易踩的细节
//!
//! 1. **glb 字段长度不是头里给定的** —— 要算：
//!    `byteLength - 28 - (四个表长度之和)`
//!    （`b3dm.cpp:177-179`）
//!
//! 2. **`RTC_CENTER`** 在 feature table 里（JSON 或 binary 两种形式）。
//!    它是「相对中心」的平移量，**要包一层平移矩阵**：glTF 里的坐标是
//!    相对它写的。`b3dm.cpp:188-198` 就是这么做的。
//!    漏了它，模型会跑到地球球心附近（因为 glTF 坐标是以 0 为原点的）。

use thiserror::Error;

/// b3dm 解析错误。
#[derive(Debug, Error)]
pub enum B3dmError {
    /// 文件太短，连 28 字节头都不够。
    #[error("b3dm 文件只有 {0} 字节，不足 28 字节头")]
    TooShort(usize),
    /// magic 不是 `b3dm`。
    #[error("magic 不是 \"b3dm\"，而是 {0:?}")]
    BadMagic([u8; 4]),
    /// 头部声明的总长超过实际字节数。
    #[error("b3dm 声明的 byteLength {declared} 超过实际 {actual}")]
    LengthOutOfRange {
        /// 头里声明的长度。
        declared: u32,
        /// 实际长度。
        actual: usize,
    },
    /// glb 字段为空（没有模型）。
    #[error("b3dm 里没有 glb 数据")]
    MissingGltf,
}

/// b3dm 的 28 字节头。
#[derive(Debug, Clone, Copy, Default)]
pub struct Header {
    /// 版本（1）。
    pub version: u32,
    /// 整个文件字节数。
    pub byte_length: u32,
    /// featureTable JSON 字节数。
    pub feature_table_json_len: u32,
    /// featureTable binary 字节数。
    pub feature_table_bin_len: u32,
    /// batchTable JSON 字节数。
    pub batch_table_json_len: u32,
    /// batchTable binary 字节数。
    pub batch_table_bin_len: u32,
}

impl Header {
    /// 头部字节数（7 个 u32 = 28）。
    pub const SIZE: usize = 28;
}

/// 解析结果。
#[derive(Debug, Clone)]
pub struct Contents {
    /// 头部。
    pub header: Header,
    /// feature table 的 JSON 文本（可能为空）。
    pub feature_table_json: String,
    /// feature table 的 binary 段。
    pub feature_table_bin: Vec<u8>,
    /// batch table 的 JSON 文本（可能为空）。
    pub batch_table_json: String,
    /// batch table 的 binary 段。
    pub batch_table_bin: Vec<u8>,
    /// **glb 字节流**（可直接交给 `render-gltf` 的 `load_glb`）。
    pub gltf_glb: Vec<u8>,
    /// 从 feature table 里读出的 `RTC_CENTER`（若有）。
    pub rtc_center: Option<[f64; 3]>,
    /// `BATCH_LENGTH`（若 feature table 里有）。
    pub batch_length: Option<u32>,
}

/// 解析 b3dm。
///
/// 对照 `vsgXchange/src/3DTiles/b3dm.cpp:73` 的 `read_b3dm`。
pub fn parse(bytes: &[u8]) -> Result<Contents, B3dmError> {
    if bytes.len() < Header::SIZE {
        return Err(B3dmError::TooShort(bytes.len()));
    }

    let magic: [u8; 4] = bytes[0..4].try_into().expect("4 字节");
    if &magic != b"b3dm" {
        return Err(B3dmError::BadMagic(magic));
    }

    let header = Header {
        version: u32::from_le_bytes(bytes[4..8].try_into().expect("4 字节")),
        byte_length: u32::from_le_bytes(bytes[8..12].try_into().expect("4 字节")),
        feature_table_json_len: u32::from_le_bytes(bytes[12..16].try_into().expect("4 字节")),
        feature_table_bin_len: u32::from_le_bytes(bytes[16..20].try_into().expect("4 字节")),
        batch_table_json_len: u32::from_le_bytes(bytes[20..24].try_into().expect("4 字节")),
        batch_table_bin_len: u32::from_le_bytes(bytes[24..28].try_into().expect("4 字节")),
    };

    if header.byte_length as usize > bytes.len() {
        return Err(B3dmError::LengthOutOfRange {
            declared: header.byte_length,
            actual: bytes.len(),
        });
    }

    // 按顺序切四张表 + glb。
    let mut pos = Header::SIZE;
    let mut cut = |len: u32| -> &[u8] {
        let n = len as usize;
        let s = &bytes[pos..(pos + n).min(bytes.len())];
        pos += n;
        s
    };

    let ft_json = cut(header.feature_table_json_len);
    let ft_bin = cut(header.feature_table_bin_len);
    let bt_json = cut(header.batch_table_json_len);
    let bt_bin = cut(header.batch_table_bin_len);

    // **glb 长度要算**（b3dm.cpp:177-179）：
    // byteLength - 28 - 四个表长度之和
    let tables = header.feature_table_json_len
        + header.feature_table_bin_len
        + header.batch_table_json_len
        + header.batch_table_bin_len;
    let glb_len = (header.byte_length as usize)
        .saturating_sub(Header::SIZE)
        .saturating_sub(tables as usize);
    if glb_len == 0 || pos + glb_len > bytes.len() {
        return Err(B3dmError::MissingGltf);
    }
    let glb = bytes[pos..pos + glb_len].to_vec();

    // feature table 解析。JSON 里的字段名是 `RTC_CENTER` / `BATCH_LENGTH`；
    // 若 JSON 里没有 RTC_CENTER 而 binary 段有（3D Tiles 1.0 允许 RTC_CENTER
    // 放在 binary 段，3 个 float），则取前 12 字节。
    let ft_json_str = String::from_utf8_lossy(ft_json).into_owned();
    let (rtc_center, batch_length) = parse_feature_table(&ft_json_str, ft_bin);

    Ok(Contents {
        header,
        feature_table_json: ft_json_str,
        feature_table_bin: ft_bin.to_vec(),
        batch_table_json: String::from_utf8_lossy(bt_json).into_owned(),
        batch_table_bin: bt_bin.to_vec(),
        gltf_glb: glb,
        rtc_center,
        batch_length,
    })
}

/// 从 feature table 里取 `RTC_CENTER` 与 `BATCH_LENGTH`。
///
/// 对应 `b3dm.cpp:30-66` 的 `b3dm_FeatureTable`。
fn parse_feature_table(json: &str, bin: &[u8]) -> (Option<[f64; 3]>, Option<u32>) {
    let mut rtc = None;
    let mut batch_length = None;

    if let Ok(v) = serde_json::from_str::<serde_json::Value>(json) {
        if let Some(rtc_v) = v.get("RTC_CENTER").and_then(|x| x.as_array())
            && rtc_v.len() == 3
        {
            rtc = Some([
                rtc_v[0].as_f64().unwrap_or(0.0),
                rtc_v[1].as_f64().unwrap_or(0.0),
                rtc_v[2].as_f64().unwrap_or(0.0),
            ]);
        }
        batch_length = v
            .get("BATCH_LENGTH")
            .and_then(|x| x.as_u64())
            .map(|n| n as u32);
    }

    // binary 段里的 RTC_CENTER：3 个 float32（3D Tiles 规范允许
    // `RTC_CENTER` 用 JSON 或 binary 两种放置方式）。
    // `b3dm.cpp:58` 的 `RTC_CENTER.assign(*binary, 3)` 就是读 binary 段。
    if rtc.is_none() && bin.len() >= 12 {
        let f = |o: usize| f32::from_le_bytes(bin[o..o + 4].try_into().expect("4 字节")) as f64;
        rtc = Some([f(0), f(4), f(8)]);
    }

    (rtc, batch_length)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 构造一个 b3dm：最小合法头 + 一段占位的 glb。
    fn make_b3dm(ft_json: &str, glb: &[u8]) -> Vec<u8> {
        let ft = ft_json.as_bytes();
        let mut out = Vec::new();
        out.extend_from_slice(b"b3dm");
        out.extend_from_slice(&1u32.to_le_bytes()); // version
        // byteLength 占位
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&(ft.len() as u32).to_le_bytes()); // ft json
        out.extend_from_slice(&0u32.to_le_bytes()); // ft bin
        out.extend_from_slice(&0u32.to_le_bytes()); // bt json
        out.extend_from_slice(&0u32.to_le_bytes()); // bt bin
        out.extend_from_slice(ft);
        out.extend_from_slice(glb);
        let total = out.len() as u32;
        out[8..12].copy_from_slice(&total.to_le_bytes());
        out
    }

    #[test]
    fn 解析最小b3dm() {
        let glb = b"FAKEGLB";
        let b = make_b3dm("{}", glb);
        let c = parse(&b).expect("应能解析");
        assert_eq!(c.header.version, 1);
        assert_eq!(c.gltf_glb, glb, "glb 段应原样拿到");
        assert!(c.rtc_center.is_none(), "没有 RTC_CENTER");
    }

    /// **`RTC_CENTER` 必须读出来**——漏了它模型会跑到球心。
    #[test]
    fn 读出rtc_center() {
        let b = make_b3dm(r#"{"RTC_CENTER":[1.5,2.5,3.5],"BATCH_LENGTH":4}"#, b"glb");
        let c = parse(&b).expect("应能解析");
        assert_eq!(c.rtc_center, Some([1.5, 2.5, 3.5]));
        assert_eq!(c.batch_length, Some(4));
    }

    /// **glb 长度是算出来的**：`byteLength - 28 - 四表之和`。
    ///
    /// 如果实现写成「glb 从 pos 到文件尾」，多出来的字节（若有）会被
    /// 吞进去；这里验证精确边界。
    #[test]
    fn glb长度按公式算() {
        let glb = b"0123456789";
        let b = make_b3dm("{}", glb);
        let c = parse(&b).expect("应能解析");
        assert_eq!(c.gltf_glb.len(), glb.len(), "glb 长度应精确等于公式结果");
        assert_eq!(c.gltf_glb, glb);
    }

    #[test]
    fn magic不对报错() {
        let mut b = make_b3dm("{}", b"glb");
        b[0] = b'X';
        assert!(matches!(parse(&b), Err(B3dmError::BadMagic(_))));
    }

    #[test]
    fn 太短报错() {
        assert!(matches!(parse(b"b3dm"), Err(B3dmError::TooShort(4))));
    }

    /// 声明的 byteLength 超过实际 → 拒绝（防越界）。
    #[test]
    fn 长度越界报错() {
        let mut b = make_b3dm("{}", b"glb");
        b[8..12].copy_from_slice(&999999u32.to_le_bytes());
        assert!(matches!(parse(&b), Err(B3dmError::LengthOutOfRange { .. })));
    }
}
