//! pnts（Point Cloud）容器解析。
//!
//! # 对应 3D Tiles 1.0 规范
//!
//! `pnts` 是一个「点云瓦片」。格式与 b3dm 几乎同构，只是没有 glTF——
//! feature table 里直接带点数据。
//!
//! ```text
//! 28 字节头（与 b3dm 相同）：
//!   char[4] magic                       = "pnts"
//!   u32     version                     = 1
//!   u32     byteLength
//!   u32     featureTableJSONByteLength
//!   u32     featureTableBinaryByteLength
//!   u32     batchTableJSONByteLength
//!   u32     batchTableBinaryByteLength
//! 之后：
//!   featureTable JSON  （含 POINTS_LENGTH / POSITION / RGBA / ...）
//!   featureTable binary（点数据本体）
//!   batchTable JSON / binary（一般不用）
//! ```
//!
//! # feature table 的关键字段
//!
//! | 字段 | 必需 | 说明 |
//! | --- | --- | --- |
//! | `POINTS_LENGTH` | **是** | 点数 |
//! | `POSITION` | **是** | `{"byteOffset":N}` → binary 段里的 `[f32;3]`×N |
//! | `RGBA` | 否 | `{"byteOffset":N}` → `[u8;4]`×N（颜色） |
//! | `RTC_CENTER` | 否 | 相对中心（同 b3dm 的语义） |
//!
//! `POSITION` 的 `componentType` 按规范固定是 `5126`（FLOAT），
//! `RGBA` 的 `componentType` 固定是 `5121`（UNSIGNED_BYTE）——规范里
//! 它们有固定类型，所以这里不必通用地支持「任意 componentType」。

use thiserror::Error;

/// pnts 解析错误。
#[derive(Debug, Error)]
pub enum PntsError {
    /// 文件太短。
    #[error("pnts 文件只有 {0} 字节，不足 28 字节头")]
    TooShort(usize),
    /// magic 不对。
    #[error("magic 不是 \"pnts\"，而是 {0:?}")]
    BadMagic([u8; 4]),
    /// 声明的长度越界。
    #[error("pnts 声明的 byteLength {declared} 超过实际 {actual}")]
    LengthOutOfRange {
        /// 声明的长度。
        declared: u32,
        /// 实际长度。
        actual: usize,
    },
    /// feature table 缺 `POINTS_LENGTH` 或 `POSITION`。
    #[error("feature table 缺必需字段：{0}")]
    MissingField(&'static str),
    /// JSON 解析失败。
    #[error("feature table JSON 解析失败：{0}")]
    BadJson(String),
    /// binary 段越界（`byteOffset` + 所需字节超过段长）。
    #[error("点数据越界：offset {offset} + 需要 {need} 字节，但 binary 段只有 {len} 字节")]
    OutOfRange {
        /// 越界的偏移。
        offset: usize,
        /// 需要的字节数。
        need: usize,
        /// binary 段长度。
        len: usize,
    },
    /// **`3DTILES_draco_point_compression`** 解码失败。
    #[error("draco 点云解码失败：{0}")]
    Draco(String),
}

/// pnts 的 28 字节头（与 b3dm 同构）。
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
#[derive(Debug, Clone, Default)]
pub struct Contents {
    /// 头部。
    pub header: Header,
    /// **点数**（`POINTS_LENGTH`）。
    pub point_count: usize,
    /// **点位置**（相对 `RTC_CENTER`，每个点是 `[x, y, z]`，单位米）。
    pub positions: Vec<[f32; 3]>,
    /// **点颜色**（`RGBA`，每点 4 字节）。若文件里没有 `RGBA` 则是空。
    pub colors: Vec<[u8; 4]>,
    /// `RTC_CENTER`（若有）。加到每个点上才是绝对位置。
    pub rtc_center: Option<[f64; 3]>,
    /// **`BATCH_ID`**（可选）：每个点指向 batch table 的行号（3D Tiles 规范）。
    ///
    /// 用于「同一个点云里不同的点有不同的属性」（如颜色/名称/高度）。
    /// 没有时为空。
    pub batch_id: Option<Vec<u32>>,
    /// **batch table JSON**（可选）：`{ "属性名": [值...] }`，按 batch id 索引。
    ///
    /// 没有时是 `Value::Null`。规范里的 batch table 是「按 id 的数组」。
    pub batch_table: serde_json::Value,
}

/// 解析 pnts。
pub fn parse(bytes: &[u8]) -> Result<Contents, PntsError> {
    if bytes.len() < Header::SIZE {
        return Err(PntsError::TooShort(bytes.len()));
    }

    let magic: [u8; 4] = bytes[0..4].try_into().expect("4 字节");
    if &magic != b"pnts" {
        return Err(PntsError::BadMagic(magic));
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
        return Err(PntsError::LengthOutOfRange {
            declared: header.byte_length,
            actual: bytes.len(),
        });
    }

    // 按顺序切 featureTable JSON / binary。
    let mut pos = Header::SIZE;
    let mut cut = |len: u32| -> &[u8] {
        let n = len as usize;
        let s = &bytes[pos..(pos + n).min(bytes.len())];
        pos += n;
        s
    };
    let ft_json = cut(header.feature_table_json_len);
    let ft_bin = cut(header.feature_table_bin_len);

    let json_text = String::from_utf8_lossy(ft_json);
    let v: serde_json::Value =
        serde_json::from_str(&json_text).map_err(|e| PntsError::BadJson(e.to_string()))?;

    let point_count = v
        .get("POINTS_LENGTH")
        .and_then(|x| x.as_u64())
        .ok_or(PntsError::MissingField("POINTS_LENGTH"))? as usize;

    // **`3DTILES_draco_point_compression`**：要素既可能明文也可能在 draco 里。
    // Cesium 的 `parseDracoProperties`（162158）：feature table 的
    // `extensions.3DTILES_draco_point_compression` = { properties, byteOffset, byteLength }，
    // `byteOffset` 是相对**整个 feature table buffer** 的偏移（含 JSON 头）。
    if let Some(draco) = v
        .get("extensions")
        .and_then(|e| e.get("3DTILES_draco_point_compression"))
    {
        let (positions, colors) = decode_draco_points(draco, ft_bin, ft_json.len(), &v)?;
        // 后面 RTC_CENTER 等仍照常从 v 里读。
        let rtc_center = v
            .get("RTC_CENTER")
            .and_then(|x| x.as_array())
            .and_then(|a| {
                if a.len() == 3 {
                    Some([
                        a[0].as_f64().unwrap_or(0.0),
                        a[1].as_f64().unwrap_or(0.0),
                        a[2].as_f64().unwrap_or(0.0),
                    ])
                } else {
                    None
                }
            });
        let mut batch_id: Option<Vec<u32>> = None;
        if let Some(meta) = v.get("BATCH_ID")
            && let Some(off) = meta.get("byteOffset").and_then(|x| x.as_u64())
        {
            let off = off as usize;
            let ct = meta
                .get("componentType")
                .and_then(|x| x.as_u64())
                .unwrap_or(5121);
            let size = match ct {
                5123 => 2usize,
                5125 => 4usize,
                _ => 1usize,
            };
            let need = point_count * size;
            if off + need <= ft_bin.len() {
                let mut ids = Vec::with_capacity(point_count);
                for i in 0..point_count {
                    let o = off + i * size;
                    let id = match ct {
                        5123 => {
                            u16::from_le_bytes(ft_bin[o..o + 2].try_into().expect("2 字节")) as u32
                        }
                        5125 => u32::from_le_bytes(ft_bin[o..o + 4].try_into().expect("4 字节")),
                        _ => ft_bin[o] as u32,
                    };
                    ids.push(id);
                }
                batch_id = Some(ids);
            }
        }
        let bt_json = cut(header.batch_table_json_len);
        let batch_table: serde_json::Value = if bt_json.is_empty() {
            serde_json::Value::Null
        } else {
            serde_json::from_slice(bt_json).unwrap_or(serde_json::Value::Null)
        };
        return Ok(Contents {
            header,
            point_count: positions.len(),
            positions,
            colors,
            rtc_center,
            batch_id,
            batch_table,
        });
    }

    // POSITION：JSON 里是 {"byteOffset": N}；offset 指向 binary 段。
    let pos_off = v
        .get("POSITION")
        .and_then(|x| x.get("byteOffset"))
        .and_then(|x| x.as_u64())
        .ok_or(PntsError::MissingField("POSITION.byteOffset"))? as usize;

    let pos_need = point_count * 12; // 3 个 f32
    if pos_off + pos_need > ft_bin.len() {
        return Err(PntsError::OutOfRange {
            offset: pos_off,
            need: pos_need,
            len: ft_bin.len(),
        });
    }
    let mut positions = Vec::with_capacity(point_count);
    for i in 0..point_count {
        let o = pos_off + i * 12;
        let f = |k: usize| f32::from_le_bytes(ft_bin[o + k..o + k + 4].try_into().expect("4 字节"));
        positions.push([f(0), f(4), f(8)]);
    }

    // RGBA（可选）：{"byteOffset": N}，4 字节一个点。
    let mut colors = Vec::new();
    if let Some(off) = v
        .get("RGBA")
        .and_then(|x| x.get("byteOffset"))
        .and_then(|x| x.as_u64())
    {
        let off = off as usize;
        let need = point_count * 4;
        if off + need > ft_bin.len() {
            return Err(PntsError::OutOfRange {
                offset: off,
                need,
                len: ft_bin.len(),
            });
        }
        colors.reserve(point_count);
        for i in 0..point_count {
            let o = off + i * 4;
            colors.push([ft_bin[o], ft_bin[o + 1], ft_bin[o + 2], ft_bin[o + 3]]);
        }
    }

    // RTC_CENTER（可选，JSON 数组）。
    let rtc_center = v
        .get("RTC_CENTER")
        .and_then(|x| x.as_array())
        .and_then(|a| {
            if a.len() == 3 {
                Some([
                    a[0].as_f64().unwrap_or(0.0),
                    a[1].as_f64().unwrap_or(0.0),
                    a[2].as_f64().unwrap_or(0.0),
                ])
            } else {
                None
            }
        });

    // **BATCH_ID**（可选）：每个点一个 id。componentType:
    // 5121 = u8, 5123 = u16, 5125 = u32（3D Tiles 规范）。
    let mut batch_id: Option<Vec<u32>> = None;
    if let Some(meta) = v.get("BATCH_ID")
        && let Some(off) = meta.get("byteOffset").and_then(|x| x.as_u64())
    {
        let off = off as usize;
        let ct = meta
            .get("componentType")
            .and_then(|x| x.as_u64())
            .unwrap_or(5121); // 缺省 u8
        let size = match ct {
            5121 => 1usize, // u8
            5123 => 2usize, // u16
            5125 => 4usize, // u32
            _ => 1usize,
        };
        let need = point_count * size;
        if off + need > ft_bin.len() {
            return Err(PntsError::OutOfRange {
                offset: off,
                need,
                len: ft_bin.len(),
            });
        }
        let mut ids = Vec::with_capacity(point_count);
        for i in 0..point_count {
            let o = off + i * size;
            let id = match ct {
                5123 => u16::from_le_bytes(ft_bin[o..o + 2].try_into().expect("2 字节")) as u32,
                5125 => u32::from_le_bytes(ft_bin[o..o + 4].try_into().expect("4 字节")),
                _ => ft_bin[o] as u32,
            };
            ids.push(id);
        }
        batch_id = Some(ids);
    }

    // **batch table JSON**（可选）：紧跟 feature table binary 之后。
    let bt_json = cut(header.batch_table_json_len);
    let batch_table: serde_json::Value = if bt_json.is_empty() {
        serde_json::Value::Null
    } else {
        serde_json::from_slice(bt_json).unwrap_or(serde_json::Value::Null)
    };

    Ok(Contents {
        header,
        point_count,
        positions,
        colors,
        rtc_center,
        batch_id,
        batch_table,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **BATCH_ID + batch table**：每个点指向 batch table 的一行。
    ///
    /// 构造 2 个点：BATCH_ID = [0, 1]（u8），batch table =
    /// `{"height": [10.5, 20.5], "name": ["a", "b"]}`。
    #[test]
    fn 解析batch_id与batch_table() {
        let pos: [[f32; 3]; 2] = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]];
        let mut bin = Vec::new();
        for p in pos {
            for c in p {
                bin.extend_from_slice(&c.to_le_bytes());
            }
        }
        let batch_off = bin.len();
        bin.extend_from_slice(&[0u8, 1u8]); // BATCH_ID (u8)

        let ft = r#"{"POINTS_LENGTH":2,"POSITION":{"byteOffset":0,"componentType":5126},"BATCH_ID":{"byteOffset":24,"componentType":5121}}"#;
        let bt = r#"{"height":[10.5,20.5],"name":["a","b"]}"#;
        let total = 28 + ft.len() + bin.len() + bt.len();
        let mut out = Vec::new();
        out.extend_from_slice(b"pnts");
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&(total as u32).to_le_bytes());
        out.extend_from_slice(&(ft.len() as u32).to_le_bytes());
        out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        out.extend_from_slice(&(bt.len() as u32).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(ft.as_bytes());
        out.extend_from_slice(&bin);
        out.extend_from_slice(bt.as_bytes());

        let c = parse(&out).expect("解析");
        assert_eq!(c.point_count, 2);
        assert_eq!(
            c.batch_id,
            Some(vec![0, 1]),
            "BATCH_ID 应是 [0,1]（u8），实际 {:?}（batch_off={batch_off}）",
            c.batch_id
        );
        // batch table 的 height 数组。
        let h = c.batch_table.get("height").and_then(|v| v.as_array());
        assert!(h.is_some(), "batch table 应有 height 数组");
        assert!((h.unwrap()[0].as_f64().unwrap() - 10.5).abs() < 1e-9);
        assert!((h.unwrap()[1].as_f64().unwrap() - 20.5).abs() < 1e-9);
    }

    /// 构造一个最小的 pnts：N 个点（位置 + 可选 RGBA）。
    fn make_pnts(
        positions: &[[f32; 3]],
        colors: Option<&[[u8; 4]]>,
        rtc: Option<[f64; 3]>,
    ) -> Vec<u8> {
        let n = positions.len();
        let mut bin = Vec::new();
        for p in positions {
            for c in p {
                bin.extend_from_slice(&c.to_le_bytes());
            }
        }
        let rgba_off = bin.len();
        if let Some(cs) = colors {
            for c in cs {
                bin.extend_from_slice(c);
            }
        }
        let mut ft = String::from("{");
        ft.push_str(&format!("\"POINTS_LENGTH\":{n}"));
        if let Some(r) = rtc {
            ft.push_str(&format!(",\"RTC_CENTER\":[{},{},{}]", r[0], r[1], r[2]));
        }
        ft.push_str(",\"POSITION\":{\"byteOffset\":0,\"componentType\":5126}");
        if colors.is_some() {
            ft.push_str(&format!(
                ",\"RGBA\":{{\"byteOffset\":{rgba_off},\"componentType\":5121}}"
            ));
        }
        ft.push('}');

        let ft_json = ft.as_bytes();
        let ft_bin = bin;
        let total = 28 + ft_json.len() + ft_bin.len();
        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(b"pnts");
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&(total as u32).to_le_bytes());
        out.extend_from_slice(&(ft_json.len() as u32).to_le_bytes());
        out.extend_from_slice(&(ft_bin.len() as u32).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(ft_json);
        out.extend_from_slice(&ft_bin);
        out
    }

    #[test]
    fn 解析最少的点云() {
        let b = make_pnts(&[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], None, None);
        let c = parse(&b).unwrap();
        assert_eq!(c.point_count, 2);
        assert_eq!(c.positions, vec![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]);
        assert!(c.colors.is_empty());
        assert!(c.rtc_center.is_none());
    }

    #[test]
    fn 解析带颜色的点云() {
        let b = make_pnts(
            &[[0.0, 0.0, 0.0]],
            Some(&[[10, 20, 30, 255]]),
            Some([100.0, 200.0, 300.0]),
        );
        let c = parse(&b).unwrap();
        assert_eq!(c.point_count, 1);
        assert_eq!(c.colors, vec![[10, 20, 30, 255]]);
        assert_eq!(c.rtc_center, Some([100.0, 200.0, 300.0]));
    }

    #[test]
    fn magic不对报错() {
        let mut b = make_pnts(&[[0.0, 0.0, 0.0]], None, None);
        b[0..4].copy_from_slice(b"xxxx");
        assert!(matches!(parse(&b), Err(PntsError::BadMagic(_))));
    }

    #[test]
    fn 太短报错() {
        assert!(matches!(parse(&[0u8; 10]), Err(PntsError::TooShort(10))));
    }

    #[test]
    fn 缺points_length报错() {
        let b = b"pnts\x01\x00\x00\x00\x28\x00\x00\x00\x02\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00{}";
        // byteLength=40，但后面只有 26 字节，先过长度检查…
        // 这里直接测 MissingField：构造一个合法长度但不含 POINTS_LENGTH 的。
        let mut out = Vec::new();
        out.extend_from_slice(b"pnts");
        out.extend_from_slice(&1u32.to_le_bytes()); // version
        out.extend_from_slice(&(28u32 + 2).to_le_bytes()); // byteLength
        out.extend_from_slice(&2u32.to_le_bytes()); // ft json len
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(b"{}");
        let e = parse(&out).unwrap_err();
        assert!(
            matches!(e, PntsError::MissingField("POINTS_LENGTH")),
            "实际 {e:?}"
        );
        let _ = b;
    }

    #[test]
    fn 位置越界报错() {
        // POINTS_LENGTH=2 需要 24 字节，但 binary 段只有 12 字节。
        let ft = r#"{"POINTS_LENGTH":2,"POSITION":{"byteOffset":0}}"#;
        let mut out = Vec::new();
        let total = 28 + ft.len() + 12;
        out.extend_from_slice(b"pnts");
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&(total as u32).to_le_bytes());
        out.extend_from_slice(&(ft.len() as u32).to_le_bytes());
        out.extend_from_slice(&12u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(ft.as_bytes());
        out.extend_from_slice(&[0u8; 12]);
        assert!(matches!(parse(&out), Err(PntsError::OutOfRange { .. })));
    }
}

/// draco 解码出来的（位置, 颜色）。
type DecodedDracoPoints = (Vec<[f32; 3]>, Vec<[u8; 4]>);

/// 解码 `3DTILES_draco_point_compression` 的 draco 点云。
///
/// 对应 Cesium `parseDracoProperties`（Cesium.js 162158）：
/// - `featureTable.extensions.3DTILES_draco_point_compression` =
///   `{ "properties": { "POSITION": 0, "RGB": 1, ... }, "byteOffset": N, "byteLength": M }`
/// - `byteOffset` 相对**整个 feature table buffer**（JSON + binary）——
///   这里减去 `ft_json_len` 得到 binary 段内偏移
/// - 用 `draco_core::PointCloudDecoder` 解码得到 POSITION / COLOR 等属性
fn decode_draco_points(
    draco: &serde_json::Value,
    ft_bin: &[u8],
    ft_json_len: usize,
    _ft: &serde_json::Value,
) -> Result<DecodedDracoPoints, PntsError> {
    let props = draco
        .get("properties")
        .and_then(|x| x.as_object())
        .ok_or(PntsError::MissingField("draco.properties"))?;
    let byte_offset = draco
        .get("byteOffset")
        .and_then(|x| x.as_u64())
        .ok_or(PntsError::MissingField("draco.byteOffset"))? as usize;
    let byte_length = draco
        .get("byteLength")
        .and_then(|x| x.as_u64())
        .ok_or(PntsError::MissingField("draco.byteLength"))? as usize;
    // byteOffset 整个 ft buffer → binary 段内偏移。
    let bin_off = byte_offset.saturating_sub(ft_json_len);
    if bin_off + byte_length > ft_bin.len() {
        return Err(PntsError::OutOfRange {
            offset: bin_off,
            need: byte_length,
            len: ft_bin.len(),
        });
    }
    let data = &ft_bin[bin_off..bin_off + byte_length];

    // draco 解码（point cloud）。
    let mut buffer = draco_core::DecoderBuffer::new(data);
    let mut decoder = draco_core::PointCloudDecoder::new();
    let mut pc = draco_core::PointCloud::new();
    decoder
        .decode(&mut buffer, &mut pc)
        .map_err(|e| PntsError::Draco(format!("{e:?}")))?;

    let n = pc.num_points();
    let has = |name: &str| props.contains_key(name);

    // POSITION。用 `named_attribute(Position)` 拿属性；draco 解码默认会
    // 做 dequantize（除非 set_skip_attribute_transform）。用 read_f32s
    // 拿 f32（自动 widen 整数类型）。
    let mut positions: Vec<[f32; 3]> = Vec::new();
    if has("POSITION")
        && let Some(att) = pc.named_attribute(draco_core::GeometryAttributeType::Position)
    {
        let vals = att.read_f32s(n, 3);
        positions = vals
            .as_chunks::<3>()
            .0
            .iter()
            .map(|c| [c[0], c[1], c[2]])
            .collect();
    }
    if positions.is_empty() {
        return Err(PntsError::Draco("draco 点云缺少 POSITION".into()));
    }

    // 颜色：RGB（3 分量）→ alpha 255；RGBA（4 分量）→ 直接用。
    let mut colors: Vec<[u8; 4]> = Vec::new();
    if (has("RGB") || has("RGBA"))
        && let Some(att) = pc.named_attribute(draco_core::GeometryAttributeType::Color)
    {
        let comps = att.num_components() as usize;
        // `read_f32s` 会把整数类型 widen 成 f32：pnts 的颜色是 u8（0..255）
        // → 解出来就是 0..255 的 f32，无需再缩放。
        let vals = att.read_f32s(n, comps);
        for i in 0..n {
            let o = i * comps;
            let r = vals[o].clamp(0.0, 255.0) as u8;
            let g = vals[o + 1].clamp(0.0, 255.0) as u8;
            let b = vals[o + 2].clamp(0.0, 255.0) as u8;
            let a = if comps >= 4 {
                vals[o + 3].clamp(0.0, 255.0) as u8
            } else {
                255
            };
            colors.push([r, g, b, a]);
        }
    }

    Ok((positions, colors))
}

#[cfg(test)]
mod draco_tests {
    use super::*;
    use draco_core::{
        DataType, EncoderBuffer, EncoderOptions, GeometryAttributeType, PointAttribute, PointCloud,
        PointCloudEncoder,
    };

    /// 用 draco 编码 3 个带颜色的点。
    fn encode_draco_points() -> Vec<u8> {
        let n = 3;
        let mut pc = PointCloud::new();
        pc.set_num_points(n);
        let mut pos = PointAttribute::new();
        pos.init(
            GeometryAttributeType::Position,
            3,
            DataType::Float32,
            false,
            n,
        );
        let positions: [[f32; 3]; 3] = [[0.0, 0.0, 0.0], [1.0, 2.0, 3.0], [10.0, 20.0, 30.0]];
        for (i, p) in positions.iter().enumerate() {
            for (k, v) in p.iter().enumerate() {
                pos.buffer_mut().write((i * 3 + k) * 4, &v.to_le_bytes());
            }
        }
        pc.add_attribute(pos);
        // 颜色：u8 RGB。
        let mut col = PointAttribute::new();
        col.init(GeometryAttributeType::Color, 3, DataType::Uint8, false, n);
        let colors: [[u8; 3]; 3] = [[255, 0, 0], [0, 255, 0], [0, 0, 255]];
        for (i, c) in colors.iter().enumerate() {
            for (k, v) in c.iter().enumerate() {
                col.buffer_mut().write(i * 3 + k, &[*v]);
            }
        }
        pc.add_attribute(col);

        let mut encoder = PointCloudEncoder::new();
        encoder.set_point_cloud(pc);
        let options = EncoderOptions::new();
        let mut buffer = EncoderBuffer::new();
        encoder.encode(&options, &mut buffer).expect("draco 编码");
        buffer.data().to_vec()
    }

    /// **`3DTILES_draco_point_compression`**：draco 编码的点云 → pnts::parse 解码出
    /// 3 个点（位置 + 颜色）。
    #[test]
    fn 解析draco点云() {
        let draco = encode_draco_points();
        // feature table JSON（有 draco 扩展），byteOffset 指向整个 ft buffer（JSON+binary）里
        // draco 数据的位置。
        // 构造：ft_json 固定长度后再算 offset。
        let ft_json_template = |off: usize| {
            format!(
                r#"{{"POINTS_LENGTH":3,"extensions":{{"3DTILES_draco_point_compression":{{"properties":{{"POSITION":0,"RGB":1}},"byteOffset":{off},"byteLength":{}}}}}}}"#,
                draco.len()
            )
        };
        // 先估 ft_json 长度：offset 数字位数会变，迭代两次直到稳定。
        let mut json_len = ft_json_template(0).len();
        for _ in 0..3 {
            let next = ft_json_template(json_len).len();
            if next == json_len {
                break;
            }
            json_len = next;
        }
        let ft_bin = &draco;
        let ft_json = ft_json_template(json_len).into_bytes();
        assert_eq!(ft_json.len(), json_len, "ft_json 长度应稳定");

        let total = 28 + ft_json.len() + ft_bin.len();
        let mut out = Vec::new();
        out.extend_from_slice(b"pnts");
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&(total as u32).to_le_bytes());
        out.extend_from_slice(&(ft_json.len() as u32).to_le_bytes());
        out.extend_from_slice(&(ft_bin.len() as u32).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&ft_json);
        out.extend_from_slice(ft_bin);

        let c = parse(&out).expect("解析 draco pnts");
        assert_eq!(c.point_count, 3, "应 3 个点");
        assert_eq!(c.positions.len(), 3);
        // 位置：draco 默认会量化/反量化，允许误差。
        let p = c.positions;
        assert!(
            (p[1][0] - 1.0).abs() < 0.01,
            "第 2 点 x≈1，实际 {}",
            p[1][0]
        );
        assert!(
            (p[2][2] - 30.0).abs() < 0.05,
            "第 3 点 z≈30，实际 {}",
            p[2][2]
        );
        // 颜色（RGB → alpha 255）。
        let cols = &c.colors;
        assert_eq!(cols.len(), 3);
        assert_eq!((cols[0][0], cols[0][1], cols[0][2]), (255, 0, 0), "点0 红");
        assert_eq!((cols[1][0], cols[1][1], cols[1][2]), (0, 255, 0), "点1 绿");
        assert_eq!((cols[2][0], cols[2][1], cols[2][2]), (0, 0, 255), "点2 蓝");
    }
}
