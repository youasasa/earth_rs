//! pnts（Point Cloud）解析。
//!
//! # 容器布局（3D Tiles 1.0 规范）
//!
//! ```text
//! header (28 字节)
//!   magic      "pnts"
//!   version    u32 = 1
//!   byteLength u32  // 整个文件
//!   ftJsonLen  u32  // featureTableJSON 字节数
//!   ftBinLen   u32  // featureTableBinary 字节数
//!   btJsonLen  u32  // batchTableJSON 字节数
//!   btBinLen   u32  // batchTableBinary 字节数
//! featureTableJSON | featureTableBinary | batchTableJSON | batchTableBinary
//! ```
//!
//! 注意 **没有内嵌 glTF**——点云的全部数据都在 feature table 里。这是它
//! 和 b3dm / i3dm 最大的结构差异。
//!
//! # 点属性（feature table 的语义字段）
//!
//! 每个字段用「JSON 里的语义名 → `{byteOffset, componentType}`」描述，
//! 实际字节在 featureTableBinary 里。规范定义的语义：
//!
//! | 语义名 | 类型 | 含义 |
//! |---|---|---|
//! | `POSITION` | VEC3 f32 | 位置（相对 RTC_CENTER） |
//! | `POSITION_QUANTIZED` | VEC3 u16 | 量化位置，需配合 `QUANTIZED_VOLUME_*` |
//! | `RGB` | VEC3 u8 | 颜色（sRGB） |
//! | `RGBA` | VEC4 u8 | 颜色 + 透明度 |
//! | `NORMAL` | VEC3 f32 | 法线（本项目暂不消费） |
//! | `BATCH_ID` | SCALAR u8/u16/u32 | 每点所属 batch（拾取/样式用） |
//!
//! `POSITION` 与 `POSITION_QUANTIZED` **二选一**；两个都没有则整个文件非法。
//!
//! # 为什么优先用 POSITION 而不是 POSITION_QUANTIZED
//!
//! 量化位置是 u16，必须配合 `QUANTIZED_VOLUME_OFFSET` /
//! `QUANTIZED_VOLUME_SCALE` 反算：
//!
//! ```text
//! 实际 = 量化值 × scale + offset
//! ```
//!
//! 两个字段**必须**都在 featureTableJSON 里，缺一个就无法还原。本项目
//! 支持两种，但量化路径要多做一次校验，且在缺失 volume 时明确报错而不是
//! 把量化值当米用（那样点云会缩成一个点）。
//!
//! # RTC_CENTER
//!
//! `RTC_CENTER` 是 `[x, y, z]`（f64 精度），所有 POSITION 都是相对它的
//! 偏移量。这是 3D Tiles 的「相机相对渲染」思路：点云动辄几十万个点，
//! 用 f32 存绝对 ECEF 坐标（6.4e6 量级）会只剩约 0.5 m 精度。
//!
//! 解析结果的 `rtc_center` 必须由调用方加到每个点上——本模块只做解码，
//! 不做坐标变换，与 b3dm「顶点保留局部坐标」的取舍一致。

use serde_json::Value;

use crate::FormatError;

/// pnts 头长度。
pub const PNTS_HEADER_BYTES: usize = 28;
/// pnts 魔数。
const PNTS_MAGIC: &[u8; 4] = b"pnts";
/// 支持的版本。
pub const PNTS_VERSION: u32 = 1;

/// 一个点的位置（局部坐标，相对 `rtc_center`）。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PointPosition {
    /// X（米，相对 `rtc_center`）。
    pub x: f32,
    /// Y。
    pub y: f32,
    /// Z。
    pub z: f32,
}

/// pnts 解析结果。
#[derive(Debug, Clone, PartialEq)]
pub struct Pnts {
    /// 点的位置序列（局部坐标）。长度即点数。
    pub positions: Vec<PointPosition>,
    /// 每点颜色（RGBA，0..255）。`None` 表示文件不带颜色。
    pub colors: Option<Vec<[u8; 4]>>,
    /// 每点的 batch id。`None` 表示不带。
    pub batch_ids: Option<Vec<u32>>,
    /// `RTC_CENTER`（如存在）。调用方需把它加到每个位置才能得到 ECEF。
    pub rtc_center: Option<[f64; 3]>,
    /// 是否使用了量化位置。
    pub quantized: bool,
    /// 文件声明的点数（来自 `POINTS_LENGTH`）。
    pub points_length: u32,
}

impl Pnts {
    /// 点数。
    pub fn len(&self) -> usize {
        self.positions.len()
    }

    /// 是否为空。
    pub fn is_empty(&self) -> bool {
        self.positions.is_empty()
    }

    /// 取第 `i` 个点的 ECEF 坐标（已加 `RTC_CENTER`）。
    ///
    /// 没有 `RTC_CENTER` 时就是局部坐标本身（部分导出器直接存 ECEF）。
    pub fn ecef_position(&self, i: usize) -> Option<[f64; 3]> {
        let p = self.positions.get(i)?;
        let c = self.rtc_center.unwrap_or([0.0, 0.0, 0.0]);
        Some([
            c[0] + f64::from(p.x),
            c[1] + f64::from(p.y),
            c[2] + f64::from(p.z),
        ])
    }

    /// 包围球（ECEF）：中心 + 半径。空点云返回 `None`。
    ///
    /// 用于调用方判断是否需要渲染（视锥剔除前的快速测试）。
    pub fn bounding_sphere(&self) -> Option<([f64; 3], f64)> {
        if self.positions.is_empty() {
            return None;
        }
        let n = self.positions.len() as f64;
        let mut sum = [0.0f64; 3];
        for i in 0..self.positions.len() {
            let p = self.ecef_position(i)?;
            sum[0] += p[0];
            sum[1] += p[1];
            sum[2] += p[2];
        }
        let center = [sum[0] / n, sum[1] / n, sum[2] / n];
        let mut max_sq = 0.0f64;
        for i in 0..self.positions.len() {
            let p = self.ecef_position(i)?;
            let d = [p[0] - center[0], p[1] - center[1], p[2] - center[2]];
            let sq = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
            if sq > max_sq {
                max_sq = sq;
            }
        }
        Some((center, max_sq.sqrt()))
    }
}

/// 解析 pnts 字节。
pub fn parse_pnts(bytes: &[u8]) -> Result<Pnts, FormatError> {
    if bytes.len() < PNTS_HEADER_BYTES {
        return Err(FormatError::Malformed(format!(
            "pnts 长度 {} 不足头部的 {PNTS_HEADER_BYTES} 字节",
            bytes.len()
        )));
    }
    if &bytes[0..4] != PNTS_MAGIC {
        return Err(FormatError::Malformed(format!(
            "pnts 魔数错误：{}",
            String::from_utf8_lossy(&bytes[0..4])
        )));
    }
    let version = read_u32(bytes, 4)?;
    if version != PNTS_VERSION {
        return Err(FormatError::Malformed(format!(
            "pnts 版本 {version} 不支持（只支持 1）"
        )));
    }
    let byte_length = read_u32(bytes, 8)? as usize;
    if byte_length > bytes.len() {
        return Err(FormatError::Malformed(format!(
            "pnts 声明长度 {byte_length} 超过实际 {}",
            bytes.len()
        )));
    }
    // 只解析到声明长度：pnts 常被拼在更大的缓冲里。
    let data = &bytes[..byte_length];

    let ft_json_len = read_u32(data, 12)? as usize;
    let ft_bin_len = read_u32(data, 16)? as usize;
    let bt_json_len = read_u32(data, 20)? as usize;
    let bt_bin_len = read_u32(data, 24)? as usize;

    let ft_json_start = PNTS_HEADER_BYTES;
    let ft_bin_start = ft_json_start + ft_json_len;
    let bt_json_start = ft_bin_start + ft_bin_len;
    let bt_bin_start = bt_json_start + bt_json_len;
    let end = bt_bin_start + bt_bin_len;
    if end > data.len() {
        return Err(FormatError::Malformed(format!(
            "pnts 各表长度之和 {end} 超过文件 {} 字节",
            data.len()
        )));
    }

    let ft_json = parse_json_slice(&data[ft_json_start..ft_bin_start], "featureTableJSON")?;
    let ft_bin = &data[ft_bin_start..bt_json_start];

    // POINTS_LENGTH 必填：它是所有属性数组的长度基准。
    let points_length = ft_json
        .get("POINTS_LENGTH")
        .and_then(Value::as_u64)
        .ok_or_else(|| FormatError::Malformed("pnts 缺少 POINTS_LENGTH".into()))?
        as u32;
    let n = points_length as usize;

    let rtc_center = match ft_json.get("RTC_CENTER") {
        Some(v) => {
            let arr = v
                .as_array()
                .ok_or_else(|| FormatError::Malformed("RTC_CENTER 不是数组".into()))?;
            if arr.len() != 3 {
                return Err(FormatError::Malformed(format!(
                    "RTC_CENTER 必须是 3 个数，实际 {}",
                    arr.len()
                )));
            }
            let mut out = [0.0f64; 3];
            for (i, x) in arr.iter().enumerate() {
                out[i] = x
                    .as_f64()
                    .ok_or_else(|| FormatError::Malformed("RTC_CENTER 含非数字".into()))?;
            }
            Some(out)
        }
        None => None,
    };

    let has_pos = ft_json.get("POSITION").is_some();
    let has_quant = ft_json.get("POSITION_QUANTIZED").is_some();
    let positions = if has_pos {
        read_positions_f32(&ft_json, ft_bin, n)?
    } else if has_quant {
        read_positions_quantized(&ft_json, ft_bin, n)?
    } else {
        return Err(FormatError::Malformed(
            "pnts 既没有 POSITION 也没有 POSITION_QUANTIZED".into(),
        ));
    };

    let colors = read_colors(&ft_json, ft_bin, n)?;
    let batch_ids = read_batch_ids(&ft_json, ft_bin, n)?;

    Ok(Pnts {
        positions,
        colors,
        batch_ids,
        rtc_center,
        quantized: !has_pos && has_quant,
        points_length,
    })
}

/// 读 `POSITION`（VEC3 f32）。
fn read_positions_f32(
    ft_json: &Value,
    ft_bin: &[u8],
    n: usize,
) -> Result<Vec<PointPosition>, FormatError> {
    let (offset, _) = read_semantic(ft_json, ft_bin, "POSITION", 5126)?;
    let need = n * 12;
    check_range(ft_bin, offset, need, "POSITION")?;
    let mut out = Vec::with_capacity(n);
    let mut at = offset;
    for _ in 0..n {
        out.push(PointPosition {
            x: f32::from_le_bytes(ft_bin[at..at + 4].try_into().unwrap()),
            y: f32::from_le_bytes(ft_bin[at + 4..at + 8].try_into().unwrap()),
            z: f32::from_le_bytes(ft_bin[at + 8..at + 12].try_into().unwrap()),
        });
        at += 12;
    }
    Ok(out)
}

/// 读 `POSITION_QUANTIZED`（VEC3 u16）并按 volume 反量化。
fn read_positions_quantized(
    ft_json: &Value,
    ft_bin: &[u8],
    n: usize,
) -> Result<Vec<PointPosition>, FormatError> {
    let (offset, _) = read_semantic(ft_json, ft_bin, "POSITION_QUANTIZED", 5123)?;
    // 反量化必须同时有 offset 与 scale，缺一个就无法还原。
    let vol_offset = read_vec3_json(ft_json, "QUANTIZED_VOLUME_OFFSET").ok_or_else(|| {
        FormatError::Malformed("pnts 用 POSITION_QUANTIZED 但缺 QUANTIZED_VOLUME_OFFSET".into())
    })?;
    let vol_scale = read_vec3_json(ft_json, "QUANTIZED_VOLUME_SCALE").ok_or_else(|| {
        FormatError::Malformed("pnts 用 POSITION_QUANTIZED 但缺 QUANTIZED_VOLUME_SCALE".into())
    })?;

    let need = n * 6;
    check_range(ft_bin, offset, need, "POSITION_QUANTIZED")?;
    let mut out = Vec::with_capacity(n);
    let mut at = offset;
    for _ in 0..n {
        let qx = u16::from_le_bytes(ft_bin[at..at + 2].try_into().unwrap());
        let qy = u16::from_le_bytes(ft_bin[at + 2..at + 4].try_into().unwrap());
        let qz = u16::from_le_bytes(ft_bin[at + 4..at + 6].try_into().unwrap());
        out.push(PointPosition {
            x: (f64::from(qx) * vol_scale[0] + vol_offset[0]) as f32,
            y: (f64::from(qy) * vol_scale[1] + vol_offset[1]) as f32,
            z: (f64::from(qz) * vol_scale[2] + vol_offset[2]) as f32,
        });
        at += 6;
    }
    Ok(out)
}

/// 读 `RGB` / `RGBA`，统一展开成 RGBA。
///
/// 只有 `RGB` 时 alpha 补 255（完全不透明）——注意规范里 pnts 的
/// `RGB` 是 **sRGB** 编码，而引擎内部走线性空间；这一步的转换留给
/// 渲染层做（与地形/影像一致），本模块只负责解码。
fn read_colors(
    ft_json: &Value,
    ft_bin: &[u8],
    n: usize,
) -> Result<Option<Vec<[u8; 4]>>, FormatError> {
    if ft_json.get("RGBA").is_some() {
        let (offset, _) = read_semantic(ft_json, ft_bin, "RGBA", 5121)?;
        check_range(ft_bin, offset, n * 4, "RGBA")?;
        let mut out = Vec::with_capacity(n);
        let mut at = offset;
        for _ in 0..n {
            out.push([ft_bin[at], ft_bin[at + 1], ft_bin[at + 2], ft_bin[at + 3]]);
            at += 4;
        }
        return Ok(Some(out));
    }
    if ft_json.get("RGB").is_some() {
        let (offset, _) = read_semantic(ft_json, ft_bin, "RGB", 5121)?;
        check_range(ft_bin, offset, n * 3, "RGB")?;
        let mut out = Vec::with_capacity(n);
        let mut at = offset;
        for _ in 0..n {
            out.push([ft_bin[at], ft_bin[at + 1], ft_bin[at + 2], 255]);
            at += 3;
        }
        return Ok(Some(out));
    }
    Ok(None)
}

/// 读 `BATCH_ID`（u8 / u16 / u32 均可）。
fn read_batch_ids(
    ft_json: &Value,
    ft_bin: &[u8],
    n: usize,
) -> Result<Option<Vec<u32>>, FormatError> {
    if ft_json.get("BATCH_ID").is_none() {
        return Ok(None);
    }
    let (offset, ct) = read_semantic(ft_json, ft_bin, "BATCH_ID", 0)?;
    let size = match ct {
        5121 => 1,
        5123 => 2,
        5125 => 4,
        other => {
            return Err(FormatError::Malformed(format!(
                "BATCH_ID 的 componentType {other} 不支持（只支持 u8/u16/u32）"
            )));
        }
    };
    check_range(ft_bin, offset, n * size, "BATCH_ID")?;
    let mut out = Vec::with_capacity(n);
    let mut at = offset;
    for _ in 0..n {
        let v = match size {
            1 => u32::from(ft_bin[at]),
            2 => u32::from(u16::from_le_bytes(ft_bin[at..at + 2].try_into().unwrap())),
            _ => u32::from_le_bytes(ft_bin[at..at + 4].try_into().unwrap()),
        };
        out.push(v);
        at += size;
    }
    Ok(Some(out))
}

/// 读一个语义字段的 `(byteOffset, componentType)`。
///
/// `expect_ct` 非 0 时校验 componentType 与预期一致——不一致说明文件
/// 用了我没实现的编码方式，明确报错比按错类型解读好（后者会得到一堆
/// 乱码坐标，而且不报错）。
fn read_semantic(
    ft_json: &Value,
    ft_bin: &[u8],
    name: &str,
    expect_ct: u32,
) -> Result<(usize, u32), FormatError> {
    let field = ft_json
        .get(name)
        .ok_or_else(|| FormatError::Malformed(format!("pnts 缺少 {name}")))?;
    let ct = field
        .get("componentType")
        .and_then(Value::as_u64)
        .ok_or_else(|| FormatError::Malformed(format!("{name} 缺少 componentType")))?
        as u32;
    if expect_ct != 0 && ct != expect_ct {
        return Err(FormatError::Malformed(format!(
            "{name} 的 componentType 应为 {expect_ct}，实际 {ct}"
        )));
    }
    // byteOffset 缺省为 0（规范允许，此时紧跟在前面字段之后）。
    let offset = field.get("byteOffset").and_then(Value::as_u64).unwrap_or(0) as usize;
    if offset > ft_bin.len() {
        return Err(FormatError::Malformed(format!(
            "{name} 的 byteOffset {offset} 超过二进制表 {} 字节",
            ft_bin.len()
        )));
    }
    Ok((offset, ct))
}

fn check_range(bin: &[u8], offset: usize, need: usize, name: &str) -> Result<(), FormatError> {
    if offset.saturating_add(need) > bin.len() {
        return Err(FormatError::Malformed(format!(
            "{name} 需要 [{offset}, {}) 共 {need} 字节，二进制表只有 {} 字节",
            offset + need,
            bin.len()
        )));
    }
    Ok(())
}

fn read_vec3_json(v: &Value, name: &str) -> Option<[f64; 3]> {
    let arr = v.get(name)?.as_array()?;
    if arr.len() != 3 {
        return None;
    }
    let mut out = [0.0f64; 3];
    for (i, x) in arr.iter().enumerate() {
        out[i] = x.as_f64()?;
    }
    Some(out)
}

fn parse_json_slice(bytes: &[u8], what: &str) -> Result<Value, FormatError> {
    if bytes.is_empty() {
        return Ok(Value::Null);
    }
    serde_json::from_slice(bytes.trim_ascii())
        .map_err(|e| FormatError::Malformed(format!("pnts 的 {what} 不是合法 JSON：{e}")))
}

fn read_u32(bytes: &[u8], at: usize) -> Result<u32, FormatError> {
    bytes
        .get(at..at + 4)
        .map(|s| u32::from_le_bytes(s.try_into().unwrap()))
        .ok_or_else(|| FormatError::Malformed(format!("pnts 在偏移 {at} 处越界")))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 拼一个 pnts 文件。
    fn build_pnts(ft_json: &str, ft_bin: &[u8], bt_json: &str, bt_bin: &[u8]) -> Vec<u8> {
        // 各表按 8 字节对齐（规范要求，与 b3dm 一致）。
        let mut j = ft_json.as_bytes().to_vec();
        while !j.len().is_multiple_of(8) {
            j.push(b' ');
        }
        let mut b = ft_bin.to_vec();
        while !b.len().is_multiple_of(8) {
            b.push(0);
        }
        let mut bj = bt_json.as_bytes().to_vec();
        while !bj.len().is_multiple_of(8) {
            bj.push(b' ');
        }
        let mut bb = bt_bin.to_vec();
        while !bb.len().is_multiple_of(8) {
            bb.push(0);
        }

        let total = PNTS_HEADER_BYTES + j.len() + b.len() + bj.len() + bb.len();
        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(PNTS_MAGIC);
        out.extend_from_slice(&PNTS_VERSION.to_le_bytes());
        out.extend_from_slice(&(total as u32).to_le_bytes());
        out.extend_from_slice(&(j.len() as u32).to_le_bytes());
        out.extend_from_slice(&(b.len() as u32).to_le_bytes());
        out.extend_from_slice(&(bj.len() as u32).to_le_bytes());
        out.extend_from_slice(&(bb.len() as u32).to_le_bytes());
        out.extend_from_slice(&j);
        out.extend_from_slice(&b);
        out.extend_from_slice(&bj);
        out.extend_from_slice(&bb);
        out
    }

    fn f32s(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::new();
        for v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    #[test]
    fn 解析最基本的三个点() {
        let json = r#"{"POINTS_LENGTH":3,"POSITION":{"byteOffset":0,"componentType":5126}}"#;
        let bin = f32s(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]);
        let p = parse_pnts(&build_pnts(json, &bin, "", &[])).unwrap();
        assert_eq!(p.len(), 3);
        assert_eq!(p.points_length, 3);
        assert_eq!(
            p.positions[0],
            PointPosition {
                x: 1.0,
                y: 2.0,
                z: 3.0
            }
        );
        assert_eq!(
            p.positions[2],
            PointPosition {
                x: 7.0,
                y: 8.0,
                z: 9.0
            }
        );
        assert!(!p.quantized);
        assert!(p.colors.is_none());
        assert!(p.batch_ids.is_none());
        assert!(p.rtc_center.is_none());
    }

    #[test]
    fn rtc_center被加到每个点上() {
        let json = r#"{"POINTS_LENGTH":1,"RTC_CENTER":[100.0,200.0,300.0],
            "POSITION":{"byteOffset":0,"componentType":5126}}"#;
        let bin = f32s(&[1.0, 2.0, 3.0]);
        let p = parse_pnts(&build_pnts(json, &bin, "", &[])).unwrap();
        assert_eq!(p.rtc_center, Some([100.0, 200.0, 300.0]));
        assert_eq!(p.ecef_position(0), Some([101.0, 202.0, 303.0]));
        // 局部坐标本身不含 center
        assert_eq!(p.positions[0].x, 1.0);
    }

    #[test]
    fn 没有rtc_center时ecef就是局部坐标() {
        let json = r#"{"POINTS_LENGTH":1,"POSITION":{"byteOffset":0,"componentType":5126}}"#;
        let bin = f32s(&[10.0, 20.0, 30.0]);
        let p = parse_pnts(&build_pnts(json, &bin, "", &[])).unwrap();
        assert_eq!(p.ecef_position(0), Some([10.0, 20.0, 30.0]));
    }

    #[test]
    fn rgb颜色被展开成rgba() {
        let json = format!(
            r#"{{"POINTS_LENGTH":2,
                "POSITION":{{"byteOffset":0,"componentType":5126}},
                "RGB":{{"byteOffset":{},"componentType":5121}}}}"#,
            2 * 12
        );
        let mut bin = f32s(&[0.0, 0.0, 0.0, 1.0, 1.0, 1.0]);
        bin.extend_from_slice(&[255, 0, 0, 0, 255, 0]);
        let p = parse_pnts(&build_pnts(&json, &bin, "", &[])).unwrap();
        let c = p.colors.expect("应有颜色");
        // RGB → RGBA，alpha 补 255
        assert_eq!(c[0], [255, 0, 0, 255]);
        assert_eq!(c[1], [0, 255, 0, 255]);
    }

    #[test]
    fn rgba颜色原样保留() {
        let json = format!(
            r#"{{"POINTS_LENGTH":1,
                "POSITION":{{"byteOffset":0,"componentType":5126}},
                "RGBA":{{"byteOffset":{},"componentType":5121}}}}"#,
            12
        );
        let mut bin = f32s(&[0.0, 0.0, 0.0]);
        bin.extend_from_slice(&[1, 2, 3, 4]);
        let p = parse_pnts(&build_pnts(&json, &bin, "", &[])).unwrap();
        assert_eq!(p.colors.unwrap()[0], [1, 2, 3, 4]);
    }

    #[test]
    fn 量化位置按volume反算() {
        // 量化值 (0, 32768, 65535) 配 scale=[1,1,1] offset=[10,20,30]
        // → (10, 32788, 65565)
        let json = r#"{"POINTS_LENGTH":1,
            "POSITION_QUANTIZED":{"byteOffset":0,"componentType":5123},
            "QUANTIZED_VOLUME_OFFSET":[10.0,20.0,30.0],
            "QUANTIZED_VOLUME_SCALE":[1.0,1.0,1.0]}"#;
        let mut bin = Vec::new();
        for v in [0u16, 32768, 65535] {
            bin.extend_from_slice(&v.to_le_bytes());
        }
        let p = parse_pnts(&build_pnts(json, &bin, "", &[])).unwrap();
        assert!(p.quantized);
        assert_eq!(p.positions[0].x, 10.0);
        assert_eq!(p.positions[0].y, 32788.0);
        assert_eq!(p.positions[0].z, 65565.0);
    }

    #[test]
    fn 量化位置缺volume时报错而不是当米用() {
        // 缺 scale 时若把量化值直接当米，点云会缩成一个点（0..65535 米
        // 在千米级场景里几乎就是原点），画面看起来「什么都没画」且不报错。
        let json = r#"{"POINTS_LENGTH":1,
            "POSITION_QUANTIZED":{"byteOffset":0,"componentType":5123},
            "QUANTIZED_VOLUME_OFFSET":[0.0,0.0,0.0]}"#;
        let bin = vec![0u8; 6];
        let err = parse_pnts(&build_pnts(json, &bin, "", &[])).unwrap_err();
        let msg = format!("{err}");
        assert!(
            msg.contains("QUANTIZED_VOLUME_SCALE"),
            "错误应指明缺哪个字段：{msg}"
        );
    }

    #[test]
    fn 量化的组件类型必须是u16() {
        let json = r#"{"POINTS_LENGTH":1,
            "POSITION_QUANTIZED":{"byteOffset":0,"componentType":5126},
            "QUANTIZED_VOLUME_OFFSET":[0.0,0.0,0.0],
            "QUANTIZED_VOLUME_SCALE":[1.0,1.0,1.0]}"#;
        let bin = f32s(&[0.0, 0.0, 0.0]);
        let err = parse_pnts(&build_pnts(json, &bin, "", &[])).unwrap_err();
        assert!(format!("{err}").contains("5123"), "应为 {err}");
    }

    #[test]
    fn 两种位置都缺时报错() {
        let json = r#"{"POINTS_LENGTH":1}"#;
        let err = parse_pnts(&build_pnts(json, &[], "", &[])).unwrap_err();
        let msg = format!("{err}");
        assert!(msg.contains("POSITION"), "{msg}");
    }

    #[test]
    fn 缺points_length时报错() {
        let json = r#"{"POSITION":{"byteOffset":0,"componentType":5126}}"#;
        let err = parse_pnts(&build_pnts(json, &f32s(&[0.0, 0.0, 0.0]), "", &[])).unwrap_err();
        assert!(format!("{err}").contains("POINTS_LENGTH"));
    }

    #[test]
    fn 二进制表不足时报错而不是越界读() {
        let json = r#"{"POINTS_LENGTH":100,"POSITION":{"byteOffset":0,"componentType":5126}}"#;
        // 只给了 3 个点（36 字节），声明 100 个
        let err = parse_pnts(&build_pnts(json, &f32s(&[0.0; 9]), "", &[])).unwrap_err();
        let msg = format!("{err}");
        assert!(msg.contains("100") || msg.contains("字节"), "{msg}");
    }

    #[test]
    fn batch_id支持三种宽度() {
        for (ct, bytes_per, val) in [(5121u32, 1usize, 7u32), (5123, 2, 300), (5125, 4, 70000)] {
            let json = format!(
                r#"{{"POINTS_LENGTH":1,
                    "POSITION":{{"byteOffset":0,"componentType":5126}},
                    "BATCH_ID":{{"byteOffset":12,"componentType":{ct}}}}}"#
            );
            let mut bin = f32s(&[0.0, 0.0, 0.0]);
            match bytes_per {
                1 => bin.push(val as u8),
                2 => bin.extend_from_slice(&(val as u16).to_le_bytes()),
                _ => bin.extend_from_slice(&val.to_le_bytes()),
            }
            let p = parse_pnts(&build_pnts(&json, &bin, "", &[])).unwrap();
            assert_eq!(p.batch_ids.unwrap(), vec![val], "ct={ct}");
        }
    }

    #[test]
    fn 非法batch_id宽度被拒绝() {
        let json = r#"{"POINTS_LENGTH":1,
            "POSITION":{"byteOffset":0,"componentType":5126},
            "BATCH_ID":{"byteOffset":12,"componentType":5126}}"#;
        let mut bin = f32s(&[0.0, 0.0, 0.0]);
        bin.extend_from_slice(&[0, 0, 0, 0]);
        let err = parse_pnts(&build_pnts(json, &bin, "", &[])).unwrap_err();
        assert!(format!("{err}").contains("BATCH_ID"), "{err}");
    }

    #[test]
    fn 包围球覆盖所有点() {
        let json = r#"{"POINTS_LENGTH":8,"POSITION":{"byteOffset":0,"componentType":5126}}"#;
        // 边长为 2 的立方体八个顶点。
        //
        // 用 8 个顶点而不是 4 个：包围球中心取的是**质心**，4 个不对称
        // 的顶点会让质心偏离几何中心（实测取 4 个角时质心在 (0,0,-0.5)，
        // 半径算出来 2.06 而不是 sqrt(3)≈1.73）。8 个顶点对称，质心就在
        // 原点，断言才能写具体数值。
        let mut bin = Vec::new();
        for x in [-1.0f32, 1.0] {
            for y in [-1.0f32, 1.0] {
                for z in [-1.0f32, 1.0] {
                    bin.extend_from_slice(&f32s(&[x, y, z]));
                }
            }
        }
        let p = parse_pnts(&build_pnts(json, &bin, "", &[])).unwrap();
        let (c, r) = p.bounding_sphere().unwrap();
        // 质心对称落在原点，半径是到顶点的距离 sqrt(3)≈1.732。
        assert!(
            c[0].abs() < 1e-6 && c[1].abs() < 1e-6 && c[2].abs() < 1e-6,
            "中心 {c:?}"
        );
        assert!(
            (r - 3.0f64.sqrt()).abs() < 1e-5,
            "半径应为 sqrt(3)，实际 {r}"
        );
        // 所有点都应在球内
        for i in 0..p.len() {
            let pos = p.ecef_position(i).unwrap();
            let d = ((pos[0] - c[0]).powi(2) + (pos[1] - c[1]).powi(2) + (pos[2] - c[2]).powi(2))
                .sqrt();
            assert!(d <= r + 1e-6, "点 {i} 距球心 {d} > 半径 {r}");
        }
    }

    #[test]
    fn 空点云的包围球是none() {
        let json = r#"{"POINTS_LENGTH":0,"POSITION":{"byteOffset":0,"componentType":5126}}"#;
        let p = parse_pnts(&build_pnts(json, &[], "", &[])).unwrap();
        assert!(p.is_empty());
        assert!(p.bounding_sphere().is_none());
    }

    #[test]
    fn 魔数与版本错误被拒绝() {
        assert!(parse_pnts(&[]).is_err());
        assert!(parse_pnts(&[0u8; 20]).is_err());

        let mut bad = build_pnts(r#"{"POINTS_LENGTH":0}"#, &[], "", &[]);
        bad[0..4].copy_from_slice(b"b3dm");
        assert!(parse_pnts(&bad).is_err());

        let mut bad = build_pnts(r#"{"POINTS_LENGTH":0}"#, &[], "", &[]);
        bad[4..8].copy_from_slice(&2u32.to_le_bytes());
        let err = parse_pnts(&bad).unwrap_err();
        assert!(format!("{err}").contains("版本"), "{err}");
    }

    #[test]
    fn 声明长度超过实际被拒绝() {
        let mut bad = build_pnts(r#"{"POINTS_LENGTH":0}"#, &[], "", &[]);
        let huge = (bad.len() as u32 + 1000).to_le_bytes();
        bad[8..12].copy_from_slice(&huge);
        assert!(parse_pnts(&bad).is_err());
    }

    #[test]
    fn 尾部多余数据被忽略() {
        // pnts 常被拼在更大的缓冲里，声明长度之后的内容不该影响解析。
        let mut bytes = build_pnts(
            r#"{"POINTS_LENGTH":1,"POSITION":{"byteOffset":0,"componentType":5126}}"#,
            &f32s(&[1.0, 2.0, 3.0]),
            "",
            &[],
        );
        bytes.extend_from_slice(&[0xAB; 128]);
        let p = parse_pnts(&bytes).unwrap();
        assert_eq!(p.len(), 1);
    }

    #[test]
    fn 非法的positon字节偏移被拒绝() {
        let json = r#"{"POINTS_LENGTH":1,
            "POSITION":{"byteOffset":999999,"componentType":5126}}"#;
        let err = parse_pnts(&build_pnts(json, &f32s(&[0.0; 3]), "", &[])).unwrap_err();
        assert!(format!("{err}").contains("POSITION"), "{err}");
    }

    #[test]
    fn 缺组件类型报错() {
        let json = r#"{"POINTS_LENGTH":1,"POSITION":{"byteOffset":0}}"#;
        let err = parse_pnts(&build_pnts(json, &f32s(&[0.0; 3]), "", &[])).unwrap_err();
        assert!(format!("{err}").contains("componentType"), "{err}");
    }
}
