//! i3dm（Instanced 3D Model）解析。
//!
//! # 容器布局（3D Tiles 1.0 规范）
//!
//! ```text
//! header (32 字节 — 比 b3dm/pnts 多 4 字节！)
//!   magic      "i3dm"
//!   version    u32 = 1
//!   byteLength u32  // 整个文件
//!   ftJsonLen  u32
//!   ftBinLen   u32
//!   btJsonLen  u32
//!   btBinLen   u32
//!   gltfFormat u32  // 0 = 内嵌 GLB；1 = 外部 uri（指向另一个 .glb）
//! featureTableJSON | featureTableBinary | batchTableJSON | batchTableBinary | glTF
//! ```
//!
//! **头部是 32 字节而不是 28**——`gltfFormat` 这一个字段让 i3dm 与
//! b3dm/pnts 不同。按 28 字节解析会让后面所有偏移错 4 字节，
//! 表现是「JSON 解析失败」或「魔数正确但内容全是乱码」。
//!
//! # 实例信息在 feature table 里
//!
//! | 语义名 | 类型 | 含义 |
//! |---|---|---|
//! | `INSTANCES_LENGTH` | u32 | 实例数（必填） |
//! | `POSITION` | VEC3 f32 | 每实例位置（相对 `RTC_CENTER`） |
//! | `POSITION_QUANTIZED` | VEC3 u16 | 量化位置 |
//! | `NORMAL_UP` / `NORMAL_RIGHT` | VEC3 f32 | 朝向（可选，二选一或都给） |
//! | `SCALE` | SCALAR f32 | 统一缩放（可选，缺省 1） |
//! | `SCALE_NON_UNIFORM` | VEC3 f32 | 非均匀缩放（可选） |
//! | `BATCH_ID` | SCALAR | batch（可选） |
//!
//! # 实例矩阵怎么由这些字段拼出来
//!
//! 规范的定义是：
//!
//! ```text
//! 局部 +X 轴 = NORMAL_RIGHT（缺省 (1,0,0)）
//! 局部 +Y 轴 = NORMAL_UP（缺省 (0,1,0)）
//! 局部 +Z 轴 = X × Y
//! 矩阵 = T(POSITION) · R(上行三轴) · S(SCALE)
//! ```
//!
//! **注意叉乘顺序**：`Z = X × Y` 而不是 `Y × X`。写反会让模型手性翻转，
//! 表现为「模型看起来是镜像的」或「光照全黑」（法线方向反了），
//! 而且完全不报错。
//!
//! # 与 b3dm 的复用
//!
//! 几何解析完全复用 [`crate::glb::parse_glb`]；本模块只负责「实例变换」。
//! 实例矩阵以列主序 4×4 输出，与 glTF 约定一致。

use serde_json::Value;

use crate::FormatError;
use crate::glb::{GlbSnippet, parse_glb};

/// i3dm 头长度。
///
/// **32 而不是 28**：比 b3dm/pnts 多一个 `gltfFormat` 字段。
pub const I3DM_HEADER_BYTES: usize = 32;
/// i3dm 魔数。
const I3DM_MAGIC: &[u8; 4] = b"i3dm";
/// 支持的版本。
pub const I3DM_VERSION: u32 = 1;
/// `gltfFormat`：内嵌 GLB。
pub const GLTF_FORMAT_EMBEDDED: u32 = 0;
/// `gltfFormat`：外部 uri。
pub const GLTF_FORMAT_URI: u32 = 1;

/// 一个实例的变换。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InstanceTransform {
    /// 列主序 4×4 矩阵（局部 → tile 坐标）。
    pub matrix: [f64; 16],
}

impl InstanceTransform {
    /// 单位阵。
    pub const IDENTITY: Self = Self {
        matrix: [
            1.0, 0.0, 0.0, 0.0, //
            0.0, 1.0, 0.0, 0.0, //
            0.0, 0.0, 1.0, 0.0, //
            0.0, 0.0, 0.0, 1.0,
        ],
    };

    /// 平移列。
    pub fn translation(&self) -> [f64; 3] {
        [self.matrix[12], self.matrix[13], self.matrix[14]]
    }
}

/// i3dm 解析结果。
#[derive(Debug, Clone, PartialEq)]
pub struct I3dm {
    /// 几何模板（所有实例共用）。
    ///
    /// `gltfFormat == 1` 时这里是 `None`，`gltf_uri` 给出外部地址，
    /// 由调用方另外去取。
    pub glb: Option<GlbSnippet>,
    /// 外部 glTF 的 uri（`gltfFormat == 1` 时存在）。
    pub gltf_uri: Option<String>,
    /// 每实例变换。
    pub instances: Vec<InstanceTransform>,
    /// `RTC_CENTER`（如存在）。
    pub rtc_center: Option<[f64; 3]>,
    /// 实例数（来自 `INSTANCES_LENGTH`）。
    pub instances_length: u32,
}

impl I3dm {
    /// 实例数。
    pub fn len(&self) -> usize {
        self.instances.len()
    }

    /// 是否为空。
    pub fn is_empty(&self) -> bool {
        self.instances.is_empty()
    }

    /// 总三角形数（模板三角形 × 实例数）。
    ///
    /// 模板缺失（外部 uri）时返回 `None`——调用方必须先去取模板。
    pub fn total_triangles(&self) -> Option<usize> {
        self.glb
            .as_ref()
            .map(|g| g.triangle_count() * self.instances.len())
    }
}

/// 解析 i3dm 字节。
pub fn parse_i3dm(bytes: &[u8]) -> Result<I3dm, FormatError> {
    if bytes.len() < I3DM_HEADER_BYTES {
        return Err(FormatError::Malformed(format!(
            "i3dm 长度 {} 不足头部的 {I3DM_HEADER_BYTES} 字节",
            bytes.len()
        )));
    }
    if &bytes[0..4] != I3DM_MAGIC {
        return Err(FormatError::Malformed(format!(
            "i3dm 魔数错误：{}",
            String::from_utf8_lossy(&bytes[0..4])
        )));
    }
    let version = read_u32(bytes, 4)?;
    if version != I3DM_VERSION {
        return Err(FormatError::Malformed(format!(
            "i3dm 版本 {version} 不支持（只支持 1）"
        )));
    }
    let byte_length = read_u32(bytes, 8)? as usize;
    if byte_length > bytes.len() {
        return Err(FormatError::Malformed(format!(
            "i3dm 声明长度 {byte_length} 超过实际 {}",
            bytes.len()
        )));
    }
    let data = &bytes[..byte_length];

    let ft_json_len = read_u32(data, 12)? as usize;
    let ft_bin_len = read_u32(data, 16)? as usize;
    let bt_json_len = read_u32(data, 20)? as usize;
    let bt_bin_len = read_u32(data, 24)? as usize;
    let gltf_format = read_u32(data, 28)?;
    if gltf_format != GLTF_FORMAT_EMBEDDED && gltf_format != GLTF_FORMAT_URI {
        return Err(FormatError::Malformed(format!(
            "i3dm 的 gltfFormat {gltf_format} 不支持（只支持 0=内嵌、1=uri）"
        )));
    }

    let ft_json_start = I3DM_HEADER_BYTES;
    let ft_bin_start = ft_json_start + ft_json_len;
    let bt_json_start = ft_bin_start + ft_bin_len;
    let bt_bin_start = bt_json_start + bt_json_len;
    let gltf_start = bt_bin_start + bt_bin_len;
    if gltf_start > data.len() {
        return Err(FormatError::Malformed(format!(
            "i3dm 各表长度之和 {gltf_start} 超过文件 {} 字节",
            data.len()
        )));
    }

    let ft_json = parse_json_slice(&data[ft_json_start..ft_bin_start], "featureTableJSON")?;
    let ft_bin = &data[ft_bin_start..bt_json_start];

    let instances_length = ft_json
        .get("INSTANCES_LENGTH")
        .and_then(Value::as_u64)
        .ok_or_else(|| FormatError::Malformed("i3dm 缺少 INSTANCES_LENGTH".into()))?
        as u32;
    let n = instances_length as usize;

    let rtc_center = read_rtc_center(&ft_json)?;
    let instances = build_instances(&ft_json, ft_bin, n)?;

    // --- glTF ---
    let (glb, gltf_uri) = if gltf_format == GLTF_FORMAT_EMBEDDED {
        let rest = &data[gltf_start..];
        if rest.len() < 12 {
            return Err(FormatError::Malformed(
                "i3dm 声明内嵌 GLB 但尾部不足 12 字节".into(),
            ));
        }
        let glb_len = read_u32(rest, 8)? as usize;
        if glb_len > rest.len() {
            return Err(FormatError::Malformed(format!(
                "i3dm 内嵌 GLB 声明长度 {glb_len} 超过剩余 {} 字节",
                rest.len()
            )));
        }
        (Some(parse_glb(&rest[..glb_len])?), None)
    } else {
        // 外部 uri：尾部是 URI 字符串（规范里以 UTF-8 存放，不带长度前缀，
        // 长度由 byteLength 推出）。
        let raw = &data[gltf_start..];
        let end = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
        let uri = String::from_utf8_lossy(&raw[..end]).trim().to_owned();
        if uri.is_empty() {
            return Err(FormatError::Malformed(
                "i3dm 的 gltfFormat=1 但 uri 为空".into(),
            ));
        }
        (None, Some(uri))
    };

    Ok(I3dm {
        glb,
        gltf_uri,
        instances,
        rtc_center,
        instances_length,
    })
}

/// 按 feature table 拼出每实例矩阵。
fn build_instances(
    ft_json: &Value,
    ft_bin: &[u8],
    n: usize,
) -> Result<Vec<InstanceTransform>, FormatError> {
    // 位置：POSITION 或 POSITION_QUANTIZED。
    let positions: Vec<[f64; 3]> = if ft_json.get("POSITION").is_some() {
        let off = read_offset(ft_json, "POSITION")?;
        check_range(ft_bin, off, n * 12, "POSITION")?;
        let mut out = Vec::with_capacity(n);
        let mut at = off;
        for _ in 0..n {
            out.push([
                f64::from(f32::from_le_bytes(ft_bin[at..at + 4].try_into().unwrap())),
                f64::from(f32::from_le_bytes(
                    ft_bin[at + 4..at + 8].try_into().unwrap(),
                )),
                f64::from(f32::from_le_bytes(
                    ft_bin[at + 8..at + 12].try_into().unwrap(),
                )),
            ]);
            at += 12;
        }
        out
    } else if ft_json.get("POSITION_QUANTIZED").is_some() {
        let off = read_offset(ft_json, "POSITION_QUANTIZED")?;
        let vol_off = read_vec3_json(ft_json, "QUANTIZED_VOLUME_OFFSET").ok_or_else(|| {
            FormatError::Malformed("i3dm 用 POSITION_QUANTIZED 但缺 QUANTIZED_VOLUME_OFFSET".into())
        })?;
        let vol_scale = read_vec3_json(ft_json, "QUANTIZED_VOLUME_SCALE").ok_or_else(|| {
            FormatError::Malformed("i3dm 用 POSITION_QUANTIZED 但缺 QUANTIZED_VOLUME_SCALE".into())
        })?;
        check_range(ft_bin, off, n * 6, "POSITION_QUANTIZED")?;
        let mut out = Vec::with_capacity(n);
        let mut at = off;
        for _ in 0..n {
            let q = [
                u16::from_le_bytes(ft_bin[at..at + 2].try_into().unwrap()),
                u16::from_le_bytes(ft_bin[at + 2..at + 4].try_into().unwrap()),
                u16::from_le_bytes(ft_bin[at + 4..at + 6].try_into().unwrap()),
            ];
            out.push([
                f64::from(q[0]) * vol_scale[0] + vol_off[0],
                f64::from(q[1]) * vol_scale[1] + vol_off[1],
                f64::from(q[2]) * vol_scale[2] + vol_off[2],
            ]);
            at += 6;
        }
        out
    } else {
        return Err(FormatError::Malformed(
            "i3dm 既没有 POSITION 也没有 POSITION_QUANTIZED".into(),
        ));
    };

    // 朝向：NORMAL_UP 是局部 +Y，NORMAL_RIGHT 是局部 +X。
    let normal_up = read_vec3_array(ft_json, ft_bin, "NORMAL_UP", n)?;
    let normal_right = read_vec3_array(ft_json, ft_bin, "NORMAL_RIGHT", n)?;
    // 缩放：SCALE（标量）与 SCALE_NON_UNIFORM（vec3）二选一。
    let scale_uniform = read_f32_array(ft_json, ft_bin, "SCALE", n)?;
    let scale_non_uniform = read_vec3_array(ft_json, ft_bin, "SCALE_NON_UNIFORM", n)?;

    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let t = positions[i];
        // 局部 +Y / +X 轴。缺省是标准基。
        let y_axis = normal_up.as_ref().map_or([0.0, 1.0, 0.0], |v| v[i]);
        let x_axis = normal_right.as_ref().map_or([1.0, 0.0, 0.0], |v| v[i]);
        // **Z = X × Y**（规范定义；写反会让模型镜像，且不报错）。
        let z_axis = cross(x_axis, y_axis);

        let s = if let Some(ns) = &scale_non_uniform {
            ns[i]
        } else if let Some(su) = &scale_uniform {
            [su[i], su[i], su[i]]
        } else {
            [1.0, 1.0, 1.0]
        };

        // 列主序：前三列是三个轴 × 分量缩放，第四列是平移。
        out.push(InstanceTransform {
            matrix: [
                x_axis[0] * s[0],
                x_axis[1] * s[0],
                x_axis[2] * s[0],
                0.0,
                y_axis[0] * s[1],
                y_axis[1] * s[1],
                y_axis[2] * s[1],
                0.0,
                z_axis[0] * s[2],
                z_axis[1] * s[2],
                z_axis[2] * s[2],
                0.0,
                t[0],
                t[1],
                t[2],
                1.0,
            ],
        });
    }
    Ok(out)
}

fn read_vec3_array(
    ft_json: &Value,
    ft_bin: &[u8],
    name: &str,
    n: usize,
) -> Result<Option<Vec<[f64; 3]>>, FormatError> {
    if ft_json.get(name).is_none() {
        return Ok(None);
    }
    let off = read_offset(ft_json, name)?;
    check_range(ft_bin, off, n * 12, name)?;
    let mut out = Vec::with_capacity(n);
    let mut at = off;
    for _ in 0..n {
        out.push([
            f64::from(f32::from_le_bytes(ft_bin[at..at + 4].try_into().unwrap())),
            f64::from(f32::from_le_bytes(
                ft_bin[at + 4..at + 8].try_into().unwrap(),
            )),
            f64::from(f32::from_le_bytes(
                ft_bin[at + 8..at + 12].try_into().unwrap(),
            )),
        ]);
        at += 12;
    }
    Ok(Some(out))
}

fn read_f32_array(
    ft_json: &Value,
    ft_bin: &[u8],
    name: &str,
    n: usize,
) -> Result<Option<Vec<f64>>, FormatError> {
    if ft_json.get(name).is_none() {
        return Ok(None);
    }
    let off = read_offset(ft_json, name)?;
    check_range(ft_bin, off, n * 4, name)?;
    let mut out = Vec::with_capacity(n);
    let mut at = off;
    for _ in 0..n {
        out.push(f64::from(f32::from_le_bytes(
            ft_bin[at..at + 4].try_into().unwrap(),
        )));
        at += 4;
    }
    Ok(Some(out))
}

/// 读 `byteOffset`（缺省 0）。
fn read_offset(ft_json: &Value, name: &str) -> Result<usize, FormatError> {
    let field = ft_json
        .get(name)
        .ok_or_else(|| FormatError::Malformed(format!("i3dm 缺少 {name}")))?;
    Ok(field.get("byteOffset").and_then(Value::as_u64).unwrap_or(0) as usize)
}

fn read_rtc_center(ft_json: &Value) -> Result<Option<[f64; 3]>, FormatError> {
    let Some(v) = ft_json.get("RTC_CENTER") else {
        return Ok(None);
    };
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
    Ok(Some(out))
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

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn check_range(bin: &[u8], offset: usize, need: usize, name: &str) -> Result<(), FormatError> {
    if offset.saturating_add(need) > bin.len() {
        return Err(FormatError::Malformed(format!(
            "i3dm 的 {name} 需要 [{offset}, {}) 共 {need} 字节，二进制表只有 {} 字节",
            offset + need,
            bin.len()
        )));
    }
    Ok(())
}

fn parse_json_slice(bytes: &[u8], what: &str) -> Result<Value, FormatError> {
    if bytes.is_empty() {
        return Ok(Value::Null);
    }
    serde_json::from_slice(bytes.trim_ascii())
        .map_err(|e| FormatError::Malformed(format!("i3dm 的 {what} 不是合法 JSON：{e}")))
}

fn read_u32(bytes: &[u8], at: usize) -> Result<u32, FormatError> {
    bytes
        .get(at..at + 4)
        .map(|s| u32::from_le_bytes(s.try_into().unwrap()))
        .ok_or_else(|| FormatError::Malformed(format!("i3dm 在偏移 {at} 处越界")))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 一个最小立方体 GLB（12 个三角形）。
    fn cube_glb() -> Vec<u8> {
        let mut pos: Vec<f32> = Vec::new();
        let mut idx: Vec<u16> = Vec::new();
        let faces = [
            ([1.0f32, 0.0, 0.0], [0.0f32, 1.0, 0.0], [0.0f32, 0.0, 1.0]),
            ([-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]),
            ([0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]),
            ([0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
            ([0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
            ([0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]),
        ];
        for (n, u, v) in faces {
            let base = (pos.len() / 3) as u16;
            for (su, sv) in [(-1.0f32, -1.0f32), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                for k in 0..3 {
                    pos.push((n[k] + u[k] * su + v[k] * sv) * 0.5);
                }
            }
            idx.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }
        let mut bin = Vec::new();
        for c in &pos {
            bin.extend_from_slice(&c.to_le_bytes());
        }
        let idx_off = bin.len();
        for i in &idx {
            bin.extend_from_slice(&i.to_le_bytes());
        }
        let json = format!(
            r#"{{"asset":{{"version":"2.0"}},"scenes":[{{"nodes":[0]}}],"scene":0,
            "nodes":[{{"mesh":0}}],"meshes":[{{"primitives":[{{"attributes":{{"POSITION":0}},"indices":1}}]}}],
            "accessors":[
              {{"bufferView":0,"componentType":5126,"count":24,"type":"VEC3"}},
              {{"bufferView":1,"componentType":5123,"count":36,"type":"SCALAR"}}
            ],
            "bufferViews":[
              {{"buffer":0,"byteOffset":0,"byteLength":{}}},
              {{"buffer":0,"byteOffset":{idx_off},"byteLength":72}}
            ],
            "buffers":[{{"byteLength":{}}}]}}"#,
            pos.len() * 4,
            bin.len()
        );
        let mut jb = json.into_bytes();
        while !jb.len().is_multiple_of(4) {
            jb.push(b' ');
        }
        while !bin.len().is_multiple_of(4) {
            bin.push(0);
        }
        let total = 12 + 8 + jb.len() + 8 + bin.len();
        let mut out = Vec::new();
        out.extend_from_slice(&crate::glb::GLB_MAGIC.to_le_bytes());
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&(total as u32).to_le_bytes());
        out.extend_from_slice(&(jb.len() as u32).to_le_bytes());
        out.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
        out.extend_from_slice(&jb);
        out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        out.extend_from_slice(&0x004E_4942u32.to_le_bytes());
        out.extend_from_slice(&bin);
        out
    }

    /// 拼一个 i3dm。
    fn build_i3dm(ft_json: &str, ft_bin: &[u8], gltf_format: u32, tail: &[u8]) -> Vec<u8> {
        let mut j = ft_json.as_bytes().to_vec();
        while !j.len().is_multiple_of(8) {
            j.push(b' ');
        }
        let mut b = ft_bin.to_vec();
        while !b.len().is_multiple_of(8) {
            b.push(0);
        }
        let total = I3DM_HEADER_BYTES + j.len() + b.len() + tail.len();
        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(I3DM_MAGIC);
        out.extend_from_slice(&I3DM_VERSION.to_le_bytes());
        out.extend_from_slice(&(total as u32).to_le_bytes());
        out.extend_from_slice(&(j.len() as u32).to_le_bytes());
        out.extend_from_slice(&(b.len() as u32).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes()); // btJsonLen
        out.extend_from_slice(&0u32.to_le_bytes()); // btBinLen
        out.extend_from_slice(&gltf_format.to_le_bytes());
        out.extend_from_slice(&j);
        out.extend_from_slice(&b);
        out.extend_from_slice(tail);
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
    fn 头部是32字节而不是28() {
        // 这是 i3dm 最容易踩的坑：多一个 gltfFormat 字段。
        // 按 28 解析会把 gltfFormat 当成 glTF 起点，后面全错位。
        assert_eq!(I3DM_HEADER_BYTES, 32);
    }

    #[test]
    fn 解析两个实例的平移() {
        let json = r#"{"INSTANCES_LENGTH":2,
            "POSITION":{"byteOffset":0,"componentType":5126}}"#;
        let bin = f32s(&[10.0, 0.0, 0.0, 0.0, 20.0, 0.0]);
        let i = parse_i3dm(&build_i3dm(json, &bin, 0, &cube_glb())).unwrap();
        assert_eq!(i.len(), 2);
        assert_eq!(i.instances_length, 2);
        assert_eq!(i.instances[0].translation(), [10.0, 0.0, 0.0]);
        assert_eq!(i.instances[1].translation(), [0.0, 20.0, 0.0]);
        assert_eq!(i.total_triangles(), Some(24), "12 三角形 × 2 实例");
    }

    #[test]
    fn 缺省朝向时是标准基() {
        let json = r#"{"INSTANCES_LENGTH":1,
            "POSITION":{"byteOffset":0,"componentType":5126}}"#;
        let bin = f32s(&[1.0, 2.0, 3.0]);
        let i = parse_i3dm(&build_i3dm(json, &bin, 0, &cube_glb())).unwrap();
        let m = i.instances[0].matrix;
        // 前三列应当是单位阵（X/Y/Z 轴 × 缩放 1）
        assert_eq!(
            [m[0], m[1], m[2], m[4], m[5], m[6], m[8], m[9], m[10]],
            [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        );
        assert_eq!(i.instances[0].translation(), [1.0, 2.0, 3.0]);
    }

    #[test]
    fn 局部z轴是x叉乘y() {
        // 规范定义 Z = X × Y。写反会让模型手性翻转（镜像），
        // 光照也会全黑（法线反向），而且完全不报错。
        let json = r#"{"INSTANCES_LENGTH":1,
                "POSITION":{"byteOffset":0,"componentType":5126},
                "NORMAL_UP":{"byteOffset":12,"componentType":5126},
                "NORMAL_RIGHT":{"byteOffset":24,"componentType":5126}}"#;
        // X = (1,0,0)，Y = (0,0,1) → Z 应为 X × Y = (0*1-0*0, 0*0-1*1, 1*0-0*0) = (0,-1,0)
        let mut bin = f32s(&[0.0, 0.0, 0.0]);
        bin.extend_from_slice(&f32s(&[0.0, 0.0, 1.0])); // NORMAL_UP
        bin.extend_from_slice(&f32s(&[1.0, 0.0, 0.0])); // NORMAL_RIGHT
        let i = parse_i3dm(&build_i3dm(json, &bin, 0, &cube_glb())).unwrap();
        let m = i.instances[0].matrix;
        // 第三列（索引 8,9,10）是 Z 轴
        assert!(
            (m[8] - 0.0).abs() < 1e-9 && (m[9] + 1.0).abs() < 1e-9 && (m[10] - 0.0).abs() < 1e-9,
            "Z 轴应为 (0,-1,0)，实际 ({}, {}, {})",
            m[8],
            m[9],
            m[10]
        );
    }

    #[test]
    fn 统一缩放作用于三个轴() {
        let json = r#"{"INSTANCES_LENGTH":1,
                "POSITION":{"byteOffset":0,"componentType":5126},
                "SCALE":{"byteOffset":12,"componentType":5126}}"#;
        let mut bin = f32s(&[0.0, 0.0, 0.0]);
        bin.extend_from_slice(&f32s(&[3.0]));
        let i = parse_i3dm(&build_i3dm(json, &bin, 0, &cube_glb())).unwrap();
        let m = i.instances[0].matrix;
        assert_eq!([m[0], m[5], m[10]], [3.0, 3.0, 3.0]);
    }

    #[test]
    fn 非均匀缩放逐轴生效() {
        let json = r#"{"INSTANCES_LENGTH":1,
                "POSITION":{"byteOffset":0,"componentType":5126},
                "SCALE_NON_UNIFORM":{"byteOffset":12,"componentType":5126}}"#;
        let mut bin = f32s(&[0.0, 0.0, 0.0]);
        bin.extend_from_slice(&f32s(&[2.0, 4.0, 8.0]));
        let i = parse_i3dm(&build_i3dm(json, &bin, 0, &cube_glb())).unwrap();
        let m = i.instances[0].matrix;
        assert_eq!([m[0], m[5], m[10]], [2.0, 4.0, 8.0]);
    }

    #[test]
    fn 外部uri模式不带几何() {
        let json = r#"{"INSTANCES_LENGTH":1,
            "POSITION":{"byteOffset":0,"componentType":5126}}"#;
        let bin = f32s(&[0.0, 0.0, 0.0]);
        let i = parse_i3dm(&build_i3dm(json, &bin, 1, b"model.glb")).unwrap();
        assert!(i.glb.is_none(), "外部模式不应有内嵌几何");
        assert_eq!(i.gltf_uri.as_deref(), Some("model.glb"));
        // 模板缺失时总三角形数未知
        assert_eq!(i.total_triangles(), None);
    }

    #[test]
    fn 外部uri为空时报错() {
        let json = r#"{"INSTANCES_LENGTH":1,
            "POSITION":{"byteOffset":0,"componentType":5126}}"#;
        let bin = f32s(&[0.0, 0.0, 0.0]);
        let err = parse_i3dm(&build_i3dm(json, &bin, 1, b"")).unwrap_err();
        assert!(format!("{err}").contains("uri"), "{err}");
    }

    #[test]
    fn 非法gltf_format被拒绝() {
        let json = r#"{"INSTANCES_LENGTH":0,"POSITION":{"byteOffset":0,"componentType":5126}}"#;
        let err = parse_i3dm(&build_i3dm(json, &[], 7, &[])).unwrap_err();
        assert!(format!("{err}").contains("gltfFormat"), "{err}");
    }

    #[test]
    fn 缺instances_length时报错() {
        let json = r#"{"POSITION":{"byteOffset":0,"componentType":5126}}"#;
        let err = parse_i3dm(&build_i3dm(json, &f32s(&[0.0; 3]), 0, &cube_glb())).unwrap_err();
        assert!(format!("{err}").contains("INSTANCES_LENGTH"), "{err}");
    }

    #[test]
    fn 两种位置都缺时报错() {
        let json = r#"{"INSTANCES_LENGTH":1}"#;
        let err = parse_i3dm(&build_i3dm(json, &[], 0, &cube_glb())).unwrap_err();
        assert!(format!("{err}").contains("POSITION"), "{err}");
    }

    #[test]
    fn 量化位置被反算() {
        let json = r#"{"INSTANCES_LENGTH":1,
            "POSITION_QUANTIZED":{"byteOffset":0,"componentType":5123},
            "QUANTIZED_VOLUME_OFFSET":[100.0,0.0,0.0],
            "QUANTIZED_VOLUME_SCALE":[2.0,2.0,2.0]}"#;
        let mut bin = Vec::new();
        for v in [5u16, 10, 15] {
            bin.extend_from_slice(&v.to_le_bytes());
        }
        let i = parse_i3dm(&build_i3dm(json, &bin, 0, &cube_glb())).unwrap();
        assert_eq!(i.instances[0].translation(), [110.0, 20.0, 30.0]);
    }

    #[test]
    fn 量化缺volume时报错() {
        let json = r#"{"INSTANCES_LENGTH":1,
            "POSITION_QUANTIZED":{"byteOffset":0,"componentType":5123}}"#;
        let bin = vec![0u8; 6];
        let err = parse_i3dm(&build_i3dm(json, &bin, 0, &cube_glb())).unwrap_err();
        assert!(format!("{err}").contains("QUANTIZED_VOLUME"), "{err}");
    }

    #[test]
    fn 二进制表不足时报错() {
        let json = r#"{"INSTANCES_LENGTH":100,
            "POSITION":{"byteOffset":0,"componentType":5126}}"#;
        let err = parse_i3dm(&build_i3dm(json, &f32s(&[0.0; 3]), 0, &cube_glb())).unwrap_err();
        assert!(format!("{err}").contains("POSITION"), "{err}");
    }

    #[test]
    fn 魔数与版本错误被拒绝() {
        assert!(parse_i3dm(&[]).is_err());
        assert!(parse_i3dm(&[0u8; 20]).is_err());

        let mut bad = build_i3dm(
            r#"{"INSTANCES_LENGTH":0,"POSITION":{"byteOffset":0,"componentType":5126}}"#,
            &[],
            0,
            &[],
        );
        bad[0..4].copy_from_slice(b"b3dm");
        assert!(parse_i3dm(&bad).is_err());

        let mut bad = build_i3dm(
            r#"{"INSTANCES_LENGTH":0,"POSITION":{"byteOffset":0,"componentType":5126}}"#,
            &[],
            0,
            &[],
        );
        bad[4..8].copy_from_slice(&3u32.to_le_bytes());
        let err = parse_i3dm(&bad).unwrap_err();
        assert!(format!("{err}").contains("版本"), "{err}");
    }

    #[test]
    fn 内嵌glb被截断时报错() {
        let json = r#"{"INSTANCES_LENGTH":1,
            "POSITION":{"byteOffset":0,"componentType":5126}}"#;
        let bin = f32s(&[0.0, 0.0, 0.0]);
        // 只给 4 字节的「GLB」，不足 12 字节头
        let err = parse_i3dm(&build_i3dm(json, &bin, 0, b"\x67\x6c\x54\x46")).unwrap_err();
        let msg = format!("{err}");
        assert!(msg.contains("12") || msg.contains("GLB"), "{msg}");
    }
}
