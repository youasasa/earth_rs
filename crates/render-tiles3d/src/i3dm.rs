//! i3dm（Instanced 3D Model）容器解析。
//!
//! # 对应 vsgXchange
//!
//! `vsgXchange-1.1.13/src/3DTiles/i3dm.cpp` 的 `Tiles3D::read_i3dm`（第 152 行起）。
//!
//! # 格式（3D Tiles 1.0，Instanced 3D Model）
//!
//! ```text
//! 32 字节头（8 个字段，比 b3dm 多一个 gltfFormat）：
//!   char[4] magic                       = "i3dm"
//!   u32     version                     = 1
//!   u32     byteLength
//!   u32     featureTableJSONByteLength
//!   u32     featureTableBinaryByteLength
//!   u32     batchTableJSONByteLength
//!   u32     batchTableBinaryByteLength
//!   u32     gltfFormat                  = 0(外部 uri) / 1(内嵌 glb)
//! 之后：featureTable → batchTable → **gltf**（gltfFormat=1 时是 GLB 字节流）
//! ```
//!
//! # 与 b3dm 的两个差别
//!
//! 1. 头是 **32 字节**（多 `gltfFormat`）
//! 2. feature table 有 instancing 字段：`POSITION` / `SCALE` / `ROTATION`
//!    等 —— **每个实例一个平移/旋转/缩放**
//!
//! # 实例化：**复制节点**（不是 GPU instancing）
//!
//! 3D Tiles 的 i3dm 要求把同一个 gltf 模型按 feature table 里的
//! 每个实例变换画 N 次。
//!
//! 渲染器**还没有 instance buffer**（`render-scene` 的 draw 带
//! `instances: u32` 但顶点着色器没有实例变换）。所以这里的做法是：
//!
//! - 解析出**全部实例**（`instances: Vec<Instance>`，位置 + 缩放）
//! - 加载层（`loader::merge_instances`）：**资源合并一次（几何共享）+
//!   每个实例复制一份节点**（`local_transform` 不同）
//!
//! 代价：每实例一次 draw call（几十个没问题，几十万个会卡）。
//! GPU instancing 仍写在 `lib.rs` 的「未支持」清单里。
//!
//! **旋转**（`NORMAL_UP` / `NORMAL_RIGHT`）仍不解析——只用位置 + 缩放。

use thiserror::Error;

/// i3dm 解析错误。
#[derive(Debug, Error)]
pub enum I3dmError {
    /// 文件太短。
    #[error("i3dm 文件只有 {0} 字节，不足 32 字节头")]
    TooShort(usize),
    /// magic 不对。
    #[error("magic 不是 \"i3dm\"，而是 {0:?}")]
    BadMagic([u8; 4]),
    /// 声明的长度越界。
    #[error("i3dm 声明的 byteLength {declared} 超过实际 {actual}")]
    LengthOutOfRange {
        /// 声明的长度。
        declared: u32,
        /// 实际长度。
        actual: usize,
    },
    /// gltf 字段为空。
    #[error("i3dm 里没有 gltf 数据")]
    MissingGltf,
}

/// i3dm 的 32 字节头。
#[derive(Debug, Clone, Copy, Default)]
pub struct Header {
    /// 版本。
    pub version: u32,
    /// 总字节数。
    pub byte_length: u32,
    /// featureTable JSON 长度。
    pub feature_table_json_len: u32,
    /// featureTable binary 长度。
    pub feature_table_bin_len: u32,
    /// batchTable JSON 长度。
    pub batch_table_json_len: u32,
    /// batchTable binary 长度。
    pub batch_table_bin_len: u32,
    /// 0 = gltf 外部 uri，1 = 内嵌 glb。
    pub gltf_format: u32,
}

impl Header {
    /// 头部字节数（8 个 u32 = 32）。
    pub const SIZE: usize = 32;
}

/// 一个实例的变换（平移 + 均匀缩放）。
///
/// 完整的 i3dm 还有旋转（`NORMAL_UP` / `NORMAL_RIGHT` 四元数）。
/// 这里只取平移与均匀缩放——**旋转字段解析了但没用到**（见模块文档
/// 「我们目前不渲染实例化」）。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Instance {
    /// 平移（ECEF 坐标，相对 RTC_CENTER）。
    pub position: [f64; 3],
    /// 均匀缩放（缺省 1.0）。
    pub scale: f64,
}

/// 解析结果。
#[derive(Debug, Clone)]
pub struct Contents {
    /// 头部。
    pub header: Header,
    /// featureTable JSON。
    pub feature_table_json: String,
    /// batchTable JSON。
    pub batch_table_json: String,
    /// **gltf 字节流**（`gltf_format == 1` 时是 GLB）。
    pub gltf_glb: Vec<u8>,
    /// 实例数量（`INSTANCES_LENGTH`；兼容旧写法 `BATCH_LENGTH`）。
    pub instance_count: usize,
    /// **全部实例的变换**（位置 + 缩放）。
    ///
    /// 早先只解析了第一个（`first_instance`）——现在全部解析，
    /// 由加载层按实例复制节点（几何共享，见 `loader` 的 i3dm 分支）。
    /// `first_instance` 保留（兼容旧调用方）。
    pub instances: Vec<Instance>,
    /// 第一个实例的变换（若能从 feature table 里解析出来）。
    pub first_instance: Option<Instance>,
    /// `RTC_CENTER`（若有）。
    pub rtc_center: Option<[f64; 3]>,
}

/// 解析 i3dm。
///
/// 对照 `vsgXchange/src/3DTiles/i3dm.cpp:152` 的 `read_i3dm`。
pub fn parse(bytes: &[u8]) -> Result<Contents, I3dmError> {
    if bytes.len() < Header::SIZE {
        return Err(I3dmError::TooShort(bytes.len()));
    }

    let magic: [u8; 4] = bytes[0..4].try_into().expect("4 字节");
    if &magic != b"i3dm" {
        return Err(I3dmError::BadMagic(magic));
    }

    let header = Header {
        version: u32::from_le_bytes(bytes[4..8].try_into().expect("4 字节")),
        byte_length: u32::from_le_bytes(bytes[8..12].try_into().expect("4 字节")),
        feature_table_json_len: u32::from_le_bytes(bytes[12..16].try_into().expect("4 字节")),
        feature_table_bin_len: u32::from_le_bytes(bytes[16..20].try_into().expect("4 字节")),
        batch_table_json_len: u32::from_le_bytes(bytes[20..24].try_into().expect("4 字节")),
        batch_table_bin_len: u32::from_le_bytes(bytes[24..28].try_into().expect("4 字节")),
        gltf_format: u32::from_le_bytes(bytes[28..32].try_into().expect("4 字节")),
    };

    if header.byte_length as usize > bytes.len() {
        return Err(I3dmError::LengthOutOfRange {
            declared: header.byte_length,
            actual: bytes.len(),
        });
    }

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
    let _bt_bin = cut(header.batch_table_bin_len);

    // gltf 段的长度同样要算：byteLength - 32 - 四表之和。
    let tables = header.feature_table_json_len
        + header.feature_table_bin_len
        + header.batch_table_json_len
        + header.batch_table_bin_len;
    let gltf_len = (header.byte_length as usize)
        .saturating_sub(Header::SIZE)
        .saturating_sub(tables as usize);
    if gltf_len == 0 || pos + gltf_len > bytes.len() {
        return Err(I3dmError::MissingGltf);
    }
    // `gltf_format == 0` 时这里本该是 uri 而不是 glb；但我们只处理内嵌
    // 形式（`gltf_format == 1`）。外部 uri 要调用方自己读，这里
    // 把这一段原样给出去。
    let gltf = bytes[pos..pos + gltf_len].to_vec();

    let ft_json_str = String::from_utf8_lossy(ft_json).into_owned();
    let (instance_count, instances, first_instance, rtc_center) =
        parse_feature_table(&ft_json_str, ft_bin);

    Ok(Contents {
        header,
        feature_table_json: ft_json_str,
        batch_table_json: String::from_utf8_lossy(bt_json).into_owned(),
        gltf_glb: gltf,
        instance_count,
        instances,
        first_instance,
        rtc_center,
    })
}

/// 从 feature table 取实例信息。
///
/// 3D Tiles 规范里实例字段：`POSITION`（3×float32）、`SCALE`（1×float32）、
/// `RTC_CENTER`（3×float32）、`BATCH_LENGTH`。
///
/// 这几个字段放在 **binary 段**（不是 JSON 数组）——由 JSON 里的
/// `byteOffset` 指明在 binary 段里的位置。这里是简化处理：
/// **按规范顺序读第一个实例**（POSITION 在 offset 0，SCALE 紧接）。
///
/// 注：真实文件里 `byteOffset` 不一定从 0 开始，见 `feature_table_json`
/// 里的 `"POSITION":{"byteOffset":N}`。这里读 JSON 里的 offset。
fn parse_feature_table(
    json: &str,
    bin: &[u8],
) -> (usize, Vec<Instance>, Option<Instance>, Option<[f64; 3]>) {
    let mut count = 0usize;
    let mut rtc = None;

    let Ok(v) = serde_json::from_str::<serde_json::Value>(json) else {
        return (0, Vec::new(), None, None);
    };

    // **实例数字段是 `INSTANCES_LENGTH`**（3D Tiles 1.0 规范）。
    // 早先读的是 `BATCH_LENGTH`（b3dm 的字段）→ 真实 i3dm 上恒为 0。
    // 两者都认：`INSTANCES_LENGTH` 优先。
    if let Some(n) = v.get("INSTANCES_LENGTH").and_then(|x| x.as_u64()) {
        count = n as usize;
    } else if let Some(n) = v.get("BATCH_LENGTH").and_then(|x| x.as_u64()) {
        count = n as usize;
    }

    // RTC_CENTER 可以是 JSON 数组，也可以在 binary。
    if let Some(arr) = v.get("RTC_CENTER").and_then(|x| x.as_array())
        && arr.len() == 3
    {
        rtc = Some([
            arr[0].as_f64().unwrap_or(0.0),
            arr[1].as_f64().unwrap_or(0.0),
            arr[2].as_f64().unwrap_or(0.0),
        ]);
    }

    // POSITION：{"byteOffset": N}，`count` 个 `[f32;3]`。
    let pos_off = v
        .get("POSITION")
        .and_then(|x| x.get("byteOffset"))
        .and_then(|x| x.as_u64())
        .unwrap_or(0) as usize;

    // SCALE：同位置序列，`count` 个 f32（缺省 1.0）。
    let scale_off = v
        .get("SCALE")
        .and_then(|x| x.get("byteOffset"))
        .and_then(|x| x.as_u64())
        .map(|o| o as usize);

    let f32_at = |o: usize| -> Option<f64> {
        if o + 4 <= bin.len() {
            Some(f32::from_le_bytes(bin[o..o + 4].try_into().expect("4 字节")) as f64)
        } else {
            None
        }
    };

    let mut instances = Vec::with_capacity(count);
    for i in 0..count {
        let o = pos_off + i * 12;
        let (Some(x), Some(y), Some(z)) = (f32_at(o), f32_at(o + 4), f32_at(o + 8)) else {
            break;
        };
        let scale = scale_off.and_then(|s| f32_at(s + i * 4)).unwrap_or(1.0);
        instances.push(Instance {
            position: [x, y, z],
            scale,
        });
    }
    // `INSTANCES_LENGTH` 没写但 POSITION 有数据时：按能读到的个数算。
    if count == 0 {
        count = instances.len();
    }

    let first = instances.first().copied();
    (count, instances, first, rtc)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **全部实例都解析出来**（不只是第一个）。
    ///
    /// 用仓库里真实的 `web/tiles3d/instanced.i3dm`（3 个实例）。
    #[test]
    fn 解析全部实例() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../web/tiles3d/instanced.i3dm"
        );
        let bytes = std::fs::read(path).expect("fixture 存在");
        let c = parse(&bytes).expect("解析 i3dm");
        assert_eq!(c.instance_count, 3, "INSTANCES_LENGTH=3");
        assert_eq!(c.instances.len(), 3, "应解析出 3 个实例");
        // 3 个位置各不相同（不是复制同一个）。
        assert!(
            (c.instances[0].position[0] - c.instances[1].position[0]).abs() > 1.0,
            "第 0/1 个实例的位置应不同"
        );
        assert!(
            (c.instances[1].position[0] - c.instances[2].position[0]).abs() > 1.0,
            "第 1/2 个实例的位置应不同"
        );
        // first_instance 还在（兼容旧调用方）。
        assert!(c.first_instance.is_some());
    }
}
