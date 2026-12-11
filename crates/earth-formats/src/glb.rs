//! glTF 2.0 / GLB 解析（对标 CesiumJS 1.146 的 `GltfLoader`，只覆盖几何部分）。
//!
//! # 范围
//!
//! 只做**静态几何**：`POSITION` / `NORMAL` / `TEXCOORD_0` 三个属性加索引。
//! 材质、贴图、动画、蒙皮、morph target 一概不读——它们不是「把模型画出来」
//! 的必要条件，而 PBR 材质链路是另一个量级的工程。
//!
//! # 为什么解密出的顶点保留文件里的原始坐标
//!
//! 3D Tiles 的每个 tile 自带 `transform`。如果把 `transform` 乘进顶点，
//! 同一份 GLB 被不同 tile 复用时会产生不同的顶点数据，缓存与拾取都会变复杂；
//! 更重要的是，乘完之后的坐标量级到了 6.4e6 米，`f32` 只剩约 0.5 m 精度，
//! 模型细节直接消失。
//!
//! 所以本模块只产出「局部坐标 + 节点树」，由渲染层用
//! [`crate::glb::GlbSnippet::primitives`] 里的 `world` 矩阵在 GPU 侧乘以
//! `transform`。这与 Cesium 的 `Model` 用 `modelMatrix` 保持一致。
//!
//! # GLB 容器
//!
//! ```text
//! header: magic "glTF"(u32) | version(u32)=2 | length(u32)
//! chunk0: length(u32) | type="JSON" | JSON 文本（空格补齐到 4 字节）
//! chunk1: length(u32) | type="BIN\0" | 二进制缓冲
//! ```
//!
//! 踩坑点：`length` 是**包含自身 8 字节头**的块长度；chunk 必须 4 字节对齐，
//! JSON 常用空格补齐（不能补 `\0`，否则 JSON 解析器会报尾随字符）。
//!
//! # 属性与索引
//!
//! - `componentType`：5120 i8 / 5121 u8 / 5122 i16 / 5123 u16 / 5125 u32 / 5126 f32。
//!   位置只能是 f32（规范允许量化扩展，本项目不支持）。
//! - `byteStride` 缺省表示紧密排列；给了就按 stride 跨步读（交错缓冲常见）。
//! - `normalized: true` 时整数要映射到 `[0,1]` 或 `[-1,1]`，否则颜色/法线会全错。
//! - 没有索引时按顺序生成 `0..n`，且**必须**能整除 3，否则顶点数不完整。
//! - 索引的 `componentType` 只能是 u8 / u16 / u32。

use serde_json::Value;

use crate::FormatError;
use crate::{Mesh, Vertex};

/// GLB 魔数 `"glTF"` 的小端 u32。
pub const GLB_MAGIC: u32 = 0x4654_6C67;
/// GLB 版本：只支持 2。
pub const GLB_VERSION: u32 = 2;
/// JSON 块类型 `"JSON"`。
const CHUNK_JSON: u32 = 0x4E4F_534A;
/// BIN 块类型 `"BIN\0"`。
const CHUNK_BIN: u32 = 0x004E_4942;

/// 一个可绘制的基元：已经拆成 `Mesh` + 世界变换。
///
/// 顶点保留文件中的局部坐标，`world` 是列主序 4×4 矩阵（glTF 规定列主序），
/// 把局部坐标变到 **tile 坐标**（即再乘上 3D Tiles 的 `transform` 之后就是
/// ECEF）。
#[derive(Debug, Clone, PartialEq)]
pub struct GlbPrimitive {
    /// 展开后的几何（位置/法线/UV/索引）。
    pub mesh: Mesh,
    /// 局部 → tile 坐标的列主序矩阵。
    pub world: [f64; 16],
    /// glTF 里的 primitives 下标（同一 mesh 的多个 primitive 各有各的材料）。
    pub primitive_index: usize,
    /// 来自哪个节点的 mesh 下标，便于诊断。
    pub mesh_index: usize,
    /// 材质（颜色）。`None` 表示该 primitive 没引用材质。
    pub material: Option<GlbMaterial>,
}

/// glTF 材质里我们关心的部分。
///
/// # 范围
///
/// 只取 `pbrMetallicRoughness.baseColorFactor`——它是「这个模型是什么颜色」
/// 的答案，而且**不需要任何贴图解码**。贴图（`baseColorTexture`）、金属度、
/// 粗糙度、法线贴图都不解析：
///
/// - 贴图需要 PNG/JPEG 解码器与 UV 采样，属于另一个量级的工程；
/// - 金属度/粗糙度只有在有 PBR 光照模型时才有意义，本项目是不走 PBR 的
///   简单着色。
///
/// 这个取舍的收益很直接：真实 tileset 里绝大多数模型靠 `baseColorFactor`
/// 就能区分（红屋顶、绿树、灰墙），而早先不读它时**所有模型都是同一个
/// 颜色**，看起来像渲染错误。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GlbMaterial {
    /// 基色 RGBA。
    ///
    /// glTF 规范规定 `baseColorFactor` 本身就是**线性**值，不需要再做
    /// sRGB → 线性转换（只有 `baseColorTexture` 的像素是 sRGB）。
    pub base_color: [f32; 4],
    /// 是否双面渲染（`doubleSided`）。本项目暂不消费，保留以便将来剔除背面。
    pub double_sided: bool,
    /// 材质在 `materials` 数组里的下标（诊断用）。
    pub index: usize,
}

impl GlbMaterial {
    /// glTF 规范里 `baseColorFactor` 的默认值（白色，不改变物体本色）。
    pub const DEFAULT_BASE_COLOR: [f32; 4] = [1.0, 1.0, 1.0, 1.0];
}

/// GLB 解析结果。
#[derive(Debug, Clone, PartialEq)]
pub struct GlbSnippet {
    /// 所有可绘制基元，顺序为「场景节点先序 → 节点内 primitives 顺序」。
    pub primitives: Vec<GlbPrimitive>,
    /// `asset.version`（通常是 `"2.0"`）。
    pub version: String,
    /// 生成器字符串，便于诊断。
    pub generator: Option<String>,
}

impl GlbSnippet {
    /// 三角形总数。
    pub fn triangle_count(&self) -> usize {
        self.primitives
            .iter()
            .map(|p| p.mesh.triangle_count())
            .sum()
    }

    /// 顶点总数。
    pub fn vertex_count(&self) -> usize {
        self.primitives.iter().map(|p| p.mesh.vertex_count()).sum()
    }

    /// 是否为空。
    pub fn is_empty(&self) -> bool {
        self.primitives.is_empty()
    }
}

/// 解析一段 GLB（或裸 `.gltf` + 内置 data URI 缓冲）字节。
///
/// `base` 非空时会被当作 GLB 的前缀（b3dm 里 GLB 紧跟在 feature table 之后，
/// 且其 `byteLength` **不含**外层头），这里支持传入切片直接解析。
pub fn parse_glb(bytes: &[u8]) -> Result<GlbSnippet, FormatError> {
    let (json, bin) = split_glb(bytes)?;
    let root: Value = serde_json::from_slice(json.trim_ascii())
        .map_err(|e| FormatError::Malformed(format!("glTF JSON 解析失败：{e}")))?;
    parse_gltf(&root, bin)
}

/// 把 GLB 拆成 `(JSON 字节, BIN 字节)`。
fn split_glb(bytes: &[u8]) -> Result<(&[u8], &[u8]), FormatError> {
    if bytes.len() < 20 {
        return Err(FormatError::Malformed(format!(
            "GLB 长度 {} 不足最小 20 字节",
            bytes.len()
        )));
    }
    let magic = u32::from_le_bytes(bytes[0..4].try_into().unwrap_or([0; 4]));
    if magic != GLB_MAGIC {
        return Err(FormatError::Malformed(format!(
            "GLB 魔数错误：0x{magic:08X}，应为 0x{GLB_MAGIC:08X}"
        )));
    }
    let version = u32::from_le_bytes(bytes[4..8].try_into().unwrap_or([0; 4]));
    if version != GLB_VERSION {
        return Err(FormatError::Malformed(format!(
            "GLB 版本 {version} 不支持（只支持 2）"
        )));
    }
    let total = u32::from_le_bytes(bytes[8..12].try_into().unwrap_or([0; 4])) as usize;
    if total > bytes.len() {
        return Err(FormatError::Malformed(format!(
            "GLB 声明长度 {total} 超过实际 {}",
            bytes.len()
        )));
    }

    let mut offset = 12;
    let mut json: Option<&[u8]> = None;
    let mut bin: &[u8] = &[];
    while offset + 8 <= total {
        let len =
            u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap_or([0; 4])) as usize;
        let kind = u32::from_le_bytes(bytes[offset + 4..offset + 8].try_into().unwrap_or([0; 4]));
        let start = offset + 8;
        let end = start
            .checked_add(len)
            .ok_or_else(|| FormatError::Malformed("GLB chunk 长度溢出".into()))?;
        if end > total {
            return Err(FormatError::Malformed(format!(
                "GLB chunk 越界：{start}..{end} > {total}"
            )));
        }
        let data = &bytes[start..end];
        match kind {
            CHUNK_JSON => {
                if json.is_some() {
                    return Err(FormatError::Malformed("GLB 出现多个 JSON 块".into()));
                }
                json = Some(data);
            }
            CHUNK_BIN => bin = data,
            // 规范要求未知块被忽略。
            _ => {}
        }
        // chunk 长度按规范必须 4 字节对齐；不整除时按已对齐值继续，
        // 能容忍一些导出器的多余填充。
        offset = start + len.div_ceil(4) * 4;
    }

    let json = json.ok_or_else(|| FormatError::Malformed("GLB 缺少 JSON 块".into()))?;
    Ok((json, bin))
}

fn parse_gltf(root: &Value, bin: &[u8]) -> Result<GlbSnippet, FormatError> {
    let asset = root
        .get("asset")
        .ok_or_else(|| FormatError::Malformed("glTF 缺少 asset".into()))?;
    let version = asset
        .get("version")
        .and_then(Value::as_str)
        .ok_or_else(|| FormatError::Malformed("glTF 缺少 asset.version".into()))?
        .to_owned();
    if !version.starts_with("2.") {
        return Err(FormatError::Malformed(format!(
            "glTF 版本 {version} 不支持（只支持 2.x）"
        )));
    }
    let generator = asset
        .get("generator")
        .and_then(Value::as_str)
        .map(str::to_owned);

    // extensionsRequired 非空即拒绝：静默忽略 Draco / KTX2 必然画错或读不出。
    if let Some(req) = root.get("extensionsRequired").and_then(Value::as_array)
        && !req.is_empty()
    {
        let names: Vec<&str> = req.iter().filter_map(Value::as_str).collect();
        return Err(FormatError::UnsupportedExtension(names.join(", ")));
    }

    let buffers = load_buffers(root, bin)?;
    let views = root
        .get("bufferViews")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let accessors = root
        .get("accessors")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let meshes = root
        .get("meshes")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let nodes = root
        .get("nodes")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let scenes = root
        .get("scenes")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[]);

    let ctx = Ctx {
        buffers: &buffers,
        views,
        accessors,
        meshes,
        materials: root
            .get("materials")
            .and_then(Value::as_array)
            .map(Vec::as_slice)
            .unwrap_or(&[]),
    };

    let mut primitives = Vec::new();
    // 场景列表为空时（合法：只有 nodes 没有 scenes）退化为遍历所有节点。
    let scene_roots: Vec<usize> = if let Some(scene) = root.get("scene").and_then(Value::as_u64) {
        scenes
            .get(scene as usize)
            .and_then(|s| s.get("nodes"))
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(Value::as_u64)
                    .map(|v| v as usize)
                    .collect()
            })
            .unwrap_or_default()
    } else if let Some(first) = scenes.first() {
        first
            .get("nodes")
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(Value::as_u64)
                    .map(|v| v as usize)
                    .collect()
            })
            .unwrap_or_default()
    } else {
        (0..nodes.len()).collect()
    };

    let identity = identity_mat4();
    let mut visiting = Vec::new();
    for &r in &scene_roots {
        walk_node(&ctx, nodes, r, identity, &mut primitives, &mut visiting)?;
    }

    Ok(GlbSnippet {
        primitives,
        version,
        generator,
    })
}

/// 三个数组的只读视图，避免把 `&Value` 传得到处都是。
struct Ctx<'a> {
    buffers: &'a [Vec<u8>],
    views: &'a [Value],
    accessors: &'a [Value],
    meshes: &'a [Value],
    /// `materials` 数组。空数组与缺失等价——两者都表示「没有材质」。
    materials: &'a [Value],
}

/// 解析 `materials[index]`，只取 `baseColorFactor` 与 `doubleSided`。
///
/// 缺失字段一律按 glTF 默认值：`baseColorFactor` = 白，
/// `doubleSided` = false。**越界的下标不报错**——规范要求它合法，
/// 但导出器出错时会出现，此时退化为「无材质」比让整个 tile 失败好。
fn parse_material(materials: &[Value], index: usize) -> Option<GlbMaterial> {
    let m = materials.get(index)?;
    let mut color = GlbMaterial::DEFAULT_BASE_COLOR;
    if let Some(f) = m
        .get("pbrMetallicRoughness")
        .and_then(|p| p.get("baseColorFactor"))
        .and_then(Value::as_array)
        && f.len() >= 3
    {
        // 规范要求 4 个分量；只给 3 个（部分导出器）时 alpha 按 1 处理。
        for (i, v) in f.iter().take(4).enumerate() {
            if let Some(x) = v.as_f64()
                && x.is_finite()
            {
                color[i] = x.clamp(0.0, 1.0) as f32;
            }
        }
        if f.len() == 3 {
            color[3] = 1.0;
        }
    }
    Some(GlbMaterial {
        base_color: color,
        double_sided: m
            .get("doubleSided")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        index,
    })
}

fn walk_node(
    ctx: &Ctx<'_>,
    nodes: &[Value],
    index: usize,
    parent: [f64; 16],
    out: &mut Vec<GlbPrimitive>,
    visiting: &mut Vec<usize>,
) -> Result<(), FormatError> {
    if visiting.contains(&index) {
        // 节点图有环：glTF 规范要求是树，但导出器出错时会出现自引用，
        // 递归会栈溢出。明确拒绝比崩溃好。
        return Err(FormatError::Malformed(format!("节点 {index} 存在循环引用")));
    }
    let node = nodes
        .get(index)
        .ok_or_else(|| FormatError::Malformed(format!("节点 {index} 不存在")))?;

    let local = node_local_matrix(node)?;
    let world = mat4_mul(parent, local);

    if let Some(mi) = node.get("mesh").and_then(Value::as_u64) {
        let mi = mi as usize;
        let mesh = ctx
            .meshes
            .get(mi)
            .ok_or_else(|| FormatError::Malformed(format!("mesh {mi} 不存在")))?;
        let prims = mesh
            .get("primitives")
            .and_then(Value::as_array)
            .ok_or_else(|| FormatError::Malformed(format!("mesh {mi} 缺少 primitives")))?;
        for (pi, prim) in prims.iter().enumerate() {
            if let Some(mesh) = build_primitive(ctx, prim)? {
                // `material` 是 primitive 级别的字段（同一 mesh 的不同
                // primitive 可以有不同材质，例如车身与车窗）。
                let material = prim
                    .get("material")
                    .and_then(Value::as_u64)
                    .and_then(|i| parse_material(ctx.materials, i as usize));
                out.push(GlbPrimitive {
                    mesh,
                    world,
                    primitive_index: pi,
                    mesh_index: mi,
                    material,
                });
            }
        }
    }

    visiting.push(index);
    if let Some(children) = node.get("children").and_then(Value::as_array) {
        for c in children {
            let ci = c
                .as_u64()
                .ok_or_else(|| FormatError::Malformed("children 含非整数".into()))?
                as usize;
            walk_node(ctx, nodes, ci, world, out, visiting)?;
        }
    }
    visiting.pop();
    Ok(())
}

/// 节点的局部矩阵：优先 `matrix`，否则 `translation`/`rotation`/`scale`（TRS）。
fn node_local_matrix(node: &Value) -> Result<[f64; 16], FormatError> {
    if let Some(m) = node.get("matrix") {
        let arr = m
            .as_array()
            .ok_or_else(|| FormatError::Malformed("node.matrix 不是数组".into()))?;
        if arr.len() != 16 {
            return Err(FormatError::Malformed(format!(
                "node.matrix 必须是 16 个数，实际 {}",
                arr.len()
            )));
        }
        let mut out = [0.0; 16];
        for (i, v) in arr.iter().enumerate() {
            out[i] = v
                .as_f64()
                .ok_or_else(|| FormatError::Malformed("node.matrix 含非数字".into()))?;
            if !out[i].is_finite() {
                return Err(FormatError::Malformed("node.matrix 含非有限数".into()));
            }
        }
        return Ok(out);
    }

    let t = read_vec3(node.get("translation"), [0.0, 0.0, 0.0])?;
    // glTF 的四元数是 (x, y, z, w)。
    let q = read_vec4(node.get("rotation"), [0.0, 0.0, 0.0, 1.0])?;
    let s = read_vec3(node.get("scale"), [1.0, 1.0, 1.0])?;
    Ok(trs_matrix(t, q, s))
}

fn read_vec3(v: Option<&Value>, default: [f64; 3]) -> Result<[f64; 3], FormatError> {
    let Some(v) = v else {
        return Ok(default);
    };
    let a = v
        .as_array()
        .ok_or_else(|| FormatError::Malformed("期望 3 元数组".into()))?;
    if a.len() != 3 {
        return Err(FormatError::Malformed(format!(
            "期望 3 元数组，实际 {}",
            a.len()
        )));
    }
    let mut out = [0.0; 3];
    for (i, x) in a.iter().enumerate() {
        out[i] = x
            .as_f64()
            .ok_or_else(|| FormatError::Malformed("数组含非数字".into()))?;
        if !out[i].is_finite() {
            return Err(FormatError::Malformed("数组含非有限数".into()));
        }
    }
    Ok(out)
}

fn read_vec4(v: Option<&Value>, default: [f64; 4]) -> Result<[f64; 4], FormatError> {
    let Some(v) = v else {
        return Ok(default);
    };
    let a = v
        .as_array()
        .ok_or_else(|| FormatError::Malformed("期望 4 元数组".into()))?;
    if a.len() != 4 {
        return Err(FormatError::Malformed(format!(
            "期望 4 元数组，实际 {}",
            a.len()
        )));
    }
    let mut out = [0.0; 4];
    for (i, x) in a.iter().enumerate() {
        out[i] = x
            .as_f64()
            .ok_or_else(|| FormatError::Malformed("数组含非数字".into()))?;
        if !out[i].is_finite() {
            return Err(FormatError::Malformed("数组含非有限数".into()));
        }
    }
    Ok(out)
}

/// 列主序 T·R·S。
fn trs_matrix(t: [f64; 3], q: [f64; 4], s: [f64; 3]) -> [f64; 16] {
    // 四元数先归一化：导出器给的未归一化四元数会让模型轻微缩放。
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    let (x, y, z, w) = if n > 1e-12 {
        (q[0] / n, q[1] / n, q[2] / n, q[3] / n)
    } else {
        (0.0, 0.0, 0.0, 1.0)
    };
    let (x2, y2, z2) = (x + x, y + y, z + z);
    let (xx, xy, xz) = (x * x2, x * y2, x * z2);
    let (yy, yz, zz) = (y * y2, y * z2, z * z2);
    let (wx, wy, wz) = (w * x2, w * y2, w * z2);
    [
        (1.0 - (yy + zz)) * s[0],
        (xy + wz) * s[0],
        (xz - wy) * s[0],
        0.0,
        (xy - wz) * s[1],
        (1.0 - (xx + zz)) * s[1],
        (yz + wx) * s[1],
        0.0,
        (xz + wy) * s[2],
        (yz - wx) * s[2],
        (1.0 - (xx + yy)) * s[2],
        0.0,
        t[0],
        t[1],
        t[2],
        1.0,
    ]
}

fn identity_mat4() -> [f64; 16] {
    let mut m = [0.0; 16];
    m[0] = 1.0;
    m[5] = 1.0;
    m[10] = 1.0;
    m[15] = 1.0;
    m
}

/// 列主序相乘 `a · b`。
pub fn mat4_mul(a: [f64; 16], b: [f64; 16]) -> [f64; 16] {
    let mut out = [0.0; 16];
    for col in 0..4 {
        for row in 0..4 {
            let mut sum = 0.0;
            for k in 0..4 {
                sum += a[k * 4 + row] * b[col * 4 + k];
            }
            out[col * 4 + row] = sum;
        }
    }
    out
}

/// 读 buffer：GLB 的 BIN 块对应 `buffer[0]`（无 uri），其余必须是 data URI。
///
/// 外部 `.bin` 文件**不支持**：本项目所有解析都是单文件、无网络、无文件系统，
/// 遇到外部引用直接报 [`FormatError::MissingResource`]，让调用方明确知道。
fn load_buffers(root: &Value, bin: &[u8]) -> Result<Vec<Vec<u8>>, FormatError> {
    let Some(list) = root.get("buffers").and_then(Value::as_array) else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(list.len());
    for (i, b) in list.iter().enumerate() {
        let uri = b.get("uri").and_then(Value::as_str);
        let declared = b.get("byteLength").and_then(Value::as_u64).unwrap_or(0) as usize;
        match uri {
            None => {
                // 无 uri = GLB 的 BIN 块（只允许 buffer 0）。
                if i != 0 {
                    return Err(FormatError::Malformed(format!(
                        "buffer {i} 无 uri，只有 buffer 0 可以引用 GLB 的 BIN 块"
                    )));
                }
                if bin.is_empty() {
                    return Err(FormatError::Malformed(
                        "glTF 引用 BIN 块但 GLB 里没有 BIN chunk".into(),
                    ));
                }
                if declared > bin.len() {
                    return Err(FormatError::Malformed(format!(
                        "buffer 0 声明 {declared} 字节，BIN 块只有 {}",
                        bin.len()
                    )));
                }
                out.push(bin[..declared].to_vec());
            }
            Some(u) if u.starts_with("data:") => {
                let data = decode_data_uri(u)?;
                if declared > data.len() {
                    return Err(FormatError::Malformed(format!(
                        "buffer {i} 声明 {declared} 字节，data URI 只有 {}",
                        data.len()
                    )));
                }
                out.push(data);
            }
            Some(other) => {
                return Err(FormatError::MissingResource(format!(
                    "外部 buffer 引用不支持：{}",
                    truncate(other)
                )));
            }
        }
    }
    Ok(out)
}

fn truncate(s: &str) -> String {
    s.chars().take(48).collect()
}

/// 解 `data:...;base64,XXXX`。只支持 base64，不支持百分号编码。
fn decode_data_uri(uri: &str) -> Result<Vec<u8>, FormatError> {
    let comma = uri
        .find(',')
        .ok_or_else(|| FormatError::Malformed("data URI 缺少逗号".into()))?;
    let header = &uri[..comma];
    let payload = &uri[comma + 1..];
    if !header.ends_with(";base64") {
        return Err(FormatError::UnsupportedExtension(
            "只支持 base64 编码的 data URI".into(),
        ));
    }
    decode_base64(payload)
}

/// 标准 base64 解码（含 `=` 填充，忽略空白字符）。
///
/// 自己写而不是加依赖：glTF 只在「无 BIN 块的 .gltf」里用到它，
/// 一份 30 行的解码器比多一个 crate 更适合这个项目的依赖策略。
fn decode_base64(s: &str) -> Result<Vec<u8>, FormatError> {
    let mut out = Vec::with_capacity(s.len() * 3 / 4);
    let mut buf: u32 = 0;
    let mut bits = 0u32;
    for c in s.bytes() {
        let v = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' => break,
            b' ' | b'\n' | b'\r' | b'\t' => continue,
            other => {
                return Err(FormatError::Malformed(format!(
                    "base64 非法字符 0x{other:02X}"
                )));
            }
        };
        buf = (buf << 6) | u32::from(v);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((buf >> bits) as u8);
        }
    }
    Ok(out)
}

/// 读一个 accessor。
///
/// `data` 已经切片到「bufferView 覆盖的字节」，`offset` 是 accessor 自己的
/// `byteOffset`（相对 bufferView 起点）。这样越界检查只需一次。
struct ReadAccessor<'a> {
    data: &'a [u8],
    offset: usize,
    stride: usize,
    count: usize,
    kind: CompKind,
    comps: usize,
    normalized: bool,
}

/// 组件类型。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CompKind {
    I8,
    U8,
    I16,
    U16,
    U32,
    F32,
}

impl CompKind {
    fn size(self) -> usize {
        match self {
            Self::I8 | Self::U8 => 1,
            Self::I16 | Self::U16 => 2,
            Self::U32 | Self::F32 => 4,
        }
    }

    fn from_code(code: u64) -> Result<Self, FormatError> {
        match code {
            5120 => Ok(Self::I8),
            5121 => Ok(Self::U8),
            5122 => Ok(Self::I16),
            5123 => Ok(Self::U16),
            5125 => Ok(Self::U32),
            5126 => Ok(Self::F32),
            other => Err(FormatError::Malformed(format!(
                "未知 componentType {other}"
            ))),
        }
    }

    /// 归一化：`normalized: true` 时把整数映射回 [0,1] 或 [-1,1]。
    ///
    /// 漏掉这一步的典型症状是「法线长度远大于 1、光照全糊」或
    /// 「UV 全部落在 [0,255] 导致纹理重复 255 次」。
    fn normalize(self, raw: f64) -> f64 {
        match self {
            Self::I8 => (raw / 127.0).max(-1.0),
            Self::U8 => raw / 255.0,
            Self::I16 => (raw / 32767.0).max(-1.0),
            Self::U16 => raw / 65535.0,
            Self::U32 | Self::F32 => raw,
        }
    }
}

/// `type` 字段的分量数。
fn component_count(kind: &str) -> Result<usize, FormatError> {
    match kind {
        "SCALAR" => Ok(1),
        "VEC2" => Ok(2),
        "VEC3" => Ok(3),
        "VEC4" => Ok(4),
        "MAT2" => Ok(4),
        "MAT3" => Ok(9),
        "MAT4" => Ok(16),
        other => Err(FormatError::Malformed(format!(
            "未知 accessor type {other}"
        ))),
    }
}

fn open_accessor<'a>(ctx: &'a Ctx<'a>, index: usize) -> Result<ReadAccessor<'a>, FormatError> {
    let acc = ctx
        .accessors
        .get(index)
        .ok_or_else(|| FormatError::Malformed(format!("accessor {index} 不存在")))?;
    let count =
        acc.get("count")
            .and_then(Value::as_u64)
            .ok_or_else(|| FormatError::Malformed("accessor 缺少 count".into()))? as usize;
    let kind = CompKind::from_code(
        acc.get("componentType")
            .and_then(Value::as_u64)
            .ok_or_else(|| FormatError::Malformed("accessor 缺少 componentType".into()))?,
    )?;
    let comps = component_count(
        acc.get("type")
            .and_then(Value::as_str)
            .ok_or_else(|| FormatError::Malformed("accessor 缺少 type".into()))?,
    )?;
    let normalized = acc
        .get("normalized")
        .and_then(Value::as_bool)
        .unwrap_or(false);

    let Some(vi) = acc.get("bufferView").and_then(Value::as_u64) else {
        // 无 bufferView（配合 sparse 使用）：本项目不支持 sparse，
        // 明确拒绝而不是返回全零——全零顶点会让模型塌成一个点，更难查。
        return Err(FormatError::UnsupportedExtension(format!(
            "accessor {index} 无 bufferView（sparse accessor 不支持）"
        )));
    };
    let view = ctx
        .views
        .get(vi as usize)
        .ok_or_else(|| FormatError::Malformed(format!("bufferView {vi} 不存在")))?;
    let bi = view
        .get("buffer")
        .and_then(Value::as_u64)
        .ok_or_else(|| FormatError::Malformed("bufferView 缺少 buffer".into()))?
        as usize;
    let buf = ctx
        .buffers
        .get(bi)
        .ok_or_else(|| FormatError::Malformed(format!("buffer {bi} 未加载")))?;
    let vo = view.get("byteOffset").and_then(Value::as_u64).unwrap_or(0) as usize;
    let vl = view
        .get("byteLength")
        .and_then(Value::as_u64)
        .ok_or_else(|| FormatError::Malformed("bufferView 缺少 byteLength".into()))?
        as usize;
    if vo.saturating_add(vl) > buf.len() {
        return Err(FormatError::Malformed(format!(
            "bufferView {vi} 越界：{vo}+{vl} > {}",
            buf.len()
        )));
    }
    let data = &buf[vo..vo + vl];

    let elem = kind.size() * comps;
    let stride = view
        .get("byteStride")
        .and_then(Value::as_u64)
        .map(|v| v as usize)
        .unwrap_or(elem);
    if stride < elem {
        return Err(FormatError::Malformed(format!(
            "accessor {index} 的 byteStride {stride} 小于元素大小 {elem}"
        )));
    }
    let offset = acc.get("byteOffset").and_then(Value::as_u64).unwrap_or(0) as usize;
    if count > 0 {
        let need = offset
            .checked_add(stride.saturating_mul(count - 1))
            .and_then(|v| v.checked_add(elem))
            .ok_or_else(|| FormatError::Malformed("accessor 偏移溢出".into()))?;
        if need > data.len() {
            return Err(FormatError::Malformed(format!(
                "accessor {index} 越界：需要 {need} 字节，bufferView 只有 {}",
                data.len()
            )));
        }
    }
    Ok(ReadAccessor {
        data,
        offset,
        stride,
        count,
        kind,
        comps,
        normalized,
    })
}

impl ReadAccessor<'_> {
    /// 读第 `i` 个元素的分量（已归一化）。
    fn raw_components(&self, i: usize) -> Result<Vec<f64>, FormatError> {
        if i >= self.count {
            return Err(FormatError::Malformed(format!(
                "读取 accessor 元素 {i} 越界（count = {}）",
                self.count
            )));
        }
        let base = self.offset + i * self.stride;
        let mut out = Vec::with_capacity(self.comps);
        for c in 0..self.comps {
            let p = base + c * self.kind.size();
            let b = self
                .data
                .get(p..p + self.kind.size())
                .ok_or_else(|| FormatError::Malformed("accessor 读取越界".into()))?;
            let raw = match self.kind {
                CompKind::I8 => f64::from(b[0] as i8),
                CompKind::U8 => f64::from(b[0]),
                CompKind::I16 => f64::from(i16::from_le_bytes([b[0], b[1]])),
                CompKind::U16 => f64::from(u16::from_le_bytes([b[0], b[1]])),
                CompKind::U32 => f64::from(u32::from_le_bytes([b[0], b[1], b[2], b[3]])),
                CompKind::F32 => f64::from(f32::from_le_bytes([b[0], b[1], b[2], b[3]])),
            };
            out.push(if self.normalized {
                self.kind.normalize(raw)
            } else {
                raw
            });
        }
        Ok(out)
    }
}

/// 构造一个 primitive 的 `Mesh`。
///
/// 模式只支持 `TRIANGLES`（4）：线/点属于「不是实体表面」的资产，
/// 本项目当前管线只有三角形绘制。遇到其它模式跳过该 primitive 而不是失败，
/// 让一个较大的 b3dm 里混着的线框装饰不至于让整块掉线。
fn build_primitive(ctx: &Ctx<'_>, prim: &Value) -> Result<Option<Mesh>, FormatError> {
    let mode = prim.get("mode").and_then(Value::as_u64).unwrap_or(4);
    if mode != 4 {
        return Ok(None);
    }
    let attrs = prim
        .get("attributes")
        .ok_or_else(|| FormatError::Malformed("primitive 缺少 attributes".into()))?;
    let Some(pos_idx) = attrs.get("POSITION").and_then(Value::as_u64) else {
        // 规范要求 POSITION 必有；缺失时跳过而不是报错（可能是扩展几何）。
        return Ok(None);
    };
    let positions = read_vec3_accessor(ctx, pos_idx as usize)?;
    let count = positions.len();
    if count == 0 {
        return Ok(None);
    }

    let normals = match attrs.get("NORMAL").and_then(Value::as_u64) {
        Some(i) => {
            let n = read_vec3_accessor(ctx, i as usize)?;
            if n.len() == count { Some(n) } else { None }
        }
        None => None,
    };
    let uvs = match attrs.get("TEXCOORD_0").and_then(Value::as_u64) {
        Some(i) => {
            let u = read_vec2_accessor(ctx, i as usize)?;
            if u.len() == count { Some(u) } else { None }
        }
        None => None,
    };

    // 法线缺失时由三角形几何算：没有法线的模型在光照下会全黑，
    // 而 glTF 允许省略 NORMAL（实现应自己计算）。
    let normals = normals.unwrap_or_else(|| compute_normals(&positions, prim, ctx));

    let mut vertices = Vec::with_capacity(count);
    for i in 0..count {
        let p = positions[i];
        let n = normals.get(i).copied().unwrap_or([0.0, 1.0, 0.0]);
        let uv = uvs.as_ref().map(|u| u[i]).unwrap_or([0.0, 0.0]);
        vertices.push(Vertex::new(
            [p[0] as f32, p[1] as f32, p[2] as f32],
            [n[0] as f32, n[1] as f32, n[2] as f32],
            [uv[0] as f32, uv[1] as f32],
        ));
    }

    let indices = match prim.get("indices").and_then(Value::as_u64) {
        Some(i) => read_indices(ctx, i as usize)?,
        None => {
            if !count.is_multiple_of(3) {
                return Err(FormatError::Malformed(format!(
                    "无索引 primitive 的顶点数 {count} 不是 3 的倍数"
                )));
            }
            (0..count as u32).collect()
        }
    };

    let mesh = Mesh { vertices, indices };
    mesh.validate()?;
    Ok(Some(mesh))
}

fn read_vec3_accessor(ctx: &Ctx<'_>, index: usize) -> Result<Vec<[f64; 3]>, FormatError> {
    let acc = open_accessor(ctx, index)?;
    let mut out = Vec::with_capacity(acc.count);
    for i in 0..acc.count {
        let c = acc.raw_components(i)?;
        if c.len() < 3 {
            return Err(FormatError::Malformed(format!(
                "accessor {index} 需要 VEC3，实际 {} 个分量",
                c.len()
            )));
        }
        out.push([c[0], c[1], c[2]]);
    }
    Ok(out)
}

fn read_vec2_accessor(ctx: &Ctx<'_>, index: usize) -> Result<Vec<[f64; 2]>, FormatError> {
    let acc = open_accessor(ctx, index)?;
    let mut out = Vec::with_capacity(acc.count);
    for i in 0..acc.count {
        let c = acc.raw_components(i)?;
        if c.len() < 2 {
            return Err(FormatError::Malformed(format!(
                "accessor {index} 需要 VEC2，实际 {} 个分量",
                c.len()
            )));
        }
        out.push([c[0], c[1]]);
    }
    Ok(out)
}

fn read_indices(ctx: &Ctx<'_>, index: usize) -> Result<Vec<u32>, FormatError> {
    let acc = open_accessor(ctx, index)?;
    match acc.kind {
        CompKind::U8 | CompKind::U16 | CompKind::U32 => {}
        other => {
            return Err(FormatError::Malformed(format!(
                "索引 componentType 非法：{other:?}（只允许 u8/u16/u32）"
            )));
        }
    }
    let mut out = Vec::with_capacity(acc.count);
    for i in 0..acc.count {
        let c = acc.raw_components(i)?;
        let v = c.first().copied().unwrap_or(0.0);
        if v < 0.0 || v > f64::from(u32::MAX) {
            return Err(FormatError::Malformed("索引值越界".into()));
        }
        out.push(v as u32);
    }
    Ok(out)
}

/// 由三角形几何计算面法线并累加到顶点（面积加权）。
fn compute_normals(positions: &[[f64; 3]], prim: &Value, ctx: &Ctx<'_>) -> Vec<[f64; 3]> {
    let mut acc = vec![[0.0f64; 3]; positions.len()];
    let indices: Vec<u32> = match prim.get("indices").and_then(Value::as_u64) {
        Some(i) => read_indices(ctx, i as usize).unwrap_or_default(),
        None => (0..positions.len() as u32).collect(),
    };
    for tri in indices.as_chunks::<3>().0 {
        let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if a >= positions.len() || b >= positions.len() || c >= positions.len() {
            continue;
        }
        let e1 = sub3(positions[b], positions[a]);
        let e2 = sub3(positions[c], positions[a]);
        // 不归一化 = 面积加权，大三角形贡献更大，更接近导出器的意图。
        let n = cross3(e1, e2);
        for &i in &[a, b, c] {
            for k in 0..3 {
                acc[i][k] += n[k];
            }
        }
    }
    acc.into_iter()
        .map(|n| {
            let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            if len > 1e-12 {
                [n[0] / len, n[1] / len, n[2] / len]
            } else {
                // 退化三角形（零面积）：给一个朝上的方向，避免 NaN。
                [0.0, 0.0, 1.0]
            }
        })
        .collect()
}

fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 把 JSON 与二进制打包成 GLB。
    fn build_glb(json: &str, bin: &[u8]) -> Vec<u8> {
        let mut json_bytes = json.as_bytes().to_vec();
        while !json_bytes.len().is_multiple_of(4) {
            json_bytes.push(b' ');
        }
        let mut bin_bytes = bin.to_vec();
        while !bin_bytes.len().is_multiple_of(4) {
            bin_bytes.push(0);
        }
        let total = 12
            + 8
            + json_bytes.len()
            + if bin_bytes.is_empty() {
                0
            } else {
                8 + bin_bytes.len()
            };
        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(&GLB_MAGIC.to_le_bytes());
        out.extend_from_slice(&GLB_VERSION.to_le_bytes());
        out.extend_from_slice(&(total as u32).to_le_bytes());
        out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(&CHUNK_JSON.to_le_bytes());
        out.extend_from_slice(&json_bytes);
        if !bin_bytes.is_empty() {
            out.extend_from_slice(&(bin_bytes.len() as u32).to_le_bytes());
            out.extend_from_slice(&CHUNK_BIN.to_le_bytes());
            out.extend_from_slice(&bin_bytes);
        }
        out
    }

    /// 一个三角形的 glTF：3 个 f32 顶点 + 3 个 u16 索引。
    fn triangle_gltf() -> String {
        r#"{
          "asset": { "version": "2.0", "generator": "unit-test" },
          "scene": 0,
          "scenes": [{ "nodes": [0] }],
          "nodes": [{ "mesh": 0 }],
          "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0, "NORMAL": 1 }, "indices": 2, "mode": 4 }] }],
          "accessors": [
            { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0,0,0], "max": [1,1,0] },
            { "bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3" },
            { "bufferView": 2, "componentType": 5123, "count": 3, "type": "SCALAR" }
          ],
          "bufferViews": [
            { "buffer": 0, "byteOffset": 0, "byteLength": 36 },
            { "buffer": 0, "byteOffset": 36, "byteLength": 36 },
            { "buffer": 0, "byteOffset": 72, "byteLength": 6 }
          ],
          "buffers": [{ "byteLength": 78 }]
        }"#
        .to_owned()
    }

    fn triangle_bin() -> Vec<u8> {
        let mut bin = Vec::new();
        // 三个顶点 (0,0,0) (1,0,0) (0,1,0)
        for v in [[0.0f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]] {
            for c in v {
                bin.extend_from_slice(&c.to_le_bytes());
            }
        }
        // 三个法线 (0,0,1)
        for _ in 0..3 {
            for c in [0.0f32, 0.0, 1.0] {
                bin.extend_from_slice(&c.to_le_bytes());
            }
        }
        // 索引 0,1,2 (u16)
        for i in [0u16, 1, 2] {
            bin.extend_from_slice(&i.to_le_bytes());
        }
        bin
    }

    #[test]
    fn 解析最小三角形glb() {
        let glb = build_glb(&triangle_gltf(), &triangle_bin());
        let s = parse_glb(&glb).unwrap();
        assert_eq!(s.version, "2.0");
        assert_eq!(s.generator.as_deref(), Some("unit-test"));
        assert_eq!(s.primitives.len(), 1);
        let p = &s.primitives[0];
        assert_eq!(p.mesh.vertex_count(), 3);
        assert_eq!(p.mesh.triangle_count(), 1);
        assert_eq!(p.mesh.indices, vec![0, 1, 2]);
        assert_eq!(p.mesh.vertices[1].position, [1.0, 0.0, 0.0]);
        assert_eq!(p.mesh.vertices[0].normal, [0.0, 0.0, 1.0]);
        // 世界矩阵为单位阵
        assert_eq!(p.world, identity_mat4());
        assert_eq!(s.triangle_count(), 1);
    }

    #[test]
    fn 魔数与版本错误被拒绝() {
        let mut glb = build_glb(&triangle_gltf(), &triangle_bin());
        glb[0] = 0;
        assert!(parse_glb(&glb).is_err(), "魔数错误应拒绝");

        let mut glb = build_glb(&triangle_gltf(), &triangle_bin());
        glb[4] = 1; // version = 1
        let err = parse_glb(&glb).unwrap_err();
        assert!(err.to_string().contains("版本"), "{err}");

        assert!(parse_glb(&[]).is_err());
        assert!(parse_glb(&[0u8; 4]).is_err());
    }

    #[test]
    fn 声明长度超过实际被拒绝() {
        let mut glb = build_glb(&triangle_gltf(), &triangle_bin());
        let len = glb.len() as u32;
        glb[8..12].copy_from_slice(&(len + 100).to_le_bytes());
        let err = parse_glb(&glb).unwrap_err();
        assert!(err.to_string().contains("超过实际"), "{err}");
    }

    #[test]
    fn 缺少json块被拒绝() {
        // 只有 BIN 块
        let bin = triangle_bin();
        let mut out = Vec::new();
        let total = 12 + 8 + bin.len();
        out.extend_from_slice(&GLB_MAGIC.to_le_bytes());
        out.extend_from_slice(&GLB_VERSION.to_le_bytes());
        out.extend_from_slice(&(total as u32).to_le_bytes());
        out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        out.extend_from_slice(&CHUNK_BIN.to_le_bytes());
        out.extend_from_slice(&bin);
        let err = parse_glb(&out).unwrap_err();
        assert!(err.to_string().contains("缺少 JSON"), "{err}");
    }

    #[test]
    fn 没有索引时自动生成且顶点数须为三的倍数() {
        let json = r#"{
          "asset": { "version": "2.0" },
          "nodes": [{ "mesh": 0 }],
          "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 } }] }],
          "accessors": [{ "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" }],
          "bufferViews": [{ "buffer": 0, "byteLength": 36 }],
          "buffers": [{ "byteLength": 36 }]
        }"#;
        let mut bin = Vec::new();
        for v in [[0.0f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]] {
            for c in v {
                bin.extend_from_slice(&c.to_le_bytes());
            }
        }
        let s = parse_glb(&build_glb(json, &bin)).unwrap();
        assert_eq!(s.primitives[0].mesh.indices, vec![0, 1, 2]);
        // 缺 NORMAL 时应由几何算出 (0,0,1)
        let n = s.primitives[0].mesh.vertices[0].normal;
        assert!((n[2] - 1.0).abs() < 1e-6, "法线应朝 +Z，实际 {n:?}");

        // 4 个顶点无索引 → 应报「不是 3 的倍数」。
        // 注意 bufferView/buffer 的 byteLength 也要同步放大，否则会先在
        // 越界检查处报错，测不到想测的分支。
        let json4 = json
            .replace("\"count\": 3", "\"count\": 4")
            .replace("\"byteLength\": 36", "\"byteLength\": 48");
        let mut bin4 = bin.clone();
        for _ in 0..3 {
            bin4.extend_from_slice(&0.0f32.to_le_bytes());
        }
        let err = parse_glb(&build_glb(&json4, &bin4)).unwrap_err();
        assert!(err.to_string().contains("3 的倍数"), "{err}");
    }

    #[test]
    fn trs与matrix节点变换逐级相乘() {
        // 父节点平移 (10,0,0)，子节点平移 (0,5,0) 并旋转 90° 绕 Z 轴
        let json = r#"{
          "asset": { "version": "2.0" },
          "scenes": [{ "nodes": [0] }],
          "nodes": [
            { "translation": [10, 0, 0], "children": [1] },
            { "translation": [0, 5, 0], "rotation": [0, 0, 0.7071067811865476, 0.7071067811865476],
              "mesh": 0 }
          ],
          "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 } }] }],
          "accessors": [{ "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" }],
          "bufferViews": [{ "buffer": 0, "byteLength": 36 }],
          "buffers": [{ "byteLength": 36 }]
        }"#;
        let mut bin = Vec::new();
        for v in [[1.0f32, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]] {
            for c in v {
                bin.extend_from_slice(&c.to_le_bytes());
            }
        }
        let s = parse_glb(&build_glb(json, &bin)).unwrap();
        let w = s.primitives[0].world;
        // 局部点 (1,0,0) 先被 90° 旋转 → (0,1,0)，再平移 (0,5,0) → (0,6,0)，
        // 最后父节点平移 (10,0,0) → (10,6,0)。
        let x = w[0] * 1.0 + w[4] * 0.0 + w[8] * 0.0 + w[12];
        let y = w[1] * 1.0 + w[5] * 0.0 + w[9] * 0.0 + w[13];
        assert!((x - 10.0).abs() < 1e-6, "x = {x}");
        assert!((y - 6.0).abs() < 1e-6, "y = {y}");
    }

    #[test]
    fn matrix字段优先于trs() {
        let json = r#"{
          "asset": { "version": "2.0" },
          "nodes": [{ "matrix": [2,0,0,0, 0,2,0,0, 0,0,2,0, 7,8,9,1],
                      "translation": [100, 100, 100], "mesh": 0 }],
          "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 } }] }],
          "accessors": [{ "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" }],
          "bufferViews": [{ "buffer": 0, "byteLength": 36 }],
          "buffers": [{ "byteLength": 36 }]
        }"#;
        let bin = vec![0u8; 36];
        let s = parse_glb(&build_glb(json, &bin)).unwrap();
        let w = s.primitives[0].world;
        assert_eq!(w[0], 2.0, "应使用 matrix 的缩放");
        assert_eq!(w[12], 7.0, "应使用 matrix 的平移，忽略 translation");
    }

    #[test]
    fn 节点循环引用被拒绝且不栈溢出() {
        let json = r#"{
          "asset": { "version": "2.0" },
          "scenes": [{ "nodes": [0] }],
          "nodes": [
            { "children": [1] },
            { "children": [0] }
          ]
        }"#;
        let err = parse_glb(&build_glb(json, &[])).unwrap_err();
        assert!(err.to_string().contains("循环"), "{err}");
    }

    #[test]
    fn 归一化整数属性映射到单位区间() {
        // u8 归一化法线：(0,0,255) → (0,0,1)；不归一化会得到 255
        let json = r#"{
          "asset": { "version": "2.0" },
          "nodes": [{ "mesh": 0 }],
          "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0, "NORMAL": 1 } }] }],
          "accessors": [
            { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" },
            { "bufferView": 1, "componentType": 5121, "count": 3, "type": "VEC3", "normalized": true }
          ],
          "bufferViews": [
            { "buffer": 0, "byteLength": 36 },
            { "buffer": 0, "byteOffset": 36, "byteLength": 9 }
          ],
          "buffers": [{ "byteLength": 45 }]
        }"#;
        let mut bin = vec![0u8; 36];
        for _ in 0..3 {
            bin.extend_from_slice(&[0u8, 0, 255]);
        }
        let s = parse_glb(&build_glb(json, &bin)).unwrap();
        let n = s.primitives[0].mesh.vertices[0].normal;
        assert!((n[2] - 1.0).abs() < 1e-6, "归一化后应为 1，实际 {n:?}");
    }

    #[test]
    fn 交错缓冲按stride读取() {
        // 每个顶点 20 字节：3f32 位置 + 2f32 填充，stride = 20
        let json = r#"{
          "asset": { "version": "2.0" },
          "nodes": [{ "mesh": 0 }],
          "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 } }] }],
          "accessors": [{ "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" }],
          "bufferViews": [{ "buffer": 0, "byteLength": 60, "byteStride": 20 }],
          "buffers": [{ "byteLength": 60 }]
        }"#;
        let mut bin = Vec::new();
        for i in 0..3u32 {
            for c in [i as f32, 0.0, 0.0] {
                bin.extend_from_slice(&c.to_le_bytes());
            }
            for c in [9.0f32, 9.0] {
                bin.extend_from_slice(&c.to_le_bytes()); // 填充
            }
        }
        let s = parse_glb(&build_glb(json, &bin)).unwrap();
        let v = &s.primitives[0].mesh.vertices;
        assert_eq!(v[0].position[0], 0.0);
        assert_eq!(v[1].position[0], 1.0);
        assert_eq!(v[2].position[0], 2.0, "填充值不应被读成坐标");
    }

    #[test]
    fn 越界accessor被拒绝() {
        let json = r#"{
          "asset": { "version": "2.0" },
          "nodes": [{ "mesh": 0 }],
          "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 } }] }],
          "accessors": [{ "bufferView": 0, "componentType": 5126, "count": 100, "type": "VEC3" }],
          "bufferViews": [{ "buffer": 0, "byteLength": 36 }],
          "buffers": [{ "byteLength": 36 }]
        }"#;
        let err = parse_glb(&build_glb(json, &[0u8; 36])).unwrap_err();
        assert!(err.to_string().contains("越界"), "{err}");

        // bufferView 超出 buffer：只放大 bufferViews 的 byteLength，
        // 让「buffer 声明 400 字节但只给了 36」不要先报错。
        let json2 = json.replace("\"count\": 100", "\"count\": 3").replace(
            "\"bufferViews\": [{ \"buffer\": 0, \"byteLength\": 36 }]",
            "\"bufferViews\": [{ \"buffer\": 0, \"byteLength\": 400 }]",
        );
        let err = parse_glb(&build_glb(&json2, &[0u8; 400])).unwrap_err();
        assert!(err.to_string().contains("bufferView"), "{err}");
    }

    #[test]
    fn 外部buffer与必需扩展被拒绝() {
        let json = r#"{
          "asset": { "version": "2.0" },
          "nodes": [{ "mesh": 0 }],
          "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 } }] }],
          "accessors": [{ "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" }],
          "bufferViews": [{ "buffer": 0, "byteLength": 36 }],
          "buffers": [{ "byteLength": 36, "uri": "mesh.bin" }]
        }"#;
        let err = parse_glb(&build_glb(json, &[0u8; 36])).unwrap_err();
        assert!(matches!(err, FormatError::MissingResource(_)), "{err}");

        let json2 = r#"{
          "asset": { "version": "2.0" },
          "extensionsRequired": ["KHR_draco_mesh_compression"],
          "nodes": []
        }"#;
        let err = parse_glb(&build_glb(json2, &[])).unwrap_err();
        assert!(matches!(err, FormatError::UnsupportedExtension(_)), "{err}");
    }

    #[test]
    fn data_uri缓冲可解析() {
        // 把三角形 bin 编成 base64 塞进 .gltf（无 BIN 块）
        let bin = triangle_bin();
        let b64 = base64_encode(&bin);
        let json = triangle_gltf().replace(
            r#""buffers": [{ "byteLength": 78 }]"#,
            &format!(r#""buffers": [{{ "byteLength": 78, "uri": "data:application/octet-stream;base64,{b64}" }}]"#),
        );
        let s = parse_glb(&build_glb(&json, &[])).unwrap();
        assert_eq!(s.primitives[0].mesh.triangle_count(), 1);
    }

    #[test]
    fn 非三角形模式被跳过而不是报错() {
        let json = r#"{
          "asset": { "version": "2.0" },
          "nodes": [{ "mesh": 0 }],
          "meshes": [{ "primitives": [
            { "attributes": { "POSITION": 0 }, "mode": 1 },
            { "attributes": { "POSITION": 0 }, "mode": 4 }
          ] }],
          "accessors": [{ "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" }],
          "bufferViews": [{ "buffer": 0, "byteLength": 36 }],
          "buffers": [{ "byteLength": 36 }]
        }"#;
        let s = parse_glb(&build_glb(json, &[0u8; 36])).unwrap();
        assert_eq!(s.primitives.len(), 1, "线的 primitive 应被跳过");
        assert_eq!(s.primitives[0].primitive_index, 1);
    }

    #[test]
    fn base64解码与标准实现一致() {
        for (input, expect) in [
            ("", ""),
            ("Zg==", "f"),
            ("Zm8=", "fo"),
            ("Zm9v", "foo"),
            ("Zm9vYmFy", "foobar"),
        ] {
            let got = decode_base64(input).unwrap();
            assert_eq!(got, expect.as_bytes(), "输入 {input}");
        }
        assert!(decode_base64("Zm9v!!!").is_err());
    }

    fn base64_encode(data: &[u8]) -> String {
        const T: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::new();
        for chunk in data.chunks(3) {
            let b = [
                chunk[0],
                *chunk.get(1).unwrap_or(&0),
                *chunk.get(2).unwrap_or(&0),
            ];
            let n = (u32::from(b[0]) << 16) | (u32::from(b[1]) << 8) | u32::from(b[2]);
            out.push(T[(n >> 18) as usize & 63] as char);
            out.push(T[(n >> 12) as usize & 63] as char);
            out.push(if chunk.len() > 1 {
                T[(n >> 6) as usize & 63] as char
            } else {
                '='
            });
            out.push(if chunk.len() > 2 {
                T[n as usize & 63] as char
            } else {
                '='
            });
        }
        out
    }

    #[test]
    fn 四元数归一化避免模型缩放() {
        // 未归一化四元数 (0,0,1,1)：归一化后是 90° 旋转，不归一化会放大 √2 倍
        let m = trs_matrix([0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0], [1.0, 1.0, 1.0]);
        // 正确 90° 旋转：(1,0,0) → (0,1,0)
        let x = m[0];
        let y = m[1];
        assert!((x * x + y * y - 1.0).abs() < 1e-9, "基向量长度应为 1");
        assert!(
            x.abs() < 1e-9 && (y - 1.0).abs() < 1e-9,
            "应是 90° 旋转，实际 ({x}, {y})"
        );
    }

    #[test]
    fn 多节点共享mesh各自独立变换() {
        let json = r#"{
          "asset": { "version": "2.0" },
          "scenes": [{ "nodes": [0, 1] }],
          "nodes": [
            { "translation": [0, 0, 0], "mesh": 0 },
            { "translation": [5, 0, 0], "mesh": 0 }
          ],
          "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 } }] }],
          "accessors": [{ "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" }],
          "bufferViews": [{ "buffer": 0, "byteLength": 36 }],
          "buffers": [{ "byteLength": 36 }]
        }"#;
        let s = parse_glb(&build_glb(json, &[0u8; 36])).unwrap();
        assert_eq!(s.primitives.len(), 2, "两个节点都应产出 primitive");
        assert_eq!(s.primitives[0].world[12], 0.0);
        assert_eq!(s.primitives[1].world[12], 5.0);
        // 共享的 mesh 数据相同
        assert_eq!(s.primitives[0].mesh.vertices, s.primitives[1].mesh.vertices);
    }

    // --- 材质 -------------------------------------------------------------

    /// 带 `materials` 的三角形：primitive 引用材质 0。
    fn triangle_with_material(material_json: &str) -> String {
        format!(
            r#"{{
              "asset": {{ "version": "2.0" }},
              "scene": 0,
              "scenes": [{{ "nodes": [0] }}],
              "nodes": [{{ "mesh": 0 }}],
              "materials": [{material_json}],
              "meshes": [{{ "primitives": [{{
                  "attributes": {{ "POSITION": 0 }},
                  "indices": 1,
                  "material": 0
              }}] }}],
              "accessors": [
                {{ "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" }},
                {{ "bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR" }}
              ],
              "bufferViews": [
                {{ "buffer": 0, "byteOffset": 0, "byteLength": 36 }},
                {{ "buffer": 0, "byteOffset": 36, "byteLength": 6 }}
              ],
              "buffers": [{{ "byteLength": 42 }}]
            }}"#
        )
    }

    fn triangle_bin_with_indices() -> Vec<u8> {
        let mut bin = Vec::new();
        for v in [[0.0f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]] {
            for c in v {
                bin.extend_from_slice(&c.to_le_bytes());
            }
        }
        for i in [0u16, 1, 2] {
            bin.extend_from_slice(&i.to_le_bytes());
        }
        bin
    }

    #[test]
    fn 解析基色因子() {
        let json = triangle_with_material(
            r#"{ "pbrMetallicRoughness": { "baseColorFactor": [0.8, 0.2, 0.1, 1.0] } }"#,
        );
        let s = parse_glb(&build_glb(&json, &triangle_bin_with_indices())).unwrap();
        let m = s.primitives[0].material.expect("应解析出材质");
        assert_eq!(m.base_color, [0.8, 0.2, 0.1, 1.0]);
        assert_eq!(m.index, 0);
        assert!(!m.double_sided);
    }

    #[test]
    fn 没有材质时是白色而不是丢弃() {
        // 材质缺失 → `None`。调用方用 `DEFAULT_BASE_COLOR` 兜底，
        // 白色在乘法着色下等于「不改变本色」，与 glTF 默认值一致。
        let json = r#"{
          "asset": { "version": "2.0" },
          "scenes": [{ "nodes": [0] }],
          "nodes": [{ "mesh": 0 }],
          "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 } }] }],
          "accessors": [{ "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" }],
          "bufferViews": [{ "buffer": 0, "byteLength": 36 }],
          "buffers": [{ "byteLength": 36 }]
        }"#;
        let s = parse_glb(&build_glb(json, &[0u8; 36])).unwrap();
        assert!(s.primitives[0].material.is_none());
        assert_eq!(GlbMaterial::DEFAULT_BASE_COLOR, [1.0, 1.0, 1.0, 1.0]);
    }

    #[test]
    fn 材质缺基色字段时用白色默认() {
        // 有 materials 条目但没写 pbrMetallicRoughness：按规范 baseColorFactor
        // 默认 [1,1,1,1]，不能因此认为「没有材质」。
        let json = triangle_with_material(r#"{ "doubleSided": true }"#);
        let s = parse_glb(&build_glb(&json, &triangle_bin_with_indices())).unwrap();
        let m = s.primitives[0].material.expect("应解析出材质");
        assert_eq!(m.base_color, [1.0, 1.0, 1.0, 1.0]);
        assert!(m.double_sided);
    }

    #[test]
    fn 材质缺alpha分量时补1() {
        // 部分导出器只给 RGB 三个分量。alpha 必须补 1，否则模型全透明。
        let json = triangle_with_material(
            r#"{ "pbrMetallicRoughness": { "baseColorFactor": [0.3, 0.6, 0.9] } }"#,
        );
        let s = parse_glb(&build_glb(&json, &triangle_bin_with_indices())).unwrap();
        let m = s.primitives[0].material.expect("应解析出材质");
        assert_eq!(m.base_color, [0.3, 0.6, 0.9, 1.0]);
    }

    #[test]
    fn 越界材质下标退化为无材质而不是整体失败() {
        // 规范要求 material 下标合法，但导出器出错时会出现越界。
        // 让它退化成「无材质」比整个 tile 解析失败好得多。
        let json = r#"{
          "asset": { "version": "2.0" },
          "scenes": [{ "nodes": [0] }],
          "nodes": [{ "mesh": 0 }],
          "materials": [{ "pbrMetallicRoughness": { "baseColorFactor": [1, 0, 0, 1] } }],
          "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 }, "material": 7 }] }],
          "accessors": [{ "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" }],
          "bufferViews": [{ "buffer": 0, "byteLength": 36 }],
          "buffers": [{ "byteLength": 36 }]
        }"#;
        let s = parse_glb(&build_glb(json, &[0u8; 36])).unwrap();
        assert_eq!(s.primitives.len(), 1, "越界材质不该让 primitive 丢失");
        assert!(s.primitives[0].material.is_none());
    }

    #[test]
    fn 同一mesh的不同primitive可以有自己的材质() {
        // glTF 允许一个 mesh 的多个 primitive 各引用不同材质
        // （典型例子：车身与车窗）。不能按 mesh 缓存材质。
        let json = r#"{
          "asset": { "version": "2.0" },
          "scenes": [{ "nodes": [0] }],
          "nodes": [{ "mesh": 0 }],
          "materials": [
            { "pbrMetallicRoughness": { "baseColorFactor": [1, 0, 0, 1] } },
            { "pbrMetallicRoughness": { "baseColorFactor": [0, 0, 1, 1] } }
          ],
          "meshes": [{ "primitives": [
            { "attributes": { "POSITION": 0 }, "material": 0 },
            { "attributes": { "POSITION": 0 }, "material": 1 }
          ] }],
          "accessors": [{ "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" }],
          "bufferViews": [{ "buffer": 0, "byteLength": 36 }],
          "buffers": [{ "byteLength": 36 }]
        }"#;
        let s = parse_glb(&build_glb(json, &[0u8; 36])).unwrap();
        assert_eq!(s.primitives.len(), 2);
        assert_eq!(
            s.primitives[0].material.unwrap().base_color,
            [1.0, 0.0, 0.0, 1.0]
        );
        assert_eq!(
            s.primitives[1].material.unwrap().base_color,
            [0.0, 0.0, 1.0, 1.0]
        );
    }

    #[test]
    fn 超范围的颜色分量被钳制() {
        // 规范要求 [0,1]，但导出器可能给出越界值；不钳制会变成 HDR 过曝。
        let json = triangle_with_material(
            r#"{ "pbrMetallicRoughness": { "baseColorFactor": [2.5, -1.0, 0.5, 9.0] } }"#,
        );
        let s = parse_glb(&build_glb(&json, &triangle_bin_with_indices())).unwrap();
        let m = s.primitives[0].material.expect("应解析出材质");
        assert_eq!(m.base_color, [1.0, 0.0, 0.5, 1.0]);
    }
}
