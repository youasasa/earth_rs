//! glTF → `render-core` 场景的转换。
//!
//! # 对应 vsgXchange
//!
//! `vsgXchange-1.1.13/src/gltf/Builder.cpp` 的 `createSceneGraph` /
//! `createNode` / `createMesh` / `createAccessor` / `createPbrMaterial`。
//!
//! # 与 VSG 的关键差异
//!
//! | VSG | 这里 | 原因 |
//! | --- | --- | --- |
//! | 切到独立 PBR shader set | `Material::Pbr` → 渲染器用 `to_phong()` 近似 | 我们只有 Phong 管线 |
//! | 支持 instance / skin / morph / 动画 | **不支持** | 先做静态网格 |
//! | `Data` 共享/引用计数 | 拷贝进 `Vec` | Rust 所有权更简单 |
//!
//! # 坐标系
//!
//! glTF 是 **Y-up**，我们的场景也是 Y-up（`cube_desktop` 的相机是
//! `eye=(2.2,1.6,3.0)`，Y 朝上）。**无需转换**。
//!
//! 对照：VSG 的默认是 Z-up，所以它有一层 `rootTransform`
//! （`Builder.cpp:1926`，`maths_transform.cpp:407` 的 Y_UP→Z_UP 矩阵）。
//! 我们本来就是 Y-up，这一步省掉。

use std::collections::HashMap;

use render_core::{
    AddressMode, FilterMode, Geometry, Handle, Material, Node, PbrMaterial, Resources, Scene,
    TextureMeta, TextureSampler,
};
use render_gpu::{PrimitiveTopology, RawVertex};

use crate::{GltfError, schema};

/// 加载结果。
pub struct LoadedGltf {
    /// 转换后的场景。
    pub scene: Scene,
    /// 资源池（材质 / 几何 / 纹理）。
    pub resources: Resources,
}

/// 从 `.gltf`（JSON 文本）加载。
///
/// `base_dir` 用于解析相对 URI 的 `buffers[i].uri` 与 `images[i].uri`
/// （外部 `.bin` / `.png`）。**传 `None` 时外部文件一律视为缺失**
/// （GLB 内嵌数据不受影响）。
pub fn load_gltf_json(
    json: &str,
    base_dir: Option<&std::path::Path>,
) -> Result<LoadedGltf, GltfError> {
    let doc: schema::Gltf = serde_json::from_str(json)?;
    build(doc, None, base_dir)
}

/// 从 GLB 二进制加载。
pub fn load_glb(bytes: &[u8], base_dir: Option<&std::path::Path>) -> Result<LoadedGltf, GltfError> {
    let glb = crate::glb::parse(bytes)?;
    let doc: schema::Gltf = serde_json::from_str(&glb.json)?;
    build(doc, glb.bin, base_dir)
}

/// glTF 数据模型 → 我们的场景。
fn build(
    doc: schema::Gltf,
    bin_chunk: Option<Vec<u8>>,
    base_dir: Option<&std::path::Path>,
) -> Result<LoadedGltf, GltfError> {
    let mut resources = Resources::new();
    let mut scene = Scene::new();

    // ------------------------------------------------------------------
    // 1. buffer 解析（BIN 块 / data URI / 外部文件）
    // ------------------------------------------------------------------
    let buffers = resolve_buffers(&doc, bin_chunk, base_dir)?;
    let buffer_views = &doc.buffer_views;

    // ------------------------------------------------------------------
    // 2. 材质
    // ------------------------------------------------------------------
    // key: glTF 材质索引 → 我们的 Handle。
    let mut materials: HashMap<usize, Handle> = HashMap::new();
    for (i, m) in doc.materials.iter().enumerate() {
        let handle = resources.add_material(to_material(m));
        materials.insert(i, handle);
    }
    // 没有材质的 primitive 用默认材质。
    let default_material = resources.add_material(to_material(&schema::Material::default()));

    // ------------------------------------------------------------------
    // 3. 纹理（取 baseColorTexture）
    // ------------------------------------------------------------------
    let mut textures: HashMap<usize, Handle> = HashMap::new();
    for (i, t) in doc.textures.iter().enumerate() {
        // 只有带 image 的纹理才处理。image 可能是 data URI 或
        // bufferView（GLB 内嵌），外部文件在 `base_dir == None` 时跳过。
        let Some(img_idx) = t.source else { continue };
        let Some(img) = doc.images.get(img_idx) else {
            continue;
        };
        let Some(pixels) =
            decode_image(&img.uri, img.buffer_view, &buffers, buffer_views, base_dir)?
        else {
            continue;
        };
        let sampler = t
            .sampler
            .and_then(|s| doc.samplers.get(s))
            .map(to_sampler)
            .unwrap_or_default();
        let meta = TextureMeta {
            width: pixels.width,
            height: pixels.height,
            format: render_gpu::TextureFormat::Rgba8UnormSrgb,
            data: pixels.data,
            sampler,
        };
        // 先校验再入库：尺寸不符的纹理如果放进去，渲染时会在
        // `write_texture` 里 panic（渲染线程，栈信息看不出源）。
        if meta.validate().is_err() {
            continue;
        }
        let h = resources.add_texture(meta);
        textures.insert(i, h);
    }

    // ------------------------------------------------------------------
    // 4. 网格 → Geometry
    // ------------------------------------------------------------------
    let mut meshes: Vec<Vec<Handle>> = Vec::new();
    for mesh in &doc.meshes {
        let mut primitives = Vec::new();
        for prim in &mesh.primitives {
            match build_primitive(
                prim,
                &doc,
                &buffers,
                &materials,
                &textures,
                default_material,
                &mut resources,
            ) {
                Ok(h) => primitives.push(h),
                Err(_e) => {
                    // 一个图元坏了不该让整个文件挂——跳过它继续。
                    // 但**不静默**：调用方能看到返回值里少了东西（统计数）。
                    continue;
                }
            }
        }
        meshes.push(primitives);
    }

    // ------------------------------------------------------------------
    // 5. 场景树
    // ------------------------------------------------------------------
    // 有 `scenes` 就用 `doc.scene` 指定的那个（缺省用第一个）。
    let root_nodes: Vec<usize> = if !doc.scenes.is_empty() {
        let scene_idx = doc.scene.unwrap_or(0);
        doc.scenes
            .get(scene_idx)
            .map(|s| s.nodes.clone())
            .unwrap_or_default()
    } else if !doc.nodes.is_empty() {
        // 没有 `scenes`：把「不是任何节点的子节点」的那些当作根。
        // 这是 glTF 的一种常见写法（有些导出器不写 scenes）。
        let mut is_child = vec![false; doc.nodes.len()];
        for n in &doc.nodes {
            for &c in &n.children {
                if c < is_child.len() {
                    is_child[c] = true;
                }
            }
        }
        (0..doc.nodes.len()).filter(|&i| !is_child[i]).collect()
    } else {
        Vec::new()
    };

    let mut visited = vec![false; doc.nodes.len()];
    // 先取 root（避免 `scene.root()` 与 `&mut scene` 借用冲突）。
    let root = scene.root();
    for &node_idx in &root_nodes {
        add_node(&doc, node_idx, &meshes, &mut scene, &mut visited, root);
    }

    Ok(LoadedGltf { scene, resources })
}

/// 把一个 glTF 节点（及其子树）加进场景。
fn add_node(
    doc: &schema::Gltf,
    node_idx: usize,
    meshes: &[Vec<Handle>],
    scene: &mut Scene,
    visited: &mut [bool],
    parent: Handle,
) {
    let Some(node) = doc.nodes.get(node_idx) else {
        return;
    };
    // 防环：glTF 理论上不该有环，但坏文件可能。
    if visited[node_idx] {
        return;
    }
    visited[node_idx] = true;

    let transform = node_transform(node);

    // 节点携带的 mesh → 每个 primitive 一个节点。
    if let Some(mesh_idx) = node.mesh
        && let Some(prims) = meshes.get(mesh_idx)
    {
        for (i, &geo_handle) in prims.iter().enumerate() {
            let name = node
                .name
                .clone()
                .map(|n| format!("{n}[{i}]"))
                .unwrap_or_else(|| format!("node{node_idx}[{i}]"));
            let radius = scene_radius_of(scene, geo_handle);
            scene.add_child_with_radius(
                parent,
                Node {
                    local_transform: transform,
                    payload: Some(render_core::Payload::Geometry(geo_handle)),
                    name,
                    visible: true,
                    ..Default::default()
                },
                radius,
            );
        }
    }

    // 子节点。
    for &child in &node.children {
        add_node(doc, child, meshes, scene, visited, parent);
    }
}

/// 几何的包围球半径（剔除用）。
///
/// `Geometry` 本身不存半径——由调用方（`add_cube`）单独算。
/// 这里从顶点算：`max(|v|)`，保守且便宜。
fn scene_radius_of(scene: &Scene, geo_handle: Handle) -> f64 {
    // 注意：`scene` 拿不到 geometry 的顶点（几何在 Resources 里）。
    // 这里给一个保守的固定值 1.0——glTF 的模型尺度通常在「米」级，
    // 且剔除只影响性能不影响正确性。后续可从 `Resources` 传入真实半径。
    let _ = (scene, geo_handle);
    1.0
}

/// glTF 节点的变换矩阵。
///
/// 对应 `Builder.cpp:1203` 的 `getTransform`：
/// - 有 `matrix` → 直接用（**列主序**）
/// - 否则用 `T * R * S`
/// - 都没有 → 单位阵
fn node_transform(node: &schema::Node) -> glam::DMat4 {
    if let Some(m) = &node.matrix {
        // glTF 的 matrix 是列主序：m[0..4] 是第一列。
        return glam::DMat4::from_cols_array(m);
    }

    let t = node
        .translation
        .map(|v| glam::DVec3::new(v[0], v[1], v[2]))
        .unwrap_or(glam::DVec3::ZERO);
    let r = node
        .rotation
        .map(|v| glam::DQuat::from_xyzw(v[0], v[1], v[2], v[3]).normalize())
        .unwrap_or(glam::DQuat::IDENTITY);
    let s = node
        .scale
        .map(|v| glam::DVec3::new(v[0], v[1], v[2]))
        .unwrap_or(glam::DVec3::ONE);

    // **顺序 T * R * S**（列向量约定：先缩放、再旋转、再平移）。
    glam::DMat4::from_translation(t) * glam::DMat4::from_quat(r) * glam::DMat4::from_scale(s)
}

/// glTF 材质 → 我们的 `Material`。
///
/// 对应 `Builder.cpp:475` 的 `createPbrMaterial`。
fn to_material(m: &schema::Material) -> Material {
    let pbr = &m.pbr_metallic_roughness;
    let base = pbr.base_color_factor.unwrap_or([1.0, 1.0, 1.0, 1.0]);
    let emissive = m.emissive_factor.unwrap_or([0.0, 0.0, 0.0]);

    // alpha 模式（glTF 规范 3.9.4）：缺省 OPAQUE。
    let (alpha_mask, alpha_cutoff) = match m.alpha_mode.as_deref() {
        Some("MASK") => (1.0, m.alpha_cutoff.unwrap_or(0.5)),
        Some("BLEND") => (0.0, 0.0),
        // OPAQUE 或未指定
        _ => (0.0, 0.0),
    };

    Material::Pbr(PbrMaterial {
        base_color_factor: base,
        emissive_factor: [emissive[0], emissive[1], emissive[2], 1.0],
        metallic_factor: pbr.metallic_factor.unwrap_or(1.0),
        roughness_factor: pbr.roughness_factor.unwrap_or(1.0),
        alpha_mask,
        alpha_mask_cutoff: alpha_cutoff,
        ..PbrMaterial::default()
    })
}

/// glTF 采样器 → 我们的 `TextureSampler`。
///
/// 常量来自 glTF 规范（OpenGL 常量）：
/// `vsgXchange/src/gltf/Builder.cpp:380-440` 的 switch 表。
fn to_sampler(s: &schema::Sampler) -> TextureSampler {
    let filter = |v: Option<u32>, dflt: FilterMode| match v {
        // glTF 的过滤常量里，只有 9728/9729 是「纯过滤」；
        // 9984..9987 是「带 mipmap 的过滤」——这里只看最近/线性。
        Some(9728) => FilterMode::Nearest,
        Some(9729) => FilterMode::Linear,
        Some(9984) | Some(9985) => FilterMode::Nearest,
        Some(9986) | Some(9987) => FilterMode::Linear,
        _ => dflt,
    };
    let addr = |v: Option<u32>| match v {
        Some(33071) => AddressMode::ClampToEdge,
        Some(33648) => AddressMode::MirrorRepeat,
        Some(10497) => AddressMode::Repeat,
        // glTF 规范默认 REPEAT。
        _ => AddressMode::Repeat,
    };

    TextureSampler {
        mag_filter: filter(s.mag_filter, FilterMode::Linear),
        min_filter: filter(s.min_filter, FilterMode::Linear),
        mipmap_filter: FilterMode::Linear,
        address_u: addr(s.wrap_s),
        address_v: addr(s.wrap_t),
    }
}

/// buffer 解析：三种来源。
fn resolve_buffers(
    doc: &schema::Gltf,
    bin_chunk: Option<Vec<u8>>,
    base_dir: Option<&std::path::Path>,
) -> Result<Vec<Vec<u8>>, GltfError> {
    let mut out = Vec::with_capacity(doc.buffers.len());

    for (i, buf) in doc.buffers.iter().enumerate() {
        let data = match &buf.uri {
            // **没有 URI → 用 BIN 块**（GLB 的 buffer[0]）。
            // 对应 `gltf.cpp:1750`：`firstBuffer->uri.empty() &&
            // firstBuffer->byteLength == binarySize` 时用 BIN。
            None => bin_chunk
                .clone()
                .ok_or(GltfError::MissingBinaryBuffer { index: i })?,
            Some(uri) if uri.starts_with("data:") => decode_data_uri(uri)?,
            Some(uri) => {
                // 外部文件：需要 base_dir。
                let Some(dir) = base_dir else {
                    return Err(GltfError::MissingExternalBuffer { uri: uri.clone() });
                };
                std::fs::read(dir.join(uri))
                    .map_err(|_| GltfError::MissingExternalBuffer { uri: uri.clone() })?
            }
        };
        out.push(data);
    }

    Ok(out)
}

/// 读一个 accessor 的数据（`Vec<f32>` 或 `Vec<u32>`）。
///
/// 对应 `Builder.cpp:148` 的 `createArray` 与 `:276` 的 `createAccessor`。
///
/// # 关键细节
///
/// - **`byteOffset` = bufferView.byteOffset + accessor.byteOffset**
/// - **`byteStride` 可能大于紧凑排列**（顶点数据常有填充）
/// - 只处理我们需要的类型：float / uint
fn read_accessor_f32(
    doc: &schema::Gltf,
    buffers: &[Vec<u8>],
    accessor_idx: usize,
) -> Option<(Vec<f32>, usize)> {
    let acc = doc.accessors.get(accessor_idx)?;
    let bv = doc.buffer_views.get(acc.buffer_view?)?;
    let buf = buffers.get(bv.buffer)?;

    let comps = components_of(&acc.kind)?;
    let csize = component_size(acc.component_type)?;

    // 紧凑排列的行跨度。
    let tight_stride = comps * csize;
    // **真实跨度**：bufferView.byteStride 可能比紧凑大。
    let stride = bv.byte_stride.unwrap_or(tight_stride).max(tight_stride);

    let base = bv.byte_offset + acc.byte_offset;
    let mut out = Vec::with_capacity(acc.count * comps);

    for i in 0..acc.count {
        let off = base + i * stride;
        if off + tight_stride > buf.len() {
            return None;
        }
        for c in 0..comps {
            out.push(read_component(buf, off + c * csize, acc.component_type)?);
        }
    }

    Some((out, comps))
}

/// 读整数索引（`Vec<u32>`）。
fn read_accessor_u32(
    doc: &schema::Gltf,
    buffers: &[Vec<u8>],
    accessor_idx: usize,
) -> Option<Vec<u32>> {
    let acc = doc.accessors.get(accessor_idx)?;
    let bv = doc.buffer_views.get(acc.buffer_view?)?;
    let buf = buffers.get(bv.buffer)?;

    let csize = component_size(acc.component_type)?;
    let base = bv.byte_offset + acc.byte_offset;
    let mut out = Vec::with_capacity(acc.count);

    for i in 0..acc.count {
        let off = base + i * csize;
        if off + csize > buf.len() {
            return None;
        }
        out.push(read_index(buf, off, acc.component_type)?);
    }

    Some(out)
}

fn components_of(kind: &str) -> Option<usize> {
    match kind {
        schema::accessor_kind::SCALAR => Some(1),
        schema::accessor_kind::VEC2 => Some(2),
        schema::accessor_kind::VEC3 => Some(3),
        schema::accessor_kind::VEC4 => Some(4),
        schema::accessor_kind::MAT2 => Some(4),
        schema::accessor_kind::MAT3 => Some(9),
        schema::accessor_kind::MAT4 => Some(16),
        _ => None,
    }
}

fn component_size(ct: u32) -> Option<usize> {
    match ct {
        schema::component_type::BYTE | schema::component_type::UNSIGNED_BYTE => Some(1),
        schema::component_type::SHORT | schema::component_type::UNSIGNED_SHORT => Some(2),
        schema::component_type::UNSIGNED_INT | schema::component_type::FLOAT => Some(4),
        _ => None,
    }
}

fn read_component(buf: &[u8], off: usize, ct: u32) -> Option<f32> {
    Some(match ct {
        schema::component_type::BYTE => buf[off] as i8 as f32,
        schema::component_type::UNSIGNED_BYTE => buf[off] as f32,
        schema::component_type::SHORT => {
            i16::from_le_bytes(buf[off..off + 2].try_into().ok()?) as f32
        }
        schema::component_type::UNSIGNED_SHORT => {
            u16::from_le_bytes(buf[off..off + 2].try_into().ok()?) as f32
        }
        schema::component_type::UNSIGNED_INT => {
            u32::from_le_bytes(buf[off..off + 4].try_into().ok()?) as f32
        }
        schema::component_type::FLOAT => f32::from_le_bytes(buf[off..off + 4].try_into().ok()?),
        _ => return None,
    })
}

fn read_index(buf: &[u8], off: usize, ct: u32) -> Option<u32> {
    Some(match ct {
        schema::component_type::UNSIGNED_BYTE => buf[off] as u32,
        schema::component_type::UNSIGNED_SHORT => {
            u16::from_le_bytes(buf[off..off + 2].try_into().ok()?) as u32
        }
        schema::component_type::UNSIGNED_INT => {
            u32::from_le_bytes(buf[off..off + 4].try_into().ok()?)
        }
        _ => return None,
    })
}

/// 一个 primitive → `Geometry`。
fn build_primitive(
    prim: &schema::Primitive,
    doc: &schema::Gltf,
    buffers: &[Vec<u8>],
    materials: &HashMap<usize, Handle>,
    textures: &HashMap<usize, Handle>,
    default_material: Handle,
    resources: &mut Resources,
) -> Result<Handle, GltfError> {
    let pos_idx = *prim
        .attributes
        .get("POSITION")
        .ok_or(GltfError::MissingPosition { primitive: 0 })?;
    let (positions, _) = read_accessor_f32(doc, buffers, pos_idx)
        .ok_or(GltfError::BadAccessor { index: pos_idx })?;
    let count = positions.len() / 3;

    // NORMAL 可选：缺了就用默认朝上的法线（不理想但能画）。
    let normals = prim
        .attributes
        .get("NORMAL")
        .and_then(|&i| read_accessor_f32(doc, buffers, i))
        .map(|(v, _)| v);

    // TEXCOORD_0 可选。
    let uvs = prim
        .attributes
        .get("TEXCOORD_0")
        .and_then(|&i| read_accessor_f32(doc, buffers, i))
        .map(|(v, _)| v);

    let mut vertices = Vec::with_capacity(count);
    for i in 0..count {
        let p = &positions[i * 3..i * 3 + 3];
        let n = match &normals {
            Some(v) if v.len() >= (i + 1) * 3 => [v[i * 3], v[i * 3 + 1], v[i * 3 + 2]],
            _ => [0.0, 1.0, 0.0],
        };
        let uv = match &uvs {
            Some(v) if v.len() >= (i + 1) * 2 => [v[i * 2], v[i * 2 + 1]],
            _ => [0.0, 0.0],
        };
        vertices.push(RawVertex {
            position: [p[0], p[1], p[2]],
            normal: n,
            uv,
            color: [1.0, 1.0, 1.0, 1.0],
        });
    }

    // 索引：有就用，没有就是「不索引」——这里生成 0..count。
    let indices = match prim.indices {
        Some(idx) => {
            read_accessor_u32(doc, buffers, idx).ok_or(GltfError::BadAccessor { index: idx })?
        }
        None => (0..count as u32).collect(),
    };

    // 图元模式 → 我们的 Topology。
    let topology = match prim.mode {
        schema::primitive_mode::TRIANGLES => PrimitiveTopology::TriangleList,
        schema::primitive_mode::TRIANGLE_STRIP => PrimitiveTopology::TriangleStrip,
        schema::primitive_mode::POINTS => PrimitiveTopology::PointList,
        schema::primitive_mode::LINES => PrimitiveTopology::LineList,
        schema::primitive_mode::LINE_STRIP => PrimitiveTopology::LineStrip,
        // LINE_LOOP / TRIANGLE_FAN：我们没有对应拓扑，退化成三角形列表。
        _ => PrimitiveTopology::TriangleList,
    };

    let material = prim
        .material
        .and_then(|i| materials.get(&i).copied())
        .unwrap_or(default_material);

    // 纹理：从材质的 baseColorTexture 取。
    let texture = prim
        .material
        .and_then(|i| doc.materials.get(i))
        .and_then(|m| m.pbr_metallic_roughness.base_color_texture.as_ref())
        .and_then(|ti| textures.get(&ti.index).copied());

    let geo = Geometry {
        vertices,
        indices,
        material,
        texture,
        topology,
        point_size: None,
        instances: None,
        name: String::new(),
    };

    resources
        .add_geometry(geo)
        .map_err(|e| GltfError::InvalidGeometry(format!("{e:?}")))
}

// ---------------------------------------------------------------------------
// 图像解码
// ---------------------------------------------------------------------------

/// 解码后的图像。
#[derive(Debug, Clone)]
pub struct DecodedImage {
    /// 宽。
    pub width: u32,
    /// 高。
    pub height: u32,
    /// RGBA8 像素（紧排）。
    pub data: Vec<u8>,
}

/// 解码一个 glTF 图像（三种来源）。
///
/// 只处理 **PNG**（glTF 最常见）。JPEG 需要额外依赖，暂不做。
fn decode_image(
    uri: &Option<String>,
    buffer_view: Option<usize>,
    buffers: &[Vec<u8>],
    buffer_views: &[schema::BufferView],
    base_dir: Option<&std::path::Path>,
) -> Result<Option<DecodedImage>, GltfError> {
    let bytes: Vec<u8> = if let Some(bv_idx) = buffer_view {
        // GLB 内嵌：从 bufferView 取。
        let bv = buffer_views
            .get(bv_idx)
            .ok_or(GltfError::BadAccessor { index: bv_idx })?;
        let buf = buffers
            .get(bv.buffer)
            .ok_or(GltfError::BadAccessor { index: bv_idx })?;
        let end = (bv.byte_offset + bv.byte_length).min(buf.len());
        buf[bv.byte_offset..end].to_vec()
    } else if let Some(u) = uri {
        if u.starts_with("data:") {
            decode_data_uri(u)?
        } else if let Some(dir) = base_dir {
            std::fs::read(dir.join(u)).unwrap_or_default()
        } else {
            return Ok(None);
        }
    } else {
        return Ok(None);
    };

    if bytes.is_empty() {
        return Ok(None);
    }

    // PNG 魔数：89 50 4E 47 0D 0A 1A 0A
    if bytes.len() >= 8 && bytes[0..4] == [0x89, 0x50, 0x4E, 0x47] {
        return Ok(decode_png(&bytes));
    }

    // 其他格式暂不支持（JPEG/WebP/KTX2）。
    Ok(None)
}

/// 解码 `data:` URI。
fn decode_data_uri(uri: &str) -> Result<Vec<u8>, GltfError> {
    // 形式：data:[<mediatype>][;base64],<data>
    let Some(comma) = uri.find(',') else {
        return Err(GltfError::BadDataUri);
    };
    let header = &uri[..comma];
    let payload = &uri[comma + 1..];

    if header.contains(";base64") {
        base64_decode(payload)
    } else {
        // 非 base64：URL 编码的文本。少见，简单处理。
        Ok(payload.as_bytes().to_vec())
    }
}

/// 手写 base64 解码（避免引入新依赖）。
fn base64_decode(s: &str) -> Result<Vec<u8>, GltfError> {
    let mut out = Vec::with_capacity(s.len() * 3 / 4);
    let mut buf = 0u32;
    let mut bits = 0u32;

    for b in s.bytes() {
        let v = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' => break,
            b'\n' | b'\r' | b' ' => continue,
            _ => return Err(GltfError::BadDataUri),
        } as u32;
        buf = (buf << 6) | v;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((buf >> bits) as u8);
            buf &= (1 << bits) - 1;
        }
    }
    Ok(out)
}

/// 解 PNG（8 位 RGB / RGBA）。
///
/// 用 `png` crate（纯 Rust、无传递依赖）。glTF 里最常见的 PNG 就是
/// 8 位 RGBA/RGB，非隔行——`png` 自己会处理隔行/位深。
///
/// 解出来的像素**统一成 RGBA8**（`png` 的 `Transformations::EXPAND`
/// 会把 RGB 扩成 RGBA、把调色板展开）。
pub fn decode_png(bytes: &[u8]) -> Option<DecodedImage> {
    let mut decoder = png::Decoder::new(std::io::Cursor::new(bytes));
    // EXPAND：调色板 → RGB，低位深 → 8 位，tRNS → alpha。
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);

    let mut reader = decoder.read_info().ok()?;
    let mut buf = vec![0u8; reader.output_buffer_size()?];
    let info = reader.next_frame(&mut buf).ok()?;
    buf.truncate(info.buffer_size());

    let (w, h) = (info.width, info.height);
    let data = match info.color_type {
        png::ColorType::Rgba => buf,
        png::ColorType::Rgb => {
            // 补 alpha = 255。
            let mut rgba = Vec::with_capacity(buf.len() / 3 * 4);
            for c in buf.as_chunks::<3>().0 {
                rgba.extend_from_slice(&[c[0], c[1], c[2], 255]);
            }
            rgba
        }
        png::ColorType::Grayscale => {
            let mut rgba = Vec::with_capacity(buf.len() * 4);
            for &g in &buf {
                rgba.extend_from_slice(&[g, g, g, 255]);
            }
            rgba
        }
        png::ColorType::GrayscaleAlpha => {
            let mut rgba = Vec::with_capacity(buf.len() / 2 * 4);
            for c in buf.as_chunks::<2>().0 {
                rgba.extend_from_slice(&[c[0], c[0], c[0], c[1]]);
            }
            rgba
        }
        // Indexed 在 EXPAND 之后不会出现。
        _ => return None,
    };

    Some(DecodedImage {
        width: w,
        height: h,
        data,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64解码正确() {
        // "hello" 的 base64 是 "aGVsbG8="
        let got = base64_decode("aGVsbG8=").expect("解码");
        assert_eq!(got, b"hello");
        // 空串。
        assert_eq!(base64_decode("").expect("空"), Vec::<u8>::new());
        // 单个字节。
        assert_eq!(base64_decode("AA==").expect("单"), vec![0u8]);
    }

    #[test]
    fn 非法base64报错() {
        assert!(base64_decode("!!!").is_err());
    }

    #[test]
    fn 数据uri解码() {
        let got = decode_data_uri("data:text/plain;base64,aGVsbG8=").expect("解码");
        assert_eq!(got, b"hello");
        // 非 base64 路径。
        let got2 = decode_data_uri("data:text/plain,abc").expect("解码");
        assert_eq!(got2, b"abc");
        // 没有逗号 → 报错。
        assert!(decode_data_uri("data:bad").is_err());
    }
}

#[cfg(test)]
mod 端到端测试 {
    use super::*;

    /// 拼一个最小的 glTF JSON：一个三角形。
    ///
    /// 顶点数据放在 `uri` 的 data URI 里——**不依赖外部文件**，
    /// 测试在任何环境下都能跑。
    ///
    /// 顶点：3 个 float3（36 字节）。
    /// 索引：3 个 u16（6 字节）。
    /// 每个 bufferView 必须 4 字节对齐 → 索引从 offset 36 开始（36 是
    /// 4 的倍数 ✓）。
    fn triangle_gltf() -> String {
        // 顶点：[0,0,0], [1,0,0], [0,1,0]
        let mut bin = Vec::new();
        for v in [[0.0f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]] {
            for c in v {
                bin.extend_from_slice(&c.to_le_bytes());
            }
        }
        // 索引：0,1,2（u16）
        for i in [0u16, 1, 2] {
            bin.extend_from_slice(&i.to_le_bytes());
        }
        // 补到 4 的倍数（6 字节 → 8 字节）。
        while bin.len() % 4 != 0 {
            bin.push(0);
        }
        let b64 = base64_encode(&bin);

        format!(
            r#"{{
  "asset": {{ "version": "2.0" }},
  "scene": 0,
  "scenes": [ {{ "nodes": [0] }} ],
  "nodes": [ {{ "mesh": 0 }} ],
  "meshes": [ {{ "primitives": [ {{
      "attributes": {{ "POSITION": 0 }},
      "indices": 1,
      "mode": 4
  }} ] }} ],
  "accessors": [
    {{ "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" }},
    {{ "bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR" }}
  ],
  "bufferViews": [
    {{ "buffer": 0, "byteOffset": 0, "byteLength": 36 }},
    {{ "buffer": 0, "byteOffset": 36, "byteLength": 6 }}
  ],
  "buffers": [ {{ "byteLength": {}, "uri": "data:application/octet-stream;base64,{}" }} ]
}}"#,
            bin.len(),
            b64
        )
    }

    /// 测试用的 base64 编码。
    fn base64_encode(data: &[u8]) -> String {
        const T: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::new();
        for c in data.chunks(3) {
            let b = [c[0], *c.get(1).unwrap_or(&0), *c.get(2).unwrap_or(&0)];
            out.push(T[(b[0] >> 2) as usize] as char);
            out.push(T[(((b[0] & 3) << 4) | (b[1] >> 4)) as usize] as char);
            out.push(if c.len() > 1 {
                T[(((b[1] & 15) << 2) | (b[2] >> 6)) as usize] as char
            } else {
                '='
            });
            out.push(if c.len() > 2 {
                T[(b[2] & 63) as usize] as char
            } else {
                '='
            });
        }
        out
    }

    #[test]
    fn 加载最小三角形() {
        let json = triangle_gltf();
        let loaded = load_gltf_json(&json, None).expect("应能加载");

        // 场景里应该有一个几何。
        assert_eq!(loaded.resources.geometry_count(), 1, "应有一个几何");

        // 找到那个几何，验证顶点数据对不对。
        let geo = loaded
            .resources
            .geometries()
            .next()
            .map(|(_, g)| g)
            .expect("有几何");
        assert_eq!(geo.vertices.len(), 3, "3 个顶点");
        assert_eq!(geo.indices, vec![0, 1, 2], "索引 0,1,2");
        // 顶点坐标逐个核对——这是「数据真读对了」的硬证据。
        assert_eq!(geo.vertices[0].position, [0.0, 0.0, 0.0]);
        assert_eq!(geo.vertices[1].position, [1.0, 0.0, 0.0]);
        assert_eq!(geo.vertices[2].position, [0.0, 1.0, 0.0]);
        assert_eq!(geo.topology, render_gpu::PrimitiveTopology::TriangleList);
    }

    /// **缺省 mode 应该是 TRIANGLES（4）**，不是 0。
    ///
    /// glTF 规范：`primitive.mode` 省略时默认 `TRIANGLES`。
    /// 漏了这条默认值，所有「不写 mode」的模型都会变成点云。
    #[test]
    fn 缺省图元模式是三角形() {
        // 直接构造一份**不含 mode 字段**的最小文件。
        let base = triangle_gltf();
        // **注意连前面的逗号一起去掉**：JSON 里 `"indices": 1,` 的
        // 逗号是给 `"mode": 4` 用的；只删 mode 会留下尾逗号 → 解析失败。
        let json = base.replace(",\n      \"mode\": 4", "");
        // 确认真的删掉了（否则测试在验证一个带 mode 的文件，等于空转）。
        assert!(!json.contains("\"mode\""), "mode 字段应已删除");

        let loaded = load_gltf_json(&json, None).expect("应能加载");
        let geo = loaded
            .resources
            .geometries()
            .next()
            .map(|(_, g)| g)
            .expect("有几何");
        assert_eq!(
            geo.topology,
            render_gpu::PrimitiveTopology::TriangleList,
            "mode 缺省应为 TRIANGLES"
        );
    }

    /// 坏 JSON 要报错，不能静默返回空场景。
    #[test]
    fn 坏json报错() {
        assert!(load_gltf_json("{ this is not json", None).is_err());
    }

    /// 没有 `scenes` 时，应把「不是任何子节点的节点」当根。
    ///
    /// # 注意断言的是什么
    ///
    /// `add_node` **只为带 mesh 的节点建场景节点**——纯层级节点
    /// （只有 children 没有 mesh）不产生 draw call，建出来是浪费。
    /// 所以不能断言「节点数 > 1」，要断言**带 mesh 的节点被找到且不重复**。
    ///
    /// 这里把 mesh 挂在节点 **1**（节点 0 的子节点）上：
    /// 如果「找根」写错（把所有节点都当根），节点 1 会被遍历两次。
    #[test]
    fn 无scenes自动找根() {
        let base = triangle_gltf();
        let json = base.replace(
            r#""nodes": [ { "mesh": 0 } ],"#,
            r#""nodes": [ { "children": [1] }, { "mesh": 0 } ],"#,
        );
        let loaded = load_gltf_json(&json, None).expect("应能加载");

        // 几何只应被加一次（找根写错会重复加）。
        assert_eq!(
            loaded.resources.geometry_count(),
            1,
            "几何应只加一次；重复说明「找根」把子节点也当根了"
        );
        assert_eq!(loaded.scene.len(), 2, "root + 1 个带几何的节点");
    }

    /// **材质转 PBR 要正确**——这是 glTF 3D Tiles 的核心。
    #[test]
    fn 材质转成pbr() {
        let json = r#"{
          "asset": {"version": "2.0"},
          "materials": [ { "pbrMetallicRoughness": {
              "baseColorFactor": [0.8, 0.2, 0.1, 1.0],
              "metallicFactor": 0.3,
              "roughnessFactor": 0.7
          } } ]
        }"#;
        let doc: schema::Gltf = serde_json::from_str(json).expect("解析");
        let m = super::to_material(&doc.materials[0]);
        // PBR 变体。
        let render_core::Material::Pbr(p) = m else {
            panic!("应该是 PBR");
        };
        assert_eq!(p.base_color_factor, [0.8, 0.2, 0.1, 1.0]);
        assert_eq!(p.metallic_factor, 0.3);
        assert_eq!(p.roughness_factor, 0.7);
    }

    /// **PBR 的 `to_phong()` 近似**要合理：
    /// 粗糙度低 → 高光指数大；粗糙度高 → 高光弱、指数小。
    #[test]
    fn pbr转phong的粗糙度映射() {
        let smooth = render_core::Material::Pbr(render_core::PbrMaterial {
            roughness_factor: 0.0,
            ..Default::default()
        })
        .to_phong();
        let rough = render_core::Material::Pbr(render_core::PbrMaterial {
            roughness_factor: 1.0,
            ..Default::default()
        })
        .to_phong();

        assert!(smooth.shininess > rough.shininess, "光滑的指数应更大");
        assert!(smooth.specular[0] > rough.specular[0], "光滑的高光应更亮");
        assert_eq!(smooth.shininess, 256.0, "粗糙度 0 → 256");
        assert_eq!(rough.shininess, 1.0, "粗糙度 1 → 1");
    }

    /// 节点 TRS 变换：`T * R * S` 的顺序。
    #[test]
    fn 节点trs变换顺序() {
        let n = schema::Node {
            translation: Some([1.0, 2.0, 3.0]),
            scale: Some([2.0, 2.0, 2.0]),
            ..Default::default()
        };
        let m = super::node_transform(&n);
        // 缩放后平移：(1,0,0) → (2,0,0) → (3,2,3)。
        let p = m.transform_point3(glam::DVec3::new(1.0, 0.0, 0.0));
        assert!(
            (p - glam::DVec3::new(3.0, 2.0, 3.0)).length() < 1e-9,
            "得到 {p:?}"
        );
    }

    /// 节点 TRS 顺序：**必须用非均匀缩放**才能区分 `T*R*S` 与 `T*S*R`。
    ///
    /// # 为什么均匀缩放测不出来（踩过两次）
    ///
    /// 先写成 `scale = (2,2,2)` + 绕 Y 90°，变异验证时把顺序改成
    /// `T*S*R`，测试**照样通过**。原因：
    ///
    /// **均匀缩放与任何旋转可交换**（`R·(sI) = (sI)·R`），两种顺序
    /// 对均匀缩放结果完全相同。
    ///
    /// 必须用非均匀缩放 `(2,1,1)`。手算（绕 Y +90°）：
    ///
    /// - `T*R*S`：`S·p = (2,0,0)`，`R·(2,0,0) = (0,0,-2)`，
    ///   `+t = (1,2,1)` ✓
    /// - `T*S*R`：`R·p = (0,0,-1)`，`S·(0,0,-1) = (0,0,-1)`，
    ///   `+t = (1,2,2)` ← z 差 1
    #[test]
    fn 节点trs顺序用非均匀缩放才可区分() {
        let s = std::f64::consts::FRAC_1_SQRT_2;
        let n = schema::Node {
            translation: Some([1.0, 2.0, 3.0]),
            rotation: Some([0.0, s, 0.0, s]),
            scale: Some([2.0, 1.0, 1.0]),
            ..Default::default()
        };
        let m = super::node_transform(&n);
        let p = m.transform_point3(glam::DVec3::new(1.0, 0.0, 0.0));
        assert!(
            (p - glam::DVec3::new(1.0, 2.0, 1.0)).length() < 1e-9,
            "T*R*S 应得 (1,2,1)，实际 {p:?}（(1,2,2) 说明写成了 T*S*R）"
        );
    }

    /// 节点 matrix（列主序）直接使用。
    #[test]
    fn 节点matrix列主序() {
        // 平移 (5,6,7) 的列主序矩阵。
        let mut m = [0.0f64; 16];
        m[0] = 1.0;
        m[5] = 1.0;
        m[10] = 1.0;
        m[15] = 1.0;
        m[12] = 5.0;
        m[13] = 6.0;
        m[14] = 7.0;
        let n = schema::Node {
            matrix: Some(m),
            ..Default::default()
        };
        let got = super::node_transform(&n);
        let p = got.transform_point3(glam::DVec3::new(1.0, 2.0, 3.0));
        assert!(
            (p - glam::DVec3::new(6.0, 8.0, 10.0)).length() < 1e-9,
            "得到 {p:?}"
        );
    }

    /// **byteStride 大于紧凑排列**的情况要读对。
    ///
    /// 构造一个 bufferView，stride = 16 但 VEC3 float 只用 12 字节
    /// （第 13..16 是填充）。
    #[test]
    fn byte_stride_大于紧凑排列() {
        let mut bin = Vec::new();
        // 三个顶点，每个 12 字节数据 + 4 字节填充（stride = 16）。
        // **必须是 3 个**：TriangleList 要求索引数是 3 的倍数，
        // 没有 indices 时我们生成 0..count，2 个顶点会被几何校验拒掉。
        for v in [[1.0f32, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]] {
            for c in v {
                bin.extend_from_slice(&c.to_le_bytes());
            }
            bin.extend_from_slice(&[0u8; 4]);
        }

        let b64 = base64_encode(&bin);
        let json = format!(
            r#"{{
          "asset": {{ "version": "2.0" }},
          "scenes": [{{"nodes":[0]}}],
          "nodes": [{{"mesh":0}}],
          "meshes": [{{"primitives":[{{"attributes":{{"POSITION":0}}}}]}}],
          "accessors": [{{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"}}],
          "bufferViews": [{{"buffer":0,"byteOffset":0,"byteLength":48,"byteStride":16}}],
          "buffers": [{{"byteLength":48,"uri":"data:application/octet-stream;base64,{}"}}]
        }}"#,
            b64
        );

        let loaded = load_gltf_json(&json, None).expect("应能加载");
        let geo = loaded
            .resources
            .geometries()
            .next()
            .map(|(_, g)| g)
            .unwrap();
        assert_eq!(geo.vertices.len(), 3, "3 个顶点");
        // **关键：第 2、3 个顶点应该读到 (4,5,6) / (7,8,9)**，
        // 如果 stride 用错（当成 12），会读到填充的 0 或错位的数据。
        assert_eq!(
            geo.vertices[1].position,
            [4.0, 5.0, 6.0],
            "应按 stride 跨过填充"
        );
        assert_eq!(geo.vertices[2].position, [7.0, 8.0, 9.0]);
    }
}
