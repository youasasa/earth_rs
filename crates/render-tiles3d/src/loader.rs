//! tileset 加载与场景合并。
//!
//! # 对应 vsgXchange
//!
//! `vsgXchange-1.1.13/src/3DTiles/Builder.cpp`（480 行）。
//!
//! # 与 VSG 的关键差异
//!
//! | VSG | 这里 | 原因 |
//! | --- | --- | --- |
//! | 多线程加载（`OperationThreads`） | 同步 | 先把逻辑做对 |
//! | `PagedLOD` / 动态调度 | **一次性加载整棵树** | 还没有瓦片调度器 |
//! | 支持实例化 | 只取第一个实例 | 渲染器没有实例化 |
//!
//! # 当前的简化（明确记录）
//!
//! 这是「**加载器**」，不是「调度器」。它把 tileset 里**所有**内容
//! 一次性加载并合并成一个场景。真正的按需调度（根据 SSE 只加载可见
//! 瓦片）是上层要做的事——`lod::traverse` 提供了判定，但这里不驱动它。
//!
//! 这样做的原因：先验证「能正确读懂文件」这件事。调度是另一层的事
//! （需要异步 IO、缓存、释放）。

use std::collections::HashMap;
use std::path::Path;

use glam::DVec3;
use render_core::Scene;

use crate::b3dm;
use crate::cmpt;
use crate::i3dm;
use crate::pnts;
use crate::tileset::{Tile, Tileset};

/// 加载错误。
#[derive(Debug, thiserror::Error)]
pub enum LoadError {
    /// 读文件失败。
    #[error("读不到 {path}：{source}")]
    Io {
        /// 路径。
        path: String,
        /// 底层错误。
        #[source]
        source: std::io::Error,
    },
    /// tileset.json 解析失败。
    #[error("tileset.json 解析失败：{0}")]
    Json(#[from] serde_json::Error),
    /// tileset 没有 root。
    #[error("tileset 没有 root 瓦片")]
    NoRoot,
    /// 容器解析失败。
    #[error("容器解析失败（{path}）：{reason}")]
    Container {
        /// 路径。
        path: String,
        /// 原因。
        reason: String,
    },
    /// glTF 加载失败。
    #[error("glTF 加载失败（{path}）：{reason}")]
    Gltf {
        /// 路径。
        path: String,
        /// 原因。
        reason: String,
    },
    /// implicit tiling 展开失败（3D Tiles 1.1）。
    #[error("implicit tiling 失败：{0}")]
    Implicit(String),
}

/// 加载结果。
pub struct LoadedTileset {
    /// 合并后的场景。
    pub scene: Scene,
    /// 资源池。
    pub resources: render_core::Resources,
    /// 加载统计。
    pub stats: Stats,
}

/// 加载统计（诊断用）。
#[derive(Debug, Clone, Default)]
pub struct Stats {
    /// 访问过的瓦片数。
    pub tiles_visited: usize,
    /// 成功加载内容的瓦片数。
    pub contents_loaded: usize,
    /// 跳过的（没有 content 的或加载失败的）。
    pub skipped: usize,
    /// 加载失败的。
    pub errors: Vec<String>,
}

/// 加载**单个瓦片内容**（b3dm / i3dm / cmpt / glb）并合并进场景。
///
/// 这是给调度器用的：调度器按 SSE 决定「要请求哪个瓦片」，然后调用
/// 这个函数去读那个瓦片的文件。
///
/// 返回合并进来的**第一个几何的句柄**（可能为 None：没有几何）。
/// 之后 `TileScheduler::on_loaded(id, handle)` 会把它记进缓存。
///
/// # 为什么返回句柄而不是 `()`
///
/// 调度器要记住「这个瓦片加载出来的几何是哪个」，以便：
/// - 可见集直接引用它去画
/// - LRU 释放时知道要 `forget` 哪些几何
pub fn load_content_to_scene(
    path: &Path,
    transform: glam::DMat4,
    geometric_error: f64,
    scene: &mut Scene,
    resources: &mut render_core::Resources,
) -> Result<render_core::Handle, String> {
    // **唯一分派在 `load_content`**——这个函数只是它的薄封装：
    // 一次性加载（`load_tileset`）要自己传 parent（瓦片节点），
    // 调度器路径则挂到场景根下、并要拿回几何句柄。
    let parent = scene.root();
    let before = resources.geometry_count();

    load_content(path, transform, geometric_error, scene, resources, parent)?;

    if resources.geometry_count() > before {
        Ok(resources
            .geometries()
            .map(|(h, _)| h)
            .last()
            .unwrap_or(render_core::Handle::INVALID))
    } else {
        Err("内容里没有几何".into())
    }
}

/// 只读 tileset.json，返回根瓦片的包围球 `(中心, 半径)`。
///
/// 给「只要相机位置、不要加载内容」的调用方用（比如桌面端
/// 建空场景时用它算相机位置）。
pub fn read_tileset_root_sphere(dir: &Path) -> Option<([f64; 3], f64)> {
    let text = std::fs::read_to_string(dir.join("tileset.json")).ok()?;
    let tileset: Tileset = serde_json::from_str(&text).ok()?;
    let root = tileset.root.as_ref()?;
    root.bounding_volume
        .to_sphere(crate::wgs84::geodetic_to_ecef)
}

/// 加载一个 tileset 目录（读 `tileset.json` + 所有的 b3dm/i3dm）。
///
/// **一次性加载整棵树**（见模块文档：这是加载器，不是调度器）。
pub fn load_tileset(dir: &Path) -> Result<LoadedTileset, LoadError> {
    let json_path = dir.join("tileset.json");
    let text = std::fs::read_to_string(&json_path).map_err(|source| LoadError::Io {
        path: json_path.display().to_string(),
        source,
    })?;
    let tileset: Tileset = serde_json::from_str(&text)?;

    let root = tileset.root.as_ref().ok_or(LoadError::NoRoot)?;

    // **3D Tiles 1.1 implicit tiling**：root 上有 `3DTILES_implicit_tiling`
    // → 读 subtree 展开成 Tile 树，再走普通加载路径（Cesium 的
    // `Implicit3DTileContent` 也是把展开结果当普通 tile 用）。
    let expanded_storage;
    let root: &Tile = if root.implicit_tiling().is_some() {
        expanded_storage = expand_implicit_tileset(dir, root)?;
        &expanded_storage
    } else {
        root
    };

    let mut scene = Scene::new();
    let mut resources = render_core::Resources::new();
    let mut stats = Stats::default();

    let root_handle = scene.root();
    visit_tile(
        root,
        dir,
        &mut scene,
        &mut resources,
        &mut stats,
        root_handle,
        glam::DMat4::IDENTITY,
    );

    Ok(LoadedTileset {
        scene,
        resources,
        stats,
    })
}

/// 加载 implicit tiling 的 tileset（3D Tiles 1.1）：展开成 Tile 树后返回。
///
/// - `root` 上有 `3DTILES_implicit_tiling` 扩展
/// - 按 subtree URI 读 `.subtree` 文件（`dir` 相对路径），
///   用 [`crate::implicit::expand_to_tiles`] 展开成 `Tile` 树
/// - 展开失败 → 返回 `LoadError::Implicit`
///
/// 对齐 Cesium `Implicit3DTileContent`（读 subtree + deriveBoundingVolume）。
pub fn expand_implicit_tileset(dir: &Path, root: &Tile) -> Result<Tile, LoadError> {
    let Some(implicit) = root.implicit_tiling() else {
        return Err(LoadError::Implicit("root 没有 implicit_tiling 扩展".into()));
    };
    if !implicit.is_valid() {
        return Err(LoadError::Implicit("implicit_tiling 参数非法".into()));
    }
    let mut load = |uri: &str| -> Option<(String, Vec<u8>)> {
        let json_path = dir.join(format!("{uri}.json"));
        let bin_path = dir.join(format!("{uri}.bin"));
        // 3D Tiles 1.1 的 subtree 是「JSON + 二进制」两段：`.subtree` 文件里
        // 有 magic + 头（jsonByteLength / binaryByteLength）+ json + bin。
        // 但我们的测试常用「直接给 JSON 文本 + binary」的形式。
        if let Ok(text) = std::fs::read_to_string(&json_path) {
            let bin = std::fs::read(&bin_path).unwrap_or_default();
            return Some((text, bin));
        }
        // `.subtree` 单文件：magic("subtree") + u64 jsonLen + u64 binLen + json + bin
        let bytes = std::fs::read(dir.join(uri)).ok()?;
        // Cesium `Cesium3DTileContentType.IMPLICIT_SUBTREE = "subt"`（4 字节 magic）。
        if bytes.len() < 24 || &bytes[0..4] != b"subt" {
            return None;
        }
        // 头（Cesium `parseSubtreeChunks`，172105 行）：
        // magic(4) + version(4) + jsonByteLength(u32 @8) + 4 pad
        //   + binaryByteLength(u32 @16) + 4 pad → json 从偏移 24 开始
        let json_len = u32::from_le_bytes(bytes[8..12].try_into().ok()?) as usize;
        let bin_len = u32::from_le_bytes(bytes[16..20].try_into().ok()?) as usize;
        let json_start = 24;
        let bin_start = json_start + json_len;
        if bin_start + bin_len > bytes.len() {
            return None;
        }
        let text = String::from_utf8_lossy(&bytes[json_start..bin_start]).to_string();
        let bin = bytes[bin_start..bin_start + bin_len].to_vec();
        Some((text, bin))
    };
    crate::implicit::expand_to_tiles(root, &implicit, &mut load)
        .ok_or_else(|| LoadError::Implicit("expand_to_tiles 失败".into()))
}

/// 把 3D Tiles 的 `transform`（4×4 **列主序**）转成 `DMat4`。
///
/// 3D Tiles 规范：`transform` 是 column-major 的 16 个数。
/// `glam::DMat4::from_cols_array` 也是列主序——直接转。
fn tile_transform(m: &[f64; 16]) -> glam::DMat4 {
    glam::DMat4::from_cols_array(m)
}

/// 递归访问一个瓦片。
///
/// `transform` 是**累积**的变换（父瓦片 `transform` 的乘积），
/// 作用在子树上的所有内容上——**含旋转与缩放**，不只是平移。
fn visit_tile(
    tile: &Tile,
    dir: &Path,
    scene: &mut Scene,
    resources: &mut render_core::Resources,
    stats: &mut Stats,
    parent: render_core::Handle,
    transform: glam::DMat4,
) {
    stats.tiles_visited += 1;

    // 瓦片的 `transform`（若有）：列主序 4×4，作用在**子树**上。
    //
    // **要按矩阵乘累积**（平移 + 旋转 + 缩放都生效）——早先只取了平移
    // 分量（`m[12..15]`），带旋转/缩放的瓦片会被画错位。
    let my_transform = match &tile.transform {
        Some(m) => transform * tile_transform(m),
        None => transform,
    };

    // 单个 `content` + `3DTILES_multiple_contents` 的 `contents` 都加载。
    let mut uris: Vec<&str> = Vec::new();
    if let Some(uri) = tile.content.as_ref().and_then(|c| c.uri.as_deref()) {
        uris.push(uri);
    }
    for c in &tile.contents {
        if let Some(uri) = c.uri.as_deref() {
            uris.push(uri);
        }
    }
    for uri in uris {
        let path = dir.join(uri);
        match load_content(
            &path,
            my_transform,
            tile.geometric_error,
            scene,
            resources,
            parent,
        ) {
            Ok(()) => stats.contents_loaded += 1,
            Err(e) => {
                stats.skipped += 1;
                stats.errors.push(format!("{uri}: {e}"));
            }
        }
    }

    for child in &tile.children {
        visit_tile(child, dir, scene, resources, stats, parent, my_transform);
    }
}

/// **按魔数分派并加载内容**——唯一的实现。
///
/// `load_content_to_scene`（调度器）和 `visit_tile`（一次性加载）
/// **都走这里**——早先两份代码各自 match 一遍（pnts 只加进了一处，
/// 另一处就报「不认识的 magic」）。对齐 vsgXchange：它也只有一套
/// `read_*` + 一个 `read` 分派。
///
/// 支持 `b3dm` / `i3dm` / `cmpt` / `glTF` / `pnts`。
fn load_content(
    path: &Path,
    transform: glam::DMat4,
    geometric_error: f64,
    scene: &mut Scene,
    resources: &mut render_core::Resources,
    parent: render_core::Handle,
) -> Result<(), String> {
    let bytes = std::fs::read(path).map_err(|e| format!("读文件失败：{e}"))?;
    load_bytes(
        &bytes,
        path.parent(),
        transform,
        geometric_error,
        scene,
        resources,
        parent,
    )
}

/// 按 `bytes` 的魔数分派（b3dm / i3dm / cmpt / glTF / pnts）。
///
/// `base_dir` 是相对 URI 的解析目录（gltf 的外部引用）。
/// **`cmpt` 递归调这里**——能装 b3dm / i3dm / pnts / 嵌套 cmpt
/// （对齐 vsgXchange：`cmpt.cpp` 里用通用的 `vsg::read_cast` 读内嵌）。
fn load_bytes(
    bytes: &[u8],
    base_dir: Option<&Path>,
    transform: glam::DMat4,
    geometric_error: f64,
    scene: &mut Scene,
    resources: &mut render_core::Resources,
    parent: render_core::Handle,
) -> Result<(), String> {
    if bytes.len() < 4 {
        return Err("文件太短".into());
    }
    let magic = &bytes[0..4];

    match magic {
        b"b3dm" => {
            let c = b3dm::parse(bytes).map_err(|e| e.to_string())?;
            // **RTC_CENTER 是相对中心**（b3dm.cpp:188 把它包成平移）。
            let rtc = c.rtc_center.unwrap_or([0.0, 0.0, 0.0]);
            let world =
                transform * glam::DMat4::from_translation(DVec3::new(rtc[0], rtc[1], rtc[2]));
            let gltf =
                render_gltf::load_glb(&c.gltf_glb, base_dir).map_err(|e| format!("gltf: {e}"))?;
            merge_scene(gltf.scene, gltf.resources, scene, resources, parent, world);
            Ok(())
        }
        b"i3dm" => {
            let c = i3dm::parse(bytes).map_err(|e| e.to_string())?;
            let gltf =
                render_gltf::load_glb(&c.gltf_glb, base_dir).map_err(|e| format!("gltf: {e}"))?;
            merge_instances(&c, &gltf, scene, resources, parent, transform);
            Ok(())
        }
        b"cmpt" => {
            // 内嵌的任意类型都递归走同一个分派（b3dm / i3dm / pnts /
            // 嵌套 cmpt）——对齐 vsgXchange 的通用读取。
            let (_, tiles) = cmpt::parse(bytes).map_err(|e| e.to_string())?;
            for t in tiles {
                load_bytes(
                    &t.bytes,
                    base_dir,
                    transform,
                    geometric_error,
                    scene,
                    resources,
                    parent,
                )?;
            }
            Ok(())
        }
        b"glTF" => {
            // 直接是 GLB 的情况。
            let gltf = render_gltf::load_glb(bytes, base_dir).map_err(|e| format!("gltf: {e}"))?;
            merge_scene(
                gltf.scene,
                gltf.resources,
                scene,
                resources,
                parent,
                transform,
            );
            Ok(())
        }
        b"pnts" => {
            let c = pnts::parse(bytes).map_err(|e| e.to_string())?;
            let rtc = c.rtc_center.unwrap_or([0.0, 0.0, 0.0]);
            let world =
                transform * glam::DMat4::from_translation(DVec3::new(rtc[0], rtc[1], rtc[2]));
            add_point_cloud(&c, geometric_error, scene, resources, parent, world);
            Ok(())
        }
        _ => Err(format!(
            "不认识的 magic：{:?}",
            String::from_utf8_lossy(magic)
        )),
    }
}

/// 把一个 pnts 点云加进场景（`Geometry` 拓扑 = `PointList`）。
///
/// # 节点结构
///
/// ```text
/// parent（场景根）
///   └─ node（local_transform = 平移 RTC_CENTER，radius = 包围半径）
///         └─ payload = Geometry(点云几何)
/// ```
///
/// 点的位置是**相对 RTC_CENTER** 写的，所以要包一层平移——和
/// b3dm 的 `merge_scene(..., offset)` 同理。
///
/// # 颜色
///
/// pnts 的 `RGBA` 写进 `RawVertex.color`（顶点色），着色器里
/// `base = mat_diffuse * texel * vertex_color` —— 于是点的颜色生效。
/// 材质用白色 `diffuse_only`，不抢顶点色。
fn add_point_cloud(
    contents: &pnts::Contents,
    geometric_error: f64,
    scene: &mut Scene,
    resources: &mut render_core::Resources,
    parent: render_core::Handle,
    transform: glam::DMat4,
) -> render_core::Handle {
    let n = contents.point_count;

    // **点精灵**（WebGPU 没有 gl_PointSize —— WGSL 的 builtin 表里没有
    // point_size，`naga-31.0.1/src/front/wgsl/parse/conv.rs`。所以把每个
    // 点展开成一个 **quad**（4 顶点 + 2 三角形）：4 个顶点同一位置、
    // `uv` 存**角坐标** (±1, ±1)。着色器里再按点大小做屏幕空间偏移
    // （见 `render-scene` 的 `vs_main` 的 `point_params` 分支）：
    //   size_px = min(geometricError/depth * depthMultiplier, maxSize)
    // 对齐 Cesium 的 `getPointSizeFromAttenuation`（Cesium.js 157934）和
    // OSG 点精灵（点按贴图/大小渲染）的思路。
    let corners: [[f32; 2]; 4] = [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]];
    let mut vertices = Vec::with_capacity(n * 4);
    let mut indices = Vec::with_capacity(n * 6);
    for i in 0..n {
        let p = contents.positions[i];
        // 颜色：没有 RGBA 时用白色（不改变本色）。
        let color = match contents.colors.get(i) {
            Some(c) => [
                c[0] as f32 / 255.0,
                c[1] as f32 / 255.0,
                c[2] as f32 / 255.0,
                c[3] as f32 / 255.0,
            ],
            None => [1.0, 1.0, 1.0, 1.0],
        };
        for (k, c) in corners.iter().enumerate() {
            // 顶点顺序：本来每次 push 的就是这个角；索引按 4i + k。
            let _ = k;
            vertices.push(render_gpu::RawVertex {
                position: p,
                // 点没有法线（不是面）。给个朝上的（0,0,1）——点云不参与
                // 光照（材质 unlit），这个值只满足顶点布局。
                normal: [0.0, 0.0, 1.0],
                uv: *c,
                color,
            });
        }
        let base = (i * 4) as u32;
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }

    // **unlit**：点云不受光照影响（没有法线，不该吃 Lambert）。
    // 颜色由顶点色提供（`material.unlit` 是白色底，乘顶点色出真颜色）。
    let material = render_core::Material::unlit(glam::Vec4::new(1.0, 1.0, 1.0, 1.0));
    let material_handle = resources.add_material(material);
    let geometry = render_core::Geometry {
        vertices,
        indices,
        material: material_handle,
        texture: None,
        topology: render_gpu::PrimitiveTopology::TriangleList,
        // 点大小衰减参数：maxSize 用 Cesium 的 ADD 瓦片缺省 5；
        // geometricError 用瓦片的（衰减公式的分子）。
        point_size: Some(render_core::PointSize {
            max_size: 5.0,
            geometric_error: geometric_error as f32,
        }),
        instances: None,
        name: "pnts".into(),
    };
    let radius = geometry.bounding_radius();
    let geo_handle = match resources.add_geometry(geometry) {
        Ok(h) => h,
        Err(e) => {
            log::warn!("pnts 几何校验失败：{e}");
            return render_core::Handle::INVALID;
        }
    };

    // 节点：平移 RTC_CENTER。
    let node = render_core::Node {
        local_transform: transform,
        payload: Some(render_core::Payload::Geometry(geo_handle)),
        name: "pnts".into(),
        ..Default::default()
    };
    scene.add_child_with_radius(parent, node, radius)
}

/// 把一个加载好的 gltf 场景（资源池 + 节点）合并进大场景。
///
/// 需要把 gltf 里的 `Handle` 重新映射到新资源池的 `Handle`
/// （两个 `Resources` 是不同的实例）。
fn merge_scene(
    gltf_scene: Scene,
    gltf_resources: render_core::Resources,
    scene: &mut Scene,
    resources: &mut render_core::Resources,
    parent: render_core::Handle,
    transform: glam::DMat4,
) {
    let geo_map = merge_resources(&gltf_resources, resources);
    merge_nodes(&gltf_scene, &geo_map, scene, resources, parent, transform);
}

/// i3dm 的**多实例**合并：资源一次 + 每实例一份节点。
///
/// # 为什么这样做（而不是 GPU instancing）
///
/// 渲染器还没有 instance buffer（`render-scene` 的 draw 带
/// `instances: u32` 但顶点着色器没有实例变换）。这里用「**复制节点**
/// 共享几何」的方式——每个实例一个 `Node`、`local_transform` 不同，
/// 几何（材质/顶点/纹理）是同一份。
///
/// 代价：每实例一次 draw call（几十个实例没问题，几十万个会卡）。
/// GPU instancing 是后话（要动顶点布局/着色器）。
///
/// 每个实例的变换 = 父瓦片累积变换 × 平移(实例位置 + RTC) × 缩放(实例缩放)。
fn merge_instances(
    c: &i3dm::Contents,
    gltf: &render_gltf::LoadedGltf,
    scene: &mut Scene,
    resources: &mut render_core::Resources,
    parent: render_core::Handle,
    transform: glam::DMat4,
) {
    let geo_map = merge_resources(&gltf.resources, resources);

    // 没有实例数据时按「一个默认实例」画（与旧行为一致）。
    let rtc = c.rtc_center.unwrap_or([0.0, 0.0, 0.0]);
    let fallback;
    let instances: &[i3dm::Instance] = if c.instances.is_empty() {
        fallback = [i3dm::Instance::identity()];
        &fallback
    } else {
        &c.instances
    };

    // **GPU instancing**：每个实例一个 4×4 矩阵（列主序，f32）。
    // 矩阵 = 父瓦片累积 transform × translate(位置+RTC) × rotate × scale，
    // 与 vsgXchange 的 else 分支同序。
    let mats: Vec<[[f32; 4]; 4]> = instances
        .iter()
        .map(|inst| {
            let t = glam::DVec3::new(
                inst.position[0] + rtc[0],
                inst.position[1] + rtc[1],
                inst.position[2] + rtc[2],
            );
            let s = inst.scale;
            let r = inst.rotation;
            let rot = glam::DMat4::from_cols(
                glam::DVec4::new(r[0][0], r[0][1], r[0][2], 0.0),
                glam::DVec4::new(r[1][0], r[1][1], r[1][2], 0.0),
                glam::DVec4::new(r[2][0], r[2][1], r[2][2], 0.0),
                glam::DVec4::new(0.0, 0.0, 0.0, 1.0),
            );
            let m = transform
                * glam::DMat4::from_translation(t)
                * rot
                * glam::DMat4::from_scale(glam::DVec3::splat(s));
            // DMat4 → Mat4（f32）：逐轴转成 vec4。
            let col =
                |v: glam::DVec4| glam::Vec4::new(v.x as f32, v.y as f32, v.z as f32, v.w as f32);
            let m32 =
                glam::Mat4::from_cols(col(m.x_axis), col(m.y_axis), col(m.z_axis), col(m.w_axis));
            m32.to_cols_array_2d()
        })
        .collect();

    // **节点只合并一次**（几何共享）——实例化由几何上的 `instances` 数组
    // 表达（GPU instancing）；早先是每个实例复制一份节点（N 个 draw call）。
    merge_nodes(&gltf.scene, &geo_map, scene, resources, parent, transform);

    // 把实例矩阵写到**每个**合并出来的几何上（一个 gltf 可能含多个几何）。
    for h in geo_map.values() {
        if let Some(g) = resources.geometry_mut(*h) {
            g.instances = Some(mats.clone());
        }
    }
}

/// 把 gltf 的**资源**（纹理/材质/几何）并入目标资源池。
///
/// 返回「源几何句柄 → 目标几何句柄」的映射（节点复制时要用）。
/// **资源只合并一次**——i3dm 的 N 个实例共享同一份几何，只有节点不同。
fn merge_resources(
    gltf_resources: &render_core::Resources,
    resources: &mut render_core::Resources,
) -> HashMap<render_core::Handle, render_core::Handle> {
    let mut mat_map: HashMap<render_core::Handle, render_core::Handle> = HashMap::new();
    let mut tex_map: HashMap<render_core::Handle, render_core::Handle> = HashMap::new();

    for (h, t) in gltf_resources.textures_iter() {
        let nh = resources.add_texture(t.clone());
        tex_map.insert(h, nh);
    }

    for (h, m) in gltf_resources.materials() {
        let nh = resources.add_material(*m);
        mat_map.insert(h, nh);
    }

    let mut geo_map: HashMap<render_core::Handle, render_core::Handle> = HashMap::new();
    for (h, g) in gltf_resources.geometries() {
        let mut g2 = g.clone();
        g2.material = mat_map.get(&g.material).copied().unwrap_or(g.material);
        g2.texture = g.texture.and_then(|t| tex_map.get(&t).copied());
        if let Ok(nh) = resources.add_geometry(g2) {
            geo_map.insert(h, nh);
        }
    }
    geo_map
}

/// 按 `geo_map` 把 gltf 场景的**节点**复制到目标场景的 `parent` 下。
///
/// **不重建资源**——几何/材质/纹理共享（由 `merge_resources` 一次性
/// 合并）。i3dm 的 N 个实例就是「同一份 geo_map + N 次 merge_nodes」。
fn merge_nodes(
    gltf_scene: &Scene,
    geo_map: &HashMap<render_core::Handle, render_core::Handle>,
    scene: &mut Scene,
    resources: &render_core::Resources,
    parent: render_core::Handle,
    transform: glam::DMat4,
) {
    let mut visited = std::collections::HashSet::new();
    let root = gltf_scene.root();
    let ctx = CopyCtx {
        dst_resources: resources,
        geo_map,
    };
    copy_nodes(
        gltf_scene,
        root,
        scene,
        parent,
        transform,
        &ctx,
        &mut visited,
    );
}

/// 递归复制 gltf 场景的节点。
///
/// `copy_nodes` 原先有 8 个参数，clippy 报「参数太多（8/7）」。
/// 把「只读的上下文」打包成一个结构体来降参数。
struct CopyCtx<'a> {
    dst_resources: &'a render_core::Resources,
    geo_map: &'a HashMap<render_core::Handle, render_core::Handle>,
}

fn copy_nodes(
    src_scene: &Scene,
    src_node: render_core::Handle,
    dst_scene: &mut Scene,
    dst_parent: render_core::Handle,
    transform: glam::DMat4,
    ctx: &CopyCtx<'_>,
    visited: &mut std::collections::HashSet<render_core::Handle>,
) {
    if !visited.insert(src_node) {
        return;
    }
    let Some(n) = src_scene.get(src_node) else {
        return;
    };

    let mut new_node = n.clone();
    // **应用瓦片的累积变换**（平移 + 旋转 + 缩放——早先只取平移）。
    let t = new_node.local_transform;
    let new_t = transform * t;
    new_node.local_transform = new_t;
    new_node.children.clear();

    // 几何句柄重映射。
    // 用 let-chain 一次匹配（clippy 要求把两层 `if let` 折起来）。
    new_node.payload = match &new_node.payload {
        Some(render_core::Payload::Geometry(gh)) => ctx
            .geo_map
            .get(gh)
            .map(|nh| render_core::Payload::Geometry(*nh)),
        other => *other,
    };

    // **半径从几何的真实包围盒算**，不能写死 10.0。
    //
    // `radius` 用于视锥剔除（`camera.sphere_visible(center, radius)`）：
    // 写死 10.0 对大模型会把它们错误剔除、对超小模型剔不掉。
    let radius = match new_node.payload {
        Some(render_core::Payload::Geometry(gh)) => ctx
            .dst_resources
            .geometry(gh)
            .map(|g| g.bounding_radius())
            .unwrap_or(10.0),
        _ => 10.0,
    };
    let new_handle = dst_scene.add_child_with_radius(dst_parent, new_node, radius);

    for &c in &n.children {
        // 子节点的 local_transform 已经包含父的变换（gltf 自己的层级），
        // 这里传单位矩阵，不再叠加瓦片 transform。
        copy_nodes(
            src_scene,
            c,
            dst_scene,
            new_handle,
            glam::DMat4::IDENTITY,
            ctx,
            visited,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiles3d_dir() -> &'static str {
        concat!(env!("CARGO_MANIFEST_DIR"), "/../../web/tiles3d")
    }

    /// **i3dm 的 N 个实例**——GPU instancing：**1 个几何 + instances 数组**。
    ///
    /// `web/tiles3d/instanced.i3dm` 有 3 个实例（位置不同）。
    /// 加载后：每个 i3dm 的 gltf 几何上挂 `instances: Some(3 个矩阵)`。
    /// 共有 3 个 i3dm 瓦片 → 3 × 3 = **9 个实例矩阵**。
    ///
    /// 对照 vsgXchange：instancing 时是 `vsg::InstanceNode`
    /// （`instanceCount = INSTANCES_LENGTH`）——不是复制 N 份节点。
    ///
    /// 早先这条测试断言的是「9 个实例节点」（复制节点实现）；改成
    /// GPU instancing 后断言改为「instances 数组」——**新行为才是对的**
    /// （对齐 VSG）。
    #[test]
    fn i3dm多个实例用gpu_instancing表达() {
        let loaded = load_tileset(std::path::Path::new(tiles3d_dir())).expect("加载成功");
        // 统计所有几何上的实例矩阵总数。
        let total: usize = loaded
            .resources
            .geometries()
            .map(|(_, g)| g.instances.as_ref().map(|v| v.len()).unwrap_or(0))
            .sum();
        assert_eq!(
            total, 9,
            "3 个 i3dm 瓦片 × 3 实例 = 9 个实例矩阵，实际 {total}"
        );

        // 实例矩阵的平移各不相同（不是复制同一个）。
        let mut translations: Vec<[f32; 4]> = Vec::new();
        for (_, g) in loaded.resources.geometries() {
            if let Some(insts) = &g.instances {
                for m in insts {
                    translations.push(m[3]);
                }
            }
        }
        assert!(translations.len() >= 2, "应至少有 2 个实例");
        assert!(
            (translations[0][0] - translations[1][0]).abs() > 1.0,
            "实例 0/1 的平移应不同：{:?} vs {:?}",
            translations[0],
            translations[1]
        );
    }

    /// **`3DTILES_multiple_contents`**：一个瓦片挂多个 `contents` 都加载。
    ///
    /// 造一个临时 tileset：root 的 `contents` 里放两个 b3dm（红+蓝），
    /// 加载后场景应有 2 个几何节点。
    #[test]
    fn multiple_contents都加载() {
        let tmp = std::env::temp_dir().join("earth_rs_multiple_contents");
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).expect("建临时目录");
        // 复制两个真实 b3dm。
        for (src, dst) in [("red.b3dm", "a.b3dm"), ("blue.b3dm", "b.b3dm")] {
            let from = std::path::Path::new(tiles3d_dir()).join(src);
            let to = tmp.join(dst);
            std::fs::copy(&from, &to).expect("拷贝 b3dm");
        }
        let tileset = r#"{
            "asset": {"version": "1.0"},
            "extensionsUsed": ["3DTILES_multiple_contents"],
            "root": {
                "boundingVolume": {"sphere": [0, 0, 0, 10000000]},
                "geometricError": 0,
                "contents": [
                    {"uri": "a.b3dm"},
                    {"uri": "b.b3dm"}
                ]
            }
        }"#;
        std::fs::write(tmp.join("tileset.json"), tileset).expect("写 tileset.json");

        let loaded = load_tileset(&tmp).expect("加载成功");
        assert_eq!(loaded.stats.contents_loaded, 2, "两个 contents 都应加载");
        assert!(
            loaded.stats.errors.is_empty(),
            "不应有错误：{:?}",
            loaded.stats.errors
        );
        // 场景里有 2 个带几何的节点。
        let n = loaded
            .scene
            .nodes()
            .iter()
            .filter(|(_, n)| n.payload.is_some())
            .count();
        assert!(n >= 2, "应有 >= 2 个几何节点，实际 {n}");
    }

    /// **i3dm 的旋转进到节点 transform 里**（`merge_instances` 乘了旋转矩阵）。
    ///
    /// 造一个带 `NORMAL_UP`/`NORMAL_RIGHT` 的 i3dm（glb 段借真实
    /// `instanced.i3dm` 的）：1 实例、位置 (0,0,0)、
    /// up=(0,0,1)、right=(0,1,0)（绕 Z 转 90°）。
    /// 加载后节点的 `local_transform` 的 **x_axis 应是 (0,1,0)**
    /// （旋转矩阵第一列 = right）。
    #[test]
    fn i3dm旋转进到节点transform() {
        // 读真实 instanced.i3dm 的 glb 段。
        let real = std::fs::read(std::path::Path::new(tiles3d_dir()).join("instanced.i3dm"))
            .expect("读 instanced.i3dm");
        let ftj = u32::from_le_bytes(real[12..16].try_into().unwrap()) as usize;
        let ftb = u32::from_le_bytes(real[16..20].try_into().unwrap()) as usize;
        let btj = u32::from_le_bytes(real[20..24].try_into().unwrap()) as usize;
        let btb = u32::from_le_bytes(real[24..28].try_into().unwrap()) as usize;
        let glb_off = 32 + ftj + ftb + btj + btb;
        let glb = &real[glb_off..];

        // 造 ft：1 实例；POSITION 在 0，NORMAL_UP 在 12，NORMAL_RIGHT 在 24。
        let mut bin = Vec::new();
        for v in [0.0f32, 0.0, 0.0] {
            bin.extend_from_slice(&v.to_le_bytes());
        }
        for v in [0.0f32, 0.0, 1.0] {
            bin.extend_from_slice(&v.to_le_bytes());
        }
        for v in [0.0f32, 1.0, 0.0] {
            bin.extend_from_slice(&v.to_le_bytes());
        }
        let ft = r#"{"INSTANCES_LENGTH":1,"POSITION":{"byteOffset":0},"NORMAL_UP":{"byteOffset":12},"NORMAL_RIGHT":{"byteOffset":24}}"#;
        let total = 32 + ft.len() + bin.len() + glb.len();
        let mut i3dm = Vec::new();
        i3dm.extend_from_slice(b"i3dm");
        i3dm.extend_from_slice(&1u32.to_le_bytes());
        i3dm.extend_from_slice(&(total as u32).to_le_bytes());
        i3dm.extend_from_slice(&(ft.len() as u32).to_le_bytes());
        i3dm.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        i3dm.extend_from_slice(&0u32.to_le_bytes());
        i3dm.extend_from_slice(&0u32.to_le_bytes());
        i3dm.extend_from_slice(&1u32.to_le_bytes()); // gltfFormat=1
        i3dm.extend_from_slice(ft.as_bytes());
        i3dm.extend_from_slice(&bin);
        i3dm.extend_from_slice(glb);

        let tmp = std::env::temp_dir().join("earth_rs_i3dm_rot");
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).expect("建临时目录");
        std::fs::write(tmp.join("rot.i3dm"), &i3dm).expect("写 i3dm");
        let tileset = r#"{
            "asset": {"version": "1.0"},
            "root": {
                "boundingVolume": {"sphere": [0, 0, 0, 10000000]},
                "geometricError": 0,
                "content": {"uri": "rot.i3dm"}
            }
        }"#;
        std::fs::write(tmp.join("tileset.json"), tileset).expect("写 tileset.json");

        let loaded = load_tileset(&tmp).expect("加载");
        assert!(
            loaded.stats.errors.is_empty(),
            "不应有错：{:?}",
            loaded.stats.errors
        );

        // **GPU instancing**：旋转在**实例矩阵**里（不是节点 transform）。
        // 实例矩阵列主序：m[0] 是第 0 列（x 轴）——应是旋转矩阵的 right 列
        // = (0,1,0)。
        let mut found = false;
        for (_, g) in loaded.resources.geometries() {
            if let Some(insts) = &g.instances {
                for m in insts {
                    let col0 = m[0];
                    if (col0[0] - 0.0).abs() < 1e-6
                        && (col0[1] - 1.0).abs() < 1e-6
                        && (col0[2] - 0.0).abs() < 1e-6
                    {
                        found = true;
                        break;
                    }
                }
            }
            if found {
                break;
            }
        }
        assert!(
            found,
            "实例矩阵的第 0 列（x 轴）应是 (0,1,0)（旋转的 right 列）"
        );
    }

    /// **i3dm 的实例矩阵要乘瓦片的 transform**（tile.transform + 累积）。
    ///
    /// 造 tileset：root 有 transform（平移 (1000,0,0)）+ content =
    /// 真实 `instanced.i3dm`（3 个实例，位置约 -1080278 等）。
    /// 实例矩阵的平移（w 列）应是 1000 + 位置。
    ///
    /// 变异验证：不乘 transform → x 变成 -1080278（少 1000）→ FAILED。
    #[test]
    fn i3dm实例矩阵乘瓦片transform() {
        let real = std::fs::read(std::path::Path::new(tiles3d_dir()).join("instanced.i3dm"))
            .expect("读 instanced.i3dm");
        let tmp = std::env::temp_dir().join("earth_rs_i3dm_tf");
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).expect("建临时目录");
        std::fs::write(tmp.join("instanced.i3dm"), &real).expect("写 i3dm");
        // root transform：平移 (1000,0,0)（列主序最后一行是平移）。
        let tileset = r#"{
            "asset": {"version": "1.0"},
            "root": {
                "boundingVolume": {"sphere": [0, 0, 0, 10000000]},
                "geometricError": 0,
                "transform": [1,0,0,0, 0,1,0,0, 0,0,1,0, 1000,0,0,1],
                "content": {"uri": "instanced.i3dm"}
            }
        }"#;
        std::fs::write(tmp.join("tileset.json"), tileset).expect("写 tileset.json");

        let loaded = load_tileset(&tmp).expect("加载");
        let mut xs: Vec<f32> = Vec::new();
        for (_, g) in loaded.resources.geometries() {
            if let Some(insts) = &g.instances {
                for m in insts {
                    xs.push(m[3][0]); // w 列 x = 平移 x
                }
            }
        }
        assert_eq!(xs.len(), 3, "应 3 个实例矩阵");
        // 第 0 个实例的原始位置来自 i3dm 的 POSITION（从解析结果取，
        // 不写死数字）；+ transform 的 1000。
        let parsed = crate::i3dm::parse(&real).expect("解析 i3dm");
        let expect = parsed.instances[0].position[0] as f32 + 1000.0;
        assert!(
            (xs[0] - expect).abs() < 1.0,
            "实例矩阵的平移应含 tile.transform 的 +1000：期望 {expect}，实际 {}",
            xs[0]
        );
    }

    /// **cmpt 内嵌任意类型**（不只是 b3dm）：pnts 也能装进 cmpt。
    ///
    /// 对齐 vsgXchange 的 `cmpt.cpp`（用通用读，不限定 b3dm）。
    #[test]
    fn cmpt内嵌pnts也能加载() {
        // 造 cmpt：内嵌一个真实 cloud.pnts + 一个真实 red.b3dm。
        let pnts_bytes = std::fs::read(std::path::Path::new(tiles3d_dir()).join("cloud.pnts"))
            .expect("读 cloud.pnts");
        let b3dm_bytes = std::fs::read(std::path::Path::new(tiles3d_dir()).join("red.b3dm"))
            .expect("读 red.b3dm");
        let mut cmpt = Vec::new();
        cmpt.extend_from_slice(b"cmpt");
        cmpt.extend_from_slice(&1u32.to_le_bytes());
        cmpt.extend_from_slice(&0u32.to_le_bytes()); // byteLength 占位
        let tiles_len = pnts_bytes.len() + b3dm_bytes.len();
        cmpt.extend_from_slice(&(tiles_len as u32).to_le_bytes());
        cmpt.extend_from_slice(&pnts_bytes);
        cmpt.extend_from_slice(&b3dm_bytes);
        let total = cmpt.len() as u32;
        cmpt[8..12].copy_from_slice(&total.to_le_bytes());

        let tmp = std::env::temp_dir().join("earth_rs_cmpt_nested");
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).expect("建临时目录");
        std::fs::write(tmp.join("mix.cmpt"), &cmpt).expect("写 cmpt");
        let tileset = r#"{
            "asset": {"version": "1.0"},
            "root": {
                "boundingVolume": {"sphere": [0, 0, 0, 10000000]},
                "geometricError": 0,
                "content": {"uri": "mix.cmpt"}
            }
        }"#;
        std::fs::write(tmp.join("tileset.json"), tileset).expect("写 tileset.json");

        let loaded = load_tileset(&tmp).expect("加载成功");
        assert!(
            loaded.stats.errors.is_empty(),
            "cmpt 内嵌 pnts 与 b3dm 都应加载成功：{:?}",
            loaded.stats.errors
        );
        // 场景里应有 pnts 节点（说明 pnts 被递归处理了）。
        let has_pnts = loaded.scene.nodes().iter().any(|(_, n)| n.name == "pnts");
        assert!(has_pnts, "cmpt 内嵌的 pnts 应被加载为点云节点");
    }

    /// pnts 也能通过 `load_tileset`（一次性加载）加载。
    #[test]
    fn pnts能通过load_tileset加载() {
        let loaded = load_tileset(std::path::Path::new(tiles3d_dir())).expect("加载成功");
        // 无错误（之前 cloud.pnts 会报「不认识的 magic」）。
        assert!(
            loaded.stats.errors.is_empty(),
            "不应有加载错误，实际 {:?}",
            loaded.stats.errors
        );
        // 场景里有点云节点（name == "pnts"）。
        let n = loaded
            .scene
            .nodes()
            .iter()
            .filter(|(_, n)| n.name == "pnts")
            .count();
        assert_eq!(n, 1, "应有一个点云节点");
    }
}

#[cfg(test)]
mod implicit_expand_tests {
    use super::*;

    /// **`load_tileset` 的 implicit 路径**：读 `.subtree`（单文件二进制）展开。
    ///
    /// 造一个临时目录：
    /// - tileset.json：root 带 `3DTILES_implicit_tiling`，boundingVolume=box，
    ///   content.uri 模板 `{level}/{x}/{y}.b3dm`
    /// - `0/0/0.subtree`：subtree JSON + binary（tile 5 位全 1，content 5 位全 1，
    ///   childSubtree 16 位全 0）
    ///
    /// 断言：root 上有 4 个 level1 子（含 content uri 模板替换）。
    #[test]
    fn load_tileset走implicit展开() {
        let tmp = std::env::temp_dir().join("earth_rs_implicit_expand");
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(tmp.join("0/0")).expect("建目录");

        let tileset = r#"{
            "asset": {"version": "1.1"},
            "geometricError": 1000,
            "root": {
                "boundingVolume": {"box": [0,0,0, 1,0,0, 0,1,0, 0,0,1]},
                "geometricError": 1000,
                "refine": "REPLACE",
                "extensions": {
                    "3DTILES_implicit_tiling": {
                        "subdivisionScheme": "QUADTREE",
                        "subtreeLevels": 2,
                        "maximumLevel": 2,
                        "subtrees": {"uri": "{level}/{x}/{y}.subtree"},
                        "content": {"uri": "{level}/{x}/{y}.b3dm"}
                    }
                }
            }
        }"#;
        std::fs::write(tmp.join("tileset.json"), tileset).expect("写 tileset");

        // 写 .subtree 单文件：magic "subtree" + u64 jsonLen + u64 binLen + json + bin
        let subtree_json = r#"{"tileAvailability":{"bitstream":0},"contentAvailability":[{"bitstream":1}],"childSubtreeAvailability":{"bitstream":2},"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":1},{"buffer":0,"byteOffset":1,"byteLength":1},{"buffer":0,"byteOffset":2,"byteLength":2}]}"#;
        let binary: [u8; 4] = [0b0001_1111, 0b0001_1111, 0, 0];
        // Cesium 的 .subtree 头（`parseSubtreeChunks`）：
        // magic(4) + version(4) + jsonLen(u32) + pad(4) + binLen(u32) + pad(4)
        let mut sb = Vec::new();
        sb.extend_from_slice(b"subt"); // magic（4 字节，Cesium IMPLICIT_SUBTREE = "subt"）
        sb.extend_from_slice(&1u32.to_le_bytes()); // version
        sb.extend_from_slice(&(subtree_json.len() as u32).to_le_bytes());
        sb.extend_from_slice(&0u32.to_le_bytes()); // pad
        sb.extend_from_slice(&(binary.len() as u32).to_le_bytes());
        sb.extend_from_slice(&0u32.to_le_bytes()); // pad
        sb.extend_from_slice(subtree_json.as_bytes());
        sb.extend_from_slice(&binary);
        std::fs::write(tmp.join("0/0/0.subtree"), &sb).expect("写 subtree");

        let loaded = load_tileset(&tmp).expect("加载 implicit tileset");
        // content 的 b3dm 文件不存在 → 加载会 skip；但 stats 会记录内容尝试。
        // 只要不报 implicit 错误、且 tiles_visited 统计把 4 个子也算上即可。
        // 这里主要验证「implicit 展开成功、没有返回 Implicit 错误」。
        assert!(loaded.stats.contents_loaded == 0, "b3dm 不存在不应加载成功");
        assert!(
            loaded.stats.errors.iter().all(|e| !e.contains("implicit")),
            "不应有 implicit 错误：{:?}",
            loaded.stats.errors
        );
        // 展开后应有 5 个瓦片被访问（根 + 4 个 level1 子）。
        assert_eq!(
            loaded.stats.tiles_visited, 5,
            "展开后应访问 5 个瓦片（根 + 4 level1），实际 {}",
            loaded.stats.tiles_visited
        );
        std::fs::remove_dir_all(&tmp).ok();
    }
}
