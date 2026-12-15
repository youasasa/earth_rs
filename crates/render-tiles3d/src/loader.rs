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
    scene: &mut Scene,
    resources: &mut render_core::Resources,
) -> Result<render_core::Handle, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("读文件失败：{e}"))?;
    if bytes.len() < 4 {
        return Err("文件太短".into());
    }
    let magic = &bytes[0..4];
    let parent = scene.root();

    // 记录合并前后的几何数，最后返回新加入的最后一个句柄。
    let before = resources.geometry_count();

    match magic {
        b"b3dm" => {
            let c = b3dm::parse(&bytes).map_err(|e| e.to_string())?;
            let rtc = c.rtc_center.unwrap_or([0.0, 0.0, 0.0]);
            let world =
                transform * glam::DMat4::from_translation(DVec3::new(rtc[0], rtc[1], rtc[2]));
            let gltf = render_gltf::load_glb(&c.gltf_glb, path.parent())
                .map_err(|e| format!("gltf: {e}"))?;
            merge_scene(gltf.scene, gltf.resources, scene, resources, parent, world);
        }
        b"i3dm" => {
            let c = i3dm::parse(&bytes).map_err(|e| e.to_string())?;
            let inst = c.first_instance.unwrap_or(i3dm::Instance {
                position: [0.0, 0.0, 0.0],
                scale: 1.0,
            });
            let rtc = c.rtc_center.unwrap_or([0.0, 0.0, 0.0]);
            let t = DVec3::new(
                inst.position[0] + rtc[0],
                inst.position[1] + rtc[1],
                inst.position[2] + rtc[2],
            );
            let world = transform * glam::DMat4::from_translation(t);
            let gltf = render_gltf::load_glb(&c.gltf_glb, path.parent())
                .map_err(|e| format!("gltf: {e}"))?;
            merge_scene(gltf.scene, gltf.resources, scene, resources, parent, world);
        }
        b"cmpt" => {
            let (_, tiles) = cmpt::parse(&bytes).map_err(|e| e.to_string())?;
            for t in tiles {
                if t.magic == *b"b3dm" {
                    let c = b3dm::parse(&t.bytes).map_err(|e| e.to_string())?;
                    let rtc = c.rtc_center.unwrap_or([0.0, 0.0, 0.0]);
                    let world = transform
                        * glam::DMat4::from_translation(DVec3::new(rtc[0], rtc[1], rtc[2]));
                    let gltf = render_gltf::load_glb(&c.gltf_glb, path.parent())
                        .map_err(|e| format!("gltf: {e}"))?;
                    merge_scene(gltf.scene, gltf.resources, scene, resources, parent, world);
                }
            }
        }
        b"glTF" => {
            let gltf =
                render_gltf::load_glb(&bytes, path.parent()).map_err(|e| format!("gltf: {e}"))?;
            merge_scene(
                gltf.scene,
                gltf.resources,
                scene,
                resources,
                parent,
                transform,
            );
        }
        b"pnts" => {
            // **点云**：解析出 N 个点 → 一个 `Geometry`（PointList 拓扑）。
            let c = pnts::parse(&bytes).map_err(|e| e.to_string())?;
            let rtc = c.rtc_center.unwrap_or([0.0, 0.0, 0.0]);
            let world =
                transform * glam::DMat4::from_translation(DVec3::new(rtc[0], rtc[1], rtc[2]));
            let handle = add_point_cloud(&c, scene, resources, parent, world);
            // 注意：`before` 判断在函数末尾是 `geometry_count > before`
            // （点云也算一个几何），所以这里会走「成功」分支。
            let _ = handle;
        }
        _ => {
            return Err(format!(
                "不认识的 magic：{:?}",
                String::from_utf8_lossy(magic)
            ));
        }
    }

    if resources.geometry_count() > before {
        // 返回最后加入的那个几何的句柄（`geometries()` 迭代器给句柄）。
        let handle = resources
            .geometries()
            .map(|(h, _)| h)
            .last()
            .unwrap_or(render_core::Handle::INVALID);
        Ok(handle)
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

    if let Some(content) = &tile.content
        && let Some(uri) = &content.uri
    {
        let path = dir.join(uri);
        match load_content(&path, my_transform, scene, resources, parent) {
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

/// 加载一个瓦片内容（b3dm / i3dm / cmpt / 直接 glb）。
fn load_content(
    path: &Path,
    transform: glam::DMat4,
    scene: &mut Scene,
    resources: &mut render_core::Resources,
    parent: render_core::Handle,
) -> Result<(), String> {
    let bytes = std::fs::read(path).map_err(|e| format!("读文件失败：{e}"))?;

    if bytes.len() < 4 {
        return Err("文件太短".into());
    }
    let magic = &bytes[0..4];

    match magic {
        b"b3dm" => {
            let c = b3dm::parse(&bytes).map_err(|e| e.to_string())?;
            // **RTC_CENTER 是相对中心**（b3dm.cpp:188 把它包成平移）。
            let rtc = c.rtc_center.unwrap_or([0.0, 0.0, 0.0]);
            let world =
                transform * glam::DMat4::from_translation(DVec3::new(rtc[0], rtc[1], rtc[2]));
            let gltf = render_gltf::load_glb(&c.gltf_glb, path.parent())
                .map_err(|e| format!("gltf: {e}"))?;
            merge_scene(gltf.scene, gltf.resources, scene, resources, parent, world);
            Ok(())
        }
        b"i3dm" => {
            let c = i3dm::parse(&bytes).map_err(|e| e.to_string())?;
            // **仅取第一个实例**（渲染器没有实例化，见 i3dm.rs 文档）。
            let inst = c.first_instance.unwrap_or(i3dm::Instance {
                position: [0.0, 0.0, 0.0],
                scale: 1.0,
            });
            let rtc = c.rtc_center.unwrap_or([0.0, 0.0, 0.0]);
            let t = DVec3::new(
                inst.position[0] + rtc[0],
                inst.position[1] + rtc[1],
                inst.position[2] + rtc[2],
            );
            let world = transform * glam::DMat4::from_translation(t);
            let gltf = render_gltf::load_glb(&c.gltf_glb, path.parent())
                .map_err(|e| format!("gltf: {e}"))?;
            merge_scene(gltf.scene, gltf.resources, scene, resources, parent, world);
            Ok(())
        }
        b"cmpt" => {
            let (_, tiles) = cmpt::parse(&bytes).map_err(|e| e.to_string())?;
            for t in tiles {
                if t.magic == *b"b3dm" {
                    let c = b3dm::parse(&t.bytes).map_err(|e| e.to_string())?;
                    let rtc = c.rtc_center.unwrap_or([0.0, 0.0, 0.0]);
                    let world = transform
                        * glam::DMat4::from_translation(DVec3::new(rtc[0], rtc[1], rtc[2]));
                    let gltf = render_gltf::load_glb(&c.gltf_glb, path.parent())
                        .map_err(|e| format!("gltf: {e}"))?;
                    merge_scene(gltf.scene, gltf.resources, scene, resources, parent, world);
                }
                // 其他内嵌类型（i3dm / pnts）：暂不处理。
            }
            Ok(())
        }
        b"glTF" => {
            // 直接是 GLB 的情况。
            let gltf =
                render_gltf::load_glb(&bytes, path.parent()).map_err(|e| format!("gltf: {e}"))?;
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
    scene: &mut Scene,
    resources: &mut render_core::Resources,
    parent: render_core::Handle,
    transform: glam::DMat4,
) -> render_core::Handle {
    let n = contents.point_count;
    let mut vertices = Vec::with_capacity(n);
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
        vertices.push(render_gpu::RawVertex {
            position: p,
            // 点没有法线（不是面）。给个朝上的（0,0,1）——点云不参与
            // 光照（材质 emissive），这个值只满足顶点布局。
            normal: [0.0, 0.0, 1.0],
            uv: [0.0, 0.0],
            color,
        });
    }

    // 索引：点云的每个点一条「点」记录（顶点索引 0..n）。
    let indices: Vec<u32> = (0..n as u32).collect();

    // **unlit**：点云不受光照影响（没有法线，不该吃 Lambert）。
    // 颜色由顶点色提供（`material.unlit` 是白色底，乘顶点色出真颜色）。
    let material = render_core::Material::unlit(glam::Vec4::new(1.0, 1.0, 1.0, 1.0));
    let material_handle = resources.add_material(material);
    let geometry = render_core::Geometry {
        vertices,
        indices,
        material: material_handle,
        texture: None,
        topology: render_gpu::PrimitiveTopology::PointList,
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
    // 建立旧句柄 → 新句柄的映射。
    let mut mat_map: HashMap<render_core::Handle, render_core::Handle> = HashMap::new();
    let mut tex_map: HashMap<render_core::Handle, render_core::Handle> = HashMap::new();

    // 纹理先入池（几何会引用它们）。
    for (h, t) in gltf_resources.textures_iter() {
        let nh = resources.add_texture(t.clone());
        tex_map.insert(h, nh);
    }

    // 材质。
    for (h, m) in gltf_resources.materials() {
        let nh = resources.add_material(*m);
        mat_map.insert(h, nh);
    }

    // 几何：重映射材质与纹理句柄。
    let mut geo_map: HashMap<render_core::Handle, render_core::Handle> = HashMap::new();
    for (h, g) in gltf_resources.geometries() {
        let mut g2 = g.clone();
        g2.material = mat_map.get(&g.material).copied().unwrap_or(g.material);
        g2.texture = g.texture.and_then(|t| tex_map.get(&t).copied());
        if let Ok(nh) = resources.add_geometry(g2) {
            geo_map.insert(h, nh);
        }
    }

    // 节点：遍历 gltf 场景，把带几何的节点加到 parent 下（带偏移）。
    let mut visited = std::collections::HashSet::new();
    let root = gltf_scene.root();
    let ctx = CopyCtx {
        dst_resources: resources,
        geo_map: &geo_map,
    };
    copy_nodes(
        &gltf_scene,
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
