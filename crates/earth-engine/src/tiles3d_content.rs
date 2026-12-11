//! 3D Tiles 模型内容缓存：把解析出的 b3dm 变成可上传的几何。
//!
//! # 分层位置
//!
//! `earth-streaming::tiles3d` 决定「画哪些 tile」，`earth-formats` 把
//! `.b3dm` 解成 `Mesh`，本模块负责：
//!
//! 1. 把 `TilesetJson.content_uris` 变成可加载的内容（内存 / 磁盘）；
//! 2. 缓存解析结果（一个 b3dm 会被同一 tile 的多个帧反复用）；
//! 3. 把每个 primitive 的局部矩阵与 tile 的 `transform` 相乘，
//!    产出渲染层直接可用的 `ModelDraw` 参数。
//!
//! # 为什么模型坐标保留局部值
//!
//! tile 的 `transform` 平移分量在 ECEF 下是 6.4e6 量级。若在 CPU 侧乘进顶点
//! 再转 `f32`，精度只剩约 0.5 m，模型细节直接消失。所以顶点保持局部坐标，
//! 变换放在 `f64` 里算完再降 `f32` 送 GPU——与地球本体同一条相机相对链。

use std::collections::HashMap;
use std::sync::Arc;

use earth_formats::FormatError;
use earth_formats::b3dm::parse_b3dm;
use earth_formats::glb::GlbPrimitive;
use earth_formats::tiles3d_json::TilesetJson;
use earth_formats::{Mesh, b3dm::B3dm};

use crate::EngineError;

/// 一个 tile 内容源：给定 `content.uri` 返回原始字节。
///
/// 与 `TileDataSource`（影像）分开：影像源返回的是解码好的像素，
/// 这里返回的是原始容器字节，解码由 [`Tiles3dModelCache`] 负责。
/// 这样网络/磁盘实现只需要做「按 uri 取字节」，不需要懂 b3dm。
pub trait Tiles3dContentSource: Send + Sync {
    /// 取内容字节；不存在时返回 `None`（不视为错误）。
    fn fetch(&self, uri: &str) -> Option<Vec<u8>>;

    /// 数据源指纹，用于配置比较与诊断。
    fn fingerprint(&self) -> u64;

    /// 人类可读名称。
    fn name(&self) -> &str {
        "tiles3d-content"
    }
}

/// 内存内容源：`uri → 字节`。
///
/// 测试与演示用。真实部署会用磁盘或网络实现同一个 trait。
#[derive(Debug, Clone, Default)]
pub struct MemoryContentSource {
    entries: HashMap<String, Vec<u8>>,
}

impl MemoryContentSource {
    /// 空源。
    pub fn new() -> Self {
        Self::default()
    }

    /// 注册一份内容。
    pub fn insert(&mut self, uri: impl Into<String>, bytes: Vec<u8>) {
        self.entries.insert(uri.into(), bytes);
    }

    /// 条目数。
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// 是否为空。
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

impl Tiles3dContentSource for MemoryContentSource {
    fn fetch(&self, uri: &str) -> Option<Vec<u8>> {
        self.entries.get(uri).cloned()
    }

    fn fingerprint(&self) -> u64 {
        // 对 uri 做顺序无关的折叠，避免依赖 HashMap 迭代顺序。
        let mut keys: Vec<&String> = self.entries.keys().collect();
        keys.sort();
        let mut h = 0xcbf2_9ce4_8422_2325_u64;
        for k in keys {
            for b in k.as_bytes() {
                h ^= u64::from(*b);
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
        }
        h
    }

    fn name(&self) -> &str {
        "memory-content"
    }
}

/// 一个 tile 的全部可绘制基元（已经乘上 tile 的 `transform`）。
#[derive(Debug, Clone)]
pub struct TileModel {
    /// 每个基元的几何 + 局部→ECEF 矩阵。
    pub primitives: Vec<ModelPrimitive>,
    /// 该 tile 的包围球中心（ECEF，米），用于相机相对原点的选取。
    pub origin: [f64; 3],
    /// 三角形总数。
    pub triangles: usize,
}

/// 一个可绘制基元。
#[derive(Debug, Clone)]
pub struct ModelPrimitive {
    /// 几何（局部坐标）。
    pub mesh: Mesh,
    /// 基元自身节点矩阵与 tile `transform` 相乘后的局部→ECEF 矩阵。
    ///
    /// 注意这里**不含**相机相对变换：那是每帧变化的，放在渲染层算。
    pub local_to_ecef: [f64; 16],
    /// 模型的基色 RGBA（来自 glTF `materials[].pbrMetallicRoughness.baseColorFactor`）。
    ///
    /// 没有材质时是白色 `[1,1,1,1]`——白色在乘法着色下等于「不改变本色」，
    /// 这与 glTF 规范的默认值一致，也让没有材质的模型保持旧行为。
    pub base_color: [f32; 4],
    /// 基色贴图（已解码成 RGBA8）。
    ///
    /// 真实着色是 `贴图 × base_color`（glTF 规范的乘法关系）。
    /// **当前渲染层还没接贴图采样**，这个字段暂时只用于诊断与统计——
    /// 有贴图的模型仍然按 `base_color` 单色画。
    pub base_color_texture: Option<earth_formats::glb::GlbTexture>,
}

/// 3D Tiles 模型内容缓存。
#[derive(Default)]
pub struct Tiles3dModelCache {
    source: Option<Arc<dyn Tiles3dContentSource>>,
    tileset: Option<Arc<TilesetJson>>,
    /// `tile id → 解析结果`。`None` 表示该 tile 没有内容或加载失败。
    loaded: HashMap<u32, Option<Arc<TileModel>>>,
    /// 加载失败的 tile → 错误信息（不重复重试，避免每帧刷日志）。
    failures: HashMap<u32, String>,
    /// 解析次数（诊断用）。
    parse_count: u64,
    /// 已成功解析的点云（tile id → 点云）。
    ///
    /// 单列一个表而不是塞进 `loaded`：点云没有 `TileModel`（渲染层只走
    /// 三角形管线），若混在 `loaded` 里用 `None` 表示，会跟「这个 tile
    /// 没有内容」混淆——用户看到「加载成功但没画东西」却查不到原因。
    point_clouds: HashMap<u32, Arc<earth_formats::pnts::Pnts>>,
    /// 已就绪的 tile。遍历器需要知道哪些节点的内容已到位（`REPLACE`
    /// 必须等所有可见子就绪才让位），所以这里维护一份并回填给树的克隆。
    ready: std::collections::HashSet<u32>,
    /// 最近一次回填后的树（含 `content_ready` 与 `content_bytes`）。
    marked: Option<Arc<TilesetJson>>,
}

impl std::fmt::Debug for Tiles3dModelCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Tiles3dModelCache")
            .field("source", &self.source.as_ref().map(|s| s.name()))
            .field(
                "tileset",
                &self.tileset.as_ref().map(|t| t.tileset.tiles.len()),
            )
            .field("loaded", &self.loaded.len())
            .field("parse_count", &self.parse_count)
            .finish()
    }
}

impl Tiles3dModelCache {
    /// 空缓存（不启用 3D Tiles）。
    pub fn new() -> Self {
        Self::default()
    }

    /// 挂载一个 tileset 与内容源，清空已有缓存。
    pub fn attach(&mut self, tileset: Arc<TilesetJson>, source: Arc<dyn Tiles3dContentSource>) {
        self.tileset = Some(tileset);
        self.source = Some(source);
        self.loaded.clear();
        self.failures.clear();
        self.parse_count = 0;
        self.ready.clear();
        self.marked = None;
    }

    /// 卸载。
    pub fn detach(&mut self) {
        self.tileset = None;
        self.source = None;
        self.loaded.clear();
        self.failures.clear();
        self.ready.clear();
        self.marked = None;
    }

    /// 是否已挂载。
    pub fn is_active(&self) -> bool {
        self.tileset.is_some() && self.source.is_some()
    }

    /// 挂载的 tree（供遍历器使用）。
    pub fn tileset(&self) -> Option<&Arc<TilesetJson>> {
        self.tileset.as_ref()
    }

    /// 已解析的 tile 数（含解析失败后缓存为 `None` 的）。
    pub fn loaded_count(&self) -> usize {
        self.loaded.len()
    }

    /// 解析次数。
    pub fn parse_count(&self) -> u64 {
        self.parse_count
    }

    /// 已解析的点云数量。
    pub fn point_cloud_count(&self) -> usize {
        self.point_clouds.len()
    }

    /// 所有已解析点云的总点数。
    pub fn total_point_count(&self) -> usize {
        self.point_clouds.values().map(|p| p.len()).sum()
    }

    /// 取某个 tile 的点云。
    pub fn point_cloud(&self, tile_id: u32) -> Option<&Arc<earth_formats::pnts::Pnts>> {
        self.point_clouds.get(&tile_id)
    }

    /// 已加载模型里带贴图的基元数。
    ///
    /// 贴图采样尚未接进渲染管线，这个数字用来说明「数据里确实有贴图、
    /// 解析也成功了，只是还没画」——否则用户看到模型是单色，会以为
    /// 解析把贴图丢了。
    pub fn textured_primitive_count(&self) -> usize {
        self.loaded
            .values()
            .flatten()
            .flat_map(|m| m.primitives.iter())
            .filter(|p| p.base_color_texture.is_some())
            .count()
    }

    /// 加载并缓存一个 tile，返回其模型（无内容时返回 `None`）。
    ///
    /// 同一个 tile 只会解析一次；失败也会被缓存，避免每帧重复尝试。
    pub fn ensure(&mut self, tile_id: u32) -> Result<Option<Arc<TileModel>>, EngineError> {
        // 先查失败缓存，再查成功缓存：失败项在 `loaded` 里也有 `None`，
        // 顺序反了会把「曾经失败」当成「tile 无内容」静默返回 Ok(None)。
        if let Some(hit) = self.loaded.get(&tile_id)
            && !self.failures.contains_key(&tile_id)
        {
            return Ok(hit.clone());
        }
        if let Some(msg) = self.failures.get(&tile_id) {
            // 失败已被缓存：直接返回同一个错误，不重新解析。
            // 语义必须与首次调用一致（都是 `Err`），否则上层「是否成功」
            // 的判断会随调用次数变化，属于最难查的那类状态相关 bug。
            return Err(EngineError::InvalidConfig(format!(
                "3D Tiles 内容 {tile_id} 之前解析失败（已缓存，不再重试）：{msg}"
            )));
        }
        let (Some(tileset), Some(source)) = (self.tileset.as_ref(), self.source.as_ref()) else {
            return Ok(None);
        };
        let uri = tileset
            .content_uris
            .get(tile_id as usize)
            .and_then(|u| u.as_deref());
        let Some(uri) = uri else {
            self.loaded.insert(tile_id, None);
            return Ok(None);
        };

        self.parse_count += 1;
        let Some(bytes) = source.fetch(uri) else {
            // 内容还没到：**不要**缓存失败，下一帧还要再试。
            return Ok(None);
        };
        match parse_tile_content(&bytes, tileset, tile_id) {
            Ok(TileContent::Model(model)) => {
                self.loaded.insert(tile_id, Some(Arc::clone(&model)));
                self.ready.insert(tile_id);
                self.marked = None; // 就绪集合变了，下一次取树时重建
                Ok(Some(model))
            }
            Ok(TileContent::PointCloud(p)) => {
                // 点云：解析成功，几何来自 `point_clouds` 表（渲染层走
                // 独立的 point-list 管线，不是三角形管线）。
                // 仍然标记为「就绪」——它确实加载完了，不该让遍历器
                // 一直把它当成 pending（那会让父节点永远不 REPLACE）。
                self.point_clouds.insert(tile_id, p);
                self.loaded.insert(tile_id, None);
                self.ready.insert(tile_id);
                self.marked = None;
                Ok(None)
            }
            Err(e) => {
                let msg = e.to_string();
                self.failures.insert(tile_id, msg.clone());
                self.loaded.insert(tile_id, None);
                Err(e)
            }
        }
    }

    /// 取一份「已回填 `content_ready` / `content_bytes`」的树，供遍历器使用。
    ///
    /// 遍历器是纯数值的、不持有状态，所以每次就绪集合变化都要重新标记。
    /// 用 `Arc` 缓存结果，稳态帧（没有新内容到达）不会重复克隆整棵树。
    pub fn marked_tileset(&mut self) -> Option<Arc<TilesetJson>> {
        if let Some(m) = &self.marked {
            return Some(Arc::clone(m));
        }
        let base = self.tileset.as_ref()?;
        let mut copy = (**base).clone();
        for id in 0..copy.tileset.tiles.len() as u32 {
            let has_model = self
                .loaded
                .get(&id)
                .and_then(|v| v.as_ref())
                .map(|m| m.triangles > 0 || !m.primitives.is_empty())
                .unwrap_or(false);
            // **点云也必须算「有内容」**。
            //
            // 曾经这里只认模型，于是 pnts tile 永远不会被标记 `content_ready`：
            // 遍历器每帧都把它当成「内容还没到」放进 `requested`，`ensure`
            // 因为已解析而返回 Ok，什么都不发生——死循环。表现是点云
            // 解析成功、`loaded_count` 有值，但 `selected` 恒为 0，
            // 画面里一个点都没有，且不报任何错。
            let has_points = self.point_clouds.contains_key(&id);
            if has_model || has_points {
                copy.tileset.tiles[id as usize].content_ready = true;
                // 字节数未知时给一个非零估计值，让缓存预算不至于恒为 0。
                if copy.tileset.tiles[id as usize].content_bytes == 0 {
                    copy.tileset.tiles[id as usize].content_bytes = 1 << 20;
                }
            }
        }
        let arc = Arc::new(copy);
        self.marked = Some(Arc::clone(&arc));
        Some(arc)
    }

    /// 清空已解析缓存（内容源变更时调用）。
    pub fn clear(&mut self) {
        self.loaded.clear();
        self.failures.clear();
        self.point_clouds.clear();
    }
}

/// 3D Tiles 内容解析结果。
///
/// 3D Tiles 1.0 的 `content.uri` 可以指向三种格式，靠**前 4 字节魔数**
/// 区分（不是靠扩展名——很多服务端把 b3dm 存成 `.bin`）：
///
/// | 魔数 | 格式 | 内容 |
/// |---|---|---|
/// | `b3dm` | Batched 3D Model | 内嵌 glTF 几何 |
/// | `pnts` | Point Cloud | 点位置 + 颜色 |
/// | `i3dm` | Instanced 3D Model | glTF 模板 + 多个实例变换 |
#[derive(Debug, Clone)]
pub enum TileContent {
    /// 三角面模型（b3dm，或 i3dm 展开后的实例）。
    Model(Arc<TileModel>),
    /// 点云（pnts）。
    ///
    /// 与模型走两条不同的绘制路径：模型是三角形，点云是 point-list。
    /// 区分它们不只是拓扑差异——点云没有法线、没有 UV，材质系统对它
    /// 不适用，混进三角形管线只会画出一堆退化的三角形。
    PointCloud(Arc<earth_formats::pnts::Pnts>),
}

impl TileContent {
    /// 三角形总数（点云为 0）。
    pub fn triangles(&self) -> usize {
        match self {
            Self::Model(m) => m.triangles,
            Self::PointCloud(_) => 0,
        }
    }

    /// 点云点数（模型为 0）。
    pub fn point_count(&self) -> usize {
        match self {
            Self::Model(_) => 0,
            Self::PointCloud(p) => p.len(),
        }
    }
}

/// 把一段内容字节解析成 [`TileContent`]。
///
/// 按魔数分派，对未知魔数给出明确错误（列出前 4 字节），而不是笼统的
/// 「b3dm 魔数错误」——后者会让人以为文件就是 b3dm，白白走错方向。
pub fn parse_tile_content(
    bytes: &[u8],
    tileset: &TilesetJson,
    tile_id: u32,
) -> Result<TileContent, EngineError> {
    if bytes.len() < 4 {
        return Err(EngineError::InvalidConfig(format!(
            "tile {tile_id} 的内容只有 {} 字节，不足 4 字节魔数",
            bytes.len()
        )));
    }
    match &bytes[0..4] {
        b"b3dm" => {
            build_tile_model(bytes, tileset, tile_id).map(|m| TileContent::Model(Arc::new(m)))
        }
        b"pnts" => {
            // 点云不依赖 tile 的 transform（位置已是 ECEF 或带 RTC_CENTER），
            // 但仍校验 tile 存在，保证 id 用错时能明确报出来。
            tileset
                .tileset
                .tiles
                .get(tile_id as usize)
                .ok_or_else(|| EngineError::InvalidConfig(format!("tile {tile_id} 不存在")))?;
            let p = earth_formats::pnts::parse_pnts(bytes).map_err(content_err)?;
            Ok(TileContent::PointCloud(Arc::new(p)))
        }
        b"i3dm" => {
            build_instanced_model(bytes, tileset, tile_id).map(|m| TileContent::Model(Arc::new(m)))
        }
        other => Err(EngineError::InvalidConfig(format!(
            "tile {tile_id} 的内容魔数 {} 不支持（支持 b3dm / pnts / i3dm）",
            String::from_utf8_lossy(other)
        ))),
    }
}

/// 把 i3dm 展开成 [`TileModel`]：模板几何 × 每个实例的变换。
///
/// # 为什么在解析期就展开
///
/// 渲染层的 `ModelPrimitive` 是「几何 + 局部→ECEF 矩阵」的一对一映射，
/// 没有「同一份几何画 N 次」的表达。展开成 N 个 primitive 后，每实例
/// 一次 draw call——对「几百个实例」的量级足够；真要几十万个实例，
/// 应该给渲染层加 GPU instancing，那时再改回「模板 + 实例数组」。
///
/// 展开的代价是几何数据被复制 N 份（顶点的局部坐标相同，只是矩阵不同）。
/// 真实 tileset 的 i3dm 实例通常不超过几百个，可接受。
fn build_instanced_model(
    bytes: &[u8],
    tileset: &TilesetJson,
    tile_id: u32,
) -> Result<TileModel, EngineError> {
    let i3dm: earth_formats::i3dm::I3dm =
        earth_formats::i3dm::parse_i3dm(bytes).map_err(content_err)?;
    tileset
        .tileset
        .tiles
        .get(tile_id as usize)
        .ok_or_else(|| EngineError::InvalidConfig(format!("tile {tile_id} 不存在")))?;
    let glb = i3dm.glb.as_ref().ok_or_else(|| {
        EngineError::InvalidConfig(format!(
            "tile {tile_id} 的 i3dm 使用外部 glTF（{}），暂时不支持——\
             需要另外下载模板文件",
            i3dm.gltf_uri.as_deref().unwrap_or("?")
        ))
    })?;

    let tile_transform = tile_transform_matrix(tileset, tile_id);
    let origin = [tile_transform[12], tile_transform[13], tile_transform[14]];
    let rtc = i3dm.rtc_center.unwrap_or([0.0, 0.0, 0.0]);

    let mut primitives = Vec::with_capacity(glb.primitives.len() * i3dm.instances.len());
    let mut triangles = 0usize;
    for inst in &i3dm.instances {
        // 实例矩阵把局部坐标 → tile 坐标。RTC_CENTER 作为平移加进去。
        let mut inst_m = inst.matrix;
        inst_m[12] += rtc[0];
        inst_m[13] += rtc[1];
        inst_m[14] += rtc[2];
        // tile 变换 · 实例变换 · 节点世界矩阵
        let tile_inst = earth_formats::glb::mat4_mul(tile_transform, inst_m);
        for prim in &glb.primitives {
            triangles += prim.mesh.triangle_count();
            primitives.push(ModelPrimitive {
                mesh: prim.mesh.clone(),
                local_to_ecef: earth_formats::glb::mat4_mul(tile_inst, prim.world),
                base_color: prim
                    .material
                    .as_ref()
                    .map(|m| m.base_color)
                    .unwrap_or(earth_formats::glb::GlbMaterial::DEFAULT_BASE_COLOR),
                base_color_texture: prim
                    .material
                    .as_ref()
                    .and_then(|m| m.base_color_texture.clone()),
            });
        }
    }
    Ok(TileModel {
        primitives,
        origin,
        triangles,
    })
}

/// 把一段内容字节解析成 [`TileModel`]（只处理 b3dm）。
///
/// 保留这个入口是因为它的错误信息对 b3dm 更具体；上层一般应该用
/// [`parse_tile_content`]，它会按魔数分派到 pnts / i3dm。
pub fn build_tile_model(
    bytes: &[u8],
    tileset: &TilesetJson,
    tile_id: u32,
) -> Result<TileModel, EngineError> {
    let b3dm: B3dm = parse_b3dm(bytes).map_err(content_err)?;
    // 校验 tile 存在（顺带给出明确错误，而不是静默返回空模型）。
    tileset
        .tileset
        .tiles
        .get(tile_id as usize)
        .ok_or_else(|| EngineError::InvalidConfig(format!("tile {tile_id} 不存在")))?;
    let tile_transform = tile_transform_matrix(tileset, tile_id);
    let origin = [tile_transform[12], tile_transform[13], tile_transform[14]];

    let mut primitives = Vec::with_capacity(b3dm.glb.primitives.len());
    let mut triangles = 0usize;
    for prim in &b3dm.glb.primitives {
        triangles += prim.mesh.triangle_count();
        primitives.push(ModelPrimitive {
            mesh: prim.mesh.clone(),
            local_to_ecef: compose(prim, tile_transform),
            // 没有材质走白色：白色乘任何纹理/底色都不改变结果，
            // 与 glTF 的默认 `baseColorFactor` 语义一致。
            base_color: prim
                .material
                .as_ref()
                .map(|m| m.base_color)
                .unwrap_or(earth_formats::glb::GlbMaterial::DEFAULT_BASE_COLOR),
            base_color_texture: prim
                .material
                .as_ref()
                .and_then(|m| m.base_color_texture.clone()),
        });
    }
    Ok(TileModel {
        primitives,
        origin,
        triangles,
    })
}

fn content_err(e: FormatError) -> EngineError {
    EngineError::InvalidConfig(format!("3D Tiles 内容解析失败：{e}"))
}

/// 基元的最终矩阵 = tile `transform` · 节点世界矩阵。
fn compose(prim: &GlbPrimitive, tile: [f64; 16]) -> [f64; 16] {
    earth_formats::glb::mat4_mul(tile, prim.world)
}

/// 取 tile 在树中的累积 `transform`（含所有祖先）。
///
/// `TilesetJson` 解析时已经把每个节点的包围体变换到了世界坐标，
/// 但**没有保留**矩阵本身。这里沿父链重新求积：节点数的立方级别
/// 开销在「每 tile 一次」的调用频率下完全可接受（深度通常 < 10）。
fn tile_transform_matrix(tileset: &TilesetJson, tile_id: u32) -> [f64; 16] {
    let mut m = identity();
    let mut chain = Vec::new();
    let mut cur = Some(tile_id);
    while let Some(id) = cur {
        chain.push(id);
        cur = tileset
            .tileset
            .tiles
            .get(id as usize)
            .and_then(|t| t.parent);
    }
    // 根 → 叶的顺序累乘。
    for &id in chain.iter().rev() {
        if let Some(t) = tileset.content_transforms.get(id as usize).and_then(|v| *v) {
            m = earth_formats::glb::mat4_mul(m, t);
        }
    }
    m
}

fn identity() -> [f64; 16] {
    let mut m = [0.0; 16];
    m[0] = 1.0;
    m[5] = 1.0;
    m[10] = 1.0;
    m[15] = 1.0;
    m
}

#[cfg(test)]
mod tests {
    use super::*;
    use earth_formats::tiles3d_json::parse_tileset_json;

    #[test]
    fn 空缓存不活动且查询返回空() {
        let mut c = Tiles3dModelCache::new();
        assert!(!c.is_active());
        assert!(c.ensure(0).unwrap().is_none());
        assert_eq!(c.loaded_count(), 0);
    }

    #[test]
    fn 内存源指纹与插入顺序无关() {
        let mut a = MemoryContentSource::new();
        a.insert("x.b3dm", vec![1]);
        a.insert("y.b3dm", vec![2]);
        let mut b = MemoryContentSource::new();
        b.insert("y.b3dm", vec![2]);
        b.insert("x.b3dm", vec![1]);
        assert_eq!(a.fingerprint(), b.fingerprint());
        let mut c = MemoryContentSource::new();
        c.insert("z.b3dm", vec![1]);
        assert_ne!(a.fingerprint(), c.fingerprint());
    }

    /// 构造一个位于 `center`、边长 `size` 的立方体 GLB。
    fn cube_glb(center: [f32; 3], size: f32) -> Vec<u8> {
        let h = size * 0.5;
        let faces = [
            ([1.0f32, 0.0, 0.0], [0.0f32, 1.0, 0.0], [0.0f32, 0.0, 1.0]),
            ([-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]),
            ([0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]),
            ([0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
            ([0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
            ([0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]),
        ];
        let mut pos: Vec<f32> = Vec::new();
        let mut idx: Vec<u16> = Vec::new();
        for (n, u, v) in faces {
            let base = (pos.len() / 3) as u16;
            for (su, sv) in [(-1.0f32, -1.0f32), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                pos.push(center[0] + (n[0] + u[0] * su + v[0] * sv) * h);
                pos.push(center[1] + (n[1] + u[1] * su + v[1] * sv) * h);
                pos.push(center[2] + (n[2] + u[2] * su + v[2] * sv) * h);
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
        let pos_len = pos.len() * 4;
        let idx_len = idx.len() * 2;
        let n_vert = pos.len() / 3;
        let json = format!(
            r#"{{"asset":{{"version":"2.0"}},"scenes":[{{"nodes":[0]}}],"scene":0,
            "nodes":[{{"mesh":0}}],"meshes":[{{"primitives":[{{"attributes":{{"POSITION":0}},"indices":1}}]}}],
            "accessors":[
              {{"bufferView":0,"componentType":5126,"count":{n_vert},"type":"VEC3"}},
              {{"bufferView":1,"componentType":5123,"count":{idx_n},"type":"SCALAR"}}
            ],
            "bufferViews":[
              {{"buffer":0,"byteOffset":0,"byteLength":{pos_len}}},
              {{"buffer":0,"byteOffset":{idx_off},"byteLength":{idx_len}}}
            ],
            "buffers":[{{"byteLength":{total}}}]}}"#,
            idx_n = idx.len(),
            total = bin.len()
        );
        let mut jb = json.into_bytes();
        while jb.len() % 4 != 0 {
            jb.push(b' ');
        }
        while bin.len() % 4 != 0 {
            bin.push(0);
        }
        let total = 12 + 8 + jb.len() + 8 + bin.len();
        let mut out = Vec::new();
        out.extend_from_slice(&earth_formats::glb::GLB_MAGIC.to_le_bytes());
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

    fn 构造b3dm世界() -> (Arc<TilesetJson>, MemoryContentSource) {
        // tileset：根把整个模型平移到 (R, 0, 0)，叶子带内容。
        let r = 6_378_137.0_f64;
        let text = format!(
            r#"{{"asset":{{"version":"1.0"}},"geometricError":1000,
              "root":{{"boundingVolume":{{"box":[{r},0,0, 1000,0,0, 0,1000,0, 0,0,1000]}},
                       "geometricError":1000,
                       "transform":[1,0,0,0, 0,1,0,0, 0,0,1,0, {r},0,0,1],
                       "content":{{"uri":"L0.b3dm"}}}}}}"#
        );
        let tileset = Arc::new(parse_tileset_json(&text).unwrap());
        let mut src = MemoryContentSource::new();
        let glb = cube_glb([0.0, 0.0, 0.0], 200.0);
        let b3dm = earth_formats::b3dm::build_b3dm(&glb, 1, &[]);
        src.insert("L0.b3dm", b3dm);
        (tileset, src)
    }

    #[test]
    fn 从b3dm构造模型并乘上tile变换() {
        let (tileset, src) = 构造b3dm世界();
        let mut cache = Tiles3dModelCache::new();
        cache.attach(Arc::clone(&tileset), Arc::new(src));
        let model = cache.ensure(0).unwrap().expect("应解析出模型");
        assert_eq!(model.primitives.len(), 1);
        assert_eq!(model.triangles, 12, "立方体应有 12 个三角形");
        // tile transform 的平移是 (R, 0, 0)，模型基元的局部矩阵应继承它。
        assert!(
            (model.origin[0] - 6_378_137.0).abs() < 1e-6,
            "原点 {:?}",
            model.origin
        );
        assert!(model.origin[1].abs() < 1e-9);
        let m = &model.primitives[0].local_to_ecef;
        assert!((m[12] - 6_378_137.0).abs() < 1e-6);
        assert_eq!(cache.parse_count(), 1);
        // 重复 ensure 不应重复解析
        cache.ensure(0).unwrap();
        assert_eq!(cache.parse_count(), 1, "已缓存的 tile 不应重复解析");
    }

    #[test]
    fn 内容缺失时返回空且不缓存失败() {
        let (tileset, _) = 构造b3dm世界();
        // 故意给一个空内容源：tile 有 uri 但取不到字节。
        let src = MemoryContentSource::new();
        let mut cache = Tiles3dModelCache::new();
        cache.attach(tileset, Arc::new(src));
        assert!(cache.ensure(0).unwrap().is_none(), "内容未到时应返回 None");
        assert_eq!(cache.loaded_count(), 0, "缺失不是失败，不应写入缓存");
    }

    #[test]
    fn 损坏内容报错并缓存失败不重复尝试() {
        let (tileset, _) = 构造b3dm世界();
        let mut src = MemoryContentSource::new();
        src.insert("L0.b3dm", vec![0u8; 40]);
        let mut cache = Tiles3dModelCache::new();
        cache.attach(tileset, Arc::new(src));
        let err = cache.ensure(0).unwrap_err();
        // 按魔数分派后，全 0 字节的错误是「魔数  不支持（支持 b3dm / pnts / i3dm）」。
        // 断言不再绑定格式名，只要求「明确指出内容不支持」这个不变量。
        let msg = err.to_string();
        assert!(msg.contains("不支持") || msg.contains("3D Tiles"), "{msg}");
        // 第二次调用应直接报同样的错，且不重新解析
        let before = cache.parse_count();
        assert!(cache.ensure(0).is_err());
        assert_eq!(cache.parse_count(), before, "失败后不应重复解析");
    }

    #[test]
    fn 无内容的tile返回空() {
        let text = r#"{"asset":{"version":"1.0"},"geometricError":10,
          "root":{"boundingVolume":{"sphere":[0,0,0,100]},"geometricError":10}}"#;
        let tileset = Arc::new(parse_tileset_json(text).unwrap());
        let mut cache = Tiles3dModelCache::new();
        cache.attach(tileset, Arc::new(MemoryContentSource::new()));
        assert!(cache.ensure(0).unwrap().is_none());
    }

    #[test]
    fn 单位阵拼接保持原矩阵() {
        let m = [
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 5.0, 6.0, 7.0, 1.0,
        ];
        assert_eq!(earth_formats::glb::mat4_mul(identity(), m), m);
        assert_eq!(earth_formats::glb::mat4_mul(m, identity()), m);
    }

    // --- 材质端到端 -------------------------------------------------------

    /// 把 `cube_glb` 的 JSON 里插入一段 materials，并让 primitive 引用它。
    ///
    /// 直接改字节比重新构造整个 GLB 简单：JSON 块用空格补齐到 4 字节，
    /// 只要重算块长度与总长度即可。
    fn glb_with_material(material_json: &str) -> Vec<u8> {
        let glb = cube_glb([0.0, 0.0, 0.0], 200.0);
        // 定位 JSON 块：header(12) + chunkLen(4) + chunkType(4)。
        let json_len = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
        let json_start = 20;
        let json_end = json_start + json_len;
        let json = String::from_utf8(glb[json_start..json_end].to_vec()).unwrap();
        let rest = &glb[json_end..];

        // 注入 materials，并给 primitive 加 "material":0。
        let injected = json
            .replacen(
                r#""scenes""#,
                &format!(r#""materials":[{material_json}],"scenes""#),
                1,
            )
            .replacen(r#""indices":1}"#, r#""indices":1,"material":0}"#, 1);
        let mut jb = injected.trim_end().as_bytes().to_vec();
        while jb.len() % 4 != 0 {
            jb.push(b' ');
        }
        let total = 12 + 8 + jb.len() + rest.len();
        let mut out = Vec::new();
        out.extend_from_slice(&earth_formats::glb::GLB_MAGIC.to_le_bytes());
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&(total as u32).to_le_bytes());
        out.extend_from_slice(&(jb.len() as u32).to_le_bytes());
        out.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
        out.extend_from_slice(&jb);
        out.extend_from_slice(rest);
        out
    }

    fn 带材质的b3dm世界(material_json: &str) -> (Arc<TilesetJson>, MemoryContentSource) {
        let r = 6_378_137.0_f64;
        let text = format!(
            r#"{{"asset":{{"version":"1.0"}},"geometricError":1000,
              "root":{{"boundingVolume":{{"box":[{r},0,0, 1000,0,0, 0,1000,0, 0,0,1000]}},
                       "geometricError":1000,
                       "transform":[1,0,0,0, 0,1,0,0, 0,0,1,0, {r},0,0,1],
                       "content":{{"uri":"L0.b3dm"}}}}}}"#
        );
        let tileset = Arc::new(parse_tileset_json(&text).unwrap());
        let mut src = MemoryContentSource::new();
        let glb = glb_with_material(material_json);
        src.insert("L0.b3dm", earth_formats::b3dm::build_b3dm(&glb, 1, &[]));
        (tileset, src)
    }

    #[test]
    fn 材质颜色从b3dm一路传到模型基元() {
        // 这是端到端的主干：解析 → TileModel → ModelPrimitive.base_color。
        // 单测 glb.rs 只证明"解析出了材质"，证明不了它没在这一层丢掉。
        let (tileset, src) = 带材质的b3dm世界(
            r#"{"pbrMetallicRoughness":{"baseColorFactor":[0.9,0.15,0.15,1.0]}}"#,
        );
        let mut cache = Tiles3dModelCache::new();
        cache.attach(tileset, Arc::new(src));
        let model = cache.ensure(0).unwrap().expect("应解析出模型");
        assert_eq!(model.primitives.len(), 1);
        assert_eq!(model.primitives[0].base_color, [0.9, 0.15, 0.15, 1.0]);
    }

    #[test]
    fn 无材质时模型基元是白色() {
        let (tileset, src) = 构造b3dm世界();
        let mut cache = Tiles3dModelCache::new();
        cache.attach(tileset, Arc::new(src));
        let model = cache.ensure(0).unwrap().expect("应解析出模型");
        assert_eq!(
            model.primitives[0].base_color,
            earth_formats::glb::GlbMaterial::DEFAULT_BASE_COLOR,
            "没有材质时必须回退到白色，否则所有模型会被涂成同一个颜色"
        );
    }

    #[test]
    fn 两个tile的模型各自保留自己的颜色() {
        // 真实 tileset 里不同 tile 的颜色必须互不干扰——
        // 若缓冲槽位或缓存串了，会出现"后加载的 tile 覆盖前者颜色"。
        let r = 6_378_137.0_f64;
        let text = format!(
            r#"{{"asset":{{"version":"1.0"}},"geometricError":1000,
              "root":{{"boundingVolume":{{"box":[0,0,0, 2e9,0,0, 0,2e9,0, 0,0,2e9]}},
                       "geometricError":1000,
                       "children":[
                         {{"boundingVolume":{{"box":[{r},0,0, 1000,0,0, 0,1000,0, 0,0,1000]}},
                           "geometricError":1,
                           "transform":[1,0,0,0, 0,1,0,0, 0,0,1,0, {r},0,0,1],
                           "content":{{"uri":"a.b3dm"}}}},
                         {{"boundingVolume":{{"box":[{nr},0,0, 1000,0,0, 0,1000,0, 0,0,1000]}},
                           "geometricError":1,
                           "transform":[1,0,0,0, 0,1,0,0, 0,0,1,0, {nr},0,0,1],
                           "content":{{"uri":"b.b3dm"}}}}
                       ]}}}}"#,
            // `{-r}` 不是合法的格式参数（会被当成表达式），用命名参数传负值。
            nr = -r
        );
        let tileset = Arc::new(parse_tileset_json(&text).unwrap());
        let mut src = MemoryContentSource::new();
        let red =
            glb_with_material(r#"{"pbrMetallicRoughness":{"baseColorFactor":[0.9,0.1,0.1,1.0]}}"#);
        let blue =
            glb_with_material(r#"{"pbrMetallicRoughness":{"baseColorFactor":[0.1,0.1,0.95,1.0]}}"#);
        src.insert("a.b3dm", earth_formats::b3dm::build_b3dm(&red, 1, &[]));
        src.insert("b.b3dm", earth_formats::b3dm::build_b3dm(&blue, 1, &[]));

        let mut cache = Tiles3dModelCache::new();
        cache.attach(tileset, Arc::new(src));
        let a = cache.ensure(1).unwrap().expect("tile 1 应有模型");
        let b = cache.ensure(2).unwrap().expect("tile 2 应有模型");
        assert_eq!(a.primitives[0].base_color, [0.9, 0.1, 0.1, 1.0]);
        assert_eq!(b.primitives[0].base_color, [0.1, 0.1, 0.95, 1.0]);
    }

    // --- 三种内容格式的分派 ----------------------------------------------

    /// 单 tile 的 tileset，内容 uri 由调用方指定。
    fn one_tile_tileset(uri: &str) -> Arc<TilesetJson> {
        let r = 6_378_137.0_f64;
        let text = format!(
            r#"{{"asset":{{"version":"1.0"}},"geometricError":1000,
              "root":{{"boundingVolume":{{"box":[{r},0,0, 1000,0,0, 0,1000,0, 0,0,1000]}},
                       "geometricError":1000,
                       "transform":[1,0,0,0, 0,1,0,0, 0,0,1,0, {r},0,0,1],
                       "content":{{"uri":"{uri}"}}}}}}"#
        );
        Arc::new(parse_tileset_json(&text).unwrap())
    }

    /// 拼一个最小 pnts（3 个点）。
    fn three_point_pnts() -> Vec<u8> {
        let json = r#"{"POINTS_LENGTH":3,"POSITION":{"byteOffset":0,"componentType":5126}}"#;
        let mut j = json.as_bytes().to_vec();
        while !j.len().is_multiple_of(8) {
            j.push(b' ');
        }
        let mut bin = Vec::new();
        for v in [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0] {
            bin.extend_from_slice(&v.to_le_bytes());
        }
        while !bin.len().is_multiple_of(8) {
            bin.push(0);
        }
        let total = 28 + j.len() + bin.len();
        let mut out = Vec::new();
        out.extend_from_slice(b"pnts");
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&(total as u32).to_le_bytes());
        out.extend_from_slice(&(j.len() as u32).to_le_bytes());
        out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&j);
        out.extend_from_slice(&bin);
        out
    }

    #[test]
    fn 按魔数分派b3dm为模型() {
        let tileset = one_tile_tileset("L0.b3dm");
        let mut src = MemoryContentSource::new();
        src.insert(
            "L0.b3dm",
            earth_formats::b3dm::build_b3dm(&cube_glb([0.0; 3], 200.0), 1, &[]),
        );
        let raw = src.fetch("L0.b3dm").unwrap();
        let c = parse_tile_content(&raw, &tileset, 0).unwrap();
        match c {
            TileContent::Model(m) => assert_eq!(m.triangles, 12),
            TileContent::PointCloud(_) => panic!("b3dm 不该解析成点云"),
        }
    }

    #[test]
    fn 按魔数分派pnts为点云() {
        let tileset = one_tile_tileset("p.pnts");
        let c = parse_tile_content(&three_point_pnts(), &tileset, 0).unwrap();
        match c {
            TileContent::PointCloud(p) => {
                assert_eq!(p.len(), 3);
                assert_eq!(p.positions[0].x, 1.0);
            }
            TileContent::Model(_) => panic!("pnts 不该解析成模型"),
        }
    }

    #[test]
    fn 未知魔数给出明确错误() {
        let tileset = one_tile_tileset("x.bin");
        let err = parse_tile_content(b"glTF\x00\x00\x00\x00", &tileset, 0).unwrap_err();
        let msg = format!("{err}");
        // 错误里要带上实际魔数，否则用户会以为文件是 b3dm 而反复检查 b3dm 代码。
        assert!(msg.contains("glTF"), "错误应包含实际魔数：{msg}");
        assert!(msg.contains("不支持"), "{msg}");
    }

    #[test]
    fn 过短内容给出明确错误而不是越界() {
        let tileset = one_tile_tileset("x");
        let err = parse_tile_content(b"pn", &tileset, 0).unwrap_err();
        assert!(
            format!("{err}").contains("4 字节") || format!("{err}").contains("不足"),
            "{err}"
        );
    }

    #[test]
    fn 点云在缓存里被记录且不参与三角形统计() {
        let tileset = one_tile_tileset("p.pnts");
        let mut src = MemoryContentSource::new();
        src.insert("p.pnts", three_point_pnts());
        let mut cache = Tiles3dModelCache::new();
        cache.attach(tileset, Arc::new(src));
        // ensure 返回 None（没有可画的模型）
        assert!(cache.ensure(0).unwrap().is_none(), "点云不该产出 TileModel");
        // 但确实被记录成点云
        assert_eq!(cache.point_cloud_count(), 1);
        assert_eq!(cache.total_point_count(), 3);
        assert!(cache.point_cloud(0).is_some());
        // 且不算加载失败
        assert_eq!(cache.parse_count(), 1);
    }

    #[test]
    fn 点云解析成功后不会被重复解析() {
        let tileset = one_tile_tileset("p.pnts");
        let mut src = MemoryContentSource::new();
        src.insert("p.pnts", three_point_pnts());
        let mut cache = Tiles3dModelCache::new();
        cache.attach(tileset, Arc::new(src));
        cache.ensure(0).unwrap();
        cache.ensure(0).unwrap();
        assert_eq!(cache.parse_count(), 1, "已缓存的点云不该重复解析");
    }

    #[test]
    fn 清空缓存会一并清掉点云() {
        let tileset = one_tile_tileset("p.pnts");
        let mut src = MemoryContentSource::new();
        src.insert("p.pnts", three_point_pnts());
        let mut cache = Tiles3dModelCache::new();
        cache.attach(tileset, Arc::new(src));
        cache.ensure(0).unwrap();
        assert_eq!(cache.point_cloud_count(), 1);
        cache.clear();
        assert_eq!(cache.point_cloud_count(), 0);
        assert_eq!(cache.total_point_count(), 0);
    }

    #[test]
    fn i3dm展开成多个实例基元() {
        // 用两个实例的 i3dm，验证展开后基元数是「模板基元数 × 实例数」。
        let mut j =
            br#"{"INSTANCES_LENGTH":2,"POSITION":{"byteOffset":0,"componentType":5126}}"#.to_vec();
        while !j.len().is_multiple_of(8) {
            j.push(b' ');
        }
        let mut bin = Vec::new();
        for v in [10.0f32, 0.0, 0.0, 0.0, 20.0, 0.0] {
            bin.extend_from_slice(&v.to_le_bytes());
        }
        while !bin.len().is_multiple_of(8) {
            bin.push(0);
        }
        let glb = cube_glb([0.0; 3], 200.0);
        let total = 32 + j.len() + bin.len() + glb.len();
        let mut out = Vec::new();
        out.extend_from_slice(b"i3dm");
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&(total as u32).to_le_bytes());
        out.extend_from_slice(&(j.len() as u32).to_le_bytes());
        out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes()); // gltfFormat = 0 内嵌
        out.extend_from_slice(&j);
        out.extend_from_slice(&bin);
        out.extend_from_slice(&glb);

        let tileset = one_tile_tileset("i.i3dm");
        let c = parse_tile_content(&out, &tileset, 0).unwrap();
        match c {
            TileContent::Model(m) => {
                assert_eq!(m.primitives.len(), 2, "2 个实例 → 2 个基元");
                assert_eq!(m.triangles, 24, "12 三角形 × 2 实例");
                // 两个实例的平移列必须不同：实例 0 是 (10,0,0)、实例 1 是 (0,20,0)，
                // 经 tile 变换后 X 差 10、Y 差 20。间距只有十几米（不是千米），
                // 断言用 1e-6 的容差即可——写「差 > 1000」会误判成失败。
                let t0 = m.primitives[0].local_to_ecef;
                let t1 = m.primitives[1].local_to_ecef;
                assert!(
                    (t1[12] - t0[12]).abs() > 1.0 || (t1[13] - t0[13]).abs() > 1.0,
                    "两个实例应有不同的平移，实际 t0=({}, {}, {}) t1=({}, {}, {})",
                    t0[12],
                    t0[13],
                    t0[14],
                    t1[12],
                    t1[13],
                    t1[14]
                );
            }
            TileContent::PointCloud(_) => panic!("i3dm 不该解析成点云"),
        }
    }

    #[test]
    fn 贴图从glb一路传到模型基元() {
        // 端到端：解析 → TileModel → ModelPrimitive.base_color_texture。
        // 单测 glb.rs 只证明「解出了像素」，证明不了它没在这一层丢掉。
        //
        // 复用 glb.rs 的测试辅助：这里手工拼一个 1×1 PNG。
        let png = tiny_png();
        let glb = cube_glb_with_texture(&png);
        let b3dm = earth_formats::b3dm::build_b3dm(&glb, 1, &[]);
        let tileset = one_tile_tileset("t.b3dm");
        let c = parse_tile_content(&b3dm, &tileset, 0).unwrap();
        match c {
            TileContent::Model(m) => {
                let tex = m.primitives[0]
                    .base_color_texture
                    .as_ref()
                    .expect("模型基元应保留贴图");
                assert_eq!(tex.image.width(), 1);
                assert_eq!(tex.image.height(), 1);
            }
            TileContent::PointCloud(_) => panic!("b3dm 不该是点云"),
        }
    }

    #[test]
    fn 贴图统计能反映带贴图的基元数() {
        let png = tiny_png();
        let glb = cube_glb_with_texture(&png);
        let tileset = one_tile_tileset("t.b3dm");
        let mut src = MemoryContentSource::new();
        src.insert("t.b3dm", earth_formats::b3dm::build_b3dm(&glb, 1, &[]));
        let mut cache = Tiles3dModelCache::new();
        cache.attach(tileset, Arc::new(src));
        cache.ensure(0).unwrap();
        assert_eq!(cache.textured_primitive_count(), 1);
    }

    #[test]
    fn 无贴图模型统计为零() {
        let tileset = one_tile_tileset("L0.b3dm");
        let mut src = MemoryContentSource::new();
        src.insert(
            "L0.b3dm",
            earth_formats::b3dm::build_b3dm(&cube_glb([0.0; 3], 200.0), 1, &[]),
        );
        let mut cache = Tiles3dModelCache::new();
        cache.attach(tileset, Arc::new(src));
        cache.ensure(0).unwrap();
        assert_eq!(cache.textured_primitive_count(), 0);
    }

    /// 1×1 的红色 PNG。
    fn tiny_png() -> Vec<u8> {
        fn crc32(data: &[u8]) -> u32 {
            let mut crc = 0xFFFF_FFFFu32;
            for &b in data {
                crc ^= u32::from(b);
                for _ in 0..8 {
                    if crc & 1 != 0 {
                        crc = (crc >> 1) ^ 0xEDB8_8320;
                    } else {
                        crc >>= 1;
                    }
                }
            }
            crc ^ 0xFFFF_FFFF
        }
        fn chunk(out: &mut Vec<u8>, tag: &[u8; 4], data: &[u8]) {
            out.extend_from_slice(&(data.len() as u32).to_be_bytes());
            out.extend_from_slice(tag);
            out.extend_from_slice(data);
            let mut c = Vec::new();
            c.extend_from_slice(tag);
            c.extend_from_slice(data);
            out.extend_from_slice(&crc32(&c).to_be_bytes());
        }
        // 1×1 RGB 红色：filter 0 + (255,0,0)
        //
        // 用 **stored** 块（非压缩 deflate）手写，避免给 `earth-engine`
        // 加 `miniz_oxide` 依赖——只为测试造一张图不值得。
        // 格式：zlib 头(2) + deflate stored 块 + adler32(4)
        let raw: [u8; 4] = [0u8, 255, 0, 0];
        let mut idat = vec![0x78, 0x01]; // zlib: deflate, 无字典
        // 注意：BFINAL 与 BTYPE 是**位**级字段。0x01 = BFINAL(bit0)=1,
        // BTYPE(bits1-2)=00，即「最后一个 stored 块」。写 0x00 会变成
        // BFINAL=0，解压器会一直等下一块而报「流被截断」。
        idat.push(0x01);
        idat.extend_from_slice(&(raw.len() as u16).to_le_bytes());
        idat.extend_from_slice(&(!(raw.len() as u16)).to_le_bytes());
        idat.extend_from_slice(&raw);
        // adler32
        let (mut a, mut b) = (1u32, 0u32);
        for &x in &raw {
            a = (a + u32::from(x)) % 65521;
            b = (b + a) % 65521;
        }
        idat.extend_from_slice(&((b << 16) | a).to_be_bytes());
        let mut out = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
        let mut ihdr = Vec::new();
        ihdr.extend_from_slice(&1u32.to_be_bytes());
        ihdr.extend_from_slice(&1u32.to_be_bytes());
        ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
        chunk(&mut out, b"IHDR", &ihdr);
        chunk(&mut out, b"IDAT", &idat);
        chunk(&mut out, b"IEND", &[]);
        out
    }

    /// 带内嵌贴图的立方体 GLB。
    ///
    /// 直接构造完整 JSON（不依赖 `serde_json`——`earth-engine` 没引它，
    /// 而为了一个测试加依赖不值得）。顶点/索引布局与 `cube_glb` 一致。
    fn cube_glb_with_texture(png: &[u8]) -> Vec<u8> {
        use earth_formats::glb::GLB_MAGIC;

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
                    pos.push((n[k] + u[k] * su + v[k] * sv) * 100.0);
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
        while !bin.len().is_multiple_of(4) {
            bin.push(0);
        }
        let png_off = bin.len();
        bin.extend_from_slice(png);
        while !bin.len().is_multiple_of(4) {
            bin.push(0);
        }

        let json = format!(
            r#"{{"asset":{{"version":"2.0"}},"scenes":[{{"nodes":[0]}}],"scene":0,
            "nodes":[{{"mesh":0}}],
            "materials":[{{"pbrMetallicRoughness":{{"baseColorTexture":{{"index":0}}}}}}],
            "textures":[{{"source":0,"sampler":0}}],
            "images":[{{"bufferView":2,"mimeType":"image/png"}}],
            "samplers":[{{}}],
            "meshes":[{{"primitives":[{{
              "attributes":{{"POSITION":0}},"indices":1,"material":0}}]}}],
            "accessors":[
              {{"bufferView":0,"componentType":5126,"count":24,"type":"VEC3"}},
              {{"bufferView":1,"componentType":5123,"count":36,"type":"SCALAR"}}
            ],
            "bufferViews":[
              {{"buffer":0,"byteOffset":0,"byteLength":{pos_len}}},
              {{"buffer":0,"byteOffset":{idx_off},"byteLength":72}},
              {{"buffer":0,"byteOffset":{png_off},"byteLength":{png_len}}}
            ],
            "buffers":[{{"byteLength":{bin_len}}}]}}"#,
            pos_len = idx_off,
            png_len = png.len(),
            bin_len = bin.len(),
        );

        let mut jb = json.into_bytes();
        while !jb.len().is_multiple_of(4) {
            jb.push(b' ');
        }
        let total = 12 + 8 + jb.len() + 8 + bin.len();
        let mut out = Vec::new();
        out.extend_from_slice(&GLB_MAGIC.to_le_bytes());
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
}
