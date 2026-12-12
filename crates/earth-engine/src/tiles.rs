//! 瓦片网格缓存：把 LOD 选出的 `TileId` 变成可上传的 `Mesh`。
//!
//! # 为什么需要缓存
//!
//! 每个瓦片网格有几百个顶点，一帧几十个瓦片。若每帧重新生成，
//! 纯 CPU 的三角函数与向量运算会白白吃掉几毫秒；而相机静止时，
//! 可见集逐帧完全相同，一个顶点都不用重算。
//!
//! 缓存按 `TileId` 索引，只在**可见集变化**时递增 `generation`，
//! `RenderSession` 据此决定要不要重新上传 GPU buffer。这样：
//!
//! - 静态画面：零网格生成、零 GPU 上传；
//! - 相机移动：只为新进入视野的瓦片生成；
//! - 拉远后细化层级回退：旧瓦片被裁剪，不会无限增长。
//!
//! # 无缝拼接的关键
//!
//! [`geographic_rect`] 用 `-π + k·dlon` 这种**同一个表达式**计算每条
//! 边界，使 `east(x)` 与 `west(x+1)` 逐位相等。若改用 `west + dlon`
//! 之类的递推，浮点误差会让相邻瓦片边界差 1 ULP，栅格化后可能留下
//! 亚像素裂缝。`tile_mesh` 的单元测试钉住了这一点。
//!
//! 0° 经线是 UV 接缝，边界值会被**吸附到精确的 0.0**：否则
//! `-π + (nx/2)·dlon` 可能算出 `1e-16`，让 `GeoRect` 误判为
//! 「跨 0° 经线」而拒绝一个合法的东/西半球根瓦片。

use std::collections::{HashMap, HashSet};
use std::f64::consts::{FRAC_PI_2, PI, TAU};
use std::sync::Arc;

use earth_formats::{
    FormatError, Mesh, TerrainMesh,
    atlas::{AtlasConfig, AtlasRegion, TileAtlas, UvRect, UvTransform, remap_uv},
    imagery::RgbaImage,
    terrain::Heightmap,
    tile_mesh::{
        GeoRect, TerrainMeshOptions, TileSegments, generate_terrain_tile_mesh,
        generate_terrain_tile_mesh_with_water, generate_tile_mesh, generate_tile_mesh_with_terrain,
    },
};
use earth_math::ellipsoid::Ellipsoid;
use earth_streaming::{MAX_LEVEL, TileId, TilingScheme};

use crate::terrain::TerrainProvider;

/// 无地形时瓦片网格的裙边高度（米）。
///
/// # 为什么没有地形也要有裙边
///
/// 四叉树细化后，相邻瓦片处在不同层级（一块 L8 旁边可能是两块 L9）。
/// 两个层级的边界顶点不共线（球面曲率 + 网格离散化的差异），接缝处
/// 会露出**背景色**。实测（Web 端放大到城市级）：地表出现参差不齐的
/// 多边形轮廓，轮廓外全黑——用户描述为「放大后边缘变黑」。
///
/// Cesium 的 `HeightmapTessellator.computeVertices` 里
/// `hasSkirts = skirtHeight > 0`，**裙边与有没有高程无关**：它只是沿
/// 瓦片四边垂一圈面片把缝盖住。本项目早先只在有地形 provider 时才
/// 加裙边，无地形（纯影像）路径完全没有填充。
///
/// # 取值
///
/// 只需盖住相邻层级边界顶点的错位量，量级是瓦片宽度的千分之一。
/// 1000 m 在 L14（瓦片跨 1.2 km）时已接近瓦片尺寸，足够；
/// 在全球视图下这 1000 m 只有地球半径的 0.016%，完全不可见。
pub const DEFAULT_SKIRT_HEIGHT: f64 = 1000.0;

/// `TileId` → 图集 key 的无碰撞位编码。
///
/// `MAX_LEVEL = 24`：y 需 24 位、x 需 25 位、level 需 5 位、scheme 需 1 位，
/// 合计 55 位，装得进 `u64`。用哈希会有（极小但非零的）碰撞风险，
/// 碰撞后两个瓦片共用 slot 会静默画错，所以这里用位编码。
fn atlas_key(id: TileId) -> u64 {
    let scheme_bit = match id.scheme {
        TilingScheme::Geographic => 0u64,
        TilingScheme::WebMercator => 1u64,
    };
    (u64::from(id.level) << 49) | (scheme_bit << 54) | (u64::from(id.x) << 24) | u64::from(id.y)
}

/// 把接近 0 的浮点边界吸附到精确的 0（UV 接缝）。
fn snap_zero(v: f64) -> f64 {
    if v.abs() < 1e-12 { 0.0 } else { v }
}

/// 一张**网络协议坐标**下的影像瓦片（Web Mercator / XYZ 约定）。
///
/// # 为什么不复用 `TileId`
///
/// `TileId` 是**内核**坐标：行号从**南**往北、带 `TilingScheme`、要过
/// 范围校验。影像服务用的是另一个体系：行号从**北**往南、层级独立、
/// 没有 scheme 概念。两者混用是这里最容易犯的错，而且不报错——只是
/// 画面南北颠倒。所以特意用一个独立的小结构，名字也取成 `ImageryTile`
/// 而不是 `Xyz`，让「这是网络坐标」在调用点上一眼可见。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ImageryTile {
    /// 影像服务的层级（Web Mercator zoom，不等于内核 `level`）。
    pub zoom: u8,
    /// 列号，从西往东。
    pub x: u32,
    /// 行号，**从北往南**（XYZ 约定，与 `TileId::y` 相反）。
    pub y: u32,
}

/// 计算 Geographic 剖分下一个瓦片的经纬度矩形。
///
/// 只支持 [`TilingScheme::Geographic`]：WebMercator 的纬度需要反投影，
/// 且 ±85° 以外没有影像数据，与当前整幅 EPSG:4326 底图不匹配。
/// 显式拒绝比静默给出错位矩形更安全。
pub fn geographic_rect(id: TileId) -> Result<GeoRect, FormatError> {
    if id.scheme != TilingScheme::Geographic {
        return Err(FormatError::param(
            "分块网格当前只支持 Geographic 剖分（与等距圆柱影像匹配）",
        ));
    }
    if id.level > MAX_LEVEL {
        return Err(FormatError::param(format!(
            "瓦片层级 {} 超过上限 {MAX_LEVEL}",
            id.level
        )));
    }
    let n = 1u64
        .checked_shl(id.level)
        .ok_or_else(|| FormatError::param("层级位移溢出"))?;
    let nx = n
        .checked_mul(2)
        .ok_or_else(|| FormatError::param("列数溢出"))?;
    let ny = n;
    if u64::from(id.x) >= nx || u64::from(id.y) >= ny {
        return Err(FormatError::param("瓦片坐标越界"));
    }

    let dlon = TAU / nx as f64;
    let dlat = PI / ny as f64;
    let west = snap_zero(-PI + id.x as f64 * dlon);
    let east = snap_zero(-PI + (id.x + 1) as f64 * dlon);
    let south = -FRAC_PI_2 + id.y as f64 * dlat;
    let north = -FRAC_PI_2 + (id.y + 1) as f64 * dlat;
    GeoRect::new(west, south, east, north)
}

/// 瓦片网格缓存。
///
/// 图集模式下，缓存里存的是**已重映射到图集 slot 的网格**（UV 不再是
/// 全局 UV）。`mesh_transforms` 记录每个缓存网格当前使用的变换，
/// 一旦该瓦片被分配到别的 slot，就重新生成网格并重映射——
/// `remap_uv` 不是幂等的，不能在已重映射的 UV 上再叠一次。
#[derive(Debug)]
pub struct TileMeshCache {
    meshes: HashMap<TileId, Mesh>,
    atlas: Option<TileAtlas>,
    /// 本帧可见瓦片的目标 UV 变换。
    transforms: HashMap<TileId, UvTransform>,
    /// 缓存网格实际使用的 UV 变换。
    mesh_transforms: HashMap<TileId, UvTransform>,
    last_ids: Vec<TileId>,
    generation: u64,
    max_entries: usize,
    generated_total: u64,
    /// 可选的全局高程图（#27 基线）。启用后所有瓦片网格沿椭球法线抬升。
    terrain: Option<Arc<Heightmap>>,
    /// 可选的逐瓦片地形 provider（#29）。与 `terrain` 互斥：
    /// 每个瓦片用自己的高程图、裙边与夸张系数生成网格。
    terrain_provider: Option<Arc<dyn TerrainProvider>>,
    /// provider 返回的瓦片是否带 `waterMask`，带则走 36 字节的水印网格。
    ///
    /// 缓存里两种网格并存很麻烦（`mesh_of` 的返回类型要变），所以
    /// `TileMeshCache` 统一按「当前 provider 是否有任何瓦片带水印」决定
    /// 整批网格的格式：一旦开启就全部 36 字节，渲染侧自动切 `vs_water`。
    water_enabled: bool,
    /// provider 路径下生成的带水印网格，与 `meshes` 一一对应。
    ///
    /// 两个 map 只会有其中一个非空，取决于 `water_enabled`。
    water_meshes: HashMap<TileId, TerrainMesh>,
}

impl TileMeshCache {
    /// 创建缓存。`max_entries` 是常驻网格数上限，超过后按当前可见集裁剪。
    pub fn new(max_entries: usize) -> Self {
        Self {
            meshes: HashMap::new(),
            atlas: None,
            transforms: HashMap::new(),
            mesh_transforms: HashMap::new(),
            last_ids: Vec::new(),
            generation: 0,
            max_entries: max_entries.max(1),
            generated_total: 0,
            terrain: None,
            terrain_provider: None,
            water_enabled: false,
            water_meshes: HashMap::new(),
        }
    }

    /// 用桌面默认容量创建（可见瓦片上限的 2 倍，留出 LOD 过渡的余量）。
    pub fn with_defaults() -> Self {
        Self::new(1024)
    }

    /// 启用按瓦片影像图集。
    ///
    /// 会清空已缓存的网格：图集模式下顶点 UV 要重映射到 slot，
    /// 旧的全局 UV 网格不能继续用。
    pub fn enable_atlas(&mut self, config: AtlasConfig) -> Result<(), FormatError> {
        self.atlas = Some(TileAtlas::new(config)?);
        self.clear();
        Ok(())
    }

    /// 启用地形位移。
    ///
    /// 会清空已缓存的网格：顶点位置变了，旧的 GPU buffer 必须重建。
    /// 用 `Arc` 是为了在 `ensure_impl` 里把高程图借用与 `self.meshes`
    /// 的可变借用拆开，不需要克隆整张高程图。
    pub fn enable_terrain(&mut self, heightmap: Arc<Heightmap>) {
        self.terrain = Some(heightmap);
        self.clear();
    }

    /// 关闭地形位移并回到椭球面网格。
    pub fn disable_terrain(&mut self) {
        self.terrain = None;
        self.clear();
    }

    /// 当前是否启用地形位移。
    pub fn terrain_enabled(&self) -> bool {
        self.terrain.is_some()
    }

    /// 当前高程图的 `(最低, 最高)` 高程（米），未启用时为 `None`。
    pub fn terrain_range(&self) -> Option<(f64, f64)> {
        self.terrain
            .as_ref()
            .map(|h| (h.min_height(), h.max_height()))
    }

    /// 启用逐瓦片地形 provider。
    ///
    /// 与全局高程图互斥（这里会清掉 `terrain`），并清空已缓存网格：
    /// 顶点位置、法线、以及带裙边的顶点数都变了，旧 GPU buffer 必须重建。
    pub fn enable_terrain_provider(&mut self, provider: Arc<dyn TerrainProvider>) {
        self.terrain = None;
        // 先探测 level0 是否带水印，决定整批网格的顶点格式。
        // 探测放在注册时而不是每瓦片：格式混用会让拾取、上传、绘制
        // 三条路径都要分支，收益（省 4 字节/顶点）远小于复杂度。
        self.water_enabled = provider
            .request_tile_geometry(TileId::new(TilingScheme::Geographic, 0, 0, 0).unwrap())
            .map(|t| t.data.has_water_mask())
            .unwrap_or(false);
        self.terrain_provider = Some(provider);
        self.clear();
    }

    /// 关闭逐瓦片 provider 并回到椭球面网格。
    pub fn disable_terrain_provider(&mut self) {
        self.terrain_provider = None;
        self.water_enabled = false;
        self.clear();
    }

    /// 当前是否启用逐瓦片 provider。
    pub fn terrain_provider_enabled(&self) -> bool {
        self.terrain_provider.is_some()
    }

    /// 当前 provider 名称。
    pub fn terrain_provider_name(&self) -> Option<&str> {
        self.terrain_provider.as_ref().map(|p| p.name())
    }

    /// 当前 provider 的裙边高度（米）。
    pub fn terrain_skirt_height(&self) -> f64 {
        self.terrain_provider
            .as_ref()
            .map_or(0.0, |p| p.skirt_height())
    }

    /// 当前图集图像（未启用图集时为 `None`）。
    pub fn atlas_image(&self) -> Option<&RgbaImage> {
        self.atlas.as_ref().map(TileAtlas::image)
    }

    /// 图集内容版本号，供渲染器判断是否需要重新上传纹理。
    pub fn atlas_generation(&self) -> u64 {
        self.atlas.as_ref().map_or(0, TileAtlas::generation)
    }

    /// 图集已占用 slot 数（诊断用）。
    pub fn atlas_used_slots(&self) -> usize {
        self.atlas.as_ref().map_or(0, TileAtlas::used_slots)
    }

    /// 把一张**已解码的瓦片影像**写入该瓦片当前占用的图集 slot。
    ///
    /// 在线影像数据到达时调用：调度器 `complete` 之后，用这里替换掉
    /// 离线裁切的低清占位。瓦片当前不在可见集（没有 slot）时返回错误，
    /// 而不是静默丢数据——调用方应据此决定重试还是放弃。
    pub fn write_tile_image(&mut self, id: TileId, image: &RgbaImage) -> Result<(), FormatError> {
        let atlas = self
            .atlas
            .as_mut()
            .ok_or_else(|| FormatError::param("未启用图集，无法写入瓦片影像"))?;
        let key = atlas_key(id);
        let slot = atlas
            .slot_of(key)
            .ok_or_else(|| FormatError::param("瓦片当前没有图集 slot（可能已出画）"))?;
        atlas.write_slot_image(slot, image)
    }

    /// 取出并清空累积的脏区域，供 `FrameState` 携带给渲染层做增量上传。
    pub fn drain_dirty_regions(&mut self) -> Vec<AtlasRegion> {
        self.atlas
            .as_mut()
            .map_or_else(Vec::new, TileAtlas::drain_dirty)
    }

    /// 当前待上传的脏区域数（诊断用，不清空）。
    pub fn dirty_region_count(&self) -> usize {
        self.atlas.as_ref().map_or(0, TileAtlas::dirty_count)
    }

    /// 按版本回溯图集脏区域；`None` 表示必须全量重传。
    pub fn atlas_dirty_since(&self, since: u64) -> Option<Vec<AtlasRegion>> {
        self.atlas.as_ref().and_then(|a| a.dirty_since(since))
    }

    /// 确保 `ids` 中每个瓦片都有网格，返回本帧新生成的数量。
    ///
    /// 可见集变化时递增 `generation`；同一可见集重复调用不会重复生成，
    /// 也不会重复递增（否则静态画面每帧都会重建 GPU buffer）。
    /// 不带影像时走旧的全局 UV 路径。
    pub fn ensure(
        &mut self,
        ids: &[TileId],
        ellipsoid: &Ellipsoid,
        segments: TileSegments,
    ) -> Result<u64, FormatError> {
        self.ensure_impl(ids, ellipsoid, segments, None)
    }

    /// 图集版：用 `imagery` 为每个可见瓦片裁出子图并写入 slot，
    /// 同时把瓦片网格的 UV 重映射到对应 slot 的内容区。
    pub fn ensure_with_imagery(
        &mut self,
        ids: &[TileId],
        ellipsoid: &Ellipsoid,
        segments: TileSegments,
        imagery: &RgbaImage,
    ) -> Result<u64, FormatError> {
        self.ensure_impl(ids, ellipsoid, segments, Some(imagery))
    }

    fn ensure_impl(
        &mut self,
        ids: &[TileId],
        ellipsoid: &Ellipsoid,
        segments: TileSegments,
        imagery: Option<&RgbaImage>,
    ) -> Result<u64, FormatError> {
        if self.last_ids != ids {
            self.generation = self.generation.wrapping_add(1);
            self.last_ids = ids.to_vec();
        }

        // 先按可见集分配 slot 并写影像，再决定每个网格的目标 UV 变换。
        // 顺序不能反：网格生成时就要知道它属于哪个 slot。
        self.transforms.clear();
        if let (Some(atlas), Some(src)) = (self.atlas.as_mut(), imagery) {
            let keys: Vec<u64> = ids.iter().copied().map(atlas_key).collect();
            let mut rects = Vec::with_capacity(ids.len());
            for &id in ids {
                rects.push(UvRect::from_geo(geographic_rect(id)?));
            }
            atlas.ensure(&keys, &rects, src)?;
            for (i, &id) in ids.iter().enumerate() {
                if let Some(t) = atlas.transform(keys[i]) {
                    self.transforms.insert(id, t);
                }
            }
        }

        // 克隆 Arc 而不是借用 self 字段：循环里还要可变借用 self.meshes。
        let terrain = self.terrain.clone();
        let provider = self.terrain_provider.clone();
        let water_enabled = self.water_enabled;
        let mut created = 0u64;
        for &id in ids {
            let target = self.transforms.get(&id).copied();
            // 缓存命中且 UV 变换没变，直接复用；否则重建并重映射。
            let cached = if water_enabled {
                self.water_meshes.contains_key(&id)
            } else {
                self.meshes.contains_key(&id)
            };
            if cached && self.mesh_transforms.get(&id).copied() == target {
                continue;
            }
            let rect = geographic_rect(id)?;
            if water_enabled {
                // 带水印路径：网格 36 字节，多一个 water 通道。
                // provider 返回 None 时用空高程图兜底，几何与椭球面一致。
                let mut wmesh = if let Some(p) = provider.as_deref() {
                    match p.request_tile_geometry(id) {
                        Some(t) => generate_terrain_tile_mesh_with_water(
                            ellipsoid,
                            rect,
                            segments,
                            &t.data,
                            TerrainMeshOptions::new(p.skirt_height(), p.height_exaggeration())?,
                        )?,
                        None => {
                            let flat = crate::terrain::flat_tile_data(segments);
                            generate_terrain_tile_mesh_with_water(
                                ellipsoid,
                                rect,
                                segments,
                                &flat,
                                TerrainMeshOptions::new(0.0, 1.0)?,
                            )?
                        }
                    }
                } else {
                    let flat = crate::terrain::flat_tile_data(segments);
                    generate_terrain_tile_mesh_with_water(
                        ellipsoid,
                        rect,
                        segments,
                        &flat,
                        TerrainMeshOptions::new(0.0, 1.0)?,
                    )?
                };
                if let Some(t) = target {
                    remap_terrain_uv(&mut wmesh, UvRect::from_geo(rect), &t);
                }
                self.water_meshes.insert(id, wmesh);
                self.meshes.remove(&id);
            } else {
                let mut mesh = if let Some(p) = provider.as_deref() {
                    // 逐瓦片 provider：每个瓦片用自己的高程图生成带裙边网格。
                    // provider 返回 None 时安全回退椭球面，不整帧失败。
                    match p.request_tile_geometry(id) {
                        Some(t) => generate_terrain_tile_mesh(
                            ellipsoid,
                            rect,
                            segments,
                            &t.data,
                            TerrainMeshOptions::new(p.skirt_height(), p.height_exaggeration())?,
                        )?,
                        None => generate_tile_mesh(ellipsoid, rect, segments)?,
                    }
                } else {
                    match terrain.as_deref() {
                        Some(hm) => generate_tile_mesh_with_terrain(ellipsoid, rect, segments, hm)?,
                        // **无地形也要走「地形网格 + 全零高程」这条路**。
                        //
                        // # 为什么不能直接 `generate_tile_mesh`
                        //
                        // `generate_tile_mesh` 生成的网格**没有裙边**。四叉树
                        // 细化后，一块 L8 旁边可能是两块 L9，两个层级的边界
                        // 顶点不共线（球面曲率 + 离散化差异），接缝处露出
                        // 背景色 = 黑。实测（Web 端放大到城市级）表现为：
                        // 地表出现参差不齐的多边形轮廓，轮廓外全黑。
                        //
                        // Cesium 的 `HeightmapTessellator.computeVertices`
                        // 里 `hasSkirts = skirtHeight > 0`，**裙边与有没有
                        // 高程无关**——它只是沿瓦片四边垂一圈面片把缝盖住。
                        //
                        // 这里用 `flat_tile_data`（全零高程）走地形路径，
                        // 复用已经测过的裙边生成逻辑，几何与椭球面完全一致。
                        None => generate_terrain_tile_mesh(
                            ellipsoid,
                            rect,
                            segments,
                            &crate::terrain::flat_tile_data(segments),
                            TerrainMeshOptions::new(DEFAULT_SKIRT_HEIGHT, 1.0)?,
                        )?,
                    }
                };
                if let Some(t) = target {
                    remap_uv(&mut mesh, UvRect::from_geo(rect), &t)?;
                }
                self.meshes.insert(id, mesh);
                self.water_meshes.remove(&id);
            }
            match target {
                Some(t) => {
                    self.mesh_transforms.insert(id, t);
                }
                None => {
                    self.mesh_transforms.remove(&id);
                }
            }
            created += 1;
        }
        self.generated_total = self.generated_total.saturating_add(created);

        if self.meshes.len() > self.max_entries {
            let keep: HashSet<TileId> = ids.iter().copied().collect();
            self.meshes.retain(|k, _| keep.contains(k));
            self.water_meshes.retain(|k, _| keep.contains(k));
            self.mesh_transforms.retain(|k, _| keep.contains(k));
        }
        Ok(created)
    }

    /// 按 `ids` 的顺序取出网格引用，供 `GlobeRenderer::upload_tiles`。
    ///
    /// 缺失的 id（正常情况下不会发生）被跳过而不是 panic：宁可少画
    /// 一个瓦片，也不能让整帧渲染因为一个缓存 miss 而崩溃。
    pub fn ordered<'a>(&'a self, ids: &[TileId]) -> Vec<&'a Mesh> {
        ids.iter().filter_map(|id| self.meshes.get(id)).collect()
    }

    /// 按 `ids` 顺序取出**带水印**网格（`water_enabled` 时使用）。
    pub fn ordered_water<'a>(&'a self, ids: &[TileId]) -> Vec<&'a TerrainMesh> {
        ids.iter()
            .filter_map(|id| self.water_meshes.get(id))
            .collect()
    }

    /// 当前是否走 36 字节水印网格。
    pub fn water_enabled(&self) -> bool {
        self.water_enabled
    }

    /// 按 `TileId` 取单个缓存网格，供地形射线拾取使用。
    ///
    /// 与 [`Self::ordered`] 的区别是保持 `id → mesh` 的对应关系：
    /// GPU ID pass 命中某个瓦片后，需要拿**那一个**网格做精确求交，
    /// 用 `ordered` 的下标会依赖可见集顺序，属于隐式耦合。
    pub fn mesh_of(&self, id: TileId) -> Option<&Mesh> {
        self.meshes.get(&id)
    }

    /// 按 `TileId` 取带水印网格（水印路径下拾取求交用）。
    pub fn water_mesh_of(&self, id: TileId) -> Option<&TerrainMesh> {
        self.water_meshes.get(&id)
    }

    /// 取任意格式的网格用于射线求交，返回 `&Mesh` 的借用视图。
    ///
    /// 水印网格与默认网格的前 32 字节逐位相同（位置/法线/UV），但
    /// **stride 不同**，所以不能直接把 36 字节缓冲当 32 字节读。
    /// 这里对水印网格降级成 `Mesh` 返回：拾取是每帧一次的独立操作，
    /// 顶点量在几千级，复制一次远比维护两套求交代码划算。
    pub fn mesh_for_pick(&self, id: TileId) -> Option<Mesh> {
        if let Some(m) = self.meshes.get(&id) {
            return Some(m.clone());
        }
        self.water_meshes.get(&id).map(|m| m.to_mesh())
    }

    /// 当前可见集版本号。
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// 常驻网格数。
    pub fn len(&self) -> usize {
        self.meshes.len().max(self.water_meshes.len())
    }

    /// 是否为空。
    pub fn is_empty(&self) -> bool {
        self.meshes.is_empty() && self.water_meshes.is_empty()
    }

    /// 累计生成的网格数（用于性能诊断）。
    pub fn generated_total(&self) -> u64 {
        self.generated_total
    }

    /// 清空缓存。
    pub fn clear(&mut self) {
        self.meshes.clear();
        self.water_meshes.clear();
        self.transforms.clear();
        self.mesh_transforms.clear();
        self.last_ids.clear();
        self.generation = self.generation.wrapping_add(1);
    }
}

/// 把带水印网格的 UV 重映射到图集 slot。
///
/// 与 [`remap_uv`] 同语义，只是作用在 36 字节顶点上。单独写一份而不是
/// 泛型化，是因为 `remap_uv` 已经在 atlas 模块里被大量测试覆盖，
/// 这里保持最直白的实现更容易对照。
fn remap_terrain_uv(mesh: &mut TerrainMesh, rect: UvRect, t: &UvTransform) {
    let du = rect.width();
    let dv = rect.height();
    for v in &mut mesh.vertices {
        let mut u = f64::from(v.uv[0]);
        // 与 `atlas::remap_uv` 逐字一致：跨 u 接缝时补 1，再局部归一化。
        if u < rect.u0 - 1e-9 {
            u += 1.0;
        }
        let tu = ((u - rect.u0) / du).clamp(0.0, 1.0);
        let tv = ((f64::from(v.uv[1]) - rect.v0) / dv).clamp(0.0, 1.0);
        let [au, av] = t.apply([tu, tv]);
        v.uv = [au as f32, av as f32];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn e() -> Ellipsoid {
        Ellipsoid::WGS84
    }

    fn l2_tiles() -> Vec<TileId> {
        // Geographic level 2：8 列 × 4 行，全部瓦片
        let mut out = Vec::new();
        for y in 0..4 {
            for x in 0..8 {
                out.push(TileId::new(TilingScheme::Geographic, 2, x, y).unwrap());
            }
        }
        out
    }

    #[test]
    fn 矩形覆盖全球且接壤处逐位一致() {
        let ids = l2_tiles();
        let rects: Vec<GeoRect> = ids.iter().map(|&id| geographic_rect(id).unwrap()).collect();
        // 所有瓦片都能通过 GeoRect 校验（含 0° 接缝吸附）
        assert_eq!(rects.len(), 32);
        // 同一行相邻列：east(x) == west(x+1)
        for y in 0..4 {
            for x in 0..7 {
                let a = rects[y * 8 + x];
                let b = rects[y * 8 + x + 1];
                assert_eq!(a.east, b.west, "行 {y} 列 {x} 经度边界应逐位一致");
            }
        }
        // 同一列相邻行：north(y) == south(y+1)
        for y in 0..3 {
            for x in 0..8 {
                let a = rects[y * 8 + x];
                let b = rects[(y + 1) * 8 + x];
                assert_eq!(a.north, b.south, "行 {y} 列 {x} 纬度边界应逐位一致");
            }
        }
        assert_eq!(rects[0].west, -PI);
        assert_eq!(rects[7].east, PI);
        assert_eq!(rects[0].south, -FRAC_PI_2);
        assert_eq!(rects[24].north, FRAC_PI_2);
    }

    #[test]
    fn 零度经线边界精确为零且不跨接缝() {
        let west_half = TileId::new(TilingScheme::Geographic, 1, 1, 0).unwrap();
        let east_half = TileId::new(TilingScheme::Geographic, 1, 2, 0).unwrap();
        let a = geographic_rect(west_half).unwrap();
        let b = geographic_rect(east_half).unwrap();
        assert_eq!(a.east, 0.0);
        assert_eq!(b.west, 0.0);
        assert!(a.west < 0.0 && b.east > 0.0);
    }

    #[test]
    fn 非法瓦片被拒绝() {
        let merc = TileId::new(TilingScheme::WebMercator, 2, 0, 0).unwrap();
        assert!(geographic_rect(merc).is_err());
        assert!(
            geographic_rect(TileId {
                level: MAX_LEVEL + 1,
                ..TileId::new(TilingScheme::Geographic, 0, 0, 0).unwrap()
            })
            .is_err()
        );
    }

    #[test]
    fn ensure生成网格且generation随可见集变化() {
        let mut cache = TileMeshCache::with_defaults();
        let ids = l2_tiles();
        let n = cache
            .ensure(&ids, &e(), TileSegments::new(8, 8).unwrap())
            .unwrap();
        assert_eq!(n, 32);
        assert_eq!(cache.len(), 32);
        assert_eq!(cache.generation(), 1);
        assert_eq!(cache.generated_total(), 32);

        // 同一可见集：零新增、generation 不变
        let n2 = cache
            .ensure(&ids, &e(), TileSegments::new(8, 8).unwrap())
            .unwrap();
        assert_eq!(n2, 0);
        assert_eq!(cache.generation(), 1);
        assert_eq!(cache.generated_total(), 32);
    }

    #[test]
    fn 可见集变化才递增generation() {
        let mut cache = TileMeshCache::with_defaults();
        let ids = l2_tiles();
        cache.ensure(&ids, &e(), TileSegments::default()).unwrap();
        let subset = &ids[0..4];
        cache.ensure(subset, &e(), TileSegments::default()).unwrap();
        assert_eq!(cache.generation(), 2);
        assert_eq!(cache.ordered(subset).len(), 4);
        // 切回全量：已缓存的仍在，不重新生成
        let created = cache.ensure(&ids, &e(), TileSegments::default()).unwrap();
        assert_eq!(created, 0, "之前生成的瓦片应仍在缓存中");
        assert_eq!(cache.generation(), 3);
    }

    #[test]
    fn ordered保持顺序且每个网格合法() {
        let mut cache = TileMeshCache::with_defaults();
        let ids = l2_tiles();
        cache
            .ensure(&ids, &e(), TileSegments::new(4, 4).unwrap())
            .unwrap();
        let meshes = cache.ordered(&ids);
        assert_eq!(meshes.len(), 32);
        // 每瓦片三角形数 = 顶面 + 裙边。
        //
        // 无地形路径现在也走「地形网格 + 全零高程」（`DEFAULT_SKIRT_HEIGHT`），
        // 所以比早先多了裙边。裙边的量：
        //   每边 4 个四边形（4 段的瓦片有 5 个边界顶点）→ 8 个三角形，
        //   四边共 32 个。顶面 4×4×2 = 32。合计 64。
        //
        // 这条断言原本是 32（无裙边）。改成 64 不是为了「让测试过」，
        // 而是因为**无裙边就是那个「放大后边缘变黑」的 bug**——
        // 详见 `DEFAULT_SKIRT_HEIGHT` 的说明。
        let expected = 4 * 4 * 2 + 4 * 4 * 2;
        for m in meshes {
            m.validate().unwrap();
            assert_eq!(
                m.triangle_count(),
                expected,
                "三角形数应为顶面 {0} + 裙边 {1} = {2}",
                4 * 4 * 2,
                4 * 4 * 2,
                expected
            );
        }
    }

    #[test]
    fn 容量上限触发按可见集裁剪() {
        let mut cache = TileMeshCache::new(8);
        let ids = l2_tiles();
        cache
            .ensure(&ids, &e(), TileSegments::new(2, 2).unwrap())
            .unwrap();
        assert_eq!(cache.len(), 32, "本帧可见集本身大于容量时全部保留");
        let subset = &ids[0..4];
        cache
            .ensure(subset, &e(), TileSegments::new(2, 2).unwrap())
            .unwrap();
        assert_eq!(cache.len(), 4, "不可见的旧瓦片应被裁掉");
    }

    #[test]
    fn clear后重新生成() {
        let mut cache = TileMeshCache::with_defaults();
        let ids = l2_tiles();
        cache
            .ensure(&ids, &e(), TileSegments::new(2, 2).unwrap())
            .unwrap();
        let g = cache.generation();
        cache.clear();
        assert!(cache.is_empty());
        assert!(cache.generation() > g);
        let n = cache
            .ensure(&ids, &e(), TileSegments::new(2, 2).unwrap())
            .unwrap();
        assert_eq!(n, 32);
    }

    #[test]
    fn 启用地形会重建网格并改变顶点位置() {
        let mut cache = TileMeshCache::with_defaults();
        let ids = l2_tiles();
        let seg = TileSegments::new(4, 4).unwrap();
        cache.ensure(&ids, &e(), seg).unwrap();
        let before: Vec<[f32; 3]> = cache
            .ordered(&ids)
            .iter()
            .map(|m| m.vertices[10].position)
            .collect();
        let g = cache.generation();
        assert!(!cache.terrain_enabled());

        let hm = Arc::new(Heightmap::procedural(64, 32, 8000.0).unwrap());
        cache.enable_terrain(hm);
        assert!(cache.terrain_enabled());
        assert!(cache.is_empty(), "几何变了，旧缓存必须清空");
        assert!(cache.generation() > g);
        let created = cache.ensure(&ids, &e(), seg).unwrap();
        assert_eq!(created, 32);
        let after: Vec<[f32; 3]> = cache
            .ordered(&ids)
            .iter()
            .map(|m| m.vertices[10].position)
            .collect();
        let changed = before
            .iter()
            .zip(&after)
            .filter(|(a, b)| (0..3).any(|k| (f64::from(a[k]) - f64::from(b[k])).abs() > 100.0))
            .count();
        assert!(changed > 0, "地形应真的改变顶点位置");

        cache.disable_terrain();
        assert!(!cache.terrain_enabled());
        cache.ensure(&ids, &e(), seg).unwrap();
        let restored: Vec<[f32; 3]> = cache
            .ordered(&ids)
            .iter()
            .map(|m| m.vertices[10].position)
            .collect();
        assert_eq!(before, restored, "关闭地形后逐位回到椭球网格");
    }

    #[test]
    fn provider路径生成带裙边网格且静态帧复用() {
        let mut cache = TileMeshCache::with_defaults();
        let ids = l2_tiles();
        let seg = TileSegments::new(4, 4).unwrap();
        let p = Arc::new(crate::terrain::ProceduralTerrainProvider::desktop());
        let (v, t) = earth_formats::tile_mesh::terrain_mesh_counts(seg, true);
        cache.enable_terrain_provider(p);
        assert!(cache.terrain_provider_enabled());
        assert_eq!(cache.terrain_provider_name(), Some("procedural-heightmap"));
        assert_eq!(cache.terrain_skirt_height(), 1000.0);
        assert!(!cache.terrain_enabled(), "provider 与全局图互斥");

        // `ProceduralTerrainProvider::desktop()` 带水印，因此走 36 字节网格。
        assert!(
            cache.water_enabled(),
            "provider 带 waterMask 时应启用水印网格"
        );
        let created = cache.ensure(&ids, &e(), seg).unwrap();
        assert_eq!(created, 32);
        let (wet, total, vertices) = {
            let watered = cache.ordered_water(&ids);
            assert_eq!(watered.len(), ids.len(), "水印路径下每瓦片都应有网格");
            for m in &watered {
                m.validate().unwrap();
                assert_eq!(m.vertex_count(), v, "应含裙边顶点");
                assert_eq!(m.triangle_count(), t, "应含裙边三角形");
                assert!(m.vertices.iter().all(|x| (0.0..=1.0).contains(&x.water)));
            }
            let first = &watered[0];
            (
                first.vertices.iter().filter(|x| x.water > 0.5).count(),
                first.vertices.len(),
                v,
            )
        };
        let _ = vertices;
        assert!(
            cache.ordered(&ids).is_empty(),
            "水印路径下 32 字节缓存应为空"
        );
        // 静态帧：可见集不变 → 零新增
        assert_eq!(cache.ensure(&ids, &e(), seg).unwrap(), 0);
        // 水印网格必须真的带水（程序化 provider 按海平面生成陆海分布）
        assert!(wet > 0 && wet < total, "瓦片内应同时有陆与海");
    }

    #[test]
    fn 无水印provider走默认32字节网格() {
        let mut cache = TileMeshCache::with_defaults();
        let ids = l2_tiles();
        let seg = TileSegments::new(4, 4).unwrap();
        let p = crate::terrain::ProceduralTerrainProvider::new(
            4, 32, 8000.0, 1.0, 1000.0, 1.0, false, // 关掉水印
        )
        .unwrap();
        cache.enable_terrain_provider(Arc::new(p));
        assert!(!cache.water_enabled());
        cache.ensure(&ids, &e(), seg).unwrap();
        assert_eq!(cache.ordered(&ids).len(), ids.len());
        assert!(cache.ordered_water(&ids).is_empty());
        assert!(cache.mesh_of(ids[3]).is_some());
    }

    #[test]
    fn provider关闭后回到椭球网格() {
        let mut cache = TileMeshCache::with_defaults();
        let ids = l2_tiles();
        let seg = TileSegments::new(4, 4).unwrap();
        cache.enable_terrain_provider(Arc::new(
            crate::terrain::ProceduralTerrainProvider::desktop(),
        ));
        cache.ensure(&ids, &e(), seg).unwrap();
        let (with_skirt_v, _) = earth_formats::tile_mesh::terrain_mesh_counts(seg, true);
        assert_eq!(
            cache.ordered_water(&ids)[0].vertex_count(),
            with_skirt_v,
            "desktop provider 带水印，应生成 36 字节带裙边网格"
        );

        cache.disable_terrain_provider();
        assert!(!cache.water_enabled(), "关闭 provider 必须同时关掉水印格式");
        assert!(!cache.terrain_provider_enabled());
        assert!(cache.is_empty());
        cache.ensure(&ids, &e(), seg).unwrap();
        // 无地形路径现在也带裙边（修「放大后边缘变黑」），所以顶点数是
        // **带裙边**的那个量，不再是 `seg.vertex_count()`（裸顶面）。
        let (with_skirt_plain, _) = earth_formats::tile_mesh::terrain_mesh_counts(seg, true);
        assert_eq!(
            cache.mesh_of(ids[0]).unwrap().vertex_count(),
            with_skirt_plain,
            "无地形瓦片也必须带裙边，否则相邻层级的缝会露出背景色"
        );
    }

    #[test]
    fn 椭球provider不改变网格顶点数() {
        let mut cache = TileMeshCache::with_defaults();
        let ids = l2_tiles();
        let seg = TileSegments::new(4, 4).unwrap();
        cache
            .enable_terrain_provider(Arc::new(crate::terrain::EllipsoidTerrainProvider::desktop()));
        assert_eq!(cache.terrain_skirt_height(), 0.0);
        cache.ensure(&ids, &e(), seg).unwrap();
        let (v, t) = earth_formats::tile_mesh::terrain_mesh_counts(seg, false);
        assert_eq!(cache.mesh_of(ids[0]).unwrap().vertex_count(), v);
        assert_eq!(cache.mesh_of(ids[0]).unwrap().triangle_count(), t);
    }
}
