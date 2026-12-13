//! 引擎装配：把数学、几何、场景、调度、渲染串成稳定 API。
//!
//! # 这一层解决什么问题
//!
//! 下面五层各自都能独立测试，但用户不会去手动拼 `Camera` +
//! `generate_ellipsoid` + `Node::group_with` + `cull_tree` + `record_commands`。
//! [`Engine`] 提供一个「给我视口尺寸，还我一帧」的门面，
//! 并把所有跨层约定（Reverse-Z 清屏、只传 P 不传 P·V、
//! 命令图排序、请求去重）封在内部，调用方没有机会写错。
//!
//! # 为什么不依赖窗口
//!
//! `Engine` 是**纯 CPU** 的：它产出 [`FrameState`]，不碰 wgpu、不碰窗口。
//! 真正创建设备与 Surface 的是 [`crate::session::RenderSession`]。
//! 这样拆分后：
//!
//! - 引擎逻辑可以在无显卡的 CI 里跑完整测试；
//! - Web / 桌面 / Android 只需各自的 `RenderSession`，引擎一行不改；
//! - 离屏渲染与窗口渲染共用同一帧数据，天然对得上。
//!
//! # 关于逻辑资源句柄
//!
//! 场景树里的 `GeometryHandle` / `PipelineId` 用的是**逻辑槽位号**
//! （0=顶点缓冲、1=索引缓冲、2=材质，管线 0=不透明、1=拾取）。
//! 它们只用于命令排序与「是否可绘制」校验，不是 GPU 对象指针。
//! 真正的 GPU 资源由 `RenderSession` 持有。这样引擎在未绑定设备时
//! 也能产出完整的、可校验的命令图。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use earth_core::{Diagnostic, DiagnosticLevel};
use earth_formats::{
    Mesh,
    atlas::AtlasRegion,
    imagery::{RgbaImage, procedural_world_map},
    sphere,
    terrain::Heightmap,
};
use earth_math::bounds::BoundingSphere;
use earth_math::ellipsoid::Cartographic;
use earth_math::relative::RelativeTransform;
use earth_renderer::{CommandGraph, PipelineId, ResourceId};
use earth_scene::record::{RecordConfig, record_commands};
use earth_scene::{Model, Node, cull::cull_tree, node::GeometryHandle};
use earth_streaming::{
    LodView, RequestPriority, ResourceBudget, Scheduler, TileId, TilingScheme, screen_space_error,
    select_tiles, tile_at,
};
use glam::{DMat4, DVec3};

use crate::{
    EngineError,
    config::EngineConfig,
    frame::FrameState,
    frame::FrameStats,
    online_tiles::{TileDataSource, extent_from_rect},
    orbit::OrbitCamera,
    tiles::{TileMeshCache, geographic_rect},
    tiles3d_content::{TileModel, Tiles3dContentSource, Tiles3dModelCache},
};

/// 逻辑资源槽位。
const VB_SLOT: u32 = 0;
const IB_SLOT: u32 = 1;
const MATERIAL_SLOT: u32 = 2;
const OPAQUE_PIPELINE_SLOT: u32 = 0;
const PICK_PIPELINE_SLOT: u32 = 1;

/// 离线程序化影像尺寸。真实影像由 [`EngineConfig::imagery_path`] 覆盖。
///
/// 512 KB 像素、约 2 MB RGBA，生成只需几十毫秒；仅在「没有在线影像」
/// 时使用，不追求清晰度，只保证地球可辨认。
const FALLBACK_IMAGERY: (u32, u32) = (1024, 512);

/// 加载影像，失败时回退到程序化底图并留下诊断。
///
/// 这里刻意**不把「文件不存在」当成致命错误**：影像是可替换的数据源，
/// 缺数据只影响观感，不该让整个引擎（以及 CI 的全部测试）启动失败。
fn load_imagery(config: &EngineConfig) -> Result<(RgbaImage, Vec<Diagnostic>), EngineError> {
    // 内存影像优先：Web 端 fetch 回字节自己解码后走这条，没有文件系统
    // 也能显示真实地表。
    if let Some(img) = &config.imagery {
        return Ok((
            img.as_ref().clone(),
            vec![Diagnostic::info(format!(
                "影像已加载（内存）：{}×{}",
                img.width(),
                img.height()
            ))],
        ));
    }

    let Some(path) = &config.imagery_path else {
        let image = procedural_world_map(FALLBACK_IMAGERY.0, FALLBACK_IMAGERY.1)?;
        return Ok((
            image,
            vec![Diagnostic::info("未指定影像文件，使用程序化离线底图")],
        ));
    };

    match RgbaImage::load_ppm(path) {
        Ok(image) => Ok((
            image,
            vec![Diagnostic::info(format!(
                "影像已加载：{}（在线 GIS 数据）",
                path.display()
            ))],
        )),
        Err(e) => {
            log::warn!("影像 {} 加载失败：{e}；回退程序化底图", path.display());
            let image = procedural_world_map(FALLBACK_IMAGERY.0, FALLBACK_IMAGERY.1)?;
            Ok((
                image,
                vec![Diagnostic::info(format!(
                    "影像 {} 不可用（{e}），已回退程序化底图",
                    path.display()
                ))],
            ))
        }
    }
}

/// 三维地球引擎（CPU 侧）。
pub struct Engine {
    config: EngineConfig,
    camera: OrbitCamera,
    scene: Node,
    mesh: Mesh,
    imagery: RgbaImage,
    scheduler: Scheduler<TileId>,
    /// 瓦片网格缓存（CPU 侧），`RenderSession` 按可见集取用。
    tile_meshes: TileMeshCache,
    /// 上一帧 LOD 选出的可见瓦片。
    visible_tiles: Vec<TileId>,
    /// 上一次 3D Tiles 遍历失败的原因（去重日志用，成功后清空）。
    tiles3d_last_error: Option<String>,
    /// 可选的按瓦片在线影像数据源。
    ///
    /// `None`（默认）时图集内容全部来自整幅等距圆柱贴图的 `crop_uv`；
    /// `Some` 时由它把网络/磁盘瓦片装配成每个 slot 的影像。
    tile_source: Option<Arc<dyn TileDataSource>>,
    /// 已交付到图集的瓦片 → 内容版本。
    ///
    /// 重投影一张瓦片要拼 mosaic + 逐像素采样，不能每帧重做。
    /// 记录版本后，只有首次交付或显式 [`Self::invalidate_tile_imagery`]
    /// 才重新装配；后续帧复用调度器缓存里的字节。
    tile_delivery: HashMap<TileId, u64>,
    record_config: RecordConfig,
    frame: u64,
    diagnostics: Vec<Diagnostic>,
    /// 3D Tiles 模型内容缓存（与地球瓦片完全独立的一条渲染线）。
    tiles3d_models: Tiles3dModelCache,
    /// 本帧 3D Tiles 需要绘制的 tile 及其模型。
    visible_models: Vec<(u32, Arc<TileModel>)>,
    /// 本帧 3D Tiles 需要绘制的点云（与模型并列，走 point-list 管线）。
    visible_point_clouds: Vec<(u32, Arc<earth_formats::pnts::Pnts>)>,
    /// 矢量要素集合（billboard）。
    ///
    /// 不属于场景树的一部分：它不参与剔除（自己做地平线+视锥剔除）、
    /// 不进命令图（走独立的一遍 pass）。理由见 `billboard` 模块文档。
    billboards: crate::billboard::BillboardCollection,
    /// 本帧 3D Tiles 的选择统计。
    tiles3d_stats: Tiles3dStats,
}

/// 一帧的 3D Tiles 统计。
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Tiles3dStats {
    /// 树里被访问的节点数。
    pub visited: usize,
    /// 选中绘制的 tile 数。
    pub selected: usize,
    /// 内容仍在等待/加载中的 tile 数。
    pub pending: usize,
    /// 本帧新解析的 tile 数。
    pub parsed: u64,
    /// 选中 tile 的三角形总数。
    pub triangles: usize,
    /// 选中 tile 的点云点数。
    ///
    /// 与 `triangles` 并列：点云不产生三角形，只看三角形数会以为
    /// 「点云加载失败」，实际上它只是走另一条绘制路径。
    pub points: usize,
}

impl Engine {
    /// 用配置装配引擎。
    pub fn new(config: EngineConfig) -> Result<Self, EngineError> {
        config.validate()?;

        let mesh = sphere::generate_ellipsoid(&config.ellipsoid, config.segments)?;
        let bounds = BoundingSphere::new(DVec3::ZERO, config.ellipsoid.semi_major);

        let geometry = GeometryHandle {
            vertex_buffer: ResourceId::new(VB_SLOT, 0),
            index_buffer: ResourceId::new(IB_SLOT, 0),
            material: ResourceId::new(MATERIAL_SLOT, 0),
            index_count: mesh.indices.len() as u32,
        };
        let globe = Model::new("globe", bounds).with_geometry(geometry);
        // 世界根节点也带包围球：组节点被剔除时整棵子树跳过，这是剔除的主要收益。
        let scene = Node::group_with("world", vec![Some(globe.into_node())], bounds);

        let (cache_bytes, max_in_flight, max_queued) = config.budget_params();
        let budget = ResourceBudget::new(cache_bytes, max_in_flight, max_queued)?;
        let record_config = RecordConfig::new(
            PipelineId::new(OPAQUE_PIPELINE_SLOT, 0),
            PipelineId::new(PICK_PIPELINE_SLOT, 0),
        );

        let (imagery, diagnostics) = load_imagery(&config)?;

        let mut tile_meshes = TileMeshCache::with_defaults();
        if config.tile_lod.enabled
            && let Some(atlas) = config.tile_lod.atlas
        {
            tile_meshes.enable_atlas(atlas)?;
        }
        // 地形开关放在配置里，窗口模式（由平台层构造 Engine）也能生效。
        // 关闭 LOD 时没有瓦片网格，高程图自然不参与——单网格基线保持椭球。
        if config.tile_lod.enabled
            && let Some(heightmap) = &config.terrain
        {
            tile_meshes.enable_terrain(Arc::clone(heightmap));
        }
        // 逐瓦片 provider 与全局高程图在 EngineConfig::validate 里已互斥；
        // 这里仍然只在启用 LOD 时接线，保证单网格基线不受影响。
        if config.tile_lod.enabled
            && let Some(provider) = &config.terrain_provider
        {
            tile_meshes.enable_terrain_provider(Arc::clone(provider));
        }

        Ok(Self {
            config,
            camera: OrbitCamera::beijing_overview(),
            scene,
            mesh,
            imagery,
            scheduler: Scheduler::new(budget),
            tile_meshes,
            visible_tiles: Vec::new(),
            tiles3d_last_error: None,
            tile_source: None,
            tile_delivery: HashMap::new(),
            record_config,
            frame: 0,
            diagnostics,
            tiles3d_models: Tiles3dModelCache::new(),
            visible_models: Vec::new(),
            visible_point_clouds: Vec::new(),
            billboards: crate::billboard::BillboardCollection::new(),
            tiles3d_stats: Tiles3dStats::default(),
        })
    }

    /// 挂载一个 3D Tiles tileset 与内容源。
    ///
    /// 重复调用会替换现有的 tileset 并清空模型缓存。
    pub fn attach_tiles3d(
        &mut self,
        tileset: Arc<earth_formats::tiles3d_json::TilesetJson>,
        source: Arc<dyn Tiles3dContentSource>,
    ) {
        self.tiles3d_models.attach(tileset, source);
        self.visible_models.clear();
        self.visible_point_clouds.clear();
        self.tiles3d_stats = Tiles3dStats::default();
    }

    /// 卸载 3D Tiles。
    pub fn detach_tiles3d(&mut self) {
        self.tiles3d_models.detach();
        self.visible_models.clear();
        self.visible_point_clouds.clear();
        self.tiles3d_stats = Tiles3dStats::default();
    }

    /// 数据源是否是异步的（需要多帧推进才能交付内容）。
    ///
    /// 判据是「`poll` 的非默认实现」——用一个哨兵调用探测会改变状态，
    /// 所以这里按数据源名称约定：异步源在自己的 `name()` 里带 `http` 前缀。
    /// 更稳的做法是在 trait 上加一个 `fn is_async(&self) -> bool { false }`，
    /// 但那会让所有实现都要跟着改；当前只有一个异步源，用名称约定足够，
    /// 且失败表现是「只等一帧就出图」，不会错得很隐蔽。
    pub fn tile_source_is_async(&self) -> bool {
        self.tile_source
            .as_ref()
            .map(|s| s.is_async())
            .unwrap_or(false)
    }

    /// 是否已挂载 3D Tiles。
    pub fn tiles3d_active(&self) -> bool {
        self.tiles3d_models.is_active()
    }

    /// 已解析的 3D Tiles 内容数。
    pub fn tiles3d_loaded_count(&self) -> usize {
        self.tiles3d_models.loaded_count()
    }

    /// 已解析的带贴图基元数。
    ///
    /// 贴图从 glTF 解出来到真的被着色器采样，中间还有好几段（上传纹理、
    /// 切管线、切绑定组）。这个计数是**解析侧**的锚点：它不为 0 而画面上
    /// 没有贴图，问题必然在渲染侧；它为 0 则是解析就把贴图丢了。
    pub fn tiles3d_textured_primitive_count(&self) -> usize {
        self.tiles3d_models.textured_primitive_count()
    }

    /// 已挂载 tileset 的全部内容 uri（未挂载时为空）。
    ///
    /// 给 Web 端用：引擎的 `Tiles3dContentSource::fetch` 是同步的，
    /// 浏览器只能异步下载，所以页面需要先知道「有哪些内容要下」。
    /// 这里按 tileset 声明顺序返回，调用方自行去重与限流。
    pub fn tileset_content_uris(&self) -> Vec<Option<String>> {
        self.tiles3d_models
            .tileset()
            .map(|t| t.content_uris.clone())
            .unwrap_or_default()
    }

    /// 本帧 3D Tiles 统计。
    pub fn tiles3d_stats(&self) -> Tiles3dStats {
        self.tiles3d_stats
    }

    /// 本帧要绘制的 3D Tiles 模型（tile id 与模型）。
    pub fn visible_models(&self) -> &[(u32, Arc<TileModel>)] {
        &self.visible_models
    }

    /// 3D Tiles 的一帧：遍历选瓦片 → 加载内容 → 收集模型。
    ///
    /// 相机参数来自地球的同一套 `Camera`，只是转成 `TraversalView`
    /// 需要的纯数值形式（`earth-streaming` 不依赖 `earth-math`）。
    fn update_tiles3d(
        &mut self,
        eye: DVec3,
        width: u32,
        height: u32,
    ) -> Result<Tiles3dStats, EngineError> {
        // 取「已回填 content_ready」的树：遍历器靠它判断 REPLACE 能否细化。
        let Some(tileset) = self.tiles3d_models.marked_tileset() else {
            return Ok(Tiles3dStats::default());
        };
        // 朝向：看向地球中心附近的最深 tile 包围球中心，避免相机倾斜时
        // 误剔除。用「地心」会让水平视线也带上向下的分量，所以取
        // tileset 根包围球中心作为注视点更稳。
        let root_sphere = tileset
            .tileset
            .tiles
            .first()
            .map(|t| {
                t.bounding_volume
                    .bounding_sphere(self.config.ellipsoid.semi_minor)
            })
            .transpose()
            .map_err(|e| EngineError::InvalidConfig(format!("3D Tiles 根包围体非法：{e}")))?;
        let target = root_sphere.map_or(DVec3::ZERO, |s| DVec3::from_array(s.center));
        let forward = (target - eye).normalize_or_zero();
        if forward.length_squared() <= 0.0 {
            return Ok(Tiles3dStats::default());
        }
        let up = self.config.ellipsoid.surface_normal_at(
            self.config
                .ellipsoid
                .from_cartesian(eye)
                .unwrap_or_else(|| Cartographic::from_degrees(0.0, 0.0, 0.0).unwrap()),
        );

        // **视锥退化兜底**：当注视点正好是地心时，`forward` 与地表法线
        // `up` 都沿半径方向、几乎平行，叉乘得不到稳定的右向量，
        // 遍历器会拒绝构建视锥（`InvalidTiles3dInput`）。
        //
        // 这在真实数据里也会发生（任何以地心为中心的 tileset）。做法与
        // Cesium 的 `Camera.frustum` 一致：换一个不平行的参考方向。
        // 用相机自身的 `heading` 方向（与半径垂直）最自然。
        let up = if forward.dot(up).abs() > 0.999 {
            let c = self.camera.to_camera(&self.config.ellipsoid, width, height);
            match c {
                // `camera_to_ecef` 的 X 轴（右方向）天然与视线垂直。
                Ok(cam) => {
                    let right = DVec3::from_array([
                        cam.camera_to_ecef.x_axis.x,
                        cam.camera_to_ecef.x_axis.y,
                        cam.camera_to_ecef.x_axis.z,
                    ]);
                    // `up' = right × forward` 保证三者正交。
                    right.cross(forward).normalize_or_zero()
                }
                Err(_) => up,
            }
        } else {
            up
        };
        if up.length_squared() <= 0.0 {
            return Ok(Tiles3dStats::default());
        }

        let view = earth_streaming::TraversalView {
            camera_position: [eye.x, eye.y, eye.z],
            camera_forward: [forward.x, forward.y, forward.z],
            camera_up: [up.x, up.y, up.z],
            vertical_fov: earth_math::camera::Camera::cesium_fov(width, height),
            viewport_height: height,
            viewport_width: width,
            planet_radius: self.config.ellipsoid.semi_minor,
        };
        let config = earth_streaming::TraversalConfig::cesium_defaults();
        let selection = earth_streaming::select_tiles_3d(&tileset.tileset, &view, &config)
            .map_err(|e| EngineError::InvalidConfig(format!("3D Tiles 遍历失败：{e}")))?;

        let before = self.tiles3d_models.parse_count();
        let mut stats = Tiles3dStats {
            visited: selection.visited,
            selected: selection.selected.len(),
            ..Tiles3dStats::default()
        };
        // 先加载 `requested`（内容未到的节点），再处理 `selected`（可画的）。
        // 只遍历 `selected` 会永远等不到内容：选中只发生在「已加载」之后，
        // 而加载正是由 `requested` 驱动的——这是 3D Tiles 遍历与本地内容
        // 之间最容易漏掉的一环。
        for &id in &selection.requested {
            match self.tiles3d_models.ensure(id) {
                Ok(Some(_)) => {} // 本帧刚到，下一帧会进 selected
                Ok(None) => stats.pending += 1,
                Err(e) => {
                    self.diagnostics.push(Diagnostic::new(
                        DiagnosticLevel::Warning,
                        format!("3D Tiles tile {id} 加载失败：{e}"),
                    ));
                }
            }
        }
        // 加载后重新取一次模型：同一帧里请求到位的节点可以直接画，
        // 避免「内容到了还要多等一帧」的闪烁。
        for &id in &selection.selected {
            match self.tiles3d_models.ensure(id) {
                Ok(Some(model)) => {
                    stats.triangles += model.triangles;
                    self.visible_models.push((id, model));
                }
                Ok(None) => {
                    // `ensure` 返回 `None` 有两种含义：内容还没到（pending），
                    // 或者内容到了但**不是三角形**（点云）。后者必须单独
                    // 收集，否则点云会被算成 pending 并被静默丢弃——
                    // 画面里少一片数据却没有任何提示。
                    //
                    // `Arc` 克隆而不是复制点集：一帧里同一个点云 tile 会被
                    // 收集一次，缓存里的数据不动。
                    match self.tiles3d_models.point_cloud(id) {
                        Some(pc) => {
                            stats.points += pc.len();
                            let pc = Arc::clone(pc);
                            self.visible_point_clouds.push((id, pc));
                        }
                        None => stats.pending += 1,
                    }
                }
                Err(e) => {
                    // 单个 tile 解析失败不该让整帧失败：记录下来，
                    // 继续画其余的。失败已被缓存，不会每帧重复。
                    self.diagnostics.push(Diagnostic::new(
                        DiagnosticLevel::Warning,
                        format!("3D Tiles tile {id} 加载失败：{e}"),
                    ));
                }
            }
        }
        stats.parsed = self.tiles3d_models.parse_count() - before;
        Ok(stats)
    }

    /// 用桌面默认配置装配。
    pub fn with_defaults() -> Result<Self, EngineError> {
        Self::new(EngineConfig::desktop())
    }

    /// 配置（只读）。
    pub fn config(&self) -> &EngineConfig {
        &self.config
    }

    /// 轨道相机（只读）。
    pub fn camera(&self) -> &OrbitCamera {
        &self.camera
    }

    /// 轨道相机（可修改，供鼠标交互）。
    pub fn camera_mut(&mut self) -> &mut OrbitCamera {
        &mut self.camera
    }

    /// 场景树（只读）。
    pub fn scene(&self) -> &Node {
        &self.scene
    }

    /// 程序化地球网格（只读）。
    ///
    /// 这是**关闭分块 LOD 时**的唯一几何；启用 LOD 后它只作为
    /// `RenderSession::upload` 的初始占位，`prepare` 会换成瓦片集。
    pub fn mesh(&self) -> &Mesh {
        &self.mesh
    }

    /// 瓦片网格缓存（只读，`RenderSession::sync_tiles` 取用）。
    pub fn tile_meshes(&self) -> &TileMeshCache {
        &self.tile_meshes
    }

    /// 上一帧 LOD 选出的可见瓦片（只读）。
    pub fn visible_tiles(&self) -> &[TileId] {
        &self.visible_tiles
    }

    /// 当前瓦片集版本号。可见集变化时递增，静态画面保持不变。
    pub fn tile_generation(&self) -> u64 {
        self.tile_meshes.generation()
    }

    /// 当前地球影像（只读）。`RenderSession::upload` 会把它上传到 GPU。
    pub fn imagery(&self) -> &RgbaImage {
        &self.imagery
    }

    /// 当前应上传到 GPU 的影像：启用图集时是图集，否则是整幅贴图。
    pub fn active_imagery(&self) -> &RgbaImage {
        if self.config.tile_lod.enabled
            && let Some(img) = self.tile_meshes.atlas_image()
        {
            return img;
        }
        &self.imagery
    }

    /// 图集内容版本号（未启用图集时恒为 0）。
    /// 这张瓦片是否已经收到过影像（诊断用）。
    ///
    /// `tile_delivery` 是引擎内部记录，外部看不到；「哪些瓦片一直显示
    /// 程序化底图」必须靠它判断——不能靠猜坐标映射。
    pub fn has_delivery(&self, level: u32, x: u32, y: u32) -> bool {
        self.tile_delivery.keys().any(|k| {
            let (l, tx, ty) = (k.level, k.x, k.y);
            l == level && tx == x && ty == y
        })
    }

    pub fn atlas_generation(&self) -> u64 {
        self.tile_meshes.atlas_generation()
    }

    /// 图集已占用 slot 数。
    pub fn atlas_used_slots(&self) -> usize {
        self.tile_meshes.atlas_used_slots()
    }

    /// 按版本回溯图集脏区域，供 `RenderSession` 跨帧合并增量上传。
    ///
    /// `None` 表示脏写入历史被截断或图集未启用，必须整张重传。
    /// 有了它，连续多帧 `update` 却不渲染也不会丢掉中间帧的瓦片内容。
    pub fn atlas_dirty_since(&self, since: u64) -> Option<Vec<AtlasRegion>> {
        self.tile_meshes.atlas_dirty_since(since)
    }

    /// 启用地形位移。
    ///
    /// 传入一张全局高程图，所有 Geographic 瓦片网格沿椭球面法线抬升。
    /// 会清空瓦片网格缓存并递增其 generation，`RenderSession` 下一帧
    /// 自动重建 GPU buffer；影像图集与 UV 完全不受影响。默认关闭，
    /// 未启用时逐位保持原来的椭球面网格。
    pub fn with_terrain(mut self, heightmap: Heightmap) -> Self {
        self.tile_meshes.enable_terrain(Arc::new(heightmap));
        self
    }

    /// 关闭地形位移，回到椭球面网格。
    pub fn without_terrain(mut self) -> Self {
        self.tile_meshes.disable_terrain();
        self
    }

    /// 当前是否启用地形位移。
    pub fn terrain_enabled(&self) -> bool {
        self.tile_meshes.terrain_enabled()
    }

    /// 当前高程图的 `(最低, 最高)` 高程（米），未启用时为 `None`。
    pub fn terrain_range(&self) -> Option<(f64, f64)> {
        self.tile_meshes.terrain_range()
    }

    /// 启用逐瓦片地形 provider（与 `with_terrain` 的全局高程图互斥）。
    pub fn with_terrain_provider(
        mut self,
        provider: std::sync::Arc<dyn crate::TerrainProvider>,
    ) -> Self {
        self.tile_meshes.enable_terrain_provider(provider);
        self
    }

    /// 运行时调整分块 LOD 参数（真实 DEM 需要抬 `min_level`）。
    ///
    /// 会清空网格缓存与图集：`min_level` 变了意味着可见集彻底不同，
    /// 旧网格与旧 slot 全部作废，留着只会浪费内存。
    pub fn set_tile_lod(&mut self, lod: crate::config::TileLodConfig) -> Result<(), EngineError> {
        // 校验成套自洽性（例如 min_level 不能超过 max_level）。
        lod.validate()?;
        self.config.tile_lod = lod;
        self.tile_meshes.clear();
        self.tile_delivery.clear();
        Ok(())
    }

    /// 运行时替换逐瓦片地形 provider（真实 DEM 用）。
    ///
    /// 与构造期的 `EngineConfig::with_terrain_provider` 作用相同，
    /// 但可以在引擎建好之后调用——演示入口需要「先建引擎（读环境变量
    /// 装上程序化 provider），再加载磁盘 DEM 并顶替它」这个顺序。
    ///
    /// 会清空网格缓存：旧的网格是按旧高程生成的，留着会与新地形混在一起
    /// （表现为一半山一半平地）。
    pub fn set_terrain_provider(&mut self, provider: Arc<dyn crate::terrain::TerrainProvider>) {
        self.config = self.config.clone().with_terrain_provider(provider);
        self.tile_meshes.enable_terrain_provider(
            self.config
                .terrain_provider
                .clone()
                .expect("刚设置过 provider"),
        );
    }

    /// 当前是否启用逐瓦片 provider。
    pub fn terrain_provider_enabled(&self) -> bool {
        self.tile_meshes.terrain_provider_enabled()
    }

    /// 当前逐瓦片 provider 名称。
    pub fn terrain_provider_name(&self) -> Option<&str> {
        self.tile_meshes.terrain_provider_name()
    }

    /// 当前 provider 的裙边高度（米）。
    pub fn terrain_skirt_height(&self) -> f64 {
        self.tile_meshes.terrain_skirt_height()
    }

    /// 注入按瓦片影像数据源。
    ///
    /// 引擎本身不发起网络请求：数据源由平台层提供（磁盘缓存 +
    /// `tools/fetch_tiles.py` 预取），这里只是装配入口。注入后
    /// `update` 会把就绪的瓦片写进图集 slot，并通过
    /// `FrameState::dirty_atlas_regions` 让渲染层增量上传。
    pub fn with_tile_source(mut self, source: Arc<dyn TileDataSource>) -> Self {
        self.tile_source = Some(source);
        self
    }

    /// 当前数据源名称（未注入时为 `None`）。
    pub fn tile_source_name(&self) -> Option<&str> {
        self.tile_source.as_deref().map(|s| s.name())
    }

    /// 运行时调整地形夸张系数（对标 Cesium `Globe.terrainExaggeration`）。
    ///
    /// # 会自动重建网格
    ///
    /// 夸张系数只改顶点高度，已有网格不会自己更新。这里改完立刻调
    /// `invalidate_terrain_meshes()`——调用方少做这一步的话症状是
    /// 「调了没反应」，与「地形数据到了但几何是旧的」完全同形。
    ///
    /// 返回 `false` 表示当前 provider 不支持运行时调整（例如整个地形
    /// 还没启用，或用的是不可变的 `ProceduralTerrainProvider`）。
    pub fn set_terrain_exaggeration(&mut self, factor: f64) -> bool {
        if !factor.is_finite() || factor <= 0.0 {
            return false;
        }
        let Some(provider) = &self.config.terrain_provider else {
            return false;
        };
        // 只有 `DemTerrainProvider` 提供了运行时接口。用 trait 对象向下
        // 转型（`Any`）在无 `unsafe` 的约束下代价不小，这里改成让
        // provider 自己声明「能不能调」更直接：见 `TerrainProvider::set_height_exaggeration`。
        if !provider.set_height_exaggeration(factor) {
            return false;
        }
        self.invalidate_terrain_meshes();
        true
    }

    /// 当前地形夸张系数（没有 provider 时返回 `None`）。
    pub fn terrain_exaggeration(&self) -> Option<f64> {
        self.config
            .terrain_provider
            .as_ref()
            .map(|p| p.height_exaggeration())
    }

    /// 清除已交付记录，下一帧重新装配所有可见瓦片。
    ///
    /// viewer 在批量预取完成后调用：新瓦片到达或高清替换时，
    /// 靠内容版本变化触发重写；显式失效则用于强制整批刷新。
    pub fn invalidate_tile_imagery(&mut self) {
        self.tile_delivery.clear();
    }

    /// 让所有瓦片网格失效，下一帧重建。
    ///
    /// # 什么时候需要
    ///
    /// 地形数据是**渐次到达**的：`DemTerrainProvider` 缓存了新瓦片，但
    /// 已生成的网格还是按旧高程算的。不主动失效的话，画面会一直用旧
    /// 几何——表现是「地形数据在缓存里但看不出起伏」，非常难查。
    ///
    /// `clear` 会推进 `generation`，`RenderSession::sync_tiles` 据此
    /// 整批重建 GPU 缓冲。
    ///
    /// # 代价
    ///
    /// 每次调用都会重建全部可见网格。地形瓦片是批量投递的（每次 9 张
    /// 一个 3×3 邻域），所以实际调用次数很少；但如果将来改成逐张播报，
    /// 需要加节流，否则会频繁重建。
    pub fn invalidate_terrain_meshes(&mut self) {
        self.tile_meshes.clear();
    }

    /// 已交付的在线瓦片数（诊断）。
    pub fn delivered_tile_count(&self) -> usize {
        self.tile_delivery.len()
    }

    /// 矢量要素集合（只读）。
    pub fn billboards(&self) -> &crate::billboard::BillboardCollection {
        &self.billboards
    }

    /// 矢量要素集合（可写：`add` / `remove` / `clear`）。
    ///
    /// # 改动不触发任何失效
    ///
    /// 与 `camera_mut` 一样，这里只改 CPU 侧数据，下一帧 `update` 会重新
    /// 换算成实例、重新剔除。不做「脏标记」是因为换算成本极低（逐个
    /// 三角函数 + 一次投影），而脏标记漏清的后果是「要素不动了」——
    /// 一个很难归因的症状。
    pub fn billboards_mut(&mut self) -> &mut crate::billboard::BillboardCollection {
        &mut self.billboards
    }

    /// 流式调度器（只读）。
    pub fn scheduler(&self) -> &Scheduler<TileId> {
        &self.scheduler
    }

    /// 流式调度器（可修改）。
    pub fn scheduler_mut(&mut self) -> &mut Scheduler<TileId> {
        &mut self.scheduler
    }

    /// 诊断信息。
    pub fn diagnostics(&self) -> &[Diagnostic] {
        &self.diagnostics
    }

    /// 当前帧号。
    pub fn frame(&self) -> u64 {
        self.frame
    }

    /// 推进一帧，产出不可变的 [`FrameState`]。
    ///
    /// 顺序是刻意的：先算相机与相对变换，再剔除，再录制命令，
    /// 最后驱动流式调度。命令图排序后才能交给渲染层，
    /// 因为按管线分组正是为了减少状态切换。
    pub fn update(&mut self, width: u32, height: u32) -> Result<FrameState, EngineError> {
        if width == 0 || height == 0 {
            return Err(EngineError::ZeroViewport(width, height));
        }
        self.frame += 1;

        let camera = self
            .camera
            .to_camera(&self.config.ellipsoid, width, height)?;
        // 只取投影矩阵：视图旋转在 RelativeTransform.linear 里，
        // 绝不能把 P·V 一起传进去（会让平移被旋转两次）。
        let projection = camera.projection_matrix()?.to_cols_array_2d();
        let relative =
            RelativeTransform::compute(DMat4::IDENTITY, camera.eye, camera.camera_to_ecef)?;

        // 3D Tiles 必须在 `cull_tree` **之前**更新：`cull` 会借用
        // `self.scene`，之后再调 `&mut self` 方法会冲突。
        // --- 3D Tiles：遍历树 → 加载内容 → 收集本帧要画的模型 ---
        //
        // 与地球瓦片是两条平行的渲染线：地球走 `tile_meshes` + 图集，
        // 3D Tiles 走 `tiles3d_models` + 独立 object uniform 槽位。
        // 两者共用同一个相机与相机相对变换链，所以模型与地表严丝合缝。
        self.visible_models.clear();
        self.visible_point_clouds.clear();
        self.tiles3d_stats = Tiles3dStats::default();
        if self.tiles3d_models.is_active() {
            // **3D Tiles 失败不能拖垮整帧**。
            //
            // 遍历器对相机姿态有硬性要求（例如「上方向与前方不能几乎平行」
            // ——贴近地表时确实可能发生）。用 `?` 把错误抛出去会让地球本体
            // 也一帧都不画，画面直接全黑，而错误原因跟地球毫无关系。
            //
            // 这里降级为「本帧不画模型 + 记一条警告」，与 Cesium 的行为一致：
            // tileset 出问题只是那组模型消失，地球照常显示。
            match self.update_tiles3d(camera.eye, width, height) {
                Ok(stats) => {
                    self.tiles3d_stats = stats;
                    self.tiles3d_last_error = None;
                }
                Err(e) => {
                    // 只在首次或错误变化时记，避免每帧刷屏。
                    let msg = e.to_string();
                    if self.tiles3d_last_error.as_deref() != Some(msg.as_str()) {
                        log::warn!("3D Tiles 本帧跳过：{msg}");
                        self.tiles3d_last_error = Some(msg);
                    }
                }
            }
        }

        let cull = cull_tree(&self.scene, &camera);
        let (opaque, pick) = record_commands(
            &cull,
            self.record_config,
            camera.eye,
            camera.camera_to_ecef,
            |_| DMat4::IDENTITY,
        );

        let mut commands = CommandGraph::new();
        for cmd in opaque.into_iter().chain(pick) {
            commands.push(cmd);
        }
        commands.retain_drawable();
        commands.sort();

        // --- 分块 LOD：由相机与 SSE 真正选出本帧要画的瓦片 ---
        //
        // 之前调度器的可见集是「视线中心 3×3 邻域」的近似，几何仍是
        // 单个整球网格。现在四叉树遍历的结果直接决定：
        //   1) 生成哪些瓦片网格；
        //   2) 向调度器提交 / 取消哪些请求；
        //   3) RenderSession 上传多少段几何、发多少次 draw call。
        let mut visible_tiles: Vec<TileId> = Vec::new();
        let mut lod_scores: Vec<f64> = Vec::new();
        let mut lod_max_level = 0u32;
        let mut tiles_generated = 0u64;
        if self.config.tile_lod.enabled {
            let lod = self.config.tile_lod;
            let eye = camera.eye;
            let fwd = camera.forward();
            // 球形近似用短半轴：保证「相机在行星外」的校验在任何纬度、
            // 任何 range 下都成立（长半轴在极区会略大于 |eye| 的最小值）。
            let view = LodView {
                camera_position: [eye.x, eye.y, eye.z],
                camera_forward: [fwd.x, fwd.y, fwd.z],
                vertical_fov: earth_math::camera::Camera::cesium_fov(width, height),
                viewport_height: height,
                max_sse: self.config.max_screen_space_error,
                min_level: lod.min_level,
                max_level: lod.max_level,
                geometric_error_level0: lod.geometric_error_level0,
                planet_radius: self.config.ellipsoid.semi_minor,
                max_tiles: lod.max_tiles,
            };
            let selection = select_tiles(lod.scheme, &view)?;
            tiles_generated = if lod.atlas.is_some() {
                self.tile_meshes.ensure_with_imagery(
                    &selection.tiles,
                    &self.config.ellipsoid,
                    lod.segments,
                    &self.imagery,
                )?
            } else {
                self.tile_meshes
                    .ensure(&selection.tiles, &self.config.ellipsoid, lod.segments)?
            };
            visible_tiles = selection.tiles;
            lod_scores = selection.scores;
            lod_max_level = selection.max_level_reached;
        }

        // --- 流式调度：可见集来自 LOD，而不是手工邻域 ---
        self.scheduler.begin_frame();
        if !visible_tiles.is_empty() {
            let visible_set: HashSet<TileId> = visible_tiles.iter().copied().collect();
            // 相机一动，上一帧的瓦片大半出画，当场取消。
            self.scheduler.cancel_not_in(&visible_set);
            for (i, &tile) in visible_tiles.iter().enumerate() {
                // **已交付的瓦片不再请求。**
                //
                // # 这是一个会把队列永久卡死的 bug
                //
                // `scheduler.complete()` 会从 `active_by_key` 里删掉这个 key，
                // 于是下一帧 `request()` 会把它当成**新请求**重新入队。
                // 已交付的瓦片既不需要再下载，又被无限重排，结果是：
                //
                // - `created` 每帧 +6（= `max_in_flight`），永远在重复劳动；
                // - `queued` 恒定在可见瓦片数附近，真正的未交付瓦片挤不进去；
                // - 实测（Web 端城市级）只有最早那批瓦片拿到了影像，
                //   画面正中一块清晰、周围全是糊的马赛克。
                //
                // 台账 `tile_delivery` 就是「已交付」的记录（它随可见集
                // 裁剪，出画即忘），所以用它跳过最准确。
                if self.tile_delivery.contains_key(&tile) {
                    continue;
                }
                let priority = if tile.level <= self.config.tile_lod.min_level {
                    // 粗层瓦片先到，避免细化时地表出现空洞。
                    RequestPriority::critical()
                } else {
                    RequestPriority::from_sse(lod_scores[i], tile.level)
                };
                // DuplicateRequest / 预算已满都是正常调度状态，忽略即可。
                let _ = self.scheduler.request(tile, priority);
            }
        }
        let batch = self.scheduler.tick();
        let dispatched = batch.len();
        // --- 完成请求：数据来自可插拔的按瓦片影像源 ---
        //
        // 默认（无数据源）仍是「程序化即时完成」：把请求键写进 LRU 缓存，
        // 释放并发额度，图集内容由整幅贴图裁切填充。
        //
        // 注入数据源后，链路变成真正的在线影像：
        //   数据源 load(Geographic 瓦片 bbox) → 拼 Mercator mosaic → 重投影
        //   → TileAtlas::write_slot_image 写 slot（登记脏区域）
        //   → scheduler.complete(真实 PPM 字节) 写 LRU 缓存
        //   → FrameState.dirty_atlas_regions → RenderSession 增量上传
        //
        // 未就绪的瓦片保留离线裁切的占位内容，等数据到达后只替换对应
        // slot，与 Cesium「低清占位 → 高清渐次替换」一致。
        let source = self.tile_source.clone();
        // 先泵一次异步后端：把上一帧之后到达的下载结果搬进它的缓存，
        // 这样下面的 `load` 才能命中。异步源若不实现 `poll`，
        // 下载会一直成功但永远取不出来（无任何报错）。
        let pumped = source.as_ref().map(|s| s.poll()).unwrap_or(0);
        // `pumped` 只用于诊断：即使 0 也照常装配（下一帧可能有新结果）。
        let _ = pumped;
        let mut online_delivered = 0usize;
        for id in batch {
            let Some(&tile) = self.scheduler.key_of(id) else {
                let _ = self.scheduler.complete(id, Vec::new());
                continue;
            };
            let data = match &source {
                Some(src) if self.config.tile_lod.enabled => {
                    if self.tile_delivery.contains_key(&tile) {
                        // 已交付：复用缓存里的字节，不重做重投影。
                        self.scheduler
                            .cached(&tile)
                            .cloned()
                            .unwrap_or_else(|| id.value().to_string().into_bytes())
                    } else {
                        let extent = extent_from_rect(geographic_rect(tile)?)?;
                        match src.load(tile, extent) {
                            Some((image, version)) => {
                                // 瓦片可能刚刚出画（没有 slot），写入失败
                                // 不是致命错误：下帧重新可见时会再试。
                                if self.tile_meshes.write_tile_image(tile, &image).is_ok() {
                                    self.tile_delivery.insert(tile, version);
                                    online_delivered += 1;
                                }
                                image.to_ppm()
                            }
                            None => id.value().to_string().into_bytes(),
                        }
                    }
                }
                _ => id.value().to_string().into_bytes(),
            };
            let _ = self.scheduler.complete(id, data);
        }
        // 瓦片移出视野后清掉交付记录，重新进入时允许重新装配。
        let visible_set: HashSet<TileId> = visible_tiles.iter().copied().collect();
        self.tile_delivery.retain(|k, _| visible_set.contains(k));
        let dirty_atlas_regions = self.tile_meshes.drain_dirty_regions();

        let tile_draws = if self.config.tile_lod.enabled {
            visible_tiles.len()
        } else {
            1 // 关闭 LOD：单个整球网格，一次 draw call
        };

        // --- 矢量要素：换算 + 剔除 ---
        //
        // 放在相机与投影都算完之后，因为它需要 `P`、相机位置与旋转。
        // 剔除在 CPU 侧做：一万个 POI 通常只有几十个可见，全塞进顶点缓冲
        // 意味着每个都过一次顶点着色器。
        let billboards = if self.billboards.is_empty() {
            Vec::new()
        } else {
            let rot = crate::billboard::DMat3Like::from_dmat3(camera.camera_to_ecef);
            self.billboards.instances(
                &self.config.ellipsoid,
                camera.eye,
                rot,
                projection,
                (width, height),
                earth_math::camera::Camera::cesium_fov(width, height),
            )
        };

        let stats = FrameStats {
            visible_models: cull.len(),
            visited_nodes: cull.visited,
            culled_nodes: cull.culled,
            lod_skipped: cull.lod_skipped,
            draw_commands: commands.len(),
            dispatched_requests: dispatched,
            visible_tiles: visible_tiles.len(),
            tile_draws,
            lod_max_level,
            tiles_generated,
            online_tiles_delivered: online_delivered,
            dirty_atlas_regions: dirty_atlas_regions.len(),
        };
        self.visible_tiles = visible_tiles.clone();

        Ok(FrameState {
            frame: self.frame,
            viewport: (width, height),
            camera,
            projection,
            relative,
            commands,
            visible_tiles,
            dirty_atlas_regions,
            visible_models: std::mem::take(&mut self.visible_models),
            visible_point_clouds: std::mem::take(&mut self.visible_point_clouds),
            billboards,
            tiles3d: self.tiles3d_stats,
            stats,
        })
    }

    /// 按当前视角向调度器提交可见瓦片请求。
    ///
    /// # 当前实现的范围
    ///
    /// 这是**流式调度的接线演示**，不是完整的 3D Tiles 遍历：
    /// 它以视线中心所在瓦片的 3×3 邻域作为可见集，
    /// 加上从根到该瓦片的祖先链（祖先一律 `critical`，先补洞）。
    /// 真正的视锥遍历需要 tileset.json 的包围体树，属于后续工作。
    ///
    /// 几何误差用「该层赤道格宽的 10%」近似，真实数据应从 tileset 读取。
    pub fn request_visible_tiles(
        &mut self,
        scheme: TilingScheme,
        level: u32,
        width: u32,
        height: u32,
    ) -> Result<usize, EngineError> {
        if width == 0 || height == 0 {
            return Err(EngineError::ZeroViewport(width, height));
        }
        let center = self.camera.center;
        let base = tile_at(scheme, center.longitude, center.latitude, level)?;
        let (nx, ny) = scheme.tiles_at_level(level)?;

        let mut visible: HashSet<TileId> = HashSet::new();
        for dx in -1i64..=1 {
            for dy in -1i64..=1 {
                let x = i64::from(base.x) + dx;
                let y = i64::from(base.y) + dy;
                if x < 0 || y < 0 || (x as u64) >= nx || (y as u64) >= ny {
                    continue;
                }
                if let Ok(t) = TileId::new(scheme, level, x as u32, y as u32) {
                    visible.insert(t);
                }
            }
        }
        // 祖先链：父瓦片没到，子瓦片画出来也是洞。
        let mut parent = base.parent();
        while let Some(t) = parent {
            visible.insert(t);
            parent = t.parent();
        }

        // 相机一动，上一帧的瓦片大部分已出画，当场取消。
        self.scheduler.cancel_not_in(&visible);

        let fov_y = earth_math::camera::Camera::cesium_fov(width, height);
        let tile_width_m = std::f64::consts::TAU * self.config.ellipsoid.semi_major / nx as f64;
        let geometric_error = tile_width_m * 0.1;
        let distance = self.camera.range.max(1.0);
        let sse = screen_space_error(geometric_error, distance, height, fov_y)?;

        let mut submitted = 0;
        for &tile in &visible {
            let priority = if tile.level < level {
                RequestPriority::critical()
            } else {
                RequestPriority::from_sse(sse, tile.level)
            };
            // DuplicateRequest 是正常情况（上一帧已请求且仍可见），忽略即可。
            if self.scheduler.request(tile, priority).is_ok() {
                submitted += 1;
            }
        }
        Ok(submitted)
    }

    /// 清理终态请求记录。
    pub fn reap(&mut self) -> usize {
        self.scheduler.reap()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn engine() -> Engine {
        Engine::with_defaults().unwrap()
    }

    #[test]
    fn 装配成功且场景树完整() {
        let e = engine();
        assert_eq!(e.scene().count_recursive(), 2, "world + globe");
        assert!(e.mesh().triangle_count() > 0);
        assert!(e.mesh().validate().is_ok());
        assert!(!e.diagnostics().is_empty());
    }

    #[test]
    fn 一帧产出可绘制命令() {
        let mut e = engine();
        let f = e.update(1280, 720).unwrap();
        assert_eq!(f.frame, 1);
        assert_eq!(f.viewport, (1280, 720));
        assert!(!f.is_empty(), "地球在视野内，必须有绘制命令");
        assert_eq!(f.draw_command_count(), f.stats.draw_commands);
        assert!(f.stats.visible_models > 0);
        assert!(f.summary().contains("1280×720"));
    }

    #[test]
    fn 投影矩阵非全零且相对变换有限() {
        let mut e = engine();
        let f = e.update(800, 600).unwrap();
        let sum: f32 = f.projection.iter().flatten().map(|x| x.abs()).sum();
        assert!(sum > 0.0, "投影矩阵不能是零矩阵");
        assert!(f.relative.linear.iter().flatten().all(|x| x.is_finite()));
        assert!(f.relative.translation.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn 零视口被拒绝() {
        let mut e = engine();
        assert!(matches!(
            e.update(0, 600),
            Err(EngineError::ZeroViewport(0, 600))
        ));
        assert!(e.update(800, 0).is_err());
    }

    #[test]
    fn 相机交互改变下一帧的相机() {
        let mut e = engine();
        let f1 = e.update(800, 600).unwrap();
        let eye1 = f1.camera.eye;
        e.camera_mut().rotate(1.0, 0.0);
        e.camera_mut().zoom(0.5);
        let f2 = e.update(800, 600).unwrap();
        assert!((f2.camera.eye - eye1).length() > 1.0e5);
        assert_eq!(f2.frame, 2);
        assert!(!f2.is_empty(), "旋转后仍应看到地球");
    }

    #[test]
    fn 可见瓦片请求被提交且派发受预算约束() {
        let mut e = engine();
        let n = e
            .request_visible_tiles(TilingScheme::WebMercator, 3, 800, 600)
            .unwrap();
        assert!(n > 0, "应提交若干瓦片请求");
        let f = e.update(800, 600).unwrap();
        assert!(
            f.stats.dispatched_requests <= e.config().max_in_flight,
            "单帧派发不能超过并发上限"
        );
        assert!(e.scheduler().queue().active_count() > 0 || f.stats.dispatched_requests > 0);
    }

    #[test]
    fn 祖先瓦片优先于普通瓦片() {
        let mut e = engine();
        e.request_visible_tiles(TilingScheme::WebMercator, 3, 800, 600)
            .unwrap();
        let batch = e.scheduler_mut().tick();
        assert!(!batch.is_empty());
        // 第一个派发的必须是祖先链（critical 档）
        let first = e.scheduler().queue().get(batch[0]).unwrap();
        assert!(first.priority.is_critical(), "父瓦片必须先派发");
    }

    #[test]
    fn 相机移动后旧请求被取消() {
        let mut e = engine();
        e.request_visible_tiles(TilingScheme::WebMercator, 3, 800, 600)
            .unwrap();
        let before = e.scheduler().queue().active_count();
        // 视线中心换到地球另一侧
        e.camera_mut().set_center_degrees(-70.0, -30.0).unwrap();
        e.request_visible_tiles(TilingScheme::WebMercator, 3, 800, 600)
            .unwrap();
        let cancelled = e.scheduler().stats().requests.cancelled;
        assert!(cancelled > 0, "旧视锥的请求应被取消，实际取消 {cancelled}");
        assert!(before > 0);
    }

    #[test]
    fn 重复调用不会重复入队() {
        let mut e = engine();
        let n1 = e
            .request_visible_tiles(TilingScheme::WebMercator, 3, 800, 600)
            .unwrap();
        let n2 = e
            .request_visible_tiles(TilingScheme::WebMercator, 3, 800, 600)
            .unwrap();
        assert_eq!(n2, 0, "同一视角第二次不应新增请求");
        assert!(n1 > 0);
    }

    #[test]
    fn 非法层级被拒绝() {
        let mut e = engine();
        assert!(
            e.request_visible_tiles(TilingScheme::WebMercator, 99, 800, 600)
                .is_err()
        );
    }

    #[test]
    fn 默认影像为程序化离线底图() {
        let e = Engine::with_defaults().unwrap();
        assert_eq!(
            (e.imagery().width(), e.imagery().height()),
            FALLBACK_IMAGERY
        );
        assert!(!e.diagnostics().is_empty(), "应留下影像来源诊断");
    }

    #[test]
    fn 影像文件缺失时回退而不导致引擎启动失败() {
        let config =
            EngineConfig::desktop().with_imagery_path("assets/__definitely_missing_imagery__.ppm");
        let e = Engine::new(config).expect("缺影像不应让引擎启动失败");
        assert_eq!(
            (e.imagery().width(), e.imagery().height()),
            FALLBACK_IMAGERY
        );
        assert!(!e.diagnostics().is_empty());
    }

    #[test]
    fn 默认启用分块lod且一帧产出多个可见瓦片() {
        let mut e = engine();
        let f = e.update(1280, 720).unwrap();
        assert!(
            f.visible_tiles.len() > 1,
            "全球视图应由多个瓦片拼成，实际 {}",
            f.visible_tiles.len()
        );
        assert_eq!(f.stats.visible_tiles, f.visible_tiles.len());
        assert_eq!(f.stats.tile_draws, f.visible_tiles.len());
        assert!(f.stats.lod_max_level >= e.config().tile_lod.min_level);
        assert_eq!(e.tile_meshes().len(), f.visible_tiles.len());
        assert_eq!(e.visible_tiles(), f.visible_tiles.as_slice());
        assert!(f.summary().contains("瓦片"));
    }

    #[test]
    fn 静态画面不重复生成瓦片也不递增版本号() {
        let mut e = engine();
        let f1 = e.update(800, 600).unwrap();
        let g1 = e.tile_generation();
        assert!(f1.stats.tiles_generated > 0, "首帧应生成网格");
        let f2 = e.update(800, 600).unwrap();
        assert_eq!(f2.stats.tiles_generated, 0, "同一可见集不应重复生成");
        assert_eq!(e.tile_generation(), g1, "版本号应保持不变");
        assert_eq!(f1.visible_tiles, f2.visible_tiles);
    }

    #[test]
    fn 拉近后层级变深且瓦片集变化() {
        let mut e = engine();
        let far = e.update(800, 600).unwrap();
        let g0 = e.tile_generation();
        for _ in 0..4 {
            e.camera_mut().zoom(0.5);
        }
        let near = e.update(800, 600).unwrap();
        println!(
            "拉近诊断：L{} → L{}，瓦片 {} → {}，eye 距离 {:.3e}",
            far.stats.lod_max_level,
            near.stats.lod_max_level,
            far.visible_tiles.len(),
            near.visible_tiles.len(),
            near.camera.eye.length()
        );
        assert!(
            near.stats.lod_max_level > far.stats.lod_max_level,
            "拉近应细化：L{} → L{}",
            far.stats.lod_max_level,
            near.stats.lod_max_level
        );
        assert_ne!(far.visible_tiles, near.visible_tiles);
        assert!(e.tile_generation() > g0);
        assert!(near.stats.tiles_generated > 0, "新层级的瓦片应被生成");
    }

    #[test]
    fn 关闭分块lod回退到单网格() {
        let mut e = Engine::new(EngineConfig::desktop().without_tile_lod()).unwrap();
        let f = e.update(800, 600).unwrap();
        assert!(f.visible_tiles.is_empty());
        assert_eq!(f.stats.visible_tiles, 0);
        assert_eq!(f.stats.tile_draws, 1);
        assert_eq!(f.stats.lod_max_level, 0);
        assert!(e.tile_meshes().is_empty());
        assert!(e.mesh().triangle_count() > 0, "整球网格仍应存在");
    }

    #[test]
    fn 可见瓦片请求被真正写入调度缓存() {
        let mut e = engine();
        e.update(800, 600).unwrap();
        let s = e.scheduler().stats();
        assert!(s.completed > 0, "程序化瓦片应即时完成请求并写入缓存");
        assert!(s.dispatched > 0);
        assert!(
            s.cache.entries > 0,
            "完成的瓦片键应留在 LRU 缓存里，实际 {}",
            s.cache.entries
        );
    }

    #[test]
    fn 相机移动后上一帧的瓦片请求被取消() {
        let mut e = engine();
        e.update(800, 600).unwrap();
        // 视线中心换到地球另一侧
        e.camera_mut().set_center_degrees(-70.0, -30.0).unwrap();
        e.update(800, 600).unwrap();
        let cancelled = e.scheduler().stats().requests.cancelled;
        assert!(cancelled > 0, "视角变化应取消失效请求，实际 {cancelled}");
    }

    #[test]
    fn 零视口在lod计算之前就被拒绝() {
        let mut e = engine();
        assert!(matches!(
            e.update(0, 600),
            Err(EngineError::ZeroViewport(0, 600))
        ));
    }

    /// 内存假数据源：可控地模拟「在线瓦片尚未到达 / 已到达」。
    struct FakeSource {
        ready: bool,
        color: [u8; 4],
    }

    impl TileDataSource for FakeSource {
        fn name(&self) -> &str {
            "fake-online"
        }

        fn load(
            &self,
            _tile: TileId,
            _extent: earth_streaming::GeoExtent,
        ) -> Option<(RgbaImage, u64)> {
            if !self.ready {
                return None;
            }
            Some((RgbaImage::solid(64, 64, self.color).unwrap(), 7))
        }
    }

    fn with_fake(ready: bool) -> Engine {
        engine().with_tile_source(Arc::new(FakeSource {
            ready,
            color: [200, 100, 50, 255],
        }))
    }

    #[test]
    fn 在线数据源未就绪时保留离线占位() {
        let mut e = with_fake(false);
        assert_eq!(e.tile_source_name(), Some("fake-online"));
        let f = e.update(800, 600).unwrap();
        assert_eq!(f.stats.online_tiles_delivered, 0);
        assert_eq!(e.delivered_tile_count(), 0);
        // 离线裁切仍会初始化图集 slot，所以脏区域不为零。
        assert!(f.stats.dirty_atlas_regions > 0);
        let bytes = f
            .visible_tiles
            .iter()
            .find_map(|t| e.scheduler().cached(t))
            .expect("完成请求仍会写入缓存");
        assert!(!bytes.starts_with(b"P6\n"), "未就绪时应回退程序化占位数据");
    }

    #[test]
    fn 在线数据源交付真实ppm字节且渐次收敛() {
        let mut e = with_fake(true);
        let mut frames = Vec::new();
        // `max_in_flight=6`，一帧只完成 6 个请求。
        //
        // SSE 改回 Cesium 的 2 之后可见瓦片从 ~11 涨到 43，需要 8 帧。
        // 这里推 12 帧留余量——**修复重复请求前**这条测试在 40 帧下
        // 也收敛不了，因为每帧派发的 6 个立刻被重新入队，`queued`
        // 恒定不降（见 `request` 循环里的 `tile_delivery` 判断）。
        for _ in 0..12 {
            frames.push(e.update(800, 600).unwrap());
        }
        let total: usize = frames.iter().map(|f| f.stats.online_tiles_delivered).sum();
        assert!(total > 0, "应至少交付若干在线瓦片");
        let last = frames.last().unwrap();
        assert_eq!(
            e.delivered_tile_count(),
            last.stats.visible_tiles,
            "所有可见瓦片最终都应装配"
        );
        assert_eq!(last.stats.online_tiles_delivered, 0, "收敛后静态帧零交付");
        let bytes = last
            .visible_tiles
            .iter()
            .find_map(|t| e.scheduler().cached(t))
            .expect("完成请求应写入缓存");
        assert!(bytes.starts_with(b"P6\n"), "缓存应是真实影像 PPM 字节");
        // 失效交付记录后重新装配（高清替换路径）
        e.invalidate_tile_imagery();
        let f = e.update(800, 600).unwrap();
        assert!(f.stats.online_tiles_delivered > 0);
    }

    #[test]
    fn 跨帧脏区域按版本合并不丢失() {
        let mut e = with_fake(true);
        let mut per_frame = Vec::new();
        // 连续多帧 update 却不渲染：帧快照里的「本帧脏区」会被丢弃，
        // 渲染层必须靠 dirty_since 回溯才不会漏掉中间帧的瓦片。
        for _ in 0..6 {
            let f = e.update(800, 600).unwrap();
            per_frame.push(f.stats.dirty_atlas_regions);
        }
        let merged = e.atlas_dirty_since(0).unwrap();
        assert!(!merged.is_empty());
        assert!(merged.len() >= per_frame.iter().copied().max().unwrap());
        let g = e.atlas_generation();
        assert!(
            e.atlas_dirty_since(g).unwrap().is_empty(),
            "上传到最新版本后应无脏区"
        );
    }

    #[test]
    fn 地形开关改变瓦片几何且不影响影像图集() {
        let mut e = engine();
        let f = e.update(800, 600).unwrap();
        let ids = f.visible_tiles.clone();
        let before: Vec<[f32; 3]> = e
            .tile_meshes()
            .ordered(&ids)
            .iter()
            .map(|m| m.vertices[5].position)
            .collect();
        assert!(!e.terrain_enabled());
        assert!(e.terrain_range().is_none());
        let mesh_gen = e.tile_meshes().generation();
        let atlas_gen = e.atlas_generation();

        let mut e = e.with_terrain(Heightmap::procedural(64, 32, 8000.0).unwrap());
        assert!(e.terrain_enabled());
        let (lo, hi) = e.terrain_range().unwrap();
        assert!(lo < 0.0 && hi > 0.0);
        assert!(e.tile_meshes().generation() > mesh_gen, "几何缓存应失效");
        assert_eq!(e.atlas_generation(), atlas_gen, "影像图集不应被地形影响");

        let f2 = e.update(800, 600).unwrap();
        assert_eq!(f2.visible_tiles, ids, "可见集不因地形改变");
        let after: Vec<[f32; 3]> = e
            .tile_meshes()
            .ordered(&ids)
            .iter()
            .map(|m| m.vertices[5].position)
            .collect();
        assert!(before != after, "顶点应真的被抬升/压低");

        let mut e = e.without_terrain();
        assert!(!e.terrain_enabled());
        e.update(800, 600).unwrap();
        let restored: Vec<[f32; 3]> = e
            .tile_meshes()
            .ordered(&ids)
            .iter()
            .map(|m| m.vertices[5].position)
            .collect();
        assert_eq!(before, restored, "关闭地形后逐位回到椭球网格");
    }
}
