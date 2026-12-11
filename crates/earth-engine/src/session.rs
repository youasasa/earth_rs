//! GPU 会话：把 [`Engine`] 的一帧真正画出来。
//!
//! # 与 Engine 的职责分界
//!
//! - [`Engine`]：纯 CPU，产出 [`FrameState`]，可无显卡测试。
//! - [`RenderSession`]：持有 `RenderContext` 与 `GlobeRenderer`，负责设备、
//!   管线、缓冲与绘制目标。
//!
//! 窗口 Surface 由 `earth-platform` 创建，本会话只接受一个
//! `&wgpu::TextureView`——它不知道窗口、swapchain、事件循环的存在。
//! 离屏渲染（CI / 截图）与窗口渲染（交互）因此走的是**同一条路径**，
//! 不会出现「离屏是对的、窗口里是黑的」这类分化。
//!
//! # 生命周期与安全性
//!
//! 本 crate 继承 `unsafe_code = "deny"`。这里刻意不使用
//! `create_surface_unsafe`：窗口侧用 `Arc<Window>` 交给
//! `Instance::create_surface`，wgpu 的 `Surface` 会**持有**这个 `Arc`，
//! 从而得到 `'static` 生命周期，全程无需 unsafe。

use earth_math::ellipsoid::Ellipsoid;
use earth_math::relative::RelativeTransform;
use earth_renderer::{GlobeRenderer, OffscreenTarget, RenderContext};
use earth_streaming::TileId;
use glam::DMat4;

use crate::terrain::ray_mesh_intersection;
use crate::{Engine, EngineConfig, EngineError, FrameState, PickResult};

/// 一个已绑定 GPU 设备的渲染会话。
pub struct RenderSession {
    ctx: RenderContext,
    renderer: GlobeRenderer,
    size: (u32, u32),
    base_color: [f32; 4],
    /// 上次上传的瓦片集版本号。`u64::MAX` 是哨兵，保证第一帧必同步。
    tile_generation: u64,
    /// 上次上传的图集内容版本号，用于增量更新 GPU 纹理。
    imagery_generation: u64,
    /// 上次上传的 3D Tiles 模型集指纹。
    ///
    /// `u64::MAX` 是哨兵，保证第一帧与「上一帧有模型、本帧没有」时必同步。
    /// 不用 `tile_generation`：两者互不相干，地球瓦片不动而模型到达（或
    /// 反之）是很常见的情形，共用一个版本号会让其中一边永远不刷新。
    model_generation: u64,
}

impl RenderSession {
    /// 创建设备与渲染器。
    ///
    /// 使用离屏上下文（`new_headless`）：它同样完成 Instance / Adapter /
    /// Device / Queue 的完整初始化，只是没有 Surface。窗口模式下仍由
    /// platform 层把 Surface 的 `TextureView` 传给 [`RenderSession::render_to_view`]。
    pub fn new(config: &EngineConfig, width: u32, height: u32) -> Result<Self, EngineError> {
        if width == 0 || height == 0 {
            return Err(EngineError::ZeroViewport(width, height));
        }
        let ctx = RenderContext::new_headless(config.capability_tier)?;
        let renderer = GlobeRenderer::new(&ctx, width, height)?;
        Ok(Self {
            ctx,
            renderer,
            size: (width, height),
            base_color: config.base_color,
            tile_generation: u64::MAX,
            imagery_generation: u64::MAX,
            model_generation: u64::MAX,
        })
    }

    /// 用一个**已有的**上下文创建会话，并指定颜色目标格式。
    ///
    /// # 谁会用到
    ///
    /// Web 后端：`wgpu::Surface` 必须在页面给的 `Instance` 上创建，
    /// 而且 Surface 的颜色格式由浏览器决定（可能是非 sRGB 的
    /// `Bgra8Unorm`）。此时不能走 [`Self::new`] —— 它会新建一个
    /// Instance，还会把管线绑在首选格式上。
    ///
    /// 原生窗口路径若将来要接管 Surface，也可以走这里。
    pub fn with_context(
        ctx: RenderContext,
        config: &EngineConfig,
        width: u32,
        height: u32,
        color_format: wgpu::TextureFormat,
    ) -> Result<Self, EngineError> {
        if width == 0 || height == 0 {
            return Err(EngineError::ZeroViewport(width, height));
        }
        let renderer = GlobeRenderer::new_with_format(&ctx, width, height, color_format)?;
        Ok(Self {
            ctx,
            renderer,
            size: (width, height),
            base_color: config.base_color,
            tile_generation: u64::MAX,
            imagery_generation: u64::MAX,
            model_generation: u64::MAX,
        })
    }

    /// 上传引擎生成的地球网格与影像。装配后调用一次即可。
    ///
    /// 两样都在这里上传，是为了让「离屏」与「窗口」走完全相同的资源路径：
    /// 只上传网格不上传影像，画面会退回 UV 网格调试视图，
    /// 而这类分化恰恰是最难排查的 bug 来源。
    ///
    /// 这里上传的是**单个整球网格**作为占位：此时还没调用
    /// [`Engine::update`](crate::Engine::update)，LOD 可见集尚未产生。
    /// 第一帧 [`Self::prepare`] 会按瓦片集把它替换成分块网格。
    pub fn upload(&mut self, engine: &Engine) -> Result<(), EngineError> {
        self.renderer
            .upload_mesh(&self.ctx, engine.mesh(), self.base_color)?;
        // 图集模式下传的是拼好的图集，而不是整幅等距圆柱贴图：
        // 瓦片网格的 UV 已重映射到各自的 slot。
        self.renderer
            .set_imagery(&self.ctx, engine.active_imagery())?;
        self.imagery_generation = engine.atlas_generation();
        Ok(())
    }

    /// 按当前帧的可见瓦片集同步 GPU 几何。
    ///
    /// # 为什么不每帧重建
    ///
    /// 相机静止时 LOD 结果逐帧相同，`TileMeshCache::generation` 不变，
    /// 这里直接返回，零 buffer 重建、零 CPU 网格生成。只有瓦片集真的
    /// 变化（相机移动 / 缩放 / 层级切换）才整批替换。
    ///
    /// 关闭分块 LOD 时什么都不做，`upload` 上传的整球网格保持不变。
    pub fn sync_tiles(&mut self, engine: &Engine, frame: &FrameState) -> Result<(), EngineError> {
        // --- 3D Tiles 模型：与地球瓦片同一批 draw，但各占自己的物体槽位 ---
        //
        // 走同一套相机 uniform 与深度缓冲：地球用槽 0（单位变换），
        // 每个模型 tile 用自己的 `transform` 算 `R·A` 与 `R·(O−C)`，
        // 深度测试（Reverse-Z + Greater）负责正确遮挡。
        if !frame.visible_models.is_empty() {
            // 影像同步不能因为走模型分支就跳过：地球瓦片仍在画，
            // 纹理没上传时 `has_imagery` 为 0，地表会退化成纯色
            // （本片变黑就是因为漏了这一步）。
            self.sync_imagery(engine)?;
            // 模型集没变就不用重传。
            //
            // 每帧重建 vertex/index buffer 的代价不只是浪费：模型停在视野里
            // 不动时（最常见的情形——地球自转或相机缓慢平移），缓存里的
            // `Arc<TileModel>` 与变换都完全相同，重建纯属把同一批字节再
            // 上传一次。指纹见 `visible_models_generation`。
            let fp = visible_models_generation(frame);
            if self.model_generation != fp {
                self.upload_models(engine, frame)?;
                self.model_generation = fp;
            }
            return Ok(());
        }

        // 本帧没有模型：若上一帧有，必须把模型从 GPU 侧清掉，否则它们会
        // 一直留在 `tiles` 里继续画（模型飞走后仍在原处）。
        if self.model_generation != u64::MAX {
            self.model_generation = u64::MAX;
            self.tile_generation = u64::MAX; // 强制下面的地球路径重传
        }

        self.sync_imagery(engine)?;

        if !engine.config().tile_lod.enabled {
            return Ok(());
        }
        if self.tile_generation == engine.tile_generation() {
            return Ok(());
        }

        if engine.tile_meshes().water_enabled() {
            // 水印路径：36 字节顶点 + `vs_water` 入口。
            let water_meshes = engine.tile_meshes().ordered_water(&frame.visible_tiles);
            if water_meshes.is_empty() {
                return Err(EngineError::InvalidConfig(
                    "水印网格已启用但可见集为空，几何缓存状态不一致".into(),
                ));
            }
            self.renderer
                .upload_terrain_tiles(&self.ctx, &water_meshes, self.base_color)?;
            self.tile_generation = engine.tile_generation();
            return Ok(());
        }

        let meshes = engine.tile_meshes().ordered(&frame.visible_tiles);
        if meshes.is_empty() {
            // 极端视角（例如相机被拉到行星内部）可能一个可见瓦片都没有，
            // 退回整球网格，避免整帧空画面。整球网格用全局 UV，
            // 因此这里必须换回整幅贴图，并强制下次恢复图集。
            self.renderer
                .upload_mesh(&self.ctx, engine.mesh(), self.base_color)?;
            if self.renderer.imagery_size() != (engine.imagery().width(), engine.imagery().height())
            {
                self.renderer.set_imagery(&self.ctx, engine.imagery())?;
                self.imagery_generation = u64::MAX;
            }
        } else {
            self.renderer
                .upload_tiles(&self.ctx, &meshes, self.base_color)?;
        }
        self.tile_generation = engine.tile_generation();
        Ok(())
    }

    /// 同步影像纹理（可独立于几何调用）。
    ///
    /// **必须独立**：在线瓦片可能在可见集完全不变时到达。若把这段放进
    /// `tile_generation` 判断之后，会出现「瓦片数据到了但画面一直不更新」
    /// 的静默 bug。3D Tiles 分支（地球瓦片仍要画）也要调用它，
    /// 否则地表没有纹理、退化成纯色。
    fn sync_imagery(&mut self, engine: &Engine) -> Result<(), EngineError> {
        // 影像同步必须**独立于**几何同步：在线瓦片可能在可见集完全不变
        // 时到达。若把这段放在 `tile_generation` 判断之后，会出现
        // 「瓦片数据到了但画面一直不更新」的静默 bug。
        if self.imagery_generation != engine.atlas_generation() {
            // 按版本回溯，而不是直接用 `frame.dirty_atlas_regions`：
            // 连续多帧 update 却不渲染（在线瓦片渐次加载）时，帧快照
            // 里的「本帧脏区」会丢掉中间帧的内容。`dirty_since` 把
            // 上次上传之后的所有写入合并成一组矩形，一次传完。
            match engine.atlas_dirty_since(self.imagery_generation) {
                Some(regions) => {
                    // 空列表也要走一次：函数会先检查尺寸，尺寸变了就
                    // 全量重建（例如从整幅贴图切回图集）。
                    self.renderer.update_imagery_regions(
                        &self.ctx,
                        engine.active_imagery(),
                        &regions,
                    )?;
                }
                None => {
                    // 历史被截断 / 未启用图集：安全降级为整张重传。
                    self.renderer
                        .update_imagery(&self.ctx, engine.active_imagery())?;
                }
            }
            self.imagery_generation = engine.atlas_generation();
        }

        Ok(())
    }

    /// 上传本帧的 3D Tiles 模型。
    ///
    /// 关键点：每个模型的相机相对变换用它**自己的**原点（tile transform 的
    /// 平移列）去算 `R·(O−C)`，而不是地球中心。用地球中心会得到百万米级
    /// 平移，降 f32 后模型整体偏移数米到数百米——与地表对不上，且不报错。
    fn upload_models(&mut self, engine: &Engine, frame: &FrameState) -> Result<(), EngineError> {
        let camera = &frame.camera;
        let mut draws: Vec<earth_renderer::ModelDraw<'_>> = Vec::new();
        let mut meshes = Vec::new();
        // 先把 mesh 全部收集出来：`ModelDraw` 借用它，必须先有稳定的存储。
        for (_, model) in &frame.visible_models {
            for prim in &model.primitives {
                meshes.push(&prim.mesh);
            }
        }
        let mut cursor = 0usize;
        for (_, model) in &frame.visible_models {
            for prim in &model.primitives {
                let local_to_ecef = DMat4::from_cols_array(&prim.local_to_ecef);
                let relative =
                    RelativeTransform::compute(local_to_ecef, camera.eye, camera.camera_to_ecef)?;
                draws.push(earth_renderer::ModelDraw {
                    mesh: meshes[cursor],
                    transform: prim.local_to_ecef,
                    relative,
                    // 逐基元材质色：来自 glTF `baseColorFactor`。
                    base_color: prim.base_color,
                });
                cursor += 1;
            }
        }
        if draws.is_empty() {
            return Ok(());
        }
        // 地球瓦片与模型共存：同一批 draw，地球用槽 0，模型用槽 1..N。
        // 两者共用相机 uniform 与深度缓冲，深度测试负责正确遮挡。
        let globe_meshes = engine.tile_meshes().ordered(&frame.visible_tiles);
        self.renderer.upload_models_with_globe(
            &self.ctx,
            &draws,
            &globe_meshes,
            self.base_color,
        )?;
        self.tile_generation = engine.tile_generation();
        Ok(())
    }

    /// 同步本帧几何，并把相机与相对变换上传到 uniform。
    ///
    /// 注意 `set_camera` **只传投影矩阵 P**；视图旋转在
    /// `FrameState.relative.linear` 里。把 `P·V` 传进来会让平移被旋转两次，
    /// 几何直接飞出视野而没有任何报错。
    pub fn prepare(&mut self, engine: &Engine, frame: &FrameState) -> Result<(), EngineError> {
        self.sync_tiles(engine, frame)?;
        self.renderer.set_camera(&self.ctx, frame.projection);
        self.renderer
            .set_object(&self.ctx, &frame.relative, self.base_color);
        Ok(())
    }

    /// 绘制到任意目标（窗口 Surface 或离屏纹理）。
    pub fn render_to_view(
        &mut self,
        engine: &Engine,
        frame: &FrameState,
        view: &wgpu::TextureView,
    ) -> Result<(), EngineError> {
        self.prepare(engine, frame)?;
        self.renderer.render(&self.ctx, view)?;
        Ok(())
    }

    /// 离屏渲染一帧并读回 BGRA8 像素。
    ///
    /// 读回格式是 **BGRA**（不是 RGBA）；写 PNG / PPM 时必须换序。
    /// 这个坑在 `earth-viewer` 里踩过一次，测试用「与清屏色距离」判定，
    /// 不依赖通道顺序假设。
    pub fn render_offscreen(
        &mut self,
        engine: &Engine,
        frame: &FrameState,
    ) -> Result<Vec<u8>, EngineError> {
        debug_assert!(engine.mesh().triangle_count() > 0, "上传的网格不能为空");
        let (w, h) = frame.viewport;
        let target = OffscreenTarget::new(&self.ctx, w, h);
        self.prepare(engine, frame)?;
        self.renderer.render(&self.ctx, &target.view)?;
        let pixels = target.read_back(&self.ctx)?;
        Ok(pixels)
    }

    /// 拾取屏幕上的整数像素 `(x, y)`，返回 GPU 命中的瓦片与射线经纬度。
    ///
    /// # 两条通道
    ///
    /// 1. 先 [`Self::prepare`] 保证几何 / 相机 / 相对变换已同步；
    /// 2. 用 [`frame.camera.pick_projection`](earth_math::camera::Camera::pick_projection)
    ///    把视锥缩到该像素，跑 1×1 的 `R32Uint` ID pass（Cesium `Scene.pick`）；
    /// 3. 用 [`frame.camera.pick_ellipsoid`](earth_math::camera::Camera::pick_ellipsoid)
    ///    做解析椭球求交（Cesium `Camera.pickEllipsoid`）；
    /// 4. 启用逐瓦片 `TerrainProvider` 时，再拿 GPU 命中的那个瓦片网格
    ///    做射线求交（Cesium `Globe.pick` 口径），得到**真实地形高程**，
    ///    写入 [`PickResult::terrain_cartographic`]。
    ///
    /// `x`/`y` 是整数像素索引，原点在左上角；内部自动加 0.5 取像素中心，
    /// 与 `pick_ray` / `pick_projection` 的连续窗口坐标口径对齐。
    /// 越界或 GPU 未命中返回 `Ok(None)`，不视为错误。
    pub fn pick(
        &mut self,
        engine: &Engine,
        frame: &FrameState,
        x: u32,
        y: u32,
    ) -> Result<Option<PickResult>, EngineError> {
        let (w, h) = frame.viewport;
        if x >= w || y >= h {
            return Ok(None);
        }
        self.prepare(engine, frame)?;

        // ID 与 renderer 里已上传的几何段一一对应；分块 LOD 下就是可见瓦片集。
        let n = self.renderer.tile_count();
        if n == 0 {
            return Ok(None);
        }
        let ids: Vec<u32> = (1..=n as u32).collect();
        let tiles: Vec<TileId> =
            if engine.config().tile_lod.enabled && n == frame.visible_tiles.len() {
                frame.visible_tiles.clone()
            } else {
                Vec::new()
            };

        let fx = f64::from(x) + 0.5;
        let fy = f64::from(y) + 0.5;
        let Some(projection) = frame.camera.pick_projection(fx, fy) else {
            return Ok(None);
        };
        let id = self
            .renderer
            .pick_at(&self.ctx, projection.to_cols_array_2d(), &ids)?;
        if id == 0 {
            return Ok(None);
        }

        let e = Ellipsoid::WGS84;
        let position = frame.camera.pick_ellipsoid(&e, fx, fy);
        let cartographic = position.and_then(|p| e.from_cartesian(p));
        let tile = tiles.get((id - 1) as usize).copied();

        // Cesium `Globe.pick` 口径：开地形时与命中瓦片的地形网格求交，
        // 得到带真实高程的交点。只扫主体三角形，排除遮缝用的裙边。
        let (mut terrain_position, mut terrain_cartographic) = (None, None);
        if engine.terrain_provider_enabled()
            && let Some(t) = tile
            && let Some(mesh) = engine.tile_meshes().mesh_for_pick(t)
            && let Some((origin, direction)) = frame.camera.pick_ray(fx, fy)
        {
            let limit = engine.config().tile_lod.segments.triangle_count();
            if let Some((p, _)) = ray_mesh_intersection(origin, direction, &mesh, limit) {
                terrain_cartographic = e.from_cartesian(p);
                terrain_position = Some(p);
            }
        }

        Ok(Some(PickResult {
            pick_id: id,
            tile,
            position,
            cartographic,
            terrain_position,
            terrain_cartographic,
        }))
    }

    /// 视口尺寸变化（窗口 resize 时调用）。
    pub fn resize(&mut self, width: u32, height: u32) -> Result<(), EngineError> {
        if width == 0 || height == 0 {
            return Err(EngineError::ZeroViewport(width, height));
        }
        self.renderer.resize(&self.ctx, width, height);
        self.size = (width, height);
        Ok(())
    }

    /// 当前尺寸。
    pub fn size(&self) -> (u32, u32) {
        self.size
    }

    /// 当前已上传的影像尺寸。`(1, 1)` 表示未绑定真实影像（调试白纹理）。
    pub fn imagery_size(&self) -> (u32, u32) {
        self.renderer.imagery_size()
    }

    /// 当前 GPU 上的几何段数，也就是一帧的 draw call 数。
    pub fn tile_count(&self) -> usize {
        self.renderer.tile_count()
    }

    /// 当前上传的索引总数（三角形数 = 索引数 / 3）。
    pub fn total_index_count(&self) -> u64 {
        self.renderer.total_index_count()
    }

    /// 渲染上下文（供 platform 层创建 Surface 与查询能力）。
    pub fn ctx(&self) -> &RenderContext {
        &self.ctx
    }

    /// 渲染器（只读）。
    pub fn renderer(&self) -> &GlobeRenderer {
        &self.renderer
    }

    /// 上一次真正上传到 GPU 的模型集指纹（`u64::MAX` = 当前没有模型）。
    ///
    /// 暴露出来是为了让「相机不动时不重复上传几何」这条优化可被测试验证：
    /// 断言它在一串静止帧之间不变，比去数 `create_buffer` 调用次数现实。
    pub fn model_generation(&self) -> u64 {
        self.model_generation
    }
}

/// 一帧可见模型集的指纹。
///
/// 参与计算的是「决定 GPU 内容」的全部输入：tile id、几何身份、
/// 局部→ECEF 矩阵、以及材质色。任何一个变了都要重传；全都没变就是同一批
/// 字节，重传毫无意义。
///
/// 几何身份用「顶点数 + 索引数 + 首个顶点位置 + 首个索引」而不是逐顶点
/// 比较：逐顶点是 O(顶点数) 的，而这里每帧都要算。缓存里同一 tile 的
/// `TileModel` 是同一个 `Arc`，两次遍历之间几何不会被改写，所以这四项
/// 足以区分不同内容（两个不同内容的 mesh 不可能四项全同）。
///
/// 退化情形（碰撞）：这是**缓存键**而不是正确性判据——撞了只会让本帧
/// 漏传一次，下一帧内容一变就恢复。因此不追求密码学强度。
fn visible_models_generation(frame: &FrameState) -> u64 {
    use std::hash::{Hash, Hasher};
    // 空集必须落在哨兵上，而不是某个哈希值：调用方用哨兵表示「GPU 上
    // 现在没有模型」。
    if frame.visible_models.is_empty() {
        return u64::MAX;
    }
    let mut h = std::collections::hash_map::DefaultHasher::new();
    for (id, model) in &frame.visible_models {
        id.hash(&mut h);
        for prim in &model.primitives {
            // 几何身份：四项组合。见函数文档。
            prim.mesh.vertices.len().hash(&mut h);
            prim.mesh.indices.len().hash(&mut h);
            prim.mesh
                .vertices
                .first()
                .map(|v| v.position.map(f32::to_bits))
                .hash(&mut h);
            prim.mesh.indices.first().hash(&mut h);
            // `[f64; 16]` 没有实现 `Hash`，按位转成 `u64` 再哈希。
            prim.local_to_ecef.map(f64::to_bits).hash(&mut h);
            prim.base_color.map(f32::to_bits).hash(&mut h);
        }
    }
    // 哈希可能恰好等于哨兵（概率 2⁻⁶⁴，但没必要留这个洞）：挪开一格。
    match h.finish() {
        u64::MAX => u64::MAX - 1,
        v => v,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::DVec3;
    use std::sync::Arc;

    /// 无 GPU 的环境（CI）返回 None，测试跳过而不是失败。
    fn try_session() -> Option<RenderSession> {
        RenderSession::new(&EngineConfig::desktop(), 320, 240).ok()
    }

    #[test]
    fn 零尺寸被拒绝() {
        assert!(matches!(
            RenderSession::new(&EngineConfig::desktop(), 0, 100),
            Err(EngineError::ZeroViewport(0, 100))
        ));
    }

    #[test]
    fn 端到端装配能出图() {
        let Some(mut session) = try_session() else {
            println!("跳过：无可用 GPU");
            return;
        };
        let mut engine = Engine::with_defaults().unwrap();
        session.upload(&engine).unwrap();
        assert!(
            session.imagery_size().0 > 1,
            "upload 应同时把影像上传到 GPU"
        );
        let frame = engine.update(320, 240).unwrap();
        assert!(!frame.is_empty());

        let pixels = session.render_offscreen(&engine, &frame).unwrap();
        assert_eq!(pixels.len(), 320 * 240 * 4);
        // 读回是 BGRA8 + sRGB 编码：清屏色 (0.02, 0.03, 0.06) 对应
        // 约 (B=69, G=48, R=39)。判据用「与清屏色的距离」，
        // 不依赖通道顺序假设，也不会被 sRGB 转换干扰。
        let mut non_bg = 0usize;
        for px in pixels.as_chunks::<4>().0 {
            let dist = ((f64::from(px[0]) - 69.0).powi(2)
                + (f64::from(px[1]) - 48.0).powi(2)
                + (f64::from(px[2]) - 39.0).powi(2))
            .sqrt();
            if dist > 6.0 {
                non_bg += 1;
            }
        }
        assert!(non_bg > 1000, "画面几乎全是背景色，实际非背景像素 {non_bg}");
    }

    #[test]
    fn resize后可继续出图() {
        let Some(mut session) = try_session() else {
            println!("跳过：无可用 GPU");
            return;
        };
        let mut engine = Engine::with_defaults().unwrap();
        session.upload(&engine).unwrap();
        session.resize(400, 300).unwrap();
        assert_eq!(session.size(), (400, 300));
        let frame = engine.update(400, 300).unwrap();
        let pixels = session.render_offscreen(&engine, &frame).unwrap();
        assert_eq!(pixels.len(), 400 * 300 * 4);
    }

    #[test]
    fn 分块lod路径真的上传多段几何并出图() {
        let Some(mut session) = try_session() else {
            println!("跳过：无可用 GPU");
            return;
        };
        let mut engine = Engine::with_defaults().unwrap();
        session.upload(&engine).unwrap();
        assert_eq!(session.tile_count(), 1, "upload 阶段仍是整球占位网格");

        let frame = engine.update(320, 240).unwrap();
        assert!(!frame.visible_tiles.is_empty());
        let pixels = session.render_offscreen(&engine, &frame).unwrap();

        assert_eq!(
            session.tile_count(),
            frame.visible_tiles.len(),
            "每个可见瓦片应各上传一段几何"
        );
        assert!(session.tile_count() > 1, "分块 LOD 应产生多次 draw call");
        assert_eq!(
            session.total_index_count(),
            u64::from(
                frame.visible_tiles.len() as u32
                    * engine.config().tile_lod.segments.index_count() as u32
            )
        );

        let mut non_bg = 0usize;
        for px in pixels.as_chunks::<4>().0 {
            let dist = ((f64::from(px[0]) - 69.0).powi(2)
                + (f64::from(px[1]) - 48.0).powi(2)
                + (f64::from(px[2]) - 39.0).powi(2))
            .sqrt();
            if dist > 6.0 {
                non_bg += 1;
            }
        }
        assert!(non_bg > 1000, "分块拼接后画面仍应有地球，实际 {non_bg}");
    }

    #[test]
    fn 图集模式上传的是图集且静态帧不重复更新纹理() {
        let Some(mut session) = try_session() else {
            println!("跳过：无可用 GPU");
            return;
        };
        let cfg = EngineConfig::desktop();
        let dim = cfg.tile_lod.atlas.unwrap().dimension();
        let mut engine = Engine::new(cfg).unwrap();
        session.upload(&engine).unwrap();
        assert_eq!(session.imagery_size(), (dim, dim), "应上传图集而非整幅贴图");
        assert_eq!(engine.active_imagery().width(), dim);

        let f1 = engine.update(320, 240).unwrap();
        assert!(engine.atlas_used_slots() > 0, "可见瓦片应各自占用 slot");
        session.render_offscreen(&engine, &f1).unwrap();
        let gen0 = session.imagery_generation;
        assert_eq!(gen0, engine.atlas_generation());

        // 静态帧：可见集不变 → atlas generation 不变 → 不重复写纹理
        let f2 = engine.update(320, 240).unwrap();
        session.render_offscreen(&engine, &f2).unwrap();
        assert_eq!(engine.atlas_generation(), gen0);
        assert_eq!(session.imagery_generation, gen0);
        assert_eq!(engine.atlas_used_slots(), f1.stats.visible_tiles);
    }

    #[test]
    fn 静态帧不重复上传瓦片() {
        let Some(mut session) = try_session() else {
            println!("跳过：无可用 GPU");
            return;
        };
        let mut engine = Engine::with_defaults().unwrap();
        session.upload(&engine).unwrap();
        let f1 = engine.update(320, 240).unwrap();
        session.render_offscreen(&engine, &f1).unwrap();
        let count = session.tile_count();
        let f2 = engine.update(320, 240).unwrap();
        assert_eq!(f2.stats.tiles_generated, 0);
        session.render_offscreen(&engine, &f2).unwrap();
        assert_eq!(session.tile_count(), count, "可见集不变不应重建几何");
    }

    #[test]
    fn 拾取合并瓦片id与椭球经纬度且不破坏主画面() {
        let Some(mut session) = try_session() else {
            println!("跳过：无可用 GPU");
            return;
        };
        let mut engine = Engine::with_defaults().unwrap();
        session.upload(&engine).unwrap();
        let frame = engine.update(320, 240).unwrap();

        let hit = session
            .pick(&engine, &frame, 160, 120)
            .unwrap()
            .expect("画面中心应命中地球");
        assert!(hit.pick_id >= 1);
        assert!(hit.tile.is_some(), "分块 LOD 下应能定位到瓦片");
        let c = hit.cartographic.expect("中心射线应命中椭球");
        assert!(c.longitude.to_degrees().abs() <= 180.0);
        assert!(c.latitude.to_degrees().abs() <= 90.0);
        assert!(c.height.abs() < 1.0, "解析椭球拾取高度应为 0");
        assert!(hit.summary().contains("瓦片"));

        // 背景与越界都不算错误，返回 None。
        assert!(session.pick(&engine, &frame, 2, 2).unwrap().is_none());
        assert!(session.pick(&engine, &frame, 320, 120).unwrap().is_none());

        // 拾取后主画面仍正常（独立相机 uniform 生效）。
        let pixels = session.render_offscreen(&engine, &frame).unwrap();
        let mut non_bg = 0usize;
        for px in pixels.as_chunks::<4>().0 {
            let dist = ((f64::from(px[0]) - 69.0).powi(2)
                + (f64::from(px[1]) - 48.0).powi(2)
                + (f64::from(px[2]) - 39.0).powi(2))
            .sqrt();
            if dist > 6.0 {
                non_bg += 1;
            }
        }
        assert!(non_bg > 1000, "拾取后主画面异常，实际 {non_bg}");
    }

    /// 在指定 ECEF 位置生成一个立方体 b3dm 的 tileset 与内容源。
    fn make_tiles3d_world(
        center: DVec3,
        size: f64,
    ) -> (
        Arc<earth_formats::tiles3d_json::TilesetJson>,
        Arc<dyn crate::tiles3d_content::Tiles3dContentSource>,
    ) {
        let mut glb_bin: Vec<f32> = Vec::new();
        let mut idx: Vec<u16> = Vec::new();
        let h = (size * 0.5) as f32;
        let faces = [
            ([1.0f32, 0.0, 0.0], [0.0f32, 1.0, 0.0], [0.0f32, 0.0, 1.0]),
            ([-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]),
            ([0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]),
            ([0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
            ([0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
            ([0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]),
        ];
        for (n, u, v) in faces {
            let base = (glb_bin.len() / 3) as u16;
            for (su, sv) in [(-1.0f32, -1.0f32), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                glb_bin.push((n[0] + u[0] * su + v[0] * sv) * h);
                glb_bin.push((n[1] + u[1] * su + v[1] * sv) * h);
                glb_bin.push((n[2] + u[2] * su + v[2] * sv) * h);
            }
            idx.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }
        let mut bin = Vec::new();
        for c in &glb_bin {
            bin.extend_from_slice(&c.to_le_bytes());
        }
        let idx_off = bin.len();
        for i in &idx {
            bin.extend_from_slice(&i.to_le_bytes());
        }
        let nv = glb_bin.len() / 3;
        let json = format!(
            r#"{{"asset":{{"version":"2.0"}},"scenes":[{{"nodes":[0]}}],"scene":0,
            "nodes":[{{"mesh":0}}],"meshes":[{{"primitives":[{{"attributes":{{"POSITION":0}},"indices":1}}]}}],
            "accessors":[{{"bufferView":0,"componentType":5126,"count":{nv},"type":"VEC3"}},
                         {{"bufferView":1,"componentType":5123,"count":{ni},"type":"SCALAR"}}],
            "bufferViews":[{{"buffer":0,"byteOffset":0,"byteLength":{pl}}},
                           {{"buffer":0,"byteOffset":{idx_off},"byteLength":{il}}}],
            "buffers":[{{"byteLength":{total}}}]}}"#,
            ni = idx.len(),
            pl = glb_bin.len() * 4,
            il = idx.len() * 2,
            total = bin.len()
        );
        let mut jb = json.into_bytes();
        while jb.len() % 4 != 0 {
            jb.push(b' ');
        }
        while bin.len() % 4 != 0 {
            bin.push(0);
        }
        let glb_len = 12 + 8 + jb.len() + 8 + bin.len();
        let mut glb = Vec::new();
        glb.extend_from_slice(&earth_formats::glb::GLB_MAGIC.to_le_bytes());
        glb.extend_from_slice(&2u32.to_le_bytes());
        glb.extend_from_slice(&(glb_len as u32).to_le_bytes());
        glb.extend_from_slice(&(jb.len() as u32).to_le_bytes());
        glb.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
        glb.extend_from_slice(&jb);
        glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        glb.extend_from_slice(&0x004E_4942u32.to_le_bytes());
        glb.extend_from_slice(&bin);
        let b3dm = earth_formats::b3dm::build_b3dm(&glb, 1, &[]);

        let text = format!(
            r#"{{"asset":{{"version":"1.0"}},"geometricError":5000000,
              "root":{{"boundingVolume":{{"sphere":[{x},{y},{z},{r}]}},
                       "geometricError":5000000,
                       "transform":[1,0,0,0, 0,1,0,0, 0,0,1,0, {x},{y},{z},1],
                       "content":{{"uri":"root.b3dm"}}}}}}"#,
            x = center.x,
            y = center.y,
            z = center.z,
            r = size
        );
        let tileset = Arc::new(
            earth_formats::tiles3d_json::parse_tileset_json(&text).expect("tileset 应可解析"),
        );
        let mut src = crate::tiles3d_content::MemoryContentSource::new();
        src.insert("root.b3dm", b3dm);
        (tileset, Arc::new(src))
    }

    #[test]
    fn 三维瓦片模型被遍历选中并真的画出像素() {
        let Some(mut session) = try_session() else {
            println!("跳过：无可用 GPU");
            return;
        };
        let mut engine = Engine::new(EngineConfig::desktop()).unwrap();
        // 把模型放在相机正下方（北京地表上方 100 km），保证在视野中心。
        let e = earth_math::ellipsoid::Ellipsoid::WGS84;
        let center = e.to_cartesian(
            earth_math::ellipsoid::Cartographic::from_degrees(116.39, 39.91, 1.0e5).unwrap(),
        );
        let (tileset, src) = make_tiles3d_world(center, 2.0e6);
        engine.attach_tiles3d(tileset, src);
        assert!(engine.tiles3d_active());
        session.upload(&engine).unwrap();

        // 第一帧：遍历发现内容未加载 → 进 requested 并解析；
        // 第二帧：内容已就绪 → 进入 selected。
        // 这是 3D Tiles 的固有跨帧时序（与 Cesium 的 requestTileGeometry
        // 一致），不是实现缺陷。
        let first = engine.update(320, 240).unwrap();
        assert!(first.tiles3d.visited > 0, "应访问到根节点");
        assert_eq!(first.tiles3d.parsed, 1, "第一帧应解析 1 个内容");
        let frame = engine.update(320, 240).unwrap();
        assert_eq!(
            frame.visible_models.len(),
            1,
            "内容就绪后应选中 1 个模型，实际 {:?}",
            frame.tiles3d
        );
        assert!(frame.tiles3d.triangles >= 12);
        assert!(frame.summary().contains("3D Tiles"));

        let pixels = session.render_offscreen(&engine, &frame).unwrap();
        // 判据用**覆盖面积**而不是「中心像素」：相机是斜视的
        // （OrbitCamera 默认俯仰 60°），2000 km 的立方体在画面里会偏上，
        // 中心像素落空是正常的；真正要验证的是「遍历选中的模型真的被画了」。
        const BG: [i32; 3] = [69, 48, 39];
        let hits = pixels
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|px| (0..3).map(|k| (px[k] as i32 - BG[k]).abs()).sum::<i32>() > 18)
            .count();
        assert!(
            hits > 300,
            "3D Tiles 模型应画出可观像素，实际 {hits} / {}",
            pixels.len() / 4
        );
    }

    #[test]
    fn 三维瓦片无内容时帧仍然正常() {
        let mut engine = Engine::new(EngineConfig::desktop()).unwrap();
        let e = earth_math::ellipsoid::Ellipsoid::WGS84;
        let center = e.to_cartesian(
            earth_math::ellipsoid::Cartographic::from_degrees(116.39, 39.91, 1.0e5).unwrap(),
        );
        let (tileset, _) = make_tiles3d_world(center, 5.0e4);
        // 空内容源：tile 有 uri 但取不到字节
        engine.attach_tiles3d(
            tileset,
            Arc::new(crate::tiles3d_content::MemoryContentSource::new()),
        );
        let frame = engine.update(320, 240).unwrap();
        assert!(frame.visible_models.is_empty(), "内容未到时不应有模型");
        assert_eq!(frame.tiles3d.pending, 1, "应报告 1 个待加载");
        engine.detach_tiles3d();
        assert!(!engine.tiles3d_active());
    }

    #[test]
    fn 逐瓦片地形拾取返回真实高程且椭球通道不变() {
        let Some(mut session) = try_session() else {
            println!("跳过：无可用 GPU");
            return;
        };
        let cfg = EngineConfig::desktop().with_terrain_provider(std::sync::Arc::new(
            crate::terrain::ProceduralTerrainProvider::desktop(),
        ));
        let mut engine = Engine::new(cfg).unwrap();
        assert!(engine.terrain_provider_enabled());
        session.upload(&engine).unwrap();
        let frame = engine.update(320, 240).unwrap();

        let hit = session
            .pick(&engine, &frame, 160, 120)
            .unwrap()
            .expect("画面中心应命中地球");
        assert!(hit.tile.is_some());
        // 解析椭球通道保持 Cesium Camera.pickEllipsoid 语义：height = 0
        assert!(
            hit.cartographic.unwrap().height.abs() < 1.0,
            "椭球通道高度应恒为 0"
        );
        // Cesium Globe.pick 通道：与地形网格求交，字段存在且有限
        let h = hit.terrain_height_m().expect("provider 模式应有地形交点");
        assert!(h.is_finite() && h.abs() < 20_000.0, "地形高程异常：{h}");
        assert!(hit.terrain_position.is_some());
        assert!(hit.effective_position().is_some());
        assert_eq!(hit.effective_cartographic(), hit.terrain_cartographic);
        assert!(hit.summary().contains("地形高程"));

        // 背景像素不应产生地形高程
        assert!(session.pick(&engine, &frame, 2, 2).unwrap().is_none());
    }

    #[test]
    fn 关闭lod时单网格仍可出图() {
        let Some(mut session) = try_session() else {
            println!("跳过：无可用 GPU");
            return;
        };
        let mut engine = Engine::new(EngineConfig::desktop().without_tile_lod()).unwrap();
        session.upload(&engine).unwrap();
        let frame = engine.update(320, 240).unwrap();
        let pixels = session.render_offscreen(&engine, &frame).unwrap();
        assert_eq!(session.tile_count(), 1);
        assert_eq!(pixels.len(), 320 * 240 * 4);
    }

    /// 造一个只含一个三角形的模型，便于测指纹。
    ///
    /// `offset` 进 `local_to_ecef` 的平移列，`verts` 决定几何身份
    /// （顶点数与首个顶点位置），两者都可独立变化。
    fn 测试模型(
        offset: f64,
        color: [f32; 4],
        verts: usize,
    ) -> std::sync::Arc<crate::tiles3d_content::TileModel> {
        use crate::tiles3d_content::{ModelPrimitive, TileModel};
        use earth_formats::{Mesh, Vertex};
        let mut mesh = Mesh::new();
        for i in 0..verts {
            mesh.vertices.push(Vertex {
                position: [i as f32, 0.0, 0.0],
                normal: [0.0, 0.0, 1.0],
                uv: [0.0, 0.0],
            });
        }
        mesh.indices = vec![0, 1, 2];
        let mut m = [0.0f64; 16];
        m[0] = 1.0;
        m[5] = 1.0;
        m[10] = 1.0;
        m[15] = 1.0;
        m[12] = offset;
        std::sync::Arc::new(TileModel {
            primitives: vec![ModelPrimitive {
                mesh,
                local_to_ecef: m,
                base_color: color,
                base_color_texture: None,
            }],
            origin: [offset, 0.0, 0.0],
            triangles: 1,
        })
    }

    /// 空模型集必须落在哨兵上，而不是某个哈希值。
    ///
    /// 这个哨兵是 `sync_tiles` 判断「上一帧有模型、本帧没有 → 需要清 GPU」
    /// 的唯一依据。若空集返回普通哈希值，模型飞出视野后会永远留在画面里。
    #[test]
    fn 空模型集指纹是哨兵() {
        // 不依赖 GPU：默认引擎没有挂 3D Tiles。
        let mut engine = Engine::with_defaults().unwrap();
        let frame = engine.update(320, 240).unwrap();
        assert!(frame.visible_models.is_empty(), "默认引擎不该有 3D Tiles");
        assert_eq!(
            visible_models_generation(&frame),
            u64::MAX,
            "空集必须落在哨兵上，否则「模型消失」永远不会被检测到"
        );
    }

    /// 同一份模型集指纹稳定；任何一项内容变化都必须改变指纹。
    ///
    /// 这是「不重复上传」这条优化的安全边界：漏检会让画面停在旧内容上，
    /// 且不报错。四种变量各改一次，必须逐个被检测到。
    #[test]
    fn 模型指纹随内容变化而变化() {
        let m = 测试模型(0.0, [1.0, 0.0, 0.0, 1.0], 3);

        // 同一个模型反复取指纹必须一致，否则每帧都在重传 buffer。
        let g1 = 指纹(&[(7, std::sync::Arc::clone(&m))]);
        assert_ne!(g1, u64::MAX, "有模型时不能等于哨兵");
        assert_eq!(
            指纹(&[(7, std::sync::Arc::clone(&m))]),
            g1,
            "同样的模型集必须给出同样的指纹，否则优化完全失效"
        );

        // 1) tile id 变
        assert_ne!(指纹(&[(8, m.clone())]), g1, "tile id 变了应重传");

        // 2) 变换变（同一几何被挪到别处）
        assert_ne!(
            指纹(&[(7, 测试模型(1.0e6, [1.0, 0.0, 0.0, 1.0], 3))]),
            g1,
            "变换变了应重传"
        );

        // 3) 材质色变
        assert_ne!(
            指纹(&[(7, 测试模型(0.0, [0.0, 1.0, 0.0, 1.0], 3))]),
            g1,
            "材质色变了应重传"
        );

        // 4) 几何变（位置与颜色都相同，只有顶点数不同）
        assert_ne!(
            指纹(&[(7, 测试模型(0.0, [1.0, 0.0, 0.0, 1.0], 5))]),
            g1,
            "几何变了应重传"
        );

        // 5) 多一个模型
        assert_ne!(
            指纹(&[
                (7, std::sync::Arc::clone(&m)),
                (9, std::sync::Arc::clone(&m))
            ]),
            g1,
            "模型数变了应重传"
        );
    }

    /// 只在模型集内算指纹，不依赖 `FrameState` 的其它字段（相机、瓦片集等）。
    fn 指纹(models: &[(u32, std::sync::Arc<crate::tiles3d_content::TileModel>)]) -> u64 {
        let mut engine = Engine::with_defaults().unwrap();
        let mut frame = engine.update(320, 240).unwrap();
        frame.visible_models = models.to_vec();
        visible_models_generation(&frame)
    }
}
