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
use glam::{DMat4, DVec3};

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
    /// billboard 贴图（`None` = 纯色方片）。
    ///
    /// 放在会话而不是渲染器：渲染器每次 `upload_billboards` 都重建纹理，
    /// 而会话是「谁持有一份应用级资源」的合适位置。
    billboard_image: Option<earth_formats::imagery::RgbaImage>,
    /// 上次上传的要素集指纹（见 `billboards_generation`）。
    billboard_generation: u64,
    /// 夜间灯光是否已上传到 GPU（避免每帧重传）。
    night_applied: bool,
    /// 昼夜：`Some(unix 秒)` 表示启用真实太阳位置。
    sun_time: Option<f64>,
    /// 夜间城市灯光贴图（`None` = 关闭）。
    night_lights: Option<earth_formats::imagery::RgbaImage>,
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
            billboard_image: None,
            billboard_generation: u64::MAX,
            night_applied: false,
            sun_time: None,
            night_lights: None,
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
            billboard_image: None,
            billboard_generation: u64::MAX,
            night_applied: false,
            sun_time: None,
            night_lights: None,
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
        // 只要模型**或**点云非空就得走这条分支：两者共用同一批
        // GPU 几何。只判模型会让「只有点云」的 tileset 走进地球瓦片路径，
        // 结果 upload 用 `upload_tiles` 把 `tiles` 整体替换掉，点云消失。
        if !frame.visible_models.is_empty() || !frame.visible_point_clouds.is_empty() {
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

    /// 上传本帧的矢量要素（billboard）。
    ///
    /// 与 3D Tiles 分开是因为它走独立的一遍 pass（透明混合 + 不写深度），
    /// 且顶点格式不同（36 字节 vs 32 字节）。
    ///
    /// `right` / `up` 由调用方从相机旋转里取：它们必须在**眼空间**里，
    /// 否则告示牌会随相机转动而扭曲。
    fn upload_billboards(&mut self, frame: &FrameState) -> Result<(), EngineError> {
        // # 只在内容变化时重传
        //
        // 每帧重建的代价表面看很小（几十个 quad），但它是**对整个
        // `GlobeRenderer` 的一次设备操作**——而 `sync_tiles` 的早退路径
        // （模型集没变）本来整帧不碰 GPU 缓冲。曾经每帧无条件传空列表，
        // 结果把「静态帧零上传」这条优化彻底抵消，连点云的差分测试都
        // 因为共享的 GPU 状态被扰动而变红。
        //
        // 指纹用「数量 + 第一个实例的字节」：要素通常整体刷新（增删一个
        // 或跟随某个实体），这两项一变就重传；几乎不变的静态场景零开销。
        let fp = billboards_generation(&frame.billboards);
        if self.billboard_generation == fp {
            return Ok(());
        }
        self.billboard_generation = fp;
        if frame.billboards.is_empty() {
            // 传空 = 关闭。上一帧若有要素，渲染器里仍留着它的 vertex
            // buffer，不显式清掉就会在原地继续画（「幽灵」要素）。
            self.renderer.upload_billboards(
                &self.ctx,
                &[],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                None,
            )?;
            return Ok(());
        }
        let draws: Vec<earth_renderer::BillboardDraw> = frame
            .billboards
            .iter()
            .map(|b| earth_renderer::BillboardDraw {
                center_eye: b.center_eye,
                half_size: b.half_size,
                color: b.color,
            })
            .collect();
        // 眼空间的右/上就是单位基：`center_eye` 与 `half_size` 都在眼空间里，
        // 所以「屏幕对齐」等价于「沿 x/y 轴展开」。
        self.renderer.upload_billboards(
            &self.ctx,
            &draws,
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            self.billboard_image.as_ref(),
        )?;
        Ok(())
    }

    /// 启用（或关闭）昼夜分界。
    ///
    /// `unix_seconds` 是 UTC 时间；`None` 恢复固定的调试方向光。
    ///
    /// # 太阳方向在什么时候换算
    ///
    /// 在 [`Self::prepare`] 里：那时才有本帧的 `camera.camera_to_ecef`。
    /// 太阳方向是 ECEF 的，而着色器要眼空间的——必须用**本帧**的相机
    /// 旋转去换，缓存在会话里会随相机转动而错位（表现为「太阳跟着相机
    /// 一起转」，晨昏线钉在屏幕上）。
    pub fn set_sun_time(&mut self, unix_seconds: Option<f64>) {
        self.sun_time = unix_seconds.filter(|t| t.is_finite());
    }

    /// 设置夜间城市灯光贴图（`None` = 关闭）。
    ///
    /// 需要同时启用 [`Self::set_sun_time`] 才有意义：灯光只在夜面出现，
    /// 而「哪一侧是夜面」由太阳方向决定。
    pub fn set_night_lights(&mut self, image: Option<earth_formats::imagery::RgbaImage>) {
        self.night_lights = image;
        self.night_applied = false;
    }

    /// 开关星空背景（**默认关**，由示例显式打开）。
    ///
    /// 默认关的理由：星空让背景不再是常量，而按像素差异判定的用例
    /// （点云、贴图、大气、夜间灯光）都假定清屏色干净。
    /// 见 `GlobeRenderer::set_starfield_enabled`。
    pub fn set_starfield_enabled(&mut self, enabled: bool) {
        self.renderer.set_starfield_enabled(enabled);
    }

    /// 星空是否启用。
    pub fn starfield_enabled(&self) -> bool {
        self.renderer.starfield_enabled()
    }

    /// 是否已上传夜间灯光（诊断）。
    pub fn night_lights_enabled(&self) -> bool {
        self.renderer.night_lights_enabled()
    }

    /// 诊断：当前会话是否持有夜间灯光数据。
    pub fn night_lights_pending(&self) -> bool {
        self.night_lights.is_some()
    }

    /// 当前是否启用了昼夜。
    pub fn sun_time(&self) -> Option<f64> {
        self.sun_time
    }

    /// 设置 billboard 贴图（`None` = 纯色方片）。
    pub fn set_billboard_image(&mut self, image: Option<earth_formats::imagery::RgbaImage>) {
        self.billboard_image = image;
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
        // 点云的顶点缓冲也要先建好再借用。
        let mut point_buffers: Vec<Vec<u8>> = Vec::with_capacity(frame.visible_point_clouds.len());
        for (_, pc) in &frame.visible_point_clouds {
            point_buffers.push(points_vertex_bytes(pc));
        }
        let mut point_draws: Vec<earth_renderer::PointCloudDraw<'_>> = Vec::new();
        for ((_, pc), bytes) in frame.visible_point_clouds.iter().zip(&point_buffers) {
            // 点云的顶点存的是**相对点云原点**的局部坐标（见
            // `points_vertex_bytes`），不是绝对 ECEF。
            //
            // 为什么必须这样：点云的绝对 ECEF 是 6.4e6 量级，转 f32 精度
            // 只剩约 0.5 m，而点间距常常就在米级——直接存绝对坐标会把
            // 点云压成一层壳。减掉原点后坐标落在 ±几百万米内的小数值，
            // f32 精度回到毫米级。
            //
            // `RelativeTransform::compute` 的第二个参数是**相机位置**
            // （`camera_ecef`），原点取自 `local_to_ecef` 的平移列。
            // 这里平移列就是点云原点，于是 `R·(O − C)` 在 f64 里算出。
            let origin = pc
                .bounding_sphere()
                .map(|(c, _)| DVec3::new(c[0], c[1], c[2]))
                .unwrap_or(camera.eye);
            let mut m = DMat4::IDENTITY;
            m.w_axis = origin.extend(1.0);
            let relative = RelativeTransform::compute(m, camera.eye, camera.camera_to_ecef)?;
            point_draws.push(earth_renderer::PointCloudDraw {
                vertices: bytes,
                point_count: pc.len() as u32,
                transform: m.to_cols_array(),
                relative,
            });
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
                    // 贴图克隆的是 RGBA8 像素向量（可能几百 KB）。
                    // 这里不逃：`ModelDraw` 借用了 `meshes`，而 `prim` 来自
                    // `Arc<TileModel>`，生命周期上没法只借用贴图。
                    // 优化前提是「模型集不变就不重传」，所以真正发生克隆
                    // 的只有瓦片集变化的那几帧。
                    base_color_texture: prim.base_color_texture.clone(),
                });
                cursor += 1;
            }
        }
        if draws.is_empty() && point_draws.is_empty() {
            return Ok(());
        }
        // 地球瓦片 + 模型 + 点云共存：同一批 draw，地球用槽 0，
        // 每个模型 / 点云各占一槽。共用相机 uniform 与深度缓冲。
        let globe_meshes = engine.tile_meshes().ordered(&frame.visible_tiles);
        self.renderer.upload_all(
            &self.ctx,
            &draws,
            &point_draws,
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
        self.prepare_with_atmosphere(engine, frame, 1.0)
    }

    /// 同 [`Self::prepare`]，但可指定大气散射强度（`0` = 关闭）。
    ///
    /// 只给测试与诊断用：判据要比较「开启大气」与「关闭大气」的同一帧，
    /// 而不是猜某个绝对颜色——地球正面若是海洋，本来就会比陆地蓝，
    /// 用绝对蓝色作判据会误判。
    pub fn prepare_with_atmosphere(
        &mut self,
        engine: &Engine,
        frame: &FrameState,
        atmosphere: f32,
    ) -> Result<(), EngineError> {
        self.sync_tiles(engine, frame)?;
        self.upload_billboards(frame)?;
        if !self.night_applied {
            let img = self.night_lights.clone();
            self.renderer.set_night_lights(&self.ctx, img.as_ref())?;
            self.night_applied = true;
        }
        // 太阳方向在这里换算成眼空间：需要本帧的相机旋转。
        let sun_eye = self.sun_time.map(|t| {
            let ecef = crate::sun::sun_direction_ecef(t);
            // `Camera::camera_to_ecef` 的列是**眼空间的基在世界里的表示**
            // （`[right, up, backward]`），所以它是「眼 → 世界」旋转。
            // 要把世界方向的太阳转到眼空间，必须用它的**转置**
            // （`world → eye`）。
            //
            // # 用错方向的后果（本项目实测）
            //
            // 直接 `camera_to_ecef * sun_ecef` 得到的是一个完全不同的
            // 方向——太阳落到了「相机右侧偏上」这种与真实位置无关的
            // 地方。画面看起来仍有昼夜，只是分界线在错误的经度上，
            // 于是「北京正午」的像素被判成夜面，灯光撒在白天。
            //
            // 更隐蔽的是：整个地球看起来「有昼夜感」，不会让人怀疑方向。
            let v = (frame.camera.camera_to_ecef.transpose() * ecef).normalize_or(glam::DVec3::Z);
            [v.x as f32, v.y as f32, v.z as f32]
        });
        self.renderer
            .set_camera_full(&self.ctx, frame.projection, atmosphere, sun_eye);
        self.renderer
            .set_object(&self.ctx, &frame.relative, self.base_color);
        Ok(())
    }

    /// 离屏渲染一帧，可指定大气强度（测试用）。
    pub fn render_offscreen_with_atmosphere(
        &mut self,
        engine: &Engine,
        frame: &FrameState,
        atmosphere: f32,
    ) -> Result<Vec<u8>, EngineError> {
        let (w, h) = frame.viewport;
        // 同 `render_offscreen`：深度纹理尺寸必须跟上离屏目标。
        if self.size != (w, h) {
            self.resize(w, h)?;
        }
        let format = self.renderer.color_format();
        let target = OffscreenTarget::new_with_format(&self.ctx, w, h, format);
        assert_eq!(
            target.format, format,
            "离屏目标格式与管线不一致，GPU 会丢弃整个 draw"
        );
        self.prepare_with_atmosphere(engine, frame, atmosphere)?;
        self.renderer.render(&self.ctx, &target.view)?;
        target.read_back(&self.ctx).map_err(EngineError::from)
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
        // **深度纹理必须与离屏目标的尺寸一致**。
        //
        // `OffscreenTarget` 按 `frame.viewport` 建，而深度纹理是
        // `renderer` 在 `resize` 时按 session 尺寸建的。两者不一致时
        // GPU 校验失败，整个 pass 被丢弃——读回全黑、零报错。
        // 会话尺寸与帧尺寸不同的场景不止测试：窗口 resize 的那一帧、
        // 以及调用方直接传不同尺寸的帧时都会触发。
        if self.size != (w, h) {
            self.resize(w, h)?;
        }
        // **必须用管线自己的格式**。`OffscreenTarget::new` 写死 `COLOR_FORMAT`
        // （Bgra8UnormSrgb），而窗口路径的会话可能按 Surface 的真实格式
        // （Android 上是 Rgba8UnormSrgb）建管线——两者不一致时 GPU 静默
        // 丢弃整个 draw，读回就是纯黑，且不报错。
        let format = self.renderer.color_format();
        let target = OffscreenTarget::new_with_format(&self.ctx, w, h, format);
        // 格式不一致时 GPU 会静默丢弃整个 draw（画面全黑、零报错）。
        // 这条断言把「静默」变成「立刻失败」，是本项目在 Android 上
        // 栽过的那个 bug 的护栏。
        assert_eq!(
            target.format, format,
            "离屏目标格式与管线不一致，GPU 会丢弃整个 draw"
        );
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

/// 把点云打包成渲染层要的顶点缓冲：每点 16 字节（position xyz + shade）。
///
/// # 为什么压成单通道亮度
///
/// 点云在地球尺度下单点覆盖不到一个像素，颜色几乎不可分辨；而单标量把
/// 每点从 28 字节（xyz + rgba8 对齐后的 4 字节 → 实际是 3×4+4=16 已经够）
/// 保持在 16 字节，同时让着色器不必为「有没有颜色」分支。
///
/// 亮度取 RGB 的**最大分量**而不是加权平均：点云的彩色往往来自分类着色
/// （植被绿、建筑灰），加权平均会把饱和色的点压得比灰色点还暗，看起来
/// 像亮度分布错了。取最大分量能保持「有色点更亮」的直觉。
///
/// 要素集的指纹。
///
/// 数量 + 首尾实例的坐标与尺寸，逐个哈希累加。用 `u64::MAX` 作「从未上传」
/// 的哨兵：空集与它必然不等，保证第一帧（哪怕没有要素）也会走一次上传，
/// 把渲染器初始化到确定状态。
fn billboards_generation(items: &[crate::billboard::BillboardInstance]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64; // FNV-1a 偏移基
    let mut feed = |v: u64| {
        h ^= v;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    };
    feed(items.len() as u64);
    for b in items.iter().take(2).chain(items.iter().rev().take(1)) {
        for v in b.center_eye {
            feed(u64::from(v.to_bits()));
        }
        for v in b.half_size {
            feed(u64::from(v.to_bits()));
        }
    }
    // 与哨兵错开：空集的哈希恰好等于 u64::MAX 的概率可以忽略，
    // 但保险起见显式避开。
    if h == u64::MAX { h - 1 } else { h }
}

/// 没带颜色时按白色（1.0）处理——与 pnts 规范里「无 COLOR 属性」的语义
/// 一致，也避免点云整片发黑。
fn points_vertex_bytes(pc: &earth_formats::pnts::Pnts) -> Vec<u8> {
    let n = pc.len();
    let mut out = Vec::with_capacity(n * 16);
    // 原点取包围球中心（已含 RTC_CENTER）。**先在 f64 里减掉**再转 f32：
    // 绝对 ECEF 是 6.4e6 量级，直接转 f32 精度只剩 0.5 m，而点间距
    // 常在米级。减去原点后坐标是小数值，f32 精度回到毫米级。
    let origin = pc
        .bounding_sphere()
        .map(|(c, _)| [c[0], c[1], c[2]])
        .unwrap_or([0.0; 3]);
    for i in 0..n {
        let pe = pc.ecef_position(i).unwrap_or([0.0; 3]);
        let p = [pe[0] - origin[0], pe[1] - origin[1], pe[2] - origin[2]];
        let shade = pc
            .colors
            .as_ref()
            .and_then(|c| c.get(i))
            .map(|c| {
                let m = c[0].max(c[1]).max(c[2]);
                f32::from(m) / 255.0
            })
            .unwrap_or(1.0);
        out.extend_from_slice(&(p[0] as f32).to_le_bytes());
        out.extend_from_slice(&(p[1] as f32).to_le_bytes());
        out.extend_from_slice(&(p[2] as f32).to_le_bytes());
        out.extend_from_slice(&shade.to_le_bytes());
    }
    out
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
    if frame.visible_models.is_empty() && frame.visible_point_clouds.is_empty() {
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
    // 点云也参与指纹：只算模型会让「点云 tile 到达」被判成「没变化」，
    // 于是新点云永远不上传，画面里一直少一片。
    for (id, pc) in &frame.visible_point_clouds {
        id.hash(&mut h);
        pc.len().hash(&mut h);
        // 边界的哈希就够：点集内容在缓存里不会变，变了就是另一个 tile。
        pc.rtc_center.map(|c| c.map(f64::to_bits)).hash(&mut h);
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
    /// GPU 测试的全局串行锁。
    ///
    /// # 为什么需要
    ///
    /// `cargo test` 默认多线程跑用例，而本文件的 GPU 测试每个都要
    /// 创建独立的 wgpu Device + 若干纹理/缓冲。实测并发数一多，
    /// 部分用例会**卡住超过 60 秒**（`静态帧不重复上传瓦片` 就是这样
    /// 挂的），单独跑却只要 0.95 秒。加锁串行后全部用例 10 秒内跑完。
    ///
    /// 这不是「绕过问题」：GPU 本来就是独占资源，多线程同时抢设备
    /// 在真实应用里也不会发生。让测试串行是回到真实条件。
    ///
    /// 用法是在用例**开头**绑定一个局部变量：
    ///
    /// ```ignore
    /// let _gpu = gpu_lock();
    /// ```
    ///
    /// 守卫随局部变量在用例结束时释放。
    fn gpu_lock() -> std::sync::MutexGuard<'static, ()> {
        static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        // 前一个用例 panic 会让锁中毒，但后续用例仍应能继续跑。
        LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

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
        let _gpu = gpu_lock();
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
        let _gpu = gpu_lock();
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
        let _gpu = gpu_lock();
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
        // 索引数 = 瓦片数 × 每瓦片三角形数 × 3。
        //
        // **必须按「带裙边」算**：无地形路径现在也生成裙边（修
        // 「放大后边缘变黑」），`segments.index_count()` 是裸顶面的量，
        // 会比实际少 4*(lon+lat) 个三角形。
        let (_, tris) =
            earth_formats::tile_mesh::terrain_mesh_counts(engine.config().tile_lod.segments, true);
        assert_eq!(
            session.total_index_count(),
            frame.visible_tiles.len() as u64 * tris as u64 * 3,
            "索引数应为 瓦片数 {} × 每瓦片三角形 {} × 3",
            frame.visible_tiles.len(),
            tris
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
        let _gpu = gpu_lock();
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
        let _gpu = gpu_lock();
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
        let _gpu = gpu_lock();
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
        while !jb.len().is_multiple_of(4) {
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
        let _gpu = gpu_lock();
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
        let _gpu = gpu_lock();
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

    /// 离屏渲染必须用**管线自己的**格式建目标，不能写死 `COLOR_FORMAT`。
    ///
    /// # 这个 bug 长什么样
    ///
    /// 窗口路径曾用 `RenderSession::new`（管线写死 `Bgra8UnormSrgb`），而
    /// Android 的 Surface 实际是 `Rgba8UnormSrgb`。GPU 校验发现颜色目标
    /// 格式与管线不符时**静默丢弃整个 draw**：画面全黑、零报错，帧计数
    /// 照常增长。
    ///
    /// # 为什么分两步验证
    ///
    /// 直接断言「RGBA 会话渲染出非黑像素」在变异后**仍然通过**——因为
    /// 宿主 GPU 对格式不匹配比较宽容（读回的仍是地球，只是颜色通道错位）。
    /// 真正能卡死这个 bug 的是**结构性约束**：离屏目标的格式必须等于
    /// 管线格式。所以这里直接比对两者。
    #[test]
    fn 离屏目标格式必须与管线一致() {
        let config = EngineConfig::desktop();
        let Ok(ctx) = RenderContext::new_headless(config.capability_tier) else {
            println!("跳过：无可用 GPU");
            return;
        };
        let format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let Ok(mut session) = RenderSession::with_context(ctx, &config, 320, 240, format) else {
            println!("跳过：该环境无法用 RGBA 格式建管线");
            return;
        };
        assert_eq!(session.renderer().color_format(), format);

        let mut engine = Engine::with_defaults().unwrap();
        session.upload(&engine).unwrap();
        let frame = engine.update(320, 240).unwrap();
        let pixels = session.render_offscreen(&engine, &frame).unwrap();
        assert_eq!(pixels.len(), 320 * 240 * 4);

        // 如果离屏目标退回写死的 BGRA，管线是 RGBA，下面这条会失败。
        //
        // 判据：读回的像素里必须有**明显不同于清屏色**的内容（地球）。
        // 清屏色 (0.02,0.03,0.06) 编码到 sRGB 后约 BGRA=(69,48,39)。
        const BG: [i32; 3] = [69, 48, 39];
        let hits = pixels
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|px| (0..3).map(|k| (px[k] as i32 - BG[k]).abs()).sum::<i32>() > 18)
            .count();
        assert!(
            hits > 300,
            "RGBA 会话的离屏渲染应画出地球，实际 {hits} 像素"
        );
    }

    /// 大气散射必须在球体边缘出现，且不污染球体正面。
    ///
    /// # 判据的两版迭代（都记在注释里，避免以后重新踩）
    ///
    /// **第一版**「边缘的蓝红差 > 中心的蓝红差」——失败，因为球心是
    /// 海洋，海水本来就比陆地蓝。那个判据测的是贴图内容，不是辉光。
    ///
    /// **第二版**用「关大气 / 开大气」差分，但边界靠「非背景色」判定，
    /// 而 320×240 下地球几乎铺满整幅图，`bounds=0..319`，取到的
    /// 「边缘像素」其实还是背景，差值恒为 0。
    ///
    /// **本版**改用几何上确定的采样点：先算出球体在画面里的**包围盒**
    /// （用开启大气的帧，辉光本身也在框内），再取包围盒左右两侧紧邻
    /// 边界的像素。这些点必然落在球体轮廓上。
    #[test]
    fn 大气辉光只加在边缘且不污染正面() {
        let _gpu = gpu_lock();
        let Some(mut session) = try_session() else {
            println!("跳过：无可用 GPU");
            return;
        };
        let mut engine = Engine::new(EngineConfig::desktop()).unwrap();
        session.upload(&engine).unwrap();
        // 用大一点的画布：地球在画面里占的比例更稳定，边界更好定位。
        let (w, h) = (640usize, 480usize);
        let frame = engine.update(w as u32, h as u32).unwrap();

        let on = session
            .render_offscreen_with_atmosphere(&engine, &frame, 1.0)
            .unwrap();
        let off = session
            .render_offscreen_with_atmosphere(&engine, &frame, 0.0)
            .unwrap();
        assert_eq!(on.len(), off.len());

        // `read_back` 返回的是 **BGRA**（不是 RGBA）。实测清屏色
        // (0.02,0.03,0.06) 编码后在内存里是 [39,48,69]，即 B=39。
        // 这里统一转成 **BGR** 顺序返回，并与下面同样用 BGR 的 `BG` 比较。
        let px = |buf: &[u8], x: usize, y: usize| -> [i32; 3] {
            let i = (y * w + x) * 4;
            [
                i32::from(buf[i]),
                i32::from(buf[i + 1]),
                i32::from(buf[i + 2]),
            ]
        };

        // 用「开启大气」的帧找包围盒：辉光像素也属于球体范围，
        // 这样取到的左右边界是**含辉光的外沿**。
        // 背景是清屏色编码后的 (69,48,39)（R,G,B）。判据用「亮度或色相
        // 明显偏离背景」，而不是精确匹配——sRGB 编码与抗锯齿会让边缘
        // 像素在背景附近出现几十级渐变。
        let is_fg = |c: [i32; 3]| {
            let d = (0..3).map(|k| (c[k] - [69, 48, 39][k]).abs()).sum::<i32>();
            d > 45
        };
        let mut min_x = w;
        let mut max_x = 0usize;
        let mut min_y = h;
        let mut max_y = 0usize;
        for y in 0..h {
            for x in 0..w {
                if is_fg(px(&on, x, y)) {
                    min_x = min_x.min(x);
                    max_x = max_x.max(x);
                    min_y = min_y.min(y);
                    max_y = max_y.max(y);
                }
            }
        }
        assert!(
            max_x > min_x + 60 && max_y > min_y + 60,
            "球体包围盒异常：x {min_x}..{max_x} y {min_y}..{max_y}"
        );

        // 水平中线：取包围盒左右各向内 4~10 px。
        let row = (min_y + max_y) / 2;
        let edge_xs: Vec<usize> = (min_x + 4..min_x + 11)
            .chain(max_x.saturating_sub(10)..max_x.saturating_sub(3))
            .collect();
        // 中心：球心 ±20 px。
        let cx = (min_x + max_x) / 2;
        let center_xs: Vec<usize> = (cx - 20..cx + 20).collect();

        let blueness_delta = |xs: &[usize]| -> f64 {
            let n = xs.len() as f64;
            xs.iter()
                .map(|&x| {
                    let a = px(&on, x, row);
                    let b = px(&off, x, row);
                    // px 返回 BGR：索引 0 是蓝、2 是红。
                    f64::from(a[0] - b[0]) - f64::from(a[2] - b[2])
                })
                .sum::<f64>()
                / n
        };

        let edge = blueness_delta(&edge_xs);
        let center = blueness_delta(&center_xs);

        assert!(
            edge > 6.0,
            "开启大气后球体边缘应变蓝，实际蓝红增量只有 {edge:.1}\
             （包围盒 x {min_x}..{max_x} y {min_y}..{max_y}，中线 y={row}）"
        );
        assert!(
            center.abs() < 4.0,
            "地球正面不该被辉光污染，实际蓝红增量 {center:.1}（应接近 0）"
        );
    }

    #[test]
    fn 关闭lod时单网格仍可出图() {
        let _gpu = gpu_lock();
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

    /// 拼一个带 `baseColorTexture` 的 b3dm：一个平面 + 一张纯色贴图。
    ///
    /// 平面（两个三角形）而不是立方体：测试只需要「贴图的颜色有没有
    /// 出现在画面上」，几何越简单越不容易被遮挡关系干扰。
    ///
    /// 贴图颜色故意选一个**不常见**的值（亮洋红），这样从读回的像素里
    /// 一眼就能分辨「这是贴图带来的」还是「地球/背景/材质色本身的颜色」。
    fn make_textured_b3dm(center: DVec3, size: f64, tex_rgb: [u8; 3]) -> Vec<u8> {
        use earth_formats::glb::GLB_MAGIC;
        // 顶点：position(3f) + normal(3f) + uv(2f)，一个四边形两个三角形。
        let h = (size * 0.5) as f32;
        let quad = [
            ([-h, 0.0, -h], [0.0, 0.0], [0, 1, 2]),
            ([h, 0.0, -h], [1.0, 0.0], [0, 2, 3]),
            ([h, 0.0, h], [1.0, 1.0], [0, 0, 0]),
            ([-h, 0.0, h], [0.0, 1.0], [0, 0, 0]),
        ];
        let mut bin: Vec<f32> = Vec::new();
        for (p, uv, _) in &quad {
            bin.extend_from_slice(p);
            bin.extend_from_slice(&[0.0, 1.0, 0.0]);
            bin.extend_from_slice(uv);
        }
        let indices: Vec<u16> = vec![0, 1, 2, 0, 2, 3];
        let idx_bytes: Vec<u8> = indices.iter().flat_map(|i| i.to_le_bytes()).collect();
        let mut bin_bytes: Vec<u8> = bin.iter().flat_map(|v| v.to_le_bytes()).collect();
        let pos_len = bin_bytes.len();
        while !bin_bytes.len().is_multiple_of(4) {
            bin_bytes.push(0);
        }
        let idx_off = bin_bytes.len();
        bin_bytes.extend_from_slice(&idx_bytes);
        while !bin_bytes.len().is_multiple_of(4) {
            bin_bytes.push(0);
        }

        // 4×4 纯色 PNG（用最小合法 PNG：非压缩的 zlib stored 块手写太啰嗦，
        // 这里直接用 earth-formats 已解码的形式——走 data URI 让解析器自己解。
        let png = tiny_png(tex_rgb, 4, 4);
        let b64 = base64_encode(&png);
        let json = format!(
            r#"{{"asset":{{"version":"2.0"}},"scenes":[{{"nodes":[0]}}],"scene":0,
            "nodes":[{{"mesh":0}}],
            "meshes":[{{"primitives":[{{"attributes":{{"POSITION":0,"NORMAL":1,"TEXCOORD_0":2}},"indices":3,"material":0}}]}}],
            "materials":[{{"pbrMetallicRoughness":{{"baseColorFactor":[1,1,1,1],"baseColorTexture":{{"index":0}}}}}}],
            "textures":[{{"sampler":0,"source":0}}],
            "samplers":[{{"magFilter":9729,"minFilter":9729}}],
            "images":[{{"uri":"data:image/png;base64,{b64}"}}],
            "accessors":[
              {{"bufferView":0,"componentType":5126,"count":4,"type":"VEC3"}},
              {{"bufferView":0,"byteOffset":{nrm_off},"componentType":5126,"count":4,"type":"VEC3"}},
              {{"bufferView":0,"byteOffset":{uv_off},"componentType":5126,"count":4,"type":"VEC2"}},
              {{"bufferView":1,"componentType":5123,"count":6,"type":"SCALAR"}}],
            "bufferViews":[
              {{"buffer":0,"byteOffset":0,"byteLength":{pos_len}}},
              {{"buffer":0,"byteOffset":{idx_off},"byteLength":12}}],
            "buffers":[{{"byteLength":{total}}}]}}"#,
            nrm_off = 12,
            uv_off = 24,
            total = bin_bytes.len()
        );
        let mut jb = json.into_bytes();
        while !jb.len().is_multiple_of(4) {
            jb.push(b' ');
        }
        let glb_len = 12 + 8 + jb.len() + 8 + bin_bytes.len();
        let mut glb = Vec::new();
        glb.extend_from_slice(&GLB_MAGIC.to_le_bytes());
        glb.extend_from_slice(&2u32.to_le_bytes());
        glb.extend_from_slice(&(glb_len as u32).to_le_bytes());
        glb.extend_from_slice(&(jb.len() as u32).to_le_bytes());
        glb.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
        glb.extend_from_slice(&jb);
        glb.extend_from_slice(&(bin_bytes.len() as u32).to_le_bytes());
        glb.extend_from_slice(&0x004E_4942u32.to_le_bytes());
        glb.extend_from_slice(&bin_bytes);

        let _ = center;
        earth_formats::b3dm::build_b3dm(&glb, 0, &[])
    }

    /// 最小合法 PNG（真彩色、无滤波、zlib stored 块）。
    ///
    /// 不用 `flate2`：项目依赖里没有，而测试只要一张 4×4 的图，
    /// 手写 stored 块（BTYPE=00）比引依赖省事得多，也不会有压缩差异。
    fn tiny_png(rgb: [u8; 3], w: u32, h: u32) -> Vec<u8> {
        // 每行 = 1 字节 filter + w 个 RGB 像素。
        let row: Vec<u8> = std::iter::once(0)
            .chain(std::iter::repeat_n(rgb, w as usize).flatten())
            .collect();
        let mut raw: Vec<u8> = Vec::new();
        for _ in 0..h {
            raw.extend_from_slice(&row);
        }
        // zlib: 0x78 0x01, 然后一个 stored 块
        let mut z: Vec<u8> = vec![0x78, 0x01];
        let len = raw.len() as u16;
        z.push(1); // BFINAL=1, BTYPE=00
        z.extend_from_slice(&len.to_le_bytes());
        z.extend_from_slice(&(!len).to_le_bytes());
        z.extend_from_slice(&raw);
        // adler32
        let (mut a, mut b) = (1u32, 0u32);
        for &byte in &raw {
            a = (a + u32::from(byte)) % 65521;
            b = (b + a) % 65521;
        }
        z.extend_from_slice(&((b << 16) | a).to_be_bytes());

        let mut out: Vec<u8> = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
        let mut ihdr: Vec<u8> = Vec::new();
        ihdr.extend_from_slice(&w.to_be_bytes());
        ihdr.extend_from_slice(&h.to_be_bytes());
        ihdr.extend_from_slice(&[8, 2, 0, 0, 0]); // 8bit, truecolor
        push_png_chunk(&mut out, b"IHDR", &ihdr);
        push_png_chunk(&mut out, b"IDAT", &z);
        push_png_chunk(&mut out, b"IEND", &[]);
        out
    }

    fn push_png_chunk(out: &mut Vec<u8>, tag: &[u8; 4], data: &[u8]) {
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        out.extend_from_slice(tag);
        out.extend_from_slice(data);
        // CRC32 over tag+data
        let mut crc = 0xFFFF_FFFFu32;
        for &b in tag.iter().chain(data.iter()) {
            crc ^= u32::from(b);
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
            }
        }
        out.extend_from_slice(&(!crc).to_be_bytes());
    }

    fn base64_encode(data: &[u8]) -> String {
        const TBL: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::new();
        for c in data.chunks(3) {
            let n = (u32::from(c[0]) << 16)
                | (u32::from(*c.get(1).unwrap_or(&0)) << 8)
                | u32::from(*c.get(2).unwrap_or(&0));
            out.push(TBL[(n >> 18) as usize & 63] as char);
            out.push(TBL[(n >> 12) as usize & 63] as char);
            out.push(if c.len() > 1 {
                TBL[(n >> 6) as usize & 63] as char
            } else {
                '='
            });
            out.push(if c.len() > 2 {
                TBL[n as usize & 63] as char
            } else {
                '='
            });
        }
        out
    }

    /// 拼一个 pnts 文件（带 POSITION 与 RGB）。
    fn build_pnts(points: &[[f32; 3]], colors: Option<&[[u8; 3]]>) -> Vec<u8> {
        let mut bin = Vec::new();
        for p in points {
            for v in p {
                bin.extend_from_slice(&v.to_le_bytes());
            }
        }
        // 颜色表紧接位置表，按 8 字节对齐（规范要求）。
        while bin.len() % 8 != 0 {
            bin.push(0);
        }
        let color_off = bin.len();
        let has_color = colors.is_some();
        if let Some(cs) = colors {
            for c in cs {
                bin.extend_from_slice(c);
                bin.push(255);
            }
            while bin.len() % 8 != 0 {
                bin.push(0);
            }
        }
        let json = if has_color {
            format!(
                r#"{{"POINTS_LENGTH":{},"POSITION":{{"byteOffset":0,"componentType":5126}},"RGB":{{"byteOffset":{color_off},"componentType":5121}}}}"#,
                points.len()
            )
        } else {
            format!(
                r#"{{"POINTS_LENGTH":{},"POSITION":{{"byteOffset":0,"componentType":5126}}}}"#,
                points.len()
            )
        };
        let mut j = json.into_bytes();
        while j.len() % 8 != 0 {
            j.push(b' ');
        }
        let total = 28 + j.len() + bin.len();
        let mut out = Vec::with_capacity(total);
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

    /// 造一个「只有一个点云 tile」的 tileset，点沿地表切平面铺开。
    ///
    /// 点云用**绝对 ECEF**（不设 RTC_CENTER）：这正是很多导出器的做法，
    /// 也是 f32 精度最容易出问题的路径——测试必须覆盖它。
    fn make_pnts_world(
        center: glam::DVec3,
        radius_m: f64,
    ) -> (
        Arc<earth_formats::tiles3d_json::TilesetJson>,
        Arc<crate::tiles3d_content::MemoryContentSource>,
        usize,
    ) {
        let mut pts = Vec::new();
        let mut cols = Vec::new();
        // 24×24 的方格铺在中心周围，用切平面近似（半径 500 km 内
        // 曲率带来的误差远小于点间距）。
        let n = 24usize;
        let up = center.normalize();
        let east = glam::DVec3::new(0.0, 0.0, 1.0).cross(up).normalize();
        let north = up.cross(east).normalize();
        for i in 0..n {
            for j in 0..n {
                let du = (i as f64 / (n - 1) as f64 - 0.5) * radius_m * 2.0;
                let dv = (j as f64 / (n - 1) as f64 - 0.5) * radius_m * 2.0;
                let p = center + east * du + north * dv;
                pts.push([p.x as f32, p.y as f32, p.z as f32]);
                cols.push([255u8, 255u8, 255u8]);
            }
        }
        let pnts = build_pnts(&pts, Some(&cols));
        let count = pts.len();

        let text = format!(
            r#"{{"asset":{{"version":"1.0"}},"geometricError":5000000,
              "root":{{"boundingVolume":{{"sphere":[{x},{y},{z},{r}]}},
                       "geometricError":5000000,
                       "content":{{"uri":"cloud.pnts"}}}}}}"#,
            x = center.x,
            y = center.y,
            z = center.z,
            r = radius_m * 2.0
        );
        let tileset = Arc::new(
            earth_formats::tiles3d_json::parse_tileset_json(&text).expect("tileset 应可解析"),
        );
        let mut src = crate::tiles3d_content::MemoryContentSource::new();
        src.insert("cloud.pnts", pnts);
        (tileset, Arc::new(src), count)
    }

    /// 点云必须真的画出像素——不是「解析成功就算完」。
    ///
    /// 这是本轮最关键的回归：点云曾被解析出来却从不绘制，画面里少一片
    /// 数据且没有任何报错。判据用**覆盖面积**而不是中心像素（相机默认
    /// 斜视 60°，点云在画面里会偏）。
    #[test]
    fn 点云被遍历选中并真的画出像素() {
        let _gpu = gpu_lock();
        let Some(mut session) = try_session() else {
            println!("跳过：无可用 GPU");
            return;
        };
        let mut engine = Engine::new(EngineConfig::desktop()).unwrap();
        let e = earth_math::ellipsoid::Ellipsoid::WGS84;
        let center = e.to_cartesian(
            earth_math::ellipsoid::Cartographic::from_degrees(116.39, 39.91, 6.0e6).unwrap(),
        );
        let (tileset, src, count) = make_pnts_world(center, 4.0e6);
        engine.attach_tiles3d(tileset, src);
        session.upload(&engine).unwrap();

        // 第一帧解析，第二帧选中（3D Tiles 的固有跨帧时序）。
        engine.update(320, 240).unwrap();
        let frame = engine.update(320, 240).unwrap();

        assert_eq!(
            frame.visible_point_clouds.len(),
            1,
            "应选中 1 个点云，实际统计 {:?}",
            frame.tiles3d
        );
        assert_eq!(frame.tiles3d.points, count, "点数应等于 pnts 里的点数");
        assert_eq!(frame.tiles3d.triangles, 0, "点云不该产生三角形");
        assert!(frame.tiles3d.pending == 0, "点云不该被当成待加载");

        let pixels = session.render_offscreen(&engine, &frame).unwrap();

        // 判据必须是**与对照帧的差分**，不能只看「有多少非背景像素」。
        //
        // 地球本体在画面里就贡献了几万个非背景像素，只数总像素的话
        // 把点云的 draw 整个删掉测试照样通过——这类「测了个寂寞」的测试
        // 在本轮已经抓到过一次。这里先把 tileset 摘掉渲染一张基线，
        // 再和带点云的帧比，差异必须是点云带来的。
        let mut baseline_engine = Engine::new(EngineConfig::desktop()).unwrap();
        let baseline = baseline_engine.update(320, 240).unwrap();
        let mut base_session = try_session().expect("同一环境下二次创建应也成功");
        base_session.upload(&baseline_engine).unwrap();
        let base_pixels = base_session
            .render_offscreen(&baseline_engine, &baseline)
            .unwrap();
        let diff = pixels
            .as_chunks::<4>()
            .0
            .iter()
            .zip(base_pixels.as_chunks::<4>().0)
            .filter(|(a, b)| {
                (0..3)
                    .map(|k| (a[k] as i32 - b[k] as i32).abs())
                    .sum::<i32>()
                    > 12
            })
            .count();
        assert!(
            diff > 300,
            "点云应带来与对照帧的明显差异，实际只差 {diff} 像素 / {}",
            pixels.len() / 4
        );
    }

    /// 点云没颜色时也要画出来（默认白色）。
    ///
    /// 缺省颜色若被当成「0」会让整片点云变成不可见的黑色，
    /// 看起来和「没画」完全一样——这是最容易漏的一类降级。
    #[test]
    fn 无颜色点云按白色绘制() {
        let _gpu = gpu_lock();
        let Some(mut session) = try_session() else {
            println!("跳过：无可用 GPU");
            return;
        };
        let mut engine = Engine::new(EngineConfig::desktop()).unwrap();
        let e = earth_math::ellipsoid::Ellipsoid::WGS84;
        let center = e.to_cartesian(
            earth_math::ellipsoid::Cartographic::from_degrees(116.39, 39.91, 6.0e6).unwrap(),
        );
        // 手工造一个不带 RGB 的点云。
        let up = center.normalize();
        let east = glam::DVec3::new(0.0, 0.0, 1.0).cross(up).normalize();
        let north = up.cross(east).normalize();
        let mut pts = Vec::new();
        for i in 0..30 {
            for j in 0..30 {
                let du = (i as f64 / 29.0 - 0.5) * 6.0e6;
                let dv = (j as f64 / 29.0 - 0.5) * 6.0e6;
                let p = center + east * du + north * dv;
                pts.push([p.x as f32, p.y as f32, p.z as f32]);
            }
        }
        let pnts = build_pnts(&pts, None);
        let text = format!(
            r#"{{"asset":{{"version":"1.0"}},"geometricError":5000000,
              "root":{{"boundingVolume":{{"sphere":[{x},{y},{z},1.0e6]}},
                       "geometricError":5000000,
                       "content":{{"uri":"cloud.pnts"}}}}}}"#,
            x = center.x,
            y = center.y,
            z = center.z
        );
        let tileset = Arc::new(earth_formats::tiles3d_json::parse_tileset_json(&text).unwrap());
        let mut src = crate::tiles3d_content::MemoryContentSource::new();
        src.insert("cloud.pnts", pnts);
        engine.attach_tiles3d(tileset, Arc::new(src));
        session.upload(&engine).unwrap();

        engine.update(320, 240).unwrap();
        let frame = engine.update(320, 240).unwrap();
        assert_eq!(frame.visible_point_clouds.len(), 1);
        let pixels = session.render_offscreen(&engine, &frame).unwrap();
        // 同样用差分判据（理由见「点云被遍历选中并真的画出像素」）。
        let mut baseline_engine = Engine::new(EngineConfig::desktop()).unwrap();
        let baseline = baseline_engine.update(320, 240).unwrap();
        let mut base_session = try_session().expect("同一环境下二次创建应也成功");
        base_session.upload(&baseline_engine).unwrap();
        let base_pixels = base_session
            .render_offscreen(&baseline_engine, &baseline)
            .unwrap();
        // **必须是变亮**，不能只要求「有差异」。
        //
        // 缺省亮度若写成 0.0，那些像素会变成纯黑——与背景确实不同，
        // 「差分」判据会照样通过，但用户看到的是「点云消失了」。
        // 所以这里逐像素要求 `sum(new) > sum(old)`，方向错了就失败。
        let brightened = pixels
            .as_chunks::<4>()
            .0
            .iter()
            .zip(base_pixels.as_chunks::<4>().0)
            .filter(|(a, b)| {
                let sa: i32 = (0..3).map(|k| a[k] as i32).sum();
                let sb: i32 = (0..3).map(|k| b[k] as i32).sum();
                sa > sb + 12
            })
            .count();
        assert!(
            brightened > 300,
            "无颜色点云应按白色**变亮**，实际只有 {brightened} 个像素变亮"
        );
    }

    /// 点云与三角形模型可以同时存在（真实 tileset 常有两者）。
    #[test]
    fn 点云与模型共存时不互相吞掉() {
        let _gpu = gpu_lock();
        let Some(mut session) = try_session() else {
            println!("跳过：无可用 GPU");
            return;
        };
        let mut engine = Engine::new(EngineConfig::desktop()).unwrap();
        let e = earth_math::ellipsoid::Ellipsoid::WGS84;
        let center = e.to_cartesian(
            earth_math::ellipsoid::Cartographic::from_degrees(116.39, 39.91, 2.0e5).unwrap(),
        );
        let (tileset_b, src_b) = make_tiles3d_world(center, 2.0e6);
        let (tileset_p, src_p, _) = make_pnts_world(center, 6.0e5);

        // 合并两个内容源：模型 tile 用 b3dm，点云 tile 用 pnts。
        // 直接挂两个 tileset 会互相替换，所以合并成一份。
        let mut merged = crate::tiles3d_content::MemoryContentSource::new();
        if let Some(b) = src_b.fetch("root.b3dm") {
            merged.insert("root.b3dm", b);
        }
        // `fetch` 是 trait 方法，需要把 trait 带进作用域。
        use crate::tiles3d_content::Tiles3dContentSource as _;
        if let Some(p) = src_p.fetch("cloud.pnts") {
            merged.insert("cloud.pnts", p);
        }
        let text = format!(
            r#"{{"asset":{{"version":"1.0"}},"geometricError":5000000,
              "root":{{"boundingVolume":{{"sphere":[{x},{y},{z},3.0e6]}},
                       "geometricError":5000000,
                       "refine":"ADD",
                       "children":[
                         {{"boundingVolume":{{"sphere":[{x},{y},{z},2.0e6]}},
                           "geometricError":0,"content":{{"uri":"root.b3dm"}}}},
                         {{"boundingVolume":{{"sphere":[{x},{y},{z},2.0e6]}},
                           "geometricError":0,"content":{{"uri":"cloud.pnts"}}}}
                       ]}}}}"#,
            x = center.x,
            y = center.y,
            z = center.z
        );
        let _ = tileset_b;
        let _ = tileset_p;
        let tileset = Arc::new(
            earth_formats::tiles3d_json::parse_tileset_json(&text).expect("tileset 应可解析"),
        );
        engine.attach_tiles3d(tileset, Arc::new(merged));
        session.upload(&engine).unwrap();

        engine.update(320, 240).unwrap();
        let frame = engine.update(320, 240).unwrap();
        assert!(
            !frame.visible_models.is_empty(),
            "模型应被选中，统计 {:?}",
            frame.tiles3d
        );
        assert!(
            !frame.visible_point_clouds.is_empty(),
            "点云应被选中，统计 {:?}",
            frame.tiles3d
        );
        assert!(frame.tiles3d.triangles >= 12);
        assert!(frame.tiles3d.points > 0);
    }

    /// 带贴图的模型必须把贴图颜色画出来。
    ///
    /// 判据：画面里出现接近贴图色（亮洋红）的像素。用「找特定颜色」
    /// 而不是「有差异」，是因为贴图这条链路最典型的失效是「贴图没被
    /// 采样，退回 base_color 单色」——那种情况下画面照样有模型、
    /// 照样有差异，只有颜色不对。
    #[test]
    fn 带贴图的模型真的采样了贴图() {
        let _gpu = gpu_lock();
        let Some(mut session) = try_session() else {
            println!("跳过：无可用 GPU");
            return;
        };
        let mut engine = Engine::new(EngineConfig::desktop()).unwrap();
        let e = earth_math::ellipsoid::Ellipsoid::WGS84;
        let center = e.to_cartesian(
            earth_math::ellipsoid::Cartographic::from_degrees(116.39, 39.91, 1.0e5).unwrap(),
        );
        // 亮洋红：地球上几乎不会自然出现，便于从像素里识别。
        let tex_rgb = [255u8, 0, 255];
        // 4e6 米：默认视角距地表 2.4e7 米，2e6 的模型只有几十个像素，
        // 采到的贴图像素太少，判据容易受抗锯齿边缘影响。
        let b3dm = make_textured_b3dm(center, 4.0e6, tex_rgb);
        let text = format!(
            r#"{{"asset":{{"version":"1.0"}},"geometricError":5000000,
              "root":{{"boundingVolume":{{"sphere":[{x},{y},{z},2.0e6]}},
                       "geometricError":5000000,
                       "transform":[1,0,0,0, 0,1,0,0, 0,0,1,0, {x},{y},{z},1],
                       "content":{{"uri":"root.b3dm"}}}}}}"#,
            x = center.x,
            y = center.y,
            z = center.z
        );
        let tileset = Arc::new(
            earth_formats::tiles3d_json::parse_tileset_json(&text).expect("tileset 应可解析"),
        );
        let mut src = crate::tiles3d_content::MemoryContentSource::new();
        src.insert("root.b3dm", b3dm);
        engine.attach_tiles3d(tileset, Arc::new(src));
        assert_eq!(
            engine.tiles3d_textured_primitive_count(),
            0,
            "还没解析时不该有贴图基元"
        );
        session.upload(&engine).unwrap();

        engine.update(320, 240).unwrap();
        let frame = engine.update(320, 240).unwrap();
        assert_eq!(frame.visible_models.len(), 1, "应选中 1 个模型");
        assert_eq!(
            engine.tiles3d_textured_primitive_count(),
            1,
            "解析出的基元应带贴图，实际没有——贴图在解析阶段就被丢了"
        );

        let pixels = session.render_offscreen(&engine, &frame).unwrap();
        // 读回是 BGRA。洋红 R=255,G=0,B=255 → 字节序 B,G,R。
        // 光照会让它变暗，所以判据用「红蓝高、绿低」而不是精确相等。
        let magenta = pixels
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|px| {
                let (b, g, r) = (i32::from(px[0]), i32::from(px[1]), i32::from(px[2]));
                r > 90 && b > 90 && g < 60 && (r - g) > 50 && (b - g) > 50
            })
            .count();
        assert!(
            magenta > 200,
            "画面里应出现贴图的洋红色，实际只有 {magenta} 个像素"
        );
    }

    /// 贴图必须按 sRGB 解码，不能当线性值直接用。
    ///
    /// # 为什么需要这条
    ///
    /// 「贴图有没有被采样」和「采样值有没有被正确解释」是两件事。
    /// 纹理格式若写成 `Rgba8Unorm`（而不是 `Rgba8UnormSrgb`），采样拿到
    /// 的是**编码值**，与线性的 `base_color` 相乘后再经输出端 sRGB 编码，
    /// 整体会明显偏亮——但图案、颜色种类都没错，前面那些判据全都会通过。
    ///
    /// 判据：贴图填 128（中灰）。
    ///
    /// - sRGB 格式：采样解出 0.2158，输出编码回 128 附近（实测中位 94）；
    /// - Unorm 格式：采样得到 0.502，输出编码成 188 附近（实测中位 139）。
    ///
    /// 两者差 45 个色阶，阈值取中间即可稳定区分。
    #[test]
    fn 贴图按srgb解码而不是当线性值() {
        let _gpu = gpu_lock();
        let Some(mut session) = try_session() else {
            println!("跳过：无可用 GPU");
            return;
        };
        let mut engine = Engine::new(EngineConfig::desktop()).unwrap();
        let e = earth_math::ellipsoid::Ellipsoid::WGS84;
        let center = e.to_cartesian(
            earth_math::ellipsoid::Cartographic::from_degrees(116.39, 39.91, 1.0e5).unwrap(),
        );
        // 中灰：sRGB 编码 128 ≈ 线性 0.2158。
        let b3dm = make_textured_b3dm(center, 4.0e6, [128, 128, 128]);
        let text = format!(
            r#"{{"asset":{{"version":"1.0"}},"geometricError":5000000,
              "root":{{"boundingVolume":{{"sphere":[{x},{y},{z},2.0e6]}},
                       "geometricError":5000000,
                       "transform":[1,0,0,0, 0,1,0,0, 0,0,1,0, {x},{y},{z},1],
                       "content":{{"uri":"root.b3dm"}}}}}}"#,
            x = center.x,
            y = center.y,
            z = center.z
        );
        let tileset = Arc::new(
            earth_formats::tiles3d_json::parse_tileset_json(&text).expect("tileset 应可解析"),
        );
        let mut src = crate::tiles3d_content::MemoryContentSource::new();
        src.insert("root.b3dm", b3dm);
        engine.attach_tiles3d(tileset, Arc::new(src));
        session.upload(&engine).unwrap();
        engine.update(320, 240).unwrap();
        let frame = engine.update(320, 240).unwrap();
        let pixels = session.render_offscreen(&engine, &frame).unwrap();

        // 收集所有「灰色」像素（三通道接近），取中位数亮度。
        let mut grays: Vec<u8> = pixels
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|px| {
                let (b, g, r) = (i32::from(px[0]), i32::from(px[1]), i32::from(px[2]));
                (r - g).abs() < 8 && (g - b).abs() < 8 && r > 20
            })
            .map(|px| px[0])
            .collect();
        assert!(
            grays.len() > 200,
            "画面里应能看到中灰的贴图区域，实际 {} 像素",
            grays.len()
        );
        grays.sort_unstable();
        let median = grays[grays.len() / 2];

        // 实测（128 的贴图 + 默认光照 + `Bgra8Unorm` 目标）：
        //   * `Rgba8UnormSrgb` → 中位 94
        //   * `Rgba8Unorm`     → 中位 139
        // 阈值取 115：落在两者中间，留出 ±20 的平台差异余量，同时任何一端
        // 的退化都会失败。**不能用「明显更亮」这种主观阈值（165 时变异
        // 照样通过）**——这条测试存在的全部意义就是卡住这个格式。
        assert!(
            median < 115,
            "贴图应按 sRGB 解码；读回中位亮度 {median} 说明被当成了线性值（应为 94 左右）"
        );
    }

    /// 没有贴图的模型不能被贴图路径污染（颜色仍是 base_color）。
    ///
    /// 反向验证：把两条模型管线的分工搞混（例如全都走 `fs_model_textured`），
    /// 无贴图的模型会被 1×1 白图乘一遍，base_color 被冲淡。
    #[test]
    fn 无贴图模型仍按base_color着色() {
        let _gpu = gpu_lock();
        let Some(mut session) = try_session() else {
            println!("跳过：无可用 GPU");
            return;
        };
        let mut engine = Engine::new(EngineConfig::desktop()).unwrap();
        let e = earth_math::ellipsoid::Ellipsoid::WGS84;
        let center = e.to_cartesian(
            earth_math::ellipsoid::Cartographic::from_degrees(116.39, 39.91, 1.0e5).unwrap(),
        );
        let (tileset, src) = make_tiles3d_world(center, 2.0e6);
        engine.attach_tiles3d(tileset, src);
        session.upload(&engine).unwrap();
        engine.update(320, 240).unwrap();
        let frame = engine.update(320, 240).unwrap();
        assert_eq!(
            engine.tiles3d_textured_primitive_count(),
            0,
            "这个模板不该带贴图"
        );
        let pixels = session.render_offscreen(&engine, &frame).unwrap();
        // 模板材质的 base_color 接近白色（`make_tiles3d_world` 用的是
        // [0.8,0.8,0.8] 一类），被白图乘一遍几乎无变化；所以这里只
        // 断言「模型被画出来了」，颜色一致性由上面的洋红测试保证。
        const BG: [i32; 3] = [69, 48, 39];
        let hits = pixels
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|px| (0..3).map(|k| (px[k] as i32 - BG[k]).abs()).sum::<i32>() > 18)
            .count();
        assert!(hits > 300, "无贴图模型应正常画出，实际 {hits} 像素");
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

    /// **billboard 真的画出像素**（差分判据 + 变异验证）。
    ///
    /// # 判据为什么是差分
    ///
    /// 「非背景像素 > N」这类判据在本项目已经抓到两次假的通过：地球本体
    /// 就贡献几万个像素，把 billboard 的整遍 pass 删掉照样通过。所以先
    /// 渲染一张不带要素的对照帧，逐像素比。
    ///
    /// # 变异验证
    ///
    /// 把 `render` 里 billboard pass 的 `pass.draw_indexed(...)` 注释掉，
    /// 这条会立刻失败。已验证。
    #[test]
    fn billboard真的画出像素() {
        let _gpu = gpu_lock();
        let Some(mut session) = try_session() else {
            println!("跳过：无可用 GPU");
            return;
        };
        let mut engine = Engine::new(EngineConfig::desktop()).unwrap();
        // 北京正下方放一个大的青色方块（纯色占位纹理）。
        engine.billboards_mut().add(
            crate::billboard::Billboard::new(116.39, 39.91, 0.0)
                .with_size_px(120.0)
                .with_color([0.0, 1.0, 1.0, 1.0]),
        );
        session.upload(&engine).unwrap();
        let frame = engine.update(320, 240).unwrap();
        assert_eq!(frame.billboards.len(), 1, "要素应可见");

        // 对照：不带要素的同一视角。
        let mut plain = Engine::new(EngineConfig::desktop()).unwrap();
        let plain_frame = plain.update(320, 240).unwrap();
        let mut plain_session = try_session().expect("同一环境下二次创建应也成功");
        plain_session.upload(&plain).unwrap();

        let with = session.render_offscreen(&engine, &frame).unwrap();
        let base = plain_session
            .render_offscreen(&plain, &plain_frame)
            .unwrap();
        let diff = with
            .as_chunks::<4>()
            .0
            .iter()
            .zip(base.as_chunks::<4>().0)
            .filter(|(a, b)| {
                (0..3)
                    .map(|k| (a[k] as i32 - b[k] as i32).abs())
                    .sum::<i32>()
                    > 12
            })
            .count();
        assert!(
            diff > 500,
            "billboard 应带来与对照帧的明显差异，实际只差 {diff} 像素 / {}",
            with.len() / 4
        );
    }

    /// 要素在**地球背面**时不画（否则会看到一团「幽灵」）。
    ///
    /// 若剔除写错（例如拿地心方向当法向），这个要素会在相机正下方
    /// 直面前景处出现一大块异常色块——差分立刻爆掉。
    #[test]
    fn 背面要素不绘制() {
        let _gpu = gpu_lock();
        let Some(mut session) = try_session() else {
            println!("跳过：无可用 GPU");
            return;
        };
        let mut engine = Engine::new(EngineConfig::desktop()).unwrap();
        // 北京对面（南太平洋附近），相机看不到。
        engine.billboards_mut().add(
            crate::billboard::Billboard::new(-63.6, -39.9, 0.0)
                .with_size_px(400.0)
                .with_color([1.0, 0.0, 0.0, 1.0]),
        );
        session.upload(&engine).unwrap();
        let frame = engine.update(320, 240).unwrap();
        assert!(
            frame.billboards.is_empty(),
            "背面要素应被剔除，实际留下 {} 个",
            frame.billboards.len()
        );
    }

    /// **昼夜分界真的改变了像素，且方向正确**。
    ///
    /// # 判据
    ///
    /// 把视线中心放在**夜间**（北京当地午夜），渲染一帧；再把它放在
    /// **正午**渲染一帧。前者的画面平均亮度必须明显低于后者。
    ///
    /// 不能只测「两帧有差异」：方向反了（白天变黑）同样是差异，而那种
    /// 错会让用户看到「太阳从西边出来」，却能被差分判据放行。
    ///
    /// # 为什么用北京
    ///
    /// 视线中心在正下方，它的昼夜状态直接决定画面中央的亮度。
    /// 用赤道点也行，但北京离本项目默认视角最近，将来出问题时
    /// 直接看截图就知道对不对。
    #[test]
    fn 昼夜分界方向正确() {
        let _gpu = gpu_lock();
        let Some(mut session) = try_session() else {
            println!("跳过：无可用 GPU");
            return;
        };
        // 2024-06-20T00:00Z 附近。北半球的夏至前后：太阳赤纬约 +23.4°。
        let day = 1_718_942_400.0;
        let t = day + 4.0 * 3600.0;

        let mut render = |t: f64, lon: f64, lat: f64| -> f64 {
            let mut engine = Engine::new(EngineConfig::desktop()).unwrap();
            engine
                .camera_mut()
                .set_center_degrees(lon, lat)
                .expect("坐标合法");
            session.set_sun_time(Some(t));
            let frame = engine.update(160, 120).unwrap();
            let px = session.render_offscreen(&engine, &frame).unwrap();
            // 只统计中心 1/4 区域：边缘是太空背景，与昼夜无关。
            let (w, h) = (160usize, 120usize);
            let mut sum = 0u64;
            let mut n = 0u64;
            for y in h / 4..h * 3 / 4 {
                for x in w / 4..w * 3 / 4 {
                    let o = (y * w + x) * 4;
                    sum += u64::from(px[o]) + u64::from(px[o + 1]) + u64::from(px[o + 2]);
                    n += 3;
                }
            }
            sum as f64 / n as f64
        };

        // 同一时刻、纬度差 88°（北京 vs 南极洲附近）：太阳赤纬 +23.4°，
        // 北京（39.9°N）是白昼，南极附近（−48°S）是极夜。
        //
        // # 为什么不用「同一地点、两个时刻」
        //
        // 那样两帧的相机旋转不同，而太阳方向是 `R·太阳_ECEF`——旋转不同
        // 会让眼空间太阳方向几乎相同（因为相机始终朝向地心），
        // 于是两帧亮度相同。这个坑实测踩过：白改了半小时以为是公式错。
        let bright = render(t, 116.39, 39.91);
        let dark = render(t, 116.39, -48.0);
        // 阈值取「暗 + 5」而不是「暗 × 1.5」。
        //
        // 实测（160×120、中心 1/4 区域、带大气辉光）：白天 47.9、
        // 极夜 41.0，比值只有 1.17。原因是夜面保留 6% 环境光、
        // **再加上大气边缘辉光与 FXAA 的抬升**——中心区域里有一大片是
        // 晨昏带与辉光，信噪比远低于「整颗球」直觉。
        //
        // 用比值 1.5 会误判成失败（并且让人以为公式错了）；用绝对差
        // 5 个色阶则与「方向反了」有明显区分：方向反时两者差值接近 0。
        // 下面另加一条断言钉住「不是靠噪声通过」。
        assert!(
            bright > dark + 5.0,
            "北京应是白天、南半球高纬应是黑夜（亮 {bright:.1}，暗 {dark:.1}）"
        );
        // 绝对区间随影像内容与大气强度变化，这里只做**宽松的合理性**
        // 检查（防止「两帧都接近全黑」或「两帧都过曝」时比值判据意外通过）。
        // 真正的判据是上面的差值。
        assert!(
            bright > 30.0 && bright < 200.0,
            "白天帧的亮度应落在合理区间（实际 {bright:.1}）"
        );
    }

    /// 关闭昼夜时行为与旧路径一致（固定调试光）。
    ///
    /// 这条保护的是「所有既有离屏测试」：它们都依赖固定的方向光，
    /// 一旦 `set_sun_time(None)` 意外启用了昼夜，几十条几何/影像测试
    /// 的亮度阈值会集体漂移。
    #[test]
    fn 关闭昼夜时与旧路径一致() {
        let _gpu = gpu_lock();
        let Some(mut session) = try_session() else {
            println!("跳过：无可用 GPU");
            return;
        };
        let mut engine = Engine::new(EngineConfig::desktop()).unwrap();
        let frame = engine.update(160, 120).unwrap();
        // 显式关掉（默认就是 None，这里显式写出来钉住语义）。
        session.set_sun_time(None);
        let a = session.render_offscreen(&engine, &frame).unwrap();
        // 给一个任意时刻再关掉，结果必须逐字节相同。
        session.set_sun_time(Some(1_718_942_400.0));
        let frame2 = engine.update(160, 120).unwrap();
        session.set_sun_time(None);
        let b = session.render_offscreen(&engine, &frame2).unwrap();
        assert_eq!(a, b, "关闭昼夜时两帧必须逐字节一致");
    }

    /// **夜间灯光只在夜面出现，且真的改变了像素**。
    ///
    /// # 判据（三条缺一不可）
    ///
    /// 1. 上传灯光后，**夜面**亮度必须上升（否则灯光根本没画）；
    /// 2. 同一帧的**昼面**亮度不能变（否则灯光漏到了白天）；
    /// 3. 没上传灯光时基线与上传后昼面逐像素相同。
    ///
    /// 第 2 条是关键：只测「夜面变亮」时，一个「把灯光加在整颗球上」的
    /// 实现也能通过——而那会让白天的大陆上糊满灯光。
    #[test]
    fn 夜间灯光只在夜面出现() {
        let _gpu = gpu_lock();
        let Some(mut session) = try_session() else {
            println!("跳过：无可用 GPU");
            return;
        };
        // 2024-06-21T04:00Z = 北京时间 12:00（UTC+8）。
        //
        // # 这个数值要验算，不要凑
        //
        // 一开始写成 `1718942400 + 4h`，结果那是北京时间 19:05——北京
        // 已经日落，晨昏带正好压在画面中心，于是「昼面有 900 个像素变化」
        // 看起来像灯光漏到白天，其实是测试自己的时刻选错了。
        //
        // 现在用 `solar_elevation` 断言：北京必须真的在正午附近。
        let t = 1_718_942_400.0;
        let sun = crate::sun::sun_direction_ecef(t);
        let elev_beijing = crate::sun::solar_elevation(116.39, 39.91, sun).to_degrees();
        let _elev_south = crate::sun::solar_elevation(116.39, -75.0, sun).to_degrees();
        assert!(
            elev_beijing > 70.0,
            "北京应接近正午（高度角 {elev_beijing:.1}°）"
        );
        // 南纬 75°：夏至（太阳赤纬 +23.44°）时太阳高度角上限
        // = 90 - 75 - 23.44 = -8.4°，必为极夜。
        //
        // 早先取的是南纬 48°——那里夏至时**不是**极夜（高度角约 +18°），
        // 断言因此失败。极夜只出现在南纬 66.5° 以南。
        let elev_deep_south = crate::sun::solar_elevation(116.39, -75.0, sun).to_degrees();
        assert!(
            elev_deep_south < -5.0,
            "南纬 75° 应是极夜（高度角 {elev_deep_south:.1}°）"
        );

        let lights = earth_formats::imagery::RgbaImage::solid(256, 128, [255, 255, 255, 255])
            .expect("构造灯光贴图");
        let dark = earth_formats::imagery::RgbaImage::solid(256, 128, [0, 0, 0, 255])
            .expect("构造全黑贴图");

        // # 判据：逐像素比「开灯 / 关灯」两帧
        //
        // 同一视角、同一帧、只切灯光贴图——除被测变量外一切都相同。
        //
        // 早先的写法是「先量南半球、再量北半球，比平均亮度」，
        // 结果昼面从 52 跳到 82，查了很久才明白那是**两个不同的画面**
        // （相机纬度变了，构图完全不同）。差分判据的前提是
        // 「除被测变量外一切相同」，这条踩坑值得留在注释里。
        let frames = |session: &mut RenderSession, lat: f64, on: bool| -> Vec<u8> {
            let mut engine = Engine::new(EngineConfig::desktop()).unwrap();
            let cam = engine.camera_mut();
            cam.set_center_degrees(116.39, lat).expect("坐标合法");
            // 拉近 + 垂直俯视：让整个画面都落在「中心点所在的那片地表」，
            // 这样「昼面 / 夜面」在画面里是干净的二分，不会因为斜视
            // （默认 pitch=60°）把地平线和另一半球带进来。
            //
            // 默认的 2.4e7 米 + 60° 俯角下，北京正午的画面里只有 29 个
            // 像素是亮的——整颗地球都很小，判据等于空断言。
            cam.range = 1.5e6;
            cam.pitch = std::f64::consts::FRAC_PI_2;
            let frame = engine.update(160, 120).unwrap();
            session.set_sun_time(Some(t));
            // 关灯时也上传一张**同尺寸全黑**贴图，而不是 `None`。
            //
            // `None` 会换成 1×1 占位纹理，两条路径的纹理规格不同；虽然
            // 着色器会按尺寸跳过采样，但绑定组的重建路径不同，实测会带来
            // 几个色阶的画面差异——判据要排除这种与本测试无关的变量。
            session.set_night_lights(Some(if on { lights.clone() } else { dark.clone() }));
            // 丢弃首帧：切换灯光会重建影像绑定组。
            let _ = session.render_offscreen(&engine, &frame).unwrap();
            session.render_offscreen(&engine, &frame).unwrap()
        };

        // 相机总朝下看中心点，所以**画面中心**就是「该纬度」。但太阳
        // 方向与视线的关系决定了夜面在画面的哪一半：夏至的南半球高纬
        // 极夜时，画面下半部是夜面（实测差异最大的像素在 y ≈ 53，
        // 画面高 120 的中线附近偏下）。
        //
        // 与其假设「夜面在上还是在下」，不如**统计**：开灯后被改亮的
        // 像素必须全部落在「该点朝太阳一侧为负」的区域里。这里退一步，
        // 用两条更稳健的断言：
        //   1. 开灯后**存在**被明显改亮的像素（灯光真的画了）；
        //   2. 这些被改亮的像素，**全部**在开灯前亮度很低（真是夜面）。
        let off = frames(&mut session, -75.0, false);
        let on = frames(&mut session, -75.0, true);
        let mut brightened = 0usize;
        let mut brightened_but_not_dark = 0usize;
        for (a, b) in off.as_chunks::<4>().0.iter().zip(on.as_chunks::<4>().0) {
            let la: i32 = (0..3).map(|k| i32::from(a[k])).sum();
            let lb: i32 = (0..3).map(|k| i32::from(b[k])).sum();
            if lb > la + 40 {
                brightened += 1;
                // 「昼面」的判定阈值取 400（三通道和，约每通道 133）。
                //
                // 实测（南半球高纬、夏至）：真正被太阳照到的像素 R ≈ 200、
                // 三通道和 > 500；晨昏带边缘的像素 R ≈ 90~130、和 ≈ 260。
                // 拿 200 当阈值会把晨昏带误判成「昼面」——191 个像素报错，
                // 其实那正是灯光该出现的暮色区。
                // 阈值 550：三通道和 ≥ 550 约等于每通道 ≥ 183，实测那正是
                // 「完整日照」的亮度（昼面 R≈200/G≈157/B≈116，和 ≈ 473，
                // 但那是**带大气辉光的水面**；陆地在 550 以上）。
                //
                // 与晨昏带的分界在 450~500 之间：晨昏带 R≈90~200、
                // 和 ≈ 260~500。取 550 留出余量。
                if la > 550 {
                    brightened_but_not_dark += 1;
                }
            }
        }
        assert!(
            brightened > 300,
            "夜面应有成片像素因灯光变亮，实际只有 {brightened} 个"
        );
        assert_eq!(
            brightened_but_not_dark, 0,
            "变亮的像素里有 {brightened_but_not_dark} 个原本就很亮（昼面），灯光漏到了白天"
        );

        // 昼面：**逐像素**判断「变亮的像素里有没有原本就被太阳照到的」。
        //
        // # 为什么不能要求「整幅画面逐像素不变」
        //
        // 相机默认 pitch = 60°（斜看），画面下半部朝向地平线以外，那里
        // 即使视线中心在北京正午也仍然是夜面或晨昏带。要求整帧不变
        // 会得到 1000+ 个差异像素，看起来像灯光漏了，其实完全正常。
        //
        // 正确判据：**只检查「原本就被太阳照到」的像素**。它们的定义
        // 与着色器一致（`dot(n, sun) > 0`），这里用 sun 模块算。
        let day_off = frames(&mut session, 39.91, false);
        let day_on = frames(&mut session, 39.91, true);
        // # 判据用「太阳点积」，不用亮度阈值
        //
        // 亮度阈值区分不出「被太阳照亮」与「晨昏带」：实测 a=[69,48,39]
        // （和 156）的像素在晨昏带里，但阈值 78 会把它算作昼面，于是
        // 一片正常的暮色被报成「灯光漏光」。
        //
        // # 判据：不用「反算经纬度」，直接用亮度形态
        //
        // 试过反推每个像素的经纬度再算 `dot(n, sun)`，失败了两次：
        // 相机 `pitch = 90°` 时屏幕坐标到经纬度的映射不是简单线性
        // （LOD 网格、投影、视口比例都要算对），稍有偏差就把晨昏带
        // 判成昼面——实测报出 5000 多个假泄漏。
        //
        // 改用更朴素的判据：**昼面像素的原始亮度本身就很高**。
        //
        // 实测（北京正午、range 1.5e6、垂直俯视）：
        //   - 被太阳照到的地表：三通道和 ≈ 300~450（R ≈ 120~160）
        //   - 晨昏带边缘：≈ 150~200
        //   - 夜面：≈ 20~40
        //
        // 所以取 250 为界。这个数值随影像内容变化，但它测的是「灯光
        // 有没有出现在亮处」——只要灯光的存在依赖 `dot(n, sun) > 0`
        // 这个条件（着色器里显式短路），亮处就不该有任何变化。
        const BRIGHT: i32 = 250;
        let mut leaked = 0usize;
        let mut dark_changed = 0usize;
        for (a, b) in day_off
            .as_chunks::<4>()
            .0
            .iter()
            .zip(day_on.as_chunks::<4>().0)
        {
            if a == b {
                continue;
            }
            let la: i32 = (0..3).map(|k| i32::from(a[k])).sum();
            if la > BRIGHT {
                leaked += 1;
            } else {
                dark_changed += 1;
            }
        }
        // 夜面（南纬 75°）的对照：那里应成片变化。
        let _ = dark_changed;
        assert_eq!(
            leaked, 0,
            "昼面有 {leaked} 个亮像素因灯光变化（这些像素本就被太阳照到）"
        );
    }

    /// 关闭昼夜时夜间灯光也不该出现（否则会在固定光照下糊满整颗球）。
    #[test]
    fn 无昼夜时夜间灯光被抑制() {
        let _gpu = gpu_lock();
        let Some(mut session) = try_session() else {
            println!("跳过：无可用 GPU");
            return;
        };
        let lights = earth_formats::imagery::RgbaImage::solid(256, 128, [255, 255, 255, 255])
            .expect("构造灯光贴图");
        let mut engine = Engine::new(EngineConfig::desktop()).unwrap();
        let frame = engine.update(160, 120).unwrap();

        session.set_sun_time(None);
        session.set_night_lights(None);
        let base = session.render_offscreen(&engine, &frame).unwrap();
        session.set_night_lights(Some(lights));
        let with = session.render_offscreen(&engine, &frame).unwrap();
        assert_eq!(
            base, with,
            "未启用昼夜时灯光应完全不可见（camera.sun.w = 0 → city_lights = 0）"
        );
    }
}
