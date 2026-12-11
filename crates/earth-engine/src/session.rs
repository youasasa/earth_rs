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
use earth_renderer::{GlobeRenderer, OffscreenTarget, RenderContext};
use earth_streaming::TileId;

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
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
