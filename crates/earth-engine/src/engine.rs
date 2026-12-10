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

use std::collections::HashSet;

use earth_core::Diagnostic;
use earth_formats::{
    Mesh,
    imagery::{RgbaImage, procedural_world_map},
    sphere,
};
use earth_math::bounds::BoundingSphere;
use earth_math::relative::RelativeTransform;
use earth_renderer::{CommandGraph, PipelineId, ResourceId};
use earth_scene::record::{RecordConfig, record_commands};
use earth_scene::{Model, Node, cull::cull_tree, node::GeometryHandle};
use earth_streaming::{
    RequestPriority, ResourceBudget, Scheduler, TileId, TilingScheme, screen_space_error, tile_at,
};
use glam::{DMat4, DVec3};

use crate::{
    EngineError, config::EngineConfig, frame::FrameState, frame::FrameStats, orbit::OrbitCamera,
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
    record_config: RecordConfig,
    frame: u64,
    diagnostics: Vec<Diagnostic>,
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

        Ok(Self {
            config,
            camera: OrbitCamera::beijing_overview(),
            scene,
            mesh,
            imagery,
            scheduler: Scheduler::new(budget),
            record_config,
            frame: 0,
            diagnostics,
        })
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

    /// 程序化地球网格（只读，`RenderSession` 上传时用）。
    pub fn mesh(&self) -> &Mesh {
        &self.mesh
    }

    /// 当前地球影像（只读）。`RenderSession::upload` 会把它上传到 GPU。
    pub fn imagery(&self) -> &RgbaImage {
        &self.imagery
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

        self.scheduler.begin_frame();
        let dispatched = self.scheduler.tick().len();

        let stats = FrameStats {
            visible_models: cull.len(),
            visited_nodes: cull.visited,
            culled_nodes: cull.culled,
            lod_skipped: cull.lod_skipped,
            draw_commands: commands.len(),
            dispatched_requests: dispatched,
        };

        Ok(FrameState {
            frame: self.frame,
            viewport: (width, height),
            camera,
            projection,
            relative,
            commands,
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
}
