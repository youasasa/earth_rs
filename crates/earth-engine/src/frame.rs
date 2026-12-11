//! 一帧的不可变输出。
//!
//! # 为什么 `FrameState` 是「快照」而不是「可变上下文」
//!
//! 引擎每帧产出一个 [`FrameState`]，之后渲染循环只读它。
//! 这样同一帧可以被离屏渲染、窗口渲染、拾取 pass 同时消费，
//! 不会出现「谁先改了相机，后一个看到的是新值」这类时序 bug。
//!
//! 更重要的是：它让 engine 与窗口解耦。`earth-platform` 只要拿到
//! `FrameState` 就能画，`engine` 完全不需要知道 Surface 的存在。

use earth_formats::atlas::AtlasRegion;
use earth_math::camera::Camera;
use earth_math::ellipsoid::Cartographic;
use earth_math::relative::RelativeTransform;
use earth_renderer::CommandGraph;
use earth_streaming::TileId;
use glam::DVec3;

/// 一帧的统计。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FrameStats {
    /// 可见模型数。
    pub visible_models: usize,
    /// 遍历过的节点数。
    pub visited_nodes: usize,
    /// 被剔除的节点数。
    pub culled_nodes: usize,
    /// LOD 跳过的节点数。
    pub lod_skipped: usize,
    /// 最终绘制命令数。
    pub draw_commands: usize,
    /// 本帧派发的流式请求数。
    pub dispatched_requests: usize,
    /// 本帧 LOD 选出的可见瓦片数（关闭分块 LOD 时为 0）。
    pub visible_tiles: usize,
    /// 本帧实际提交给 GPU 的几何段数（= draw call 数）。
    ///
    /// 关闭分块 LOD 时为 1；启用时等于可见瓦片数（每瓦片一次绘制）。
    pub tile_draws: usize,
    /// 可见瓦片中最深的层级（关闭分块 LOD 时为 0）。
    pub lod_max_level: u32,
    /// 本帧新生成的瓦片网格数（缓存命中时为 0）。
    pub tiles_generated: u64,
    /// 本帧由在线影像数据源新交付的瓦片数。
    ///
    /// 只有首次把某瓦片的高清影像装配进图集时才计 1；后续帧复用
    /// 调度器缓存里的字节，不再计数。
    pub online_tiles_delivered: usize,
    /// 本帧图集脏区域数（也就是增量上传的纹理矩形数）。
    pub dirty_atlas_regions: usize,
}

impl FrameStats {
    /// 剔除比例 `[0, 1]`。
    pub fn cull_ratio(&self) -> f64 {
        if self.visited_nodes == 0 {
            return 0.0;
        }
        self.culled_nodes as f64 / self.visited_nodes as f64
    }
}

/// 一帧的完整输出。
#[derive(Debug)]
pub struct FrameState {
    /// 帧号（从 1 开始）。
    pub frame: u64,
    /// 视口宽高（像素）。
    pub viewport: (u32, u32),
    /// 本帧相机（f64 ECEF）。
    pub camera: Camera,
    /// Reverse-Z 投影矩阵（f32，可直接上传 GPU）。**只含 P，不含 V**。
    pub projection: [[f32; 4]; 4],
    /// 相机相对变换（世界 → 眼空间），GPU 用它做 `R·A·p + R·(O−C)`。
    pub relative: RelativeTransform,
    /// 已排序的命令图。
    pub commands: CommandGraph,
    /// 本帧 LOD 选出的可见瓦片（按 `TileId` 排序）。
    ///
    /// `RenderSession` 用它从 `TileMeshCache` 取出对应网格；
    /// 关闭分块 LOD 时为空，会话走单网格路径。
    pub visible_tiles: Vec<TileId>,
    /// 本帧图集内容发生变化的像素矩形（含 gutter）。
    ///
    /// `Engine` 产出帧时把累积的脏 slot 一次性排空到这里，
    /// `RenderSession` 只对这几个矩形发 `write_texture`，而不是整张
    /// 19 MB 图集重传。静态帧为空，零纹理上传。
    pub dirty_atlas_regions: Vec<AtlasRegion>,
    /// 统计。
    pub stats: FrameStats,
}

/// 一次拾取的结果，合并 Cesium 的两条通道。
///
/// - GPU ID pass（`Scene.pick` 口径）回答「点中了哪段几何 / 哪个瓦片」；
/// - 屏幕射线 × WGS84 椭球（`Globe.pick` / `Camera.pickEllipsoid` 口径）
///   回答「点中的经纬度与 ECEF 坐标」。
///
/// 后者用解析椭球求交，**不含地形高程**：即使 GPU 命中的是有起伏的
/// 地形瓦片，`height` 仍是 0。这与 Cesium 的 `Camera.pickEllipsoid`
/// 语义一致；真实地形拾取需要射线与高程网格求交，属后续工作。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PickResult {
    /// GPU 返回的拾取 ID（从 1 开始）。恒非 0：0 表示未命中，用 `None` 表达。
    pub pick_id: u32,
    /// 命中的瓦片；单网格 / 未启用分块 LOD 时为 `None`。
    pub tile: Option<TileId>,
    /// 射线与椭球面的交点（ECEF，米）。
    pub position: Option<DVec3>,
    /// 交点对应的经纬度与高度（弧度 / 米）。
    pub cartographic: Option<Cartographic>,
}

impl PickResult {
    /// 经度（度）。
    pub fn longitude_degrees(&self) -> Option<f64> {
        self.cartographic.map(|c| c.longitude.to_degrees())
    }

    /// 纬度（度）。
    pub fn latitude_degrees(&self) -> Option<f64> {
        self.cartographic.map(|c| c.latitude.to_degrees())
    }

    /// 可读摘要，用于自检与调试输出。
    pub fn summary(&self) -> String {
        let lon = self
            .longitude_degrees()
            .map(|v| format!("{v:.4}°"))
            .unwrap_or_else(|| "—".into());
        let lat = self
            .latitude_degrees()
            .map(|v| format!("{v:.4}°"))
            .unwrap_or_else(|| "—".into());
        let tile = self
            .tile
            .map(|t| format!("{:?}", t))
            .unwrap_or_else(|| "整球网格".into());
        format!(
            "ID {} | 瓦片 {} | 经度 {} / 纬度 {}",
            self.pick_id, tile, lon, lat
        )
    }
}

impl FrameState {
    /// 是否没有任何绘制命令。
    pub fn is_empty(&self) -> bool {
        self.commands.is_empty()
    }

    /// 绘制命令总数。
    pub fn draw_command_count(&self) -> usize {
        self.commands.len()
    }

    /// 可读摘要，用于自检输出与性能面板。
    pub fn summary(&self) -> String {
        format!(
            "帧 {} | {}×{} | 可见 {} / 遍历 {} / 剔除 {} | 命令 {} | 派发请求 {} | 瓦片 {} (L{}, 绘制 {}, 新生成 {}) | 在线瓦片 {} / 脏区 {}",
            self.frame,
            self.viewport.0,
            self.viewport.1,
            self.stats.visible_models,
            self.stats.visited_nodes,
            self.stats.culled_nodes,
            self.draw_command_count(),
            self.stats.dispatched_requests,
            self.stats.visible_tiles,
            self.stats.lod_max_level,
            self.stats.tile_draws,
            self.stats.tiles_generated,
            self.stats.online_tiles_delivered,
            self.stats.dirty_atlas_regions,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn 剔除比例在空帧为零() {
        assert_eq!(FrameStats::default().cull_ratio(), 0.0);
        let s = FrameStats {
            visited_nodes: 10,
            culled_nodes: 7,
            ..Default::default()
        };
        assert!((s.cull_ratio() - 0.7).abs() < 1e-12);
    }

    #[test]
    fn 空帧判定与摘要() {
        let state = FrameState {
            frame: 1,
            viewport: (800, 600),
            camera: earth_math::camera::Camera::look_at(
                glam::DVec3::new(0.0, 0.0, 2.0e7),
                glam::DVec3::ZERO,
                glam::DVec3::Y,
                1.0,
                800,
                600,
            )
            .unwrap(),
            projection: [[0.0; 4]; 4],
            relative: RelativeTransform::IDENTITY,
            commands: CommandGraph::new(),
            visible_tiles: vec![],
            dirty_atlas_regions: vec![],
            stats: FrameStats::default(),
        };
        assert!(state.is_empty());
        assert!(state.visible_tiles.is_empty());
        assert_eq!(state.draw_command_count(), 0);
        assert!(state.summary().contains("800×600"));
    }

    #[test]
    fn 瓦片统计进入摘要() {
        let s = FrameStats {
            visible_tiles: 26,
            tile_draws: 26,
            lod_max_level: 3,
            tiles_generated: 12,
            ..Default::default()
        };
        assert_eq!(s.visible_tiles, 26);
        let state = FrameState {
            frame: 2,
            viewport: (800, 600),
            camera: earth_math::camera::Camera::look_at(
                glam::DVec3::new(0.0, 0.0, 2.0e7),
                glam::DVec3::ZERO,
                glam::DVec3::Y,
                1.0,
                800,
                600,
            )
            .unwrap(),
            projection: [[0.0; 4]; 4],
            relative: RelativeTransform::IDENTITY,
            commands: CommandGraph::new(),
            visible_tiles: vec![],
            dirty_atlas_regions: vec![],
            stats: s,
        };
        let text = state.summary();
        assert!(text.contains("瓦片 26"));
        assert!(text.contains("L3"));
        assert!(text.contains("新生成 12"));
    }
}
