//! # earth-engine
//!
//! 引擎装配层：**对外稳定的 API**。
//!
//! # 定位
//!
//! 下面各层各自可测，但用户不该手动拼 `Camera` + `generate_ellipsoid` +
//! `Node::group_with` + `cull_tree` + `record_commands`。本层把这些约定
//! 封进门面里，只暴露两件事：
//!
//! - [`Engine`]：纯 CPU，给视口尺寸还你一帧 [`FrameState`]。
//! - [`RenderSession`]：持有 GPU 设备，把这一帧画到任意 `TextureView`。
//!
//! ```text
//! OrbitCamera → Engine::update → FrameState
//!                                  ├─ projection: P（只含 P！）
//!                                  ├─ relative:   R·A / R·(O−C)
//!                                  ├─ commands:   已排序 CommandGraph
//!                                  └─ stats
//!                          ↓
//!              RenderSession::render_to_view / render_offscreen
//! ```
//!
//! # 为什么 Engine 与 RenderSession 要分开
//!
//! 1. **可测**：引擎的全部逻辑能在无显卡的 CI 里跑，GPU 路径单独用
//!    「有设备才跑」的集成测试覆盖。
//! 2. **跨平台**：Web / 桌面 / Android 只是不同的 `TextureView` 来源，
//!    引擎一行不改。
//! 3. **无 unsafe**：窗口侧用 `Arc<Window>` 交给 `Instance::create_surface`，
//!    wgpu 的 Surface 会持有该 `Arc`，得到 `'static` 生命周期，
//!    不需要 `create_surface_unsafe`。
//!
//! # 模块
//!
//! | 模块 | 职责 |
//! |---|---|
//! | [`config`] | 引擎配置与构造期完整校验 |
//! | [`orbit`] | 轨道相机（heading / pitch / range），Cesium fov 语义 |
//! | [`frame`] | 一帧的不可变输出 |
//! | [`engine`] | 装配场景树、剔除、录制、四叉树 LOD 与流式调度 |
//! | [`tiles`] | 瓦片网格缓存：按可见集增量生成 / 裁剪，边界逐位无缝 |
//! | [`online_tiles`] | 在线影像瓦片：Mercator→Geographic 重投影、请求计划、数据源 trait |
//! | [`terrain`] | 逐瓦片 `TerrainProvider`、`childTileMask` 上采样、地形射线拾取 |
//! | [`session`] | GPU 设备、网格上传、离屏/窗口绘制 |
//!
//! # 快速使用
//!
//! ```no_run
//! # fn main() -> Result<(), earth_engine::EngineError> {
//! use earth_engine::{Engine, EngineConfig, RenderSession};
//!
//! let mut engine = Engine::new(EngineConfig::desktop())?;
//! let mut session = RenderSession::new(engine.config(), 800, 600)?;
//! session.upload(&engine)?;
//!
//! let frame = engine.update(800, 600)?;
//! // 窗口模式：session.render_to_view(&frame, &surface_texture_view)?;
//! // 离屏模式：let bgra = session.render_offscreen(&engine, &frame)?;
//! # let _ = (&mut session, frame);
//! # Ok(())
//! # }
//! ```
//!
//! # 安全性
//!
//! 全 crate 继承 `unsafe_code = "deny"`，**零 `unsafe`**。
//! 所有公开接口都是安全的：错误通过 [`EngineError`] 显式返回，
//! 相机退化（正上方视角）用 up 回退处理，避免 NaN 矩阵静默污染画面。

pub mod billboard;
pub mod config;
pub mod dem_terrain;
pub mod engine;
pub mod frame;
pub mod online_tiles;
pub mod orbit;
pub mod session;
pub mod sun;
pub mod terrain;
pub mod tiles;
pub mod tiles3d_content;

pub use billboard::{Billboard, BillboardCollection, BillboardInstance};
pub use config::{EngineConfig, TileLodConfig};
pub use engine::Engine;
pub use frame::{FrameState, FrameStats, PickResult};
pub use online_tiles::{
    MAX_MOSAIC_TILES, Mosaic, MosaicTile, TileDataSource, extent_from_rect,
    reproject_to_geographic, tile_fetch_plan,
};
pub use orbit::{MAX_PAN_LATITUDE, MAX_PITCH, MIN_PITCH, OrbitCamera};
pub use session::RenderSession;
pub use sun::{day_factor, solar_elevation, sun_direction_ecef};
pub use terrain::{
    EllipsoidTerrainProvider, ProceduralTerrainProvider, TerrainProvider, TerrainTile,
    estimated_level_zero_geometric_error, ray_mesh_intersection,
};
pub use tiles::{TileMeshCache, geographic_rect};

use earth_formats::FormatError;
use earth_math::MathError;
use earth_renderer::RenderError;
use earth_scene::SceneError;
use earth_streaming::StreamingError;
use thiserror::Error;

/// 引擎层错误。
///
/// 用 `#[from]` 把下层错误挂进来，调用方可以只 match 一个 `EngineError`，
/// 也可以 `?` 透传到更上层。每个下层错误都保留了自己的上下文
/// （哪个文件、哪次 GPU 初始化阶段、哪个资源键）。
#[derive(Debug, Error)]
pub enum EngineError {
    /// 配置非法。
    #[error("引擎配置非法：{0}")]
    InvalidConfig(String),

    /// 几何生成失败。
    #[error("几何生成失败：{0}")]
    Geometry(#[from] FormatError),

    /// 数学计算失败（相机、投影、相对变换）。
    #[error("数学计算失败：{0}")]
    Math(#[from] MathError),

    /// 场景树错误。
    #[error("场景错误：{0}")]
    Scene(#[from] SceneError),

    /// GPU 渲染错误。
    #[error("渲染错误：{0}")]
    Render(#[from] RenderError),

    /// 流式调度错误。
    #[error("流式调度错误：{0}")]
    Streaming(#[from] StreamingError),

    /// 视口尺寸为零。
    #[error("视口尺寸为零：{0}×{1}")]
    ZeroViewport(u32, u32),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn 下层错误可透传() {
        let e: EngineError = StreamingError::DuplicateRequest.into();
        assert!(matches!(e, EngineError::Streaming(_)));
        assert!(e.to_string().contains("流式调度"));

        let e: EngineError = MathError::ZeroViewport.into();
        assert!(matches!(e, EngineError::Math(_)));
    }

    #[test]
    fn 零视口错误带尺寸() {
        let e = EngineError::ZeroViewport(0, 600);
        assert_eq!(e.to_string(), "视口尺寸为零：0×600");
    }

    #[test]
    fn 配置错误可读() {
        let e = EngineError::InvalidConfig("颜色越界".into());
        assert!(e.to_string().contains("颜色越界"));
    }
}
