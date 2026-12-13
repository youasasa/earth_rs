//! `geo-sdk` — 门面层。
//!
//! 对应 rocky：`Context.h`、`rocky.h`。
//!
//! # 职责
//!
//! **唯一把下层拼起来的地方。** 相机、图层、LOD 遍历、渲染提交在这一层
//! 汇合。下层 crate 互不认识，只认识 `geo-core`。
//!
//! # 当前状态
//!
//! 只搭了骨架。`Engine::update` 的调度顺序在 `v2-architecture.md` 里定义：
//!
//! 1. 按相机算本帧瓦片集（`geo-tiles::traverse`）
//! 2. 把缺的数据发成请求（`geo-layer::ImageLayer::request`）
//! 3. 上传已到的数据（由 app 喂进来）
//! 4. 提交渲染（`geo-render` 产出的网格 + 着色器）
//!
//! 顺序不能换：② 必须在 ① 之后，否则会按上一帧的可见集发请求，
//! 相机快速移动时请求大量已经出画的瓦片。

#![deny(missing_docs)]

use geo_core::{Ellipsoid, Profile, TileKey};
use geo_tiles::{CameraView, FramePlan, LodConfig, TileStatus, traverse};

/// 引擎配置。
#[derive(Debug, Clone)]
pub struct EngineConfig {
    /// 剖分方式。
    pub profile: Profile,
    /// LOD 参数。
    pub lod: LodConfig,
}

impl Default for EngineConfig {
    fn default() -> Self {
        let profile = Profile::Geographic;
        Self {
            profile,
            lod: LodConfig {
                profile,
                max_level: 20,
                min_level: 0,
                max_sse: 2.0,
                max_tiles: 256,
            },
        }
    }
}

/// 瓦片数据状态查询（由 app 提供：一张 `HashMap` 或纹理数组）。
pub trait TileStore: TileStatus {
    /// 已就绪的瓦片数（诊断用）。
    fn ready_count(&self) -> usize;
}

/// 引擎。
///
/// 只做**编排**，不持有 GPU 资源——那些在 app 层。
pub struct Engine {
    cfg: EngineConfig,
    last_plan: FramePlan,
}

impl Engine {
    /// 新建。
    pub fn new(cfg: EngineConfig) -> Self {
        Self {
            cfg,
            last_plan: FramePlan {
                visible: Vec::new(),
                requests: Vec::new(),
            },
        }
    }

    /// 当前配置。
    pub fn config(&self) -> &EngineConfig {
        &self.cfg
    }

    /// 上一帧的瓦片计划（诊断/渲染用）。
    pub fn last_plan(&self) -> &FramePlan {
        &self.last_plan
    }

    /// 推进一帧：算瓦片集 + 待请求列表。
    ///
    /// 返回本帧计划。**这是唯一需要每帧调用的方法**，其余都是查询。
    pub fn update(&mut self, view: &CameraView, store: &impl TileStore) -> &FramePlan {
        self.last_plan = traverse(view, &self.cfg.lod, store);
        &self.last_plan
    }

    /// 把经纬度 + 高度换算成 `CameraView`（俯视）。
    ///
    /// 便捷方法，避免每个 app 各写一遍。符号约定与 `Ellipsoid::to_ecef` 一致。
    pub fn top_down_view(
        lon_deg: f64,
        lat_deg: f64,
        height_m: f64,
        fov_y_rad: f64,
        viewport: (u32, u32),
    ) -> CameraView {
        let e = Ellipsoid::WGS84;
        let lon = lon_deg.to_radians();
        let lat = lat_deg.to_radians();
        CameraView {
            eye_ecef: e.to_ecef(lon, lat, height_m),
            // 俯视：视线指向该经纬度的地表点。不要用 `eye - up*height`
            // 去算——那在椭球上不等于地表点（法线不指向地心）。
            target_ecef: e.to_ecef(lon, lat, 0.0),
            fov_y: fov_y_rad,
            viewport,
        }
    }

    /// 某块瓦片是否在当前可见集里。
    ///
    /// `visible` 已按深度排序（深层在前），所以**不能**用二分查找——
    /// 那个顺序对 `TileKey` 的 `Ord`（层浅在前）不成立。线性扫描即可：
    /// 可见集通常几十张。
    pub fn is_visible(&self, key: TileKey) -> bool {
        self.last_plan.visible.contains(&key)
    }
}

/// 引擎层错误。
#[derive(Debug, thiserror::Error)]
pub enum SdkError {
    /// 配置非法。
    #[error("配置非法：{0}")]
    InvalidConfig(String),
}
