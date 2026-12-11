//! # earth-streaming
//!
//! 流式资源调度：**瓦片坐标、优先级、预算、取消、缓存**。
//!
//! # 边界
//!
//! 这一层**纯 CPU**：不碰 GPU、不碰网络、不碰线程、不碰窗口。
//! 它只回答三个问题：现在该发哪些请求、哪些该取消、数据放在哪。
//! 真正发 HTTP 请求、在 worker 线程解码、把纹理解码结果上传显存，
//! 分别属于 `earth-platform` 与 `earth-formats` / `earth-renderer`。
//!
//! 这个边界带来两个实际好处：
//!
//! 1. **CI 可测**：无需显卡、无需网络，调度逻辑就能被完整覆盖。
//! 2. **可替换执行器**：桌面用 tokio 线程池、Web 用 `fetch` Promise，
//!    调度器本身一行都不用改。
//!
//! # 模块
//!
//! | 模块 | 职责 |
//! |---|---|
//! | [`tile`] | 瓦片坐标、两种剖分方案、经纬度 ↔ 瓦片、XYZ 行号翻转 |
//! | [`priority`] | Cesium 的屏幕空间误差公式与两级请求优先级 |
//! | [`request`] | 请求状态机、优先级队列、惰性删除、批量取消 |
//! | [`budget`] | 内存 / 并发 / 排队三重上限 |
//! | [`cache`] | 按字节计容量的 LRU 缓存 |
//! | [`scheduler`] | 把上面串成一帧内可驱动的状态机 |
//! | [`lod`] | 四叉树 LOD 选择：按 SSE 递归细化 + 背面剔除，产出本帧可见瓦片 |
//! | [`tiles3d`] | 3D Tiles 树遍历：包围体 / ADD·REPLACE 细化 / skip LOD / 缓存预算 |
//!
//! # 一帧
//!
//! ```text
//! select_tiles(相机, 阈值) → 可见瓦片集
//!   → begin_frame → request(可见瓦片) → cancel_not_in(可见集)
//!   → tick() 得到本帧要发起的请求 → complete(id, bytes) 写缓存
//! ```
//!
//! # 与 CesiumJS 1.146 对齐的行为
//!
//! - SSE 公式 `geometricError · viewportHeight / (distance · 2·tan(fov/2))`。
//! - `GeographicTilingScheme` 的 level 0 是 2×1，`WebMercatorTilingScheme` 是 1×1。
//! - 瓦片 y 从南向北；XYZ 服务的 y 翻转只在 [`tile::TileId::xyz_y`] 发生。
//! - 父瓦片（避免空洞）优先于普通细化请求。
//!
//! # 安全性
//!
//! 全 crate 继承 `unsafe_code = "deny"`，**没有任何 `unsafe`**。
//! 所有公开接口都是安全的：队列用 `BinaryHeap` + `HashMap`，缓存用
//! `BTreeSet` 维护 LRU 顺序，边界全部显式返回 [`StreamingError`] 而不是
//! 用 `unwrap` 或裸索引。非有限浮点（NaN / ∞）在进入排序前就被拒绝，
//! 避免「队列顺序静默错乱」这类不会崩溃但画面全错的问题。

pub mod budget;
pub mod cache;
pub mod imagery;
pub mod lod;
pub mod priority;
pub mod request;
pub mod scheduler;
pub mod tile;
pub mod tiles3d;

pub use budget::{BudgetSnapshot, ResourceBudget};
pub use cache::{CacheStats, InsertOutcome, LruCache};
pub use imagery::{
    ARCGIS_WORLD_IMAGERY_ATTRIBUTION, ARCGIS_WORLD_IMAGERY_TEMPLATE, GeoExtent, ImageryProvider,
    TileRange, UrlTemplateImageryProvider, arcgis_world_imagery, lonlat_to_mercator_uv,
    mercator_tile_range, zoom_for_geographic_level,
};
pub use lod::{LodSelection, LodView, MAX_VISITED_NODES, select_tiles};
pub use priority::{RequestPriority, screen_space_error};
pub use request::{Request, RequestId, RequestQueue, RequestState, RequestStats};
pub use scheduler::{Completion, Scheduler, SchedulerStats};
pub use tile::{MAX_LEVEL, TileId, TileRect, TilingScheme, WEB_MERCATOR_MAX_LATITUDE, tile_at};
pub use tiles3d::{
    BoundingSphere, BoundingVolume, CESIUM_DEFAULT_BASE_SCREEN_SPACE_ERROR,
    CESIUM_DEFAULT_CACHE_BYTES, CESIUM_DEFAULT_DYNAMIC_SSE_DENSITY,
    CESIUM_DEFAULT_DYNAMIC_SSE_FACTOR, CESIUM_DEFAULT_DYNAMIC_SSE_HEIGHT_FALLOFF,
    CESIUM_DEFAULT_MAXIMUM_CACHE_OVERFLOW_BYTES, CESIUM_DEFAULT_MAXIMUM_SCREEN_SPACE_ERROR,
    CESIUM_DEFAULT_SKIP_LEVELS, CESIUM_DEFAULT_SKIP_SCREEN_SPACE_ERROR_FACTOR, MAX_TRAVERSAL_NODES,
    Refine, Tile3D, Tileset3D, TraversalConfig, TraversalSelection, TraversalView,
    dynamic_sse_adjustment, memory_adjusted_sse, select_tiles_3d,
};

use earth_core::EarthError;
use thiserror::Error;

/// 流式调度层错误。
#[derive(Debug, Error)]
pub enum StreamingError {
    /// 层级超过 [`MAX_LEVEL`]。
    #[error("瓦片层级 {level} 超过上限 {max}")]
    LevelTooHigh {
        /// 请求的层级。
        level: u32,
        /// 上限。
        max: u32,
    },

    /// 瓦片坐标越出该层合法范围。
    #[error("瓦片 {what} 坐标 {value} 越界，该层上限 {limit}")]
    TileOutOfRange {
        /// 坐标轴名称。
        what: &'static str,
        /// 实际值。
        value: u32,
        /// 该层行列总数。
        limit: u64,
    },

    /// 经纬度不是有限数。
    #[error("经纬度非有限数：lon={lon}, lat={lat}")]
    NonFiniteCoordinate {
        /// 经度。
        lon: f64,
        /// 纬度。
        lat: f64,
    },

    /// SSE 输入不合法（负误差、零视口、非法视场、NaN）。
    #[error("SSE 输入非法：ge={geometric_error}, d={distance}, h={viewport_height}, fov={fov_y}")]
    InvalidSseInput {
        /// 几何误差。
        geometric_error: f64,
        /// 距离。
        distance: f64,
        /// 视口高度。
        viewport_height: u32,
        /// 垂直视场角。
        fov_y: f64,
    },

    /// 预算上限为零。
    #[error("预算上限必须非零：bytes={max_bytes}, in_flight={max_in_flight}, queued={max_queued}")]
    InvalidBudget {
        /// 字节上限。
        max_bytes: u64,
        /// 并发上限。
        max_in_flight: usize,
        /// 排队上限。
        max_queued: usize,
    },

    /// 超出某项预算。
    #[error("资源预算超限：{what} 需要 {needed}，上限 {limit}")]
    BudgetExceeded {
        /// 资源种类。
        what: &'static str,
        /// 需求量。
        needed: u64,
        /// 上限。
        limit: u64,
    },

    /// 队列为空却尝试派发。
    #[error("队列为空，无法派发")]
    EmptyQueue,

    /// 并发额度已满（正常调度状态，不是错误）。
    #[error("并发请求数已达上限 {limit}")]
    InFlightSaturated {
        /// 并发上限。
        limit: usize,
    },

    /// 字节计数溢出。
    #[error("字节计数溢出")]
    ByteCounterOverflow,

    /// 同一资源已有活动请求。
    #[error("资源已有活动请求，拒绝重复入队")]
    DuplicateRequest,

    /// 请求 id 不存在。
    #[error("未知请求 id：{0}")]
    UnknownRequest(u64),

    /// 非法状态转换。
    #[error("非法请求状态转换：{from} → {to}")]
    InvalidTransition {
        /// 原状态。
        from: &'static str,
        /// 目标状态。
        to: &'static str,
    },

    /// 缓存容量为零。
    #[error("缓存容量必须非零")]
    ZeroCacheCapacity,

    /// 单个条目大于整个缓存容量。
    #[error("条目 {bytes} 字节超过缓存总容量 {capacity} 字节")]
    EntryTooLarge {
        /// 条目大小。
        bytes: u64,
        /// 缓存容量。
        capacity: u64,
    },

    /// LOD 遍历的输入参数非法（非有限数、零向量、层级区间倒置等）。
    #[error("LOD 输入非法：{0}")]
    InvalidLodInput(String),

    /// LOD 遍历访问的节点数超过硬上限。
    #[error("LOD 遍历访问 {visited} 个节点，超过上限 {limit}")]
    LodNodeBudgetExceeded {
        /// 实际访问数。
        visited: usize,
        /// 上限。
        limit: usize,
    },

    /// 3D Tiles 树 / 包围体 / 遍历参数非法。
    #[error("3D Tiles 输入非法：{0}")]
    InvalidTiles3dInput(String),

    /// 3D Tiles 遍历访问的节点数或选中数超过硬上限。
    #[error("3D Tiles 遍历访问 {visited} 个节点，超过上限 {limit}")]
    Tiles3dNodeBudgetExceeded {
        /// 实际访问数。
        visited: usize,
        /// 上限。
        limit: usize,
    },

    /// 影像 URL 模板非法（未知占位符、缺少必要占位符、层级越界等）。
    #[error("影像 URL 模板非法：{0}")]
    InvalidImageryTemplate(String),

    /// 影像经纬度范围非法（非有限数、区间倒置、超出球面范围等）。
    #[error("影像经纬度范围非法：{0}")]
    InvalidImageryExtent(String),
}

impl From<StreamingError> for EarthError {
    fn from(value: StreamingError) -> Self {
        let message = value.to_string();
        match value {
            StreamingError::BudgetExceeded {
                what: _,
                needed,
                limit,
            } => Self::Budget {
                what: "流式资源",
                needed,
                limit,
            },
            StreamingError::ByteCounterOverflow => Self::Budget {
                what: "流式资源",
                needed: u64::MAX,
                limit: u64::MAX,
            },
            StreamingError::NonFiniteCoordinate { .. }
            | StreamingError::TileOutOfRange { .. }
            | StreamingError::LevelTooHigh { .. } => Self::Coordinate(message),
            _ => Self::Fetch {
                reason: message,
                url: String::new(),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn 预算错误映射到跨层错误类别() {
        let e: EarthError = StreamingError::BudgetExceeded {
            what: "缓存字节数",
            needed: 200,
            limit: 100,
        }
        .into();
        assert!(matches!(e, EarthError::Budget { needed: 200, .. }));
        assert!(e.to_string().contains("流式资源"));
    }

    #[test]
    fn 坐标错误映射到坐标类别() {
        let e: EarthError = StreamingError::NonFiniteCoordinate {
            lon: f64::NAN,
            lat: 0.0,
        }
        .into();
        assert!(matches!(e, EarthError::Coordinate(_)));
    }

    #[test]
    fn 所有错误都能显示() {
        let all = [
            StreamingError::LevelTooHigh { level: 30, max: 24 },
            StreamingError::TileOutOfRange {
                what: "x",
                value: 9,
                limit: 8,
            },
            StreamingError::InvalidSseInput {
                geometric_error: -1.0,
                distance: 1.0,
                viewport_height: 100,
                fov_y: 1.0,
            },
            StreamingError::InvalidBudget {
                max_bytes: 0,
                max_in_flight: 1,
                max_queued: 1,
            },
            StreamingError::EmptyQueue,
            StreamingError::InFlightSaturated { limit: 6 },
            StreamingError::ByteCounterOverflow,
            StreamingError::DuplicateRequest,
            StreamingError::UnknownRequest(7),
            StreamingError::InvalidTransition {
                from: "queued",
                to: "Ready",
            },
            StreamingError::ZeroCacheCapacity,
            StreamingError::EntryTooLarge {
                bytes: 200,
                capacity: 100,
            },
            StreamingError::InvalidLodInput("零向量".into()),
            StreamingError::LodNodeBudgetExceeded {
                visited: 100_001,
                limit: 100_000,
            },
            StreamingError::InvalidTiles3dInput("空树".into()),
            StreamingError::Tiles3dNodeBudgetExceeded {
                visited: 100_001,
                limit: 100_000,
            },
        ];
        for e in &all {
            assert!(!e.to_string().is_empty());
        }
    }
}
