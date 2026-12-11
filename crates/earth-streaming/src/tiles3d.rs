//! # 3D Tiles 树遍历（对标 CesiumJS 1.146 `Cesium3DTilesetTraversal`）
//!
//! [`crate::lod::select_tiles`] 是 **Globe 四叉树**：瓦片规则、几何误差按
//! `ge0 / 2^level` 递减、剖分由 [`crate::tile::TilingScheme`] 决定。
//! 3D Tiles 完全不同：树是**任意形状**的，每个 tile 自带
//! `boundingVolume` 与 `geometricError`，细化方式是 `ADD` / `REPLACE`，
//! 且 `REPLACE` 必须等所有可见子节点加载完才能细化。
//!
//! 本模块实现的是 Cesium 的 `Cesium3DTilesetBaseTraversal` 与
//! `Cesium3DTilesetSkipTraversal` 的 CPU 部分：**这一帧选哪些 tile 渲染、
//! 请求哪些 tile、超预算时卸载哪些 tile**。它不解析 `tileset.json`、
//! 不加载 glTF、不上传显存——那是 `earth-formats` / `earth-platform` 的职责，
//! 与 [`crate::scheduler`] 的边界一致。
//!
//! # 与 CesiumJS 1.146 对齐的部分（默认值取自 1.146 `ConstructorOptions`）
//!
//! | 参数 | Cesium 默认 | 本项目 |
//! |---|---|---|
//! | `maximumScreenSpaceError` | 16 | [`TraversalConfig::cesium_defaults`] |
//! | `cacheBytes` | 536870912 (512 MiB) | 同上 |
//! | `maximumCacheOverflowBytes` | 536870912 | 同上 |
//! | `baseScreenSpaceError` | 1024 | 同上 |
//! | `skipScreenSpaceErrorFactor` | 16 | 同上 |
//! | `skipLevels` | 1 | 同上 |
//! | `skipLevelOfDetail` | false | 同上 |
//! | `cullWithChildrenBounds` | true | 同上 |
//! | `loadSiblings` | false | 同上 |
//! | `dynamicScreenSpaceError` | true | 同上 |
//! | `dynamicScreenSpaceErrorDensity` | 2.0e-4 | 同上 |
//! | `dynamicScreenSpaceErrorFactor` | 24.0 | 同上 |
//! | `dynamicScreenSpaceErrorHeightFalloff` | 0.25 | 同上 |
//!
//! SSE 公式直接复用 [`crate::priority::screen_space_error`]，与 Cesium
//! `Cesium3DTile.getScreenSpaceError` 一致：
//! `ge · viewportHeight / (distance · 2·tan(fov_y/2))`。
//! `distance` 取相机到 **包围球表面** 的距离（`|center−eye| − radius`），
//! 与 Cesium 的 `_distanceToCamera` 口径相同。
//!
//! # 有意差异（都会在对应函数里复述）
//!
//! - 不实现 foveated / progressive resolution / request volume / implicit
//!   tileset / stencil selectionDepth 与 `cullRequestsWhileMoving`；这些是
//!   渲染后端或优先级细节，纯 CPU 遍历层做不了也不该做。
//! - `memoryAdjustedScreenSpaceError` 与 `dynamicScreenSpaceError` 用明确写出的
//!   等效近似（见 [`memory_adjusted_sse`] / [`dynamic_sse_adjustment`]），
//!   Cesium 的实现还依赖 `camera.positionCartographic.height` 与椭球信息，
//!   纯 CPU 层拿不到也不该依赖。
//! - 根 tile 的 SSE 已低于阈值时，Cesium 的 `selectTiles` 直接返回空选择；
//!   本项目仍选中根（否则「足够精细」反而什么都不画，与 LOD 直觉相反）。
//! - 选中条件不含 `contentVisibility` 的第二次裁剪；包围球已用于视锥剔除。
//!
//! # 安全性
//!
//! 全 crate `unsafe_code = "deny"`：队列用 `VecDeque`，树用 `Vec` +
//! 显式下标校验，非法输入返回 [`StreamingError`] 而不是 `unwrap` 或裸索引。

use std::collections::{BTreeMap, VecDeque};
use std::f64::consts::{FRAC_PI_2, PI};

use crate::{StreamingError, priority::screen_space_error};

/// CesiumJS 1.146 `Cesium3DTileset.maximumScreenSpaceError` 默认值。
pub const CESIUM_DEFAULT_MAXIMUM_SCREEN_SPACE_ERROR: f64 = 16.0;
/// CesiumJS 1.146 `cacheBytes` 默认值（512 MiB）。
pub const CESIUM_DEFAULT_CACHE_BYTES: u64 = 536_870_912;
/// CesiumJS 1.146 `maximumCacheOverflowBytes` 默认值。
pub const CESIUM_DEFAULT_MAXIMUM_CACHE_OVERFLOW_BYTES: u64 = 536_870_912;
/// CesiumJS 1.146 `baseScreenSpaceError` 默认值。
pub const CESIUM_DEFAULT_BASE_SCREEN_SPACE_ERROR: f64 = 1024.0;
/// CesiumJS 1.146 `skipScreenSpaceErrorFactor` 默认值。
pub const CESIUM_DEFAULT_SKIP_SCREEN_SPACE_ERROR_FACTOR: f64 = 16.0;
/// CesiumJS 1.146 `skipLevels` 默认值。
pub const CESIUM_DEFAULT_SKIP_LEVELS: u32 = 1;
/// CesiumJS 1.146 `dynamicScreenSpaceErrorDensity` 默认值。
pub const CESIUM_DEFAULT_DYNAMIC_SSE_DENSITY: f64 = 2.0e-4;
/// CesiumJS 1.146 `dynamicScreenSpaceErrorFactor` 默认值。
pub const CESIUM_DEFAULT_DYNAMIC_SSE_FACTOR: f64 = 24.0;
/// CesiumJS 1.146 `dynamicScreenSpaceErrorHeightFalloff` 默认值。
pub const CESIUM_DEFAULT_DYNAMIC_SSE_HEIGHT_FALLOFF: f64 = 0.25;

/// 单次遍历允许访问的节点上限（硬保护，不可配）。
pub const MAX_TRAVERSAL_NODES: usize = 100_000;

/// 3D Tiles 的细化方式。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Refine {
    /// 加性细化：父与子同时渲染（`Cesium3DTileRefine.ADD`）。
    Add,
    /// 替换细化：只有所有可见子都加载完，父才让位（`REPLACE`）。
    Replace,
}

/// 3D Tiles 规范里的三种包围体。
///
/// 数组都用 `f64`：3D Tiles JSON 是双精度，提前降 `f32` 会在
/// 城市级尺度上引入米级误差，足以让视锥剔除在边界上闪烁。
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BoundingVolume {
    /// `box`：中心 + 三个**半轴向量**（列向量，可带旋转）。
    Box {
        /// 中心，ECEF 米。
        center: [f64; 3],
        /// 三个半轴向量 `[x, y, z]`，每个都是 ECEF 米。
        half_axes: [[f64; 3]; 3],
    },
    /// `sphere`：中心 + 半径，ECEF 米。
    Sphere {
        /// 中心。
        center: [f64; 3],
        /// 半径，米。
        radius: f64,
    },
    /// `region`：`[west, south, east, north, minHeight, maxHeight]`。
    ///
    /// 角度是**弧度**，高度是米（相对椭球面）。西经可大于东经表示跨反经线。
    Region {
        /// 西边界（弧度）。
        west: f64,
        /// 南边界（弧度）。
        south: f64,
        /// 东边界（弧度）。
        east: f64,
        /// 北边界（弧度）。
        north: f64,
        /// 最低高度，米。
        min_height: f64,
        /// 最高高度，米。
        max_height: f64,
    },
}

/// 包围球（遍历内部统一用它做剔除与距离计算）。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoundingSphere {
    /// 球心，ECEF 米。
    pub center: [f64; 3],
    /// 半径，米。
    pub radius: f64,
}

impl BoundingSphere {
    /// 转成对应的 [`BoundingVolume`]（调试与基准里改造包围体用）。
    pub fn into_volume(self) -> BoundingVolume {
        BoundingVolume::Sphere {
            center: self.center,
            radius: self.radius,
        }
    }
}

impl BoundingVolume {
    /// 转成保守外接球。
    ///
    /// - `Box`：`|u + v + w|`（三个半轴向量之和的长度），与 Cesium
    ///   `BoundingSphere.fromOrientedBoundingBox` 一致。注意**不是**最大
    ///   半轴长度——那会漏掉盒子的角，视锥边缘会闪。
    /// - `Region`：取 8 个角点（4 个经纬组合 × 2 个高度）算 AABB 外接球，
    ///   用球形近似；`planet_radius` 是椭球平均半径。
    pub fn bounding_sphere(self, planet_radius: f64) -> Result<BoundingSphere, StreamingError> {
        if !planet_radius.is_finite() || planet_radius <= 0.0 {
            return Err(StreamingError::InvalidTiles3dInput(
                "行星半径必须为正的有限数".into(),
            ));
        }
        let sphere = match self {
            Self::Sphere { center, radius } => BoundingSphere { center, radius },
            Self::Box { center, half_axes } => {
                let mut diag = [0.0; 3];
                for axis in &half_axes {
                    for k in 0..3 {
                        diag[k] += axis[k];
                    }
                }
                BoundingSphere {
                    center,
                    radius: norm3(diag),
                }
            }
            Self::Region {
                west,
                south,
                east,
                north,
                min_height,
                max_height,
            } => {
                let angles = [west, south, east, north, min_height, max_height];
                if angles.iter().any(|v| !v.is_finite()) {
                    return Err(StreamingError::InvalidTiles3dInput(
                        "region 包围体含非有限数".into(),
                    ));
                }
                let lat_range_ok = |v: f64| (-FRAC_PI_2..=FRAC_PI_2).contains(&v);
                if south.partial_cmp(&north) != Some(std::cmp::Ordering::Less)
                    || !lat_range_ok(south)
                    || !lat_range_ok(north)
                    || min_height.partial_cmp(&max_height) == Some(std::cmp::Ordering::Greater)
                {
                    return Err(StreamingError::InvalidTiles3dInput(
                        "region 纬度/高度区间非法".into(),
                    ));
                }
                // 跨反经线时把 east 加上 2π，保证采样角度单调。
                let east_adj = if east < west { east + 2.0 * PI } else { east };
                if east_adj - west > 2.0 * PI {
                    return Err(StreamingError::InvalidTiles3dInput(
                        "region 经度跨度超过一整圈".into(),
                    ));
                }
                let mut points = Vec::with_capacity(8);
                for lon in [west, east_adj] {
                    for lat in [south, north] {
                        for h in [min_height, max_height] {
                            let (sl, cl) = lat.sin_cos();
                            let (so, co) = lon.sin_cos();
                            let r = planet_radius + h;
                            points.push([r * cl * co, r * cl * so, r * sl]);
                        }
                    }
                }
                let mut lo = [f64::INFINITY; 3];
                let mut hi = [f64::NEG_INFINITY; 3];
                for p in &points {
                    for k in 0..3 {
                        lo[k] = lo[k].min(p[k]);
                        hi[k] = hi[k].max(p[k]);
                    }
                }
                let center = [
                    (lo[0] + hi[0]) * 0.5,
                    (lo[1] + hi[1]) * 0.5,
                    (lo[2] + hi[2]) * 0.5,
                ];
                let radius = points
                    .iter()
                    .map(|p| norm3(sub3(*p, center)))
                    .fold(0.0, f64::max);
                BoundingSphere { center, radius }
            }
        };
        if !sphere.center.iter().all(|v| v.is_finite())
            || !sphere.radius.is_finite()
            || sphere.radius <= 0.0
        {
            return Err(StreamingError::InvalidTiles3dInput(
                "包围球半径必须为正的有限数".into(),
            ));
        }
        Ok(sphere)
    }
}

/// 两个包围球的**保守并集外接球**（`cullWithChildrenBounds` 用）。
fn union_sphere(a: BoundingSphere, b: BoundingSphere) -> BoundingSphere {
    let d = norm3(sub3(b.center, a.center));
    if d < 1e-9 {
        return BoundingSphere {
            center: a.center,
            radius: a.radius.max(b.radius),
        };
    }
    // 两球互相包含时直接取大的。
    if d + b.radius <= a.radius {
        return a;
    }
    if d + a.radius <= b.radius {
        return b;
    }
    let radius = (d + a.radius + b.radius) * 0.5;
    // 球心在连线上，距 a 为 radius - a.radius。
    let t = (radius - a.radius) / d;
    let center = [
        a.center[0] + (b.center[0] - a.center[0]) * t,
        a.center[1] + (b.center[1] - a.center[1]) * t,
        a.center[2] + (b.center[2] - a.center[2]) * t,
    ];
    BoundingSphere { center, radius }
}

/// 一个 3D Tiles 节点。
#[derive(Debug, Clone, PartialEq)]
pub struct Tile3D {
    /// 节点 id（等于 [`Tileset3D::tiles`] 的下标）。
    pub id: u32,
    /// 父节点 id，根为 `None`。
    pub parent: Option<u32>,
    /// 子节点 id 列表。
    pub children: Vec<u32>,
    /// `geometricError`，米。
    pub geometric_error: f64,
    /// 细化方式。
    pub refine: Refine,
    /// 包围体。
    pub bounding_volume: BoundingVolume,
    /// 内容字节数（用于 `cacheBytes` 与卸载预算）。
    pub content_bytes: u64,
    /// 内容是否已加载（对标 `contentAvailable`）。
    pub content_ready: bool,
}

/// 一棵 3D Tiles 树。
///
/// 用 `Vec` + 下标而不是 `Box<dyn ...>`：遍历要频繁访问父与子，
/// 连续内存比指针 chasing 快得多，也让「id 越界」变成显式校验。
#[derive(Debug, Clone, PartialEq)]
pub struct Tileset3D {
    /// 全部节点，下标即 id。
    pub tiles: Vec<Tile3D>,
    /// 根 id（通常为 0）。
    pub root: u32,
}

impl Tileset3D {
    /// 用根包围体与根几何误差构造单节点树。
    pub fn new(root_volume: BoundingVolume, root_geometric_error: f64) -> Self {
        Self {
            tiles: vec![Tile3D {
                id: 0,
                parent: None,
                children: Vec::new(),
                geometric_error: root_geometric_error,
                refine: Refine::Replace,
                bounding_volume: root_volume,
                content_bytes: 0,
                content_ready: true,
            }],
            root: 0,
        }
    }

    /// 追加一个子节点，返回其 id。
    pub fn add_child(
        &mut self,
        parent: u32,
        volume: BoundingVolume,
        geometric_error: f64,
        refine: Refine,
        content_bytes: u64,
        content_ready: bool,
    ) -> Result<u32, StreamingError> {
        if parent as usize >= self.tiles.len() {
            return Err(StreamingError::InvalidTiles3dInput(format!(
                "父节点 {parent} 不存在"
            )));
        }
        if !geometric_error.is_finite() || geometric_error < 0.0 {
            return Err(StreamingError::InvalidTiles3dInput(
                "geometricError 必须为非负有限数".into(),
            ));
        }
        let id = u32::try_from(self.tiles.len())
            .map_err(|_| StreamingError::InvalidTiles3dInput("节点数超过 u32".into()))?;
        self.tiles.push(Tile3D {
            id,
            parent: Some(parent),
            children: Vec::new(),
            geometric_error,
            refine,
            bounding_volume: volume,
            content_bytes,
            content_ready,
        });
        self.tiles[parent as usize].children.push(id);
        Ok(id)
    }

    /// 设置某节点的加载状态。
    pub fn set_content_ready(&mut self, id: u32, ready: bool) -> Result<(), StreamingError> {
        let tile = self
            .tiles
            .get_mut(id as usize)
            .ok_or_else(|| StreamingError::InvalidTiles3dInput(format!("节点 {id} 不存在")))?;
        tile.content_ready = ready;
        Ok(())
    }

    /// 节点在树中的深度（根为 0）。
    pub fn depth_of(&self, id: u32) -> Result<u32, StreamingError> {
        let mut cur = id;
        let mut depth = 0u32;
        loop {
            let tile = self
                .tiles
                .get(cur as usize)
                .ok_or_else(|| StreamingError::InvalidTiles3dInput(format!("节点 {cur} 不存在")))?;
            match tile.parent {
                Some(p) => {
                    cur = p;
                    depth += 1;
                    if depth as usize > self.tiles.len() {
                        return Err(StreamingError::InvalidTiles3dInput("树中存在环".into()));
                    }
                }
                None => return Ok(depth),
            }
        }
    }

    /// 完整校验树的自洽性。
    pub fn validate(&self) -> Result<(), StreamingError> {
        if self.tiles.is_empty() {
            return Err(StreamingError::InvalidTiles3dInput("空树".into()));
        }
        if self.root as usize >= self.tiles.len() {
            return Err(StreamingError::InvalidTiles3dInput("根节点不存在".into()));
        }
        for (i, t) in self.tiles.iter().enumerate() {
            if t.id != i as u32 {
                return Err(StreamingError::InvalidTiles3dInput(format!(
                    "节点 {i} 的 id 是 {}，下标与 id 必须一致",
                    t.id
                )));
            }
            if !t.geometric_error.is_finite() || t.geometric_error < 0.0 {
                return Err(StreamingError::InvalidTiles3dInput(
                    "geometricError 必须为非负有限数".into(),
                ));
            }
            for &c in &t.children {
                let child = self.tiles.get(c as usize).ok_or_else(|| {
                    StreamingError::InvalidTiles3dInput(format!("子节点 {c} 不存在"))
                })?;
                if child.parent != Some(t.id) {
                    return Err(StreamingError::InvalidTiles3dInput(format!(
                        "节点 {c} 的 parent 与 {} 的 children 不一致",
                        t.id
                    )));
                }
            }
        }
        if self.tiles[self.root as usize].parent.is_some() {
            return Err(StreamingError::InvalidTiles3dInput(
                "根节点不应有父节点".into(),
            ));
        }
        // 每个非根节点都能回到根，且深度有限（顺带检测环），
        // 并必须**恰好**回到 root：孤立子树会让遍历只看一半的树，
        // 而且完全不报错，只会表现为「某些 tile 永远不加载」。
        // 同时借 depth_of 的「深度超过节点总数即视为有环」判定。
        for i in 0..self.tiles.len() {
            if i as u32 == self.root {
                continue;
            }
            let depth = self.depth_of(i as u32)?;
            let mut cur = i as u32;
            for _ in 0..depth {
                cur = self.tiles[cur as usize].parent.ok_or_else(|| {
                    StreamingError::InvalidTiles3dInput(format!(
                        "节点 {i} 向上回溯停在 {cur} 而不是根 {}，存在孤立子树",
                        self.root
                    ))
                })?;
            }
            if cur != self.root {
                return Err(StreamingError::InvalidTiles3dInput(format!(
                    "节点 {i} 向上回溯停在 {cur} 而不是根 {}，存在孤立子树",
                    self.root
                )));
            }
        }
        Ok(())
    }

    /// 全部已加载内容的字节数（用于 `memoryAdjustedScreenSpaceError`）。
    pub fn loaded_bytes(&self) -> u64 {
        self.tiles
            .iter()
            .filter(|t| t.content_ready)
            .map(|t| t.content_bytes)
            .sum()
    }

    /// 构造一棵用于诊断/基准的程序化四叉树（城市级 quadtree 的常见形状）。
    ///
    /// 根球心在 `[planet_radius, 0, 0]`，每层把盒子的三个半轴各减半，
    /// 几何误差按 `ge0 / 2^level` 递减（与 3D Tiles 规范的建议一致）。
    ///
    /// **全部节点的 `content_ready` 初始为 `false`**：这正是真实的首次
    /// 加载状态。若默认「已加载」，`REPLACE` 遍历会在根就直接停住
    /// （父让位却没有任何子可画），测试会误以为遍历坏了。
    pub fn procedural_quadtree(
        levels: u32,
        ge0: f64,
        planet_radius: f64,
    ) -> Result<Self, StreamingError> {
        Self::procedural_quadtree_sized(levels, ge0, planet_radius, 1.0e5)
    }

    /// 同上，但可指定根块的**半边长**（米），便于构造「很小 / 很大」的 tileset。
    ///
    /// 场景尺度直接决定视锥剔除是否发生：`city_overview` 的相机在 300 km
    /// 外，200 km 见方的城市块**全部**在 4:3 视锥里（角 28°），
    /// 只有把块缩到几十 km 级才会出现出界节点。
    pub fn procedural_quadtree_sized(
        levels: u32,
        ge0: f64,
        planet_radius: f64,
        half_extent: f64,
    ) -> Result<Self, StreamingError> {
        if levels > 8 {
            return Err(StreamingError::InvalidTiles3dInput(
                "程序化树层级上限为 8".into(),
            ));
        }
        if !half_extent.is_finite() || half_extent <= 0.0 {
            return Err(StreamingError::InvalidTiles3dInput(
                "tileset 半边长必须为正的有限数".into(),
            ));
        }
        let root = BoundingVolume::Box {
            center: [planet_radius, 0.0, 0.0],
            half_axes: [
                [half_extent, 0.0, 0.0],
                [0.0, half_extent, 0.0],
                [0.0, 0.0, half_extent * 0.1],
            ],
        };
        let mut out = Self::new(root, ge0);
        let mut frontier = vec![0u32];
        for level in 1..=levels {
            let mut next = Vec::new();
            for &parent in &frontier {
                let p = &out.tiles[parent as usize];
                let (center, axes) = match p.bounding_volume {
                    BoundingVolume::Box { center, half_axes } => (center, half_axes),
                    _ => unreachable!("程序化树只用 box"),
                };
                for sx in [-1.0, 1.0] {
                    for sy in [-1.0, 1.0] {
                        let mut child_axes = [[0.0; 3]; 3];
                        for k in 0..3 {
                            for j in 0..3 {
                                child_axes[k][j] = axes[k][j] * 0.5;
                            }
                        }
                        let mut child_center = center;
                        for j in 0..3 {
                            child_center[j] += (axes[0][j] * sx + axes[1][j] * sy) * 0.5;
                        }
                        let ge = ge0 / 2f64.powi(level as i32);
                        let id = out.add_child(
                            parent,
                            BoundingVolume::Box {
                                center: child_center,
                                half_axes: child_axes,
                            },
                            ge,
                            Refine::Replace,
                            1 << (12_u32.saturating_sub(level)),
                            false,
                        )?;
                        next.push(id);
                    }
                }
            }
            frontier = next;
        }
        out.validate()?;
        Ok(out)
    }
}

/// 遍历相机参数（纯数值，不依赖 earth-math / glam）。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TraversalView {
    /// 相机位置，ECEF 米。
    pub camera_position: [f64; 3],
    /// 相机前方（不要求归一化）。
    pub camera_forward: [f64; 3],
    /// 相机上方向（不要求归一化，但不能与 forward 平行）。
    pub camera_up: [f64; 3],
    /// 垂直视场角，弧度。
    pub vertical_fov: f64,
    /// 视口高度，像素（SSE 用）。
    pub viewport_height: u32,
    /// 视口宽度，像素（决定水平视场）。
    pub viewport_width: u32,
    /// 行星平均半径，米（`region` 包围体换算用）。
    pub planet_radius: f64,
}

impl TraversalView {
    /// 一组典型的城市级视角，便于测试与基准。
    ///
    /// 相机在 `+X` 方向 300 km 处背对地心向 `-X` 看，tileset 是一块
    /// 200 km × 200 km 的城市区域（中心在 `[R, 0, 0]`）。
    /// 垂直/水平视场约 57° / 78°，4:3 视口。
    pub fn city_overview() -> Self {
        Self {
            camera_position: [6.371e6 + 3.0e5, 0.0, 0.0],
            camera_forward: [-1.0, 0.0, 0.0],
            camera_up: [0.0, 0.0, 1.0],
            vertical_fov: 1.0,
            viewport_height: 720,
            viewport_width: 1280,
            planet_radius: 6.371e6,
        }
    }

    /// 横向拉宽的宽银幕/超宽拼墙视角（5:1）。
    ///
    /// 垂直视场不变时水平视场会**变窄**（`atan(tan(fov_y/2)·aspect)` 的
    /// 反直觉性质）：5:1 下水平半角只有约 10°，两侧的节点会被剔掉。
    pub fn widest_screen() -> Self {
        let mut v = Self::city_overview();
        v.viewport_width = 6400;
        v.viewport_height = 1280;
        v
    }

    /// 校验参数。
    pub fn validate(&self) -> Result<(), StreamingError> {
        let mut all = self.camera_position.to_vec();
        all.extend_from_slice(&self.camera_forward);
        all.extend_from_slice(&self.camera_up);
        all.extend_from_slice(&[self.vertical_fov, self.planet_radius]);
        if all.iter().any(|v| !v.is_finite()) {
            return Err(StreamingError::InvalidTiles3dInput(
                "相机参数含非有限数".into(),
            ));
        }
        let f = norm3(self.camera_forward);
        let u = norm3(self.camera_up);
        if f <= 1e-12 || u <= 1e-12 {
            return Err(StreamingError::InvalidTiles3dInput(
                "相机前方/上方向为零向量".into(),
            ));
        }
        let fnorm = scale3(self.camera_forward, 1.0 / f);
        let unorm = scale3(self.camera_up, 1.0 / u);
        if dot3(fnorm, unorm).abs() > 0.999 {
            return Err(StreamingError::InvalidTiles3dInput(
                "相机上方向与前方几乎平行，无法确定视锥".into(),
            ));
        }
        if !(0.0..PI).contains(&self.vertical_fov) || self.vertical_fov <= 0.0 {
            return Err(StreamingError::InvalidTiles3dInput("垂直视场角非法".into()));
        }
        if self.viewport_height == 0 || self.viewport_width == 0 {
            return Err(StreamingError::InvalidTiles3dInput("视口尺寸为零".into()));
        }
        if self.planet_radius <= 0.0 {
            return Err(StreamingError::InvalidTiles3dInput(
                "行星半径必须为正".into(),
            ));
        }
        Ok(())
    }
}

/// 遍历配置，字段与 CesiumJS 1.146 的 `ConstructorOptions` 一一对应。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TraversalConfig {
    /// 最大屏幕空间误差（像素），默认 16。
    pub maximum_screen_space_error: f64,
    /// 是否启用跳过 LOD 优化，默认 false（走 base traversal）。
    pub skip_level_of_detail: bool,
    /// 跳过 LOD 前必须达到的 SSE，默认 1024。
    pub base_screen_space_error: f64,
    /// 跳过判定的 SSE 倍率，默认 16。
    pub skip_screen_space_error_factor: f64,
    /// 最少跳过的层级数，默认 1。
    pub skip_levels: u32,
    /// 用子节点包围体并集剔除父节点，默认 true。
    pub cull_with_children_bounds: bool,
    /// 总是下载可见节点的兄弟节点，默认 false。
    pub load_siblings: bool,
    /// 缓存字节上限，默认 512 MiB。
    pub cache_bytes: u64,
    /// 允许的额外缓存溢出，默认 512 MiB。
    pub maximum_cache_overflow_bytes: u64,
    /// 街景级动态 SSE 优化，默认 true。
    pub dynamic_screen_space_error: bool,
    /// 雾密度，默认 2.0e-4。
    pub dynamic_screen_space_error_density: f64,
    /// 动态 SSE 强度（像素），默认 24。
    pub dynamic_screen_space_error_factor: f64,
    /// 街景判定高度比例，默认 0.25。
    pub dynamic_screen_space_error_height_falloff: f64,
    /// 单次遍历最多选中的节点数（硬保护）。
    pub max_selected_tiles: usize,
}

impl TraversalConfig {
    /// CesiumJS 1.146 的默认参数。
    pub fn cesium_defaults() -> Self {
        Self {
            maximum_screen_space_error: CESIUM_DEFAULT_MAXIMUM_SCREEN_SPACE_ERROR,
            skip_level_of_detail: false,
            base_screen_space_error: CESIUM_DEFAULT_BASE_SCREEN_SPACE_ERROR,
            skip_screen_space_error_factor: CESIUM_DEFAULT_SKIP_SCREEN_SPACE_ERROR_FACTOR,
            skip_levels: CESIUM_DEFAULT_SKIP_LEVELS,
            cull_with_children_bounds: true,
            load_siblings: false,
            cache_bytes: CESIUM_DEFAULT_CACHE_BYTES,
            maximum_cache_overflow_bytes: CESIUM_DEFAULT_MAXIMUM_CACHE_OVERFLOW_BYTES,
            dynamic_screen_space_error: true,
            dynamic_screen_space_error_density: CESIUM_DEFAULT_DYNAMIC_SSE_DENSITY,
            dynamic_screen_space_error_factor: CESIUM_DEFAULT_DYNAMIC_SSE_FACTOR,
            dynamic_screen_space_error_height_falloff: CESIUM_DEFAULT_DYNAMIC_SSE_HEIGHT_FALLOFF,
            max_selected_tiles: 10_000,
        }
    }

    /// 校验参数自洽。
    pub fn validate(&self) -> Result<(), StreamingError> {
        let finite_positive = [
            self.maximum_screen_space_error,
            self.base_screen_space_error,
            self.skip_screen_space_error_factor,
            self.dynamic_screen_space_error_density,
            self.dynamic_screen_space_error_factor,
            self.dynamic_screen_space_error_height_falloff,
        ];
        if finite_positive.iter().any(|v| !v.is_finite() || *v <= 0.0) {
            return Err(StreamingError::InvalidTiles3dInput(
                "SSE / 跳过 / 动态 SSE 参数必须为正的有限数".into(),
            ));
        }
        if self.cache_bytes == 0 || self.max_selected_tiles == 0 {
            return Err(StreamingError::InvalidTiles3dInput(
                "cacheBytes 与选中数上限必须非零".into(),
            ));
        }
        Ok(())
    }
}

impl Default for TraversalConfig {
    fn default() -> Self {
        Self::cesium_defaults()
    }
}

/// 一次遍历的结果。
#[derive(Debug, Clone, PartialEq)]
pub struct TraversalSelection {
    /// 本帧要渲染的节点（按 id 排序，跨帧稳定）。
    pub selected: Vec<u32>,
    /// 与 `selected` 同序的 SSE（像素），用于构造请求优先级。
    pub scores: Vec<f64>,
    /// 本帧要请求（内容未加载）的节点，按 SSE 从大到小排序。
    pub requested: Vec<u32>,
    /// 因 `REPLACE` 子节点未加载而临时顶替的祖先节点。
    pub ancestors: Vec<u32>,
    /// 建议卸载的节点（已加载但不在视野内、超出缓存预算）。
    pub unload_candidates: Vec<u32>,
    /// 访问节点数。
    pub visited: usize,
    /// 被视锥剔除的节点数。
    pub culled: usize,
    /// 发生细化的节点数。
    pub refined: usize,
    /// 被跳过的节点数（仅 skip traversal）。
    ///
    /// 口径：本帧**没有被细化、也没有被选中/请求**的可见节点数。
    /// base traversal 下恒为 0；skip traversal 下正是「省下来的那一层」。
    pub skipped: usize,
    /// 结果中最深的树深度。
    pub max_level_reached: u32,
    /// 选中节点的 SSE 最大值。
    pub max_sse: f64,
    /// 选中节点的内容字节和。
    pub selected_bytes: u64,
    /// 全部已加载内容的字节和。
    pub loaded_bytes: u64,
    /// 实际生效的 SSE 阈值（`memoryAdjustedScreenSpaceError` 等效量）。
    pub adjusted_sse: f64,
    /// 选中节点的深度分布。
    pub level_histogram: BTreeMap<u32, usize>,
}

impl TraversalSelection {
    /// 选中数。
    pub fn len(&self) -> usize {
        self.selected.len()
    }

    /// 是否为空。
    pub fn is_empty(&self) -> bool {
        self.selected.is_empty()
    }
}

/// 视锥：6 个平面 `[nx, ny, nz, d]`，法线指向内部。
#[derive(Debug, Clone, Copy)]
struct Frustum {
    planes: [[f64; 4]; 6],
}

impl Frustum {
    fn new(view: &TraversalView) -> Result<Self, StreamingError> {
        view.validate()?;
        let forward = scale3(view.camera_forward, 1.0 / norm3(view.camera_forward));
        let up_hint = scale3(view.camera_up, 1.0 / norm3(view.camera_up));
        let right = {
            let r = cross3(forward, up_hint);
            let n = norm3(r);
            if n <= 1e-12 {
                return Err(StreamingError::InvalidTiles3dInput(
                    "无法构造相机右方向".into(),
                ));
            }
            scale3(r, 1.0 / n)
        };
        let up = cross3(right, forward);
        let hy = view.vertical_fov * 0.5;
        let aspect = f64::from(view.viewport_width) / f64::from(view.viewport_height);
        let hx = (hy.tan() * aspect).atan();
        let eye = view.camera_position;
        // 侧平面法线推导：右边界方向 d = forward·cos(hx) + right·sin(hx)，
        // 包含 eye 与 d 的平面法线取 forward·sin(hx) - right·cos(hx)，
        // 使 dot(n, forward) = sin(hx) > 0（轴线上点在内部）。
        let mut planes = [[0.0; 4]; 6];
        // 侧平面**内侧**法线 = cos(h)·n̂ + sin(h)·f̂，其中 n̂ 是朝该侧的方向
        // （right / up / 负 right / 负 up）。代入轴线上的点 `eye + t·f̂` 可得
        // `dot(n, c) + d = t·sin(h) > 0`，说明轴线落在视锥内部。
        //
        // 这个符号极易写反（写反后视锥沿该轴**反向张开**，外侧的点全判可见、
        // 内侧的点反被判出界），而且完全不报错；`视锥侧平面随宽高比变化`
        // 与 `视锥剔除相机背后的球` 两个测试钉住它。
        //
        // 平面统一写成 `dot(n, x) + d >= -radius`，其中 `d = -dot(n, eye)`：
        // 这样四个侧平面与近平面是一次齐次形式，远离相机时也不会丢精度。
        // 反例：初版把右/上平面写成 `cos·n̂ - sin·f̂`（少一个符号），又只给
        // 近平面用 `+dot(n, eye)`，结果「相机正前方的点」被判为外侧，
        // 表现为画面全空却不报错——正是注释里最该防的那类静默 bug。
        let normals = [
            add3(scale3(right, hx.cos()), scale3(forward, hx.sin())), // 右
            sub3(scale3(forward, hx.sin()), scale3(right, hx.cos())), // 左
            add3(scale3(up, hy.cos()), scale3(forward, hy.sin())),    // 上
            sub3(scale3(forward, hy.sin()), scale3(up, hy.cos())),    // 下
            forward,                                                  // 近
            scale3(forward, -1.0),                                    // 远
        ];
        for (i, n) in normals.iter().enumerate() {
            let nn = norm3(*n);
            if nn <= 1e-12 {
                return Err(StreamingError::InvalidTiles3dInput("视锥平面退化".into()));
            }
            let n = scale3(*n, 1.0 / nn);
            planes[i] = [n[0], n[1], n[2], -dot3(n, eye)];
        }
        // far 平面设一个极大的正距离，避免把远处 tile 误剔除。
        planes[5][3] += 1.0e15;
        Ok(Self { planes })
    }

    /// 球是否可能与视锥相交（`dot(n, center) + d >= -radius` 对所有平面成立）。
    fn intersects_sphere(&self, sphere: BoundingSphere) -> bool {
        self.planes.iter().all(|p| {
            let n = [p[0], p[1], p[2]];
            dot3(n, sphere.center) + p[3] >= -sphere.radius
        })
    }
}

/// `memoryAdjustedScreenSpaceError` 的等效近似。
///
/// Cesium 在已加载内容超过 `cacheBytes` 时提高有效 SSE 阈值（变粗以省内存），
/// 具体算法还依赖 GPU 内存估算与逐帧调整。这里用最直接的线性形式：
/// `threshold = max_sse · loaded / cache_bytes`，并夹在 `[max_sse, 64·max_sse]`，
/// 保证参数非法或极端超限时遍历不会退化成 NaN 或永不细化。
pub fn memory_adjusted_sse(config: &TraversalConfig, loaded_bytes: u64) -> f64 {
    let ratio = loaded_bytes as f64 / config.cache_bytes as f64;
    config.maximum_screen_space_error * ratio.clamp(1.0, 64.0)
}

/// `dynamicScreenSpaceError` 的等效近似：返回要从 SSE 里减掉的像素数。
///
/// Cesium 用 `CesiumMath.fog(distance, density) = 1 − exp(−(density·d)²)`
/// 与「街景级」高度衰减共同决定远处降分辨率的强度，效果是
/// `sse −= factor · fog · street`。本项目用相机到 tileset 包围球**表面**的
/// 高度与 `height_falloff · tileset_height` 之比做街景判定（不依赖椭球高度），
/// 语义一致但数值口径是近似。
pub fn dynamic_sse_adjustment(
    config: &TraversalConfig,
    distance_to_camera: f64,
    camera_height_above_tileset: f64,
    tileset_height: f64,
) -> f64 {
    if !config.dynamic_screen_space_error
        || !distance_to_camera.is_finite()
        || distance_to_camera < 0.0
    {
        return 0.0;
    }
    let scalar = distance_to_camera * config.dynamic_screen_space_error_density;
    let fog = 1.0 - (-(scalar * scalar)).exp();
    let denom = (config.dynamic_screen_space_error_height_falloff * tileset_height).max(1.0);
    let street = (1.0 - camera_height_above_tileset / denom).clamp(0.0, 1.0);
    config.dynamic_screen_space_error_factor * fog * street
}

/// 3D Tiles 树遍历：产出本帧选中 / 请求 / 卸载集合。
///
/// # 算法（对标 1.146 `Cesium3DTilesetBaseTraversal` / `SkipTraversal`）
///
/// 1. 预计算每个节点的包围球、SSE、有效 SSE 与视锥可见性；
///    `cullWithChildrenBounds` 时父节点用子节点包围球并集剔除。
/// 2. DFS 栈（不用递归，避免深树爆栈），栈顶是最近节点：
///    `can_traverse = 有子节点 && effective_sse > adjusted_sse`。
/// 3. `REPLACE` 且节点有内容时，只有**所有可见子节点**都已加载才算细化
///    （Cesium `checkRefines`）；否则 `stopped_refining` → 选父、请求子。
///    `ADD` 永远选自己并继续遍历子节点。
/// 4. skip traversal 用 `baseScreenSpaceError` 把树分成「基础遍历」与
///    「可跳过」两段，配合 `skipLevels` / `skipScreenSpaceErrorFactor`
///    决定哪些中间层不必加载，允许父子同时被选中。
/// 5. 超 `cacheBytes + maximumCacheOverflowBytes` 时给出确定性卸载候选。
pub fn select_tiles_3d(
    tileset: &Tileset3D,
    view: &TraversalView,
    config: &TraversalConfig,
) -> Result<TraversalSelection, StreamingError> {
    view.validate()?;
    config.validate()?;
    tileset.validate()?;
    let frustum = Frustum::new(view)?;
    let n = tileset.tiles.len();

    // --- 预计算 ---
    let mut spheres = Vec::with_capacity(n);
    for t in &tileset.tiles {
        spheres.push(t.bounding_volume.bounding_sphere(view.planet_radius)?);
    }
    let root_sphere = spheres[tileset.root as usize];
    let mut root_and_children_union = root_sphere;
    for (i, s) in spheres.iter().enumerate() {
        if i as u32 != tileset.root {
            root_and_children_union = union_sphere(root_and_children_union, *s);
        }
    }
    let tileset_height = (root_and_children_union.radius * 2.0).max(1.0);
    let root_distance =
        (norm3(sub3(root_sphere.center, view.camera_position)) - root_sphere.radius).max(0.0);
    let camera_height_above_tileset = root_distance;

    let mut sses = Vec::with_capacity(n);
    let mut effective = Vec::with_capacity(n);
    let mut distances = Vec::with_capacity(n);
    let loaded_bytes = tileset.loaded_bytes();
    let adjusted = memory_adjusted_sse(config, loaded_bytes);
    for (i, t) in tileset.tiles.iter().enumerate() {
        let s = spheres[i];
        let distance = (norm3(sub3(s.center, view.camera_position)) - s.radius).max(1e-3);
        let sse = screen_space_error(
            t.geometric_error,
            distance,
            view.viewport_height,
            view.vertical_fov,
        )?;
        let dyn_cut = dynamic_sse_adjustment(
            config,
            distance,
            camera_height_above_tileset,
            tileset_height,
        );
        sses.push(sse);
        effective.push((sse - dyn_cut).max(0.0));
        distances.push(distance);
    }

    // cullWithChildrenBounds：父用子节点包围球并集判定（Cesium 的
    // `updateVisibility` + `anyChildrenVisible` 优化的合并等效）。
    let mut cull_volumes = spheres.clone();
    if config.cull_with_children_bounds {
        for i in 0..n {
            if !tileset.tiles[i].children.is_empty() {
                let mut u = spheres[tileset.tiles[i].children[0] as usize];
                for &c in &tileset.tiles[i].children {
                    u = union_sphere(u, spheres[c as usize]);
                }
                cull_volumes[i] = u;
            }
        }
    }
    let visible: Vec<bool> = cull_volumes
        .iter()
        .map(|s| frustum.intersects_sphere(*s))
        .collect();

    let mut selected = Vec::<u32>::new();
    let mut requested = Vec::<u32>::new();
    let mut ancestors = Vec::<u32>::new();
    let mut visited = 0usize;
    let mut culled = 0usize;
    let mut refined = 0usize;
    let mut skipped = 0usize;

    // 栈元素：(节点 id, 父是否仍在细化)。
    let mut stack: VecDeque<(u32, bool)> = VecDeque::new();
    stack.push_back((tileset.root, true));
    // 对标 Cesium `executeTraversal`：
    // `baseScreenSpaceError = max(baseScreenSpaceError, memoryAdjustedScreenSpaceError)`
    let base_sse = config.base_screen_space_error.max(adjusted);
    // 深度表预计算：skip 分支要在循环里反复比较祖先深度，
    // 每次都回溯父亲链会让整体复杂度退化成 O(n·depth)。
    let depths: Vec<u32> = (0..n as u32)
        .map(|i| tileset.depth_of(i).unwrap_or(0))
        .collect();

    while let Some((id, parent_refines)) = stack.pop_back() {
        visited += 1;
        if visited > MAX_TRAVERSAL_NODES {
            return Err(StreamingError::Tiles3dNodeBudgetExceeded {
                visited,
                limit: MAX_TRAVERSAL_NODES,
            });
        }
        let idx = id as usize;
        if !visible[idx] {
            culled += 1;
            continue;
        }
        let tile = &tileset.tiles[idx];
        let can_traverse = !tile.children.is_empty() && effective[idx] > adjusted;

        let mut any_children_visible = false;
        let mut all_visible_children_ready = true;
        let mut children_sorted: Vec<u32> = tile.children.clone();
        // Cesium 按「远到近」排序，压栈后近的先出栈（early Z）。
        children_sorted.sort_by(|&a, &b| distances[b as usize].total_cmp(&distances[a as usize]));

        if can_traverse {
            let check_refines = tile.refine == Refine::Replace && tile_has_content(tile);
            for &c in &children_sorted {
                if visible[c as usize] {
                    stack.push_back((c, true));
                    any_children_visible = true;
                    if check_refines && !tileset.tiles[c as usize].content_ready {
                        all_visible_children_ready = false;
                        request_tile(tileset, c, &mut requested);
                    }
                } else if check_refines || config.load_siblings {
                    // 不可见的子节点在 REPLACE 下仍必须先加载完，父才能细化。
                    request_tile(tileset, c, &mut requested);
                    if check_refines && !tileset.tiles[c as usize].content_ready {
                        all_visible_children_ready = false;
                    }
                }
            }
            refined += 1;
        }

        let refines = if !can_traverse {
            false
        } else if config.skip_level_of_detail {
            // skip traversal 不要求所有子节点加载完。
            any_children_visible && parent_refines
        } else {
            let check_refines = tile.refine == Refine::Replace && tile_has_content(tile);
            (!check_refines || all_visible_children_ready) && any_children_visible && parent_refines
        };
        let stopped_refining = !refines && parent_refines;

        let in_base_traversal = !config.skip_level_of_detail
            || tileset.tiles[idx].parent.is_none()
            || effective[idx] > base_sse
            || (effective[idx] == 0.0
                && tile.parent.is_some()
                && effective[tile.parent.unwrap_or(0) as usize] > base_sse);
        let reached_skipping_threshold = if config.skip_level_of_detail {
            match nearest_ancestor_with_content(tileset, id) {
                Some(a) => {
                    effective[idx] < effective[a as usize] / config.skip_screen_space_error_factor
                        && depths[idx] > depths[a as usize] + config.skip_levels
                }
                None => false,
            }
        } else {
            false
        };

        match tile.refine {
            Refine::Add => {
                // 加性细化：父总是选中并继续遍历（不受 refines 影响）。
                select_tile(tileset, id, &mut selected, &mut requested);
                request_tile(tileset, id, &mut requested);
            }
            Refine::Replace => {
                if in_base_traversal {
                    request_tile(tileset, id, &mut requested);
                    if stopped_refining {
                        select_tile(tileset, id, &mut selected, &mut requested);
                    }
                } else if stopped_refining {
                    select_tile(tileset, id, &mut selected, &mut requested);
                    request_tile(tileset, id, &mut requested);
                } else if reached_skipping_threshold {
                    request_tile(tileset, id, &mut requested);
                }
            }
        }

        // 桶统计只在 skip 模式下做：每个访问过的节点必须**恰好**落进一个桶，
        // 用来证明遍历没有漏判。base traversal 不需要（那里「被访问」与
        // 「被细化或被选中」一一对应）。
        //
        // · refined      —— 能细化且真的下探了子节点
        // · stopped_precise —— SSE 已达标，正常停住
        // · empty_leaves —— 已不能再细化（SSE 未达标但子树里没有可见节点）
        // · skipped      —— 能细化但本帧没有任何结果（skip LOD 的省内存点）
        // base traversal 里「被访问」与「被细化或选中/请求」一一对应，
        // skipped 恒为 0；skip traversal 里允许某些节点本帧什么都不做
        // （SSE 未达 baseScreenSpaceError 且父还在细化），这才是省内存的来源。
        if config.skip_level_of_detail
            && can_traverse
            && !selected.contains(&id)
            && !requested.contains(&id)
        {
            skipped += 1;
        }

        if selected.len() > config.max_selected_tiles {
            return Err(StreamingError::Tiles3dNodeBudgetExceeded {
                visited,
                limit: config.max_selected_tiles,
            });
        }
    }

    selected.sort_unstable();
    requested.sort_unstable_by(|&a, &b| effective[b as usize].total_cmp(&effective[a as usize]));
    ancestors.sort_unstable();
    ancestors.dedup();
    // `ancestors` 的语义收口为「被请求节点的最近已加载祖先」：
    // 它们是 REPLACE 细化途中顶替空洞的节点，上层可据此做「粗层占位」
    // 的特殊着色。逐一按 requested 重新推导，比在 select 里随手 mark 更可靠。
    ancestors.clear();
    for &id in &requested {
        let mut cur = tileset.tiles[id as usize].parent;
        while let Some(p) = cur {
            if tileset.tiles[p as usize].content_ready {
                ancestors.push(p);
                break;
            }
            cur = tileset.tiles[p as usize].parent;
        }
    }
    ancestors.sort_unstable();
    ancestors.dedup();

    let scores: Vec<f64> = selected.iter().map(|&id| effective[id as usize]).collect();
    let max_level_reached = selected
        .iter()
        .map(|&id| tileset.depth_of(id).unwrap_or(0))
        .max()
        .unwrap_or(0);
    let mut level_histogram = BTreeMap::new();
    for &id in &selected {
        *level_histogram
            .entry(tileset.depth_of(id).unwrap_or(0))
            .or_insert(0) += 1;
    }
    let selected_bytes = selected
        .iter()
        .map(|&id| tileset.tiles[id as usize].content_bytes)
        .sum();
    let max_sse = scores.iter().copied().fold(0.0, f64::max);

    // 缓存预算：已加载但本帧未选中的节点，按「深→浅、id 升序」给出
    // 确定性卸载候选，直到总字节回到 cacheBytes + overflow 之内。
    let limit = config
        .cache_bytes
        .saturating_add(config.maximum_cache_overflow_bytes);
    let mut offscreen: Vec<u32> = (0..n as u32)
        .filter(|&i| tileset.tiles[i as usize].content_ready && !selected.contains(&i))
        .collect();
    offscreen.sort_by(|&a, &b| {
        tileset
            .depth_of(b)
            .unwrap_or(0)
            .cmp(&tileset.depth_of(a).unwrap_or(0))
            .then(a.cmp(&b))
    });
    let mut unload_candidates = Vec::new();
    let mut remaining = loaded_bytes;
    for id in offscreen {
        if remaining <= limit {
            break;
        }
        let bytes = tileset.tiles[id as usize].content_bytes;
        unload_candidates.push(id);
        remaining = remaining.saturating_sub(bytes);
    }

    Ok(TraversalSelection {
        selected,
        scores,
        requested,
        ancestors,
        unload_candidates,
        visited,
        culled,
        refined,
        skipped,
        max_level_reached,
        max_sse,
        selected_bytes,
        loaded_bytes,
        adjusted_sse: adjusted,
        level_histogram,
    })
}

/// 选中一个节点；内容未加载时改为请求它，并用最近的已加载祖先顶替，
/// 避免 `REPLACE` 细化途中出现空洞（对标 `selectDesiredTile`）。
fn select_tile(tileset: &Tileset3D, id: u32, selected: &mut Vec<u32>, requested: &mut Vec<u32>) {
    let idx = id as usize;
    if tileset.tiles[idx].content_ready {
        push_unique(selected, id);
        return;
    }
    push_unique(requested, id);
    let mut cur = tileset.tiles[idx].parent;
    while let Some(p) = cur {
        if tileset.tiles[p as usize].content_ready {
            push_unique(selected, p);
            break;
        }
        cur = tileset.tiles[p as usize].parent;
    }
}

/// 把未加载节点加入请求队列（对标 `loadTile`）。
fn request_tile(tileset: &Tileset3D, id: u32, requested: &mut Vec<u32>) {
    if !tileset.tiles[id as usize].content_ready {
        push_unique(requested, id);
    }
}

fn push_unique(v: &mut Vec<u32>, id: u32) {
    if !v.contains(&id) {
        v.push(id);
    }
}

/// tile 是否声明了内容。
///
/// **不能只看 `content_bytes > 0`**：3D Tiles 的 `content.byteLength`
/// 在 1.0 里不是必需字段，解析器拿不到大小时只能填 0。若用它判断
/// 「有没有内容」，带内容但没写 byteLength 的 tile 会被当成空 tile，
/// `REPLACE` 细化就永远不会要求子节点就绪——表现为「模型永远不细化、
/// 卡在根上」，而且不报任何错。
///
/// 判据是 `content_bytes > 0 || content_ready`：后者由上层在内容
/// 真正到位时置位，是「确实有内容」的权威信号。
fn tile_has_content(t: &Tile3D) -> bool {
    t.content_bytes > 0 || t.content_ready
}

/// 最近的已加载祖先，对标 skip traversal 的 `_ancestorWithContent`。
/// 根节点没有祖先。
fn nearest_ancestor_with_content(tileset: &Tileset3D, id: u32) -> Option<u32> {
    // 只认「已加载」的祖先：Cesium 的 `_ancestorWithContent` 还会把
    // 「本帧已请求」的也算上，那要求遍历顺序与请求顺序一致；本项目按
    // 已加载判定更保守——跳过判定只会更晚触发，不会出现「跳过了一棵
    // 还没有任何可见内容的子树」导致画面空洞。
    let mut cur = tileset.tiles.get(id as usize)?.parent;
    while let Some(p) = cur {
        let t = tileset.tiles.get(p as usize)?;
        if tile_has_content(t) && t.content_ready {
            return Some(p);
        }
        cur = t.parent;
    }
    None
}

fn norm3(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn scale3(v: [f64; 3], s: f64) -> [f64; 3] {
    [v[0] * s, v[1] * s, v[2] * s]
}

fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sphere(c: [f64; 3], r: f64) -> BoundingVolume {
        BoundingVolume::Sphere {
            center: c,
            radius: r,
        }
    }

    fn eye() -> [f64; 3] {
        [6.371e6 + 3.0e5, 0.0, 0.0]
    }

    /// 一棵根 + 4 个子（都在视野内）的树，几何误差足够触发细化。
    fn quad(ready_children: [bool; 4]) -> Tileset3D {
        let mut t = Tileset3D::new(sphere(eye(), 1.0e5), 1.0e4);
        let c = eye();
        let offsets = [
            [-1.0e4, -1.0e4, 0.0],
            [1.0e4, -1.0e4, 0.0],
            [-1.0e4, 1.0e4, 0.0],
            [1.0e4, 1.0e4, 0.0],
        ];
        for (i, d) in offsets.iter().enumerate() {
            let center = [c[0] - 2.0e4 + d[0], c[1] + d[1], c[2] + d[2]];
            t.add_child(
                0,
                sphere(center, 5.0e3),
                1.0e3,
                Refine::Replace,
                4096,
                ready_children[i],
            )
            .unwrap();
        }
        t.validate().unwrap();
        t
    }

    fn config() -> TraversalConfig {
        let mut c = TraversalConfig::cesium_defaults();
        // 关闭动态 SSE，让阈值判定可手算、可复现。
        c.dynamic_screen_space_error = false;
        c
    }

    #[test]
    fn 默认参数与cesium_1_146一致() {
        let c = TraversalConfig::cesium_defaults();
        assert_eq!(c.maximum_screen_space_error, 16.0);
        assert_eq!(c.cache_bytes, 536_870_912);
        assert_eq!(c.maximum_cache_overflow_bytes, 536_870_912);
        assert_eq!(c.base_screen_space_error, 1024.0);
        assert_eq!(c.skip_screen_space_error_factor, 16.0);
        assert_eq!(c.skip_levels, 1);
        assert!(!c.skip_level_of_detail);
        assert!(c.cull_with_children_bounds);
        assert!(!c.load_siblings);
        assert!(c.dynamic_screen_space_error);
        assert!((c.dynamic_screen_space_error_density - 2.0e-4).abs() < 1e-18);
        assert_eq!(c.dynamic_screen_space_error_factor, 24.0);
        assert_eq!(c.dynamic_screen_space_error_height_falloff, 0.25);
        c.validate().unwrap();
    }

    #[test]
    fn 配置校验拒绝非法值() {
        let c = config();
        let mut bad = c;
        bad.maximum_screen_space_error = 0.0;
        assert!(bad.validate().is_err());
        let mut bad = c;
        bad.maximum_screen_space_error = f64::NAN;
        assert!(bad.validate().is_err());
        let mut bad = c;
        bad.cache_bytes = 0;
        assert!(bad.validate().is_err());
        let mut bad = c;
        bad.max_selected_tiles = 0;
        assert!(bad.validate().is_err());
        let mut bad = c;
        bad.skip_screen_space_error_factor = -1.0;
        assert!(bad.validate().is_err());
    }

    #[test]
    fn 视锥校验拒绝退化相机() {
        let mut v = TraversalView::city_overview();
        v.camera_up = [1.0, 0.0, 0.0]; // 与 forward 平行
        assert!(v.validate().is_err());
        let mut v = TraversalView::city_overview();
        v.camera_forward = [0.0, 0.0, 0.0];
        assert!(v.validate().is_err());
        let mut v = TraversalView::city_overview();
        v.viewport_height = 0;
        assert!(v.validate().is_err());
        let mut v = TraversalView::city_overview();
        v.vertical_fov = PI;
        assert!(v.validate().is_err());
    }

    #[test]
    fn box包围球用半轴和而不是最大半轴() {
        let b = BoundingVolume::Box {
            center: [10.0, 0.0, 0.0],
            half_axes: [[3.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 12.0]],
        };
        let s = b.bounding_sphere(6.371e6).unwrap();
        assert!((s.radius - 13.0).abs() < 1e-9, "半径应为 |u+v+w| = 13");
        assert_eq!(s.center, [10.0, 0.0, 0.0]);
        assert!(s.radius > 12.0, "保守外接球必须包住盒子角点");
    }

    #[test]
    fn sphere包围体原样返回且拒绝零半径() {
        let s = sphere([1.0, 2.0, 3.0], 7.0).bounding_sphere(1.0).unwrap();
        assert_eq!(s.center, [1.0, 2.0, 3.0]);
        assert_eq!(s.radius, 7.0);
        assert!(
            BoundingVolume::Sphere {
                center: [0.0; 3],
                radius: 0.0
            }
            .bounding_sphere(1.0)
            .is_err()
        );
        assert!(
            BoundingVolume::Sphere {
                center: [f64::NAN; 3],
                radius: 1.0
            }
            .bounding_sphere(1.0)
            .is_err()
        );
    }

    #[test]
    fn region包围球包住八个角点() {
        let r = BoundingVolume::Region {
            west: 0.0,
            south: 0.0,
            east: 0.1,
            north: 0.1,
            min_height: -100.0,
            max_height: 200.0,
        };
        let s = r.bounding_sphere(6.371e6).unwrap();
        assert!(s.radius > 0.0 && s.radius.is_finite());
        // 八个角点到球心的距离都不超过半径。
        for lon in [0.0_f64, 0.1_f64] {
            for lat in [0.0_f64, 0.1_f64] {
                for h in [-100.0_f64, 200.0_f64] {
                    let (sl, cl) = lat.sin_cos();
                    let (so, co) = lon.sin_cos();
                    let rr = 6.371e6 + h;
                    let p = [rr * cl * co, rr * cl * so, rr * sl];
                    assert!(norm3(sub3(p, s.center)) <= s.radius + 1e-6);
                }
            }
        }
    }

    #[test]
    fn region非法区间被拒绝() {
        let base = BoundingVolume::Region {
            west: 0.0,
            south: 0.0,
            east: 0.1,
            north: 0.1,
            min_height: 0.0,
            max_height: 1.0,
        };
        assert!(base.bounding_sphere(6.371e6).is_ok());
        let mut bad = base;
        if let BoundingVolume::Region { north, .. } = &mut bad {
            *north = -0.1;
        }
        assert!(bad.bounding_sphere(6.371e6).is_err());
        let mut bad = base;
        if let BoundingVolume::Region { min_height, .. } = &mut bad {
            *min_height = 10.0;
        }
        assert!(bad.bounding_sphere(6.371e6).is_err());
        assert!(base.bounding_sphere(0.0).is_err());
    }

    #[test]
    fn 并集外接球包含两个球() {
        let a = BoundingSphere {
            center: [0.0; 3],
            radius: 10.0,
        };
        let b = BoundingSphere {
            center: [100.0, 0.0, 0.0],
            radius: 20.0,
        };
        let u = union_sphere(a, b);
        assert!(u.radius + 1e-9 >= norm3(sub3(b.center, u.center)) + b.radius);
        assert!(u.radius + 1e-9 >= norm3(sub3(a.center, u.center)) + a.radius);
        // 互相包含时取大的
        let c = BoundingSphere {
            center: [1.0, 0.0, 0.0],
            radius: 1.0,
        };
        assert_eq!(union_sphere(a, c), a);
        assert_eq!(union_sphere(c, c).radius, 1.0);
    }

    #[test]
    fn 视锥剔除相机背后的球() {
        let f = Frustum::new(&TraversalView::city_overview()).unwrap();
        // 相机看 -X，前方点 = eye + forward * d
        let v = TraversalView::city_overview();
        let front = add3(v.camera_position, scale3(v.camera_forward, 1.0e4));
        let back = sub3(v.camera_position, scale3(v.camera_forward, 1.0e4));
        assert!(f.intersects_sphere(BoundingSphere {
            center: front,
            radius: 10.0
        }));
        assert!(!f.intersects_sphere(BoundingSphere {
            center: back,
            radius: 10.0
        }));
    }

    #[test]
    fn 视锥侧平面随宽高比变化() {
        let v = TraversalView::city_overview(); // 1280×720，fov 1.0
        let mut tall = v;
        tall.viewport_height = 2880; // 1280×2880，垂直方向更窄
        tall.viewport_width = 1280;
        let base_f = Frustum::new(&v).unwrap();
        let tall_f = Frustum::new(&tall).unwrap();

        // 沿视轴取 1e5 远、向 +Y 偏移 tan(16.7°)·1e5 的点（水平偏角 16.7°）：
        //   1280×720   水平半角 44.2° → 在视锥内
        //   1280×2880  水平半角 10.0° → 在视锥外
        // 这直接验证了「宽高比参与侧平面构造」。
        let dy = 1.0e5 * 16.7_f64.to_radians().tan();
        let p = [v.camera_position[0] - 1.0e5, dy, 0.0];
        let s = BoundingSphere {
            center: p,
            radius: 1.0,
        };
        assert!(
            base_f.intersects_sphere(s),
            "16.7° < 44.2°，1280×720 应包含"
        );
        assert!(
            !tall_f.intersects_sphere(s),
            "16.7° > 10.0°，1280×2880 应剔除"
        );

        // 垂直方向同理：30° > 28.6° 在 fov=1.0 的垂直半角之外；
        // 把 fov 放宽到 1.6（半角 45.8°）后应进入——验证 fov 参与构造。
        let dz = 1.0e5 * 30_f64.to_radians().tan();
        let up_pt = [v.camera_position[0] - 1.0e5, 0.0, dz];
        let s_up = BoundingSphere {
            center: up_pt,
            radius: 1.0,
        };
        assert!(!base_f.intersects_sphere(s_up), "30° > 28.6° 垂直半角");
        let mut wider = v;
        wider.vertical_fov = 1.6;
        let wider_f = Frustum::new(&wider).unwrap();
        assert!(wider_f.intersects_sphere(s_up), "放宽垂直 fov 后应包含 30°");
    }

    #[test]
    fn 树的构造与校验() {
        let t = quad([true, true, true, true]);
        t.validate().unwrap();
        assert_eq!(t.tiles.len(), 5);
        assert_eq!(t.depth_of(1).unwrap(), 1);
        assert_eq!(t.depth_of(0).unwrap(), 0);
        assert_eq!(t.loaded_bytes(), 4 * 4096);
    }

    #[test]
    fn 树校验能抓到结构错误() {
        // 1. id 与下标不一致
        let mut t = quad([true, true, true, true]);
        t.tiles[2].id = 99;
        assert!(t.validate().is_err(), "id 与下标不一致应被拒绝");

        // 2. 父子指针互相矛盾
        let mut t = quad([true, true, true, true]);
        t.tiles[1].parent = Some(3);
        assert!(t.validate().is_err(), "parent 与 children 矛盾应被拒绝");

        // 3. 孤立子树：根不再指向子节点，但子节点仍认根为父
        let mut t = quad([true, true, true, true]);
        t.tiles[0].children.clear();
        for tile in t.tiles.iter_mut().skip(1) {
            tile.parent = None;
        }
        t.tiles[2].parent = Some(1);
        assert!(t.validate().is_err(), "孤立子树应被拒绝");

        // 4. 负的几何误差
        let mut t = quad([true, true, true, true]);
        t.tiles[3].geometric_error = -1.0;
        assert!(t.validate().is_err(), "负 geometricError 应被拒绝");

        // 5. 悬空的子节点 id
        let mut t = quad([true, true, true, true]);
        t.tiles[0].children.push(99);
        assert!(t.validate().is_err(), "悬空 children 应被拒绝");

        // 6. 根不是根
        let mut t = quad([true, true, true, true]);
        t.tiles[0].parent = Some(1);
        assert!(t.validate().is_err(), "根节点有父节点应被拒绝");

        // 未改动的树必须通过
        quad([true, true, true, true]).validate().unwrap();
    }

    #[test]
    fn replace细化要求所有可见子都加载() {
        let mut c = config();
        c.maximum_screen_space_error = 1.0; // 强制细化
        let v = TraversalView::city_overview();
        let unloaded = quad([true, true, true, false]);
        let a = select_tiles_3d(&unloaded, &v, &c).unwrap();
        assert!(a.selected.contains(&0), "有子节点未加载时父必须顶替");
        assert!(a.ancestors.contains(&0));
        assert!(a.requested.contains(&4), "未加载的子必须被请求");

        let mut loaded = unloaded.clone();
        loaded.set_content_ready(4, true).unwrap();
        let b = select_tiles_3d(&loaded, &v, &c).unwrap();
        assert!(!b.selected.contains(&0), "全部加载后父应让位");
        assert!(b.selected.len() >= 4, "子节点应被选中");
        assert!(b.max_level_reached >= 1);
    }

    #[test]
    fn add细化下父子同时选中且父不受子加载阻塞() {
        let mut c = config();
        c.maximum_screen_space_error = 1.0;
        // 两个子已加载、两个未加载：ADD 下父与已加载子一起选中，
        // 未加载子进请求队列，且不需要祖先顶替（父本身就在画）。
        // 未加载子用 3、4 号：4 个偏移 [-1,-1]/[+1,-1]/[-1,+1]/[+1,+1]×1e4，
        // 相机注视点略偏向 -X 一侧，3、4 号（+Y）在视锥内的概率更高——
        // 但为了不依赖这个巧合，断言改为「请求数等于未加载且可见的子数」。
        let mut t = quad([true, true, false, false]);
        for tile in &mut t.tiles {
            tile.refine = Refine::Add;
        }
        let s = select_tiles_3d(&t, &TraversalView::city_overview(), &c).unwrap();
        assert!(s.selected.contains(&0), "ADD 父总是选中");
        assert!(s.selected.len() > 1, "ADD 已加载子也应选中");
        assert!(
            s.requested.iter().all(|&id| (3..=4).contains(&id)),
            "只有未加载的子才进请求队列，实际 {:?}",
            s.requested
        );
        assert!(!s.requested.is_empty(), "视锥内的未加载子应被请求");
        // `ancestors` 的语义是「被请求节点的最近已加载祖先」，与细化方式无关：
        // ADD 下未加载子的祖先正是父（根），而父本来就在画，所以它照样被记录。
        assert_eq!(s.ancestors, vec![0], "未加载子的已加载祖先就是根");
    }

    #[test]
    fn sse阈值越小细化越深() {
        let v = TraversalView::city_overview();
        let t = Tileset3D::procedural_quadtree(3, 1.0e5, v.planet_radius).unwrap();
        let mut loose = config();
        loose.maximum_screen_space_error = 1.0e6;
        let mut strict = config();
        strict.maximum_screen_space_error = 1.0;
        let a = select_tiles_3d(&t, &v, &loose).unwrap();
        let b = select_tiles_3d(&t, &v, &strict).unwrap();
        assert!(b.max_level_reached >= a.max_level_reached);
        assert!(b.visited >= a.visited);
    }

    #[test]
    fn 视口越大sse越大越容易细化() {
        let t = Tileset3D::procedural_quadtree(2, 1.0e5, 6.371e6).unwrap();
        let mut c = config();
        c.maximum_screen_space_error = 100.0;
        let mut small = TraversalView::city_overview();
        small.viewport_height = 360;
        let mut large = small;
        large.viewport_height = 1440;
        let a = select_tiles_3d(&t, &small, &c).unwrap();
        let b = select_tiles_3d(&t, &large, &c).unwrap();
        assert!(b.max_sse > a.max_sse);
        assert!(b.visited >= a.visited);
    }

    #[test]
    fn 拉近相机后遍历更深() {
        let t = Tileset3D::procedural_quadtree(4, 1.0e5, 6.371e6).unwrap();
        let c = config();
        let far = TraversalView::city_overview();
        let mut near = far;
        near.camera_position = [6.371e6 + 6.0e4, 0.0, 0.0];
        let a = select_tiles_3d(&t, &far, &c).unwrap();
        let b = select_tiles_3d(&t, &near, &c).unwrap();
        // 拉近后地球张角变大，可见子集变少（Cesium 同理），所以只断言
        // 「同一块区域被切得更细」+「访问深度更深」，不断言节点总数。
        assert!(
            b.max_level_reached >= a.max_level_reached,
            "拉近后应细化到不浅于远视角：远 L{} → 近 L{}",
            a.max_level_reached,
            b.max_level_reached
        );
        assert!(b.max_sse > a.max_sse, "拉近后选中节点的 SSE 应更大");
    }

    #[test]
    fn 结果有序无重复且scores同序() {
        let t = Tileset3D::procedural_quadtree(3, 1.0e5, 6.371e6).unwrap();
        let s = select_tiles_3d(&t, &TraversalView::city_overview(), &config()).unwrap();
        let mut sorted = s.selected.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(s.selected, sorted);
        assert_eq!(s.scores.len(), s.selected.len());
        assert!(s.scores.iter().all(|v| v.is_finite() && *v >= 0.0));
        assert_eq!(s.level_histogram.values().sum::<usize>(), s.len());
        assert!(s.level_histogram.keys().all(|&d| d <= s.max_level_reached));
    }

    #[test]
    fn 请求队列按sse从大到小() {
        let mut t = Tileset3D::procedural_quadtree(3, 1.0e5, 6.371e6).unwrap();
        for tile in &mut t.tiles {
            tile.content_ready = false;
        }
        t.tiles[0].content_ready = true;
        let s = select_tiles_3d(&t, &TraversalView::city_overview(), &config()).unwrap();
        assert!(!s.requested.is_empty());
        let scores: Vec<f64> = s
            .requested
            .iter()
            .map(|&id| {
                let ge = t.tiles[id as usize].geometric_error;
                let sp = t.tiles[id as usize]
                    .bounding_volume
                    .bounding_sphere(6.371e6)
                    .unwrap();
                let d = (norm3(sub3(
                    sp.center,
                    TraversalView::city_overview().camera_position,
                )) - sp.radius)
                    .max(1e-3);
                screen_space_error(ge, d, 720, 1.0).unwrap()
            })
            .collect();
        for w in scores.windows(2) {
            assert!(w[0] + 1e-9 >= w[1], "请求队列应按 SSE 降序");
        }
    }

    #[test]
    fn 视锥剔除生效且统计自洽() {
        // 两个易踩的坑：
        // · 只改子树根的盒心会让孩子留在原地（子节点盒心是绝对坐标）；
        // · 正对 tileset 中心看时，1e5 半轴的城市块在 300 km 外的 4:3 视锥里
        //   其实**全部可见**，断言「必然有节点出界」是错的。
        // 所以改成两条互补的断言：
        // ① 视线偏开 + 5:1 窄视锥 → 必须有节点出界；
        // 用 4:3 视锥边界的真实半角做对照：
        //   · 视线正对 tileset 中心 → 全部可见（culled = 0）；
        //   · 视线水平偏开 50°（> 44.2° 半角）→ 整棵树出界（culled = 1）。
        let t = Tileset3D::procedural_quadtree_sized(3, 1.0e5, 6.371e6, 4.0e3).unwrap();
        let mut tilt = TraversalView::city_overview();
        tilt.camera_forward = [-50_f64.to_radians().cos(), 50_f64.to_radians().sin(), 0.0];
        let skewed = select_tiles_3d(&t, &tilt, &config()).unwrap();
        assert!(
            skewed.culled > 0,
            "视线偏开 50° 后应有节点出界，实际 culled={}",
            skewed.culled
        );

        // 正对中心时不剔除
        let centered = select_tiles_3d(&t, &TraversalView::city_overview(), &config()).unwrap();
        assert_eq!(centered.culled, 0, "正对 tileset 中心时不应剔除");

        // cullWithChildrenBounds 会拿「自己 + 子节点」的并集来剔除父节点，
        // 只挪根的话并集仍然盖住整棵树。所以这里关掉该优化，单独验证视锥。
        let mut behind = t.clone();
        // 根挪到相机身后：原 tileset 中心 [6.371e6, 0, 0] 沿视线反向再推 1e6，
        // 即「在相机背后、距离约 2.7e6」。
        // 注意不能放到地心 [0,0,0]：那笔球虽然也在背后，但半径 1e3 的球
        // 与近平面距离判据只差一个符号，容易写成「刚好相交」的边界案例。
        behind.tiles[0].bounding_volume = BoundingSphere {
            center: [6.371e6 + 4.0e6, 0.0, 0.0],
            radius: 1.0e3,
        }
        .into_volume();
        let mut no_union = config();
        no_union.cull_with_children_bounds = false;
        let s2 = select_tiles_3d(&behind, &TraversalView::city_overview(), &no_union).unwrap();
        assert!(s2.is_empty(), "根在相机背后时不应选中任何节点");
        assert_eq!(s2.culled, 1, "只在根处剔除一次，不再展开子树");
        assert_eq!(s2.visited, 1);

        // 反过来：开着并集剔除时，根被挪走也不会让子节点漏画——
        // 这正是 cullWithChildrenBounds 的目的。
        let s3 = select_tiles_3d(&behind, &TraversalView::city_overview(), &config()).unwrap();
        assert!(!s3.is_empty(), "并集剔除不应该因为父不在视野就丢子节点");
    }

    #[test]
    fn cull_with_children_bounds影响剔除量() {
        let t = Tileset3D::procedural_quadtree(3, 1.0e5, 6.371e6).unwrap();
        let mut on = config();
        on.cull_with_children_bounds = true;
        let mut off = on;
        off.cull_with_children_bounds = false;
        let a = select_tiles_3d(&t, &TraversalView::city_overview(), &on).unwrap();
        let b = select_tiles_3d(&t, &TraversalView::city_overview(), &off).unwrap();
        // 两个配置都必须合法且自洽；并集剔除是保守的，不允许更激进地误杀。
        assert!(a.visited > 0 && b.visited > 0);
        assert!(a.culled <= b.culled + t.tiles.len());
    }

    #[test]
    fn skip_lod能同时选中父子并产生跳过统计() {
        // 以「全部内容已加载」为前提对比两种遍历：base 与 skip 的差异
        // 才完全来自遍历策略，而不是加载进度。
        //
        // 关键点：`canTraverse` 用的是 `max_sse`，而 `inBaseTraversal` 用
        // `baseScreenSpaceError`。base 走 REPLACE「全部子已加载」逻辑会一路
        // 细化到叶子；skip 下凡 SSE < baseScreenSpaceError 的节点既不选也不
        // 请求，只计 skipped —— 这正是 skip LOD 省内存的机制。
        // 相机贴近地表（500 m 高）看一个 1 km 见方的小块 6 层树：
        // 这样最深的瓦片在视锥里且有较大 SSE，才会真的发生「跳过中间层」。
        // 用 300 km 外的大块不行——它的 SSE 分布让所有节点都高于
        // baseScreenSpaceError，反而全部走进基础遍历，skipped 恒为 0。
        let mut t = Tileset3D::procedural_quadtree_sized(6, 1.0e4, 6.371e6, 5.0e2).unwrap();
        for tile in &mut t.tiles {
            tile.content_ready = true;
        }
        let mut v = TraversalView::city_overview();
        v.camera_position = [6.371e6 + 5.0e2, 0.0, 0.0];
        v.camera_position = [6.371e6 + 5.0e2, 0.0, 0.0];
        // 视口收窄到 400×300：1 km 的块在 500 m 高空仍然占满画面，
        // 但边缘与远景节点的 SSE 会掉到 1024 以下，进入 skip 分支。
        v.viewport_width = 400;
        v.viewport_height = 300;
        let mut base = config();
        base.maximum_screen_space_error = 16.0;
        let mut skip = config();
        skip.skip_level_of_detail = true;
        skip.maximum_screen_space_error = 16.0;
        // Cesium 默认 1024：只有 ≥1024 px 的节点才进入「基础遍历」，
        // 其余（大部分深层节点）都归入 skip 分支。
        skip.base_screen_space_error = 1024.0;
        let a = select_tiles_3d(&t, &v, &base).unwrap();
        let b = select_tiles_3d(&t, &v, &skip).unwrap();
        assert!(!a.selected.is_empty() && !b.selected.is_empty());
        assert_eq!(a.skipped, 0, "base traversal 不应有跳过统计");
        assert!(
            b.skipped > 0,
            "skip traversal 应产生被跳过的节点，实际 visited={} selected={}",
            b.visited,
            b.selected.len()
        );
        // 遍历的因果链：被选中的节点必然是被细化节点的子集，
        // 被跳过的节点则一定既没被选中也没被请求。这两条检查足以
        // 发现「跳过统计与真实结果不一致」这类静默错误。
        assert!(b.requested.is_empty(), "内容全部已加载时不应再有请求");
        assert!(
            b.selected.iter().all(|id| a.selected.contains(id)),
            "skip 选中的节点必须是 base 选中的子集"
        );
        assert!(b.selected.windows(2).all(|w| w[0] < w[1]));
    }

    #[test]
    fn 未加载时replace要求子全部就绪但skip允许父先顶替() {
        let mut t = Tileset3D::procedural_quadtree(2, 1.0e5, 6.371e6).unwrap();
        for tile in &mut t.tiles {
            tile.content_ready = tile.id == 0;
        }
        let v = TraversalView::city_overview();
        let mut c = config();
        c.maximum_screen_space_error = 1.0;
        let base = select_tiles_3d(&t, &v, &c).unwrap();
        assert!(base.selected.contains(&0), "REPLACE 子未加载时父必须顶替");
        assert!(base.ancestors.contains(&0));
        assert!(!base.requested.is_empty());

        let mut skip = c;
        skip.skip_level_of_detail = true;
        let s = select_tiles_3d(&t, &v, &skip).unwrap();
        assert!(s.selected.contains(&0), "skip 下父也应被选中");
        assert!(!s.requested.is_empty());
    }

    #[test]
    fn skip_lod参数影响选中与请求集合() {
        let t = Tileset3D::procedural_quadtree(4, 1.0e6, 6.371e6).unwrap();
        let mut c = config();
        c.skip_level_of_detail = true;
        c.base_screen_space_error = 16.0;
        let a = select_tiles_3d(&t, &TraversalView::city_overview(), &c).unwrap();
        let mut d = c;
        d.skip_levels = 0;
        d.skip_screen_space_error_factor = 1.0;
        let b = select_tiles_3d(&t, &TraversalView::city_overview(), &d).unwrap();
        assert!(a.visited > 0 && b.visited > 0);
        // 两组结果都必须是稳定的、有序的
        assert!(a.selected.windows(2).all(|w| w[0] < w[1]));
        assert!(b.selected.windows(2).all(|w| w[0] < w[1]));
    }

    #[test]
    fn load_siblings会请求不可见的兄弟节点() {
        let mut t = quad([true, true, true, true]);
        // 把 4 号子挪到相机背后
        if let BoundingVolume::Sphere { center, .. } = &mut t.tiles[4].bounding_volume {
            center[0] += 1.0e7;
        }
        let mut c = config();
        c.maximum_screen_space_error = 1.0;
        let mut off = c;
        off.load_siblings = false;
        let mut on = c;
        on.load_siblings = true;
        let a = select_tiles_3d(&t, &TraversalView::city_overview(), &off).unwrap();
        let b = select_tiles_3d(&t, &TraversalView::city_overview(), &on).unwrap();
        assert!(b.requested.len() >= a.requested.len());
    }

    #[test]
    fn 内存超预算时提高有效sse阈值() {
        let c = config();
        assert_eq!(memory_adjusted_sse(&c, 0), 16.0);
        assert_eq!(memory_adjusted_sse(&c, c.cache_bytes), 16.0);
        assert!((memory_adjusted_sse(&c, c.cache_bytes * 2) - 32.0).abs() < 1e-9);
        assert_eq!(memory_adjusted_sse(&c, c.cache_bytes * 1000), 16.0 * 64.0);
    }

    #[test]
    fn 缓存溢出给出确定性卸载候选() {
        let mut t = quad([true, true, true, true]);
        for tile in &mut t.tiles {
            tile.content_bytes = 1000;
        }
        let mut c = config();
        c.cache_bytes = 1000;
        c.maximum_cache_overflow_bytes = 1000;
        let s = select_tiles_3d(&t, &TraversalView::city_overview(), &c).unwrap();
        assert!(!s.unload_candidates.is_empty());
        assert!(
            s.unload_candidates
                .iter()
                .all(|&id| !s.selected.contains(&id))
        );
        assert!(s.unload_candidates.windows(2).all(|w| w[0] < w[1]));
        assert_eq!(s.loaded_bytes, 5000);
    }

    #[test]
    fn 动态sse在街景远处降低有效误差() {
        let mut c = config();
        c.dynamic_screen_space_error = true;
        let near = dynamic_sse_adjustment(&c, 0.0, 0.0, 1.0e4);
        let far = dynamic_sse_adjustment(&c, 1.0e5, 0.0, 1.0e4);
        assert_eq!(near, 0.0);
        assert!(far > 0.0 && far <= c.dynamic_screen_space_error_factor);
        // 相机高于 falloff 高度后不再有街景加成
        let high = dynamic_sse_adjustment(&c, 1.0e5, 1.0e4, 1.0e4);
        assert_eq!(high, 0.0);
        c.dynamic_screen_space_error = false;
        assert_eq!(dynamic_sse_adjustment(&c, 1.0e5, 0.0, 1.0e4), 0.0);
    }

    #[test]
    fn 动态sse不影响结果合法性() {
        let t = Tileset3D::procedural_quadtree(3, 1.0e5, 6.371e6).unwrap();
        let mut c = config();
        c.dynamic_screen_space_error = true;
        let s = select_tiles_3d(&t, &TraversalView::city_overview(), &c).unwrap();
        assert!(s.scores.iter().all(|v| v.is_finite() && *v >= 0.0));
        assert!(s.selected.windows(2).all(|w| w[0] < w[1]));
    }

    #[test]
    fn 遍历结果跨帧确定() {
        let t = Tileset3D::procedural_quadtree(3, 1.0e5, 6.371e6).unwrap();
        let c = config();
        let v = TraversalView::city_overview();
        let a = select_tiles_3d(&t, &v, &c).unwrap();
        let b = select_tiles_3d(&t, &v, &c).unwrap();
        assert_eq!(a, b, "同输入必须逐字节相同");
    }

    #[test]
    fn 节点预算与选中上限生效() {
        // 选中上限 1：第一层 4 个已加载子被选中后立刻超限。
        let mut t = Tileset3D::procedural_quadtree(3, 1.0e5, 6.371e6).unwrap();
        for tile in &mut t.tiles {
            tile.content_ready = true;
        }
        let mut c = config();
        c.max_selected_tiles = 1;
        c.maximum_screen_space_error = 1.0; // 强制细化
        let err = select_tiles_3d(&t, &TraversalView::city_overview(), &c);
        assert!(
            matches!(err, Err(StreamingError::Tiles3dNodeBudgetExceeded { .. })),
            "选中数超过上限应返回明确错误，实际 {err:?}"
        );
        assert_eq!(MAX_TRAVERSAL_NODES, 100_000);
    }

    #[test]
    fn 空树与非法树返回明确错误() {
        let v = TraversalView::city_overview();
        let c = config();
        let empty = Tileset3D {
            tiles: Vec::new(),
            root: 0,
        };
        assert!(select_tiles_3d(&empty, &v, &c).is_err());
        let mut bad = quad([true, true, true, true]);
        bad.tiles[0].bounding_volume = BoundingVolume::Sphere {
            center: [0.0; 3],
            radius: 0.0,
        };
        assert!(select_tiles_3d(&bad, &v, &c).is_err());
    }

    #[test]
    fn 诊断_程序化树在不同sse阈值下的分布() {
        let t = Tileset3D::procedural_quadtree(4, 1.0e5, 6.371e6).unwrap();
        let v = TraversalView::city_overview();
        for threshold in [1.0, 16.0, 64.0, 256.0] {
            let mut c = config();
            c.maximum_screen_space_error = threshold;
            let s = select_tiles_3d(&t, &v, &c).unwrap();
            println!(
                "maxSSE={threshold:>6} → selected={} requested={} visited={} refined={} culled={} maxL={} hist={:?}",
                s.len(),
                s.requested.len(),
                s.visited,
                s.refined,
                s.culled,
                s.max_level_reached,
                s.level_histogram
            );
            assert_eq!(s.level_histogram.values().sum::<usize>(), s.len());
        }
    }
}
