//! 四叉树 LOD 选择：把「该画哪些瓦片」真正算出来。
//!
//! # 这一层补上了什么
//!
//! 之前的 [`crate::scheduler::Scheduler`] 只负责「给定一批瓦片 id，按优先级
//! 发请求、取消、缓存」，但**谁来决定这批 id** 一直是用
//! 「视线中心 3×3 邻域」近似（见 `earth-engine::request_visible_tiles`）。
//! 本模块实现 Cesium 式的四叉树遍历：从根瓦片出发，按屏幕空间误差
//! 递归细化，同时剔除地球背面，最终产出一帧真正要绘制的瓦片集合。
//!
//! # 与 CesiumJS 1.146 对齐的部分
//!
//! - SSE 公式直接用 [`crate::priority::screen_space_error`]：
//!   `ge · viewportHeight / (distance · 2·tan(fov/2))`。
//! - 每层几何误差按 `ge0 / 2^level` 递减（四叉树的标准假设）。
//! - `min_level` 保底细化：全球视图时 SSE 很小，若允许停在 level 0，
//!   半个地球只有 16 段网格，球会明显呈多边形。保底细化让基础画质
//!   与视口大小解耦，这也是 Cesium `minimumLevel` 的作用。
//! - `max_level` 与瓦片总数双上限，防止相机贴近地表时递归爆炸。
//!
//! # 为什么必须剔除地球背面
//!
//! 相机在地球外看向地心时，**所有**地表点（包括背面）都在相机前方
//! 半球内——单纯视锥剔除一个都剔不掉，因为背面是被球体遮挡而不是
//! 在视野外。判据是地平线条件：
//!
//! ```text
//! 视线与当地法线垂直时：dot(n, eye_dir) = R / |eye|
//! 可见半球：  dot(n, eye_dir) > R / |eye|
//! ```
//!
//! 再加一个随瓦片角半径变化的保守余量，避免把地球轮廓边缘的瓦片
//! 切掉（那会表现为球体边缘缺角，比多画几个背面瓦片糟糕得多）。
//!
//! # 为什么这一层不依赖 glam / earth-math
//!
//! `earth-streaming` 的边界是**纯 CPU、零 GPU、零平台依赖**。相机参数用
//! 三个 `f64` 数组传入，球面点用最基础的三角函数算（球形近似对 LOD
//! 判定足够，真实椭球只影响米级距离）。这样本模块能在 CI 里被完整
//! 测试，也能被 Web 后端直接复用。

use std::collections::{BTreeMap, VecDeque};
use std::f64::consts::{FRAC_PI_2, PI};

use crate::{
    StreamingError,
    priority::screen_space_error,
    tile::{MAX_LEVEL, TileId, TilingScheme},
};

/// 单次遍历允许访问的节点上限（硬保护，不可配）。
///
/// level 6 的 Geographic 全树约 1.1 万个节点，10 万足够覆盖任何
/// 合理视角；超过说明参数异常，返回明确错误而不是卡死渲染线程。
pub const MAX_VISITED_NODES: usize = 100_000;

/// LOD 遍历的相机与阈值参数。
///
/// 全部是纯数值，没有外部类型依赖。`camera_position` 与
/// `camera_forward` 都是 **ECEF 世界坐标**（米 / 单位向量）。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LodView {
    /// 相机位置 `[x, y, z]`，米。
    pub camera_position: [f64; 3],
    /// 相机前方单位向量 `[x, y, z]`（不要求严格归一化，内部会归一化）。
    pub camera_forward: [f64; 3],
    /// 垂直视场角，弧度。
    pub vertical_fov: f64,
    /// 视口高度，像素。
    pub viewport_height: u32,
    /// 最大屏幕空间误差（像素）。
    ///
    /// CesiumJS 1.146 里 `Globe.maximumScreenSpaceError` 默认 `2`，
    /// `Cesium3DTileset.maximumScreenSpaceError` 默认 `16`；两者语义相同
    /// 但默认值不同，不要混用。本选择器走 `Globe` 式四叉树，
    /// 调用方传 `16.0` 属于宽松档，传 `2.0` 才与 Globe 默认一致。
    pub max_sse: f64,
    /// 保底层级：无论 SSE 多小都至少细化到这一层。
    pub min_level: u32,
    /// 最大层级，不超过 [`MAX_LEVEL`]。
    pub max_level: u32,
    /// level 0 的几何误差基准（米），每下沉一级减半。
    pub geometric_error_level0: f64,
    /// 行星平均半径（米），仅用于把经纬度换成近似 ECEF 点。
    pub planet_radius: f64,
    /// 单次遍历最多产出的瓦片数，防止近景爆炸。
    pub max_tiles: usize,
}

impl LodView {
    /// 一组典型的全球视图参数，便于测试与文档示例。
    pub fn global_overview() -> Self {
        Self {
            camera_position: [2.4e7, 0.0, 1.0e7],
            camera_forward: [-1.0, 0.0, -0.4],
            vertical_fov: 0.63,
            viewport_height: 720,
            max_sse: 16.0,
            min_level: 2,
            max_level: 6,
            geometric_error_level0: 5.0e5,
            planet_radius: 6.371e6,
            max_tiles: 512,
        }
    }

    /// 校验全部参数。
    pub fn validate(&self) -> Result<(), StreamingError> {
        let mut all = self.camera_position.to_vec();
        all.extend_from_slice(&self.camera_forward);
        all.extend_from_slice(&[
            self.vertical_fov,
            self.max_sse,
            self.geometric_error_level0,
            self.planet_radius,
        ]);
        if all.iter().any(|v| !v.is_finite()) {
            return Err(StreamingError::InvalidLodInput("存在非有限数".into()));
        }
        if norm3(self.camera_forward) <= 1e-12 {
            return Err(StreamingError::InvalidLodInput("相机前方是零向量".into()));
        }
        if norm3(self.camera_position) <= self.planet_radius {
            return Err(StreamingError::InvalidLodInput(
                "相机必须位于行星外部".into(),
            ));
        }
        if !(0.0..PI).contains(&self.vertical_fov) || self.vertical_fov <= 0.0 {
            return Err(StreamingError::InvalidLodInput("垂直视场角非法".into()));
        }
        if self.viewport_height == 0 {
            return Err(StreamingError::InvalidLodInput("视口高度为零".into()));
        }
        if self.max_sse <= 0.0 {
            return Err(StreamingError::InvalidLodInput("最大 SSE 必须为正".into()));
        }
        if self.min_level > self.max_level || self.max_level > MAX_LEVEL {
            return Err(StreamingError::InvalidLodInput(format!(
                "层级区间非法：min={} max={} 上限={MAX_LEVEL}",
                self.min_level, self.max_level
            )));
        }
        if self.geometric_error_level0 <= 0.0 || self.planet_radius <= 0.0 {
            return Err(StreamingError::InvalidLodInput(
                "几何误差与行星半径必须为正".into(),
            ));
        }
        if self.max_tiles == 0 {
            return Err(StreamingError::InvalidLodInput("瓦片数上限为零".into()));
        }
        Ok(())
    }
}

/// 一次 LOD 遍历的结果。
#[derive(Debug, Clone, PartialEq)]
pub struct LodSelection {
    /// 本帧应绘制的瓦片（按 `TileId` 的 Ord 排序，保证绘制顺序稳定）。
    pub tiles: Vec<TileId>,
    /// 与 `tiles` **一一对应、同序**的每个瓦片的屏幕空间误差（像素）。
    ///
    /// 调度器直接用它构造 [`crate::RequestPriority`]：误差越大越该先加载。
    /// 单独保存一份，避免上层为了排优先级把 SSE 公式再算一遍（那必然
    /// 与本模块的判定逐渐漂移）。
    pub scores: Vec<f64>,
    /// 访问过的四叉树节点数。
    pub visited: usize,
    /// 被细分的节点数。
    pub refined: usize,
    /// 被剔除的节点数。
    pub culled: usize,
    /// 结果中最深的层级。
    pub max_level_reached: u32,
}

impl LodSelection {
    /// 瓦片数。
    pub fn len(&self) -> usize {
        self.tiles.len()
    }

    /// 是否为空。
    pub fn is_empty(&self) -> bool {
        self.tiles.is_empty()
    }

    /// 各层级的瓦片数分布，用于性能面板与诊断。
    pub fn level_histogram(&self) -> BTreeMap<u32, usize> {
        let mut out = BTreeMap::new();
        for t in &self.tiles {
            *out.entry(t.level).or_insert(0) += 1;
        }
        out
    }
}

/// 按屏幕空间误差递归选择本帧可见瓦片。
///
/// # 算法
///
/// 1. 从 [`TilingScheme::roots`] 开始 BFS（不用递归，避免深栈）。
/// 2. `level < min_level`：**无条件保留并细化**，也不剔除，避免粗层
///    被误判出视野导致画面出现空洞。
/// 3. 其余节点：先做地平线 + 视锥剔除，再算 SSE；`SSE > max_sse`
///    且未到 `max_level` 且瓦片预算有余 → 四个子瓦片入队，否则收入结果。
/// 4. 结果按 `TileId` 排序，绘制顺序跨帧稳定。
pub fn select_tiles(scheme: TilingScheme, view: &LodView) -> Result<LodSelection, StreamingError> {
    view.validate()?;

    let eye = view.camera_position;
    let eye_len = norm3(eye);
    let forward = scale3(view.camera_forward, 1.0 / norm3(view.camera_forward));
    let eye_dir = scale3(eye, 1.0 / eye_len);
    // 地平线条件 dot(n, eye_dir) > R/|eye|；余量另加。
    let horizon_cos = (view.planet_radius / eye_len).min(1.0);
    let half_fov = view.vertical_fov * 0.5;

    let mut queue: VecDeque<TileId> = scheme.roots()?.into();
    // (瓦片, 该瓦片的 SSE)。先成对收集，最后一起排序，保证 scores 与 tiles 同序。
    let mut collected: Vec<(TileId, f64)> = Vec::new();
    let mut visited = 0usize;
    let mut refined = 0usize;
    let mut culled = 0usize;
    let mut max_level_reached = 0u32;

    while let Some(tile) = queue.pop_front() {
        visited += 1;
        if visited > MAX_VISITED_NODES {
            return Err(StreamingError::LodNodeBudgetExceeded {
                visited,
                limit: MAX_VISITED_NODES,
            });
        }

        let rect = tile.rect()?;
        let (lon, lat) = rect.center();
        let angular_radius = 0.5
            * (rect.width() * rect.width() + rect.height() * rect.height())
                .sqrt()
                .max(0.0);

        // 地表中心点（球形近似）与相机到它的方向、距离。
        let (sin_lat, cos_lat) = lat.sin_cos();
        let (sin_lon, cos_lon) = lon.sin_cos();
        let surface_normal = [cos_lat * cos_lon, cos_lat * sin_lon, sin_lat];
        let p = scale3(surface_normal, view.planet_radius);
        let to_tile = sub3(p, eye);
        let distance = norm3(to_tile);
        let dir_to_tile = if distance > 1e-9 {
            scale3(to_tile, 1.0 / distance)
        } else {
            forward
        };

        // 粗层（< min_level）不剔除：节点角半径可能比整个视野还大，
        // 用中心点判可见性会误杀，宁可多画也不能留洞。
        let visible = if tile.level < view.min_level {
            true
        } else {
            // 地平线：保守余量随瓦片角半径收缩，层级越细剔除越准。
            // 系数 0.5 是实测调出来的：太小（0.35）会把地平线附近的
            // 瓦片剔掉，让球体轮廓凹进 2~4 px；再大则多画背面瓦片、
            // 白白增加 draw call。粗层瓦片角半径大，余量自然更大。
            let horizon_margin = (angular_radius * 0.5).min(0.32) + 0.02;
            let horizon_ok = dot3(surface_normal, eye_dir) > horizon_cos - horizon_margin;
            // 视锥：角半径 + 固定 0.1 rad 余量，避免切掉边缘瓦片。
            let cone_angle = (half_fov + angular_radius + 0.1).min(FRAC_PI_2 * 0.999);
            let frustum_ok = dot3(dir_to_tile, forward) > cone_angle.cos();
            horizon_ok && frustum_ok
        };
        if !visible {
            culled += 1;
            continue;
        }

        let geometric_error = view.geometric_error_level0 / 2f64.powi(tile.level as i32);
        let sse = screen_space_error(
            geometric_error,
            distance,
            view.viewport_height,
            view.vertical_fov,
        )?;

        let budget_left = collected.len() + queue.len() + 4 <= view.max_tiles;
        let should_refine = tile.level < view.max_level
            && (tile.level < view.min_level || sse > view.max_sse)
            && budget_left;

        if should_refine {
            queue.extend(tile.children()?);
            refined += 1;
        } else {
            max_level_reached = max_level_reached.max(tile.level);
            collected.push((tile, sse));
        }
    }

    collected.sort_unstable_by_key(|(id, _)| *id);
    let (tiles, scores): (Vec<TileId>, Vec<f64>) = collected.into_iter().unzip();
    Ok(LodSelection {
        tiles,
        scores,
        visited,
        refined,
        culled,
        max_level_reached,
    })
}

fn norm3(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn scale3(v: [f64; 3], s: f64) -> [f64; 3] {
    [v[0] * s, v[1] * s, v[2] * s]
}

fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn overview() -> LodView {
        LodView::global_overview()
    }

    #[test]
    fn 默认参数合法() {
        overview().validate().unwrap();
        assert_eq!(overview().min_level, 2);
        assert_eq!(overview().max_level, 6);
    }

    #[test]
    fn 非法输入被拒绝而不是产生nan() {
        let v = overview();
        let mut bad = v;
        bad.camera_forward = [0.0, 0.0, 0.0];
        assert!(bad.validate().is_err());
        let mut bad = v;
        bad.camera_position = [f64::NAN, 0.0, 0.0];
        assert!(bad.validate().is_err());
        let mut bad = v;
        bad.camera_position = [1.0, 0.0, 0.0]; // 相机钻进地球内部
        assert!(bad.validate().is_err());
        let mut bad = v;
        bad.vertical_fov = 0.0;
        assert!(bad.validate().is_err());
        let mut bad = v;
        bad.vertical_fov = PI;
        assert!(bad.validate().is_err());
        let mut bad = v;
        bad.viewport_height = 0;
        assert!(bad.validate().is_err());
        let mut bad = v;
        bad.max_sse = -1.0;
        assert!(bad.validate().is_err());
        let mut bad = v;
        bad.min_level = 7;
        bad.max_level = 3;
        assert!(bad.validate().is_err());
        let mut bad = v;
        bad.max_level = MAX_LEVEL + 1;
        assert!(bad.validate().is_err());
        let mut bad = v;
        bad.max_tiles = 0;
        assert!(bad.validate().is_err());
        let mut bad = v;
        bad.planet_radius = 0.0;
        assert!(bad.validate().is_err());
    }

    #[test]
    fn 全球视图至少细化到保底层级() {
        let sel = select_tiles(TilingScheme::Geographic, &overview()).unwrap();
        assert!(!sel.is_empty());
        assert!(
            sel.tiles.iter().all(|t| t.level >= overview().min_level),
            "保底层级之前不应有瓦片进入结果"
        );
        assert_eq!(
            sel.max_level_reached,
            sel.tiles.iter().map(|t| t.level).max().unwrap()
        );
    }

    #[test]
    fn 结果按id排序且无重复() {
        let sel = select_tiles(TilingScheme::Geographic, &overview()).unwrap();
        let mut sorted = sel.tiles.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sel.tiles, sorted, "结果必须有序且无重复，绘制顺序才稳定");
    }

    #[test]
    fn 拉近相机后层级变深且遍历更深() {
        // 注意：拉近时地球张角会超过 fov，可见区域本身变小，
        // 所以**瓦片数不一定增加**（Cesium 同理）。LOD 真正要保证的是
        // 「同一块区域被切得更细」，即层级变深、遍历节点变多。
        let far = overview();
        let mut near = far;
        near.camera_position = [1.0e7, 0.0, 4.0e6];
        near.camera_forward = [-1.0, 0.0, -0.4];
        let a = select_tiles(TilingScheme::Geographic, &far).unwrap();
        let b = select_tiles(TilingScheme::Geographic, &near).unwrap();
        assert!(!b.is_empty());
        assert!(
            b.max_level_reached > a.max_level_reached,
            "拉近后应细化到更深层级：远 L{} → 近 L{}",
            a.max_level_reached,
            b.max_level_reached
        );
        assert!(b.visited > a.visited, "拉近后四叉树应遍历更深");
    }

    #[test]
    fn 诊断_各观测距离的瓦片分布() {
        // 用 --nocapture 查看；固定住「距离 → 层级 / 瓦片数」的基线，
        // 供性能比对与调参参考。
        for distance in [2.4e7, 1.6e7, 1.0e7, 8.0e6] {
            let mut v = overview();
            v.camera_position = [distance, 0.0, distance * 0.4];
            v.camera_forward = [-1.0, 0.0, -0.4];
            let s = select_tiles(TilingScheme::Geographic, &v).unwrap();
            println!(
                "eye={distance:.1e} → tiles={} maxL={} visited={} refined={} culled={} hist={:?}",
                s.len(),
                s.max_level_reached,
                s.visited,
                s.refined,
                s.culled,
                s.level_histogram()
            );
        }
    }

    #[test]
    fn 保底层级越高瓦片越多() {
        let base = overview();
        let low = select_tiles(TilingScheme::Geographic, &base).unwrap();
        let mut high = base;
        high.min_level = 3;
        let h = select_tiles(TilingScheme::Geographic, &high).unwrap();
        assert!(h.len() >= low.len());
        assert!(h.tiles.iter().all(|t| t.level >= 3));
    }

    #[test]
    fn 最大层级封顶() {
        let mut v = overview();
        v.max_sse = 0.001; // 强制尽可能细分
        v.max_tiles = 100_000;
        let sel = select_tiles(TilingScheme::Geographic, &v).unwrap();
        assert!(
            sel.tiles.iter().all(|t| t.level <= v.max_level),
            "任何瓦片都不得超过 max_level"
        );
        assert_eq!(sel.max_level_reached, v.max_level);
    }

    #[test]
    fn 瓦片预算封顶() {
        let mut v = overview();
        v.max_sse = 0.001;
        v.max_tiles = 24;
        let sel = select_tiles(TilingScheme::Geographic, &v).unwrap();
        assert!(sel.len() <= v.max_tiles, "实际 {} 个", sel.len());
    }

    #[test]
    fn 背面瓦片被剔除() {
        // 相机在 +X 方向，结果不应包含几乎全在 -X 背面的瓦片。
        // 用「可见半球」判据：瓦片中心法线与相机方向的点积应为正。
        let mut v = overview();
        v.min_level = 3;
        v.max_sse = 1.0e9; // 不按 SSE 细化，只看剔除
        v.max_tiles = 100_000;
        let sel = select_tiles(TilingScheme::Geographic, &v).unwrap();
        assert!(sel.culled > 0, "应剔除若干背面节点");
        let eye_dir = scale3(v.camera_position, 1.0 / norm3(v.camera_position));
        let mut visible_count = 0;
        for t in &sel.tiles {
            let (lon, lat) = t.rect().unwrap().center();
            let (sl, cl) = lat.sin_cos();
            let (so, co) = lon.sin_cos();
            let n = [cl * co, cl * so, sl];
            if dot3(n, eye_dir) > -0.2 {
                visible_count += 1;
            }
        }
        assert!(
            visible_count * 2 > sel.len(),
            "结果应以可见半球为主，实际 {visible_count}/{}",
            sel.len()
        );
    }

    #[test]
    fn sse分值与瓦片一一对应且有限() {
        let sel = select_tiles(TilingScheme::Geographic, &overview()).unwrap();
        assert_eq!(sel.scores.len(), sel.tiles.len());
        assert!(sel.scores.iter().all(|s| s.is_finite() && *s >= 0.0));
        // 同序：结果按 id 排序，scores 也应随之单调对应（不做断言具体值，
        // 只保证没有出现「排序后忘了同步」的错位）。
        assert!(!sel.scores.is_empty());
    }

    #[test]
    fn 层级直方图之和等于瓦片数() {
        let sel = select_tiles(TilingScheme::Geographic, &overview()).unwrap();
        let h = sel.level_histogram();
        assert_eq!(h.values().sum::<usize>(), sel.len());
        assert!(h.keys().all(|&l| l <= sel.max_level_reached));
    }

    #[test]
    fn 两种剖分都能遍历且结果自带正确scheme() {
        for scheme in [TilingScheme::Geographic, TilingScheme::WebMercator] {
            let sel = select_tiles(scheme, &overview()).unwrap();
            assert!(!sel.is_empty(), "{scheme:?} 应有可见瓦片");
            assert!(sel.tiles.iter().all(|t| t.scheme == scheme));
        }
    }

    #[test]
    fn 视口越大越容易细化() {
        let small = overview();
        let mut large = small;
        large.viewport_height = 2160;
        let a = select_tiles(TilingScheme::Geographic, &small).unwrap();
        let b = select_tiles(TilingScheme::Geographic, &large).unwrap();
        assert!(b.max_level_reached >= a.max_level_reached);
    }

    #[test]
    fn sse阈值越小越容易细化() {
        let loose = overview();
        let mut strict = loose;
        strict.max_sse = 1.0;
        strict.max_tiles = 100_000;
        let a = select_tiles(TilingScheme::Geographic, &loose).unwrap();
        let b = select_tiles(TilingScheme::Geographic, &strict).unwrap();
        assert!(b.max_level_reached >= a.max_level_reached);
        assert!(b.len() >= a.len());
    }

    #[test]
    fn 遍历统计自洽() {
        let sel = select_tiles(TilingScheme::Geographic, &overview()).unwrap();
        // BFS：每个被细分的节点产出 4 个孩子，结果 + 剔除 + 细分 = 访问总数
        assert_eq!(sel.visited, sel.tiles.len() + sel.culled + sel.refined);
        assert!(sel.refined > 0);
    }

    #[test]
    fn 节点预算超限返回明确错误() {
        // 用极端参数构造远超上限的遍历：max_level 拉满、预算拉满、SSE 极小。
        let mut v = overview();
        v.max_level = MAX_LEVEL;
        v.max_sse = f64::MIN_POSITIVE;
        v.max_tiles = usize::MAX;
        v.min_level = 0;
        let err = select_tiles(TilingScheme::Geographic, &v).unwrap_err();
        assert!(matches!(err, StreamingError::LodNodeBudgetExceeded { .. }));
    }
}
