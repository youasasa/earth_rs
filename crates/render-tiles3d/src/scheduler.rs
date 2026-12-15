//! 瓦片调度器：**按 SSE 只加载可见瓦片**。
//!
//! # 和加载器的区别
//!
//! `loader::load_tileset` 是「一次性把整棵树读进来」——适合离线预览、
//! 小数据。真实场景的 tileset 可能有**几万个瓦片**，全读进来内存撑爆。
//!
//! 调度器只加载「当前看得见的」：每帧按相机算 SSE，决定要哪些瓦片，
//! 发请求；加载完的进缓存；离得远的按 LRU 释放。
//!
//! # 对应
//!
//! - Cesium：`Cesium3DTileset.update` 里的请求调度
//! - `geo-tiles/src/traverse.rs` 的 `TileStatus` 接口（我们复用了同样的思路）
//!
//! # 一帧的流程（Cesium 的 `requestTiles` + `processTiles`）
//!
//! ```text
//! 1. traverse(相机, 已加载集)   → 要画哪些瓦片
//! 2. 对每个「要画但没加载」的瓦片 → 发请求
//! 3. 收到内容 → 加载进缓存
//! 4. 缓存超限 → 释放最久未用的
//! ```
//!
//! # 两条硬约束（错了就出画面问题）
//!
//! 1. **子瓦片没加载 → 回退画父**（在 `lod::traverse` 里做）——
//!    保证可见集永远是「不重叠的完整覆盖」，不会出现空洞
//! 2. **父瓦片被回退画时，不重复加载子瓦片**——
//!    否则同一块区域反复请求，带宽爆炸
//!
//! # 当前是同步的
//!
//! 调度器暴露的是「**状态机**」接口，不自己做 IO：
//! - [`TileScheduler::update`] 算出要加载哪些瓦片
//! - 调用方去读文件（这里给了 `load_from_disk` 辅助）
//! - [`TileScheduler::on_loaded`] 通知加载完成
//!
//! 这样 web 端的 `fetch`（异步）或原生端的线程池都能接进来。
//! **这样设计是为了不锁死 IO 模型**——Cesium 也是把「选瓦片」和
//! 「发请求」分成两步。

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use crate::loader::{LoadError, load_content_to_scene};
use crate::lod::{CameraState, TileStatus, TraverseConfig, VisibleTile};
use crate::tileset::{Tile, Tileset};

/// 调度器配置。
#[derive(Debug, Clone, Copy)]
pub struct SchedulerConfig {
    /// SSE 阈值（像素）。越小越精细、瓦片越多。
    pub maximum_screen_space_error: f64,
    /// 最多同时保留多少个瓦片（LRU 释放阈值）。
    ///
    /// 这是**总内存保护**：超过就释放最久未画的。
    /// 0 表示不限制（不推荐）。
    pub max_cached_tiles: usize,
    /// 一帧最多发多少个新请求（带宽保护）。
    ///
    /// 相机快速移动时会瞬间产生大量可见瓦片——不限速会打爆带宽。
    /// Cesium 也有这个（`Cesium3DTileset.maximumMemoryUsage` 一类）。
    pub max_requests_per_frame: usize,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            maximum_screen_space_error: 16.0,
            max_cached_tiles: 256,
            max_requests_per_frame: 32,
        }
    }
}

/// 瓦片内容的加载状态。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TileState {
    /// 还没请求。
    NotRequested,
    /// 请求已发，等结果。
    Loading,
    /// 加载成功。
    Loaded,
    /// 加载失败（不再重试）。
    Failed(String),
}

/// 一个瓦片的缓存条目。
#[derive(Debug, Clone)]
pub struct CacheEntry {
    /// 状态。
    pub state: TileState,
    /// 几何句柄（`Loaded` 时有效）。
    pub geometry: Option<render_core::Handle>,
    /// 最近一次被用到是**第几帧**（LRU 用）。
    pub last_used_frame: u64,
}

/// 调度器。
pub struct TileScheduler {
    /// tileset 的根瓦片（带着 id）。
    root: Tile,
    /// tileset 目录（拼接 content.uri）。
    dir: PathBuf,
    /// 配置。
    config: SchedulerConfig,
    /// 每个瓦片的缓存条目（按 id）。
    entries: HashMap<String, CacheEntry>,
    /// 当前帧号（每次 `update` 自增）。
    frame: u64,
    /// 统计。
    stats: SchedulerStats,
}

/// 调度统计。
#[derive(Debug, Clone, Default)]
pub struct SchedulerStats {
    /// 累计发出的请求数。
    pub requests_total: usize,
    /// 累计加载成功数。
    pub loaded_total: usize,
    /// 累计失败数。
    pub failed_total: usize,
    /// 累计释放（LRU）数。
    pub evicted_total: usize,
}

/// 一帧的调度结果。
#[derive(Debug, Clone, Default)]
pub struct FrameUpdate {
    /// 本帧要画的瓦片 id（**已加载的**）。
    ///
    /// 这些是「可见集」——它们是**不重叠的完整覆盖**（回退机制保证）。
    pub visible: Vec<String>,
    /// 本帧**需要新发请求**的瓦片 id（算上带宽限速之后）。
    pub to_request: Vec<String>,
    /// 因带宽限速**留到下一帧**再请求的瓦片 id。
    pub deferred: Vec<String>,
}

impl TileScheduler {
    /// 从 tileset 建调度器。
    ///
    /// `root` 的 id 必须已经分配（`assign_ids("0")`）——
    /// 通常由 `load_tileset` 或者这里调用。
    pub fn new(root: Tile, dir: impl Into<PathBuf>, config: SchedulerConfig) -> Self {
        Self {
            root,
            dir: dir.into(),
            config,
            entries: HashMap::new(),
            frame: 0,
            stats: SchedulerStats::default(),
        }
    }

    /// 从 tileset.json 建调度器。
    pub fn from_tileset_file(
        tileset_path: &Path,
        config: SchedulerConfig,
    ) -> Result<Self, LoadError> {
        let text = std::fs::read_to_string(tileset_path).map_err(|source| LoadError::Io {
            path: tileset_path.display().to_string(),
            source,
        })?;
        let tileset: Tileset = serde_json::from_str(&text)?;
        let mut root = tileset.root.ok_or(LoadError::NoRoot)?;
        root.assign_ids("0");
        let dir = tileset_path
            .parent()
            .unwrap_or(Path::new("."))
            .to_path_buf();
        Ok(Self::new(root, dir, config))
    }

    /// 根瓦片（诊断用）。
    pub fn root(&self) -> &Tile {
        &self.root
    }

    /// 配置。
    pub fn config(&self) -> &SchedulerConfig {
        &self.config
    }

    /// 统计。
    pub fn stats(&self) -> &SchedulerStats {
        &self.stats
    }

    /// 当前缓存条目数。
    pub fn cached_count(&self) -> usize {
        self.entries.len()
    }

    /// 本帧号。
    pub fn frame(&self) -> u64 {
        self.frame
    }

    /// 某个瓦片的缓存条目（诊断用）。
    pub fn entry(&self, id: &str) -> Option<&CacheEntry> {
        self.entries.get(id)
    }

    /// 取一个瓦片的**几何句柄**（已加载时）。
    ///
    /// 渲染时用它确定「这个瓦片 id 对应场景里的哪个几何」。
    pub fn geometry_of(&self, id: &str) -> Option<render_core::Handle> {
        self.entries.get(id).and_then(|e| e.geometry)
    }

    /// **一帧调度**：算出要画谁、要请求谁，并处理 LRU 释放。
    ///
    /// 这是调度器的核心。返回的 [`FrameUpdate::visible`] 就是本帧
    /// 应该画的瓦片 id 列表。
    pub fn update(&mut self, camera: &CameraState) -> FrameUpdate {
        self.frame += 1;

        // 1. 遍历：用「当前已加载集」当 status。
        //
        //    这样「子瓦片没加载 → 回退画父」就会生效（见 lod.rs）。
        // **`is_ready` 语义：Loaded 或 Failed 都算「有结果了」**。
        //
        // 这里必须包含 `Failed`：否则 `all_children_loaded` 会因为
        // 一个坏瓦片（如 pnts）永远返回 false → 父永远细化不了。
        // 这条是整个调度器最容易踩的坑（`web/tiles3d` 实测踩到）。
        let ready: HashSet<String> = self
            .entries
            .iter()
            .filter(|(_, e)| matches!(e.state, TileState::Loaded | TileState::Failed(_)))
            .map(|(id, _)| id.clone())
            .collect();

        let cfg = TraverseConfig {
            maximum_screen_space_error: self.config.maximum_screen_space_error,
            max_depth: 32,
        };
        let visible: Vec<VisibleTile> = crate::lod::traverse(
            &[&self.root],
            camera,
            &cfg,
            crate::wgs84::geodetic_to_ecef,
            &|id: &str| ready.contains(id),
        );

        // 2. 收集「可见但没加载」的瓦片 → 发请求。
        //
        //    注意：**只请求「可见集里的」**。可见集里没加载的瓦片，
        //    意味着它的父被画了（回退）——此时应该请求**子**，
        //    这样下一帧才能细化。
        //
        //    等等——可见集里的瓦片都是「已加载的」或「回退后的父」。
        //    真正要请求的是「**应该细化但被回退的那些子瓦片**」。
        //
        //    所以这里要重新算一遍：对可见集里每个瓦片，如果它「本应细化
        //    但因子瓦片没加载而回退了」，就把它的子瓦片放进请求队列。
        let mut to_request: Vec<String> = Vec::new();
        let mut seen: HashSet<String> = HashSet::new();

        for v in &visible {
            let tile = v.tile;
            // 这个瓦片本应细化吗？（SSE 超过阈值 + 有子 + 没到深度上限）
            let wants_refine =
                v.sse > self.config.maximum_screen_space_error && !tile.children.is_empty();

            if wants_refine {
                // 子瓦片没加载 → 请求它们。
                for c in &tile.children {
                    if self.needs_request(&c.id) && seen.insert(c.id.clone()) {
                        to_request.push(c.id.clone());
                    }
                }
            }
        }

        // 3. 更新 last_used_frame（LRU 用）。
        //    先把 id 收集成 owned（避免 `visible` 借着 `self.root`）。
        let visible_ids: Vec<String> = visible.iter().map(|v| v.tile.id.clone()).collect();
        for id in &visible_ids {
            if let Some(e) = self.entries.get_mut(id) {
                e.last_used_frame = self.frame;
            }
        }

        // 4. 带宽限速：只发前 N 个，剩下的留给下一帧。
        let deferred: Vec<String> = if to_request.len() > self.config.max_requests_per_frame {
            to_request.split_off(self.config.max_requests_per_frame)
        } else {
            Vec::new()
        };

        // 5. 标记状态为 Loading。
        for id in &to_request {
            self.entries.insert(
                id.clone(),
                CacheEntry {
                    state: TileState::Loading,
                    geometry: None,
                    last_used_frame: self.frame,
                },
            );
            self.stats.requests_total += 1;
        }

        // 6. LRU 释放。
        self.evict_if_needed();

        FrameUpdate {
            visible: visible_ids,
            to_request,
            deferred,
        }
    }

    /// 这个瓦片需要发请求吗？
    fn needs_request(&self, id: &str) -> bool {
        match self.entries.get(id) {
            None => true,
            Some(e) => e.state == TileState::NotRequested,
        }
    }

    /// 标记加载完成。
    ///
    /// 调用方读完文件（或异步 fetch 回来）后调这个。
    pub fn on_loaded(&mut self, id: &str, geometry: render_core::Handle) {
        if let Some(e) = self.entries.get_mut(id) {
            e.state = TileState::Loaded;
            e.geometry = Some(geometry);
            self.stats.loaded_total += 1;
        }
    }

    /// 标记加载失败（不再重试）。
    pub fn on_failed(&mut self, id: &str, reason: impl Into<String>) {
        if let Some(e) = self.entries.get_mut(id) {
            e.state = TileState::Failed(reason.into());
            self.stats.failed_total += 1;
        }
    }

    /// 按 LRU 释放：超过 `max_cached_tiles` 时，丢掉最久没用到的。
    ///
    /// **不释放正在 Loading 的**：它们马上就会完成，丢了又要重发请求。
    fn evict_if_needed(&mut self) {
        let max = self.config.max_cached_tiles;
        if max == 0 || self.entries.len() <= max {
            return;
        }

        // 收集可释放的候选：(id, last_used_frame)。
        let mut candidates: Vec<(String, u64)> = self
            .entries
            .iter()
            .filter(|(_, e)| !matches!(e.state, TileState::Loading))
            .map(|(id, e)| (id.clone(), e.last_used_frame))
            .collect();
        // 最久未用的排前面。
        candidates.sort_by_key(|(_, f)| *f);

        let need = self.entries.len() - max;
        for (id, _) in candidates.into_iter().take(need) {
            self.entries.remove(&id);
            self.stats.evicted_total += 1;
        }
    }

    /// **同步加载**：从磁盘读内容并进缓存。
    ///
    /// 这是给「原生端、测试」用的便捷路径。
    /// web 端请用 [`Self::update`] 拿到 id 后自己 fetch，
    /// 再调 [`Self::on_loaded`] / [`Self::on_failed`]。
    ///
    /// 返回加载到的几何句柄（失败则 None）。
    pub fn load_from_disk(
        &mut self,
        scene: &mut render_core::Scene,
        resources: &mut render_core::Resources,
        id: &str,
    ) -> Option<render_core::Handle> {
        // 找到瓦片拿 content.uri。
        let Some(tile) = find_tile(&self.root, id) else {
            self.on_failed(id, "找不到瓦片");
            return None;
        };
        // 单 content + multiple_contents 的 contents 都加载。
        let mut uris: Vec<String> = Vec::new();
        if let Some(uri) = tile.content.as_ref().and_then(|c| c.uri.clone()) {
            uris.push(uri);
        }
        for c in &tile.contents {
            if let Some(uri) = c.uri.clone() {
                uris.push(uri);
            }
        }
        if uris.is_empty() {
            self.on_failed(id, "没有 content.uri");
            return None;
        }

        // **累积 transform**：这个瓦片以及它所有祖先的 `transform` 乘积。
        let transform = find_tile_transform(&self.root, id);
        let mut last: Option<render_core::Handle> = None;
        let mut err: Option<String> = None;
        for uri in &uris {
            let path = self.dir.join(uri);
            match load_content_to_scene(&path, transform, tile.geometric_error, scene, resources) {
                Ok(handle) => last = Some(handle),
                Err(e) => {
                    err = Some(e);
                    break;
                }
            }
        }
        if let Some(e) = err {
            self.on_failed(id, e);
            return None;
        }
        if let Some(handle) = last {
            self.on_loaded(id, handle);
            Some(handle)
        } else {
            self.on_failed(id, "没有内容");
            None
        }
    }
}

/// 按 id 在树里找瓦片。
fn find_tile<'a>(root: &'a Tile, id: &str) -> Option<&'a Tile> {
    if root.id == id {
        return Some(root);
    }
    for c in &root.children {
        if let Some(t) = find_tile(c, id) {
            return Some(t);
        }
    }
    None
}

/// 求某个瓦片的**累积变换**（根 → 该瓦片一路的 `transform` 乘积）。
///
/// 3D Tiles 的 `transform` 作用在**子树**上：子瓦片要继承父瓦片的
/// 变换。所以累乘下来才是该瓦片内容的最终在世界里的姿态。
///
/// 定义在 id 唯一（`assign_ids` 保证）的前提下——路径上找不到就
/// 返回单位矩阵（与「没有 transform」等价）。
fn find_tile_transform(root: &Tile, id: &str) -> glam::DMat4 {
    fn walk(t: &Tile, id: &str, acc: glam::DMat4) -> Option<glam::DMat4> {
        let here = match &t.transform {
            Some(m) => acc * glam::DMat4::from_cols_array(m),
            None => acc,
        };
        if t.id == id {
            return Some(here);
        }
        for c in &t.children {
            if let Some(x) = walk(c, id, here) {
                return Some(x);
            }
        }
        None
    }
    walk(root, id, glam::DMat4::IDENTITY).unwrap_or(glam::DMat4::IDENTITY)
}

impl TileStatus for TileScheduler {
    fn has_data(&self, id: &str) -> bool {
        self.entries
            .get(id)
            .map(|e| e.state == TileState::Loaded)
            .unwrap_or(false)
    }

    /// **已加载或已失败都算「ready」**。
    ///
    /// 失败（文件缺失、pnts 不支持）的瓦片再也不会来了——
    /// 不该阻塞父瓦片细化。否则一个坏瓦片会拖垮整棵树。
    fn is_ready(&self, id: &str) -> bool {
        self.entries
            .get(id)
            .map(|e| matches!(e.state, TileState::Loaded | TileState::Failed(_)))
            .unwrap_or(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tileset::BoundingVolume;
    use glam::DVec3;

    /// 造一棵「根 + 4 个子」的树（子都带 id）。
    fn make_tree() -> Tile {
        let mut root = Tile {
            bounding_volume: BoundingVolume {
                sphere: Some(vec![0.0, 0.0, 0.0, 100.0]),
                ..Default::default()
            },
            geometric_error: 1000.0,
            refine: Some("REPLACE".into()),
            children: (0..4)
                .map(|i| Tile {
                    bounding_volume: BoundingVolume {
                        sphere: Some(vec![(i as f64 - 1.5) * 50.0, 0.0, 0.0, 20.0]),
                        ..Default::default()
                    },
                    geometric_error: 100.0,
                    ..Default::default()
                })
                .collect(),
            ..Default::default()
        };
        root.assign_ids("0");
        root
    }

    /// 相机离得很远 → 全部 SSE 都小 → 只画根（不需要请求子）。
    #[test]
    fn 远处只画根不请求() {
        let mut s = TileScheduler::new(make_tree(), ".", SchedulerConfig::default());
        let cam = CameraState::new(DVec3::new(1e9, 0.0, 0.0), 1080.0, 1.0);
        let u = s.update(&cam);
        // 可见集 = 根（没加载过 —— 注意：根没加载，所以它也是「要画但没加载」）。
        // 但我们的实现里，根在 visible 里（因为它是最粗的）。
        assert!(u.visible.contains(&"0".to_string()), "远处画根");
        assert!(u.to_request.is_empty(), "远处不需要请求子瓦片");
    }

    /// 相机很近 → SSE 大 → 要请求 4 个子瓦片。
    #[test]
    fn 近处请求子瓦片() {
        let mut s = TileScheduler::new(make_tree(), ".", SchedulerConfig::default());
        let cam = CameraState::new(DVec3::new(10.0, 0.0, 0.0), 1080.0, 1.0);
        let u = s.update(&cam);
        assert!(!u.to_request.is_empty(), "近处应请求子瓦片");
        // 4 个子都应该在请求里（它们都可见 —— 这里简化了，不筛视锥）。
        assert!(
            u.to_request.iter().any(|id| id.starts_with("0/")),
            "请求的应是子瓦片 id（0/N），实际 {:?}",
            u.to_request
        );
    }

    /// **带宽限速**：一次最多发 `max_requests_per_frame` 个。
    #[test]
    fn 带宽限速生效() {
        let mut s = TileScheduler::new(
            make_tree(),
            ".",
            SchedulerConfig {
                max_requests_per_frame: 2,
                ..Default::default()
            },
        );
        let cam = CameraState::new(DVec3::new(10.0, 0.0, 0.0), 1080.0, 1.0);
        let u = s.update(&cam);
        assert_eq!(u.to_request.len(), 2, "最多发 2 个请求");
        assert!(!u.deferred.is_empty(), "剩下的应进 deferred");
    }

    /// **被限速推迟的瓦片，下一帧必须重新被收集**。
    ///
    /// # 这条为什么要有
    ///
    /// `deferred` 只是「这一帧没发出去的」，调度器**没有**把它存起来
    /// 下一帧再发。它是靠「没写进 entries → `needs_request` 仍为 true
    /// → 下一帧重新收集」来工作的。
    ///
    /// 如果哪天有人给 `deferred` 的瓦片也写 entries（标成 Loading），
    /// 那它们就永远发不出去（Loading 不会被 `needs_request` 选中）。
    #[test]
    fn 被限速推迟的瓦片下一帧重新收集() {
        let mut s = TileScheduler::new(
            make_tree(),
            ".",
            SchedulerConfig {
                max_requests_per_frame: 2,
                ..Default::default()
            },
        );
        let cam = CameraState::new(DVec3::new(10.0, 0.0, 0.0), 1080.0, 1.0);

        let u1 = s.update(&cam);
        assert_eq!(u1.to_request.len(), 2, "第一帧限速 2 个");
        assert_eq!(u1.deferred.len(), 2, "剩下 2 个被推迟");

        // **第一帧没加载任何东西**（模拟异步 IO 还没回来）。
        // 第二帧：被推迟的那些应该重新出现在 to_request 里。
        let u2 = s.update(&cam);
        assert!(
            !u2.to_request.is_empty(),
            "第二帧应重新收集被推迟的瓦片，实际 {:?}",
            u2.to_request
        );
        // 且应该是第一帧 deferred 里的那些。
        for id in &u1.deferred {
            assert!(
                u2.to_request.contains(id) || u1.to_request.contains(id),
                "瓦片 {id} 被推迟后应重新出现"
            );
        }
    }

    /// **回退**：子瓦片没加载时，可见集里应该是根。
    #[test]
    fn 子没加载时可见集是根() {
        let mut s = TileScheduler::new(make_tree(), ".", SchedulerConfig::default());
        let cam = CameraState::new(DVec3::new(10.0, 0.0, 0.0), 1080.0, 1.0);

        // 第一帧：还没加载任何东西 → 可见集是根。
        let u = s.update(&cam);
        assert_eq!(u.visible, vec!["0".to_string()], "没加载时应回退画根");

        // 手动标记 4 个子都已加载。
        for i in 0..4 {
            s.on_loaded(&format!("0/{i}"), render_core::Handle::INVALID);
        }

        // 第二帧：子都加载了 → 细化到子。
        let u2 = s.update(&cam);
        assert!(
            u2.visible.iter().all(|id| id.starts_with("0/")),
            "子加载后应细化，实际 {:?}",
            u2.visible
        );
    }

    /// **LRU 释放**：超过上限时必须**真的**把缓存压回上限。
    ///
    /// # 断言为什么是严格的 `<= max`
    ///
    /// 一开始写成 `<= max + 4`（「容差 4」）——变异验证时把整个
    /// `evict_if_needed` 关掉，测试**照样通过**（4 个子块 + 根 = 5，<= 6）。
    ///
    /// 必须严格断言「最终缓存数 <= 上限」才抓得住。
    #[test]
    fn lru释放最久未用() {
        let mut s = TileScheduler::new(
            make_tree(),
            ".",
            SchedulerConfig {
                max_cached_tiles: 2,
                max_requests_per_frame: 100,
                ..Default::default()
            },
        );
        let cam = CameraState::new(DVec3::new(10.0, 0.0, 0.0), 1080.0, 1.0);
        let u = s.update(&cam);
        // 标记全部加载（状态从 Loading → Loaded，才可被释放）。
        for id in &u.to_request {
            s.on_loaded(id, render_core::Handle::INVALID);
        }
        // **再调一次 update 让 evict 生效**（它在 update 末尾）。
        //
        // 注意只有这一帧：如果跑多帧，`needs_request` 会把被释放的瓦片
        // 重新请求（状态变回 Loading）→ 缓存又涨回去 → 断言必然失败。
        // 这不是 bug：被释放的瓦片本来就该在下次需要时重新加载。
        let _ = s.update(&cam);
        assert!(
            s.cached_count() <= 2,
            "LRU 后缓存应压回上限 2，实际 {}（>2 说明释放没生效）",
            s.cached_count()
        );
    }

    /// **Failed 状态不再重试**。
    #[test]
    fn 失败的瓦片不再请求() {
        let mut s = TileScheduler::new(make_tree(), ".", SchedulerConfig::default());
        let cam = CameraState::new(DVec3::new(10.0, 0.0, 0.0), 1080.0, 1.0);
        let u = s.update(&cam);
        let first = u.to_request.clone();
        assert!(!first.is_empty());

        // 全部标记失败。
        for id in &first {
            s.on_failed(id, "测试失败");
        }

        // 下一帧不应再请求它们。
        let u2 = s.update(&cam);
        for id in &first {
            assert!(
                !u2.to_request.contains(id),
                "失败的瓦片 {id} 不应被重复请求"
            );
        }
    }

    /// **`transform` 要按矩阵累积**（旋转/缩放也生效，不只是平移）。
    ///
    /// # 这条测什么
    ///
    /// 早先 `visit_tile` 只取了 `transform` 的平移分量（`m[12..15]`），
    /// 带旋转/缩放的瓦片会被画错位。这条钉住「累积矩阵」：
    /// 根 transform 缩放 2× → 子的 transform 平移 → 二者相乘。
    #[test]
    fn transform按矩阵累积() {
        // 根：平移 (10, 0, 0) + 缩放 2x（对角 2）。
        let mut root = make_tree();
        root.transform = Some([
            2.0, 0.0, 0.0, 0.0, //
            0.0, 2.0, 0.0, 0.0, //
            0.0, 0.0, 2.0, 0.0, //
            10.0, 0.0, 0.0, 1.0,
        ]);
        // 子 0：平移 (0, 5, 0)。
        root.children[0].transform = Some([
            1.0, 0.0, 0.0, 0.0, //
            0.0, 1.0, 0.0, 0.0, //
            0.0, 0.0, 1.0, 0.0, //
            0.0, 5.0, 0.0, 1.0,
        ]);
        root.assign_ids("0");

        let m = find_tile_transform(&root, "0/0");
        // 期望 = 根 × 子：
        //   根缩放 2× 会把子的平移 (0,5,0) 也放大 → (0,10,0)
        //   再 + 根的平移 → (10,10,0)
        //   缩放仍是 2×
        let t = m.w_axis;
        assert!(
            (t.x - 10.0).abs() < 1e-9 && (t.y - 10.0).abs() < 1e-9 && (t.z).abs() < 1e-9,
            "子变换应对 = 根×子，实际平移 ({}, {}, {})",
            t.x,
            t.y,
            t.z
        );
        // 缩放分量：x_axis 的长度应是 2。
        let sx = m.x_axis.truncate().length();
        assert!((sx - 2.0).abs() < 1e-9, "缩放应为 2，实际 {sx}");

        // 根自己只有根变换。
        let r = find_tile_transform(&root, "0");
        assert!((r.w_axis.x - 10.0).abs() < 1e-9, "根的平移");
        // 找不到的 id → 单位矩阵。
        let none = find_tile_transform(&root, "9/9");
        assert_eq!(none, glam::DMat4::IDENTITY, "找不到应返回单位矩阵");
    }
}
