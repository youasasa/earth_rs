//! 桌面端的 3D Tiles 运行时：把 `TileScheduler` 接到渲染循环。
//!
//! # 做什么
//!
//! 每帧：
//! 1. 用相机位置算 `CameraState`
//! 2. `scheduler.update(&cam)` → 可见集 + 要请求的瓦片
//! 3. 加载新请求的瓦片（`load_from_disk`）
//! 4. 按可见集切换场景节点的 `visible`
//!
//! # 与 `scenes::load_tileset`（一次性加载）的区别
//!
//! 一次性加载把整棵树读进来；这里**按 SSE 只加载可见的**。
//! 相机远处时只加载根，靠近时才加载子瓦片。

use std::collections::HashMap;
use std::path::Path;

use glam::DVec3;
use render_core::{Handle, Scene};
use render_tiles3d::{CameraState, SchedulerConfig, TileScheduler};

/// 3D Tiles 运行时状态。
pub struct TilesRuntime {
    /// 调度器。
    scheduler: TileScheduler,
    /// 瓦片 id → 该瓦片加载出来的**所有节点句柄**（一个瓦片可能有多个
    /// 几何/多个节点——比如 glTF 里有多个 primitive）。
    ///
    /// 为什么记节点句柄：渲染器看的是 `Node.visible`，不是几何。
    ///
    /// **必须是 Vec 不是单个 Handle**：一个 b3dm 里的 glTF 可能有多个
    /// primitive（多个几何），只记「最后一个」会让其余节点永远
    /// `visible = true`（不受调度器控制）。
    nodes: HashMap<String, Vec<Handle>>,
    /// 当前已画了多少瓦片（上一帧可见集的个数）。
    visible_count: usize,
}

impl TilesRuntime {
    /// 从 tileset.json 建运行时。
    pub fn new(tileset_dir: &Path, config: SchedulerConfig) -> Option<Self> {
        let path = tileset_dir.join("tileset.json");
        let scheduler = match TileScheduler::from_tileset_file(&path, config) {
            Ok(s) => s,
            Err(e) => {
                log::error!("3D Tiles 调度器初始化失败：{e}");
                return None;
            }
        };
        Some(Self {
            scheduler,
            nodes: HashMap::new(),
            visible_count: 0,
        })
    }

    /// 调度器（诊断用）。
    pub fn scheduler(&self) -> &TileScheduler {
        &self.scheduler
    }

    /// 上一帧的可见瓦片数。
    pub fn visible_count(&self) -> usize {
        self.visible_count
    }

    /// 当前已加载到场景里的瓦片数。
    pub fn loaded_count(&self) -> usize {
        self.nodes.len()
    }

    /// **每帧调用**：更新调度、加载新瓦片、切换节点可见性。
    ///
    /// `camera` 是渲染用的相机（已经算好的 eye / fov）。
    /// `viewport_height` 是视口高度（像素）。
    pub fn update(
        &mut self,
        camera_eye: DVec3,
        viewport_height: f64,
        fov_y: f64,
        scene: &mut Scene,
        resources: &mut render_core::Resources,
    ) {
        let cam = CameraState::new(camera_eye, viewport_height, fov_y);

        // 1. 调度：拿可见集 + 要请求的瓦片。
        let u = self.scheduler.update(&cam);

        // 2. 加载新请求的瓦片。
        //
        //    `load_from_disk` 会把内容合并进 scene 并返回几何句柄。
        //    我们要找到**那个几何对应的节点**（渲染器看 Node.visible）。
        // 先算好这一帧的可见集（新加载的节点要按它设 visible，
        // 不能等下一帧）。
        let visible_set: std::collections::HashSet<&String> = u.visible.iter().collect();

        for id in &u.to_request {
            // 记录加载前场景里的节点集合，加载后差集就是「这次新加的节点」。
            let before: std::collections::HashSet<Handle> =
                scene.nodes().iter().map(|(h, _)| h).collect();

            if self
                .scheduler
                .load_from_disk(scene, resources, id)
                .is_some()
            {
                // **把这个瓦片加载出来的所有节点都登记**（可能有多个
                // 几何/多个 primitive）。
                let new_nodes: Vec<Handle> = scene
                    .nodes()
                    .iter()
                    .filter(|(h, _)| !before.contains(h))
                    .map(|(h, _)| h)
                    .collect();

                // **如果这个瓦片之前加载过（LRU 释放后重载），先把旧节点
                // 从场景里清掉**。
                //
                // 不清理的后果：`load_from_disk` 会再加一份新节点，
                // `insert` 覆盖旧句柄 → **旧节点永远 visible**、
                // 场景只增不减。每释放重载一次就多一份。
                if let Some(old_handles) = self.nodes.insert(id.clone(), new_nodes) {
                    for old in old_handles {
                        scene.remove_subtree(old);
                    }
                    // **已知限制：`Resources` 没有删除 API，旧几何/材质
                    // 只能留在池子里**（每次重载多一份）。
                    //
                    // 不影响正确性（没有节点引用它们了，不会被画）；
                    // 但长时间漫游时内存会累积。
                    // 要彻底解决得给 `render-core::Resources` 加
                    // 「按句柄释放」的 API（并处理「还有别人引用」的
                    // 情况），是另一层的事。
                }

                // 这里**不**设 visible——第 3 步的循环会统一处理
                // （它遍历 `self.nodes` 并按 `visible_set` 设）。
                //
                // 新节点此时 `visible` 是 `Node::default()` 的 true，
                // 但第 3 步紧接着就会把它设成 false（新瓦片不在这一帧的
                // 可见集里）→ 下一帧才显示。
            }
        }

        // 3. 按可见集切换节点可见性。
        //
        //    **把不在可见集里的节点设为 visible=false**。
        //    注意只处理本运行时加载过的节点（`self.nodes` 里的），
        //    不能碰 scene 里其他的（比如灯光）。
        for (id, handles) in &self.nodes {
            let want = visible_set.contains(id);
            for &nh in handles {
                if let Some(n) = scene.get_mut(nh) {
                    n.visible = want;
                }
            }
        }

        self.visible_count = u.visible.len();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 仓库里真实的 tileset（相对 `apps/cube-desktop/`）。
    fn tileset_dir() -> &'static str {
        // `cargo test -p cube-desktop` 的工作目录是 `apps/cube-desktop/`。
        "../../web/tiles3d"
    }

    /// 帧 1 的可见集只含根（没加载任何瓦片 → 回退画根）。
    ///
    /// # 注意：`TilesRuntime::update` 是**同步**的
    ///
    /// 同一帧里「调度 → 把请求的瓦片同步读进来」——所以帧 1 结束时
    /// `loaded_count() > 0`（不是 0）。
    ///
    /// `visible_count()` 是 1：可见集是**调度那一刻**算的（那时还没
    /// 任何已加载瓦片 → 回退画根）；新加载的瓦片要**下一帧**才进
    /// 可见集。
    #[test]
    fn 首帧可见集只有根() {
        let dir = tileset_dir();
        let Some(mut rt) = TilesRuntime::new(
            std::path::Path::new(dir),
            render_tiles3d::SchedulerConfig::default(),
        ) else {
            return;
        };
        let mut scene = Scene::new();
        let mut resources = render_core::Resources::new();

        // 相机放在根包围球附近（和 `empty_tiles_scene` 同一套算法）。
        let (c, r) = render_tiles3d::read_tileset_root_sphere(std::path::Path::new(dir))
            .expect("tileset 有根包围球");
        let eye = DVec3::new(c[0], c[1], c[2]) + DVec3::new(r * 0.5, r * 0.3, r * 0.8);

        rt.update(eye, 875.0, 1.2, &mut scene, &mut resources);
        assert_eq!(rt.visible_count(), 1, "首帧调度时还没加载 → 只画根");
        assert!(rt.loaded_count() > 0, "同步加载：首帧就加载了瓦片");
    }

    /// **多帧之后**：可见集细化到子瓦片。
    #[test]
    fn 多帧后细化到子瓦片() {
        let dir = tileset_dir();
        let Some(mut rt) = TilesRuntime::new(
            std::path::Path::new(dir),
            render_tiles3d::SchedulerConfig::default(),
        ) else {
            return;
        };
        let mut scene = Scene::new();
        let mut resources = render_core::Resources::new();
        let (c, r) = render_tiles3d::read_tileset_root_sphere(std::path::Path::new(dir))
            .expect("tileset 有根包围球");
        let eye = DVec3::new(c[0], c[1], c[2]) + DVec3::new(r * 0.5, r * 0.3, r * 0.8);

        // 跑几帧让它收敛。
        for _ in 0..8 {
            rt.update(eye, 875.0, 1.2, &mut scene, &mut resources);
        }

        assert!(
            rt.visible_count() > 1,
            "应该细化到子瓦片（可见 > 1），实际 {}",
            rt.visible_count()
        );
        assert!(rt.loaded_count() > 0, "应该有瓦片加载进场景");
    }

    /// **LRU 释放后重新加载：旧节点不该留在场景里**。
    ///
    /// # 这条抓的是一个真 bug
    ///
    /// LRU 释放只删了调度器的 `entries`——`scene` 里的节点、`self.nodes`
    /// 里的句柄都没清。
    ///
    /// 下一次同一瓦片被重新请求时：
    /// - `load_from_disk` 再加载一份 → 场景里**多一份节点 + 几何**
    /// - `self.nodes.insert` **覆盖**旧句柄 → 旧节点**永远 visible**
    ///
    /// 每释放重载一次就多一份，**scene 只增不减**。
    #[test]
    fn 重新加载时清旧节点() {
        let dir = tileset_dir();
        let Some(mut rt) = TilesRuntime::new(
            std::path::Path::new(dir),
            render_tiles3d::SchedulerConfig {
                // 很小 → 一定会触发 LRU 释放。
                max_cached_tiles: 1,
                max_requests_per_frame: 100,
                ..Default::default()
            },
        ) else {
            return;
        };
        let mut scene = Scene::new();
        let mut resources = render_core::Resources::new();
        let (c, r) = render_tiles3d::read_tileset_root_sphere(std::path::Path::new(dir))
            .expect("tileset 有根包围球");
        let eye = DVec3::new(c[0], c[1], c[2]) + DVec3::new(r * 0.5, r * 0.3, r * 0.8);

        // 跑几帧（触发 LRU 释放 + 重新加载）。
        for _ in 0..6 {
            rt.update(eye, 875.0, 1.2, &mut scene, &mut resources);
        }

        // **场景里的节点数不该随「释放-重载」单调上涨**。
        let node_count = scene.nodes().iter().count();
        // 上限：8 个瓦片的内容（每个 1 个几何节点）+ 少量开销。
        // 如果 bug 在，会涨到几十上百个。
        assert!(
            node_count <= 30,
            "节点数应受控（<=30），实际 {node_count} —— 重新加载时旧节点没清"
        );
    }

    /// **新加载的瓦片节点默认不可见**（要等下一帧调度器纳入可见集）。
    ///
    /// # 这条测什么
    ///
    /// 一个坑：`load_from_disk` 新建的节点 `visible = true`（`Node::default()`）。
    /// 如果不立刻按当前可见集把它设成 false，它会在**这一帧**就画出来
    /// —— 而这一帧的可见集里根本没有它（可见集是上一帧算的）。
    #[test]
    fn 新加载的节点当帧不可见() {
        let dir = tileset_dir();
        let Some(mut rt) = TilesRuntime::new(
            std::path::Path::new(dir),
            render_tiles3d::SchedulerConfig::default(),
        ) else {
            return;
        };
        let mut scene = Scene::new();
        let mut resources = render_core::Resources::new();
        let (c, r) = render_tiles3d::read_tileset_root_sphere(std::path::Path::new(dir))
            .expect("tileset 有根包围球");
        let eye = DVec3::new(c[0], c[1], c[2]) + DVec3::new(r * 0.5, r * 0.3, r * 0.8);

        // 跑 1 帧：加载了若干瓦片。
        rt.update(eye, 875.0, 1.2, &mut scene, &mut resources);
        assert!(rt.loaded_count() > 0, "首帧应该加载了一些瓦片");

        // 检查：**新加载的节点应当 visible = false**（这一帧的可见集
        // 是上一帧算的，不含它们）。
        let mut visible_new = 0;
        for handles in rt.nodes.values() {
            for &h in handles {
                if let Some(n) = scene.get(h)
                    && n.visible
                {
                    visible_new += 1;
                }
            }
        }
        assert_eq!(
            visible_new, 0,
            "新加载的节点当帧应 visible=false（等下一帧），实际有 {visible_new} 个可见"
        );
    }
}
