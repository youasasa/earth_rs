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
    /// 瓦片 id → 刚加载出来的**节点句柄**（不是几何句柄）。
    ///
    /// 为什么记节点句柄：渲染器看的是 `Node.visible`，不是几何。
    nodes: HashMap<String, Handle>,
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
        for id in &u.to_request {
            if let Some(geo) = self.scheduler.load_from_disk(scene, resources, id) {
                // 找到带这个几何的节点。
                let node = scene
                    .nodes()
                    .iter()
                    .find(|(_, n)| {
                        matches!(n.payload, Some(render_core::Payload::Geometry(h)) if h == geo)
                    })
                    .map(|(h, _)| h);
                if let Some(nh) = node {
                    self.nodes.insert(id.clone(), nh);
                }
            }
        }

        // 3. 按可见集切换节点可见性。
        //
        //    **把不在可见集里的节点设为 visible=false**。
        //    注意只处理本运行时加载过的节点（`self.nodes` 里的），
        //    不能碰 scene 里其他的（比如灯光）。
        let visible_set: std::collections::HashSet<&String> = u.visible.iter().collect();

        for (id, &nh) in &self.nodes {
            if let Some(n) = scene.get_mut(nh) {
                n.visible = visible_set.contains(id);
            }
        }

        self.visible_count = u.visible.len();
    }
}
