//! 屏幕空间误差（SSE）与 LOD 遍历。
//!
//! # 对应
//!
//! 公式来自 **Cesium 的 3D Tiles 实现**（`Cesium3DTile` 的
//! `screenSpaceError`），这也是 3D Tiles 规范推荐的判定方式。
//!
//! `vsgXchange` 的 `Builder.cpp:183` 用了**另一种**（更简单的）：
//! `screenHeightRatio = (bound.radius / geometricError) * 0.016`，
//! 那是「按屏幕高度比例」而不是「按像素」——直接算 LOD 距离区间，
//! 不做逐帧判定。
//!
//! 我们用 Cesium 的版本：**逐帧算 SSE，与阈值比**。理由：
//!
//! 1. 它按**像素**计量，与视口大小、FOV 直接挂钩，不会因为窗口缩放而失效
//! 2. 它已被 Cesium 生态验证过
//! 3. 能直接做「误差 > 阈值 → 继续细化」的树遍历
//!
//! # Cesium 的 SSE 公式
//!
//! ```text
//! sse = (geometricError * height) / (distance * 2 * tan(fov / 2))
//! ```
//!
//! - `geometricError`：瓦片的几何误差（米）
//! - `height`：视口高度（像素）
//! - `distance`：**相机到包围体中心的距离**（米）
//! - `fov`：竖直视场角（弧度）
//!
//! 直观理解：`geometricError / distance` 是误差张的角（弧度），
//! 乘上「视口高度 / 视场角」就把弧度换算成像素。

use glam::DVec3;

use crate::tileset::{Refine, Tile};

/// 相机状态（判定 LOD 需要的最小信息）。
#[derive(Debug, Clone, Copy)]
pub struct CameraState {
    /// 相机位置（ECEF 米）。
    pub eye: DVec3,
    /// 视口高度（像素）。
    pub viewport_height: f64,
    /// 竖直视场角（弧度）。
    pub fov_y: f64,
}

impl CameraState {
    /// 新建。
    pub fn new(eye: DVec3, viewport_height: f64, fov_y: f64) -> Self {
        Self {
            eye,
            viewport_height,
            fov_y,
        }
    }
}

/// 一个可见瓦片。
#[derive(Debug, Clone)]
pub struct VisibleTile<'a> {
    /// 瓦片的引用。
    pub tile: &'a Tile,
    /// 它的 SSE（像素）。
    pub sse: f64,
    /// 它的包围球（中心, 半径）。
    pub bound: ([f64; 3], f64),
    /// 它自己的 refine 方式。
    pub refine: Refine,
}

/// 遍历参数。
#[derive(Debug, Clone, Copy)]
pub struct TraverseConfig {
    /// SSE 阈值（像素）。超过就继续细化。
    ///
    /// Cesium 默认 **16 像素**。越小越精细、瓦片越多。
    pub maximum_screen_space_error: f64,
    /// 最大遍历深度（防无限递归）。
    pub max_depth: usize,
}

impl Default for TraverseConfig {
    fn default() -> Self {
        Self {
            maximum_screen_space_error: 16.0,
            max_depth: 32,
        }
    }
}

/// 瓦片加载状态（调度器实现）。
///
/// # 为什么 traverse 需要这个
///
/// **只看 SSE 决定画谁是不够的**：SSE 说「该细化到子瓦片了」，
/// 但子瓦片可能**还没加载**（异步 IO 在路上）。
///
/// 这时候如果按 SSE 画子瓦片，那个位置就是**空的**（空洞）。
/// Cesium 的做法是：**子瓦片没齐就回退画父瓦片**，
/// 保证「可见集永远是不重叠的完整覆盖」。
///
/// 对应 `geo-tiles/src/config.rs:142` 的 `TileStatus` trait。
pub trait TileStatus {
    /// 这块瓦片现在有可用数据吗？
    ///
    /// 参数是瓦片的 `id`（`Tile::assign_ids` 分配的路径字符串，
    /// 根是 `"0"`，子节点是 `"0/1"` 这样）。
    fn has_data(&self, id: &str) -> bool;

    /// **这块瓦片是否「已经有了结果」**（用来判断能否细化）。
    ///
    /// # 与 `has_data` 的区别（踩过）
    ///
    /// `has_data` 是「有没有**可画的几何**」；`is_ready` 是「**还需不需要等它**」。
    ///
    /// 一块瓦片可能**加载失败**（文件缺失、格式不支持如 pnts）。
    /// 此时 `has_data` 是 false（没几何可画），但它**再也不会来了**
    /// ——不该阻塞父瓦片的细化。
    ///
    /// 如果细化判断用 `has_data`：**一个坏瓦片会拖垮整棵树**——父永远
    /// 等不到「全部子已加载」，只能一直画父，永远细化不了。
    ///
    /// `web/tiles3d` 就踩到了：8 个子瓦片里 `cloud.pnts` 加载失败，
    /// 用 `has_data` 时根永远细化不到其余 7 个。
    ///
    /// 默认实现就是 `has_data`（不区分读/写失败）。
    fn is_ready(&self, id: &str) -> bool {
        self.has_data(id)
    }
}

/// 闭包也可以当 [`TileStatus`]。
impl<F: Fn(&str) -> bool> TileStatus for F {
    fn has_data(&self, id: &str) -> bool {
        self(id)
    }
}

/// 「全部已加载」——用于不关心加载状态的场景（比如一次性加载完）。
pub struct AllLoaded;

impl TileStatus for AllLoaded {
    fn has_data(&self, _id: &str) -> bool {
        true
    }
}

/// 算一个瓦片的 SSE（像素）。
///
/// 对照 Cesium 的 `Cesium3DTile._screenSpaceError`。
///
/// # 边界情况
///
/// - `distance == 0`（相机在包围体中心）→ 返回极大值（一定细化）
/// - `geometric_error == 0` → 返回 0（这是叶子瓦片）
pub fn screen_space_error(geometric_error: f64, distance: f64, camera: &CameraState) -> f64 {
    if geometric_error <= 0.0 {
        return 0.0;
    }
    if distance <= 1e-9 {
        // 相机贴着甚至进入包围体：一定需要细化。
        return f64::MAX;
    }
    // 分母 = 2 * tan(fov/2)（视口在距离 distance 处的「高度」）。
    (geometric_error * camera.viewport_height) / (distance * 2.0 * (camera.fov_y * 0.5).tan())
}

/// 遍历 tileset，返回**本帧应该渲染的瓦片集**。
///
/// # 算法（对应 Cesium 的 `Cesium3DTileset.update` 的核心）
///
/// ```text
/// 1. 算瓦片到相机的距离（到包围球中心）
/// 2. 算 SSE
/// 3. SSE > 阈值 且 有子瓦片 → 继续往下细化（不画自己）
/// 4. 否则 → 这是「叶子」：画它
/// ```
///
/// **`REPLACE` 与 `ADD` 的区别**：
///
/// - `REPLACE`：父被画时，子不能画；父被细化时，父不画
/// - `ADD`：父和子可以同时画（后者叠加）
///
/// 这里返回的是「**本帧要画的集合**」：
///
/// - `REPLACE`：细化到某层后，**只**返回那一层的叶子
/// - `ADD`：把遍历路径上**所有**满足条件的都加进来
pub fn traverse<'a>(
    roots: &[&'a Tile],
    camera: &CameraState,
    cfg: &TraverseConfig,
    to_ecef: impl Fn(f64, f64, f64) -> [f64; 3] + Copy,
    status: &impl TileStatus,
) -> Vec<VisibleTile<'a>> {
    let mut out = Vec::new();
    for r in roots {
        // 根瓦片缺省 refine 是 **REPLACE**（Cesium：`else { refine = REPLACE }`）。
        visit(
            r,
            camera,
            cfg,
            to_ecef,
            0,
            Refine::Replace,
            glam::DMat4::IDENTITY,
            &mut out,
            status,
        );
    }
    out
}

/// 「这个瓦片的子瓦片是否全部已加载」。
///
/// # 为什么是「全部」而不是「任一个」
///
/// 回退的单位是**整个瓦片**：要么画父，要么画全部子。如果一个子
/// 已加载、一个没加载，画父（保守）——那个已加载的子在父的覆盖
/// 之内，不会丢画面。
///
/// 画「父 + 已加载的子」会让已加载的子被父重复覆盖（ADD 下是叠加，
/// REPLACE 下是错乱）。
fn all_children_loaded(tile: &Tile, status: &impl TileStatus) -> bool {
    // 用 `is_ready` 而不是 `has_data`：失败（再也不会来）的瓦片
    // 不该阻塞细化。理由见 `TileStatus::is_ready` 的注释。
    tile.children.iter().all(|c| status.is_ready(&c.id))
}

#[allow(clippy::too_many_arguments)]
fn visit<'a>(
    tile: &'a Tile,
    camera: &CameraState,
    cfg: &TraverseConfig,
    to_ecef: impl Fn(f64, f64, f64) -> [f64; 3] + Copy,
    depth: usize,
    inherited_refine: Refine,
    parent_transform: glam::DMat4,
    out: &mut Vec<VisibleTile<'a>>,
    status: &impl TileStatus,
) {
    // **累积变换**：父的 transform × 自己的 transform（Cesium 的 computedTransform）。
    // boundingVolume / viewerRequestVolume 都在**瓦片局部空间**里，要乘它
    // （Cesium：`createBoundingVolume(header, computedTransform)`）。
    let transform = match &tile.transform {
        Some(m) => parent_transform * glam::DMat4::from_cols_array(m),
        None => parent_transform,
    };

    // **`viewerRequestVolume`**：相机不在这个体积里 → 瓦片不可见、也不细化
    // （Cesium 的 `isVisible = _visible && _inRequestVolume`；子瓦片不在
    // volume 内时 `childRefines = false`）。
    if let Some(rv) = &tile.viewer_request_volume
        && let Some((rc, rr)) = rv.to_sphere_with(transform, to_ecef)
    {
        let rc = DVec3::new(rc[0], rc[1], rc[2]);
        if (camera.eye - rc).length() > rr {
            // 相机在体积外：这个瓦片这一帧不画（也不往下细化）。
            return;
        }
    }

    let Some(bound) = tile.bounding_volume.to_sphere_with(transform, to_ecef) else {
        return;
    };

    let center = DVec3::new(bound.0[0], bound.0[1], bound.0[2]);
    let distance = (center - camera.eye).length();
    let sse = screen_space_error(tile.geometric_error, distance, camera);

    // **继承**父瓦片的 refine（Cesium 行为）：自己没写就用 `inherited_refine`。
    let refine = tile.refine_or(inherited_refine);

    // 需要细化吗？
    //
    // **四个条件缺一不可**：
    // 1. SSE 超过阈值（确实需要更精细）
    // 2. 有子瓦片
    // 3. 没到深度上限
    // 4. **子瓦片全部已加载**（否则细化会留空洞——回退画父）
    //
    // 第 4 条是「按需加载」能工作的关键：子瓦片在加载中时，
    // 这里返回 false，画父瓦片，画面不会缺块。
    let should_refine = sse > cfg.maximum_screen_space_error
        && !tile.children.is_empty()
        && depth < cfg.max_depth
        && all_children_loaded(tile, status);

    if should_refine {
        if refine == Refine::Add {
            // ADD：父自己也是要画的（子叠加在父上）。
            out.push(VisibleTile {
                tile,
                sse,
                bound,
                refine,
            });
        }
        for child in &tile.children {
            visit(
                child,
                camera,
                cfg,
                to_ecef,
                depth + 1,
                refine,
                transform,
                out,
                status,
            );
        }
        return;
    }

    // 不细化（叶子，或到达阈值）：画它。
    out.push(VisibleTile {
        tile,
        sse,
        bound,
        refine,
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noop_ecef(lon: f64, lat: f64, h: f64) -> [f64; 3] {
        [lon, lat, h]
    }

    /// **SSE 公式的基本性质**：
    /// - 距离加倍 → SSE 减半
    /// - 几何误差加倍 → SSE 加倍
    /// - 视口高度加倍 → SSE 加倍
    #[test]
    fn sse是线性反比的() {
        let cam = CameraState::new(DVec3::ZERO, 1080.0, 1.0);
        let a = screen_space_error(100.0, 1000.0, &cam);
        let b = screen_space_error(100.0, 2000.0, &cam);
        assert!((b - a * 0.5).abs() < 1e-9, "距离加倍 SSE 应减半");

        let c = screen_space_error(200.0, 1000.0, &cam);
        assert!((c - a * 2.0).abs() < 1e-9, "几何误差加倍 SSE 应加倍");

        let high = CameraState::new(DVec3::ZERO, 2160.0, 1.0);
        let d = screen_space_error(100.0, 1000.0, &high);
        assert!((d - a * 2.0).abs() < 1e-9, "视口高度加倍 SSE 应加倍");
    }

    /// **SSE 的绝对值要对着公式核对**，不能只测「线性比例」。
    ///
    /// # 为什么必须有这条
    ///
    /// 一开始只测了「距离加倍 SSE 减半」这类比例性质。
    /// 变异验证时把公式里的 `2*tan(fov/2)` 因子**整个删掉**，
    /// 测试**照样通过**——因为线性性质仍然成立。
    ///
    /// 必须用固定输入算出**具体数值**来比对。
    ///
    /// 取 `fov_y = π/2`（90°）时 `tan(45°) = 1`，公式化简成
    /// `sse = (geometric_error * height) / (distance * 2)`，
    /// 手算：`(100 * 1000) / (500 * 2) = 100`。
    #[test]
    fn sse的绝对值对得上公式() {
        let cam = CameraState::new(DVec3::ZERO, 1000.0, std::f64::consts::FRAC_PI_2);
        let sse = screen_space_error(100.0, 500.0, &cam);
        assert!(
            (sse - 100.0).abs() < 1e-9,
            "fov=90° 时应得 100.0（(100*1000)/(500*2)），实际 {sse}。
             差 2 倍左右说明 tan(fov/2) 因子丢了"
        );
    }

    /// fov 取 60° 时 `tan(30°) = 1/√3`，SSE 应比 90° 时**大 √3 倍**。
    #[test]
    fn fov变小时sse变大() {
        let wide = CameraState::new(DVec3::ZERO, 1000.0, std::f64::consts::FRAC_PI_2);
        let narrow = CameraState::new(DVec3::ZERO, 1000.0, std::f64::consts::PI / 3.0);
        let a = screen_space_error(100.0, 500.0, &wide);
        let b = screen_space_error(100.0, 500.0, &narrow);
        // 窄视场下同样距离的物体看起来更大，SSE 应更大。
        assert!(b > a, "窄 fov 下 SSE 应更大：{b} vs {a}");
        // 比值 = tan(45°)/tan(30°) = √3 ≈ 1.732。
        assert!(
            (b / a - 3f64.sqrt()).abs() < 1e-9,
            "比值应是 √3，实际 {}",
            b / a
        );
    }

    /// 几何误差为 0 → SSE 为 0（叶子瓦片）。
    #[test]
    fn 几何误差零得零() {
        let cam = CameraState::new(DVec3::ZERO, 1080.0, 1.0);
        assert_eq!(screen_space_error(0.0, 1000.0, &cam), 0.0);
    }

    /// 相机贴着包围体中心 → SSE 极大（必须细化）。
    #[test]
    fn 相机在中心时极大() {
        let cam = CameraState::new(DVec3::ZERO, 1080.0, 1.0);
        assert_eq!(screen_space_error(100.0, 0.0, &cam), f64::MAX);
    }

    /// 根瓦片 + 一个子瓦片，相机很远 → 只有根被画（不细化）。
    #[test]
    fn 很远时只画根() {
        let child = Tile {
            bounding_volume: crate::tileset::BoundingVolume {
                sphere: Some(vec![0.0, 0.0, 0.0, 1.0]),
                ..Default::default()
            },
            geometric_error: 1.0,
            ..Default::default()
        };
        let root = Tile {
            bounding_volume: crate::tileset::BoundingVolume {
                sphere: Some(vec![0.0, 0.0, 0.0, 10.0]),
                ..Default::default()
            },
            geometric_error: 100.0,
            children: vec![child],
            ..Default::default()
        };
        // 相机在 1e9 远处：SSE ≈ 0 → 不细化。
        let cam = CameraState::new(DVec3::new(1e9, 0.0, 0.0), 1080.0, 1.0);
        let got = traverse(
            &[&root],
            &cam,
            &TraverseConfig::default(),
            noop_ecef,
            &AllLoaded,
        );
        assert_eq!(got.len(), 1, "远处只画根");
        assert!(got[0].tile.children.len() == 1, "画的是根（它有 children）");
    }

    /// 相机很近 → 细化到子瓦片。
    #[test]
    fn 很近时细化到子() {
        let child = Tile {
            bounding_volume: crate::tileset::BoundingVolume {
                sphere: Some(vec![0.0, 0.0, 0.0, 1.0]),
                ..Default::default()
            },
            geometric_error: 0.0, // 叶子
            ..Default::default()
        };
        let root = Tile {
            bounding_volume: crate::tileset::BoundingVolume {
                sphere: Some(vec![0.0, 0.0, 0.0, 10.0]),
                ..Default::default()
            },
            geometric_error: 100.0,
            // **必须显式给 REPLACE**：`refine` 规范缺省是 ADD，
            // 不给就会父子都画（那是正确的 ADD 行为，不是 bug）。
            refine: Some("REPLACE".into()),
            children: vec![child],
            ..Default::default()
        };
        // 相机在 20 米远处：SSE = 100*1080/(20*2*tan(0.5)) ≈ 5400 像素 >> 16。
        let cam = CameraState::new(DVec3::new(20.0, 0.0, 0.0), 1080.0, 1.0);
        let got = traverse(
            &[&root],
            &cam,
            &TraverseConfig::default(),
            noop_ecef,
            &AllLoaded,
        );
        assert_eq!(got.len(), 1, "REPLACE 下细化后只画子");
        assert_eq!(got[0].tile.geometric_error, 0.0, "画的是子（叶子）");
    }

    /// **REPLACE 下父不画**；ADD 下父子都画。
    #[test]
    fn replace与add的区别() {
        fn make(refine: &str) -> Tile {
            Tile {
                bounding_volume: crate::tileset::BoundingVolume {
                    sphere: Some(vec![0.0, 0.0, 0.0, 10.0]),
                    ..Default::default()
                },
                geometric_error: 100.0,
                refine: Some(refine.into()),
                children: vec![Tile {
                    bounding_volume: crate::tileset::BoundingVolume {
                        sphere: Some(vec![0.0, 0.0, 0.0, 1.0]),
                        ..Default::default()
                    },
                    geometric_error: 0.0,
                    ..Default::default()
                }],
                ..Default::default()
            }
        }
        let cam = CameraState::new(DVec3::new(20.0, 0.0, 0.0), 1080.0, 1.0);

        let r = make("REPLACE");
        let got = traverse(
            &[&r],
            &cam,
            &TraverseConfig::default(),
            noop_ecef,
            &AllLoaded,
        );
        assert_eq!(got.len(), 1, "REPLACE：只画子，父不画");

        let a = make("ADD");
        let got = traverse(
            &[&a],
            &cam,
            &TraverseConfig::default(),
            noop_ecef,
            &AllLoaded,
        );
        assert_eq!(got.len(), 2, "ADD：父和子都画");
    }

    /// **子瓦片没写 refine → 继承父的**（Cesium 行为）。
    ///
    /// 构造：根（REPLACE）→ 子（**没写 refine**，有孙）→ 孙（叶子）。
    /// 相机很近 → 根细化到子 → 子细化到孙。
    ///
    /// - 若子继承 REPLACE：细化到孙后**只画孙**（子被替换）→ 1 个可见。
    /// - 若子按「缺省 ADD」：子自己 + 孙都画 → 2 个可见。
    ///
    /// 变异验证：把 `visit` 的 `refine_or(inherited_refine)` 改回
    /// `tile.refine()`（不继承）→ 本测试**红**（got.len() == 2）。
    #[test]
    fn 子瓦片没写refine时继承父的() {
        let leaf = Tile {
            bounding_volume: crate::tileset::BoundingVolume {
                sphere: Some(vec![0.0, 0.0, 0.0, 1.0]),
                ..Default::default()
            },
            geometric_error: 0.0,
            ..Default::default()
        };
        let child = Tile {
            bounding_volume: crate::tileset::BoundingVolume {
                sphere: Some(vec![0.0, 0.0, 0.0, 1.0]),
                ..Default::default()
            },
            geometric_error: 10.0,
            // **没写 refine** —— 应继承父的 REPLACE。
            refine: None,
            children: vec![leaf],
            ..Default::default()
        };
        let root = Tile {
            bounding_volume: crate::tileset::BoundingVolume {
                sphere: Some(vec![0.0, 0.0, 0.0, 10.0]),
                ..Default::default()
            },
            geometric_error: 100.0,
            refine: Some("REPLACE".into()),
            children: vec![child],
            ..Default::default()
        };
        let cam = CameraState::new(DVec3::new(20.0, 0.0, 0.0), 1080.0, 1.0);
        let got = traverse(
            &[&root],
            &cam,
            &TraverseConfig::default(),
            noop_ecef,
            &AllLoaded,
        );
        assert_eq!(
            got.len(),
            1,
            "子应继承根 REPLACE → 细化到孙后只画孙；实际 {:?}",
            got.iter()
                .map(|v| (v.tile.geometric_error, v.refine))
                .collect::<Vec<_>>()
        );
        assert_eq!(got[0].tile.geometric_error, 0.0, "画的是孙（叶子）");
    }

    /// max_depth 防止无限递归（理论上不该有环，但坏数据可能有）。
    #[test]
    fn 深度上限生效() {
        // 构造一条 100 层的链（每层都是 REPLACE、误差巨大，永远要细化）。
        fn chain(depth: usize) -> Tile {
            if depth == 0 {
                return Tile {
                    bounding_volume: crate::tileset::BoundingVolume {
                        sphere: Some(vec![0.0, 0.0, 0.0, 1.0]),
                        ..Default::default()
                    },
                    geometric_error: 1e9,
                    ..Default::default()
                };
            }
            Tile {
                bounding_volume: crate::tileset::BoundingVolume {
                    sphere: Some(vec![0.0, 0.0, 0.0, 1.0]),
                    ..Default::default()
                },
                geometric_error: 1e9,
                children: vec![chain(depth - 1)],
                ..Default::default()
            }
        }
        let root = chain(100);
        let cam = CameraState::new(DVec3::new(1.0, 0.0, 0.0), 1080.0, 1.0);
        let cfg = TraverseConfig {
            max_depth: 5,
            ..Default::default()
        };
        let got = traverse(&[&root], &cam, &cfg, noop_ecef, &AllLoaded);
        // 不应无限递归/爆栈。
        assert!(
            got.len() <= 6,
            "深度上限 5，最多返回 6 个（含到达上限那层）"
        );
    }

    /// **`viewerRequestVolume`**：相机不在体积里 → 瓦片不可见（不画）。
    ///
    /// 对照 Cesium：`isVisible = _visible && _inRequestVolume`
    /// （`insideViewerRequestVolume`：没有 volume，或相机在 volume 内）。
    ///
    /// 构造：瓦片 boundingVolume 在原点（半径 10），
    /// viewerRequestVolume = 一个远处的小球（半径 1，中心 (100,0,0)）。
    /// 相机在 (20,0,0) → 不在那个小球里 → 瓦片不画。
    #[test]
    fn viewer_request_volume外的瓦片不画() {
        let tile = Tile {
            bounding_volume: crate::tileset::BoundingVolume {
                sphere: Some(vec![0.0, 0.0, 0.0, 10.0]),
                ..Default::default()
            },
            geometric_error: 100.0,
            viewer_request_volume: Some(crate::tileset::BoundingVolume {
                sphere: Some(vec![100.0, 0.0, 0.0, 1.0]),
                ..Default::default()
            }),
            ..Default::default()
        };
        // 相机在 (20,0,0)：不在 viewerRequestVolume（中心 100 半径 1）内。
        let cam = CameraState::new(DVec3::new(20.0, 0.0, 0.0), 1080.0, 1.0);
        let got = traverse(
            &[&tile],
            &cam,
            &TraverseConfig::default(),
            noop_ecef,
            &AllLoaded,
        );
        assert!(
            got.is_empty(),
            "相机在 viewerRequestVolume 外，瓦片应不可见"
        );

        // 相机进了那个小球（中心 100 半径 1，取 (100,0,0)）→ 应画。
        let cam_in = CameraState::new(DVec3::new(100.0, 0.0, 0.0), 1080.0, 1.0);
        let got_in = traverse(
            &[&tile],
            &cam_in,
            &TraverseConfig::default(),
            noop_ecef,
            &AllLoaded,
        );
        assert_eq!(got_in.len(), 1, "相机在 viewerRequestVolume 内，瓦片应可见");
    }

    /// **boundingVolume 要乘瓦片 transform**（Cesium 的 computedTransform）。
    ///
    /// 瓦片的 boundingVolume 在**局部空间**（原点，半径 1）；它的
    /// `transform` 把它平移到 (10000,0,0)。相机在 (20,0,0)。
    ///
    /// - 乘了 transform：距离 |10000-20| = 9980 → SSE = 100*1080/(9980*2*tan(0.5))
    ///   ≈ 9.9 < 16 → **不细化**（画自己，1 个 VisibleTile）
    /// - 没乘 transform（旧 bug）：中心是原点 → 距离 20 → SSE ≈ 4939 ≫ 16
    ///   → 会细化到子（且画子的 bound 中心是原点附近，不是 10000）
    ///
    /// 判据：`got[0].tile.geometric_error == 100`（画的是自己，没细化）
    /// 且 `bound.0[0] ≈ 10000`（中心乘了 transform）。
    #[test]
    fn bounding_volume乘上瓦片transform() {
        let child = Tile {
            bounding_volume: crate::tileset::BoundingVolume {
                sphere: Some(vec![0.0, 0.0, 0.0, 1.0]),
                ..Default::default()
            },
            geometric_error: 0.0,
            ..Default::default()
        };
        let tile = Tile {
            bounding_volume: crate::tileset::BoundingVolume {
                sphere: Some(vec![0.0, 0.0, 0.0, 1.0]),
                ..Default::default()
            },
            geometric_error: 100.0,
            transform: Some([
                1.0, 0.0, 0.0, 0.0, //
                0.0, 1.0, 0.0, 0.0, //
                0.0, 0.0, 1.0, 0.0, //
                10000.0, 0.0, 0.0, 1.0,
            ]),
            children: vec![child],
            ..Default::default()
        };
        let cam = CameraState::new(DVec3::new(20.0, 0.0, 0.0), 1080.0, 1.0);
        let got = traverse(
            &[&tile],
            &cam,
            &TraverseConfig::default(),
            noop_ecef,
            &AllLoaded,
        );
        assert_eq!(got.len(), 1, "远处不细化 → 只画自己（1 个）");
        assert_eq!(
            got[0].tile.geometric_error, 100.0,
            "应画自己（没细化到子）；若 SSE 判错了会画子（error=0）"
        );
        assert!(
            (got[0].bound.0[0] - 10000.0).abs() < 1.0,
            "boundingVolume 中心应乘 transform → 10000，实际 {:?}",
            got[0].bound.0
        );
    }

    /// **子瓦片没加载 → 回退画父瓦片**（不出现空洞）。
    ///
    /// # 这是「按需加载」最关键的保证
    ///
    /// SSE 说该细化，但子瓦片还在路上。此时如果按 SSE 画子瓦片，
    /// 那个位置就是空的。正确做法是**回退画父**。
    #[test]
    fn 子瓦片没加载时回退画父() {
        let child = Tile {
            id: "0/0".into(),
            bounding_volume: crate::tileset::BoundingVolume {
                sphere: Some(vec![0.0, 0.0, 0.0, 1.0]),
                ..Default::default()
            },
            geometric_error: 0.0,
            ..Default::default()
        };
        let root = Tile {
            id: "0".into(),
            bounding_volume: crate::tileset::BoundingVolume {
                sphere: Some(vec![0.0, 0.0, 0.0, 10.0]),
                ..Default::default()
            },
            geometric_error: 100.0,
            refine: Some("REPLACE".into()),
            children: vec![child],
            ..Default::default()
        };
        let cam = CameraState::new(DVec3::new(20.0, 0.0, 0.0), 1080.0, 1.0);
        let status = |_id: &str| false;
        let got = traverse(
            &[&root],
            &cam,
            &TraverseConfig::default(),
            noop_ecef,
            &status,
        );
        assert_eq!(got.len(), 1, "子瓦片没加载时应画父瓦片（不是空洞）");
        assert_eq!(got[0].tile.geometric_error, 100.0, "画的是父");
    }

    /// **子瓦片全加载 → 正常细化到子**。
    #[test]
    fn 子瓦片全加载时细化() {
        let child = Tile {
            id: "0/0".into(),
            bounding_volume: crate::tileset::BoundingVolume {
                sphere: Some(vec![0.0, 0.0, 0.0, 1.0]),
                ..Default::default()
            },
            geometric_error: 0.0,
            ..Default::default()
        };
        let root = Tile {
            id: "0".into(),
            bounding_volume: crate::tileset::BoundingVolume {
                sphere: Some(vec![0.0, 0.0, 0.0, 10.0]),
                ..Default::default()
            },
            geometric_error: 100.0,
            refine: Some("REPLACE".into()),
            children: vec![child],
            ..Default::default()
        };
        let cam = CameraState::new(DVec3::new(20.0, 0.0, 0.0), 1080.0, 1.0);
        let status = |id: &str| id == "0/0";
        let got = traverse(
            &[&root],
            &cam,
            &TraverseConfig::default(),
            noop_ecef,
            &status,
        );
        assert_eq!(got.len(), 1, "子瓦片加载后细化到子");
        assert_eq!(got[0].tile.geometric_error, 0.0, "画的是子");
    }

    /// **部分子瓦片加载 → 回退画父**（不能只画已加载的那个）。
    ///
    /// 回退单位是整个瓦片：要么画父，要么画全部子。
    #[test]
    fn 部分子加载时回退画父() {
        let make_child = |id: &str| Tile {
            id: id.into(),
            bounding_volume: crate::tileset::BoundingVolume {
                sphere: Some(vec![0.0, 0.0, 0.0, 1.0]),
                ..Default::default()
            },
            geometric_error: 0.0,
            ..Default::default()
        };
        let root = Tile {
            id: "0".into(),
            bounding_volume: crate::tileset::BoundingVolume {
                sphere: Some(vec![0.0, 0.0, 0.0, 10.0]),
                ..Default::default()
            },
            geometric_error: 100.0,
            refine: Some("REPLACE".into()),
            children: vec![make_child("0/0"), make_child("0/1")],
            ..Default::default()
        };
        let cam = CameraState::new(DVec3::new(20.0, 0.0, 0.0), 1080.0, 1.0);
        let status = |id: &str| id == "0/0";
        let got = traverse(
            &[&root],
            &cam,
            &TraverseConfig::default(),
            noop_ecef,
            &status,
        );
        assert_eq!(got.len(), 1, "部分子加载时应回退画父");
        assert_eq!(got[0].tile.geometric_error, 100.0, "画的是父");
    }
}
