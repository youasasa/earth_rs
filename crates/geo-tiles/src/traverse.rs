//! LOD 遍历：本帧画哪些瓦片、请求哪些瓦片。
//!
//! 对应 rocky：`TileLayer.h`（层级范围 + 数据可用性）配上 VSG 的 visitor
//! （一次只读的树遍历）。Cesium 的对照实现是 `QuadtreePrimitive` 的
//! `selectTilesForRendering` / `visitTile`（Cesium.js 210532 起）。
//!
//! # 算法（逐条对照 Cesium）
//!
//! 1. **地平线判据**（球冠，闭式）：相机正下方点到瓦片矩形的最小地心夹角
//!    小于 `acos(R/|eye|)` 即可能可见；再与 3×3 采样法线判据取并集。
//!    两者都**不用中心点**（粗瓦片跨赤道时中心在南半球却看得见，
//!    v1 第五节第 2 条）。
//! 2. **视锥剔除以圆周代矩形**：`CameraView` 不带 `heading`，所以用
//!    「半张角 = 屏幕对角线」的圆锥 + 包围球，与朝向无关、偏保守。
//! 3. **是否细化**：`sse >= max_sse` 就细化（Cesium.js 210658 行
//!    `meetsSse = sse < maximumScreenSpaceError`）。SSE 为
//!    `几何误差 · 视口高 / (近点距离 · 2tan(fov_y/2))`（Cesium.js 211012、
//!    52826 行）。
//! 4. **子瓦片没齐 → 回退画父瓦片**（Cesium.js 210747-210761：把已选中的
//!    后代从渲染列表里截断，改写父瓦片）。这是「可见集永远是**不重叠的
//!    完整覆盖**」的唯一保证：部分细化会产生同区域的父子重叠或空洞。
//!    反过来，若四块子瓦片**全在屏幕外**，父瓦片也不画——它的包围球
//!    只是"擦到"了视锥圆锥，没有像素落在屏幕里。
//! 5. **四个子瓦片按近→远访问**（Cesium.js 210797-210900 的
//!    `visitVisibleChildrenNearToFar`），预算耗尽时先保住近处的细节。
//! 6. **`level < min_level` 的瓦片只做中间节点**：无条件向下走到
//!    `min_level`，但绝不进 `visible`（v1 第五节第一条；它会让背面粗瓦片
//!    吃光预算，近距时可见集归零）。
//!
//! # 预算是「细化次数」，不是「可见张数」
//!
//! [`LodConfig::max_tiles`] 限制的是一次 `traverse` 里最多展开多少次瓦片。
//! 理由：真正会爆炸的是**树遍历的宽度**，而一张可见瓦片最多只由 4 次展开
//! 产生。反过来若把预算当「可见张数上限」，就只能靠「砍掉一部分瓦片」来
//! 满足预算——那会留下空洞。预算耗尽时停在更粗的层级，覆盖仍然完整。

use crate::camera::{CameraDerived, CameraView};
use crate::config::{FramePlan, LodConfig, TileStatus};
use crate::geometry::{TileGeometry, screen_space_error, tile_geometry};
use geo_core::TileKey;
use glam::DVec3;

/// 单次遍历访问节点的硬上限（保险丝）。
///
/// 为什么需要：`min_level` 的强制下钻不受 [`LodConfig::max_tiles`] 约束
/// （否则冷缓存 + `min_level > 0` 会返回空集）。若 `min_level` 被配成 20
/// 而相机在看整个半球，节点数会到亿级。这里在 26 万节点处截断：正常配置
/// 单帧访问数 ≤ `4·max_tiles + 几层强制下钻`（512 预算下 < 2100），
/// 26 万给它 100 倍余量；同时保证「任何输入都在毫秒级返回」。
pub const MAX_TRAVERSAL_NODES: usize = 1 << 18;

/// 遍历一帧。
///
/// **纯函数**：同样的 `view` / `cfg` / `status` 必然给出相同的 `FramePlan`。
/// 任何输入都不会 panic（退化相机返回空计划）。
pub fn traverse(view: &CameraView, cfg: &LodConfig, status: &impl TileStatus) -> FramePlan {
    let cfg = cfg.sanitized();
    let Some(frame) = view.derived() else {
        return FramePlan::empty();
    };
    let eye = view.eye_ecef;

    // 根瓦片（Geographic 是 2 张、WebMercator 是 1 张）。按近→远访问，
    // 与子瓦片的顺序规则一致。
    let (nx, ny) = cfg.profile.root_tiles();
    let mut roots: Vec<(f64, TileKey)> = Vec::new();
    for y in 0..ny {
        for x in 0..nx {
            if let Some(k) = TileKey::new(cfg.profile, 0, x, y) {
                roots.push((tile_geometry(k, eye).distance, k));
            }
        }
    }
    roots.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    let mut t = Traversal {
        cfg,
        status,
        eye,
        frame,
        visible: Vec::new(),
        requests: Vec::new(),
        splits: 0,
        visits: 0,
    };
    for (_, root) in roots {
        t.visit(root);
    }
    t.finish()
}

/// 按「层级从深到浅、同层键升序」排序。
///
/// 深层优先是 v1 第四节的血泪：下载队列按 `TileId` 升序时粗层排前面，
/// 额度只有 8 的话深层瓦片永远轮不到。
fn sort_deep_first(v: &mut [TileKey]) {
    v.sort_by(|a, b| b.level.cmp(&a.level).then_with(|| a.cmp(b)));
}

struct Traversal<'a, S: TileStatus> {
    cfg: LodConfig,
    status: &'a S,
    eye: DVec3,
    frame: CameraDerived,
    visible: Vec<TileKey>,
    requests: Vec<TileKey>,
    /// 已展开（细化）次数，与 [`LodConfig::max_tiles`] 比较。
    splits: usize,
    /// 已访问节点数，与 [`MAX_TRAVERSAL_NODES`] 比较。
    visits: usize,
}

impl<S: TileStatus> Traversal<'_, S> {
    /// 屏幕空间误差（像素）。公式与出处见 [`crate::lib`] 顶部与 [`crate::geometry`]。
    fn sse(&self, key: TileKey, g: &TileGeometry) -> f64 {
        screen_space_error(key, g, &self.frame)
    }

    /// 包围球是否与视锥圆锥相交。
    ///
    /// 用 `asin(radius / 中心距离)` 而不是 `atan`：这里问的是「球有没有
    /// **伸进**圆锥」，球心偏 half_cone 之外、球半径的**角半径**之内仍可能
    /// 有球面点落在圆锥里，`asin` 给的角半径**更大**，因此是保守的
    /// （`atan` 会漏，见 v1 第五节第 3 条）。
    /// 相机在包围球内部时直接判可见（球包住相机，必然有交点）。
    fn in_cone(&self, g: &TileGeometry) -> bool {
        if g.center_distance <= g.radius {
            return true;
        }
        let to_center = (g.center - self.eye).normalize();
        let angle = to_center.dot(self.frame.forward).clamp(-1.0, 1.0).acos();
        angle <= self.frame.half_cone + (g.radius / g.center_distance).asin()
    }

    /// 访问一个节点。返回「本子树是否产出了可见瓦片」。
    fn visit(&mut self, key: TileKey) -> bool {
        if self.visits >= MAX_TRAVERSAL_NODES {
            return false;
        }
        self.visits += 1;

        let g = tile_geometry(key, self.eye);
        if !g.faces_camera || !self.in_cone(&g) {
            return false;
        }

        let sse = self.sse(key, &g);
        let forced = key.level < self.cfg.min_level;
        let wants_refine = sse >= self.cfg.max_sse;

        if key.level < self.cfg.max_level
            && (forced || wants_refine)
            && let Some(kids) = key.children()
        {
            // 子瓦片：先筛可见性，再按近→远排序（Cesium.js 210797-210900）。
            let mut cand: Vec<(f64, TileKey, bool)> = Vec::with_capacity(4);
            for kid in kids {
                let kg = tile_geometry(kid, self.eye);
                if !kg.faces_camera || !self.in_cone(&kg) {
                    continue;
                }
                cand.push((kg.distance, kid, self.status.has_data(kid)));
            }
            cand.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

            if cand.is_empty() {
                // 四块子瓦片全在屏幕外 → **父瓦片也不画**。
                //
                // 这里必须放弃「子瓦片没画出来就退回画父瓦片」的兜底。
                // 早期版本有那条兜底，结果同一帧里混进 L4~L6 的巨型瓦片：
                // 包围球对巨型瓦片过于宽松（`asin(r/cd)` 在 r 很大时给出
                // 30°+ 的余量），父瓦片被判「擦到」视锥，而子瓦片的球够不着
                // 圆锥 → 四个子全被剔 → 兜底把父瓦片塞进可见集。实测 200 km
                // 机位因此混进 L4（sse=5.5，早该细分）。
                //
                // 兜底本来就是多余的：包围球与圆锥的相交判据是**保守**的，
                // 只要父瓦片有像素落在视锥里，覆盖该像素的子瓦片的球必然
                // 也与圆锥相交，于是 `cand` 非空。`cand` 为空 ⇒ 父瓦片真的
                // 全在屏幕外。
                return false;
            }

            // `level < min_level` 只是中间节点：不需要数据，也不吃预算。
            // 其余情况必须「子瓦片全都有数据」才展开，否则回退画自己
            // （Cesium.js 210747-210761），这样可见集才不会重叠或留洞。
            let ready = forced || cand.iter().all(|(_, _, has)| *has);
            let budget_ok = forced || self.splits < self.cfg.max_tiles;

            if ready && budget_ok {
                self.splits += 1;
                let mut any = false;
                for (_, kid, _) in &cand {
                    any |= self.visit(*kid);
                }
                return any;
            }
            // 没就绪或没预算：把缺的子瓦片排进请求队列。**必须请求**，
            // 否则下一帧还是缺，永远细化不下去（v1 「请求中标记只在
            // 整块拼齐时清 → 死锁」同类）。
            for (_, kid, has) in &cand {
                if !*has {
                    self.requests.push(*kid);
                }
            }
        }

        // 走到这里就是「本瓦片要画自己」。
        //
        // 能走到这里的必然是 `level >= min_level`：`level < min_level` 的瓦片
        // 在上面那段里要么被强制下钻（`forced` 让 `ready`/`budget_ok` 都为真），
        // 要么因为「子瓦片全在屏幕外」提前返回。这条断言把「粗层不进
        // `visible`」这条不变量钉死在代码里——它是 v1 第五节最贵的一条。
        debug_assert!(
            key.level >= self.cfg.min_level,
            "粗层 {key:?} 不该走到 emit 分支（min_level={}）",
            self.cfg.min_level
        );
        self.visible.push(key);
        if !self.status.has_data(key) {
            self.requests.push(key);
        }
        true
    }

    fn finish(mut self) -> FramePlan {
        sort_deep_first(&mut self.visible);
        sort_deep_first(&mut self.requests);
        self.requests.dedup();
        FramePlan {
            visible: self.visible,
            requests: self.requests,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use geo_core::{Ellipsoid, Profile};
    use std::collections::HashSet;

    /// 全部有数据。
    struct AllData;
    impl TileStatus for AllData {
        fn has_data(&self, _: TileKey) -> bool {
            true
        }
    }
    /// 全部没数据（冷启动）。
    struct NoData;
    impl TileStatus for NoData {
        fn has_data(&self, _: TileKey) -> bool {
            false
        }
    }
    /// 「L{0} 及更浅都有数据」——模拟已经下到某一层的缓存。
    struct HasUpTo(u32);
    impl TileStatus for HasUpTo {
        fn has_data(&self, key: TileKey) -> bool {
            key.level <= self.0
        }
    }

    fn base_cfg() -> LodConfig {
        LodConfig {
            max_level: 18,
            ..LodConfig::default()
        }
    }

    /// 某层包含 `(lon, lat)` 的那块瓦片的中心（弧度）。
    ///
    /// 用「瓦片中心」当机位并不是为了讨好实现：它让「相机到瓦片近点的
    /// 距离」精确等于高程，SSE 的期望值可以手算核对（见各测试里的算式）。
    fn tile_center(profile: Profile, level: u32, lon_d: f64, lat_d: f64) -> (f64, f64) {
        let (nx, ny) = profile.tiles_at(level);
        let x = (((lon_d + 180.0) / 360.0) * nx as f64).floor() as u64;
        let y = (((lat_d + 90.0) / 180.0) * ny as f64).floor() as u64;
        let e = profile
            .tile_extent(level, x.min(nx - 1), y.min(ny - 1))
            .expect("合法瓦片");
        (e.center_lon(), e.center_lat())
    }

    /// 造相机：`pitch` 是与水平面的夹角（90° = 垂直下看）。
    ///
    /// 视线目标点放在「正下方点的北向 `alt / tan(pitch)` 米处」，于是
    /// `pitch = 90°` 恰好是正下方 `alt` 米、`pitch = 30°` 是斜视。
    fn camera(
        lon: f64,
        lat: f64,
        alt: f64,
        pitch_d: f64,
        viewport: (u32, u32),
        fov_d: f64,
    ) -> CameraView {
        let e = Ellipsoid::WGS84;
        let eye = e.to_ecef(lon, lat, alt);
        let ground = e.to_ecef(lon, lat, 0.0);
        let d = if pitch_d >= 89.999 {
            0.0
        } else {
            alt / pitch_d.to_radians().tan()
        };
        let target = ground + e.north(lon, lat) * d;
        CameraView::new(eye, target, fov_d.to_radians(), viewport)
    }

    /// 可见集里包含 `(lon, lat)` 的那块瓦片的层级。
    ///
    /// 顺带断言「不重叠」：同一点被**不同层级**的瓦片命中 ⇒ 真的重叠了；
    /// 同一层级的同点多命中只是「点恰好落在瓦片公共边界上」
    /// （`GeoExtent::contains` 含端点），不算重叠。
    fn level_at(plan: &FramePlan, lon: f64, lat: f64) -> Option<u32> {
        let hits: Vec<u32> = plan
            .visible
            .iter()
            .filter(|k| k.extent().contains(lon, lat))
            .map(|k| k.level)
            .collect();
        assert!(
            hits.iter().all(|l| Some(*l) == hits.first().copied()),
            "({:.4}°, {:.4}°) 同时被不同层级的瓦片覆盖（可见集重叠！）：{hits:?}",
            lon.to_degrees(),
            lat.to_degrees()
        );
        hits.first().copied()
    }

    fn level_range(plan: &FramePlan) -> u32 {
        let lv = plan.visible_levels();
        lv.last().copied().unwrap_or(0) - lv.first().copied().unwrap_or(0)
    }

    // ---------------------------------------------------------------- 层级深度

    /// **全球视图：12 000 km 高程、垂直下看 → 正下方是 L2。**
    ///
    /// 手算（口径与 Cesium 完全一致，见 crate 顶部行号）：
    ///
    /// ```text
    /// 几何误差 L0 = 6378137·2π·0.25/(64·2)         = 78271.517 m
    /// SSE 系数    = 视口高 / (距离 · 2tan(fov/2))  = 900 / (12e6 · 1.1547)
    /// sse(L0) = 78271.5 · 6.495e-5 = 5.08  > 2 → 细化
    /// sse(L1) = 39135.8 · 6.495e-5 = 2.54  > 2 → 细化
    /// sse(L2) = 19567.9 · 6.495e-5 = 1.27 ≤ 2 → 画 L2
    /// ```
    ///
    /// 机位取 L2 瓦片的正中心，于是「近点距离」精确等于高程 12 000 km，
    /// 上式无需修正。
    ///
    /// 允许同一帧里出现 **L1**：地平线附近的瓦片近点距离可达 1.72e7 m，
    /// sse(L1) 降到 1.77 ≤ 2，本来就该画得比正下方粗一级（这也是 Cesium
    /// 的行为——边缘永远比中心糊）。**但绝不能出现 L3 及更深**：sse(L2)
    /// 在最远处也只有 1.83，没有理由再细分。
    #[test]
    fn 全球视图正下方是l2() {
        let (lon, lat) = tile_center(Profile::Geographic, 2, 116.39, 39.91);
        let view = camera(lon, lat, 12_000_000.0, 90.0, (1600, 900), 60.0);
        let plan = traverse(&view, &base_cfg(), &AllData);

        assert_eq!(level_at(&plan, lon, lat), Some(2), "全球视图正下方应是 L2");
        assert!(
            plan.visible_levels().iter().all(|l| *l <= 2),
            "全球视图不该出现 L3 及更深（sse(L2) 最差 1.83 已达标），实际 {:?}",
            plan.visible_levels()
        );
        // 每张 L2 瓦片约 45°×45°，49.7° 圆锥下可见十几张。
        assert!(
            (8..=40).contains(&plan.visible.len()),
            "全球视图的可见张数应在一二十张量级，实际 {}",
            plan.visible.len()
        );
    }

    /// **城市级：200 km 高程 → L8。**
    ///
    /// ```text
    /// sse(L7) = 611.5 · (900/(2e5·1.1547)) = 611.5·3.897e-3 = 2.38 > 2 → 细化
    /// sse(L8) = 305.7 · 3.897e-3           = 1.19 ≤ 2 → 画
    /// ```
    /// 与「200 km 高空用 z8 影像」的公开经验一致（Google/OSM 的 zoom 与
    /// 高程对照表：200 km ≈ z8）。
    #[test]
    fn 城市级落在l8() {
        let (lon, lat) = tile_center(Profile::Geographic, 8, 116.39, 39.91);
        let view = camera(lon, lat, 200_000.0, 90.0, (1600, 900), 60.0);
        let plan = traverse(&view, &base_cfg(), &AllData);

        assert_eq!(level_at(&plan, lon, lat), Some(8), "200 km 高程应是 L8");
        let levels = plan.visible_levels();
        assert!(
            levels.iter().all(|l| *l >= 7),
            "200 km 高程不该出现 L6 及更粗，实际 {levels:?}"
        );
    }

    /// **街景级：1 km 高程 → L15。**
    ///
    /// ```text
    /// sse(L14) = 4777.6 · (900/(1000·1.1547)) = 4777.6·0.77942 = 3.72 > 2 → 细化
    /// sse(L15) = 2388.8 · 0.77942            = 1.86 ≤ 2 → 画
    /// ```
    /// 与「1 km 视高对应 z15~z16 影像」的经验一致。
    #[test]
    fn 街景级落在l15() {
        let (lon, lat) = tile_center(Profile::Geographic, 15, 116.39, 39.91);
        let view = camera(lon, lat, 1_000.0, 90.0, (1600, 900), 60.0);
        let plan = traverse(&view, &base_cfg(), &AllData);

        assert_eq!(level_at(&plan, lon, lat), Some(15), "1 km 高程应是 L15");
        assert!(
            plan.visible_levels().iter().all(|l| *l >= 13),
            "1 km 高程不该回到 L12 及更粗，实际 {:?}",
            plan.visible_levels()
        );
    }

    /// **阈值就是阈值：`max_sse` 取 4 / 2 / 1 应分别得 L1 / L2 / L3。**
    ///
    /// 这条把「SSE 公式 + 阈值比较方向」一起钉住：
    /// sse(L0)=5.08、sse(L1)=2.54、sse(L2)=1.27（数值来历同上一条测试）。
    /// - `max_sse = 4` ：L0 细化，L1 达标 → 1
    /// - `max_sse = 2` ：L1 细化，L2 达标 → 2
    /// - `max_sse = 1` ：L2 细化，L3 达标 → 3
    ///
    /// 若比较写成 `>` 而不是 `>=`，`max_sse = 2.54` 时边界行为会错一级；
    /// 若公式少了 `2tan(fov/2)` 里的 2，三级会整体偏移。
    #[test]
    fn sse阈值决定层级() {
        let (lon, lat) = tile_center(Profile::Geographic, 2, 116.39, 39.91);
        let view = camera(lon, lat, 12_000_000.0, 90.0, (1600, 900), 60.0);
        for (max_sse, expect) in [(4.0, 1u32), (2.0, 2), (1.0, 3)] {
            let cfg = LodConfig {
                max_sse,
                ..base_cfg()
            };
            let plan = traverse(&view, &cfg, &AllData);
            assert_eq!(
                level_at(&plan, lon, lat),
                Some(expect),
                "max_sse={max_sse} 时应画出 L{expect}（sse: L0=5.08 L1=2.54 L2=1.27）"
            );
        }
    }

    /// **WebMercator 在同一机位比 Geographic 深一级。**
    ///
    /// 根层列数 1 对 2 → L0 几何误差翻倍（156543.03 vs 78271.52）→
    /// 同一距离下多细化一级：sse(L2)=2.54 > 2 → 细化到 L3（1.27）。
    ///
    /// 守的 bug：把 `root_tiles()` 写死成 `(1,1)`，Geographic 的层级会
    /// 整体差一级，而两种剖分混用时缓存键正确、层级却错，很难看出来。
    #[test]
    fn webmercator比geographic深一级() {
        let (lon, lat) = tile_center(Profile::WebMercator, 3, 0.0, 0.0);
        let view = camera(lon, lat, 12_000_000.0, 90.0, (1600, 900), 60.0);
        let cfg = LodConfig {
            profile: Profile::WebMercator,
            ..base_cfg()
        };
        let plan = traverse(&view, &cfg, &AllData);
        assert_eq!(
            level_at(&plan, lon, lat),
            Some(3),
            "WebMercator 应在 L3（Geographic 是 L2），可见层 {:?}",
            plan.visible_levels()
        );
        assert!(
            plan.visible
                .iter()
                .all(|k| k.profile == Profile::WebMercator)
        );
    }

    /// **斜视（pitch 30°）必须比俯视看到更多层级、更多瓦片**（v1 第五节
    /// 第 5 条：测 LOD 必须用斜视，否则 L0 恰好通过、bug 测不出来）。
    ///
    /// 机位：20 km 高程，20°N。
    /// - 俯视：全部瓦片的近点距离都在 20~31 km，层级 10~11（`range ≤ 1`）。
    /// - 斜视 30°：屏幕下边缘几乎水平，看到 500 km 外的地平线（L6~L7），
    ///   上边缘仍看到 23 km（L11），层级跨度 ≥ 4。
    #[test]
    fn 斜视比俯视层级跨度更大() {
        let (lon, lat) = tile_center(Profile::Geographic, 9, 116.39, 20.0);
        let nadir = traverse(
            &camera(lon, lat, 20_000.0, 90.0, (1600, 900), 60.0),
            &base_cfg(),
            &AllData,
        );
        let oblique = traverse(
            &camera(lon, lat, 20_000.0, 30.0, (1600, 900), 60.0),
            &base_cfg(),
            &AllData,
        );

        assert!(
            !nadir.is_empty() && !oblique.is_empty(),
            "两种机位都应有瓦片"
        );
        assert!(
            oblique.visible.len() > nadir.visible.len(),
            "斜视应看到更多瓦片：{} vs {}",
            oblique.visible.len(),
            nadir.visible.len()
        );
        assert!(
            level_range(&oblique) >= 4,
            "斜视的层级跨度应 ≥4，实际 {:?}（range {}）",
            oblique.visible_levels(),
            level_range(&oblique)
        );
        assert!(
            level_range(&nadir) <= 2,
            "俯视的层级跨度应 ≤2，实际 {:?}",
            nadir.visible_levels()
        );
        assert!(
            oblique.visible_levels().first().copied().unwrap_or(99)
                < nadir.visible_levels().first().copied().unwrap_or(0),
            "斜视远方应出现比俯视更粗的瓦片：斜视 {:?} 俯视 {:?}",
            oblique.visible_levels(),
            nadir.visible_levels()
        );
    }

    // ------------------------------------------------------------ 粗层与可见性

    /// **`level < min_level` 的瓦片绝不进 `visible`，但可见集也不能因此为空**
    /// （v1 第五节第 1 条）。
    ///
    /// v1 的 bug 形态：粗层既加进可见集又继续细分，于是「背面的粗瓦片」
    /// 占满队列预算；近距时预算被吃光，新瓦片一个都进不来，可见集归零，
    /// LOD 静默退化成一张单网格（画面极糊但不报错）。
    ///
    /// 判据：`min_level = 3` 时 `visible` 全部 ≥ L3 且非空。冷缓存下也一样
    /// ——粗层只是中间节点，没有数据也必须下钻。
    #[test]
    fn 粗层不进可见集() {
        let (lon, lat) = tile_center(Profile::Geographic, 2, 116.39, 39.91);
        let view = camera(lon, lat, 12_000_000.0, 90.0, (1600, 900), 60.0);
        let cfg = LodConfig {
            min_level: 3,
            ..base_cfg()
        };
        let hot = traverse(&view, &cfg, &AllData);
        let cold = traverse(&view, &cfg, &NoData);
        for plan in [&hot, &cold] {
            assert!(!plan.is_empty(), "min_level=3 时可见集不能为空");
            assert!(
                plan.visible.iter().all(|k| k.level >= 3),
                "粗层（< L3）混进了可见集：{:?}",
                plan.visible_levels()
            );
            // 粗层也不该被请求：它永远不会被画，下载它是纯浪费额度
            // （v1 第四节：粗层占满下载队列，深层瓦片永远轮不到）。
            assert!(
                plan.requests.iter().all(|k| k.level >= 3),
                "被跳过的粗层不该进请求队列，实际 {:?}",
                plan.requests.iter().map(|k| k.level).collect::<Vec<_>>()
            );
        }
        assert!(!cold.requests.is_empty(), "冷缓存下 L3 瓦片必须被请求");
        assert!(
            hot.requests.is_empty(),
            "热缓存不该产生请求，实际 {:?}",
            hot.requests.iter().map(|k| k.level).collect::<Vec<_>>()
        );
    }

    /// **跨赤道的粗瓦片不能被「中心点判据」漏掉**（端到端）。
    ///
    /// 机位：30°N、2000 km、垂直下看。可见球冠半径
    /// `acos(R/(R+h)) = 40.4°`，南界到 -10.4°。Geo L1 的 `y=0` 覆盖
    /// `[-90°, 0°]`、中心在 -45°（看不见），北边缘 0° 可见。
    ///
    /// `max_sse` 设成 1e9（永远"已达标"）+ `min_level = 1`（强制下钻到 L1），
    /// 把测试聚焦到**可见性判据**：唯一可能漏掉这块瓦片的原因就是用了中心点。
    #[test]
    fn 跨赤道粗瓦片必须可见() {
        let critical = TileKey::new(Profile::Geographic, 1, 3, 0).expect("L1 是 4×2");
        let e = Ellipsoid::WGS84;
        let lon_c = critical.extent().center_lon();
        // 机位放在临界瓦片的正北：经度用瓦片中心，纬度 30°N。
        let eye = e.to_ecef(lon_c, 30.0_f64.to_radians(), 2_000_000.0);
        let target = e.to_ecef(lon_c, 30.0_f64.to_radians(), 0.0);
        let view = CameraView::new(eye, target, 60.0_f64.to_radians(), (1600, 900));

        // 前提：它的中心点确实背对相机，否则这条测试证明不了中心点判据会漏。
        let center_up = e.surface_normal(lon_c, critical.extent().center_lat());
        let center_pos = e.to_ecef(lon_c, critical.extent().center_lat(), 0.0);
        assert!(
            center_up.dot(eye - center_pos) < 0.0,
            "前提不成立：临界瓦片的中心点竟然朝向相机"
        );

        let cfg = LodConfig {
            min_level: 1,
            max_level: 1,
            max_sse: 1e9,
            ..base_cfg()
        };
        let plan = traverse(&view, &cfg, &AllData);
        assert!(
            plan.visible.iter().any(|k| k.level == 1 && k.y == 0),
            "南半球的 L1 瓦片必须出现在可见集里（否则整个南半球子树被连根拔掉），实际 {:?}",
            plan.visible
        );
        assert!(
            plan.visible.contains(&critical),
            "横跨相机经线的那块（{critical:?}，中心在 -45°）必须在，实际 {:?}",
            plan.visible
        );
        assert!(
            plan.visible.iter().any(|k| k.y == 1),
            "北半球的 L1 瓦片当然也要在，实际 {:?}",
            plan.visible
        );
    }

    /// 极区（相机在北极点正上方）也要有瓦片，且都紧贴北极那一行。
    ///
    /// 守的 bug：经度在极点无定义，采样点全部重合 → 包围球半径 0 →
    /// 「距离 ≥ 半径」的视锥判据把一切都判成不可见，画面全黑。
    /// 另一类 bug：经度作差不做绕回归一化，极区附近跨 ±180° 的瓦片被判到
    /// 地球对面去。
    #[test]
    fn 极区可见集非空() {
        let (lon, lat) = tile_center(Profile::Geographic, 10, 0.0, 89.99);
        let view = camera(lon, lat, 300_000.0, 90.0, (1600, 900), 60.0);
        let plan = traverse(&view, &base_cfg(), &AllData);
        assert!(!plan.is_empty(), "极点正上方必须看得到瓦片");
        for k in &plan.visible {
            // 每块瓦片按**它自己那一层**的行数做比较（不同层的 y 不可比）。
            let (_, ny) = Profile::Geographic.tiles_at(k.level);
            // 判据故意放宽到「北半球」而不是「最北两行」：要抓的 bug 是
            // 经度跨 ±180° 处理错导致瓦片被算到地球对面（y 落到南半球），
            // 而不是「多算了一行」。写死「最北 N 行」会随圆锥半张角、
            // 视口比例漂移，属于脆弱的判据。
            assert!(
                k.y >= ny / 2,
                "北极上空的可见瓦片应全在北半球，{k:?} 不在（该层 ny={ny}）"
            );
        }
    }

    /// 跨 180° 经线：相机在 179.9°E 时，`x = 0`（-180° 起）与
    /// `x = nx-1`（+180° 止）两侧都要出现。
    ///
    /// 守的 bug：把经度居中时用了 `(west + east) / 2`，跨线时得到 0°，
    /// 于是「经度 180 附近」被当成「经度 0 附近」，整块区域消失。
    #[test]
    fn 跨180经线两侧都有瓦片() {
        let (lon, lat) = tile_center(Profile::Geographic, 8, 179.9, 0.0);
        let view = camera(lon, lat, 300_000.0, 90.0, (1600, 900), 60.0);
        let plan = traverse(&view, &base_cfg(), &AllData);
        assert!(!plan.is_empty(), "180° 经线上必须看得到瓦片");

        let max_level = plan.visible_levels().last().copied().unwrap();
        let (nx, _) = Profile::Geographic.tiles_at(max_level);
        assert!(
            plan.visible.iter().any(|k| k.x == 0),
            "x=0（-180° 一侧）必须出现，实际 {:?}",
            plan.visible
        );
        assert!(
            plan.visible.iter().any(|k| k.x == nx - 1),
            "x={}（+180° 一侧）必须出现，实际 {:?}",
            nx - 1,
            plan.visible
        );
    }

    // -------------------------------------------------------------- 覆盖与排序

    /// **可见集是「不重叠的完整覆盖」**：没有父子同时可见，且视野中心
    /// 一带每个点恰好被一块瓦片覆盖。
    ///
    /// 守的 bug（两个一起抓）：
    /// 1. 父子同时可见 → 同区域画两遍，深度冲突 + 影像拼接错位；
    /// 2. 细化到一半就丢弃子树 → 画面出现「背景色的方块」。
    ///
    /// 机位 100 km、近垂直下看，视野中心 ±15 km 内的 81 个采样点必须各自
    /// 恰好命中一块瓦片（`level_at` 里顺带断言「不超过一块」）。
    #[test]
    fn 可见集不重叠且覆盖视野中心() {
        let (lon, lat) = tile_center(Profile::Geographic, 11, 116.39, 39.91);
        let view = camera(lon, lat, 100_000.0, 90.0, (1600, 900), 60.0);
        let plan = traverse(&view, &base_cfg(), &AllData);
        assert!(!plan.is_empty());

        // ① 没有父子同时可见。
        let set: HashSet<TileKey> = plan.visible.iter().copied().collect();
        assert_eq!(set.len(), plan.visible.len(), "可见集里不该有重复瓦片");
        for k in &plan.visible {
            let mut cur = Some(*k);
            while let Some(p) = cur.and_then(|c| c.parent()) {
                assert!(
                    !set.contains(&p),
                    "父子同时可见：{k:?} 与它的祖先 {p:?}，可见层 {:?}",
                    plan.visible_levels()
                );
                cur = Some(p);
            }
        }

        // ② 视野中心 ±12 km 的网格逐点命中。
        // 100 km 高程、49.7° 圆锥的地面半径是 118 km，±12 km 稳稳在中心。
        // 步长 3 km 换算成弧度：3/111.32 km-per-degree → degree → rad。
        let step = (3.0_f64 / 111.32).to_radians();
        for i in -4..=4 {
            for j in -4..=4 {
                let p_lon = lon + f64::from(i) * step / lat.cos();
                let p_lat = lat + f64::from(j) * step;
                assert!(
                    level_at(&plan, p_lon, p_lat).is_some(),
                    "({:.4}°, {:.4}°) 没有瓦片覆盖（可见集有洞）",
                    p_lon.to_degrees(),
                    p_lat.to_degrees()
                );
            }
        }
    }

    /// **`visible` 必须按层级从深到浅排序**。
    ///
    /// 守的 bug：不排序 → 渲染层按顺序上传/绘制，远处的粗瓦片先画，
    /// 近处的细瓦片后画；配合深度测试问题会表现为「近处被糊住」。
    /// 深层优先也是渲染层做「同帧 LOD 混合」时的前提。
    #[test]
    fn 可见集按深度从深到浅排序() {
        let (lon, lat) = tile_center(Profile::Geographic, 9, 116.39, 20.0);
        let plan = traverse(
            &camera(lon, lat, 20_000.0, 30.0, (1600, 900), 60.0),
            &base_cfg(),
            &AllData,
        );
        assert!(plan.visible.len() >= 4, "斜视机位应有足够多的瓦片");
        for w in plan.visible.windows(2) {
            assert!(
                w[0].level >= w[1].level,
                "可见集没按深到浅排序：{:?} 之后是 {:?}",
                w[0],
                w[1]
            );
        }
    }

    // ---------------------------------------------------------------- 请求队列

    /// 热缓存（全都有数据）时不该产生任何请求。
    ///
    /// 守的 bug：v1 去重只看「在飞」，下载完清标记 → 下一轮又排出来 →
    /// 无限重复下载（实测 13 fps）。遍历侧的责任是：**有数据就不要请求**。
    #[test]
    fn 热缓存不产生请求() {
        let (lon, lat) = tile_center(Profile::Geographic, 9, 116.39, 39.91);
        let plan = traverse(
            &camera(lon, lat, 200_000.0, 90.0, (1600, 900), 60.0),
            &base_cfg(),
            &AllData,
        );
        assert!(!plan.is_empty());
        assert!(
            plan.requests.is_empty(),
            "全有数据却仍有请求：{:?}",
            plan.requests
        );
    }

    /// **请求队列只含真正缺数据的瓦片，且停在前沿**（v1 第四节）。
    ///
    /// 机位 20 km / pitch 30°，缓存「L9 及更浅都有数据」。于是近处瓦片在
    /// L9 想继续细分却缺子瓦片 → 请求 L10；远处瓦片 sse 已达标 → 不请求。
    /// 判据：请求集非空、全部是 L10、且没有一块是「其实已经有数据」的。
    ///
    /// 守的 bug：v1 拿「在飞」当唯一去重依据，下载完清标记后又排出来 →
    /// 同一张瓦片反复下载（实测 13 fps）。遍历侧的责任是：有数据就不要请求。
    #[test]
    fn 请求队列只含缺数据的() {
        let (lon, lat) = tile_center(Profile::Geographic, 9, 116.39, 20.0);
        let view = camera(lon, lat, 20_000.0, 30.0, (1600, 900), 60.0);
        let status = HasUpTo(9);
        let plan = traverse(&view, &base_cfg(), &status);

        assert!(!plan.requests.is_empty(), "前沿缺 L10，必须请求");
        for k in &plan.requests {
            assert!(!status.has_data(*k), "{k:?} 已有数据却仍被请求");
            assert_eq!(k.level, 10, "前沿应恰好是 L10，实际 {k:?}");
        }
        let uniq: HashSet<&TileKey> = plan.requests.iter().collect();
        assert_eq!(uniq.len(), plan.requests.len(), "请求队列不该有重复");
        // 可见集必须跨越多层，否则「深优先」根本无从体现。
        assert!(
            plan.visible_levels().len() >= 2,
            "该机位可见集应跨多层（斜视），实际 {:?}",
            plan.visible_levels()
        );
    }

    /// **排序规则：深层在前、同层按 `(x, y)` 升序。**
    ///
    /// 守的 bug（v1 实测）：下载队列按 `TileId` 升序 → 粗层排前面 →
    /// 额度只有 8 时深层瓦片永远轮不到，实测 `pending` 前两项是 L3 瓦片
    /// 而可见集里有 L7/L8。这条直接对排序函数下断言，不依赖机位。
    #[test]
    fn 排序把深层排前面() {
        let p = Profile::Geographic;
        let mut v = vec![
            TileKey::new(p, 2, 0, 0).unwrap(),
            TileKey::new(p, 5, 1, 0).unwrap(),
            TileKey::new(p, 0, 1, 0).unwrap(),
            TileKey::new(p, 5, 0, 1).unwrap(),
        ];
        sort_deep_first(&mut v);
        let got: Vec<(u32, u64, u64)> = v.iter().map(|k| (k.level, k.x, k.y)).collect();
        assert_eq!(
            got,
            vec![(5, 0, 1), (5, 1, 0), (2, 0, 0), (0, 1, 0)],
            "应先 L5（按 x/y 升序）再 L2 再 L0"
        );
    }

    // ---------------------------------------------------------------- 预算与退化

    /// **预算耗尽（`max_tiles = 0`）不 panic、不返回空集**。
    ///
    /// v1 的 bug 形态：预算被粗层吃光 → 可见集归零 → 画面只剩一张单网格。
    /// 正确行为是「停在更粗的层级」：覆盖完整、细节差一些，但绝不空。
    #[test]
    fn 预算耗尽时停在粗层且不空() {
        let (lon, lat) = tile_center(Profile::Geographic, 2, 116.39, 39.91);
        let view = camera(lon, lat, 12_000_000.0, 90.0, (1600, 900), 60.0);

        let zero = LodConfig {
            max_tiles: 0,
            ..base_cfg()
        };
        let plan = traverse(&view, &zero, &AllData);
        assert!(!plan.is_empty(), "预算为 0 也不能返回空集");
        assert!(
            plan.visible.iter().all(|k| k.level == 0),
            "预算为 0 时应停在 L0（不再展开），实际 {:?}",
            plan.visible_levels()
        );

        // 强制下钻不受预算约束：min_level 必须被满足，即使预算为 0。
        let deep = LodConfig {
            min_level: 4,
            max_tiles: 0,
            ..base_cfg()
        };
        let plan = traverse(&view, &deep, &AllData);
        assert!(!plan.is_empty(), "min_level 强制下钻后仍不能空");
        assert!(
            plan.visible.iter().all(|k| k.level == 4),
            "min_level=4 + 预算 0 应停在 L4，实际 {:?}",
            plan.visible_levels()
        );
    }

    /// 预算放大只会让可见集更深，不会破坏不变量（单调性）。
    ///
    /// 守的 bug：把预算当「可见张数上限」，于是「预算变大」反而让
    /// 某些瓦片被砍掉（可见集不再是覆盖）。这里断言：预算变大后
    /// 最深层的层级不减，且可见集始终非空、有序。
    #[test]
    fn 预算越大层级越深或持平() {
        let (lon, lat) = tile_center(Profile::Geographic, 2, 116.39, 39.91);
        let view = camera(lon, lat, 1_000_000.0, 90.0, (1600, 900), 60.0);
        let mut prev_deepest = 0;
        for budget in [0usize, 1, 4, 16, 64, 512] {
            let cfg = LodConfig {
                max_tiles: budget,
                ..base_cfg()
            };
            let plan = traverse(&view, &cfg, &AllData);
            assert!(!plan.is_empty(), "预算 {budget} 时不能空");
            let deepest = plan.visible_levels().last().copied().unwrap();
            assert!(
                deepest >= prev_deepest,
                "预算 {budget} 时最深层 {deepest} 反而比前一档 {prev_deepest} 浅"
            );
            prev_deepest = deepest;
        }
        assert_eq!(prev_deepest, 5, "1e6 m 高程的 SSE 解应是 L5（见下方算式）");
    }

    /// 退化相机 / 空视口 → 空计划，不 panic（交互过程中必然出现）。
    #[test]
    fn 退化相机返回空计划() {
        let cfg = base_cfg();
        let eye = Ellipsoid::WGS84.to_ecef(0.0, 0.0, 1e6);
        let view = CameraView::new(eye, eye, 60.0_f64.to_radians(), (1600, 900));
        assert_eq!(traverse(&view, &cfg, &AllData), FramePlan::empty());

        let view = CameraView::new(eye, DVec3::ZERO, 60.0_f64.to_radians(), (0, 900));
        assert_eq!(traverse(&view, &cfg, &AllData), FramePlan::empty());

        let view = CameraView::new(eye, DVec3::NAN, 60.0_f64.to_radians(), (1600, 900));
        assert_eq!(traverse(&view, &cfg, &AllData), FramePlan::empty());

        let view = CameraView::new(eye, DVec3::ZERO, f64::NAN, (1600, 900));
        assert_eq!(traverse(&view, &cfg, &AllData), FramePlan::empty());
    }

    /// 非法配置经 `sanitized` 后仍能产出合理结果，不 panic。
    #[test]
    fn 非法配置不panic() {
        let (lon, lat) = tile_center(Profile::Geographic, 2, 116.39, 39.91);
        let view = camera(lon, lat, 12_000_000.0, 90.0, (1600, 900), 60.0);
        let bad = LodConfig {
            min_level: 20,
            max_level: 3,
            max_sse: f64::NAN,
            ..base_cfg()
        };
        let plan = traverse(&view, &bad, &AllData);
        assert!(!plan.is_empty(), "非法配置也必须给出非空结果");
        assert!(
            plan.visible.iter().all(|k| k.level <= 3),
            "max_level 被夹到 3，实际 {:?}",
            plan.visible_levels()
        );
    }

    /// 相机在地表以下（穿过地面）也不 panic，且仍返回覆盖（不是空集）。
    ///
    /// 守的 bug：高程为负时 `distance` 可能算成 0 或负数，SSE 变成 NaN，
    /// 细化判据全部失效 → 结果不确定（取决于 NaN 比较的随机结果）。
    #[test]
    fn 地下相机不产生nan() {
        let (lon, lat) = tile_center(Profile::Geographic, 5, 116.39, 39.91);
        let view = camera(lon, lat, -50_000.0, 90.0, (1600, 900), 60.0);
        let plan = traverse(&view, &base_cfg(), &AllData);
        assert!(
            !plan.is_empty(),
            "地下 50 km 也应有覆盖（精度会退化到最深层）"
        );
        assert!(
            plan.visible.iter().all(|k| k.level <= base_cfg().max_level),
            "层级不能越界"
        );
    }
}
