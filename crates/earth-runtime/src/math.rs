//! 输入到相机操作的换算。
//!
//! # 为什么这段代码要搬进 SDK
//!
//! 它原先住在 `earth-platform::window` 里——一个「平台适配」crate。
//! 但这些公式里**没有一行与平台有关**：全是视口尺寸、fov、椭球半径。
//! 放在平台层导致的直接后果是：Web 端无法使用它们（JS 拿不到 Rust 的
//! 函数），于是 `index.html` 里用固定角速度重写了一遍，三端手感从一开始
//! 就不一致。
//!
//! # 关键教训：不能用固定角速度
//!
//! 早期 Web 端直接复用固定角速度（0.005 弧度/像素）：全球视图下勉强能用，
//! 一拉近地球在屏幕上变大，同样拖 100 px 就把相机甩到几十公里外。
//! 正确做法是让灵敏度随**视口尺寸**与**相机距离**变化。
//!
//! 下面每个函数都保留了从原位置带来的详细说明，避免迁移时丢掉踩坑记录。

/// 滚轮一格的缩放倍率。
///
/// 用指数而不是线性，跨尺度缩放手感一致：同样的格子数，在任何距离下
/// 都缩放到相同的**比例**。
pub const ZOOM_BASE: f64 = 1.1;

/// 平移的阻尼：纬度方向额外乘它。
///
/// 等距圆柱近似下同样的像素对应更小的纬度变化，而且纬度有 ±85° 硬钳制，
/// 太快会频繁撞墙。
const PAN_LAT_DAMPING: f64 = 0.7;

/// 倾斜的阻尼。
///
/// 倾斜是有硬限位的有限量程（pitch 只有 0…90°），完全跟手会让用户
/// 两下就把视角撞到头顶的天花板上。0.7 是「够快」与「不至于撞墙」的折中。
pub const ORBIT_DAMPING: f64 = 0.7;

/// 拖拽灵敏度的手感系数。
///
/// [`surface_rad_per_pixel`] 的公式是纯几何基准，偏「飞」：远距时
/// 「拖满球直径」会转过 180°，近距时完全跟手。实测 Google Earth
/// 全球视图约 0.15°/px，这里取 0.40 让全球视图约 0.16°/px，
/// 拉近后仍按比例递减。
pub const PAN_GAIN: f64 = 0.40;

/// 把滚轮刻度换算成缩放倍率。
///
/// 向上滚（`ticks > 0`）拉近，倍率 `< 1.0`；向下滚拉远。
/// 非有限输入返回 1.0（不改变相机），避免 NaN 传播到相机距离。
pub fn scroll_to_zoom_factor(ticks: f64) -> f64 {
    if !ticks.is_finite() {
        return 1.0;
    }
    ZOOM_BASE.powf(-ticks)
}

/// 捏合缩放的倍率换算：两指张开＝拉近，收拢＝拉远。
///
/// # 为什么开方
///
/// 直接用 `prev / cur` 时，两指张开一倍就是缩放 2 倍，手感过于敏感。
/// 开方后是 `sqrt(2) ≈ 1.41`，与滚轮一格的量级接近，两种输入的手感
/// 才能一致。
///
/// # 为什么夹住单帧幅度
///
/// Android 在第二根手指刚加入时会给出一次距离突变（上一帧还是单指、
/// 没有捏合距离）。不夹的话地球会一瞬间飞到地表或外太空。
///
/// 返回 1.0 表示「不缩放」，调用方据此跳过多余的重绘请求。
pub fn pinch_zoom_factor(prev: f64, cur: f64) -> f64 {
    if prev <= 1.0 || cur <= 1.0 {
        return 1.0;
    }
    ((prev / cur).sqrt()).clamp(0.5, 2.0)
}

/// 每像素对应的地表角位移，单位弧度。
///
/// # 为什么不能用一个常数
///
/// 见模块文档。正确做法是让灵敏度随**视口尺寸**与**相机距离**变化，
/// 这样地表始终跟着鼠标走。
///
/// # 分两段，因为几何处境不同
///
/// **远距（地球整体在画面内）**：用球的**屏幕半径**做基准。球在画面上的
/// 半角是 `asin(a/d)`，换算成像素得 `r_px`，于是
/// `rad_per_px = π / (2·r_px)`（拖满球直径 = 180°）。
///
/// **近距（地球已超出视野）**：`asin(a/d)` 会饱和到 90°，球半径失去意义。
/// 此时视线近似落在切平面上，用透视公式
/// `2·range·tan(vfov/2) / (h·a)` 才对——这才是严格的「地表跟手」。
///
/// 两段在交界处（球刚占满画面）量级一致，不需要额外过渡；手感系数
/// 统一乘在最后，避免两段各自调参导致交界处跳变。
///
/// # 踩过的坑：Cesium 的 fov 定义在宽的一侧
///
/// `Camera::cesium_fov` 把 60° 定义在**较宽的一侧**。1206×620 的画布
/// `aspect=1.95`，垂直 fov 只有 `2·atan(tan30°/1.95) ≈ 32.8°`，不是 60°。
/// 直接用 60° 会把球的屏幕半径算大一倍，灵敏度直接翻倍——实测拖 200 px
/// 转了 79° 而不是预期的 32°。
///
/// # 参数
///
/// - `width` / `height`：画布像素尺寸（会被钳到至少 1）。
/// - `range`：相机到视线中心的距离，米。非有限或 ≤0 时按 1 处理。
pub fn surface_rad_per_pixel(width: u32, height: u32, range: f64) -> f64 {
    let w = width.max(1);
    let h = height.max(1);
    let hf = f64::from(h);
    let a = earth_math::ellipsoid::Ellipsoid::WGS84.semi_major;
    let range = if range.is_finite() {
        range.max(1.0)
    } else {
        1.0
    };
    // 相机到**地心**距离：`range` 是到视线中心的距离，加半径才接近地心距。
    let d = range + a;
    // 与渲染路径同一套换算，避免两边 fov 语义漂移。
    let vfov = earth_math::camera::Camera::cesium_fov(w, h);

    // 球体角半径占半 fov 的比例。超过 0.95 说明地球已超出视野，
    // 球半径法失效，切到平面法。
    let fill = (a / d).clamp(-1.0, 1.0).asin() / (vfov * 0.5);
    let per_px = if !fill.is_finite() || fill < 0.95 {
        let r_px = (fill * hf * 0.5).max(1.0);
        std::f64::consts::PI / (2.0 * r_px)
    } else {
        2.0 * range * (vfov * 0.5).tan() / (hf * a)
    };
    let out = per_px * PAN_GAIN;
    if out.is_finite() && out > 0.0 {
        out
    } else {
        f64::MIN_POSITIVE
    }
}

/// 把像素位移换算成平移用的 `(delta_lon, delta_lat)`，单位弧度。
///
/// 纬度方向额外乘 0.7：等距圆柱近似下同样的像素对应更小的纬度变化，
/// 而且纬度有 ±85° 硬钳制，太快会频繁撞墙。
///
/// **符号**保持为正，由 `OrbitCamera::pan` 内部做减法，
/// 得到「地球跟手」的效果（右拖 → 视线中心向西）。
pub fn pan_deltas(width: u32, height: u32, range: f64, dx: f64, dy: f64) -> glam::DVec2 {
    if !(dx.is_finite() && dy.is_finite()) {
        return glam::DVec2::ZERO;
    }
    let per_px = surface_rad_per_pixel(width, height, range);
    glam::DVec2::new(dx * per_px, dy * per_px * PAN_LAT_DAMPING)
}

/// 把像素位移换算成倾斜用的 `(delta_heading, delta_pitch)`，单位弧度。
///
/// 水平右拖 → heading 减小（视角跟手转）。
pub fn orbit_deltas(width: u32, height: u32, range: f64, dx: f64, dy: f64) -> glam::DVec2 {
    if !(dx.is_finite() && dy.is_finite()) {
        return glam::DVec2::ZERO;
    }
    let per_px = surface_rad_per_pixel(width, height, range) * ORBIT_DAMPING;
    glam::DVec2::new(-dx * per_px, dy * per_px)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 滚轮向上拉近、向下拉远。
    #[test]
    fn 滚轮方向正确() {
        assert!(scroll_to_zoom_factor(1.0) < 1.0, "向上滚应拉近");
        assert!(scroll_to_zoom_factor(-1.0) > 1.0, "向下滚应拉远");
        assert_eq!(scroll_to_zoom_factor(0.0), 1.0);
        // 非有限输入不改变相机
        assert_eq!(scroll_to_zoom_factor(f64::NAN), 1.0);
        assert_eq!(scroll_to_zoom_factor(f64::INFINITY), 1.0);
    }

    /// 滚轮是指数关系：两格等于一格倍率的平方。
    #[test]
    fn 滚轮是指数关系() {
        let one = scroll_to_zoom_factor(1.0);
        let two = scroll_to_zoom_factor(2.0);
        assert!((two - one * one).abs() < 1e-12);
    }

    /// 捏合张开是拉近、收拢是拉远。
    #[test]
    fn 捏合张开是拉近收拢是拉远() {
        let f = pinch_zoom_factor(100.0, 200.0);
        assert!(f < 1.0, "张开应拉近，实际 {f}");
        assert!((f - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-9);

        let f = pinch_zoom_factor(200.0, 100.0);
        assert!(f > 1.0, "收拢应拉远，实际 {f}");

        assert!((pinch_zoom_factor(150.0, 150.0) - 1.0).abs() < 1e-9);
    }

    /// 捏合单帧幅度必须被夹住（Android 会有距离突变）。
    #[test]
    fn 捏合单帧幅度有上限() {
        assert_eq!(pinch_zoom_factor(10.0, 1000.0), 0.5);
        assert_eq!(pinch_zoom_factor(1000.0, 10.0), 2.0);
        // 非法输入不改变状态
        assert_eq!(pinch_zoom_factor(0.0, 100.0), 1.0);
        assert_eq!(pinch_zoom_factor(100.0, 0.0), 1.0);
    }

    /// 灵敏度必须随距离**递减**：拉近后同样的像素对应更小的角度。
    ///
    /// # 方向为什么是这样（第一版写反了，实测才发现）
    ///
    /// 直觉容易错成「拉近后应该更灵敏」。实际相反：拉近后地表在屏幕上
    /// 被放大，一个像素覆盖的地面距离更短，所以拖同样的像素数，地表
    /// 移动得更少——这才是「跟手」。
    ///
    /// 实测（1200×600 视口）：
    ///
    /// | range | rad/px |
    /// |---|---|
    /// | 24000 km | 2.78e-3 |
    /// | 1000 km | 6.03e-5 |
    /// | 100 km | 6.03e-6 |
    ///
    /// 这正是「固定角速度」的错误所在：那条路径下所有距离都是同一个值，
    /// 于是拉近后拖 100 px 会把相机甩出几十公里。
    #[test]
    fn 灵敏度随距离递减() {
        let far = surface_rad_per_pixel(1200, 600, 2.4e7);
        let mid = surface_rad_per_pixel(1200, 600, 1.0e6);
        let near = surface_rad_per_pixel(1200, 600, 1.0e5);
        assert!(
            far > mid && mid > near,
            "距离越近每像素角度越小（地表跟手）：远 {far} 中 {mid} 近 {near}"
        );
        // 数量级检查：全球视图约 2.8e-3 rad/px（≈0.16°/px，与 Google Earth 同量级）
        assert!(
            far > 1e-3 && far < 5e-3,
            "全球视图灵敏度 {far} 偏离合理区间"
        );
        // 固定角速度的典型值 5e-3 会让远距与近距相等，这里必须不等
        assert!((far / near) > 100.0, "灵敏度随距离的变化幅度太小");
    }

    /// 退化输入不能产生 NaN/负数。
    #[test]
    fn 退化输入安全() {
        for (w, h, r) in [(0u32, 0u32, 0.0f64), (1, 1, -5.0), (1200, 600, f64::NAN)] {
            let v = surface_rad_per_pixel(w, h, r);
            assert!(v.is_finite() && v > 0.0, "{w}×{h} r={r} 得到 {v}");
        }
        assert_eq!(pan_deltas(800, 600, 1e6, f64::NAN, 0.0), glam::DVec2::ZERO);
        assert_eq!(
            orbit_deltas(800, 600, 1e6, 0.0, f64::INFINITY),
            glam::DVec2::ZERO
        );
    }

    /// 平移的纬度分量带阻尼（比经度小）。
    #[test]
    fn 平移纬度带阻尼() {
        let d = pan_deltas(800, 600, 1e6, 100.0, 100.0);
        assert!(d.y.abs() < d.x.abs(), "纬度分量应小于经度");
        let ratio = d.y / d.x;
        assert!((ratio - PAN_LAT_DAMPING).abs() < 1e-12);
    }

    /// 倾斜的 heading 与横向拖拽**反号**（视角跟手转）。
    #[test]
    fn 倾斜方向跟手() {
        let d = orbit_deltas(800, 600, 1e6, 100.0, 0.0);
        assert!(d.x < 0.0, "右拖应让 heading 减小");
        let d = orbit_deltas(800, 600, 1e6, 0.0, 100.0);
        assert!(d.y > 0.0, "下拖应让 pitch 增大");
    }

    /// 倾斜比平移更「钝」（ORBIT_DAMPING < 1）。
    #[test]
    fn 倾斜比平移钝() {
        let pan = surface_rad_per_pixel(800, 600, 1e6);
        let orbit = surface_rad_per_pixel(800, 600, 1e6) * ORBIT_DAMPING;
        assert!(orbit < pan);
    }
}
