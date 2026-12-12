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
/// 等距圆柱近似下同样的像素对应更小的纬度变化，而且纬度有 ±85° 硬钳制。
///
/// # 为什么从 0.7 提到 1.0
///
/// 0.7 让「斜着拖」时横向跟得上、纵向跟不上，像被橡皮筋拽住。
/// 用户反馈很直接：「拖动的敏捷度太低了」。
///
/// 撞墙问题由 `MAX_PAN_LATITUDE` 的钳制负责——它会把越界值夹住，
/// 不会产生非法状态。用降低增益来「预防撞墙」等于拿可用性换一个
/// 已经被处理的问题。
const PAN_LAT_DAMPING: f64 = 1.0;

/// 倾斜的阻尼。
///
/// # 为什么从 0.7 提到 1.0
///
/// 倾斜是有限量程（pitch 只有 0…90°），0.7 的初衷是「别两下撞到天花板」。
/// 但实际手感是拖不动，再叠上 `PAN_GAIN = 0.40` 之后只有几何基准的 28%。
///
/// 撞墙由 `OrbitCamera` 的 `MIN_PITCH` / `MAX_PITCH` 钳制解决，不需要
/// 用阻尼预防。
pub const ORBIT_DAMPING: f64 = 1.0;

/// 拖拽灵敏度的手感系数。
///
/// [`surface_rad_per_pixel`] 的公式是纯几何基准（「拖满球直径转 180°」）。
///
/// # 为什么从 0.40 提到 0.75
///
/// 0.40 是照「Google Earth 全球视图约 0.15°/px」标定的。但那个基准
/// 是在**大画幅**下测的；本项目的默认视口更小，同样的 0.40 落到
/// 屏幕上就显得很钝。再叠上 `PAN_LAT_DAMPING` 与 `ORBIT_DAMPING`
/// 各自的 0.7（三个系数相乘只剩 20%），用户反馈「拖不动」。
///
/// 0.75 的取舍：
/// - 全球视图仍然不会「拖一下转过半圈」（那是 1.0 附近的问题）；
/// - 拉近之后按 `range` 比例递减的行为不变（这是几何基准给的，
///   与增益无关）；
/// - 纵向、倾斜现在都是 1:1，斜拖不再有「橡皮筋」感。
///
/// 需要更精确的手感时改这一个常数即可，三个方向的相对关系不再变化。
pub const PAN_GAIN: f64 = 0.75;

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
        // 数量级检查。`PAN_GAIN` 从 0.40 提到 0.75 之后，全球视图约
        // 5.3e-3 rad/px（≈0.30°/px）。上限放宽到 1e-2 是为了给后续调
        // 手感留空间，同时挡住「误把几何基准整个乘了个 10」这类错误。
        assert!(
            far > 1e-3 && far < 1e-2,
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
    fn 平移两个方向一比一跟手() {
        let d = pan_deltas(800, 600, 1e6, 100.0, 100.0);
        // 同样 100 px，两个方向必须给出同样的角度。
        //
        // 早先纵向乘 0.7，斜拖时横向跟得上、纵向跟不上，像被橡皮筋
        // 拽住。这是用户反馈「拖动的敏捷度太低」的直接原因之一。
        let ratio = d.y / d.x;
        assert!(
            (ratio - 1.0).abs() < 1e-12,
            "纬度/经度应为 1:1，实际 {ratio}（PAN_LAT_DAMPING={PAN_LAT_DAMPING}）"
        );
    }

    /// 倾斜的 heading 与横向拖拽**反号**（视角跟手转）。
    #[test]
    fn 倾斜方向跟手() {
        let d = orbit_deltas(800, 600, 1e6, 100.0, 0.0);
        assert!(d.x < 0.0, "右拖应让 heading 减小");
        let d = orbit_deltas(800, 600, 1e6, 0.0, 100.0);
        assert!(d.y > 0.0, "下拖应让 pitch 增大");
    }

    /// 倾斜与平移**同灵敏度**（`ORBIT_DAMPING == 1.0`）。
    ///
    /// # 为什么不再要求「倾斜更钝」
    ///
    /// 早先倾斜额外乘 0.7，理由是「pitch 只有 0…90°，怕撞天花板」。
    /// 实际结果是右键拖起来几乎不动。撞墙由 `OrbitCamera` 的
    /// `MIN_PITCH` / `MAX_PITCH` 钳制负责，不需要用阻尼预防。
    ///
    /// 这条测试的真正价值：防止有人再次用「降低增益」掩盖限位问题。
    #[test]
    fn 倾斜与平移同灵敏度() {
        assert!(
            (ORBIT_DAMPING - 1.0).abs() < 1e-12,
            "ORBIT_DAMPING 应回到 1.0，实际 {ORBIT_DAMPING}"
        );
        let pan = surface_rad_per_pixel(800, 600, 1e6);
        let orbit = surface_rad_per_pixel(800, 600, 1e6) * ORBIT_DAMPING;
        assert!((orbit - pan).abs() < 1e-15);
    }
}
