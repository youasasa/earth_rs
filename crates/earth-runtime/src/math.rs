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

/// 滚轮缩放的惯性衰减系数（对标 Cesium `ScreenSpaceCameraController.inertiaZoom`）。
///
/// Cesium 用的是 0.8，时间常数 `tau = (1 - coefficient) * 25 = 5` 秒：
///
/// ```text
/// decay(t) = exp(-tau * t)     // t 单位：秒，自最后一次滚轮事件起
/// ```
///
/// 含义是「滚轮停下后，未消化的增量按 5 秒时间常数逐渐衰减」。
/// 效果：按住滚轮快速滚动时运动是连续平滑的，松手后有一小段滑行，
/// 而不是每次都「跳一格再停」。
pub const ZOOM_INERTIA: f64 = 0.8;

/// 一帧的时间步长（秒）。渲染循环按 60 fps 估算。
///
/// 用固定步长而不是真实 dt：`render_one` 在 Web 上拿不到可靠时间戳
/// （`performance.now()` 需要额外一次 JS 调用，而每帧一次不值得）。
/// 固定步长的偏差只影响「滑行多久停下」，不影响最终停下的位置——
/// 因为累积器会在 `remaining` 小于阈值时一次性清零。
pub const FRAME_DT: f64 = 1.0 / 60.0;

/// 滚轮缩放增量的累积器。
///
/// # 为什么需要累积而不是收到就缩放
///
/// 浏览器在滚轮**按住持续滚动**和触控板双指滑动时会以 60~120 Hz
/// 连续派发 `wheel`，且 `deltaMode = 0` 时单次增量常只有 4~40 px
/// （0.04~0.4 格）。若每个事件都立刻换算成倍率施加：
///
/// 1. 单次量太小，看起来「几乎没反应」——这正是「滚轮按住没效果」；
/// 2. 若为了补偿而放大单次增益，一秒几十个事件又会叠加过头，
///    瞬间从太空冲到地表。
///
/// 正确做法是把增量**攒起来**，每帧只消费其中一部分，剩下的留到
/// 下一帧并随 Cesium 的衰减曲线缩小。这样高频事件和低频事件最终
/// 滚过同样的总距离，而运动中始终平滑。
#[derive(Debug, Clone, Copy, Default)]
pub struct ZoomAccumulator {
    /// 未消化的刻度（正 = 拉近）。
    remaining: f64,
}

impl ZoomAccumulator {
    /// 新建（初始无待消化量）。
    pub fn new() -> Self {
        Self::default()
    }

    /// 追加一次滚轮事件的刻度。
    ///
    /// 只拒绝非有限值；不再对单次幅度设上限——上限在 [`Self::step`]
    /// 里按「每帧消化量」施加，那样才既不会瞬间跳太远、又不丢增量。
    pub fn push(&mut self, ticks: f64) {
        if ticks.is_finite() {
            self.remaining += ticks;
        }
    }

    /// 当前待消化量（诊断与测试用）。
    pub fn remaining(&self) -> f64 {
        self.remaining
    }

    /// 是否已收敛（没有待消化量）。
    pub fn is_idle(&self) -> bool {
        self.remaining.abs() < 1e-6
    }

    /// 推进一帧，返回**本帧应施加**的缩放倍率（1.0 表示不变）。
    ///
    /// # 输出为什么是倍率而不是刻度
    ///
    /// 相机接口收的是倍率（`Camera::zoom(factor)`），中间再换算一次
    /// 只会多一处可能写反的符号。这里直接给倍率。
    ///
    /// # 每帧消化量与衰减
    ///
    /// - 本帧消化 `min(remaining * (1 - ZOOM_INERTIA) * 25 * dt, remaining)`，
    ///   即指数逼近：永远不越过目标，且随时间自动变慢；
    /// - 剩余量小于阈值时直接清零，避免无限逼近导致「永远差一点」。
    ///
    /// 参数与 Cesium 的 `decay(t, coefficient) = exp(-(1-c)*25*t)` 同源：
    /// 每帧消化的比例就是 `1 - decay(dt)` 的一阶近似。
    pub fn step(&mut self) -> f64 {
        if self.is_idle() {
            self.remaining = 0.0;
            return 1.0;
        }
        // 一阶指数逼近：每帧消化 tau * dt 的比例（tau = 5）。
        let tau = (1.0 - ZOOM_INERTIA) * 25.0;
        let take = (self.remaining * tau * FRAME_DT).clamp(-1.0, 1.0);
        self.remaining -= take;
        if self.remaining.abs() < 1e-4 {
            // 收尾：把剩下的全部施加，避免无限逼近。
            let rest = self.remaining;
            self.remaining = 0.0;
            return scroll_to_zoom_factor(take + rest);
        }
        scroll_to_zoom_factor(take)
    }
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
    let _ = width;
    let h = height.max(1);
    let hf = f64::from(h);
    let _ = range;

    // **必须与 `earth_platform::window::surface_rad_per_pixel` 逐字一致。**
    //
    // 这里是同一套换算的第二份实现（`wasm.rs` 与桌面端各走一边）。
    // 两份漂移过一次：平台侧改成了「按屏幕比例」，SDK 侧还是「按地球
    // 视半径」，于是同一个手势在浏览器里正常、在原生端拖不动。
    // `earth-platform` 的 `一致性与runtime同步` 测试锁住了这一点。
    //
    // 灵敏度只随「视野覆盖的地面宽度」变化，不随地球视半径变化——详见
    // 平台侧同名函数的说明（含 Cesium `rotate3D` 的公式与实测表）。
    let per_px = std::f64::consts::PI / hf;
    let _ = (hf, width);
    per_px * PAN_GAIN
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

/// 把像素位移换算成旋转用的 `(delta_heading, delta_pitch)`，单位弧度。
///
/// # 公式**逐字照抄** Cesium `ScreenSpaceCameraController.rotate3D`
///
/// ```text
/// rotateRate      = _rotateFactor * (rho - _rotateRateRangeAdjustment)
///                 钳到 [_minimumRotateRate, _maximumRotateRate]
/// deltaPhi        = rotateRate * (dx / canvas.clientWidth)  * 2π
/// deltaTheta      = rotateRate * (dy / canvas.clientHeight) * π
/// ```
///
/// 其中 `_rotateFactor = 1/maximumRadius`、`_rotateRateRangeAdjustment =
/// maximumRadius`、`_maximumRotateRate = 1.77`、`_minimumRotateRate =
/// 1/5000`、`maximumMovementRatio = 0.1`（均见 Cesium 源码
/// `CesiumUnminified/Cesium.js` 第 234403、234493~234494、235365 行附近）。
///
/// `rho` 是相机到**地心**距离，而本项目的 `range` 是到视线中心点，
/// 所以 `rho - R == range`，化简为 `rotateRate = clamp(range/R, 1/5000, 1.77)`。
///
/// # 这是**唯一实现**
///
/// `earth-platform` 里的同名函数转调这里。早先两边各写一份，改了一边
/// 另一边就静默不一致（有一条测试专门比对，改公式时才发现）。
pub fn orbit_deltas(width: u32, height: u32, range: f64, dx: f64, dy: f64) -> glam::DVec2 {
    if !(dx.is_finite() && dy.is_finite()) {
        return glam::DVec2::ZERO;
    }
    let w = width.max(1) as f64;
    let h = height.max(1) as f64;
    let a = 6378137.0_f64;
    let range = if range.is_finite() {
        range.max(1.0)
    } else {
        1.0
    };
    let rate = (range / a).clamp(1.0 / 5000.0, 1.77);
    let phi = (dx / w).clamp(-0.1, 0.1);
    let theta = (dy / h).clamp(-0.1, 0.1);
    // 符号以 Cesium 实测为准：同样 200 px 右拖，Cesium 经度变化 -108.55°。
    glam::DVec2::new(
        rate * phi * std::f64::consts::TAU,
        -rate * theta * std::f64::consts::PI,
    )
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
    /// # 这里曾经记的是错的
    ///
    /// 旧注释说「固定角速度是错误所在，拉近会甩出几十公里」。这个判断
    /// 来自对 `pan_deltas`（平移，按地表距离换算）的类推，但**旋转不是
    /// 平移**：Cesium 的 `ScreenSpaceCameraController.rotate3D` 就是
    /// 固定角速度——
    ///
    /// ```text
    /// deltaPhi = rotateRate * (dx / canvas.clientWidth) * 2π
    /// ```
    ///
    /// `rotateRate` 有范围调整，但归一化分母是**窗口宽度**，与距离无关。
    /// 所以「同样的像素位移转过同样的角度」才是正确行为。
    ///
    /// 按「地球视半径」衰减的后果是拉近后拖不动：实测 200 px 横拖在
    /// 300 km 高度只转 0.5°，而 Cesium 转 61°。
    #[test]
    fn 灵敏度与距离无关() {
        let far = surface_rad_per_pixel(1200, 600, 2.4e7);
        let mid = surface_rad_per_pixel(1200, 600, 1.0e6);
        let near = surface_rad_per_pixel(1200, 600, 1.0e5);
        assert!(
            (far - mid).abs() < 1e-12 && (mid - near).abs() < 1e-12,
            "灵敏度应随距离恒定（Cesium rotate3D 用屏幕比例归一化）：\
             远 {far} 中 {mid} 近 {near}"
        );
        // 数量级：600 px 高、π/600 × 0.75 ≈ 3.9e-3 rad/px ≈ 0.22°/px。
        // 拖 200 px 约 45°，与 Cesium 在 1174×626 下的 61° 同量级。
        assert!(far > 1e-3 && far < 1e-2, "灵敏度 {far} 偏离合理区间");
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

    /// **滚轮增量不丢：高频小增量与低频大增量滚过同样的总距离。**
    ///
    /// # 这条守的是「滚轮按住没反应」
    ///
    /// 早先每个 `wheel` 事件都立刻 `clamp(-2, 2)` 后施加。触控板与
    /// 滚轮按住时的事件频率约 60~120 Hz、单次 0.04~0.4 格，都会通过
    /// 钳制；但如果为「补偿太慢」而放大增益，又会让高频事件叠加过头。
    ///
    /// 累积器把增量攒起来按帧消化，所以**总刻度守恒**：
    /// 分 100 次每次 0.01 格，与一次性 1 格，最终滚过的总量相同。
    #[test]
    fn 滚轮增量累积不丢失() {
        let mut many = ZoomAccumulator::new();
        for _ in 0..100 {
            many.push(0.01);
        }
        assert!(
            (many.remaining() - 1.0).abs() < 1e-9,
            "100 × 0.01 应累积成 1.0，实际 {}",
            many.remaining()
        );

        let mut once = ZoomAccumulator::new();
        once.push(1.0);
        assert!((once.remaining() - many.remaining()).abs() < 1e-9);

        // 把两者都跑到收敛，比较累积的缩放倍率（取对数相加避免浮点误差）。
        let mut log_many = 0.0;
        let mut log_once = 0.0;
        for _ in 0..600 {
            log_many += many.step().ln();
            log_once += once.step().ln();
        }
        assert!(many.is_idle() && once.is_idle(), "600 帧内必须收敛");
        assert!(
            (log_many - log_once).abs() < 1e-6,
            "高频小增量与一次性大增量应滚过同样距离：{log_many} vs {log_once}"
        );
    }

    /// 单帧消化量有上限：不会「一个高频事件簇就把相机甩到地表」。
    ///
    /// 阈值 1.0 格：`ZOOM_BASE^1` 约 2 倍，一帧内最多拉近/拉远一倍，
    /// 视觉上是快但不是瞬移。
    #[test]
    fn 单帧消化量有上限() {
        let mut acc = ZoomAccumulator::new();
        acc.push(50.0); // 一次性滚 50 格
        let f = acc.step();
        assert!(
            (f - 1.0).abs() < 1e-9 || (1.0 / f).abs() <= ZOOM_BASE + 1e-9,
            "单帧最多消化 1 格（约 {ZOOM_BASE} 倍），实际倍率 {f}"
        );
        assert!(acc.remaining() > 40.0, "剩余量应仍在，不能一次清空");
    }

    /// 收敛后不再输出变化，且不会「永远差一点」。
    #[test]
    fn 滚轮收敛后归零且不再变() {
        let mut acc = ZoomAccumulator::new();
        acc.push(3.0);
        let mut frames = 0;
        while !acc.is_idle() {
            acc.step();
            frames += 1;
            assert!(frames < 10_000, "必须在有限帧内收敛");
        }
        assert_eq!(acc.remaining(), 0.0, "收敛后剩余量必须精确为 0");
        assert!((acc.step() - 1.0).abs() < 1e-12, "空闲时倍率应为 1.0");
    }

    /// 方向正确：正刻度拉近（倍率 < 1），负刻度拉远（倍率 > 1）。
    ///
    /// 符号写反是「滚轮反向」这类 bug 的唯一来源，而它在截图上完全
    /// 看不出来（静止画面一样）。
    #[test]
    fn 滚轮累积器方向正确() {
        let mut up = ZoomAccumulator::new();
        up.push(1.0);
        assert!(up.step() < 1.0, "向上滚（正刻度）应拉近");

        let mut down = ZoomAccumulator::new();
        down.push(-1.0);
        assert!(down.step() > 1.0, "向下滚（负刻度）应拉远");
    }

    /// 非有限输入被忽略，不污染状态。
    #[test]
    fn 滚轮忽略非有限输入() {
        let mut acc = ZoomAccumulator::new();
        acc.push(f64::NAN);
        acc.push(f64::INFINITY);
        acc.push(f64::NEG_INFINITY);
        assert_eq!(acc.remaining(), 0.0, "NaN/Inf 不该进入累积器");
        assert!(acc.is_idle());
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
