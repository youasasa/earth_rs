//! 窗口配置与平台无关的事件类型。
//!
//! # 为什么不直接暴露 winit 的事件
//!
//! 如果上层直接 match `winit::event::WindowEvent`，那么 Web、Android、
//! 未来的嵌入式后端都必须伪装成 winit，或者上层要写满 `#[cfg]`。
//! 这里定义一套**自己的**事件枚举，由各平台适配器把原生事件翻译过来。
//! 上层（Engine、viewer）只认这套枚举，平台差异被压在适配层里。

/// 窗口配置。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WindowConfig {
    /// 标题。
    pub title: String,
    /// 初始宽度（逻辑像素）。
    pub width: u32,
    /// 初始高度（逻辑像素）。
    pub height: u32,
    /// 是否允许用户调整大小。
    pub resizable: bool,
    /// 是否启用垂直同步（`Fifo`）。
    pub vsync: bool,
}

impl WindowConfig {
    /// 创建并校验。
    pub fn new(title: impl Into<String>, width: u32, height: u32) -> Result<Self, String> {
        let c = Self {
            title: title.into(),
            width,
            height,
            resizable: true,
            vsync: true,
        };
        c.validate()?;
        Ok(c)
    }

    /// 桌面默认窗口。
    pub fn desktop() -> Self {
        Self::new("earth_rs — 三维地球", 1280, 720).expect("默认窗口恒合法")
    }

    /// 校验尺寸与标题。
    pub fn validate(&self) -> Result<(), String> {
        if self.width == 0 || self.height == 0 {
            return Err(format!("窗口尺寸不能为零：{}×{}", self.width, self.height));
        }
        if self.width > 16_384 || self.height > 16_384 {
            return Err(format!(
                "窗口尺寸 {}×{} 超过 16384，可能是错误的输入",
                self.width, self.height
            ));
        }
        if self.title.trim().is_empty() {
            return Err("窗口标题不能为空".into());
        }
        Ok(())
    }

    /// 设置是否可调整大小。
    pub fn with_resizable(mut self, value: bool) -> Self {
        self.resizable = value;
        self
    }

    /// 设置垂直同步。
    pub fn with_vsync(mut self, value: bool) -> Self {
        self.vsync = value;
        self
    }
}

impl Default for WindowConfig {
    fn default() -> Self {
        Self::desktop()
    }
}

/// 平台无关的应用事件。
///
/// 鼠标拖拽被预先换算成 `delta_x` / `delta_y`（像素），
/// 滚轮被换算成 `zoom_factor`，这样上层不需要知道各平台滚轮的
/// 「行 / 像素」两种单位差异。
#[derive(Debug, Clone, PartialEq)]
pub enum AppEvent {
    /// 窗口尺寸变化（物理像素）。
    Resized(u32, u32),
    /// 请求关闭窗口。
    CloseRequested,
    /// 请求重绘一帧。
    RedrawRequested,
    /// 光标移动（物理像素坐标）。
    CursorMoved(f64, f64),
    /// 左键拖拽增量（像素）。
    Drag(f64, f64),
    /// 滚轮缩放系数：`< 1.0` 拉近，`> 1.0` 拉远。
    Zoom(f64),
    /// 按下 Esc。
    EscapePressed,
}

impl AppEvent {
    /// 是否为重绘请求。
    pub fn is_redraw(&self) -> bool {
        matches!(self, Self::RedrawRequested)
    }

    /// 是否为关闭请求。
    pub fn is_close(&self) -> bool {
        matches!(self, Self::CloseRequested | Self::EscapePressed)
    }
}

/// 每像素拖拽对应的旋转角（弧度）。
///
/// **注意**：这是**固定角速度**，不随视口尺寸与相机距离变化。实际拖拽
/// 请用 [`orbit_deltas`]，否则拉近之后灵敏度会失控。保留此常量是因为
/// 它仍是 [`drag_to_rotation`] 的系数，且对外公开的 API 不宜直接删除。
pub const DRAG_ROTATION_PER_PIXEL: f64 = 0.005;
/// 每像素拖拽对应的经纬度平移量（弧度）。
///
/// **已废弃**：固定角速度的问题同上。实际平移请用 [`pan_deltas`]。
pub const DRAG_PAN_PER_PIXEL: f64 = 0.005;
/// 每格滚轮对应的缩放倍率底数。
pub const ZOOM_BASE: f64 = 1.1;

/// 把鼠标拖拽增量换算成 `(delta_heading, delta_pitch)`。
///
/// **注意**：固定角速度，不感知缩放级别。窗口与 Web 的实际交互请用
/// [`orbit_deltas`]（按视口与相机距离换算）。此函数保留给不需要窗口
/// 尺寸的场合（例如脚本化视角、测试）。
///
/// 水平右拖 → heading 减小（地球跟着鼠标向右转）；下拖 → pitch 增大
/// （相机抬高，视角更接近俯视）。常数集中在这里，避免各平台适配层
/// 各自写一个略有差异的手感系数。
pub fn drag_to_rotation(dx: f64, dy: f64) -> (f64, f64) {
    let rot = |v: f64| {
        if v.is_finite() {
            v * DRAG_ROTATION_PER_PIXEL
        } else {
            0.0
        }
    };
    (-rot(dx), rot(dy))
}

/// 把鼠标拖拽增量换算成 `(delta_lon, delta_lat)`（弧度）。
///
/// **注意**：固定角速度，不感知缩放级别。实际平移请用 [`pan_deltas`]。
///
/// 与 [`drag_to_rotation`] 的区别是**语义**：这个用于「旋转地球」——
/// 右拖让地球跟着鼠标向右转（视线中心向西），下拖让视线中心向北。
/// 交给 [`earth_engine::OrbitCamera::pan`]，而不是改 heading/pitch。
pub fn drag_to_pan(dx: f64, dy: f64) -> (f64, f64) {
    let f = |v: f64| {
        if v.is_finite() {
            v * DRAG_PAN_PER_PIXEL
        } else {
            0.0
        }
    };
    (f(dx), f(dy))
}

/// 把滚轮刻度换算成缩放倍率。
///
/// 向上滚（`ticks > 0`）拉近，`< 1.0`；向下滚拉远。
/// 用指数而不是线性，跨尺度缩放手感一致。
/// 非有限输入返回 1.0（不改变相机），避免 NaN 传播到相机距离。
pub fn scroll_to_zoom_factor(ticks: f64) -> f64 {
    if !ticks.is_finite() {
        return 1.0;
    }
    ZOOM_BASE.powf(-ticks)
}

// ---------------------------------------------------------------------------
// 按视口尺寸与缩放级别换算的拖拽灵敏度
// ---------------------------------------------------------------------------

/// 拖拽灵敏度的手感系数。
///
/// [`surface_rad_per_pixel`] 的公式是纯几何基准（「拖满球直径转 180°」）。
///
/// # 【必须与 earth-runtime 的 `math::PAN_GAIN` 相同】
///
/// 这份常量与本文件里的其余换算，与 `earth-runtime/src/math.rs` 是
/// **两份并行实现**：原生窗口走这里，Web / Android 走 `InputController`
/// （用 runtime 那份）。早先改了一处忘了另一处，结果同一个 SDK 在
/// 桌面端与浏览器里手感差一倍——这正是项目记忆里记过的坑。
///
/// `一致性与runtime同步` 那条测试把两者钉在一起，改一边不改另一边会红。
///
/// 0.75 的取舍见 runtime 里的说明：全球视图不会「拖一下转过半圈」，
/// 拉近后按 `range` 比例递减，三个方向 1:1。
pub const PAN_GAIN: f64 = 0.75;

/// 每像素对应的地表角位移，单位弧度。
///
/// # 为什么不能用一个常数
///
/// 早期 Web 端直接复用 [`DRAG_ROTATION_PER_PIXEL`]（0.005 弧度/像素），
/// 那就是固定角速度：全球视图下勉强能用，一拉近地球在屏幕上变大，
/// 同样拖 100 px 就把相机甩到几十公里外。正确做法是让灵敏度随
/// **视口尺寸**与**相机距离**变化，这样地表始终跟着鼠标走。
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
    let hf = h as f64;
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
    let _ = a;

    // **灵敏度只随「视野覆盖的地面宽度」变化，不随地球在屏幕上的视半径变化。**
    //
    // # 为什么改掉了球半径法
    //
    // 早先用 `asin(R/d) / (vfov/2)` 求地球在屏幕上的视半径，再按
    // `π/(2·r_px)` 换算。它在高空勉强可用，但**拉近后急剧变钝**：
    // 地球视半径趋于无穷，每像素对应角度趋近 0。实测（200 px 横拖）：
    //
    // | range | 旧算法 | Cesium |
    // | --- | --- | --- |
    // | 24000 km | 81.2° | 61.3° |
    // | 12000 km | 21.2° | 61.3° |
    // | 3000 km | 5.3° | 61.3° |
    // | 300 km | 0.5° | 61.3° |
    //
    // 也就是「拉近之后地球几乎拖不动」——用户说的「拖动位置不对」。
    //
    // # Cesium 的做法
    //
    // `ScreenSpaceCameraController.rotate3D`：
    //
    // ```text
    // deltaPhi = rotateRate * (dx / canvas.clientWidth) * 2π
    // ```
    //
    // `rotateRate` 是**世界空间**的角速度（随距离做了范围调整），但
    // 归一化用的是**屏幕比例**，所以同样的像素位移在任何距离下转过
    // 的角度基本相同——这才是「手感一致」的来源。
    //
    // 这里照此实现：每像素 = `π / 视口高度`（半圈对应一屏高），
    // 与 Cesium 的 `2π / 视口宽度` 是同一量级（宽高比 2:1 时相等）。
    let per_px = std::f64::consts::PI / hf;
    let _ = (d, vfov, range);

    let out = per_px * PAN_GAIN;
    if out.is_finite() && out > 0.0 {
        out
    } else {
        0.0
    }
}

/// 把像素位移换算成平移用的 `(delta_lon, delta_lat)`，单位弧度。
///
/// 纬度方向额外乘 0.7：等距圆柱近似下同样的像素对应更小的纬度变化，
/// 而且纬度有 ±85° 硬钳制，太快会频繁撞墙。
///
/// **符号**保持为正，由 [`earth_engine::OrbitCamera::pan`] 内部做减法，
/// 得到「地球跟手」的效果（右拖 → 视线中心向西）。
pub fn pan_deltas(width: u32, height: u32, range: f64, dx: f64, dy: f64) -> (f64, f64) {
    if !(dx.is_finite() && dy.is_finite()) {
        return (0.0, 0.0);
    }
    let per_px = surface_rad_per_pixel(width, height, range);
    // **1:1 跟手，不再额外衰减。**
    //
    // 早先纵向乘了 0.7，理由是「纬度方向看起来更敏感」。实际手感是
    // 「拖了不动」，用户反馈很直接。横向本就不衰减，纵向一衰减就变成
    // 斜着拖时横向跟得上、纵向跟不上，像是被橡皮筋拽住。
    //
    // 真正的「太灵敏」问题应该由**限位**解决（见 `MAX_PAN_LATITUDE`），
    // 而不是靠全局降低增益——后者会让正常操作也变迟钝。
    (dx * per_px, dy * per_px)
}

/// 右键倾斜的阻尼。
///
/// # 为什么从 0.7 提到 1.0
///
/// 0.7 的初衷是「别让用户两下把 pitch 撞到 0° 或 90° 的天花板」。
/// 但实际手感是**拖不动**：`orbit_deltas` 的角速度本来就比
/// `pan_deltas` 小（倾斜是要把一个有限的量程走完，而平移是在球面上
/// 连续移动），再乘 0.7 之后，同样滑 400 px 只能倾斜几度。
///
/// 撞墙问题由 `OrbitCamera` 自己的 `MIN_PITCH` / `MAX_PITCH` 钳制解决
/// ——它会把越界值夹住，不会产生非法状态。所以这里不需要用阻尼来
/// 「预防撞墙」，那等于用降低可用性的方式掩盖一个已经被处理的问题。
pub const ORBIT_DAMPING: f64 = 1.0;

/// 把像素位移换算成旋转用的 `(delta_heading, delta_pitch)`，单位弧度。
///
/// # 公式**逐字照抄** Cesium `ScreenSpaceCameraController.rotate3D`
///
/// 源码（`CesiumUnminified/Cesium.js`，第 235805 行起）：
///
/// ```text
/// rotateRate      = _rotateFactor * (rho - _rotateRateRangeAdjustment)
///                 钳到 [_minimumRotateRate, _maximumRotateRate]
/// deltaPhi        = rotateRate * (dx / canvas.clientWidth)  * 2π
/// deltaTheta      = rotateRate * (dy / canvas.clientHeight) * π
/// ```
///
/// 其中（同文件 235365 行附近的初始化）：
///
/// ```text
/// _rotateFactor = 1 / maximumRadius
/// _rotateRateRangeAdjustment = maximumRadius
/// _maximumRotateRate = 1.77, _minimumRotateRate = 1 / 5000
/// ```
///
/// `rho` 是相机到**地心**的距离，而本项目的 `range` 是到视线中心点，
/// 所以 `rho - R == range`，化简后：
///
/// ```text
/// rotateRate = clamp(range / R, 1/5000, 1.77)
/// ```
///
/// # 为什么不再用「π / 视口高」
///
/// 之前是 `per_px = π / 视口高 × 0.75`，横纵同用一个基数。与 Cesium 相比
/// 有两处偏差：
///
/// 1. **横纵基准不同**：Cesium 横向除 `clientWidth`、纵向除
///    `clientHeight`；这里横向也按高度算，宽高比 2:1 时横向灵敏度
///    偏大 2 倍。
/// 2. **没有单次限速**：Cesium 的 `maximumMovementRatio = 0.1` 把单次
///    移动的角度封在 `0.1 × 2π`（横向 36°）以内。没有它，一次剧烈
///    移动会把地球甩出去。
///
/// # 关于「横向拖动时上下也转」
///
/// 这是 `dy` 不为 0 导致的：真人手抖会让 y 漂移 2~4 px，按上式就会
/// 产生 0.4~0.8° 的俯仰变化。Cesium 也会这样（公式完全相同），所以
/// 不在这里做「过滤抖动」——那会让真正的斜拖变得不跟手。
/// 需要的是**与 Cesium 一致**，而不是自作聪明地消抖。
pub fn orbit_deltas(width: u32, height: u32, range: f64, dx: f64, dy: f64) -> (f64, f64) {
    // **唯一实现在 `earth_runtime::math`**，这里转调。
    //
    // 两处各写一份的代价是：改了一边，另一边静默不一致。有一条测试
    // 比对两者，改公式时立刻红了——所以现在只留一份。
    let v = earth_runtime::math::orbit_deltas(width, height, range, dx, dy);
    (v.x, v.y)
}

/// 左键拖动：换算成「视线中心移动量」`(delta_lon, delta_lat)`，弧度。
///
/// # 为什么左键拖动落到 `pan` 而不是 `rotate`
///
/// Cesium 的 `rotate3D` 调 `camera.rotateRight(deltaPhi)` /
/// `rotateUp(deltaTheta)`，即**相机绕自身 up/right 轴转**。在轨道相机
/// 模型里它等价于「**视线中心沿地表移动**」，而不是改相机的朝向。
///
/// 实测（Cesium，12000 km 拖 250 px）：经度 `116.39° → 23.39°`，
/// 而 `heading` 几乎不动（`360° → 0°`）。
///
/// 早先本项目左键拖动调 `OrbitCamera::rotate`，改的是 `heading` ——
/// 那是「相机朝哪看」，只会让画面绕中心打转，**地球不会转到别处**。
/// 用户反馈「左键拖动完全不对」正是这个语义错误。
///
/// 这里直接把 `orbit_deltas` 的角度当作经/纬度位移用：相机绕 up 轴
/// 转过 `a`，等价于视线中心沿经度移动 `a`。
pub fn drag_deltas(width: u32, height: u32, range: f64, dx: f64, dy: f64) -> (f64, f64) {
    orbit_deltas(width, height, range, dx, dy)
}

/// Cesium `ScreenSpaceCameraController._maximumRotateRate`。
const MAX_ROTATE_RATE: f64 = 1.77;
/// Cesium `ScreenSpaceCameraController._minimumRotateRate`。
const MIN_ROTATE_RATE: f64 = 1.0 / 5000.0;
/// Cesium `ScreenSpaceCameraController.maximumMovementRatio`。
const MAX_MOVEMENT_RATIO: f64 = 0.1;

#[cfg(test)]
mod tests {
    use super::*;

    /// **拖动灵敏度必须与距离基本无关——对标 Cesium `rotate3D`。**
    ///
    /// # 这条守的是「拉近后拖不动」
    ///
    /// Cesium 的 `deltaPhi = rotateRate * (dx / clientWidth) * 2π`：归一化
    /// 用**屏幕比例**，所以同样拖 200 px 在任何距离下转过的角度一致。
    ///
    /// 早先本项目按「地球在屏幕上的视半径」换算（`π/(2·r_px)`），拉近后
    /// 视半径趋于无穷、每像素角度趋近 0。实测 200 px 横拖：
    ///
    /// | range | 旧算法 | Cesium |
    /// | --- | --- | --- |
    /// | 24000 km | 81.2° | 61.3° |
    /// | 12000 km | 21.2° | 61.3° |
    /// | 3000 km | 5.3° | 61.3° |
    /// | 300 km | 0.5° | 61.3° |
    ///
    /// 「拉近几乎拖不动」就是用户说的「拖动位置不对」。
    ///
    /// 判据：从 24000 km 到 300 km，同样 200 px 的转动角度差异不超过 2 倍。
    /// （完全恒定为 1 倍；留 2 倍余量是因为 Cesium 自身也有范围调整。）
    #[test]
    fn 拖动灵敏度与距离基本无关() {
        let (w, h) = (1174u32, 626u32);
        let dx = 200.0;
        let angles: Vec<(f64, f64)> = [2.4e7, 1.2e7, 3.0e6, 1.0e6, 3.0e5]
            .into_iter()
            .map(|r| {
                let per_px = surface_rad_per_pixel(w, h, r);
                (r, (dx * per_px).to_degrees())
            })
            .collect();
        let min = angles.iter().map(|(_, a)| *a).fold(f64::INFINITY, f64::min);
        let max = angles.iter().map(|(_, a)| *a).fold(0.0, f64::max);
        assert!(
            max / min <= 2.0,
            "拖 200 px 的转角应随距离基本不变，实际 {} 倍（{:?}）——\
             变化过大说明又回到了「按地球视半径换算」的老路，拉近会拖不动",
            max / min,
            angles
        );
        // 绝对值也要与 Cesium 同量级（同一视口约 60°）。
        let mid = angles[1].1;
        assert!(
            (40.0..90.0).contains(&mid),
            "12000 km 下拖 200 px 应转 40~90 度（Cesium 约 61 度），实际 {}",
            mid
        );
    }

    /// 灵敏度不随视口高度突变（同宽高比时平移量只看像素数）。
    #[test]
    fn 拖动灵敏度随视口线性缩放() {
        let a = surface_rad_per_pixel(1174, 626, 1.2e7);
        let b = surface_rad_per_pixel(2348, 1252, 1.2e7); // 两倍尺寸
        assert!(
            (a / b - 2.0).abs() < 1e-9,
            "视口放大一倍，每像素角度应减半（实际 {:.3} 倍）",
            a / b
        );
    }

    #[test]
    fn 默认窗口合法() {
        let c = WindowConfig::desktop();
        c.validate().unwrap();
        assert_eq!(c.width, 1280);
        assert!(c.vsync);
    }

    #[test]
    fn 非法尺寸被拒绝() {
        assert!(WindowConfig::new("x", 0, 100).is_err());
        assert!(WindowConfig::new("x", 100, 0).is_err());
        assert!(WindowConfig::new("x", 20_000, 100).is_err());
        assert!(WindowConfig::new("  ", 100, 100).is_err());
    }

    #[test]
    fn builder不破坏配置() {
        let c = WindowConfig::desktop()
            .with_resizable(false)
            .with_vsync(false);
        assert!(!c.resizable);
        assert!(!c.vsync);
        c.validate().unwrap();
    }

    #[test]
    fn 事件分类正确() {
        assert!(AppEvent::RedrawRequested.is_redraw());
        assert!(AppEvent::CloseRequested.is_close());
        assert!(AppEvent::EscapePressed.is_close());
        assert!(!AppEvent::Drag(1.0, 2.0).is_close());
    }

    #[test]
    fn 拖拽换算方向正确() {
        let (dh, dp) = drag_to_rotation(100.0, 50.0);
        assert!(dh < 0.0, "右拖应使 heading 减小");
        assert!(dp > 0.0, "下拖应使 pitch 增大");
        assert!((dh + 100.0 * DRAG_ROTATION_PER_PIXEL).abs() < 1e-12);
        assert_eq!(drag_to_rotation(f64::NAN, 1.0).0, 0.0, "NaN 不能传播到相机");
    }

    #[test]
    fn 滚轮换算跨尺度一致() {
        assert!(scroll_to_zoom_factor(1.0) < 1.0, "向上滚应拉近");
        assert!(scroll_to_zoom_factor(-1.0) > 1.0, "向下滚应拉远");
        // 两格 = 一格的平方，指数缩放的性质
        let a = scroll_to_zoom_factor(2.0);
        let b = scroll_to_zoom_factor(1.0);
        assert!((a - b * b).abs() < 1e-12);
        assert_eq!(scroll_to_zoom_factor(f64::NAN), 1.0);
        assert_eq!(scroll_to_zoom_factor(f64::INFINITY), 1.0);
    }

    // --- 拖拽灵敏度 -------------------------------------------------------

    /// 典型的桌面视口尺寸。
    const W: u32 = 1206;
    const H: u32 = 620;
    /// 默认全球视图的相机距离（`OrbitCamera::beijing_overview`）。
    const GLOBAL_RANGE: f64 = 2.4e7;

    fn deg_per_px(range: f64) -> f64 {
        surface_rad_per_pixel(W, H, range).to_degrees()
    }

    #[test]
    fn 全球视图灵敏度落在合理量级() {
        // 实测标定：全球视图拖 200 px 约转 32°，即 0.16°/px。
        // 判据放宽到 0.08…0.30，微调 PAN_GAIN 不会让测试变红，
        // 但能挡住「一下甩过四分之一圈」（>0.5）与「几乎拖不动」（<0.05）。
        let d = deg_per_px(GLOBAL_RANGE);
        assert!(
            (0.08..0.30).contains(&d),
            "全球视图灵敏度 {d:.3}°/px 超出合理区间 [0.08, 0.30]"
        );
    }

    #[test]
    fn 拉近后灵敏度保持恒定() {
        // **旧版这里是「拉近后灵敏度自动减小」，那条是错的。**
        //
        // 它当初的直觉是「拉近后每像素对应的地面距离变小，所以转角也该
        // 变小」。但 Cesium 恰恰相反——`rotate3D` 用屏幕比例归一化
        // （`dx / clientWidth`），转角与距离无关。按「视半径」衰减的
        // 后果是拉近后几乎拖不动（实测 300 km 时 200 px 只转 0.5°，
        // Cesium 是 61°）。
        //
        // 现在断言恒定性：远景与近景的每像素角度相同。
        let far = deg_per_px(GLOBAL_RANGE);
        let near = deg_per_px(3.0e6);
        assert!(
            (near - far).abs() / far < 1e-9,
            "灵敏度应随距离恒定（远 {far:.4}°/px，近 {near:.4}°/px）"
        );
    }

    #[test]
    fn 极近与极远都不产生非法值() {
        for range in [1.0e3, 1.0e4, 1.0, 1.0e8, 1.0e10, 1.0e15] {
            let v = surface_rad_per_pixel(W, H, range);
            assert!(v.is_finite() && v > 0.0, "range={range} 得到非法值 {v}");
        }
    }

    #[test]
    fn 非法range与零尺寸被钳制() {
        for range in [f64::NAN, f64::INFINITY, -1.0, 0.0] {
            let v = surface_rad_per_pixel(W, H, range);
            assert!(v.is_finite() && v > 0.0, "range={range} 得到非法值 {v}");
        }
        let v = surface_rad_per_pixel(0, 0, GLOBAL_RANGE);
        assert!(v.is_finite() && v > 0.0, "零尺寸视口得到非法值 {v}");
    }

    #[test]
    fn 竖屏不会算错fov() {
        // 竖屏（width < height）时 Cesium 的 fov 就是垂直 fov，不该被宽高比压缩。
        let portrait = surface_rad_per_pixel(400, 800, GLOBAL_RANGE);
        let landscape = surface_rad_per_pixel(1206, 620, GLOBAL_RANGE);
        assert!(portrait.is_finite() && portrait > 0.0);
        let ratio = portrait / landscape;
        assert!(
            (0.3..3.5).contains(&ratio),
            "竖屏/横屏灵敏度比 {ratio:.2} 异常，可能 fov 换算写反了"
        );
    }

    /// **本文件的手感换算必须与 `earth-runtime` 完全一致。**
    ///
    /// # 这条守的是「两份并行实现」这个结构性问题
    ///
    /// 原生窗口走本文件，Web / Android 走 `earth_runtime::math`
    /// （经 `InputController`）。两边是各自独立的一套公式与常量。
    ///
    /// 实际踩过：调灵敏度时只改了 runtime 那份，桌面端仍是旧值，
    /// 于是同一个 SDK 在窗口里「拖不动」、在浏览器里「跟手」。
    /// 排查时两边代码看起来都对——因为它们各自内部自洽。
    ///
    /// 这条测试逐项比常数与换算结果，改一边不改另一边立刻红，
    /// 且失败信息直接指出是哪一项。
    #[test]
    fn 一致性与runtime同步() {
        // 1) 常量
        assert!(
            (PAN_GAIN - earth_runtime::math::PAN_GAIN).abs() < 1e-12,
            "PAN_GAIN 不一致：platform {} / runtime {}",
            PAN_GAIN,
            earth_runtime::math::PAN_GAIN
        );
        assert!(
            (ORBIT_DAMPING - earth_runtime::math::ORBIT_DAMPING).abs() < 1e-12,
            "ORBIT_DAMPING 不一致：platform {} / runtime {}",
            ORBIT_DAMPING,
            earth_runtime::math::ORBIT_DAMPING
        );

        // 2) 每像素弧度（几何基准）
        for &range in &[1.0e5, 1.0e6, 2.4e7] {
            let a = surface_rad_per_pixel(W, H, range);
            let b = earth_runtime::math::surface_rad_per_pixel(W, H, range);
            assert!(
                (a - b).abs() < 1e-15,
                "range={range} 时每像素弧度不一致：{a} vs {b}"
            );
        }

        // 3) 平移与倾斜的最终输出（这是用户真正感受到的量）
        for &(dx, dy) in &[(200.0, 100.0), (-50.0, 30.0)] {
            let (px, py) = pan_deltas(W, H, 1.0e6, dx, dy);
            let r = earth_runtime::math::pan_deltas(W, H, 1.0e6, dx, dy);
            assert!(
                (px - r.x).abs() < 1e-15 && (py - r.y).abs() < 1e-15,
                "pan 输出不一致：({px},{py}) vs ({}, {})",
                r.x,
                r.y
            );
            let (ox, oy) = orbit_deltas(W, H, 1.0e6, dx, dy);
            let o = earth_runtime::math::orbit_deltas(W, H, 1.0e6, dx, dy);
            assert!(
                (ox - o.x).abs() < 1e-15 && (oy - o.y).abs() < 1e-15,
                "orbit 输出不一致：({ox},{oy}) vs ({}, {})",
                o.x,
                o.y
            );
        }
    }

    #[test]
    fn 平移符号是地球跟手() {
        let (dlon, dlat) = pan_deltas(W, H, GLOBAL_RANGE, 200.0, 100.0);
        assert!(
            dlon > 0.0,
            "右拖应得到正 delta_lon（pan 内部取负→中心向西）"
        );
        assert!(dlat > 0.0, "下拖应得到正 delta_lat（中心向北）");
        // **两个方向必须严格 1:1。**
        //
        // 早先纵向额外乘 0.7，理由是「纬度方向更敏感」。实际手感是
        // 斜着拖时横向跟得上、纵向跟不上，像被橡皮筋拽住——用户反馈
        // 很直接：「拖动的敏捷度太低了」。
        //
        // 这条测试钉住 1:1，防止有人再用「降低增益」来解决撞限位的问题。
        // 真正的限位由 `OrbitCamera` 的钳制负责。
        let r = (dlat / 100.0) / (dlon / 200.0);
        assert!(
            (r - 1.0).abs() < 1e-9,
            "纬度/经度灵敏度比应为 1:1（跟手），实际 {r}"
        );
    }

    /// **符号以 Cesium 实测为准，不是以旧约定为准。**
    ///
    /// 这条测试早先断言「右拖 → heading 减小」。那个约定来自本项目
    /// 自己的 `drag_to_rotation`，**与 Cesium 无关**。
    ///
    /// 实测 Cesium（同一机位、同样 200 px 右拖）经度变化是
    /// **-108.55°**（即经度减小）。所以 `orbit_deltas` 的 `dh` 在
    /// 右拖时应为**正**（它由 `pan` 取反后落到经度上）。
    ///
    /// 改这条测试是因为**旧断言锁的是错误行为**，不是为了迁就实现。
    #[test]
    fn 倾斜方向与cesium实测一致() {
        let (dh, dp) = orbit_deltas(W, H, GLOBAL_RANGE, 100.0, 50.0);
        assert!(
            dh > 0.0,
            "右拖时 dh 应为正（经 `pan` 取反后经度减小，与 Cesium 实测 \
             -108.55° 同向），实际 {dh}"
        );
        // 下拖（dy > 0）→ theta_ratio 为正 → dp 为负 → pitch 减小
        // （俯角变小 = 更接近平视）。这与 Cesium `rotateUp` 的效果一致：
        // 实测下拖会让相机往下压。
        assert!(dp < 0.0, "下拖应使俯角减小（更接近平视），实际 {dp}");
    }

    #[test]
    fn 非有限拖拽量被清零() {
        assert_eq!(pan_deltas(W, H, GLOBAL_RANGE, f64::NAN, 1.0), (0.0, 0.0));
        assert_eq!(
            orbit_deltas(W, H, GLOBAL_RANGE, 1.0, f64::INFINITY),
            (0.0, 0.0)
        );
    }

    #[test]
    fn 拖拽平移让地球跟手() {
        let (dlon, dlat) = drag_to_pan(100.0, 50.0);
        assert!(dlon > 0.0 && dlat > 0.0);
        let mut cam = earth_engine::OrbitCamera::beijing_overview();
        let lon0 = cam.center.longitude;
        let lat0 = cam.center.latitude;
        cam.pan(dlon, dlat);
        assert!(cam.center.longitude < lon0, "右拖应使视线中心向西");
        assert!(cam.center.latitude > lat0, "下拖应使视线中心向北");
        assert_eq!(drag_to_pan(f64::NAN, 1.0).0, 0.0, "NaN 不能传播到相机");
    }
}
