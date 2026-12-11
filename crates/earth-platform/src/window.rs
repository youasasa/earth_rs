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
/// 下面 [`surface_rad_per_pixel`] 的公式是纯几何基准，偏"飞"：
/// 远距时「拖满球直径」会转过 180°，近距时完全跟手。实测 Google Earth
/// 全球视图约 0.15°/px，这里取 0.40 让全球视图约 0.16°/px，
/// 拉近后仍按比例递减。
pub const PAN_GAIN: f64 = 0.40;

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
/// **符号**保持为正，由 [`earth_engine::OrbitCamera::pan`] 内部做减法，
/// 得到「地球跟手」的效果（右拖 → 视线中心向西）。
pub fn pan_deltas(width: u32, height: u32, range: f64, dx: f64, dy: f64) -> (f64, f64) {
    if !(dx.is_finite() && dy.is_finite()) {
        return (0.0, 0.0);
    }
    let per_px = surface_rad_per_pixel(width, height, range);
    (dx * per_px, dy * per_px * 0.7)
}

/// 右键倾斜的阻尼。
///
/// 倾斜是有硬限位的有限量程（pitch 只有 0…90°），完全跟手会让用户
/// 两下就把视角撞到头顶的天花板上。0.7 是「够快」与「不至于撞墙」的折中。
pub const ORBIT_DAMPING: f64 = 0.7;

/// 把像素位移换算成倾斜用的 `(delta_heading, delta_pitch)`，单位弧度。
///
/// 水平右拖 → heading 减小，与 [`drag_to_rotation`] 同符号约定。
pub fn orbit_deltas(width: u32, height: u32, range: f64, dx: f64, dy: f64) -> (f64, f64) {
    if !(dx.is_finite() && dy.is_finite()) {
        return (0.0, 0.0);
    }
    let per_px = surface_rad_per_pixel(width, height, range) * ORBIT_DAMPING;
    (-dx * per_px, dy * per_px)
}

#[cfg(test)]
mod tests {
    use super::*;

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
    fn 拉近后灵敏度自动减小() {
        // 「跟手」的核心性质：拉近 8 倍，同样的像素位移应转更小的角。
        let far = deg_per_px(GLOBAL_RANGE);
        let near = deg_per_px(3.0e6);
        assert!(
            near < far * 0.75,
            "拉近后灵敏度没有明显下降（远 {far:.3}°/px，近 {near:.3}°/px）"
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

    #[test]
    fn 平移符号是地球跟手() {
        let (dlon, dlat) = pan_deltas(W, H, GLOBAL_RANGE, 200.0, 100.0);
        assert!(
            dlon > 0.0,
            "右拖应得到正 delta_lon（pan 内部取负→中心向西）"
        );
        assert!(dlat > 0.0, "下拖应得到正 delta_lat（中心向北）");
        // 纬度方向比经度钝 0.7 倍，没有别的缩放。
        let r = (dlat / 100.0) / (dlon / 200.0);
        assert!(
            (r - 0.7).abs() < 1e-9,
            "纬度/经度灵敏度比应为 0.7，实际 {r}"
        );
    }

    #[test]
    fn 倾斜方向是右拖减小heading() {
        let (dh, dp) = orbit_deltas(W, H, GLOBAL_RANGE, 100.0, 50.0);
        assert!(
            dh < 0.0,
            "右拖应使 heading 减小（与 drag_to_rotation 同约定）"
        );
        assert!(dp > 0.0, "下拖应使 pitch 增大");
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
