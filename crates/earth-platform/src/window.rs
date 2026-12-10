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
pub const DRAG_ROTATION_PER_PIXEL: f64 = 0.005;
/// 每像素拖拽对应的经纬度平移量（弧度）。
pub const DRAG_PAN_PER_PIXEL: f64 = 0.005;
/// 每格滚轮对应的缩放倍率底数。
pub const ZOOM_BASE: f64 = 1.1;

/// 把鼠标拖拽增量换算成 `(delta_heading, delta_pitch)`。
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
