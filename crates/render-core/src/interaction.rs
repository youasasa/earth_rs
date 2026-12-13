//! 平台无关的**输入状态机**：把「原始指针事件」翻译成操控器调用。
//!
//! # 为什么这层要平台无关
//!
//! 事件源三端完全不同：
//!
//! - 桌面（winit）：`CursorMoved` / `MouseInput` / `MouseWheel`
//! - Web（DOM）：`pointermove` / `pointerdown` / `wheel`
//! - Android：`MotionEvent`（ACTION_MOVE / ACTION_POINTER_DOWN…）
//!
//! 但**从「上一次位置」到「这次位移」再到「旋转 or 平移」的判定逻辑
//! 是一模一样的**：按了左键平移/旋转、光标首次进入不算增量、单指拖拽
//! 旋转、双指捏合缩放…
//!
//! 每个平台各写一遍的结果是手感不一致（v1 的教训：桌面和 Web 的
//! `drag_to_pan` 用了不同的固定角速度，同样的拖动距离转过的角度差 3 倍）。
//!
//! 所以把判定逻辑收在这里，平台侧只做「把事件翻译成下面这几个方法」。

use crate::controller::CameraController;

/// 指针/鼠标按下的种类。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PointerButton {
    /// 主键（左键 / 单指）：旋转。
    Primary,
    /// 次键（右键 / 中键 / 双指）：平移。
    Secondary,
}

/// 输入状态机。
///
/// 用法（各平台的典型事件流程）：
///
/// ```text
/// pointer_down(button)          // 按下
/// pointer_moved(x, y)           // 移动（内部算增量并调用操控器）
/// pointer_up()                  // 抬起
/// wheel(lines)                  // 滚轮
/// ```
///
/// **不要直接调 `CameraController::rotate/pan`**，否则「首次进入不算
/// 增量」等判定会失效。
#[derive(Debug, Clone, Default)]
pub struct InputState {
    /// 光标是否在窗口内（用于「首次进入不算增量」）。
    inside: bool,
    /// 当前拖动状态。
    drag: Option<PointerButton>,
    /// 上一次指针位置。
    last: (f64, f64),
    /// 视口高度（像素），用于归一化。
    viewport_height: f64,
    /// 双指缩放：上一次两指间距（像素）。0 表示当前不是双指状态。
    pinch_last: f64,
}

impl InputState {
    /// 新建。
    pub fn new(viewport: (u32, u32)) -> Self {
        Self {
            inside: false,
            drag: None,
            last: (0.0, 0.0),
            viewport_height: viewport.1.max(1) as f64,
            pinch_last: 0.0,
        }
    }

    /// 视口变化时更新（归一化用高度）。
    pub fn set_viewport(&mut self, viewport: (u32, u32)) {
        self.viewport_height = viewport.1.max(1) as f64;
    }

    /// 是否正在交互（用于「交互时停止自动旋转」）。
    pub fn is_interacting(&self) -> bool {
        self.drag.is_some() || self.pinch_last > 0.0
    }

    /// 上一次记录的指针位置（像素）。
    ///
    /// # 为什么要暴露
    ///
    /// 平台层通常分两个事件：`MouseButton`（只有按键信息）和
    /// `CursorMoved`（只有坐标）。按下那一刻拿不到坐标——必须用这里
    /// 记的上一次位置，否则 `pointer_down` 会把起点记成 `(0,0)`，
    /// 第一次拖拽直接跳一大截。
    pub fn last_cursor(&self) -> (f64, f64) {
        self.last
    }

    /// 指针按下。
    pub fn pointer_down(&mut self, button: PointerButton, x: f64, y: f64) {
        self.inside = true;
        self.drag = Some(button);
        self.last = (x, y);
    }

    /// 指针抬起。
    pub fn pointer_up(&mut self) {
        self.drag = None;
        self.pinch_last = 0.0;
    }

    /// 指针离开窗口（不改变拖动状态，只重置「刚进入」标记）。
    pub fn pointer_left(&mut self) {
        self.inside = false;
        self.pinch_last = 0.0;
    }

    /// 指针移动。
    ///
    /// # 首次进入不算增量
    ///
    /// 从窗口外移进来时，`last` 还是旧位置，直接算差会得到一个巨大的
    /// 位移，画面瞬间跳走。所以第一次只记录位置。
    pub fn pointer_moved(&mut self, controller: &mut CameraController, x: f64, y: f64) {
        if !self.inside {
            self.inside = true;
            self.last = (x, y);
            return;
        }
        let (dx, dy) = (x - self.last.0, y - self.last.1);
        self.last = (x, y);

        // 双指状态：算捏合缩放，不做平移/旋转。
        if self.pinch_last > 0.0 {
            return;
        }
        let Some(button) = self.drag else {
            return;
        };
        let (nx, ny) = self.normalize(dx, dy);
        match button {
            PointerButton::Primary => controller.rotate(nx, ny),
            PointerButton::Secondary => controller.pan(nx, ny),
        }
    }

    /// 双指捏合。
    ///
    /// `spacing` 是两指当前间距（像素）。间距变大 = 拉近。
    pub fn pinch(&mut self, controller: &mut CameraController, spacing: f64) {
        if self.pinch_last <= 0.0 {
            self.pinch_last = spacing.max(1.0);
            return;
        }
        let ratio = spacing / self.pinch_last.max(1.0);
        self.pinch_last = spacing.max(1.0);
        // 间距比 → 缩放增量。`ln(ratio)` 让「放大 2 倍」和「缩小 2 倍」
        // 对称（线性比值不对称）。
        controller.zoom(ratio.ln());
    }

    /// 滚轮。`lines` 是行数（正值 = 拉近）。
    pub fn wheel(&mut self, controller: &mut CameraController, lines: f64) {
        // 钳制：触控板的惯性滚动一次可能给出很大的值，不限会让画面
        // 瞬间穿模。±10 行已覆盖「用力滚一下」的极限。
        let d = (lines * 0.1).clamp(-1.0, 1.0);
        controller.zoom(d);
    }

    /// 像素位移 → 归一化增量。
    ///
    /// **除以视口高度**（不是宽度）：手感应该是「拖过整个高度 = 转半圈」。
    /// 用宽度会让宽屏上的水平转动过于灵敏。
    fn normalize(&self, dx: f64, dy: f64) -> (f64, f64) {
        (dx / self.viewport_height, dy / self.viewport_height)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::controller::CameraController;
    use glam::DVec3;

    fn setup() -> (CameraController, InputState) {
        (
            CameraController::from_orbit(DVec3::ZERO, 0.0, 0.3, 10.0),
            InputState::new((1000, 800)),
        )
    }

    /// **首次进入窗口不算增量。**
    ///
    /// 从窗口外移进来时若直接算差，会得到一个巨大位移，画面瞬间跳走。
    #[test]
    fn 首次进入不算增量() {
        let (mut c, mut s) = setup();
        let before = (c.heading, c.pitch, c.center);
        s.pointer_down(PointerButton::Primary, 0.0, 0.0);
        s.pointer_left();
        // 从很远的地方移进来。
        s.pointer_moved(&mut c, 500.0, 400.0);
        assert_eq!(c.heading, before.0, "首次进入不该改变 heading");
        assert_eq!(c.pitch, before.1, "首次进入不该改变 pitch");
        assert!((c.center - before.2).length() < 1e-15);
    }

    /// 主键拖拽 = 旋转。
    #[test]
    fn 主键拖拽旋转() {
        let (mut c, mut s) = setup();
        let h0 = c.heading;
        s.pointer_down(PointerButton::Primary, 100.0, 100.0);
        s.pointer_moved(&mut c, 200.0, 100.0);
        assert!((c.heading - h0).abs() > 1e-6, "水平拖动应改变 heading");
        assert!(
            (c.center - DVec3::ZERO).length() < 1e-12,
            "旋转不该移动中心"
        );
    }

    /// 次键拖拽 = 平移。
    #[test]
    fn 次键拖拽平移() {
        let (mut c, mut s) = setup();
        let h0 = c.heading;
        s.pointer_down(PointerButton::Secondary, 100.0, 100.0);
        s.pointer_moved(&mut c, 200.0, 100.0);
        assert_eq!(c.heading, h0, "平移不该改变 heading");
        assert!((c.center - DVec3::ZERO).length() > 1e-6, "中心应被移动");
    }

    /// 没按下时移动不改变任何东西。
    #[test]
    fn 未按下不响应移动() {
        let (mut c, mut s) = setup();
        let before = c.heading;
        s.pointer_moved(&mut c, 300.0, 300.0);
        s.pointer_moved(&mut c, 500.0, 400.0);
        assert_eq!(c.heading, before);
    }

    /// 抬手后不再响应移动。
    #[test]
    fn 抬手后停止() {
        let (mut c, mut s) = setup();
        s.pointer_down(PointerButton::Primary, 100.0, 100.0);
        s.pointer_moved(&mut c, 200.0, 100.0);
        s.pointer_up();
        let h0 = c.heading;
        s.pointer_moved(&mut c, 400.0, 100.0);
        assert_eq!(c.heading, h0, "抬手后不该继续转");
    }

    /// 归一化除以**视口高度**：同样像素位移在更高视口上转角更小。
    #[test]
    fn 按视口高度归一化() {
        let mut c1 = CameraController::from_orbit(DVec3::ZERO, 0.0, 0.3, 10.0);
        let mut s1 = InputState::new((1000, 800));
        s1.pointer_down(PointerButton::Primary, 0.0, 0.0);
        s1.pointer_moved(&mut c1, 80.0, 0.0);
        let d1 = c1.heading.abs();

        let mut c2 = CameraController::from_orbit(DVec3::ZERO, 0.0, 0.3, 10.0);
        let mut s2 = InputState::new((1000, 1600));
        s2.pointer_down(PointerButton::Primary, 0.0, 0.0);
        s2.pointer_moved(&mut c2, 80.0, 0.0);
        let d2 = c2.heading.abs();

        assert!(
            (d1 / d2 - 2.0).abs() < 1e-9,
            "视口高一倍时转角应减半，实际比值 {}",
            d1 / d2
        );
    }

    /// 滚轮拉近/推远。
    #[test]
    fn 滚轮缩放() {
        let (mut c, mut s) = setup();
        let d0 = c.distance;
        s.wheel(&mut c, 1.0);
        assert!(c.distance < d0, "正滚应拉近");
        let d1 = c.distance;
        s.wheel(&mut c, -1.0);
        assert!(c.distance > d1, "反向滚应推远");
    }

    /// 滚轮的巨大值被钳制（触控板惯性）。
    #[test]
    fn 滚轮钳制() {
        let (mut c, mut s) = setup();
        let d0 = c.distance;
        // 一次 100 行。
        s.wheel(&mut c, 100.0);
        let ratio = d0 / c.distance;
        // 钳制到 1.0 → 等价于 delta=1.0 → exp(1.1) ≈ 3.0
        assert!(
            ratio <= 3.1,
            "100 行应被钳制到等价 10 行，实际缩放 {ratio:.2} 倍"
        );
    }

    /// 双指捏合：拉近与推远**对称**（这是用 ln 的理由）。
    #[test]
    fn 捏合对称() {
        let mut c = CameraController::from_orbit(DVec3::ZERO, 0.0, 0.3, 1000.0);
        let mut s = InputState::new((1000, 800));
        let d0 = c.distance;
        // 间距 100 → 200（放大 2 倍）。
        s.pinch(&mut c, 100.0);
        s.pinch(&mut c, 200.0);
        let after_out = c.distance;
        assert!(after_out < d0, "间距变应拉近");

        // 再 200 → 100（缩小 2 倍），应回到原距离。
        s.pinch(&mut c, 100.0);
        assert!(
            (c.distance - d0).abs() / d0 < 0.01,
            "放大 2 倍再缩小 2 倍应回到原位，实际 {} vs {}",
            c.distance,
            d0
        );
    }

    /// 双指状态下的单指移动不触发旋转（避免「捏合时画面乱转」）。
    #[test]
    fn 双指时不旋转() {
        let (mut c, mut s) = setup();
        s.pinch(&mut c, 100.0);
        s.pinch(&mut c, 150.0);
        let h0 = c.heading;
        s.pointer_down(PointerButton::Primary, 100.0, 100.0);
        s.pointer_moved(&mut c, 300.0, 300.0);
        assert_eq!(c.heading, h0, "双指状态下不该旋转");
    }

    /// `is_interacting` 正确反映状态（供「交互时停自动旋转」用）。
    #[test]
    fn 交互状态() {
        let (mut c, mut s) = setup();
        assert!(!s.is_interacting());
        s.pointer_down(PointerButton::Primary, 0.0, 0.0);
        assert!(s.is_interacting());
        s.pointer_up();
        assert!(!s.is_interacting());
        s.pinch(&mut c, 100.0);
        assert!(s.is_interacting(), "双指状态也算交互");
    }

    /// 视口变化后归一化用新高度。
    #[test]
    fn 视口更新() {
        let (mut c, mut s) = setup();
        s.set_viewport((1000, 1600));
        s.pointer_down(PointerButton::Primary, 0.0, 0.0);
        s.pointer_moved(&mut c, 160.0, 0.0);
        // 160/1600 = 0.1 归一化 → heading 变化 0.1π
        let expect = 0.1 * std::f64::consts::PI;
        assert!(
            (c.heading.abs() - expect).abs() < 1e-9,
            "应转过 {expect}，实际 {}",
            c.heading.abs()
        );
    }
}
