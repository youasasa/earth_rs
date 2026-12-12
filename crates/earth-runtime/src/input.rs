//! 与平台无关的输入事件与拖拽语义。
//!
//! # 为什么需要这一层
//!
//! 三端的原生事件差异很大：winit 给 `MouseInput` / `Touch` / `MouseWheel`，
//! 浏览器给 `pointerdown` / `wheel`，Android 走触摸。但**它们要做的事
//! 完全相同**——换算成相机操作。
//!
//! 之前把换算逻辑直接写在 `earth-platform/native.rs` 的事件分支里，
//! 于是 Web 端只能在 JS 里重写一遍（`web/index.html` 的 pointer 处理），
//! 两边的手感从一开始就不一致（Web 用固定角速度，原生用视口换算）。
//!
//! 这里把输入抽象成 [`InputEvent`]，平台层只负责**翻译**：
//!
//! | 平台事件 | 翻译成 |
//! |---|---|
//! | winit `MouseInput(Left)` 按下 | `DragStart { kind: Orbit }` |
//! | winit `MouseInput(Middle/Right)` 按下 | `DragStart { kind: Pan }` |
//! | winit `CursorMoved` | `DragMove` |
//! | winit `MouseWheel` | `Zoom { delta }` |
//! | winit `Touch(Started)`（单指） | `DragStart { kind: Pan }` |
//! | JS `pointerdown` / `pointermove` | 同上 |
//! | JS `wheel` | `Zoom { delta }` |
//!
//! 翻译只涉及「哪个键对应哪种语义」这类平台惯例，不涉及任何数学。

use glam::DVec2;

/// 拖拽的**语义**，与产生它的输入设备无关。
///
/// 注意这不叫 `MouseButton`：同一种语义可以由完全不同的设备触发
/// （右键、中键、单指拖拽都可能是 `Pan`）。用语义命名，SDK 内部就不需要
/// 关心设备。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DragKind {
    /// 旋转视角（改 heading / pitch）。
    ///
    /// 对应 VSG / 多数三维查看器的**左键**：拿起来就是在转物体。
    Orbit,
    /// 平移地球（移动视线中心，看到不同大陆）。
    ///
    /// **触摸单指拖拽**用它（手指往右划，地球就往右走）。
    ///
    /// 鼠标上它对应 Cesium 的 `translateEventTypes`，而那组绑定
    /// **只在 2D / 哥伦布视图生效**——3D 地球没有鼠标平移。
    Pan,
    /// 缩放（沿视线前后移动，改相机到地表的距离）。
    ///
    /// Cesium `zoomEventTypes` 里的 `RIGHT_DRAG` / `WHEEL` / `PINCH`。
    /// 纵向拖动改距离。
    Zoom,
    /// 倾斜（只改俯仰角，不绕地心转）。
    ///
    /// Cesium `tiltEventTypes` 里的 `MIDDLE_DRAG` / `Ctrl+LEFT` / `Ctrl+RIGHT`。
    Tilt,
    /// 自由观察（只改朝向，不移动视点中心）。
    ///
    /// Cesium `lookEventTypes` 的 `Shift+LEFT`。
    Look,
}

impl DragKind {
    /// 鼠标按键到拖拽语义的映射，按 **Cesium `ScreenSpaceCameraController`
    /// 的 3D 默认值**。
    ///
    /// # 为什么改掉了原来的 VSG 惯例
    ///
    /// 早先这里是照 VSG 的「左键 Orbit、中键/右键 Pan」。但本项目定位是
    /// **行为学 Cesium**（结构才学 VSG），而 Cesium 的 3D 默认是：
    ///
    /// ```text
    /// rotateEventTypes = [LEFT_DRAG]
    /// zoomEventTypes   = [RIGHT_DRAG, WHEEL, PINCH]
    /// tiltEventTypes   = [MIDDLE_DRAG, PINCH, Ctrl+LEFT, Ctrl+RIGHT]
    /// lookEventTypes   = [Shift+LEFT]
    /// ```
    ///
    /// 两者的**右键行为直接冲突**（VSG 是平移，Cesium 是缩放），而右键
    /// 是最常用的操作之一。既然对标 Cesium，就应该以 Cesium 为准。
    ///
    /// 注意：Cesium 的 `translateEventTypes = LEFT_DRAG` **只在 2D /
    /// 哥伦布视图生效**，3D 下左键是 rotate。所以这里没有 Pan 分支——
    /// 三维地球不需要「平移」，拖动地球本质就是旋转。
    ///
    /// 触摸不要用这个函数：触摸只有「手指」，语义由 [`Self::for_touch`]
    /// 决定。
    pub fn for_mouse_button(button: MouseButtonKind) -> Option<Self> {
        match button {
            // Cesium 3D：左键 = 旋转地球。
            MouseButtonKind::Left => Some(Self::Orbit),
            // Cesium 3D：右键 = 缩放（这里是「纵向拖动改距离」，
            // 由 `InputController` 区分纵向分量）。
            MouseButtonKind::Right => Some(Self::Zoom),
            // Cesium 3D：中键 = 倾斜（改俯仰）。
            MouseButtonKind::Middle => Some(Self::Tilt),
            MouseButtonKind::Other => None,
        }
    }

    /// 触摸手势的默认语义。
    ///
    /// 单指拖拽统一是 [`Self::Pan`]（拖着地球走），**不**照搬鼠标左键的
    /// `Orbit`。实测依据：同样滑 400 px，`Orbit` 只让地球转一个很小的
    /// 角度（`orbit_deltas` 的角速度本就比 `pan_deltas` 小），手感像
    /// 「推不动」。这也与 Cesium 的触摸行为一致。
    pub const fn for_touch() -> Self {
        Self::Pan
    }
}

/// 鼠标按键的**抽象**（不依赖 winit）。
///
/// 平台层把 winit 的 `MouseButton` 转成它，避免 SDK 依赖 winit。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MouseButtonKind {
    Left,
    Middle,
    Right,
    /// 侧键等其余按键——不参与拖拽。
    Other,
}

/// 一次输入事件。
///
/// 平台层翻译成它，`InputController` 消费它。这是 SDK 与平台的
/// **唯一输入契约**。
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum InputEvent {
    /// 开始拖拽。
    ///
    /// `at` 是**物理像素**坐标（原点左上）。传逻辑像素会让灵敏度在
    /// 高 DPI 屏上差一倍——而 `pan_deltas` 是按视口像素算的。
    DragStart { kind: DragKind, at: DVec2 },
    /// 拖拽中移动。
    DragMove { at: DVec2 },
    /// 结束拖拽（抬起按键或手指）。
    DragEnd,
    /// 缩放。正数拉远，负数拉近；单位是「滚轮格数」。
    ///
    /// 触摸的捏合不产生这个事件——捏合需要多指状态，由
    /// [`crate::PinchState`] 单独喂，见该类型的说明。
    Zoom { delta: f64 },
}

impl InputEvent {
    /// 便捷构造：鼠标/单指按下。
    pub fn drag_start(kind: DragKind, x: f64, y: f64) -> Self {
        Self::DragStart {
            kind,
            at: DVec2::new(x, y),
        }
    }

    /// 便捷构造：移动。
    pub fn drag_move(x: f64, y: f64) -> Self {
        Self::DragMove {
            at: DVec2::new(x, y),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 鼠标映射必须是 VSG 惯例：左键转视角、中/右键平移。
    ///
    /// **鼠标映射必须与 Cesium `ScreenSpaceCameraController` 的 3D 默认
    /// 值逐条一致。**
    ///
    /// # 这条守护的是一次方向性错误
    ///
    /// 早先这里照 VSG 的「左键 Orbit、中键/右键 Pan」，理由是「结构上
    /// 对标 VSG」。但本项目是**结构学 VSG、行为学 Cesium**——操作手感
    /// 属于行为，应该跟着 Cesium 走。用户第一反应就是「和 Cesium 不
    /// 一样」，说明这个取舍错了。
    ///
    /// Cesium 的 3D 默认（`Scene/ScreenSpaceCameraController.js`）：
    ///
    /// ```text
    /// rotateEventTypes = [LEFT_DRAG]
    /// zoomEventTypes   = [RIGHT_DRAG, WHEEL, PINCH]
    /// tiltEventTypes   = [MIDDLE_DRAG, PINCH, Ctrl+LEFT, Ctrl+RIGHT]
    /// lookEventTypes   = [Shift+LEFT]
    /// ```
    ///
    /// 注意 **3D 下没有鼠标平移**：`translateEventTypes = LEFT_DRAG`
    /// 只在 2D / 哥伦布视图生效。所以这里不该出现 `Pan`。
    #[test]
    fn 鼠标映射遵循cesium默认() {
        assert_eq!(
            DragKind::for_mouse_button(MouseButtonKind::Left),
            Some(DragKind::Orbit),
            "Cesium 3D：左键 = rotate（旋转地球）"
        );
        assert_eq!(
            DragKind::for_mouse_button(MouseButtonKind::Middle),
            Some(DragKind::Tilt),
            "Cesium 3D：中键 = tilt（改俯仰）"
        );
        assert_eq!(
            DragKind::for_mouse_button(MouseButtonKind::Right),
            Some(DragKind::Zoom),
            "Cesium 3D：右键 = zoom（纵向拖动改距离）—— 不是平移"
        );
        // 其余按键不参与拖拽，必须返回 None 而不是猜一个。
        assert_eq!(DragKind::for_mouse_button(MouseButtonKind::Other), None);

        // 3D 地球不该有鼠标平移：Cesium 的 translate 只给 2D/哥伦布。
        for b in [
            MouseButtonKind::Left,
            MouseButtonKind::Middle,
            MouseButtonKind::Right,
        ] {
            assert_ne!(
                DragKind::for_mouse_button(b),
                Some(DragKind::Pan),
                "{b:?} 不该映射到 Pan：3D 下 Cesium 没有鼠标平移"
            );
        }
    }

    /// 触摸单指是平移（拖着地球走），不是左键的 Orbit。
    #[test]
    fn 触摸单指是平移() {
        assert_eq!(DragKind::for_touch(), DragKind::Pan);
        assert_ne!(
            DragKind::for_touch(),
            DragKind::for_mouse_button(MouseButtonKind::Left).unwrap(),
            "触摸与左键的语义刻意不同，若相等说明有人改回去了"
        );
    }

    /// 便捷构造不能把 x/y 弄反。
    #[test]
    fn 便捷构造坐标顺序正确() {
        let e = InputEvent::drag_move(120.0, 45.0);
        assert_eq!(
            e,
            InputEvent::DragMove {
                at: DVec2::new(120.0, 45.0)
            }
        );
        let s = InputEvent::drag_start(DragKind::Pan, 7.0, 9.0);
        assert_eq!(
            s,
            InputEvent::DragStart {
                kind: DragKind::Pan,
                at: DVec2::new(7.0, 9.0)
            }
        );
    }
}
