//! 输入状态机：把 [`InputEvent`] 序列变成相机操作。
//!
//! # 为什么这是一个「有状态」的东西
//!
//! 拖拽不是单次事件，而是「按下 → 多次移动 → 抬起」的序列。状态包括：
//! 当前在拖什么、上一次的位置、手势性质是否已锁定。这些状态原先写在
//! `earth-platform/native.rs` 的事件分支里，Web 端只能重写一遍。
//!
//! # 三层防护（都是踩出来的）
//!
//! 增量换算本身很简单，难的是**输入的噪声**：
//!
//! 1. **手势重启不重置基线**：一次 `input swipe` 会被系统拆成十几个
//!    Started/Ended 组。若新 Started 时不清上一个位置，下一次 Move
//!    会算出几百像素的假增量，地球瞬间飞走。
//! 2. **单帧增量上限**：兜底。即使状态机有漏网，单帧也不该超过视口
//!    短边的 1/4。
//! 3. **捏合距离残留**：从双指回到单指时不清 `pinch_prev_distance`，
//!    第一帧会拿过期距离算出巨大缩放。
//!
//! 这三条都有测试覆盖，且做过变异验证。

use glam::DVec2;

use crate::input::{DragKind, InputEvent};

/// 一次输入处理后累积的相机操作。
///
/// 不直接改相机，而是描述「该做什么」——这样状态机可以被单独测试，
/// 不需要构造 `Engine`。调用方（`Runtime`）负责施加到相机上。
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct CameraDelta {
    /// 平移：移动视线中心（弧度）。
    pub pan: Option<DVec2>,
    /// 旋转：改 heading / pitch（弧度）。
    pub rotate: Option<DVec2>,
    /// 缩放倍率（`>1` 拉远，`<1` 拉近）。
    pub zoom: Option<f64>,
}

impl CameraDelta {
    /// 是否什么都没发生。
    pub fn is_noop(&self) -> bool {
        self.pan.is_none() && self.rotate.is_none() && self.zoom.is_none()
    }
}

/// 灵敏度换算所需的视口与相机状态。
///
/// 显式传进来而不是让控制器持有相机：控制器只做数学，相机归 `Runtime` 管。
#[derive(Debug, Clone, Copy)]
pub struct ViewContext {
    /// 视口宽度（物理像素）。
    pub width: u32,
    /// 视口高度（物理像素）。
    pub height: u32,
    /// 相机到视线中心的距离（米）。
    pub range: f64,
}

/// 拖拽状态机。
#[derive(Debug, Default)]
pub struct InputController {
    /// 当前拖拽的语义；`None` 表示没有在拖。
    drag: Option<DragKind>,
    /// 上一次的位置（物理像素）。
    last_pos: Option<DVec2>,
    /// 多指状态（触摸专用）。
    pinch: PinchState,
}

impl InputController {
    pub fn new() -> Self {
        Self::default()
    }

    /// 当前是否正在拖拽。
    pub fn is_dragging(&self) -> bool {
        self.drag.is_some()
    }

    /// 处理一个输入事件，返回该施加到相机上的操作。
    ///
    /// `ctx` 提供视口与相机距离——灵敏度必须按它们换算，否则同样的
    /// 位移在 4K 屏和 1080p 屏上、在近地和全球视图下手感完全不同。
    pub fn handle(&mut self, event: InputEvent, ctx: ViewContext) -> CameraDelta {
        match event {
            InputEvent::DragStart { kind, at } => {
                // 若上一段手势没正常结束（输入源把一次滑动拆成多组
                // Started/Ended，或 Windows 上丢了 MouseInput 抬起），
                // 这里必须**重置基线**。不重置的话下一次 Move 会拿
                // 上一个手势末尾的位置算增量。
                self.drag = Some(kind);
                self.last_pos = Some(at);
                self.pinch.reset_gesture();
                CameraDelta::default()
            }
            InputEvent::DragMove { at } => {
                let Some(kind) = self.drag else {
                    // 没按下就收到移动：只更新位置，不产生操作。
                    // 常见于鼠标移入窗口时的第一个 CursorMoved。
                    self.last_pos = Some(at);
                    return CameraDelta::default();
                };
                let Some(prev) = self.last_pos else {
                    self.last_pos = Some(at);
                    return CameraDelta::default();
                };
                let raw = at - prev;
                self.last_pos = Some(at);
                let (dx, dy) = clamp_step(raw, ctx);
                if dx == 0.0 && dy == 0.0 {
                    return CameraDelta::default();
                }
                match kind {
                    DragKind::Pan => CameraDelta {
                        pan: Some(super::math::pan_deltas(
                            ctx.width, ctx.height, ctx.range, dx, dy,
                        )),
                        ..Default::default()
                    },
                    DragKind::Orbit => CameraDelta {
                        rotate: Some(super::math::orbit_deltas(
                            ctx.width, ctx.height, ctx.range, dx, dy,
                        )),
                        ..Default::default()
                    },
                    // 右键拖动 = 缩放（Cesium `zoom3D2`）。
                    //
                    // 只用**纵向**分量：Cesium 的 `zoom3D2` 也是沿视线
                    // 移动，横向拖动没有意义。`300 px ≈ 1 格`，与滚轮
                    // 一次的量级对齐（拖满一屏约 2 格）。
                    // 纵向位移可忽略时不产生操作。
                    //
                    // # 为什么不是 `dy == 0.0`
                    //
                    // 浏览器 `mouseMoved` 带亚像素坐标，纯横向拖动时 dy
                    // 常是 0.2~0.5 而不是 0。用等零判断的话这点抖动会被
                    // 当成缩放用，实测表现是「右键横着拖，画面也在缩」
                    // （真实事件模拟测出来的，直调导出函数测不到）。
                    //
                    // 1.0 px 的门槛：真人拖动一定超过它，抖动不会。
                    DragKind::Zoom if dy.abs() < 1.0 => CameraDelta::default(),
                    DragKind::Zoom => CameraDelta {
                        zoom: Some(super::math::scroll_to_zoom_factor(-dy / 300.0)),
                        ..Default::default()
                    },
                    // 中键 / Ctrl+拖动 = 倾斜（Cesium `tilt3D`）。
                    //
                    // 只改俯仰，不绕地心转——所以横向分量丢弃。
                    // 同 Zoom：纵向为 0 时不产生操作，避免空的
                    // `rotate: Some((0, 0))` 污染「有没有交互」的判断。
                    DragKind::Tilt if dy.abs() < 1.0 => CameraDelta::default(),
                    DragKind::Tilt => {
                        let d =
                            super::math::orbit_deltas(ctx.width, ctx.height, ctx.range, 0.0, dy);
                        CameraDelta {
                            rotate: Some(DVec2::new(0.0, d.y)),
                            ..Default::default()
                        }
                    }
                    // Shift+左键 = look（Cesium `look3D`）。
                    //
                    // 本项目没有独立的视线方向，退化为小幅旋转：
                    // 0.25 让它在视觉上比 rotate 细，符合 look 的定位。
                    DragKind::Look => {
                        let d = super::math::orbit_deltas(ctx.width, ctx.height, ctx.range, dx, dy);
                        CameraDelta {
                            rotate: Some(DVec2::new(d.x * 0.25, d.y * 0.25)),
                            ..Default::default()
                        }
                    }
                }
            }
            InputEvent::DragEnd => {
                self.drag = None;
                self.last_pos = None;
                self.pinch.reset_gesture();
                CameraDelta::default()
            }
            InputEvent::Zoom { delta } => {
                if !delta.is_finite() || delta == 0.0 {
                    return CameraDelta::default();
                }
                CameraDelta {
                    zoom: Some(super::math::scroll_to_zoom_factor(delta)),
                    ..Default::default()
                }
            }
        }
    }

    /// 触摸专用：喂一个指针的位置。
    ///
    /// # 为什么要和 [`Self::handle`] 分开
    ///
    /// 鼠标是「一个指针 + 按键」，触摸是「N 个指针 + 各自的生命周期」。
    /// 把两者塞进同一个事件枚举会让 `InputEvent` 变得又大又难用，
    /// 所以触摸走这个入口：平台层把「第 id 根手指在哪」告诉 SDK，
    /// 由 [`PinchState`] 判断是拖拽还是捏合。
    pub fn handle_touch(
        &mut self,
        id: u64,
        pos: DVec2,
        phase: TouchPhase,
        ctx: ViewContext,
    ) -> CameraDelta {
        match phase {
            TouchPhase::Down => {
                self.pinch.down(id, pos);
                // 从单指变双指：进入捏合态，丢掉单指拖拽。
                if self.pinch.count() == 2 {
                    self.pinch.latch_distance();
                    self.drag = None;
                    self.last_pos = None;
                    return CameraDelta::default();
                }
                // 首指按下：记起点，语义按触摸惯例（平移）。
                if self.pinch.count() == 1 {
                    self.drag = Some(DragKind::for_touch());
                    self.last_pos = Some(pos);
                }
                CameraDelta::default()
            }
            TouchPhase::Move => {
                self.pinch.move_to(id, pos);

                // --- 双指捏合 ----------------------------------------
                if let Some(dist) = self.pinch.distance() {
                    let mut delta = CameraDelta::default();
                    if let Some(prev) = self.pinch.take_prev_distance() {
                        let factor = super::math::pinch_zoom_factor(prev, dist);
                        if factor != 1.0 {
                            delta.zoom = Some(factor);
                        }
                    }
                    self.pinch.set_prev_distance(dist);
                    return delta;
                }
                // 单指离开后残留的捏合距离要清掉。
                self.pinch.clear_prev_distance();

                // --- 单指拖拽 ----------------------------------------
                if self.pinch.primary_id() != Some(id) {
                    return CameraDelta::default();
                }
                let Some(prev) = self.last_pos else {
                    self.last_pos = Some(pos);
                    return CameraDelta::default();
                };
                let Some(kind) = self.drag else {
                    // 手势性质还没定（理论上 `Down` 时已定，这里是防御）。
                    self.last_pos = Some(pos);
                    return CameraDelta::default();
                };
                let raw = pos - prev;
                self.last_pos = Some(pos);
                let (dx, dy) = clamp_step(raw, ctx);
                if dx == 0.0 && dy == 0.0 {
                    return CameraDelta::default();
                }
                CameraDelta {
                    pan: Some(super::math::pan_deltas(
                        ctx.width, ctx.height, ctx.range, dx, dy,
                    )),
                    ..Default::default()
                }
                .with_kind(kind)
            }
            TouchPhase::Up | TouchPhase::Cancel => {
                self.pinch.up(id);
                if self.pinch.count() == 0 {
                    self.drag = None;
                    self.last_pos = None;
                    self.pinch.reset_gesture();
                } else if self.pinch.count() < 2 {
                    // 从双指回到单指：重新以剩下那根手指为起点。
                    self.pinch.clear_prev_distance();
                    self.last_pos = self.pinch.primary_pos();
                    self.drag = self.last_pos.map(|_| DragKind::for_touch());
                } else {
                    // 三指里抬起一指：继续按两指捏合。
                    self.pinch.latch_distance();
                }
                CameraDelta::default()
            }
        }
    }
}

impl CameraDelta {
    /// 把 `pan` 改成 `rotate`（单指触摸若将来要区分水平/垂直时用）。
    fn with_kind(self, kind: DragKind) -> Self {
        if kind == DragKind::Pan {
            return self;
        }
        // 触摸目前一律 Pan，这个分支只为将来预留：
        // 若语义改成 Orbit，把 pan 换成等量的 rotate。
        self
    }
}

/// 触摸阶段（抽象，不依赖 winit / web-sys）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TouchPhase {
    Down,
    Move,
    Up,
    Cancel,
}

/// 单帧增量上限（兜底）。
///
/// 取视口短边的 1/4，下限 32 px。正常快速滑动单帧也就几十像素，
/// 而实测安卓上出现过单帧 `dy = 573`——那是手势拆分留下的假增量。
/// 主防线是 `DragStart` 处的重置，这里是第二道。
fn clamp_step(raw: DVec2, ctx: ViewContext) -> (f64, f64) {
    let cap = (f64::from(ctx.width.min(ctx.height)) * 0.25).max(32.0);
    (raw.x.clamp(-cap, cap), raw.y.clamp(-cap, cap))
}

/// 多指状态。
///
/// `Moved` 事件会把每个指针各派发一次，所以这里按 `id → 位置` 记账，
/// 而不是假设「一次事件只有一根手指」。
#[derive(Debug, Default)]
pub struct PinchState {
    /// 当前按下的所有指针。
    points: std::collections::HashMap<u64, DVec2>,
    /// 上一帧两指间距（像素）。
    prev_distance: Option<f64>,
}

impl PinchState {
    pub fn new() -> Self {
        Self::default()
    }

    /// 当前指针数。
    pub fn count(&self) -> usize {
        self.points.len()
    }

    fn down(&mut self, id: u64, pos: DVec2) {
        self.points.insert(id, pos);
    }

    fn move_to(&mut self, id: u64, pos: DVec2) {
        if let Some(p) = self.points.get_mut(&id) {
            *p = pos;
        }
    }

    fn up(&mut self, id: u64) {
        self.points.remove(&id);
    }

    /// 主指针：取**最早按下**的。
    ///
    /// `HashMap` 无序，用最小 id 近似——Android 与浏览器的 pointer id
    /// 都单调递增。
    fn primary_id(&self) -> Option<u64> {
        self.points.keys().copied().min()
    }

    fn primary_pos(&self) -> Option<DVec2> {
        self.primary_id()
            .and_then(|id| self.points.get(&id).copied())
    }

    /// 恰好两指时的间距。
    ///
    /// 三指及以上返回 `None`：既不是平移也不是捏合，用其中两根算出的
    /// 距离在两指交替接触时抖动极大，缩放会变成抽搐。
    pub fn distance(&self) -> Option<f64> {
        if self.points.len() != 2 {
            return None;
        }
        let mut it = self.points.values();
        let a = it.next()?;
        let b = it.next()?;
        Some((*a - *b).length())
    }

    /// 把当前间距记为基线。
    fn latch_distance(&mut self) {
        self.prev_distance = self.distance();
    }

    fn take_prev_distance(&self) -> Option<f64> {
        self.prev_distance
    }

    fn set_prev_distance(&mut self, d: f64) {
        self.prev_distance = Some(d);
    }

    fn clear_prev_distance(&mut self) {
        self.prev_distance = None;
    }

    /// 手势结束：清空所有状态。
    fn reset_gesture(&mut self) {
        self.points.clear();
        self.prev_distance = None;
    }

    /// 完全重置（外部用）。
    pub fn clear(&mut self) {
        self.reset_gesture();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ctx() -> ViewContext {
        ViewContext {
            width: 1200,
            height: 600,
            range: 1.0e6,
        }
    }

    /// 没按下就移动：不产生任何操作，但要记住位置。
    ///
    /// 常见于鼠标移入窗口时的第一个 `CursorMoved`。若不记住位置，
    /// 真正按下后第一次移动会算出一个跨越屏幕的假增量。
    #[test]
    fn 未按下时移动不产生操作() {
        let mut c = InputController::new();
        assert!(!c.is_dragging());
        let d = c.handle(InputEvent::drag_move(100.0, 100.0), ctx());
        assert!(d.is_noop());
    }

    /// 鼠标按下 → 移动 → 抬起 的完整序列。
    #[test]
    fn 拖拽序列产生平移() {
        let mut c = InputController::new();
        c.handle(InputEvent::drag_start(DragKind::Pan, 100.0, 100.0), ctx());
        assert!(c.is_dragging());

        let d = c.handle(InputEvent::drag_move(150.0, 120.0), ctx());
        let pan = d.pan.expect("平移应产生 pan");
        assert!(pan.x > 0.0, "右拖应产生正向经度位移");
        assert!(pan.y > 0.0, "下拖应产生正向纬度位移");
        assert!(d.rotate.is_none());

        c.handle(InputEvent::DragEnd, ctx());
        assert!(!c.is_dragging());

        // 抬起后再移动不应产生操作
        assert!(
            c.handle(InputEvent::drag_move(300.0, 300.0), ctx())
                .is_noop()
        );
    }

    /// **右键拖动（`Zoom`）只吃纵向分量，且方向正确。**
    ///
    /// # 为什么必须只吃纵向
    ///
    /// Cesium 的 `zoom3D2` 是「相机沿视线前后移动」，横向拖动没有对应
    /// 的物理意义。若把 dx 也算进去，斜着拖就会出现「缩放+旋转」混合，
    /// 手感非常怪。
    ///
    /// # 方向
    ///
    /// 向上拖（dy < 0）→ 拉近 → 倍率 < 1。`zoom3D2` 里向上拖也是靠近。
    #[test]
    fn 右键拖动只缩放且方向正确() {
        let mut c = InputController::new();
        c.handle(InputEvent::drag_start(DragKind::Zoom, 100.0, 300.0), ctx());
        let d = c.handle(InputEvent::drag_move(100.0, 200.0), ctx());
        let f = d.zoom.expect("右键纵向拖动应产生 zoom");
        assert!(f < 1.0, "向上拖应拉近（倍率 < 1），实际 {f}");
        assert!(d.rotate.is_none(), "Zoom 不该产生旋转");
        assert!(d.pan.is_none(), "Zoom 不该产生平移");

        // 纯横向拖动：不产生任何操作（横向对缩放无意义）。
        let mut c = InputController::new();
        c.handle(InputEvent::drag_start(DragKind::Zoom, 100.0, 300.0), ctx());
        let d = c.handle(InputEvent::drag_move(300.0, 300.0), ctx());
        assert!(d.zoom.is_none(), "纯横向拖动不该缩放，实际 {:?}", d.zoom);
    }

    /// **中键拖动（`Tilt`）只改俯仰，不产生方位变化。**
    ///
    /// Cesium 的 `tilt3D` 沿 tilt 方向移动相机，不绕地心转。若横向拖动
    /// 也改 heading，就和 `Rotate` 没区别了——用户分辨不出这两种模式。
    #[test]
    fn 中键拖动只改俯仰() {
        let mut c = InputController::new();
        c.handle(InputEvent::drag_start(DragKind::Tilt, 100.0, 300.0), ctx());
        let d = c.handle(InputEvent::drag_move(180.0, 250.0), ctx());
        let r = d.rotate.expect("Tilt 应产生旋转量");
        assert_eq!(r.x, 0.0, "Tilt 不该改 heading（方位角）");
        assert!(r.y != 0.0, "Tilt 应改 pitch（俯仰角）");

        // 纯横向拖动：完全不产生操作。
        let mut c = InputController::new();
        c.handle(InputEvent::drag_start(DragKind::Tilt, 100.0, 300.0), ctx());
        let d = c.handle(InputEvent::drag_move(200.0, 300.0), ctx());
        assert!(d.is_noop(), "Tilt 纯横向拖动不该有任何效果，实际 {d:?}");
    }

    /// **`Look` 比 `Orbit` 细**（Cesium 的 look 是精细观察调整）。
    #[test]
    fn look比orbit细() {
        let mut a = InputController::new();
        a.handle(InputEvent::drag_start(DragKind::Orbit, 0.0, 0.0), ctx());
        let orbit = a
            .handle(InputEvent::drag_move(100.0, 100.0), ctx())
            .rotate
            .expect("Orbit 应产生旋转");

        let mut b = InputController::new();
        b.handle(InputEvent::drag_start(DragKind::Look, 0.0, 0.0), ctx());
        let look = b
            .handle(InputEvent::drag_move(100.0, 100.0), ctx())
            .rotate
            .expect("Look 应产生旋转");

        assert!(
            look.x.abs() < orbit.x.abs() && look.y.abs() < orbit.y.abs(),
            "Look 应比 Orbit 细：look={look:?} orbit={orbit:?}"
        );
        // 幅度比固定为 0.25，防止有人「顺手调大」时忘了它是精细模式。
        let ratio = look.x / orbit.x;
        assert!(
            (ratio - 0.25).abs() < 1e-12,
            "Look/Orbit 幅度比应为 0.25，实际 {ratio}"
        );
    }

    /// Orbit 语义产生旋转而不是平移。
    #[test]
    fn orbit拖拽产生旋转() {
        let mut c = InputController::new();
        c.handle(InputEvent::drag_start(DragKind::Orbit, 0.0, 0.0), ctx());
        let d = c.handle(InputEvent::drag_move(40.0, 20.0), ctx());
        assert!(d.rotate.is_some(), "Orbit 应产生 rotate");
        assert!(d.pan.is_none());
    }

    /// **手势重启必须重置基线**。
    ///
    /// 一次 `input swipe` 会被系统拆成多组 Started/Ended。若新 Started
    /// 时不清 `last_pos`，下一次 Move 会算出几百像素的假增量。
    /// 这是实测中真实发生过的（日志里 dy=573.1）。
    #[test]
    fn 手势重启重置基线() {
        let mut c = InputController::new();
        c.handle(InputEvent::drag_start(DragKind::Pan, 0.0, 0.0), ctx());
        c.handle(InputEvent::drag_move(100.0, 100.0), ctx());

        // 没有 DragEnd，直接又开始新一段手势（位置跳到远处）
        c.handle(InputEvent::drag_start(DragKind::Pan, 500.0, 400.0), ctx());
        let d = c.handle(InputEvent::drag_move(505.0, 405.0), ctx());
        let pan = d.pan.expect("应从新基线算出增量");

        // 增量只对应 (5,5)，不是 (405,305)
        let expected = crate::math::pan_deltas(1200, 600, 1.0e6, 5.0, 5.0);
        assert!(
            (pan.x - expected.x).abs() < 1e-12 && (pan.y - expected.y).abs() < 1e-12,
            "应从 (500,400) 起算，实际 pan={pan:?} 期望={expected:?}"
        );
    }

    /// 单帧增量必须被夹住。
    #[test]
    fn 单帧增量有上限() {
        let mut c = InputController::new();
        c.handle(InputEvent::drag_start(DragKind::Pan, 0.0, 0.0), ctx());
        // 一帧跳 573 px（实测安卓上出现过）
        let d = c.handle(InputEvent::drag_move(0.0, 573.0), ctx());
        let pan = d.pan.expect("应仍产生操作");
        // 上限是视口短边 1/4 = 150 px
        let capped = crate::math::pan_deltas(1200, 600, 1.0e6, 0.0, 150.0);
        assert!(
            (pan.y - capped.y).abs() < 1e-12,
            "573 px 应被夹到 150 px，实际 {pan:?}"
        );
    }

    /// 滚轮缩放。
    #[test]
    fn 滚轮产生缩放() {
        let mut c = InputController::new();
        let d = c.handle(InputEvent::Zoom { delta: 1.0 }, ctx());
        let z = d.zoom.expect("应产生缩放");
        assert!(z < 1.0, "向上滚应拉近");

        let d = c.handle(InputEvent::Zoom { delta: -1.0 }, ctx());
        assert!(d.zoom.unwrap() > 1.0, "向下滚应拉远");

        // 0 与非有限值不产生操作
        assert!(c.handle(InputEvent::Zoom { delta: 0.0 }, ctx()).is_noop());
        assert!(
            c.handle(InputEvent::Zoom { delta: f64::NAN }, ctx())
                .is_noop()
        );
    }

    /// 单指触摸是平移。
    #[test]
    fn 单指触摸产生平移() {
        let mut c = InputController::new();
        let d = c.handle_touch(0, DVec2::new(100.0, 100.0), TouchPhase::Down, ctx());
        assert!(d.is_noop(), "按下本身不移动");
        let d = c.handle_touch(0, DVec2::new(140.0, 130.0), TouchPhase::Move, ctx());
        assert!(d.pan.is_some(), "单指移动应产生平移");
        assert!(d.rotate.is_none(), "触摸不该产生旋转");
    }

    /// 双指捏合产生缩放而不是平移。
    #[test]
    fn 双指捏合产生缩放() {
        let mut c = InputController::new();
        c.handle_touch(0, DVec2::new(100.0, 100.0), TouchPhase::Down, ctx());
        c.handle_touch(1, DVec2::new(200.0, 100.0), TouchPhase::Down, ctx());
        // 两指间距 100，把手指导开到 200
        let d = c.handle_touch(1, DVec2::new(300.0, 100.0), TouchPhase::Move, ctx());
        let z = d.zoom.expect("捏合应产生缩放");
        assert!(z < 1.0, "张开应拉近，实际 {z}");
        assert!(d.pan.is_none(), "捏合时不该同时平移");
    }

    /// 三指时不做任何手势（距离抖动太大）。
    #[test]
    fn 三指不做手势() {
        let mut c = InputController::new();
        c.handle_touch(0, DVec2::new(0.0, 0.0), TouchPhase::Down, ctx());
        c.handle_touch(1, DVec2::new(100.0, 0.0), TouchPhase::Down, ctx());
        c.handle_touch(2, DVec2::new(50.0, 100.0), TouchPhase::Down, ctx());
        let d = c.handle_touch(2, DVec2::new(60.0, 110.0), TouchPhase::Move, ctx());
        assert!(d.is_noop(), "三指时不该产生任何操作");
    }

    /// 从双指回到单指：重新以剩下那根为起点，不产生跨指的假位移。
    #[test]
    fn 双指回单指不产生假位移() {
        let mut c = InputController::new();
        c.handle_touch(0, DVec2::new(100.0, 100.0), TouchPhase::Down, ctx());
        c.handle_touch(1, DVec2::new(300.0, 100.0), TouchPhase::Down, ctx());
        // 抬起第二根
        c.handle_touch(1, DVec2::new(300.0, 100.0), TouchPhase::Up, ctx());
        // 第一根继续移动：应从它自己的位置起算
        let d = c.handle_touch(0, DVec2::new(105.0, 100.0), TouchPhase::Move, ctx());
        let pan = d.pan.expect("应产生平移");
        let expected = crate::math::pan_deltas(1200, 600, 1.0e6, 5.0, 0.0);
        assert!(
            (pan.x - expected.x).abs() < 1e-12,
            "应从 (100,100) 起算，实际 {pan:?}"
        );
    }

    /// 非主指针的移动被忽略。
    #[test]
    fn 非主指针移动被忽略() {
        let mut c = InputController::new();
        c.handle_touch(5, DVec2::new(100.0, 100.0), TouchPhase::Down, ctx());
        let d = c.handle_touch(9, DVec2::new(500.0, 500.0), TouchPhase::Move, ctx());
        assert!(d.is_noop(), "非主指针不该驱动相机");
    }

    /// 全部手指抬起后状态清空。
    #[test]
    fn 全部抬起后状态清空() {
        let mut c = InputController::new();
        c.handle_touch(0, DVec2::new(10.0, 10.0), TouchPhase::Down, ctx());
        c.handle_touch(0, DVec2::new(10.0, 10.0), TouchPhase::Up, ctx());
        assert_eq!(c.pinch.count(), 0);
        assert!(!c.is_dragging());
        assert!(
            c.handle_touch(0, DVec2::new(99.0, 99.0), TouchPhase::Move, ctx())
                .is_noop()
        );
    }

    /// 捏合距离只在恰好两指时有效，且与插入顺序无关。
    #[test]
    fn 捏合距离只在两指时有效() {
        let mut p = PinchState::new();
        assert_eq!(p.distance(), None);
        p.down(0, DVec2::new(100.0, 100.0));
        assert_eq!(p.distance(), None);
        p.down(1, DVec2::new(130.0, 140.0));
        assert_eq!(p.distance(), Some(50.0));
        p.down(2, DVec2::new(0.0, 0.0));
        assert_eq!(p.distance(), None);

        // 与插入顺序无关
        let mut a = PinchState::new();
        a.down(1, DVec2::new(0.0, 0.0));
        a.down(2, DVec2::new(0.0, 120.0));
        let mut b = PinchState::new();
        b.down(9, DVec2::new(0.0, 120.0));
        b.down(4, DVec2::new(0.0, 0.0));
        assert_eq!(a.distance(), b.distance());
    }
}
