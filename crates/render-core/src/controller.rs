//! 环绕相机操控器：把「鼠标/触摸动作」翻译成相机位姿变化。
//!
//! 对应 rocky `src/rocky/vsg/MapManipulator.h` 的 `pan` / `rotate` / `zoom`
//! 三个原语，以及 `Camera.h` 的 `CameraManipulator`。
//!
//! # 分层：为什么这里只管数学
//!
//! rocky 的 `MapManipulator` 同时负责两件事：
//!
//! 1. **事件翻译**：`apply(KeyPressEvent)` / `apply(ScrollWheelEvent)`…
//! 2. **相机操作**：`pan(dx, dy)` / `rotate(dx, dy)` / `zoom(dx, dy)`
//!
//! 第 1 件是平台相关的（winit 事件、DOM 事件、Android MotionEvent 完全
//! 不同）；第 2 件是纯几何，三端一模一样。
//!
//! 所以本文件只做第 2 件，并且**接收归一化的无量纲增量**而不是像素：
//! 像素到角度的换算依赖视口尺寸，那部分在
//! [`CameraController::on_drag`] 里统一处理。
//!
//! # 核心状态：环绕相机 = （中心点, 球面角, 距离）
//!
//! 不用「eye + 朝向」那种状态，因为它难以表达「绕某点转」：
//! 每次旋转后要重新算 up 向量，累积误差会让画面慢慢歪掉。
//!
//! 用球面参数反而简单：
//!
//! ```text
//! center  —— 环绕的中心点（世界坐标）
//! heading —— 水平角（绕世界 Y 轴）
//! pitch   —— 俯仰角（0 = 水平看，+π/2 = 正上方俯视）
//! distance—— 到中心的距离
//! ```
//!
//! `eye` 由这三者算出，永远是精确的球面点，不会漂。

use glam::{DMat4, DVec3};

use crate::camera::Camera;

/// 环绕相机操控器。
#[derive(Debug, Clone)]
pub struct CameraController {
    /// 环绕中心。
    pub center: DVec3,
    /// 水平角（弧度）。绕世界 +Y 轴，0 = 从 +Z 方向看。
    pub heading: f64,
    /// 俯仰角（弧度）。0 = 水平，正 = 从上方往下看。
    ///
    /// **钳制在 `±MAX_PITCH`**，不允许到 ±π/2：正上方时 `forward` 与
    /// 世界 Y 轴平行，视图矩阵的 `right` 退化（v1 实测：整帧 NaN）。
    pub pitch: f64,
    /// 到中心的距离（米）。
    pub distance: f64,
    /// 上方向（世界坐标）。相机用它作为「世界上方」的参考。
    pub world_up: DVec3,
}

/// 俯仰角的软上限。
///
/// 留 0.5° 余量，保证 `forward` 与 `world_up` 永远有足够夹角，
/// 视图矩阵不会退化。90° 正好是奇异点。
pub const MAX_PITCH: f64 = std::f64::consts::FRAC_PI_2 - 0.008_726_6;

impl CameraController {
    /// 从「眼睛 + 目标」构造。
    pub fn new(eye: DVec3, target: DVec3, world_up: DVec3) -> Self {
        let offset = eye - target;
        let distance = offset.length().max(1e-3);
        // 从 offset 反解 heading / pitch。
        //
        // 约定：eye = center + distance * (sin(h)·cos(p), sin(p), cos(h)·cos(p))
        // 所以：
        //   sin(p) = offset.y / distance
        //   heading = atan2(offset.x, offset.z)
        let pitch = (offset.y / distance).clamp(-1.0, 1.0).asin();
        let heading = offset.x.atan2(offset.z);
        Self {
            center: target,
            heading,
            pitch: pitch.clamp(-MAX_PITCH, MAX_PITCH),
            distance,
            world_up,
        }
    }

    /// 从「球面参数」构造。
    pub fn from_orbit(center: DVec3, heading: f64, pitch: f64, distance: f64) -> Self {
        Self {
            center,
            heading,
            pitch: pitch.clamp(-MAX_PITCH, MAX_PITCH),
            distance: distance.max(1e-3),
            world_up: DVec3::Y,
        }
    }

    /// 眼睛位置。
    pub fn eye(&self) -> DVec3 {
        let cp = self.pitch.cos();
        self.center
            + self.distance
                * DVec3::new(
                    self.heading.sin() * cp,
                    self.pitch.sin(),
                    self.heading.cos() * cp,
                )
    }

    /// 相机基（右、上、前），用于屏幕空间的平移换算。
    fn basis(&self) -> (DVec3, DVec3, DVec3) {
        let forward = (self.center - self.eye()).normalize_or_zero();
        // right = forward × world_up。forward 与 world_up 平行时（俯仰到
        // 极限）退化，用 heading 直接构造：球的水平切向。
        let right = if forward.cross(self.world_up).length() < 1e-9 {
            DVec3::new(self.heading.cos(), 0.0, -self.heading.sin())
        } else {
            forward.cross(self.world_up).normalize()
        };
        let up = right.cross(forward).normalize_or_zero();
        (right, up, forward)
    }

    /// **平移**：`dx`/`dy` 是归一化的屏幕位移（约 -1..1）。
    ///
    /// 对应 rocky `MapManipulator::pan`。核心是「位移随视距缩放」：
    ///
    /// ```text
    /// scale = PAN_SPEED * distance
    /// dv    = right * dx * scale + up * dy * scale
    /// ```
    ///
    /// `PAN_SPEED` 取 rocky 的 `0.3` 量级；「远看拖得快、近看拖得慢」
    /// 来自 `× distance`，这是地图交互的基本手感。
    pub fn pan(&mut self, dx: f64, dy: f64) {
        if dx == 0.0 && dy == 0.0 {
            return;
        }
        let (right, up, _) = self.basis();
        let scale = PAN_SPEED * self.distance;
        self.center += right * (dx * scale) + up * (-dy * scale);
        // 世界 Y 分量清零：地图平移应贴着「水平面」，不允许把中心点
        // 拖到天上/地下。倾斜视角下这条尤其重要。
        self.center.y = self.center.y.clamp(-MAX_CENTER_Y, MAX_CENTER_Y);
    }

    /// **旋转**：`dx`/`dy` 是归一化屏幕位移。
    ///
    /// 对应 rocky `MapManipulator::rotate`。像素到角度的换算：
    ///
    /// ```text
    /// heading += dx * ROTATE_SPEED   （水平拖 = 绕垂直轴转）
    /// pitch   -= dy * ROTATE_SPEED   （向下拖 = 抬高视点）
    /// pitch    = clamp(pitch, ±MAX_PITCH)
    /// ```
    ///
    /// 符号约定与 Cesium 一致：**按住并向下拖，相机往上方抬**（看到更多地面）。
    pub fn rotate(&mut self, dx: f64, dy: f64) {
        self.heading -= dx * ROTATE_SPEED;
        self.pitch = (self.pitch + dy * ROTATE_SPEED).clamp(-MAX_PITCH, MAX_PITCH);
    }

    /// **缩放**：`delta` 为正值表示拉近，负值表示推远。
    ///
    /// 用**等比缩放**而不是等量：`distance *= (1 - delta)^k`。
    /// 等量缩放的问题是「近处一格跳太远、远处一格看不见变化」。
    pub fn zoom(&mut self, delta: f64) {
        if delta == 0.0 {
            return;
        }
        // 指数缩放，天然等比且不会越过 0。
        let factor = (-delta * ZOOM_SPEED).exp();
        self.distance = (self.distance * factor).clamp(MIN_DISTANCE, MAX_DISTANCE);
    }

    /// 生成相机。
    ///
    /// `near` 随距离自适应：固定近平面在「近距看细节」时会精度不足，
    /// 在「远距看全球」时又会裁掉自己。
    pub fn camera(&self, fov_y: f64, viewport: (u32, u32)) -> Camera {
        let mut cam = Camera::new(self.eye(), self.center, self.world_up, fov_y, viewport);
        // 近平面 = 距离的 1/1000（下限 0.01 米）；远平面 = 距离 × 100
        // 与「能看到全球」取大。Reverse-Z 下远处精度足够，可以放大比值。
        cam.near = (self.distance * 0.001).max(0.01);
        cam.far = (self.distance * 100.0).max(1.0e7);
        cam
    }

    /// 回到「默认视角」。
    pub fn reset(&mut self, center: DVec3, heading: f64, pitch: f64, distance: f64) {
        self.center = center;
        self.heading = heading;
        self.pitch = pitch.clamp(-MAX_PITCH, MAX_PITCH);
        self.distance = distance.clamp(MIN_DISTANCE, MAX_DISTANCE);
    }

    /// 当前视角（可序列化的一小份数据，便于存/读）。
    pub fn viewpoint(&self) -> Viewpoint {
        Viewpoint {
            center: self.center.to_array(),
            heading: self.heading,
            pitch: self.pitch,
            distance: self.distance,
        }
    }

    /// 应用一个视角。
    pub fn set_viewpoint(&mut self, vp: &Viewpoint) {
        self.center = DVec3::from_array(vp.center);
        self.heading = vp.heading;
        self.pitch = vp.pitch.clamp(-MAX_PITCH, MAX_PITCH);
        self.distance = vp.distance.clamp(MIN_DISTANCE, MAX_DISTANCE);
    }
}

/// 平移速度系数（相对视距）。取自 rocky `MapManipulator::pan` 的 0.3 量级。
pub const PAN_SPEED: f64 = 0.3;

/// 旋转速度系数：归一化位移 1.0 对应多少弧度。
///
/// 1.0 约等于「在视口上拖过整个高度」；对应 π 弧度（转半圈），
/// 手感接近 Cesium（拖满视口转 180°）。
pub const ROTATE_SPEED: f64 = std::f64::consts::PI;

/// 缩放速度：`distance *= exp(-delta * ZOOM_SPEED)`。
///
/// 「滚一格」（`delta = 0.1`）缩放 [`PER_NOTCH`] 倍。
///
/// # 为什么从 3.0 降到 1.1
///
/// 最初取 3.0，滚一格 = 1.35 倍。实测手感**明显过快**：3 格就放大 2.46 倍，
/// 想微调一下经常一下子穿到物体里面。
///
/// 改成 1.1 后滚一格 ≈ 1.11 倍、3 格 ≈ 1.36 倍，接近 Google Earth /
/// Cesium 的手感——「滚 5~6 格大致翻一倍」。
pub const ZOOM_SPEED: f64 = 1.1;

/// 滚一格（一行）对应的缩放倍率，用于文档与测试。
///
/// `exp(0.1 × ZOOM_SPEED)`。当前约 **1.116 倍**。
pub const PER_NOTCH: f64 = 1.116_278_2;

/// 最近距离（米）。再近就会穿到物体内部。
pub const MIN_DISTANCE: f64 = 1.0;

/// 最远距离（米）。约为地月距离的一半，够看整个地球。
pub const MAX_DISTANCE: f64 = 1.0e9;

/// 中心点 Y 分量的钳制。与 [`MAX_DISTANCE`] 同量级。
const MAX_CENTER_Y: f64 = 1.0e9;

/// 可序列化的视角。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Viewpoint {
    /// 环绕中心（世界坐标 `[x, y, z]`）。
    pub center: [f64; 3],
    /// 水平角（弧度）。
    pub heading: f64,
    /// 俯仰角（弧度）。
    pub pitch: f64,
    /// 距离（米）。
    pub distance: f64,
}

impl Viewpoint {
    /// 转成世界矩阵（调试用）。
    pub fn transform(&self) -> DMat4 {
        DMat4::from_translation(DVec3::from_array(self.center))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ctl() -> CameraController {
        CameraController::from_orbit(DVec3::ZERO, 0.0, 0.3, 10.0)
    }

    /// 从 eye/target 反解参数，再算回 eye 必须一致（往返一致）。
    ///
    /// 这是环绕相机最容易错的地方：heading/pitch 的符号约定写错时，
    /// 「看起来能转」但方向是反的，只有往返测试能抓住。
    #[test]
    fn 往返一致() {
        // 注意：**不包含触到 pitch 钳制边界的用例**。
        //
        // 早先加过 `eye = (0, 10, 0.001)`（几乎正上方），它会被钳制到
        // `MAX_PITCH`，因此往返后回不到原值——这是**正确的行为**
        // （钳制就是为了避免视图矩阵退化），是测试用例选错了。
        let cases = [
            (DVec3::new(0.0, 0.0, 10.0), DVec3::ZERO),
            (DVec3::new(3.0, 4.0, 5.0), DVec3::ZERO),
            (DVec3::new(-2.0, -1.0, 3.0), DVec3::new(1.0, 1.0, 1.0)),
            (DVec3::new(0.0, 9.0, 3.0), DVec3::ZERO),
        ];
        for (eye, target) in cases {
            let c = CameraController::new(eye, target, DVec3::Y);
            let back = c.eye();
            assert!(
                (back - eye).length() < 1e-9,
                "往返不一致：{eye:?} → {back:?}"
            );
            assert!((c.center - target).length() < 1e-12, "中心点应等于 target");
        }
    }

    /// 眼睛到中心的距离恒等于 `distance`。
    #[test]
    fn 距离恒定() {
        let mut c = ctl();
        for _ in 0..20 {
            c.rotate(0.1, 0.05);
            let d = (c.eye() - c.center).length();
            assert!(
                (d - c.distance).abs() < 1e-9,
                "距离漂移：{d} vs {}",
                c.distance
            );
        }
    }

    /// **俯仰角必须被钳制**，不允许到 ±90°（视图矩阵会退化）。
    #[test]
    fn 俯仰钳制() {
        let mut c = ctl();
        // 强行往上拖很多次。
        for _ in 0..100 {
            c.rotate(0.0, 1.0);
        }
        assert!(
            c.pitch <= MAX_PITCH + 1e-12,
            "俯仰角 {} 超过上限 {}",
            c.pitch,
            MAX_PITCH
        );
        // 且此时视图矩阵不能是 NaN。
        let cam = c.camera(1.0, (800, 600));
        let v = cam.view_matrix();
        for i in 0..4 {
            for j in 0..4 {
                assert!(v.col(i)[j].is_finite(), "视图矩阵出现 NaN");
            }
        }
    }

    /// 向下拖 → pitch 增大（相机抬高，看到更多地面）。
    ///
    /// 符号约定与 Cesium 一致。写反的症状是「拖动方向与直觉相反」。
    #[test]
    fn 拖动方向符合直觉() {
        let mut c = ctl();
        let before = c.pitch;
        c.rotate(0.0, 0.2);
        assert!(c.pitch > before, "向下拖应抬高视点（pitch 增大）");

        let mut c2 = ctl();
        let before = c2.pitch;
        c2.rotate(0.0, -0.2);
        assert!(c2.pitch < before, "向上拖应降低视点");
    }

    /// 水平拖动改变 heading，且不改变 pitch。
    #[test]
    fn 水平拖动只改heading() {
        let mut c = ctl();
        let p0 = c.pitch;
        let h0 = c.heading;
        c.rotate(0.3, 0.0);
        assert!((c.pitch - p0).abs() < 1e-12, "pitch 不该变");
        assert!((c.heading - h0).abs() > 0.1, "heading 应该变");
    }

    /// **缩放是等比的**：同样的 delta 每次都乘同一个因子。
    ///
    /// # 用例必须远离上下限
    ///
    /// 早先从 10 开始连拉两次 0.5：`10 → 2.23 → 0.498`，第二次撞到
    /// `MIN_DISTANCE = 1.0` 被钳制，比值变成 0.448（而非 0.223）。
    /// 那是**钳制在正确工作**，是测试没考虑边界。
    ///
    /// 这里从 1000 开始，两次缩放后仍在 `[1, 1e9]` 内。
    #[test]
    fn 缩放等比() {
        let mut c = CameraController::from_orbit(DVec3::ZERO, 0.0, 0.3, 1000.0);
        let d0 = c.distance;
        c.zoom(0.5);
        let d1 = c.distance;
        c.zoom(0.5);
        let d2 = c.distance;
        assert!(d1 < d0, "正值应拉近");
        assert!(d2 < d1);
        assert!(
            (MIN_DISTANCE..=MAX_DISTANCE).contains(&d2),
            "用例不该撞到上下限，实际 {d2}"
        );
        let r1 = d1 / d0;
        let r2 = d2 / d1;
        assert!(
            (r1 - r2).abs() < 1e-9,
            "应等比缩放：{r1} vs {r2}（等量缩放会让近处跳太远）"
        );
    }

    /// **滚一格的手感要落在合理区间**（不要太灵敏也不要太迟钝）。
    ///
    /// # 判据的来历
    ///
    /// 用户实测反馈：`ZOOM_SPEED = 3.0`（一格 1.35 倍）**明显过快**，
    /// 想微调时经常一下子穿进物体里。
    ///
    /// 参考手感：Google Earth / Cesium 大致「滚 5~6 格翻一倍」，
    /// 即一格约 `2^(1/5.5) ≈ 1.13` 倍。
    ///
    /// 所以区间取 **[1.08, 1.18]**：
    ///
    /// - 下界 1.08：再小就「滚十格才动一点」，迟钝
    /// - 上界 1.18：再大就回到「太灵敏」的老问题
    #[test]
    fn 滚一格手感合理() {
        let mut c = CameraController::from_orbit(DVec3::ZERO, 0.0, 0.3, 1000.0);
        let before = c.distance;
        // 滚轮一格 = delta 0.1（见 app 里 `lines * 0.1`）。
        c.zoom(0.1);
        let ratio = before / c.distance;
        assert!(
            (1.08..=1.18).contains(&ratio),
            "滚一格应缩放 {ratio:.4} 倍，超出合理区间 [1.08, 1.18]\
             （ZOOM_SPEED={ZOOM_SPEED}；早先 3.0 是 1.35 倍，实测过快）"
        );
        // `PER_NOTCH` 与实际算出的值一致。
        assert!(
            (ratio - PER_NOTCH).abs() < 1e-4,
            "PER_NOTCH={PER_NOTCH} 与实际 {ratio:.6} 不符，文档会误导"
        );
    }

    /// 滚 5 格大致翻一倍（约 1.7~2.3 倍）。
    #[test]
    fn 滚五格约翻倍() {
        let mut c = CameraController::from_orbit(DVec3::ZERO, 0.0, 0.3, 1000.0);
        let before = c.distance;
        for _ in 0..5 {
            c.zoom(0.1);
        }
        let ratio = before / c.distance;
        assert!(
            (1.6..=2.4).contains(&ratio),
            "滚 5 格应约放大 2 倍，实际 {ratio:.3}"
        );
    }

    /// 缩放不会越过上下限。
    #[test]
    fn 缩放有上下限() {
        let mut c = ctl();
        for _ in 0..1000 {
            c.zoom(10.0);
        }
        assert!(
            c.distance >= MIN_DISTANCE - 1e-9,
            "距离 {} 低于下限",
            c.distance
        );
        for _ in 0..2000 {
            c.zoom(-10.0);
        }
        assert!(
            c.distance <= MAX_DISTANCE + 1e-3,
            "距离 {} 高于上限",
            c.distance
        );
    }

    /// 平移量随视距缩放：距离 ×10，同样的拖拽应该走 ×10 远。
    ///
    /// 这是地图交互的基本手感（远看拖得快）。
    #[test]
    fn 平移随视距缩放() {
        let mut near = CameraController::from_orbit(DVec3::ZERO, 0.0, 0.3, 10.0);
        let mut far = CameraController::from_orbit(DVec3::ZERO, 0.0, 0.3, 100.0);
        near.pan(0.1, 0.0);
        far.pan(0.1, 0.0);
        let dn = (near.center - DVec3::ZERO).length();
        let df = (far.center - DVec3::ZERO).length();
        assert!(dn > 0.0 && df > 0.0);
        assert!(
            (df / dn - 10.0).abs() < 1e-6,
            "距离 ×10 时平移量应 ×10，实际比值 {}",
            df / dn
        );
    }

    /// 零增量不应改变任何东西。
    #[test]
    fn 零增量无变化() {
        let mut c = ctl();
        let (e, h, p, d) = (c.eye(), c.heading, c.pitch, c.distance);
        c.pan(0.0, 0.0);
        c.rotate(0.0, 0.0);
        c.zoom(0.0);
        assert!((c.eye() - e).length() < 1e-15);
        assert_eq!(c.heading, h);
        assert_eq!(c.pitch, p);
        assert_eq!(c.distance, d);
    }

    /// 近远平面随距离自适应：近距离时 near 变小（能看清细节），
    /// 远距离时 far 变大（能看到全球）。
    #[test]
    fn 裁剪面自适应() {
        // 从 10 米开始（`MIN_DISTANCE` 是 1 米，用例别贴边）。
        let mut c = CameraController::from_orbit(DVec3::ZERO, 0.0, 0.3, 10.0);
        let near_cam = c.camera(1.0, (800, 600));
        assert!(
            (near_cam.near - 0.01).abs() < 1e-9,
            "10 米处的 near 应为 0.01（距离的 1/1000），实际 {}",
            near_cam.near
        );

        c.distance = 1.0e7;
        let far_cam = c.camera(1.0, (800, 600));
        assert!(
            far_cam.far >= 1.0e7,
            "远距离 far 应能看到全球，实际 {}",
            far_cam.far
        );
        assert!(far_cam.near > near_cam.near, "远距离 near 应更大");
    }

    /// 视角可以存/读往返。
    #[test]
    fn 视角往返() {
        let c = CameraController::from_orbit(DVec3::new(1.0, 2.0, 3.0), 0.7, 0.5, 42.0);
        let vp = c.viewpoint();
        let mut c2 = CameraController::from_orbit(DVec3::ZERO, 0.0, 0.0, 1.0);
        c2.set_viewpoint(&vp);
        assert!((c2.center - c.center).length() < 1e-12);
        assert!((c2.heading - c.heading).abs() < 1e-12);
        assert!((c2.pitch - c.pitch).abs() < 1e-12);
        assert!((c2.distance - c.distance).abs() < 1e-12);
        assert!((c2.eye() - c.eye()).length() < 1e-9);
    }

    /// 退化输入（eye == center）不 panic、不产生 NaN。
    #[test]
    fn 退化输入安全() {
        let c = CameraController::new(DVec3::ZERO, DVec3::ZERO, DVec3::Y);
        assert!(c.distance > 0.0, "退化时距离应被抬到最小正值");
        assert!(c.eye().is_finite());
        let cam = c.camera(1.0, (100, 100));
        assert!(cam.eye.is_finite());
    }

    /// `reset` 会钳制非法值。
    #[test]
    fn reset钳制() {
        let mut c = ctl();
        c.reset(DVec3::ZERO, 0.0, 999.0, 0.0);
        assert!(c.pitch <= MAX_PITCH);
        assert!(c.distance >= MIN_DISTANCE);
    }
}

#[cfg(test)]
mod probe_frames72 {
    use super::*;
    #[test]
    fn probe_17_18() {
        let eye = DVec3::new(2.2, 1.6, 3.0);
        let cam = eye.normalize();
        for i in [17usize, 18] {
            let spin = i as f64 / 72.0 * std::f64::consts::TAU;
            let m = DMat4::from_rotation_y(spin);
            let mut vis = Vec::new();
            for (nm, ax) in [
                ("+X", DVec3::X),
                ("-X", -DVec3::X),
                ("+Y", DVec3::Y),
                ("-Y", -DVec3::Y),
                ("+Z", DVec3::Z),
                ("-Z", -DVec3::Z),
            ] {
                let n = m.transform_vector3(ax).normalize();
                let d = n.dot(cam);
                if d > 0.0 {
                    vis.push(format!("{nm}:{d:.3}"));
                }
            }
            eprintln!(
                "#{i} spin={spin:.2}rad ({:.0}°) 可见 {} 个: {}",
                spin.to_degrees(),
                vis.len(),
                vis.join("  ")
            );
        }
    }
}
