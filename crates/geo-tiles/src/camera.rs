//! 相机视图：LOD 需要的全部相机输入，以及由它派生的视锥量。
//!
//! 对应 rocky：`src/rocky/Camera.h` 里 LOD 相关的那一部分（不是整个相机）。
//!
//! # 为什么不传整个 `Camera`
//!
//! v1 的 LOD 函数签名是 `fn visible_tiles(camera: &Camera, engine: &Engine)`，
//! 于是「LOD 的输入到底是什么」永远说不清，测试必须先造一个完整的 `Camera`。
//! 这里只留 4 个字段：位置、朝向、垂直视场角、视口像素尺寸——**少一个都
//! 算不出 SSE**，多一个都不需要。
//!
//! # `fov_y` 是垂直视场角（与 Cesium 的 `fovy` 对应）
//!
//! Cesium 的 `PerspectiveFrustum.fov` 是「宽高的**较大者**那一侧」的角度
//! （1206×620 时垂直只有 32.8°，见 `v1-lessons.md` 第二节），内部再换算成
//! `_fovy`（Cesium.js 52823 行）。本 crate 直接收垂直角，换算由调用方做
//! 一次，避免「同一个 60° 在三个地方含义不同」。

use glam::DVec3;

/// 一帧的相机视图。
///
/// 单位：位置米、角度弧度、视口像素。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CameraView {
    /// 相机位置（ECEF，米）。
    pub eye_ecef: DVec3,
    /// 视线目标点（ECEF，米）。与 [`CameraView::eye_ecef`] 重合即退化输入。
    pub target_ecef: DVec3,
    /// **垂直**视场角（弧度）。对应 Cesium `frustum.fovy`。
    pub fov_y: f64,
    /// 视口像素尺寸 `(宽, 高)`。
    pub viewport: (u32, u32),
}

impl CameraView {
    /// 构造。**不做校验**——校验在 [`CameraView::derived`] 里，退化输入返回
    /// `None` 而不是 panic（相机数值来自交互与网络，不能崩）。
    pub fn new(eye_ecef: DVec3, target_ecef: DVec3, fov_y: f64, viewport: (u32, u32)) -> Self {
        Self {
            eye_ecef,
            target_ecef,
            fov_y,
            viewport,
        }
    }

    /// 相机到目标点的距离（米）。
    pub fn distance_to_target(&self) -> f64 {
        self.eye_ecef.distance(self.target_ecef)
    }

    /// 是否是退化输入（`eye == target`、非有限值、视场角非法、视口为空）。
    ///
    /// 判据与理由：
    /// - `|target - eye| <= 1 mm`：视线方向没有定义。取 1 mm 而不是
    ///   `== 0`，是因为 f64 在 1e7 量级的 ECEF 坐标上做减法会留下
    ///   1e-9 量级的噪声，`== 0` 判不出来（v1 的「`dy == 0.0`」同类坑）。
    /// - `fov_y` 必须落在 `(0, π)`：Cesium 的 `PerspectiveFrustum` 也是这么
    ///   断言的（Cesium.js 52810-52811）。
    /// - 视口任一边为 0：算不出像素尺寸。
    pub fn is_degenerate(&self) -> bool {
        const MIN_VIEW_LEN_M: f64 = 1e-3;
        !self.eye_ecef.is_finite()
            || !self.target_ecef.is_finite()
            || self.distance_to_target() <= MIN_VIEW_LEN_M
            || !self.fov_y.is_finite()
            || self.fov_y <= 0.0
            || self.fov_y >= std::f64::consts::PI
            || self.viewport.0 == 0
            || self.viewport.1 == 0
    }

    /// 派生量。退化输入（[`CameraView::is_degenerate`]）返回 `None`。
    pub fn derived(&self) -> Option<CameraDerived> {
        if self.is_degenerate() {
            return None;
        }
        let forward = (self.target_ecef - self.eye_ecef).normalize();
        let (w, h) = (f64::from(self.viewport.0), f64::from(self.viewport.1));
        let tan_v = (self.fov_y * 0.5).tan();
        // 水平半张角：`tan(h) = tan(v) * aspect`（标准透视投影，Cesium.js
        // 52823 的逆运算）。
        let tan_h = tan_v * (w / h);
        // **对角线**半张角：矩形视锥的角点到视线轴的夹角上界。
        // 之所以用圆锥而不是矩形视锥：`CameraView` 没有 `heading`，
        // 不知道屏幕是朝哪边转的；圆锥与朝向无关，且包含任意朝向的矩形视锥。
        let half_cone = tan_v.hypot(tan_h).atan();
        Some(CameraDerived {
            forward,
            half_cone,
            sse_denominator: 2.0 * tan_v,
            screen_height: h,
        })
    }
}

/// [`CameraView`] 派生出来的、遍历时反复使用的量。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CameraDerived {
    /// 视线方向（单位向量，ECEF）。
    pub forward: DVec3,
    /// 视锥圆锥的半张角（弧度）= `atan(hypot(tan(fov_y/2), tan(fov_x/2)))`。
    pub half_cone: f64,
    /// SSE 公式的分母 `2·tan(fov_y/2)`（Cesium.js 52826 行）。
    pub sse_denominator: f64,
    /// 视口高度（像素）。SSE 用它把「世界尺寸」换成「像素」。
    pub screen_height: f64,
}

#[cfg(test)]
mod tests {
    use super::*;

    const FOV60: f64 = std::f64::consts::FRAC_PI_3;

    fn cam(fov_y: f64, viewport: (u32, u32)) -> CameraView {
        CameraView::new(
            DVec3::new(0.0, 0.0, 7_000_000.0),
            DVec3::ZERO,
            fov_y,
            viewport,
        )
    }

    /// **`sse_denominator` 必须等于 `2·tan(fov_y/2)`**（Cesium.js 52826 行）。
    ///
    /// 守的 bug：v1 用「视场角本身」当分母（少除以 2），SSE 整体偏小一倍多，
    /// 表现为「同样的机位，层级比 Cesium 浅 1 级」——不报错，只是糊。
    #[test]
    fn sse分母等于2tan半角() {
        let d = cam(FOV60, (1600, 900)).derived().expect("非退化");
        let expect = 2.0 * (FOV60 * 0.5).tan(); // 2·tan(30°) = 1.154700538...
        assert!(
            (d.sse_denominator - expect).abs() < 1e-12,
            "分母应为 {expect}，实际 {}",
            d.sse_denominator
        );
        assert!(
            (d.sse_denominator - 1.154_700_538_379_251_7).abs() < 1e-12,
            "2·tan(30°) 的数值应为 1.1547005383792517，实际 {}",
            d.sse_denominator
        );
    }

    /// **圆锥半张角对齐屏幕对角线**，不是高度方向。
    ///
    /// 守的 bug：只用垂直半张角（30°）做剔除，宽屏（16:9）左右两侧各
    /// 24.8° 内的瓦片会被整片剔掉——画面两侧出现「没有瓦片的竖条」。
    /// 这里钉住 1600×900 下的数值：`atan(hypot(tan30°, tan30°·16/9))`
    /// = `atan(hypot(0.57735, 1.02640))` = `atan(1.17769)` = 49.68°。
    #[test]
    fn 圆锥半张角覆盖屏幕对角线() {
        let d = cam(FOV60, (1600, 900)).derived().expect("非退化");
        let expect = (0.577_350_269_189_625_7_f64)
            .hypot(0.577_350_269_189_625_7 * 1600.0 / 900.0)
            .atan();
        assert!(
            (d.half_cone - expect).abs() < 1e-12,
            "半张角应为 {expect}（≈{:.2}°），实际 {}",
            expect.to_degrees(),
            d.half_cone
        );
        assert!(
            d.half_cone > FOV60 * 0.5,
            "对角线半张角必然大于垂直半张角：{} vs {}",
            d.half_cone,
            FOV60 * 0.5
        );
        assert!(
            (d.half_cone.to_degrees() - 49.68).abs() < 0.05,
            "1600×900 + fov60° 的半张角应 ≈49.7°，实际 {:.2}°",
            d.half_cone.to_degrees()
        );
    }

    /// 退化输入返回 `None`，不 panic。
    #[test]
    fn 退化相机返回none() {
        // eye == target
        let mut c = cam(FOV60, (1600, 900));
        c.target_ecef = c.eye_ecef;
        assert!(c.derived().is_none(), "eye == target 必须被判退化");

        // 1 µm 的视距也算退化（f64 噪声量级）
        let mut c = cam(FOV60, (1600, 900));
        c.target_ecef = c.eye_ecef + DVec3::new(1e-7, 0.0, 0.0);
        assert!(c.derived().is_none(), "视距 0.1 µm 必须被判退化");

        // 视场角非法
        assert!(cam(0.0, (1600, 900)).derived().is_none(), "fov=0 非法");
        assert!(
            cam(std::f64::consts::PI, (1600, 900)).derived().is_none(),
            "fov=π 非法"
        );
        assert!(cam(f64::NAN, (1600, 900)).derived().is_none(), "NaN 非法");

        // 视口为空
        assert!(cam(FOV60, (0, 900)).derived().is_none(), "宽 0 非法");
        assert!(cam(FOV60, (1600, 0)).derived().is_none(), "高 0 非法");

        // NaN 坐标
        let c = CameraView::new(DVec3::NAN, DVec3::ZERO, FOV60, (1600, 900));
        assert!(c.derived().is_none(), "NaN 坐标必须被判退化");
    }
}
