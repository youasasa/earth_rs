//! 轨道相机控制器。
//!
//! # 为什么单独一个控制器，而不是直接操作 [`Camera`]
//!
//! `earth-math::Camera` 存的是 `eye + camera_to_ecef`，那是**渲染语义**：
//! 精确、无辜、但不适合交互。用户想的是「把地球转到中国上空」「滚轮拉近一点」，
//! 对应的是经纬度中心点、方位角、俯仰角和距离。
//!
//! 这里把交互状态与渲染状态分开，并且**每一帧从交互状态重新推导 Camera**。
//! 直接对 `eye` 做增量旋转会累积浮点误差，转几十圈之后相机会漂离地球。
//!
//! # 与 CesiumJS 1.146 对齐
//!
//! Cesium 的 `Camera` 用 `positionWC / directionWC / upWC`，
//! `ScreenSpaceCameraController` 通过 heading / pitch / range 操作。
//! 本控制器采用等价的「视线中心 + heading + pitch + range」四参数，
//! 并用 Cesium 默认的 60° fov 语义（宽屏时作用于水平方向）构造投影。
//!
//! # 正上方视角的坑
//!
//! 当 `pitch = 90°`（相机在中心点正上方垂直下视）时，视线方向与局部天顶
//! **平行**，`look_at` 的 Gram-Schmidt 会退化成零向量 → NaN 矩阵 → 画面全黑
//! 且不报错。这里在视线与天顶接近平行时把 up 换成局部北向，
//! 与 Cesium 用 heading 确定 up 的效果一致。

use earth_math::camera::Camera;
use earth_math::ellipsoid::{Cartographic, Ellipsoid};
use glam::{DMat3, DVec3};

use crate::EngineError;

/// 相机高于地平面的最小角（弧度）。
///
/// 允许 0°（完全水平）但不推荐；不设负值是因为负 pitch 意味着相机钻到
/// 地表以下，地球会整体遮住画面，且不是用户想要的交互。
pub const MIN_PITCH: f64 = 0.0;
/// 最大俯仰（正上方）。
pub const MAX_PITCH: f64 = std::f64::consts::FRAC_PI_2;

/// 轨道相机。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OrbitCamera {
    /// 视线中心（地表点）。高度字段保留但构造相机时按椭球面处理。
    pub center: Cartographic,
    /// 方位角（弧度）：0 = 相机在中心南侧朝北看，π/2 = 朝东看。
    pub heading: f64,
    /// 俯仰角（弧度）：相机相对中心的高度角，π/2 为正上方垂直下视。
    pub pitch: f64,
    /// 相机到视线中心的距离，米。
    pub range: f64,
    /// 最小距离，米。
    pub min_range: f64,
    /// 最大距离，米。
    pub max_range: f64,
}

impl OrbitCamera {
    /// 创建一个默认视角的轨道相机。
    ///
    /// `range_m` 是相机到中心点的距离；看全地球通常需要 1.5e7 米以上。
    pub fn new(lon_deg: f64, lat_deg: f64, range_m: f64) -> Result<Self, EngineError> {
        let center = Cartographic::from_degrees(lon_deg, lat_deg, 0.0)?;
        if !range_m.is_finite() || range_m <= 0.0 {
            return Err(EngineError::InvalidConfig(format!(
                "相机距离必须为正的有限数，实际 {range_m}"
            )));
        }
        let mut out = Self {
            center,
            heading: 0.0,
            // 75° 而不是 90°：完全垂直下视时 heading 不再影响相机位置
            // （视线与局部天顶重合），拖拽方位会看起来「没反应」。
            // 留 15° 倾斜，交互手感与全局构图两者兼顾。
            pitch: 75_f64.to_radians(),
            range: range_m,
            min_range: 1.0e3,
            max_range: 1.0e8,
        };
        out.clamp();
        Ok(out)
    }

    /// 桌面默认视角：北京上空 2400 万米。
    ///
    /// 这个距离下地球直径约占视口高度的 70%，能完整看到球体而不裁边；
    /// 太近（例如 1.5e7）会让地球超出视口，截图只剩半个球。
    pub fn beijing_overview() -> Self {
        Self::new(116.39, 39.91, 2.4e7).expect("默认视角恒合法")
    }

    /// 把所有参数钳制到合法区间。
    fn clamp(&mut self) {
        if !self.heading.is_finite() {
            self.heading = 0.0;
        }
        self.heading = self.heading.rem_euclid(std::f64::consts::TAU);
        if !self.pitch.is_finite() {
            self.pitch = MAX_PITCH * 0.5;
        }
        self.pitch = self.pitch.clamp(MIN_PITCH, MAX_PITCH);
        if !self.range.is_finite() {
            self.range = self.min_range;
        }
        self.range = self.range.clamp(self.min_range, self.max_range);
        if self.min_range <= 0.0 {
            self.min_range = 1.0;
        }
        if self.max_range < self.min_range {
            self.max_range = self.min_range;
        }
    }

    /// 鼠标拖拽：改变方位与俯仰。
    ///
    /// `delta_heading` / `delta_pitch` 单位都是弧度。
    /// 常见映射：`delta_heading = -dx * 0.005`，`delta_pitch = dy * 0.005`。
    pub fn rotate(&mut self, delta_heading: f64, delta_pitch: f64) {
        if delta_heading.is_finite() {
            self.heading += delta_heading;
        }
        if delta_pitch.is_finite() {
            self.pitch += delta_pitch;
        }
        self.clamp();
    }

    /// 滚轮缩放。`factor < 1.0` 拉近，`> 1.0` 拉远。
    ///
    /// 用乘法而不是加减法，这样从 1e3 到 1e8 的跨尺度缩放手感一致
    /// （每格滚轮改变固定比例，而不是固定米数）。
    pub fn zoom(&mut self, factor: f64) {
        if factor.is_finite() && factor > 0.0 {
            self.range *= factor;
            self.clamp();
        }
    }

    /// 设置视线中心（度数）。
    pub fn set_center_degrees(&mut self, lon_deg: f64, lat_deg: f64) -> Result<(), EngineError> {
        self.center = Cartographic::from_degrees(lon_deg, lat_deg, 0.0)?;
        Ok(())
    }

    /// 设置视线中心（弧度）。
    pub fn set_center_radians(&mut self, lon: f64, lat: f64) -> Result<(), EngineError> {
        self.center = Cartographic::from_radians(lon, lat, 0.0)?;
        Ok(())
    }

    /// 相机在 ECEF 中的位置。
    pub fn eye(&self, ellipsoid: &Ellipsoid) -> DVec3 {
        let center_ecef = ellipsoid.to_cartesian(self.center);
        center_ecef - self.view_direction(ellipsoid) * self.range
    }

    /// 视线方向（从相机指向中心，世界坐标单位向量）。
    fn view_direction(&self, ellipsoid: &Ellipsoid) -> DVec3 {
        let enu: DMat3 = ellipsoid.east_north_up_rotation(self.center);
        let (sin_p, cos_p) = self.pitch.sin_cos();
        let (sin_h, cos_h) = self.heading.sin_cos();
        // 局部 ENU 下的视线方向：
        //   pitch=0   → (-sin h, cos h, 0)，水平
        //   pitch=90° → (0, 0, -1)，垂直向下
        let local = DVec3::new(-sin_h * cos_p, cos_h * cos_p, -sin_p);
        enu * local
    }

    /// 由交互状态推导本帧的渲染相机。
    ///
    /// 视口尺寸必须非零；fov 采用 Cesium 的 60° 默认语义
    /// （`Camera::with_cesium_fov` 已处理宽高比换算）。
    pub fn to_camera(
        &self,
        ellipsoid: &Ellipsoid,
        width: u32,
        height: u32,
    ) -> Result<Camera, EngineError> {
        if width == 0 || height == 0 {
            return Err(EngineError::ZeroViewport(width, height));
        }
        let center_ecef = ellipsoid.to_cartesian(self.center);
        let enu = ellipsoid.east_north_up_rotation(self.center);
        let view = self.view_direction(ellipsoid);
        let eye = center_ecef - view * self.range;

        // up 用局部天顶；接近正上方时视线与天顶平行，改用局部北向。
        // 阈值 0.999 对应约 2.56°，留出足够余量避免 Gram-Schmidt 退化。
        let zenith = enu * DVec3::Z;
        let up = if view.dot(zenith).abs() > 0.999 {
            enu * DVec3::Y
        } else {
            zenith
        };
        Ok(Camera::with_cesium_fov(
            eye,
            center_ecef,
            up,
            width,
            height,
        )?)
    }

    /// 方位角（度）。
    pub fn heading_degrees(&self) -> f64 {
        self.heading.to_degrees()
    }

    /// 俯仰角（度）。
    pub fn pitch_degrees(&self) -> f64 {
        self.pitch.to_degrees()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn e() -> Ellipsoid {
        Ellipsoid::WGS84
    }

    #[test]
    fn 默认视角可构造合法相机() {
        let c = OrbitCamera::beijing_overview();
        let cam = c.to_camera(&e(), 1280, 720).unwrap();
        assert!(cam.eye.is_finite());
        assert!(cam.forward().is_finite());
        assert!(cam.eye.length() > e().semi_major, "相机应在地球外部");
    }

    #[test]
    fn 正上方视角不产生nan() {
        let mut c = OrbitCamera::beijing_overview();
        c.pitch = MAX_PITCH;
        c.clamp();
        let cam = c.to_camera(&e(), 800, 600).unwrap();
        assert!(cam.eye.is_finite(), "垂直下视时 eye 不能是 NaN");
        assert!(cam.camera_to_ecef.is_finite());
        assert!(cam.up().is_finite());
    }

    #[test]
    fn 相机前方指向视线中心() {
        let c = OrbitCamera::beijing_overview();
        let center = e().to_cartesian(c.center);
        let cam = c.to_camera(&e(), 800, 600).unwrap();
        let to_center = (center - cam.eye).normalize();
        assert!(
            cam.forward().dot(to_center) > 0.999,
            "forward 必须指向 center，实际 {}",
            cam.forward().dot(to_center)
        );
    }

    #[test]
    fn 缩放是乘法且被钳制() {
        let mut c = OrbitCamera::beijing_overview();
        let r0 = c.range;
        c.zoom(0.5);
        assert!((c.range - r0 * 0.5).abs() < 1e-6);
        for _ in 0..200 {
            c.zoom(0.1);
        }
        assert_eq!(c.range, c.min_range, "拉近不能穿透最小距离");
        for _ in 0..200 {
            c.zoom(10.0);
        }
        assert_eq!(c.range, c.max_range, "拉远不能超出最大距离");
        // 非法 factor 应被忽略
        let before = c.range;
        c.zoom(f64::NAN);
        c.zoom(-1.0);
        assert_eq!(c.range, before);
    }

    #[test]
    fn 旋转使方位角归一化且俯仰被钳制() {
        let mut c = OrbitCamera::beijing_overview();
        c.rotate(3.0 * std::f64::consts::PI, 100.0);
        assert!((0.0..std::f64::consts::TAU).contains(&c.heading));
        assert_eq!(c.pitch, MAX_PITCH);
        c.rotate(0.0, -100.0);
        assert_eq!(c.pitch, MIN_PITCH);
    }

    #[test]
    fn 不同方位得到不同的eye但距离一致() {
        let a = OrbitCamera::beijing_overview();
        let mut b = a;
        b.rotate(std::f64::consts::FRAC_PI_2, 0.0);
        let ea = a.eye(&e());
        let eb = b.eye(&e());
        let center = e().to_cartesian(a.center);
        assert!((ea - eb).length() > 1.0e6, "换方位后相机位置应明显不同");
        assert!(((ea - center).length() - (eb - center).length()).abs() < 1e-6);
    }

    #[test]
    fn 非法构造被拒绝() {
        assert!(OrbitCamera::new(0.0, 91.0, 1.0e7).is_err());
        assert!(OrbitCamera::new(0.0, 0.0, 0.0).is_err());
        assert!(OrbitCamera::new(0.0, 0.0, f64::NAN).is_err());
    }

    #[test]
    fn 零视口被拒绝() {
        let c = OrbitCamera::beijing_overview();
        assert!(matches!(
            c.to_camera(&e(), 0, 600),
            Err(EngineError::ZeroViewport(0, 600))
        ));
    }

    #[test]
    fn 设置中心可用度数与弧度() {
        let mut c = OrbitCamera::beijing_overview();
        c.set_center_degrees(121.5, 31.2).unwrap();
        assert!((c.center.longitude_degrees() - 121.5).abs() < 1e-9);
        c.set_center_radians(0.0, 0.0).unwrap();
        assert!(c.center.latitude.abs() < 1e-12);
        assert!(c.set_center_degrees(0.0, 100.0).is_err());
    }
}
