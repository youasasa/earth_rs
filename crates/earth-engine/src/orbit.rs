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
//! 当 `pitch = 90°`（相机在中心点正上方垂直下视）时，视线方向可能与
//! 首选的画面 up（ECEF 地轴）**平行**，`look_at` 的 Gram-Schmidt 会退化成
//! 零向量 → NaN 矩阵 → 画面全黑且不报错。[`Self::to_camera`] 在视线与
//! 地轴接近平行时依次回退到局部东向、局部北向，保证 up 始终可用。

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

/// 拖拽时视线中心允许的最大纬度（85°）。
///
/// ENU 基在极点退化，`east_north_up_rotation` 在 |lat| = 90° 会给出
/// 不稳定的局部坐标系，继续拖会让画面突然翻转。留 5° 余量。
pub const MAX_PAN_LATITUDE: f64 = 85.0 * std::f64::consts::PI / 180.0;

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
            // 60° 而不是 90°：完全垂直下视时视线与地轴接近平行，
            // 北极会正对画面、看上去像「以极点为中心」，且 heading
            // 几乎不起作用。留 30° 倾斜，更像从太空斜看地球。
            pitch: 60_f64.to_radians(),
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
    /// 设置距离并**立即钳制**到 `[min_range, max_range]`。
    ///
    /// # 为什么要这个函数而不是直接赋值 `range`
    ///
    /// 早先 `wasm::set_view` 写的是 `cam.range = range;` —— 直接赋值，
    /// **绕过了 `clamp()`**。于是 `set_view(.., 10.0)` 真的把相机放到
    /// 离地 10 米，而滚轮缩放同样的距离会被钳到 `min_range`。
    /// 两条路径行为不一致，且非法距离（负数、NaN）能直达渲染层。
    ///
    /// 实测：`?view=116.39,39.91,0,60,10` 得到 `range = 10`，
    /// 而 `min_range` 是 1000。
    pub fn set_range(&mut self, range: f64) {
        self.range = range;
        self.clamp();
    }

    /// 当前距离上下限（供 UI / 诊断读取）。
    pub fn range_limits(&self) -> (f64, f64) {
        (self.min_range, self.max_range)
    }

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

    /// 拖拽平移视线中心（弧度）：左右改经度，上下改纬度。
    ///
    /// 这是 Cesium / Google Earth 的「**旋转地球**」手感：拖动时看到的是
    /// 不同的大陆，而不是相机绕一个固定地表点公转。
    ///
    /// # 为什么早期版本不对
    ///
    /// 早期拖拽只改 `heading` / `pitch`，`center` 永远是北京；又因
    /// [`Self::to_camera`] 的 `up` 取局部天顶（北向），画面里北极一直
    /// 钉在上方，地球只是绕地轴自转——用户会觉得「一直以北极为中心，
    /// 怎么拖都看不到别的地方」。让 `center` 随拖拽移动才是正解。
    ///
    /// # 符号
    ///
    /// `delta_lon > 0`（右拖）→ 视线中心向西移；`delta_lat > 0`（下拖）
    /// → 视线中心向北移。灵敏度换算在 `earth_platform::window::pan_deltas`
    /// （按视口尺寸与相机距离变化，保证「地表跟手」）。
    pub fn pan(&mut self, delta_lon: f64, delta_lat: f64) {
        // **不在这里做 `cos(lat)` 校正。**
        //
        // `pan` 的入参按语义就是「经度差」，而左键拖动传进来的
        // `drag_deltas` 给的是「相机绕 up 轴转过的角度」——两者相等，
        // 这正是 Cesium `rotateRight` 的行为（实测经度 116°→23°）。
        //
        // 在这里再除一次 `cos(lat)` 会让量级放大近一倍（实测
        // 12000 km 拖 250 px 得到 179°，而 Cesium 是 93°）。
        let lon = if delta_lon.is_finite() {
            self.center.longitude - delta_lon
        } else {
            self.center.longitude
        };
        let lat = if delta_lat.is_finite() {
            self.center.latitude + delta_lat
        } else {
            self.center.latitude
        };
        let lat = lat.clamp(-MAX_PAN_LATITUDE, MAX_PAN_LATITUDE);
        // 用构造器完成经度归一化（[-π, π]）与纬度校验；只有 NaN 之类
        // 才会失败，此时保持原值而不是把非法状态写进相机。
        if let Ok(c) = Cartographic::from_radians(lon, lat, 0.0) {
            self.center = c;
        }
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

        // 全球视图必须看向**地心**，球才会在画面正中。
        // 若对准地表 center 点，球心会偏出画面中心约 a/range（默认约 15°，
        // 相当于四分之一屏宽），表现为「球被推到左上角」。
        let target = DVec3::ZERO;

        // 画面上方取 ECEF 北向（地轴），这是全球视图的惯例。
        // 但视线接近地轴时 Gram-Schmidt 会退化成零向量 → NaN 矩阵 → 全黑：
        // 依次回退到局部东向、局部北向，三者必有一个与视线不平行。
        let backward = (eye - target).normalize();
        let north = DVec3::Z;
        let east = enu * DVec3::X;
        let local_north = enu * DVec3::Y;
        let up = if backward.dot(north).abs() < 0.99 {
            north
        } else if backward.dot(east).abs() < 0.99 {
            east
        } else {
            local_north
        };
        Ok(Camera::with_cesium_fov(eye, target, up, width, height)?)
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

    /// **`set_range` 必须钳制到 `[min_range, max_range]`。**
    ///
    /// 早先 `wasm::set_view` 直接写 `cam.range = range`，绕过了 `clamp()`。
    /// 后果：`set_view(.., 10.0)` 真把相机放到离地 10 米，而滚轮缩放同样
    /// 的距离会被钳到 `min_range` —— **同一件事两条路径行为不一致**。
    ///
    /// 非法值（NaN / 负 / 0）还会直达渲染层，产生 NaN 矩阵。
    ///
    /// 实测：`?view=116.39,39.91,0,60,10` 得到 `range=10`，而
    /// `min_range` 是 1000。
    #[test]
    fn set_range必须钳制到上下限() {
        let mut cam = OrbitCamera::new(116.39, 39.91, 1.0e6).unwrap();
        let (lo, hi) = cam.range_limits();

        cam.set_range(10.0);
        assert_eq!(cam.range, lo, "过近的距离应钳到 min_range");

        cam.set_range(1.0e12);
        assert_eq!(cam.range, hi, "过远的距离应钳到 max_range");

        cam.set_range(-5.0);
        assert_eq!(cam.range, lo, "负距离应钳到 min_range");

        cam.set_range(f64::NAN);
        assert!(cam.range.is_finite(), "NaN 距离必须被替换成有限值");

        cam.set_range(f64::INFINITY);
        assert!(cam.range.is_finite(), "无穷距离必须被替换成有限值");

        // 合法值必须原样保留（不能钳过头）。
        cam.set_range(5.0e5);
        assert!(
            (cam.range - 5.0e5).abs() < 1.0,
            "合法距离应原样保留，实际 {}",
            cam.range
        );
    }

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
    fn 相机前方指向地心使球居中() {
        let c = OrbitCamera::beijing_overview();
        let cam = c.to_camera(&e(), 800, 600).unwrap();
        let to_geocenter = (-cam.eye).normalize();
        assert!(
            cam.forward().dot(to_geocenter) > 0.999,
            "forward 必须指向地心，球体才会居中，实际 {}",
            cam.forward().dot(to_geocenter)
        );
    }

    #[test]
    fn 极区正上方视角仍不退化() {
        // 视线几乎与地轴重合，必须走 up 回退分支，否则 Gram-Schmidt 得零向量。
        let mut c = OrbitCamera::beijing_overview();
        c.set_center_degrees(0.0, 89.0).unwrap();
        c.pitch = MAX_PITCH;
        c.clamp();
        let cam = c.to_camera(&e(), 800, 600).unwrap();
        assert!(cam.eye.is_finite());
        assert!(cam.camera_to_ecef.is_finite());
        assert!(cam.up().is_finite());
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

    #[test]
    fn 拖拽平移改变视线中心与相机位置() {
        let mut c = OrbitCamera::beijing_overview();
        let lon0 = c.center.longitude;
        let lat0 = c.center.latitude;
        let eye0 = c.eye(&e());
        c.pan(0.5, -0.2);
        assert!((c.center.longitude - lon0).abs() > 0.1, "经度应改变");
        assert!((c.center.latitude - lat0).abs() > 0.1, "纬度应改变");
        assert!(
            (c.eye(&e()) - eye0).length() > 1.0e6,
            "相机应移动到新的地表上空，而不是只绕固定点公转"
        );
    }

    #[test]
    fn 拖拽平移的符号是地球跟手() {
        let mut c = OrbitCamera::beijing_overview();
        let lon0 = c.center.longitude;
        let lat0 = c.center.latitude;
        c.pan(0.3, 0.2); // 右拖 + 下拖
        assert!(c.center.longitude < lon0, "右拖 → 视线中心向西");
        assert!(c.center.latitude > lat0, "下拖 → 视线中心向北");
    }

    #[test]
    fn 拖拽纬度被钳制且经度环绕() {
        let mut c = OrbitCamera::beijing_overview();
        for _ in 0..100 {
            c.pan(0.0, 0.1);
        }
        assert!(c.center.latitude <= MAX_PAN_LATITUDE + 1e-9);
        for _ in 0..100 {
            c.pan(0.5, 0.0);
        }
        assert!(
            c.center.longitude.abs() <= std::f64::consts::PI + 1e-9,
            "经度应始终归一化到 [-π, π]"
        );
    }

    #[test]
    fn 非有限拖拽量被忽略() {
        let mut c = OrbitCamera::beijing_overview();
        let lon0 = c.center.longitude;
        let lat0 = c.center.latitude;
        c.pan(f64::NAN, f64::INFINITY);
        assert_eq!(c.center.longitude, lon0);
        assert_eq!(c.center.latitude, lat0);
    }
}
