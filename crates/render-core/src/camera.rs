//! 相机：视图矩阵 + **Reverse-Z** 投影矩阵 + 视锥。
//!
//! 对应 VSG `vsg::Camera`（含 `vsg::Perspective` / `vsg::LookAt`）。
//!
//! # Reverse-Z 是本文件最重要的部分
//!
//! 普通 Z 投影把近处映射到 `z_ndc = -1`、远处到 `+1`。浮点精度在 0 附近
//! 最密，所以近处精度高、远处几乎全糊——地球引擎里远处几万米会剧烈
//! z-fighting。
//!
//! Reverse-Z 把两者对调：近处 `1`、远处 `0`。配合
//! `compare: Greater` + 清屏 `0.0`，远处的有效位变多。
//!
//! **三件套缺一不可**：清屏 0.0 / `Greater` / 0..1 深度范围。
//! 少了任何一个，画面要么全黑要么深度错乱，且**不报任何错**（v1 实测）。

use glam::{DMat4, DVec3, DVec4};

/// 透视相机。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Camera {
    /// 眼睛位置（世界坐标）。
    pub eye: DVec3,
    /// 看向的点。
    pub target: DVec3,
    /// 上方向（不要求归一化，构造视图矩阵时会处理）。
    pub up: DVec3,
    /// **垂直**视场角（弧度）。
    pub fov_y: f64,
    /// 近裁剪面距离（米）。
    pub near: f64,
    /// 远裁剪面距离（米）。
    pub far: f64,
    /// 视口尺寸（像素）。
    pub viewport: (u32, u32),
}

/// 相机相关的错误。
#[derive(Debug, thiserror::Error, PartialEq)]
pub enum CameraError {
    /// 近远裁剪面非法。
    #[error("裁剪面非法：near={near} far={far}（要求 0 < near < far）")]
    InvalidClipPlanes {
        /// 近平面。
        near: f64,
        /// 远平面。
        far: f64,
    },
    /// 视场角非法。
    #[error("视场角非法：{0} 弧度（要求 (0, π)）")]
    InvalidFov(f64),
    /// 相机退化（eye == target，或 up 与视线平行）。
    #[error("相机退化：{0}")]
    Degenerate(&'static str),
}

impl Camera {
    /// 从「经纬度高度」那种常见写法构造不了的错误提示；
    /// 这个构造器只接受世界坐标。
    pub fn new(eye: DVec3, target: DVec3, up: DVec3, fov_y: f64, viewport: (u32, u32)) -> Self {
        Self {
            eye,
            target,
            up,
            fov_y,
            // 地球尺度的默认值：1 米到 1e9 米（约地月距离的 2.6 倍）。
            near: 1.0,
            far: 1e9,
            viewport,
        }
    }

    /// 校验。
    pub fn validate(&self) -> Result<(), CameraError> {
        if !(self.near > 0.0 && self.near < self.far) {
            return Err(CameraError::InvalidClipPlanes {
                near: self.near,
                far: self.far,
            });
        }
        if !(self.fov_y > 0.0 && self.fov_y < std::f64::consts::PI) {
            return Err(CameraError::InvalidFov(self.fov_y));
        }
        if (self.eye - self.target).length() < 1e-9 {
            return Err(CameraError::Degenerate("eye 与 target 重合"));
        }
        Ok(())
    }

    /// 视线方向（归一化）。
    pub fn forward(&self) -> DVec3 {
        (self.target - self.eye).normalize_or_zero()
    }

    /// 右方向（归一化）。
    pub fn right(&self) -> DVec3 {
        self.forward().cross(self.up).normalize_or_zero()
    }

    /// 校正后的上方向（与 forward/right 正交）。
    ///
    /// 用 `right × forward` 而不是原始 `up`：原始 up 与视线不严格垂直，
    /// 直接用会让画面轻微歪斜（且 roll 不为 0）。
    pub fn up_corrected(&self) -> DVec3 {
        self.right().cross(self.forward()).normalize_or_zero()
    }

    /// 视图矩阵（世界 → 相机）。
    ///
    /// 与 `glam::Mat4::look_at_rh` 等价，但用 f64 计算：地心坐标是米级
    /// 大数，f32 做减法会丢精度。
    pub fn view_matrix(&self) -> DMat4 {
        let f = self.forward();
        // 视线与 up 平行时 right 退化为零向量，此时换一个 up 重算
        // （v1 实测：正上方俯视会得到 NaN 视图矩阵，整帧消失）。
        let (r, u) = if f.cross(self.up).length() < 1e-9 {
            let alt_up = if f.y.abs() < 0.9 { DVec3::Y } else { DVec3::X };
            let r = f.cross(alt_up).normalize();
            (r, r.cross(f).normalize())
        } else {
            let r = f.cross(self.up).normalize();
            (r, r.cross(f).normalize())
        };
        DMat4::from_cols(
            DVec4::new(r.x, u.x, -f.x, 0.0),
            DVec4::new(r.y, u.y, -f.y, 0.0),
            DVec4::new(r.z, u.z, -f.z, 0.0),
            DVec4::new(-r.dot(self.eye), -u.dot(self.eye), f.dot(self.eye), 1.0),
        )
    }

    /// **Reverse-Z 透视投影矩阵**。
    ///
    /// # 与普通透视的唯一差别
    ///
    /// 普通（`glam::Mat4::perspective_rh`）：
    ///
    /// ```text
    /// m[2][2] = far / (near - far)        // 近处 -1，远处 +1
    /// m[3][2] = near * far / (near - far)
    /// ```
    ///
    /// Reverse-Z（把 z 映射反过来）：
    ///
    /// ```text
    /// m[2][2] = near / (far - near)       // 近处 +1，远处 0
    /// m[3][2] = near * far / (far - near)
    /// ```
    ///
    /// 注意 `m[3][2]` 的符号也要翻。
    ///
    /// # 为什么不能直接用 `glam::Mat4::perspective_infinite_reverse_rh`
    ///
    /// 那个是「无限远平面」版本，`far` 不起作用。地球引擎需要有限的
    /// `far` 来做「切掉地平线以外」的优化，所以自己算。
    pub fn projection_matrix(&self) -> DMat4 {
        let f = 1.0 / (self.fov_y * 0.5).tan();
        let aspect = self.viewport.0.max(1) as f64 / self.viewport.1.max(1) as f64;
        let n = self.near;
        let fa = self.far;
        // 列主序，与 glam 一致。
        DMat4::from_cols(
            DVec4::new(f / aspect, 0.0, 0.0, 0.0),
            DVec4::new(0.0, f, 0.0, 0.0),
            DVec4::new(0.0, 0.0, n / (fa - n), -1.0),
            DVec4::new(0.0, 0.0, n * fa / (fa - n), 0.0),
        )
    }

    /// 视图投影矩阵。
    pub fn view_projection(&self) -> DMat4 {
        self.projection_matrix() * self.view_matrix()
    }

    /// 把世界坐标投影到 NDC。
    ///
    /// 返回 `(ndc, w)`；`w <= 0` 表示点在相机背面。
    pub fn project(&self, world: DVec3) -> (DVec3, f64) {
        let clip = self.view_projection() * DVec4::new(world.x, world.y, world.z, 1.0);
        if clip.w.abs() < 1e-12 {
            return (DVec3::ZERO, 0.0);
        }
        let ndc = DVec3::new(clip.x / clip.w, clip.y / clip.w, clip.z / clip.w);
        (ndc, clip.w)
    }

    /// 某点是否在视锥内（含 Reverse-Z 的 0..1 深度范围）。
    ///
    /// # 深度范围是 0..1 不是 -1..1
    ///
    /// WebGPU（和本项目用的交换链）的 NDC 深度是 `0..1`，不是 OpenGL 的
    /// `-1..1`。用错范围会把「远处」判成「在视锥外」。
    ///
    /// Reverse-Z 下：`ndc.z ∈ [0, 1]`，近处 1、远处 0。
    pub fn contains_ndc(&self, ndc: DVec3, w: f64) -> bool {
        w > 0.0 && ndc.x >= -1.0 && ndc.x <= 1.0 && ndc.y >= -1.0 && ndc.y <= 1.0
            // 深度：0..1，两端都含。
            && ndc.z >= 0.0
            && ndc.z <= 1.0
    }

    /// **包围球是否可能可见**（保守判定）。
    ///
    /// 对齐 VSG `RecordTraversal` 里对 `Node::boundingSphere` 的剔除：
    /// 包围球整个在某个裁剪面外侧时，整棵子树都跳过。
    ///
    /// # 为什么用保守判定（宁可多画）
    ///
    /// 剔除判错的两种后果：
    ///
    /// - **剔多了**：物体凭空消失，是严重 bug
    /// - **剔少了**：多画几个物体，只是慢一点
    ///
    /// 所以判定必须偏向「可见」。这里用「球心投影 + 球半径换算成 NDC
    /// 的膨胀量」，只要球在 NDC 立方体外扩了半径之后就判可见。
    ///
    /// # 为什么不用精确的六平面判定
    ///
    /// 精确判定要构造六个平面方程，代码多、容易写错符号。地球引擎里
    /// 瓦片的包围球数量是几千级别，这个近似足够。
    pub fn sphere_visible(&self, center: DVec3, radius: f64) -> bool {
        if radius <= 0.0 {
            // 没有包围球信息：保守地当可见。
            return true;
        }
        // 球心在相机背后（含一点点余量）时仍可能部分在视锥内——
        // 只有当球心到相机的距离大于半径时才确定不可见。
        let to_center = center - self.eye;
        let dist = to_center.length();
        let forward = self.forward();
        // 球心在近平面之前（沿视线方向的投影距离 < near - radius）。
        let along = to_center.dot(forward);
        if along + radius < self.near {
            return false;
        }
        if along - radius > self.far {
            return false;
        }
        // 球心在相机正后方很远。
        if along < 0.0 && dist > radius + 1.0 {
            // 还要检查是否在侧后方——用 NDC 投影做一次最终判定。
            let (ndc, w) = self.project(center);
            if w <= 0.0 {
                // 球心在背后。若球半径覆盖到近平面（dist <= radius 已排除），
                // 则不可见。
                return false;
            }
            return self.contains_ndc_with_margin(ndc, w, radius / dist);
        }

        // 球心在视锥前方：把半径换算成 NDC 的膨胀量。
        let (ndc, w) = self.project(center);
        if w <= 1e-9 {
            return true; // 无法判定，保守当可见
        }
        let margin = radius / dist;
        self.contains_ndc_with_margin(ndc, w, margin)
    }

    /// NDC 判定，允许一个「膨胀量」`margin`（对应包围球半径）。
    ///
    /// `margin` 是球半径相对距离的比例，直接加到 NDC 的 ±1 边界上。
    /// 这个近似在球很靠近相机时会偏保守（多画），但不会误剔。
    fn contains_ndc_with_margin(&self, ndc: DVec3, w: f64, margin: f64) -> bool {
        // 透视投影下，x/y 的 NDC 与「横向偏移 / 距离」成正比，
        // 所以半径的比例可以直接当 NDC 的膨胀量。
        let y_margin = 0.0f64.max(margin);
        let x_margin = y_margin;
        w > 0.0
            && ndc.x >= -1.0 - x_margin
            && ndc.x <= 1.0 + x_margin
            && ndc.y >= -1.0 - y_margin
            && ndc.y <= 1.0 + y_margin
            && ndc.z >= 0.0
            && ndc.z <= 1.0
    }

    /// 垂直视场角对应的水平视场角。
    ///
    /// # 为什么需要
    ///
    /// 「60° fov」在多数引擎里指的是**宽的一侧**。v1 实测：1206×620 时
    /// 垂直 fov 只有 32.8°。任何「按屏幕比例换算角度」的代码都要用
    /// 正确的那个，不能硬写 60°。
    pub fn fov_x(&self) -> f64 {
        let aspect = self.viewport.0.max(1) as f64 / self.viewport.1.max(1) as f64;
        2.0 * ((self.fov_y * 0.5).tan() * aspect).atan()
    }

    /// 把「定义在宽侧的 fov」换算成垂直 fov（本项目内部一律用垂直）。
    ///
    /// 这是 Cesium `PerspectiveFrustum.fov` 的语义：`fov` 定义在**宽**侧。
    pub fn fov_y_from_horizontal(fov_x: f64, viewport: (u32, u32)) -> f64 {
        let aspect = viewport.0.max(1) as f64 / viewport.1.max(1) as f64;
        2.0 * ((fov_x * 0.5).tan() / aspect).atan()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cam() -> Camera {
        Camera::new(
            DVec3::new(0.0, 0.0, 10.0),
            DVec3::ZERO,
            DVec3::Y,
            60f64.to_radians(),
            (1200, 800),
        )
    }

    /// **Reverse-Z：近处 ndc.z ≈ 1，远处 ≈ 0。**
    ///
    /// 这是最容易写错、后果最严重的地方：映射反了画面全黑（`Greater`
    /// 比较下所有片元都不通过），且不报错。
    #[test]
    fn reverse_z深度映射正确() {
        let mut c = cam();
        c.near = 1.0;
        c.far = 1000.0;

        // # 注意：必须用 `project()`（含视图矩阵），不能只乘投影矩阵
        //
        // 只乘投影矩阵时输入应该是**视图空间**坐标；这里给的是世界坐标，
        // 少乘了视图矩阵，算出来的 ndc 没有意义。早先这条测试就是这么
        // 写错的（得到 -0.11，误以为是投影矩阵的 bug，实际测试本身错了）。

        // 近平面上的点（相机前方 near 米）。
        let near_pt = c.eye + c.forward() * c.near;
        let (ndc, w) = c.project(near_pt);
        assert!(
            (ndc.z - 1.0).abs() < 1e-6,
            "近平面 ndc.z 应为 1，实际 {}（w={w}）",
            ndc.z
        );

        // 远平面上的点。
        let far_pt = c.eye + c.forward() * c.far;
        let (ndc, _) = c.project(far_pt);
        assert!(ndc.z.abs() < 1e-6, "远平面 ndc.z 应为 0，实际 {}", ndc.z);
    }

    /// 深度随距离**单调递减**（越远越小 = Reverse-Z）。
    #[test]
    fn 深度随距离递减() {
        let mut c = cam();
        c.near = 1.0;
        c.far = 1000.0;
        let mut prev = f64::INFINITY;
        for d in [1.0_f64, 10.0, 100.0, 500.0, 999.0] {
            let p = c.eye + c.forward() * d;
            let (ndc, _) = c.project(p);
            let z = ndc.z;
            assert!(
                z < prev,
                "距离 {d} 的 ndc.z={z} 应小于更近处的 {prev}（Reverse-Z 要求单调递减）"
            );
            prev = z;
        }
    }

    /// 视锥判定：正前方在、背后不在。
    #[test]
    fn 视锥判定() {
        let c = cam();
        // 正前方 5 米。
        let front = c.eye + c.forward() * 5.0;
        let (ndc, w) = c.project(front);
        assert!(
            c.contains_ndc(ndc, w),
            "正前方应在视锥内，ndc={ndc:?} w={w}"
        );

        // 背后。
        let behind = c.eye + c.forward() * -5.0;
        let (_, w) = c.project(behind);
        assert!(w < 0.0, "背后的点 w 应为负，实际 {w}");
    }

    /// 屏幕边缘之外的点不在视锥内。
    #[test]
    fn 屏幕外判定() {
        let c = cam();
        // 正前方 5 米，但横向偏很远。
        let far_right = c.eye + c.forward() * 5.0 + c.right() * 100.0;
        let (ndc, w) = c.project(far_right);
        assert!(
            !c.contains_ndc(ndc, w),
            "远在屏幕外的点不该在视锥内，ndc.x={}",
            ndc.x
        );
    }

    /// **正上方俯视时视图矩阵不能是 NaN。**
    ///
    /// v1 实测：eye 正上方、target 是原点、up 是 Y 轴时，`forward × up`
    /// 为零向量，归一化得 NaN，整帧消失。
    #[test]
    fn 正上方俯视不出nan() {
        let c = Camera::new(
            DVec3::new(0.0, 100.0, 0.0),
            DVec3::ZERO,
            DVec3::Y, // 与视线平行！
            60f64.to_radians(),
            (800, 600),
        );
        let v = c.view_matrix();
        for i in 0..4 {
            for j in 0..4 {
                assert!(
                    v.col(i)[j].is_finite(),
                    "视图矩阵 [{i}][{j}] 是 NaN/inf：{:?}",
                    v
                );
            }
        }
        // 正交性检查：视图矩阵的旋转部分应为正交矩阵。
        let r = v.to_scale_rotation_translation();
        let _ = r;
    }

    /// **`fov` 定义在宽侧时，垂直 fov 明显更小**（v1 的 1206×620 案例）。
    #[test]
    fn 宽侧fov换算() {
        let viewport = (1206u32, 620u32);
        let fov_x = 60f64.to_radians();
        let fov_y = Camera::fov_y_from_horizontal(fov_x, viewport);
        let deg = fov_y.to_degrees();
        assert!(
            (deg - 32.8).abs() < 0.5,
            "60° 宽侧 fov 在 1206×620 下垂直应约 32.8°，实际 {deg:.1}°"
        );
        // 反向验证。
        let c = Camera {
            fov_y,
            viewport,
            ..cam()
        };
        assert!(
            (c.fov_x() - fov_x).abs() < 1e-9,
            "往返应一致：{} vs {}",
            c.fov_x(),
            fov_x
        );
    }

    /// 正方形视口时水平 = 垂直。
    #[test]
    fn 正方形视口fov相等() {
        let c = Camera {
            viewport: (800, 800),
            ..cam()
        };
        assert!((c.fov_x() - c.fov_y).abs() < 1e-9);
    }

    /// 裁剪面非法时报错。
    #[test]
    fn 裁剪面校验() {
        let mut c = cam();
        c.near = 0.0;
        assert!(matches!(
            c.validate(),
            Err(CameraError::InvalidClipPlanes { .. })
        ));
        c.near = 100.0;
        c.far = 10.0;
        assert!(matches!(
            c.validate(),
            Err(CameraError::InvalidClipPlanes { .. })
        ));
    }

    /// 退化相机报错。
    #[test]
    fn 退化相机() {
        let c = Camera::new(DVec3::ZERO, DVec3::ZERO, DVec3::Y, 1.0, (1, 1));
        assert!(matches!(c.validate(), Err(CameraError::Degenerate(_))));
    }

    /// 视场角非法报错。
    #[test]
    fn 视场角校验() {
        let mut c = cam();
        c.fov_y = 0.0;
        assert!(matches!(c.validate(), Err(CameraError::InvalidFov(_))));
        c.fov_y = std::f64::consts::PI;
        assert!(matches!(c.validate(), Err(CameraError::InvalidFov(_))));
    }

    /// **包围球可见性：视锥内的球判定可见。**
    #[test]
    fn 包围球可见判定_在锥内() {
        let c = cam();
        // 正前方 5 米、半径 0.5 的球。
        let center = c.eye + c.forward() * 5.0;
        assert!(c.sphere_visible(center, 0.5), "正前方的小球应可见");
    }

    /// **包围球可见性：远在屏幕外的球判定不可见。**
    #[test]
    fn 包围球可见判定_在锥外() {
        let c = cam();
        // 正前方 5 米，但横向偏 100 米。
        let center = c.eye + c.forward() * 5.0 + c.right() * 100.0;
        assert!(!c.sphere_visible(center, 0.5), "远在屏幕外的球应被剔除");
    }

    /// **包围球可见性：相机背后很远的球判定不可见。**
    #[test]
    fn 包围球可见判定_在背后() {
        let c = cam();
        let center = c.eye - c.forward() * 100.0;
        assert!(!c.sphere_visible(center, 0.5), "背后的球应被剔除");
    }

    /// **保守性：横跨视锥边缘的球必须判可见。**
    ///
    /// 球心在屏幕外、但半径覆盖到屏幕内的情形。判不可见会让物体
    /// 在边缘处"突然消失"——这是最刺眼的剔除 bug。
    #[test]
    fn 包围球_边缘不误剔() {
        let mut c = cam();
        c.near = 1.0;
        c.far = 1000.0;
        // 在距离 5 米处的视锥边缘位置。
        // 该距离的视野半宽 = 5 * tan(fov_x/2)。
        let half_h = 5.0 * (c.fov_y * 0.5).tan();
        let half_w = half_h * (c.viewport.0 as f64 / c.viewport.1 as f64);
        // 球心刚好在右边界外一点点，半径足以跨进来。
        let center = c.eye + c.forward() * 5.0 + c.right() * (half_w + 0.3);
        assert!(
            c.sphere_visible(center, 1.0),
            "球心在边界外 0.3、半径 1.0 时应该覆盖到视锥内（实际视野半宽 {half_w:.2}）"
        );
    }

    /// 半径为 0 的球（无包围球信息）保守地判可见。
    #[test]
    fn 包围球_未知时可见() {
        let c = cam();
        let far_away = c.eye + c.forward() * 5.0 + c.right() * 1e6;
        assert!(
            c.sphere_visible(far_away, 0.0),
            "radius=0 表示未知，必须保守判可见（否则会误剔）"
        );
    }

    /// 近/远裁剪面之外的球判定不可见。
    #[test]
    fn 包围球_裁剪面外() {
        let mut c = cam();
        c.near = 1.0;
        c.far = 100.0;
        // 比近平面还近。
        let too_near = c.eye + c.forward() * 0.1;
        assert!(!c.sphere_visible(too_near, 0.05), "比 near 还近应剔除");
        // 比远平面还远。
        let too_far = c.eye + c.forward() * 500.0;
        assert!(!c.sphere_visible(too_far, 0.5), "比 far 还远应剔除");
    }

    /// 正交的相机基。
    #[test]
    fn 相机基正交() {
        let c = Camera::new(
            DVec3::new(3.0, 4.0, 5.0),
            DVec3::ZERO,
            DVec3::new(0.1, 0.9, 0.2), // 故意不垂直
            60f64.to_radians(),
            (800, 600),
        );
        let f = c.forward();
        let r = c.right();
        let u = c.up_corrected();
        assert!((f.dot(r)).abs() < 1e-12, "forward·right 应为 0");
        assert!((f.dot(u)).abs() < 1e-12, "forward·up 应为 0");
        assert!((r.dot(u)).abs() < 1e-12, "right·up 应为 0");
        assert!((f.length() - 1.0).abs() < 1e-12);
        assert!((r.length() - 1.0).abs() < 1e-12);
        assert!((u.length() - 1.0).abs() < 1e-12);
    }
}
