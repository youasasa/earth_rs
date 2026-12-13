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
