//! 相机姿态、投影矩阵、屏幕空间误差。
//!
//! # 三个必须精确对齐的细节
//!
//! 1. **fov 定义在较宽的一侧**。CesiumJS 的 `PerspectiveFrustum.fov` 默认 60°，
//!    且当宽高比 > 1 时它作用在**水平**方向，垂直 fov 由 `2·atan(tan(fov/2)/aspect)`
//!    推出。如果按常规“fov 就是垂直 fov”实现，画面会明显偏窄。
//!    见 [`Camera::vertical_fov`]。
//!
//! 2. **Reverse-Z**。近平面 → 深度 1.0，远平面 → 0.0。这要求清屏值为 0.0、
//!    深度比较为 `Greater`。好处是远处深度精度不再被近平面“吃掉”。
//!    推导见 [`Camera::projection`]。
//!
//! 3. **视空间前方是 -Z**。相机朝向向量 `forward` 在眼空间的 z 分量恒为负。
//!
//! # 屏幕空间误差（SSE）
//!
//! 3D Tiles 的选择完全依赖它：
//!
//! ```text
//! SSE = (geometricError × viewportHeight)
//!     / (2 × tan(verticalFov / 2) × distance)
//! ```
//!
//! `distance` 用的是**相机到包围球的距离**（可能为负，表示相机在球内），
//! 因此必须 clamp 一个下限，否则会除零爆炸。

use glam::{DMat3, DVec3, Mat4};

use earth_core::conventions::ellipsoid as wgs84;

use crate::MathError;
use crate::bounds::BoundingSphere;
use crate::ellipsoid::{Cartographic, Ellipsoid};

/// 投影方式。
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Projection {
    /// 透视投影。`vertical_fov` 为**垂直**视场角（弧度）。
    Perspective {
        /// 垂直视场角，弧度。
        vertical_fov: f64,
        /// 近平面距离，米。
        near: f64,
        /// 远平面距离，米。
        far: f64,
    },
    /// 正交投影。`half_height` 为可见区域的半高，单位米。
    Orthographic {
        /// 半高，米。
        half_height: f64,
        /// 近平面。
        near: f64,
        /// 远平面。
        far: f64,
    },
}

/// 一台相机。
///
/// 用 `eye + camera_to_ecef` 表示姿态，而不是完整的视图矩阵。
/// 理由是：视图矩阵里含有 `-C`（相机位置的负数，量级 6.4e6），
/// 一旦提前乘进矩阵，后面无论怎么算都会丢精度。
/// 保持相机位置为独立的 f64 [`DVec3`]，让 [`crate::relative`] 在最后一步处理。
#[derive(Debug, Clone, Copy)]
pub struct Camera {
    /// 相机在地心坐标中的位置，米。
    pub eye: DVec3,
    /// 相机坐标系到世界坐标系的旋转：列向量为 right / up / **backward**。
    ///
    /// 即第三列是相机**后方**（+Z 眼空间方向），所以前方是它的负值。
    /// 这与 CesiumJS 内部 `_directionWC` / `_rightWC` / `_upWC` 组合结果一致。
    pub camera_to_ecef: DMat3,
    /// 投影参数。
    pub projection: Projection,
    /// 视口宽（像素）。
    pub viewport_width: u32,
    /// 视口高（像素）。
    pub viewport_height: u32,
}

impl Camera {
    /// 用 `look_at` 语义构造相机。
    ///
    /// `up` 与世界坐标的 +Z 不必严格正交，这里会自动正交化（Gram-Schmidt）。
    /// 若 `eye == target` 或 `up` 与视线平行，返回错误而不是产生 NaN 矩阵。
    pub fn look_at(
        eye: DVec3,
        target: DVec3,
        up: DVec3,
        vertical_fov: f64,
        viewport_width: u32,
        viewport_height: u32,
    ) -> Result<Self, MathError> {
        if !crate::vec_is_finite(eye) || !crate::vec_is_finite(target) {
            return Err(MathError::NotFinite { what: "eye/target" });
        }
        // 眼空间 +Z 指向相机后方
        let backward = (eye - target)
            .try_normalize()
            .ok_or(MathError::NotNormalizable("eye - target"))?;
        let right = up
            .cross(backward)
            .try_normalize()
            .ok_or(MathError::NotNormalizable("up × backward"))?;
        let true_up = backward.cross(right);

        Ok(Self {
            eye,
            camera_to_ecef: DMat3::from_cols(right, true_up, backward),
            projection: Projection::Perspective {
                vertical_fov,
                near: 0.1,
                far: 5.0e7,
            },
            viewport_width,
            viewport_height,
        })
    }

    /// 用 CesiumJS 默认 fov 语义构造透视相机。
    ///
    /// CesiumJS 的 `PerspectiveFrustum.fov`（默认 60°）在 `width >= height`
    /// 时作用于**水平**方向，因此这里先算出垂直 fov 再传入。
    pub fn with_cesium_fov(
        eye: DVec3,
        target: DVec3,
        up: DVec3,
        width: u32,
        height: u32,
    ) -> Result<Self, MathError> {
        let vfov = Self::vertical_fov_from_cesium_fov(width, height);
        Self::look_at(eye, target, up, vfov, width, height)
    }

    /// 把 CesiumJS 的 fov 语义（定义在较宽一侧）换算成垂直 fov。
    ///
    /// - `width >= height`：fov 是水平 fov → `vfov = 2·atan(tan(fov/2) / aspect)`
    /// - `width < height`：fov 就是垂直 fov → 原样返回
    pub fn vertical_fov_from_cesium_fov(width: u32, height: u32) -> f64 {
        Self::cesium_fov(width, height)
    }

    /// 内部实现：见 [`Self::vertical_fov_from_cesium_fov`]。
    pub fn cesium_fov(width: u32, height: u32) -> f64 {
        const FOV: f64 = 60.0_f64.to_radians();
        let w = width.max(1) as f64;
        let h = height.max(1) as f64;
        let aspect = w / h;
        if aspect <= 1.0 {
            FOV
        } else {
            2.0 * ((FOV * 0.5).tan() / aspect).atan()
        }
    }

    /// 视图矩阵（眼空间为参照，含 `-C` 平移）。
    ///
    /// **谨慎使用**：这个矩阵含 6.4e6 量级平移，只适合做剔除以外的
    /// 纯几何推导。真正上传给 GPU 必须走 [`crate::relative`]。
    pub fn view_matrix(&self) -> glam::DMat4 {
        let r = self.camera_to_ecef.transpose();
        let t = -(r * self.eye);
        glam::DMat4::from_cols(
            r.x_axis.extend(0.0),
            r.y_axis.extend(0.0),
            r.z_axis.extend(0.0),
            t.extend(1.0),
        )
    }

    /// 视图投影矩阵 `P · V`，f64。
    ///
    /// # 为什么要提供这个方法
    ///
    /// `V · P` 和 `P · V` 都能编译通过，但只有 `P · V` 是裁剪变换。
    /// 写反时结果不是报错，而是 `w = 0`、`ndc = inf`，最终表现为
    /// “视锥剔除把一切都剔掉了”或“画面全黑”——极难定位。
    /// 把顺序封装进方法，调用方就没有写错的机会。
    ///
    /// 仅供 CPU 侧剔除使用。**不要上传给 GPU**（含绝对值平移）。
    pub fn view_projection_matrix(&self) -> Result<glam::DMat4, MathError> {
        let p = self.projection_matrix()?;
        Ok(p.as_dmat4() * self.view_matrix())
    }

    /// 相机前方向（单位向量，世界坐标）。
    pub fn forward(&self) -> DVec3 {
        -self.camera_to_ecef.z_axis
    }

    /// 相机上方向。
    pub fn up(&self) -> DVec3 {
        self.camera_to_ecef.y_axis
    }

    /// 相机右方向。
    pub fn right(&self) -> DVec3 {
        self.camera_to_ecef.x_axis
    }

    /// 宽高比。
    pub fn aspect_ratio(&self) -> f64 {
        self.viewport_width.max(1) as f64 / self.viewport_height.max(1) as f64
    }

    /// 生成 Reverse-Z 投影矩阵（f32，可直接上传 GPU）。
    ///
    /// # Reverse-Z 推导（WebGPU 的 0..1 深度）
    ///
    /// 普通投影把 `z_eye = -near` 映射到 0、`z_eye = -far` 映射到 1。
    /// Reverse-Z 交换两者：近处 → 1，远处 → 0。
    ///
    /// 透视下深度是非线性的，绝大部分浮点精度集中在近平面附近。
    /// 把近处映射到 1.0 让精度分布对准“用户真正在看的区域”，
    /// 抖动从“米级”降到“厘米级”。
    ///
    /// 具体地（右乘约定、列主序）：
    /// - `m33 = near / (far - near)`
    /// - `m34 = 1.0`
    /// - `m43 = near * far / (far - near)`
    ///
    /// 验证：`z_eye = -near` → `z_clip/w = near·(-near)/(far-near) / 1 ...`
    /// 见下方 `反z映射符合预期` 测试。
    pub fn projection_matrix(&self) -> Result<Mat4, MathError> {
        if self.viewport_width == 0 || self.viewport_height == 0 {
            return Err(MathError::ZeroViewport);
        }
        let aspect = self.aspect_ratio();

        match self.projection {
            Projection::Perspective {
                vertical_fov,
                near,
                far,
            } => {
                // 显式正向判定，NaN 会自然被拒（理由同正交分支）
                if vertical_fov.is_nan()
                    || vertical_fov <= 0.0
                    || vertical_fov >= std::f64::consts::PI
                {
                    return Err(MathError::OutOfDomain {
                        what: "vertical_fov",
                        value: vertical_fov,
                    });
                }
                if near.is_nan() || far.is_nan() || near <= 0.0 || far <= near {
                    return Err(MathError::OutOfDomain {
                        what: "near/far",
                        value: near,
                    });
                }
                let f = 1.0 / (vertical_fov * 0.5).tan();
                // Reverse-Z：near→1, far→0（0..1 深度范围）
                //
                // 目标矩阵（列主序，from_cols_array 按列填充）。
                // 裁剪变换展开：
                //   clip.z = m22·z_eye + m32
                //   clip.w = -1·z_eye
                //   ndc_z  = clip.z / clip.w
                //
                // 所以：
                //   m[2][2] = m22  → 第 3 列第 3 个元素（索引 10）
                //   m[3][2] = m32  → 第 4 列第 3 个元素（索引 14）
                //   m[2][3] = -1   → 第 3 列第 4 个元素（索引 11）
                //
                // 注意 m32 和 -1 **不在同一列**。这是最容易放反的地方：
                // 一旦写错，ndc_z 会变成 -100 之类的值，画面被全部裁掉，
                // 而 wgpu 不会给出任何警告。
                let m22 = near / (far - near);
                let m32 = near * far / (far - near);
                Ok(Mat4::from_cols_array(&[
                    // 第 1 列 (m[0][*])
                    (f / aspect) as f32,
                    0.0,
                    0.0,
                    0.0,
                    // 第 2 列 (m[1][*])
                    0.0,
                    f as f32,
                    0.0,
                    0.0,
                    // 第 3 列 (m[2][*])：m22 在 [2][2]，-1 在 [2][3]
                    0.0,
                    0.0,
                    m22 as f32,
                    -1.0,
                    // 第 4 列 (m[3][*])：m32 在 [3][2]
                    0.0,
                    0.0,
                    m32 as f32,
                    0.0,
                ]))
            }
            Projection::Orthographic {
                half_height,
                near,
                far,
            } => {
                // 注意：不能写 `!(half_height > 0.0)` —— 当 half_height 为 NaN 时，
                // `NaN > 0.0` 是 false，取反后变成 true，于是 NaN 被当成合法值放行，
                // 最终整个投影矩阵变成 NaN，画面全黑且无从排查。
                // 这里用显式的正向比较，NaN 会自然落到 else 分支被拒绝。
                if half_height.is_nan() || half_height <= 0.0 || !half_height.is_finite() {
                    return Err(MathError::OutOfDomain {
                        what: "half_height",
                        value: half_height,
                    });
                }
                if far.is_nan() || near.is_nan() || far.is_infinite() || near < 0.0 || far <= near {
                    return Err(MathError::OutOfDomain {
                        what: "near/far",
                        value: near,
                    });
                }
                let half_width = half_height * aspect;
                // 正交 Reverse-Z：解 a·z_eye + b = ndc，满足 z_eye=-near → 1，z_eye=-far → 0
                //   -a·near + b = 1
                //   -a·far  + b = 0
                //   => a = 1/(far-near), b = far/(far-near)
                //
                // 正交下 clip.w 恒为 1（来自齐次 w 分量的 m[2][3]... 实为 m[3][3]=1），
                // 即 clip.w = 1·w_vertex。因此 a 放 m[2][2](索引10)、b 放 m[3][2](索引14)。
                let depth_scale = 1.0f64 / (far - near);
                let depth_bias = far / (far - near);
                Ok(Mat4::from_cols_array(&[
                    // 第 1 列
                    (1.0 / half_width) as f32,
                    0.0,
                    0.0,
                    0.0,
                    // 第 2 列
                    0.0,
                    (1.0 / half_height) as f32,
                    0.0,
                    0.0,
                    // 第 3 列：[0, 0, a, 0]
                    0.0,
                    0.0,
                    depth_scale as f32,
                    0.0,
                    // 第 4 列：[0, 0, b, 1]
                    0.0,
                    0.0,
                    depth_bias as f32,
                    1.0,
                ]))
            }
        }
    }

    /// 垂直视场角，仅在透视投影下有定义。
    ///
    /// 正交相机没有“视场角”概念，用 [`Option`] 显式表达，
    /// 而不是返回某个负数让调用方去猜。
    pub fn vertical_fov(&self) -> Option<f64> {
        match self.projection {
            Projection::Perspective { vertical_fov, .. } => Some(vertical_fov),
            Projection::Orthographic { .. } => None,
        }
    }

    /// 当前投影的“半高”尺度，用于屏幕空间误差统一换算。
    ///
    /// - 透视：`tan(vfov / 2)`
    /// - 正交：`half_height` 对应到眼空间在近平面上的半高比例
    fn half_height_scale(&self) -> f64 {
        match self.projection {
            Projection::Perspective { vertical_fov, .. } => (vertical_fov * 0.5).tan(),
            Projection::Orthographic { half_height, .. } => half_height.abs().max(1e-9),
        }
    }

    /// 屏幕空间误差。
    ///
    /// 3D Tiles 的 `geometricError` 表示“这块瓦片简化了多少米”。
    /// 把它投影到屏幕上得到像素数，超过 `maximumScreenSpaceError` 就该细化了。
    ///
    /// 距离取相机到球心的距离再减去半径，并 clamp 到近平面，
    /// 防止相机进入球体时出现无穷大。
    pub fn screen_space_error(&self, sphere: BoundingSphere, geometric_error: f64) -> f64 {
        let h = self.viewport_height.max(1) as f64;
        match self.projection {
            Projection::Perspective { near, .. } => {
                let dist = (sphere.center - self.eye).length() - sphere.radius;
                let dist = dist.max(near).max(1e-6);
                // SSE = err * H / (2 * tan(vfov/2) * dist)
                geometric_error * h / (2.0 * self.half_height_scale() * dist)
            }
            Projection::Orthographic { .. } => {
                // 正交下与距离无关
                geometric_error * h / (2.0 * self.half_height_scale())
            }
        }
    }

    /// 把世界坐标点变换到眼空间（右手，前方 -Z）。
    ///
    /// 先减 `eye` 再旋转，保持 f64 全程；不要先乘视图矩阵。
    pub fn to_eye_space(&self, world: DVec3) -> DVec3 {
        self.camera_to_ecef.transpose() * (world - self.eye)
    }

    /// 由屏幕像素坐标生成世界空间射线（原点, 单位方向）。
    ///
    /// 用于拾取：把鼠标位置变成打到地球的射线。
    /// `x`/`y` 为像素坐标，原点在**左上角**（与 Web 习惯一致）。
    pub fn pick_ray(&self, x: f64, y: f64) -> Option<(DVec3, DVec3)> {
        let w = self.viewport_width as f64;
        let h = self.viewport_height as f64;
        if w <= 0.0 || h <= 0.0 {
            return None;
        }
        // 归一化设备坐标 [-1, 1]，y 轴翻转
        let ndc_x = 2.0 * x / w - 1.0;
        let ndc_y = 1.0 - 2.0 * y / h;

        match self.projection {
            Projection::Perspective { vertical_fov, .. } => {
                let tan_half = (vertical_fov * 0.5).tan();
                let aspect = w / h;
                // 眼空间方向（前方为 -Z）
                let dir_eye = DVec3::new(ndc_x * tan_half * aspect, ndc_y * tan_half, -1.0);
                let dir = (self.camera_to_ecef * dir_eye).normalize();
                Some((self.eye, dir))
            }
            Projection::Orthographic { half_height, .. } => {
                let aspect = w / h;
                let half_width = half_height * aspect;
                // 正交：原点在近平面上偏移
                let offset =
                    self.camera_to_ecef * DVec3::new(ndc_x * half_width, ndc_y * half_height, 0.0);
                let origin = self.eye + offset;
                Some((origin, self.forward()))
            }
        }
    }

    /// 生成「拾取视锥」投影矩阵：让像素 `(x, y)` 成为 1×1 视口的唯一像素。
    ///
    /// # 为什么需要它
    ///
    /// CesiumJS 的 `Scene.pick` 不做全屏 ID pass，而是把视锥缩到鼠标附近
    /// 的一个像素、渲染到 1×1 的 framebuffer（`Picking.js` 的
    /// `createPickPerspective` / `getPickPerspective`）。这样顶点着色器仍
    /// 处理全部几何，但光栅化只发生在一个像素上，读回也只有 4 字节。
    ///
    /// CPU 侧等价做法：在 **clip 空间**左乘 `S · T`：
    ///
    /// ```text
    /// ndc_x = 2x/w - 1               目标点的 NDC（与 pick_ray 同口径）
    /// ndc_y = 1 - 2y/h
    /// T: clip.xy -= (ndc_x, ndc_y) · clip.w   平移（乘 w，因为是齐次坐标）
    /// S: clip.xy *= (w, h)                  一个像素宽 2/w → 放大到 2
    /// P_pick = S · T · P
    /// ```
    ///
    /// 第 4 行保持 `(0,0,0,1)`，所以 `clip.w` 与深度完全不变，
    /// Reverse-Z 的 `0..1` 深度范围与 `Greater` 比较原样可用。
    /// 缩放因子是 `(w, h)` 而不是 `(w/2, h/2)`：原 NDC 里一个像素宽
    /// `2/w`，要放大到覆盖 `[-1,1]` 的 2 个单位，倍率正是 `w`。
    ///
    /// `x`/`y` 与 [`Self::pick_ray`] **完全一致**：连续的窗口坐标，原点
    /// 在左上角，`(w/2, h/2)` 才是画面中心。若手上是整数像素索引
    /// `(px, py)`，调用方应传 `(px+0.5, py+0.5)` 取该像素中心；
    /// 不留这个半像素差，GPU ID 与射线拾取会错开一格。
    pub fn pick_projection(&self, x: f64, y: f64) -> Option<Mat4> {
        let p = self.projection_matrix().ok()?;
        let w = self.viewport_width as f64;
        let h = self.viewport_height as f64;
        if !(w > 0.0 && h > 0.0) {
            return None;
        }
        let ndc_x = 2.0 * x / w - 1.0;
        let ndc_y = 1.0 - 2.0 * y / h;
        if !ndc_x.is_finite() || !ndc_y.is_finite() {
            return None;
        }
        // 列主序：S 是 diag(w, h, 1, 1)，T 的第 4 列是 (-ndc_x, -ndc_y, 0, 1)。
        // S·T 的第 4 列因此是 (-w·ndc_x, -h·ndc_y, 0, 1)。
        let st = Mat4::from_cols_array(&[
            w as f32,
            0.0,
            0.0,
            0.0, // 第 1 列
            0.0,
            h as f32,
            0.0,
            0.0, // 第 2 列
            0.0,
            0.0,
            1.0,
            0.0, // 第 3 列
            -(w * ndc_x) as f32,
            -(h * ndc_y) as f32,
            0.0,
            1.0, // 第 4 列
        ]);
        Some(st * p)
    }

    /// 屏幕像素射线与椭球面的交点（ECEF，米）。
    ///
    /// 对标 Cesium `Camera.pickEllipsoid(windowPosition, ellipsoid)` 与
    /// `Globe.pick` 的椭球退化情形：这里**不做地形高程求交**，
    /// 只给出 WGS84 椭球面上的点，因此 `height` 恒为 0。
    /// GPU ID pass 回答「点中了哪个瓦片」，这个回答「点中的经纬度」，
    /// 两者正好形成 Cesium 的两条拾取通道。
    pub fn pick_ellipsoid(&self, ellipsoid: &Ellipsoid, x: f64, y: f64) -> Option<DVec3> {
        let (origin, direction) = self.pick_ray(x, y)?;
        let t = ellipsoid.ray_intersection(origin, direction)?;
        let p = origin + direction * t;
        if !p.is_finite() {
            return None;
        }
        Some(p)
    }

    /// 屏幕像素射线与椭球面的交点（经纬度 + 高度）。
    pub fn pick_ellipsoid_cartographic(
        &self,
        ellipsoid: &Ellipsoid,
        x: f64,
        y: f64,
    ) -> Option<Cartographic> {
        let p = self.pick_ellipsoid(ellipsoid, x, y)?;
        ellipsoid.from_cartesian(p)
    }

    /// 相机当前位置对应的地理坐标（若在地心附近则 `None`）。
    pub fn position_cartographic(
        &self,
        ellipsoid: &crate::ellipsoid::Ellipsoid,
    ) -> Option<Cartographic> {
        ellipsoid.from_cartesian(self.eye)
    }

    /// 相机的海拔高度（相对椭球面）。
    pub fn altitude(&self, ellipsoid: &crate::ellipsoid::Ellipsoid) -> Option<f64> {
        self.position_cartographic(ellipsoid).map(|c| c.height)
    }

    /// 近平面与远平面。
    pub fn near_far(&self) -> (f64, f64) {
        match self.projection {
            Projection::Perspective { near, far, .. } => (near, far),
            Projection::Orthographic { near, far, .. } => (near, far),
        }
    }
}

/// 地球半径的近似值，便于快速构造测试相机。
pub const EARTH_RADIUS_MEAN: f64 = 6_371_000.0;

/// 便捷构造：站在某地某高度，看向某地。
pub fn camera_from_cartographic(
    eye: Cartographic,
    target: Cartographic,
    width: u32,
    height: u32,
) -> Result<Camera, MathError> {
    let e = crate::ellipsoid::Ellipsoid::WGS84;
    let eye_pos = e.to_cartesian(eye);
    let target_pos = e.to_cartesian(target);
    let up = e.geodetic_surface_normal(eye);
    Camera::with_cesium_fov(eye_pos, target_pos, up, width, height)
}

/// 检查相机是否在地球椭球内部（防止相机穿地）。
pub fn camera_inside_ellipsoid(eye: DVec3) -> bool {
    let a = wgs84::SEMI_MAJOR_AXIS;
    let b = wgs84::SEMI_MINOR_AXIS;
    let v = DVec3::new(eye.x / a, eye.y / a, eye.z / b);
    v.length_squared() < 1.0
}

// Reverse-Z 的三项约定（深度方向、清屏值、比较函数）必须是成对的。
// 校验放在 earth-core 的 const 断言里，编译期就会失败，无需运行时函数。

#[cfg(test)]
mod tests {
    use super::*;

    pub(super) fn test_camera() -> Camera {
        // 赤道上空 1000km 看向赤道点
        let e = crate::ellipsoid::Ellipsoid::WGS84;
        let eye = DVec3::new(e.semi_major + 1.0e6, 0.0, 0.0);
        Camera::look_at(eye, DVec3::ZERO, DVec3::Z, 60.0_f64.to_radians(), 1280, 720).unwrap()
    }

    #[test]
    fn 视空间前方为负z() {
        let cam = test_camera();
        // 相机看向地心，地心在眼空间的 z 应为负
        let eye_space = cam.to_eye_space(DVec3::ZERO);
        assert!(eye_space.z < 0.0, "前方应为 -Z，实际 z = {}", eye_space.z);
    }

    #[test]
    fn 基向量正交且右手() {
        let cam = test_camera();
        let m = cam.camera_to_ecef;
        let r = m.x_axis;
        let u = m.y_axis;
        let b = m.z_axis;
        assert!((r.cross(u) - b).length() < 1e-12, "应为右手系且 x×y=z");
    }

    #[test]
    fn cesium_fov在宽屏下作用在水平方向() {
        // 16:9 时，垂直 fov 应小于 60°
        let vfov = Camera::vertical_fov_from_cesium_fov(1280, 720);
        assert!(vfov < 60.0_f64.to_radians());
        // 反推：tan(vfov/2) * aspect == tan(30°)
        let recovered = 2.0 * ((vfov * 0.5).tan() * (1280.0 / 720.0)).atan();
        assert!((recovered.to_degrees() - 60.0).abs() < 1e-9);
    }

    #[test]
    fn cesium_fov在竖屏下就是垂直fov() {
        let vfov = Camera::vertical_fov_from_cesium_fov(720, 1280);
        assert!((vfov.to_degrees() - 60.0).abs() < 1e-9);
    }

    #[test]
    fn 反z映射符合预期() {
        let cam = test_camera();
        let (near, far) = cam.near_far();
        let p = cam.projection_matrix().unwrap();

        // 眼空间的近平面点 (0,0,-near) → 裁剪深度应 ≈ 1.0
        let clip_near = p * glam::Vec4::new(0.0, 0.0, -near as f32, 1.0);
        let ndc_near = clip_near.z / clip_near.w;
        assert!(
            (ndc_near - 1.0).abs() < 1e-4,
            "近平面应映射到 1.0，实际 {ndc_near}"
        );

        // 远平面点 → 应 ≈ 0.0
        let clip_far = p * glam::Vec4::new(0.0, 0.0, -far as f32, 1.0);
        let ndc_far = clip_far.z / clip_far.w;
        assert!(ndc_far.abs() < 1e-3, "远平面应映射到 0.0，实际 {ndc_far}");
    }

    #[test]
    fn 反z深度随距离单调衰减且近处精度高() {
        // Reverse-Z 下 ndc ≈ near / distance：
        //   近平面处 = 1.0，越远越趋近 0。
        let cam = test_camera();
        let p = cam.projection_matrix().unwrap();
        let (near, _far) = cam.near_far();
        let depth = |z: f32| {
            let c = p * glam::Vec4::new(0.0, 0.0, z, 1.0);
            (c.z / c.w) as f64
        };

        // 近平面处应为 1.0
        let d_at_near = depth(-(near as f32));
        assert!((d_at_near - 1.0).abs() < 1e-4, "近平面 ndc = {d_at_near}");

        // 距离递增 → ndc 单调递减
        let samples: Vec<f64> = [0.1, 1.0, 10.0, 1.0e3, 1.0e5, 1.0e7]
            .iter()
            .map(|d| depth(-(*d as f32)))
            .collect();
        for w in samples.windows(2) {
            assert!(w[0] > w[1], "ndc 应随距离单调递减：{:?}", samples);
        }
        // 且都落在 [0,1]
        for v in &samples {
            assert!((0.0..=1.0).contains(v), "ndc {v} 越界");
        }
    }

    #[test]
    fn 反z在不同距离的实际分辨能力() {
        // 量化 Reverse-Z + f32 深度的真实能力边界。
        //
        // 结论（near=0.1m, far=5e7m, f32 深度）：
        // - 10 km 处：1 米高差仍可分辨
        // - 100 km 处：已接近 f32 尾数极限，无法可靠区分 1 米
        //
        // 这不是缺陷，而是 f32 深度的物理上限。若要在地月尺度上
        // 同时保住近景亚米精度，需要「分层深度」（多 pass 各自 near/far）
        // 或对数深度，那是后续优化项，不在首版范围。
        let cam = test_camera();
        let p = cam.projection_matrix().unwrap();
        let depth = |z: f64| {
            let c = p * glam::Vec4::new(0.0, 0.0, z as f32, 1.0);
            (c.z / c.w) as f64
        };

        // 10 公里处，1 米高差可分辨
        let a = depth(-10_000.0);
        let b = depth(-10_001.0);
        assert!(
            (a - b).abs() > 1e-9,
            "10km 处 1 米高差应可分辨，实际差 {:.3e}",
            (a - b).abs()
        );

        // 100 公里处已到极限：断言这里是「已不可靠」，
        // 以便将来有人改进深度方案时，这个测试会提醒他更新结论。
        let c = depth(-100_000.0);
        let d = depth(-100_001.0);
        assert!(
            (c - d).abs() < 1e-9,
            "若 100km 处已能分辨 1 米，说明深度方案升级了，应更新本条注释与断言"
        );
    }

    #[test]
    fn 零视口返回错误() {
        let mut cam = test_camera();
        cam.viewport_width = 0;
        assert!(matches!(
            cam.projection_matrix(),
            Err(MathError::ZeroViewport)
        ));
    }

    #[test]
    fn 投影矩阵元素为有限值() {
        let cam = test_camera();
        let p = cam.projection_matrix().unwrap();
        for v in p.to_cols_array() {
            assert!(v.is_finite());
        }
    }

    #[test]
    fn 射线与椭球相交于地表() {
        let e = crate::ellipsoid::Ellipsoid::WGS84;
        let eye = DVec3::new(0.0, 0.0, e.semi_major + 5.0e5);
        let cam =
            Camera::look_at(eye, DVec3::ZERO, DVec3::Y, 60.0_f64.to_radians(), 800, 600).unwrap();
        // 屏幕中心应打向地球
        let (o, d) = cam.pick_ray(400.0, 300.0).unwrap();
        let t = e.ray_intersection(o, d).expect("中心射线应命中地球");
        let hit = o + d * t;
        // 交点应在椭球面上（缩放到单位球后长度为 1）
        let v = DVec3::new(
            hit.x / e.semi_major,
            hit.y / e.semi_major,
            hit.z / e.semi_minor,
        );
        assert!((v.length() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn 屏幕四角射线方向各异() {
        let cam = test_camera();
        let corners: Vec<_> = [(0.0, 0.0), (1280.0, 0.0), (0.0, 720.0), (1280.0, 720.0)]
            .iter()
            .map(|(x, y)| cam.pick_ray(*x, *y).unwrap().1)
            .collect();
        // 四角方向两两不同
        for i in 0..4 {
            for j in (i + 1)..4 {
                assert!((corners[i] - corners[j]).length() > 1e-3);
            }
        }
    }

    #[test]
    fn sse随距离衰减() {
        let cam = test_camera();
        let e = crate::ellipsoid::Ellipsoid::WGS84;
        let near_sphere = BoundingSphere::new(DVec3::new(e.semi_major, 0.0, 0.0), 100.0);
        let far_sphere = BoundingSphere::new(DVec3::new(-e.semi_major, 0.0, 0.0), 100.0);
        let sse_near = cam.screen_space_error(near_sphere, 10.0);
        let sse_far = cam.screen_space_error(far_sphere, 10.0);
        assert!(sse_near > sse_far, "近处 SSE 应更大");
    }

    #[test]
    fn sse在相机进球时不爆炸() {
        let cam = test_camera();
        // 包围球把相机包住
        let s = BoundingSphere::new(cam.eye, 1.0e7);
        let v = cam.screen_space_error(s, 10.0);
        assert!(v.is_finite(), "SSE 应为有限值，实际 {v}");
    }

    #[test]
    fn look_at平行向量应报错() {
        let r = Camera::look_at(
            DVec3::new(0.0, 0.0, 1.0),
            DVec3::new(0.0, 0.0, 0.0),
            DVec3::new(0.0, 0.0, 1.0), // up 与视线平行
            1.0,
            800,
            600,
        );
        assert!(r.is_err());
    }

    #[test]
    fn 相机穿地检测() {
        let e = crate::ellipsoid::Ellipsoid::WGS84;
        assert!(camera_inside_ellipsoid(DVec3::ZERO));
        assert!(!camera_inside_ellipsoid(DVec3::new(
            e.semi_major * 2.0,
            0.0,
            0.0
        )));
    }

    /// 把一个眼空间点用给定投影矩阵投到 NDC。
    fn project_ndc(p: Mat4, eye: DVec3) -> (f64, f64, f64, f32) {
        let clip = p * glam::Vec4::new(eye.x as f32, eye.y as f32, eye.z as f32, 1.0);
        (
            f64::from(clip.x / clip.w),
            f64::from(clip.y / clip.w),
            f64::from(clip.z / clip.w),
            clip.w,
        )
    }

    #[test]
    fn 拾取视锥只覆盖目标像素() {
        let cam = test_camera();
        let w = f64::from(cam.viewport_width);
        let h = f64::from(cam.viewport_height);
        let p = cam.projection_matrix().unwrap();
        let eye = DVec3::new(1.0e5, 2.0e5, -2.0e7);
        let (nx, ny, nz, cw) = project_ndc(p, eye);
        assert!(nx.abs() < 1.0 && ny.abs() < 1.0, "测试点应在视锥内");

        // 由原 NDC 反算连续窗口坐标，再取所在整数像素（原点左上角）
        let fx = (nx + 1.0) * 0.5 * w;
        let fy = (1.0 - ny) * 0.5 * h;
        let x = fx.floor();
        let y = fy.floor();
        let cx = x + 0.5;
        let cy = y + 0.5;
        let pp = cam.pick_projection(cx, cy).unwrap();
        let (px, py, pz, pw) = project_ndc(pp, eye);
        assert!(px.abs() <= 1.0 + 1e-4, "目标像素内 NDC.x 越界：{px}");
        assert!(py.abs() <= 1.0 + 1e-4, "目标像素内 NDC.y 越界：{py}");
        // clip.w 与深度不变：Reverse-Z 口径保持
        assert!((pw - cw).abs() / cw.abs() < 1e-5);
        assert!((pz - nz).abs() < 1e-5, "pick 不应改变深度");

        // 目标像素中心的射线在 pick 视锥下应落在 1×1 正中心
        let (_o, d) = cam.pick_ray(cx, cy).unwrap();
        let de = cam.camera_to_ecef.transpose() * d;
        let center_eye = de / -de.z; // 归一化到眼空间 z = -1
        let (qx, qy, _, _) = project_ndc(pp, center_eye);
        assert!(
            qx.abs() < 2e-3 && qy.abs() < 2e-3,
            "像素中心应在拾取视锥正中，实际 ({qx}, {qy})"
        );

        // 相邻像素必须落在缩小后的视锥之外
        let (rx, _, _, _) = project_ndc(cam.pick_projection(cx + 1.0, cy).unwrap(), eye);
        let (_, dy, _, _) = project_ndc(cam.pick_projection(cx, cy + 1.0).unwrap(), eye);
        // 相邻像素中心相对目标中心相差 2 个 NDC 单位；再叠加测试点与
        // 像素中心最多 1 个单位的偏差，范围理论上是 [1, 3]，只需 > 1。
        assert!(rx.abs() > 1.0 + 1e-4, "右邻像素应被排除，实际 {rx}");
        assert!(dy.abs() > 1.0 + 1e-4, "下邻像素应被排除，实际 {dy}");
    }

    #[test]
    fn 拾取视锥在零视口与非有限坐标下返回none() {
        let mut cam = test_camera();
        assert!(cam.pick_projection(400.0, 300.0).is_some());
        assert!(cam.pick_projection(f64::NAN, 300.0).is_none());
        cam.viewport_width = 0;
        assert!(cam.pick_projection(400.0, 300.0).is_none());
    }

    #[test]
    fn 屏幕中心椭球拾取回到地表且高度为零() {
        let e = crate::ellipsoid::Ellipsoid::WGS84;
        let cam = test_camera();
        let (w, h) = (
            f64::from(cam.viewport_width),
            f64::from(cam.viewport_height),
        );
        let hit = cam.pick_ellipsoid(&e, w * 0.5, h * 0.5).unwrap();
        assert!((hit.x - e.semi_major).abs() < 1.0, "应命中近侧赤道点");
        assert!(hit.y.abs() < 1.0 && hit.z.abs() < 1.0);
        let c = cam
            .pick_ellipsoid_cartographic(&e, w * 0.5, h * 0.5)
            .unwrap();
        assert!(c.longitude.abs() < 1e-6);
        assert!(c.latitude.abs() < 1e-6);
        assert!(c.height.abs() < 1.0, "椭球拾取高度应为 0");
    }

    #[test]
    fn 远离地球的射线拾取返回none() {
        let e = crate::ellipsoid::Ellipsoid::WGS84;
        let cam = test_camera();
        assert!(cam.pick_ellipsoid(&e, -1.0e5, -1.0e5).is_none());
    }
}
