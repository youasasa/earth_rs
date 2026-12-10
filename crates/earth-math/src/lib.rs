//! # earth-math
//!
//! 三维地球引擎的数学内核。**这一层的正确性决定整个项目的上限**。
//!
//! # 为什么重视这一层
//!
//! 地球引擎和普通 3D 引擎的根本差别在**尺度**：世界坐标跨度 1.3e7 米，
//! 而用户关心的是 1 厘米的顶点误差。f32 在 6.4e6 处的 ULP 约 0.5 米
//! （见 [`earth_core::conventions::precision`]），所以把绝对 ECEF 坐标
//! 直接送进 GPU 顶点缓冲，地表必然抖动。
//!
//! 解决方案是 [`relative`] 模块的相机相对渲染：
//! CPU 用 f64 算完 `R·A` 与 `R·(O−C)`，只把**结果**转 f32 上传。
//! GPU 从头到尾看不到含百万米平移的矩阵。
//!
//! # 模块划分
//!
//! | 模块 | 职责 |
//! |---|---|
//! | [`ellipsoid`] | WGS84 椭球、Cartographic ↔ ECEF、ENU 框架、射线求交 |
//! | [`camera`] | 相机姿态、透视/正交、Reverse-Z 投影、屏幕空间误差 |
//! | [`bounds`] | 包围球、包围盒、视锥体、可见性判定 |
//! | [`relative`] | **相机相对渲染**：把 f64 世界变换压成 f32 眼空间矩阵 |
//!
//! # 约定
//!
//! 严格遵守 [`earth_core::conventions`]：世界右手 ECEF f64、视空间 -Z、
//! 裁剪深度 0..1、Reverse-Z、矩阵列主序。

pub mod bounds;
pub mod camera;
pub mod ellipsoid;
pub mod relative;

pub use bounds::{BoundingBox, BoundingSphere, CullingVolume, Intersect};
pub use camera::{Camera, Projection};
pub use ellipsoid::{Cartographic, Ellipsoid};
pub use relative::RelativeTransform;

use thiserror::Error;

/// 数学层错误。
///
/// 刻意保持精简：绝大多数失败都是“输入不合法”，
/// 细分过多没有诊断价值，反而让调用方写一堆无意义的 match。
#[derive(Debug, Error, Clone, PartialEq)]
pub enum MathError {
    /// 输入值不是有限数（NaN / ∞）。
    #[error("非有限数值：{what}")]
    NotFinite {
        /// 出问题的字段。
        what: &'static str,
    },

    /// 向量无法归一化（零向量或近零向量）。
    #[error("向量无法归一化：{0}")]
    NotNormalizable(&'static str),

    /// 角度或高度超出椭球反算的定义域。
    #[error("超出定义域：{what} = {value}")]
    OutOfDomain {
        /// 出问题的字段。
        what: &'static str,
        /// 实际值。
        value: f64,
    },

    /// 矩阵不可逆（奇异变换）。
    #[error("矩阵不可逆：{0}")]
    Singular(&'static str),

    /// 视口尺寸为零。
    #[error("视口尺寸为零")]
    ZeroViewport,
}

/// 判断一个 DVec3 三个分量是否全部有限。
#[inline]
pub(crate) fn vec_is_finite(v: glam::DVec3) -> bool {
    v.x.is_finite() && v.y.is_finite() && v.z.is_finite()
}
