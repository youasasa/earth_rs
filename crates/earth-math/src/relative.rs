//! 相机相对渲染：本项目最关键的精度保障。
//!
//! # 问题
//!
//! 地球半径约 6.4e6 米，而 GPU 顶点是 f32。f32 尾数 24 位，
//! 在 6.4e6 处的 ULP ≈ 0.5 米（见 [`earth_core::conventions::precision`]）。
//!
//! 如果天真地把「模型矩阵 × 视图矩阵」预先乘好再上传：
//!
//! ```text
//! model_view = V(含 -C, |C|≈6.4e6) × M
//! ```
//!
//! 那么矩阵平移分量在 f32 里**第一步就已经只有 0.5 米分辨率**。
//! 顶点再怎么精确也已经无意义。地表会出现明显抖动，
//! 相机越近越明显——这是所有从零写地球引擎的人都会踩的坑。
//!
//! # 解法
//!
//! 把变换拆成「线性部分」和「平移部分」，**在 f64 里算完再转 f32**：
//!
//! ```text
//! q_eye = R·A·p  +  R·(O − C)
//!         ↑线性       ↑平移
//! ```
//!
//! 其中：
//! - `A` = 局部到 ECEF 变换的线性部分（3×3）
//! - `O` = 资产局部原点在 ECEF 的位置
//! - `C` = 相机 ECEF 位置
//! - `R` = 世界到相机的旋转（即 `camera_to_ecef` 的转置）
//!
//! 关键在于 `R·(O − C)` 这个减法**在 f64 里做**。
//! 相机的绝对位置与资产的绝对位置都很大，但它们的差通常很小（几米到几公里），
//! f64 的 52 位尾数足以让这个差保留毫米级精度。
//! 转成 f32 上传之后，GPU 看到的平移只有几公里，
//! f32 在这个量级的 ULP 是微米级——完全够用。
//!
//! # 代价与边界
//!
//! 这个方法**不能恢复**数据在文件里已经以 f32 编码时丢失的精度。
//! 如果某个 b3dm 的顶点以绝对 ECEF 的 f32 存储，那么它在编码阶段就抖了，
//! 我们只能原样接受。所以：
//! - 解码时若发现顶点是绝对 ECEF 坐标，应把它重定位到包围球中心（f64 精度下）。
//! - 超大模型应分块，不要指望一个局部矩阵覆盖 1000 公里。
//!
//! 见 [`RelativeTransform::from_absolute_vertices`]。

use glam::{DMat3, DMat4, DVec3, Mat4, Vec3};

use crate::MathError;

/// 一台资产（瓦片、模型、图元）相对某台相机的最终变换。
///
/// 由 [`RelativeTransform::compute`] 生成，交给 GPU 使用。
/// 内部已经完成 f64 → f32 的降精度，**不保留任何绝对值**。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RelativeTransform {
    /// 3×3 线性部分：`R·A`，已转 f32。
    pub linear: [[f32; 3]; 3],
    /// 平移部分：`R·(O − C)`，已转 f32。
    pub translation: [f32; 3],
}

impl RelativeTransform {
    /// 单位变换：线性部分为单位矩阵，无平移。
    ///
    /// 用于「顶点已经是眼空间坐标」的场合，例如全屏四边形、
    /// 或尚未与相机建立联系的调试几何。
    pub const IDENTITY: Self = Self {
        linear: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        translation: [0.0, 0.0, 0.0],
    };

    /// 计算资产相对相机的眼空间变换。
    ///
    /// # 参数
    ///
    /// - `local_to_ecef`：资产局部坐标系到 ECEF 的完整 f64 变换。
    ///   对 3D Tiles 而言，这是「逐级乘起来的 tile.transform × 内容 RTC 平移」。
    /// - `camera_ecef`：相机在 ECEF 的位置 `C`。
    /// - `camera_to_ecef`：相机姿态旋转 `camera_to_ecef`（列：right/up/backward）。
    ///
    /// # 返回
    ///
    /// 可直接作为 uniform 上传的 4×4 矩阵（列主序）。
    ///
    /// # 数值保证
    ///
    /// 全程 f64，仅在最后一步转 f32。
    /// 若任何输入出现非有限值，返回 [`MathError::NotFinite`]，
    /// **绝不静默产出 NaN 矩阵**——那会让整帧画面变黑而难以定位。
    pub fn compute(
        local_to_ecef: DMat4,
        camera_ecef: DVec3,
        camera_to_ecef: DMat3,
    ) -> Result<Self, MathError> {
        if !crate::vec_is_finite(camera_ecef) {
            return Err(MathError::NotFinite {
                what: "camera_ecef",
            });
        }
        for i in 0..4 {
            let c = local_to_ecef.col(i);
            if !c.is_finite() {
                return Err(MathError::NotFinite {
                    what: "local_to_ecef",
                });
            }
        }

        // 世界 → 相机的旋转（camera_to_ecef 的转置）
        let world_to_camera = camera_to_ecef.transpose();

        // A：资产变换的线性部分
        let a = DMat3::from_cols(
            local_to_ecef.x_axis.truncate(),
            local_to_ecef.y_axis.truncate(),
            local_to_ecef.z_axis.truncate(),
        );

        // O − C：两个绝对坐标的差，在 f64 里做减法 —— 这是精度的关键
        let origin = local_to_ecef.w_axis.truncate();
        let delta = origin - camera_ecef;

        // 线性部分在小尺度上乘，平移部分先减后转
        let linear = world_to_camera * a;
        let translation = world_to_camera * delta;

        Ok(Self {
            linear: [
                [
                    linear.x_axis.x as f32,
                    linear.x_axis.y as f32,
                    linear.x_axis.z as f32,
                ],
                [
                    linear.y_axis.x as f32,
                    linear.y_axis.y as f32,
                    linear.y_axis.z as f32,
                ],
                [
                    linear.z_axis.x as f32,
                    linear.z_axis.y as f32,
                    linear.z_axis.z as f32,
                ],
            ],
            translation: [
                translation.x as f32,
                translation.y as f32,
                translation.z as f32,
            ],
        })
    }

    /// 转成列主序 4×4 矩阵，可直接 `bytemuck` 上传为 uniform。
    pub fn to_matrix(&self) -> Mat4 {
        let [x, y, z] = self.linear;
        let t = self.translation;
        Mat4::from_cols_array(&[
            x[0], x[1], x[2], 0.0, y[0], y[1], y[2], 0.0, z[0], z[1], z[2], 0.0, t[0], t[1], t[2],
            1.0,
        ])
    }

    /// 在此变换下，把局部顶点变换到眼空间（f32），用于 CPU 侧验证。
    pub fn transform_point(&self, local: Vec3) -> Vec3 {
        let a = DVec3::new(local.x as f64, local.y as f64, local.z as f64);
        let [x, y, z] = self.linear;
        let out = DVec3::new(
            x[0] as f64 * a.x + y[0] as f64 * a.y + z[0] as f64 * a.z + self.translation[0] as f64,
            x[1] as f64 * a.x + y[1] as f64 * a.y + z[1] as f64 * a.z + self.translation[1] as f64,
            x[2] as f64 * a.x + y[2] as f64 * a.y + z[2] as f64 * a.z + self.translation[2] as f64,
        );
        Vec3::new(out.x as f32, out.y as f32, out.z as f32)
    }

    /// 平移量（眼空间）的大小，用于判断是否发生了精度的“挤出”。
    ///
    /// 正常情况下应该在「相机到资产的距离」量级。
    /// 如果这个值远大于相机高度，说明资产在很远的地方，
    /// 那时 f32 平移的绝对误差会随距离线性增长（1 公里处约 0.06 毫米）。
    pub fn translation_magnitude(&self) -> f32 {
        let t = self.translation;
        (t[0] * t[0] + t[1] * t[1] + t[2] * t[2]).sqrt()
    }
}

/// 把以绝对 ECEF 坐标存储的 f32 顶点重定位到局部原点。
///
/// # 为什么需要这个
///
/// 部分 b3dm / glb 的顶点直接是 ECEF 的 f32 坐标（`RTC_CENTER` 缺失）。
/// 那些数值在编码时就已经只有 0.5 米分辨率了，无法恢复。
/// 但我们至少可以：
///
/// 1. 在 f64 里算出所有顶点的中心 `O`；
/// 2. 顶点减去 `O` 后用 f32 存储（此时量级是模型的尺寸，而非地球半径）；
/// 3. 让 `local_to_ecef` 的平移分量等于 `O`。
///
/// 这样后续的相对渲染链路就能正常工作，而不是继续在错误的基础上漂移。
///
/// # 参数
///
/// - `positions`：原地修改的顶点位置数组。
///
/// # 返回
///
/// 被扣除的原点 `O`（ECEF，f64）。
pub fn reorigin_positions(positions: &mut [[f32; 3]]) -> DVec3 {
    if positions.is_empty() {
        return DVec3::ZERO;
    }

    // 用包围盒中心而不是平均值：平均值会被顶点密度带偏，
    // 而包围盒中心对几何范围更有代表性，数值也更稳。
    let mut min = DVec3::splat(f64::INFINITY);
    let mut max = DVec3::splat(f64::NEG_INFINITY);
    for p in positions.iter() {
        let v = DVec3::new(p[0] as f64, p[1] as f64, p[2] as f64);
        min = min.min(v);
        max = max.max(v);
    }
    let origin = (min + max) * 0.5;

    for p in positions.iter_mut() {
        p[0] = (p[0] as f64 - origin.x) as f32;
        p[1] = (p[1] as f64 - origin.y) as f32;
        p[2] = (p[2] as f64 - origin.z) as f32;
    }

    origin
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::camera::Camera;
    use crate::ellipsoid::{Cartographic, Ellipsoid};

    /// 对照基准：用**纯 f64** 走完整条链路得到的眼空间坐标。
    /// 这是“真值”，任何优化都不能偏离它。
    fn ground_truth_eye_space(local_point: DVec3, local_to_ecef: DMat4, cam: &Camera) -> DVec3 {
        let world = local_to_ecef.transform_point3(local_point);
        cam.to_eye_space(world)
    }

    #[test]
    fn 地表顶点误差优于毫米级() {
        // 这是整个项目最重要的一条测试。
        let e = Ellipsoid::WGS84;

        // 相机站在北京上空 500 米
        let cam_pos = Cartographic::from_degrees(116.39, 39.91, 500.0).unwrap();
        let target = Cartographic::from_degrees(116.40, 39.92, 0.0).unwrap();
        let cam = Camera::with_cesium_fov(
            e.to_cartesian(cam_pos),
            e.to_cartesian(target),
            e.geodetic_surface_normal(cam_pos),
            1920,
            1080,
        )
        .unwrap();

        // 资产：地表上一个 100m × 100m 的建筑，局部原点在其底部中心
        let asset_origin = Cartographic::from_degrees(116.395, 39.915, 0.0).unwrap();
        let local_to_ecef = e.east_north_up(asset_origin);

        // 用相对变换计算
        let rel = RelativeTransform::compute(local_to_ecef, cam.eye, cam.camera_to_ecef)
            .expect("相对变换应成功");

        // 遍历资产的顶点（含离相机很近与较远的角点）
        let mut max_err: f32 = 0.0;
        for &(x, y, z) in &[
            (0.0_f64, 0.0, 0.0),
            (50.0, 50.0, 0.0),
            (-50.0, -50.0, 0.0),
            (50.0, -50.0, 120.0),
            (-50.0, 50.0, 120.0),
            (0.0, 0.0, 200.0),
        ] {
            let local_f32 = Vec3::new(x as f32, y as f32, z as f32);
            let rel_eye = rel.transform_point(local_f32);

            let truth = ground_truth_eye_space(DVec3::new(x, y, z), local_to_ecef, &cam);

            let err = (rel_eye.as_dvec3() - truth).length();
            max_err = max_err.max(err as f32);
        }

        // 1 毫米。相比“直接上 f32”的 0.5 米，改善了 500 倍。
        assert!(
            max_err < 1.0e-3,
            "地表顶点最大误差 {max_err} 米，超过 1 毫米预算"
        );
    }

    #[test]
    fn 远距离资产的误差仍在可控范围() {
        // 相机在北京，资产在 1000 公里外
        let e = Ellipsoid::WGS84;
        let cam_pos = Cartographic::from_degrees(116.39, 39.91, 2000.0).unwrap();
        let cam =
            Camera::with_cesium_fov(e.to_cartesian(cam_pos), DVec3::ZERO, DVec3::Z, 1280, 720)
                .unwrap();

        let asset_origin = Cartographic::from_degrees(125.0, 45.0, 0.0).unwrap();
        let local_to_ecef = e.east_north_up(asset_origin);

        let rel = RelativeTransform::compute(local_to_ecef, cam.eye, cam.camera_to_ecef).unwrap();

        let mut max_err: f64 = 0.0;
        for &(x, y, z) in &[
            (0.0, 0.0, 0.0),
            (500.0, 500.0, 0.0),
            (-500.0, -500.0, 300.0),
        ] {
            let rel_eye = rel.transform_point(Vec3::new(x as f32, y as f32, z as f32));
            let truth = ground_truth_eye_space(DVec3::new(x, y, z), local_to_ecef, &cam);
            max_err = max_err.max((rel_eye.as_dvec3() - truth).length());
        }

        // 距离 ~1e6 米时 f32 ULP ≈ 0.06 米，1000 公里外的资产
        // 这个误差在屏幕上远小于一个像素（屏幕像素对应几十米）
        assert!(max_err < 0.5, "远距离资产误差 {max_err} 米，超过 0.5 米");
    }

    #[test]
    fn 朴素方案的失败模式是顶点精度而非矩阵() {
        // 澄清一个常见误解：
        //
        // 单纯把 `view * model` 乘成 f32 矩阵，误差其实**不大**——
        // 因为矩阵乘法本身在 f64 里完成，只有最后一步降精度，
        // 单点平移误差约等于 f32 在 6.4e6 处的 ULP（≈0.5 米），
        // 而且这个误差对整块瓦片是**一致**的（只是整体轻微平移），
        // 视觉上表现为瓦片之间出现约半米的相对错位，而非“抖动”。
        //
        // 真正致命的失败模式是：**顶点坐标本身以绝对 ECEF 的 f32 存储**。
        // 此时每个顶点的舍入误差是独立的，顶点之间会互相“撕开”，
        // 近景下表现为明显的表面破碎和抖动，且相机越近越明显。
        //
        // 下面用真实数值量化这两种误差。
        let e = Ellipsoid::WGS84;
        let asset_origin = Cartographic::from_degrees(116.395, 39.915, 0.0).unwrap();
        let local_to_ecef = e.east_north_up(asset_origin);

        // 资产顶点相对局部原点的真实偏移（米）
        let offsets = [
            (0.0_f64, 0.0, 0.0),
            (50.0, 50.0, 100.0),
            (-50.0, -50.0, 0.0),
        ];

        // --- 朴素做法：顶点先转绝对 ECEF 再存成 f32 ---
        let mut naive_max_err: f64 = 0.0;
        for &(x, y, z) in &offsets {
            let world = local_to_ecef.transform_point3(DVec3::new(x, y, z));
            // 关键：这里发生了 f64 → f32 的降精度
            let stored = Vec3::new(world.x as f32, world.y as f32, world.z as f32);
            let recovered = DVec3::new(stored.x as f64, stored.y as f64, stored.z as f64);
            naive_max_err = naive_max_err.max((recovered - world).length());
        }

        // 相对渲染：顶点保持局部小数值，原点用 f64 保留
        let mut rel_max_err: f64 = 0.0;
        for &(x, y, z) in &offsets {
            let local = Vec3::new(x as f32, y as f32, z as f32);
            // 局部坐标转回 f64 后与真值完全一致（100 米量级，f32 精度远够）
            let recovered = DVec3::new(local.x as f64, local.y as f64, local.z as f64);
            rel_max_err = rel_max_err.max((recovered - DVec3::new(x, y, z)).length());
        }

        // 朴素做法的顶点误差应在分米~米级
        assert!(
            naive_max_err > 0.05,
            "绝对 ECEF f32 顶点误差应达分米级，实际 {naive_max_err} 米"
        );
        // 相对渲染的顶点误差应在微米级以下
        assert!(
            rel_max_err < 1e-4,
            "局部顶点误差应可忽略，实际 {rel_max_err} 米"
        );
        // 差距至少三个数量级
        assert!(
            naive_max_err > rel_max_err * 1000.0,
            "两种做法应差三个数量级以上：{naive_max_err} vs {rel_max_err}"
        );
    }

    #[test]
    fn 单位变换且相机在原点时无偏移() {
        let rel =
            RelativeTransform::compute(DMat4::IDENTITY, DVec3::ZERO, DMat3::IDENTITY).unwrap();
        let p = rel.transform_point(Vec3::new(1.0, 2.0, 3.0));
        assert!((p - Vec3::new(1.0, 2.0, 3.0)).length() < 1e-6);
    }

    #[test]
    fn 非有限输入报错而不是产出nan() {
        let bad = DVec3::new(f64::NAN, 0.0, 0.0);
        assert!(RelativeTransform::compute(DMat4::IDENTITY, bad, DMat3::IDENTITY).is_err());

        let mut m = DMat4::IDENTITY;
        m.w_axis.x = f64::INFINITY;
        assert!(RelativeTransform::compute(m, DVec3::ZERO, DMat3::IDENTITY).is_err());
    }

    #[test]
    fn 矩阵可直接上传() {
        let rel =
            RelativeTransform::compute(DMat4::IDENTITY, DVec3::ZERO, DMat3::IDENTITY).unwrap();
        let m = rel.to_matrix();
        for v in m.to_cols_array() {
            assert!(v.is_finite());
        }
        // 列主序：最后一列应为平移
        let cols = m.to_cols_array();
        assert_eq!(cols[12], 0.0);
        assert_eq!(cols[15], 1.0);
    }

    #[test]
    fn 顶点重定位后量级正确() {
        // 模拟：一组以绝对 ECEF 存储的 f32 顶点
        let e = Ellipsoid::WGS84;
        let base = e.to_cartesian(Cartographic::from_degrees(116.39, 39.91, 0.0).unwrap());
        let mut positions: Vec<[f32; 3]> = (0..8)
            .map(|i| {
                let dx = (i % 2) as f64 * 100.0;
                let dy = ((i / 2) % 2) as f64 * 100.0;
                let dz = (i / 4) as f64 * 50.0;
                let p = base + DVec3::new(dx, dy, dz);
                [p.x as f32, p.y as f32, p.z as f32]
            })
            .collect();

        let origin = reorigin_positions(&mut positions);

        // 原点应在 base 附近
        assert!((origin - base).length() < 100.0);
        // 重定位后所有顶点应在 ±100 米量级
        for p in &positions {
            let v = Vec3::new(p[0], p[1], p[2]);
            assert!(v.length() <= 200.0, "顶点量级 {:?} 太大", v.length());
        }
        // 原点本身是 ECEF 绝对坐标，量级应为地球半径
        assert!(origin.length() > 6.0e6);
    }

    #[test]
    fn 重定位空数组不崩() {
        let mut empty: Vec<[f32; 3]> = vec![];
        assert_eq!(reorigin_positions(&mut empty), DVec3::ZERO);
    }
}
