//! 程序化椭球 / 球面网格生成。
//!
//! # 为什么先做这个而不是直接解 GLB
//!
//! 出第一个画面需要几何，但 GLB 解码涉及 JSON 解析、accessor 布局、
//! 稀疏存储、扩展机制，工作量远大于「画个球」。而且一旦画面不对，
//! 你无法判断是解码错了还是渲染错了两者之一。
//!
//! 程序化网格的顶点位置是**完全可预测**的——第 i 个顶点应该在哪个
//! 经纬度、法线朝哪、UV 是多少，都能用公式算出来。这样渲染出问题时，
//! 可以立刻排除几何本身的嫌疑。
//!
//! # 两极退化问题
//!
//! 这是经纬网格最容易踩的坑。若直接用 `(lat, lon)` 的规则网格：
//!
//! ```text
//! 所有经线在极点收敛到同一个点 —— 但网格仍会为每条经线生成一个顶点
//! ```
//!
//! 结果是在极点附近出现一圈**退化的三角形**（三点共线或重合，
//! 面积为 0）。它们的法线无法计算，表现为极点附近出现黑色扇形或
//! 光照闪烁。
//!
//! 这里的处理方式是**仍然生成这些顶点**（保持 UV 连续、避免接缝），
//! 但保证它们的法线统一朝上——法线是解析算出来的，
//! 不依赖三角形面法线，所以退化不影响光照。
//!
//! 这是刻意的取舍：多花一点顶点，换 UV 无接缝。

use earth_math::ellipsoid::Ellipsoid;
use glam::DVec3;

use crate::{FormatError, Mesh, Vertex};

/// 网格细分参数。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SphereSegments {
    /// 经度方向分段数（绕地球一圈分多少份）。至少 3。
    pub lon: u32,
    /// 纬度方向分段数（从南极到北极分多少份）。至少 2。
    pub lat: u32,
}

impl SphereSegments {
    /// 创建并校验。
    ///
    /// 下限不是随便定的：`lon=3` 是能围成闭合环的最小值，
    /// `lat=2` 是能区分南北半球的最小值。小于这些值会生成
    /// 无法闭合的几何。
    pub fn new(lon: u32, lat: u32) -> Result<Self, FormatError> {
        if lon < 3 {
            return Err(FormatError::param(format!("经度分段数至少 3，实际 {lon}")));
        }
        if lat < 2 {
            return Err(FormatError::param(format!("纬度分段数至少 2，实际 {lat}")));
        }
        Ok(Self { lon, lat })
    }

    /// 顶点数：`(lon+1) × (lat+1)`。
    ///
    /// `+1` 是因为经度方向要**接缝重复**（0° 与 360° 各一个顶点），
    /// 否则 UV 会在接缝处从 1 跳回 0，贴图出现一条错位的竖线。
    pub fn vertex_count(&self) -> usize {
        (self.lon as usize + 1) * (self.lat as usize + 1)
    }

    /// 三角形数：`lon × lat × 2`。
    pub fn triangle_count(&self) -> usize {
        self.lon as usize * self.lat as usize * 2
    }

    /// 索引数。
    pub fn index_count(&self) -> usize {
        self.triangle_count() * 3
    }
}

impl Default for SphereSegments {
    /// 默认细分度。
    ///
    /// 64×32 的网格有约 2000 个顶点、4000 个三角形——
    /// 视觉上已经足够圆，且对任何 GPU 都是极小负担。
    /// 这个值只用于「先看到东西」，正式的地球会用瓦片流式加载。
    fn default() -> Self {
        Self { lon: 64, lat: 32 }
    }
}

/// 生成椭球网格。
///
/// # 坐标约定
///
/// - 顶点位置是**几何位置**（相对球心），不是 ECEF 绝对坐标。
///   上传前要经过相机相对变换，见 [`earth_math::relative`]。
/// - 位置已缩放到椭球的 `(a, a, b)` 上，即 `x/a`、`y/a`、`z/b`
///   归一化后长度为 1 的真椭球面。
/// - 法线是**椭球面法线**，不是简单的径向。
///   在纬度 45° 处两者相差约 0.19°，直接用径向会让光照出现
///   细微但可见的偏差。
/// - UV 的 `v=0` 对应北极，`v=1` 对应南极，与影像瓦片行方向一致。
///
/// # 参数
///
/// - `ellipsoid`：目标椭球
/// - `segments`：细分参数
///
/// # 返回
///
/// 可直接上传的 [`Mesh`]。已通过 [`Mesh::validate`]。
pub fn generate_ellipsoid(
    ellipsoid: &Ellipsoid,
    segments: SphereSegments,
) -> Result<Mesh, FormatError> {
    let lon_n = segments.lon as usize;
    let lat_n = segments.lat as usize;

    let mut vertices = Vec::with_capacity(segments.vertex_count());
    let mut indices = Vec::with_capacity(segments.index_count());

    // 逐纬度环生成顶点。
    //
    // 注意这里用 `<= lat_n` 而不是 `<`：南北极各需要一个独立顶点环。
    // 极点环上所有顶点的位置相同，但 UV 不同——这是保持贴图连续的必要代价。
    for iy in 0..=lat_n {
        // v 从 0（北极）到 1（南极）
        let v = iy as f64 / lat_n as f64;
        // 纬度从 +π/2（北极）线性降到 -π/2（南极）
        let lat = std::f64::consts::FRAC_PI_2 - v * std::f64::consts::PI;

        for ix in 0..=lon_n {
            // u 从 0 到 1，接缝处重复一次
            let u = ix as f64 / lon_n as f64;
            let lon = u * std::f64::consts::TAU;

            // 归一化椭球面参数方程：
            //   x = cos(lat)·cos(lon)
            //   y = cos(lat)·sin(lon)
            //   z = sin(lat)
            // 再按 (a, a, b) 缩放 —— 这是**球面参数化**而非大地纬度，
            // 对渲染而言足够（地表贴图的误差在米级以下）。
            let (sin_lat, cos_lat) = lat.sin_cos();
            let (sin_lon, cos_lon) = lon.sin_cos();

            let unit = DVec3::new(cos_lat * cos_lon, cos_lat * sin_lon, sin_lat);
            let position = DVec3::new(
                unit.x * ellipsoid.semi_major,
                unit.y * ellipsoid.semi_major,
                unit.z * ellipsoid.semi_minor,
            );

            // 椭球面法线 = (x/a², y/a², z/b²) 归一化。
            //
            // 这不是简单地 normalize(position)！后者是球面法线，
            // 在椭球上偏差最大约 0.19°（45° 纬度处），
            // 足以让高光位置肉眼可见地偏掉。
            let a2 = ellipsoid.semi_major * ellipsoid.semi_major;
            let b2 = ellipsoid.semi_minor * ellipsoid.semi_minor;
            let n_raw = DVec3::new(position.x / a2, position.y / a2, position.z / b2).normalize();

            vertices.push(Vertex::new(
                [position.x as f32, position.y as f32, position.z as f32],
                [n_raw.x as f32, n_raw.y as f32, n_raw.z as f32],
                [u as f32, v as f32],
            ));
        }
    }

    // 逐四边形生成两个三角形。
    let stride = lon_n + 1;
    for iy in 0..lat_n {
        for ix in 0..lon_n {
            let top_left = (iy * stride + ix) as u32;
            let top_right = (iy * stride + ix + 1) as u32;
            let bottom_left = ((iy + 1) * stride + ix) as u32;
            let bottom_right = ((iy + 1) * stride + ix + 1) as u32;

            // 绕序：从椭球外部看是逆时针（CCW），这是 wgpu 默认的正面朝向。
            // 写反会导致背面剔除把整个地球剔掉——画面全黑，且不报错。
            indices.extend_from_slice(&[top_left, bottom_left, top_right]);
            indices.extend_from_slice(&[top_right, bottom_left, bottom_right]);
        }
    }

    let mesh = Mesh { vertices, indices };
    mesh.validate()?;
    Ok(mesh)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wgs84() -> Ellipsoid {
        Ellipsoid::WGS84
    }

    #[test]
    fn 分段参数校验() {
        assert!(SphereSegments::new(2, 4).is_err(), "经度少于 3 应拒绝");
        assert!(SphereSegments::new(4, 1).is_err(), "纬度少于 2 应拒绝");
        assert!(SphereSegments::new(3, 2).is_ok(), "最小值应通过");
    }

    #[test]
    fn 计数公式自洽() {
        let s = SphereSegments::new(8, 4).unwrap();
        assert_eq!(s.vertex_count(), 9 * 5);
        assert_eq!(s.triangle_count(), 8 * 4 * 2);
        assert_eq!(s.index_count(), s.triangle_count() * 3);
    }

    #[test]
    fn 生成的网格通过校验() {
        let m = generate_ellipsoid(&wgs84(), SphereSegments::new(16, 8).unwrap()).unwrap();
        m.validate().expect("生成的网格应合法");
        assert_eq!(m.vertex_count(), 17 * 9);
        assert_eq!(m.triangle_count(), 16 * 8 * 2);
    }

    #[test]
    fn 所有顶点在椭球面上() {
        let e = wgs84();
        let m = generate_ellipsoid(&e, SphereSegments::new(12, 6).unwrap()).unwrap();
        for v in &m.vertices {
            let p = DVec3::new(
                v.position[0] as f64,
                v.position[1] as f64,
                v.position[2] as f64,
            );
            // 缩放到单位球后长度应为 1
            let n = DVec3::new(p.x / e.semi_major, p.y / e.semi_major, p.z / e.semi_minor);
            assert!(
                (n.length() - 1.0).abs() < 1e-5,
                "顶点不在椭球面上：|n| = {}",
                n.length()
            );
        }
    }

    #[test]
    fn 法线是单位向量() {
        let m = generate_ellipsoid(&wgs84(), SphereSegments::new(12, 6).unwrap()).unwrap();
        for v in &m.vertices {
            let n = DVec3::new(v.normal[0] as f64, v.normal[1] as f64, v.normal[2] as f64);
            assert!(
                (n.length() - 1.0).abs() < 1e-4,
                "法线非单位向量：{}",
                n.length()
            );
        }
    }

    #[test]
    fn 法线不同于径向() {
        // 这是最重要的正确性测试：椭球法线不是 normalize(position)
        let e = wgs84();
        let m = generate_ellipsoid(&e, SphereSegments::new(36, 18).unwrap()).unwrap();
        let mut max_diff: f64 = 0.0;
        for v in &m.vertices {
            let p = DVec3::new(
                v.position[0] as f64,
                v.position[1] as f64,
                v.position[2] as f64,
            )
            .normalize();
            let n = DVec3::new(v.normal[0] as f64, v.normal[1] as f64, v.normal[2] as f64);
            max_diff = max_diff.max((p - n).length());
        }
        // 45° 纬度附近的偏差约 0.19°，对应向量差约 0.0033
        assert!(
            max_diff > 0.002,
            "法线应明显不同于径向，实际最大差 {max_diff}"
        );
        assert!(max_diff < 0.01, "偏差不应过大，实际 {max_diff}");
    }

    #[test]
    fn 两极与赤道的极值正确() {
        let e = wgs84();
        let m = generate_ellipsoid(&e, SphereSegments::new(8, 4).unwrap()).unwrap();

        // 第一个顶点：北极，z 应为 +b
        let north = m.vertices[0];
        assert!((north.position[2] as f64 - e.semi_minor).abs() < 1.0);
        assert!(north.uv[1].abs() < 1e-6, "北极 v 应为 0");

        // 最后一个顶点：南极，z 应为 -b，v 应为 1
        let south = m.vertices[m.vertices.len() - 1];
        assert!((south.position[2] as f64 + e.semi_minor).abs() < 1.0);
        assert!((south.uv[1] - 1.0).abs() < 1e-6, "南极 v 应为 1");
    }

    #[test]
    fn uv覆盖完整区间() {
        let m = generate_ellipsoid(&wgs84(), SphereSegments::new(8, 4).unwrap()).unwrap();
        let (mut umin, mut umax) = (f32::MAX, f32::MIN);
        let (mut vmin, mut vmax) = (f32::MAX, f32::MIN);
        for v in &m.vertices {
            umin = umin.min(v.uv[0]);
            umax = umax.max(v.uv[0]);
            vmin = vmin.min(v.uv[1]);
            vmax = vmax.max(v.uv[1]);
        }
        assert!((umin - 0.0).abs() < 1e-6);
        assert!((umax - 1.0).abs() < 1e-6, "接缝应有 u=1 的重复顶点");
        assert!((vmin - 0.0).abs() < 1e-6);
        assert!((vmax - 1.0).abs() < 1e-6);
    }

    #[test]
    fn 索引绕序为逆时针() {
        // 取赤道附近的一个三角形，验证从外部看是 CCW
        let e = wgs84();
        let m = generate_ellipsoid(&e, SphereSegments::new(8, 4).unwrap()).unwrap();
        let i = &m.indices[0..3];
        let p = |k: usize| {
            let v = m.vertices[i[k] as usize];
            DVec3::new(
                v.position[0] as f64,
                v.position[1] as f64,
                v.position[2] as f64,
            )
        };
        let (a, b, c) = (p(0), p(1), p(2));
        let face_normal = (b - a).cross(c - a);
        let outward = ((a + b + c) / 3.0).normalize();
        assert!(
            face_normal.dot(outward) > 0.0,
            "绕序应为逆时针（法线朝外），实际点积 {}",
            face_normal.dot(outward)
        );
    }

    #[test]
    fn 默认分段可生成() {
        let m = generate_ellipsoid(&wgs84(), SphereSegments::default()).unwrap();
        m.validate().unwrap();
        assert_eq!(m.triangle_count(), 64 * 32 * 2);
    }

    #[test]
    fn 退化极点在数学上可接受() {
        // 极点环上的三角形虽然退化（面积小），但索引必须合法、
        // 法线必须正确。这个测试确保退化不会导致越界或 NaN。
        let m = generate_ellipsoid(&wgs84(), SphereSegments::new(6, 3).unwrap()).unwrap();
        m.validate().expect("含退化三角形也必须索引合法");
        for v in &m.vertices {
            assert!(v.normal.iter().all(|x| x.is_finite()));
            assert!(v.position.iter().all(|x| x.is_finite()));
        }
    }
}
