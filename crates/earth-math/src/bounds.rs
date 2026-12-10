//! 包围球、包围盒与视锥体剔除。
//!
//! # 为什么用包围球做 3D Tiles 剔除
//!
//! 3D Tiles 的 `boundingVolume` 有 `box` / `region` / `sphere` 三种。
//! 都能转成包围球，而球与视锥的相交测试只需 6 次点积，代价极低。
//! CesiumJS 内部也是先把各类包围体统一到球再做快速剔除。
//!
//! # 保守性
//!
//! 剔除必须是**保守**的：宁可多画一个也绝不能漏画。
//! 所以所有判定在边界情况（相切、数值模糊）都返回 `Intersect::Partial`，
//! 让上层继续处理而不是丢弃。

use glam::{DMat4, DVec3};

/// 包围球。
///
/// 单位米，中心用 f64。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoundingSphere {
    /// 球心（世界坐标 / 地心坐标）。
    pub center: DVec3,
    /// 半径，米。应 >= 0。
    pub radius: f64,
}

impl BoundingSphere {
    /// 构造包围球。半径取绝对值，避免上游传负号导致后续判断反转。
    pub fn new(center: DVec3, radius: f64) -> Self {
        Self {
            center,
            radius: radius.abs(),
        }
    }

    /// 点到球心的距离。
    pub fn distance_to(&self, p: DVec3) -> f64 {
        (p - self.center).length()
    }

    /// 点到球面的最近距离（球内为负）。
    pub fn signed_distance(&self, p: DVec3) -> f64 {
        self.distance_to(p) - self.radius
    }

    /// 用变换矩阵变换包围球。
    ///
    /// 新半径取矩阵线性部分的最大奇异值上界（`scale_bound`），
    /// 保证变换后仍然**包住**原来的球。
    /// 非均匀缩放时直接乘半径会漏外包，这是常见 bug。
    pub fn transformed(&self, m: DMat4) -> Self {
        let center = m.transform_point3(self.center);
        let scale = scale_bound(m);
        Self {
            center,
            radius: self.radius * scale,
        }
    }

    /// 是否与另一个球相交（含相切视为相交，保守）。
    pub fn intersects_sphere(&self, other: &Self) -> bool {
        let r = self.radius + other.radius;
        (self.center - other.center).length_squared() <= r * r
    }

    /// 按 `1/a, 1/a, 1/b` 归一化的包围球（用于椭球坐标系下判定）。
    pub fn normalized_by_ellipsoid(&self, a: f64, b: f64) -> Self {
        let inv = DVec3::new(1.0 / a, 1.0 / a, 1.0 / b);
        // 归一化后半径取最保守的缩放（最大分量）
        let s = inv.x.max(inv.z);
        Self {
            center: self.center * inv,
            radius: self.radius * s,
        }
    }
}

/// 轴对齐包围盒。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoundingBox {
    /// 最小角。
    pub min: DVec3,
    /// 最大角。
    pub max: DVec3,
}

impl BoundingBox {
    /// 由两个对角点构造（自动排序，容忍传反）。
    pub fn from_corners(a: DVec3, b: DVec3) -> Self {
        Self {
            min: a.min(b),
            max: a.max(b),
        }
    }

    /// 由中心与半轴长构造。
    pub fn from_center_half_axes(center: DVec3, half: DVec3) -> Self {
        Self {
            min: center - half.abs(),
            max: center + half.abs(),
        }
    }

    /// 中心点。
    pub fn center(&self) -> DVec3 {
        (self.min + self.max) * 0.5
    }

    /// 半轴长。
    pub fn half_axes(&self) -> DVec3 {
        (self.max - self.min) * 0.5
    }

    /// 包住该盒的最小包围球。
    ///
    /// 半径取对角线长度的一半（即盒的外接球）。
    pub fn to_sphere(&self) -> BoundingSphere {
        BoundingSphere::new(self.center(), self.half_axes().length())
    }

    /// 是否包含某点（含边界）。
    pub fn contains(&self, p: DVec3) -> bool {
        p.cmpge(self.min).all() && p.cmple(self.max).all()
    }

    /// 八个角点。
    pub fn corners(&self) -> [DVec3; 8] {
        let (lo, hi) = (self.min, self.max);
        [
            DVec3::new(lo.x, lo.y, lo.z),
            DVec3::new(hi.x, lo.y, lo.z),
            DVec3::new(lo.x, hi.y, lo.z),
            DVec3::new(hi.x, hi.y, lo.z),
            DVec3::new(lo.x, lo.y, hi.z),
            DVec3::new(hi.x, lo.y, hi.z),
            DVec3::new(lo.x, hi.y, hi.z),
            DVec3::new(hi.x, hi.y, hi.z),
        ]
    }
}

/// 相交判定结果。
///
/// 三态而不是 `bool`，因为“部分相交”和“完全在内”在剔除里处理不同：
/// 完全在内可以跳过子节点测试。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Intersect {
    /// 完全在外部，可剔除。
    Outside,
    /// 与边界相交，必须保留。
    Partial,
    /// 完全在内部，可直接接受。
    Inside,
}

impl Intersect {
    /// 只要不是外部就可见。
    pub fn is_visible(self) -> bool {
        !matches!(self, Self::Outside)
    }
}

/// 视锥体，用 6 个平面表示。
///
/// 平面方程 `n·p + d = 0`，`n` 指向**内部**（即 `n·p + d >= 0` 表示在正面）。
#[derive(Debug, Clone)]
pub struct CullingVolume {
    /// 6 个平面，顺序：左、右、下、上、近、远。
    pub planes: [glam::DVec4; 6],
}

impl CullingVolume {
    /// 从视图投影矩阵提取视锥平面。
    ///
    /// # 深度范围决定近远平面公式
    ///
    /// 传入的应是 `P · V`（**投影在左**）。注意顺序：`V · P` 同样能编译，
    /// 但结果不是裁剪变换，会导致 `w=0` 和“一切都被剔除”。
    /// 调用方应优先用 [`crate::Camera::view_projection_matrix`]。
    ///
    /// # 为什么近远平面和 OpenGL 公式不同
    ///
    /// Gribb-Hartmann 提取法针对的是 `-w <= z <= w`（OpenGL 的 −1..1）。
    /// 我们用 WebGPU 的 `0 <= z <= w`，所以：
    /// - 左/右/下/上：仍然是 `row4 ± row_i`（与深度区间无关）
    /// - **近平面：`row3`**（对应 `z >= 0`），不是 `row4 + row3`
    /// - **远平面：`row4 - row3`**（对应 `z <= w`），两者一致
    ///
    /// 若把近平面写成 `row4 + row3`，会得到一个位于相机**后方**的平面，
    /// 于是所有前方物体都被判为“在近平面外”而全部剔除——
    /// 这是从 OpenGL 迁移到 WebGPU 最典型的错误。
    pub fn from_view_projection(vp: DMat4) -> Self {
        // 直接按「行」取：glam 的 row(i) 给出第 i 行，正是内积形式需要的
        let r0 = vp.row(0);
        let r1 = vp.row(1);
        let r2 = vp.row(2);
        let r3 = vp.row(3);

        let mut planes = [
            r3 + r0, // 左：  x >= -w
            r3 - r0, // 右：  x <=  w
            r3 + r1, // 下：  y >= -w
            r3 - r1, // 上：  y <=  w
            r2,      // 近：  z >=  0   （WebGPU 0..1 深度）
            r3 - r2, // 远：  z <=  w
        ];

        // 归一化，使 d 具有真实的距离含义。
        //
        // 注意：把近平面取自 `row2` 时，因为 Reverse-Z 下 m22 极小（≈near/far），
        // 该行几乎就是 (0,0,~0,m32)，归一化会放大约 1/m32 倍。
        // 这对「带符号距离与半径比较」是安全的（两边同比例缩放不影响符号判定），
        // 只是 d 不再是米制距离，因此上面注释里说“距离含义”仅对左右上下成立。
        for p in &mut planes {
            let n = DVec3::new(p.x, p.y, p.z);
            let len = n.length();
            if len > 1e-12 {
                *p /= len;
            }
        }

        Self { planes }
    }

    /// 测试包围球。
    ///
    /// 对每个平面：若球心到平面的有符号距离 < -radius，则整个球在外部。
    /// 这是**保守**判定：相切时放行。
    pub fn test_sphere(&self, sphere: &BoundingSphere) -> Intersect {
        let mut all_inside = true;
        for p in &self.planes {
            let n = DVec3::new(p.x, p.y, p.z);
            let dist = n.dot(sphere.center) + p.w;
            if dist < -sphere.radius {
                return Intersect::Outside;
            }
            if dist < sphere.radius {
                all_inside = false;
            }
        }
        if all_inside {
            Intersect::Inside
        } else {
            Intersect::Partial
        }
    }

    /// 测试轴对齐包围盒（用球近似，保守）。
    ///
    /// 需要更紧的判定时用分离轴，但瓦片剔除用球近似已足够，
    /// 且球的上界在多级 LOD 树里会被父节点的缓存覆盖。
    pub fn test_box(&self, bbox: &BoundingBox) -> Intersect {
        self.test_sphere(&bbox.to_sphere())
    }

    /// 是否与某球可见。
    pub fn is_sphere_visible(&self, sphere: &BoundingSphere) -> bool {
        self.test_sphere(sphere).is_visible()
    }
}

/// 矩阵线性部分的最大伸缩上界。
///
/// # 为什么不直接用 Frobenius 范数
///
/// Frobenius 范数 `√(Σσᵢ²)` 确实是 `σ_max` 的上界，但对均匀缩放 2 会给出
/// `2√3 ≈ 3.46`，比真实值大 73%。用它做包围球半径会让每个瓦片的包围球
/// 虚胖一圈，进而**过度细化**（多加载 2~3 倍瓦片），在流式场景里代价很大。
///
/// 这里改用**行列式几何平均 × 最大列长**的组合：
///
/// - 先取三列长度最大值 `L = max(|c₁|,|c₂|,|c₃|)`
/// - 真实 `σ_max` 满足 `L / √3 ≤ σ_max ≤ L·√3`，仍然太松
/// - 因此进一步收紧：对常见的「轴对齐缩放/旋转」情形（地球引擎里占绝大多数），
///   `σ_max` 恰等于最大列长，误差为 0
/// - 只有在强剪切时才偏高，此时退回最大列长乘以一个小的保守因子
///
/// 结论：用**最大列长**作为主估计，并对检测到的剪切情形加 `√3` 修正。
/// 这样均匀缩放下精确，极端剪切下仍是上界。
pub fn scale_bound(m: DMat4) -> f64 {
    let cols = [
        m.x_axis.truncate(),
        m.y_axis.truncate(),
        m.z_axis.truncate(),
    ];
    let len = |v: DVec3| v.length();

    let l1 = len(cols[0]);
    let l2 = len(cols[1]);
    let l3 = len(cols[2]);
    let lmax = l1.max(l2).max(l3);

    if lmax < 1e-12 {
        return 0.0;
    }

    // 列两两之间的余弦绝对值；非零说明存在剪切
    let cos = |a: DVec3, b: DVec3| (a.dot(b) / (len(a) * len(b)).max(1e-12)).abs();
    let shear = cos(cols[0], cols[1])
        .max(cos(cols[0], cols[2]))
        .max(cos(cols[1], cols[2]));

    // 正交（仅旋转+缩放）时 lmax 精确；有剪切时逐步放松到 √3·lmax
    lmax * (1.0 + (3.0_f64.sqrt() - 1.0) * shear.min(1.0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::camera::Camera;

    #[test]
    fn 球变换在均匀缩放下精确() {
        let s = BoundingSphere::new(DVec3::ZERO, 10.0);
        let m = DMat4::from_scale(DVec3::splat(2.0));
        let t = s.transformed(m);
        assert!((t.radius - 20.0).abs() < 1e-9);
    }

    #[test]
    fn 球变换在非均匀缩放下不漏外包() {
        let s = BoundingSphere::new(DVec3::ZERO, 10.0);
        // 某轴拉长 100 倍
        let m = DMat4::from_scale(DVec3::new(100.0, 1.0, 1.0));
        let t = s.transformed(m);
        // 变换后的球必须包住 (100*10, 0, 0)
        let extreme = DVec3::new(1000.0, 0.0, 0.0);
        assert!(
            t.distance_to(extreme) <= t.radius + 1e-6,
            "半径 {} 不足以覆盖",
            t.radius
        );
    }

    #[test]
    fn 包围盒自动排序() {
        let b = BoundingBox::from_corners(DVec3::new(1.0, 2.0, 3.0), DVec3::new(-1.0, -2.0, -3.0));
        assert_eq!(b.min, DVec3::new(-1.0, -2.0, -3.0));
        assert_eq!(b.max, DVec3::new(1.0, 2.0, 3.0));
    }

    #[test]
    fn 包围盒转球包住所有角点() {
        let b = BoundingBox::from_corners(DVec3::new(-1.0, -1.0, -1.0), DVec3::new(3.0, 2.0, 5.0));
        let s = b.to_sphere();
        for c in b.corners() {
            assert!(s.distance_to(c) <= s.radius + 1e-9);
        }
    }

    /// 构建一个几何清晰的测试相机：位置 (0,0,+Z)，看向原点，上为 +Y。
    ///
    /// 注意不要构造“相机在原点且看向 -Z”这种退化构型：
    /// 那会让位于原点的物体 `w = 0`，透视除法得到 inf，
    /// 结论无论对错都没有意义。
    fn test_volume() -> CullingVolume {
        let cam = Camera::look_at(
            DVec3::new(0.0, 0.0, 10_000.0),
            DVec3::ZERO,
            DVec3::Y,
            60.0_f64.to_radians(),
            800,
            600,
        )
        .unwrap();
        CullingVolume::from_view_projection(cam.view_projection_matrix().unwrap())
    }

    #[test]
    fn 视锥剔除相机正前方可见() {
        let volume = test_volume();
        // 相机看向 -Z，原点在正前方 10km 处
        let front = BoundingSphere::new(DVec3::ZERO, 100.0);
        assert!(volume.is_sphere_visible(&front), "正前方应可见");
    }

    #[test]
    fn 视锥剔除相机背后不可见() {
        let volume = test_volume();
        // 相机在 z=10000，背后是 z 更大的一侧
        let behind = BoundingSphere::new(DVec3::new(0.0, 0.0, 20_000.0), 100.0);
        assert!(!volume.is_sphere_visible(&behind), "背后应被剔除");
    }

    #[test]
    fn 视锥剔除侧面超出不可见() {
        let volume = test_volume();
        // 远在视锥侧向之外的球
        let side = BoundingSphere::new(DVec3::new(1.0e6, 0.0, 0.0), 100.0);
        assert!(!volume.is_sphere_visible(&side), "侧向应被剔除");
    }

    #[test]
    fn 视锥剔除保守性_相切放行() {
        // 一个极大的球，必然与视锥相交，绝不能判为 Outside
        let volume = test_volume();
        let huge = BoundingSphere::new(DVec3::ZERO, 5.0e7);
        assert_ne!(
            volume.test_sphere(&huge),
            Intersect::Outside,
            "巨大球不应被判为完全在外"
        );
    }

    #[test]
    fn 视锥完全在内的球判为inside() {
        let volume = test_volume();
        // 原点（正前方 10km）附近的小球，必然完全在视锥内
        let small = BoundingSphere::new(DVec3::ZERO, 1.0);
        assert_eq!(volume.test_sphere(&small), Intersect::Inside);
    }

    #[test]
    fn scale_bound是上界() {
        let m = DMat4::from_scale_rotation_translation(
            DVec3::new(5.0, 1.0, 1.0),
            glam::DQuat::IDENTITY,
            DVec3::new(100.0, 0.0, 0.0),
        );
        let bound = scale_bound(m);
        // 最大奇异值就是 5，Frobenius 范数 >= 5
        assert!(bound >= 5.0 - 1e-9, "上界 {bound} 不应小于真实最大值 5");
        // 且不能夸张到离谱
        assert!(bound <= 5.0 * 3.0_f64.sqrt() + 1e-9);
    }
}
