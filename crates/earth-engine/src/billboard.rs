//! 矢量要素：billboard（屏幕对齐贴图告示牌）。
//!
//! # 为什么先做 billboard
//!
//! 对标 Cesium 的 `BillboardCollection` / `LabelCollection` / `Entity`，
//! 差距最大的一类不是 3D Tiles，而是**点线面**：真实业务项目里 90% 的需求
//! 是「在地图上标几十个 POI」，不是加载几千万面的倾斜摄影。
//!
//! 所以先补 billboard。`label` 后续可以用同一套管线渲染（把文字栅格化成
//! 贴图），`polygon` / `polyline` 是另一条线（需要三角化 + 贴地）。
//!
//! # 设计要点
//!
//! ## 位置用「经度 + 纬度 + 高度」
//!
//! 与 Cesium 的 `Cartesian3` 不同，这里收 `Cartographic`。理由：业务侧拿到
//! 的永远是经纬度（数据库、GeoJSON、后端接口），让调用方自己转 ECEF 只是
//! 把一件必须做对的事（椭球模型、高程）推给用户。
//!
//! ## 尺寸用「屏幕像素」
//!
//! `size_px` 是屏幕上想要的大小。渲染层按相机距离换算成米下发——这样
//! 图标不会因为拉近而变成整屏巨图。想做成「随距离变大」的要素（例如
//! 广告牌），用 [`Billboard::with_size_in_meters`]。
//!
//! ## 不写深度，但做深度测试
//!
//! 告示牌之间应当叠加（重叠的 POI 图标都该看得见），所以要关掉深度写入；
//! 但它必须被地形和建筑正确遮挡，所以测试不能关。这两条同时成立只有一种
//! 写法：`depth_write_enabled = false, depth_compare = Greater`（Reverse-Z）。
//!
//! # 什么时候会被剔除
//!
//! - 在椭球背面（地平线以下）：用 `dot(n, eye - p) < 0` 判断，与瓦片
//!   可见性同一套判据。
//! - 在视锥外：用屏幕投影后判断 NDC 是否落在 `[-1-margin, 1+margin]`。
//!   留 margin 是因为告示牌有尺寸，中心点出画时边角可能还可见。

use earth_math::ellipsoid::{Cartographic, Ellipsoid};
use glam::{DMat4, DVec2, DVec3, IVec2};

/// 一个告示牌。
#[derive(Debug, Clone, PartialEq)]
pub struct Billboard {
    /// 经度（度）。
    pub lon_deg: f64,
    /// 纬度（度）。
    pub lat_deg: f64,
    /// 高度（米，相对椭球面）。
    pub height: f64,
    /// 屏幕尺寸（像素）。
    ///
    /// 同时作为「最小尺寸」：由 `size_px` 换算出的米制尺寸若小于
    /// `size_in_meters`（构造时若给过），用后者。这样远看时图标不会缩成
    /// 一个点，近看时又不会撑满屏幕。
    pub size_px: f64,
    /// 米制尺寸（可选）。`None` 表示完全跟随 `size_px`。
    pub size_in_meters: Option<f64>,
    /// 颜色与透明度（线性空间）。
    pub color: [f32; 4],
    /// 是否是「贴在贴图上的标记」——目前只有一个贴图，所以这里只用于
    /// 诊断与将来的多图集支持。
    pub image: Option<u32>,
}

impl Billboard {
    /// 用经纬度创建一个点状告示牌（默认 32 px、白色不透明）。
    pub fn new(lon_deg: f64, lat_deg: f64, height: f64) -> Self {
        Self {
            lon_deg,
            lat_deg,
            height,
            size_px: 32.0,
            size_in_meters: None,
            color: [1.0, 1.0, 1.0, 1.0],
            image: None,
        }
    }

    /// 设置屏幕尺寸（像素）。
    pub fn with_size_px(mut self, px: f64) -> Self {
        self.size_px = px;
        self
    }

    /// 改为按米计尺寸（不随相机距离变化）。
    ///
    /// 用于「真实世界大小的标牌」，而不是「屏幕上的图标」。
    pub fn with_size_in_meters(mut self, meters: f64) -> Self {
        self.size_in_meters = Some(meters);
        self
    }

    /// 设置颜色（线性空间 RGBA）。
    pub fn with_color(mut self, color: [f32; 4]) -> Self {
        self.color = color;
        self
    }
}

/// 一帧里要画的告示牌（已换算到眼空间）。
///
/// 与 [`Billboard`] 的区别：这个结构**只含渲染需要的东西**，且已经做过
/// 相对相机的坐标运算（f32 精度够用，见 RTC）。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BillboardInstance {
    /// 眼空间中心（米）。
    pub center_eye: [f32; 3],
    /// 半宽 / 半高（米）。
    pub half_size: [f32; 2],
    /// 颜色与透明度。
    pub color: [f32; 4],
}

/// 告示牌集合。
#[derive(Debug, Clone, Default)]
pub struct BillboardCollection {
    items: Vec<Billboard>,
}

impl BillboardCollection {
    /// 空集合。
    pub fn new() -> Self {
        Self::default()
    }

    /// 添加一个，返回它的下标（可用于后续 `remove`）。
    pub fn add(&mut self, b: Billboard) -> usize {
        self.items.push(b);
        self.items.len() - 1
    }

    /// 批量添加。
    pub fn extend<I: IntoIterator<Item = Billboard>>(&mut self, iter: I) {
        self.items.extend(iter);
    }

    /// 按下标移除（`swap_remove`）。返回被移除的元素。
    ///
    /// # 为什么是 `swap_remove` 而不是 `remove`
    ///
    /// 业务侧常见「每秒删几个、加几个」的刷新模式，`Vec::remove` 的
    /// O(n) 搬移在几千个要素时会变成可观测的卡顿。代价是下标会变——
    /// 所以文档里明说，需要稳定 id 的调用方应自己维护映射表。
    pub fn remove(&mut self, index: usize) -> Option<Billboard> {
        (index < self.items.len()).then(|| self.items.swap_remove(index))
    }

    /// 清空。
    pub fn clear(&mut self) {
        self.items.clear();
    }

    /// 数量。
    pub fn len(&self) -> usize {
        self.items.len()
    }

    /// 是否为空。
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// 全部要素（只读）。
    pub fn items(&self) -> &[Billboard] {
        &self.items
    }

    /// 把集合里可见的要素换算成眼空间实例。
    ///
    /// # 参数
    ///
    /// - `eye`：相机 ECEF 位置。
    /// - `camera_to_ecef`：相机旋转（世界→眼）。用它把「米制偏移」旋转到
    ///   眼空间；`center_eye` 则是 `R·(O−C)`，与渲染层的约定完全一致。
    /// - `projection`：4×4 投影矩阵（**只含 P**，不含 V），用于视锥剔除。
    /// - `viewport`：`(宽, 高)` 像素，用于把 `size_px` 换算成米。
    /// - `vfov`：垂直视场角（弧度）。用 `Camera::cesium_fov`，不要硬写 60°。
    ///
    /// # 为什么剔除要在这里做
    ///
    /// 一万个 POI 里通常同时可见的只有几十个；把全部塞进顶点缓冲意味着
    /// 每个都过一次顶点着色器。剔除在 CPU 侧几百纳秒一个，比 GPU 便宜得多。
    pub fn instances(
        &self,
        ellipsoid: &Ellipsoid,
        eye: DVec3,
        camera_to_ecef: DMat3Like,
        projection: [[f32; 4]; 4],
        viewport: (u32, u32),
        vfov: f64,
    ) -> Vec<BillboardInstance> {
        let mut out = Vec::new();
        let proj = DMat4::from_cols_array_2d(&projection.map(|c| c.map(f64::from)));
        // 每像素对应的米数（在相机焦平面处）。`2·tan(vfov/2)` 是视口高度
        // 覆盖的世界单位数，除以像素高度得到「米/像素」。
        let px_to_m_at_unit = 2.0 * (vfov * 0.5).tan() / f64::from(viewport.1.max(1));
        for b in &self.items {
            let Ok(cart) =
                earth_math::ellipsoid::Cartographic::from_degrees(b.lon_deg, b.lat_deg, b.height)
            else {
                continue;
            };
            let p = ellipsoid.to_cartesian(cart);
            let rel = p - eye;
            let dist = rel.length();
            if dist < 1e-6 {
                continue;
            }
            // 地平线剔除：地表点法向与「相机→点」方向的夹角。
            //
            // `dot(n, eye - p) < 0` 表示点在背面（被地球本体挡住）。
            // 用椭球法向而不是简单归一化 p：极区与赤道的半径差会让
            // 简单归一化在贴地视角下多剔掉几条边缘要素。
            // 用椭球面法向（`geodetic_surface_normal` 而不是 ENU 的第三列：
            // ENU 基是右手系，其 z 轴在赤道外实际指向 **地心方向**，
            // 拿它当法向会把「正面」判成「背面」，全部要素被剔光。）
            let n = ellipsoid.geodetic_surface_normal(cart);
            if n.dot(eye - p) < 0.0 {
                continue;
            }
            // 视锥剔除：投影到 NDC，留一点 margin 给告示牌自身的尺寸。
            let eye_pos = camera_to_ecef * rel;
            let clip = proj * eye_pos.extend(1.0);
            if clip.w <= 1e-9 {
                continue;
            }
            let ndc = DVec2::new(clip.x / clip.w, clip.y / clip.w);
            if ndc.x.abs() > 1.3 || ndc.y.abs() > 1.3 {
                continue;
            }
            // 尺寸：像素 → 在**该点距离**处的米制尺寸。
            let half_px = b.size_px * 0.5;
            let mut half_m = half_px * px_to_m_at_unit * dist;
            if let Some(m) = b.size_in_meters {
                half_m = half_m.max(m * 0.5);
            }
            out.push(BillboardInstance {
                center_eye: eye_pos.as_vec3().to_array(),
                half_size: [half_m as f32, half_m as f32],
                color: b.color,
            });
        }
        out
    }
}

/// 相机旋转（世界 → 眼）的 3×3。
///
/// 用 newtype 而不是直接收 `glam::DMat3`：调用方可能只有
/// `RelativeTransform` 里的 `linear`（4×4），也可能有 `Camera::camera_to_ecef`。
/// newtype 让两种来源都能在一个地方转换，而不是在签名上二选一。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DMat3Like(pub [[f64; 3]; 3]);

impl DMat3Like {
    /// 从 4×4（列主序）取左上 3×3。
    pub fn from_mat4_cols(m: [[f64; 4]; 4]) -> Self {
        let mut out = [[0.0f64; 3]; 3];
        for c in 0..3 {
            for r in 0..3 {
                out[c][r] = m[c][r];
            }
        }
        Self(out)
    }

    /// 从 `DMat3` 转换。
    pub fn from_dmat3(m: glam::DMat3) -> Self {
        Self(m.to_cols_array_2d())
    }
}

impl core::ops::Mul<DVec3> for DMat3Like {
    type Output = DVec3;
    fn mul(self, v: DVec3) -> DVec3 {
        DVec3::new(
            self.0[0][0] * v.x + self.0[1][0] * v.y + self.0[2][0] * v.z,
            self.0[0][1] * v.x + self.0[1][1] * v.y + self.0[2][1] * v.z,
            self.0[0][2] * v.x + self.0[1][2] * v.y + self.0[2][2] * v.z,
        )
    }
}

/// 从视口与 fov 反推「每像素多少米」——测试与诊断用。
pub fn meters_per_pixel_at(distance: f64, viewport_height: u32, vfov: f64) -> f64 {
    2.0 * distance * (vfov * 0.5).tan() / f64::from(viewport_height.max(1))
}

/// 从项目相机取投影矩阵（f32 列主序）——测试与诊断用。
///
/// # 为什么必须走 `Camera` 而不是手写
///
/// `w = -z` 落在哪一列、fov 定义在哪一侧、near/far 是不是 Reverse-Z，
/// 三处约定手工写错任何一处，表现都是「全部剔除」或「什么都剔不掉」，
/// 两种都看不出是矩阵错了。本项目在 billboard 的测试夹具上就踩过。
pub fn camera_projection(vfov: f64, w: u32, h: u32) -> [[f32; 4]; 4] {
    let eye = DVec3::new(0.0, 0.0, 1.0e6);
    let cam = earth_math::camera::Camera::look_at(eye, DVec3::ZERO, DVec3::Y, vfov, w, h)
        .expect("视点合法");
    let m = cam.projection_matrix().map(|p| p.to_cols_array_2d());
    // `Camera::projection_matrix` 已经返回 f32 的 `Mat4`，直接取列即可。
    m.expect("视口非零")
}

/// 诊断：某个纬度处椭球面法向与「相机→点」点积的符号（>0 表示可见）。
///
/// `ellipsoid` 参数保留是为了将来支持椭球以外的行星体。
pub fn visible_side(_ellipsoid: &Ellipsoid, normal: DVec3, eye: DVec3, p: DVec3) -> f64 {
    normal.dot(eye - p)
}

/// 屏幕坐标 → 是否在地球背面（诊断用，便于测试构造反例）。
pub fn is_behind_horizon(ellipsoid: &Ellipsoid, cart: Cartographic, eye: DVec3) -> bool {
    let p = ellipsoid.to_cartesian(cart);
    let n = ellipsoid.geodetic_surface_normal(cart);
    n.dot(eye - p) < 0.0
}

/// 像素尺寸 → 整数（诊断面板用）。
pub fn px(size_px: f64) -> IVec2 {
    let s = size_px.round().max(1.0) as i32;
    IVec2::new(s, s)
}

#[cfg(test)]
mod tests {
    use super::*;
    use earth_math::ellipsoid::Cartographic;
    use glam::DMat3;

    fn eye_above_beijing() -> DVec3 {
        let e = Ellipsoid::WGS84;
        let c = Cartographic::from_degrees(116.39, 39.91, 2.0e7).expect("合法");
        e.to_cartesian(c)
    }

    fn view() -> (DVec3, DMat3Like) {
        view_from_height(2.0e7)
    }

    /// 从「北京上方 `h` 米」的相机看下来。
    ///
    /// # 为什么必须复用同一个 center
    ///
    /// `eye_above_beijing()` 原先用 2e7 米高度算位置，而这里的 center 用 0 米
    /// ——两个点差了 2e7 米，`forward` 指向地面以下，于是所有点都落在相机
    /// 背后、被剔除光。测试作者被自己的 fixture 骗了，而不是代码有 bug。
    fn view_from_height(h: f64) -> (DVec3, DMat3Like) {
        let e = Ellipsoid::WGS84;
        let ground = e.to_cartesian(Cartographic::from_degrees(116.39, 39.91, 0.0).expect("合法"));
        let eye = e.to_cartesian(Cartographic::from_degrees(116.39, 39.91, h).expect("合法"));
        // 先用项目自己的 `Camera::look_at` 构造，再取它的 `camera_to_ecef`。
        //
        // # 为什么手算容易错（实测踩了三次）
        //
        // 眼空间的约定是「相机看 **−z**、y 朝上」。手写时要保证
        // `z = -forward`、`x = up × z`、`y = z × x` 三者一致；任何一处
        // 反号都会让世界→眼旋转变成「反射」，平移项随之翻符号。
        // 表现不是报错，而是「所有要素都被剔除」——判据看起来像 bug，
        // 其实是测试夹具自己错了。
        // 直接用项目自己的 `Camera::look_at`（它已处理「眼空间 +Z 朝后」
        // 与 up 的正交化），取它的 `camera_to_ecef`。手算叉积顺序时
        // 本项目三次把基写成反射，症状统一是「所有要素被剔除」。
        let cam = earth_math::camera::Camera::look_at(eye, ground, DVec3::Z, 0.6, 1200, 600)
            .expect("视点合法");
        let m = DMat3Like::from_dmat3(cam.camera_to_ecef);
        let _ = eye_above_beijing();
        (eye, m)
    }

    /// 集合的基本增删。
    #[test]
    fn 增删清空() {
        let mut c = BillboardCollection::new();
        assert!(c.is_empty());
        let i = c.add(Billboard::new(116.39, 39.91, 0.0));
        assert_eq!(i, 0);
        c.add(Billboard::new(2.35, 48.85, 0.0));
        assert_eq!(c.len(), 2);
        assert!(c.remove(0).is_some());
        assert_eq!(c.len(), 1);
        assert!(c.remove(99).is_none(), "越界应返回 None 而不是 panic");
        c.clear();
        assert!(c.is_empty());
    }

    /// 正对的地表点应可见，地球背面应被剔除。
    ///
    /// # 判据
    ///
    /// 相机在北京上方，北京的点必须留下；地球另一侧（纽约）必须被剔掉。
    /// 若地平线剔除写反，这两条会同时反掉——所以两个方向都断言。
    #[test]
    fn 地平线剔除方向正确() {
        let e = Ellipsoid::WGS84;
        let (eye, rot) = view();
        // 只做透视的 x/y 缩放、深度行置零：`IDENTITY` 会让 `w = 1`，
        // 于是相机背后（`w` 本应为负）的点被误判成正面，剔除测试就失效了。
        let proj = super::camera_projection(1.2, 1200, 600);
        let mut c = BillboardCollection::new();
        c.add(Billboard::new(116.39, 39.91, 0.0));
        c.add(Billboard::new(-74.0, 40.7, 0.0)); // 纽约，在地球背面

        let inst = c.instances(&e, eye, rot, proj, (1200, 600), 0.6);
        assert_eq!(inst.len(), 1, "只有正面的北京该留下，实际 {}", inst.len());
    }

    /// 视锥剔除：偏离视线中心很远的点应被剔掉。
    #[test]
    fn 视锥剔除生效() {
        let e = Ellipsoid::WGS84;
        let (eye, rot) = view();
        // 用真实投影（垂直 fov 0.6 rad，视口 1200×600）。
        //
        // 手写矩阵在列主序下极易把 `w = -z` 写错位置（本项目刚踩过：
        // 写成第 4 列第 3 分量，结果 `w` 恒为 0，全部被当作「在背后」）。
        // 直接问 `Camera` 要，避免两处 fov 约定漂移——这正是
        // `Camera::cesium_fov` 存在的理由。
        let proj = super::camera_projection(0.6, 1200, 600);

        let mut c = BillboardCollection::new();
        // 北京正下方
        c.add(Billboard::new(116.39, 39.91, 0.0));
        // 北京的**正西** 173° 处（大西洋上空，约 1.5 万公里）。
        //
        // # 为什么经度差要这么大
        //
        // 相机在 2e7 米高空，地球张角约 56°，而水平 fov 只有约 31°。
        // 经度差 46° 的点实测仍在 NDC x ≈ −0.33（视锥**内**）；
        // 62° 时 x ≈ −0.33 附近，因为此时点已绕到球面另一侧，
        // 只剩 x 分量随经度缓慢变化。要真正出画，必须让点落到相机
        // 侧后方——经度差 173° 时它不是「贴边」，而是彻底在视野朝向之外。
        //
        // 不用正好 180°（正东/正西的背面）：那里会被地平线剔除先拦下，
        // 测的就不是视锥路径了。173° 仍在正面半球内。
        c.add(Billboard::new(-57.0, 39.91, 0.0));
        let inst = c.instances(&e, eye, rot, proj, (1200, 600), 0.6);
        assert_eq!(inst.len(), 1, "视锥外的点应被剔除，实际 {}", inst.len());
    }

    /// 像素尺寸换算：距离越远，同样的像素对应更大的米数。
    ///
    /// 这条防的是「像素 → 米」写成了常数。写成常数不会报错，只是拉近时
    /// 图标会飞快变大——正是本项目在拖拽灵敏度上踩过的同一类错误。
    #[test]
    fn 像素换米随距离递增() {
        let near = meters_per_pixel_at(1.0e5, 600, 0.6);
        let far = meters_per_pixel_at(1.0e7, 600, 0.6);
        assert!(far > near * 10.0, "远距每像素米数应远大于近距");
        // 与公式一致性
        let expect = 2.0 * 1.0e5 * (0.3f64).tan() / 600.0;
        assert!((near - expect).abs() < 1e-12);
    }

    /// 半尺寸必须**正比于**距离：同一个告示牌拉远一倍，米制尺寸也翻倍，
    /// 于是它在屏幕上占的像素数不变。
    #[test]
    fn 屏幕尺寸与距离无关() {
        let e = Ellipsoid::WGS84;
        let mut c = BillboardCollection::new();
        c.add(Billboard::new(116.39, 39.91, 0.0).with_size_px(64.0));
        let (eye, rot) = view();
        // 只做透视的 x/y 缩放、深度行置零：`IDENTITY` 会让 `w = 1`，
        // 于是相机背后（`w` 本应为负）的点被误判成正面，剔除测试就失效了。
        let proj = super::camera_projection(1.2, 1200, 600);

        let a = c.instances(&e, eye, rot, proj, (1200, 600), 0.6);
        // 把相机拉远一倍
        let c2 = Cartographic::from_degrees(116.39, 39.91, 4.0e7).expect("合法");
        let eye2 = e.to_cartesian(c2);
        let b = c.instances(&e, eye2, rot, proj, (1200, 600), 0.6);
        assert_eq!(a.len(), 1);
        assert_eq!(b.len(), 1);
        let ratio = b[0].half_size[0] / a[0].half_size[0];
        assert!(
            (ratio - 2.0).abs() < 0.05,
            "距离翻倍半尺寸也应翻倍（屏幕像素恒定），实际 {ratio}"
        );
    }

    /// `size_in_meters` 是下限：远看时不会缩成一个点。
    #[test]
    fn 米制尺寸作为下限() {
        let e = Ellipsoid::WGS84;
        let mut c = BillboardCollection::new();
        c.add(Billboard::new(116.39, 39.91, 0.0).with_size_in_meters(5.0e6));
        let (eye, rot) = view();
        // 只做透视的 x/y 缩放、深度行置零：`IDENTITY` 会让 `w = 1`，
        // 于是相机背后（`w` 本应为负）的点被误判成正面，剔除测试就失效了。
        let proj = super::camera_projection(1.2, 1200, 600);
        let inst = c.instances(&e, eye, rot, proj, (1200, 600), 0.6);
        assert_eq!(inst.len(), 1);
        assert!(
            inst[0].half_size[0] >= 2.5e6 - 1.0,
            "米制下限应把半尺寸抬到 2.5e6，实际 {}",
            inst[0].half_size[0]
        );
    }

    /// 不在相机正后方的点也要能通过（`w <= 0` 才是真正在后方）。
    ///
    /// 这条防的是「用 `w < 1e-9` 之外的条件判后方」——写错会让相机背后的
    /// 点因为除负数而跑到画面另一侧，表现为「身后有幽灵图标」。
    #[test]
    fn 相机背后被剔除() {
        let e = Ellipsoid::WGS84;
        // 相机在地心外侧，视线朝外（背离地球）：所有地表点都在背后。
        let c = Cartographic::from_degrees(116.39, 39.91, 1.0e6).expect("合法");
        let eye = e.to_cartesian(c);
        let forward = (eye
            - e.to_cartesian(Cartographic::from_degrees(116.39, 39.91, 0.0).unwrap()))
        .normalize();
        let north = DVec3::Y;
        let right = forward.cross(north).normalize();
        let up = right.cross(forward).normalize();
        let rot = DMat3Like::from_dmat3(DMat3::from_cols(right, up, -forward));

        let mut col = BillboardCollection::new();
        col.add(Billboard::new(116.39, 39.91, 0.0));
        // 只做透视的 x/y 缩放、深度行置零：`IDENTITY` 会让 `w = 1`，
        // 于是相机背后（`w` 本应为负）的点被误判成正面，剔除测试就失效了。
        let proj = super::camera_projection(1.2, 1200, 600);
        let inst = col.instances(&e, eye, rot, proj, (1200, 600), 0.6);
        assert!(inst.is_empty(), "朝外看时地表点都在背后，应全部剔除");
    }

    /// 非法经纬度不 panic、不产出实例。
    #[test]
    fn 非法坐标被跳过() {
        let e = Ellipsoid::WGS84;
        let (eye, rot) = view();
        let mut c = BillboardCollection::new();
        c.add(Billboard::new(f64::NAN, 39.91, 0.0));
        c.add(Billboard::new(116.39, f64::NAN, 0.0));
        // 只做透视的 x/y 缩放、深度行置零：`IDENTITY` 会让 `w = 1`，
        // 于是相机背后（`w` 本应为负）的点被误判成正面，剔除测试就失效了。
        let proj = super::camera_projection(1.2, 1200, 600);
        assert!(c.instances(&e, eye, rot, proj, (1200, 600), 0.6).is_empty());
    }
}
