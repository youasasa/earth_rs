//! 单块瓦片的几何量：采样点、包围球、到相机的**近点**距离、朝向。
//!
//! 对应 rocky：`TileKey::extent` + `GeoExtent`（几何来源），
//! Cesium：`GlobeSurfaceTileProvider.computeTileVisibility`（Cesium.js
//! 207594-207596 行先算 `distance` 再算可见性）。
//!
//! # 三个必须分开的量
//!
//! | 量 | 定义 | 用在哪 | 用错的后果 |
//! | --- | --- | --- | --- |
//! | [`TileGeometry::distance`] | 相机到 **9 个采样点中最近者** 的距离 | SSE 分母 | 用中心点 → 斜视时远侧瓦片被算得太远、层级偏浅（v1 第四节）|
//! | [`TileGeometry::radius`] | 采样点到瓦片中心的**最大**距离（≈半对角线）| 视锥剔除的包围球 | 用 0 → 边缘瓦片被误剔 |
//! | [`TileGeometry::angular_radius`] | `atan(radius / distance)` | 屏幕占比估计 | 用 `asin(R/d)` → 贴地时算出 31.8° 的「假张角」（v1 第五节）|
//!
//! 三者数值接近但在贴地/斜视时差一个量级，必须各算各的。

use crate::camera::CameraDerived;
use geo_core::{Ellipsoid, Profile, TileKey};
use glam::DVec3;

/// Ceisum `TerrainProvider.heightmapTerrainQuality`（Cesium.js 153041 行）。
///
/// 含义：地形/影像的「采样分辨率」相对瓦片尺寸的比例。Cesium 用它把
/// 「一层瓦片有多粗」折算成世界单位的几何误差。**不要改成 1.0**：
/// 那会把 L0 误差放大 4 倍，全球视图的层级凭空多两级。
pub const TERRAIN_QUALITY: f64 = 0.25;

/// 每轴采样数，与 Cesium `EllipsoidTerrainProvider` 的 `tileImageWidth`
/// 一致（Cesium.js 203159-203163 行传的是 64）。
///
/// 只影响几何误差的绝对值，与瓦片纹理分辨率无关。
pub const TILE_SAMPLES_PER_AXIS: f64 = 64.0;

/// 距离下限（米）。
///
/// SSE 的分母不能为 0，否则得到无穷大再乘 0 会出 NaN。相机贴地
/// （高程 0）时最近采样点距离恰好是 0，取 1 m 相当于「跳到最深层级」，
/// 这是正确的退化行为。
const MIN_DISTANCE_M: f64 = 1.0;

/// 单块瓦片在某个相机下的几何量。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TileGeometry {
    /// 瓦片中心（正中间那个采样点的 ECEF 坐标，**不是** 9 点的平均值）。
    ///
    /// 为什么不用平均值：L0 瓦片覆盖半个地球，9 点平均会落到地心附近，
    /// 包围球半径变成 ~1.4R，任何距离判据都失去意义。
    pub center: DVec3,
    /// 9 个采样点到 [`TileGeometry::center`] 的最大距离（≈ 半对角线，米）。
    pub radius: f64,
    /// 相机到 [`TileGeometry::center`] 的距离（米）。**只给视锥剔除用**。
    pub center_distance: f64,
    /// 相机到**最近采样点**的距离（米），下限 1 m。**SSE 的分母用它**。
    pub distance: f64,
    /// `atan(radius / distance)`，弧度。屏幕占比 / 张角估计用它，
    /// **不要**用 `asin(radius / 中心距离)`（v1 第五节）。
    pub angular_radius: f64,
    /// 是否可能落在相机的可见球冠内（地平线判据）。
    ///
    /// 两道判据取并集，任一条成立即可见：
    ///
    /// 1. **精确球冠判据**：相机正下方点到瓦片矩形的最小地心夹角
    ///    ≤ `acos(R/|eye|)`（地平线角）。闭式计算，与瓦片大小无关。
    /// 2. 3×3 采样中任一点朝向相机（法线与到相机的连线成锐角）。
    ///
    /// 为什么必须有第 1 条：3×3 采样在「瓦片远大于可见球冠」时必然失灵。
    /// 实测 200 km 高程的球冠只有 14.2°，而 L0 瓦片的 9 个采样点彼此相隔
    /// 45°~90°——一个都落不进球冠，于是整棵子树被连根剔除，可见集为空
    /// （画面全黑）。第 2 条单独使用就是 v1「用中心点判可见性」的同类错误，
    /// 只是把粒度从 1 个点换成 9 个点，量级上并没有解决。
    pub faces_camera: bool,
}

/// 计算一块瓦片在相机 `eye`（ECEF，米）下的几何量。
///
/// 采样是**矩形 3×3**（中心 + 四角 + 四边中点）。`eyes` 传入任意值都
/// 不 panic：NaN 会让所有比较为假，得到 `faces_camera = false` 的「不可见」
/// 结果，正是想要的行为。
pub fn tile_geometry(key: TileKey, eye: DVec3) -> TileGeometry {
    let (pos, nrm) = sample_points(key);
    let center = pos[4];
    let center_distance = center.distance(eye);
    let mut radius: f64 = 0.0;
    let mut nearest = f64::INFINITY;
    let mut sample_faces = false;
    for (p, n) in pos.iter().zip(nrm.iter()) {
        radius = radius.max(p.distance(center));
        // `distance` 对 NaN 是「取 min 后仍是 NaN 之前的值」，因此这里
        // 用显式比较而不是 `f64::min`（后者会把 NaN 传下去）。
        let d = p.distance(eye);
        if d < nearest {
            nearest = d;
        }
        if n.dot(eye - *p) > 0.0 {
            sample_faces = true;
        }
    }
    let distance = if nearest.is_finite() {
        nearest.max(MIN_DISTANCE_M)
    } else {
        MIN_DISTANCE_M
    };
    TileGeometry {
        center,
        radius,
        center_distance,
        distance,
        angular_radius: (radius / distance).atan(),
        faces_camera: sample_faces || inside_horizon_cap(key, eye),
    }
}

/// 相机正下方点到瓦片矩形的最小地心夹角，是否小于地平线角。
///
/// # 为什么是闭式而不是采样
///
/// 「可见」的充要条件（球面）是：点到相机的地心夹角小于
/// `γ_h = acos(R/|eye|)`（从 `|eye|` 处切出的球冠半径）。对经纬度矩形，
/// 到相机的最近点恰好是「经度夹进区间、纬度夹进区间」的那个点——两个
/// 方向的分量都单调，所以分别夹取即可。于是判断不需要任何采样密度，
/// 瓦片大小与判据无关（这正是 3×3 采样做不到的）。
///
/// 椭球与球的差别（`b/a = 0.9966`）只让地平线角差 0.02°，对剔除无影响。
/// 相机落在地表以内（`|eye| <= R`）时 `γ_h → 0`，只剩正下方那块瓦片可见
/// ——几何上正确（地下看不到地面），也保证结果非空。
fn inside_horizon_cap(key: TileKey, eye: DVec3) -> bool {
    let Some((nadir_lon, nadir_lat, _)) = Ellipsoid::WGS84.to_geodetic(eye) else {
        return false; // 相机在地心：任何方位都"对"，交给采样判据。
    };
    let r = eye.length();
    if !r.is_finite() || r <= 0.0 {
        return false;
    }
    let gamma_h = (Ellipsoid::WGS84.semi_major / r).clamp(-1.0, 1.0).acos();

    let e = key.extent();
    // 经度方向的缺口：正下方经度落在瓦片经度区间内时为 0。
    let d = (nadir_lon - e.west()).rem_euclid(std::f64::consts::TAU);
    let width = e.width();
    let lon_gap = if d <= width {
        0.0
    } else {
        (d - width).min(std::f64::consts::TAU - d)
    };
    let lat_c = nadir_lat.clamp(e.south(), e.north());
    let cos_angle = nadir_lat.sin() * lat_c.sin() + nadir_lat.cos() * lat_c.cos() * lon_gap.cos();
    cos_angle.clamp(-1.0, 1.0).acos() <= gamma_h
}

/// 瓦片经纬度矩形的 3×3 采样（ECEF 位置 + 地表法线）。
///
/// 顺序与行主序一致：`idx = 行 * 3 + 列`，所以 `pos[4]` 是中心。
fn sample_points(key: TileKey) -> ([DVec3; 9], [DVec3; 9]) {
    let e = key.extent();
    // 经度中心必须用 `center_lon()`：它与 `west()` 的关系在跨经线时
    // 不是简单的中点（`east < west` 表示绕回）。
    let lons = [e.west(), e.center_lon(), e.east()];
    let lats = [e.south(), e.center_lat(), e.north()];
    let ellipsoid = Ellipsoid::WGS84;
    let mut pos = [DVec3::ZERO; 9];
    let mut nrm = [DVec3::ZERO; 9];
    for (row, lat) in lats.iter().enumerate() {
        for (col, lon) in lons.iter().enumerate() {
            let i = row * 3 + col;
            pos[i] = ellipsoid.to_ecef(*lon, *lat, 0.0);
            // 法线用大地法线（不是 `normalize(pos)`）：后者在极区和高纬
            // 与真实法线差到 0.2°，会让地平线判据系统性偏移。
            nrm[i] = ellipsoid.surface_normal(*lon, *lat);
        }
    }
    (pos, nrm)
}

/// 第 0 层瓦片的几何误差（米）。
///
/// # 公式与出处
///
/// ```text
/// L0 = R · 2π · heightmapTerrainQuality / (tileImageWidth · numberOfXTilesAtLevelZero)
/// ```
///
/// - Cesium.js 153043-153045 行 `getEstimatedLevelZeroGeometricErrorForAHeightmap`
/// - Cesium.js 153041 行 `heightmapTerrainQuality = 0.25`
/// - Cesium.js 203159-203163 行 椭球地形传 `tileImageWidth = 64`
/// - `numberOfXTilesAtLevelZero` 取剖分第 0 层的列数（Geographic = 2，
///   WebMercator = 1），与 Cesium 的 `tilingScheme.getNumberOfXTilesAtLevel(0)` 一致
///
/// 数值：Geographic ≈ **78 271.5 m**、WebMercator ≈ **156 543.0 m**
/// （后者正是 Web Mercator z0 的知名赤道分辨率 156543.0339 m/px）。
pub fn level_zero_geometric_error(profile: Profile) -> f64 {
    let (nx0, _) = profile.root_tiles();
    let radius = Ellipsoid::WGS84.semi_major;
    radius * std::f64::consts::TAU * TERRAIN_QUALITY / (TILE_SAMPLES_PER_AXIS * nx0 as f64)
}

/// 第 `level` 层的几何误差（米）：`L0 / 2^level`。
///
/// 出处：Cesium.js 203252-203253 行
/// `getLevelMaximumGeometricError(L) = levelZeroMaximumGeometricError / (1 << level)`。
///
/// 注意这**不是**瓦片的物理边长：瓦片边长比它大 `2·64/0.25` 倍。用瓦片
/// 边长当几何误差，等于要求「每张瓦片只占 2 像素」，同样的机位会深
/// 十几级（全球视图算出 L7 而不是 L2）。
pub fn geometric_error(key: TileKey) -> f64 {
    level_zero_geometric_error(key.profile) * 0.5_f64.powi(key.level as i32)
}

/// 屏幕空间误差（像素）。
///
/// # 公式与出处
///
/// ```text
/// sse = 几何误差(L) · 视口高 / (distance · sseDenominator)
/// ```
///
/// - Cesium.js 211012 行 `error = maxGeometricError * height / (distance * sseDenominator)`
/// - Cesium.js 52826 行 `sseDenominator = 2·tan(0.5·fovy)`
/// - `distance` 用的是**到瓦片区域的最近距离**（Cesium.js 207594-207596 行
///   `computeTileVisibility` 先算 `distance` 再交给 SSE），本 crate 对应
///   [`TileGeometry::distance`]（9 个采样点的最近距离），**不是**
///   [`TileGeometry::center_distance`]。
///
/// 用中心距离的后果：斜视时瓦片中心比它真正可见的边缘远 2~3 倍，SSE 偏小
/// 同样的倍数，远处的瓦片会一直停在低清（不报错、只是糊）。
pub fn screen_space_error(key: TileKey, geom: &TileGeometry, camera: &CameraDerived) -> f64 {
    geometric_error(key) * camera.screen_height / (geom.distance * camera.sse_denominator)
}

#[cfg(test)]
mod tests {
    use super::*;

    const BEIJING: (f64, f64) = (116.39, 39.91);

    fn key_at(level: u32, lon_deg: f64, lat_deg: f64) -> TileKey {
        let (nx, ny) = Profile::Geographic.tiles_at(level);
        let x = (((lon_deg + 180.0) / 360.0) * nx as f64).floor() as u64;
        let y = (((lat_deg + 90.0) / 180.0) * ny as f64).floor() as u64;
        TileKey::new(Profile::Geographic, level, x.min(nx - 1), y.min(ny - 1)).expect("合法")
    }

    /// **几何误差必须落在 Cesium 的已知数值上。**
    ///
    /// 守的 bug：把 `heightmapTerrainQuality` 或采样数写错（比如用 256 而不是
    /// 64，或用 1.0 而不是 0.25），SSE 整体按 4 倍缩放 → 所有机位的层级
    /// 系统性偏深/偏浅 2 级，而画面依旧「看起来正常」。
    ///
    /// 数值来历：
    /// - Geographic：`6378137 · 2π · 0.25 / (64 · 2)` = 78271.5169...
    /// - WebMercator：`6378137 · 2π · 0.25 / (64 · 1)` = 156543.0339...
    ///   —— 正好等于 Web Mercator z0 的赤道分辨率 156543.03392804097 m/px
    ///   （EPSG:3857 的公开数值），这是独立的外部对照点。
    #[test]
    fn 几何误差落在cesium的已知数值上() {
        let geo = level_zero_geometric_error(Profile::Geographic);
        assert!(
            (geo - 78_271.516_964).abs() < 1e-3,
            "Geographic L0 应为 78271.516964，实际 {geo}"
        );
        let merc = level_zero_geometric_error(Profile::WebMercator);
        assert!(
            (merc - 156_543.033_9).abs() < 1e-3,
            "WebMercator L0 应为 156543.0339（= EPSG:3857 z0 分辨率），实际 {merc}"
        );
        assert!(
            (merc / geo - 2.0).abs() < 1e-12,
            "WebMercator 的 L0 误差必须是 Geographic 的 2 倍（根层列数 1 vs 2）"
        );
    }

    /// **SSE 公式必须逐字对齐 Cesium，且分母是「近点距离」。**
    ///
    /// 数值口径（Cesium.js 211012 行 + 52826 行）：
    /// `sse = ge(L) · 视口高 / (距离 · 2·tan(fov_y/2))`。
    ///
    /// 手搓一个「中心距离 = 3 倍近点距离」的 [`TileGeometry`]（字段全公开，
    /// 不必造真实机位）：断言 SSE 用的是近点距离，而换成中心距离会偏小 3 倍。
    /// 这不是可替换的选择——换掉就是 v1「远处一直停在低清」的那个 bug。
    #[test]
    fn sse公式用近点距离() {
        use crate::camera::CameraView;
        let view = CameraView::new(
            DVec3::new(0.0, 0.0, Ellipsoid::WGS84.semi_major + 1_000_000.0),
            DVec3::ZERO,
            60.0_f64.to_radians(),
            (1600, 900),
        );
        let cam = view.derived().expect("非退化");
        // L10 + 1000 m 距离 + 视口高 900 + fov 60°：
        //   ge(10) = 78271.516964 / 1024 = 76.4370 m
        //   sse    = 76.4370 · 900 / (1000 · 1.1547005) = 59.5768 px
        let k = key_at(10, BEIJING.0, BEIJING.1);
        let g = TileGeometry {
            center: DVec3::ZERO,
            radius: 1_000.0,
            center_distance: 3_000.0,
            distance: 1_000.0,
            angular_radius: 0.785,
            faces_camera: true,
        };
        let sse = screen_space_error(k, &g, &cam);
        assert!(
            (sse - 59.5768).abs() < 1e-3,
            "L10/1000m/900px/fov60° 的 SSE 应 ≈59.5768 px，实际 {sse}"
        );
        // 换成中心距离（3000 m）会算出 1/3，必须明显不同。
        let den = 2.0 * (60.0_f64.to_radians() * 0.5).tan();
        let wrong = geometric_error(k) * 900.0 / (3_000.0 * den);
        assert!(
            (wrong - sse).abs() > sse * 0.5,
            "用中心距离应算出 {wrong}，与正确的 {sse} 明显不同"
        );
    }

    /// 几何误差每深一层减半（Cesium.js 203253 行）。
    #[test]
    fn 几何误差每层减半() {
        let k = key_at(0, 0.0, 0.0);
        let mut prev = geometric_error(k);
        for level in 1..=18 {
            let cur = geometric_error(key_at(level, BEIJING.0, BEIJING.1));
            assert!(
                (cur - prev * 0.5).abs() < prev * 1e-12,
                "L{level} 的误差 {cur} 应为 L{} 的一半 {prev}",
                level - 1
            );
            prev = cur;
        }
        // L18 的绝对值：78271.516964 / 2^18 = 0.29858214... m。
        assert!(
            (prev - 0.298_582_14).abs() < 1e-7,
            "L18 误差应 ≈0.2985821 m，实际 {prev}"
        );
    }

    /// **距离用近点，不用中心点**（v1 第五节）。
    ///
    /// 守的 bug：拿中心点距离算 SSE。斜视时同一块瓦片的中心可能比它
    /// 真正可见的边缘远好几倍，SSE 偏小 → 远侧瓦片层级偏浅 → 看着像
    /// 「远处一直在加载低清图」。
    ///
    /// 这里的机位：20 km 高空、pitch 30°（大斜视），取正前方 ~100 km 处
    /// 的 L7 瓦片。它 9 个采样点的最近距离比中心距离小得多。
    #[test]
    fn 距离取近点不取中心点() {
        let e = Ellipsoid::WGS84;
        let lon = 116.39_f64.to_radians();
        let lat = 20.0_f64.to_radians();
        let eye = e.to_ecef(lon, lat, 20_000.0);
        // 沿北向看出去：目标点在地表上 100 km 外。
        let ground = e.to_ecef(lon, lat, 0.0);
        let target = ground + e.north(lon, lat) * 100_000.0;

        // L7 正前方那块（约 100 km 外）。
        let k = key_at(7, 116.39, 20.0 + 100_000.0 / 111_320.0);
        let g = tile_geometry(k, eye);
        assert!(
            g.faces_camera,
            "正前方的瓦片必须判为朝向相机：{k:?} @ {:.1} km",
            g.distance / 1000.0
        );
        // L7 瓦片在 20°N 的半对角线 ≈ 0.7° 经度 / 0.7° 纬度 ≈ 55 km/77 km。
        // 中心点距离 100 km 量级，最近采样点可以近到 ~70 km，两者差 > 20%。
        assert!(
            g.distance < g.center_distance * 0.98,
            "近点距离 {} 应明显小于中心距离 {}",
            g.distance,
            g.center_distance
        );
        // 用中心点的 `target` 只为说明「视线方向」，防止编译器把 target 优化掉。
        assert!((target - eye).length() > 20_000.0);
    }

    /// **3×3 采样能救回「中心点在南半球、但瓦片北边缘可见」的粗瓦片**
    /// （v1 第五节最贵的一条）。
    ///
    /// 机位：30°N、2000 km 高、垂直下看。可见的球冠半径
    /// `α = acos(R/(R+h)) = acos(6378137/8378137) = 40.4°`，
    /// 即南界到 `30 - 40.4 = -10.4°`。
    ///
    /// L1 的 `y = 0` 瓦片覆盖 `[-90°, 0°]`，中心在 `-45°`——**看不到**；
    /// 但它的北边缘 `0°` 在 `-10.4°` 以北，**看得到**。用中心点判据会把
    /// 整个南半球子树连根拔掉（画面下半部直接没有瓦片）。
    #[test]
    fn 跨赤道粗瓦片靠边缘采样才可见() {
        let e = Ellipsoid::WGS84;
        let lon = 0.0_f64;
        let lat = 30.0_f64.to_radians();
        let eye = e.to_ecef(lon, lat, 2_000_000.0);

        let l1 = TileKey::new(Profile::Geographic, 1, 1, 0).expect("L1 是 4×2");
        assert!(
            (l1.extent().center_lat().to_degrees() + 45.0).abs() < 1e-9,
            "L1(y=0) 的中心应在 -45°，实际 {}",
            l1.extent().center_lat().to_degrees()
        );

        // 先钉住前提：该瓦片的中心点确实背对相机（否则这条测试就失去意义）。
        let center = e.to_ecef(lon, l1.extent().center_lat(), 0.0);
        let center_up = e.surface_normal(lon, l1.extent().center_lat());
        assert!(
            center_up.dot(eye - center) < 0.0,
            "前提不成立：L1(y=0) 的中心点竟然朝向相机（dot = {}）",
            center_up.dot(eye - center)
        );

        let g = tile_geometry(l1, eye);
        assert!(
            g.faces_camera,
            "3×3 采样必须救回这块瓦片（它的北边缘可见），\
             中心点判据会漏掉它：center_distance={:.0} km",
            g.center_distance / 1000.0
        );
    }

    /// `angular_radius` 是 `atan(radius/distance)`，不是 `asin`。
    ///
    /// 守的 bug：用球面角半径 `asin(R/d)` 当「瓦片在屏幕上占多少度」。
    /// 贴地时它会算出 31.8° 这种数字（v1 实测），与真实的屏幕占比无关，
    /// 于是视锥剔除要么放进一堆瓦片、要么把该画的剔掉。
    #[test]
    fn 张角用atan不用asin() {
        let e = Ellipsoid::WGS84;
        let eye = e.to_ecef(0.0, 0.0, 500_000.0);
        let k = key_at(6, 0.0, 0.0);
        let g = tile_geometry(k, eye);
        let expect = (g.radius / g.distance).atan();
        assert!(
            (g.angular_radius - expect).abs() < 1e-12,
            "应为 atan(radius/distance)={expect}，实际 {}",
            g.angular_radius
        );
        // 与 asin 版本的差异必须真实存在（否则这条测试证明不了什么）。
        let asin_version = (g.radius / g.center_distance).asin();
        assert!(
            (g.angular_radius - asin_version).abs() > 1e-6,
            "atan 与 asin 之差应可测：{} vs {}",
            g.angular_radius,
            asin_version
        );
    }

    /// 极区瓦片：纬度 ±90° 时 `to_ecef` 与法线都不能出 NaN，且必须朝向
    /// 极点正上方的相机。
    ///
    /// 守的 bug：用 `normalize(pos)` 当法线时，极点处数值退化；以及
    /// 经度在极点无意义导致采样点重合、包围球半径塌成 0。
    #[test]
    fn 极区采样不退化() {
        let e = Ellipsoid::WGS84;
        let eye = e.to_ecef(0.0, 89.9_f64.to_radians(), 500_000.0);
        let north = Profile::Geographic.tiles_at(4).1 - 1;
        let k = TileKey::new(Profile::Geographic, 4, 8, north).expect("合法");
        let g = tile_geometry(k, eye);
        assert!(g.center.is_finite() && g.radius.is_finite() && g.distance.is_finite());
        assert!(g.faces_camera, "极点正上方的相机必须看得到最北一行瓦片");
        assert!(
            g.radius > 100_000.0,
            "L4 瓦片半径应有几百公里，实际 {}",
            g.radius
        );

        // 直接命中极点本身（纬度恰好 90°）。
        let eye_pole = e.to_ecef(0.0, std::f64::consts::FRAC_PI_2, 100_000.0);
        let g = tile_geometry(k, eye_pole);
        assert!(g.faces_camera && g.distance.is_finite());
    }
}
