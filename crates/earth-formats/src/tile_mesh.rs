//! 分块瓦片网格生成。
//!
//! # 与 [`crate::sphere::generate_ellipsoid`] 的关系
//!
//! 整球网格把整个椭球一次性剖成 `(lon+1) × (lat+1)` 个顶点；这里只剖
//! **一个经纬度矩形**，但用的是**完全相同**的参数方程、法线公式和
//! **全局 UV**。因此任意一组互不重叠、铺满全球的瓦片拼起来，与整球网格
//! 在数学上等价，只是被拆成了多个可独立上传的 [`Mesh`]。
//!
//! # 为什么 UV 必须是「全局」而不是瓦片局部 0..1
//!
//! 影像底图是一整张等距圆柱贴图，所有瓦片共用一个纹理绑定组。若每个
//! 瓦片用局部 UV，就必须在着色器里再乘一个 `uv_rect`，或者给每个瓦片
//! 换一张纹理——前者要改 WGSL 与 uniform 布局，后者要管理几十个绑定组。
//! 全局 UV 让分块网格**对渲染层完全透明**：`GpuMesh` 只是多存了几组
//! vertex/index buffer，绘制时多几次 `draw_indexed` 而已。
//!
//! 后来加了按瓦片影像图集（[`crate::atlas`]），UV 会在**生成之后**由
//! `remap_uv` 重映射到图集 slot；本生成器仍然只产出全局 UV，作为
//! 唯一的坐标基准。这样图集是可选的上层步骤，WGSL 与整球网格都不受
//! 影响，关掉图集也能立刻回到共享整幅贴图的基线。
//!
//! # 半幅平移后的 UV 约定（最容易错的地方）
//!
//! `tools/fetch_imagery.py` 把标准世界地图做了半幅平移，使纹理 `u=0`
//! 对应 **0° 经线**（欧非）、`u=0.5` 对应 ±180°（太平洋）、`u=1`
//! 又回到 0°。整球网格的 `lon = u·TAU`（`lon ∈ [0, 2π)`）正好与之对齐。
//!
//! 而 [`TileId::rect`](earth_streaming 层) 的经度是 `[-π, π]`。所以这里
//! 必须用
//!
//! ```text
//! u = (lon / 2π).rem_euclid(1.0)
//! v = (π/2 − lat) / π
//! ```
//!
//! 换算：`lon = -π/2`（90°W）→ `u = 0.75`，正是整球网格中
//! `lon = 3π/2` 的 `u`。若漏掉 `rem_euclid`，负经度会给出负 UV，
//! 在 `Repeat` 采样下看起来「也能显示」，但大陆会整体镜像错位——
//! **不报错、只画错**，与本项目踩过的 R 双重旋转同类。
//!
//! # 为什么矩形不能跨 0° 经线
//!
//! `u` 在 `lon = 0` 处从 1 跳回 0，是 UV 接缝。若一个瓦片横跨 0°，
//! 顶点 UV 会在瓦片内部从 0.99 跳到 0.01，纹理插值沿反方向绕地球一圈，
//! 出现一条明显的错位带。[`GeoRect::validate`] 直接拒绝这种矩形。
//! `TilingScheme::Geographic` 的列边界天然落在 0°（level 0 是 2×1），
//! 所以按该方案剖分永远不会触发这个错误。
//!
//! # 无缝拼接：边界顶点必须逐位一致
//!
//! 相邻瓦片共用一条边。若两边各自用 `west + t·width` 计算边界经度，
//! 浮点误差可能让端点差 1 ULP，栅格化后留下亚像素裂缝。这里在
//! `ix == 0` / `ix == lon_n` 时**直接取 `rect.west` / `rect.east`**，
//! 纬度同理取 `north` / `south`。上层只要让
//! `east(x) == west(x+1)`（同一个表达式），边界就逐位相同。
//!
//! 混合 LOD 层级时会出现 T-junction（粗瓦片边上的顶点比细瓦片少），
//! 但每瓦片默认 16 段，弦高误差在 6.4e6 m 半径下约数百米，
//! 在千万米级观测距离上是**亚像素**的，不会漏出背景。

use std::f64::consts::{FRAC_PI_2, PI, TAU};

use earth_math::ellipsoid::Ellipsoid;
use glam::DVec3;

use crate::terrain::{Heightmap, HeightmapTerrainData};
use crate::{FormatError, Mesh, TerrainMesh, TerrainVertex, Vertex};

/// `GeoRect` 校验允许的浮点余量（弧度）。
const RECT_EPS: f64 = 1e-9;

/// 经纬度矩形（弧度）。
///
/// 经度范围 `[-π, π]`，纬度范围 `[-π/2, π/2]`，且**不得跨 0° 经线**
/// （UV 接缝，见模块文档）。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GeoRect {
    /// 西边界经度。
    pub west: f64,
    /// 南边界纬度。
    pub south: f64,
    /// 东边界经度。
    pub east: f64,
    /// 北边界纬度。
    pub north: f64,
}

impl GeoRect {
    /// 构造并校验。
    pub fn new(west: f64, south: f64, east: f64, north: f64) -> Result<Self, FormatError> {
        let r = Self {
            west,
            south,
            east,
            north,
        };
        r.validate()?;
        Ok(r)
    }

    /// 校验矩形合法。
    pub fn validate(&self) -> Result<(), FormatError> {
        for (name, v) in [
            ("west", self.west),
            ("south", self.south),
            ("east", self.east),
            ("north", self.north),
        ] {
            if !v.is_finite() {
                return Err(FormatError::param(format!("{name} 非有限数")));
            }
        }
        if self.east <= self.west || self.north <= self.south {
            return Err(FormatError::param("矩形宽高必须为正"));
        }
        if self.west < -PI - RECT_EPS || self.east > PI + RECT_EPS {
            return Err(FormatError::param("经度超出 [-π, π]"));
        }
        if self.south < -FRAC_PI_2 - RECT_EPS || self.north > FRAC_PI_2 + RECT_EPS {
            return Err(FormatError::param("纬度超出 [-π/2, π/2]"));
        }
        if self.east - self.west > TAU + RECT_EPS || self.north - self.south > PI + RECT_EPS {
            return Err(FormatError::param("矩形跨度超过全球范围"));
        }
        // 0° 经线是 UV 接缝，跨它的瓦片内部 UV 会反向绕行。
        if self.west < 0.0 && self.east > 0.0 {
            return Err(FormatError::param(
                "矩形不得跨 0° 经线（UV 接缝）；请使用 Geographic 剖分",
            ));
        }
        Ok(())
    }

    /// 经度跨度。
    pub fn width(&self) -> f64 {
        self.east - self.west
    }

    /// 纬度跨度。
    pub fn height(&self) -> f64 {
        self.north - self.south
    }

    /// 中心点 `(经度, 纬度)`。
    pub fn center(&self) -> (f64, f64) {
        (
            (self.west + self.east) * 0.5,
            (self.south + self.north) * 0.5,
        )
    }
}

/// 单个瓦片内部的细分参数。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TileSegments {
    /// 经度方向分段数，至少 1。
    pub lon: u32,
    /// 纬度方向分段数，至少 1。
    pub lat: u32,
}

impl TileSegments {
    /// 创建并校验。
    pub fn new(lon: u32, lat: u32) -> Result<Self, FormatError> {
        if lon == 0 || lat == 0 {
            return Err(FormatError::param("瓦片分段数至少 1"));
        }
        // 上限防止误传导致几十万顶点把显存打满。
        if lon > 256 || lat > 256 {
            return Err(FormatError::param("瓦片分段数上限 256"));
        }
        Ok(Self { lon, lat })
    }

    /// 顶点数：`(lon+1) × (lat+1)`。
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

impl Default for TileSegments {
    /// 默认每瓦片 16×16。
    ///
    /// 配合 `min_level = 2` 的 Geographic 剖分（8×4 瓦片），全球等效
    /// 128×64 网格，比原来的 96×48 整球更细，且只需 32 次 draw call。
    fn default() -> Self {
        Self { lon: 16, lat: 16 }
    }
}

/// 经纬度 → 全局等距圆柱 UV。
///
/// 与 [`crate::sphere::generate_ellipsoid`] 及半幅平移后的影像严格一致。
/// 公开出来是为了让测试可以独立钉住这个约定，也方便上层做拾取反算。
pub fn global_uv(lon: f64, lat: f64) -> [f64; 2] {
    [(lon / TAU).rem_euclid(1.0), (FRAC_PI_2 - lat) / PI]
}

/// 生成单个瓦片的椭球面网格。
///
/// # 坐标约定（与整球网格逐点一致）
///
/// - 位置是相对地心的几何坐标，按 `(a, a, b)` 缩放；
/// - 法线是**椭球面法线** `(x/a², y/a², z/b²)` 归一化，不是径向；
/// - UV 是全局 UV，见 [`global_uv`]；
/// - 索引绕序从椭球外部看为逆时针。
///
/// 两极瓦片会包含退化三角形（所有经线收敛到一点），法线仍由解析式
/// 给出，因此光照不受影响，与整球网格的处理一致。
pub fn generate_tile_mesh(
    ellipsoid: &Ellipsoid,
    rect: GeoRect,
    segments: TileSegments,
) -> Result<Mesh, FormatError> {
    generate_tile_mesh_impl(ellipsoid, rect, segments, None)
}

/// 生成带**地形位移**的瓦片网格。
///
/// 与 [`generate_tile_mesh`] 的唯一区别是顶点沿**椭球面法线**抬升 `h` 米，
/// 其中 `h` 由全局 [`Heightmap`] 按经纬度双线性采样得到：
///
/// ```text
/// p0 = (a cosφ cosλ, a cosφ sinλ, b sinφ)          ← 与无地形路径同一个表达式
/// n  = normalize(p0.x/a², p0.y/a², p0.z/b²)        ← 椭球面法线
/// p  = p0 + n · h
/// ```
///
/// 这里**刻意不用** `Ellipsoid::to_cartesian(Cartographic { height: h })`：
/// 现有整球/瓦片网格用 `(a,a,b)` 参数化，其 φ 是参数纬度而非大地纬度；
/// `to_cartesian` 用大地纬度与卯酉圈曲率半径 N，两者在 WGS84 扁率下
/// 差可达数十公里。若地形路径改用 `to_cartesian`，`h=0` 时也不会与
/// 无地形路径重合，影像、逐位无缝与 A/B 基线会一起偏掉。沿法线抬升
/// 在几千米量级的高程上与大地高定义的差别可忽略，且保证 `h=0` 逐位
/// 回到原网格。
///
/// UV、索引绕序、边界顶点的取法都与无地形路径完全相同，因此图集 UV
/// 重映射、影像采样、逐位无缝拼接全部保持不变。
///
/// 法线改由**位置网格的中心差分**计算（`cross(dP/dt, dP/ds)` 朝外），
/// 这样山脊与海盆会真的参与方向光着色；极区退化三角形（所有经线收敛
/// 到一点）差分叉积为 0，回退到解析椭球法线，保证 `Mesh::validate`
/// 拿到的始终是有限单位向量。
pub fn generate_tile_mesh_with_terrain(
    ellipsoid: &Ellipsoid,
    rect: GeoRect,
    segments: TileSegments,
    heightmap: &Heightmap,
) -> Result<Mesh, FormatError> {
    generate_tile_mesh_impl(ellipsoid, rect, segments, Some(heightmap))
}

fn generate_tile_mesh_impl(
    ellipsoid: &Ellipsoid,
    rect: GeoRect,
    segments: TileSegments,
    terrain: Option<&Heightmap>,
) -> Result<Mesh, FormatError> {
    rect.validate()?;
    // 结构体字面量可绕过 TileSegments::new，这里重新校验一次。
    TileSegments::new(segments.lon, segments.lat)?;

    let lon_n = segments.lon as usize;
    let lat_n = segments.lat as usize;
    let a2 = ellipsoid.semi_major * ellipsoid.semi_major;
    let b2 = ellipsoid.semi_minor * ellipsoid.semi_minor;
    if !(a2.is_finite() && b2.is_finite() && a2 > 0.0 && b2 > 0.0) {
        return Err(FormatError::param("椭球参数非法"));
    }

    let stride = lon_n + 1;
    let mut lonlat = Vec::with_capacity(segments.vertex_count());
    let mut positions = Vec::with_capacity(segments.vertex_count());

    for iy in 0..=lat_n {
        let t = iy as f64 / lat_n as f64;
        // 从北往南；两端直接取 rect 边界，保证与相邻瓦片逐位一致。
        let lat = if iy == 0 {
            rect.north
        } else if iy == lat_n {
            rect.south
        } else {
            rect.north - t * rect.height()
        };

        for ix in 0..=lon_n {
            let s = ix as f64 / lon_n as f64;
            let lon = if ix == 0 {
                rect.west
            } else if ix == lon_n {
                rect.east
            } else {
                rect.west + s * rect.width()
            };

            let (sin_lat, cos_lat) = lat.sin_cos();
            let (sin_lon, cos_lon) = lon.sin_cos();
            let unit = DVec3::new(cos_lat * cos_lon, cos_lat * sin_lon, sin_lat);
            let p0 = DVec3::new(
                unit.x * ellipsoid.semi_major,
                unit.y * ellipsoid.semi_major,
                unit.z * ellipsoid.semi_minor,
            );
            let analytic_normal = DVec3::new(p0.x / a2, p0.y / a2, p0.z / b2).normalize();
            let position = match terrain {
                Some(hm) => {
                    let h = hm.sample_lonlat(lon, lat);
                    if !h.is_finite() {
                        return Err(FormatError::param("地形高程采样得到非有限值"));
                    }
                    p0 + analytic_normal * h
                }
                None => p0,
            };
            lonlat.push((lon, lat));
            positions.push(position);
        }
    }

    let mut normals = Vec::with_capacity(positions.len());
    if terrain.is_some() {
        for iy in 0..=lat_n {
            for ix in 0..=lon_n {
                let ixm = ix.saturating_sub(1);
                let ixp = (ix + 1).min(lon_n);
                let iym = iy.saturating_sub(1);
                let iyp = (iy + 1).min(lat_n);
                // s 沿经度向东，t 沿纬度向南；cross(dt, ds) 指向球外，
                // 与索引绕序 [top_left, bottom_left, top_right] 的正面一致。
                let ds = positions[iy * stride + ixp] - positions[iy * stride + ixm];
                let dt = positions[iyp * stride + ix] - positions[iym * stride + ix];
                let n = dt.cross(ds);
                let p = positions[iy * stride + ix];
                let analytic = DVec3::new(p.x / a2, p.y / a2, p.z / b2).normalize();
                normals.push(if n.length_squared() > 1e-12 {
                    n.normalize()
                } else {
                    analytic
                });
            }
        }
    } else {
        for &p in &positions {
            normals.push(DVec3::new(p.x / a2, p.y / a2, p.z / b2).normalize());
        }
    }

    let mut vertices = Vec::with_capacity(segments.vertex_count());
    for (i, &(lon, lat)) in lonlat.iter().enumerate() {
        let p = positions[i];
        let n = normals[i];
        let [u, v] = global_uv(lon, lat);
        vertices.push(Vertex::new(
            [p.x as f32, p.y as f32, p.z as f32],
            [n.x as f32, n.y as f32, n.z as f32],
            [u as f32, v as f32],
        ));
    }

    let mut indices = Vec::with_capacity(segments.index_count());
    for iy in 0..lat_n {
        for ix in 0..lon_n {
            let top_left = (iy * stride + ix) as u32;
            let top_right = (iy * stride + ix + 1) as u32;
            let bottom_left = ((iy + 1) * stride + ix) as u32;
            let bottom_right = ((iy + 1) * stride + ix + 1) as u32;
            indices.extend_from_slice(&[top_left, bottom_left, top_right]);
            indices.extend_from_slice(&[top_right, bottom_left, bottom_right]);
        }
    }

    let mesh = Mesh { vertices, indices };
    mesh.validate()?;
    Ok(mesh)
}

/// 逐瓦片地形网格的选项，对标 Cesium 的 `skirtHeight` 与
/// `Globe.terrainExaggeration`（默认夸张系数 1.0）。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TerrainMeshOptions {
    /// 裙边下沉高度（米）。0 表示不生成裙边。
    pub skirt_height: f64,
    /// 高程夸张系数（1.0 为原始高程）。
    pub height_exaggeration: f64,
}

impl TerrainMeshOptions {
    /// 构造并校验：`skirt_height ≥ 0`、`height_exaggeration > 0` 且都有限。
    pub fn new(skirt_height: f64, height_exaggeration: f64) -> Result<Self, FormatError> {
        if !skirt_height.is_finite() || skirt_height < 0.0 {
            return Err(FormatError::param("skirt_height 必须为非负有限数"));
        }
        if !height_exaggeration.is_finite() || height_exaggeration <= 0.0 {
            return Err(FormatError::param("height_exaggeration 必须为正的有限数"));
        }
        Ok(Self {
            skirt_height,
            height_exaggeration,
        })
    }
}

impl Default for TerrainMeshOptions {
    fn default() -> Self {
        Self {
            skirt_height: 1000.0,
            height_exaggeration: 1.0,
        }
    }
}

/// 逐瓦片地形网格的顶点 / 三角形数（含裙边）。
///
/// 公开出来给缓存与性能基准做「几何量」核对，避免两处各算一套。
pub fn terrain_mesh_counts(segments: TileSegments, with_skirt: bool) -> (usize, usize) {
    let lon_n = segments.lon as usize;
    let lat_n = segments.lat as usize;
    let mut vertices = (lon_n + 1) * (lat_n + 1);
    let mut triangles = segments.triangle_count();
    if with_skirt {
        // 四条边各复制一圈顶点（角点在相邻边各出现一次）。
        vertices += 2 * (lon_n + 1) + 2 * (lat_n + 1);
        triangles += 4 * (lon_n + lat_n);
    }
    (vertices, triangles)
}

/// 由**逐瓦片** [`HeightmapTerrainData`] 生成带裙边的地形网格。
///
/// # 与全局图路径的区别
///
/// [`generate_tile_mesh_with_terrain`] 从一张覆盖全球的高程图按经纬度
/// 采样；这里按瓦片局部 `u = ix/lon_n`、`v = iy/lat_n` 采样自己的格点。
/// 因为高程图的行序是北→南、列序西→东，与网格的 `iy`/`ix` 方向逐字
/// 对应，不需要任何重投影。相邻瓦片只要共享同一套生成函数，边界格点
/// 值就一致（由 `TerrainProvider` 保证）。
///
/// # 为什么需要裙边
///
/// 混合 LOD 层级时，粗瓦片边界的顶点数少于细瓦片，会出现 T-junction，
/// 加上地形起伏后可能漏出背景。Cesium 用 `skirtHeight` 把每条边向下
/// 拉出一圈「裙子」遮住缝隙。这里对四条边各复制一圈边界顶点，沿
/// **椭球面法线**下沉 `skirt_height` 米（与 Cesium 用
/// `geodeticSurfaceNormal` 一致），UV 与法线直接复制边界顶点，因此
/// 裙边采样的是同一片影像，不会拉出条纹。
///
/// 渲染管线的 `cull_mode: None`，所以裙边条带的绕序不影响可见性；
/// 顶点法线参与方向光着色，复制边界法线可避免裙边出现突兀亮边。
///
/// 高程先乘 `height_exaggeration` 再沿法线抬升，与 Cesium 的
/// `Globe.terrainExaggeration` 口径一致。`skirt_height = 0` 时退化为
/// 无裙边网格，便于 A/B。
pub fn generate_terrain_tile_mesh(
    ellipsoid: &Ellipsoid,
    rect: GeoRect,
    segments: TileSegments,
    data: &HeightmapTerrainData,
    options: TerrainMeshOptions,
) -> Result<Mesh, FormatError> {
    Ok(generate_terrain_tile_mesh_impl(ellipsoid, rect, segments, data, options, false)?.to_mesh())
}

/// 生成带水印通道的地形网格（对标 Cesium 把 `waterMask` 交给材质）。
///
/// 几何与 [`generate_terrain_tile_mesh`] **逐位相同**，唯一区别是多一个
/// `water ∈ [0,1]` 顶点通道：`0` 陆地、`1` 水面。两者共用同一份实现，
/// 所以「带水印」不会引入任何位置/UV/法线差异（测试钉住这一点）。
///
/// 无水印数据时该通道恒为 0，等价于「全陆地」，着色结果与旧路径一致。
pub fn generate_terrain_tile_mesh_with_water(
    ellipsoid: &Ellipsoid,
    rect: GeoRect,
    segments: TileSegments,
    data: &HeightmapTerrainData,
    options: TerrainMeshOptions,
) -> Result<TerrainMesh, FormatError> {
    generate_terrain_tile_mesh_impl(ellipsoid, rect, segments, data, options, true)
}

#[allow(clippy::too_many_arguments)]
fn generate_terrain_tile_mesh_impl(
    ellipsoid: &Ellipsoid,
    rect: GeoRect,
    segments: TileSegments,
    data: &HeightmapTerrainData,
    options: TerrainMeshOptions,
    with_water: bool,
) -> Result<TerrainMesh, FormatError> {
    rect.validate()?;
    TileSegments::new(segments.lon, segments.lat)?;
    TerrainMeshOptions::new(options.skirt_height, options.height_exaggeration)?;

    let lon_n = segments.lon as usize;
    let lat_n = segments.lat as usize;
    let stride = lon_n + 1;
    let a2 = ellipsoid.semi_major * ellipsoid.semi_major;
    let b2 = ellipsoid.semi_minor * ellipsoid.semi_minor;
    if !(a2.is_finite() && b2.is_finite() && a2 > 0.0 && b2 > 0.0) {
        return Err(FormatError::param("椭球参数非法"));
    }
    let with_skirt = options.skirt_height > 0.0;
    let (expected_vertices, expected_triangles) = terrain_mesh_counts(segments, with_skirt);

    let mut lonlat = Vec::with_capacity(segments.vertex_count());
    let mut positions = Vec::with_capacity(segments.vertex_count());
    let mut analytic = Vec::with_capacity(segments.vertex_count());

    for iy in 0..=lat_n {
        let t = iy as f64 / lat_n as f64;
        let lat = if iy == 0 {
            rect.north
        } else if iy == lat_n {
            rect.south
        } else {
            rect.north - t * rect.height()
        };
        let v_local = iy as f64 / lat_n as f64;
        for ix in 0..=lon_n {
            let s = ix as f64 / lon_n as f64;
            let lon = if ix == 0 {
                rect.west
            } else if ix == lon_n {
                rect.east
            } else {
                rect.west + s * rect.width()
            };
            let h = data.sample(ix as f64 / lon_n as f64, v_local);
            if !h.is_finite() {
                return Err(FormatError::param("逐瓦片高程采样得到非有限值"));
            }
            let (sin_lat, cos_lat) = lat.sin_cos();
            let (sin_lon, cos_lon) = lon.sin_cos();
            let unit = DVec3::new(cos_lat * cos_lon, cos_lat * sin_lon, sin_lat);
            let p0 = DVec3::new(
                unit.x * ellipsoid.semi_major,
                unit.y * ellipsoid.semi_major,
                unit.z * ellipsoid.semi_minor,
            );
            let n = DVec3::new(p0.x / a2, p0.y / a2, p0.z / b2).normalize();
            analytic.push(n);
            positions.push(p0 + n * (h * options.height_exaggeration));
            lonlat.push((lon, lat));
        }
    }

    // 主体法线用位置网格的中心差分，山脊与海盆才会真的参与光照。
    let mut normals = Vec::with_capacity(positions.len());
    for iy in 0..=lat_n {
        for ix in 0..=lon_n {
            let ixm = ix.saturating_sub(1);
            let ixp = (ix + 1).min(lon_n);
            let iym = iy.saturating_sub(1);
            let iyp = (iy + 1).min(lat_n);
            let ds = positions[iy * stride + ixp] - positions[iy * stride + ixm];
            let dt = positions[iyp * stride + ix] - positions[iym * stride + ix];
            let n = dt.cross(ds);
            normals.push(if n.length_squared() > 1e-12 {
                n.normalize()
            } else {
                analytic[iy * stride + ix]
            });
        }
    }

    let mut vertices = Vec::with_capacity(expected_vertices);
    for (i, &(lon, lat)) in lonlat.iter().enumerate() {
        let p = positions[i];
        let n = normals[i];
        let [u, v] = global_uv(lon, lat);
        let water = if with_water {
            // 局部 u/v：rect 已经保证不跨 0° 接缝，直接线性映射即可。
            let lu = (lon - rect.west) / rect.width();
            let lv = (rect.north - lat) / rect.height();
            f32::from(data.water_at(lu, lv)) / 255.0
        } else {
            0.0
        };
        vertices.push(TerrainVertex::new(
            [p.x as f32, p.y as f32, p.z as f32],
            [n.x as f32, n.y as f32, n.z as f32],
            [u as f32, v as f32],
            water,
        ));
    }

    let mut indices = Vec::with_capacity(expected_triangles * 3);
    for iy in 0..lat_n {
        for ix in 0..lon_n {
            let top_left = (iy * stride + ix) as u32;
            let top_right = (iy * stride + ix + 1) as u32;
            let bottom_left = ((iy + 1) * stride + ix) as u32;
            let bottom_right = ((iy + 1) * stride + ix + 1) as u32;
            indices.extend_from_slice(&[top_left, bottom_left, top_right]);
            indices.extend_from_slice(&[top_right, bottom_left, bottom_right]);
        }
    }

    if with_skirt {
        // 四条边的主体顶点索引，顺序沿边连续（北/南：西→东；西/东：北→南）。
        let mut edges: Vec<Vec<u32>> = Vec::with_capacity(4);
        edges.push((0..=lon_n).map(|ix| ix as u32).collect());
        edges.push((0..=lon_n).map(|ix| (lat_n * stride + ix) as u32).collect());
        edges.push((0..=lat_n).map(|iy| (iy * stride) as u32).collect());
        edges.push((0..=lat_n).map(|iy| (iy * stride + lon_n) as u32).collect());

        for edge in edges {
            let base = vertices.len() as u32;
            for &src in &edge {
                let v = vertices[src as usize];
                let p = positions[src as usize];
                let n = analytic[src as usize];
                let skirt_p = p - n * options.skirt_height;
                // 裙边继承边界顶点的水印：裙边用来遮相邻瓦片的高程缝隙，
                // 若它突然变「陆地」，海岸线上会出现一圈亮边。
                vertices.push(TerrainVertex::new(
                    [skirt_p.x as f32, skirt_p.y as f32, skirt_p.z as f32],
                    v.normal,
                    v.uv,
                    v.water,
                ));
            }
            for j in 0..edge.len() - 1 {
                let a0 = edge[j];
                let a1 = edge[j + 1];
                let s0 = base + j as u32;
                let s1 = base + (j + 1) as u32;
                indices.extend_from_slice(&[a0, s0, a1]);
                indices.extend_from_slice(&[a1, s0, s1]);
            }
        }
    }

    let mesh = TerrainMesh { vertices, indices };
    mesh.validate()?;
    debug_assert_eq!(mesh.vertex_count(), expected_vertices);
    debug_assert_eq!(mesh.triangle_count(), expected_triangles);
    Ok(mesh)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sphere;

    fn wgs84() -> Ellipsoid {
        Ellipsoid::WGS84
    }

    fn eq_rect() -> GeoRect {
        // 东半球、赤道以北，避开 0° 接缝
        GeoRect::new(0.0, 0.0, FRAC_PI_2, FRAC_PI_2).unwrap()
    }

    #[test]
    fn 水印网格与无水平面逐位一致() {
        use crate::heightmap_terrain::HeightmapTerrainData;
        let rect = GeoRect::new(0.0, 0.0, 0.5, 0.5).unwrap();
        let seg = TileSegments::new(4, 4).unwrap();
        let data = HeightmapTerrainData::new(5, 5, vec![0; 25], Default::default()).unwrap();
        let opts = TerrainMeshOptions::new(500.0, 1.0).unwrap();

        let plain = generate_terrain_tile_mesh(&Ellipsoid::WGS84, rect, seg, &data, opts).unwrap();
        let watered =
            generate_terrain_tile_mesh_with_water(&Ellipsoid::WGS84, rect, seg, &data, opts)
                .unwrap();

        // 几何必须逐位相同：位置、法线、UV、索引
        assert_eq!(plain.vertices.len(), watered.vertices.len());
        for (a, b) in plain.vertices.iter().zip(&watered.vertices) {
            assert_eq!(a.position, b.position);
            assert_eq!(a.normal, b.normal);
            assert_eq!(a.uv, b.uv);
        }
        assert_eq!(plain.indices, watered.indices);
        // 无水印数据时 water 通道恒为 0
        assert!(watered.vertices.iter().all(|v| v.water == 0.0));
        // 降级回默认格式后与无水平面完全相同
        let degraded = watered.to_mesh();
        assert_eq!(degraded.vertices, plain.vertices);
        assert_eq!(degraded.indices, plain.indices);
    }

    #[test]
    fn 水印通道按局部uv采样且裙边继承() {
        use crate::heightmap_terrain::HeightmapTerrainData;
        let rect = GeoRect::new(0.0, 0.0, 0.5, 0.5).unwrap();
        let seg = TileSegments::new(2, 2).unwrap();
        // 2×2 水印：西半水、东半陆（行优先，北→南）
        let mask = vec![255, 0, 255, 0];
        let data = HeightmapTerrainData::new(3, 3, vec![0; 9], Default::default())
            .unwrap()
            .with_water_mask(mask)
            .unwrap();
        let opts = TerrainMeshOptions::new(100.0, 1.0).unwrap();
        let mesh = generate_terrain_tile_mesh_with_water(&Ellipsoid::WGS84, rect, seg, &data, opts)
            .unwrap();

        let wet = mesh.vertices.iter().filter(|v| v.water > 0.5).count();
        assert!(wet > 0, "西半应有水面顶点");
        assert!(wet < mesh.vertices.len(), "东半应有陆地顶点");
        // 裙边顶点数与主体不同但水印必须落在 [0,1]
        assert!(mesh.vertices.iter().all(|v| (0.0..=1.0).contains(&v.water)));
        assert_eq!(TerrainVertex::STRIDE, 36);
    }

    #[test]
    fn 矩形校验拒绝非法输入() {
        assert!(GeoRect::new(0.0, 0.0, 0.0, 1.0).is_err(), "零宽");
        assert!(GeoRect::new(0.0, 1.0, 1.0, 0.0).is_err(), "负高");
        assert!(GeoRect::new(f64::NAN, 0.0, 1.0, 1.0).is_err());
        assert!(GeoRect::new(-4.0, 0.0, 4.0, 1.0).is_err(), "经度越界");
        assert!(GeoRect::new(0.0, -2.0, 1.0, 2.0).is_err(), "纬度越界");
        assert!(GeoRect::new(-0.5, 0.0, 0.5, 1.0).is_err(), "跨 0° 接缝");
        assert!(GeoRect::new(-PI, -FRAC_PI_2, 0.0, FRAC_PI_2).is_ok());
        assert!(GeoRect::new(0.0, -FRAC_PI_2, PI, FRAC_PI_2).is_ok());
    }

    #[test]
    fn 矩形宽高与中心() {
        let r = eq_rect();
        assert!((r.width() - FRAC_PI_2).abs() < 1e-12);
        assert!((r.height() - FRAC_PI_2).abs() < 1e-12);
        let (lon, lat) = r.center();
        assert!((lon - std::f64::consts::FRAC_PI_4).abs() < 1e-12);
        assert!((lat - std::f64::consts::FRAC_PI_4).abs() < 1e-12);
    }

    #[test]
    fn 分段参数校验与计数() {
        assert!(TileSegments::new(0, 4).is_err());
        assert!(TileSegments::new(4, 0).is_err());
        assert!(TileSegments::new(257, 4).is_err());
        let s = TileSegments::new(8, 4).unwrap();
        assert_eq!(s.vertex_count(), 9 * 5);
        assert_eq!(s.triangle_count(), 8 * 4 * 2);
        assert_eq!(s.index_count(), s.triangle_count() * 3);
        assert_eq!(TileSegments::default(), TileSegments::new(16, 16).unwrap());
    }

    #[test]
    fn 全局uv与整球网格一致() {
        // 整球：u = lon/TAU（lon ∈ [0, 2π)），v = (π/2 - lat)/π
        for deg in [-180.0_f64, -90.0, -45.0, 0.0, 45.0, 90.0, 180.0] {
            let lon = deg.to_radians();
            let [u, v] = global_uv(lon, 30.0_f64.to_radians());
            let lon_sphere = lon.rem_euclid(TAU);
            let expected_u = lon_sphere / TAU;
            assert!(
                (u - expected_u).abs() < 1e-12,
                "{deg}°: u={u}, 期望 {expected_u}"
            );
            let expected_v = (FRAC_PI_2 - 30.0_f64.to_radians()) / PI;
            assert!((v - expected_v).abs() < 1e-12);
        }
        // 关键点：0° -> u=0，±180° -> u=0.5，90°W -> u=0.75
        assert!(global_uv(0.0, 0.0)[0].abs() < 1e-15);
        assert!((global_uv(PI, 0.0)[0] - 0.5).abs() < 1e-12);
        assert!((global_uv(-PI, 0.0)[0] - 0.5).abs() < 1e-12);
        assert!((global_uv(-FRAC_PI_2, 0.0)[0] - 0.75).abs() < 1e-12);
        assert!((global_uv(FRAC_PI_2, 0.0)[0] - 0.25).abs() < 1e-12);
    }

    #[test]
    fn 生成网格通过校验且计数正确() {
        let s = TileSegments::new(8, 6).unwrap();
        let m = generate_tile_mesh(&wgs84(), eq_rect(), s).unwrap();
        m.validate().unwrap();
        assert_eq!(m.vertex_count(), s.vertex_count());
        assert_eq!(m.triangle_count(), s.triangle_count());
    }

    #[test]
    fn 顶点在椭球面上且法线为单位椭球法线() {
        let e = wgs84();
        let m = generate_tile_mesh(&e, eq_rect(), TileSegments::new(6, 6).unwrap()).unwrap();
        for v in &m.vertices {
            let p = DVec3::new(
                v.position[0] as f64,
                v.position[1] as f64,
                v.position[2] as f64,
            );
            let n = DVec3::new(p.x / e.semi_major, p.y / e.semi_major, p.z / e.semi_minor);
            assert!((n.length() - 1.0).abs() < 1e-5);
            let gn = DVec3::new(v.normal[0] as f64, v.normal[1] as f64, v.normal[2] as f64);
            assert!((gn.length() - 1.0).abs() < 1e-4);
            // 法线应与解析式一致（而非径向）
            let expected = DVec3::new(
                p.x / (e.semi_major * e.semi_major),
                p.y / (e.semi_major * e.semi_major),
                p.z / (e.semi_minor * e.semi_minor),
            )
            .normalize();
            assert!((gn - expected).length() < 1e-4);
        }
    }

    #[test]
    fn 所有数值有限含极区退化() {
        let e = wgs84();
        let polar = GeoRect::new(0.0, std::f64::consts::FRAC_PI_3, FRAC_PI_2, FRAC_PI_2)
            .expect("合法极区矩形");
        let m = generate_tile_mesh(&e, polar, TileSegments::new(4, 4).unwrap()).unwrap();
        m.validate().unwrap();
        for v in &m.vertices {
            assert!(v.position.iter().all(|x| x.is_finite()));
            assert!(v.normal.iter().all(|x| x.is_finite()));
            assert!(v.uv.iter().all(|x| x.is_finite()));
        }
    }

    #[test]
    fn uv落在对应全局区间() {
        let m = generate_tile_mesh(&wgs84(), eq_rect(), TileSegments::new(8, 8).unwrap()).unwrap();
        // 东半球 0..90°E → u ∈ [0, 0.25]；赤道到北极 → v ∈ [0, 0.5]
        for v in &m.vertices {
            assert!((-1e-6..=0.25 + 1e-6).contains(&v.uv[0]), "u={}", v.uv[0]);
            assert!((-1e-6..=0.5 + 1e-6).contains(&v.uv[1]), "v={}", v.uv[1]);
        }
    }

    #[test]
    fn 与整球网格同经纬度点逐位一致() {
        // 这是最重要的正确性测试：瓦片网格必须是整球网格的一个子集。
        // 取 8×4 整球（经度步长 45°、纬度步长 45°），其顶点
        // (ix=2, iy=1) 对应 lon=90°E、lat=45°N。
        let e = wgs84();
        let seg = sphere::SphereSegments::new(8, 4).unwrap();
        let whole = sphere::generate_ellipsoid(&e, seg).unwrap();
        let stride = seg.lon as usize + 1;
        let reference = whole.vertices[stride + 2];

        // 瓦片矩形恰好覆盖 [45°E, 135°E] × [0°, 90°N]，内部 2×2 分段，
        // 其中心顶点 (ix=1, iy=1) 应落在 lon=90°E、lat=45°N。
        let rect = GeoRect::new(
            std::f64::consts::FRAC_PI_4,
            0.0,
            std::f64::consts::FRAC_PI_4 * 3.0,
            FRAC_PI_2,
        )
        .unwrap();
        let tile = generate_tile_mesh(&e, rect, TileSegments::new(2, 2).unwrap()).unwrap();
        let center = tile.vertices[3 + 1];

        for i in 0..3 {
            assert!(
                (f64::from(center.position[i]) - f64::from(reference.position[i])).abs() < 1e-2,
                "位置[{i}] 不一致：瓦片 {} vs 整球 {}",
                center.position[i],
                reference.position[i]
            );
        }
        assert!((f64::from(center.uv[0]) - f64::from(reference.uv[0])).abs() < 1e-6);
        assert!((f64::from(center.uv[1]) - f64::from(reference.uv[1])).abs() < 1e-6);
    }

    #[test]
    fn 相邻瓦片边界顶点逐位一致() {
        // 用「同一个表达式」构造相邻矩形，模拟 Geographic 剖分：
        // east(x) = -π + (x+1)·dlon 与 west(x+1) 完全相同。
        let e = wgs84();
        let dlon = PI / 4.0;
        let left = GeoRect::new(-PI + 2.0 * dlon, -FRAC_PI_2, -PI + 3.0 * dlon, 0.0).unwrap();
        let right = GeoRect::new(-PI + 3.0 * dlon, -FRAC_PI_2, -PI + 4.0 * dlon, 0.0).unwrap();
        let s = TileSegments::new(4, 4).unwrap();
        let a = generate_tile_mesh(&e, left, s).unwrap();
        let b = generate_tile_mesh(&e, right, s).unwrap();
        let stride = s.lon as usize + 1;

        for iy in 0..=s.lat as usize {
            let va = a.vertices[iy * stride + s.lon as usize]; // 左瓦片右边界
            let vb = b.vertices[iy * stride]; // 右瓦片左边界
            for k in 0..3 {
                assert_eq!(
                    va.position[k], vb.position[k],
                    "行 {iy} 边界位置应逐位一致（分量 {k}）"
                );
                assert_eq!(va.normal[k], vb.normal[k], "行 {iy} 法线应逐位一致");
            }
            assert_eq!(va.uv[0], vb.uv[0], "行 {iy} u 应逐位一致");
            assert_eq!(va.uv[1], vb.uv[1], "行 {iy} v 应逐位一致");
        }
    }

    #[test]
    fn 索引绕序为逆时针() {
        let e = wgs84();
        let m = generate_tile_mesh(&e, eq_rect(), TileSegments::new(4, 4).unwrap()).unwrap();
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
        let face = (b - a).cross(c - a);
        assert!(face.dot(((a + b + c) / 3.0).normalize()) > 0.0);
    }

    #[test]
    fn 非法椭球被拒绝() {
        let bad = Ellipsoid {
            semi_major: 0.0,
            semi_minor: 0.0,
        };
        assert!(generate_tile_mesh(&bad, eq_rect(), TileSegments::default()).is_err());
    }

    #[test]
    fn 结构体字面量绕过分段校验也会被拦住() {
        let bad = TileSegments { lon: 0, lat: 0 };
        assert!(generate_tile_mesh(&wgs84(), eq_rect(), bad).is_err());
    }

    fn terrain() -> crate::terrain::Heightmap {
        crate::terrain::Heightmap::procedural(64, 32, 8000.0).unwrap()
    }

    #[test]
    fn 地形位移沿法线且高程在范围内() {
        let e = wgs84();
        let hm = terrain();
        let s = TileSegments::new(8, 8).unwrap();
        let m = generate_tile_mesh_with_terrain(&e, eq_rect(), s, &hm).unwrap();
        let flat = generate_tile_mesh(&e, eq_rect(), s).unwrap();
        m.validate().unwrap();
        let amp = hm.max_height().abs().max(hm.min_height().abs());
        let mut nonzero = 0;
        for (v, f) in m.vertices.iter().zip(&flat.vertices) {
            let p = DVec3::new(
                v.position[0] as f64,
                v.position[1] as f64,
                v.position[2] as f64,
            );
            let p0 = DVec3::new(
                f.position[0] as f64,
                f.position[1] as f64,
                f.position[2] as f64,
            );
            let n = DVec3::new(f.normal[0] as f64, f.normal[1] as f64, f.normal[2] as f64);
            let d = p - p0;
            let along = d.dot(n);
            assert!(along.abs() <= amp + 1.0, "沿法线高程 {along} 超出范围");
            // 位移必须严格沿椭球面法线，切向分量只来自 f32 舍入。
            assert!((d.length() - along.abs()).abs() < 1.0, "位移应沿法线");
            if along.abs() > 100.0 {
                nonzero += 1;
            }
        }
        assert!(nonzero > m.vertex_count() / 4, "应有明显起伏，而非平坦椭球");
    }

    #[test]
    fn 地形法线为单位向量且朝球外() {
        let m = generate_tile_mesh_with_terrain(
            &wgs84(),
            eq_rect(),
            TileSegments::new(8, 8).unwrap(),
            &terrain(),
        )
        .unwrap();
        for v in &m.vertices {
            let n = DVec3::new(v.normal[0] as f64, v.normal[1] as f64, v.normal[2] as f64);
            let p = DVec3::new(
                v.position[0] as f64,
                v.position[1] as f64,
                v.position[2] as f64,
            );
            assert!(n.is_finite() && p.is_finite());
            assert!((n.length() - 1.0).abs() < 1e-4, "法线长度 {}", n.length());
            assert!(n.dot(p.normalize()) > 0.0, "法线必须朝球外");
        }
    }

    #[test]
    fn 地形路径的uv与索引与无地形完全一致() {
        let e = wgs84();
        let s = TileSegments::new(6, 4).unwrap();
        let a = generate_tile_mesh(&e, eq_rect(), s).unwrap();
        let b = generate_tile_mesh_with_terrain(&e, eq_rect(), s, &terrain()).unwrap();
        assert_eq!(a.indices, b.indices);
        for (i, (va, vb)) in a.vertices.iter().zip(&b.vertices).enumerate() {
            assert_eq!(va.uv, vb.uv, "顶点 {i} UV 不应受地形影响");
        }
    }

    #[test]
    fn 相邻瓦片带地形仍逐位无缝() {
        let e = wgs84();
        let hm = terrain();
        let dlon = PI / 4.0;
        let left = GeoRect::new(-PI + 2.0 * dlon, -FRAC_PI_2, -PI + 3.0 * dlon, 0.0).unwrap();
        let right = GeoRect::new(-PI + 3.0 * dlon, -FRAC_PI_2, -PI + 4.0 * dlon, 0.0).unwrap();
        let s = TileSegments::new(4, 4).unwrap();
        let a = generate_tile_mesh_with_terrain(&e, left, s, &hm).unwrap();
        let b = generate_tile_mesh_with_terrain(&e, right, s, &hm).unwrap();
        let stride = s.lon as usize + 1;
        for iy in 0..=s.lat as usize {
            let va = a.vertices[iy * stride + s.lon as usize];
            let vb = b.vertices[iy * stride];
            for k in 0..3 {
                assert_eq!(va.position[k], vb.position[k], "行 {iy} 边界位置逐位一致");
            }
            assert_eq!(va.uv[0], vb.uv[0]);
            assert_eq!(va.uv[1], vb.uv[1]);
            // 法线不要求逐位一致：边界处各用单侧差分，方向略有差别。
            // 这是全局高程图的已知折衷，位置无缝才是不漏背景的关键。
        }
    }

    #[test]
    fn 极区退化三角形法线仍有限() {
        let e = wgs84();
        let polar = GeoRect::new(0.0, std::f64::consts::FRAC_PI_3, FRAC_PI_2, FRAC_PI_2)
            .expect("合法极区矩形");
        let m = generate_tile_mesh_with_terrain(
            &e,
            polar,
            TileSegments::new(4, 4).unwrap(),
            &terrain(),
        )
        .unwrap();
        m.validate().unwrap();
        for v in &m.vertices {
            assert!(v.position.iter().all(|x| x.is_finite()));
            assert!(v.normal.iter().all(|x| x.is_finite()));
            let n = DVec3::new(v.normal[0] as f64, v.normal[1] as f64, v.normal[2] as f64);
            assert!((n.length() - 1.0).abs() < 1e-4);
        }
    }

    #[test]
    fn 零高程图退化为椭球网格() {
        let e = wgs84();
        let hm = crate::terrain::Heightmap::new(
            4,
            4,
            vec![0; 16],
            crate::terrain::HeightmapStructure::default(),
        )
        .unwrap();
        // 用默认 16×16 分段：弦足够短，差分法线才逼近解析法线。
        // 粗分段下弦方向的离散误差会有十几度，属于几何近似而非 bug。
        let s = TileSegments::new(16, 16).unwrap();
        let a = generate_tile_mesh(&e, eq_rect(), s).unwrap();
        let b = generate_tile_mesh_with_terrain(&e, eq_rect(), s, &hm).unwrap();
        for (va, vb) in a.vertices.iter().zip(&b.vertices) {
            for k in 0..3 {
                assert!(
                    (f64::from(va.position[k]) - f64::from(vb.position[k])).abs() < 1.0,
                    "零高程应与椭球面重合"
                );
            }
            // 差分法线是弦方向的离散近似，粗分段下与解析法线会有小角度
            // 偏差；用夹角余弦判「逼近」，而不是逐分量绝对误差。
            let na = DVec3::from_array([
                va.normal[0] as f64,
                va.normal[1] as f64,
                va.normal[2] as f64,
            ]);
            let nb = DVec3::from_array([
                vb.normal[0] as f64,
                vb.normal[1] as f64,
                vb.normal[2] as f64,
            ]);
            assert!(
                na.dot(nb) > 0.99,
                "零高程时差分法线应逼近解析法线，dot={}",
                na.dot(nb)
            );
        }
    }

    /// 由「只依赖全局经纬度的函数」生成逐瓦片高程数据。
    /// 这正是 `TerrainProvider` 保证相邻瓦片边界共享格点值的方式。
    fn tile_data(rect: GeoRect, width: u32, height: u32) -> HeightmapTerrainData {
        let amp = 8000.0;
        let structure =
            crate::terrain::HeightmapStructure::new(2.0 * amp / f64::from(u16::MAX), -amp).unwrap();
        let mut samples = Vec::with_capacity((width * height) as usize);
        for iy in 0..height {
            let lat = rect.north - (iy as f64 / (height - 1) as f64) * rect.height();
            for ix in 0..width {
                let lon = rect.west + (ix as f64 / (width - 1) as f64) * rect.width();
                let wave = 0.6 * (3.0 * lon + 1.3).sin() * (2.5 * lat).cos()
                    + 0.4 * (7.0 * lon - 0.7).sin() * (5.0 * lat + 0.4).cos();
                let h = amp * wave.clamp(-1.0, 1.0);
                let q = ((h + amp) / (2.0 * amp) * f64::from(u16::MAX))
                    .round()
                    .clamp(0.0, f64::from(u16::MAX)) as u16;
                samples.push(q);
            }
        }
        HeightmapTerrainData::new(width, height, samples, structure).unwrap()
    }

    #[test]
    fn 逐瓦片地形网格含裙边且计数正确() {
        let s = TileSegments::new(4, 3).unwrap();
        let d = tile_data(eq_rect(), 8, 6);
        let opt = TerrainMeshOptions::new(1000.0, 1.0).unwrap();
        let m = generate_terrain_tile_mesh(&wgs84(), eq_rect(), s, &d, opt).unwrap();
        m.validate().unwrap();
        let (v, t) = terrain_mesh_counts(s, true);
        assert_eq!(m.vertex_count(), v);
        assert_eq!(m.triangle_count(), t);
        assert_eq!(m.indices.len(), t * 3);
        assert!(v > s.vertex_count() && t > s.triangle_count());

        let no_skirt = TerrainMeshOptions::new(0.0, 1.0).unwrap();
        let flat = generate_terrain_tile_mesh(&wgs84(), eq_rect(), s, &d, no_skirt).unwrap();
        assert_eq!(flat.vertex_count(), s.vertex_count());
        assert_eq!(flat.triangle_count(), s.triangle_count());
    }

    #[test]
    fn 裙边顶点沿椭球法线下沉且复制uv与法线() {
        let e = wgs84();
        let s = TileSegments::new(4, 4).unwrap();
        let d = tile_data(eq_rect(), 8, 8);
        let skirt = 1500.0;
        let m = generate_terrain_tile_mesh(
            &e,
            eq_rect(),
            s,
            &d,
            TerrainMeshOptions::new(skirt, 1.0).unwrap(),
        )
        .unwrap();
        let stride = s.lon as usize + 1;
        let base = s.vertex_count();
        // 第一条裙边是北边（iy=0，西→东），共 lon_n+1 个顶点。
        for ix in 0..=s.lon as usize {
            let top = m.vertices[ix];
            let bottom = m.vertices[base + ix];
            assert_eq!(top.uv, bottom.uv, "裙边 UV 必须复制边界顶点");
            assert_eq!(top.normal, bottom.normal, "裙边法线必须复制边界顶点");
            let delta = DVec3::new(
                f64::from(top.position[0] - bottom.position[0]),
                f64::from(top.position[1] - bottom.position[1]),
                f64::from(top.position[2] - bottom.position[2]),
            );
            let p0 = DVec3::new(
                f64::from(top.position[0]),
                f64::from(top.position[1]),
                f64::from(top.position[2]),
            );
            let n = DVec3::new(
                p0.x / (e.semi_major * e.semi_major),
                p0.y / (e.semi_major * e.semi_major),
                p0.z / (e.semi_minor * e.semi_minor),
            )
            .normalize();
            assert!(
                (delta.length() - skirt).abs() < 2.0,
                "裙边下沉距离 {} 应约 {skirt}",
                delta.length()
            );
            assert!(delta.dot(n) > 0.0, "顶部减底部应沿外法线方向");
            assert!((delta - n * skirt).length() < 2.0, "下沉应严格沿椭球法线");
        }
        assert_eq!(stride, s.lon as usize + 1);
    }

    #[test]
    fn 高程夸张系数线性放大位移() {
        let e = wgs84();
        let s = TileSegments::new(4, 4).unwrap();
        let d = tile_data(eq_rect(), 8, 8);
        let one = generate_terrain_tile_mesh(
            &e,
            eq_rect(),
            s,
            &d,
            TerrainMeshOptions::new(0.0, 1.0).unwrap(),
        )
        .unwrap();
        let two = generate_terrain_tile_mesh(
            &e,
            eq_rect(),
            s,
            &d,
            TerrainMeshOptions::new(0.0, 2.0).unwrap(),
        )
        .unwrap();
        let flat = generate_tile_mesh(&e, eq_rect(), s).unwrap();
        let mut max_ratio_err = 0.0_f64;
        for ((a, b), f) in one.vertices.iter().zip(&two.vertices).zip(&flat.vertices) {
            for k in 0..3 {
                let h1 = f64::from(a.position[k]) - f64::from(f.position[k]);
                let h2 = f64::from(b.position[k]) - f64::from(f.position[k]);
                if h1.abs() > 50.0 {
                    max_ratio_err = max_ratio_err.max((h2 - 2.0 * h1).abs() / h1.abs());
                }
            }
        }
        assert!(
            max_ratio_err < 0.02,
            "夸张 2× 应让位移翻倍，最大相对误差 {max_ratio_err}"
        );
    }

    #[test]
    fn 相邻瓦片逐位无缝且裙边不破坏边界() {
        let e = wgs84();
        let dlon = PI / 4.0;
        let left = GeoRect::new(-PI + 2.0 * dlon, -FRAC_PI_2, -PI + 3.0 * dlon, 0.0).unwrap();
        let right = GeoRect::new(-PI + 3.0 * dlon, -FRAC_PI_2, -PI + 4.0 * dlon, 0.0).unwrap();
        let s = TileSegments::new(4, 4).unwrap();
        let opt = TerrainMeshOptions::new(1000.0, 1.0).unwrap();
        let a = generate_terrain_tile_mesh(&e, left, s, &tile_data(left, 16, 16), opt).unwrap();
        let b = generate_terrain_tile_mesh(&e, right, s, &tile_data(right, 16, 16), opt).unwrap();
        let stride = s.lon as usize + 1;
        for iy in 0..=s.lat as usize {
            let va = a.vertices[iy * stride + s.lon as usize];
            let vb = b.vertices[iy * stride];
            for k in 0..3 {
                assert_eq!(va.position[k], vb.position[k], "行 {iy} 边界位置逐位一致");
            }
            assert_eq!(va.uv[0], vb.uv[0]);
            assert_eq!(va.uv[1], vb.uv[1]);
        }
    }

    #[test]
    fn 逐瓦片网格选项校验与零高程退化() {
        assert!(TerrainMeshOptions::new(-1.0, 1.0).is_err());
        assert!(TerrainMeshOptions::new(f64::NAN, 1.0).is_err());
        assert!(TerrainMeshOptions::new(0.0, 0.0).is_err());
        assert!(TerrainMeshOptions::new(0.0, -1.0).is_err());
        assert_eq!(
            TerrainMeshOptions::default(),
            TerrainMeshOptions::new(1000.0, 1.0).unwrap()
        );
        let e = wgs84();
        let s = TileSegments::new(16, 16).unwrap();
        let zero = HeightmapTerrainData::new(
            4,
            4,
            vec![0; 16],
            crate::terrain::HeightmapStructure::default(),
        )
        .unwrap();
        let m = generate_terrain_tile_mesh(
            &e,
            eq_rect(),
            s,
            &zero,
            TerrainMeshOptions::new(0.0, 1.0).unwrap(),
        )
        .unwrap();
        let flat = generate_tile_mesh(&e, eq_rect(), s).unwrap();
        for (a, b) in m.vertices.iter().zip(&flat.vertices) {
            for k in 0..3 {
                assert!(
                    (f64::from(a.position[k]) - f64::from(b.position[k])).abs() < 1.0,
                    "零高程逐瓦片网格应回到椭球面"
                );
            }
        }
        assert!(
            generate_terrain_tile_mesh(
                &Ellipsoid {
                    semi_major: 0.0,
                    semi_minor: 0.0
                },
                eq_rect(),
                s,
                &zero,
                TerrainMeshOptions::default(),
            )
            .is_err()
        );
    }
}
