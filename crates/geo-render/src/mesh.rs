//! 瓦片网格生成：把 [`TileKey`] 变成可直接上传 GPU 的顶点 + 索引。
//!
//! 对应 rocky `src/rocky/vsg/` 的几何组织（Geometry + 顶点格式的职责划分），
//! 但 v2 这里只做「无地形」这一条路径：顶点在**单位球**上，半径由 uniform 给。
//!
//! # 三件必须做对的事
//!
//! 1. **顶点 UV 用等距圆柱的全局 UV**（`u = (lon+π)/2π`，`v = (lat+π/2)/π`）。
//!    Mercator → 等距圆柱的换算在片元里做（见 `shaders/earth.wgsl`），
//!    CPU 侧零重投影 —— 这是 v2 相对 v1 的核心改动。
//! 2. **相邻瓦片的共享边顶点必须逐位相同**，否则接缝处会有 1 像素的缝
//!    （背景色渗出来）。做法见 [`lerp_axis`]：端点直接返回 extent 的边界值。
//! 3. **必须生成裙边（skirt）**。相邻层级之间有深度台阶，没有裙边就会从
//!    缝里看到背景色（v1 实测：无地形路径漏了裙边，放大后边缘发黑）。
//!    裙边的做法见 [`build_tile_mesh`]。
//!
//! # 缠绕方向
//!
//! 行（`j`）向南→北、列（`i`）向西→东，三角形按 `(西南, 东南, 西北)` 的
//! 顺序输出。从球外看是**逆时针**，与 wgpu 默认的 `front_face: Ccw` 一致，
//! 所以 [`crate::gpu::CullMode::Back`] 剔的是背面（球内）。有测试逐三角形
//! 检查几何法线朝外。

use crate::gpu::{VertexAttribute, VertexBufferLayout, VertexFormat, VertexStepMode};
use crate::shader::equirect_uv;
use geo_core::TileKey;

/// 一个顶点，与 `earth.wgsl` 的 `VertexIn` 逐字段对应（32 字节）。
///
/// ```text
/// 偏移  大小  字段        @location
///    0    12  position        0    单位球方向（Z 轴指向北极）
///   12    12  normal          1    法线（球面时等于 position）
///   24     8  uv              2    等距圆柱全局 UV
///  ---    32  合计
/// ```
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Vertex {
    /// 单位球上的方向（ECEF 方向，Z 轴指向北极）。半径由 uniform 提供。
    pub position: [f32; 3],
    /// 法线。球面时等于 `position`；椭球时着色器会按 `1/a²` 归一化。
    pub normal: [f32; 3],
    /// **等距圆柱全局 UV**：`u = (lon + π)/2π`，`v = (lat + π/2)/π`。
    pub uv: [f32; 2],
}

impl Vertex {
    /// 顶点字节数。
    pub const SIZE: u32 = 32;
}

/// 顶点缓冲布局（与 [`Vertex`] 逐字节对应，`@location` 顺序即字段顺序）。
pub const VERTEX_ATTRIBUTES: [VertexAttribute; 3] = [
    VertexAttribute {
        location: 0,
        format: VertexFormat::Float32x3,
        offset: 0,
    },
    VertexAttribute {
        location: 1,
        format: VertexFormat::Float32x3,
        offset: 12,
    },
    VertexAttribute {
        location: 2,
        format: VertexFormat::Float32x2,
        offset: 24,
    },
];

/// 传给 [`crate::gpu::PipelineDesc`] 的顶点布局。
pub const VERTEX_BUFFER_LAYOUT: VertexBufferLayout = VertexBufferLayout {
    array_stride: Vertex::SIZE as u64,
    step_mode: VertexStepMode::Vertex,
    attributes: &VERTEX_ATTRIBUTES,
};

/// 一块瓦片的网格（顶点 + 三角形索引）。
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Mesh {
    /// 顶点表。
    pub vertices: Vec<Vertex>,
    /// 三角形索引（每 3 个一组）。
    pub indices: Vec<u32>,
}

impl Mesh {
    /// 由顶点与索引构造。
    pub fn new(vertices: Vec<Vertex>, indices: Vec<u32>) -> Self {
        Self { vertices, indices }
    }

    /// 三角形个数。
    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }

    /// 是否为空网格。
    pub fn is_empty(&self) -> bool {
        self.indices.is_empty()
    }

    /// 网格覆盖的**球面面积**（单位球，球面度）。
    ///
    /// 用球面三角形面积的超额公式（L'Huilier 的等价闭式）：
    ///
    /// ```text
    /// A = 2 * atan2(|a·(b×c)|, 1 + a·b + b·c + c·a)
    /// ```
    ///
    /// 顶点必须理解成单位向量（`position` 已经是单位方向；裙边顶点长度是
    /// `1 - skirt_depth`，会被归一化后再算）。
    ///
    /// 这个量的用途：整块瓦片的解析面积是
    /// `width * (sin(北) - sin(南))`，两者对比就能量化「网格是否覆盖了
    /// 正确的区域、网格化误差有多大」。测试里用它抓「极区瓦片退化」。
    pub fn surface_area(&self) -> f64 {
        let mut total = 0.0;
        for tri in self.indices.as_chunks::<3>().0 {
            let [a, b, c] = [
                self.vertices[tri[0] as usize].position,
                self.vertices[tri[1] as usize].position,
                self.vertices[tri[2] as usize].position,
            ];
            total += spherical_triangle_area(a, b, c);
        }
        total
    }
}

/// 球面三角形面积（单位球），输入不必归一化。
fn spherical_triangle_area(a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> f64 {
    let (a, b, c) = (normalize(a), normalize(b), normalize(c));
    let num = dot(a, cross(b, c)).abs() as f64;
    let den = 1.0 + dot(a, b) as f64 + dot(b, c) as f64 + dot(c, a) as f64;
    2.0 * num.atan2(den)
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn normalize(a: [f32; 3]) -> [f32; 3] {
    let len = dot(a, a).sqrt();
    if len <= 0.0 {
        return [0.0, 0.0, 0.0];
    }
    [a[0] / len, a[1] / len, a[2] / len]
}

/// 网格生成选项。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TileMeshOptions {
    /// 每条边的分段数。`n` 段的网格有 `(n+1)²` 个顶点、`2n²` 个三角形。
    pub segments: u32,
    /// 裙边深度，**相对半径的比例**（0.002 表示向下 0.2% 半径 ≈ 12.8 km）。
    pub skirt_depth: f32,
    /// 是否生成裙边。**无地形路径也必须开**（v1 实测：关掉后接缝露背景）。
    pub include_skirt: bool,
}

impl Default for TileMeshOptions {
    fn default() -> Self {
        Self {
            // 16 段：L0 瓦片（180°×90°）每个三角形跨约 11°，球面面积的
            // 离散误差约 0.2%；对「无地形」的底图足够，且顶点数只有 289。
            segments: 16,
            // 0.002 × 6371 km ≈ 12.7 km。要大于相邻层级的深度台阶，
            // 又要小到不会在掠射角露出裙边本身。
            skirt_depth: 0.002,
            include_skirt: true,
        }
    }
}

/// 生成一块瓦片的网格。
///
/// # 参数
///
/// - `key`：瓦片键，经纬度矩形取自 [`TileKey::extent`]（WebMercator 的
///   纬向边界是非线性的，extent 已经处理好了）。
/// - `opts`：[`TileMeshOptions`]；`segments` 为 0 时按 1 处理。
///
/// # 顶点布局
///
/// ```text
/// [0 .. (n+1)²)              规则网格，行 = 纬度（南→北），列 = 经度（西→东）
/// [(n+1)² .. (n+1)² + 4n)    裙边：沿四条边把边缘顶点向下复制一份
/// ```
///
/// 裙边是**独立的一份顶点**（不共享网格顶点），因为它的位置不同（沿法线
/// 反向下移），共享会破坏网格本身的几何一致性。
///
/// # 裙边的缠绕方向
///
/// 沿四周按「从球外看逆时针」的顺序（南边 西→东、东边 南→北、北边 东→西、
/// 西边 北→南）连成 `4n` 个四边形，每个四边形输出两个三角形
/// `(P_k, Q_k, Q_{k+1})` 与 `(P_k, Q_{k+1}, P_{k+1})`（`P` 是地表顶点、
/// `Q` 是下移后的顶点）。这样裙边墙的法线朝**瓦片外侧**，开启背面剔除时
/// 从任何方向看都不会被剔掉。
///
/// 与 Cesium 的差异（`HeightmapTessellator.computeVertices`，Cesium.js:201991
/// 与 `TerrainProvider.getSkirtIndexCountWithFilledCorners`，Cesium.js:152915）：
/// Cesium 的裙边顶点会跳过四个角、再用 4 个三角形补角；这里不跳角，直接用
/// `4n` 个顶点围一圈，少一段补角逻辑且没有缺口。
pub fn build_tile_mesh(key: TileKey, opts: &TileMeshOptions) -> Mesh {
    let n = opts.segments.max(1) as usize;
    let ext = key.extent();
    let (lon_w, lon_e) = (ext.west(), ext.east());
    let (lat_s, lat_n) = (ext.south(), ext.north());

    let row = n + 1;
    let mut vertices = Vec::with_capacity(row * row + 4 * n);

    for j in 0..=n {
        // 纬度按**纬度**线性插值（不是墨卡托 y）：几何只关心覆盖范围，
        // 影像的对齐由片元里的解析换算负责，与网格怎么分段无关。
        let lat = lerp_axis(lat_s, lat_n, j as f64 / n as f64);
        for i in 0..=n {
            let lon = lerp_axis(lon_w, lon_e, i as f64 / n as f64);
            let dir = unit_dir(lon, lat);
            vertices.push(Vertex {
                position: dir,
                normal: dir,
                uv: equirect_uv(lon, lat),
            });
        }
    }

    let mut indices = Vec::with_capacity(n * n * 6 + 4 * n * 6);
    for j in 0..n {
        for i in 0..n {
            let sw = (j * row + i) as u32;
            let se = sw + 1;
            let nw = ((j + 1) * row + i) as u32;
            let ne = nw + 1;
            // 从球外看逆时针：(西南, 东南, 西北) / (东南, 东北, 西北)。
            indices.extend_from_slice(&[sw, se, nw, se, ne, nw]);
        }
    }

    if opts.include_skirt {
        // NaN 会污染整个顶点表，直接当作 0 处理（等于「只有接缝没有裙边」）。
        let depth = if opts.skirt_depth.is_finite() {
            opts.skirt_depth.clamp(0.0, 0.5) as f64
        } else {
            0.0
        };
        let shrink = (1.0 - depth) as f32;
        let perimeter = perimeter_indices(n);
        let skirt_base = vertices.len() as u32;
        for &bi in &perimeter {
            let p = vertices[bi as usize];
            vertices.push(Vertex {
                position: [
                    p.position[0] * shrink,
                    p.position[1] * shrink,
                    p.position[2] * shrink,
                ],
                // 法线保持地表的：裙边只是「补深度台阶」，不参与光照建模。
                normal: p.normal,
                // UV 与地表边缘一致：裙边上会重复最后一列/行的纹素，正好。
                uv: p.uv,
            });
        }
        let m = perimeter.len();
        for k in 0..m {
            let k1 = (k + 1) % m;
            let top0 = perimeter[k];
            let top1 = perimeter[k1];
            let bot0 = skirt_base + k as u32;
            let bot1 = skirt_base + k1 as u32;
            indices.extend_from_slice(&[top0, bot0, bot1, top0, bot1, top1]);
        }
    }

    Mesh::new(vertices, indices)
}

/// 四条边上的地表顶点索引，按「从球外看逆时针」排列，角点只出现一次。
///
/// 顺序：南边（西→东，不含东南角）→ 东边（南→北，不含东北角）→
/// 北边（东→西，不含西北角）→ 西边（北→南，不含西南角）。共 `4n` 个。
fn perimeter_indices(n: usize) -> Vec<u32> {
    let row = n + 1;
    let mut p = Vec::with_capacity(4 * n);
    for i in 0..n {
        p.push(i as u32); // 南边 j = 0
    }
    for j in 0..n {
        p.push((j * row + n) as u32); // 东边 i = n
    }
    for i in (1..=n).rev() {
        p.push((n * row + i) as u32); // 北边 j = n
    }
    for j in (1..=n).rev() {
        p.push((j * row) as u32); // 西边 i = 0
    }
    p
}

/// 区间插值，**端点原样返回**（`s=0` 给 `a`，`s=1` 给 `b`）。
///
/// 为什么端点单独处理：相邻两块瓦片的共享边必须**逐位相同**才不留缝。
/// 边界值本身是同一个 f64（`Profile::tile_extent` 用同一个表达式算出瓦片 A
/// 的 east 与瓦片 B 的 west），所以「端点直接返回」把无缝这件事变成结构性
/// 保证 —— 即使将来插值公式变了（比如改成按归一化坐标累积），端点也不会
/// 漂移出 1 ulp 的缝。
///
/// 诚实说明（准则 3）：对**当前**的 `tile_extent` 取值，`a + (b-a)*1.0`
/// 恰好逐位等于 `b`（对两个剖分 L0..L9 全量穷举，0 处不一致），所以这条
/// 分支目前等价于纯插值 —— 它是把保证写进代码，不是修一个已存在的 bug。
/// 真正抓 bug 的是测试 `相邻瓦片共享边顶点逐位一致`：任何「东边界收缩一点点
/// 以避免裂缝」的实现都会被它逐位抓住。
fn lerp_axis(a: f64, b: f64, s: f64) -> f64 {
    if s <= 0.0 {
        a
    } else if s >= 1.0 {
        b
    } else {
        a + (b - a) * s
    }
}

/// 经纬度（弧度）→ 单位球方向（Z 轴指向北极，与 geo-core 的 ECEF 一致）。
fn unit_dir(lon: f64, lat: f64) -> [f32; 3] {
    let (sin_lat, cos_lat) = lat.sin_cos();
    let (sin_lon, cos_lon) = lon.sin_cos();
    [
        (cos_lat * cos_lon) as f32,
        (cos_lat * sin_lon) as f32,
        sin_lat as f32,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use geo_core::Profile;

    const PROFILES: [Profile; 2] = [Profile::Geographic, Profile::WebMercator];

    fn opts(n: u32) -> TileMeshOptions {
        TileMeshOptions {
            segments: n,
            ..Default::default()
        }
    }

    /// 顶点数 / 索引数必须与分段数严格对应。
    ///
    /// 量化判据（`n` 段）：
    /// - 顶点 = `(n+1)² + 4n`（带裙边）/ `(n+1)²`（不带）；
    /// - 三角形 = `2n² + 8n`（网格 `2n²` + 裙边一圈 `4n` 个四边形 = `8n` 个
    ///   三角形）/ `2n²`。
    ///
    /// 网格部分漏一条边、裙边少一圈，这里的数字立刻对不上。
    #[test]
    fn 顶点数与索引数与分段数匹配() {
        for n in [1u32, 2, 4, 8, 16] {
            let k = TileKey::new(Profile::Geographic, 4, 5, 3).expect("合法");
            let mesh = build_tile_mesh(k, &opts(n));
            let nn = n as usize;
            assert_eq!(
                mesh.vertices.len(),
                (nn + 1) * (nn + 1) + 4 * nn,
                "n={n} 的顶点数不对"
            );
            assert_eq!(
                mesh.triangle_count(),
                2 * nn * nn + 8 * nn,
                "n={n} 的三角形数不对（网格 2n² + 裙边 8n）"
            );
            assert_eq!(mesh.indices.len(), mesh.triangle_count() * 3);

            let mut plain = opts(n);
            plain.include_skirt = false;
            let mesh = build_tile_mesh(k, &plain);
            assert_eq!(mesh.vertices.len(), (nn + 1) * (nn + 1));
            assert_eq!(mesh.triangle_count(), 2 * nn * nn);
        }
    }

    /// 所有索引必须指向存在的顶点（越界会让整个 draw 崩溃或画花）。
    #[test]
    fn 索引不越界() {
        for p in PROFILES {
            for n in [1u32, 3, 16] {
                let k = TileKey::new(p, 3, 2, 1).expect("合法");
                let mesh = build_tile_mesh(k, &opts(n));
                let len = mesh.vertices.len() as u32;
                assert!(
                    mesh.indices.iter().all(|&i| i < len),
                    "{p:?} n={n} 有越界索引"
                );
            }
        }
    }

    /// **UV 必须落在瓦片的经纬度范围内**，且端点精确等于 extent 的 UV。
    ///
    /// 这抓的是「UV 用局部 0..1 而不是全局等距圆柱」的错误 —— 那种写法每块
    /// 瓦片单独看都正常，但 GPU 侧的换算公式会整体错位。
    #[test]
    fn uv落在瓦片经纬度范围内() {
        for p in PROFILES {
            for level in [0u32, 3, 6] {
                let (nx, ny) = p.tiles_at(level);
                let k = TileKey::new(p, level, nx / 2, ny / 2).expect("合法瓦片");
                let e = k.extent();
                let [u0, v0] = equirect_uv(e.west(), e.south());
                let [u1, v1] = equirect_uv(e.east(), e.north());
                let mesh = build_tile_mesh(k, &opts(4));
                let mut seen_min = [f32::INFINITY; 2];
                let mut seen_max = [f32::NEG_INFINITY; 2];
                for v in &mesh.vertices {
                    for axis in 0..2 {
                        assert!(
                            v.uv[axis].is_finite(),
                            "{p:?} L{level} 出现非有限 UV {:?}",
                            v.uv
                        );
                        seen_min[axis] = seen_min[axis].min(v.uv[axis]);
                        seen_max[axis] = seen_max[axis].max(v.uv[axis]);
                    }
                }
                let expect = [[u0, v0], [u1, v1]];
                for axis in 0..2 {
                    assert!(
                        (seen_min[axis] - expect[0][axis]).abs() < 1e-6,
                        "{p:?} L{level} 轴 {axis} 的 u/v 下界 {} 应为 {}",
                        seen_min[axis],
                        expect[0][axis]
                    );
                    assert!(
                        (seen_max[axis] - expect[1][axis]).abs() < 1e-6,
                        "{p:?} L{level} 轴 {axis} 的 u/v 上界 {} 应为 {}",
                        seen_max[axis],
                        expect[1][axis]
                    );
                }
            }
        }
    }

    /// **相邻瓦片共享边上的顶点坐标必须逐位一致**（`to_bits` 相等）。
    ///
    /// 差一个 ulp 就会出现 1 像素宽的缝，背景色从缝里透出来 —— 在地平线附近
    /// 表现为一条亮线，非常显眼。判据用位比较，不是 epsilon。
    #[test]
    fn 相邻瓦片共享边顶点逐位一致() {
        for p in PROFILES {
            for level in [1u32, 4] {
                let (nx, ny) = p.tiles_at(level);
                let n = 4u32;
                // 东西相邻。
                for y in [0, ny / 2] {
                    for x in 0..nx - 1 {
                        let a = TileKey::new(p, level, x, y).expect("合法");
                        let b = TileKey::new(p, level, x + 1, y).expect("合法");
                        let ma = build_tile_mesh(a, &opts(n));
                        let mb = build_tile_mesh(b, &opts(n));
                        let (na, nb) = (n as usize, n as usize);
                        for j in 0..=nb {
                            let va = ma.vertices[j * (na + 1) + na]; // A 的东边
                            let vb = mb.vertices[j * (nb + 1)]; // B 的西边
                            assert_eq!(
                                va.position.map(f32::to_bits),
                                vb.position.map(f32::to_bits),
                                "{p:?} L{level} x={x}→{} 东西接缝第 {j} 行位置不一致",
                                x + 1
                            );
                            assert_eq!(
                                va.uv.map(f32::to_bits),
                                vb.uv.map(f32::to_bits),
                                "{p:?} L{level} x={x}→{} 东西接缝第 {j} 行 UV 不一致",
                                x + 1
                            );
                        }
                    }
                }
                // 南北相邻。
                for x in [0, nx / 2] {
                    for y in 0..ny - 1 {
                        let a = TileKey::new(p, level, x, y).expect("合法");
                        let b = TileKey::new(p, level, x, y + 1).expect("合法");
                        let ma = build_tile_mesh(a, &opts(n));
                        let mb = build_tile_mesh(b, &opts(n));
                        let na = n as usize;
                        for i in 0..=na {
                            let va = ma.vertices[na * (na + 1) + i]; // A 的北边
                            let vb = mb.vertices[i]; // B 的南边
                            assert_eq!(
                                va.position.map(f32::to_bits),
                                vb.position.map(f32::to_bits),
                                "{p:?} L{level} y={y}→{} 南北接缝第 {i} 列位置不一致",
                                y + 1
                            );
                        }
                    }
                }
            }
        }
    }

    /// **裙边把边缘顶点沿法线负方向下移了 `skirt_depth`**，UV / 法线保持不变。
    ///
    /// 判据是量化的：`|p_skirt| == 1 - depth`（容差 1e-6），且裙边顶点的
    /// `uv` 与它对应的地表顶点**逐位**相同（差一点就会在裙边上看到错位的
    /// 纹素）。
    #[test]
    fn 裙边沿法线下移指定深度() {
        let k = TileKey::new(Profile::Geographic, 5, 40, 20).expect("合法");
        let n = 4u32;
        let depth = 0.01f32;
        let o = TileMeshOptions {
            segments: n,
            skirt_depth: depth,
            include_skirt: true,
        };
        let mesh = build_tile_mesh(k, &o);
        let nn = n as usize;
        let grid = (nn + 1) * (nn + 1);
        assert_eq!(mesh.vertices.len(), grid + 4 * nn);

        // 地表顶点长度必须约等于 1。
        for v in &mesh.vertices[..grid] {
            let len = dot(v.position, v.position).sqrt();
            assert!((len - 1.0).abs() < 1e-5, "地表顶点长度应为 1，实际 {len}");
        }

        let perimeter = perimeter_indices(nn);
        for (k, &bi) in perimeter.iter().enumerate() {
            let top = mesh.vertices[bi as usize];
            let bot = mesh.vertices[grid + k];
            let len = dot(bot.position, bot.position).sqrt();
            assert!(
                (len - (1.0 - depth)).abs() < 1e-6,
                "裙边顶点长度应为 {:.4}，实际 {len}",
                1.0 - depth
            );
            // 方向不变（只是缩短）。
            let top_dir = normalize(top.position);
            let bot_dir = normalize(bot.position);
            for axis in 0..3 {
                assert!(
                    (top_dir[axis] - bot_dir[axis]).abs() < 1e-5,
                    "裙边顶点方向必须与地表一致（轴 {axis}）"
                );
            }
            assert_eq!(bot.uv, top.uv, "裙边顶点的 UV 必须与地表边缘一致");
            assert_eq!(bot.normal, top.normal, "裙边顶点沿用地表法线");
        }
    }

    /// **每块纬度带瓦片的球面面积必须等于解析值** `宽 × (sin 北 - sin 南)`。
    ///
    /// 这条同时抓「行/列方向搞反」（面积会对不上）与「网格覆盖了错误区域」。
    /// 容差 0.5%：16 段时实测离散误差约 0.2%（误差随 `n²` 收敛，见下一条测试）。
    #[test]
    fn 瓦片球面面积等于解析值() {
        for p in PROFILES {
            for level in [1u32, 3] {
                let (nx, ny) = p.tiles_at(level);
                for (x, y) in [(0, 0), (nx / 2, ny / 2), (nx - 1, ny - 1)] {
                    let k = TileKey::new(p, level, x, y).expect("合法");
                    let e = k.extent();
                    let analytic = e.width() * (e.north().sin() - e.south().sin());
                    // 裙边顶点会额外贡献面积，这里只量网格本身。
                    let mut o = opts(16);
                    o.include_skirt = false;
                    let mesh = build_tile_mesh(k, &o);
                    let area = mesh.surface_area();
                    let err = (area - analytic).abs() / analytic;
                    assert!(
                        err < 0.005,
                        "{p:?} L{level}({x},{y}) 面积 {area:.8} 与解析值 {analytic:.8} 相差 {:.3}%",
                        err * 100.0
                    );
                }
            }
        }
    }

    /// **网格化误差必须随分段数收敛**（面积误差按 `n⁻²` 下降）。
    ///
    /// 这条守的是「网格真的在细分球面」：如果实现把位置算成了平面（比如
    /// 直接用 lon/lat 当 xyz），误差不会随 `n` 收敛，甚至反而变大。
    #[test]
    fn 网格误差随分段数收敛() {
        let k = TileKey::new(Profile::Geographic, 2, 1, 1).expect("合法");
        let e = k.extent();
        let analytic = e.width() * (e.north().sin() - e.south().sin());
        let err = |n: u32| {
            let mut o = opts(n);
            o.include_skirt = false;
            let area = build_tile_mesh(k, &o).surface_area();
            (area - analytic).abs() / analytic
        };
        let e8 = err(8);
        let e32 = err(32);
        assert!(e8 > 0.0, "8 段应当有可测量的误差，实际 {e8}");
        assert!(
            e32 < e8 * 0.1,
            "32 段的误差 {e32:.3e} 应小于 8 段 {e8:.3e} 的 1/10（误差应随 n² 收敛）"
        );
    }

    /// **极区瓦片不退化**：面积为正、法线朝外、没有 NaN。
    ///
    /// Geographic 的最南/最北一行在极点处会塌成一个扇面（同一行所有经度
    /// 映射到同一个点），这一行的三角形里有一半是零面积的退化三角形
    /// （Cesium 的 `addRegularGridIndices`，Cesium.js:153007 同样保留它们）。
    /// 所以判据分开写：
    ///
    /// - 总面积 > 0，且等于解析值 `宽 × (1 - sin 南)`（北极带）；
    /// - 所有顶点法线朝外（`normal · position > 0`），没有 NaN；
    /// - 每个**非退化**三角形的几何法线也朝外；
    /// - 退化三角形的个数恰好等于 `n`（每列一个），这是可量化的预期值。
    #[test]
    fn 极区瓦片不退化() {
        let n = 6u32;
        for (y, name) in [(0u64, "南极带"), (3, "北极带")] {
            // Geographic L2：ny = 4，y=0 是最南、y=3 是最北。
            let k = TileKey::new(Profile::Geographic, 2, 1, y).expect("合法");
            let mesh = build_tile_mesh(k, &opts(n));
            let e = k.extent();
            let analytic = e.width() * (e.north().sin() - e.south().sin());
            let area = mesh.surface_area();
            assert!(area > 0.0, "{name} 面积必须为正，实际 {area}");
            let err = (area - analytic).abs() / analytic;
            assert!(
                err < 0.01,
                "{name} 面积 {area} 与解析值 {analytic} 差 {err:.3}"
            );

            let mut degenerate = 0;
            let nn = n as usize;
            for (t, tri) in mesh.indices.as_chunks::<3>().0.iter().enumerate() {
                // 跳过裙边（裙边三角形不在球面上，面积公式不适用）。
                if t >= 2 * nn * nn {
                    break;
                }
                let [a, b, c] = [
                    mesh.vertices[tri[0] as usize].position,
                    mesh.vertices[tri[1] as usize].position,
                    mesh.vertices[tri[2] as usize].position,
                ];
                let cross = cross(sub(b, a), sub(c, a));
                let twice_area = dot(cross, cross).sqrt();
                if twice_area < 1e-9 {
                    degenerate += 1;
                    continue;
                }
                // 几何法线必须与重心同向（朝外）。
                let centroid = [
                    (a[0] + b[0] + c[0]) / 3.0,
                    (a[1] + b[1] + c[1]) / 3.0,
                    (a[2] + b[2] + c[2]) / 3.0,
                ];
                assert!(
                    dot(cross, centroid) > 0.0,
                    "{name} 第 {t} 个三角形的几何法线朝内（缠绕方向反了）"
                );
            }
            assert_eq!(
                degenerate, nn,
                "{name} 的退化三角形应恰好 {nn} 个（极点处每列塌成一个），实际 {degenerate}"
            );
        }
    }

    /// 每个顶点法线都朝外，且等于 `position`（球面法线）。
    ///
    /// 法线朝内会让整个地球变成「夜面」—— 不报错，只是黑。
    #[test]
    fn 顶点法线朝外() {
        for p in PROFILES {
            let k = TileKey::new(p, 3, 4, 2).expect("合法");
            let mesh = build_tile_mesh(k, &opts(8));
            for v in &mesh.vertices {
                let len = dot(v.normal, v.normal).sqrt();
                assert!((len - 1.0).abs() < 1e-5, "法线未归一化：{len}");
                assert!(
                    dot(v.normal, v.position) > 0.0,
                    "{p:?} 有法线朝内的顶点：normal={:?} position={:?}",
                    v.normal,
                    v.position
                );
            }
        }
    }

    /// 两种剖分都能生成合法网格：位置有限、长度约为 1、索引数对。
    ///
    /// 只检查**网格顶点**（前 `(n+1)²` 个）：裙边顶点按设计就是 `1 - depth`
    /// 的长度，混在一起检查会把「裙边正确」误判成「顶点不是单位向量」。
    #[test]
    fn 两种剖分都生成合法网格() {
        let n = 4usize;
        let grid = (n + 1) * (n + 1);
        for p in PROFILES {
            for level in [0u32, 2, 5, 8] {
                let (nx, ny) = p.tiles_at(level);
                for (x, y) in [(0, 0), (nx / 2, ny / 2), (nx - 1, ny - 1)] {
                    let k = TileKey::new(p, level, x, y).expect("合法");
                    let mesh = build_tile_mesh(k, &opts(n as u32));
                    assert!(!mesh.is_empty(), "{p:?} L{level}({x},{y}) 生成了空网格");
                    assert_eq!(mesh.indices.len() % 3, 0);
                    for v in mesh.vertices.iter().take(grid) {
                        assert!(
                            v.position.iter().all(|c| c.is_finite()),
                            "{p:?} L{level}({x},{y}) 顶点含 NaN/inf"
                        );
                        let len = dot(v.position, v.position).sqrt();
                        assert!(
                            (len - 1.0).abs() < 1e-4,
                            "{p:?} L{level}({x},{y}) 顶点长度 {len} 应约为 1"
                        );
                    }
                }
            }
        }
    }

    /// `segments = 0` 要被钳到 1（配置来自上层，不能让网格空掉）。
    ///
    /// n=1 时：4 个网格顶点（2×2）+ 4 个裙边顶点；网格 2 个三角形 +
    /// 裙边一圈 4 个四边形 = 8 个三角形。
    #[test]
    fn 零分段被钳到1() {
        let k = TileKey::new(Profile::Geographic, 1, 0, 0).expect("合法");
        let mesh = build_tile_mesh(k, &opts(0));
        assert_eq!(
            mesh.vertices.len(),
            4 + 4,
            "n=1：4 个网格顶点 + 4 个裙边顶点"
        );
        assert_eq!(mesh.triangle_count(), 2 + 8);
    }

    /// `skirt_depth` 越界/NaN 不能造出坏的顶点表。
    #[test]
    fn 裙边深度非法值时仍然有效() {
        let k = TileKey::new(Profile::Geographic, 2, 1, 1).expect("合法");
        for depth in [f32::NAN, f32::INFINITY, -1.0, 5.0] {
            let o = TileMeshOptions {
                segments: 2,
                skirt_depth: depth,
                include_skirt: true,
            };
            let mesh = build_tile_mesh(k, &o);
            for v in &mesh.vertices {
                assert!(
                    v.position.iter().all(|c| c.is_finite()),
                    "skirt_depth={depth} 造出了非有限顶点"
                );
            }
        }
    }

    /// 顶点布局常量必须与 `Vertex` 的真实大小一致。
    #[test]
    fn 顶点布局与结构体一致() {
        assert_eq!(std::mem::size_of::<Vertex>(), Vertex::SIZE as usize);
        assert_eq!(VERTEX_BUFFER_LAYOUT.array_stride, 32);
        assert_eq!(VERTEX_ATTRIBUTES.len(), 3);
        assert_eq!(VERTEX_ATTRIBUTES[0].offset, 0);
        assert_eq!(VERTEX_ATTRIBUTES[1].offset, 12);
        assert_eq!(VERTEX_ATTRIBUTES[2].offset, 24);
        // 属性总长 == 步长 == `size_of::<Vertex>()`（没有隐式 padding）。
        // 12 + 12 + 8 = 32 = 3*4 + 3*4 + 2*4。
        let total: u64 = VERTEX_ATTRIBUTES.iter().map(|a| a.format.size()).sum();
        assert_eq!(total, VERTEX_BUFFER_LAYOUT.array_stride);
        assert_eq!(total, std::mem::size_of::<Vertex>() as u64);
    }

    /// 所有网格三角形的几何法线朝外（整块瓦片，不只极区）。
    ///
    /// 这条守的是「缠绕方向」：反过来就是整个地球被背面剔除掉，
    /// 画面只剩星空。
    ///
    /// 极点瓦片（`y = ny-1`）的最后一列会有零面积的退化三角形（两个顶点都
    /// 落在极点附近），它们的叉积只是浮点噪声，方向随机 —— 这类三角形会
    /// 被光栅化器直接丢掉，所以先按面积阈值跳过（阈值 1e-9 对应单位球上
    /// 边长约 3e-5 的三角形，比任何真实三角形小两个数量级）。
    #[test]
    fn 三角形缠绕方向朝外() {
        for p in PROFILES {
            for level in [2u32, 5] {
                let (nx, ny) = p.tiles_at(level);
                for (x, y) in [(nx / 2, ny / 2), (0, 0), (nx - 1, ny - 1)] {
                    let k = TileKey::new(p, level, x, y).expect("合法");
                    let nn = 4usize;
                    let mesh = build_tile_mesh(k, &opts(4));
                    for (t, tri) in mesh.indices.as_chunks::<3>().0.iter().enumerate() {
                        if t >= 2 * nn * nn {
                            break; // 裙边另算（它不是球面片）
                        }
                        let [a, b, c] = [
                            mesh.vertices[tri[0] as usize].position,
                            mesh.vertices[tri[1] as usize].position,
                            mesh.vertices[tri[2] as usize].position,
                        ];
                        let cross = cross(sub(b, a), sub(c, a));
                        if dot(cross, cross).sqrt() < 1e-9 {
                            continue; // 退化三角形（极点），光栅化阶段本就丢弃
                        }
                        let centroid = [
                            (a[0] + b[0] + c[0]) / 3.0,
                            (a[1] + b[1] + c[1]) / 3.0,
                            (a[2] + b[2] + c[2]) / 3.0,
                        ];
                        assert!(
                            dot(cross, centroid) > 0.0,
                            "{p:?} L{level}({x},{y}) 第 {t} 个三角形法线朝内：缠绕方向反了"
                        );
                    }
                }
            }
        }
    }

    /// 裙边的几何法线必须朝**瓦片外侧**（否则开背面剔除时裙边消失，接缝重现）。
    ///
    /// 判据说明（这条比地表三角形麻烦）：裙边是一堵**竖直的墙**，法线在切平面
    /// 内，而三角形重心几乎是径向的，所以 `normal · 重心 ≈ 0` —— 拿它判方向
    /// 会得到由浮点噪声决定的随机答案（第一版就是这么写的，实测在 45° 纬度
    /// 上判反）。
    ///
    /// 正确的判据有两条：
    ///
    /// 1. **墙必须竖直**：`|normal · 重心单位向量| < 0.1`；
    /// 2. **墙朝外**：`normal · 瓦片中心方向 < 0`（背对瓦片中心 = 朝瓦片外）。
    #[test]
    fn 裙边法线朝外() {
        for p in PROFILES {
            let k = TileKey::new(p, 4, 8, 4).expect("合法");
            let e = k.extent();
            let center = unit_dir(e.center_lon(), e.center_lat());
            let nn = 4usize;
            let mesh = build_tile_mesh(k, &opts(4));
            let first_skirt_tri = 2 * nn * nn;
            let mut checked = 0;
            for tri in mesh.indices.as_chunks::<3>().0.iter().skip(first_skirt_tri) {
                let [a, b, c] = [
                    mesh.vertices[tri[0] as usize].position,
                    mesh.vertices[tri[1] as usize].position,
                    mesh.vertices[tri[2] as usize].position,
                ];
                let n = normalize(cross(sub(b, a), sub(c, a)));
                let centroid =
                    normalize([a[0] + b[0] + c[0], a[1] + b[1] + c[1], a[2] + b[2] + c[2]]);
                assert!(
                    dot(n, centroid).abs() < 0.1,
                    "裙边三角形的法线偏离切平面太远（|n·r| = {}），说明它没竖直",
                    dot(n, centroid).abs()
                );
                assert!(
                    dot(n, center) < 0.0,
                    "裙边三角形朝瓦片内侧：从外侧看会被背面剔除掉"
                );
                checked += 1;
            }
            assert_eq!(checked, 4 * nn * 2, "裙边三角形数应为 4n*2");
        }
    }

    fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
        [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
    }
}
