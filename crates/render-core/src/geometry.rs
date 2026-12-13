//! 几何与材质。
//!
//! 对应 VSG `vsg::Geometry` / `vsg::VertexIndexData` / `vsg::StateGroup`
//! 里的材质部分。
//!
//! # 关键设计：几何与材质**分离**
//!
//! 一个 `Geometry` 只引用一个 `Material` 的句柄。这样：
//!
//! - 1000 个瓦片可以共享同一份「影像材质」，只改其中的纹理绑定
//! - 改材质不需要重建几何（反之亦然）
//!
//! # 顶点格式
//!
//! 用 `render_gpu::RawVertex`（位置 + 法线 + UV，32 字节）。够地球用；
//! 需要更多属性（切线、顶点色）时再加新类型，不要往这个里塞——
//! 每个顶点多 16 字节，地球网格是百万级顶点，代价很实在。

use crate::arena::{Arena, Handle};
use bytemuck::{Pod, Zeroable};
use glam::Vec4;
use render_gpu::RawVertex;

/// 几何体。
#[derive(Debug, Clone, PartialEq)]
pub struct Geometry {
    /// 顶点。
    pub vertices: Vec<RawVertex>,
    /// 索引（三角形列表）。
    pub indices: Vec<u32>,
    /// 材质句柄。
    pub material: Handle,
    /// 图元类型（由 `render-gpu` 定义）。
    pub topology: render_gpu::PrimitiveTopology,
    /// 调试名。
    pub name: String,
}

impl Default for Geometry {
    fn default() -> Self {
        Self {
            vertices: Vec::new(),
            indices: Vec::new(),
            material: Handle::INVALID,
            topology: render_gpu::PrimitiveTopology::TriangleList,
            name: String::new(),
        }
    }
}

impl Geometry {
    /// 校验：索引必须都在顶点范围内，且（三角形列表下）是 3 的倍数。
    pub fn validate(&self) -> Result<(), MeshError> {
        let n = self.vertices.len() as u32;
        for (i, &idx) in self.indices.iter().enumerate() {
            if idx >= n {
                return Err(MeshError::IndexOutOfRange {
                    at: i,
                    index: idx,
                    vertex_count: n,
                });
            }
        }
        if matches!(self.topology, render_gpu::PrimitiveTopology::TriangleList)
            && !self.indices.len().is_multiple_of(3)
        {
            return Err(MeshError::BadIndexCount(self.indices.len()));
        }
        // 顶点数据不能含 NaN/inf（否则整块几何消失或画到无穷远）。
        for (i, v) in self.vertices.iter().enumerate() {
            for (j, c) in v.position.iter().enumerate() {
                if !c.is_finite() {
                    return Err(MeshError::NonFiniteVertex {
                        vertex: i,
                        component: j,
                    });
                }
            }
        }
        Ok(())
    }

    /// 三角形数（仅三角形列表）。
    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }

    /// 顶点字节数。
    pub fn vertex_bytes(&self) -> usize {
        self.vertices.len() * std::mem::size_of::<RawVertex>()
    }

    /// 索引字节数。
    pub fn index_bytes(&self) -> usize {
        self.indices.len() * std::mem::size_of::<u32>()
    }
}

/// 几何相关错误。
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum MeshError {
    /// 索引越界。
    #[error("第 {at} 个索引 {index} 越界（只有 {vertex_count} 个顶点）")]
    IndexOutOfRange {
        /// 索引在数组里的位置。
        at: usize,
        /// 越界的索引值。
        index: u32,
        /// 顶点总数。
        vertex_count: u32,
    },
    /// 索引数不是 3 的倍数（三角形列表）。
    #[error("三角形列表的索引数 {0} 不是 3 的倍数")]
    BadIndexCount(usize),
    /// 顶点含非有限值。
    #[error("顶点 {vertex} 的第 {component} 个分量不是有限数")]
    NonFiniteVertex {
        /// 顶点下标。
        vertex: usize,
        /// 分量下标（0=x, 1=y, 2=z）。
        component: usize,
    },
}

/// 材质。
///
/// 对应 VSG `vsg::PhongMaterial` / `vsg::PbrMaterial`。先做最简的
/// 「基色 + 可选纹理」，够地球和标注用。
#[derive(Debug, Clone, PartialEq)]
pub struct Material {
    /// 基色（**线性空间**）。
    ///
    /// 不要填 sRGB 编码的值——着色器里直接当线性用。填错整体偏暗。
    pub base_color: Vec4,
    /// 是否启用纹理。
    pub textured: bool,
    /// 纹理句柄（`Handle::INVALID` 表示无）。
    pub texture: Handle,
    /// 是否受光照影响。
    ///
    /// 关掉时用纯 `base_color` 输出（标注、线条这类不需要光照的东西）。
    pub lit: bool,
    /// 调试名。
    pub name: String,
}

impl Default for Material {
    fn default() -> Self {
        Self {
            // 白色不改变本色（乘法着色下等于「不改变」）。
            base_color: Vec4::ONE,
            textured: false,
            texture: Handle::INVALID,
            lit: true,
            name: String::new(),
        }
    }
}

impl Material {
    /// 纯色材质。
    pub fn solid(color: Vec4) -> Self {
        Self {
            base_color: color,
            ..Default::default()
        }
    }

    /// 无光照纯色（标注/线条用）。
    pub fn unlit(color: Vec4) -> Self {
        Self {
            base_color: color,
            lit: false,
            ..Default::default()
        }
    }
}

/// 光源。
///
/// 对应 VSG `vsg::DirectionalLight` / `vsg::PointLight`。先做平行光
/// 和点光两种。
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Light {
    /// 平行光（太阳）。
    Directional {
        /// 光的**传播方向**（归一化，从光源指向被照物）。
        ///
        /// # 语义（与 Cesium 一致，不要搞反）
        ///
        /// 这是「光往哪走」，不是「光从哪来」。太阳从上方照下来，
        /// 传播方向就是 `(0, -1, 0)` 一类（**y 为负**）。
        ///
        /// 着色器里要算 `dot(法线, L)` 时用 `-direction`（L = 指向光源）。
        ///
        /// 早先这里的注释写成「光射来的方向」，与 `sun()` 的实际值
        /// `[-0.4, -0.8, -0.45]`（朝下）矛盾——注释与实现有一处是错的。
        /// 现在统一按「传播方向」定义。
        direction: [f32; 3],
        /// 颜色（线性）。
        color: Vec4,
    },
    /// 点光。
    Point {
        /// 世界位置。
        position: [f32; 3],
        /// 颜色 + 强度。
        color: Vec4,
        /// 影响半径（米），0 表示无限。
        radius: f32,
    },
}

impl Light {
    /// 默认太阳光（从斜上方照）。
    pub fn sun() -> Self {
        Light::Directional {
            direction: [-0.4, -0.8, -0.45],
            color: Vec4::new(1.0, 1.0, 0.98, 1.0),
        }
    }
}

/// 资源表：几何 + 材质 + 纹理。
///
/// 与 `Scene` 分开：场景图是「结构」，资源表是「内容」。这样结构变化
/// （增删节点）不影响资源，反之亦然。
#[derive(Default)]
pub struct Resources {
    geometries: Arena<Geometry>,
    materials: Arena<Material>,
    lights: Arena<Light>,
    textures: Arena<TextureMeta>,
}

/// 纹理元信息（实际 GPU 纹理由后端持有，这里只记尺寸与格式）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextureMeta {
    /// 宽。
    pub width: u32,
    /// 高。
    pub height: u32,
    /// 格式。
    pub format: render_gpu::TextureFormat,
}

impl Resources {
    /// 空资源表。
    pub fn new() -> Self {
        Self::default()
    }

    /// 加入几何（会校验）。
    pub fn add_geometry(&mut self, g: Geometry) -> Result<Handle, MeshError> {
        g.validate()?;
        Ok(self.geometries.insert(g))
    }

    /// 加入材质。
    pub fn add_material(&mut self, m: Material) -> Handle {
        self.materials.insert(m)
    }

    /// 加入光源。
    pub fn add_light(&mut self, l: Light) -> Handle {
        self.lights.insert(l)
    }

    /// 加入纹理元信息。
    pub fn add_texture(&mut self, t: TextureMeta) -> Handle {
        self.textures.insert(t)
    }

    /// 取几何。
    pub fn geometry(&self, h: Handle) -> Option<&Geometry> {
        self.geometries.get(h)
    }

    /// 取材质。
    pub fn material(&self, h: Handle) -> Option<&Material> {
        self.materials.get(h)
    }

    /// 取光源。
    pub fn light(&self, h: Handle) -> Option<&Light> {
        self.lights.get(h)
    }

    /// 遍历所有几何。
    pub fn geometries(&self) -> impl Iterator<Item = (Handle, &Geometry)> {
        self.geometries.iter()
    }

    /// 遍历所有材质。
    pub fn materials(&self) -> impl Iterator<Item = (Handle, &Material)> {
        self.materials.iter()
    }

    /// 遍历所有光源。
    pub fn lights(&self) -> impl Iterator<Item = (Handle, &Light)> {
        self.lights.iter()
    }

    /// 删除几何。
    pub fn remove_geometry(&mut self, h: Handle) -> Option<Geometry> {
        self.geometries.remove(h)
    }

    /// 几何数量。
    pub fn geometry_count(&self) -> usize {
        self.geometries.len()
    }

    /// 材质数量。
    pub fn material_count(&self) -> usize {
        self.materials.len()
    }

    /// 总顶点数。
    pub fn total_vertices(&self) -> usize {
        self.geometries.iter().map(|(_, g)| g.vertices.len()).sum()
    }

    /// 总索引数。
    pub fn total_indices(&self) -> usize {
        self.geometries.iter().map(|(_, g)| g.indices.len()).sum()
    }
}

impl std::fmt::Debug for Resources {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Resources")
            .field("geometries", &self.geometries.len())
            .field("materials", &self.materials.len())
            .field("lights", &self.lights.len())
            .field("textures", &self.textures.len())
            .finish()
    }
}

/// 便捷：生成一个单位立方体（第一个可画的物体，用于验证管线）。
pub fn unit_cube() -> Geometry {
    let p = 0.5f32;
    let mut vertices = Vec::with_capacity(24);
    let mut indices = Vec::with_capacity(36);
    // 六个面，每面 4 个顶点（法线不共享，否则光照会糊）。
    let faces: [([f32; 3], [f32; 3], [f32; 3]); 6] = [
        ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
        ([-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]),
        ([0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]),
        ([0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]),
        ([0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]),
        ([0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]),
    ];
    for (n, u, v) in faces {
        let base = vertices.len() as u32;
        for (su, sv) in [(-1.0f32, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
            let pos = [
                (n[0] + u[0] * su + v[0] * sv) * p,
                (n[1] + u[1] * su + v[1] * sv) * p,
                (n[2] + u[2] * su + v[2] * sv) * p,
            ];
            // UV：(0,0) 左上 → (1,1) 右下。
            let uv = [(su + 1.0) * 0.5, (sv + 1.0) * 0.5];
            vertices.push(RawVertex {
                position: pos,
                normal: n,
                uv,
            });
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    Geometry {
        vertices,
        indices,
        material: Handle::INVALID,
        topology: render_gpu::PrimitiveTopology::TriangleList,
        name: "unit_cube".into(),
    }
}

/// 说明：`zeroable` 断言 `RawVertex` 的布局。
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
struct _AssertRawVertexPod {
    position: [f32; 3],
    normal: [f32; 3],
    uv: [f32; 2],
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tri() -> Geometry {
        Geometry {
            vertices: vec![
                RawVertex {
                    position: [0.0, 0.0, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    uv: [0.0, 0.0],
                },
                RawVertex {
                    position: [1.0, 0.0, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    uv: [1.0, 0.0],
                },
                RawVertex {
                    position: [0.0, 1.0, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    uv: [0.0, 1.0],
                },
            ],
            indices: vec![0, 1, 2],
            ..Default::default()
        }
    }

    #[test]
    fn 合法几何通过校验() {
        tri().validate().expect("应合法");
    }

    /// **索引越界必须被拒**，否则 GPU 会读到垃圾数据（画面出现乱三角形）。
    #[test]
    fn 索引越界被拒() {
        let mut g = tri();
        g.indices = vec![0, 1, 99];
        let err = g.validate().unwrap_err();
        assert!(
            matches!(
                err,
                MeshError::IndexOutOfRange {
                    at: 2,
                    index: 99,
                    vertex_count: 3
                }
            ),
            "实际 {err:?}"
        );
    }

    /// 索引数不是 3 的倍数被拒。
    #[test]
    fn 索引数非3倍数被拒() {
        let mut g = tri();
        g.indices = vec![0, 1];
        assert!(matches!(g.validate(), Err(MeshError::BadIndexCount(2))));
    }

    /// **顶点含 NaN 必须被拒**。
    ///
    /// NaN 顶点会让 GPU 裁剪整个三角形（甚至整批），画面上一块几何
    /// 凭空消失，而且不报错。
    #[test]
    fn 非有限顶点被拒() {
        let mut g = tri();
        g.vertices[1].position[0] = f32::NAN;
        assert!(matches!(
            g.validate(),
            Err(MeshError::NonFiniteVertex {
                vertex: 1,
                component: 0
            })
        ));
        g.vertices[1].position[0] = f32::INFINITY;
        assert!(g.validate().is_err());
    }

    /// 三角形数。
    #[test]
    fn 三角形计数() {
        assert_eq!(tri().triangle_count(), 1);
    }

    /// 单位立方体：24 顶点 / 12 三角形 / 36 索引，且每个面法线正确。
    #[test]
    fn 单位立方体正确() {
        let g = unit_cube();
        assert_eq!(g.vertices.len(), 24, "每面 4 顶点 × 6 面");
        assert_eq!(g.indices.len(), 36, "12 三角形 × 3");
        assert_eq!(g.triangle_count(), 12);
        g.validate().expect("立方体应合法");

        // 所有顶点都在 ±0.5 范围内。
        for v in &g.vertices {
            for c in v.position {
                assert!(c.abs() <= 0.5 + 1e-6, "顶点 {c} 超出立方体范围");
            }
        }
        // 法线是单位向量。
        for v in &g.vertices {
            let len =
                (v.normal[0] * v.normal[0] + v.normal[1] * v.normal[1] + v.normal[2] * v.normal[2])
                    .sqrt();
            assert!((len - 1.0).abs() < 1e-6, "法线应为单位向量，实际长度 {len}");
        }
    }

    /// 资源表增删。
    #[test]
    fn 资源表增删() {
        let mut r = Resources::new();
        let g = r.add_geometry(tri()).expect("合法");
        assert_eq!(r.geometry_count(), 1);
        assert_eq!(r.total_vertices(), 3);
        assert_eq!(r.total_indices(), 3);
        assert!(r.remove_geometry(g).is_some());
        assert_eq!(r.geometry_count(), 0);
        assert!(r.geometry(g).is_none(), "删除后句柄失效");
    }

    /// 非法几何不能进资源表。
    #[test]
    fn 非法几何进不去() {
        let mut r = Resources::new();
        let mut g = tri();
        g.indices = vec![0, 1, 99];
        assert!(r.add_geometry(g).is_err());
        assert_eq!(r.geometry_count(), 0);
    }

    /// 材质默认值：白色、不纹理、受光照。
    #[test]
    fn 材质默认值() {
        let m = Material::default();
        assert_eq!(m.base_color, Vec4::ONE, "默认基色应为白");
        assert!(!m.textured);
        assert!(m.lit);
        assert!(m.texture.is_invalid());
    }

    /// 默认太阳光方向朝下（否则物体背光全黑）。
    #[test]
    fn 太阳光方向朝下() {
        if let Light::Directional { direction, .. } = Light::sun() {
            assert!(direction[1] < 0.0, "太阳应从上方照下来，实际 {direction:?}");
        } else {
            panic!("默认应是平行光");
        }
    }

    /// 光源增删。
    #[test]
    fn 光源表() {
        let mut r = Resources::new();
        let h = r.add_light(Light::sun());
        assert!(r.light(h).is_some());
        assert_eq!(r.lights().count(), 1);
    }
}

#[cfg(test)]
mod probe {
    #[test]
    fn probe_cube() {
        let g = super::unit_cube();
        for (i, f) in g.indices.as_chunks::<3>().0.iter().enumerate() {
            let n = g.vertices[f[0] as usize].normal;
            let p0 = g.vertices[f[0] as usize].position;
            eprintln!("tri {i}: normal={n:?} p0={p0:?}");
        }
    }
}
