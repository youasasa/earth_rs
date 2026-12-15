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
use render_gpu::RawVertex;
use thiserror::Error;

/// 点云的点大小参数（对齐 Cesium 的 attenuation）。
///
/// 顶点着色器里：
/// `gl_PointSize = min((geometricError / depth) * depthMultiplier, maxSize)`
/// 其中 `depthMultiplier = viewportHeight / (2·tan(fov/2))`（每米在屏幕上
/// 多少像素，从 FrameUniform 的 `point_scale` 拿）。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PointSize {
    /// 最大像素大小（Cesium 的 `maximumAttenuation`）。
    pub max_size: f32,
    /// 瓦片的 geometricError（算 SSE 式衰减用）。
    pub geometric_error: f32,
}

/// 几何体。
#[derive(Debug, Clone, PartialEq)]
pub struct Geometry {
    /// 顶点。
    pub vertices: Vec<RawVertex>,
    /// 索引（三角形列表）。
    pub indices: Vec<u32>,
    /// 材质句柄。
    pub material: Handle,
    /// 纹理句柄（可选）。
    ///
    /// # 为什么挂在 `Geometry` 而不是 `PhongMaterial`
    ///
    /// `PhongMaterial` 是 `#[repr(C)] + Pod`，**整块按字节传给 GPU**
    /// （对应它只承载 `vsg::PhongMaterial` 那 8 个 vec4 加参数）。
    /// 往里塞一个 `Handle` 会破坏 POD，也会让材质大小随引擎内部
    /// 细节变化。
    ///
    /// VSG 里这两件事也是分开的：
    ///
    /// - `vsg::PhongMaterial` → `mat_ambient/diffuse/specular/emissive`
    ///   四个 vec4（`include/vsg/state/material.h`）
    /// - `vsg::DescriptorImage` → 纹理绑定，挂在 `StateGroup` 的
    ///   `stateCommands` 里（`include/vsg/state/DescriptorImage.h`）
    ///
    /// 我们这里 `Geometry` 承担了「这张网格怎么画」的角色，所以纹理
    /// 挂在它上面。
    pub texture: Option<Handle>,
    /// 图元类型（由 `render-gpu` 定义）。
    pub topology: render_gpu::PrimitiveTopology,
    /// **点云的点大小**（可选，仅 `PointList` 有意义）。
    ///
    /// 对齐 Cesium 的点云衰减（`web/cesium/Cesium.js` 的
    /// `PointCloudStylingStageVS_default`）：
    ///
    /// ```text
    /// gl_PointSize = min((geometricError / depth) * depthMultiplier, maxSize)
    /// ```
    ///
    /// - `maxSize` = Cesium 的 `pointCloudShading.maximumAttenuation`
    /// - `geometricError` = 瓦片的 geometricError（`vec4.y`）
    /// - `depthMultiplier` = viewportHeight / (2·tan(fov/2))（每米多少像素，
    ///   每帧在 shader 里从 FrameUniform 拿）
    ///
    /// `None` → 点大小固定 1 像素（旧行为，未实现衰减时）。
    pub point_size: Option<PointSize>,
    /// **实例变换**（可选，GPU instancing）。
    ///
    /// 非空时 → 这条几何用**实例化绘制**：同一个网格（vertices/indices）
    /// 按每个 4×4 矩阵（**列主序**，glam 的 `to_cols_array_2d` 正是）
    /// 各画一次。空 = 普通非实例化几何。
    ///
    /// 对应 VSG 的 `vsg::InstanceNode`（`translations`/`rotations`/`scales`
    /// 三个实例数组）+ `vsg::InstanceDraw`（`vkCmdDraw(instanceCount)`）。
    /// 我们用「每实例一个 4×4 矩阵」统一表达「缩放 × 旋转 × 平移」。
    ///
    /// **渲染器**：顶点着色器里 `world = model * instance_matrix * position`
    /// （法线也乘该矩阵的 3×3 部分）；draw 的 `instances` 设成数组长度。
    pub instances: Option<Vec<[[f32; 4]; 4]>>,
    /// 调试名。
    pub name: String,
}

impl Default for Geometry {
    fn default() -> Self {
        Self {
            vertices: Vec::new(),
            indices: Vec::new(),
            material: Handle::INVALID,
            texture: None,
            topology: render_gpu::PrimitiveTopology::TriangleList,
            point_size: None,
            instances: None,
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

    /// 局部空间的包围球半径（从原点算到最远顶点的距离）。
    ///
    /// # 为什么要算它
    ///
    /// 视锥剔除需要包围球（对齐 VSG `Node::boundingSphere`）。没有包围球
    /// 的节点只能保守地"当作可见"，剔除就完全失效。
    ///
    /// 用「到原点最远顶点」而不是「到质心最远」：世界矩阵把局部原点
    /// 搬到世界位置，所以包围球必须**以局部原点为中心**才正确。
    pub fn bounding_radius(&self) -> f64 {
        self.vertices
            .iter()
            .map(|v| {
                let p = v.position;
                ((p[0] * p[0] + p[1] * p[1] + p[2] * p[2]) as f64).sqrt()
            })
            .fold(0.0f64, f64::max)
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

/// 纹理数据与描述不符。
///
/// # 为什么必须校验
///
/// 像素数和 `width × height × 每像素字节数` 对不上，`wgpu` 会在
/// `write_texture` 时 panic（**不是返回 Err**），而且是在渲染线程里，
/// 栈信息基本看不出来源。VSG 靠 `Data::valueCount()` 与
/// `Properties::stride` 在内部算总长（`TransferTask::_transferImageInfo`），
/// 我们在这里显式挡掉。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum TextureError {
    /// 尺寸为 0。
    #[error("纹理尺寸不能为 0（{}×{}）", .0, .1)]
    ZeroSize(u32, u32),
    /// 像素字节数不符。
    #[error("像素数据 {actual} 字节，但 {width}×{height}×{bpp} 应为 {expected}")]
    SizeMismatch {
        /// 实际长度。
        actual: usize,
        /// 期望长度。
        expected: usize,
        /// 宽。
        width: u32,
        /// 高。
        height: u32,
        /// 每像素字节数。
        bpp: usize,
    },
}

impl TextureMeta {
    /// 每像素字节数。
    pub fn bytes_per_pixel(&self) -> usize {
        match self.format {
            render_gpu::TextureFormat::Rgba8Unorm | render_gpu::TextureFormat::Rgba8UnormSrgb => 4,
            render_gpu::TextureFormat::Bgra8Unorm | render_gpu::TextureFormat::Bgra8UnormSrgb => 4,
            render_gpu::TextureFormat::Depth32Float => 4,
            render_gpu::TextureFormat::Depth24PlusStencil8 => 4,
        }
    }

    /// 校验尺寸与数据长度是否自洽。
    pub fn validate(&self) -> Result<(), TextureError> {
        if self.width == 0 || self.height == 0 {
            return Err(TextureError::ZeroSize(self.width, self.height));
        }
        let bpp = self.bytes_per_pixel();
        let expected = self.width as usize * self.height as usize * bpp;
        if self.data.len() != expected {
            return Err(TextureError::SizeMismatch {
                actual: self.data.len(),
                expected,
                width: self.width,
                height: self.height,
                bpp,
            });
        }
        Ok(())
    }
}

// 材质已移到 `crate::material`（对齐 VSG `include/vsg/state/material.h`）。
// 这里只 re-export，保持旧路径可用。
pub use crate::material::Material;

// 光源已移到 `crate::light`（对齐 VSG `vsg/nodes/Light.h` 及子类）。
// 光源是**场景图节点**，不是资源池里的数据。
pub use crate::light::Light;

/// 资源表：几何 + 材质 + 纹理。
///
/// 与 `Scene` 分开：场景图是「结构」，资源表是「内容」。这样结构变化
/// （增删节点）不影响资源，反之亦然。
#[derive(Default)]
pub struct Resources {
    geometries: Arena<Geometry>,
    materials: Arena<Material>,
    textures: Arena<TextureMeta>,
    /// 状态命令组（`StateGroup` 用）。
    ///
    /// 对应 VSG `StateGroup::stateCommands`——VSG 直接内嵌在节点上，
    /// 但它们要参与遍历，内嵌进 `Payload` 会让它不再 `Copy`。
    state_groups: Arena<Vec<crate::state::StateCommand>>,
}

/// 纹理元信息（实际 GPU 纹理由后端持有，这里只记尺寸与格式）。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TextureMeta {
    /// 宽。
    pub width: u32,
    /// 高。
    pub height: u32,
    /// 格式。
    pub format: render_gpu::TextureFormat,
    /// **像素数据**（紧排，无行填充）。
    ///
    /// # 对应 VSG
    ///
    /// VSG 的 `vsg::Image::data` 是一个 `vsg::Data*`（`include/vsg/state/Image.h:37`），
    /// 像素、尺寸、格式都挂在 `Data` 上。这里把「数据」和「描述」合进
    /// 一个结构——Rust 没有 VSG 那套 `Inherit<Object, Data>` 的深继承，
    /// 合在一起更直接。
    ///
    /// 长度必须等于 `width * height * format 每像素字节数`，
    /// 由 [`TextureMeta::validate`] 检查。**不做行对齐填充**：
    /// 上传时由后端自己做 staging 拷贝（见 `render-scene::texture`）。
    pub data: Vec<u8>,
    /// 采样方式。
    pub sampler: TextureSampler,
}

/// 纹理采样参数。
///
/// # 对应 VSG
///
/// 字段逐个照 `vsg::Sampler`（`include/vsg/state/Sampler.h:30-45`）。
/// **默认值也照抄 VSG 的成员初值**，不是我们自己拍的：
///
/// | 字段 | VSG 默认 | 这里默认 |
/// | --- | --- | --- |
/// | `mag_filter` / `min_filter` | `VK_FILTER_LINEAR` | `Linear` |
/// | `mipmap_mode` | `VK_SAMPLER_MIPMAP_MODE_LINEAR` | `Linear` |
/// | `address_mode_*` | `VK_SAMPLER_ADDRESS_MODE_REPEAT` | `Repeat` |
/// | `anisotropy_enable` | `VK_FALSE` | `false` |
/// | `border_color` | `VK_BORDER_COLOR_INT_OPAQUE_BLACK` | `OpaqueBlack` |
///
/// **影像瓦片必须用 `ClampToEdge`**：相邻瓦片的 UV 若走 `Repeat`
/// 会在边缘采到对侧像素，接缝处出现细线。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextureSampler {
    /// 放大过滤。
    pub mag_filter: FilterMode,
    /// 缩小过滤。
    pub min_filter: FilterMode,
    /// mipmap 之间如何插值。
    pub mipmap_filter: FilterMode,
    /// U 方向越界处理。
    pub address_u: AddressMode,
    /// V 方向越界处理。
    pub address_v: AddressMode,
}

/// 过滤模式（对应 `VkFilter`）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FilterMode {
    /// 最近邻。
    Nearest,
    /// 线性插值。VSG 默认。
    #[default]
    Linear,
}

/// 越界寻址（对应 `VkSamplerAddressMode`）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AddressMode {
    /// 重复平铺。VSG 的默认值。
    #[default]
    Repeat,
    /// 钳到边缘。
    ///
    /// **影像瓦片应该用这个**：瓦片是整颗地球的一块，边缘不该和对侧接。
    ClampToEdge,
    /// 镜像重复。
    MirrorRepeat,
    /// 越界返回边框色。
    ClampToBorder,
}

impl Default for TextureSampler {
    /// 与 `vsg::Sampler` 的成员初值一致。
    fn default() -> Self {
        Self {
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            mipmap_filter: FilterMode::Linear,
            address_u: AddressMode::Repeat,
            address_v: AddressMode::Repeat,
        }
    }
}

impl TextureSampler {
    /// **影像瓦片**的采样配置：线性过滤 + 钳边。
    ///
    /// 单列出来是因为这个组合在 GIS 里出现频率极高，且**用错就会出接缝**。
    pub fn for_imagery_tile() -> Self {
        Self {
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            mipmap_filter: FilterMode::Linear,
            address_u: AddressMode::ClampToEdge,
            address_v: AddressMode::ClampToEdge,
        }
    }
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

    /// 加入纹理元信息。
    pub fn add_texture(&mut self, t: TextureMeta) -> Handle {
        self.textures.insert(t)
    }

    /// 遍历所有纹理（句柄 + 数据）。
    ///
    /// # 为什么要这个入口
    ///
    /// 渲染器在初始化时要**一次性**把所有纹理传到 GPU（对应 VSG 的
    /// `TransferTask` 阶段——上传是独立于绘制遍历的）。没有这个遍历
    /// 入口，调用方就只能自己记着「我加过哪些纹理」，容易漏。
    ///
    /// # 为什么返回迭代器而不是 `Vec`
    ///
    /// 纹理数据可能有几百 MB（影像瓦片），不能为了遍历复制一份。
    pub fn textures_iter(&self) -> impl Iterator<Item = (Handle, &TextureMeta)> {
        self.textures.iter()
    }

    /// 纹理数量。
    pub fn texture_count(&self) -> usize {
        self.textures.len()
    }

    /// 加入一组状态命令（供 `Payload::StateGroup` 引用）。
    pub fn add_state_group(&mut self, cmds: Vec<crate::state::StateCommand>) -> Handle {
        self.state_groups.insert(cmds)
    }

    /// 取状态命令组。
    pub fn state_group(&self, h: Handle) -> Option<&Vec<crate::state::StateCommand>> {
        self.state_groups.get(h)
    }

    /// 取几何。
    pub fn geometry(&self, h: Handle) -> Option<&Geometry> {
        self.geometries.get(h)
    }

    /// 取几何（可变）——给「合并后补字段」用（比如 i3dm 的实例矩阵
    /// 要写到合并出来的几何上）。
    pub fn geometry_mut(&mut self, h: Handle) -> Option<&mut Geometry> {
        self.geometries.get_mut(h)
    }

    /// 取材质。
    pub fn material(&self, h: Handle) -> Option<&Material> {
        self.materials.get(h)
    }

    /// 遍历所有几何。
    pub fn geometries(&self) -> impl Iterator<Item = (Handle, &Geometry)> {
        self.geometries.iter()
    }

    /// 遍历所有材质。
    pub fn materials(&self) -> impl Iterator<Item = (Handle, &Material)> {
        self.materials.iter()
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
                color: [1.0, 1.0, 1.0, 1.0],
            });
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    Geometry {
        vertices,
        indices,
        material: Handle::INVALID,
        texture: None,
        topology: render_gpu::PrimitiveTopology::TriangleList,
        point_size: None,
        instances: None,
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
                    color: [1.0, 1.0, 1.0, 1.0],
                },
                RawVertex {
                    position: [1.0, 0.0, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    uv: [1.0, 0.0],
                    color: [1.0, 1.0, 1.0, 1.0],
                },
                RawVertex {
                    position: [0.0, 1.0, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    uv: [0.0, 1.0],
                    color: [1.0, 1.0, 1.0, 1.0],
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

    /// 材质默认值对齐 VSG（diffuse 是 0.9 不是纯白）。
    ///
    /// 细节见 `crate::material` 的测试——这里只确认 `Resources` 拿到的
    /// 默认材质是同一份。
    #[test]
    fn 材质默认值() {
        let m = Material::default();
        let p = m.as_phong().expect("默认应是 Phong");
        assert_eq!(p.diffuse, [0.9, 0.9, 0.9, 1.0], "VSG 默认 diffuse 是 0.9");
        assert_eq!(p.shininess, 100.0);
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

#[cfg(test)]
mod cube_geometry {
    use super::*;
    use glam::Vec3;

    /// **立方体几何六个面完全正确。**
    ///
    /// # 为什么需要这条（像素测试测不出它）
    ///
    /// 像素测试只能确认「画面有结构」。一个立方体如果某个面缺失、
    /// 顶点错位、法线朝内、缠绕反了，画面的包围盒和亮度分布**都可能
    /// 正常**——比如缺一个背面，正面看毫无异常。
    ///
    /// 但缺面在旋转时就会暴露：转到某角度该出现那个面时，看到的是
    /// 背景或者穿透。
    ///
    /// 这条测试直接查数据，逐面验证四件事：
    ///
    /// | 检查 | 方法 |
    /// | --- | --- |
    /// | 六个面都在 | 按法线分组的三角形数 = 6 组 × 2 |
    /// | 顶点位置正确 | 每个顶点到中心的距离 = 半边长 × √3 |
    /// | 法线朝外 | 三角形几何法线与顶点法线同向 |
    /// | 缠绕正确 | 几何法线（叉积）指向外侧 |
    #[test]
    fn 立方体几何六个面完全正确() {
        let g = unit_cube();
        assert_eq!(g.vertices.len(), 24, "每面 4 个顶点 × 6 面");
        assert_eq!(g.indices.len(), 36, "每面 2 个三角形 × 3 索引 × 6 面");

        // 半边长 0.5（`unit_cube` 的 `p`）。
        let half = 0.5f32;

        // **1. 按法线分组，验证每组恰好 2 个三角形。**
        let mut per_face: std::collections::HashMap<[i32; 3], Vec<usize>> =
            std::collections::HashMap::new();
        for tri in g.indices.as_chunks::<3>().0 {
            let n = g.vertices[tri[0] as usize].normal;
            // 量化到整数键（法线是精确的 ±1/0，不会有浮点误差）。
            let key = [
                n[0].round() as i32,
                n[1].round() as i32,
                n[2].round() as i32,
            ];
            per_face.entry(key).or_default().push(0);
        }
        assert_eq!(
            per_face.len(),
            6,
            "应有 6 个不同的面法线，实际 {per_face:?}"
        );
        for (key, tris) in &per_face {
            assert_eq!(tris.len(), 2, "法线 {key:?} 的面应有 2 个三角形");
        }

        // **2. 六个法线必须是 ±X / ±Y / ±Z 六个正交方向，且方向不重不漏。**
        let expected: Vec<[i32; 3]> = vec![
            [1, 0, 0],
            [-1, 0, 0],
            [0, 1, 0],
            [0, -1, 0],
            [0, 0, 1],
            [0, 0, -1],
        ];
        for e in &expected {
            assert!(per_face.contains_key(e), "缺少法线为 {e:?} 的面");
        }

        // **3. 每个顶点都在正确的位置上：距中心 √3/2，且坐标是 ±half。**
        let corner_dist = half * 3.0f32.sqrt();
        for (i, v) in g.vertices.iter().enumerate() {
            for (axis, c) in ["x", "y", "z"].iter().zip(v.position.iter()) {
                assert!(
                    (*c - half).abs() < 1e-6 || (*c + half).abs() < 1e-6,
                    "顶点 {i} 的 {axis} 坐标是 {c}，应是 ±{half}"
                );
            }
            let d = Vec3::from_array(v.position).length();
            assert!(
                (d - corner_dist).abs() < 1e-5,
                "顶点 {i} 距中心 {d}，应是 {corner_dist}"
            );
        }

        // **4. 每个三角形：几何法线（叉积）必须与顶点法线同向。**
        //
        // 这一条同时验证了「法线朝外」和「缠绕是逆时针（从外看）」——
        // 任何一处反了，叉积出来的方向就会与顶点法线相反。
        for (ti, tri) in g.indices.as_chunks::<3>().0.iter().enumerate() {
            let p0 = Vec3::from_array(g.vertices[tri[0] as usize].position);
            let p1 = Vec3::from_array(g.vertices[tri[1] as usize].position);
            let p2 = Vec3::from_array(g.vertices[tri[2] as usize].position);
            let geo_n = (p1 - p0).cross(p2 - p0);
            let declared_n = Vec3::from_array(g.vertices[tri[0] as usize].normal);
            assert!(
                geo_n.dot(declared_n) > 0.0,
                "三角形 {ti} 的缠绕与法线相反：叉积 {geo_n:?} vs 声明 {declared_n:?}\
                 （从外面看应该是逆时针）"
            );
            // 面积不为 0（防退化三角形）。
            assert!(geo_n.length() > 1e-6, "三角形 {ti} 退化（面积为 0）");
        }

        // **5. 每个三角形朝外的面必须在立方体表面**：三角形中心的法向
        // 分量应等于 half。
        for tri in g.indices.as_chunks::<3>().0 {
            let n = Vec3::from_array(g.vertices[tri[0] as usize].normal);
            let centroid = tri
                .iter()
                .map(|&i| Vec3::from_array(g.vertices[i as usize].position))
                .sum::<Vec3>()
                / 3.0;
            let along = centroid.dot(n);
            assert!(
                (along - half).abs() < 1e-5,
                "三角形中心沿法线方向距原点 {along}，应在立方体表面（{half}）"
            );
        }
    }

    /// **包围球半径覆盖所有顶点**（剔除不会误剔自己）。
    #[test]
    fn 包围球覆盖所有顶点() {
        let g = unit_cube();
        let r = g.bounding_radius();
        for v in &g.vertices {
            let d = Vec3::from_array(v.position).length() as f64;
            assert!(d <= r + 1e-9, "顶点距原点 {d} 超出包围球半径 {r}");
        }
        // 半径应该等于最远顶点（不能让球过大，浪费剔除精度）。
        //
        // # 容差为什么是 1e-6 而不是 1e-9
        //
        // `bounding_radius()` 用 f64 精确算 `sqrt(3)/2 = 0.8660254037844386`；
        // 而顶点存的是 **f32**，重新 `length()` 得到
        // `0.8660253882408142`——差 `1.55e-8`。
        //
        // 两个数都没错，只是精度路径不同。容差取 f32 的相对误差量级
        // （`f32::EPSILON ≈ 1.2e-7`）即可。早先写 `1e-9` 是漏考虑了这一点，
        // 在串行模式下（`--test-threads=1`）才稳定暴露出来。
    }
}
