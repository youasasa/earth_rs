//! # earth-formats
//!
//! 几何生成与格式解码。**纯 CPU，零 GPU 依赖。**
//!
//! # 为什么这一层不能碰 GPU
//!
//! 三个理由：
//!
//! 1. **可测试**。解码一段 b3dm 的正确性可以纯 `cargo test` 验证，
//!    不需要显卡、不需要窗口。等出图之后才发现「顶点错位」代价太高。
//! 2. **可并行**。解码跑在 worker 线程上，不该持有可能只能在主线程用的
//!    GPU 对象。
//! 3. **可替换**。将来加 Draco 解压、KTX2 纹理解码，都不影响渲染层。
//!
//! 这一层产出的永远是「内存里的顶点数组 + 索引数组」，
//! 上传到 GPU 是 `earth-renderer` 的事。
//!
//! # 模块
//!
//! | 模块 | 职责 |
//! |---|---|
//! | [`sphere`] | 程序化经纬网格（地球本体、天空球、调试用的球） |
//! | [`imagery`] | 影像数据：`RgbaImage`、P6 PPM 解析、离线程序化世界底图 |
//! | [`tile_mesh`] | 分块瓦片网格：按经纬度矩形剖分，全局 UV，与整球网格逐点一致 |
//! | [`atlas`] | 按瓦片影像的纹理图集：slot 分配、裁切、UV 重映射 |
//! | [`terrain`] | 地形高程数据层：全局量化高程图 + 逐瓦片 `HeightmapTerrainData` |
//! | [`heightmap_terrain`] | 逐瓦片高程数据：`childTileMask`、水印、上采样（Cesium `HeightmapTerrainData`） |
//! | [`tiles3d_json`] | `tileset.json` 解析：包围体 / 变换 / 细化方式 → 遍历层的 `Tileset3D` |
//! | [`glb`] | glTF 2.0 / GLB 几何解析：容器、accessor、节点树、法线补算 |
//! | [`b3dm`] | Batched 3D Model：头部、feature/batch table、内嵌 GLB |
//! | [`terrain_rgb`] | 真实 DEM：Terrain-RGB / Terrarium 瓦片解码与量化 |
//! | [`png`] | 最小 PNG 解码：8 位非隔行 RGB/RGBA/灰度 + 五种反滤波 |
//!
//! 后续会加：`glb`（glTF 2.0）、`b3dm` / `pnts` / `i3dm`、`quantized_mesh`。

pub mod atlas;
pub mod b3dm;
pub mod glb;
pub mod heightmap_terrain;
pub mod i3dm;
pub mod imagery;
pub mod jpeg;
pub mod png;
pub mod pnts;
pub mod sphere;
pub mod terrain;
pub mod terrain_rgb;
pub mod tile_mesh;
pub mod tiles3d_json;

use thiserror::Error;

/// 几何层错误。
#[derive(Debug, Error)]
pub enum FormatError {
    /// 参数非法（段数过小、半径非正等）。
    #[error("几何参数非法：{0}")]
    InvalidParameter(String),

    /// 数据格式不符合规范（文件头错误、字段缺失等）。
    #[error("数据格式错误：{0}")]
    Malformed(String),

    /// 数据要求的必需扩展不被支持。
    ///
    /// 与 [`FormatError::Malformed`] 区分：数据本身没错，是我们能力不够。
    /// 调用方可以据此决定跳过该资产而不是整体失败。
    #[error("不支持的必需扩展：{0}")]
    UnsupportedExtension(String),

    /// 缺少必需的外部资源（例如 glTF 引用的 .bin 或贴图）。
    #[error("缺少外部资源：{0}")]
    MissingResource(String),
}

impl FormatError {
    /// 构造参数错误。
    pub fn param(msg: impl Into<String>) -> Self {
        Self::InvalidParameter(msg.into())
    }
}

/// 顶点。与 WGSL 的 `VertexLayout::PositionNormalUv` 严格对应。
///
/// # 为什么字段顺序不能改
///
/// 这个结构会 `bytemuck` 成字节直接上传，WGSL 侧按
/// `@location(0) position` / `@location(1) normal` / `@location(2) uv`
/// 的顺序读取。改顺序不会报错，只会让法线被当成 UV——
/// 表现为「光照完全错乱」，极难排查。
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Vertex {
    /// 位置。
    pub position: [f32; 3],
    /// 法线（单位向量）。
    pub normal: [f32; 3],
    /// 纹理坐标。`v` 方向与影像瓦片的行方向一致（0 在上）。
    pub uv: [f32; 2],
}

impl Vertex {
    /// 顶点步长（字节）。
    pub const STRIDE: u64 = std::mem::size_of::<Self>() as u64;

    /// 构造顶点。
    pub fn new(position: [f32; 3], normal: [f32; 3], uv: [f32; 2]) -> Self {
        Self {
            position,
            normal,
            uv,
        }
    }
}

/// 带水印通道的顶点（对标 Cesium `HeightmapTerrainData.waterMask` 的渲染侧）。
///
/// # 为什么要与 [`Vertex`] 分开
///
/// `Vertex` 是 32 字节、覆盖全项目的默认格式，几十处调用点都在用它。
/// 为了把水面信息传进着色器而给它加一个字段，会让所有网格多付 4 字节/顶点，
/// 还会让每个已有的绑定布局都要跟着改，属于「为了一个可选特性改动全局」。
/// 这里保留 `Vertex` 逐字节不变，另立一个 36 字节的格式，只在
/// 「地形 provider 且带 waterMask」这条路径上使用。
///
/// 前 8 个 f32 的偏移与 [`Vertex`] **完全一致**，因此拾取 pass 可以
/// 继续用 32 字节步长读取同一块缓冲（它只读 position）。
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct TerrainVertex {
    /// 位置。
    pub position: [f32; 3],
    /// 法线（单位向量）。
    pub normal: [f32; 3],
    /// 纹理坐标（`v` 0 在上，与影像行方向一致）。
    pub uv: [f32; 2],
    /// 水印：`0` = 陆地，`255` = 水面，中间值用于海岸渐进过渡。
    ///
    /// 放在独立的 f32 通道而不是塞进 `uv`（例如 `uv.x > 1` 当标志位），
    /// 是为了不让「UV 越界」这种本来就会出错的状态同时表达两种含义。
    pub water: f32,
}

impl TerrainVertex {
    /// 顶点步长（字节）。
    pub const STRIDE: u64 = std::mem::size_of::<Self>() as u64;

    /// 构造顶点。
    pub fn new(position: [f32; 3], normal: [f32; 3], uv: [f32; 2], water: f32) -> Self {
        Self {
            position,
            normal,
            uv,
            water,
        }
    }

    /// 去掉水印通道，回到默认格式。
    pub fn to_vertex(self) -> Vertex {
        Vertex::new(self.position, self.normal, self.uv)
    }
}

/// 带水印的几何。
#[derive(Debug, Clone, Default)]
pub struct TerrainMesh {
    /// 顶点数组。
    pub vertices: Vec<TerrainVertex>,
    /// 索引数组（三角形列表）。
    pub indices: Vec<u32>,
}

impl TerrainMesh {
    /// 顶点数。
    pub fn vertex_count(&self) -> usize {
        self.vertices.len()
    }

    /// 三角形数。
    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }

    /// 索引越界校验（与 [`Mesh::validate`] 同语义）。
    pub fn validate(&self) -> Result<(), FormatError> {
        if !self.indices.len().is_multiple_of(3) {
            return Err(FormatError::Malformed(format!(
                "索引数 {} 不是 3 的倍数",
                self.indices.len()
            )));
        }
        let n = self.vertices.len() as u32;
        for (i, &idx) in self.indices.iter().enumerate() {
            if idx >= n {
                return Err(FormatError::Malformed(format!(
                    "索引[{i}] = {idx} 越界，顶点数仅 {n}"
                )));
            }
        }
        Ok(())
    }

    /// 丢弃水印通道，降级成默认格式（渲染路径不支持时使用）。
    ///
    /// **只把顶点拍平成 32 字节，索引逐位不变**，所以切换两条路径
    /// 不会造成任何几何差异——这一点由测试钉住。
    pub fn to_mesh(&self) -> Mesh {
        Mesh {
            vertices: self.vertices.iter().map(|v| v.to_vertex()).collect(),
            indices: self.indices.clone(),
        }
    }

    /// 顶点字节视图。
    pub fn vertex_bytes(&self) -> &[u8] {
        bytemuck::cast_slice(&self.vertices)
    }

    /// 索引字节视图。
    pub fn index_bytes(&self) -> &[u8] {
        bytemuck::cast_slice(&self.indices)
    }
}

/// 一段可直接上传 GPU 的几何。
///
/// 索引用 `u32`：地球网格细分到一定程度后顶点数会超过 65535，
/// 用 `u16` 会静默截断。多占一倍带宽换正确性，值得。
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Mesh {
    /// 顶点数组。
    pub vertices: Vec<Vertex>,
    /// 索引数组（三角形列表）。
    pub indices: Vec<u32>,
}

impl Mesh {
    /// 空网格。
    pub fn new() -> Self {
        Self::default()
    }

    /// 顶点数。
    pub fn vertex_count(&self) -> usize {
        self.vertices.len()
    }

    /// 三角形数。
    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }

    /// 是否为空。
    pub fn is_empty(&self) -> bool {
        self.indices.is_empty()
    }

    /// 校验索引是否全部在合法范围内。
    ///
    /// 越界索引在 GPU 上表现为随机几何碎片，部分驱动还会直接
    /// 触发 device lost，且没有清晰报错。所以先在 CPU 侧检查。
    pub fn validate(&self) -> Result<(), FormatError> {
        if !self.indices.len().is_multiple_of(3) {
            return Err(FormatError::Malformed(format!(
                "索引数 {} 不是 3 的倍数",
                self.indices.len()
            )));
        }
        let n = self.vertices.len() as u32;
        for (i, &idx) in self.indices.iter().enumerate() {
            if idx >= n {
                return Err(FormatError::Malformed(format!(
                    "索引[{i}] = {idx} 越界，顶点数仅 {n}"
                )));
            }
        }
        Ok(())
    }

    /// 顶点数据的字节视图。
    pub fn vertex_bytes(&self) -> &[u8] {
        bytemuck::cast_slice(&self.vertices)
    }

    /// 索引数据的字节视图。
    pub fn index_bytes(&self) -> &[u8] {
        bytemuck::cast_slice(&self.indices)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn 顶点布局与wgsl对齐() {
        // 3 + 3 + 2 个 f32 = 32 字节
        assert_eq!(Vertex::STRIDE, 32);
        assert_eq!(std::mem::size_of::<Vertex>(), 32);
    }

    #[test]
    fn 索引越界被捕获() {
        let m = Mesh {
            vertices: vec![Vertex::new([0.0; 3], [0.0; 3], [0.0; 2])],
            indices: vec![0, 1, 0], // 1 越界
        };
        let e = m.validate().unwrap_err();
        assert!(e.to_string().contains("越界"));
    }

    #[test]
    fn 索引数非三倍数被捕获() {
        let m = Mesh {
            vertices: vec![Vertex::new([0.0; 3], [0.0; 3], [0.0; 2])],
            indices: vec![0, 0],
        };
        assert!(m.validate().is_err());
    }

    #[test]
    fn 合法网格通过校验() {
        let m = Mesh {
            vertices: vec![
                Vertex::new([0.0; 3], [0.0; 3], [0.0; 2]),
                Vertex::new([1.0; 3], [0.0; 3], [1.0; 2]),
                Vertex::new([0.0; 3], [1.0; 3], [0.5; 2]),
            ],
            indices: vec![0, 1, 2],
        };
        m.validate().expect("应通过");
        assert_eq!(m.triangle_count(), 1);
    }

    #[test]
    fn 字节视图长度正确() {
        let m = Mesh {
            vertices: vec![Vertex::new([0.0; 3], [0.0; 3], [0.0; 2]); 3],
            indices: vec![0, 1, 2],
        };
        assert_eq!(m.vertex_bytes().len(), 3 * 32);
        assert_eq!(m.index_bytes().len(), 3 * 4);
    }
}
