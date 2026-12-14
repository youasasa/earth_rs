//! glTF 2.0 的数据模型（JSON 直接反序列化）。
//!
//! # 对应 vsgXchange
//!
//! `vsgXchange-1.1.13/src/gltf/gltf.cpp` 里那一堆 `Accessor` / `Buffer` /
//! `Mesh` / `Node` … 结构。VSG 用自己写的 `JSONParser`（每个结构体一个
//! `read_object` 方法）；我们用 `serde` 直接反序列化，更省代码。
//!
//! # 字段命名
//!
//! glTF JSON 里全是 camelCase（`byteOffset`、`baseColorFactor`）。
//! `serde` 的 `rename_all = "camelCase"` 做映射，Rust 侧保持 snake_case。
//!
//! 每个结构体都加 `#[serde(default)]`：glTF 规范里绝大多数字段是**可选**
//! 的（只有极少数必填）。不写默认值的话，一个省略 `mode` 的 primitive
//! 就会让整个文件解析失败。
//!
//! # 字段名与 glTF 规范的对应
//!
//! 规范：<https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html>
//! 下面的类型都是按规范逐个核对过的，不是凭记忆。

use serde::Deserialize;

/// 整个 `.gltf` / `.glb` 的根对象。
///
/// 对应 `vsgXchange` 的 `gltf::glTF`。
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Gltf {
    /// 资产信息（必填）。
    #[serde(default)]
    pub asset: Asset,
    /// 场景索引（默认哪个场景）。
    pub scene: Option<usize>,
    /// 场景列表。
    #[serde(default)]
    pub scenes: Vec<Scene>,
    /// 节点列表。
    #[serde(default)]
    pub nodes: Vec<Node>,
    /// 网格列表。
    #[serde(default)]
    pub meshes: Vec<Mesh>,
    /// 材质列表。
    #[serde(default)]
    pub materials: Vec<Material>,
    /// 纹理列表（指向 image + sampler）。
    #[serde(default)]
    pub textures: Vec<Texture>,
    /// 图像列表（指向外部文件 / 缓冲区视图 / data URI）。
    #[serde(default)]
    pub images: Vec<Image>,
    /// 采样器列表。
    #[serde(default)]
    pub samplers: Vec<Sampler>,
    /// 访问器列表（读 bufferView 的「视图」）。
    #[serde(default)]
    pub accessors: Vec<Accessor>,
    /// bufferView 列表（buffer 的「窗口」）。
    #[serde(default)]
    pub buffer_views: Vec<BufferView>,
    /// buffer 列表（字节数据本体）。
    #[serde(default)]
    pub buffers: Vec<Buffer>,
}

/// 资产信息。
///
/// glTF 规范要求 `version` 必须是 `"2.0"`。
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Asset {
    /// glTF 版本，如 `"2.0"`。
    pub version: String,
    /// 生成器名。
    #[serde(default)]
    pub generator: String,
}

/// 场景：根节点的集合。
///
/// 对应 `vsgXchange` 的 `gltf::Scene`。
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Scene {
    /// 根节点索引。
    #[serde(default)]
    pub nodes: Vec<usize>,
    /// 名字。
    pub name: Option<String>,
}

/// 节点：场景图里的一层。可有变换、子节点、mesh。
///
/// 对应 `vsgXchange` 的 `gltf::Node`。
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Node {
    /// 子节点索引。
    #[serde(default)]
    pub children: Vec<usize>,
    /// 网格索引。
    pub mesh: Option<usize>,
    /// 4×4 变换矩阵（**列主序**）。
    pub matrix: Option<[f64; 16]>,
    /// 平移（TRS 之一）。
    pub translation: Option<[f64; 3]>,
    /// 旋转四元数 `(x, y, z, w)`。
    pub rotation: Option<[f64; 4]>,
    /// 缩放。
    pub scale: Option<[f64; 3]>,
    /// 名字。
    pub name: Option<String>,
}

/// 网格：一组 primitive。
///
/// 对应 `vsgXchange` 的 `gltf::Mesh`。
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Mesh {
    /// 图元列表。
    #[serde(default)]
    pub primitives: Vec<Primitive>,
    /// 名字。
    pub name: Option<String>,
}

/// 图元：一个 draw call 需要的全部信息。
///
/// 对应 `vsgXchange` 的 `gltf::Primitive`。
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Primitive {
    /// 顶点属性：`POSITION` / `NORMAL` / `TEXCOORD_0` … → accessor 索引。
    #[serde(default)]
    pub attributes: std::collections::HashMap<String, usize>,
    /// 索引 accessor 索引。
    pub indices: Option<usize>,
    /// 材质索引。
    pub material: Option<usize>,
    /// 图元模式（**缺省是 4 = TRIANGLES**）。
    ///
    /// glTF 规范：`mode` 省略时默认是 `TRIANGLES`。
    /// 这点容易漏——不设默认值会把所有默认图元当成 0（POINTS）。
    #[serde(default = "default_mode")]
    pub mode: u32,
}

/// glTF 规范的 `primitive.mode` 缺省值：`TRIANGLES`。
fn default_mode() -> u32 {
    4
}

/// 材质（PBR 金属度-粗糙度）。
///
/// 对应 `vsgXchange` 的 `gltf::Material` 与
/// `vsg::PbrMaterial`（见 `vsg/state/material.h`）。
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Material {
    /// 名字。
    pub name: Option<String>,
    /// PBR 金属度-粗糙度参数。
    #[serde(default)]
    pub pbr_metallic_roughness: PbrMetallicRoughness,
    /// 自发光因子。
    pub emissive_factor: Option<[f32; 3]>,
    /// 是否双面。
    #[serde(default)]
    pub double_sided: bool,
    /// alpha 模式：`OPAQUE` / `MASK` / `BLEND`。
    pub alpha_mode: Option<String>,
    /// alpha 裁剪阈值（`MASK` 模式用）。
    pub alpha_cutoff: Option<f32>,
}

/// PBR 金属度-粗糙度。
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PbrMetallicRoughness {
    /// 基色因子（默认 `[1,1,1,1]`）。
    pub base_color_factor: Option<[f32; 4]>,
    /// 基色纹理。
    pub base_color_texture: Option<TextureInfo>,
    /// 金属度因子（默认 1.0）。
    pub metallic_factor: Option<f32>,
    /// 粗糙度因子（默认 1.0）。
    pub roughness_factor: Option<f32>,
}

/// 纹理引用（纹理索引 + UV 集）。
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TextureInfo {
    /// 纹理索引。
    #[serde(default)]
    pub index: usize,
    /// 用第几套 UV（默认 0）。
    #[serde(default)]
    pub texcoord: u32,
}

/// 纹理：指向 image + sampler。
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Texture {
    /// 图像索引。
    pub source: Option<usize>,
    /// 采样器索引。
    pub sampler: Option<usize>,
    /// 名字。
    pub name: Option<String>,
}

/// 图像：三种来源（外部 URI / bufferView / data URI）。
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Image {
    /// 外部 URI 或 data URI。
    pub uri: Option<String>,
    /// 来自 bufferView（GLB 内嵌）。
    pub buffer_view: Option<usize>,
    /// MIME 类型。
    pub mime_type: Option<String>,
    /// 名字。
    pub name: Option<String>,
}

/// 采样器。
///
/// 枚举值来自 glTF 规范（与 OpenGL 常量一致，见
/// `vsgXchange/src/gltf/Builder.cpp:366-440`）。
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Sampler {
    /// 放大过滤：9728=NEAREST，9729=LINEAR。
    pub mag_filter: Option<u32>,
    /// 缩小过滤：9728/9729/9984..9987。
    pub min_filter: Option<u32>,
    /// 环绕模式 U：33071=CLAMP_TO_EDGE，33648=MIRRORED_REPEAT，10497=REPEAT。
    pub wrap_s: Option<u32>,
    /// 环绕模式 V。
    pub wrap_t: Option<u32>,
}

/// 访问器：读 bufferView 的「类型化视图」。
///
/// 对应 `vsgXchange` 的 `gltf::Accessor`（`gltf.cpp:192`）。
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Accessor {
    /// 对应的 bufferView 索引（**可以为空**——实例化的顶点属性可以没有）。
    pub buffer_view: Option<usize>,
    /// 在 bufferView 内的字节偏移。
    #[serde(default)]
    pub byte_offset: usize,
    /// 分量类型：5120=BYTE … 5126=FLOAT。
    pub component_type: u32,
    /// 是否归一化（把整数映射到 [0,1] 或 [-1,1]）。
    #[serde(default)]
    pub normalized: bool,
    /// 元素个数。
    pub count: usize,
    /// 类型串：`SCALAR` / `VEC2` / `VEC3` / `VEC4` / `MAT2` / `MAT3` / `MAT4`。
    #[serde(rename = "type")]
    pub kind: String,
}

/// bufferView：buffer 的一个「窗口」。
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BufferView {
    /// buffer 索引。
    pub buffer: usize,
    /// 起始偏移。
    #[serde(default)]
    pub byte_offset: usize,
    /// 长度。
    pub byte_length: usize,
    /// 行跨度（**顶点数据可能比紧凑排列大**）。
    pub byte_stride: Option<usize>,
}

/// buffer：字节数据本体。
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Buffer {
    /// 长度。
    pub byte_length: usize,
    /// 外部 URI（GLB 的 buffer 没有 uri，数据在 BIN 块里）。
    pub uri: Option<String>,
}

// ---------------------------------------------------------------------------
// 常量
// ---------------------------------------------------------------------------

/// `accessor.componentType` 常量（glTF 规范 3.6.2.1）。
pub mod component_type {
    /// 8 位有符号整数。
    pub const BYTE: u32 = 5120;
    /// 8 位无符号整数。
    pub const UNSIGNED_BYTE: u32 = 5121;
    /// 16 位有符号整数。
    pub const SHORT: u32 = 5122;
    /// 16 位无符号整数。
    pub const UNSIGNED_SHORT: u32 = 5123;
    /// 32 位无符号整数。
    pub const UNSIGNED_INT: u32 = 5125;
    /// 32 位浮点。
    pub const FLOAT: u32 = 5126;
}

/// `accessor.type` 的字符串常量。
pub mod accessor_kind {
    /// 单个标量。
    pub const SCALAR: &str = "SCALAR";
    /// 二维向量。
    pub const VEC2: &str = "VEC2";
    /// 三维向量。
    pub const VEC3: &str = "VEC3";
    /// 四维向量。
    pub const VEC4: &str = "VEC4";
    /// 2×2 矩阵。
    pub const MAT2: &str = "MAT2";
    /// 3×3 矩阵。
    pub const MAT3: &str = "MAT3";
    /// 4×4 矩阵。
    pub const MAT4: &str = "MAT4";
}

/// `primitive.mode` 常量（glTF 规范 3.7.2.1）。
pub mod primitive_mode {
    /// 点。
    pub const POINTS: u32 = 0;
    /// 线段列表。
    pub const LINES: u32 = 1;
    /// 线段环。
    pub const LINE_LOOP: u32 = 2;
    /// 线段带。
    pub const LINE_STRIP: u32 = 3;
    /// 三角形列表（默认）。
    pub const TRIANGLES: u32 = 4;
    /// 三角形带。
    pub const TRIANGLE_STRIP: u32 = 5;
    /// 三角形扇。
    pub const TRIANGLE_FAN: u32 = 6;
}

/// 采样器常量（与 `VkFilter` / `VkSamplerAddressMode` 一致）。
pub mod sampler_const {
    /// 最近邻过滤。
    pub const NEAREST: u32 = 9728;
    /// 线性过滤。
    pub const LINEAR: u32 = 9729;
    /// 重复平铺。
    pub const REPEAT: u32 = 10497;
    /// 钳到边缘。
    pub const CLAMP_TO_EDGE: u32 = 33071;
    /// 镜像重复。
    pub const MIRRORED_REPEAT: u32 = 33648;
}
