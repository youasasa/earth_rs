//! `render-gltf` — glTF 2.0 / GLB 加载器（纯 CPU，不碰 GPU）。
//!
//! # 对应 vsgXchange
//!
//! `vsgXchange-1.1.13/src/gltf/` 的两个文件：
//!
//! | 文件 | 职责 | 这里 |
//! | --- | --- | --- |
//! | `gltf.cpp`（1931 行） | JSON 数据模型 + 读取 | [`schema`] + [`glb`] |
//! | `Builder.cpp`（2210 行） | 转成场景图 | [`loader`] |
//!
//! # 为什么是独立 crate 而不是塞进 `render-core`
//!
//! 「glTF 是一种外部格式」——`render-core` 是场景图本身，不该知道
//! 文件格式。VSG 里也是分开的：`vsg` 是场景图，`vsgXchange` 是
//! 格式转换库，它依赖 `vsg` 而不是相反。
//!
//! 同理，本 crate 依赖 `render-core`（`render-gltf` → `render-core`），
//! 反向依赖不允许。
//!
//! # 已支持 / 未支持
//!
//! **已支持**：
//! - `.gltf`（JSON）与 `.glb`（二进制容器）
//! - buffer 三种来源：BIN 块 / data URI / 外部文件
//! - accessor：float / uint / short / byte，含 `byteStride` 与
//!   `byteOffset` 叠加
//! - 顶点属性：POSITION / NORMAL / TEXCOORD_0
//! - 图元模式：TRIANGLES / TRIANGLE_STRIP / LINES / LINE_STRIP / POINTS
//! - 材质：PBR 金属度-粗糙度 → `Material::Pbr`
//! - 纹理：PNG（RGB / RGBA / 灰度 / 调色板 → RGBA8）+ 采样器
//! - 节点变换：matrix（列主序）或 TRS
//!
//! **未支持**（明确记录，不假装有）：
//! - skin / morph target / 动画
//! - 实例化（`EXT_mesh_gpu_instancing`）
//! - 稀疏 accessor（`accessor.sparse`）
//! - KHR_texture_transform / KHR_materials_* 扩展
//! - JPEG / WebP / KTX2 图像
//! - Draco 压缩
//!
//! 遇到不支持的部分，**跳过该图元 / 该纹理并继续**，不会让整份
//! 文件加载失败（调用方能从 `LoadedGltf` 的统计里看出少了什么）。

#![deny(missing_docs)]

pub mod glb;
pub mod loader;
pub mod schema;

pub use glb::{GlbContents, GlbError, parse as parse_glb};
pub use loader::{LoadedGltf, decode_png, load_glb, load_gltf_json};

use thiserror::Error;

/// 加载 glTF 的错误。
#[derive(Debug, Error)]
pub enum GltfError {
    /// GLB 容器解析失败。
    #[error("GLB 解析失败：{0}")]
    Glb(#[from] GlbError),
    /// JSON 解析失败。
    #[error("JSON 解析失败：{0}")]
    Json(#[from] serde_json::Error),
    /// buffer 没有数据（缺 BIN 块也没有 URI）。
    #[error("buffer[{index}] 既没有 BIN 块也没有 uri")]
    MissingBinaryBuffer {
        /// buffer 下标。
        index: usize,
    },
    /// 外部 buffer 文件找不到（或没给 base_dir）。
    #[error("外部 buffer 读不到：{uri}（需要 base_dir）")]
    MissingExternalBuffer {
        /// glTF 里写的 uri。
        uri: String,
    },
    /// primitive 没有 POSITION。
    #[error("primitive {primitive} 缺少 POSITION 属性")]
    MissingPosition {
        /// primitive 下标。
        primitive: usize,
    },
    /// accessor 读不出来（越界 / 不支持的 componentType）。
    #[error("accessor[{index}] 读取失败（越界或不支持的类型）")]
    BadAccessor {
        /// accessor 下标。
        index: usize,
    },
    /// 几何校验不通过（索引越界之类）。
    #[error("几何非法：{0}")]
    InvalidGeometry(String),
    /// data URI 格式非法。
    #[error("data URI 格式非法")]
    BadDataUri,
}
