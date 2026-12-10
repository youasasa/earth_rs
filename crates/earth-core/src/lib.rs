//! # earth-core
//!
//! earth_rs 的最底层：不依赖任何其它 crate，也不依赖 GPU。
//!
//! 这一层只放**全项目共用的约定与契约**，不放实现：
//!
//! - [`compat`]：对 CesiumJS 基线的版本锚点与能力清单。
//! - [`conventions`]：坐标系、单位、矩阵约定。任何上层代码都必须遵守。
//! - [`error`]：跨 crate 的错误基类型与诊断级别。
//!
//! 设计原则：**这一层永远不知道 GPU、网络、平台的存在。**
//! 它只描述“我们认为世界长什么样”，让所有上层对齐同一套语义。

pub mod compat;
pub mod conventions;
pub mod error;

pub use compat::{CESIUM_BASELINE, CompatFeature, CompatStatus};
pub use error::{Diagnostic, DiagnosticLevel, EarthError};
