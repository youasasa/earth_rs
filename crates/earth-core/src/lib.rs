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
//!
//! # 安全性保证：全项目零 `unsafe`
//!
//! 本 crate 及所有上层 crate 都在 `Cargo.toml` 中继承
//! `[lints] rust.unsafe_code = "deny"`，**写任何一个 `unsafe` 块都会编译失败**。
//!
//! 这不是「目前恰好没有」，而是有强制机制保证的持续约束：
//!
//! ```text
//! // 任何 crate 里写下面这行都会编译失败
//! let x = unsafe { ... };   // error: usage of an `unsafe` block
//! ```
//!
//! 这条规则对本项目是有实际意义的，不是洁癖：
//!
//! - **GPU 交互全部走 wgpu 的安全封装。** wgpu 已经把 Vulkan / DX12 / Metal
//!   的裸指针操作包好了，我们不需要也不应该直接碰。
//! - **数学层用 `glam`，它内部把 SIMD 的 unsafe 封在安全 API 之后。**
//! - **平台层用 `winit`，它同样提供安全接口。**
//!
//! 唯一可能想用 unsafe 的地方是 `create_surface_unsafe`——用于把
//! `Surface<'window>` 变成 `Surface<'static>`。我们选择**不用**：
//! 改为让窗口的所有者持有 `RenderContext`，用所有权关系表达生命周期。
//! 这个设计限制是刻意的，代价是 `RenderContext` 不能做成全局单例。
//!
//! 如果将来某个平台确实必须用 unsafe（例如 Android 的 JNI 边界），
//! 正确做法是：在**那一个 crate** 里加
//! `#![allow(unsafe_code)]` 并写明理由与安全前提，
//! 而不是全局放开，更不能让 unsafe 泄漏到公开接口上。

pub mod compat;
pub mod conventions;
pub mod error;

pub use compat::{CESIUM_BASELINE, CompatFeature, CompatStatus};
pub use error::{Diagnostic, DiagnosticLevel, EarthError};
