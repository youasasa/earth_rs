//! # earth-renderer
//!
//! wgpu 渲染层。**这一层不认识地球。**
//!
//! # 边界
//!
//! `earth-renderer` 只知道四样东西：顶点缓冲、索引缓冲、管线、绑定组。
//! 它不知道 GLB、不知道 3D Tiles、不知道椭球。所有内容格式的差异
//! 都在 `earth-formats` 和 `earth-scene` 里被抹平成 [`command::DrawCommand`]。
//!
//! 这条边界是本项目最重要的架构约束。cesium-rust 把它打破了——
//! 345 个文件里到处是 `cesium_3d_tile_xxx` 同时操作 GPU 资源和瓦片语义，
//! 结果是换个后端要改几百个文件。
//!
//! # 分层
//!
//! | 模块 | 职责 |
//! |---|---|
//! | [`capabilities`] | 探测设备能力，决定走哪条渲染路径 |
//! | [`context`] | Instance / Adapter / Device / Queue 的创建与错误处理 |
//! | [`command`] | 绘制命令与命令图的**数据结构**（不含 wgpu 调用） |
//! | [`pipeline`] | 管线缓存的键设计 |
//!
//! # 帧的顺序
//!
//! renderer 本身不决定「画什么」，只决定「怎么画」。一帧的流程：
//!
//! ```text
//! scene 产出 DrawCommand 列表
//!   → renderer 按 pass 分组、按管线排序
//!   → 录制到 CommandBuffer
//!   → 提交给 Queue
//! ```
//!
//! 首版用显式的固定 pass 顺序（不透明 → 半透明 → 拾取），
//! 不引入通用 render graph。等出现真实的跨 pass 依赖再抽象，
//! 过早抽象只会得到一个又慢又难改的调度器。

pub mod capabilities;
pub mod command;
pub mod context;
pub mod error;
pub mod globe;
pub mod pipeline;

pub use capabilities::{CapabilityTier, DeviceCapabilities};
pub use command::{CommandGraph, DrawCommand, PassKind, PipelineId, ResourceId};
pub use context::RenderContext;
pub use error::{InitStage, RenderError};
pub use globe::{
    BillboardDraw, GlobeRenderer, ModelDraw, OffscreenTarget, PICK_FORMAT, PointCloudDraw,
};
pub use pipeline::{PipelineCache, PipelineKey};
