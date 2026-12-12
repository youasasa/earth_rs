//! 由**外部投递**内容的 3D Tiles 数据源。
//!
//! # 已迁移
//!
//! 实现搬到 [`earth_runtime::delivered_content`]（零平台依赖）。这里保留
//! 一层 `pub use`，既有调用点不必改路径。
//!
//! # 未命中时返回 `None` 是正常状态
//!
//! 引擎遇到 `None` 不会报错，只是本帧不渲染该模型，下一帧再试。
//! 所以「先请求、后到达」的时序天然成立，不需要额外的就绪握手。

pub use earth_runtime::delivered_content::DeliveredContentSource;
