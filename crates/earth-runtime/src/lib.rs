//! 与平台无关的运行时层。
//!
//! # 定位（对标 VSG）
//!
//! 这个 crate 对应 VSG 里 `vsg::Viewer` + `CameraManipulator` + `Trackball`
//! 所承担的职责：**「一帧该怎么推进」的完整逻辑**。使用者写示例时只需要：
//!
//! 1. 创建一个 [`Runtime`]；
//! 2. 把平台的输入事件翻译成 [`InputEvent`] 喂进去；
//! 3. 每帧调 `update` 拿 `FrameState` 去渲染；
//! 4. 提供一个 [`HttpFetcher`] 让 SDK 能下载资源。
//!
//! 不需要写下载循环，不需要写拖拽换算，不需要写手势状态机。
//!
//! # 分层
//!
//! ```text
//! 示例层      URL 参数、状态栏、DOM 事件绑定
//!    │
//! earth-runtime（本 crate）  输入状态机、下载调度、帧推进
//!    │
//! earth-engine               纯数据与逻辑：Engine、FrameState
//! ```
//!
//! # 什么样的东西**不该**放进来
//!
//! 这条界限很重要，写在这里防止以后又滑回去：
//!
//! | 不该放 | 原因 |
//! |---|---|
//! | 窗口 / 事件循环 | 属于 `earth-platform` |
//! | 具体 HTTP 客户端（`ureq`/`fetch`） | 平台能力，通过 [`HttpFetcher`] 注入 |
//! | URL 查询参数解析（`?tiles=`） | 示例的约定，SDK 不该知道 |
//! | 默认瓦片服务地址 | 换供应商不该要求改 SDK |
//! | 任何 UI（状态栏、按钮） | 示例自由发挥 |
//! | `winit` / `web-sys` / `jni` 类型 | 平台库，会在另一平台编不过 |
//!
//! 判断标准很简单：**「如果换一个渲染示例、换一个瓦片供应商，这段代码
//! 还要不要改？」** 要改的就不该在 SDK 里。
//!
//! # 当前状态
//!
//! 分阶段迁移中。已完成的部分：
//!
//! - [`input`]：输入事件抽象与拖拽语义（含 VSG 的鼠标映射）
//! - [`fetch`]：下载抽象（`HttpFetcher`）与测试用的 `MockFetcher`
//! - [`url_template`]：瓦片 URL 模板展开（含 TMS 反 Y）
//! - [`math`]：像素位移 → 相机操作（随视口与距离换算，非固定角速度）
//! - [`controller`]：拖拽/捏合状态机
//! - [`streamer`]：瓦片下载调度（在飞限制、去重、失败重试）
//!
//! - [`runtime`]：把上面几块接到 `Engine` 上，提供一帧到底的入口
//! - [`delivered_source`] / [`delivered_content`]：被动接收型数据源
//!   （由外部下载，SDK 只消费）
//!
//! 到这里 SDK 已经完整：示例层不再需要写下载循环、拖拽换算或手势状态机。

pub mod controller;
pub mod delivered_content;
pub mod delivered_source;
pub mod fetch;
pub mod input;
pub mod keyed_streamer;
pub mod lru_cache;
pub mod math;
pub mod runtime;
pub mod streamer;
pub mod url_template;

pub use controller::{CameraDelta, InputController, PinchState, TouchPhase, ViewContext};
pub use delivered_content::DeliveredContentSource;
pub use delivered_source::DeliveredTileSource;
pub use fetch::{FetchResult, HttpFetcher, MockFetcher, NullFetcher};
pub use input::{DragKind, InputEvent, MouseButtonKind};
pub use keyed_streamer::{KeyedStats, KeyedStreamer};
pub use lru_cache::{DEFAULT_CAPACITY as DEFAULT_IMAGE_CACHE_CAPACITY, LruImageCache};
pub use math::ZoomAccumulator;
pub use runtime::{
    BuiltinDecoder, ImageDecoder, Runtime, RuntimeConfig, RuntimeError, RuntimeFrame,
};
pub use streamer::{FetchedTile, StreamStats, TileStreamer};
pub use url_template::{TileXyz, expand as expand_url_template};
