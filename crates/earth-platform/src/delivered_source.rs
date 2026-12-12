//! 由**外部投递**字节的瓦片数据源。
//!
//! # 已迁移
//!
//! 实现搬到 [`earth_runtime::delivered_source`]——它零平台依赖，留在平台
//! crate 里会逼 SDK 反向依赖 winit/web-sys/jni。这里保留一层 `pub use`，
//! 让既有调用点（`earth-platform` 内部、示例、测试）不必改路径。
//!
//! # 为什么需要它
//!
//! 引擎的 `TileDataSource` 是**同步** trait（`load` 返回 `Option`），因为
//! 原生路径可以用线程池阻塞等待。但浏览器里单线程、只有异步 `fetch`，
//! 忙等会让 Promise 永远没机会完成 → 死锁。分工只能是：外部下载、
//! 本类型同步接收。

pub use earth_runtime::delivered_source::DeliveredTileSource;
