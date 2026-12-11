//! 把 `log` 宏的输出接到浏览器控制台。
//!
//! # 为什么必须有这个模块
//!
//! 全项目写了几百条 `log::info!` / `log::error!`（RGBA 格式探测、
//! 能力降级、GPU 未捕获错误……），但**从来没有安装过 logger**。
//! `log` crate 在没有 logger 时会静默丢弃所有记录——于是浏览器控制台
//! 一片空白，任何失败都只剩「画面全黑」这一个现象，完全没有线索。
//!
//! Web 端第一次打开就全黑的排查过程中，这一点让定位成本翻了好几倍：
//! 真正的原因（surface 颜色格式与管线的 color target 不一致）在
//! validation error 里明明写着，却因为没有输出端而谁也看不到。
//!
//! # 为什么不用 `console_log` / `wasm-logger` 之类的 crate
//!
//! 它们会引入额外的依赖树，而这里需要的只是「把一行字符串转成
//! `console.log` / `warn` / `error`」——`web-sys` 的 `console` feature
//! 已经在依赖里了，几十行就能写完，还避免版本再次互相牵制
//! （`wasm-bindgen` 的版本必须严格钉住，见根 `Cargo.toml` 的注释）。
//!
//! # 分级映射
//!
//! 级别同时决定「用哪个 console 方法」和「是否显示调用栈」：
//!
//! | `log` 级别 | console 方法 | 备注 |
//! |---|---|---|
//! | Error | `console.error` | 浏览器会标红，并在部分面板里计入错误数 |
//! | Warn | `console.warn` | 黄底，适合能力降级提示 |
//! | Info | `console.log` | 常规信息 |
//! | Debug / Trace | `console.debug` | 默认折叠，避免刷屏 |

#![cfg(target_arch = "wasm32")]

use std::sync::Once;

use log::{Level, LevelFilter, Log, Metadata, Record};

/// 全局只安装一次的守卫。
///
/// 重复调用 [`init`] 是安全的（页面「重置」按钮会重新 `start`），
/// 用 `Once` 保证不会装两个 logger——`log` crate 只接受第一个。
static INSTALL: Once = Once::new();

struct ConsoleLogger {
    /// 编译期最大级别，`enabled` 里先做一次廉价过滤。
    max: LevelFilter,
}

impl Log for ConsoleLogger {
    fn enabled(&self, metadata: &Metadata<'_>) -> bool {
        metadata.level() <= self.max
    }

    fn log(&self, record: &Record<'_>) {
        if !self.enabled(record.metadata()) {
            return;
        }
        // 写 `target` 而不是只写 message：同一个错误从 `context`、
        // `globe`、`engine` 冒出来时，target 是唯一能区分来源的信息。
        let line = format!(
            "[{}] {}: {}",
            record.level(),
            record.target(),
            record.args()
        );
        // `web_sys::console` 是一组绑定到 `console` 全局对象的自由函数
        // （`log_1` / `warn_1` / `error_1` / ...），不需要先创建 `Console` 实例。
        match record.level() {
            Level::Error => web_sys::console::error_1(&line.into()),
            Level::Warn => web_sys::console::warn_1(&line.into()),
            Level::Info => web_sys::console::log_1(&line.into()),
            Level::Debug | Level::Trace => web_sys::console::debug_1(&line.into()),
        }
    }

    fn flush(&self) {}
}

/// 安装浏览器控制台日志后端。
///
/// 可在任意时刻调用多次：只有第一次生效。`level` 是编译进 wasm 的最大
/// 级别——release 构建下 `debug`/`trace` 仍会被编进来，只是默认不打印，
/// 需要排查时把级别提到 `Debug` 即可，不用重新编译。
pub fn init(level: LevelFilter) {
    INSTALL.call_once(|| {
        // `set_boxed_logger` 在静态生命周期内必须是 `'static`；
        // `Box::leak` 是这里唯一不需要 `static mut` 的写法
        // （项目全局 `unsafe_code = "deny"`，不能碰裸指针）。
        let logger: &'static ConsoleLogger = Box::leak(Box::new(ConsoleLogger { max: level }));
        if log::set_logger(logger).is_ok() {
            log::set_max_level(level);
        }
    });
}

/// 直接往控制台写一条错误，不经过 `log`。
///
/// 用于「logger 还没装好就已经失败」的场景（比如 wasm 实例化失败），
/// 以及需要在 `Err` 分支里让用户一眼看到的情况。
pub fn console_error(msg: &str) {
    web_sys::console::error_1(&msg.into());
}
