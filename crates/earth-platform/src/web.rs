//! Web 平台适配（占位状态）。
//!
//! # 为什么这一版不做完整 Web 后端
//!
//! 完整的 Web 运行需要三样东西，缺一不可：
//!
//! 1. `wasm-bindgen` 入口与 `<canvas>` 获取；
//! 2. `wasm-bindgen-futures` 驱动的**异步** GPU 初始化
//!    （浏览器主线程不能阻塞，而 `RenderContext::new_headless` 用的是 pollster）；
//! 3. 前端 HTML / 打包工具链。
//!
//! 只加 `#[cfg]` 分支而不做这三件事，会得到一个「能编译但一运行就死锁」
//! 的假实现。这里选择**明确报错**：[`PlatformError::WebBackendNotReady`]。
//!
//! 保持 `cargo check --target wasm32-unknown-unknown` 通过仍然有价值：
//! 它保证引擎、场景、流式调度、渲染层的 API 不会意外引入
//! 只能在原生平台编译的代码。

use crate::PlatformError;

/// Web 后端状态说明。
pub fn status() -> &'static str {
    "Web 后端尚未接入：需要 wasm-bindgen 入口、异步 GPU 初始化与前端胶水"
}

/// Web 入口占位。明确返回错误，不静默成功。
pub fn run_web() -> Result<(), PlatformError> {
    Err(PlatformError::WebBackendNotReady)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn 状态说明非空() {
        assert!(status().contains("异步"));
    }

    #[test]
    fn 占位入口明确报错() {
        assert!(matches!(run_web(), Err(PlatformError::WebBackendNotReady)));
    }
}
