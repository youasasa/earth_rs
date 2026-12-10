//! 任务执行器抽象。
//!
//! # 为什么需要这一层
//!
//! 瓦片解码、HTTP 请求、纹理上传都不该卡在渲染线程上。
//! 但「起个线程」这件事在不同平台差别很大：桌面用 `std::thread`，
//! Web 用 `wasm-bindgen-futures::spawn_local`（浏览器没有线程模型），
//! Android 要接到 Java 的 executor。
//!
//! 所以 `earth-streaming` 只依赖这个 trait，不依赖任何具体运行时。
//! 调度器因此可以在没有网络的 CI 里用 [`InlineExecutor`] 完整测试。
//!
//! # 当前范围
//!
//! 实现了内联（同步）与原生线程两种执行器，Network / Web 后端待接入。
//! 这不是「假装支持」：[`PlatformError::WebBackendNotReady`] 会明确报错，
//! 不会静默丢任务。

use crate::PlatformError;

/// 一个可投递的任务。
pub type Task = Box<dyn FnOnce() + Send + 'static>;

/// 任务执行器。
pub trait TaskExecutor {
    /// 投递一个任务。返回 `Err` 表示任务**没有**被执行。
    fn spawn(&self, task: Task) -> Result<(), PlatformError>;

    /// 名称，用于日志。
    fn name(&self) -> &'static str;

    /// 建议的最大并行度（0 表示不适用）。
    fn max_parallelism(&self) -> usize;
}

/// 同步执行器：在当前线程立刻跑完。
///
/// 用于测试、单线程环境与 Web 的降级路径。
#[derive(Debug, Clone, Copy, Default)]
pub struct InlineExecutor;

impl TaskExecutor for InlineExecutor {
    fn spawn(&self, task: Task) -> Result<(), PlatformError> {
        task();
        Ok(())
    }

    fn name(&self) -> &'static str {
        "inline"
    }

    fn max_parallelism(&self) -> usize {
        1
    }
}

/// 原生线程执行器（每个任务一个 OS 线程）。
#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, Clone, Copy)]
pub struct ThreadExecutor {
    max_parallelism: usize,
}

#[cfg(not(target_arch = "wasm32"))]
impl ThreadExecutor {
    /// 用 `std::thread::available_parallelism` 推断并行度。
    pub fn new() -> Self {
        let max_parallelism = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        Self { max_parallelism }
    }

    /// 显式指定并行度（用于测试或资源受限环境）。
    pub fn with_parallelism(max_parallelism: usize) -> Self {
        Self {
            max_parallelism: max_parallelism.max(1),
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl Default for ThreadExecutor {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl TaskExecutor for ThreadExecutor {
    fn spawn(&self, task: Task) -> Result<(), PlatformError> {
        std::thread::Builder::new()
            .name("earth-rs-worker".into())
            .spawn(task)
            .map_err(|e| PlatformError::Executor(e.to_string()))?;
        Ok(())
    }

    fn name(&self) -> &'static str {
        "native-thread"
    }

    fn max_parallelism(&self) -> usize {
        self.max_parallelism
    }
}

/// Web 目标下的占位执行器。
///
/// 明确返回错误而不是静默丢弃任务——浏览器里需要
/// `wasm-bindgen-futures::spawn_local` 与前端胶水，属于独立交付。
#[cfg(target_arch = "wasm32")]
#[derive(Debug, Clone, Copy, Default)]
pub struct ThreadExecutor;

#[cfg(target_arch = "wasm32")]
impl TaskExecutor for ThreadExecutor {
    fn spawn(&self, _task: Task) -> Result<(), PlatformError> {
        Err(PlatformError::WebBackendNotReady)
    }

    fn name(&self) -> &'static str {
        "web-not-ready"
    }

    fn max_parallelism(&self) -> usize {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn 内联执行器同步跑完() {
        let counter = Arc::new(AtomicUsize::new(0));
        let c = Arc::clone(&counter);
        let e = InlineExecutor;
        e.spawn(Box::new(move || {
            c.fetch_add(1, Ordering::SeqCst);
        }))
        .unwrap();
        assert_eq!(counter.load(Ordering::SeqCst), 1);
        assert_eq!(e.name(), "inline");
        assert_eq!(e.max_parallelism(), 1);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn 显式并行度至少为1() {
        let e = ThreadExecutor::with_parallelism(0);
        assert!(e.max_parallelism() >= 1);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn 线程执行器真的在别的线程跑() {
        use std::sync::mpsc;
        use std::time::Duration;

        let (tx, rx) = mpsc::channel();
        let e = ThreadExecutor::with_parallelism(2);
        e.spawn(Box::new(move || {
            tx.send(std::thread::current().name().unwrap_or("?").to_string())
                .unwrap();
        }))
        .unwrap();
        let name = rx.recv_timeout(Duration::from_secs(2)).unwrap();
        assert_eq!(name, "earth-rs-worker");
        assert_eq!(e.max_parallelism(), 2);
    }

    #[cfg(target_arch = "wasm32")]
    #[test]
    fn web执行器明确报错() {
        let e = ThreadExecutor;
        let r = e.spawn(Box::new(|| {}));
        assert!(matches!(r, Err(PlatformError::WebBackendNotReady)));
    }
}
