//! 下载抽象：SDK 与平台之间**唯一**的网络契约。
//!
//! # 为什么用 trait 而不是内置 HTTP 客户端
//!
//! 三端的网络能力差别太大：
//!
//! | 平台 | 可用的东西 | 不能用什么 |
//! |---|---|---|
//! | 原生 | `std::thread` + 任意 HTTP 库 | — |
//! | Web | 只有异步 `fetch` | 任何同步网络（单线程，阻塞即死锁） |
//! | Android | 同原生 | — |
//!
//! 若 SDK 内置 `ureq`，Web 端就编不过；若内置「回调式异步」，原生端就要
//! 引入 reactor。所以只留一个最小的 [`HttpFetcher`]：**发起请求 + 每帧取结果**。
//!
//! # 为什么是 poll 而不是回调
//!
//! 回调会把平台的线程模型泄露给 SDK：回调可能在任意线程触发，SDK 内部的
//! 队列就要上锁，测试还得模拟线程竞态。
//!
//! 轮询（[`HttpFetcher::poll`]）让 SDK 完全单线程：所有状态只在
//! `Runtime::tick` 里改。三端行为一致，测试可以用一个同步的
//! [`MockFetcher`] 精确驱动每一步。
//!
//! 代价是「下载完成」最多延迟一帧（约 16 ms），对瓦片加载完全无所谓。

/// 一次下载的结果。
pub type FetchResult = Result<Vec<u8>, String>;

/// 平台提供的下载实现。
///
/// 实现方负责：并发控制、超时、重试策略、TLS。SDK 只负责「谁该下、下完给谁」。
///
/// # 实现要点
///
/// - `request` 必须**非阻塞**：原生端要立刻返回并在后台线程下载；
///   Web 端发 `fetch` 后立刻返回，回调里把结果塞进队列。
/// - `poll` 必须**非阻塞**：只取已完成的结果，没有就返回空 `Vec`。
/// - `url` 是已经展开好的完整地址，实现方不需要理解模板。
pub trait HttpFetcher: Send + Sync {
    /// 发起一次下载。
    ///
    /// 同一个 URL 在实现方那边被重复调用时应当自行去重——但 SDK 也会
    /// 去重（见 `TileStreamer`），两处都做不冲突：这一层是防御性的。
    fn request(&self, url: &str);

    /// 取走当前所有已完成的结果。
    ///
    /// 返回 `(url, result)`。SDK 按 URL 把结果交给等待者；
    /// 若 URL 已经被取消（瓦片飞出了视野），SDK 会丢弃结果。
    ///
    /// 每次调用都会清空实现方的完成队列，**不要重复返回同一项**。
    fn poll(&self) -> Vec<(String, FetchResult)>;

    /// 当前有多少请求在飞（诊断用，可返回 0）。
    fn in_flight(&self) -> usize {
        0
    }
}

/// 什么都不下载的实现。
///
/// 用于「只用本地/内置数据」的场景，例如离屏渲染测试、内置底图模式。
/// 也可以作为默认值，让调用方不必写 `Option<Box<dyn HttpFetcher>>`。
#[derive(Debug, Default)]
pub struct NullFetcher;

impl HttpFetcher for NullFetcher {
    fn request(&self, _url: &str) {
        // 刻意什么都不做：请求进来直接丢弃。
        //
        // 这里**不能**记录成「失败」——那会让 SDK 认为下载出错并触发
        // 重试，而重试又落回这里，形成无意义的循环。静默丢弃让
        // `TileStreamer` 认为「这个源没有网络能力」，从而不再请求。
    }

    fn poll(&self) -> Vec<(String, FetchResult)> {
        Vec::new()
    }
}

/// 测试用的可控下载器。
///
/// 纯同步：`request` 只记录，`complete` 由测试显式调用。这样测试可以
/// 精确控制「下载在第几帧完成」，而不必 sleep。
#[derive(Debug, Default)]
pub struct MockFetcher {
    /// 已发起但未完成的 URL，按发起顺序。
    pending: std::sync::Mutex<Vec<String>>,
    /// 已完成待取走的结果。
    done: std::sync::Mutex<Vec<(String, FetchResult)>>,
    /// 所有发起过的请求（含已完成的），用于断言「请求了什么」。
    requested: std::sync::Mutex<Vec<String>>,
}

impl MockFetcher {
    pub fn new() -> Self {
        Self::default()
    }

    /// 让某个 URL 的下载成功完成。
    pub fn complete(&self, url: &str, bytes: Vec<u8>) {
        self.pending
            .lock()
            .expect("锁不会中毒")
            .retain(|u| u != url);
        self.done
            .lock()
            .expect("锁不会中毒")
            .push((url.to_owned(), Ok(bytes)));
    }

    /// 让某个 URL 的下载失败。
    pub fn fail(&self, url: &str, msg: &str) {
        self.pending
            .lock()
            .expect("锁不会中毒")
            .retain(|u| u != url);
        self.done
            .lock()
            .expect("锁不会中毒")
            .push((url.to_owned(), Err(msg.to_owned())));
    }

    /// 所有发起过的请求（按顺序）。
    pub fn requests(&self) -> Vec<String> {
        self.requested.lock().expect("锁不会中毒").clone()
    }

    /// 尚未完成的请求。
    pub fn pending(&self) -> Vec<String> {
        self.pending.lock().expect("锁不会中毒").clone()
    }
}

impl HttpFetcher for MockFetcher {
    fn request(&self, url: &str) {
        self.requested
            .lock()
            .expect("锁不会中毒")
            .push(url.to_owned());
        self.pending
            .lock()
            .expect("锁不会中毒")
            .push(url.to_owned());
    }

    fn poll(&self) -> Vec<(String, FetchResult)> {
        std::mem::take(&mut *self.done.lock().expect("锁不会中毒"))
    }

    fn in_flight(&self) -> usize {
        self.pending.lock().expect("锁不会中毒").len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 空实现不能假装失败。
    ///
    /// 若 `NullFetcher` 把请求记成失败，SDK 会不断重试，而重试又落回
    /// 这里，形成无意义的循环。
    #[test]
    fn 空实现不产生结果也不报错() {
        let f = NullFetcher;
        f.request("https://example.com/a");
        assert!(f.poll().is_empty(), "空实现不该产生任何结果");
        assert_eq!(f.in_flight(), 0);
    }

    /// 空实现可以被重复 request 而不累积状态。
    #[test]
    fn 空实现是无状态的() {
        let f = NullFetcher;
        for i in 0..100 {
            f.request(&format!("https://example.com/{i}"));
        }
        assert!(f.poll().is_empty());
        assert_eq!(f.in_flight(), 0);
    }

    /// 模拟器：请求后可显式完成，并按 URL 对应。
    #[test]
    fn 模拟下载器按url对应结果() {
        let f = MockFetcher::new();
        f.request("a");
        f.request("b");
        assert_eq!(f.in_flight(), 2);

        f.complete("a", vec![1, 2, 3]);
        assert_eq!(f.in_flight(), 1);

        let done = f.poll();
        assert_eq!(done.len(), 1);
        assert_eq!(done[0].0, "a");
        assert_eq!(done[0].1.as_ref().unwrap(), &vec![1, 2, 3]);

        // `poll` 之后队列要清空，否则 SDK 会重复处理同一份数据。
        assert!(f.poll().is_empty());
    }

    /// 失败也要能被取走，而不是静默消失在 pending 里。
    #[test]
    fn 模拟下载器能报告失败() {
        let f = MockFetcher::new();
        f.request("x");
        f.fail("x", "连接超时");
        let done = f.poll();
        assert_eq!(done.len(), 1);
        assert_eq!(done[0].1.as_ref().unwrap_err(), "连接超时");
        assert_eq!(f.in_flight(), 0, "失败后不该还留在 pending");
    }

    /// 请求记录要按顺序，便于断言「展开出来的 URL 对不对」。
    #[test]
    fn 请求记录保序() {
        let f = MockFetcher::new();
        f.request("z");
        f.request("a");
        f.request("m");
        assert_eq!(f.requests(), vec!["z", "a", "m"]);
    }
}
