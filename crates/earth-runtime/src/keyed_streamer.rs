//! 通用下载调度：按**任意键**去重、限流、失败重试。
//!
//! # 为什么在 `TileStreamer` 之外还要一个
//!
//! `TileStreamer` 只认影像瓦片（键是 `TileXyz`，URL 靠模板展开）。但项目里
//! 还有两类下载，记账方式完全不同：
//!
//! | 资源 | 键 | URL 从哪来 |
//! |---|---|---|
//! | 影像瓦片 | `(z, x, y)` | 模板展开 |
//! | 地形瓦片 | `(level, x, y)` | 另一个模板，且**层级由 provider 决定** |
//! | 3D Tiles 内容 | 相对 uri 字符串 | tileset.json 里直接给的，可能不重复 |
//!
//! 三者的共同点是「去重 + 在飞上限 + 失败可重试」，不同的是键与 URL 来源。
//! 把它们塞进一个泛型 `KeyedStreamer<K>`，各资源只提供 `key → url` 的映射。
//!
//! # 与 `TileStreamer` 的关系
//!
//! `TileStreamer` **没有**改成 `KeyedStreamer<TileXyz>`：影像的 URL 需要模板
//! 展开，而 `{reverseY}` 这类占位符只有瓦片语义才需要。硬合并要么让
//! `KeyedStreamer` 认识瓦片模板，要么让影像路径多一层间接——两者都不划算。
//! 重复的那约 30 行调度逻辑，比一个「什么都知道」的调度器好维护。
//!
//! # 三条容易写错的地方（与 `TileStreamer` 相同，都在测试里钉住）
//!
//! 1. **失败必须显式回报**，否则该键永远停在「请求中」，既不算完成也不重试。
//! 2. **预算必须在循环外算一次**。每轮重算会让一次只能发 1 个请求，
//!    不报错、只是慢一倍。
//! 3. **结果按 URL 反查键**。平台层只知道 URL（`fetch` 的回调只有 URL），
//!    所以必须维护 `url → key` 的反向表。

use std::collections::{HashMap, HashSet};
use std::hash::Hash;

use crate::fetch::{FetchResult, HttpFetcher};

/// 下载统计（与 [`crate::streamer::StreamStats`] 同形，便于统一打印）。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KeyedStats {
    /// 发起过的请求总数。
    pub started: usize,
    /// 成功交付数。
    pub delivered: usize,
    /// 失败数。
    pub failed: usize,
    /// 当前在飞。
    pub in_flight: usize,
}

/// 按任意键下载的调度器。
pub struct KeyedStreamer<K: Eq + Hash + Clone> {
    /// 同时在飞上限。
    max_in_flight: usize,
    /// 已请求且尚未有结果的键。
    pending: HashSet<K>,
    /// 已成功交付的键（永不再请求）。
    delivered: HashSet<K>,
    /// 在飞 URL → 键。
    in_flight: HashMap<String, K>,
    stats: KeyedStats,
}

impl<K: Eq + Hash + Clone> KeyedStreamer<K> {
    /// 创建。
    ///
    /// `max_in_flight` 会被钳到至少 1——0 会让任何请求都排不出去。
    pub fn new(max_in_flight: usize) -> Self {
        Self {
            max_in_flight: max_in_flight.max(1),
            pending: HashSet::new(),
            delivered: HashSet::new(),
            in_flight: HashMap::new(),
            stats: KeyedStats::default(),
        }
    }

    /// 统计。
    pub fn stats(&self) -> KeyedStats {
        let mut s = self.stats;
        s.in_flight = self.in_flight.len();
        s
    }

    /// 这个键是否已交付。
    pub fn is_delivered(&self, key: &K) -> bool {
        self.delivered.contains(key)
    }

    /// 这个键是否已交付或在飞（上层据此跳过「已下过」的候选）。
    pub fn is_active_or_done(&self, key: &K) -> bool {
        self.delivered.contains(key) || self.pending.contains(key)
    }

    /// 已交付数量。
    pub fn delivered_count(&self) -> usize {
        self.delivered.len()
    }

    /// 为一批「键 + URL」发起下载。
    ///
    /// 传进来的顺序决定优先级；调用方应按业务优先级排好。
    /// 返回本次实际发出的请求数。
    pub fn request<'a, I>(&mut self, items: I, fetcher: &dyn HttpFetcher) -> usize
    where
        I: IntoIterator<Item = (&'a K, String)>,
        K: 'a,
    {
        // 预算只在循环外算一次。见模块文档第 2 条。
        let budget = self.max_in_flight.saturating_sub(self.in_flight.len());
        let mut sent = 0usize;
        for (key, url) in items {
            if sent >= budget {
                break;
            }
            if self.delivered.contains(key) || self.pending.contains(key) {
                continue;
            }
            // 同一个 URL 可能对应不同键（例如 tileset 里两个 uri 指向同一文件）。
            // 已经在飞的就不必再发一次，但仍要把键记进 pending，
            // 否则这个键会永远被当作「从没请求过」而反复进入候选集。
            if self.in_flight.contains_key(&url) {
                self.pending.insert(key.clone());
                continue;
            }
            fetcher.request(&url);
            self.in_flight.insert(url, key.clone());
            self.pending.insert(key.clone());
            self.stats.started += 1;
            sent += 1;
        }
        sent
    }

    /// 取走本轮完成的下载。
    ///
    /// 失败的结果会被**丢弃并允许重试**——不这样做的话该键会永远停在
    /// 「请求中」，画面缺一块且没有任何错误信息。
    pub fn poll(&mut self, fetcher: &dyn HttpFetcher) -> Vec<(K, FetchResult)> {
        let done = fetcher.poll();
        let mut out = Vec::with_capacity(done.len());
        for (url, result) in done {
            let Some(key) = self.in_flight.remove(&url) else {
                // 不在册：可能是换模板/清空后排出去的旧请求。丢弃，不计数。
                continue;
            };
            self.pending.remove(&key);
            match &result {
                Ok(_) => {
                    self.delivered.insert(key.clone());
                    self.stats.delivered += 1;
                }
                Err(_) => self.stats.failed += 1,
            }
            out.push((key, result));
        }
        out
    }

    /// 显式标记某键失败（平台层解码/解析失败时调用）。
    ///
    /// 下载成功但解析失败同样是失败：不标记的话它被算作「已交付」，
    /// 永远不会再试，而画面上什么都没有。
    pub fn mark_failed(&mut self, key: &K) {
        self.delivered.remove(key);
        self.pending.remove(key);
    }

    /// 清空所有状态（换数据源时用）。
    pub fn clear(&mut self) {
        self.pending.clear();
        self.delivered.clear();
        self.in_flight.clear();
        self.stats = KeyedStats::default();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fetch::MockFetcher;

    fn streamer() -> KeyedStreamer<String> {
        KeyedStreamer::new(2)
    }

    fn k(s: &str) -> String {
        s.to_owned()
    }

    /// 预算在循环外算一次：上限 8 时一次必须发满 8 个。
    ///
    /// # 这条测的是真实踩过的 bug（`TileStreamer` 上发生过一次）
    ///
    /// 写成 `if sent >= free_slots() { break; }` 时，`free_slots()` 每轮都
    /// 因本轮新发的请求而减少，于是第二张就 break——**一次只发 1 个，
    /// 慢一倍且完全不报错**。上限越大越难察觉。
    #[test]
    fn 一次填满空位() {
        let f = MockFetcher::new();
        let mut s = KeyedStreamer::new(8);
        let items = (0..16)
            .map(|i| (k(&format!("t{i}")), format!("https://x/{i}")))
            .collect::<Vec<_>>();
        let n = s.request(items.iter().map(|(key, url)| (key, url.clone())), &f);
        assert_eq!(n, 8, "上限 8 时一次应发满 8 个，实际 {n}");
    }

    /// 在飞上限生效，且腾出空位后能继续发。
    #[test]
    fn 在飞上限生效且能续发() {
        let f = MockFetcher::new();
        let mut s = streamer();
        let items = [
            (k("a"), "https://x/a".to_owned()),
            (k("b"), "https://x/b".to_owned()),
            (k("c"), "https://x/c".to_owned()),
        ];
        let req = |s: &mut KeyedStreamer<String>, f: &MockFetcher| {
            s.request(items.iter().map(|(key, url)| (key, url.clone())), f)
        };
        assert_eq!(req(&mut s, &f), 2, "上限 2");
        assert_eq!(req(&mut s, &f), 0, "还是满的");

        f.complete("https://x/a", vec![1]);
        s.poll(&f);
        assert!(req(&mut s, &f) >= 1, "腾出空位后应能续发");
    }

    /// 已交付的不再请求。
    #[test]
    fn 已交付不重复请求() {
        let f = MockFetcher::new();
        let mut s = streamer();
        s.request([(&k("a"), "https://x/a".to_owned())], &f);
        f.complete("https://x/a", vec![1]);
        assert_eq!(s.poll(&f).len(), 1);
        assert!(s.is_delivered(&k("a")));

        assert_eq!(s.request([(&k("a"), "https://x/a".to_owned())], &f), 0);
        assert_eq!(f.requests().len(), 1);
    }

    /// 失败后允许重试，且不会被当成已交付。
    #[test]
    fn 失败后允许重试() {
        let f = MockFetcher::new();
        let mut s = streamer();
        s.request([(&k("a"), "https://x/a".to_owned())], &f);
        f.fail("https://x/a", "HTTP 500");
        let done = s.poll(&f);
        assert_eq!(done.len(), 1);
        assert!(done[0].1.is_err());
        assert!(!s.is_delivered(&k("a")));
        assert_eq!(s.stats().failed, 1);

        assert_eq!(s.request([(&k("a"), "https://x/a".to_owned())], &f), 1);
        assert_eq!(f.requests().len(), 2, "应重新请求");
    }

    /// 解析失败用 `mark_failed` 也能重试。
    #[test]
    fn 解析失败可撤销已交付() {
        let f = MockFetcher::new();
        let mut s = streamer();
        s.request([(&k("a"), "https://x/a".to_owned())], &f);
        f.complete("https://x/a", vec![1]);
        s.poll(&f);
        assert!(s.is_delivered(&k("a")));

        s.mark_failed(&k("a"));
        assert!(!s.is_delivered(&k("a")));
        assert_eq!(s.request([(&k("a"), "https://x/a".to_owned())], &f), 1);
    }

    /// 两个键指向同一个 URL：只发一次请求，但两个键都算「已请求」。
    ///
    /// # 为什么两个键都要记
    ///
    /// 只发一次是对的（省带宽），但若第二个键没进 `pending`，它会被
    /// `is_active_or_done` 判成「从没请求过」，于是下一帧又被丢进候选集，
    /// 每帧重复一次——表现为白跑 CPU，且日志里同一个键反复出现。
    #[test]
    fn 同url多键只发一次但都记账() {
        let f = MockFetcher::new();
        let mut s = KeyedStreamer::new(4);
        s.request(
            [
                (&k("a"), "https://x/same".to_owned()),
                (&k("b"), "https://x/same".to_owned()),
            ],
            &f,
        );
        assert_eq!(f.requests().len(), 1, "同一 URL 只该发一次");
        assert!(s.is_active_or_done(&k("a")));
        assert!(s.is_active_or_done(&k("b")), "第二个键也要算已请求");
    }

    /// 不在册的结果被安静丢弃（清空前的旧请求）。
    #[test]
    fn 陌生结果被丢弃() {
        let f = MockFetcher::new();
        let mut s = streamer();
        f.complete("https://unknown", vec![1]);
        assert!(s.poll(&f).is_empty());
        assert_eq!(s.stats().delivered, 0);
    }

    /// 清空后一切归零，旧请求结果被丢弃。
    #[test]
    fn 清空后旧结果被丢弃() {
        let f = MockFetcher::new();
        let mut s = streamer();
        s.request([(&k("a"), "https://x/a".to_owned())], &f);
        s.clear();
        f.complete("https://x/a", vec![1]);
        assert!(s.poll(&f).is_empty());
        assert_eq!(s.stats(), KeyedStats::default());
        assert_eq!(s.request([(&k("a"), "https://x/a".to_owned())], &f), 1);
    }

    /// 上限为 0 被钳到 1。
    #[test]
    fn 上限为零被钳制() {
        let f = MockFetcher::new();
        let mut s = KeyedStreamer::new(0);
        assert_eq!(
            s.request(
                [
                    (&k("a"), "https://x/a".to_owned()),
                    (&k("b"), "https://x/b".to_owned())
                ],
                &f
            ),
            1
        );
    }
}
