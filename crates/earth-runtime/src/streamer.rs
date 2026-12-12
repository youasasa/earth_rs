//! 瓦片下载调度：决定「下哪些、何时下、下完给谁」。
//!
//! # 这段逻辑原先在哪
//!
//! `web/index.html` 的 `pumpTiles` / `pumpDem` / `pumpTiles3d` 三个函数，
//! 加上 `wasm.rs` 里配合它们的 `pending_tiles` / `deliver_tile`。三份
//! 高度相似但各自演化的代码，且原生端完全没有对应实现（只有 Web 能下载）。
//!
//! # 职责边界
//!
//! | 归本模块 | 不归本模块 |
//! |---|---|
//! | 哪些 URL 该下（按可见性、按优先级） | 怎么下（[`HttpFetcher`]） |
//! | 去重（已请求/已交付/失败中） | 解码（[`earth_formats::jpeg`] 等） |
//! | 在飞限制 | 何时重绘（平台层） |
//! | 失败后何时允许重试 | |
//! | 模板展开（[`crate::url_template`]） | |
//!
//! # 三条容易写错的地方
//!
//! 1. **失败必须显式回报**。不回报的话瓦片会永远停在「请求中」标记上，
//!    既不会重试也不会再被请求——画面缺一块，且没有任何错误信息。
//! 2. **去重键要用「瓦片坐标」而不是 URL**。同一个坐标可能因为模板换了
//!    而拼出不同 URL；但反过来，同一个 URL 也可能被两条不同路径请求
//!    （例如 3D Tiles 的共享 glb）。这里按坐标系分开记账。
//! 3. **按遍历顺序取，不做重排**。`visible_tiles()` 是按 LOD 遍历顺序
//!    返回的，粗层级在前。重排会让画面从「占位」变成「有内容」的
//!    过程变得不可预测。

use std::collections::{HashMap, HashSet};

use crate::fetch::{FetchResult, HttpFetcher};
use crate::url_template::{TileXyz, expand};

/// 一次成功下载的瓦片。
#[derive(Debug, Clone)]
pub struct FetchedTile {
    pub tile: TileXyz,
    pub bytes: Vec<u8>,
}

/// 下载统计（诊断用，直接喂给状态栏）。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StreamStats {
    /// 发起过的请求总数。
    pub started: usize,
    /// 成功交付数。
    pub delivered: usize,
    /// 失败数。
    pub failed: usize,
    /// 当前在飞。
    pub in_flight: usize,
}

/// 瓦片下载调度器。
///
/// 用一个模板 + 一个 [`HttpFetcher`] 工作。模板为空时相当于禁用。
pub struct TileStreamer {
    /// URL 模板。`None` 表示不下载。
    template: Option<String>,
    /// 同时在飞的上限。
    max_in_flight: usize,
    /// 已请求且尚未有结果的瓦片。
    pending: HashSet<TileXyz>,
    /// 已成功交付的瓦片（永不再请求）。
    ///
    /// 不按「已请求」一个集合管：失败的瓦片需要能重试，而成功的不能。
    /// 混在一起就得在失败时从集合里删掉，但那个集合同时也被「在飞」
    /// 用着——删除会让一个还在飞的请求被重复发起。
    delivered: HashSet<TileXyz>,
    /// 请求中的 URL → 瓦片坐标（`HttpFetcher` 只回传 URL）。
    in_flight: HashMap<String, TileXyz>,
    stats: StreamStats,
}

impl TileStreamer {
    /// 创建一个调度器。
    ///
    /// `max_in_flight` 会被钳到至少 1——0 会让任何请求都排不出去，
    /// 表现为「一直在等、永远不下」。
    pub fn new(template: Option<String>, max_in_flight: usize) -> Self {
        Self {
            template: template.filter(|t| !t.is_empty()),
            max_in_flight: max_in_flight.max(1),
            pending: HashSet::new(),
            delivered: HashSet::new(),
            in_flight: HashMap::new(),
            stats: StreamStats::default(),
        }
    }

    /// 是否启用了下载。
    pub fn is_enabled(&self) -> bool {
        self.template.is_some()
    }

    /// 统计。
    pub fn stats(&self) -> StreamStats {
        let mut s = self.stats;
        s.in_flight = self.in_flight.len();
        s
    }

    /// 换模板（换数据源）。会清空所有请求状态。
    pub fn set_template(&mut self, template: Option<String>) {
        self.template = template.filter(|t| !t.is_empty());
        self.pending.clear();
        self.delivered.clear();
        self.in_flight.clear();
        self.stats = StreamStats::default();
    }

    /// 这张瓦片是否已经交付过。
    pub fn is_delivered(&self, tile: TileXyz) -> bool {
        self.delivered.contains(&tile)
    }

    /// 现在还空余几个位置。
    fn free_slots(&self) -> usize {
        self.max_in_flight.saturating_sub(self.in_flight.len())
    }

    /// 为一批瓦片发起下载。
    ///
    /// 传进来的顺序决定优先级：调用方应按「粗层级在前」排好
    /// （`Engine::visible_tiles` 已经是这个顺序）。
    ///
    /// 返回本次实际发出的 URL 数。
    pub fn request(&mut self, tiles: &[TileXyz], fetcher: &dyn HttpFetcher) -> usize {
        let Some(tpl) = self.template.as_deref() else {
            return 0;
        };
        // 上限用「本轮已发 + 已在飞」判断，**不能**用 `sent >= free_slots()`。
        //
        // `free_slots()` 每轮都会因为本轮新发的请求而减少，于是
        // `sent` 增长与空位减少同时发生，条件在第二张瓦片就成立——
        // 一次只能发出 1 个。这个错误不会报错，只是下载慢一倍，
        // 且在上限大时不容易察觉。
        let budget = self.free_slots();
        let mut sent = 0;
        for &tile in tiles {
            if sent >= budget {
                break;
            }
            // 已交付的永不再请求；已在飞的跳过。
            if self.delivered.contains(&tile) || self.pending.contains(&tile) {
                continue;
            }
            let url = expand(tpl, tile);
            // 同一个 URL 可能被不同瓦片拼出来（模板里没用到坐标时），
            // 这里按 URL 再去重一次，避免重复下载。
            if self.in_flight.contains_key(&url) {
                continue;
            }
            fetcher.request(&url);
            self.in_flight.insert(url, tile);
            self.pending.insert(tile);
            self.stats.started += 1;
            sent += 1;
        }
        sent
    }

    /// 取走本轮完成的下载。
    ///
    /// 调用方负责把 `Ok` 的解码并交给引擎——本模块不碰格式。
    /// 失败的结果会被**丢弃并允许重试**：不这样做的话瓦片会永远停在
    /// 「请求中」，画面缺一块且无任何错误信息。
    pub fn poll(&mut self, fetcher: &dyn HttpFetcher) -> Vec<(TileXyz, FetchResult)> {
        let done = fetcher.poll();
        let mut out = Vec::with_capacity(done.len());
        for (url, result) in done {
            let Some(tile) = self.in_flight.remove(&url) else {
                // 不在册的结果：可能是换模板前排出去的旧请求。
                // 丢弃，不计数。
                continue;
            };
            self.pending.remove(&tile);
            match &result {
                Ok(_) => {
                    self.delivered.insert(tile);
                    self.stats.delivered += 1;
                }
                Err(_) => {
                    // 不加入 `delivered`，也不留在 `pending`——
                    // 下一轮 `request` 会重新发起。
                    self.stats.failed += 1;
                }
            }
            out.push((tile, result));
        }
        out
    }

    /// 显式标记某张瓦片失败（平台层解码失败时调用）。
    ///
    /// 下载成功但解码失败同样是失败：不标记的话它会被算作「已交付」，
    /// 永远不会再试，而画面上是空的。
    pub fn mark_failed(&mut self, tile: TileXyz) {
        self.delivered.remove(&tile);
        self.pending.remove(&tile);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fetch::MockFetcher;

    fn t(z: u8, x: u32, y: u32) -> TileXyz {
        TileXyz::new(z, x, y)
    }

    fn streamer() -> TileStreamer {
        TileStreamer::new(Some("https://x/{z}/{x}/{y}.jpg".into()), 2)
    }

    /// 没有模板时什么都不发。
    #[test]
    fn 无模板不请求() {
        let f = MockFetcher::new();
        let mut s = TileStreamer::new(None, 4);
        assert!(!s.is_enabled());
        assert_eq!(s.request(&[t(1, 0, 0)], &f), 0);
        assert!(f.requests().is_empty());
    }

    /// 空字符串模板等同于关闭（HTML 里 `?tiles=` 的语义）。
    #[test]
    fn 空模板等同于关闭() {
        let s = TileStreamer::new(Some(String::new()), 4);
        assert!(!s.is_enabled());
    }

    /// 一次调用应把空位**填满**，而不是只发 1 个。
    ///
    /// # 这条测的是真实踩过的 bug
    ///
    /// 第一版写的是 `if sent >= self.free_slots() { break; }`——
    /// 但 `free_slots()` 每轮都因本轮新发的请求而减少，于是 `sent` 增长
    /// 与空位减少同时发生，条件在第二张瓦片就成立。结果一次只发 1 个，
    /// **下载速度慢一倍，且完全不报错**。上限越大越难察觉
    /// （8 个上限时会以为只是在慢慢下）。
    ///
    /// 判据用「一次填满 8 个」而不是「大于 1」：后者对上界不敏感，
    /// 只发 2 个也能过。
    #[test]
    fn 一次请求填满空位() {
        let f = MockFetcher::new();
        let mut s = TileStreamer::new(Some("https://x/{z}/{x}/{y}".into()), 8);
        let tiles: Vec<TileXyz> = (0..16).map(|x| t(4, x, 0)).collect();
        assert_eq!(
            s.request(&tiles, &f),
            8,
            "上限 8 时一次应发满 8 个，少于这个数说明预算算错了"
        );
        assert_eq!(f.requests().len(), 8);

        // 有空位释放后，一次调用应把新腾出的位置全部填上
        for url in f.requests().into_iter().take(3) {
            f.complete(&url, vec![1]);
        }
        s.poll(&f);
        assert_eq!(s.request(&tiles, &f), 3, "应补满刚腾出的 3 个位置");
    }

    /// 按顺序发，且在飞上限生效。
    ///
    /// 用 z=2 而不是 z=1：z=1 只有 2×2 四个瓦片，`(0,0)(1,0)(0,1)(1,1)`
    /// 里若模板只用到 x 或 y 之一，拼出的 URL 会重复，去重逻辑会把
    /// 本该发 2 个的情况压成 1 个——测的就不是「上限」了。
    #[test]
    fn 在飞上限生效() {
        let f = MockFetcher::new();
        let mut s = streamer();
        let tiles = [t(2, 0, 0), t(2, 1, 0), t(2, 2, 0), t(2, 3, 0)];
        // 上限是 2，所以一次只发 2 个
        assert_eq!(s.request(&tiles, &f), 2);
        assert_eq!(f.requests().len(), 2);
        assert_eq!(s.stats().in_flight, 2);

        // 再次调用也发不出去（还是满的）
        assert_eq!(s.request(&tiles, &f), 0);
    }

    /// 已有结果后可继续发。
    #[test]
    fn 有空位后继续发() {
        let f = MockFetcher::new();
        let mut s = streamer();
        let tiles = [t(1, 0, 0), t(1, 1, 0), t(1, 0, 1)];
        s.request(&tiles, &f);
        let url = f.requests()[0].clone();
        f.complete(&url, vec![1]);
        s.poll(&f);
        // 空出一个位置后能再发一个
        assert!(s.request(&tiles, &f) >= 1);
    }

    /// 已交付的不再请求。
    #[test]
    fn 已交付不重复请求() {
        let f = MockFetcher::new();
        let mut s = streamer();
        s.request(&[t(1, 0, 0)], &f);
        let url = f.requests()[0].clone();
        f.complete(&url, vec![9]);
        let done = s.poll(&f);
        assert_eq!(done.len(), 1);
        assert!(s.is_delivered(t(1, 0, 0)));

        // 再请求同一张：不发
        assert_eq!(s.request(&[t(1, 0, 0)], &f), 0);
        assert_eq!(f.requests().len(), 1);
    }

    /// 失败的瓦片允许重试。
    ///
    /// 这是最容易写错的地方：若失败时不把瓦片从 `pending` 摘掉，
    /// 它就永远停在「请求中」，既不重试也不再被请求。
    #[test]
    fn 失败后允许重试() {
        let f = MockFetcher::new();
        let mut s = streamer();
        s.request(&[t(1, 0, 0)], &f);
        let url = f.requests()[0].clone();

        f.fail(&url, "HTTP 500");
        let done = s.poll(&f);
        assert_eq!(done.len(), 1);
        assert!(done[0].1.is_err());
        assert!(!s.is_delivered(t(1, 0, 0)));
        assert_eq!(s.stats().failed, 1);

        // 重试：会重新发起
        assert_eq!(s.request(&[t(1, 0, 0)], &f), 1);
        assert_eq!(f.requests().len(), 2, "应重新请求同一个 URL");
    }

    /// 解码失败用 `mark_failed` 也能重试。
    ///
    /// 下载成功但解码失败同样是失败——不标记的话它会被算作已交付，
    /// 永远不会再试，画面上是空的。
    #[test]
    fn 解码失败可标记重试() {
        let f = MockFetcher::new();
        let mut s = streamer();
        s.request(&[t(2, 3, 4)], &f);
        let url = f.requests()[0].clone();
        f.complete(&url, vec![0xFF, 0x00]); // 垃圾字节
        s.poll(&f);
        assert!(s.is_delivered(t(2, 3, 4)));

        // 平台层解码失败 → 撤销「已交付」
        s.mark_failed(t(2, 3, 4));
        assert!(!s.is_delivered(t(2, 3, 4)));
        assert_eq!(s.request(&[t(2, 3, 4)], &f), 1);
    }

    /// 换模板会清空状态，旧的在飞结果被丢弃。
    #[test]
    fn 换模板清空状态() {
        let f = MockFetcher::new();
        let mut s = streamer();
        s.request(&[t(1, 0, 0)], &f);
        let old_url = f.requests()[0].clone();

        s.set_template(Some("https://y/{z}/{x}/{y}.png".into()));
        // 旧请求完成了，但已不在册 → 丢弃
        f.complete(&old_url, vec![1]);
        assert!(s.poll(&f).is_empty());

        // 新模板生效
        assert_eq!(s.request(&[t(1, 0, 0)], &f), 1);
        assert_eq!(f.requests().last().unwrap(), "https://y/1/0/0.png");
    }

    /// 模板里不含坐标时，同一 URL 只发一次。
    #[test]
    fn 相同url去重() {
        let f = MockFetcher::new();
        let mut s = TileStreamer::new(Some("https://x/fixed.jpg".into()), 4);
        // 四张不同的瓦片，但模板相同 → 只该发一次
        let tiles = [t(1, 0, 0), t(1, 1, 0), t(1, 0, 1), t(1, 1, 1)];
        assert_eq!(s.request(&tiles, &f), 1);
        assert_eq!(f.requests().len(), 1);
    }

    /// 统计要准。
    #[test]
    fn 统计准确() {
        let f = MockFetcher::new();
        let mut s = TileStreamer::new(Some("https://x/{z}/{x}/{y}".into()), 4);
        s.request(&[t(1, 0, 0), t(1, 1, 0)], &f);
        assert_eq!(s.stats().started, 2);
        assert_eq!(s.stats().in_flight, 2);

        f.complete(&f.requests()[0], vec![1]);
        f.fail(&f.requests()[1], "err");
        s.poll(&f);
        let st = s.stats();
        assert_eq!(st.delivered, 1);
        assert_eq!(st.failed, 1);
        assert_eq!(st.in_flight, 0);
    }

    /// 上限为 0 会被钳到 1，否则什么都排不出去。
    #[test]
    fn 上限为零被钳制() {
        let f = MockFetcher::new();
        let mut s = TileStreamer::new(Some("https://x/{z}/{x}/{y}".into()), 0);
        assert_eq!(s.request(&[t(1, 0, 0), t(1, 1, 0)], &f), 1);
    }

    /// 不在册的结果被安静丢弃（换模板前的旧请求）。
    #[test]
    fn 陌生结果被丢弃() {
        let f = MockFetcher::new();
        let mut s = streamer();
        // 直接塞一个完成的 URL，不经过 request
        f.complete("https://unknown", vec![1]);
        assert!(s.poll(&f).is_empty());
        assert_eq!(s.stats().delivered, 0);
    }
}
