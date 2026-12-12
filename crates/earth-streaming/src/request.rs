//! 请求状态机与优先级队列。
//!
//! # 为什么不用「直接发请求、回来再说」
//!
//! 地球瓦片请求有三个特点：来得快（一帧上千个）、会过期（相机一转全作废）、
//! 有依赖（父瓦片没到，子瓦片不能显示）。所以请求必须是**可查询、
//! 可取消、可改优先级**的一等对象，而不是散落在各处的 future 句柄。
//!
//! # 两种经典坑
//!
//! 1. **ABA 问题**：`RequestId` 若复用槽位编号，一个旧请求的完成回调会
//!    「完成」一个恰好复用了同一编号的新请求。这里用单调递增的 `u64`，
//!    不复用，从根上消除 ABA。
//! 2. **惰性删除的陈旧堆条目**：改优先级时不能真的去 `BinaryHeap` 里
//!    找旧条目（那是 O(n) 且 `BinaryHeap` 不支持）。做法是推一个新条目，
//!    每个请求记录当前 `seq`，出队时 `seq` 对不上就跳过。
//!    忘了这一步会表现为「改了优先级但顺序没变」。

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};

use crate::{StreamingError, priority::RequestPriority};

/// 请求标识。单调递增，永不复用。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct RequestId(u64);

impl RequestId {
    /// 数值形式，便于日志与映射到外部句柄。
    pub fn value(self) -> u64 {
        self.0
    }
}

/// 请求的生命周期状态。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RequestState {
    /// 在队列中等待派发。
    Queued,
    /// 已派发，等待 IO / 解码完成。
    InFlight,
    /// 数据已就绪。
    Ready,
    /// 失败，附原因。
    Failed(String),
    /// 被取消（视锥外、被更高优先级取代、主动放弃）。
    Cancelled,
}

impl RequestState {
    /// 是否已进入终态，不会再被派发。
    pub fn is_terminal(&self) -> bool {
        matches!(self, Self::Ready | Self::Failed(_) | Self::Cancelled)
    }

    /// 可读名称。
    pub fn label(&self) -> &'static str {
        match self {
            Self::Queued => "queued",
            Self::InFlight => "in-flight",
            Self::Ready => "ready",
            Self::Failed(_) => "failed",
            Self::Cancelled => "cancelled",
        }
    }
}

/// 一个请求。`K` 是资源键（通常是 [`crate::tile::TileId`] 或 URL）。
#[derive(Debug, Clone)]
pub struct Request<K> {
    /// 标识。
    pub id: RequestId,
    /// 资源键。
    pub key: K,
    /// 当前优先级（可能被 `reprioritize` 更新）。
    pub priority: RequestPriority,
    state: RequestState,
    /// 当前有效的堆条目序号，用于惰性删除。
    seq: u64,
}

impl<K> Request<K> {
    /// 当前状态。
    pub fn state(&self) -> &RequestState {
        &self.state
    }

    /// 失败原因（仅失败态有值）。
    pub fn failure_reason(&self) -> Option<&str> {
        match &self.state {
            RequestState::Failed(reason) => Some(reason),
            _ => None,
        }
    }
}

/// 队列统计。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RequestStats {
    /// 累计创建的请求数。
    pub created: u64,
    /// 排队中。
    pub queued: usize,
    /// 进行中。
    pub in_flight: usize,
    /// 已就绪。
    pub ready: usize,
    /// 已失败。
    pub failed: usize,
    /// 已取消。
    pub cancelled: usize,
}

/// 堆中的排序条目。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct QueueEntry {
    priority: RequestPriority,
    seq: u64,
    id: RequestId,
}

impl Ord for QueueEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        self.priority
            .cmp(&other.priority)
            // 同优先级时先入队的先出队（seq 小的更大）
            .then_with(|| other.seq.cmp(&self.seq))
            // 最后用 id 保证全序，避免 Ord 与 Eq 不一致
            .then_with(|| self.id.cmp(&other.id))
    }
}

impl PartialOrd for QueueEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// 优先级请求队列。
#[derive(Debug)]
pub struct RequestQueue<K: Eq + std::hash::Hash + Clone> {
    heap: BinaryHeap<QueueEntry>,
    entries: HashMap<RequestId, Request<K>>,
    active_by_key: HashMap<K, RequestId>,
    next_id: u64,
    next_seq: u64,
    stats: RequestStats,
}

impl<K: Eq + std::hash::Hash + Clone> RequestQueue<K> {
    /// 空队列。
    pub fn new() -> Self {
        Self {
            heap: BinaryHeap::new(),
            entries: HashMap::new(),
            active_by_key: HashMap::new(),
            next_id: 0,
            next_seq: 0,
            stats: RequestStats::default(),
        }
    }

    /// 入队。同一个 key 同时只允许一个活动请求。
    pub fn enqueue(
        &mut self,
        key: K,
        priority: RequestPriority,
    ) -> Result<RequestId, StreamingError> {
        if self.active_by_key.contains_key(&key) {
            return Err(StreamingError::DuplicateRequest);
        }
        let id = RequestId(self.next_id);
        let seq = self.next_seq;
        self.next_id += 1;
        self.next_seq += 1;

        self.entries.insert(
            id,
            Request {
                id,
                key: key.clone(),
                priority,
                state: RequestState::Queued,
                seq,
            },
        );
        self.active_by_key.insert(key, id);
        self.heap.push(QueueEntry { priority, seq, id });
        self.stats.created += 1;
        self.stats.queued += 1;
        Ok(id)
    }

    /// 查询某个 key 是否已有活动请求。
    pub fn find_active(&self, key: &K) -> Option<RequestId> {
        self.active_by_key.get(key).copied()
    }

    /// 按优先级取下一个待派发请求，并标记为 `InFlight`。
    ///
    /// 会自动跳过已取消、已改优先级的陈旧堆条目。
    pub fn pop_next(&mut self) -> Option<RequestId> {
        while let Some(entry) = self.heap.pop() {
            let Some(req) = self.entries.get_mut(&entry.id) else {
                continue;
            };
            if req.seq != entry.seq || req.state != RequestState::Queued {
                continue;
            }
            req.state = RequestState::InFlight;
            self.stats.queued -= 1;
            self.stats.in_flight += 1;
            return Some(entry.id);
        }
        None
    }

    /// 调整仍在排队中的请求优先级。
    ///
    /// 已派发的请求不能改优先级——IO 已经发出去了，改了也没用，
    /// 只会让统计失真。返回 `false` 表示请求不在可改状态。
    pub fn reprioritize(&mut self, id: RequestId, priority: RequestPriority) -> bool {
        let Some(req) = self.entries.get_mut(&id) else {
            return false;
        };
        if req.state != RequestState::Queued {
            return false;
        }
        let seq = self.next_seq;
        self.next_seq += 1;
        req.seq = seq;
        req.priority = priority;
        self.heap.push(QueueEntry { priority, seq, id });
        true
    }

    /// 取消请求。返回是否真的取消了（终态请求返回 `false`）。
    pub fn cancel(&mut self, id: RequestId) -> bool {
        let Some(req) = self.entries.get_mut(&id) else {
            return false;
        };
        if req.state.is_terminal() {
            return false;
        }
        match &req.state {
            RequestState::Queued => self.stats.queued -= 1,
            RequestState::InFlight => self.stats.in_flight -= 1,
            _ => unreachable!("终态已在上面排除"),
        }
        req.state = RequestState::Cancelled;
        self.stats.cancelled += 1;
        self.active_by_key.remove(&req.key);
        true
    }

    /// 收集「不在可见集合中」的活动请求 id。
    ///
    /// 与 [`RequestQueue::cancel_matching`] 分开提供，是因为调度器需要
    /// 在取消每个 id 时同步预算计数，不能让队列内部直接改状态。
    pub fn active_ids_not_in(&self, visible: &std::collections::HashSet<K>) -> Vec<RequestId> {
        self.entries
            .values()
            .filter(|r| !r.state.is_terminal() && !visible.contains(&r.key))
            .map(|r| r.id)
            .collect()
    }

    /// 收集满足条件的活动请求 id。
    pub fn active_ids_matching<F>(&self, predicate: F) -> Vec<RequestId>
    where
        F: Fn(&Request<K>) -> bool,
    {
        self.entries
            .values()
            .filter(|r| !r.state.is_terminal() && predicate(*r))
            .map(|r| r.id)
            .collect()
    }

    /// 批量取消满足条件的活动请求，返回取消数量。
    ///
    /// 这是流式调度最核心的操作：相机一动，上一帧视锥内的请求
    /// 大部分立刻作废，必须**当场**取消，否则网络带宽全花在看不见的瓦片上。
    pub fn cancel_matching<F>(&mut self, predicate: F) -> usize
    where
        F: Fn(&Request<K>) -> bool,
    {
        let ids: Vec<RequestId> = self
            .entries
            .values()
            .filter(|r| !r.state.is_terminal() && predicate(*r))
            .map(|r| r.id)
            .collect();
        let mut count = 0;
        for id in ids {
            if self.cancel(id) {
                count += 1;
            }
        }
        count
    }

    /// 标记请求成功完成。
    pub fn complete(&mut self, id: RequestId) -> Result<(), StreamingError> {
        let Some(req) = self.entries.get_mut(&id) else {
            return Err(StreamingError::UnknownRequest(id.value()));
        };
        if req.state != RequestState::InFlight {
            return Err(StreamingError::InvalidTransition {
                from: req.state.label(),
                to: "Ready",
            });
        }
        req.state = RequestState::Ready;
        self.stats.in_flight -= 1;
        self.stats.ready += 1;
        self.active_by_key.remove(&req.key);
        Ok(())
    }

    /// 标记请求失败。
    pub fn fail(&mut self, id: RequestId, reason: impl Into<String>) -> Result<(), StreamingError> {
        let Some(req) = self.entries.get_mut(&id) else {
            return Err(StreamingError::UnknownRequest(id.value()));
        };
        if req.state != RequestState::InFlight {
            return Err(StreamingError::InvalidTransition {
                from: req.state.label(),
                to: "Failed",
            });
        }
        req.state = RequestState::Failed(reason.into());
        self.stats.in_flight -= 1;
        self.stats.failed += 1;
        self.active_by_key.remove(&req.key);
        Ok(())
    }

    /// 只读查询。
    pub fn get(&self, id: RequestId) -> Option<&Request<K>> {
        self.entries.get(&id)
    }

    /// 当前统计。
    pub fn stats(&self) -> RequestStats {
        self.stats
    }

    /// 活动请求总数（排队 + 进行中）。
    pub fn active_count(&self) -> usize {
        self.stats.queued + self.stats.in_flight
    }

    /// 移除终态记录，防止长时间运行时 `HashMap` 无限增长。
    ///
    /// 返回清理掉的条数。调用方应在消费完 `Ready` 数据后定期调用。
    pub fn reap_terminal(&mut self) -> usize {
        let ids: Vec<RequestId> = self
            .entries
            .values()
            .filter(|r| r.state.is_terminal())
            .map(|r| r.id)
            .collect();
        let n = ids.len();
        for id in ids {
            self.entries.remove(&id);
        }
        n
    }
}

impl<K: Eq + std::hash::Hash + Clone> Default for RequestQueue<K> {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **排队中的条目必须能被 `pop_next` 全部取走。**
    ///
    /// # 这条守的是一个实测出现的死锁
    ///
    /// Web 端放大到城市级时，`RequestStats` 显示
    /// `queued: 37, in_flight: 0`，而 `Scheduler::tick()` 每帧派发 0 个
    /// ——队列里明明有 37 个待发请求，却一个也弹不出来，于是
    /// **除了最早到达的少数瓦片，其余全部停在「糊」的状态**
    /// （截图表现为：画面正中一块清晰、周围全是马赛克）。
    ///
    /// 根因在 `heap` 是**懒删除**的：`cancel` 只改 `entries` 里的状态，
    /// 不摘 heap 条目，靠 `req.seq != entry.seq` 跳过过期条目。
    /// 如果同一个 key 被 cancel 后重新 enqueue，新条目的 seq 一定更大，
    /// 老条目应当被跳过——但如果「跳过」的判定写错，就会把**有效条目**
    /// 也跳过，`pop_next` 一路弹空返回 `None`，而 `stats.queued` 仍 > 0。
    ///
    /// 这条测试直接钉住「enqueue N 个 → pop N 个」这个最基本的性质。
    #[test]
    fn 排队条目必须能全部取出() {
        let mut q: RequestQueue<u32> = RequestQueue::new();
        let n: usize = 37;
        for i in 0..n {
            q.enqueue(i as u32, p(1.0)).unwrap();
        }
        assert_eq!(q.stats().queued, n, "入队后 queued 应等于入队数");

        let mut popped = 0;
        while q.pop_next().is_some() {
            popped += 1;
        }
        assert_eq!(
            popped,
            n,
            "应能弹出全部 {n} 个排队条目，实际只弹出 {popped} 个\
             （stats.queued={}）",
            q.stats().queued
        );
        assert_eq!(q.stats().queued, 0);
        assert_eq!(q.stats().in_flight, n);
    }

    /// **cancel 后重新 enqueue 同一个 key，新条目仍能被取出。**
    ///
    /// 这正是引擎每帧做的：`cancel_not_in(可见集)` + 对可见瓦片
    /// `request`。相机轻微移动时大量瓦片会被 cancel 又立刻重排，
    /// 这条路径必须不能把队列搞死。
    #[test]
    fn 取消后重新入队仍可取出生效() {
        let mut q: RequestQueue<u32> = RequestQueue::new();
        // 先全部入队再取消（模拟「上一帧的瓦片出画」）。
        let ids: Vec<_> = (0..10).map(|i| q.enqueue(i, p(1.0)).unwrap()).collect();
        for id in ids {
            q.cancel(id);
        }
        assert_eq!(q.stats().queued, 0, "取消后 queued 应归零");

        // 重新入队同一批 key。
        for i in 0..10 {
            q.enqueue(i, p(1.0)).expect("取消后同一 key 应可重新入队");
        }
        let mut popped = 0;
        while q.pop_next().is_some() {
            popped += 1;
        }
        assert_eq!(popped, 10, "重新入队的 10 个都应能弹出，实际 {popped}");
    }

    fn p(score: f64) -> RequestPriority {
        RequestPriority::from_score(score)
    }

    #[test]
    fn 按优先级出队() {
        let mut q = RequestQueue::new();
        q.enqueue("low", p(1.0)).unwrap();
        q.enqueue("high", p(100.0)).unwrap();
        q.enqueue("mid", p(10.0)).unwrap();
        let first = q.pop_next().unwrap();
        assert_eq!(q.get(first).unwrap().key, "high");
        let second = q.pop_next().unwrap();
        assert_eq!(q.get(second).unwrap().key, "mid");
    }

    #[test]
    fn 同优先级按入队顺序() {
        let mut q = RequestQueue::new();
        q.enqueue("a", p(5.0)).unwrap();
        q.enqueue("b", p(5.0)).unwrap();
        q.enqueue("c", p(5.0)).unwrap();
        for expected in ["a", "b", "c"] {
            let id = q.pop_next().unwrap();
            assert_eq!(q.get(id).unwrap().key, expected);
        }
    }

    #[test]
    fn 关键档优先于高分普通档() {
        let mut q = RequestQueue::new();
        q.enqueue("normal", p(1e9)).unwrap();
        q.enqueue("parent", RequestPriority::critical()).unwrap();
        let id = q.pop_next().unwrap();
        assert_eq!(q.get(id).unwrap().key, "parent");
    }

    #[test]
    fn 改优先级后旧堆条目被跳过() {
        let mut q = RequestQueue::new();
        let a = q.enqueue("a", p(1.0)).unwrap();
        q.enqueue("b", p(50.0)).unwrap();
        assert!(q.reprioritize(a, p(100.0)), "排队中的请求应可改优先级");
        let id = q.pop_next().unwrap();
        assert_eq!(id, a, "提权后 a 应先出队");
        assert_eq!(q.stats().queued, 1);
    }

    #[test]
    fn 已派发请求不能改优先级() {
        let mut q = RequestQueue::new();
        let a = q.enqueue("a", p(1.0)).unwrap();
        q.pop_next().unwrap();
        assert!(!q.reprioritize(a, p(999.0)));
    }

    #[test]
    fn 取消后不再被派发() {
        let mut q = RequestQueue::new();
        let a = q.enqueue("a", p(100.0)).unwrap();
        q.enqueue("b", p(1.0)).unwrap();
        assert!(q.cancel(a));
        let id = q.pop_next().unwrap();
        assert_eq!(q.get(id).unwrap().key, "b");
        assert_eq!(q.pop_next(), None);
        assert_eq!(q.stats().cancelled, 1);
    }

    #[test]
    fn 取消进行中的请求会释放并发额度() {
        let mut q = RequestQueue::new();
        let a = q.enqueue("a", p(1.0)).unwrap();
        q.pop_next().unwrap();
        assert_eq!(q.stats().in_flight, 1);
        assert!(q.cancel(a));
        assert_eq!(q.stats().in_flight, 0);
        assert!(!q.cancel(a), "重复取消应返回 false");
    }

    #[test]
    fn 批量取消只作用于活动请求() {
        let mut q = RequestQueue::new();
        q.enqueue("keep", p(1.0)).unwrap();
        q.enqueue("drop-a", p(2.0)).unwrap();
        q.enqueue("drop-b", p(3.0)).unwrap();
        let n = q.cancel_matching(|r| r.key.starts_with("drop"));
        assert_eq!(n, 2);
        assert_eq!(q.active_count(), 1);
    }

    #[test]
    fn 完成与失败的状态转换被严格校验() {
        let mut q = RequestQueue::new();
        let a = q.enqueue("a", p(1.0)).unwrap();
        assert!(q.complete(a).is_err(), "未派发不能直接完成");
        q.pop_next().unwrap();
        q.complete(a).unwrap();
        assert!(q.complete(a).is_err(), "不能重复完成");
        assert_eq!(q.get(a).unwrap().state(), &RequestState::Ready);

        let b = q.enqueue("b", p(1.0)).unwrap();
        q.pop_next().unwrap();
        q.fail(b, "HTTP 404").unwrap();
        assert_eq!(q.get(b).unwrap().failure_reason(), Some("HTTP 404"));
        assert_eq!(q.stats().failed, 1);
    }

    #[test]
    fn 未知请求报错() {
        let mut q: RequestQueue<&str> = RequestQueue::new();
        assert!(matches!(
            q.complete(RequestId(999)),
            Err(StreamingError::UnknownRequest(999))
        ));
    }

    #[test]
    fn 同一key不能重复入队且终态后可再次请求() {
        let mut q = RequestQueue::new();
        let a = q.enqueue("tile", p(1.0)).unwrap();
        assert!(matches!(
            q.enqueue("tile", p(2.0)),
            Err(StreamingError::DuplicateRequest)
        ));
        q.pop_next().unwrap();
        q.complete(a).unwrap();
        assert!(q.enqueue("tile", p(3.0)).is_ok(), "完成后应允许重新请求");
    }

    #[test]
    fn 请求id单调递增不复用() {
        let mut q = RequestQueue::new();
        let a = q.enqueue("a", p(1.0)).unwrap();
        let b = q.enqueue("b", p(1.0)).unwrap();
        assert!(b.value() > a.value());
        q.cancel(a);
        let c = q.enqueue("c", p(1.0)).unwrap();
        assert_ne!(c.value(), a.value(), "取消后不能复用旧 id");
    }

    #[test]
    fn 清理终态记录但不影响活动请求() {
        let mut q = RequestQueue::new();
        let a = q.enqueue("a", p(1.0)).unwrap();
        q.pop_next().unwrap();
        q.complete(a).unwrap();
        let _b = q.enqueue("b", p(1.0)).unwrap();
        assert_eq!(q.reap_terminal(), 1);
        assert!(q.get(a).is_none());
        assert_eq!(q.active_count(), 1);
    }
}
