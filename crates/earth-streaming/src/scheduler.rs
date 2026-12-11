//! 调度器：把优先级队列、预算与缓存串成一帧内可驱动的状态机。
//!
//! # 一帧的调用顺序
//!
//! ```text
//! begin_frame()
//!   → request(...)            为可见瓦片入队（重复 key 自动去重）
//!   → cancel_not_in(visible)  取消上一帧视锥内、这一帧已看不见的请求
//!   → tick()                  按预算派发，返回这批要真正发起的 RequestId
//!   → complete(id, bytes)     数据回来后写入缓存，必要时淘汰旧瓦片
//! ```
//!
//! 调度器**不碰网络、不碰线程、不碰 GPU**。它只回答三个问题：
//! 现在该发哪些请求、哪些该取消、数据放哪。
//! 具体实现（HTTP 客户端、worker 池）属于 `earth-platform`，
//! 这样本层可以在无网络的 CI 里被完整测试。
//!
//! # 账本一致性
//!
//! `ResourceBudget` 与 `LruCache` 各有一份字节计数。插入数据时：
//!
//! 1. 先让缓存淘汰到能放下新条目，拿到 [`InsertOutcome`]；
//! 2. 用 `release(evicted + replaced)` 把释放量同步回预算；
//! 3. 再用 `try_reserve(new_bytes)` 记账。
//!
//! 缓存容量在构造时取自预算上限，因此第 3 步必然成功。
//! 这个顺序不能反：先 reserve 会误判超预算，先淘汰却不同步会让预算虚高。

use std::collections::HashSet;

use crate::{
    StreamingError,
    budget::{BudgetSnapshot, ResourceBudget},
    cache::{CacheStats, InsertOutcome, LruCache},
    priority::RequestPriority,
    request::{Request, RequestId, RequestQueue, RequestStats},
};

/// 一次完成事件：调用方可能需要据此释放被淘汰条目对应的 GPU 资源。
#[derive(Debug)]
pub struct Completion<K> {
    /// 完成的请求。
    pub id: RequestId,
    /// 资源键。
    pub key: K,
    /// 因容量不足被淘汰的旧资源。
    pub evicted: Vec<(K, Vec<u8>)>,
}

/// 调度器全局统计。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SchedulerStats {
    /// 已推进的帧数。
    pub frame: u64,
    /// 累计派发次数。
    pub dispatched: u64,
    /// 累计完成次数。
    pub completed: u64,
    /// 请求状态统计。
    pub requests: RequestStats,
    /// 缓存统计。
    pub cache: CacheStats,
    /// 预算快照。
    pub budget: BudgetSnapshot,
}

/// 流式调度器。
#[derive(Debug)]
pub struct Scheduler<K: Eq + std::hash::Hash + Ord + Clone> {
    queue: RequestQueue<K>,
    budget: ResourceBudget,
    cache: LruCache<K, Vec<u8>>,
    frame: u64,
    dispatched: u64,
    completed: u64,
}

impl<K: Eq + std::hash::Hash + Ord + Clone> Scheduler<K> {
    /// 用给定预算构造；缓存容量取自预算上限，保证两份账本可比。
    pub fn new(budget: ResourceBudget) -> Self {
        let capacity = budget.snapshot().max_bytes;
        Self {
            queue: RequestQueue::new(),
            cache: LruCache::new(capacity).expect("预算非零，缓存容量必然合法"),
            budget,
            frame: 0,
            dispatched: 0,
            completed: 0,
        }
    }

    /// 使用桌面默认预算。
    pub fn with_defaults() -> Self {
        Self::new(ResourceBudget::desktop_default())
    }

    /// 开始新的一帧。
    pub fn begin_frame(&mut self) -> u64 {
        self.frame += 1;
        self.frame
    }

    /// 当前帧号。
    pub fn frame(&self) -> u64 {
        self.frame
    }

    /// 为资源提交请求。同一 key 已有活动请求时返回错误，不做重复入队。
    pub fn request(
        &mut self,
        key: K,
        priority: RequestPriority,
    ) -> Result<RequestId, StreamingError> {
        self.budget.try_queue()?;
        match self.queue.enqueue(key, priority) {
            Ok(id) => Ok(id),
            Err(e) => {
                // 入队失败要回滚排队计数，否则预算会永久少一个名额。
                self.budget.cancel_queued();
                Err(e)
            }
        }
    }

    /// 查询某 key 是否已有活动请求。
    pub fn find_active(&self, key: &K) -> Option<RequestId> {
        self.queue.find_active(key)
    }

    /// 查询请求对应的资源键（供完成回调定位瓦片）。
    ///
    /// 派发后调用方通常只持有 [`RequestId`]，但要写图集 slot 得知道
    /// 是哪个 `TileId`。让调度器自己回答，避免上层再维护一份
    /// `id → key` 映射而产生不一致。
    pub fn key_of(&self, id: RequestId) -> Option<&K> {
        self.queue.get(id).map(|r| &r.key)
    }

    /// 调整排队中请求的优先级。
    pub fn reprioritize(&mut self, id: RequestId, priority: RequestPriority) -> bool {
        self.queue.reprioritize(id, priority)
    }

    /// 取消单个请求，并同步预算计数。
    pub fn cancel(&mut self, id: RequestId) -> bool {
        let was_in_flight = self
            .queue
            .get(id)
            .is_some_and(|r| matches!(r.state(), crate::request::RequestState::InFlight));
        if !self.queue.cancel(id) {
            return false;
        }
        if was_in_flight {
            self.budget.complete();
        } else {
            self.budget.cancel_queued();
        }
        true
    }

    /// 取消所有 key 不在 `visible` 集合中的活动请求。
    ///
    /// 相机移动后的标准操作：上一帧的可见集里，大部分瓦片这一帧已经
    /// 出画，继续下载纯属浪费带宽。
    pub fn cancel_not_in(&mut self, visible: &HashSet<K>) -> usize {
        let ids: Vec<RequestId> = self.queue.active_ids_not_in(visible);
        let mut n = 0;
        for id in ids {
            if self.cancel(id) {
                n += 1;
            }
        }
        n
    }

    /// 取消满足条件的活动请求。
    pub fn cancel_matching<F>(&mut self, predicate: F) -> usize
    where
        F: Fn(&Request<K>) -> bool,
    {
        let ids: Vec<RequestId> = self.queue.active_ids_matching(predicate);
        let mut n = 0;
        for id in ids {
            if self.cancel(id) {
                n += 1;
            }
        }
        n
    }

    /// 派发本帧可发起的请求，返回它们的 id。
    ///
    /// 派发数量受 `max_in_flight` 限制；优先级由队列决定。
    pub fn tick(&mut self) -> Vec<RequestId> {
        let mut out = Vec::new();
        while self.budget.can_dispatch() {
            let Some(id) = self.queue.pop_next() else {
                break;
            };
            // can_dispatch 已保证额度，这里只做计数同步。
            if self.budget.try_dispatch().is_err() {
                log::warn!("预算与队列计数不一致，跳过一次派发");
                break;
            }
            self.dispatched += 1;
            out.push(id);
        }
        out
    }

    /// 请求成功：写入缓存并同步预算，返回被淘汰的旧资源。
    pub fn complete(
        &mut self,
        id: RequestId,
        data: Vec<u8>,
    ) -> Result<Completion<K>, StreamingError> {
        let key = self
            .queue
            .get(id)
            .ok_or(StreamingError::UnknownRequest(id.value()))?
            .key
            .clone();
        self.queue.complete(id)?;
        self.budget.complete();

        let bytes = data.len() as u64;
        let outcome: InsertOutcome<K, Vec<u8>> = self.cache.insert(key.clone(), data, bytes)?;
        self.budget
            .release(outcome.evicted_bytes + outcome.replaced_bytes);
        self.budget.try_reserve(bytes)?;
        self.completed += 1;
        Ok(Completion {
            id,
            key,
            evicted: outcome.evicted,
        })
    }

    /// 请求失败：释放并发额度，不写缓存。
    pub fn fail(&mut self, id: RequestId, reason: impl Into<String>) -> Result<(), StreamingError> {
        self.queue.fail(id, reason)?;
        self.budget.complete();
        Ok(())
    }

    /// 读取缓存（不刷新 LRU，也不影响命中统计）。
    pub fn cached(&self, key: &K) -> Option<&Vec<u8>> {
        self.cache.peek(key)
    }

    /// 读取缓存并刷新 LRU。
    pub fn touch(&mut self, key: &K) -> Option<&Vec<u8>> {
        self.cache.get(key)
    }

    /// 缓存是否已有该资源。
    pub fn is_cached(&self, key: &K) -> bool {
        self.cache.contains(key)
    }

    /// 只读访问缓存（供渲染层遍历）。
    pub fn cache(&self) -> &LruCache<K, Vec<u8>> {
        &self.cache
    }

    /// 只读访问队列。
    pub fn queue(&self) -> &RequestQueue<K> {
        &self.queue
    }

    /// 清理终态请求记录。
    pub fn reap(&mut self) -> usize {
        self.queue.reap_terminal()
    }

    /// 全局统计。
    pub fn stats(&self) -> SchedulerStats {
        SchedulerStats {
            frame: self.frame,
            dispatched: self.dispatched,
            completed: self.completed,
            requests: self.queue.stats(),
            cache: self.cache.stats(),
            budget: self.budget.snapshot(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn small() -> Scheduler<&'static str> {
        // 100 字节缓存、同时 2 个请求、最多排 10 个
        Scheduler::new(ResourceBudget::new(100, 2, 10).unwrap())
    }

    #[test]
    fn 一帧派发受并发上限约束() {
        let mut s = small();
        for key in ["t0", "t1", "t2", "t3", "t4"] {
            s.request(key, RequestPriority::from_score(1.0)).unwrap();
        }
        let batch = s.tick();
        assert_eq!(batch.len(), 2);
        assert_eq!(s.stats().budget.in_flight, 2);
        assert_eq!(s.tick().len(), 0, "额度已满时不能继续派发");
    }

    #[test]
    fn 完成后额度释放且数据进入缓存() {
        let mut s = small();
        let a = s.request("a", RequestPriority::critical()).unwrap();
        s.tick();
        let c = s.complete(a, vec![1, 2, 3, 4]).unwrap();
        assert!(c.evicted.is_empty());
        assert_eq!(s.cached(&"a"), Some(&vec![1, 2, 3, 4]));
        assert_eq!(s.stats().budget.in_flight, 0);
        assert_eq!(s.stats().budget.used_bytes, 4);
        assert_eq!(s.stats().completed, 1);
    }

    #[test]
    fn 超预算自动淘汰且预算同步释放() {
        let mut s = small();
        let a = s.request("a", RequestPriority::from_score(1.0)).unwrap();
        s.tick();
        s.complete(a, vec![0; 60]).unwrap();
        assert_eq!(s.stats().budget.used_bytes, 60);

        let b = s.request("b", RequestPriority::from_score(1.0)).unwrap();
        s.tick();
        let c = s.complete(b, vec![1; 60]).unwrap();
        assert_eq!(c.evicted.len(), 1);
        assert_eq!(c.evicted[0].0, "a");
        assert_eq!(s.stats().budget.used_bytes, 60, "预算必须等于缓存实际占用");
        assert_eq!(s.stats().cache.used_bytes, 60);
        assert!(!s.is_cached(&"a"));
    }

    #[test]
    fn 取消视锥外请求不泄漏并发额度() {
        let mut s = small();
        let a = s.request("a", RequestPriority::from_score(5.0)).unwrap();
        let _b = s.request("b", RequestPriority::from_score(1.0)).unwrap();
        s.tick();
        assert_eq!(s.stats().budget.in_flight, 2);
        assert!(s.cancel(a)); // a 已 in-flight
        assert_eq!(s.stats().budget.in_flight, 1);
        let visible: HashSet<&str> = HashSet::new();
        let n = s.cancel_not_in(&visible);
        assert_eq!(n, 1);
        assert_eq!(s.stats().budget.in_flight, 0);
        assert_eq!(s.stats().requests.cancelled, 2);
    }

    #[test]
    fn 重复请求被拒绝且不占用排队名额() {
        let mut s = small();
        s.request("a", RequestPriority::from_score(1.0)).unwrap();
        assert!(matches!(
            s.request("a", RequestPriority::from_score(2.0)),
            Err(StreamingError::DuplicateRequest)
        ));
        assert_eq!(s.stats().budget.queued, 1, "失败的入队必须回滚预算");
    }

    #[test]
    fn 失败释放额度且不污染缓存() {
        let mut s = small();
        let a = s.request("a", RequestPriority::from_score(1.0)).unwrap();
        s.tick();
        s.fail(a, "HTTP 404").unwrap();
        assert_eq!(s.stats().budget.in_flight, 0);
        assert!(!s.is_cached(&"a"));
        assert_eq!(s.stats().requests.failed, 1);
    }

    #[test]
    fn 完整链路可继续派发新请求() {
        let mut s = small();
        s.begin_frame();
        let a = s.request("a", RequestPriority::from_score(10.0)).unwrap();
        let batch = s.tick();
        assert_eq!(batch, vec![a]);
        s.complete(a, vec![9; 10]).unwrap();

        s.begin_frame();
        let b = s.request("b", RequestPriority::from_score(5.0)).unwrap();
        assert_eq!(s.tick(), vec![b]);
        assert_eq!(s.frame(), 2);
        s.complete(b, vec![8; 10]).unwrap();
        assert_eq!(s.stats().budget.used_bytes, 20);
        assert_eq!(s.stats().completed, 2);
    }

    #[test]
    fn 完成后同key可再次请求() {
        let mut s = small();
        let a = s.request("a", RequestPriority::from_score(1.0)).unwrap();
        s.tick();
        s.complete(a, vec![1; 10]).unwrap();
        assert!(s.request("a", RequestPriority::from_score(2.0)).is_ok());
    }

    #[test]
    fn 命中缓存刷新lru但不改变字节账本() {
        let mut s = small();
        let a = s.request("a", RequestPriority::from_score(1.0)).unwrap();
        s.tick();
        s.complete(a, vec![1; 30]).unwrap();
        let b = s.request("b", RequestPriority::from_score(1.0)).unwrap();
        s.tick();
        s.complete(b, vec![2; 30]).unwrap();
        assert_eq!(s.touch(&"a"), Some(&vec![1; 30]));
        let c = s.request("c", RequestPriority::from_score(1.0)).unwrap();
        s.tick();
        let out = s.complete(c, vec![3; 50]).unwrap();
        assert_eq!(out.evicted.len(), 1);
        assert_eq!(out.evicted[0].0, "b", "a 刚被 touch，应保留");
        assert_eq!(s.stats().budget.used_bytes, s.stats().cache.used_bytes);
    }

    #[test]
    fn 清理终态请求不影响缓存() {
        let mut s = small();
        let a = s.request("a", RequestPriority::from_score(1.0)).unwrap();
        s.tick();
        s.complete(a, vec![1; 10]).unwrap();
        assert_eq!(s.reap(), 1);
        assert!(s.is_cached(&"a"), "reap 只清请求记录，不清缓存");
    }
}
