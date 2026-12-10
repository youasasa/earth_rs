//! LRU 资源缓存（按字节计容量）。
//!
//! # 为什么按字节而不是按条目数
//!
//! 一个 256×256 的影像瓦片和一张 4096×4096 的地形纹理在「条目数」上
//! 都是 1，但内存差 256 倍。按条目数限容在真实数据下毫无意义。
//!
//! 这里与 CesiumJS 1.146 有意不同：`Globe.tileCacheSize` 是**瓦片条目数**
//! （默认 100），`Cesium3DTileset.cacheBytes` 才是按字节（默认 512 MiB）。
//! 本项目统一按字节，因为两类瓦片尺寸差异大到条目数无法表达真实占用。
//!
//! # 为什么用 `BTreeSet<(clock, key)>` 而不是 `VecDeque`
//!
//! `get` 刷新 LRU 位置时，`VecDeque` 只能把 key 再 push 一份，
//! 旧副本要靠惰性删除——时间一长队列会无界增长。
//! 这里用有序集合 + 单调递增时钟，`get` 是 `O(log n)` 且不留垃圾。
//! 代价是 `K` 需要 `Ord`，对 [`crate::tile::TileId`] / `String` 都成立。
//!
//! # 与 [`crate::budget::ResourceBudget`] 的关系
//!
//! 本缓存自己维护字节账本用于决定淘汰多少；`Scheduler` 会用
//! [`InsertOutcome`] 把释放的字节同步回预算，保证两份账本一致。

use std::collections::{BTreeSet, HashMap};

use crate::StreamingError;

#[derive(Debug)]
struct Entry<V> {
    value: V,
    bytes: u64,
    clock: u64,
}

/// 一次插入的结果：被淘汰的条目与释放的字节数。
#[derive(Debug)]
pub struct InsertOutcome<K, V> {
    /// 因容量不足被淘汰的条目（最久未用优先）。
    pub evicted: Vec<(K, V)>,
    /// 淘汰释放的字节数。
    pub evicted_bytes: u64,
    /// 同 key 覆盖时释放的旧条目字节数。
    pub replaced_bytes: u64,
}

/// 缓存统计。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CacheStats {
    /// 当前条目数。
    pub entries: usize,
    /// 已占用字节。
    pub used_bytes: u64,
    /// 容量字节。
    pub capacity_bytes: u64,
    /// 命中次数。
    pub hits: u64,
    /// 未命中次数。
    pub misses: u64,
    /// 累计淘汰条目数。
    pub evictions: u64,
}

impl CacheStats {
    /// 命中率 `[0, 1]`；无访问历史时返回 0。
    pub fn hit_rate(&self) -> f64 {
        let total = self.hits + self.misses;
        if total == 0 {
            return 0.0;
        }
        self.hits as f64 / total as f64
    }
}

/// LRU 缓存。
#[derive(Debug)]
pub struct LruCache<K: Eq + std::hash::Hash + Ord + Clone, V> {
    entries: HashMap<K, Entry<V>>,
    order: BTreeSet<(u64, K)>,
    clock: u64,
    used_bytes: u64,
    capacity_bytes: u64,
    hits: u64,
    misses: u64,
    evictions: u64,
}

impl<K: Eq + std::hash::Hash + Ord + Clone, V> LruCache<K, V> {
    /// 创建缓存。容量必须非零。
    pub fn new(capacity_bytes: u64) -> Result<Self, StreamingError> {
        if capacity_bytes == 0 {
            return Err(StreamingError::ZeroCacheCapacity);
        }
        Ok(Self {
            entries: HashMap::new(),
            order: BTreeSet::new(),
            clock: 0,
            used_bytes: 0,
            capacity_bytes,
            hits: 0,
            misses: 0,
            evictions: 0,
        })
    }

    /// 条目数。
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// 是否为空。
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// 已占用字节。
    pub fn used_bytes(&self) -> u64 {
        self.used_bytes
    }

    /// 容量字节。
    pub fn capacity_bytes(&self) -> u64 {
        self.capacity_bytes
    }

    /// 取下一个时钟值。
    fn tick(&mut self) -> u64 {
        self.clock += 1;
        self.clock
    }

    /// 读取并刷新 LRU 位置。
    pub fn get(&mut self, key: &K) -> Option<&V> {
        let Some(old_clock) = self.entries.get(key).map(|e| e.clock) else {
            self.misses += 1;
            return None;
        };
        self.hits += 1;
        self.order.remove(&(old_clock, key.clone()));
        let new_clock = self.tick();
        if let Some(entry) = self.entries.get_mut(key) {
            entry.clock = new_clock;
        }
        self.order.insert((new_clock, key.clone()));
        self.entries.get(key).map(|e| &e.value)
    }

    /// 只读窥视，**不**刷新 LRU 位置。
    pub fn peek(&self, key: &K) -> Option<&V> {
        self.entries.get(key).map(|e| &e.value)
    }

    /// 是否包含 key（不影响 LRU）。
    pub fn contains(&self, key: &K) -> bool {
        self.entries.contains_key(key)
    }

    /// 插入条目，必要时淘汰最久未用的条目。
    ///
    /// 单个条目超过总容量时返回错误——允许它插入会把其它所有条目都挤掉，
    /// 表现为「加载一张图后整个地球空白」，比报错更难查。
    pub fn insert(
        &mut self,
        key: K,
        value: V,
        bytes: u64,
    ) -> Result<InsertOutcome<K, V>, StreamingError> {
        if bytes > self.capacity_bytes {
            return Err(StreamingError::EntryTooLarge {
                bytes,
                capacity: self.capacity_bytes,
            });
        }
        let mut out = InsertOutcome {
            evicted: Vec::new(),
            evicted_bytes: 0,
            replaced_bytes: 0,
        };

        // 同 key 覆盖：先释放旧占用，避免重复计账。
        if let Some((_, old_bytes)) = self.remove(&key) {
            out.replaced_bytes = old_bytes;
        }

        // 淘汰到能容纳新条目。
        loop {
            let Some(total) = self.used_bytes.checked_add(bytes) else {
                return Err(StreamingError::ByteCounterOverflow);
            };
            if total <= self.capacity_bytes {
                break;
            }
            let Some((k, v, b)) = self.evict_lru() else {
                // 缓存已空仍放不下，只能是容量与条目大小矛盾（上面已拦截）
                return Err(StreamingError::EntryTooLarge {
                    bytes,
                    capacity: self.capacity_bytes,
                });
            };
            out.evicted_bytes += b;
            out.evicted.push((k, v));
        }

        let clock = self.tick();
        self.order.insert((clock, key.clone()));
        self.entries.insert(
            key,
            Entry {
                value,
                bytes,
                clock,
            },
        );
        self.used_bytes += bytes;
        Ok(out)
    }

    /// 移除一个条目，返回 `(值, 释放字节)`。
    pub fn remove(&mut self, key: &K) -> Option<(V, u64)> {
        let entry = self.entries.remove(key)?;
        self.order.remove(&(entry.clock, key.clone()));
        self.used_bytes = self.used_bytes.saturating_sub(entry.bytes);
        Some((entry.value, entry.bytes))
    }

    /// 淘汰最久未使用的一个条目，返回 `(key, value, bytes)`。
    pub fn evict_lru(&mut self) -> Option<(K, V, u64)> {
        let (_, key) = self.order.pop_first()?;
        let entry = self.entries.remove(&key)?;
        self.used_bytes = self.used_bytes.saturating_sub(entry.bytes);
        self.evictions += 1;
        Some((key, entry.value, entry.bytes))
    }

    /// 清空缓存。
    pub fn clear(&mut self) {
        self.entries.clear();
        self.order.clear();
        self.used_bytes = 0;
    }

    /// 按 LRU 顺序列出所有 key（最久未用在前），用于诊断与测试。
    pub fn keys_lru_order(&self) -> Vec<K> {
        self.order.iter().map(|(_, k)| k.clone()).collect()
    }

    /// 统计。
    pub fn stats(&self) -> CacheStats {
        CacheStats {
            entries: self.entries.len(),
            used_bytes: self.used_bytes,
            capacity_bytes: self.capacity_bytes,
            hits: self.hits,
            misses: self.misses,
            evictions: self.evictions,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cache() -> LruCache<&'static str, u32> {
        LruCache::new(100).unwrap()
    }

    #[test]
    fn 零容量被拒绝() {
        assert!(matches!(
            LruCache::<&str, u32>::new(0),
            Err(StreamingError::ZeroCacheCapacity)
        ));
    }

    #[test]
    fn 单条目超容量被拒绝() {
        let mut c = cache();
        assert!(matches!(
            c.insert("huge", 1, 101),
            Err(StreamingError::EntryTooLarge { .. })
        ));
        assert!(c.is_empty());
    }

    #[test]
    fn 读取会刷新lru位置() {
        let mut c = cache();
        c.insert("a", 1, 40).unwrap();
        c.insert("b", 2, 40).unwrap();
        assert_eq!(c.get(&"a"), Some(&1)); // a 变成最近使用
        c.insert("c", 3, 40).unwrap(); // 必须淘汰 b
        assert!(c.contains(&"a"));
        assert!(!c.contains(&"b"));
        assert!(c.contains(&"c"));
    }

    #[test]
    fn peek不刷新lru位置() {
        let mut c = cache();
        c.insert("a", 1, 40).unwrap();
        c.insert("b", 2, 40).unwrap();
        assert_eq!(c.peek(&"a"), Some(&1));
        c.insert("c", 3, 40).unwrap(); // 应淘汰 a（peek 没刷新）
        assert!(!c.contains(&"a"));
        assert!(c.contains(&"b"));
    }

    #[test]
    fn 按字节淘汰可能一次淘汰多个() {
        let mut c = LruCache::<&str, u32>::new(100).unwrap();
        c.insert("a", 1, 30).unwrap();
        c.insert("b", 2, 30).unwrap();
        c.insert("c", 3, 30).unwrap();
        let out = c.insert("d", 4, 90).unwrap();
        assert_eq!(out.evicted.len(), 3, "腾 90 字节要淘汰 3 个 30 字节条目");
        assert_eq!(out.evicted_bytes, 90);
        assert_eq!(c.used_bytes(), 90);
        assert_eq!(c.len(), 1);
    }

    #[test]
    fn 覆盖同key不重复计字节() {
        let mut c = cache();
        c.insert("a", 1, 40).unwrap();
        let out = c.insert("a", 2, 60).unwrap();
        assert_eq!(out.replaced_bytes, 40);
        assert_eq!(c.used_bytes(), 60);
        assert_eq!(c.len(), 1);
        assert_eq!(c.get(&"a"), Some(&2));
    }

    #[test]
    fn 淘汰结果携带被淘汰的值() {
        let mut c = LruCache::<&str, u32>::new(50).unwrap();
        c.insert("a", 7, 30).unwrap();
        let out = c.insert("b", 8, 30).unwrap();
        assert_eq!(out.evicted.len(), 1);
        assert_eq!(out.evicted[0].0, "a");
        assert_eq!(out.evicted[0].1, 7);
    }

    #[test]
    fn 移除与清空释放字节() {
        let mut c = cache();
        c.insert("a", 1, 40).unwrap();
        c.insert("b", 2, 40).unwrap();
        let (v, b) = c.remove(&"a").unwrap();
        assert_eq!(v, 1);
        assert_eq!(b, 40);
        assert_eq!(c.used_bytes(), 40);
        c.clear();
        assert_eq!(c.used_bytes(), 0);
        assert!(c.is_empty());
        assert!(c.keys_lru_order().is_empty());
    }

    #[test]
    fn lru顺序正确() {
        let mut c = LruCache::<&str, u32>::new(200).unwrap();
        c.insert("a", 1, 10).unwrap();
        c.insert("b", 2, 10).unwrap();
        c.insert("c", 3, 10).unwrap();
        assert_eq!(c.keys_lru_order(), vec!["a", "b", "c"]);
        c.get(&"a");
        assert_eq!(c.keys_lru_order(), vec!["b", "c", "a"]);
    }

    #[test]
    fn 命中率统计正确() {
        let mut c = cache();
        c.insert("a", 1, 10).unwrap();
        assert_eq!(c.get(&"a"), Some(&1));
        assert_eq!(c.get(&"missing"), None);
        let s = c.stats();
        assert_eq!(s.hits, 1);
        assert_eq!(s.misses, 1);
        assert!((s.hit_rate() - 0.5).abs() < 1e-12);
        assert_eq!(s.evictions, 0);
    }

    #[test]
    fn 无访问历史时命中率为零() {
        assert_eq!(CacheStats::default().hit_rate(), 0.0);
    }
}
