//! 带容量上限的影像瓦片缓存（LRU）。
//!
//! # 为什么需要它
//!
//! Web 端把下载到的 Mercator 瓦片存进 `imagery_mosaic_cache` 供拼 mosaic
//! 复用，但那个 `HashMap` **没有任何容量上限**。长时间移动相机、逐级缩放，
//! 缓存只增不减：
//!
//! - 一张 256×256 的 RGBA 瓦片占 256 KB；
//! - 全球 L10 深层级有数百万张；
//! - 全程走一遍轻松上 GB，浏览器标签页会被 OOM 杀掉。
//!
//! # 为什么不用 `HashMap` + 手动剔除
//!
//! 手动剔除要么按插入顺序（会把热瓦片也剔掉，下次还得重下），要么需要
//! 自己维护访问计数。LRU 是这类「按需复用、总量有限」场景的标准答案，
//! 且逻辑集中在一处，能原生单测。
//!
//! # 实现
//!
//! 用 `HashMap` + 单调递增的访问序号模拟 LRU：每次 `get` 刷新序号，
//! 超容量时剔除序号最小的。不做成双向链表是因为容量（默认 2048 张）
//! 下 `get`/`put` 都是 O(1)，剔除时 O(n) 扫一遍也足够快——
//! 剔除每插一批才发生一次，不是每帧。

use std::collections::HashMap;

/// 默认容量：2048 张 × 256 KB ≈ 512 MB 上限。
pub const DEFAULT_CAPACITY: usize = 2048;

/// 带容量上限的 LRU 缓存。
#[derive(Debug)]
pub struct LruImageCache<K, V> {
    map: HashMap<K, (V, u64)>,
    capacity: usize,
    tick: u64,
}

impl<K: std::hash::Hash + Eq + Copy, V> LruImageCache<K, V> {
    /// 新建。`capacity` 为 0 时按 1 处理（容量为 0 的缓存没有意义，
    /// 但也不该 panic——它只是「什么都不留」）。
    pub fn new(capacity: usize) -> Self {
        Self {
            map: HashMap::new(),
            capacity: capacity.max(1),
            tick: 0,
        }
    }

    /// 查询并**刷新访问时间**（这使它是真正的 LRU 而不是 FIFO）。
    pub fn get(&mut self, key: K) -> Option<&V> {
        self.tick += 1;
        let tick = self.tick;
        let entry = self.map.get_mut(&key)?;
        entry.1 = tick;
        Some(&entry.0)
    }

    /// 只查询、不刷新（诊断 / 判定「是否已缓存」用）。
    ///
    /// 去重判断要调它——如果去重也刷新 LRU，会让**只是路过**的瓦片
    /// 挤掉真正在用的瓦片。
    pub fn contains(&self, key: K) -> bool {
        self.map.contains_key(&key)
    }

    /// 插入，超容量时剔除最久未访问的。
    pub fn insert(&mut self, key: K, value: V) {
        self.tick += 1;
        let tick = self.tick;
        self.map.insert(key, (value, tick));
        while self.map.len() > self.capacity {
            let Some(victim) = self
                .map
                .iter()
                .min_by_key(|(_, (_, t))| *t)
                .map(|(k, _)| *k)
            else {
                break;
            };
            self.map.remove(&victim);
        }
    }

    /// 所有键（诊断用，不刷新访问顺序）。
    pub fn keys(&self) -> impl Iterator<Item = K> + '_ {
        self.map.keys().copied()
    }

    /// 当前张数。
    pub fn len(&self) -> usize {
        self.map.len()
    }

    /// 是否为空。
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    /// 容量。
    pub fn capacity(&self) -> usize {
        self.capacity
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **缓存必须有上限**——否则长时间漫游会把标签页 OOM 掉。
    ///
    /// 一张 256×256 RGBA 瓦片占 256 KB，全球深层级数百万张，
    /// 无上限的 `HashMap` 必然爆。
    #[test]
    fn 超过容量会剔除最久未用的() {
        let mut c: LruImageCache<(u8, u32, u32), u32> = LruImageCache::new(3);
        c.insert((1, 0, 0), 10);
        c.insert((1, 1, 0), 11);
        c.insert((1, 2, 0), 12);
        assert_eq!(c.len(), 3);

        // 访问 (1,0,0)，使它变成「最近用过」。
        assert_eq!(c.get((1, 0, 0)), Some(&10));

        // 再插一张：应该剔除最久未用的 (1,1,0)，而不是 (1,0,0)。
        c.insert((1, 3, 0), 13);
        assert_eq!(c.len(), 3, "容量必须封顶");
        assert!(c.contains((1, 0, 0)), "刚访问过的 (1,0,0) 不该被剔除");
        assert!(!c.contains((1, 1, 0)), "最久未用的 (1,1,0) 应被剔除");
        assert!(c.contains((1, 3, 0)), "新插入的必须在");
    }

    /// `contains` 不能刷新 LRU 顺序。
    ///
    /// 去重判断（「这张是否已缓存」）会大量调用它。如果它也刷新访问时间，
    /// 只是**被检查过**的瓦片就会被当成「最近用过」，把真正在画面上用的
    /// 瓦片挤掉——缓存变相失效。
    #[test]
    fn contains不刷新访问顺序() {
        let mut c: LruImageCache<(u8, u32, u32), u32> = LruImageCache::new(2);
        c.insert((1, 0, 0), 10);
        c.insert((1, 1, 0), 11);
        // 只是检查一下 (1,0,0)，不该让它变「新」。
        assert!(c.contains((1, 0, 0)));
        c.insert((1, 2, 0), 12);
        assert!(
            !c.contains((1, 0, 0)),
            "(1,0,0) 只是被 contains 查过，不应因此免于剔除"
        );
    }

    #[test]
    fn 零容量被钳成一() {
        let mut c: LruImageCache<u8, u8> = LruImageCache::new(0);
        assert_eq!(c.capacity(), 1);
        c.insert(1, 1);
        c.insert(2, 2);
        assert_eq!(c.len(), 1);
    }

    /// 大量插入后内存占用（张数）必须稳定在容量上限。
    #[test]
    fn 大量插入后尺寸稳定() {
        let mut c: LruImageCache<(u8, u32, u32), u32> = LruImageCache::new(64);
        for i in 0..5000u32 {
            c.insert((10, i, i), i);
            assert!(c.len() <= 64, "第 {i} 次插入后超过容量");
        }
        assert_eq!(c.len(), 64);
    }
}
