//! 由**外部投递**内容的 3D Tiles 数据源（Web 专用，但实现与平台无关）。
//!
//! # 与 `delivered_source` 同一个思路
//!
//! `Tiles3dContentSource::fetch` 是同步签名（原生可以用线程池阻塞等待），
//! 而浏览器只有异步 `fetch`。在单线程 wasm 里同步等待会死锁。
//!
//! 分工：**JS 侧并发下载 b3dm / glb，Rust 侧只做同步消费**。
//! 页面每帧把已完成的字节推进 [`DeliveredContentSource::deliver`]，
//! 引擎照常 `fetch`——同步的，但数据已经在内存里。
//!
//! # 未命中时返回 `None` 是正常状态
//!
//! 引擎遇到 `None` 不会报错，只是本帧不渲染该模型，下一帧再试。
//! 所以「先请求、后到达」的时序天然成立，不需要额外的就绪握手。

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use earth_engine::tiles3d_content::Tiles3dContentSource;

/// 外部投递型 3D Tiles 内容源。
#[derive(Debug)]
pub struct DeliveredContentSource {
    /// `uri → 字节`。key 用**相对 tileset 的 uri**，与 `tile.content.uri` 一致。
    ready: Mutex<HashMap<String, Vec<u8>>>,
    /// 已请求过但还没回来的 uri（避免每帧重复发请求）。
    requested: Mutex<HashMap<String, u8>>,
    delivered: AtomicU64,
    failed: AtomicU64,
    name: String,
}

impl DeliveredContentSource {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            ready: Mutex::new(HashMap::new()),
            requested: Mutex::new(HashMap::new()),
            delivered: AtomicU64::new(0),
            failed: AtomicU64::new(0),
            name: name.into(),
        }
    }

    /// 投递一份内容。
    pub fn deliver(&self, uri: &str, bytes: Vec<u8>) {
        if let Ok(mut m) = self.ready.lock() {
            m.insert(uri.to_owned(), bytes);
        }
        if let Ok(mut r) = self.requested.lock() {
            r.remove(uri);
        }
        self.delivered.fetch_add(1, Ordering::Relaxed);
    }

    /// 报告一次失败，允许重试。
    pub fn fail(&self, uri: &str) {
        if let Ok(mut r) = self.requested.lock() {
            r.remove(uri);
        }
        self.failed.fetch_add(1, Ordering::Relaxed);
    }

    /// 标记已请求。返回 `false` 表示已在请求中。
    pub fn mark_requested(&self, uri: &str) -> bool {
        if let Ok(mut r) = self.requested.lock() {
            if r.contains_key(uri) {
                return false;
            }
            r.insert(uri.to_owned(), 1);
            return true;
        }
        false
    }

    /// 已交付份数。
    pub fn delivered_count(&self) -> u64 {
        self.delivered.load(Ordering::Relaxed)
    }

    /// 失败次数。
    pub fn failed_count(&self) -> u64 {
        self.failed.load(Ordering::Relaxed)
    }

    /// 缓存份数。
    pub fn cached_count(&self) -> usize {
        self.ready.lock().map(|m| m.len()).unwrap_or(0)
    }
}

impl Tiles3dContentSource for DeliveredContentSource {
    /// 同步取内容。**取走而非克隆**：b3dm 动辄几十 MB，克隆代价太大；
    /// 而引擎解析完就不再需要原始字节了。
    fn fetch(&self, uri: &str) -> Option<Vec<u8>> {
        self.ready.lock().ok()?.remove(uri)
    }

    /// 指纹用交付计数：内容变了引擎会重新解析。
    ///
    /// 不用 `cached_count()`：它会在 `fetch` 后减小，导致指纹来回跳，
    /// 引擎会误以为内容源变了而反复重建。
    fn fingerprint(&self) -> u64 {
        self.delivered.load(Ordering::Relaxed)
    }

    fn name(&self) -> &str {
        &self.name
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn 投递后可取且只取一次() {
        let s = DeliveredContentSource::new("test");
        s.deliver("0.b3dm", vec![1, 2, 3]);
        assert_eq!(s.fetch("0.b3dm"), Some(vec![1, 2, 3]));
        assert_eq!(s.fetch("0.b3dm"), None, "取走后再取应为空");
    }

    #[test]
    fn 未投递时返回none而非报错() {
        let s = DeliveredContentSource::new("test");
        // 这条很重要：引擎把 None 当作「还没到」，不会中断渲染。
        assert_eq!(s.fetch("missing.b3dm"), None);
    }

    #[test]
    fn 请求去重() {
        let s = DeliveredContentSource::new("test");
        assert!(s.mark_requested("a.b3dm"));
        assert!(!s.mark_requested("a.b3dm"));
        s.deliver("a.b3dm", vec![9]);
        assert!(s.mark_requested("a.b3dm"), "交付后应允许重新请求");
    }

    #[test]
    fn 指纹不随取走而回退() {
        let s = DeliveredContentSource::new("test");
        s.deliver("a", vec![1]);
        let f1 = s.fingerprint();
        let _ = s.fetch("a");
        let f2 = s.fingerprint();
        // 指纹必须只取决于「投递了多少」，与缓存里剩多少无关。
        assert_eq!(f1, f2, "取走内容不应让指纹变化");
    }

    #[test]
    fn 失败后可重试() {
        let s = DeliveredContentSource::new("test");
        assert!(s.mark_requested("x"));
        s.fail("x");
        assert_eq!(s.failed_count(), 1);
        assert!(s.mark_requested("x"));
    }
}
