//! 资源预算：内存、并发请求数、排队长度的守门人。
//!
//! # 为什么必须有这一层
//!
//! 相机快速缩放地球时，一帧内可能冒出上千个瓦片请求。若不设上限：
//!
//! - 网络层同时开上千个连接，浏览器直接卡死；
//! - 解码后的纹理占满显存，触发 device lost；
//! - 更隐蔽的是**请求雪崩**：旧请求还没回来，新视锥又产生一批，
//!   队列越积越长，用户看到的永远是几十秒前的画面。
//!
//! CesiumJS 用 `maximumScreenSpaceError` + `maximumSimultaneousTileLoads`
//! 等一整套参数控制。这里把三类约束集中到一个状态机里，
//! 让「超限」变成一个可诊断的错误而不是 OOM。
//!
//! # 单一事实来源
//!
//! `queued` / `in_flight` / `used_bytes` 都只在本结构里维护。
//! 调度器每做一次状态转换都调用对应方法，不允许自己另存一份计数——
//! 两份计数迟早会不一致，表现为「明明没在下载却不发新请求」。

use crate::StreamingError;

/// 预算与当前占用。
#[derive(Debug, Clone)]
pub struct ResourceBudget {
    max_bytes: u64,
    max_in_flight: usize,
    max_queued: usize,
    used_bytes: u64,
    peak_bytes: u64,
    in_flight: usize,
    queued: usize,
    rejected: u64,
}

/// 预算快照，用于诊断输出。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BudgetSnapshot {
    /// 已占用字节。
    pub used_bytes: u64,
    /// 历史峰值字节。
    pub peak_bytes: u64,
    /// 上限字节。
    pub max_bytes: u64,
    /// 进行中的请求数。
    pub in_flight: usize,
    /// 排队中的请求数。
    pub queued: usize,
    /// 累计被拒绝的次数。
    pub rejected: u64,
}

impl BudgetSnapshot {
    /// 内存占用率 `[0, 1]`。
    pub fn utilization(self) -> f64 {
        if self.max_bytes == 0 {
            return 0.0;
        }
        self.used_bytes as f64 / self.max_bytes as f64
    }
}

impl ResourceBudget {
    /// 创建预算。三个上限都必须非零，否则等于没有调度。
    pub fn new(
        max_bytes: u64,
        max_in_flight: usize,
        max_queued: usize,
    ) -> Result<Self, StreamingError> {
        if max_bytes == 0 || max_in_flight == 0 || max_queued == 0 {
            return Err(StreamingError::InvalidBudget {
                max_bytes,
                max_in_flight,
                max_queued,
            });
        }
        Ok(Self {
            max_bytes,
            max_in_flight,
            max_queued,
            used_bytes: 0,
            peak_bytes: 0,
            in_flight: 0,
            queued: 0,
            rejected: 0,
        })
    }

    /// 适用于开发期的默认预算。
    ///
    /// 256 MB 纹理/几何缓存、同时 6 个请求（浏览器的 HTTP/1.1 并发上限
    /// 通常是 6）、最多排 512 个。生产环境应按设备能力覆盖。
    pub fn desktop_default() -> Self {
        Self::new(256 * 1024 * 1024, 6, 512).expect("默认预算恒合法")
    }

    /// 排队一个请求。
    pub fn try_queue(&mut self) -> Result<(), StreamingError> {
        if self.queued >= self.max_queued {
            self.rejected += 1;
            return Err(StreamingError::BudgetExceeded {
                what: "排队请求数",
                needed: (self.queued + 1) as u64,
                limit: self.max_queued as u64,
            });
        }
        self.queued += 1;
        Ok(())
    }

    /// 把一个排队请求派发出去（`queued → in_flight`）。
    pub fn try_dispatch(&mut self) -> Result<(), StreamingError> {
        if self.queued == 0 {
            return Err(StreamingError::EmptyQueue);
        }
        if self.in_flight >= self.max_in_flight {
            // 不是错误：只是这一帧派发不了，下一帧再试。
            return Err(StreamingError::InFlightSaturated {
                limit: self.max_in_flight,
            });
        }
        self.queued -= 1;
        self.in_flight += 1;
        Ok(())
    }

    /// 申请 `bytes` 字节的缓存占用。
    ///
    /// 用 `checked_add` 而不是直接相加：`u64` 溢出在 release 构建里会回绕，
    /// 表现为「占用变成 0」然后无限放行，是最难查的一类预算失效。
    pub fn try_reserve(&mut self, bytes: u64) -> Result<(), StreamingError> {
        let Some(total) = self.used_bytes.checked_add(bytes) else {
            self.rejected += 1;
            return Err(StreamingError::ByteCounterOverflow);
        };
        if total > self.max_bytes {
            self.rejected += 1;
            return Err(StreamingError::BudgetExceeded {
                what: "缓存字节数",
                needed: total,
                limit: self.max_bytes,
            });
        }
        self.used_bytes = total;
        self.peak_bytes = self.peak_bytes.max(total);
        Ok(())
    }

    /// 释放字节（淘汰缓存时调用）。用 `saturating_sub` 容忍重复释放。
    pub fn release(&mut self, bytes: u64) {
        self.used_bytes = self.used_bytes.saturating_sub(bytes);
    }

    /// 请求完成（无论成功失败）。
    pub fn complete(&mut self) {
        self.in_flight = self.in_flight.saturating_sub(1);
    }

    /// 取消一个仍在排队的请求。
    pub fn cancel_queued(&mut self) {
        self.queued = self.queued.saturating_sub(1);
    }

    /// 当前快照。
    pub fn snapshot(&self) -> BudgetSnapshot {
        BudgetSnapshot {
            used_bytes: self.used_bytes,
            peak_bytes: self.peak_bytes,
            max_bytes: self.max_bytes,
            in_flight: self.in_flight,
            queued: self.queued,
            rejected: self.rejected,
        }
    }

    /// 是否还有派发额度。
    pub fn can_dispatch(&self) -> bool {
        self.in_flight < self.max_in_flight && self.queued > 0
    }

    /// 已占用字节。
    pub fn used_bytes(&self) -> u64 {
        self.used_bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn budget() -> ResourceBudget {
        ResourceBudget::new(1000, 2, 3).unwrap()
    }

    #[test]
    fn 零上限被拒绝() {
        assert!(ResourceBudget::new(0, 2, 3).is_err());
        assert!(ResourceBudget::new(100, 0, 3).is_err());
        assert!(ResourceBudget::new(100, 2, 0).is_err());
    }

    #[test]
    fn 排队上限生效并计入拒绝次数() {
        let mut b = budget();
        for _ in 0..3 {
            b.try_queue().unwrap();
        }
        assert!(b.try_queue().is_err());
        assert_eq!(b.snapshot().rejected, 1);
    }

    #[test]
    fn 并发上限生效且不算错误拒绝() {
        let mut b = budget();
        b.try_queue().unwrap();
        b.try_queue().unwrap();
        b.try_dispatch().unwrap();
        b.try_dispatch().unwrap();
        b.try_queue().unwrap();
        // 第三个请求排队了，但 in_flight 已满
        assert!(matches!(
            b.try_dispatch(),
            Err(StreamingError::InFlightSaturated { .. })
        ));
        assert_eq!(b.snapshot().rejected, 0, "饱和不是拒绝，不应污染统计");
        assert_eq!(b.snapshot().in_flight, 2);
        b.complete();
        assert!(b.can_dispatch());
        b.try_dispatch().unwrap();
    }

    #[test]
    fn 空队列派发报错() {
        let mut b = budget();
        assert!(matches!(b.try_dispatch(), Err(StreamingError::EmptyQueue)));
    }

    #[test]
    fn 字节超限拒绝释放后可再申请() {
        let mut b = budget();
        b.try_reserve(700).unwrap();
        assert!(b.try_reserve(400).is_err());
        assert_eq!(b.used_bytes(), 700);
        b.release(400);
        b.try_reserve(400).unwrap();
        assert_eq!(b.used_bytes(), 700);
    }

    #[test]
    fn 峰值被记录() {
        let mut b = budget();
        b.try_reserve(900).unwrap();
        b.release(800);
        let s = b.snapshot();
        assert_eq!(s.peak_bytes, 900);
        assert_eq!(s.used_bytes, 100);
        assert!((s.utilization() - 0.1).abs() < 1e-12);
    }

    #[test]
    fn 溢出不会回绕() {
        let mut b = budget();
        b.try_reserve(1000).unwrap();
        // used=1000 时再申请 u64::MAX 会真的触发 checked_add 失败，
        // 必须报 ByteCounterOverflow，绝不能让占用量回绕成 0。
        assert!(matches!(
            b.try_reserve(u64::MAX),
            Err(StreamingError::ByteCounterOverflow)
        ));
        assert_eq!(b.used_bytes(), 1000);
        b.release(1000);
        assert_eq!(b.used_bytes(), 0);
        // 不超过 u64 上限但超过预算，走另一条分支
        assert!(matches!(
            b.try_reserve(u64::MAX),
            Err(StreamingError::BudgetExceeded { .. })
        ));
    }

    #[test]
    fn 取消排队不泄漏计数() {
        let mut b = budget();
        b.try_queue().unwrap();
        b.try_queue().unwrap();
        b.cancel_queued();
        assert_eq!(b.snapshot().queued, 1);
        b.cancel_queued();
        assert_eq!(b.snapshot().queued, 0);
        // 重复取消也不能下溢
        b.cancel_queued();
        assert_eq!(b.snapshot().queued, 0);
    }

    #[test]
    fn 完整状态流转() {
        let mut b = budget();
        b.try_queue().unwrap();
        b.try_dispatch().unwrap();
        assert_eq!(b.snapshot().queued, 0);
        assert_eq!(b.snapshot().in_flight, 1);
        b.complete();
        assert_eq!(b.snapshot().in_flight, 0);
        // 重复完成不能下溢
        b.complete();
        assert_eq!(b.snapshot().in_flight, 0);
    }

    #[test]
    fn 默认预算可用() {
        let b = ResourceBudget::desktop_default();
        assert!(b.snapshot().max_bytes >= 256 * 1024 * 1024);
    }
}
