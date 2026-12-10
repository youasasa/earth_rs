//! 屏幕空间误差（SSE）与请求优先级。
//!
//! # 为什么优先级不能只按距离排
//!
//! 地球流式加载有个特殊的硬约束：**父瓦片必须先于子瓦片到达**。
//! 否则细化时子瓦片先到、父瓦片还没影，地表会瞬间出现一个洞。
//! 而纯粹按「距离近优先」排序无法保证这一点——一个远处低层瓦片可能
//! 排在近处高层瓦片后面，于是画面永远有缺口。
//!
//! 所以 [`RequestPriority`] 是**两级**的：
//!
//! 1. `tier`：是否为「补洞必需」的祖先链请求（最高优先，与 SSE 无关）。
//! 2. `score`：同一档内按 SSE 排序，越模糊越先加载。
//!
//! # 与 CesiumJS 1.146 对齐
//!
//! Cesium 的 `getScreenSpaceError`：
//!
//! ```text
//! sse = geometricError · viewportHeight / (distance · 2·tan(fov/2))
//! ```
//!
//! 注意它用的是**视口高度**和**垂直视场角**的半角正切，不是像素密度，
//! 也不是相机到瓦片中心的距离除以包围球半径。照抄这个公式才能在
//! 同一窗口尺寸下与 Cesium 的 LOD 选择一致。

use crate::{StreamingError, tile::MAX_LEVEL};

/// 每下沉一级加的分值偏置。
///
/// 同一档内低层级瓦片略优先：SSE 相近时先补齐粗层，画面更连贯。
/// 数值刻意取得小（1.0），不能压过 SSE 本身（通常几十到几千像素）。
const LEVEL_BIAS_PER_LEVEL: f64 = 1.0;

/// 计算屏幕空间误差（单位：像素）。
///
/// # 参数
///
/// - `geometric_error`：瓦片的几何误差，米。
/// - `distance`：相机到瓦片的距离，米。
/// - `viewport_height`：视口高度，像素。
/// - `fov_y`：垂直视场角，弧度。
///
/// # 边界处理
///
/// - `distance <= 0` 裁剪到 1 毫米，而不是返回无穷大。
///   返回 `inf` 会让优先级比较退化成全是 `NaN` 的排序，比溢出更难查。
/// - 非有限输入直接报错，不静默传播。这与本项目在投影矩阵上踩过的
///   NaN 坑一致：**NaN 一旦进入排序，整个队列的顺序就失去意义且无报错**。
pub fn screen_space_error(
    geometric_error: f64,
    distance: f64,
    viewport_height: u32,
    fov_y: f64,
) -> Result<f64, StreamingError> {
    if !geometric_error.is_finite()
        || geometric_error < 0.0
        || !distance.is_finite()
        || !fov_y.is_finite()
        || fov_y <= 0.0
        || fov_y >= std::f64::consts::PI
        || viewport_height == 0
    {
        return Err(StreamingError::InvalidSseInput {
            geometric_error,
            distance,
            viewport_height,
            fov_y,
        });
    }
    let safe_distance = distance.max(1e-3);
    let sse_denominator = 2.0 * (fov_y * 0.5).tan();
    Ok(geometric_error * f64::from(viewport_height) / (safe_distance * sse_denominator))
}

/// 请求优先级。**值越大越先出队**（配合 `BinaryHeap` 的最大堆语义）。
///
/// `score` 用 `f64::total_cmp` 比较而非 `partial_cmp`：后者遇到 NaN
/// 返回 `None`，若用 `unwrap_or(Equal)` 兜底会让队列顺序静默错乱。
#[derive(Debug, Clone, Copy)]
pub struct RequestPriority {
    tier: u8,
    score: f64,
}

impl RequestPriority {
    /// 补洞必需的祖先链请求。
    ///
    /// 无论 SSE 多小都排在所有普通请求之前。
    pub fn critical() -> Self {
        Self {
            tier: 0,
            score: 0.0,
        }
    }

    /// 按 SSE 与层级构造普通请求。
    ///
    /// `sse` 通常是 [`screen_space_error`] 的结果；`level` 越小分值略高，
    /// 用于 SSE 相近时先补粗层。
    pub fn from_sse(sse: f64, level: u32) -> Self {
        let sse = if sse.is_nan() { 0.0 } else { sse.max(0.0) };
        let bias = f64::from(MAX_LEVEL.saturating_sub(level)) * LEVEL_BIAS_PER_LEVEL;
        Self {
            tier: 1,
            score: sse + bias,
        }
    }

    /// 直接指定分值（自定义调度策略或测试用）。
    ///
    /// 与 [`RequestPriority::from_sse`] 不同，这里**不叠加层级偏置**：
    /// 「指定分值」的语义就应该是所见即所得。
    pub fn from_score(score: f64) -> Self {
        let score = if score.is_nan() { 0.0 } else { score.max(0.0) };
        Self { tier: 1, score }
    }

    /// 是否为最高优先档。
    pub fn is_critical(self) -> bool {
        self.tier == 0
    }

    /// 排序分值。仅供诊断展示，不要用它自己实现比较。
    pub fn score(self) -> f64 {
        self.score
    }

    /// 提升优先级（例如瓦片重新进入视野）。
    pub fn boosted(self, amount: f64) -> Self {
        let mut out = self;
        out.score += if amount.is_finite() { amount } else { 0.0 };
        out
    }
}

impl PartialEq for RequestPriority {
    fn eq(&self, other: &Self) -> bool {
        self.tier == other.tier && self.score.to_bits() == other.score.to_bits()
    }
}

impl Eq for RequestPriority {}

impl PartialOrd for RequestPriority {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for RequestPriority {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        // tier 小的先出队；同档内 score 大的先出队。
        other
            .tier
            .cmp(&self.tier)
            .then_with(|| self.score.total_cmp(&other.score))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sse公式与cesium一致() {
        // 手算：ge=100m, d=1000m, h=1000px, fov=60°
        // denom = 2*tan(30°) = 1.1547005
        // sse = 100*1000 / (1000*1.1547005) = 86.60
        let sse = screen_space_error(100.0, 1000.0, 1000, 60_f64.to_radians()).unwrap();
        let expected = 100.0 * 1000.0 / (1000.0 * 2.0 * (30_f64.to_radians()).tan());
        assert!((sse - expected).abs() < 1e-9);
        assert!((sse - 86.602_540_378).abs() < 1e-6);
    }

    #[test]
    fn 距离越远sse越小() {
        let near = screen_space_error(100.0, 1000.0, 800, 1.0).unwrap();
        let far = screen_space_error(100.0, 10000.0, 800, 1.0).unwrap();
        assert!(near > far);
        assert!((near / far - 10.0).abs() < 1e-9, "SSE 应与距离成反比");
    }

    #[test]
    fn 视口越大sse越大且视场越窄sse越大() {
        let small = screen_space_error(100.0, 1000.0, 600, 1.0).unwrap();
        let large = screen_space_error(100.0, 1000.0, 1200, 1.0).unwrap();
        assert!((large / small - 2.0).abs() < 1e-9);
        let narrow = screen_space_error(100.0, 1000.0, 600, 0.5).unwrap();
        assert!(narrow > small);
    }

    #[test]
    fn 非法输入被拒绝而不是产生nan() {
        assert!(screen_space_error(f64::NAN, 1.0, 100, 1.0).is_err());
        assert!(screen_space_error(-1.0, 1.0, 100, 1.0).is_err());
        assert!(screen_space_error(1.0, f64::INFINITY, 100, 1.0).is_err());
        assert!(screen_space_error(1.0, 1.0, 0, 1.0).is_err());
        assert!(screen_space_error(1.0, 1.0, 100, 0.0).is_err());
        assert!(screen_space_error(1.0, 1.0, 100, std::f64::consts::PI).is_err());
    }

    #[test]
    fn 零距离不产生无穷大() {
        let sse = screen_space_error(100.0, 0.0, 1000, 1.0).unwrap();
        assert!(sse.is_finite(), "距离为零时应裁剪，不能返回 inf");
        assert!(sse > 0.0);
    }

    #[test]
    fn 关键档永远优先于普通档() {
        let critical = RequestPriority::critical();
        let huge = RequestPriority::from_score(f64::MAX / 2.0);
        assert!(critical > huge, "tier 必须压过 score，否则父瓦片会迟到");
    }

    #[test]
    fn 同档内sse大的优先() {
        let a = RequestPriority::from_sse(10.0, 5);
        let b = RequestPriority::from_sse(100.0, 5);
        assert!(b > a);
    }

    #[test]
    fn 低层级在同sse下略优先() {
        let coarse = RequestPriority::from_sse(50.0, 2);
        let fine = RequestPriority::from_sse(50.0, 10);
        assert!(coarse > fine, "SSE 相同时应先补粗层");
    }

    #[test]
    fn nan分值不破坏全序() {
        // 这是最容易出错的地方：partial_cmp 遇 NaN 返回 None
        let nan = RequestPriority::from_sse(f64::NAN, 3);
        let normal = RequestPriority::from_sse(1.0, 3);
        assert!(nan.score().is_finite());
        // 比较必须是全序，不能 panic
        let _ = nan.cmp(&normal);
        let _ = normal.cmp(&nan);
        assert_eq!(nan.cmp(&nan), std::cmp::Ordering::Equal);
    }

    #[test]
    fn boost提升优先级() {
        let a = RequestPriority::from_score(10.0);
        let b = a.boosted(5.0);
        assert!(b > a);
        assert_eq!(b.score(), 15.0);
        // 非有限 boost 不应污染分值
        assert!(a.boosted(f64::NAN).score().is_finite());
    }
}
