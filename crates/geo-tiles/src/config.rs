//! 配置、状态查询与遍历产物。
//!
//! 对应 rocky：`TileLayer.h` 的 `minLevel` / `maxLevel` / `maxDataLevel`
//! 选项（rocky 把「图层在哪些层级有数据」做成 `option<unsigned>`；
//! 这里把「配置」与「当前缓存状态」拆成两个输入，见 [`TileStatus`]）。

use geo_core::{MAX_LEVEL, Profile, TileKey};

/// LOD 配置。
///
/// `Default` 的取值理由写在 [`LodConfig::default`]。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LodConfig {
    /// 剖分方式。遍历的根瓦片、每层的瓦片数、几何误差都由它决定。
    pub profile: Profile,
    /// 最深层级（含）。
    pub max_level: u32,
    /// 最浅的可显示层级（含）。**`level < min_level` 的瓦片只做细化中间节点，
    /// 绝不进 `visible`。** 见 [`crate::traverse`] 的说明。
    pub min_level: u32,
    /// 屏幕空间误差阈值（像素）。Cesium `maximumScreenSpaceError` 默认 2
    /// （Cesium.js 210320 行），这里默认 `2.0`，超过它才继续细化。
    pub max_sse: f64,
    /// **细化预算**：本帧最多把多少张瓦片「展开成下一层」。
    ///
    /// 它**不是**可见瓦片数上限：一个展开最多产出 4 张可见瓦片，所以
    /// `visible.len()` 可以达到它的 3~4 倍（v1 实测近景 52 张可见，预算 16）。
    /// 预算耗尽时停在当前层级——瓦片集仍是完整覆盖（不留洞、不重叠），
    /// 只是比 SSE 要求的粗。
    pub max_tiles: usize,
}

impl Default for LodConfig {
    /// 默认值。
    ///
    /// - `profile: Geographic`：本项目的底图剖分（`(2n, n)`，L6 = 128×64）。
    /// - `max_level: 18`：L18 瓦片在赤道跨 1370 m，已超过常见影像服务
    ///   （高德/OSM 最深 z≈18~19）与屏幕分辨率，再深只会请求到 404。
    /// - `min_level: 0`：不额外过滤。调用方若想避免 L0/L1（半球的巨型瓦片，
    ///   单块网格要几万个顶点）出现在画面里，把它设成 2。
    /// - `max_sse: 2.0`：Cesium 默认（Cesium.js 210320 行）。
    /// - `max_tiles: 512`：细化预算。按每帧 ~4 张/次展开算，可覆盖
    ///   1600×900 下约 200 张可见瓦片，是「全球视图 32 张」到「近景 200 张」
    ///   的合理上限，同时把单帧遍历工作量钉在有界的量级。
    fn default() -> Self {
        Self {
            profile: Profile::Geographic,
            max_level: 18,
            min_level: 0,
            max_sse: 2.0,
            max_tiles: 512,
        }
    }
}

impl LodConfig {
    /// 校验。**只在配置来自外部（配置文件、UI）时需要调用**；
    /// [`crate::traverse`] 内部用 [`LodConfig::sanitized`] 兜底，不会拒绝服务。
    pub fn validate(&self) -> Result<(), ConfigError> {
        if self.min_level > self.max_level {
            return Err(ConfigError::LevelRange {
                min_level: self.min_level,
                max_level: self.max_level,
            });
        }
        if self.max_level > MAX_LEVEL {
            return Err(ConfigError::MaxLevelTooHigh {
                max_level: self.max_level,
                limit: MAX_LEVEL,
            });
        }
        if !self.max_sse.is_finite() || self.max_sse <= 0.0 {
            return Err(ConfigError::MaxSse {
                max_sse: self.max_sse,
            });
        }
        Ok(())
    }

    /// 把非法字段夹到合法范围，返回修正后的副本。
    ///
    /// 为什么夹而不报错：[`crate::traverse`] 是每帧调用的热路径，且它的
    /// 契约是「任何输入都不 panic」。配置错误应该在装配时用
    /// [`LodConfig::validate`] 抓，不该让渲染循环里每帧分配一个 `Result`。
    ///
    /// 夹取规则：
    /// - `max_level > MAX_LEVEL` → `MAX_LEVEL`（再深 `Profile::tiles_at` 会溢出）；
    /// - `min_level > max_level` → 取 `max_level`（宁可全显示，不返回空集）；
    /// - `max_sse` 非有限或 `<= 0` → 默认 2.0。
    pub fn sanitized(&self) -> Self {
        let max_level = self.max_level.min(MAX_LEVEL);
        let min_level = self.min_level.min(max_level);
        let max_sse = if self.max_sse.is_finite() && self.max_sse > 0.0 {
            self.max_sse
        } else {
            2.0
        };
        Self {
            profile: self.profile,
            max_level,
            min_level,
            max_sse,
            max_tiles: self.max_tiles,
        }
    }
}

/// 配置错误。
#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    /// `min_level > max_level`：区间为空，遍历永远产不出瓦片。
    #[error("min_level({min_level}) 不能大于 max_level({max_level})")]
    LevelRange {
        /// 最浅可显示层级。
        min_level: u32,
        /// 最深层级。
        max_level: u32,
    },
    /// 超过剖分支持的上限。
    #[error("max_level({max_level}) 超出剖分上限 {limit}")]
    MaxLevelTooHigh {
        /// 配置值。
        max_level: u32,
        /// 上限（`geo_core::MAX_LEVEL`）。
        limit: u32,
    },
    /// SSE 阈值必须是正的有限数。
    #[error("max_sse 必须是正的有限数，实际 {max_sse}")]
    MaxSse {
        /// 配置值。
        max_sse: f64,
    },
}

/// 当前帧的瓦片数据状态（**只读**）。
///
/// 对应 rocky `TileLayer::mayHaveData` / `bestAvailableTileKey` 在遍历里的用法：
/// 遍历只问「这块现在能不能画」，不负责加载，也不改状态。
///
/// 实现者应把「在飞（请求中）但还没到」也算作 `false`——否则遍历会
/// 每帧都请求同一张瓦片（v1 踩过：去重只看在飞，帧率掉到 13）。
pub trait TileStatus {
    /// 这块瓦片现在有可用数据吗？
    fn has_data(&self, key: TileKey) -> bool;
}

/// 闭包也可以当 [`TileStatus`]：`|k| cache.contains_key(&k)`。
impl<F: Fn(TileKey) -> bool> TileStatus for F {
    fn has_data(&self, key: TileKey) -> bool {
        self(key)
    }
}

/// 一帧的遍历产物（不可变快照）。
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FramePlan {
    /// 本帧要画的瓦片，**按层级从深到浅**排序（同层按 `(x, y)` 升序）。
    ///
    /// 这些瓦片的经纬度矩形**互不重叠**且覆盖可见区域：不会同时出现
    /// 父瓦片与它的子瓦片，也不会有洞。缺少数据的瓦片会同时出现在
    /// [`FramePlan::requests`] 里，渲染层此时应回退到它的祖先
    /// （v1 教训：缺张不要投递纯黑方块）。
    pub visible: Vec<TileKey>,
    /// 本帧需要请求的瓦片，**按层级从深到浅**排序。
    ///
    /// 为什么按深到浅：v1 按 `TileId` 升序，粗层排前面，下载额度只有 8
    /// 时深层瓦片永远轮不到（`v1-lessons.md` 第四节）。这里让调用方
    /// 直接按顺序取前 N 个即可。
    pub requests: Vec<TileKey>,
}

impl FramePlan {
    /// 空计划。
    pub fn empty() -> Self {
        Self::default()
    }

    /// 没有任何可见瓦片。
    pub fn is_empty(&self) -> bool {
        self.visible.is_empty()
    }

    /// `visible` 里出现过的层级集合（升序去重）。调试与测试用。
    pub fn visible_levels(&self) -> Vec<u32> {
        let mut v: Vec<u32> = self.visible.iter().map(|k| k.level).collect();
        v.sort_unstable();
        v.dedup();
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 默认配置必须自洽（`validate` 通过，`sanitized` 不改动它）。
    ///
    /// 守的 bug：默认值里 `min_level > max_level`（比如抄错了层级常量），
    /// 遍历一启动就返回空集、画面全黑，而错误信息只出现在别处。
    #[test]
    fn 默认配置自洽() {
        let c = LodConfig::default();
        assert!(c.validate().is_ok(), "默认配置必须合法：{:?}", c.validate());
        assert_eq!(c.sanitized(), c, "合法配置经 sanitized 必须逐字段不变");
        assert_eq!(c.max_sse, 2.0, "Cesium 默认 maximumScreenSpaceError 是 2");
        assert!(c.min_level <= c.max_level);
        assert!(c.max_level <= MAX_LEVEL);
    }

    /// 非法配置被 `validate` 拒绝，但 `sanitized` 一定给出可用配置。
    ///
    /// 守的 bug：`min_level > max_level` 时 v1 直接返回空集（画面全黑），
    /// 而 `max_level > 30` 时 `Profile::tiles_at` 的 `1u64 << level` 会溢出 panic。
    #[test]
    fn 非法配置被夹取() {
        let bad = LodConfig {
            min_level: 12,
            max_level: 6,
            max_sse: -1.0,
            ..LodConfig::default()
        };
        assert!(bad.validate().is_err(), "min>max 必须被判非法");
        let s = bad.sanitized();
        assert_eq!(s.max_level, 6, "max_level 保持");
        assert_eq!(s.min_level, 6, "min_level 被夹到 max_level");
        assert_eq!(s.max_sse, 2.0, "非法的 max_sse 回落到默认 2.0");

        let deep = LodConfig {
            max_level: 99,
            ..LodConfig::default()
        };
        assert!(deep.validate().is_err(), "max_level=99 超出剖分上限");
        assert_eq!(deep.sanitized().max_level, MAX_LEVEL, "应被夹到 MAX_LEVEL");

        let nan = LodConfig {
            max_sse: f64::NAN,
            ..LodConfig::default()
        };
        assert!(nan.validate().is_err(), "NaN 阈值必须被判非法");
        assert_eq!(nan.sanitized().max_sse, 2.0, "NaN 阈值回落到 2.0");
    }

    /// 闭包可以直接当 `TileStatus`。
    #[test]
    fn 闭包实现瓦片状态() {
        let yes = |_: TileKey| true;
        assert!(yes.has_data(TileKey::root(Profile::Geographic)));
        let no = |_: TileKey| false;
        assert!(!no.has_data(TileKey::root(Profile::Geographic)));
    }
}
