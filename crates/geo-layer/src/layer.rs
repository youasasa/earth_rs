//! `Layer` 契约：所有数据图层的公共接口。
//!
//! 对应 rocky `src/rocky/Layer.h` + `TileLayer.h`。
//!
//! # rocky 的设计要点
//!
//! 1. `Layer` 有明确的**生命周期**：`open` → 使用 → `close`。
//!    `open` 失败时 `status` 记录错误，而不是抛异常。
//! 2. `TileLayer`（`Layer` 的子类）额外提供三件「知道自己在哪能提供数据」
//!    的能力：
//!    - `min_level` / `max_level`：图层配置的层级范围
//!    - `max_data_level`：数据实际存在的最高层级（**可能低于 `max_level`**）
//!    - `may_have_data(key)`：这一块**有没有**数据
//! 3. `best_available_tile_key(key)`：请求的数据不存在时，**回退到哪个
//!    祖先**。这是「低清顶着」的实现基础。
//!
//! # v1 缺了什么
//!
//! v1 完全没有第 2、3 条。所有瓦片一视同仁地去请求，请求不到就报失败，
//! 于是「数据只到 L12 的图层」在 L16 会疯狂请求 404，而画面上那块一直是
//! 占位色——因为它不知道应该回退到 L12 的祖先。
//!
//! 这一层把这些能力做成**契约**，而不是让每个数据源自己实现。

use geo_core::{GeoExtent, Profile, TileKey};

/// 图层状态。
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum LayerStatus {
    /// 尚未打开。
    #[default]
    Unopened,
    /// 已打开，可用。
    Open,
    /// 打开过程中失败。
    Failed(String),
}

impl LayerStatus {
    /// 是否可用。
    pub fn is_open(&self) -> bool {
        matches!(self, LayerStatus::Open)
    }

    /// 是否失败。
    pub fn is_failed(&self) -> bool {
        matches!(self, LayerStatus::Failed(_))
    }
}

/// 图层公共接口。
///
/// 对应 rocky `Layer`。
///
/// # 为什么用 trait 而不是枚举
///
/// 图层种类是**开放**的（影像、高程、矢量、栅格、WMS…），第三方要能
/// 加自己的。枚举做不到这一点。而 `TileKey` 那种封闭集合用枚举更好
/// （`match` 编译期穷尽）——两者的取舍见 `v2-architecture.md`。
pub trait Layer {
    /// 稳定标识。由实现自己给（通常是创建时分配的自增 id）。
    fn uid(&self) -> u64;

    /// 人类可读的名字。
    fn name(&self) -> &str;

    /// 当前状态。
    fn status(&self) -> &LayerStatus;

    /// 打开图层（连接数据源、读元数据）。
    ///
    /// 幂等：已打开时直接返回 `Ok(())`。
    /// 失败时把原因写进 `status`，不 panic。
    fn open(&mut self) -> Result<(), LayerError>;

    /// 关闭图层。
    fn close(&mut self);

    /// 是否已打开。
    fn is_open(&self) -> bool {
        self.status().is_open()
    }

    /// 图层数据的经纬度范围。
    fn extent(&self) -> GeoExtent;

    /// 图层使用的剖分。
    fn profile(&self) -> Profile;

    /// 配置的层级范围 `(min, max)`，含端点。
    fn level_range(&self) -> (u32, u32);

    /// **数据实际存在的最高层级**。
    ///
    /// 例如「配置到 L20，但数据只到 L12」→ 返回 12。
    /// 请求超过它的层级时，`best_available_tile_key` 会回退到祖先。
    ///
    /// 默认等于 `level_range().1`。
    fn max_data_level(&self) -> u32 {
        self.level_range().1
    }

    /// 这一块**是否可能有数据**。
    ///
    /// 用于提前剪枝：返回 `false` 就不必发请求。
    ///
    /// 默认实现：层级在 `[min_level, max_data_level]` 内、且瓦片与外接
    /// 矩形相交。数据源可以覆盖它做更精确的判断（例如读 `.json` 元数据）。
    ///
    /// # 上界用 `max_data_level` 而不是 `max_level`
    ///
    /// 这两个是不同的概念：
    ///
    /// - `max_level`：**图层配置**允许细到多深（渲染时要不要画这一层）
    /// - `max_data_level`：**数据实际**存在到多深（能不能拿到内容）
    ///
    /// 实测踩坑：默认实现里用了 `max_level`，于是「配置到 L20、数据只到
    /// L2」的图层在 L5 被判成「有数据」，`best_available_tile_key`
    /// 直接返回 L5 而**不回退**——请求必然 404，画面上那块一直是空白，
    /// 且没有任何错误提示。
    fn may_have_data(&self, key: TileKey) -> bool {
        let (min, _) = self.level_range();
        if key.level < min || key.level > self.max_data_level() {
            return false;
        }
        key.extent().intersects(&self.extent())
    }

    /// 请求的瓦片不存在时，**回退到哪个祖先**。
    ///
    /// 返回的 key 满足：
    /// - 层级 ≤ `key.level`
    /// - `may_have_data` 为真
    /// - 尽量接近 `key`
    ///
    /// 找不到返回 `None`。
    ///
    /// # 为什么这是契约而不是可选优化
    ///
    /// 「数据只到 L12、视野在 L16」是很常见的（局部高精数据）。没有回退
    /// 能力时，要么疯狂 404，要么那块永远空白。Cesium 的
    /// `TileAvailability` / rocky 的 `bestAvailableTileKey` 都是为此而设。
    fn best_available_tile_key(&self, key: TileKey) -> Option<TileKey> {
        if self.may_have_data(key) {
            return Some(key);
        }
        // 逐层向上找到「可能还有数据」的祖先。
        let max_data = self.max_data_level();
        let start = key.level.min(max_data);
        let mut cur = key;
        // 先降到 max_data_level。
        while cur.level > start {
            cur = cur.parent()?;
        }
        loop {
            if self.may_have_data(cur) {
                return Some(cur);
            }
            if cur.is_root() {
                return None;
            }
            cur = cur.parent()?;
        }
    }
}

impl std::fmt::Debug for dyn Layer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Layer")
            .field("uid", &self.uid())
            .field("name", &self.name())
            .field("status", self.status())
            .field("profile", &self.profile())
            .field("level_range", &self.level_range())
            .finish()
    }
}

/// 图层相关错误。
#[derive(Debug, thiserror::Error)]
pub enum LayerError {
    /// 打开失败。
    #[error("图层「{name}」打开失败：{reason}")]
    OpenFailed {
        /// 图层名。
        name: String,
        /// 原因。
        reason: String,
    },
    /// 配置非法。
    #[error("图层配置非法：{0}")]
    InvalidConfig(String),
    /// 数据源不可用。
    #[error("数据源不可用：{0}")]
    SourceUnavailable(String),
}
