//! `Map`：图层的**有序集合**，纯数据模型。
//!
//! 对应 rocky `src/rocky/Map.h`。
//!
//! # 最关键的一条：`Map` 不渲染
//!
//! rocky 的 `Map` 只持有 `Layer` 列表，额外提供按类型/谓词过滤的查询。
//! **渲染由 ECS 系统驱动**，`Map` 完全不知道 GPU 的存在。
//!
//! v1 的 `Engine` 把「图层数据 + 调度 + 上传」全塞在一起，于是任何一处
//! 出事都要在两千行里找。这一层把「有什么数据」和「怎么画」彻底分开。
//!
//! # 图层顺序
//!
//! 顺序有意义：**后面的图层盖在前面的之上**（与 Cesium `ImageryLayerCollection`
//! 的 `add` 语义一致）。不排序，保持插入顺序——用户用 `move_to_top`
//! 之类的方法显式调整。

use crate::layer::{Layer, LayerStatus};
use geo_core::{GeoExtent, Profile};

/// 一组有序图层。
#[derive(Default)]
pub struct Map {
    layers: Vec<Box<dyn Layer>>,
    next_uid: u64,
}

impl Map {
    /// 空 Map。
    pub fn new() -> Self {
        Self::default()
    }

    /// 分配一个图层 uid。
    ///
    /// 由 `Map` 统一分配而不是各图层自己生成，好处是**同一个 Map 内绝不重号**
    /// （用 `AtomicU64` 各自生成会在多 Map 场景下撞号）。
    pub fn allocate_uid(&mut self) -> u64 {
        let id = self.next_uid;
        self.next_uid += 1;
        // 0 保留给「无效 uid」，跳过一次。
        if self.next_uid == 0 {
            self.next_uid = 1;
        }
        if id == 0 { self.allocate_uid() } else { id }
    }

    /// 追加一个图层（画在最上层）。
    pub fn add(&mut self, layer: Box<dyn Layer>) {
        self.layers.push(layer);
    }

    /// 图层数。
    pub fn len(&self) -> usize {
        self.layers.len()
    }

    /// 是否为空。
    pub fn is_empty(&self) -> bool {
        self.layers.is_empty()
    }

    /// 不可变遍历（按下层到上层）。
    pub fn iter(&self) -> impl Iterator<Item = &dyn Layer> {
        self.layers.iter().map(|b| b.as_ref())
    }

    /// 可变遍历。
    pub fn iter_mut(&mut self) -> impl Iterator<Item = &mut (dyn Layer + 'static)> {
        self.layers.iter_mut().map(|b| b.as_mut())
    }

    /// 按 uid 查找。
    pub fn get(&self, uid: u64) -> Option<&dyn Layer> {
        self.iter().find(|l| l.uid() == uid)
    }

    /// 按 uid 可变查找。
    pub fn get_mut(&mut self, uid: u64) -> Option<&mut (dyn Layer + 'static)> {
        self.iter_mut().find(|l| l.uid() == uid)
    }

    /// 移除一个图层（不关闭；调用方需要时自行 `close`）。
    pub fn remove(&mut self, uid: u64) -> Option<Box<dyn Layer>> {
        let idx = self.layers.iter().position(|l| l.uid() == uid)?;
        Some(self.layers.remove(idx))
    }

    /// 把图层移到最上层。
    pub fn move_to_top(&mut self, uid: u64) -> bool {
        let Some(idx) = self.layers.iter().position(|l| l.uid() == uid) else {
            return false;
        };
        let l = self.layers.remove(idx);
        self.layers.push(l);
        true
    }

    /// 打开所有图层。
    ///
    /// **单个图层失败不影响其它图层**——返回失败的数量。这是有意的：
    /// 一张底图挂了不该让整个地图打不开。
    pub fn open_all(&mut self) -> usize {
        let mut failed = 0;
        for l in self.iter_mut() {
            if l.open().is_err() {
                failed += 1;
                log::warn!("图层「{}」打开失败：{:?}", l.name(), l.status());
            }
        }
        failed
    }

    /// 关闭所有图层。
    pub fn close_all(&mut self) {
        for l in self.iter_mut() {
            l.close();
        }
    }

    /// 所有图层的合并范围（取并集）。
    ///
    /// 空 Map 返回 `None`。
    ///
    /// # 为什么经度返回整圈
    ///
    /// 经度的并集在**跨 180° 经线**时会退化成「从最西到最东」——而如果
    /// 一个图层在 170°E~180°、另一个在 -180°~-170°，真实并集只有 20°，
    /// 朴素算法却会给出 340°（几乎整圈）。
    ///
    /// 判断「哪些经度段真的被覆盖」需要维护区间集合，代价与正确性不成
    /// 正比。这里取**保守但正确**的做法：经度给整圈，纬度取真实并集。
    /// 调用方（如视锥裁剪）用纬度做剪枝仍然有效。
    pub fn extent(&self) -> Option<GeoExtent> {
        let mut it = self.iter();
        let first = it.next()?.extent();
        let mut south = first.south();
        let mut north = first.north();
        for l in it {
            let e = l.extent();
            south = south.min(e.south());
            north = north.max(e.north());
        }
        Some(GeoExtent::whole_earth().with_lat_range(south, north))
    }

    /// 第一个指定剖分的图层。
    pub fn profile_of_first(&self) -> Option<Profile> {
        self.iter().next().map(|l| l.profile())
    }

    /// 有多少图层已成功打开。
    pub fn open_count(&self) -> usize {
        self.iter()
            .filter(|l| matches!(l.status(), LayerStatus::Open))
            .count()
    }
}

impl std::fmt::Debug for Map {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Map")
            .field("layers", &self.layers.len())
            .field("open", &self.open_count())
            .finish()
    }
}
