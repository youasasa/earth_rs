//! `Entity` 与组件池。
//!
//! 对标 `entt` 的 `entt::entity` + `entt::registry` 的存储部分。
//!
//! # 设计
//!
//! - `Entity` 是 `(index, generation)` 两个 u32 打包成 u64。
//! - 组件按类型存在各自的 `Vec<Option<T>>` 里，索引 = entity 的 index。
//! - **generation 防止「悬空引用」**：删掉实体 #5 后再创建，新实体复用
//!   index 5 但 generation+1。旧引用 `(5, gen)` 与新实体 `(5, gen+1)`
//!   不相等，所以不会误操作到别人身上。
//!
//! # 为什么不用 `bevy_ecs`
//!
//! 它的 `World` 依赖 `Any` + 向下转型，需要 `unsafe`。本 workspace 是
//! `unsafe_code = deny`。这里的实现全用安全代码：
//!
//! - 组件池 `Vec<Option<T>>`，访问走 `get`/`get_mut`
//! - 没有「同时可变访问两个组件」的孪生借用 API（那正是 `unsafe` 的来源）；
//!   需要时逐个取，或用 `split_at_mut` 那种安全手段
//!
//! 代价：`Vec<Option<T>>` 比密集数组多一层判空，且删除不压缩。对本项目
//! 的实体量（几千个标注/模型）完全可以接受。

use std::any::Any;
use std::collections::HashMap;
use std::hash::Hash;

/// 实体标识。
///
/// **它不是一个对象**，只是 8 字节的值。真正的数据在组件池里。
/// # 关于 `Hash`
///
/// `derive(Hash)` 会把 `index` 和 `generation` 都纳入。这是对的：
/// 「同 index 不同 generation」是两个**不同**的实体，哈希也应不同，
/// 否则 HashMap 里会挤在一起（虽然 `Eq` 兜住了正确性，但桶冲突变多）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Entity {
    index: u32,
    generation: u32,
}

impl Entity {
    /// 空洞实体（没有对应任何真实实体）。
    pub const EMPTY: Entity = Entity {
        index: u32::MAX,
        generation: u32::MAX,
    };

    /// 内部构造。外部不应直接调用——实体只能由 [`World`] 创建。
    pub(crate) fn new(index: u32, generation: u32) -> Self {
        Self { index, generation }
    }

    /// 索引部分（用于查组件数组）。
    pub fn index(&self) -> u32 {
        self.index
    }

    /// 世代（用于判断是否已失效）。
    pub fn generation(&self) -> u32 {
        self.generation
    }

    /// 是否是空洞实体。
    pub fn is_empty(&self) -> bool {
        *self == Entity::EMPTY
    }
}

/// 类型擦除的组件池。
///
/// 每个组件类型一个池。`World` 用 `HashMap<TypeId, Box<dyn ComponentPool>>`
/// 持有它们。
trait ComponentPool: Any {
    /// 池里有多少个「有值」的槽。
    fn live_count(&self) -> usize;
    /// 清空某个 index 上的组件（实体销毁时用）。
    fn remove_at(&mut self, index: usize) -> bool;
    /// 转为 `Any`，供向下转型。
    fn as_any(&self) -> &dyn Any;
    /// 转为可变 `Any`。
    fn as_any_mut(&mut self) -> &mut dyn Any;
}

/// 具体类型的组件池。
struct TypedPool<T> {
    slots: Vec<Option<T>>,
    live: usize,
}

impl<T: 'static> TypedPool<T> {
    fn new() -> Self {
        Self {
            slots: Vec::new(),
            live: 0,
        }
    }

    fn ensure(&mut self, index: usize) {
        if self.slots.len() <= index {
            self.slots.resize_with(index + 1, || None);
        }
    }

    fn get(&self, index: usize) -> Option<&T> {
        self.slots.get(index).and_then(|s| s.as_ref())
    }

    fn get_mut(&mut self, index: usize) -> Option<&mut T> {
        self.slots.get_mut(index).and_then(|s| s.as_mut())
    }

    fn insert(&mut self, index: usize, value: T) -> Option<T> {
        self.ensure(index);
        let old = self.slots[index].replace(value);
        if old.is_none() {
            self.live += 1;
        }
        old
    }
}

impl<T: 'static> ComponentPool for TypedPool<T> {
    fn live_count(&self) -> usize {
        self.live
    }

    fn remove_at(&mut self, index: usize) -> bool {
        if let Some(slot) = self.slots.get_mut(index)
            && slot.take().is_some()
        {
            self.live -= 1;
            return true;
        }
        false
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// 组件世界的存储。
///
/// 对标 `entt::registry`。**只管存储与生命周期**，不含任何业务逻辑。
pub struct World {
    /// 每个 index 当前的 generation；`None` 表示该槽从未用过或已回收。
    generations: Vec<u32>,
    /// 每帧递增的稀疏度统计，用于诊断。
    free_slots: Vec<u32>,
    /// 组件池。
    pools: HashMap<std::any::TypeId, Box<dyn ComponentPool>>,
    /// 实体总数（含已销毁的槽）。
    slot_count: usize,
    /// 存活实体数。
    live_entities: usize,
}

impl Default for World {
    fn default() -> Self {
        Self::new()
    }
}

impl World {
    /// 空世界。
    pub fn new() -> Self {
        Self {
            generations: Vec::new(),
            free_slots: Vec::new(),
            pools: HashMap::new(),
            slot_count: 0,
            live_entities: 0,
        }
    }

    /// 创建一个实体。
    ///
    /// 优先复用已回收的槽（generation+1），否则追加新槽。
    ///
    /// **槽复用是性能关键**：长期运行的应用会不断创建/销毁实体（例如
    /// 标注随视野进出），不复用会让 `generations` 无限增长。
    pub fn spawn(&mut self) -> Entity {
        if let Some(index) = self.free_slots.pop() {
            let idx = index as usize;
            // generation 回绕时跳过 0（0 是初始世代，跳过可让「初始」与
            // 「回收过一次」可区分）。
            // `gen` 在 Rust 2024 是保留字，用 `next_gen`。
            let next_gen = self.generations[idx].wrapping_add(1);
            let next_gen = if next_gen == u32::MAX { 1 } else { next_gen };
            self.generations[idx] = next_gen;
            self.live_entities += 1;
            Entity::new(index, next_gen)
        } else {
            let index = self.slot_count as u32;
            self.slot_count += 1;
            self.generations.push(0);
            self.live_entities += 1;
            Entity::new(index, 0)
        }
    }

    /// 销毁实体，移除它身上的全部组件。
    ///
    /// 返回是否真的销毁了（传入已失效的实体返回 `false`）。
    pub fn despawn(&mut self, entity: Entity) -> bool {
        if !self.is_alive(entity) {
            return false;
        }
        let idx = entity.index() as usize;
        for pool in self.pools.values_mut() {
            pool.remove_at(idx);
        }
        self.free_slots.push(entity.index());
        self.live_entities -= 1;
        true
    }

    /// 实体是否存活。
    ///
    /// **必须同时比对 generation**：只比 index 会把「已销毁再复用的槽」
    /// 误判为同一实体。
    pub fn is_alive(&self, entity: Entity) -> bool {
        if entity.is_empty() {
            return false;
        }
        let idx = entity.index() as usize;
        match self.generations.get(idx) {
            Some(&g) => g == entity.generation() && !self.free_slots.contains(&entity.index()),
            None => false,
        }
    }

    /// 存活实体数。
    pub fn live_count(&self) -> usize {
        self.live_entities
    }

    /// 已分配的槽数（诊断用：能看出槽复用在不在生效）。
    pub fn slot_capacity(&self) -> usize {
        self.slot_count
    }

    // ---------------------------------------------------------------
    // 组件存取
    // ---------------------------------------------------------------

    fn pool<T: 'static>(&self) -> Option<&TypedPool<T>> {
        self.pools
            .get(&std::any::TypeId::of::<T>())
            .and_then(|b| b.as_any().downcast_ref::<TypedPool<T>>())
    }

    fn pool_mut<T: 'static>(&mut self) -> &mut TypedPool<T> {
        let type_id = std::any::TypeId::of::<T>();
        // `entry` + 默认值：按需创建池，调用方不必先注册组件类型。
        let entry = self
            .pools
            .entry(type_id)
            .or_insert_with(|| Box::new(TypedPool::<T>::new()));
        entry
            .as_any_mut()
            .downcast_mut::<TypedPool<T>>()
            .expect("TypeId 相同则类型必然相同")
    }

    /// 给实体挂上组件（已有则覆盖）。
    ///
    /// 实体已失效时返回 `Err`——**不允许给死实体挂组件**，那会让后面的
    /// 「按组件筛选」扫到不可见的幽灵实体。
    pub fn insert<T: 'static>(
        &mut self,
        entity: Entity,
        value: T,
    ) -> Result<Option<T>, EntityError> {
        if !self.is_alive(entity) {
            return Err(EntityError::NotAlive);
        }
        Ok(self.pool_mut::<T>().insert(entity.index() as usize, value))
    }

    /// 取组件。
    pub fn get<T: 'static>(&self, entity: Entity) -> Option<&T> {
        if !self.is_alive(entity) {
            return None;
        }
        self.pool::<T>()?.get(entity.index() as usize)
    }

    /// 取可变组件。
    pub fn get_mut<T: 'static>(&mut self, entity: Entity) -> Option<&mut T> {
        if !self.is_alive(entity) {
            return None;
        }
        let idx = entity.index() as usize;
        self.pool_mut::<T>().get_mut(idx)
    }

    /// 移除组件。
    pub fn remove<T: 'static>(&mut self, entity: Entity) -> Option<T> {
        if !self.is_alive(entity) {
            return None;
        }
        let idx = entity.index() as usize;
        self.pool_mut::<T>().slots.get_mut(idx)?.take()
    }

    /// 实体是否有某组件。
    pub fn has<T: 'static>(&self, entity: Entity) -> bool {
        self.get::<T>(entity).is_some()
    }

    /// 该组件类型的总数。
    pub fn count<T: 'static>(&self) -> usize {
        self.pool::<T>().map_or(0, |p| p.live_count())
    }

    /// 拥有该组件的所有存活实体。
    ///
    /// 顺序是索引升序（**不是**插入序）——这一点要明确，否则测试会
    /// 依赖一个不存在的保证。
    pub fn entities_with<T: 'static>(&self) -> Vec<Entity> {
        let Some(pool) = self.pool::<T>() else {
            return Vec::new();
        };
        let mut out = Vec::with_capacity(pool.live_count());
        for (i, slot) in pool.slots.iter().enumerate() {
            if slot.is_some() {
                let e = Entity::new(i as u32, self.generations[i]);
                if self.is_alive(e) {
                    out.push(e);
                }
            }
        }
        out
    }

    /// **仅测试用**：直接往池里写组件，绕过 `is_alive` 检查。
    ///
    /// 存在的唯一理由：制造「池里有值但实体已死」的矛盾状态，用来验证
    /// `entities_with` 真的做了存活过滤。不这样做的话，「销毁后查询」
    /// 这类测试会因为 `despawn` 已清空池而**永远通过**（实测：删掉
    /// `is_alive` 判断，测试不变红）。
    #[cfg(test)]
    pub(crate) fn insert_unchecked_for_test<T: 'static>(&mut self, index: u32, value: T) {
        self.pool_mut::<T>().insert(index as usize, value);
    }

    /// 同时拥有两种组件的实体。
    ///
    /// 这是 System 最常用的查询形式（「有 Transform 和 Mesh 的才要画」）。
    pub fn entities_with2<A: 'static, B: 'static>(&self) -> Vec<Entity> {
        self.entities_with::<A>()
            .into_iter()
            .filter(|e| self.has::<B>(*e))
            .collect()
    }
}

impl std::fmt::Debug for World {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("World")
            .field("live", &self.live_entities)
            .field("slots", &self.slot_count)
            .field("free", &self.free_slots.len())
            .field("pools", &self.pools.len())
            .finish()
    }
}

/// ECS 操作错误。
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum EntityError {
    /// 实体已失效（销毁过，或从未创建）。
    #[error("实体已失效")]
    NotAlive,
}
