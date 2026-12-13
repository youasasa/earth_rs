//! Arena：类型安全的资源池，用下标代替指针。
//!
//! # 为什么不用 `Rc<RefCell<Node>>`
//!
//! VSG 用 `vsg::ref_ptr<vsg::Node>`（引用计数），场景图里到处是共享
//! 指针和环形引用。搬到 Rust 会立刻变成 `Rc<RefCell<...>>`，然后：
//!
//! - 遍历时要 `borrow()`，一不小心就 `AlreadyBorrowed` panic
//! - `RefCell` 借用在编译期查不出来，运行时才炸
//! - 环形引用（父子互指）要用 `Weak` 手工破环，容易漏
//!
//! # 用 Arena 的好处
//!
//! - 下标是 `Copy` 的，到处传没有借用问题
//! - 删除时留下「墓碑」，用 `generation` 防止悬空（与 `render-ecs` 同理）
//! - 遍历就是 `for id in arena`，没有借用冲突
//! - 数据连续存放，缓存友好
//!
//! 代价：不能直接 `node.children[0].children[1]`，要经 arena 查。
//! 值得。

/// 一个带世代的下标句柄。
///
/// `index` 定位槽位，`generation` 区分「同一个槽的新旧对象」。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Handle {
    index: u32,
    generation: u32,
}

impl Handle {
    /// 无效句柄。
    pub const INVALID: Handle = Handle {
        index: u32::MAX,
        generation: u32::MAX,
    };

    /// 槽位下标。
    pub fn index(&self) -> u32 {
        self.index
    }

    /// 世代。
    pub fn generation(&self) -> u32 {
        self.generation
    }

    /// 是否无效。
    pub fn is_invalid(&self) -> bool {
        *self == Handle::INVALID
    }

    /// 由下标和世代直接构造。
    ///
    /// # 为什么要暴露这个
    ///
    /// VSG 的 `Bin::Element` 存裸的 `const Node*`；这里为了不引入生命周期
    /// 直接把 `Handle` 存进 `Bin`。而 `Bin` 还要能被测试单独构造
    /// （不需要先建 `Arena`），所以要能直接造句柄。
    ///
    /// **生产代码里不要用**——句柄应该只由 `Arena::add` 产出，否则可能
    /// 造出指向空洞槽位的句柄。
    #[doc(hidden)]
    pub fn from_index_generation(index: u32, generation: u32) -> Self {
        Self { index, generation }
    }
}

/// 资源池。
///
/// # 槽位复用
///
/// 删除后槽位进「空闲表」，下次分配时复用。**不复用会无限增长**——
/// 地球引擎里瓦片节点随视野进出，一天能创建销毁上百万次。
pub struct Arena<T> {
    slots: Vec<Slot<T>>,
    free: Vec<u32>,
    live: usize,
}

struct Slot<T> {
    value: Option<T>,
    generation: u32,
}

impl<T> Default for Arena<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> Arena<T> {
    /// 空池。
    pub fn new() -> Self {
        Self {
            slots: Vec::new(),
            free: Vec::new(),
            live: 0,
        }
    }

    /// 放入一个值，返回句柄。
    pub fn insert(&mut self, value: T) -> Handle {
        if let Some(index) = self.free.pop() {
            let idx = index as usize;
            let next_gen = self.slots[idx].generation.wrapping_add(1);
            let next_gen = if next_gen == u32::MAX { 1 } else { next_gen };
            self.slots[idx].generation = next_gen;
            self.slots[idx].value = Some(value);
            self.live += 1;
            Handle {
                index,
                generation: next_gen,
            }
        } else {
            let index = self.slots.len() as u32;
            self.slots.push(Slot {
                value: Some(value),
                generation: 0,
            });
            self.live += 1;
            Handle {
                index,
                generation: 0,
            }
        }
    }

    /// 取引用。句柄失效（槽已回收或世代不符）时返回 `None`。
    pub fn get(&self, h: Handle) -> Option<&T> {
        let slot = self.slots.get(h.index as usize)?;
        if slot.generation != h.generation {
            return None;
        }
        slot.value.as_ref()
    }

    /// 取可变引用。
    pub fn get_mut(&mut self, h: Handle) -> Option<&mut T> {
        let slot = self.slots.get_mut(h.index as usize)?;
        if slot.generation != h.generation {
            return None;
        }
        slot.value.as_mut()
    }

    /// 移除并返回。
    ///
    /// **世代递增**：之后用同一个句柄访问会得到 `None`，不会读到下一位
    /// 占用该槽的对象。
    pub fn remove(&mut self, h: Handle) -> Option<T> {
        let slot = self.slots.get_mut(h.index as usize)?;
        if slot.generation != h.generation {
            return None;
        }
        let v = slot.value.take()?;
        self.live -= 1;
        self.free.push(h.index);
        Some(v)
    }

    /// 句柄是否有效。
    pub fn contains(&self, h: Handle) -> bool {
        self.get(h).is_some()
    }

    /// 存活数量。
    pub fn len(&self) -> usize {
        self.live
    }

    /// 是否为空。
    pub fn is_empty(&self) -> bool {
        self.live == 0
    }

    /// 已分配的槽数（诊断用：能看出槽复用在不在生效）。
    pub fn capacity(&self) -> usize {
        self.slots.len()
    }

    /// 遍历所有存活项 `(句柄, 引用)`。
    pub fn iter(&self) -> impl Iterator<Item = (Handle, &T)> + '_ {
        self.slots.iter().enumerate().filter_map(|(i, s)| {
            s.value.as_ref().map(|v| {
                (
                    Handle {
                        index: i as u32,
                        generation: s.generation,
                    },
                    v,
                )
            })
        })
    }

    /// 遍历所有存活项 `(句柄, 可变引用)`。
    pub fn iter_mut(&mut self) -> impl Iterator<Item = (Handle, &mut T)> + '_ {
        self.slots.iter_mut().enumerate().filter_map(|(i, s)| {
            let generation = s.generation;
            s.value.as_mut().map(|v| {
                (
                    Handle {
                        index: i as u32,
                        generation,
                    },
                    v,
                )
            })
        })
    }

    /// 清空。
    pub fn clear(&mut self) {
        self.slots.clear();
        self.free.clear();
        self.live = 0;
    }
}

impl<T: std::fmt::Debug> std::fmt::Debug for Arena<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Arena")
            .field("live", &self.live)
            .field("slots", &self.slots.len())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 基本存取。
    #[test]
    fn 基本存取() {
        let mut a = Arena::new();
        let h = a.insert(42);
        assert_eq!(a.get(h), Some(&42));
        assert_eq!(a.len(), 1);
        *a.get_mut(h).unwrap() = 43;
        assert_eq!(a.get(h), Some(&43));
    }

    /// **删除后旧句柄失效，新对象不会误伤。**
    ///
    /// 这是 arena 的核心保证。没有世代的话，「删了再建」会让旧句柄
    /// 指到新对象上——场景图里表现为「删掉的节点还在画」。
    #[test]
    fn 删除后旧句柄失效() {
        let mut a = Arena::new();
        let h1 = a.insert("first");
        assert!(a.remove(h1).is_some());
        assert_eq!(a.get(h1), None, "删除后应取不到");

        // 复用槽位。
        let h2 = a.insert("second");
        assert_eq!(h2.index(), h1.index(), "应复用同一槽位");
        assert_ne!(h2.generation(), h1.generation(), "世代必须递增");
        assert_eq!(a.get(h1), None, "旧句柄不能看到新对象");
        assert_eq!(a.get(h2), Some(&"second"));
    }

    /// 槽位复用不泄漏。
    #[test]
    fn 槽位复用() {
        let mut a = Arena::new();
        for _ in 0..100 {
            let h = a.insert(0u8);
            a.remove(h);
        }
        assert_eq!(a.capacity(), 1, "反复创建销毁后应只有 1 个槽");
        assert_eq!(a.len(), 0);
    }

    /// 遍历跳过空槽。
    #[test]
    fn 遍历跳过空槽() {
        let mut a = Arena::new();
        let h1 = a.insert(1);
        let h2 = a.insert(2);
        let h3 = a.insert(3);
        a.remove(h2);

        let vals: Vec<i32> = a.iter().map(|(_, v)| *v).collect();
        assert_eq!(vals, vec![1, 3]);
        assert_eq!(a.iter().count(), 2);
        let _ = h1;
        let _ = h3;
    }

    /// 遍历时句柄可用。
    #[test]
    fn 遍历句柄有效() {
        let mut a = Arena::new();
        a.insert(10);
        a.insert(20);
        for (h, v) in a.iter() {
            assert!(a.contains(h), "遍历出的句柄必须有效");
            assert!(a.get(h) == Some(v));
        }
    }

    /// 无效句柄返回 `None` 而不是 panic。
    #[test]
    fn 无效句柄安全() {
        let mut a: Arena<i32> = Arena::new();
        assert_eq!(a.get(Handle::INVALID), None);
        assert_eq!(a.get_mut(Handle::INVALID), None);
        assert_eq!(a.remove(Handle::INVALID), None);
        assert!(!a.contains(Handle::INVALID));
    }

    /// 重复删除返回 `None`。
    #[test]
    fn 重复删除() {
        let mut a = Arena::new();
        let h = a.insert(1);
        assert!(a.remove(h).is_some());
        assert!(a.remove(h).is_none(), "重复删除应返回 None");
        assert_eq!(a.len(), 0);
    }

    /// 可变遍历能改到值。
    #[test]
    fn 可变遍历() {
        let mut a = Arena::new();
        a.insert(1);
        a.insert(2);
        for (_, v) in a.iter_mut() {
            *v *= 10;
        }
        let vals: Vec<i32> = a.iter().map(|(_, v)| *v).collect();
        assert_eq!(vals, vec![10, 20]);
    }

    /// 清空后句柄失效。
    #[test]
    fn 清空() {
        let mut a = Arena::new();
        let h = a.insert(1);
        a.clear();
        assert!(a.is_empty());
        assert_eq!(a.get(h), None);
    }
}
