//! 状态栈与状态组。
//!
//! 对齐 **`VulkanSceneGraph-master`** 的
//! `include/vsg/nodes/StateGroup.h` + `include/vsg/vk/State.h`
//! + `src/vsg/app/RecordTraversal.cpp` 里 `apply(const StateGroup&)`。
//!
//! # VSG 的机制（三行核心）
//!
//! ```cpp
//! void RecordTraversal::apply(const StateGroup& stateGroup)
//! {
//!     auto begin = stateGroup.stateCommands.begin();
//!     auto end   = stateGroup.stateCommands.end();
//!
//!     state->push(begin, end);      // 1. 压入状态
//!     stateGroup.traverse(*this);   // 2. 遍历子节点
//!     state->pop(begin, end);       // 3. 弹出状态
//! }
//! ```
//!
//! 子树遍历结束后 pop，所以状态**只影响该子树**——这就是场景图的
//! 状态继承。
//!
//! # 栈按 slot 分开
//!
//! ```cpp
//! template<typename Iterator>
//! inline void push(Iterator begin, Iterator end)
//! {
//!     for (auto itr = begin; itr != end; ++itr)
//!         stateStacks[(*itr)->slot].push((*itr));   // 按 slot 分栈
//!     dirty = true;
//! }
//! ```
//!
//! **每个 slot 一条独立的栈**。同一个 slot 后压入的覆盖先压入的——
//! 所以「子节点的材质覆盖父节点的材质」是天然的。
//!
//! # 去重靠「和栈底比较」
//!
//! ```cpp
//! inline void record(CommandBuffer& commandBuffer)
//! {
//!     const T* current = stack[pos];
//!     if (current != stack[0])      // stack[0] = 上一次已下发到 GPU 的值
//!     {
//!         current->record(commandBuffer);
//!         stack[0] = current;
//!     }
//! }
//! ```
//!
//! `stack[0]` 被当作「GPU 当前状态」的缓存，值没变就不重复下发。
//! [`StateStack::record`] 复刻了这个逻辑。

use crate::arena::Handle;

/// 状态槽位。对应 VSG `StateCommand::slot`。
///
/// VSG 用 `uint32_t slot` 索引 `stateStacks` 数组，一个 slot 一条栈。
/// 这里用枚举：类型安全，且槽位种类有限（本项目只有材质一类状态）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum StateSlot {
    /// 材质（`PhongMaterial`）。
    ///
    /// 对应 VSG 里 `vsg::MaterialValue` / `vsg::BindDescriptorSet` 所在的
    /// slot。VSG 把材质拆成 descriptor set 绑定，本质仍是"这一类状态"。
    Material,
}

impl StateSlot {
    /// 全部槽位（用来初始化 `stateStacks`）。
    pub const ALL: [StateSlot; 1] = [StateSlot::Material];

    /// 数组下标（与 [`StateSlot::ALL`] 的顺序一致）。
    fn index(self) -> usize {
        match self {
            StateSlot::Material => 0,
        }
    }
}

/// 一条状态命令。对应 VSG `vsg::StateCommand`。
///
/// # 与 VSG 的差异
///
/// VSG 的 `StateCommand` 是**抽象基类**，派生类负责 `record()` 下发
/// 具体的 Vulkan 命令（如 `BindDescriptorSet`、`BindPipeline`）。
///
/// 本项目还没有「命令录制」这一层，状态最终是作为 uniform 写进
/// 每个物体的 buffer。所以这里只存**数据**，`record()` 由渲染器解释。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StateCommand {
    /// 该命令作用于哪条栈。
    pub slot: StateSlot,
    /// 材质覆盖。`Some(h)` = 本子树用这个材质；
    /// `None` = 显式清空（子树的几何若自己没有材质，就用默认材质）。
    pub material: Option<Handle>,
}

impl StateCommand {
    /// 覆盖材质。
    pub fn material(material: Handle) -> Self {
        Self {
            slot: StateSlot::Material,
            material: Some(material),
        }
    }
}

/// 一条按 slot 隔离的状态栈。
///
/// 对应 VSG `StateStack<StateCommand>`。
///
/// # `stack[0]` 的特殊用法
///
/// VSG 把 `stack[0]` 当「GPU 当前状态」的缓存：
/// - `push` 写 `stack[++pos]`，不碰 `stack[0]`
/// - `pop` 只 `--pos`，不碰 `stack[0]`
/// - `record` 比较 `stack[pos] != stack[0]`，不同才下发并更新 `stack[0]`
/// - `dirty` 把 `stack[0]` 置空，强制下一次 `record` 一定下发
///
/// 这里照抄。`None` 表示"GPU 上还没有对应状态"。
#[derive(Debug, Clone, Default)]
pub struct StateStack {
    /// `stack[0]` 是「已下发」的缓存，`stack[1..=pos]` 是真正的栈。
    stack: Vec<Option<StateCommand>>,
    /// 栈顶位置（`0` = 空栈）。
    pos: usize,
}

impl StateStack {
    /// 新建空栈。
    pub fn new() -> Self {
        Self {
            // `stack[0]` 占位；初始 `None` 表示 GPU 上什么都没有。
            stack: vec![None],
            pos: 0,
        }
    }

    /// 压入。对应 VSG `StateStack::push(const T* value)`。
    pub fn push(&mut self, cmd: StateCommand) {
        self.pos += 1;
        if self.pos < self.stack.len() {
            self.stack[self.pos] = Some(cmd);
        } else {
            self.stack.push(Some(cmd));
        }
    }

    /// 弹出。对应 VSG `StateStack::pop()`。
    ///
    /// # 空栈时不做任何事
    ///
    /// VSG 的 `pop()` 是裸 `--pos`，空栈时会下溢成 `SIZE_MAX`。这里加
    /// 保护——调用方（`StateGroup` 的 push/pop 必须配对）理论上不会
    /// 弹空，但状态栈是全局共享的，出错代价太大。
    pub fn pop(&mut self) {
        if self.pos > 0 {
            self.pos -= 1;
        }
    }

    /// 栈顶。对应 VSG `top()`。空栈返回 `None`。
    pub fn top(&self) -> Option<StateCommand> {
        if self.pos == 0 {
            None
        } else {
            self.stack[self.pos]
        }
    }

    /// 栈深。对应 VSG `size()`。
    pub fn len(&self) -> usize {
        self.pos
    }

    /// 是否空栈。对应 VSG `empty()`。
    pub fn is_empty(&self) -> bool {
        self.pos == 0
    }

    /// 标记脏。对应 VSG `dirty()`：把 `stack[0]` 置空，强制下次 `record` 下发。
    pub fn dirty(&mut self) {
        self.stack[0] = None;
    }

    /// **是否需要下发**，并更新缓存。
    ///
    /// 对应 VSG `StateStack::record()`：
    ///
    /// ```cpp
    /// const T* current = stack[pos];
    /// if (current != stack[0])
    /// {
    ///     current->record(commandBuffer);
    ///     stack[0] = current;
    /// }
    /// ```
    ///
    /// 返回 `Some(cmd)` 表示调用方需要把这个状态下发到 GPU；
    /// 返回 `None` 表示和上次一样，跳过。
    pub fn record(&mut self) -> Option<StateCommand> {
        let current = if self.pos == 0 {
            None
        } else {
            self.stack[self.pos]
        };
        if current == self.stack[0] {
            return None;
        }
        self.stack[0] = current;
        current
    }
}

/// 一组状态栈，按 slot 索引。
///
/// 对应 VSG `State::stateStacks`（`std::vector<StateCommandStack>`）。
#[derive(Debug, Clone)]
pub struct StateStacks {
    stacks: Vec<StateStack>,
}

impl Default for StateStacks {
    fn default() -> Self {
        Self::new()
    }
}

impl StateStacks {
    /// 为每个 [`StateSlot`] 建一条空栈。
    pub fn new() -> Self {
        Self {
            stacks: StateSlot::ALL.iter().map(|_| StateStack::new()).collect(),
        }
    }

    /// 取某个 slot 的栈。
    pub fn get(&self, slot: StateSlot) -> &StateStack {
        &self.stacks[slot.index()]
    }

    /// 取某个 slot 的栈（可变）。
    pub fn get_mut(&mut self, slot: StateSlot) -> &mut StateStack {
        &mut self.stacks[slot.index()]
    }

    /// 按命令列表压栈。对应 VSG `State::push(begin, end)`。
    pub fn push(&mut self, commands: &[StateCommand]) {
        for c in commands {
            self.get_mut(c.slot).push(*c);
        }
    }

    /// 按命令列表出栈。对应 VSG `State::pop(begin, end)`。
    pub fn pop(&mut self, commands: &[StateCommand]) {
        for c in commands {
            self.get_mut(c.slot).pop();
        }
    }

    /// 全部栈标记脏。对应 VSG `State::dirtyStateStacks()`。
    ///
    /// 每帧开头必须调一次：GPU 状态在新的一帧里不保留（新的 command
    /// buffer），缓存必须失效。
    pub fn dirty_all(&mut self) {
        for s in &mut self.stacks {
            s.dirty();
        }
    }

    /// 当前生效的材质（栈顶）。没设过返回 `None`。
    pub fn current_material(&self) -> Option<Handle> {
        self.get(StateSlot::Material).top().and_then(|c| c.material)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn h(i: u32) -> Handle {
        Handle::from_index_generation(i, 0)
    }

    fn mat(i: u32) -> StateCommand {
        StateCommand::material(h(i))
    }

    /// 基本压栈/出栈。
    #[test]
    fn 压栈出栈() {
        let mut s = StateStack::new();
        assert!(s.is_empty());

        s.push(mat(1));
        assert_eq!(s.len(), 1);
        assert_eq!(s.top().unwrap().material, Some(h(1)));

        s.push(mat(2));
        assert_eq!(s.top().unwrap().material, Some(h(2)), "后压的覆盖先压的");

        s.pop();
        assert_eq!(s.top().unwrap().material, Some(h(1)), "弹出后回到上一层");
        s.pop();
        assert!(s.is_empty());
    }

    /// **空栈 pop 不能下溢。**
    ///
    /// VSG 的实现是裸 `--pos`，空栈会下溢成 `SIZE_MAX`。这里加了保护。
    #[test]
    fn 空栈弹出不下溢() {
        let mut s = StateStack::new();
        s.pop();
        s.pop();
        assert!(s.is_empty());
        assert_eq!(s.top(), None);
    }

    /// **状态继承：子节点看到父节点的材质。**
    ///
    /// 这是 `StateGroup` 存在的全部意义。
    #[test]
    fn 状态被子树继承() {
        let mut stacks = StateStacks::new();
        assert_eq!(stacks.current_material(), None, "初始没有材质");

        // 父节点压材质 1。
        stacks.push(&[mat(1)]);
        assert_eq!(stacks.current_material(), Some(h(1)));

        // 子节点压材质 2 → 覆盖。
        stacks.push(&[mat(2)]);
        assert_eq!(stacks.current_material(), Some(h(2)));

        // 子节点结束 → 退出后回到父节点的材质。
        stacks.pop(&[mat(2)]);
        assert_eq!(
            stacks.current_material(),
            Some(h(1)),
            "退出子树后必须回到父节点的材质"
        );

        // 父节点结束 → 清空。
        stacks.pop(&[mat(1)]);
        assert_eq!(stacks.current_material(), None);
    }

    /// **`record` 只在状态变化时返回值**（对应 VSG 的 `stack[pos] != stack[0]`）。
    #[test]
    fn record只在变化时下发() {
        let mut s = StateStack::new();

        // 第一次：从 None 变成材质 1，需要下发。
        s.push(mat(1));
        assert_eq!(s.record(), Some(mat(1)));
        // 第二次：没变，跳过。
        assert_eq!(s.record(), None);

        // 压入材质 2 → 变化，下发。
        s.push(mat(2));
        assert_eq!(s.record(), Some(mat(2)));
        assert_eq!(s.record(), None);

        // 弹回材质 1 → 变化，下发。
        s.pop();
        assert_eq!(s.record(), Some(mat(1)), "弹出后要重新下发上一层的状态");

        // `dirty` 强制下次一定下发。
        s.dirty();
        assert_eq!(s.record(), Some(mat(1)), "dirty 后必须重新下发");
    }

    /// **`dirty_all` 让所有 slot 的缓存失效。**
    #[test]
    fn dirty_all失效所有栈() {
        let mut stacks = StateStacks::new();
        stacks.push(&[mat(1)]);
        assert!(stacks.get_mut(StateSlot::Material).record().is_some());

        stacks.dirty_all();
        assert!(
            stacks.get_mut(StateSlot::Material).record().is_some(),
            "dirty 后应重新下发"
        );
    }

    /// **多层嵌套的 push/pop 必须严格对称。**
    ///
    /// 模拟三层 StateGroup 嵌套，逐层进出，检查栈深回到 0。
    #[test]
    fn 多层嵌套对称() {
        let mut stacks = StateStacks::new();
        let layers = [mat(10), mat(20), mat(30)];

        for c in &layers {
            stacks.push(&[*c]);
        }
        assert_eq!(stacks.get(StateSlot::Material).len(), 3);
        assert_eq!(stacks.current_material(), Some(h(30)));

        for c in layers.iter().rev() {
            stacks.pop(&[*c]);
        }
        assert_eq!(stacks.get(StateSlot::Material).len(), 0, "必须回到空栈");
        assert_eq!(stacks.current_material(), None);
    }
}
