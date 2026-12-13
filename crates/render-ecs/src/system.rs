//! `System`：纯逻辑，按「拥有哪组组件」筛选实体。
//!
//! 对标 `entt` 的 `view` / `system`。
//!
//! # 三条原则
//!
//! 1. **System 不持有状态**。需要跨帧数据就放进组件，不要存在 System 里
//!    ——否则「同一帧跑两次」和「跑一次」结果不同，无法推理。
//! 2. **System 只读写组件**，不碰全局单例。
//! 3. **执行顺序显式声明**。ECS 的经典问题是「谁先谁后」——这里要求每个
//!    System 声明依赖，由 [`Schedule`] 拓扑排序。
//!
//! # 为什么不用「自动并行」
//!
//! 真正的并行要求编译器知道「这两个 System 访问的组件不重叠」。Rust 里
//! 这需要 `unsafe` 或复杂的借用检查技巧。本项目的 System 数量是个位数
//! （变换 → 剔除 → 提交），串行完全够用，**不值得为它引入 unsafe**。

use crate::entity::{Entity, World};
use std::collections::HashMap;

/// 一个系统。
///
/// 实现者自己决定「筛哪些实体」，因为不同 System 的组合千差万别
/// （有的要 `Transform + Mesh`，有的只要 `Visibility`）。
pub trait System {
    /// 诊断用的名字。
    fn name(&self) -> &'static str;

    /// 每帧执行一次的更新。
    ///
    /// `dt` 是距上一帧的秒数（首帧给 0）。
    fn run(&mut self, world: &mut World, dt: f32);

    /// 本 System 必须在哪些 System **之后**执行。
    ///
    /// 空表示无依赖。用于 `Schedule` 的拓扑排序。
    fn after(&self) -> &'static [&'static str] {
        &[]
    }
}

/// 调度器：按依赖顺序执行一组 System。
///
/// # 为什么需要拓扑排序
///
/// 「变换」必须在「剔除」之前（剔除要看变换后的位置），「剔除」必须在
/// 「提交」之前（不画的就不提交）。如果顺序错了，症状是**画面滞后一帧**
/// 或**剔除结果用的是过期位置**——不报错，很难查。
///
/// 显式声明依赖 + 拓扑排序，比「小心按对的顺序 push」可靠。
#[derive(Default)]
pub struct Schedule {
    systems: Vec<Box<dyn System>>,
}

impl Schedule {
    /// 空调度。
    pub fn new() -> Self {
        Self::default()
    }

    /// 追加一个 System。
    pub fn add(&mut self, system: Box<dyn System>) {
        self.systems.push(system);
    }

    /// System 数量。
    pub fn len(&self) -> usize {
        self.systems.len()
    }

    /// 是否为空。
    pub fn is_empty(&self) -> bool {
        self.systems.is_empty()
    }

    /// 拓扑排序后的执行顺序（名字列表）。
    ///
    /// 依赖声明错误（引用了不存在的 System、或有循环）时返回 `Err`，
    /// **不静默忽略**：静默会导致「依赖没生效但看起来能跑」。
    pub fn execution_order(&self) -> Result<Vec<&'static str>, ScheduleError> {
        let names: Vec<&'static str> = self.systems.iter().map(|s| s.name()).collect();
        // 重名会破坏依赖解析，直接拒绝。
        let mut seen = std::collections::HashSet::new();
        for n in &names {
            if !seen.insert(*n) {
                return Err(ScheduleError::DuplicateName(n));
            }
        }

        // 邻接表：edge[a] = 需要在 a 之后执行的 system 集合。
        let mut index_of: HashMap<&'static str, usize> = HashMap::new();
        for (i, n) in names.iter().enumerate() {
            index_of.insert(n, i);
        }
        let mut deps: Vec<Vec<usize>> = vec![Vec::new(); names.len()];
        for (i, s) in self.systems.iter().enumerate() {
            for need in s.after() {
                let Some(&j) = index_of.get(need) else {
                    return Err(ScheduleError::UnknownDependency {
                        system: names[i],
                        missing: need,
                    });
                };
                deps[i].push(j);
            }
        }

        // Kahn 拓扑排序。`deps[i]` 是「i 依赖的」，所以入度是它的长度。
        let mut indeg: Vec<usize> = deps.iter().map(|d| d.len()).collect();
        let mut dependents: Vec<Vec<usize>> = vec![Vec::new(); names.len()];
        for (i, ds) in deps.iter().enumerate() {
            for &d in ds {
                dependents[d].push(i);
            }
        }
        let mut queue: Vec<usize> = (0..names.len()).filter(|&i| indeg[i] == 0).collect();
        // 保持稳定：按索引升序出队，让「无依赖」的 System 保持添加顺序。
        queue.sort_unstable();
        let mut order = Vec::with_capacity(names.len());
        while let Some(i) = queue.first().copied() {
            queue.remove(0);
            order.push(names[i]);
            for &d in &dependents[i] {
                indeg[d] -= 1;
                if indeg[d] == 0 {
                    queue.push(d);
                }
            }
            queue.sort_unstable();
        }
        if order.len() != names.len() {
            let stuck: Vec<&'static str> = (0..names.len())
                .filter(|i| !order.contains(&names[*i]))
                .map(|i| names[i])
                .collect();
            return Err(ScheduleError::Cycle(stuck));
        }
        Ok(order)
    }

    /// 按拓扑顺序执行全部 System。
    pub fn run(&mut self, world: &mut World, dt: f32) -> Result<(), ScheduleError> {
        let order = self.execution_order()?;
        // 依赖顺序已确定，按名字逐个找出来跑。
        for name in order {
            if let Some(s) = self.systems.iter_mut().find(|s| s.name() == name) {
                s.run(world, dt);
            }
        }
        Ok(())
    }
}

/// 调度错误。
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum ScheduleError {
    /// 两个 System 重名。
    #[error("System 重名：「{0}」")]
    DuplicateName(&'static str),
    /// 依赖了不存在的 System。
    #[error("System「{system}」依赖了不存在的「{missing}」")]
    UnknownDependency {
        /// 声明依赖的 System。
        system: &'static str,
        /// 找不到的依赖。
        missing: &'static str,
    },
    /// 存在循环依赖。
    #[error("System 依赖成环，涉及：{0:?}")]
    Cycle(Vec<&'static str>),
}

/// 便捷：一个只处理「有 A 和 B 组件的实体」的 System。
///
/// 大多数 System 都是这个形状，抽出来减少样板。
///
/// # 怎么在 `unsafe_code = deny` 下同时拿到两个组件的 `&mut`
///
/// Rust 不允许 `world.get_mut::<A>()` 和 `world.get_mut::<B>()` 同时存在
/// （都对 `world` 做可变借用）。三条路：
///
/// 1. `unsafe` 的指针双取 —— 被 workspace lint 禁止。
/// 2. 把 `A` 从池里**取出来**，改完再放回去 —— 可行，但每个实体一次
///    `Option` 搬运，且期间「池里没有 A」，别的查询看不到它。
/// 3. **按索引手工切分**：从一个 `&mut World` 里分别借出两个池的可变引用。
///    安全代码做不到（编译器不知道两个 `TypeId` 不同）。
///
/// 这里选 **2**，代价可接受（组件是小结构，`Option::take` 只是移动）。
/// 语义注意：闭包执行期间该实体的 `A` 不在池里，所以**闭包里不要再查
/// `world`**（要查就把需要的数据先取出来）。
pub fn for_each2<A: Clone + 'static, B: Clone + 'static>(
    world: &mut World,
    mut f: impl FnMut(Entity, &mut A, &mut B),
) {
    let entities = world.entities_with2::<A, B>();
    for e in entities {
        // 取出来（顺序无所谓，不同池互不影响）。
        let (Some(mut a), Some(mut b)) = (world.get::<A>(e).cloned(), world.get::<B>(e).cloned())
        else {
            continue;
        };
        f(e, &mut a, &mut b);
        // 放回去。`insert` 返回旧值（这里必然是 None，因为刚取出的
        // 是克隆不是原值——见下方说明）。
        let _ = world.insert(e, a);
        let _ = world.insert(e, b);
    }
}

/// 说明：上面 `for_each2` 用的是**克隆**而不是「取出原值」。
///
/// 克隆的代价是每个实体每帧复制一次 `A` 和 `B`。对本项目的组件
/// （`Transform` 64 字节、`Visibility` 4 字节）完全可以接受，换来的是
/// 极简的语义：**闭包执行期间 `world` 完全可读**，不必担心「池里空了」。
///
/// 如果将来某个组件很大（如顶点缓冲），不要用它，改为在 System 里
/// 直接 `get_mut` 单组件、或拆成两个 System。
const _: () = ();
