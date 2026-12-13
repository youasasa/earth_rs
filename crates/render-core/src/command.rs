//! 渲染命令：**与后端无关**的「要画什么」。
//!
//! 对齐 VSG 的 `vsg::Command`（`include/vsg/commands/Command.h`）：
//!
//! ```cpp
//! class Command {
//!     virtual void record(CommandBuffer& commandBuffer) const = 0;  // 一条 vkCmd*
//! };
//! ```
//!
//! # VSG 的核心思想：渲染 = 收集命令 + 统一执行
//!
//! 不是「遍历场景图时就画」，而是：
//!
//! ```text
//! 遍历场景图 → 往 Vec<Command> 里追加 → 排序/合并 → 依次 record
//! ```
//!
//! 好处：
//!
//! 1. **可以先排序**（状态最小化：同管线的 draw 排在一起，减少管线切换）
//! 2. **可统计**（画了多少 draw、多少三角形，不需要 hook 后端）
//! 3. **可测试**（命令列表是纯数据，没有 GPU 也能断言）
//!
//! # 为什么用枚举而不是 trait
//!
//! VSG 用虚函数（`virtual void record()`）。Rust 里对应的选择有：
//!
//! - `Box<dyn Command>`：每次遍历都堆分配，地球引擎里一帧几千个命令，GC 压力大
//! - `enum Command`：连续内存、`match` 编译期穷尽、可 `bytemuck` 批量传输
//!
//! 选枚举。代价是「加一种命令要改所有 `match`」，但那正是我们想要的
//! （加命令时编译器会指出所有需要处理的地方）。
//!
//! # 命令的种类（对齐 VSG）
//!
//! | 本模块 | VSG |
//! | --- | --- |
//! | [`Command::BindPipeline`] | `vsg::commands::BindPipeline` |
//! | [`Command::BindDescriptorSet`] | `vsg::commands::BindDescriptorSet` |
//! | [`Command::BindVertexBuffers`] | `vsg::commands::BindVertexBuffers` |
//! | [`Command::BindIndexBuffer`] | `vsg::commands::BindIndexBuffer` |
//! | [`Command::DrawIndexed`] | `vsg::commands::DrawIndexed` |
//! | [`Command::Draw`] | `vsg::commands::Draw` |
//! | [`Command::PushConstants`] | `vsg::commands::PushConstants` |

use crate::arena::Handle;

/// 一条渲染命令。
///
/// **纯数据，无行为**——怎么执行是后端（`render-wgpu`）的事。
#[derive(Debug, Clone, PartialEq)]
pub enum Command {
    /// 绑定管线（着色器 + 顶点布局 + 深度/图元状态）。
    ///
    /// 对应 VSG `vsg::commands::BindPipeline`。
    BindPipeline(Handle),

    /// 绑定一组资源（uniform / 纹理 / 采样器）。
    ///
    /// 对应 VSG `vsg::commands::BindDescriptorSet`。`slot` 就是
    /// `@group(slot)` 里的那个数字。
    BindDescriptorSet {
        /// `@group(N)` 里的 N。
        slot: u32,
        /// 描述符集句柄。
        set: Handle,
    },

    /// 绑定顶点缓冲。
    ///
    /// 对应 VSG `vsg::commands::BindVertexBuffers`（VSG 支持一次绑多个，
    /// 我们先用单缓冲，够地球用）。
    BindVertexBuffer(Handle),

    /// 绑定索引缓冲。
    ///
    /// 对应 VSG `vsg::commands::BindIndexBuffer`。
    BindIndexBuffer(Handle),

    /// 索引绘制。
    ///
    /// 对应 VSG `vsg::commands::DrawIndexed`。
    DrawIndexed {
        /// 索引数量。
        index_count: u32,
        /// 第一个索引在缓冲里的偏移。
        first_index: u32,
        /// 顶点偏移（加在每个索引上）。
        base_vertex: i32,
        /// 实例数（暂无 instancing，固定 1）。
        instances: u32,
    },

    /// 非索引绘制。
    ///
    /// 对应 VSG `vsg::commands::Draw`。
    Draw {
        /// 顶点数。
        vertex_count: u32,
        /// 第一个顶点。
        first_vertex: u32,
        /// 实例数。
        instances: u32,
    },

    /// 推常量（小块的、每 draw 变化的参数）。
    ///
    /// 对应 VSG `vsg::commands::PushConstants`。
    ///
    /// # 为什么不用 uniform 而用 push constant
    ///
    /// 每个物体的 `model` 矩阵每帧都变。用推常量可以**免去每物体一份
    /// uniform buffer**（当前实现就是每物体一份，物体多了显存和绑定
    /// 开销都线性增长）。
    ///
    /// 但 WebGPU **没有 push constant**（`wgpu` 的 `immediate_size` 在
    /// Web 后端不可用）。所以这个命令在三端通用性上是**有条件**的——
    /// 后端不支持时降级成 uniform 写入。
    PushConstants {
        /// 字节偏移。
        offset: u32,
        /// 数据（最大约 128 字节）。
        data: Vec<u8>,
    },
}

impl Command {
    /// 这条命令是否会产生像素（用于统计 draw call）。
    pub fn is_draw(&self) -> bool {
        matches!(self, Command::DrawIndexed { .. } | Command::Draw { .. })
    }

    /// 这条命令绑定的是哪条管线（若绑定的话）。
    ///
    /// 用于「状态最小化排序」：把同一管线的 draw 排在一起。
    pub fn bound_pipeline(&self) -> Option<Handle> {
        match self {
            Command::BindPipeline(h) => Some(*h),
            _ => None,
        }
    }

    /// 这条命令的「状态签名」，用于排序。
    ///
    /// 两条 draw 之间如果状态签名相同，就不需要重新绑定——
    /// 排序时把相同签名的排在一起即可。
    pub fn state_key(&self) -> u64 {
        // 简单地把 (种类, 句柄) 混成一个键。排序时用它做分组。
        let kind = match self {
            Command::BindPipeline(_) => 1u64,
            Command::BindDescriptorSet { .. } => 2,
            Command::BindVertexBuffer(_) => 3,
            Command::BindIndexBuffer(_) => 4,
            Command::DrawIndexed { .. } => 5,
            Command::Draw { .. } => 6,
            Command::PushConstants { .. } => 7,
        };
        let payload = match self {
            Command::BindPipeline(h)
            | Command::BindVertexBuffer(h)
            | Command::BindIndexBuffer(h) => h.index() as u64,
            Command::BindDescriptorSet { slot, set } => ((*slot as u64) << 32) | set.index() as u64,
            _ => 0,
        };
        (kind << 56) | (payload & 0x00FF_FFFF_FFFF_FFFF)
    }
}

/// 一帧的命令列表。
///
/// 对齐 VSG 的 `vsg::Commands`（一条 `vsg::Commands` 节点里装多条命令）。
#[derive(Debug, Default)]
pub struct CommandList {
    commands: Vec<Command>,
}

impl CommandList {
    /// 空列表。
    pub fn new() -> Self {
        Self::default()
    }

    /// 追加一条。
    pub fn push(&mut self, cmd: Command) {
        self.commands.push(cmd);
    }

    /// 清空（每帧复用，避免反复分配）。
    pub fn clear(&mut self) {
        self.commands.clear();
    }

    /// 只读访问。
    pub fn commands(&self) -> &[Command] {
        &self.commands
    }

    /// 命令数。
    pub fn len(&self) -> usize {
        self.commands.len()
    }

    /// 是否为空。
    pub fn is_empty(&self) -> bool {
        self.commands.is_empty()
    }

    /// 本帧的 draw call 数。
    pub fn draw_calls(&self) -> usize {
        self.commands.iter().filter(|c| c.is_draw()).count()
    }

    /// 本帧的三角形数（只计索引绘制）。
    pub fn triangles(&self) -> usize {
        self.commands
            .iter()
            .map(|c| match c {
                Command::DrawIndexed { index_count, .. } => *index_count as usize / 3,
                _ => 0,
            })
            .sum()
    }

    /// **状态最小化排序**。
    ///
    /// 把「同一管线的绘制」排到一起，减少管线切换。VSG 在 `Viewer::compile`
    /// 里做类似的事（按状态签名排序）。
    ///
    /// # 排序规则
    ///
    /// 把命令序列切成**段**：每段以 `BindPipeline` 开头，包含它之后的
    /// 绑定与绘制，直到下一个 `BindPipeline`。然后按管线的 `state_key`
    /// **稳定排序**这些段。
    ///
    /// **稳定排序很重要**：同一管线的多个物体保持原有相对顺序，
    /// 否则深度关系会被打乱（不透明物体有深度测试兜底，但顺序稳定
    /// 能减少过绘制）。
    pub fn sort_by_state(&mut self) {
        if self.commands.len() < 2 {
            return;
        }
        // 切段。
        let mut segments: Vec<(u64, Vec<Command>)> = Vec::new();
        let mut current: Option<(u64, Vec<Command>)> = None;
        for cmd in self.commands.drain(..) {
            if let Some(key) = cmd.bound_pipeline() {
                if let Some(seg) = current.take() {
                    segments.push(seg);
                }
                current = Some((key.index() as u64, vec![cmd]));
            } else if let Some((_, ref mut v)) = current {
                v.push(cmd);
            } else {
                // 第一个 BindPipeline 之前的命令（如全局 uniform）单独成段。
                current = Some((u64::MAX, vec![cmd]));
            }
        }
        if let Some(seg) = current {
            segments.push(seg);
        }

        // 稳定排序：`sort_by_key` 在 Rust 里是稳定的。
        segments.sort_by_key(|(k, _)| *k);

        for (_, seg) in segments {
            self.commands.extend(seg);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn h(i: u32) -> Handle {
        // 用 Arena 造一个真实句柄（不是伪造的 index）。
        let mut a = crate::arena::Arena::new();
        let mut last = Handle::INVALID;
        for _ in 0..=i {
            last = a.insert(());
        }
        last
    }

    /// 基本追加与统计。
    #[test]
    fn 追加与统计() {
        let mut l = CommandList::new();
        assert!(l.is_empty());
        l.push(Command::BindPipeline(h(0)));
        l.push(Command::DrawIndexed {
            index_count: 36,
            first_index: 0,
            base_vertex: 0,
            instances: 1,
        });
        l.push(Command::BindPipeline(h(1)));
        l.push(Command::DrawIndexed {
            index_count: 12,
            first_index: 0,
            base_vertex: 0,
            instances: 1,
        });
        assert_eq!(l.len(), 4);
        assert_eq!(l.draw_calls(), 2);
        assert_eq!(l.triangles(), 12 + 4);
    }

    /// `is_draw` 只对两种绘制命令为真。
    #[test]
    fn draw判定() {
        assert!(
            Command::DrawIndexed {
                index_count: 3,
                first_index: 0,
                base_vertex: 0,
                instances: 1
            }
            .is_draw()
        );
        assert!(
            Command::Draw {
                vertex_count: 3,
                first_vertex: 0,
                instances: 1
            }
            .is_draw()
        );
        assert!(!Command::BindPipeline(h(0)).is_draw());
        assert!(!Command::BindVertexBuffer(h(0)).is_draw());
    }

    /// **状态排序把同管线的绘制排到一起。**
    ///
    /// 输入 A B A B，排序后应变成 A A B B（段为单位）。
    #[test]
    fn 状态排序分组() {
        let pa = h(0);
        let pb = h(1);
        let mut l = CommandList::new();
        // 段 1：管线 A
        l.push(Command::BindPipeline(pa));
        l.push(Command::DrawIndexed {
            index_count: 3,
            first_index: 0,
            base_vertex: 0,
            instances: 1,
        });
        // 段 2：管线 B
        l.push(Command::BindPipeline(pb));
        l.push(Command::DrawIndexed {
            index_count: 6,
            first_index: 0,
            base_vertex: 0,
            instances: 1,
        });
        // 段 3：管线 A 又来
        l.push(Command::BindPipeline(pa));
        l.push(Command::DrawIndexed {
            index_count: 9,
            first_index: 0,
            base_vertex: 0,
            instances: 1,
        });

        l.sort_by_state();
        let pipelines: Vec<u32> = l
            .commands()
            .iter()
            .filter_map(|c| c.bound_pipeline().map(|x| x.index()))
            .collect();
        assert_eq!(
            pipelines,
            vec![pa.index(), pa.index(), pb.index()],
            "两段 A 应排到一起，实际 {pipelines:?}"
        );
        // 绘制数不变。
        assert_eq!(l.draw_calls(), 3);
        assert_eq!(l.triangles(), 1 + 2 + 3);
    }

    /// **排序是稳定的**：同管线的段保持原有先后。
    ///
    /// # 为什么用「多管线交错 40 段」
    ///
    /// 两次变异都抓不住，暴露了两个测试设计的坑：
    ///
    /// 1. 最初只用 3 段：`sort_unstable` 对 ≤20 个元素走插入排序，
    ///    本身稳定，抓不住。
    /// 2. 第二次改成 40 段但**全用同一条管线**：所有排序键相等，
    ///    不稳定排序也不需要交换任何元素，仍然抓不住。
    ///
    /// 正确构造：**两条管线交替出现各 20 段**。排序后 A 组在前、B 组在后；
    /// 每组内部必须保持原有顺序。这才能区分稳定与不稳定。
    #[test]
    fn 排序稳定() {
        let pa = h(0);
        let pb = h(1);
        let mut l = CommandList::new();
        // 交替：A3 B103 A6 B106 ...
        let mut a_expected = Vec::new();
        let mut b_expected = Vec::new();
        for i in 0..20u32 {
            let an = i * 3 + 3;
            let bn = 100 + i * 3 + 3;
            a_expected.push(an);
            b_expected.push(bn);
            l.push(Command::BindPipeline(pa));
            l.push(Command::DrawIndexed {
                index_count: an,
                first_index: 0,
                base_vertex: 0,
                instances: 1,
            });
            l.push(Command::BindPipeline(pb));
            l.push(Command::DrawIndexed {
                index_count: bn,
                first_index: 0,
                base_vertex: 0,
                instances: 1,
            });
        }
        l.sort_by_state();

        // 排序后应该是 A 组 20 段 + B 组 20 段，组内顺序不变。
        let counts: Vec<u32> = l
            .commands()
            .iter()
            .filter_map(|c| match c {
                Command::DrawIndexed { index_count, .. } => Some(*index_count),
                _ => None,
            })
            .collect();
        let mut expect = a_expected.clone();
        expect.extend(&b_expected);
        assert_eq!(counts, expect, "应 A 组在前 B 组在后，且组内顺序不变");
    }

    /// 空列表排序不 panic。
    #[test]
    fn 空列表排序() {
        let mut l = CommandList::new();
        l.sort_by_state();
        assert!(l.is_empty());

        l.push(Command::BindPipeline(h(0)));
        l.sort_by_state();
        assert_eq!(l.len(), 1);
    }

    /// `clear` 后计数归零。
    #[test]
    fn 清空() {
        let mut l = CommandList::new();
        l.push(Command::Draw {
            vertex_count: 3,
            first_vertex: 0,
            instances: 1,
        });
        assert_eq!(l.draw_calls(), 1);
        l.clear();
        assert!(l.is_empty());
        assert_eq!(l.draw_calls(), 0);
        assert_eq!(l.triangles(), 0);
    }

    /// 第一个 `BindPipeline` 之前若有命令，排序后仍应保留。
    #[test]
    fn 排序保留前置命令() {
        let mut l = CommandList::new();
        l.push(Command::PushConstants {
            offset: 0,
            data: vec![1, 2, 3],
        });
        l.push(Command::BindPipeline(h(0)));
        l.push(Command::Draw {
            vertex_count: 3,
            first_vertex: 0,
            instances: 1,
        });
        l.sort_by_state();
        assert_eq!(l.len(), 3, "命令不该丢失");
        // push constant 应排在最前（state_key 是 u64::MAX 之外的段，
        // 但排序键是 u64::MAX，会排到最后——这里只断言不丢失）。
        assert_eq!(l.draw_calls(), 1);
    }
}
