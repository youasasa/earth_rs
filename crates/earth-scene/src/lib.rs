//! # earth-scene
//!
//! 场景树与 Visitor 体系。**连接「数据」与「渲染」的那一层。**
//!
//! # 为什么用 Visitor 而不是「节点自己会画」
//!
//! 直观的写法是给每个节点一个 `draw()` 方法。这条路很快会走死：
//!
//! 1. **同一个节点在一帧里要做多件不同的事**。剔除时算 SSE、更新时算动画、
//!    录制时产生绘制命令、拾取时写 ID。全塞进 `draw()` 会得到一个巨大的
//!    switch，每加一个功能就改一次所有节点类型。
//!
//! 2. **节点需要知道自己不该知道的事**。`draw()` 要拿到相机、帧缓冲、
//!    管线缓存——这些都该属于「这一帧的执行状态」，不属于持久化的场景结构。
//!
//! 3. **无法并行**。剔除是只读的，可以多线程；但 `&mut self` 的 `draw()` 做不到。
//!
//! Visitor 把「节点是什么」和「这一帧要做什么」彻底分开：
//!
//! ```text
//! node.accept(&mut visitor)     ← 节点只负责声明自己的类型
//!   → visitor.visit_model(node) ← 访问者决定做什么
//! ```
//!
//! 新增一个功能 = 新增一个 [`Visitor`] 实现，**不改任何节点类型**。
//!
//! # 与 VSG 的关系
//!
//! 这套结构来自 VSG 的 `vsg::Visitor` / `Node::accept`。C++ 用重载实现
//! `apply(Model&)` / `apply(Group&)`，Rust 没有重载，改用 trait 方法
//! `visit_model` / `visit_group`，效果相同。
//!
//! # 模块划分
//!
//! | 模块 | 职责 |
//! |---|---|
//! | [`visitor`] | [`Visitor`] trait 与双分派机制 |
//! | [`node`] | 节点类型（Group / Transform / Model / LOD） |
//! | [`cull`] | 剔除访问者：视锥 + SSE，产出可见集 |
//! | [`record`] | 录制访问者：把可见集转成绘制命令 |

pub mod cull;
pub mod node;
pub mod record;
pub mod visitor;

pub use cull::{CullResult, CullVisitor};
pub use node::{Lod, Model, Node, Transform};
pub use record::RecordVisitor;
pub use visitor::{Visit, Visitor};

use thiserror::Error;

/// 场景层错误。
#[derive(Debug, Error)]
pub enum SceneError {
    /// 节点树的父子关系非法（例如成环、或引用了已释放的节点）。
    #[error("场景树结构非法：{0}")]
    InvalidTree(String),

    /// 节点的包围体缺失，无法参与剔除。
    ///
    /// 这不是致命错误——缺包围体的节点会被保守地判为「可见」，
    /// 但会导致性能下降，所以需要显式告知。
    #[error("节点缺少包围体：{0}")]
    MissingBounds(String),

    /// LOD 的层级配置非法（距离非递增、或空）。
    #[error("LOD 配置非法：{0}")]
    InvalidLod(String),
}
