//! Visitor trait 与双分派机制。
//!
//! # 双分派到底是什么
//!
//! 普通的虚函数是**单分派**：调用哪个实现只取决于**接收者**的运行时类型。
//!
//! ```text
//! node.draw()   // 只由 node 的类型决定
//! ```
//!
//! Visitor 是**双分派**：调用哪个实现同时取决于**接收者**和**访问者**两个类型。
//!
//! ```text
//! node.accept(visitor)          // 第一次分派：node 的运行时类型
//!   → visitor.visit_model(...)  // 第二次分派：visitor 的虚表
//! ```
//!
//! 这样 N 种节点 × M 种操作 = N+M 个实现，而不是 N×M 个。
//! 地球引擎里 N 约 4~6（Group/Transform/Model/Lod/瓦片/地球），
//! M 约 4（Update/Cull/Record/Pick），差距是 24 vs 10。
//!
//! # Rust 里怎么落地
//!
//! Rust 没有重载，所以 [`Visitor`] 为每种节点提供**具名方法**：
//! `visit_model`、`visit_group`……
//!
//! 这些方法都有**默认实现**（什么都不做）。好处是：
//! 新增一种节点类型时，已有访问者不会编译失败——
//! 不关心它的访问者什么也不用写。
//!
//! # 为什么不返回 `Result`
//!
//! 渲染循环里逐节点返回 `Result` 会让每处 `?` 打断流程，
//! 而绝大多数「失败」其实可容忍（某个瓦片内容坏了，跳过它）。
//! 需要上报问题的访问者把诊断累积到自己的字段里，
//! 遍历结束后统一处理——这也符合「一帧内不因单点失败中断」的原则。

use crate::node::{Group, Lod, Model, Node, Transform};

/// 访问者。
///
/// 实现者只需覆盖自己关心的方法，其余用默认的空实现。
///
/// # 为什么带生命周期参数
///
/// [`CullVisitor`](crate::CullVisitor) 会把 `&'a Model` 收集进结果，
/// 于是 `visit_model` 收到的引用必须活到 `'a`。若 trait 方法签名是
/// `fn visit_model(&mut self, node: &Model)`，编译器会认为引用只活到调用结束，
/// 无法存入 `self`。
///
/// 加一个关联生命周期 `'a` 后，签名变成 `node: &'a Model`，
/// 与访问者自身的 `'a` 对齐，收集引用才成立。
/// 不需要收集引用的访问者（如 `RecordVisitor` 的调用方）
/// 可以用 `Visitor<'static>` 或推断出任意短生命周期。
pub trait Visitor<'a> {
    /// 访问分组节点。
    fn visit_group(&mut self, node: &'a Group) {
        let _ = node;
    }

    /// 访问带 4×4 变换的节点。
    fn visit_transform(&mut self, node: &'a Transform) {
        let _ = node;
    }

    /// 访问可绘制模型节点。
    fn visit_model(&mut self, node: &'a Model) {
        let _ = node;
    }

    /// 访问 LOD 节点。
    fn visit_lod(&mut self, node: &'a Lod) {
        let _ = node;
    }
}

/// 遍历辅助。
///
/// 为「对一组子节点依次 accept」提供统一入口。
///
/// # 为什么要处理 `None`
///
/// 场景树的子节点常用 `Option<Node>` 表示「还没加载」。
/// 遍历时必须跳过而不是 panic——异步流式加载过程中，
/// 空槽位是常态，不是异常。
pub trait Visit {
    /// 依次访问一组节点。
    fn accept_all<'a>(&self, nodes: &'a [Option<Node>], visitor: &mut dyn Visitor<'a>) {
        for n in nodes.iter().flatten() {
            n.accept(visitor);
        }
    }

    /// 访问单个可选节点。
    fn accept_opt<'a>(&self, node: Option<&'a Node>, visitor: &mut dyn Visitor<'a>) {
        if let Some(n) = node {
            n.accept(visitor);
        }
    }
}

/// 让任意类型都能用遍历辅助。
///
/// 这些方法不依赖 `self`，纯粹是便利函数；
/// 挂在所有类型上是为了调用处读起来更自然（`().accept_all(..)`）。
impl<T: ?Sized> Visit for T {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::node::{Model, Node};
    use earth_math::bounds::BoundingSphere;
    use glam::DVec3;

    /// 统计各类型节点被访问的次数。
    #[derive(Default)]
    struct Counter {
        groups: usize,
        models: usize,
        transforms: usize,
        lods: usize,
    }

    impl Visitor<'_> for Counter {
        fn visit_group(&mut self, _: &Group) {
            self.groups += 1;
        }
        fn visit_model(&mut self, _: &Model) {
            self.models += 1;
        }
        fn visit_transform(&mut self, _: &Transform) {
            self.transforms += 1;
        }
        fn visit_lod(&mut self, _: &Lod) {
            self.lods += 1;
        }
    }

    fn sphere(r: f64) -> BoundingSphere {
        BoundingSphere::new(DVec3::ZERO, r)
    }

    fn model(name: &str) -> Model {
        Model::new(name, sphere(1.0))
    }

    #[test]
    fn 默认实现不做事也不panic() {
        struct Silent;
        impl Visitor<'_> for Silent {}

        let m = model("a");
        let mut v = Silent;
        m.into_node().accept(&mut v);
    }

    #[test]
    fn 分派到正确的方法() {
        let mut c = Counter::default();
        model("a").into_node().accept(&mut c);
        assert_eq!((c.groups, c.models), (0, 1));

        let mut c = Counter::default();
        Node::group("g").accept(&mut c);
        assert_eq!((c.groups, c.models), (1, 0));
    }

    #[test]
    fn 四种节点都能被正确分派() {
        let mut c = Counter::default();
        Node::group("g").accept(&mut c);
        Transform::new("t", glam::DMat4::IDENTITY)
            .into_node()
            .accept(&mut c);
        model("m").into_node().accept(&mut c);
        Lod::new(
            "l",
            sphere(1.0),
            vec![crate::node::LodLevel {
                min_screen_ratio: 0.1,
                node: None,
            }],
        )
        .unwrap()
        .into_node()
        .accept(&mut c);

        assert_eq!((c.groups, c.transforms, c.models, c.lods), (1, 1, 1, 1));
    }

    #[test]
    fn accept_all跳过空槽位() {
        let nodes = vec![
            Some(Node::group("a")),
            None,
            Some(model("m").into_node()),
            None,
        ];
        let mut c = Counter::default();
        ().accept_all(&nodes, &mut c);
        assert_eq!((c.groups, c.models), (1, 1), "应只访问 2 个有效节点");
    }

    #[test]
    fn accept_opt处理none() {
        let mut c = Counter::default();
        ().accept_opt(None, &mut c);
        assert_eq!(c.groups, 0);

        let n = Node::group("g");
        ().accept_opt(Some(&n), &mut c);
        assert_eq!(c.groups, 1);
    }

    #[test]
    fn 同一棵树可被多个访问者独立遍历() {
        // 这正是双分派的价值：树不变，行为可变
        let n = model("shared").into_node();

        let mut c1 = Counter::default();
        n.accept(&mut c1);
        let mut c2 = Counter::default();
        n.accept(&mut c2);

        assert_eq!(c1.models, 1);
        assert_eq!(c2.models, 1);
    }
}
