//! 场景节点。
//!
//! # 设计取舍：节点是轻量句柄
//!
//! 场景树有两种常见实现：
//!
//! 1. **节点互相拥有**（`struct Group { children: Vec<Box<Node>> }`）
//!    —— 树结构清晰，但无法共享子树，也无法在遍历时保留引用。
//!
//! 2. **节点带内部可变性**（`Arc<Mutex<..>>`）
//!    —— 可以共享，代价是每次访问都要加锁。
//!
//! 这里选 **3：节点是 `Arc` 包裹的不可变数据**。
//! [`Node`] 克隆只复制 `Arc` 指针；`accept` 只需 `&self`，
//! 因此同一棵树可以同时被多个访问者遍历，天然支持并行剔除。
//!
//! 代价是修改树结构要重建节点。但地球引擎里树结构建好后基本不动，
//! 变的只是子节点的**内容**（瓦片加载完成后填充），
//! 那部分由独立的句柄结构承载，不影响树本身。
//!
//! # 包围体是强制的
//!
//! 没有包围球就无法剔除，3D Tiles 的 SSE 也无从计算。
//! 所以 [`Node`] 不提供「包围体可空」的选项——
//! 缺包围体的节点会让剔除退化成「全部可见」，性能直接崩。

use std::sync::Arc;

use earth_math::bounds::BoundingSphere;
use glam::DMat4;

use crate::visitor::Visitor;

/// 场景节点。
///
/// 轻量句柄：克隆只复制 `Arc` 引用计数，不复制子树。
#[derive(Clone)]
pub enum Node {
    /// 普通分组，只是子节点的容器。
    Group(Arc<Group>),
    /// 带变换的分组。
    Transform(Arc<Transform>),
    /// 可绘制的模型。
    Model(Arc<Model>),
    /// 层次细节节点。
    Lod(Arc<Lod>),
}

impl Node {
    /// 创建空分组。
    pub fn group(name: impl Into<String>) -> Self {
        Self::Group(Arc::new(Group {
            name: name.into(),
            children: Vec::new(),
            bounds: BoundingSphere::new(glam::DVec3::ZERO, 0.0),
        }))
    }

    /// 创建带子节点与包围体的分组。
    pub fn group_with(
        name: impl Into<String>,
        children: Vec<Option<Node>>,
        bounds: BoundingSphere,
    ) -> Self {
        Self::Group(Arc::new(Group {
            name: name.into(),
            children,
            bounds,
        }))
    }

    /// 节点名称，便于调试。
    pub fn name(&self) -> &str {
        match self {
            Self::Group(d) => &d.name,
            Self::Transform(d) => &d.name,
            Self::Model(d) => &d.name,
            Self::Lod(d) => &d.name,
        }
    }

    /// 节点包围球（世界坐标）。
    pub fn bounds(&self) -> BoundingSphere {
        match self {
            Self::Group(d) => d.bounds,
            Self::Transform(d) => d.bounds,
            Self::Model(d) => d.bounds,
            Self::Lod(d) => d.bounds,
        }
    }

    /// 子节点。叶子节点返回空切片。
    pub fn children(&self) -> &[Option<Node>] {
        match self {
            Self::Group(d) => &d.children,
            Self::Transform(d) => &d.children,
            Self::Model(_) => &[],
            Self::Lod(d) => &d.children,
        }
    }

    /// 接受访问者。**双分派的第一跳**。
    ///
    /// 这里只做类型分发，不含任何业务逻辑。
    /// 业务逻辑全在访问者里，这正是这层设计的目的。
    pub fn accept<'a>(&'a self, visitor: &mut dyn Visitor<'a>) {
        match self {
            Self::Group(d) => visitor.visit_group(d),
            Self::Transform(d) => visitor.visit_transform(d),
            Self::Model(d) => visitor.visit_model(d),
            Self::Lod(d) => visitor.visit_lod(d),
        }
    }

    /// 递归节点总数（含自身）。
    ///
    /// 用于测试与统计，不适合在渲染循环里调用。
    pub fn count_recursive(&self) -> usize {
        1 + self
            .children()
            .iter()
            .flatten()
            .map(Node::count_recursive)
            .sum::<usize>()
    }
}

/// 分组节点。
pub struct Group {
    /// 名称。
    pub name: String,
    /// 子节点。`None` 表示槽位存在但内容尚未加载。
    ///
    /// 这是异步流式加载的常态，**不是异常**：
    /// 遍历时应当跳过而不是 panic。
    pub children: Vec<Option<Node>>,
    /// 包围球（世界坐标）。
    pub bounds: BoundingSphere,
}

/// 带变换的分组。
///
/// 变换是**局部到父级**的，遍历时按 `parent × local` 累积。
pub struct Transform {
    /// 名称。
    pub name: String,
    /// 局部到父级的变换（f64）。
    pub matrix: DMat4,
    /// 该子树在**世界坐标**中的包围球。
    ///
    /// 存世界包围球而非局部球，是因为剔除需要世界坐标，
    /// 而逐帧把局部球变换一次纯属浪费——变换在建立时就已知。
    pub bounds: BoundingSphere,
    /// 子节点。
    pub children: Vec<Option<Node>>,
}

impl Transform {
    /// 创建无子节点的变换。
    pub fn new(name: impl Into<String>, matrix: DMat4) -> Self {
        Self {
            name: name.into(),
            matrix,
            bounds: BoundingSphere::new(matrix.w_axis.truncate(), 0.0),
            children: Vec::new(),
        }
    }

    /// 附加包围球。
    pub fn with_bounds(mut self, bounds: BoundingSphere) -> Self {
        self.bounds = bounds;
        self
    }

    /// 附加子节点。
    ///
    /// 没有这个方法 Transform 就只是个空壳——它存在的主要意义
    /// 就是给子树挂一个局部坐标系。
    pub fn with_children(mut self, children: Vec<Option<Node>>) -> Self {
        self.children = children;
        self
    }

    /// 转为节点。
    pub fn into_node(self) -> Node {
        Node::Transform(Arc::new(self))
    }
}

/// 可绘制模型。
///
/// `geometry` 是 renderer 侧的缓冲句柄。
/// 模型节点**不关心**这段几何来自 GLB 还是程序化生成的球面网格。
#[derive(Clone)]
pub struct Model {
    /// 名称。
    pub name: String,
    /// 世界坐标包围球。
    pub bounds: BoundingSphere,
    /// 几何句柄（来自 renderer）。`None` 表示数据还在加载。
    pub geometry: Option<GeometryHandle>,
    /// 拾取 ID。`0` 表示不可拾取。
    pub pick_id: u32,
}

/// 几何句柄，指向 renderer 里的缓冲。
///
/// 单独定义而不是直接用 `earth_renderer::ResourceId`，
/// 是因为一个模型需要**三个**句柄（顶点、索引、材质），
/// 打包在一起便于传递与测试构造。
#[derive(Debug, Clone, Copy)]
pub struct GeometryHandle {
    /// 顶点缓冲。
    pub vertex_buffer: earth_renderer::ResourceId,
    /// 索引缓冲。
    pub index_buffer: earth_renderer::ResourceId,
    /// 材质绑定组。
    pub material: earth_renderer::ResourceId,
    /// 索引数量。
    pub index_count: u32,
}

impl Model {
    /// 创建尚无几何的模型（数据加载中）。
    pub fn new(name: impl Into<String>, bounds: BoundingSphere) -> Self {
        Self {
            name: name.into(),
            bounds,
            geometry: None,
            pick_id: 0,
        }
    }

    /// 附加几何。
    pub fn with_geometry(mut self, geometry: GeometryHandle) -> Self {
        self.geometry = Some(geometry);
        self
    }

    /// 转为节点。
    pub fn into_node(self) -> Node {
        Node::Model(Arc::new(self))
    }

    /// 是否已有可绘制的几何。
    pub fn is_ready(&self) -> bool {
        self.geometry.is_some()
    }
}

/// LOD 节点的一个层级。
#[derive(Clone)]
pub struct LodLevel {
    /// 进入该层级的**最小**屏幕占比门槛（0..1）。
    ///
    /// 借用 VSG `PagedLOD::minimumScreenHeightRatio` 的语义：
    /// 包围球在屏幕上占的高度比例超过这个值才用该层级。
    pub min_screen_ratio: f64,
    /// 该层级的子节点。
    pub node: Option<Node>,
}

/// 层次细节节点。
///
/// # 一次遍历只走一个子节点
///
/// 与 VSG 的 PagedLOD 一致：找到第一个满足屏幕占比门槛的层级就停止，
/// 不再检查更低层级。每次遍历的工作量与层级数成线性，
/// 不会随子树规模爆炸。
pub struct Lod {
    /// 名称。
    pub name: String,
    /// 世界坐标包围球。
    pub bounds: BoundingSphere,
    /// 层级列表，按 `min_screen_ratio` **降序**排列。
    pub levels: Vec<LodLevel>,
    /// 子节点，与 `levels` 平行，供访问者统一遍历。
    pub children: Vec<Option<Node>>,
}

impl Lod {
    /// 创建 LOD 节点。
    ///
    /// # 为什么校验降序
    ///
    /// 选择逻辑是「取第一个满足门槛的层级」。若层级按升序排列，
    /// 最低精度那一层会先命中，画面永远是模糊的——
    /// 而且不报错，只是「看起来分辨率不够」，极难排查。
    /// 所以这里在构造时就拒绝错误顺序。
    pub fn new(
        name: impl Into<String>,
        bounds: BoundingSphere,
        levels: Vec<LodLevel>,
    ) -> Result<Self, crate::SceneError> {
        let name = name.into();
        if levels.is_empty() {
            return Err(crate::SceneError::InvalidLod(format!(
                "{name}：层级列表为空"
            )));
        }
        for w in levels.windows(2) {
            if w[0].min_screen_ratio < w[1].min_screen_ratio {
                return Err(crate::SceneError::InvalidLod(format!(
                    "{name}：层级必须按 min_screen_ratio 降序排列"
                )));
            }
        }
        let children = levels.iter().map(|l| l.node.clone()).collect();
        Ok(Self {
            name,
            bounds,
            levels,
            children,
        })
    }

    /// 转为节点。
    pub fn into_node(self) -> Node {
        Node::Lod(Arc::new(self))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::DVec3;

    fn sphere(r: f64) -> BoundingSphere {
        BoundingSphere::new(DVec3::ZERO, r)
    }

    fn geo() -> GeometryHandle {
        GeometryHandle {
            vertex_buffer: earth_renderer::ResourceId::new(1, 0),
            index_buffer: earth_renderer::ResourceId::new(2, 0),
            material: earth_renderer::ResourceId::new(3, 0),
            index_count: 36,
        }
    }

    #[test]
    fn 分组节点可创建并统计子树() {
        let child = Model::new("m", sphere(1.0)).into_node();
        let g = Node::group_with("root", vec![Some(child), None], sphere(10.0));
        assert_eq!(g.count_recursive(), 2, "root + 1 个有效子节点");
        assert_eq!(g.name(), "root");
        assert_eq!(g.bounds().radius, 10.0);
    }

    #[test]
    fn 克隆节点共享同一份数据() {
        let g = Node::group_with("root", vec![None], sphere(5.0));
        let g2 = g.clone();
        match (&g, &g2) {
            (Node::Group(a), Node::Group(b)) => assert!(Arc::ptr_eq(a, b)),
            _ => unreachable!(),
        }
    }

    #[test]
    fn 模型未加载几何时不可绘制() {
        let m = Model::new("m", sphere(1.0));
        assert!(!m.is_ready());
        assert!(m.with_geometry(geo()).is_ready());
    }

    #[test]
    fn 叶子节点无子节点() {
        let m = Model::new("m", sphere(1.0)).into_node();
        assert!(m.children().is_empty());
    }

    #[test]
    fn lod层级升序应报错() {
        let levels = vec![
            LodLevel {
                min_screen_ratio: 0.1,
                node: None,
            },
            LodLevel {
                min_screen_ratio: 0.5,
                node: None,
            },
        ];
        // 用 matches! 而不是 unwrap_err()：后者要求 Ok 类型实现 Debug，
        // 而 Lod 里含 Arc<Node> 递归结构，实现 Debug 没什么价值。
        match Lod::new("bad", sphere(10.0), levels) {
            Err(e) => assert!(e.to_string().contains("降序"), "错误应说明原因"),
            Ok(_) => panic!("升序层级应被拒绝"),
        }
    }

    #[test]
    fn lod空层级应报错() {
        assert!(Lod::new("empty", sphere(10.0), vec![]).is_err());
    }

    #[test]
    fn lod降序应通过() {
        let levels = vec![
            LodLevel {
                min_screen_ratio: 0.5,
                node: None,
            },
            LodLevel {
                min_screen_ratio: 0.1,
                node: None,
            },
        ];
        let lod = Lod::new("ok", sphere(10.0), levels).expect("降序应合法");
        assert_eq!(lod.name, "ok");
    }

    #[test]
    fn lod节点子节点与层级平行() {
        let m = Model::new("m", sphere(1.0)).into_node();
        let levels = vec![
            LodLevel {
                min_screen_ratio: 0.5,
                node: Some(m),
            },
            LodLevel {
                min_screen_ratio: 0.1,
                node: None,
            },
        ];
        let n = Lod::new("l", sphere(10.0), levels).unwrap().into_node();
        assert_eq!(n.children().len(), 2);
        assert_eq!(n.count_recursive(), 2);
    }

    #[test]
    fn 变换节点记录名称与世界包围体() {
        let t = Transform::new("t", DMat4::from_translation(DVec3::new(100.0, 0.0, 0.0)));
        let n = t.with_bounds(sphere(3.0)).into_node();
        assert_eq!(n.bounds().radius, 3.0);
        assert_eq!(n.name(), "t");
    }
}
