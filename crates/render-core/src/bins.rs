//! 渲染 bin 与深度排序桶。
//!
//! 逐行对齐 **`VulkanSceneGraph-master`** 的
//! `include/vsg/nodes/Bin.h` + `src/vsg/nodes/Bin.cpp`。
//!
//! # 对应关系
//!
//! | 本模块 | VSG 源码 |
//! | --- | --- |
//! | [`SortOrder`] | `Bin::SortOrder { NO_SORT, ASCENDING, DESCENDING }` |
//! | [`Bin`] | `vsg::Bin` |
//! | [`Bin::add`] | `Bin::add(State*, double, const Node*)` |
//! | [`Bin::sort`] | `Bin::traverse()` 开头那段 `std::sort` |
//! | [`Bins`] | `RecordTraversal` 持有的 `std::set<Bin*>` |
//!
//! # 从源码里读出来的四个要点
//!
//! **① `KeyIndex` 的深度是 `float`，不是 `double`**
//!
//! ```cpp
//! using KeyIndex = std::pair<float, uint32_t>;   // Bin.h
//! ...
//! _binElements.emplace_back(static_cast<float>(value), ...);  // Bin.cpp
//! ```
//!
//! `add` 收 `double`，但**存的时候截成 `float`**。深度最终要给 GPU，
//! 用不着 double 精度。照抄。
//!
//! **② 排序发生在 `traverse` 里，不是单独的 `finish`**
//!
//! ```cpp
//! void Bin::traverse(RecordTraversal& rt) const
//! {
//!     switch (sortOrder) {
//!     case (ASCENDING):
//!         std::sort(_binElements.begin(), _binElements.end(),
//!             [](const KeyIndex& lhs, const KeyIndex& rhs) { return lhs.first < rhs.first; });
//!         break;
//!     case (DESCENDING):
//!         std::sort(_binElements.begin(), _binElements.end(),
//!             [](const KeyIndex& lhs, const KeyIndex& rhs) { return rhs.first < lhs.first; });
//!         break;
//!     case (NO_SORT):
//!         break;
//!     }
//!     ...
//! }
//! ```
//!
//! **`NO_SORT` 就是完全不动**，与 [`Bin::sort`] 一致。
//!
//! **③ `compare` 先比 `binNumber`，再比 `sortOrder`**
//!
//! ```cpp
//! if ((result = compare_value(binNumber, rhs.binNumber)) != 0) return result;
//! return compare_value(sortOrder, rhs.sortOrder);
//! ```
//!
//! 这决定了 `std::set<Bin*>` 的迭代顺序 = **绘制顺序**。`BTreeMap` 天然
//! 按 key 升序，等价于「先 binNumber 后 sortOrder」——但本项目一个桶号
//! 只有一个 sortOrder，所以只比编号就够。
//!
//! **④ `add` 里做了矩阵去重**
//!
//! ```cpp
//! if (_matrices.back() == mv) {
//!     element.matrixIndex = _matrices.size() - 1;   // 复用上一个
//! } else {
//!     element.matrixIndex = _matrices.size();
//!     _matrices.push_back(mv);
//! }
//! ```
//!
//! 连续相同 `modelview` 的节点共用一个索引。这是为录制阶段省
//! `push`/`pop` 状态。我们的渲染器还没有「状态栈录制」，所以这一步
//! **暂不实现**，但保留 `Element` 结构以便后续接上。

use std::collections::BTreeMap;

/// 桶内排序策略。
///
/// 逐项照抄 `vsg::Bin::SortOrder`（`include/vsg/nodes/Bin.h`）。
///
/// # 语义
///
/// - `NO_SORT`：完全不动（`Bin::traverse` 的 `case (NO_SORT): break;`）
/// - `ASCENDING`：按 `KeyIndex.first` **升序**（近→远）
/// - `DESCENDING`：按 `KeyIndex.first` **降序**（远→近）
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default)]
pub enum SortOrder {
    /// 不排序。默认值（`Bin::sortOrder = NO_SORT`）。
    #[default]
    NoSort,
    /// 升序：深度小的先画（近 → 远）。减少过绘制。
    Ascending,
    /// 降序：深度大的先画（远 → 近）。**alpha 混合必须用这个**。
    Descending,
}

/// bin 里的一个元素。
///
/// 对应 `vsg::Bin::Element`（`protected struct Element`）。
///
/// # 与 VSG 的差异
///
/// VSG 存 `(matrixIndex, stateCommandIndex, stateCommandCount, child*)`；
/// 本项目还没有「状态命令录制」，所以只留 `node_id` 和 `matrix_index`
/// 两个字段。等接上 `StateGroup` 录制后再补 `stateCommand*`。
#[derive(Debug, Clone, PartialEq)]
struct Element {
    /// 该元素用的 model 矩阵在 `matrices` 里的下标。
    ///
    /// 对应 `Element::matrixIndex`。
    matrix_index: u32,
    /// 场景图节点句柄。
    ///
    /// 对应 `Element::child`（VSG 存 `const Node*`，这里存 `Handle`）。
    pub node: crate::arena::Handle,
    /// 调用方自带的轻量载荷（本项目用来存「几何句柄」）。
    ///
    /// VSG 没有这个字段——它靠 `child` 指针就能取到节点的一切。本项目的
    /// 绘制列表需要几何句柄，而同一节点可能持有多个几何，所以额外带一个。
    pub payload: u64,
}

/// 一个渲染桶。
///
/// 对应 `vsg::Bin`（`include/vsg/nodes/Bin.h`）。
#[derive(Debug, Clone)]
pub struct Bin {
    /// 桶号。小的先画。
    ///
    /// 对应 `Bin::binNumber`（默认 `0`）。
    pub bin_number: i32,
    /// 桶内排序策略。
    ///
    /// 对应 `Bin::sortOrder`（默认 `NO_SORT`）。
    pub sort_order: SortOrder,
    /// 去重后的 model 矩阵表。
    ///
    /// 对应 `Bin::_matrices`（`std::vector<dmat4>`）。
    matrices: Vec<[[f32; 4]; 4]>,
    /// 元素表（**加入顺序**）。
    ///
    /// 对应 `Bin::_elements`。
    elements: Vec<Element>,
    /// 排序用的键：`(深度, elements 下标)`。
    ///
    /// 对应 `Bin::_binElements`（`using KeyIndex = std::pair<float, uint32_t>`）。
    /// **注意 `first` 是 `f32`** —— 与 VSG 一致。
    bin_elements: Vec<(f32, u32)>,
}

impl Bin {
    /// 新建空桶。
    ///
    /// 对应 `Bin::Bin(int32_t in_binNumber, SortOrder in_sortOrder)`。
    pub fn new(bin_number: i32, sort_order: SortOrder) -> Self {
        Self {
            bin_number,
            sort_order,
            matrices: Vec::new(),
            elements: Vec::new(),
            bin_elements: Vec::new(),
        }
    }

    /// 加入一个元素。
    ///
    /// 对应 `Bin::add(State* state, double value, const Node* node)`。
    ///
    /// # 参数
    ///
    /// - `matrix`：该元素的世界矩阵（VSG 从 `state->modelviewMatrixStack.top()` 取）
    /// - `depth`：排序键。VSG 传的是**相机空间深度**（`-z`）
    /// - `node_id`：节点句柄索引（对应 VSG 的 `const Node*`）
    ///
    /// # 矩阵去重
    ///
    /// 与源码一致：若新矩阵**等于上一个**，复用其索引而不追加。
    pub fn add(&mut self, matrix: [[f32; 4]; 4], depth: f64, node: crate::arena::Handle) {
        self.add_with_payload(matrix, depth, node, 0);
    }

    /// 带载荷版本（见 [`Element::payload`]）。
    pub fn add_with_payload(
        &mut self,
        matrix: [[f32; 4]; 4],
        depth: f64,
        node: crate::arena::Handle,
        payload: u64,
    ) {
        // 对应源码：
        // ```
        // if (_matrices.back() == mv) { element.matrixIndex = _matrices.size() - 1; }
        // else { element.matrixIndex = _matrices.size(); _matrices.push_back(mv); }
        // ```
        let matrix_index = match self.matrices.last() {
            Some(last) if *last == matrix => self.matrices.len() as u32 - 1,
            _ => {
                self.matrices.push(matrix);
                self.matrices.len() as u32 - 1
            }
        };

        let idx = self.elements.len() as u32;
        self.elements.push(Element {
            matrix_index,
            node,
            payload,
        });
        // 对应 `_binElements.emplace_back(static_cast<float>(value), ...)`：
        // **截成 f32**。
        self.bin_elements.push((depth as f32, idx));
    }

    /// 排序并返回**绘制顺序**的 `(matrix, node_id)`。
    ///
    /// 对应 `Bin::traverse()` 开头那段 `switch (sortOrder)`。
    ///
    /// # 为什么排序在这里而不是 `add`
    ///
    /// VSG 边遍历边 `add`，遍历完（`traverse` 时）才排序。边加边插是
    /// O(n) 每次，而遍历是热点路径。
    pub fn sort(&mut self) -> Vec<([[f32; 4]; 4], crate::arena::Handle, u64)> {
        match self.sort_order {
            SortOrder::NoSort => {}
            // 对应 `[](lhs, rhs) { return lhs.first < rhs.first; }`
            SortOrder::Ascending => {
                self.bin_elements.sort_by(|a, b| a.0.total_cmp(&b.0));
            }
            // 对应 `[](lhs, rhs) { return rhs.first < lhs.first; }`
            SortOrder::Descending => {
                self.bin_elements.sort_by(|a, b| b.0.total_cmp(&a.0));
            }
        }

        self.bin_elements
            .iter()
            .map(|(_, idx)| {
                let e = &self.elements[*idx as usize];
                (self.matrices[e.matrix_index as usize], e.node, e.payload)
            })
            .collect()
    }

    /// 清空内容（保留排序设置与容量）。
    ///
    /// 对应 `Bin::clear()`：
    /// ```cpp
    /// _matrices.clear(); _stateCommands.clear();
    /// _elements.clear(); _binElements.clear();
    /// ```
    ///
    /// **`binNumber` / `sortOrder` 不清**——它们是桶的配置。
    pub fn clear(&mut self) {
        self.matrices.clear();
        self.elements.clear();
        self.bin_elements.clear();
    }

    /// 元素个数。
    pub fn len(&self) -> usize {
        self.bin_elements.len()
    }

    /// 是否为空。
    pub fn is_empty(&self) -> bool {
        self.bin_elements.is_empty()
    }
}

/// 一组渲染桶，按 `bin_number` 升序。
///
/// 对应 `RecordTraversal` 构造参数里的 `std::set<Bin*> bins`：
/// `std::set` 按 `Bin::operator<` 排序，而它比的是 `binNumber` 然后
/// `sortOrder`（见 `Bin::compare`）。`BTreeMap<i32, Bin>` 的升序遍历
/// 与之等价。
#[derive(Debug, Default, Clone)]
pub struct Bins {
    map: BTreeMap<i32, Bin>,
}

impl Bins {
    /// 新建空集合。
    pub fn new() -> Self {
        Self::default()
    }

    /// 登记一个桶。已存在的同号桶**不覆盖**（保留其排序设置和内容）。
    pub fn entry(&mut self, bin_number: i32, sort_order: SortOrder) -> &mut Bin {
        self.map
            .entry(bin_number)
            .or_insert_with(|| Bin::new(bin_number, sort_order))
    }

    /// 按桶号取（可变）。
    pub fn get_mut(&mut self, bin_number: i32) -> Option<&mut Bin> {
        self.map.get_mut(&bin_number)
    }

    /// 按桶号升序迭代 = **绘制顺序**。
    pub fn iter_mut(&mut self) -> impl Iterator<Item = &mut Bin> {
        self.map.values_mut()
    }

    /// 清空所有桶的内容（保留桶与排序设置）。
    pub fn clear(&mut self) {
        for b in self.map.values_mut() {
            b.clear();
        }
    }

    /// 桶的数量。
    pub fn len(&self) -> usize {
        self.map.len()
    }

    /// 是否没有任何桶。
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    /// 所有桶的条目总数。
    pub fn total_items(&self) -> usize {
        self.map.values().map(Bin::len).sum()
    }
}

// ---------------------------------------------------------------------------
// 常用桶号
// ---------------------------------------------------------------------------

/// 不透明物体的桶号（先画，不排序）。
///
/// # 与 VSG 的差异
///
/// VSG 的 `Bin::binNumber` 默认 `0`，而 `vsgExamples` 里通常把不透明放
/// `binNumber = 0`、透明放更大值。这里沿用这个惯例。
pub const BIN_OPAQUE: i32 = 0;

/// alpha 混合物体的桶号（后画，从远到近）。
pub const BIN_TRANSPARENT: i32 = 100;

/// 默认的不透明 + 透明两个桶。
///
/// **透明必须 `Descending`**：alpha 混合要求从远到近，否则被遮住的
/// 透明面会先画，混合结果错误。
pub fn default_bins() -> Bins {
    let mut b = Bins::new();
    b.entry(BIN_OPAQUE, SortOrder::NoSort);
    b.entry(BIN_TRANSPARENT, SortOrder::Descending);
    b
}

#[cfg(test)]
mod tests {
    use super::*;

    fn h(i: u32) -> crate::arena::Handle {
        crate::arena::Handle::from_index_generation(i, 0)
    }

    fn m(t: f32) -> [[f32; 4]; 4] {
        let mut a = [[0.0f32; 4]; 4];
        a[3][3] = 1.0;
        a[0][0] = t;
        a
    }

    /// `NO_SORT` 保持加入顺序（源码 `case (NO_SORT): break;`）。
    #[test]
    fn 不排序保持加入顺序() {
        let mut b = Bin::new(0, SortOrder::NoSort);
        b.add(m(1.0), 5.0, h(1));
        b.add(m(2.0), 1.0, h(2));
        b.add(m(3.0), 3.0, h(3));
        let out = b.sort();
        assert_eq!(
            out.iter().map(|x| x.1.index()).collect::<Vec<_>>(),
            vec![1, 2, 3]
        );
    }

    /// `ASCENDING` 按深度升序（源码 `lhs.first < rhs.first`）。
    #[test]
    fn 升序按深度从前到后() {
        let mut b = Bin::new(0, SortOrder::Ascending);
        b.add(m(1.0), 5.0, h(1));
        b.add(m(2.0), 1.0, h(2));
        b.add(m(3.0), 3.0, h(3));
        let out = b.sort();
        assert_eq!(
            out.iter().map(|x| x.1.index()).collect::<Vec<_>>(),
            vec![2, 3, 1]
        );
    }

    /// `DESCENDING` 按深度降序（源码 `rhs.first < lhs.first`）。
    #[test]
    fn 降序按深度从后到前() {
        let mut b = Bin::new(0, SortOrder::Descending);
        b.add(m(1.0), 5.0, h(1));
        b.add(m(2.0), 1.0, h(2));
        b.add(m(3.0), 3.0, h(3));
        let out = b.sort();
        assert_eq!(
            out.iter().map(|x| x.1.index()).collect::<Vec<_>>(),
            vec![1, 3, 2]
        );
    }

    /// **矩阵去重**：连续相同的矩阵复用同一索引（源码 `if (_matrices.back() == mv)`）。
    ///
    /// 这条不好从外部观察，用「矩阵表长度」间接验证——加 3 个相同矩阵的
    /// 元素，矩阵表应该只有 1 条。
    #[test]
    fn 连续相同矩阵只存一份() {
        let mut b = Bin::new(0, SortOrder::NoSort);
        b.add(m(1.0), 1.0, h(1));
        b.add(m(1.0), 2.0, h(2));
        b.add(m(1.0), 3.0, h(3));
        assert_eq!(b.matrices.len(), 1, "三次相同矩阵应只存一条");

        // 换一个矩阵应新增一条。
        b.add(m(2.0), 4.0, h(4));
        assert_eq!(b.matrices.len(), 2);
        // 再换回来又是新的（只和「上一个」比较，不做全局去重）。
        b.add(m(1.0), 5.0, h(5));
        assert_eq!(b.matrices.len(), 3, "只与上一个比较，不做全局去重");
    }

    /// **桶按编号升序 = 绘制顺序**（`Bin::compare` 先比 `binNumber`）。
    #[test]
    fn 桶按编号升序绘制() {
        let mut bins = Bins::new();
        bins.entry(100, SortOrder::Descending)
            .add(m(1.0), 1.0, h(100));
        bins.entry(0, SortOrder::NoSort).add(m(1.0), 1.0, h(0));
        bins.entry(50, SortOrder::NoSort).add(m(1.0), 1.0, h(50));
        let order: Vec<i32> = bins.iter_mut().map(|b| b.bin_number).collect();
        assert_eq!(order, vec![0, 50, 100]);
    }

    /// `clear` 保留桶与排序设置（对应 `Bin::clear()` 只清容器）。
    #[test]
    fn clear保留桶与排序设置() {
        let mut bins = default_bins();
        bins.get_mut(BIN_TRANSPARENT)
            .unwrap()
            .add(m(1.0), 1.0, h(1));
        assert_eq!(bins.total_items(), 1);

        bins.clear();
        assert_eq!(bins.total_items(), 0);
        assert_eq!(bins.len(), 2, "桶应保留");
        assert_eq!(
            bins.get_mut(BIN_TRANSPARENT).unwrap().sort_order,
            SortOrder::Descending,
            "排序设置应保留"
        );
    }

    /// `entry` 不覆盖已存在的桶。
    #[test]
    fn entry不覆盖已有桶() {
        let mut bins = Bins::new();
        bins.entry(5, SortOrder::Descending).add(m(1.0), 1.0, h(1));
        bins.entry(5, SortOrder::NoSort);
        let b = bins.get_mut(5).unwrap();
        assert_eq!(b.sort_order, SortOrder::Descending);
        assert_eq!(b.len(), 1);
    }

    /// **深度被截成 f32**（源码 `static_cast<float>(value)`）。
    ///
    /// 两个在 f64 下可区分、在 f32 下相同的深度，会排成同等——这是
    /// VSG 的原样行为，不是 bug。这条测试锁住这个事实。
    #[test]
    fn 深度按f32存储() {
        let mut b = Bin::new(0, SortOrder::Ascending);
        // 1e8 与 1e8 + 1 在 f32 下相等（f32 在 1e8 附近间距是 8）。
        b.add(m(1.0), 1.0e8, h(1));
        b.add(m(2.0), 1.0e8 + 1.0, h(2));
        let out = b.sort();
        assert_eq!(b.bin_elements.len(), 2);
        // 两者 f32 相同，稳定排序保持原顺序。
        assert_eq!(
            out.iter().map(|x| x.1.index()).collect::<Vec<_>>(),
            vec![1, 2],
            "f32 下两深度相同，应保持加入顺序"
        );
    }

    /// NaN 深度不 panic（`total_cmp` 是全序）。
    #[test]
    fn 非数值深度不panic() {
        let mut b = Bin::new(0, SortOrder::Ascending);
        b.add(m(1.0), 3.0, h(1));
        b.add(m(2.0), f64::NAN, h(2));
        b.add(m(3.0), 1.0, h(3));
        let out = b.sort();
        assert_eq!(out.len(), 3);
        assert_eq!(out[0].1.index(), 3, "最近的在前");
    }
}
