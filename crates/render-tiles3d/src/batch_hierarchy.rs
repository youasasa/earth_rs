//! **`3DTILES_batch_table_hierarchy`** 扩展（batch table 的层次结构）。
//!
//! # 对应 Cesium
//!
//! `BatchTableHierarchy`（`web/cesium/Cesium.js` 136246-136578）：
//!
//! ```js
//! // batchTable 的 extensions["3DTILES_batch_table_hierarchy"]
//! {
//!   "classes": [
//!     { "name": "Building", "length": 2,
//!       "instances": { "height": [10, 20], "name": ["a", "b"] } },
//!     { "name": "Room", "length": 1, "instances": { "area": [5] } }
//!   ],
//!   "instancesLength": 3,
//!   "classIds": [0, 0, 1],       // 每个实例属于哪个 class（下标）
//!   "parentCounts": [0, 0, 1],   // 可选：每个实例的父数
//!   "parentIds": [2]             // 可选：父实例 id 列表
//! }
//! ```
//!
//! - 每个实例有自己的 class，属性值在 `classes[classId].instances[property][indexInClass]`
//! - 有 `parentIds` 时**沿父链查询**（继承）：先查自己，再查父，再查父的父……
//! - 有 `parentCounts` 时是多父（BFS 栈遍历）；否则是单父（线性走 `parentIds`）
//!
//! # 实现范围
//!
//! - `classes` / `classIds` / `parentCounts` / `parentIds`（JSON 数组；二进制形式
//!   `byteOffset` 未做——需要 `binaryBody`）
//! - `has_property` / `get_property` / `get_property_ids` / `is_class` / `get_class_name`
//! - 父链遍历（单父 + 多父），含环路保护（对齐 Cesium 的 validateHierarchy）

use std::collections::HashSet;

use serde_json::Value as JsonValue;

/// `3DTILES_batch_table_hierarchy` 的一个 class。
#[derive(Debug, Clone, Default)]
pub struct HierarchyClass {
    /// class 名字（`name`）。
    pub name: String,
    /// 实例数（`length`）。
    pub length: usize,
    /// 属性 id → 值数组（每个值是按 class 内实例下标的值）。
    pub instances: std::collections::HashMap<String, Vec<JsonValue>>,
}

/// 解析后的 `3DTILES_batch_table_hierarchy`。
#[derive(Debug, Clone, Default)]
pub struct BatchTableHierarchy {
    /// class 列表。
    pub classes: Vec<HierarchyClass>,
    /// 实例总数（`instancesLength`）。
    pub instances_length: usize,
    /// 每个实例的 class 下标（`classIds`）。
    pub class_ids: Vec<u32>,
    /// 每个实例的 class 内下标（由 classIds 推出，对齐 Cesium `classIndexes`）。
    pub class_indexes: Vec<u32>,
    /// 每个实例的父数（`parentCounts`，可选）。
    pub parent_counts: Option<Vec<u32>>,
    /// 父实例 id 列表（`parentIds`，可选）。
    pub parent_ids: Option<Vec<u32>>,
    /// 每个实例在 parentIds 里的起始下标（由 parentCounts 推出）。
    pub parent_indexes: Vec<u32>,
}

impl BatchTableHierarchy {
    /// 由 JSON 构造（`3DTILES_batch_table_hierarchy` 的 JSON）。
    ///
    /// 返回 None：结构不合法（长度不一致 / classIds 越界 / 环路）。
    pub fn from_json(v: &JsonValue) -> Option<Self> {
        let instances_length = v.get("instancesLength")?.as_u64()? as usize;
        let classes_json = v.get("classes")?.as_array()?;
        let mut classes = Vec::with_capacity(classes_json.len());
        for c in classes_json {
            let name = c
                .get("name")
                .and_then(|x| x.as_str())
                .unwrap_or("")
                .to_string();
            let length = c.get("length").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
            let mut instances = std::collections::HashMap::new();
            if let Some(obj) = c.get("instances").and_then(|x| x.as_object()) {
                for (pid, vals) in obj {
                    let arr = vals.as_array().cloned().unwrap_or_default();
                    instances.insert(pid.clone(), arr);
                }
            }
            classes.push(HierarchyClass {
                name,
                length,
                instances,
            });
        }
        let class_ids: Vec<u32> = v
            .get("classIds")?
            .as_array()?
            .iter()
            .map(|x| x.as_u64().map(|n| n as u32))
            .collect::<Option<Vec<_>>>()?;
        if class_ids.len() != instances_length {
            return None;
        }
        if class_ids.iter().any(|&c| c as usize >= classes.len()) {
            return None;
        }
        // classIndexes：按 class 计数（Cesium 136331）。
        let mut class_counts = vec![0u32; classes.len()];
        let mut class_indexes = Vec::with_capacity(instances_length);
        for &cid in &class_ids {
            let idx = class_counts[cid as usize];
            class_indexes.push(idx);
            class_counts[cid as usize] += 1;
        }
        // parentCounts / parentIds
        let parent_counts: Option<Vec<u32>> = match v.get("parentCounts") {
            Some(JsonValue::Array(arr)) => Some(
                arr.iter()
                    .map(|x| x.as_u64().map(|n| n as u32))
                    .collect::<Option<Vec<_>>>()?,
            ),
            Some(JsonValue::Null) | None => None,
            _ => return None,
        };
        let parent_ids: Option<Vec<u32>> = match v.get("parentIds") {
            Some(JsonValue::Array(arr)) => Some(
                arr.iter()
                    .map(|x| x.as_u64().map(|n| n as u32))
                    .collect::<Option<Vec<_>>>()?,
            ),
            Some(JsonValue::Null) | None => None,
            _ => return None,
        };
        // parentIndexes：从 parentCounts 推出每个实例的起始下标。
        let parent_indexes = match &parent_counts {
            Some(counts) => {
                let mut off = 0u32;
                let mut out = Vec::with_capacity(counts.len());
                for &c in counts {
                    out.push(off);
                    off += c;
                }
                out
            }
            None => Vec::new(),
        };
        let hierarchy = Self {
            classes,
            instances_length,
            class_ids,
            class_indexes,
            parent_counts,
            parent_ids,
            parent_indexes,
        };
        if hierarchy.has_cycle() {
            return None;
        }
        Some(hierarchy)
    }

    /// 检测父链是否成环（对齐 Cesium `validateHierarchy`，136357）。
    ///
    /// DFS：从每个实例出发沿父链走，若在「当前路径」上再次遇到节点 → 环。
    /// 用 visited 集合避免死循环（成环时也能终止）。
    fn has_cycle(&self) -> bool {
        if self.parent_ids.is_none() {
            return false;
        }
        // 全局状态：0=未访问 1=在栈上 2=已完成
        let mut state = vec![0u8; self.instances_length];
        // 迭代 DFS：栈上存 (节点, 下一个要访问的父下标)
        let mut stack: Vec<(u32, usize)> = Vec::new();
        for start in 0..self.instances_length as u32 {
            if state[start as usize] != 0 {
                continue;
            }
            state[start as usize] = 1;
            stack.push((start, 0));
            while let Some((node, child_i)) = stack.last_mut() {
                let node = *node;
                let parents = self.parents_of(node as usize);
                if *child_i < parents.len() {
                    let p = parents[*child_i];
                    *child_i += 1;
                    if p == node {
                        continue; // 自身是终止
                    }
                    if p as usize >= self.instances_length {
                        return true; // 越界
                    }
                    match state[p as usize] {
                        0 => {
                            state[p as usize] = 1;
                            stack.push((p, 0));
                        }
                        1 => return true, // 回到在栈上的节点 → 环
                        _ => {}
                    }
                } else {
                    state[node as usize] = 2;
                    stack.pop();
                }
            }
        }
        false
    }

    /// 一个实例的父 id 列表。
    fn parents_of(&self, instance: usize) -> Vec<u32> {
        let Some(parent_ids) = &self.parent_ids else {
            return Vec::new();
        };
        match &self.parent_counts {
            Some(counts) => {
                let start = self.parent_indexes[instance] as usize;
                let count = counts[instance] as usize;
                parent_ids[start..start + count].to_vec()
            }
            None => {
                // 单父：parentIds 与实例一一对应。
                parent_ids.get(instance).copied().into_iter().collect()
            }
        }
    }

    /// **按父链遍历**（对齐 Cesium `traverseHierarchy` 136443）。
    /// 回调返回 Some → 立即返回该值；返回 None → 继续。
    fn traverse<R>(
        &self,
        instance: usize,
        end_cond: &mut dyn FnMut(&Self, usize) -> Option<R>,
    ) -> Option<R> {
        match (&self.parent_ids, &self.parent_counts) {
            (None, _) => end_cond(self, instance),
            (Some(_), Some(_)) => {
                // 多父：BFS 栈 + visited
                let mut stack = vec![instance];
                let mut visited: HashSet<usize> = HashSet::new();
                while let Some(cur) = stack.pop() {
                    if !visited.insert(cur) {
                        continue;
                    }
                    if let Some(r) = end_cond(self, cur) {
                        return Some(r);
                    }
                    for p in self.parents_of(cur) {
                        if p as usize != cur {
                            stack.push(p as usize);
                        }
                    }
                }
                None
            }
            (Some(parent_ids), None) => {
                // 单父：线性
                let mut cur = instance;
                loop {
                    if let Some(r) = end_cond(self, cur) {
                        return Some(r);
                    }
                    let p = parent_ids[cur] as usize;
                    if p == cur {
                        break;
                    }
                    cur = p;
                }
                None
            }
        }
    }

    /// 是否有这个属性（沿父链找，对齐 Cesium `hasProperty` 136461）。
    pub fn has_property(&self, batch_id: usize, property_id: &str) -> bool {
        if batch_id >= self.instances_length {
            return false;
        }
        self.traverse(batch_id, &mut |h, inst| {
            let cid = h.class_ids[inst] as usize;
            if h.classes[cid].instances.contains_key(property_id) {
                Some(true)
            } else {
                None
            }
        })
        .unwrap_or(false)
    }

    /// 取属性值（沿父链，对齐 `getProperty` 136502）。
    pub fn get_property(&self, batch_id: usize, property_id: &str) -> Option<JsonValue> {
        if batch_id >= self.instances_length {
            return None;
        }
        self.traverse(batch_id, &mut |h, inst| {
            let cid = h.class_ids[inst] as usize;
            let class = &h.classes[cid];
            let vals = class.instances.get(property_id)?;
            let idx = h.class_indexes[inst] as usize;
            vals.get(idx).cloned()
        })
    }

    /// 一个实例的**全部属性 id**（沿父链合并去重，对齐 `getPropertyIds` 136486）。
    pub fn get_property_ids(&self, batch_id: usize) -> Vec<String> {
        let mut out = Vec::new();
        if batch_id >= self.instances_length {
            return out;
        }
        self.traverse(batch_id, &mut |h, inst| {
            let cid = h.class_ids[inst] as usize;
            for name in h.classes[cid].instances.keys() {
                if !out.contains(name) {
                    out.push(name.clone());
                }
            }
            None::<()>
        });
        out.sort();
        out
    }

    /// 是否属于某个 class（沿父链，对齐 `isClass` 136559）。
    pub fn is_class(&self, batch_id: usize, class_name: &str) -> bool {
        if batch_id >= self.instances_length {
            return false;
        }
        self.traverse(batch_id, &mut |h, inst| {
            let cid = h.class_ids[inst] as usize;
            if h.classes[cid].name == class_name {
                Some(true)
            } else {
                None
            }
        })
        .unwrap_or(false)
    }

    /// 实例自己的 class 名（对齐 `getClassName` 136573）。
    pub fn get_class_name(&self, batch_id: usize) -> Option<&str> {
        let cid = *self.class_ids.get(batch_id)? as usize;
        Some(self.classes.get(cid)?.name.as_str())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 构造一个有父子层次的 hierarchy（对齐 Cesium 文档示例）：
    /// - class Building: height [10, 20], name ["A", "B"]  (2 个实例: 0, 1)
    /// - class Room: area [5]  (1 个实例: 2)
    /// - classIds [0, 0, 1]；parentCounts [0, 0, 1]；parentIds [1]
    ///   → 实例 2（Room）的父是实例 1（Building B，height 20）
    fn sample() -> BatchTableHierarchy {
        let json = serde_json::json!({
            "classes": [
                { "name": "Building", "length": 2,
                  "instances": { "height": [10, 20], "name": ["A", "B"] } },
                { "name": "Room", "length": 1, "instances": { "area": [5] } }
            ],
            "instancesLength": 3,
            "classIds": [0, 0, 1],
            "parentCounts": [0, 0, 1],
            "parentIds": [1]
        });
        BatchTableHierarchy::from_json(&json).expect("解析 hierarchy")
    }

    /// **自身属性**：实例 0（Building A）的 height=10，name="A"。
    #[test]
    fn 自身属性查询() {
        let h = sample();
        assert_eq!(h.get_property(0, "height"), Some(serde_json::json!(10)));
        assert_eq!(h.get_property(0, "name"), Some(serde_json::json!("A")));
        assert_eq!(h.get_property(1, "height"), Some(serde_json::json!(20)));
        assert_eq!(h.get_property(2, "area"), Some(serde_json::json!(5)));
        assert!(h.has_property(0, "height"));
        assert!(!h.has_property(0, "area"));
    }

    /// **父链继承**：实例 2（Room）自己的 area=5；height 来自父（Building B）→ 20。
    #[test]
    fn 父链继承查询() {
        let h = sample();
        assert_eq!(h.get_property(2, "area"), Some(serde_json::json!(5)));
        assert_eq!(
            h.get_property(2, "height"),
            Some(serde_json::json!(20)),
            "来自父 Building B"
        );
        assert!(h.has_property(2, "height"), "父的属性也算 has");
        // 实例 0 没有父 → height 是 10，不继承别人
        assert_eq!(h.get_property(0, "height"), Some(serde_json::json!(10)));
    }

    /// **is_class / get_class_name**：实例 2 是 Room，沿父链也是 Building。
    #[test]
    fn class查询() {
        let h = sample();
        assert_eq!(h.get_class_name(2), Some("Room"));
        assert_eq!(h.get_class_name(0), Some("Building"));
        assert!(h.is_class(2, "Room"));
        assert!(h.is_class(2, "Building"), "父是 Building");
        assert!(!h.is_class(0, "Room"));
    }

    /// **get_property_ids**：实例 2 的属性 = 自己（area）+ 父（Building 的 height/name）。
    #[test]
    fn 属性id列表() {
        let h = sample();
        let ids = h.get_property_ids(2);
        assert!(ids.contains(&"area".to_string()));
        assert!(ids.contains(&"height".to_string()), "父的 height：{ids:?}");
        assert!(ids.contains(&"name".to_string()));
    }

    /// **单父链**（无 `parentCounts`）：parentIds 与实例一一对应。
    /// 实例 2 的父是 1，实例 1 的父是 0 → 实例 2 继承链 2→1→0。
    #[test]
    fn 单父链继承() {
        // 3 个实例分属 3 个 class（属性只挂在各自的 class 上）：
        // class0（实例0）有 root_prop=7；class1（实例1）有 mid_prop=8；
        // class2（实例2）没有属性。parentIds [0, 0, 1]：1 的父 0，2 的父 1。
        // Cesium 的「继承」是**按属性名**往上找（某层 class 没有该属性 → 查父）。
        let json = serde_json::json!({
            "classes": [
                { "name": "C0", "length": 1, "instances": { "root_prop": [7] } },
                { "name": "C1", "length": 1, "instances": { "mid_prop": [8] } },
                { "name": "C2", "length": 1, "instances": {} }
            ],
            "instancesLength": 3,
            "classIds": [0, 1, 2],
            "parentIds": [0, 0, 1]
        });
        let h = BatchTableHierarchy::from_json(&json).expect("解析");
        // 实例 2 → 自己没 root_prop → 父 1 没有 → 父 0 有 7
        assert_eq!(h.get_property(2, "root_prop"), Some(serde_json::json!(7)));
        // 实例 2 → 父 1 有 mid_prop=8
        assert_eq!(h.get_property(2, "mid_prop"), Some(serde_json::json!(8)));
        // 实例 0 自己就是 7
        assert_eq!(h.get_property(0, "root_prop"), Some(serde_json::json!(7)));
    }

    /// **环路检测**：parentIds 成环 → from_json 返回 None（对齐 Cesium validateHierarchy）。
    #[test]
    fn 环路被拒绝() {
        let json = serde_json::json!({
            "classes": [{ "name": "C", "length": 2, "instances": {} }],
            "instancesLength": 2,
            "classIds": [0, 0],
            "parentCounts": [1, 1],
            "parentIds": [1, 0]
        });
        assert!(
            BatchTableHierarchy::from_json(&json).is_none(),
            "0→1→0 是环"
        );
    }
}
