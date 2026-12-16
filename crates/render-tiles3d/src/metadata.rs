//! **`3DTILES_metadata` 的语义处理**（schema / 查询 / 继承）。
//!
//! # 对应 Cesium
//!
//! | Cesium（`web/cesium/Cesium.js`） | 这里 |
//! | --- | --- |
//! | `MetadataSchema` / `MetadataClass`（127840） | [`Schema`] / [`Class`] |
//! | `MetadataEntity.hasProperty`（116748） | [`Entity::has_property`] |
//! | `MetadataEntity.getProperty`（116800） | [`Entity::get_property`] |
//! | `MetadataEntity.getPropertyBySemantic`（116846） | [`Entity::get_property_by_semantic`] |
//! | `Cesium3DTileFeature.getPropertyInherited`（139336） | [`InheritedMetadata::get`] |
//! | `TileMetadata`（187388） / `Cesium3DTilesetMetadata`（191028） | [`Entity`] |
//!
//! # 规范（3D Tiles 1.1 Metadata）
//!
//! tileset 的 `schema` 定义「类（class）」→「属性（property）」：
//!
//! ```json
//! { "classes": {
//!     "building": {
//!       "properties": {
//!         "height": { "type": "SCALAR", "componentType": "FLOAT32", "semantic": "HEIGHT" },
//!         "name":   { "type": "STRING", "default": "unnamed" }
//!       } } } }
//! ```
//!
//! 实体（tile / content / tileset / group）的 `metadata` 是：
//! `{ "class": "building", "properties": { "height": 12.5 } }`。
//!
//! # 查询语义（对齐 Cesium）
//!
//! - `has_property(id)`：properties 里有（非 null）**或** class 的定义有 `default`
//! - `get_property(id)`：properties 里的值；没有则 class 的 `default`；都没有 → None
//! - `get_property_by_semantic(semantic)`：先按 class 的 `propertiesBySemantic`
//!   （`properties[*].semantic == semantic`）找到 propertyId，再 `get_property`
//! - **继承**（`getPropertyInherited`）：feature(batch table) → content → tile →
//!   group → tileset，从**最具体**的开始找，找到第一个就返回

use serde_json::Value;

/// 一个 class 的属性定义（schema 里 `classes[..].properties[..]` 的最小部分）。
#[derive(Debug, Clone, Default)]
pub struct ClassProperty {
    /// 属性的语义（`semantic`），如 `"HEIGHT"` / `"ID"`。
    pub semantic: Option<String>,
    /// 默认值（`default`）。
    pub default: Option<Value>,
    /// 属性类型（`type`），如 `"SCALAR"` / `"STRING"` / `"VEC3"`。
    pub kind: Option<String>,
    /// 组件类型（`componentType`），如 `"FLOAT32"`。
    pub component_type: Option<String>,
}

/// 一个 class：`id` + `properties`。
#[derive(Debug, Clone, Default)]
pub struct Class {
    /// 类 id。
    pub id: String,
    /// 属性 id → 定义。
    pub properties: std::collections::HashMap<String, ClassProperty>,
}

impl Class {
    /// 由 JSON 定义构造（`classes[class_id]`）。
    pub fn from_json(id: &str, v: &Value) -> Self {
        let mut properties = std::collections::HashMap::new();
        if let Some(obj) = v.get("properties").and_then(|p| p.as_object()) {
            for (pid, def) in obj {
                let semantic = def
                    .get("semantic")
                    .and_then(|s| s.as_str())
                    .map(String::from);
                let default = def.get("default").cloned();
                let kind = def.get("type").and_then(|s| s.as_str()).map(String::from);
                let component_type = def
                    .get("componentType")
                    .and_then(|s| s.as_str())
                    .map(String::from);
                properties.insert(
                    pid.clone(),
                    ClassProperty {
                        semantic,
                        default,
                        kind,
                        component_type,
                    },
                );
            }
        }
        Self {
            id: id.to_string(),
            properties,
        }
    }

    /// `semantic` → `propertyId`（对应 Cesium 的 `propertiesBySemantic`）。
    pub fn property_by_semantic(&self, semantic: &str) -> Option<&str> {
        self.properties
            .iter()
            .find(|(_, p)| p.semantic.as_deref() == Some(semantic))
            .map(|(id, _)| id.as_str())
    }
}

/// schema：`classes`（class id → [`Class`]）。
#[derive(Debug, Clone, Default)]
pub struct Schema {
    /// 类定义。
    pub classes: std::collections::HashMap<String, Class>,
}

impl Schema {
    /// 由 JSON 构造（tileset 的 `schema` 或 `3DTILES_metadata` 的 `schema`）。
    ///
    /// 支持 `{ "classes": { ... } }`；也兼容 `schema.json` 根对象。
    pub fn from_json(v: &Value) -> Self {
        let mut classes = std::collections::HashMap::new();
        if let Some(obj) = v.get("classes").and_then(|c| c.as_object()) {
            for (cid, def) in obj {
                classes.insert(cid.clone(), Class::from_json(cid, def));
            }
        }
        Self { classes }
    }

    /// 取一个类。
    pub fn class(&self, id: &str) -> Option<&Class> {
        self.classes.get(id)
    }
}

/// 一个**元数据实体**（tile / content / tileset / group 的 `metadata`）。
///
/// 对应 Cesium 的 `TileMetadata` / `TilesetMetadata`：`{ class, properties }`。
#[derive(Debug, Clone, Default)]
pub struct Entity {
    /// class id（`metadata.class`）。
    pub class: Option<String>,
    /// 属性值（`metadata.properties`）。
    pub properties: serde_json::Map<String, Value>,
}

impl Entity {
    /// 由 JSON（`metadata` 对象）构造；`None` / Null → None。
    pub fn from_json(v: &Value) -> Option<Self> {
        if v.is_null() {
            return None;
        }
        let class = v.get("class").and_then(|c| c.as_str()).map(String::from);
        if class.is_none() && v.get("properties").is_none() {
            return None;
        }
        let properties = v
            .get("properties")
            .and_then(|p| p.as_object())
            .cloned()
            .unwrap_or_default();
        Some(Self { class, properties })
    }

    /// 是否有这个属性（对齐 Cesium `MetadataEntity.hasProperty`）：
    /// properties 里有非 null 值，**或** class 定义有 `default`。
    pub fn has_property(&self, schema: &Schema, property_id: &str) -> bool {
        if let Some(v) = self.properties.get(property_id)
            && !v.is_null()
        {
            return true;
        }
        if let Some(class) = self.class.as_deref().and_then(|c| schema.class(c))
            && let Some(p) = class.properties.get(property_id)
            && p.default.is_some()
        {
            return true;
        }
        false
    }

    /// 取属性值（对齐 Cesium `MetadataEntity.getProperty`）：
    /// properties 里的值 → 否则 class 的 `default` → 否则 None。
    pub fn get_property(&self, schema: &Schema, property_id: &str) -> Option<Value> {
        if let Some(v) = self.properties.get(property_id)
            && !v.is_null()
        {
            return Some(v.clone());
        }
        let class = self.class.as_deref().and_then(|c| schema.class(c))?;
        let p = class.properties.get(property_id)?;
        p.default.clone()
    }

    /// 按**语义**取属性（对齐 Cesium `MetadataEntity.getPropertyBySemantic`）：
    /// 先在 class 里找 `properties[*].semantic == semantic` 的 propertyId，
    /// 再 `get_property`。
    pub fn get_property_by_semantic(&self, schema: &Schema, semantic: &str) -> Option<Value> {
        let class = self.class.as_deref().and_then(|c| schema.class(c))?;
        let pid = class.property_by_semantic(semantic)?;
        self.get_property(schema, pid)
    }

    /// 所有可用的属性 id（properties 里非 null 的 + class 里有 default 的）。
    pub fn property_ids(&self, schema: &Schema) -> Vec<String> {
        let mut out: Vec<String> = self
            .properties
            .iter()
            .filter(|(_, v)| !v.is_null())
            .map(|(k, _)| k.clone())
            .collect();
        if let Some(class) = self.class.as_deref().and_then(|c| schema.class(c)) {
            for (pid, p) in &class.properties {
                if !self.properties.contains_key(pid) && p.default.is_some() {
                    out.push(pid.clone());
                }
            }
        }
        out.sort();
        out
    }
}

/// **继承链**（对齐 Cesium `Cesium3DTileFeature.getPropertyInherited`）。
///
/// 从**最具体**到最一般：feature（batch table）→ content → tile → group →
/// tileset。找到第一个 `has_property` 的，返回它的值。
///
/// 这里只做「通用链」：调用方按顺序放好 `Vec<&Entity>` 即可。
pub struct InheritedMetadata<'a> {
    /// 从具体到一般的实体链。
    pub chain: Vec<&'a Entity>,
}

impl<'a> InheritedMetadata<'a> {
    /// 按继承链查属性（先按 id，再——如果 `semantic` 给——按 semantic）。
    ///
    /// Cesium 的顺序是：在每个粒度里先查 semantic 再查 property id。
    pub fn get(&self, schema: &Schema, property_id: &str) -> Option<Value> {
        for e in &self.chain {
            if let Some(v) = e.get_property(schema, property_id) {
                return Some(v);
            }
        }
        None
    }

    /// 按语义查（遍历链，先找到 semantic 对应 propertyId 再取值）。
    pub fn get_by_semantic(&self, schema: &Schema, semantic: &str) -> Option<Value> {
        for e in &self.chain {
            if let Some(v) = e.get_property_by_semantic(schema, semantic) {
                return Some(v);
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn schema_json() -> Value {
        serde_json::json!({
            "classes": {
                "building": {
                    "properties": {
                        "height": { "type": "SCALAR", "componentType": "FLOAT32", "semantic": "HEIGHT" },
                        "name": { "type": "STRING", "default": "unnamed" },
                        "floors": { "type": "SCALAR", "default": 3 }
                    }
                }
            }
        })
    }

    /// **schema 解析**：classes → properties（含 semantic / default）。
    #[test]
    fn 解析schema() {
        let schema = Schema::from_json(&schema_json());
        let class = schema.class("building").expect("building 类");
        assert_eq!(class.properties.len(), 3);
        assert_eq!(
            class.properties["height"].semantic.as_deref(),
            Some("HEIGHT")
        );
        assert_eq!(
            class.properties["name"].default.as_ref().unwrap(),
            "unnamed"
        );
        // semantic → propertyId
        assert_eq!(class.property_by_semantic("HEIGHT"), Some("height"));
        assert!(class.property_by_semantic("NOPE").is_none());
    }

    /// **查询**：properties 值 → class default → None。
    #[test]
    fn 属性查询与default回退() {
        let schema = Schema::from_json(&schema_json());
        let entity = Entity::from_json(&serde_json::json!({
            "class": "building",
            "properties": { "height": 12.5 }
        }))
        .expect("entity");

        // properties 里有 → 用它
        assert_eq!(
            entity.get_property(&schema, "height"),
            Some(serde_json::json!(12.5))
        );
        assert!(entity.has_property(&schema, "height"));

        // properties 里没有 → class 的 default
        assert_eq!(
            entity.get_property(&schema, "name"),
            Some(serde_json::json!("unnamed"))
        );
        assert!(
            entity.has_property(&schema, "name"),
            "有 default 算 has_property"
        );
        assert_eq!(
            entity.get_property(&schema, "floors"),
            Some(serde_json::json!(3))
        );

        // 未知属性 → None
        assert_eq!(entity.get_property(&schema, "nope"), None);
        assert!(!entity.has_property(&schema, "nope"));
    }

    /// **语义查询**：semantic → propertyId → 值。
    #[test]
    fn 语义查询() {
        let schema = Schema::from_json(&schema_json());
        let e = Entity::from_json(&serde_json::json!({
            "class": "building",
            "properties": { "height": 42.0 }
        }))
        .unwrap();
        assert_eq!(
            e.get_property_by_semantic(&schema, "HEIGHT"),
            Some(serde_json::json!(42.0))
        );
        assert_eq!(e.get_property_by_semantic(&schema, "NOPE"), None);
    }

    /// **继承链**（`getPropertyInherited` 的语义）：
    /// feature → content → tile → tileset，最具体的优先。
    #[test]
    fn 继承链查询() {
        let schema = Schema::from_json(&schema_json());
        let feature = Entity::from_json(&serde_json::json!({
            "class": "building",
            "properties": { "height": 12.5 }
        }))
        .unwrap();
        let content = Entity::from_json(&serde_json::json!({
            "class": "building",
            "properties": { "height": 99.0 }
        }))
        .unwrap();
        let tile = Entity::from_json(&serde_json::json!({
            "class": "building",
            "properties": { "floors": 5 }
        }))
        .unwrap();

        let chain = InheritedMetadata {
            chain: vec![&feature, &content, &tile],
        };
        // height：feature 有 → 用 feature 的 12.5（不是 content 的 99）
        assert_eq!(chain.get(&schema, "height"), Some(serde_json::json!(12.5)));
        // floors：class 有 default(3) → feature 的 get_property 回退到 default，
        // 所以**最具体的那层**（feature）胜出：3（不是 tile 的 5）。
        // 这是 Cesium 的语义（hasProperty 有 default 也算 true）。
        assert_eq!(chain.get(&schema, "floors"), Some(serde_json::json!(3)));
        // 按语义：HEIGHT → feature 的 height = 12.5
        assert_eq!(
            chain.get_by_semantic(&schema, "HEIGHT"),
            Some(serde_json::json!(12.5))
        );
    }

    /// `property_ids`：properties 里非 null 的 + class 有 default 的。
    #[test]
    fn 属性列表() {
        let schema = Schema::from_json(&schema_json());
        let e = Entity::from_json(&serde_json::json!({
            "class": "building",
            "properties": { "height": 12.5 }
        }))
        .unwrap();
        let ids = e.property_ids(&schema);
        assert!(ids.contains(&"height".to_string()));
        assert!(ids.contains(&"name".to_string()), "有 default 也算");
        assert!(ids.contains(&"floors".to_string()));
        assert!(!ids.contains(&"nope".to_string()));
    }

    /// Null / 空 metadata → Entity::from_json 返回 None。
    #[test]
    fn 空metadata_是none() {
        assert!(Entity::from_json(&serde_json::Value::Null).is_none());
        assert!(Entity::from_json(&serde_json::json!({})).is_none());
    }
}
