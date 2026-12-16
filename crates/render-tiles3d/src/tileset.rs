//! `tileset.json` 的数据模型（直接反序列化）。
//!
//! # 对应 vsgXchange
//!
//! `vsgXchange-1.1.13/src/3DTiles/3DTiles.cpp` 里那些 `Tileset` / `Tile` /
//! `BoundingVolume` / `Content` 结构。
//!
//! # 规范
//!
//! <https://github.com/CesiumGS/3d-tiles/tree/1.0/specification>
//!
//! # 字段命名
//!
//! tileset.json 本身是 camelCase（`geometricError` / `boundingVolume`）。
//! 但 **boundingVolume 里的数组** 没有字段名，只有数组内容——
//! 这是最容易搞错的地方：
//!
//! | 键 | 长度 | 含义 |
//! | --- | --- | --- |
//! | `box` | 12 | 中心(3) + 3 个半轴向量(9)，**顺序是 x、y、z** |
//! | `region` | 6 | west/south/east/north（**弧度**）+ minH/maxH（米）|
//! | `sphere` | 4 | 中心(3) + 半径(1) |

use serde::Deserialize;

/// 整个 `tileset.json`。
///
/// 对应 `vsgXchange` 的 `Tiles3D::Tileset`。
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Tileset {
    /// 资产信息（必填）。
    #[serde(default)]
    pub asset: Asset,
    /// 整个 tileset 的几何误差（根之上的「误差」）。
    #[serde(default)]
    pub geometric_error: f64,
    /// 根瓦片（必填）。
    pub root: Option<Tile>,
    /// 使用的扩展。
    #[serde(default)]
    pub extensions_used: Vec<String>,
    /// 必需的扩展。
    #[serde(default)]
    pub extensions_required: Vec<String>,
    /// **`3DTILES_metadata` 扩展**（tileset 级：`extensions.3DTILES_metadata`）。
    ///
    /// 3D Tiles 1.1 的元数据：`{ "schemaUri": ..., "classes": ...,
    /// "groups": ..., "statistics": ... }`（对齐 Cesium 的
    /// `tileset.metadataExtension`）。
    #[serde(default)]
    pub extensions: serde_json::Value,
    /// **3D Tiles 1.1 的 `schema`**（tileset 级）。
    #[serde(default)]
    pub schema: serde_json::Value,
}

impl Tileset {
    /// **`3DTILES_content_gltf`**：glTF 扩展声明（`extensionsUsed` / `extensionsRequired`）。
    ///
    /// 对齐 Cesium `isGltfExtensionUsed` / `isGltfExtensionRequired`（195809）：
    /// tileset 的 `extensions["3DTILES_content_gltf"]` 里声明的 glTF 扩展名。
    pub fn gltf_extension_used(&self, name: &str) -> bool {
        self.extensions
            .get("3DTILES_content_gltf")
            .and_then(|g| g.get("extensionsUsed"))
            .and_then(|a| a.as_array())
            .map(|arr| arr.iter().any(|x| x.as_str() == Some(name)))
            .unwrap_or(false)
    }

    /// **`3DTILES_content_gltf`** 的 `extensionsRequired` 里有没有 `name`。
    ///
    /// 对齐 Cesium `isGltfExtensionRequired`（195822）：只有 used 为真才看 required。
    pub fn gltf_extension_required(&self, name: &str) -> bool {
        if !self.gltf_extension_used(name) {
            return false;
        }
        self.extensions
            .get("3DTILES_content_gltf")
            .and_then(|g| g.get("extensionsRequired"))
            .and_then(|a| a.as_array())
            .map(|arr| arr.iter().any(|x| x.as_str() == Some(name)))
            .unwrap_or(false)
    }

    /// **metadata schema**（tileset 的 `schema`，若没有则从
    /// `extensions.3DTILES_metadata` 里找 `schema`）。
    ///
    /// 3D Tiles 1.1：schema 在 tileset 顶层 `schema`；扩展形式在
    /// `extensions.3DTILES_metadata.schema`。
    pub fn metadata_schema(&self) -> crate::metadata::Schema {
        let v = if self.schema.is_null() {
            self.metadata_extension()
                .get("schema")
                .unwrap_or(&serde_json::Value::Null)
        } else {
            &self.schema
        };
        crate::metadata::Schema::from_json(v)
    }

    /// **tileset 级的元数据**（`extensions.3DTILES_metadata` 或 1.1 的
    /// `schema` + metadata）。没有则 Null。
    pub fn metadata_extension(&self) -> &serde_json::Value {
        self.extensions
            .get("3DTILES_metadata")
            .unwrap_or(&serde_json::Value::Null)
    }
}

/// 资产信息。
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Asset {
    /// 版本（`"1.0"` 或 `"1.1"`）。
    pub version: String,
    /// 生成器。
    #[serde(default)]
    pub generator: String,
}

/// 瓦片。
///
/// 对应 `vsgXchange` 的 `Tiles3D::Tile`。
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Tile {
    /// 包围体（必填）。
    #[serde(default)]
    pub bounding_volume: BoundingVolume,
    /// 几何误差（必填）。
    #[serde(default)]
    pub geometric_error: f64,
    /// 细化方式：`"ADD"`（默认）或 `"REPLACE"`。
    ///
    /// **缺省是 ADD**（3D Tiles 规范）。
    pub refine: Option<String>,
    /// 子瓦片。
    #[serde(default)]
    pub children: Vec<Tile>,
    /// 内容（可能没有——纯容器瓦片）。
    pub content: Option<Content>,
    /// **多个内容**（`3DTILES_multiple_contents` 扩展）。
    ///
    /// 扩展允许一个瓦片挂多个 `content`（比如 3D 模型 + 点云）。
    /// 规范里 `contents` 字段是 `Content[]`；与单个 `content` 可以
    /// 同时存在（规范建议二选一，但读到都加载）。
    ///
    /// 位置：`tile`（3D Tiles 1.0 的 `3DTILES_multiple_contents`）。
    #[serde(default)]
    pub contents: Vec<Content>,
    /// 4×4 变换矩阵（**列主序**，16 个数）。
    pub transform: Option<[f64; 16]>,
    /// 是否可见（用于调试）。
    pub viewer_request_volume: Option<BoundingVolume>,
    /// **`3DTILES_metadata`**（tile 级：`tile.metadata` / `tile.properties`）。
    ///
    /// 3D Tiles 1.1：`tile.metadata = { "class": "...", "properties": {...} }`；
    /// 扩展形式：`tile.extensions.3DTILES_metadata = {...}`。这里把两者
    /// 都收进来（原样保存，不丢数据）。
    #[serde(default)]
    pub metadata: serde_json::Value,
    /// 瓦片的 `extensions`（如 `3DTILES_metadata` 的 group）。
    #[serde(default)]
    pub extensions: serde_json::Value,
    /// **`3DTILES_implicit_tiling`** 扩展（3D Tiles 1.1，仅在 tileset 的 root 上）。
    ///
    /// 形态：`extensions.3DTILES_implicit_tiling` 或 1.1 的 `tile.implicitTiling`
    /// （Cesium：`hasExtension(tileJson, "3DTILES_implicit_tiling") ? ... : tileJson.implicitTiling`，
    /// Cesium.js 191639）。
    #[serde(default)]
    pub implicit_tiling: serde_json::Value,
    /// **瓦片标识**（由 `assign_ids` 填写）。
    ///
    /// # 为什么需要
    ///
    /// 调度器要维护「哪些瓦片已加载」的集合，需要一个**稳定的 key**。
    ///
    /// 不能用 `content.uri`：真实 tileset 里**多个瓦片可以引用同一个
    /// uri**（比如 `assets/tileset_demo` 的 `L3/25000.b3dm` 出现了
    /// 几十次）。用 uri 当 key 会碰撞，导致「一块加载了，另一块也
    /// 以为加载了」。
    ///
    /// 用「从根到该瓦片的路径」当 id，保证唯一。
    ///
    /// **deref 后是空的**——`load_tileset` 会调用 `assign_ids` 填上。
    #[serde(skip)]
    pub id: String,
}

impl Tile {
    /// 给整棵树分配 id（从根到该瓦片的路径）。
    ///
    /// 形式：`"0"`、`"0/1"`、`"0/1/2"`——每个 `child` 下标用 `/` 连。
    /// 根是 `"0"`。
    pub fn assign_ids(&mut self, prefix: &str) {
        self.id = prefix.to_string();
        for (i, c) in self.children.iter_mut().enumerate() {
            let child_id = format!("{prefix}/{i}");
            c.assign_ids(&child_id);
        }
    }
}

impl Tile {
    /// 瓦片的**元数据实体**（`metadata` 或 `extensions.3DTILES_metadata`）。
    ///
    /// 对齐 Cesium 的 `findTileMetadata`（187483）：
    /// `hasExtension(tileHeader, "3DTILES_metadata") ? tileHeader.extensions["3DTILES_metadata"] : tileHeader.metadata`。
    pub fn metadata_entity(&self) -> Option<crate::metadata::Entity> {
        let v = self.extensions.get("3DTILES_metadata").or_else(|| {
            if self.metadata.is_null() {
                None
            } else {
                Some(&self.metadata)
            }
        })?;
        crate::metadata::Entity::from_json(v)
    }

    /// 取 `3DTILES_implicit_tiling`（`extensions` 或 1.1 的 `implicitTiling`）。
    ///
    /// 对齐 Cesium 的 `ImplicitTileset` 构造：
    /// `hasExtension(tileJson, "3DTILES_implicit_tiling") ? tileJson.extensions["3DTILES_implicit_tiling"] : tileJson.implicitTiling`。
    pub fn implicit_tiling(&self) -> Option<crate::implicit::ImplicitTiling> {
        let ext = self.extensions.get("3DTILES_implicit_tiling").or_else(|| {
            if self.implicit_tiling.is_null() {
                None
            } else {
                Some(&self.implicit_tiling)
            }
        })?;
        crate::implicit::ImplicitTiling::from_json(ext)
    }

    /// 有效的 refine 方式（缺省 `ADD`）。
    ///
    /// 3D Tiles 规范：`refine` 省略时默认 **`ADD`**。
    /// 这点很容易漏——不设默认值会把 `REPLACE` 和 `ADD` 混在一起。
    pub fn refine(&self) -> Refine {
        match self.refine.as_deref() {
            // 规范：缺省 ADD
            Some("REPLACE") => Refine::Replace,
            _ => Refine::Add,
        }
    }

    /// **继承版 `refine`**：自己没写就沿用父瓦片的（`inherited`）。
    ///
    /// # 为什么（对照 Cesium）
    ///
    /// `web/cesium/Cesium.js`（`Cesium3DTile` 构造，约 189236 行）：
    ///
    /// ```js
    /// if (defined(header.refine)) { ... }
    /// else if (defined(parent)) { refine = parent.refine; }   // 继承
    /// else { refine = Cesium3DTileRefine.REPLACE; }            // 根缺省 REPLACE
    /// ```
    ///
    /// 即：**子瓦片没写 refine 时继承父的，不是固定 ADD**；
    /// **根瓦片缺省是 REPLACE**。
    ///
    /// 早先 `Tile::refine()` 一律按「缺省 ADD」——根节点是 REPLACE、
    /// 子节点没写 refine 的 tileset 会被判成 ADD，导致「子瓦片叠加在父上」
    /// 而不是「替换父」（画面上父瓦片残留）。
    pub fn refine_or(&self, inherited: Refine) -> Refine {
        match self.refine.as_deref() {
            Some("REPLACE") => Refine::Replace,
            Some("ADD") => Refine::Add,
            _ => inherited,
        }
    }
}

/// 细化方式。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Refine {
    /// 子瓦片**叠加**在父之上（LOD 级别的「加」）。
    Add,
    /// 子瓦片**替换**父（父子不共存）。
    Replace,
}

/// 包围体。
///
/// 三种形式**互斥**（规范要求至少提供一种）。`vsgXchange` 的
/// `BoundingVolume::read_array` 就是按这三个键分派。
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BoundingVolume {
    /// 定向包围盒：中心(3) + 3 个半轴(9)。**顺序：x 轴、y 轴、z 轴**。
    ///
    /// **不是**「4×3 矩阵」也不是「min/max」——是
    /// `[cx,cy,cz, ax,ay,az, bx,by,bz, cx2,cy2,cz2]`（三个半轴矢量）。
    /// 见 3D Tiles 规范 6.1.1。
    /// （`box` 是 Rust 关键字，用 `r#box` 访问）
    pub r#box: Option<Vec<f64>>,
    /// 地理区域：`[west, south, east, north, minH, maxH]`。
    ///
    /// **前四个是弧度**（不是度！），后两个是米。
    pub region: Option<Vec<f64>>,
    /// 包围球：中心(3) + 半径(1)。
    pub sphere: Option<Vec<f64>>,
    /// 扩展（如 `3DTILES_bounding_volume_S2`）。
    ///
    /// 3D Tiles 1.1 的 S2 包围体：`extensions["3DTILES_bounding_volume_S2"] =
    /// { "token": "...", "minimumHeight": ..., "maximumHeight": ... }`
    /// （对齐 Cesium 的 `TileBoundingS2Cell`）。
    #[serde(default)]
    pub extensions: serde_json::Value,
}

/// 内容引用。
///
/// 对应 `vsgXchange` 的 `Tiles3D::Content`。
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Content {
    /// URI（相对 tileset.json 所在目录）。
    pub uri: Option<String>,
    /// 包围体（可选，比瓦片自身包围体更紧）。
    pub bounding_volume: Option<BoundingVolume>,
    /// **`3DTILES_metadata`**（content 级：`content.metadata`）。
    #[serde(default)]
    pub metadata: serde_json::Value,
}

impl BoundingVolume {
    /// 取 `3DTILES_bounding_volume_S2` 扩展参数（没有则 None）。
    ///
    /// 字段形态：`{ "token": "89c25", "minimumHeight": 0, "maximumHeight": 100 }`
    /// （`minimumHeight` / `maximumHeight` 缺省 0，对齐 Cesium 的
    /// `TileBoundingS2Cell` 构造）。
    pub fn s2_extension(&self) -> Option<crate::s2::BoundingVolumeS2> {
        let ext = self.extensions.get("3DTILES_bounding_volume_S2")?;
        let token = ext.get("token").and_then(|v| v.as_str())?;
        let minimum_height = ext
            .get("minimumHeight")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0);
        let maximum_height = ext
            .get("maximumHeight")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0);
        Some(crate::s2::BoundingVolumeS2::new(
            token,
            minimum_height,
            maximum_height,
        ))
    }

    /// **`3DTILES_bounding_volume_cylinder`** 扩展（3D Tiles 1.1 的圆柱包围体）。
    ///
    /// 字段（对齐 Cesium `getCylinderShape`，Cesium.js 252182）：
    /// ```json
    /// { "minRadius": 0, "maxRadius": 100, "height": 50,
    ///   "minAngle": -3.14, "maxAngle": 3.14,          // 可选（缺省 ±π）
    ///   "translation": [x, y, z],                     // 可选（缺省 `[0,0,0]`）
    ///   "rotation": [x, y, z, w] }                    // 可选（缺省 `[0,0,0,1]`）
    /// ```
    ///
    /// 返回 `(中心 ECEF, 半径)` 的保守包围球由 [`Self::to_sphere`] 算。
    /// 这里返回一个 `(translation, maxRadius, height)` 的解析结果。
    pub fn cylinder_extension(&self) -> Option<CylinderVolume> {
        let ext = self.extensions.get("3DTILES_bounding_volume_cylinder")?;
        let min_radius = ext.get("minRadius").and_then(|v| v.as_f64())?;
        let max_radius = ext.get("maxRadius").and_then(|v| v.as_f64())?;
        let height = ext.get("height").and_then(|v| v.as_f64())?;
        let translation = match ext.get("translation").and_then(|v| v.as_array()) {
            Some(a) if a.len() == 3 => [
                a[0].as_f64().unwrap_or(0.0),
                a[1].as_f64().unwrap_or(0.0),
                a[2].as_f64().unwrap_or(0.0),
            ],
            _ => [0.0, 0.0, 0.0],
        };
        let min_angle = ext
            .get("minAngle")
            .and_then(|v| v.as_f64())
            .unwrap_or(-std::f64::consts::PI);
        let max_angle = ext
            .get("maxAngle")
            .and_then(|v| v.as_f64())
            .unwrap_or(std::f64::consts::PI);
        let rotation = match ext.get("rotation").and_then(|v| v.as_array()) {
            Some(a) if a.len() == 4 => [
                a[0].as_f64().unwrap_or(0.0),
                a[1].as_f64().unwrap_or(0.0),
                a[2].as_f64().unwrap_or(0.0),
                a[3].as_f64().unwrap_or(1.0),
            ],
            _ => [0.0, 0.0, 0.0, 1.0],
        };
        Some(CylinderVolume {
            min_radius,
            max_radius,
            height,
            min_angle,
            max_angle,
            translation,
            rotation,
        })
    }

    /// 带**瓦片累积变换**的包围球（Cesium 的做法）。
    ///
    /// Cesium 在 `Cesium3DTile.prototype.createBoundingVolume(boundingVolumeHeader,
    /// computedTransform)`（`web/cesium/Cesium.js` 190262 行）里把瓦片的
    /// `computedTransform` 作用到 boundingVolume 上——**boundingVolume 是
    /// 落在瓦片局部空间里的**，不乘 transform 会错位（SSE 判断也跟着错）。
    ///
    /// `transform` 是「从根到这个瓦片一路的 `transform` 乘积」
    /// （`lod::visit` 累积的）。没有 transform 时传 `DMat4::IDENTITY`
    /// 等价于旧的 `to_sphere`。
    pub fn to_sphere_with(
        &self,
        transform: glam::DMat4,
        to_ecef: impl Fn(f64, f64, f64) -> [f64; 3] + Copy,
    ) -> Option<([f64; 3], f64)> {
        let (c, r) = self.to_sphere(to_ecef)?;
        // 中心：乘 transform（平移 + 旋转 + 缩放都生效）。
        let cc = transform.transform_point3(glam::DVec3::new(c[0], c[1], c[2]));
        // 半径：只受 transform 的**缩放**影响。用 transform 的 3×3 部分的
        // 「最大轴长」当放大系数（均匀缩放时就是那个因子；非均匀时取最大
        // 保证保守——宁可半径大些多算两个瓦片，不要漏算）。
        let sx = transform.x_axis.truncate().length();
        let sy = transform.y_axis.truncate().length();
        let sz = transform.z_axis.truncate().length();
        let scale = sx.max(sy).max(sz);
        Some(([cc.x, cc.y, cc.z], r * scale))
    }

    /// 求一个包围球 `(中心, 半径)`。
    ///
    /// # 三种形式的换算
    ///
    /// - **`sphere`**：直接就是 `(c, r)`
    /// - **`box`**：`r = length(axis_x + axis_y + axis_z)`
    ///   （`vsgXchange Builder.cpp:74`）—— 这是**三个半轴之和的模**，
    ///   是盒子半对角线长度（比 `max(|axis|)` 宽，但保证覆盖整个盒子）
    /// - **`region`**：需要 WGS84→ECEF 转换（经纬度弧度 → ECEF 米）
    ///
    /// 优先返回 `sphere`（最精确、最省事），没有就用 `box`，再没有用 `region`。
    ///
    /// # 为什么需要 `region` 的 ECEF 转换
    ///
    /// `region` 用**经纬度**描述；3D Tiles 的其余部分（`box` 的中心、
    /// 瓦片坐标、相机）都是 **ECEF 米**。不转换就没法比大小。
    pub fn to_sphere(
        &self,
        to_ecef: impl Fn(f64, f64, f64) -> [f64; 3] + Copy,
    ) -> Option<([f64; 3], f64)> {
        // 0. **`3DTILES_bounding_volume_S2`** 扩展（优先于 box/region/sphere）。
        //    Cesium：`hasExtension(boundingVolumeHeader, "3DTILES_bounding_volume_S2")`
        //    → `new TileBoundingS2Cell(...)`（Cesium.js 190274）。
        if let Some(s2) = self.s2_extension()
            && let Some(sphere) = s2.to_sphere(to_ecef)
        {
            return Some(sphere);
        }

        // 0.1 **`3DTILES_bounding_volume_cylinder`**（3D Tiles 1.1）：
        //     保守包围球 = 圆柱（translation 中心 + maxRadius + height 圆柱）。
        //     半径 = sqrt(maxRadius² + (height/2)²)（覆盖整个圆柱，忽略 minAngle/
        //     maxAngle 的扇区裁剪——保守）。
        if let Some(c) = self.cylinder_extension() {
            let r = (c.max_radius * c.max_radius + (c.height * 0.5) * (c.height * 0.5)).sqrt();
            return Some((c.translation, r));
        }

        // 1. sphere：直接用。
        if let Some(s) = &self.sphere
            && s.len() == 4
        {
            return Some(([s[0], s[1], s[2]], s[3]));
        }

        // 2. box：中心 + 三个半轴之和的模。
        if let Some(b) = &self.r#box
            && b.len() == 12
        {
            let center = [b[0], b[1], b[2]];
            let sum = [b[3] + b[6] + b[9], b[4] + b[7] + b[10], b[5] + b[8] + b[11]];
            let r = (sum[0] * sum[0] + sum[1] * sum[1] + sum[2] * sum[2]).sqrt();
            return Some((center, r));
        }

        // 3. region：经纬度 → ECEF。
        if let Some(reg) = &self.region
            && reg.len() == 6
        {
            let (west, south, east, north, low, high) =
                (reg[0], reg[1], reg[2], reg[3], reg[4], reg[5]);
            let center = to_ecef(
                (west + east) * 0.5,
                (south + north) * 0.5,
                (high + low) * 0.5,
            );
            // 取两个对角点估半径（vsgXchange Builder.cpp:78-84 的做法）。
            let sw = to_ecef(west, south, low);
            let ne = to_ecef(east, north, low);
            let d1 = dist(sw, center);
            let d2 = dist(ne, center);
            return Some((center, d1.max(d2)));
        }

        None
    }
}

/// 两点距离。
fn dist(a: [f64; 3], b: [f64; 3]) -> f64 {
    let d = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **端到端**：tileset 的 `schema` + 瓦片 `metadata` → 查询属性/语义。
    ///
    /// 对齐 Cesium：schema 在 tileset 顶层，tile 的 metadata 按 class 引用它。
    #[test]
    fn 端到端metadata查询() {
        let json = r#"{
            "asset": {"version": "1.1"},
            "schema": {
                "classes": {
                    "building": {
                        "properties": {
                            "height": {"type": "SCALAR", "componentType": "FLOAT32", "semantic": "HEIGHT"},
                            "name": {"type": "STRING", "default": "unnamed"}
                        }
                    }
                }
            },
            "root": {
                "boundingVolume": {"sphere": [0, 0, 0, 100]},
                "geometricError": 10,
                "metadata": {"class": "building", "properties": {"height": 12.5}}
            }
        }"#;
        let ts: Tileset = serde_json::from_str(json).expect("反序列化");
        let schema = ts.metadata_schema();
        let root = ts.root.as_ref().expect("root");
        let entity = root.metadata_entity().expect("root 有 metadata");
        assert_eq!(
            entity.get_property(&schema, "height"),
            Some(serde_json::json!(12.5))
        );
        assert_eq!(
            entity.get_property_by_semantic(&schema, "HEIGHT"),
            Some(serde_json::json!(12.5))
        );
        assert_eq!(
            entity.get_property(&schema, "name"),
            Some(serde_json::json!("unnamed"))
        );
    }

    /// **`3DTILES_implicit_tiling`**：tileset 的 root 上有这个扩展 → `implicit_tiling()` 能取到。
    ///
    /// 对齐 Cesium `ImplicitTileset`：`extensions["3DTILES_implicit_tiling"]`
    /// 或 1.1 的 `implicitTiling`。
    #[test]
    fn 解析implicit_tiling扩展在瓦片上() {
        let json = r#"{
            "boundingVolume": {
                "extensions": {
                    "3DTILES_bounding_volume_S2": { "token": "89c25", "minimumHeight": 0, "maximumHeight": 100 }
                }
            },
            "geometricError": 1000,
            "extensions": {
                "3DTILES_implicit_tiling": {
                    "subdivisionScheme": "QUADTREE",
                    "subtreeLevels": 2,
                    "maximumLevel": 5,
                    "subtrees": { "uri": "{level}/{x}/{y}.subtree" },
                    "content": { "uri": "{level}/{x}/{y}.b3dm" }
                }
            }
        }"#;
        let tile: Tile = serde_json::from_str(json).expect("反序列化");
        let imp = tile.implicit_tiling().expect("implicit_tiling 应存在");
        assert_eq!(imp.subtree_levels, 2);
        assert_eq!(imp.maximum_level, 5);
        assert_eq!(imp.subtree_uri, "{level}/{x}/{y}.subtree");
    }

    /// **`3DTILES_bounding_volume_S2`**：从 JSON 解析 + `to_sphere` 走 S2 分支。
    ///
    /// token `"89c25"`（level 8, face 4）→ 中心在约 (-10.8°, -3.1°)。
    /// 断言 `to_sphere` 返回的球心在 WGS84 表面附近（因为 S2 解析成功；
    /// 若没解析 → 返回 None → 这里会 panic）。
    #[test]
    fn 解析s2包围体扩展() {
        let json = r#"{
            "boundingVolume": {
                "extensions": {
                    "3DTILES_bounding_volume_S2": {
                        "token": "89c25",
                        "minimumHeight": 0.0,
                        "maximumHeight": 100.0
                    }
                }
            }
        }"#;
        let tile: Tile = serde_json::from_str(json).expect("反序列化");
        let s2 = tile.bounding_volume.s2_extension().expect("S2 扩展");
        assert_eq!(s2.token, "89c25");
        assert_eq!(s2.minimum_height, 0.0);
        assert_eq!(s2.maximum_height, 100.0);

        let (c, r) = tile
            .bounding_volume
            .to_sphere(crate::wgs84::geodetic_to_ecef)
            .expect("S2 应能算出包围球");
        assert!(r > 0.0);
        // 球心到原点 ≈ WGS84 半径（± 一点）。
        let d = (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt();
        assert!(
            d > 6.0e6 && d < 6.5e6,
            "S2 包围球心应在 WGS84 附近，实际 {d}"
        );
    }

    /// S2 的 token 不合法 → `s2_extension` 返回 None（不 panic），
    /// `to_sphere` 应该接着试别的（这里是 None，因为没有 box/region/sphere）。
    #[test]
    fn s2_token不合法回退() {
        let json = r#"{
            "boundingVolume": {
                "extensions": {
                    "3DTILES_bounding_volume_S2": { "token": "zzz" }
                }
            }
        }"#;
        let tile: Tile = serde_json::from_str(json).expect("反序列化");
        let s2 = tile
            .bounding_volume
            .s2_extension()
            .expect("有 token 字符串");
        assert!(
            s2.to_sphere(crate::wgs84::geodetic_to_ecef).is_none(),
            "非法 token 应 None"
        );
        // 没有 box/region/sphere → to_sphere 也应 None。
        assert!(
            tile.bounding_volume
                .to_sphere(crate::wgs84::geodetic_to_ecef)
                .is_none()
        );
    }

    /// **`3DTILES_content_gltf`**：glTF 扩展声明（used / required）。
    #[test]
    fn 解析content_gltf扩展() {
        let json = r#"{
            "asset": {"version": "1.1"},
            "extensions": {
                "3DTILES_content_gltf": {
                    "extensionsUsed": ["KHR_draco_mesh_compression", "KHR_materials_unlit"],
                    "extensionsRequired": ["KHR_draco_mesh_compression"]
                }
            }
        }"#;
        let ts: Tileset = serde_json::from_str(json).expect("反序列化");
        assert!(ts.gltf_extension_used("KHR_draco_mesh_compression"));
        assert!(ts.gltf_extension_used("KHR_materials_unlit"));
        assert!(!ts.gltf_extension_used("NOPE"));
        assert!(ts.gltf_extension_required("KHR_draco_mesh_compression"));
        assert!(
            !ts.gltf_extension_required("KHR_materials_unlit"),
            "used 但未 required"
        );
        assert!(!ts.gltf_extension_required("NOPE"));
        // Cesium 语义：`isGltfExtensionRequired` 先看 used（`195822`：if (this.isGltfExtensionUsed(name)) ...）
        // → 一个在 required 里但**不在 used 里**的名字应返回 false。
        let json2 = r#"{
            "extensions": {
                "3DTILES_content_gltf": {
                    "extensionsUsed": [],
                    "extensionsRequired": ["KHR_draco_mesh_compression"]
                }
            }
        }"#;
        let ts2: Tileset = serde_json::from_str(json2).expect("反序列化");
        assert!(
            !ts2.gltf_extension_required("KHR_draco_mesh_compression"),
            "required 里但 used 里没有 → Cesium 返回 false"
        );
    }

    /// **`3DTILES_bounding_volume_cylinder`**（3D Tiles 1.1 圆柱包围体）：
    /// 解析扩展 + `to_sphere` 走 cylinder 分支。
    ///
    /// 圆柱：minRadius 0, maxRadius 100, height 200 → 保守球半径 =
    /// sqrt(100² + 100²) = 141.42，中心 = translation。
    #[test]
    fn 解析cylinder包围体扩展() {
        let json = r#"{
            "boundingVolume": {
                "extensions": {
                    "3DTILES_bounding_volume_cylinder": {
                        "minRadius": 0, "maxRadius": 100, "height": 200,
                        "translation": [1000, 2000, 3000]
                    }
                }
            }
        }"#;
        let tile: Tile = serde_json::from_str(json).expect("反序列化");
        let cyl = tile.bounding_volume.cylinder_extension().expect("cylinder");
        assert_eq!(cyl.max_radius, 100.0);
        assert_eq!(cyl.height, 200.0);
        assert_eq!(cyl.translation, [1000.0, 2000.0, 3000.0]);
        assert_eq!(cyl.min_angle, -std::f64::consts::PI, "缺省 minAngle=-π");
        assert_eq!(cyl.max_angle, std::f64::consts::PI, "缺省 maxAngle=π");
        // to_sphere 走 cylinder 分支 → 中心=translation，半径=sqrt(100² + 100²)
        let (c, r) = tile
            .bounding_volume
            .to_sphere(crate::wgs84::geodetic_to_ecef)
            .expect("球");
        assert_eq!(c, [1000.0, 2000.0, 3000.0]);
        let expect = (100.0f64 * 100.0 + 100.0 * 100.0).sqrt();
        assert!((r - expect).abs() < 1e-6, "半径应 {expect}，实际 {r}");
    }

    /// **`3DTILES_metadata`**：tileset 的 `extensions.3DTILES_metadata`、
    /// 瓦片的 `metadata`、内容的 `metadata` 都进数据模型。
    ///
    /// 对齐 Cesium（`tileset.metadataExtension` / `tile.metadata`）：
    /// 元数据本身不影响渲染，但**不能丢**（styling/查询要用）。
    #[test]
    fn 解析3dtiles_metadata() {
        let json = r#"{
            "asset": {"version": "1.1", "tilesetVersion": "0.1"},
            "extensionsUsed": ["3DTILES_metadata"],
            "extensions": {
                "3DTILES_metadata": {
                    "schemaUri": "schema.json",
                    "classes": {"building": {"properties": {"height": {"type": "SCALAR", "componentType": "FLOAT32"}}}},
                    "statistics": {"building": {"count": 1}}
                }
            },
            "schema": {"id": "s1", "classes": {}},
            "root": {
                "boundingVolume": {"sphere": [0, 0, 0, 100]},
                "geometricError": 10,
                "metadata": {"class": "building", "properties": {"height": 12.5}},
                "content": {
                    "uri": "a.b3dm",
                    "metadata": {"class": "building", "properties": {"name": "x"}}
                }
            }
        }"#;
        let ts: Tileset = serde_json::from_str(json).expect("反序列化");
        let ext = ts.metadata_extension();
        assert_eq!(
            ext.get("schemaUri").and_then(|v| v.as_str()),
            Some("schema.json"),
            "tileset 级 3DTILES_metadata 的 schemaUri"
        );
        assert!(
            ext.get("statistics")
                .and_then(|v| v.get("building"))
                .is_some(),
            "statistics 应解析出来"
        );
        assert!(
            ts.schema.get("id").and_then(|v| v.as_str()) == Some("s1"),
            "3D Tiles 1.1 的 tileset.schema"
        );
        let root = ts.root.as_ref().expect("root");
        assert_eq!(
            root.metadata.get("class").and_then(|v| v.as_str()),
            Some("building"),
            "tile.metadata.class"
        );
        assert!(
            (root
                .metadata
                .get("properties")
                .and_then(|p| p.get("height"))
                .and_then(|v| v.as_f64())
                .unwrap_or(0.0)
                - 12.5)
                .abs()
                < 1e-9,
            "tile.metadata.properties.height"
        );
        let content = root.content.as_ref().expect("content");
        assert_eq!(
            content.metadata.get("class").and_then(|v| v.as_str()),
            Some("building"),
            "content.metadata.class"
        );
    }

    /// **`refine` 的继承**（对照 Cesium）。
    ///
    /// 原测试断言「缺省 ADD」是**错的**：Cesium 里子瓦片没写 refine
    /// 时是**继承父的**，且根瓦片缺省是 **REPLACE**（不是 ADD）。
    /// 见 `web/cesium/Cesium.js` 的 `Cesium3DTile` 构造（约 189236 行）：
    ///
    /// ```js
    /// else if (defined(parent)) { refine = parent.refine; }
    /// else { refine = Cesium3DTileRefine.REPLACE; }
    /// ```
    ///
    /// 现在改用 `refine_or(inherited)`：自己写了就用自己，没写用继承值。
    #[test]
    fn refine继承父瓦片且根缺省是replace() {
        // 自己写了 → 用自己。
        let t = Tile {
            refine: Some("ADD".into()),
            ..Default::default()
        };
        assert_eq!(t.refine_or(Refine::Replace), Refine::Add);

        let t2 = Tile {
            refine: Some("REPLACE".into()),
            ..Default::default()
        };
        assert_eq!(t2.refine_or(Refine::Add), Refine::Replace);

        // 没写 → 继承父的（不是固定 ADD）。
        let t3 = Tile::default();
        assert_eq!(
            t3.refine_or(Refine::Replace),
            Refine::Replace,
            "没写应继承父的 REPLACE"
        );
        assert_eq!(t3.refine_or(Refine::Add), Refine::Add, "没写应继承父的 ADD");
    }

    /// box → sphere：`r = length(axis_x + axis_y + axis_z)`。
    ///
    /// 用手算可验证的值：三个半轴都是 1，和是 (1,1,1)（如果三轴正交），
    /// 长度 = √3。
    #[test]
    fn box转球半径是半轴之和() {
        let bv = BoundingVolume {
            r#box: Some(vec![
                0.0, 0.0, 0.0, // 中心
                1.0, 0.0, 0.0, // x 半轴
                0.0, 1.0, 0.0, // y 半轴
                0.0, 0.0, 1.0, // z 半轴
            ]),
            ..Default::default()
        };
        let (c, r) = bv.to_sphere(|_, _, _| [0.0, 0.0, 0.0]).expect("应有结果");
        assert_eq!(c, [0.0, 0.0, 0.0]);
        assert!(
            (r - 3f64.sqrt()).abs() < 1e-12,
            "半径应是 √3 ≈ 1.732，实际 {r}"
        );
    }

    /// sphere 直接用。
    #[test]
    fn sphere直接返回() {
        let bv = BoundingVolume {
            sphere: Some(vec![1.0, 2.0, 3.0, 4.0]),
            ..Default::default()
        };
        let (c, r) = bv.to_sphere(|_, _, _| [0.0, 0.0, 0.0]).unwrap();
        assert_eq!(c, [1.0, 2.0, 3.0]);
        assert_eq!(r, 4.0);
    }

    /// region 要调用 to_ecef 回调转成 ECEF。
    #[test]
    fn region调to_ecef() {
        let bv = BoundingVolume {
            region: Some(vec![0.0, 0.0, 0.1, 0.1, 0.0, 100.0]),
            ..Default::default()
        };
        // `to_sphere` 接受 `Fn`（不可变闭包）——计数器用 `Cell`
        // 而不是 `let mut`（后者需要 `FnMut`）。
        let called = std::cell::Cell::new(0);
        let (_, r) = bv
            .to_sphere(|lon, lat, h| {
                called.set(called.get() + 1);
                [lon * 1e6, lat * 1e6, h]
            })
            .expect("应有结果");
        assert_eq!(called.get(), 3, "center + 两个角点，3 次调用");
        assert!(r > 0.0, "半径应为正，实际 {r}");
    }

    /// 三种都没有 → None（不 panic）。
    #[test]
    fn 空包围体返回none() {
        let bv = BoundingVolume::default();
        assert!(bv.to_sphere(|_, _, _| [0.0; 3]).is_none());
    }
}

/// **`3DTILES_bounding_volume_cylinder`** 的解析结果（3D Tiles 1.1）。
///
/// 对齐 Cesium `getCylinderShape`（Cesium.js 252182）。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CylinderVolume {
    /// 内半径（`minRadius`）。
    pub min_radius: f64,
    /// 外半径（`maxRadius`）。
    pub max_radius: f64,
    /// 高度（`height`，沿 z 轴）。
    pub height: f64,
    /// 起始角（`minAngle`，缺省 -π）。
    pub min_angle: f64,
    /// 终止角（`maxAngle`，缺省 π）。
    pub max_angle: f64,
    /// 平移（`translation`，缺省 `[0,0,0]`）。
    pub translation: [f64; 3],
    /// 旋转四元数（`rotation`，缺省 `[0,0,0,1]`）。
    pub rotation: [f64; 4],
}
