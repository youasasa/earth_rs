//! **3D Tiles 1.1 的 implicit tiling**（`3DTILES_implicit_tiling`）。
//!
//! # 对应 Cesium
//!
//! | Cesium（`web/cesium/Cesium.js`） | 这里 |
//! | --- | --- |
//! | `ImplicitTileset`（191639） | [`ImplicitTiling`] |
//! | `ImplicitSubdivisionScheme`（171632） | [`SubdivisionScheme`] |
//! | `ImplicitTileCoordinates`（191760） | [`TileCoords`] |
//! | `MortonOrder.encode2D/3D`（191740） | [`TileCoords::morton_index`] |
//! | `ImplicitAvailabilityBitstream`（171470） | [`Availability`] |
//! | `parseAvailability`（172286） | [`Subtree::parse`] |
//!
//! # 规范
//!
//! 3D Tiles 1.1 的 implicit tiling：一个 tileset 的瓦片不是显式列出的，
//! 而是**由模板 + 子树可用性位流**推导出来的：
//!
//! ```text
//! tileset.json 的 root 上有 extensions.3DTILES_implicit_tiling:
//!   { "subdivisionScheme": "QUADTREE" | "OCTREE",
//!     "subtreeLevels": N,            // 每个子树有几层
//!     "maximumLevel": M,             // 最大层级
//!     "subtrees": { "uri": "{level}/{x}/{y}.subtree" } }
//!
//! 每个 subtree 是 JSON（或 subtree 二进制 / glTF）：
//!   { "tileAvailability": { ... },       // tile 是否可用（位流）
//!     "contentAvailability": [ { ... } ],// 每个 content 是否可用
//!     "childSubtreeAvailability": { ... } }
//! ```
//!
//! # 这里的范围
//!
//! - 解析 `3DTILES_implicit_tiling` 扩展
//! - 解析 subtree JSON + 位流可用性
//! - `TileCoords`：层级/坐标 → Morton 索引 / tile index（对齐 Cesium）
//! - URI 模板替换（`{level}` / `{x}` / `{y}` / `{z}`）
//! - 可用性查询（某个瓦片 / 某个 content / 某个子子树）
//! - **不**做：把 implicit 展开成完整的 `Tile` 树（那需要读所有 subtree，
//!   是调度器的事）；`3DTILES_implicit_tiling` 的 metadata。

use serde_json::Value;

/// 细分方案：四叉树（2D）或八叉树（3D 立体）。
///
/// 对应 Cesium `ImplicitSubdivisionScheme`（171632 行）：
/// `QUADTREE: "QUADTREE"` / `OCTREE: "OCTREE"`。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubdivisionScheme {
    /// 四叉树：每个瓦片 4 个子瓦片（分支因子 4）。
    Quadtree,
    /// 八叉树：每个瓦片 8 个子瓦片（分支因子 8）。
    Octree,
}

impl SubdivisionScheme {
    /// 解析字符串（`"QUADTREE"` / `"OCTREE"`）。
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "QUADTREE" => Some(Self::Quadtree),
            "OCTREE" => Some(Self::Octree),
            _ => None,
        }
    }

    /// 分支因子：4 或 8（Cesium `getBranchingFactor`，171648 行）。
    pub fn branching_factor(self) -> usize {
        match self {
            Self::Quadtree => 4,
            Self::Octree => 8,
        }
    }
}

/// 隐式瓦片坐标（层级 + x/y/z）。
///
/// 对应 Cesium `ImplicitTileCoordinates`（191760 行）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TileCoords {
    /// 层级（0 = 根）。
    pub level: u32,
    /// x 坐标（0 .. 2^level）。
    pub x: u32,
    /// y 坐标（0 .. 2^level）。
    pub y: u32,
    /// z 坐标（仅八叉树）。
    pub z: u32,
    /// 细分方案。
    pub scheme: SubdivisionScheme,
}

impl TileCoords {
    /// 根坐标（level 0, x=0, y=0, z=0）。
    pub fn root(scheme: SubdivisionScheme) -> Self {
        Self {
            level: 0,
            x: 0,
            y: 0,
            z: 0,
            scheme,
        }
    }

    /// 某层级的 Morton 索引（交错 x/y[/z] 的位）。
    ///
    /// 对应 Cesium `MortonOrder.encode2D`（191740）：
    ///
    /// ```js
    /// result[0] = removeOneSpacing(mortonIndex);
    /// result[1] = removeOneSpacing(mortonIndex >> 1);
    /// ```
    pub fn morton_index(&self) -> u64 {
        match self.scheme {
            SubdivisionScheme::Quadtree => encode2d(self.x, self.y),
            SubdivisionScheme::Octree => encode3d(self.x, self.y, self.z),
        }
    }

    /// 层级内偏移：`(b^level - 1) / (b - 1)`。
    ///
    /// 对应 Cesium `ImplicitTileCoordinates.tileIndex`（191868 行）：
    /// - 四叉树：`(4^level - 1) / 3` = `((1 << (2*level)) - 1) / 3`
    /// - 八叉树：`(8^level - 1) / 7` = `((1 << (3*level)) - 1) / 7`
    pub fn level_offset(&self) -> u64 {
        let bits = match self.scheme {
            SubdivisionScheme::Quadtree => 2 * self.level,
            SubdivisionScheme::Octree => 3 * self.level,
        };
        if bits >= 64 {
            return u64::MAX;
        }
        let power = 1u64 << bits;
        let denom = match self.scheme {
            SubdivisionScheme::Quadtree => 3,
            SubdivisionScheme::Octree => 7,
        };
        (power - 1) / denom
    }

    /// **tile index**（可用性位流里的下标）= `level_offset + morton_index`。
    pub fn tile_index(&self) -> u64 {
        self.level_offset() + self.morton_index()
    }

    /// 子树坐标：`level % subtree_levels` 的祖先。
    ///
    /// 对应 Cesium `getSubtreeCoordinates`（192017 行）。
    pub fn subtree_coords(&self, subtree_levels: u32) -> Self {
        let offset = self.level % subtree_levels;
        let shift = offset;
        Self {
            level: self.level - shift,
            x: self.x >> shift,
            y: self.y >> shift,
            z: self.z >> shift,
            scheme: self.scheme,
        }
    }

    /// 是否子树根（`level % subtree_levels == 0`）。
    ///
    /// 对应 Cesium `isSubtreeRoot`（192050 行）。
    pub fn is_subtree_root(&self, subtree_levels: u32) -> bool {
        self.level.is_multiple_of(subtree_levels)
    }

    /// **在它所属子树里的 tile_index**（相对子树根）。
    ///
    /// 对齐 Cesium `ImplicitSubtree.getTileIndex`（172422）：
    /// `localLevel = level - subtreeRoot.level`；`x/y/z` 对 `2^localLevel` 取模，
    /// 再 `levelOffset + mortonIndex`。
    ///
    /// 注意与 [`Self::tile_index`] 的区别：`tile_index` 是「整棵树里的索引」，
    /// 这里的是「子树位流里的索引」。
    pub fn subtree_local_tile_index(&self, subtree_levels: u32) -> u64 {
        let local_level = self.level % subtree_levels;
        let dimension = 1u32 << local_level;
        let local = TileCoords {
            level: local_level,
            x: self.x % dimension,
            y: self.y % dimension,
            z: self.z % dimension,
            scheme: self.scheme,
        };
        local.tile_index()
    }

    /// **子子树索引**（在父子树 `childSubtreeAvailability` 位流里的下标）。
    ///
    /// 对齐 Cesium `ImplicitSubtree.getChildSubtreeIndex`（172432）：
    /// `offsetCoordinates` 是「该子子树根相对**父子树根**的偏移」，
    /// 用它的 `mortonIndex`。
    ///
    /// 只在 `self` 是某个子树的根（`level % subtree_levels == 0` 且 `level > 0`）时有意义。
    pub fn child_subtree_index(&self, subtree_levels: u32) -> u64 {
        // 父子树根：level 往回退 subtree_levels。
        let parent_level = self.level.saturating_sub(subtree_levels);
        let shift = self.level - parent_level;
        let dim = 1u32 << shift;
        let offset = TileCoords {
            level: shift,
            x: self.x % dim,
            y: self.y % dim,
            z: self.z % dim,
            scheme: self.scheme,
        };
        offset.morton_index()
    }

    /// 第 `child_index` 个子瓦片（`0..branching_factor`）。
    ///
    /// 对应 Cesium `getChildCoordinates`（191985 行）：
    /// `x = 2*this.x + (childIndex % 2)`，`y = 2*this.y + (floor(childIndex/2) % 2)`，
    /// 八叉树再 `z = 2*this.z + (floor(childIndex/4) % 2)`。
    pub fn child(&self, child_index: u32) -> Self {
        let x = 2 * self.x + (child_index % 2);
        let y = 2 * self.y + ((child_index / 2) % 2);
        let z = match self.scheme {
            SubdivisionScheme::Quadtree => 0,
            SubdivisionScheme::Octree => 2 * self.z + ((child_index / 4) % 2),
        };
        Self {
            level: self.level + 1,
            x,
            y,
            z,
            scheme: self.scheme,
        }
    }
}

/// Morton 2D 编码（交错 x/y 的位）。
///
/// 对齐 Cesium `MortonOrder.encode2D`：`insertOneSpacing(x) | insertOneSpacing(y) << 1`。
fn encode2d(x: u32, y: u32) -> u64 {
    insert_one_spacing(x) | (insert_one_spacing(y) << 1)
}

/// Morton 3D 编码（交错 x/y/z 的位）。
fn encode3d(x: u32, y: u32, z: u32) -> u64 {
    insert_two_spacing(x) | (insert_two_spacing(y) << 1) | (insert_two_spacing(z) << 2)
}

/// 把 u32 的位「隔一个放一个」：`x` 的 bit i → bit 2i。
///
/// 这是 Cesium `insertOneSpacing`（171800 行）的 32 位版本。
fn insert_one_spacing(v: u32) -> u64 {
    let mut x = v as u64;
    x = (x | (x << 16)) & 0x0000_FFFF_0000_FFFF;
    x = (x | (x << 8)) & 0x00FF_00FF_00FF_00FF;
    x = (x | (x << 4)) & 0x0F0F_0F0F_0F0F_0F0F;
    x = (x | (x << 2)) & 0x3333_3333_3333_3333;
    x = (x | (x << 1)) & 0x5555_5555_5555_5555;
    x
}

/// 把 u32 的位「隔两个放一个」：`x` 的 bit i → bit 3i（3D Morton 用）。
fn insert_two_spacing(v: u32) -> u64 {
    let mut x = v as u64;
    x = (x | (x << 32)) & 0x0000_003F_0000_003F;
    x = (x | (x << 16)) & 0x0000_0000_FFF0_000F;
    x = (x | (x << 8)) & 0x0000_0000_0000_00FF;
    x = (x | (x << 4)) & 0x0924_9249_2492_4924;
    x = (x | (x << 2)) & 0x4124_1241_2412_4124;
    x = (x | (x << 1)) & 0x8249_2492_4924_9249;
    x
}

/// 可用性位流：`constant` 或字节数组（按位）。
///
/// 对应 Cesium `ImplicitAvailabilityBitstream`（171470 行）：
/// - `constant`：整段都是同一个布尔值；
/// - 否则 `bitstream` 长度必须是 `ceil(lengthBits / 8)`，第 `i` 位在
///   `bitstream[i >> 3] >> (i % 8) & 1`。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Availability {
    /// 位流的总位数。
    pub length_bits: usize,
    /// 常量值（Some 时不用看 bitstream）。
    pub constant: Option<bool>,
    /// 位流字节。
    pub bitstream: Vec<u8>,
    /// 值为 1 的个数（若有）。
    pub available_count: Option<usize>,
}

impl Availability {
    /// 常量位流（全 true / 全 false）。
    pub fn constant(value: bool, length_bits: usize) -> Self {
        Self {
            length_bits,
            constant: Some(value),
            bitstream: Vec::new(),
            available_count: Some(if value { length_bits } else { 0 }),
        }
    }

    /// 字节位流：长度必须 == `ceil(length_bits / 8)`，否则 None。
    pub fn from_bytes(length_bits: usize, bitstream: Vec<u8>) -> Option<Self> {
        let expected = length_bits.div_ceil(8);
        if bitstream.len() != expected {
            return None;
        }
        Some(Self {
            length_bits,
            constant: None,
            bitstream,
            available_count: None,
        })
    }

    /// 第 `index` 位是否可用。
    pub fn get(&self, index: usize) -> bool {
        if index >= self.length_bits {
            return false;
        }
        if let Some(c) = self.constant {
            return c;
        }
        let byte = self.bitstream[index >> 3];
        (byte >> (index % 8)) & 1 == 1
    }
}

/// `3DTILES_implicit_tiling` 扩展（tileset 根瓦片上的模板）。
///
/// 对应 Cesium `ImplicitTileset`（191639 行）：`subdivisionScheme` /
/// `subtreeLevels` / `maximumLevel` / `availableLevels` / `subtrees.uri` /
/// `content.uri`。
#[derive(Debug, Clone)]
pub struct ImplicitTiling {
    /// 细分方案（QUADTREE / OCTREE）。
    pub subdivision_scheme: SubdivisionScheme,
    /// 每个子树有几层（`subtreeLevels`）。
    pub subtree_levels: u32,
    /// 最大层级（`maximumLevel`）。
    pub maximum_level: u32,
    /// 可用层级数（`availableLevels`；缺省 `maximumLevel + 1`）。
    pub available_levels: u32,
    /// 子树 URI 模板（`subtrees.uri`，如 `"{level}/{x}/{y}.subtree"`）。
    pub subtree_uri: String,
    /// 内容 URI 模板（`content.uri` 或 `contents[].uri`，可多个）。
    pub content_uris: Vec<String>,
}

impl ImplicitTiling {
    /// 由 JSON 解析（`3DTILES_implicit_tiling` 的 JSON 对象）。
    ///
    /// 对应 Cesium `ImplicitTileset` 构造（191639-191672 行）。
    pub fn from_json(v: &Value) -> Option<Self> {
        let scheme = v
            .get("subdivisionScheme")
            .and_then(|x| x.as_str())
            .and_then(SubdivisionScheme::parse)?;
        let subtree_levels = v.get("subtreeLevels").and_then(|x| x.as_u64())? as u32;
        let maximum_level = v.get("maximumLevel").and_then(|x| x.as_u64())? as u32;
        let available_levels = v
            .get("availableLevels")
            .and_then(|x| x.as_u64())
            .map(|x| x as u32)
            .unwrap_or(maximum_level + 1);
        let subtree_uri = v
            .get("subtrees")
            .and_then(|x| x.get("uri"))
            .and_then(|x| x.as_str())?
            .to_string();

        // content URI 模板：`content` / `contents` / `3DTILES_multiple_contents`
        let mut content_uris = Vec::new();
        if let Some(c) = v
            .get("content")
            .and_then(|x| x.get("uri"))
            .and_then(|x| x.as_str())
        {
            content_uris.push(c.to_string());
        }
        if let Some(arr) = v.get("contents").and_then(|x| x.as_array()) {
            for c in arr {
                if let Some(u) = c.get("uri").and_then(|x| x.as_str()) {
                    content_uris.push(u.to_string());
                }
            }
        }

        Some(Self {
            subdivision_scheme: scheme,
            subtree_levels,
            maximum_level,
            available_levels,
            subtree_uri,
            content_uris,
        })
    }

    /// 这个子树层级是合法的吗（`0 < subtreeLevels <= maximumLevel + 1`）。
    ///
    /// Cesium 没有显式校验，但规范要求：subtreeLevels 不能超过
    /// `maximumLevel + 1`。
    pub fn is_valid(&self) -> bool {
        self.subtree_levels > 0
            && self.subtree_levels <= self.maximum_level + 1
            && self.branching_factor() > 0
    }

    /// 分支因子（4 或 8）。
    pub fn branching_factor(&self) -> usize {
        self.subdivision_scheme.branching_factor()
    }

    /// 子树里的瓦片位数：`(b^subtree_levels - 1) / (b - 1)`。
    ///
    /// 对应 Cesium `parseAvailability`（172288 行）：
    /// `tileAvailabilityBits = (Math.pow(branchingFactor, subtreeLevels) - 1) / (branchingFactor - 1)`。
    pub fn tile_bits(&self) -> u64 {
        let b = self.branching_factor() as u64;
        let mut p = 1u64;
        for _ in 0..self.subtree_levels {
            p = p.saturating_mul(b);
        }
        (p - 1) / (b - 1)
    }

    /// 子树里的子子树位数：`b^subtree_levels`。
    pub fn child_subtree_bits(&self) -> u64 {
        let b = self.branching_factor() as u64;
        let mut p = 1u64;
        for _ in 0..self.subtree_levels {
            p = p.saturating_mul(b);
        }
        p
    }

    /// **URI 模板替换**：`{level}` / `{x}` / `{y}` / `{z}`。
    ///
    /// 对应 Cesium `Resource.prototype.getUrlComponent`（66553 行）：
    /// `url.replace(/{(.*?)}/g, (m, key) => templateValues[key])`。
    pub fn resolve_uri(template: &str, coords: &TileCoords) -> String {
        template
            .replace("{level}", &coords.level.to_string())
            .replace("{x}", &coords.x.to_string())
            .replace("{y}", &coords.y.to_string())
            .replace("{z}", &coords.z.to_string())
    }

    /// 子树 URI（按子树坐标）。
    pub fn subtree_uri_for(&self, coords: &TileCoords) -> String {
        let sub = coords.subtree_coords(self.subtree_levels);
        Self::resolve_uri(&self.subtree_uri, &sub)
    }

    /// 内容 URI（第 `index` 个模板，按瓦片坐标）。
    pub fn content_uri_for(&self, index: usize, coords: &TileCoords) -> Option<String> {
        let t = self.content_uris.get(index)?;
        Some(Self::resolve_uri(t, coords))
    }
}

/// 解析后的一个 subtree（可用性位流 + 字节）。
///
/// 对应 Cesium `ImplicitSubtree`（171761 行）的可用性部分：
/// `tileAvailability` / `contentAvailability` / `childSubtreeAvailability`。
#[derive(Debug, Clone)]
pub struct Subtree {
    /// 瓦片是否有内容/可用（tileAvailability）。
    pub tile_availability: Availability,
    /// 每个 content 的可用性（contentAvailability；1 个或多个）。
    pub content_availability: Vec<Availability>,
    /// 子子树可用性（childSubtreeAvailability）。
    pub child_subtree_availability: Availability,
}

impl Subtree {
    /// 解析 subtree 的 JSON（+ 二进制 buffer）。
    ///
    /// # 结构（3D Tiles 1.1 规范）
    ///
    /// ```json
    /// {
    ///   "buffers": [ { "uri": "a.bin" } ]  // 可选：外部 buffer
    ///   "bufferViews": [ { "buffer": 0, "byteOffset": 0, "byteLength": 8 } ],
    ///   "tileAvailability": { "constant": 1 } | { "bitstream": 0 },
    ///   "contentAvailability": [ { "bitstream": 1 } ],
    ///   "childSubtreeAvailability": { "bufferView": 2 }
    /// }
    /// ```
    ///
    /// `bufferViews` 的字节从 `binary`（subtree 的二进制段）取。
    ///
    /// 返回 None 表示结构不合法（比如位流长度不对）。
    pub fn parse(json: &Value, binary: &[u8], implicit: &ImplicitTiling) -> Option<Self> {
        let tile_bits = implicit.tile_bits() as usize;
        let child_bits = implicit.child_subtree_bits() as usize;

        // `bufferViews` 在**顶层** subtree JSON 里；各自可用性的 JSON
        // （tileAvailability 等）里的 `bitstream` / `bufferView` 是索引。
        let buffer_views = json
            .get("bufferViews")
            .and_then(|x| x.as_array())
            .cloned()
            .unwrap_or_default();

        let get_bytes = |avail: &Value| -> Option<Vec<u8>> {
            let idx = avail
                .get("bitstream")
                .or_else(|| avail.get("bufferView"))
                .and_then(|x| x.as_u64())? as usize;
            let bv = buffer_views.get(idx)?;
            let offset = bv.get("byteOffset").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
            let len = bv.get("byteLength").and_then(|x| x.as_u64())? as usize;
            if offset + len > binary.len() {
                return None;
            }
            Some(binary[offset..offset + len].to_vec())
        };

        let parse_avail = |avail: &Value, length_bits: usize| -> Option<Availability> {
            // constant
            if let Some(c) = avail.get("constant").and_then(|x| x.as_u64()) {
                return Some(Availability::constant(c != 0, length_bits));
            }
            let bytes = get_bytes(avail)?;
            Availability::from_bytes(length_bits, bytes)
        };

        let tile_json = json.get("tileAvailability")?;
        let tile_availability = parse_avail(tile_json, tile_bits)?;

        let content_json = json.get("contentAvailability");
        let content_availability: Vec<Availability> = match content_json {
            Some(Value::Array(arr)) => arr
                .iter()
                .map(|c| parse_avail(c, tile_bits))
                .collect::<Option<Vec<_>>>()?,
            Some(v @ Value::Object(_)) => vec![parse_avail(v, tile_bits)?],
            None => vec![Availability::constant(false, tile_bits)],
            _ => return None,
        };

        let child_json = json
            .get("childSubtreeAvailability")
            .or_else(|| json.get("childSubtree"))?;
        let child_subtree_availability = parse_avail(child_json, child_bits)?;

        Some(Self {
            tile_availability,
            content_availability,
            child_subtree_availability,
        })
    }

    /// 某个瓦片是否有内容（tileAvailability 第 `tile_index` 位）。
    pub fn tile_is_available(&self, tile_index: usize) -> bool {
        self.tile_availability.get(tile_index)
    }

    /// 某个瓦片的第 `content_index` 个 content 是否可用。
    pub fn content_is_available(&self, tile_index: usize, content_index: usize) -> bool {
        self.content_availability
            .get(content_index)
            .map(|a| a.get(tile_index))
            .unwrap_or(false)
    }

    /// 某个子子树是否可用（childSubtreeAvailability 第 `index` 位）。
    pub fn child_subtree_is_available(&self, index: usize) -> bool {
        self.child_subtree_availability.get(index)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Morton 2D**：Cesium `MortonOrder.encode2D(x,y)` = `insert(x) | insert(y)<<1`。
    /// (1,0) → 1，(0,1) → 2，(1,1) → 3。
    #[test]
    fn morton_2d() {
        let base = TileCoords {
            level: 1,
            x: 1,
            y: 0,
            z: 0,
            scheme: SubdivisionScheme::Quadtree,
        };
        assert_eq!(base.morton_index(), 1, "(1,0) → 1");
        let b = TileCoords { x: 0, y: 1, ..base };
        assert_eq!(b.morton_index(), 2, "(0,1) → 2");
        let c = TileCoords { x: 1, y: 1, ..base };
        assert_eq!(c.morton_index(), 3, "(1,1) → 3");
    }

    /// **tile_index**：quadtree level 1 的 4 个子瓦片是 index 1..4。
    /// level 0 → offset 0（根 index 0）；level 1 → offset (4-1)/3 = 1。
    #[test]
    fn tile_index_quadtree() {
        let root = TileCoords::root(SubdivisionScheme::Quadtree);
        assert_eq!(root.level_offset(), 0);
        assert_eq!(root.tile_index(), 0);

        let l1 = TileCoords {
            level: 1,
            x: 1,
            y: 0,
            z: 0,
            scheme: SubdivisionScheme::Quadtree,
        };
        assert_eq!(l1.level_offset(), 1, "(4^1 - 1)/3 = 1");
        // morton(1,0)=1 → tile_index = 1+1 = 2
        assert_eq!(l1.tile_index(), 2);

        let l2 = TileCoords {
            level: 2,
            x: 0,
            y: 0,
            z: 0,
            scheme: SubdivisionScheme::Quadtree,
        };
        assert_eq!(l2.level_offset(), 5, "(4^2-1)/3 = 5");
        assert_eq!(l2.tile_index(), 5, "level2 第 0 个是 5");
    }

    /// **tile_index**：octree level 1 → offset (8-1)/7 = 1；level 2 → (64-1)/7 = 9。
    #[test]
    fn tile_index_octree() {
        let l1 = TileCoords {
            level: 1,
            x: 0,
            y: 0,
            z: 0,
            scheme: SubdivisionScheme::Octree,
        };
        assert_eq!(l1.level_offset(), 1);
        let l2 = TileCoords {
            level: 2,
            x: 0,
            y: 0,
            z: 0,
            scheme: SubdivisionScheme::Octree,
        };
        assert_eq!(l2.level_offset(), 9, "(8^2-1)/7 = 9");
    }

    /// **child**：四叉树 child_index 0..3 → (x*2+0/1, y*2+0/1)。
    /// 父 (0,0) → 子 (0,0)(1,0)(0,1)(1,1)（Cesium: x=2x+ci%2, y=2y+floor(ci/2)%2）。
    #[test]
    fn child_coords() {
        let root = TileCoords::root(SubdivisionScheme::Quadtree);
        let c0 = root.child(0);
        let c1 = root.child(1);
        let c2 = root.child(2);
        let c3 = root.child(3);
        assert_eq!((c0.x, c0.y, c0.level), (0, 0, 1));
        assert_eq!((c1.x, c1.y), (1, 0));
        assert_eq!((c2.x, c2.y), (0, 1));
        assert_eq!((c3.x, c3.y), (1, 1));
    }

    /// **subtree_coords**：level 0..2（subtree_levels=2）→ 子树根 level 0；
    /// level 3 → 子树根 level 2（`level % 2` 的祖先）。
    #[test]
    fn subtree_coords() {
        let c = TileCoords {
            level: 3,
            x: 5,
            y: 7,
            z: 0,
            scheme: SubdivisionScheme::Quadtree,
        };
        let sub = c.subtree_coords(2);
        assert_eq!(sub.level, 2, "level 3 % 2 = 1 → 祖先 level 2");
        assert_eq!(sub.x, 5 >> 1, "x 右移 1 位");
        assert_eq!(sub.y, 7 >> 1);
        assert!(sub.is_subtree_root(2));
    }

    /// **图例模板**：`{level}/{x}/{y}.subtree` 替换。
    #[test]
    fn uri模板替换() {
        let c = TileCoords {
            level: 3,
            x: 5,
            y: 7,
            z: 1,
            scheme: SubdivisionScheme::Octree,
        };
        assert_eq!(
            ImplicitTiling::resolve_uri("{level}/{x}/{y}/{z}.subtree", &c),
            "3/5/7/1.subtree"
        );
    }

    /// **ImplicitTiling 解析**：QUADTREE / subtreeLevels=2 / maximumLevel=5 /
    /// subtrees.uri 模板 / content.uri 模板。
    #[test]
    fn 解析implicit_tiling扩展() {
        let json = serde_json::json!({
            "subdivisionScheme": "QUADTREE",
            "subtreeLevels": 2,
            "maximumLevel": 5,
            "subtrees": { "uri": "{level}/{x}/{y}.subtree" },
            "content": { "uri": "{level}/{x}/{y}.b3dm" }
        });
        let imp = ImplicitTiling::from_json(&json).expect("解析");
        assert_eq!(imp.subdivision_scheme, SubdivisionScheme::Quadtree);
        assert_eq!(imp.subtree_levels, 2);
        assert_eq!(imp.maximum_level, 5);
        assert_eq!(imp.available_levels, 6, "缺省 maximumLevel+1");
        assert_eq!(imp.subtree_uri, "{level}/{x}/{y}.subtree");
        assert_eq!(imp.content_uris, vec!["{level}/{x}/{y}.b3dm"]);
        assert!(imp.is_valid());
        // 位数：quadtree subtreeLevels=2 → (4^2-1)/3 = 5；子子树位 4^2=16
        assert_eq!(imp.tile_bits(), 5);
        assert_eq!(imp.child_subtree_bits(), 16);
    }

    /// **Availability 位流**：字节 `0b1010_0101` 的 bit 0,2,5,7 = 1。
    #[test]
    fn 位流读取() {
        let a = Availability::from_bytes(8, vec![0b1010_0101]).expect("长度 1 字节");
        let bits: Vec<bool> = (0..8).map(|i| a.get(i)).collect();
        assert_eq!(
            bits,
            vec![true, false, true, false, false, true, false, true],
            "bit 0,2,5,7 为 1"
        );
        // 越界 → false
        assert!(!a.get(8));
        // 长度不对 → None
        assert!(
            Availability::from_bytes(16, vec![0]).is_none(),
            "16 位要 2 字节"
        );
        // 常量
        let c = Availability::constant(true, 5);
        assert!(c.get(4));
        assert!(!c.get(5));
    }

    /// **Subtree 解析**：tileAvailability 位流 + contentAvailability + childSubtree。
    #[test]
    fn 解析subtree() {
        // subtree: subtreeLevels=1 (quadtree) → tile bits = 1 (只有根)
        // childSubtree bits = 4
        let json = serde_json::json!({
            "tileAvailability": { "bitstream": 0 },
            "contentAvailability": [ { "bitstream": 1 } ],
            "childSubtreeAvailability": { "bitstream": 2 },
            "bufferViews": [
                { "buffer": 0, "byteOffset": 0, "byteLength": 1 },
                { "buffer": 0, "byteOffset": 1, "byteLength": 1 },
                { "buffer": 0, "byteOffset": 2, "byteLength": 1 }
            ]
        });
        // tile[0]=1, content[0]=1, childSubtree: 0b0101 (bit0,2=1)
        let binary = [0b0000_0001u8, 0b0000_0001, 0b0000_0101];
        let imp = ImplicitTiling {
            subdivision_scheme: SubdivisionScheme::Quadtree,
            subtree_levels: 1,
            maximum_level: 3,
            available_levels: 4,
            subtree_uri: "{level}/{x}/{y}.subtree".into(),
            content_uris: vec!["{level}/{x}/{y}.b3dm".into()],
        };
        let st = Subtree::parse(&json, &binary, &imp).expect("解析子树");
        assert!(st.tile_is_available(0), "根 tile 可用");
        assert!(st.content_is_available(0, 0), "根内容可用");
        assert!(st.child_subtree_is_available(0), "子子树 0 可用");
        assert!(!st.child_subtree_is_available(1), "子子树 1 不可用");
        assert!(st.child_subtree_is_available(2), "子子树 2 可用");
        assert!(!st.child_subtree_is_available(3));
    }

    /// **Subtree 常量**：`constant` 字段（不需要 bufferViews）。
    #[test]
    fn subtree常量可用性() {
        let json = serde_json::json!({
            "tileAvailability": { "constant": 1 },
            "contentAvailability": { "constant": 0 },
            "childSubtreeAvailability": { "constant": 1 }
        });
        let imp = ImplicitTiling {
            subdivision_scheme: SubdivisionScheme::Quadtree,
            subtree_levels: 1,
            maximum_level: 3,
            available_levels: 4,
            subtree_uri: "{level}/{x}/{y}.subtree".into(),
            content_uris: vec![],
        };
        let st = Subtree::parse(&json, &[], &imp).expect("解析");
        assert!(st.tile_is_available(0));
        assert!(!st.content_is_available(0, 0), "content 常量 0 → 不可用");
        assert!(st.child_subtree_is_available(3));
    }
}

// ---------------------------------------------------------------------------
// 派生包围体（Cesium `deriveBoundingVolume`，173160-173380）
// ---------------------------------------------------------------------------

/// 派生一个 implicit 瓦片的**包围体**（Cesium `deriveBoundingVolume`）。
///
/// 根包围体三选一：`box` / `region` / `3DTILES_bounding_volume_S2`，
/// 按 Cesium 的顺序：
/// 1. S2 扩展 → `derive_bounding_volume_s2`
/// 2. `region` → `derive_bounding_region`
/// 3. 否则用 `box` → `derive_bounding_box`
///
/// `z` 是八叉树（有 z 时才做 3D 细分）。
pub fn derive_bounding_volume(
    root: &crate::tileset::BoundingVolume,
    coords: &TileCoords,
) -> Option<crate::tileset::BoundingVolume> {
    // S2 扩展优先（Cesium.js 173177）。
    if let Some(s2) = root.s2_extension() {
        return Some(derive_bounding_volume_s2(&s2, coords));
    }
    if let Some(region) = &root.region {
        let child = derive_bounding_region(region, coords)?;
        return Some(crate::tileset::BoundingVolume {
            region: Some(child),
            ..Default::default()
        });
    }
    if let Some(box_vals) = &root.r#box {
        let child = derive_bounding_box(box_vals, coords)?;
        return Some(crate::tileset::BoundingVolume {
            r#box: Some(child),
            ..Default::default()
        });
    }
    None
}

/// `deriveBoundingBox`（Cesium.js 173259）。
///
/// - `tileScale = 2^-level`
/// - `modelSpaceX = -1 + (2x + 1) * tileScale`（同理 y，八叉树再 z）
/// - `center = rootCenter + rootHalfAxes * modelSpace`
/// - `halfAxes = rootHalfAxes * scaleFactors`，`scaleFactors = (tileScale, tileScale, 1)`
///   （八叉树 z 也是 `tileScale`）
pub fn derive_bounding_box(root_box: &[f64], coords: &TileCoords) -> Option<Vec<f64>> {
    if root_box.len() != 12 {
        return None;
    }
    if coords.level == 0 {
        return Some(root_box.to_vec());
    }
    let tile_scale = 2f64.powi(-(coords.level as i32));
    let model_x = -1.0 + (2.0 * coords.x as f64 + 1.0) * tile_scale;
    let model_y = -1.0 + (2.0 * coords.y as f64 + 1.0) * tile_scale;
    let is_octree = coords.scheme == SubdivisionScheme::Octree;
    let model_z = if is_octree {
        -1.0 + (2.0 * coords.z as f64 + 1.0) * tile_scale
    } else {
        0.0
    };

    let root_center = [root_box[0], root_box[1], root_box[2]];
    // rootHalfAxes 是 3×3 的行主序（列 = 半轴向量：b[3..6] / b[6..9] / b[9..12]）。
    let ax = [root_box[3], root_box[4], root_box[5]];
    let ay = [root_box[6], root_box[7], root_box[8]];
    let az = [root_box[9], root_box[10], root_box[11]];
    let center = [
        root_center[0] + ax[0] * model_x + ay[0] * model_y + az[0] * model_z,
        root_center[1] + ax[1] * model_x + ay[1] * model_y + az[1] * model_z,
        root_center[2] + ax[2] * model_x + ay[2] * model_y + az[2] * model_z,
    ];
    // halfAxes *= (tileScale, tileScale, 1) —— 列向缩放。
    let sx = tile_scale;
    let sy = tile_scale;
    let sz = if is_octree { tile_scale } else { 1.0 };
    let mut out = Vec::with_capacity(12);
    out.extend_from_slice(&center);
    out.extend_from_slice(&[ax[0] * sx, ax[1] * sx, ax[2] * sx]);
    out.extend_from_slice(&[ay[0] * sy, ay[1] * sy, ay[2] * sy]);
    out.extend_from_slice(&[az[0] * sz, az[1] * sz, az[2] * sz]);
    Some(out)
}

/// `deriveBoundingRegion`（Cesium.js 173302）。
///
/// `childWidth = tileScale * (east-west)`，`west = root.west + x * childWidth`，
/// `east = west + childWidth`（y 同理，`north = south + childHeight`）。
/// 八叉树时高度也按 `tileScale` 细分。
pub fn derive_bounding_region(root_region: &[f64], coords: &TileCoords) -> Option<Vec<f64>> {
    if root_region.len() != 6 {
        return None;
    }
    if coords.level == 0 {
        return Some(root_region.to_vec());
    }
    let tile_scale = 2f64.powi(-(coords.level as i32));
    let (west0, south0, east0, north0, min_h, max_h) = (
        root_region[0],
        root_region[1],
        root_region[2],
        root_region[3],
        root_region[4],
        root_region[5],
    );
    let child_width = tile_scale * (east0 - west0);
    let west = west0 + coords.x as f64 * child_width;
    let east = west + child_width;
    let child_height = tile_scale * (north0 - south0);
    let south = south0 + coords.y as f64 * child_height;
    let north = south + child_height;
    let is_octree = coords.scheme == SubdivisionScheme::Octree;
    let (min_height, max_height) = if is_octree {
        let child_thickness = tile_scale * (max_h - min_h);
        let mh = min_h + coords.z as f64 * child_thickness;
        (mh, mh + child_thickness)
    } else {
        (min_h, max_h)
    };
    Some(vec![west, south, east, north, min_height, max_height])
}

/// `deriveBoundingVolumeS2`（Cesium.js 173211）。
///
/// - 层级决定 S2 cell：face 来自父 cellId 的高 3 位；
///   `position = face 为偶数 ? encode2D(level, x, y) : encode2D(level, y, x)`
/// - 八叉树时高度按子索引细分（`childIndex < 4` → 下半，否则上半）
pub fn derive_bounding_volume_s2(
    root_s2: &crate::s2::BoundingVolumeS2,
    coords: &TileCoords,
) -> crate::tileset::BoundingVolume {
    let mut bv = crate::tileset::BoundingVolume {
        extensions: serde_json::json!({
            "3DTILES_bounding_volume_S2": {
                "token": root_s2.token,
                "minimumHeight": root_s2.minimum_height,
                "maximumHeight": root_s2.maximum_height,
            }
        }),
        ..Default::default()
    };
    // 根层级直接用原 token / 高度。
    let cell_id = match crate::s2::cell_id_from_token(&root_s2.token) {
        Some(id) => id,
        None => return bv,
    };
    if coords.level == 0 {
        return bv;
    }
    let face = (cell_id >> 61) as u32;
    let position = if face.is_multiple_of(2) {
        crate::s2::hilbert_encode2d(coords.level, coords.x, coords.y)
    } else {
        crate::s2::hilbert_encode2d(coords.level, coords.y, coords.x)
    };
    let Some(position) = position else { return bv };
    let Some(child_id) = crate::s2::from_face_position_level(face, position, coords.level) else {
        return bv;
    };
    let token = crate::s2::token_from_cell_id(child_id);
    let (min_h, max_h) = if coords.scheme == SubdivisionScheme::Octree {
        let mid = (root_s2.maximum_height + root_s2.minimum_height) / 2.0;
        // Cesium 的 `deriveBoundingVolumeS2` 用 childIndex（0..8，含 x/y/z 最低位）判上下半：
        // `childIndex < 4` ⟺ z 的最低位为 0。这里直接看 `z & 1`。
        if coords.z & 1 == 0 {
            (root_s2.minimum_height, mid)
        } else {
            (mid, root_s2.maximum_height)
        }
    } else {
        (root_s2.minimum_height, root_s2.maximum_height)
    };
    bv.extensions = serde_json::json!({
        "3DTILES_bounding_volume_S2": {
            "token": token,
            "minimumHeight": min_h,
            "maximumHeight": max_h,
        }
    });
    bv
}

/// implicit 瓦片的 geometricError：`root.geometricError / 2^level`。
///
/// 对齐 Cesium `getGeometricError2`（Cesium.js 173012）：
/// `implicitTileset.geometricError / Math.pow(2, implicitCoordinates.level)`。
pub fn geometric_error_for(root_geometric_error: f64, level: u32) -> f64 {
    root_geometric_error / 2f64.powi(level as i32)
}

// ---------------------------------------------------------------------------
// 展开成 Tile 树（读 subtree + 可用性筛选 + 派生包围体）
// ---------------------------------------------------------------------------

/// 读 subtree 的抽象接口：给定子树 URI 返回 `(JSON 文本, binary)`。
///
/// 调用方提供（磁盘、网络、内存……）。`None` = 该子树不存在。
pub type SubtreeLoader<'a> = &'a mut dyn FnMut(&str) -> Option<(String, Vec<u8>)>;

/// 由 implicit tiling 的**根瓦片**展开成完整 `Tile` 树。
///
/// # 对应 Cesium
///
/// - `Implicit3DTileContent`（173019 的 `deriveChildTile`）
/// - `ImplicitSubtree` 的可用性：`tileIsAvailableAtCoordinates` /
///   `contentIsAvailableAtCoordinates` / `childSubtreeIsAvailableAtCoordinates`
/// - 包围体：`deriveBoundingVolume`（本模块上文）
/// - geometricError：`getGeometricError2` = `root.geometricError / 2^level`
///
/// # 参数
///
/// - `root_template`：tileset.json 里的 implicit 根瓦片（boundingVolume /
///   geometricError / refine 的模板）
/// - `implicit`：`root_template.implicit_tiling()`
/// - `load_subtree`：按 URI 读子树，返回 `(JSON 文本, binary)`
///
/// # 规则（对齐 Cesium）
///
/// - 每层的瓦片可用性来自**它所在 subtree** 的 `tileAvailability`
///   （subtree 内索引 = [`TileCoords::subtree_local_tile_index`]）
/// - 父瓦片的最后一层子瓦片落在**新 subtree**：先看父子树的
///   `childSubtreeAvailability`（索引 = [`TileCoords::child_subtree_index`]），
///   可用才 load 新 subtree
/// - 每个瓦片的 content 来自 `contentAvailability`（第 i 个 content）
/// - 包围体：`derive_bounding_volume(&root.bounding_volume, 瓦片坐标)`
/// - `geometricError = root.geometric_error / 2^level`
///
/// 返回 None：根包围体不合法（无 box/region/S2）或根 subtree 读不到/解析失败。
pub fn expand_to_tiles(
    root_template: &crate::tileset::Tile,
    implicit: &ImplicitTiling,
    load_subtree: SubtreeLoader<'_>,
) -> Option<crate::tileset::Tile> {
    let root_coords = TileCoords::root(implicit.subdivision_scheme);
    let root_bv = derive_bounding_volume(&root_template.bounding_volume, &root_coords)?;

    // 找一个 subtree 的 entry：root（level 0）。
    let root_subtree_uri = implicit.subtree_uri_for(&root_coords);
    let (json_text, binary) = load_subtree(&root_subtree_uri)?;
    let json: Value = serde_json::from_str(&json_text).ok()?;
    let root_subtree = Subtree::parse(&json, &binary, implicit)?;

    let mut root = crate::tileset::Tile {
        bounding_volume: root_bv.clone(),
        geometric_error: root_template.geometric_error,
        refine: root_template.refine.clone(),
        ..Default::default()
    };
    if root_subtree.tile_is_available(0) {
        attach_content(&mut root, implicit, &root_coords, &root_subtree, 0);
    }

    let ctx = ExpandCtx {
        root_bv,
        root_geometric_error: root_template.geometric_error,
    };
    expand_node(
        &mut root,
        &root_coords,
        implicit,
        &root_subtree,
        &ctx,
        load_subtree,
    );
    Some(root)
}

/// 给瓦片挂 content（从 contentAvailability 找第一个可用的）。
fn attach_content(
    tile: &mut crate::tileset::Tile,
    implicit: &ImplicitTiling,
    coords: &TileCoords,
    subtree: &Subtree,
    tile_index: usize,
) {
    for i in 0..implicit.content_uris.len() {
        if subtree.content_is_available(tile_index, i) {
            if let Some(uri) = implicit.content_uri_for(i, coords)
                && tile.content.is_none()
            {
                tile.content = Some(crate::tileset::Content {
                    uri: Some(uri),
                    ..Default::default()
                });
            }
            break;
        }
    }
}

/// 展开过程的共享上下文：根包围体 + 根 geometricError（派生用）。
struct ExpandCtx {
    root_bv: crate::tileset::BoundingVolume,
    root_geometric_error: f64,
}

/// 递归展开 `tile` 的子瓦片（Cesium `deriveChildTile` 语义）。
fn expand_node(
    tile: &mut crate::tileset::Tile,
    coords: &TileCoords,
    implicit: &ImplicitTiling,
    subtree: &Subtree,
    ctx: &ExpandCtx,
    load_subtree: SubtreeLoader<'_>,
) {
    // 到最大层级 → 没有子瓦片。
    if coords.level + 1 >= implicit.available_levels {
        return;
    }
    let b = implicit.branching_factor();
    for child_index in 0..b {
        let child = coords.child(child_index as u32);
        // 子瓦片在新 subtree 吗？（(level+1) % subtree_levels == 0）
        let child_is_subtree_root = child.is_subtree_root(implicit.subtree_levels);
        let (child_subtree, child_tile_idx) = if child_is_subtree_root {
            // 看父子树的 childSubtreeAvailability（索引 = 子子树相对父子树的 morton）。
            let child_sub_idx = child.child_subtree_index(implicit.subtree_levels) as usize;
            if !subtree.child_subtree_is_available(child_sub_idx) {
                continue;
            }
            // load 这个子 subtree（URI 用子树根坐标）。
            let uri = implicit.subtree_uri_for(&child);
            let Some((json_text, binary)) = load_subtree(&uri) else {
                continue;
            };
            let Some(json) = serde_json::from_str::<Value>(&json_text).ok() else {
                continue;
            };
            let Some(st) = Subtree::parse(&json, &binary, implicit) else {
                continue;
            };
            // 子树根是子树内的 tile_index 0。
            if !st.tile_is_available(0) {
                continue;
            }
            (st, 0usize)
        } else {
            // 同子树：用相对索引。
            let idx = child.subtree_local_tile_index(implicit.subtree_levels) as usize;
            if !subtree.tile_is_available(idx) {
                continue;
            }
            // 同子树的可用性由当前 subtree 提供（这里 clone 一份开销小）。
            (subtree.clone(), idx)
        };

        // 派生子瓦片的包围体：从**根**模板 derive（Cesium 的 deriveBoundingVolume
        // 拿的是 implicitTileset.boundingVolume = 根），不依赖父瓦片的 bv。
        let child_bv = derive_bounding_volume(&ctx.root_bv, &child).unwrap_or_default();
        let mut child_tile = crate::tileset::Tile {
            bounding_volume: child_bv,
            geometric_error: geometric_error_for(ctx.root_geometric_error, child.level),
            refine: tile.refine.clone(),
            ..Default::default()
        };
        attach_content(
            &mut child_tile,
            implicit,
            &child,
            &child_subtree,
            child_tile_idx,
        );
        expand_node(
            &mut child_tile,
            &child,
            implicit,
            &child_subtree,
            ctx,
            load_subtree,
        );
        tile.children.push(child_tile);
    }
}

#[cfg(test)]
mod expand_tests {
    use super::*;
    use serde_json::json;

    /// **deriveBoundingBox**：level 0 原样；level 1 的 4 个子瓦片中心应在 root 盒的四象限内。
    ///
    /// 用单位盒（中心 0，半轴 x/y/z 各 1）：level1 child (x,y) 的中心 =
    /// (-1 + (2x+1)*0.5, -1 + (2y+1)*0.5, 0) = (x-0.5, y-0.5, 0)。
    /// 半轴缩放 (0.5, 0.5, 1) → 盒宽 1。
    #[test]
    fn 派生box包围体() {
        let root = crate::tileset::BoundingVolume {
            r#box: Some(vec![
                0.0, 0.0, 0.0, // 中心
                1.0, 0.0, 0.0, // ax
                0.0, 1.0, 0.0, // ay
                0.0, 0.0, 1.0, // az
            ]),
            ..Default::default()
        };
        // level 0：不变
        let b0 = derive_bounding_box(
            root.r#box.as_ref().unwrap(),
            &TileCoords::root(SubdivisionScheme::Quadtree),
        )
        .unwrap();
        assert_eq!(b0, root.r#box.as_ref().unwrap().clone());

        // level 1 child (1,0)：中心 (0.5, -0.5, 0)，半轴 (0.5, 0, 0)/(0, 0.5, 0)/(0,0,1)
        let c = TileCoords {
            level: 1,
            x: 1,
            y: 0,
            z: 0,
            scheme: SubdivisionScheme::Quadtree,
        };
        let b1 = derive_bounding_box(root.r#box.as_ref().unwrap(), &c).unwrap();
        // 中心
        assert!((b1[0] - 0.5).abs() < 1e-12, "中心 x = 0.5，实际 {}", b1[0]);
        assert!((b1[1] + 0.5).abs() < 1e-12, "中心 y = -0.5，实际 {}", b1[1]);
        // 半轴：ax 缩 0.5
        assert!((b1[3] - 0.5).abs() < 1e-12);
        assert!((b1[4] - 0.0).abs() < 1e-12);
        // az 不缩
        assert!(
            (b1[11] - 1.0).abs() < 1e-12,
            "八叉树之外 az 不缩放：{}",
            b1[11]
        );
    }

    /// **deriveBoundingRegion**：level 1 的 4 个子区域应平分根区域。
    /// 根 = (0, 0, 1, 1, 0, 100)（四分之一球），level1 (1,0) → west=0.5, east=1, south=0, north=0.5。
    #[test]
    fn 派生region包围体() {
        let root = vec![0.0, 0.0, 1.0, 1.0, 0.0, 100.0];
        let c = TileCoords {
            level: 1,
            x: 1,
            y: 0,
            z: 0,
            scheme: SubdivisionScheme::Quadtree,
        };
        let r = derive_bounding_region(&root, &c).unwrap();
        assert!((r[0] - 0.5).abs() < 1e-12, "west 0.5，实际 {}", r[0]);
        assert!((r[2] - 1.0).abs() < 1e-12, "east 1.0，实际 {}", r[2]);
        assert!((r[1] - 0.0).abs() < 1e-12, "south 0，实际 {}", r[1]);
        assert!((r[3] - 0.5).abs() < 1e-12, "north 0.5，实际 {}", r[3]);
        // 高度不细分（四叉树）：仍是 0..100
        assert_eq!(r[4], 0.0);
        assert_eq!(r[5], 100.0);
    }

    /// **deriveBoundingVolumeS2**：level1 的 4 个子 cell token 应不同（4 个象限）。
    #[test]
    fn 派生s2包围体() {
        let s2 = crate::s2::BoundingVolumeS2::new("89c25", 0.0, 100.0);
        // 4 个子瓦片 level 1
        let mut tokens = std::collections::HashSet::new();
        for ci in 0..4u32 {
            let coords = TileCoords {
                level: 1,
                x: ci % 2,
                y: ci / 2,
                z: 0,
                scheme: SubdivisionScheme::Quadtree,
            };
            let bv = derive_bounding_volume_s2(&s2, &coords);
            let tok = bv.extensions["3DTILES_bounding_volume_S2"]["token"]
                .as_str()
                .unwrap()
                .to_string();
            tokens.insert(tok);
            // 高度保持
            assert_eq!(
                bv.extensions["3DTILES_bounding_volume_S2"]["minimumHeight"],
                json!(0.0)
            );
            assert_eq!(
                bv.extensions["3DTILES_bounding_volume_S2"]["maximumHeight"],
                json!(100.0)
            );
        }
        assert_eq!(tokens.len(), 4, "4 个子瓦片应有 4 个不同 token：{tokens:?}");
    }

    /// **geometricError**：`root / 2^level`。
    #[test]
    fn 派生geometric_error() {
        assert_eq!(geometric_error_for(1000.0, 0), 1000.0);
        assert_eq!(geometric_error_for(1000.0, 1), 500.0);
        assert_eq!(geometric_error_for(1000.0, 2), 250.0);
    }

    /// **subtree_local_tile_index**：subtree_levels=2 时 level1 (1,0) 的相对索引 = 2
    /// （level1 offset 1 + morton(1,0)=1）。level2 (0,0) 的 local_level = 0 → 索引 0。
    #[test]
    fn 子树内索引() {
        let c = TileCoords {
            level: 1,
            x: 1,
            y: 0,
            z: 0,
            scheme: SubdivisionScheme::Quadtree,
        };
        assert_eq!(c.subtree_local_tile_index(2), 2);
        let c2 = TileCoords {
            level: 2,
            x: 0,
            y: 0,
            z: 0,
            scheme: SubdivisionScheme::Quadtree,
        };
        assert_eq!(
            c2.subtree_local_tile_index(2),
            0,
            "level2 是子树根，local=0 → 索引 0"
        );
    }

    /// **child_subtree_index**：level2 的 (x=2,y=0) 相对父子树（level0）的偏移
    /// = (x=2,y=0, level=2) → morton = 4（x 的 bit1 → morton bit 2）。
    #[test]
    fn 子子树索引() {
        let c = TileCoords {
            level: 2,
            x: 2,
            y: 0,
            z: 0,
            scheme: SubdivisionScheme::Quadtree,
        };
        // shift = 2 - 0 = 2，dim = 4；offset x=2%4=2, y=0 → morton(2,0) = 4
        assert_eq!(c.child_subtree_index(2), 4);
        // 跨多层子树（level=4, subtree_levels=2）：parent_level=2，shift=2，dim=4；
        // x=14 → offset x=14%4=2 → morton(2,0)=4。
        // （x=14 的低 2 位是 2；若 shift 多算 1 位 → offset=14%8=6 → 另一个 morton）
        let c4 = TileCoords {
            level: 4,
            x: 14,
            y: 0,
            z: 0,
            scheme: SubdivisionScheme::Quadtree,
        };
        assert_eq!(
            c4.child_subtree_index(2),
            4,
            "level4 x=14 的偏移 morton 应是 4"
        );
    }

    /// **跨子树展开**：level2 的子瓦片落在新子树里（`childSubtreeAvailability`
    /// 控制），新子树里才有 tile。
    ///
    /// 设：QUADTREE, subtreeLevels=2, maximumLevel=2。
    /// - root（level0, (0,0)）子树：tile 5 位全 1；childSubtree 16 位中只置位
    ///   「子子树 (x=0,y=0,level=2)」→ 该子子树相对 root 的 offset morton = 0
    ///   → 位 0 = 1。
    /// - 该子树（level2, (0,0)）：它的 tile 位流 5 位，置位 0（子树根）。
    ///
    /// 期望：level1 的 child0 (0,0) 能展开 level2 子 (level2,(0,0)) 一个；其它 3 个
    /// level1 子没有 level2 子。
    #[test]
    fn 跨子树展开() {
        let root_json = serde_json::json!({
            "boundingVolume": { "box": [0,0,0, 1,0,0, 0,1,0, 0,0,1] },
            "geometricError": 1000.0,
            "extensions": {
                "3DTILES_implicit_tiling": {
                    "subdivisionScheme": "QUADTREE",
                    "subtreeLevels": 2,
                    "maximumLevel": 2,
                    "subtrees": { "uri": "{level}/{x}/{y}.subtree" },
                    "content": { "uri": "{level}/{x}/{y}.b3dm" }
                }
            }
        });
        let root: crate::tileset::Tile = serde_json::from_value(root_json).unwrap();
        let imp = root.implicit_tiling().unwrap();

        // root subtree: tile 5 位全 1, content 5 位全 1, childSubtree 16 位只第 0 位 = 1
        let root_subtree_json = serde_json::json!({
            "tileAvailability": { "bitstream": 0 },
            "contentAvailability": [ { "bitstream": 1 } ],
            "childSubtreeAvailability": { "bitstream": 2 },
            "bufferViews": [
                { "buffer": 0, "byteOffset": 0, "byteLength": 1 },
                { "buffer": 0, "byteOffset": 1, "byteLength": 1 },
                { "buffer": 0, "byteOffset": 2, "byteLength": 2 }
            ]
        });
        let root_binary = vec![0b0001_1111u8, 0b0001_1111u8, 0b0000_0001u8, 0u8];
        // level2 子树（(0,0)）：tile 位只 0 位 = 1（子树根），content 位 0=1,
        // childSubtree 16 位全 0
        let sub2_json = serde_json::json!({
            "tileAvailability": { "bitstream": 0 },
            "contentAvailability": [ { "bitstream": 1 } ],
            "childSubtreeAvailability": { "bitstream": 2 },
            "bufferViews": [
                { "buffer": 0, "byteOffset": 0, "byteLength": 1 },
                { "buffer": 0, "byteOffset": 1, "byteLength": 1 },
                { "buffer": 0, "byteOffset": 2, "byteLength": 2 }
            ]
        });
        let sub2_binary = vec![0b0000_0001u8, 0b0000_0001u8, 0u8, 0u8];

        let mut load = |uri: &str| -> Option<(String, Vec<u8>)> {
            if uri == "0/0/0.subtree" {
                Some((root_subtree_json.to_string(), root_binary.clone()))
            } else if uri == "2/0/0.subtree" {
                Some((sub2_json.to_string(), sub2_binary.clone()))
            } else {
                None
            }
        };
        let tree = expand_to_tiles(&root, &imp, &mut load).expect("展开");
        // level1 有 4 个子
        assert_eq!(tree.children.len(), 4);
        // 只有 child0 有 level2 子（且它有 content）
        assert_eq!(
            tree.children[0].children.len(),
            1,
            "child0 应有 1 个 level2 子（跨子树），实际 {}",
            tree.children[0].children.len()
        );
        assert!(tree.children[0].children[0].content.is_some());
        assert_eq!(
            tree.children[0].children[0]
                .content
                .as_ref()
                .unwrap()
                .uri
                .as_deref(),
            Some("2/0/0.b3dm")
        );
        for (i, child) in tree.children.iter().enumerate().skip(1) {
            assert!(child.children.is_empty(), "child{i} 不应有 level2 子");
        }
    }

    /// **expand_to_tiles 端到端**：完整一个小 implicit tileset。
    ///
    /// - QUADTREE, subtreeLevels=2, maximumLevel=2（availableLevels=3）
    /// - boundingVolume = box（单位盒）
    /// - geometricError = 1000
    /// - content.uri = `{level}/{x}/{y}.b3dm`
    ///
    /// 两个 subtree：
    /// - root（level0, (0,0)）：tile 位：index0(root)=1, index1..4(level1)=全1
    ///   → 5 位 = 0b11111 = 0x1f
    /// - contentAvailability：全 1 → 5 位 0x1f
    /// - childSubtreeAvailability（4 位，level2 的子树）：全 0（不展开 level2）
    #[test]
    fn 展开implicit为瓦片树() {
        let root_json = serde_json::json!({
            "boundingVolume": { "box": [0,0,0, 1,0,0, 0,1,0, 0,0,1] },
            "geometricError": 1000.0,
            "refine": "REPLACE",
            "extensions": {
                "3DTILES_implicit_tiling": {
                    "subdivisionScheme": "QUADTREE",
                    "subtreeLevels": 2,
                    "maximumLevel": 2,
                    "subtrees": { "uri": "{level}/{x}/{y}.subtree" },
                    "content": { "uri": "{level}/{x}/{y}.b3dm" }
                }
            }
        });
        let root: crate::tileset::Tile = serde_json::from_value(root_json).unwrap();
        let imp = root.implicit_tiling().unwrap();

        // 构造 root subtree：tile 5 位全 1、content 5 位全 1、childSubtree 4 位全 0。
        let subtree_json = json!({
            "tileAvailability": { "bitstream": 0 },
            "contentAvailability": [ { "bitstream": 1 } ],
            "childSubtreeAvailability": { "bitstream": 2 },
            "bufferViews": [
                { "buffer": 0, "byteOffset": 0, "byteLength": 1 },
                { "buffer": 0, "byteOffset": 1, "byteLength": 1 },
                { "buffer": 0, "byteOffset": 2, "byteLength": 2 }
            ]
        });
        // tile 5 位全 1、content 5 位全 1（各 1 字节）；childSubtree 16 位（2 字节）全 0。
        let binary = vec![0b0001_1111u8, 0b0001_1111u8, 0b0000_0000u8, 0b0000_0000u8];

        let mut load = |uri: &str| -> Option<(String, Vec<u8>)> {
            if uri == "0/0/0.subtree" {
                Some((subtree_json.to_string(), binary.clone()))
            } else {
                None
            }
        };
        let tree = expand_to_tiles(&root, &imp, &mut load).expect("应展开成功");
        // 根
        assert!(tree.geometric_error == 1000.0);
        assert_eq!(
            tree.content.as_ref().and_then(|c| c.uri.as_deref()),
            Some("0/0/0.b3dm")
        );
        // level1 有 4 个子
        assert_eq!(tree.children.len(), 4, "level1 应有 4 个子瓦片");
        for (i, c) in tree.children.iter().enumerate() {
            assert_eq!(c.geometric_error, 500.0, "level1 geometricError = 1000/2");
            // content uri 模板 {level}/{x}/{y}.b3dm
            let uri = c.content.as_ref().and_then(|x| x.uri.as_deref()).unwrap();
            let expect = format!("1/{}/{}.b3dm", i % 2, i / 2);
            assert_eq!(uri, expect, "content uri 模板替换");
            // level1 的子：childSubtreeAvailability 全 0 → 不展开 level2
            assert!(c.children.is_empty(), "level2 子子树全 0 → 不展开");
        }
    }
}
