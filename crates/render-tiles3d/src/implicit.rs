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
