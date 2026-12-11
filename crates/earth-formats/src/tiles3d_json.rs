//! 3D Tiles 的 `tileset.json` 解析（对标 CesiumJS 1.146 `Cesium3DTileset.fromUrl`）。
//!
//! # 边界
//!
//! 只做**结构解析与外接球推导**，不做内容加载：`content.uri` 指向的
//! `.b3dm` / `.glb` / `.pnts` 由后续的格式层处理，本模块只把它们记录成
//! 相对路径字符串。这样解析器能在 CI 里用几十 KB 的 JSON 全量测试，
//! 也不需要网络。
//!
//! # 与 CesiumJS 1.146 对齐的部分
//!
//! - 顶层 `asset.version` 必须是 `0.0` 或 `1.0`，否则
//!   `Cesium3DTileset` 直接 `DeveloperError`（本项目返回
//!   [`FormatError::Malformed`]）。
//! - `geometricError` 缺失时根节点用 `0`、子节点**继承父节点的值**
//!   （`Cesium3DTile._geometricError` 的 `defaultValue(tileJson.geometricError, parent._geometricError)`）。
//! - `refine` 默认 `REPLACE`（3D Tiles 规范 1.0 §3.7）。
//! - `boundingVolume` 三种：`box`（中心 + 3 个半轴向量，共 12 个数）、
//!   `sphere`（4 个数）、`region`（6 个数，角度为弧度）。
//!   三者**必须至少有一个**，否则 Cesium 会报 `boundingVolume` 缺失。
//! - `transform` 是 4×4 列主序矩阵，默认单位阵；子节点继承父节点的
//!   `transform`（`Cesium3DTile.transform` 与父相乘）。
//! - `content.boundingVolume` 可覆盖内容自身的包围体（本项目记录但不参与剔除）。
//! - `children` 为空表示叶子。
//!
//! # 有意不做
//!
//! - `implicitTiling`（3D Tiles 1.1 的隐式细分）：需要 subtree 文件与
//!   Morton 编码，属于另一个量级的特性。
//! - `extensionsRequired` 非空时直接拒绝（`3DTILES_*` 扩展都会改变几何语义，
//!   静默忽略必然画错）。
//! - 外部 tileset 引用（`content.uri` 指向另一个 `tileset.json`）不递归展开。
//!
//! # 为什么要把解析放在 `earth-formats`
//!
//! `earth-streaming::tiles3d` 的遍历是纯数值的，不认识 JSON；
//! 让 format 层产出 `Tileset3D`，遍历层就不需要依赖 serde。这条边界
//! 与「`earth-streaming` 不碰网络/GPU」的既有约定一致。

use earth_streaming::{BoundingVolume, Refine, Tile3D, Tileset3D};
use serde_json::Value;

use crate::FormatError;

/// 3D Tiles 解析结果。
///
/// `Tileset3D` 里的 `content_ready` 全部为 `false`、`content_bytes` 为 0：
/// 解析只描述结构，加载进度由引擎推进。
#[derive(Debug, Clone, PartialEq)]
pub struct TilesetJson {
    /// 转成遍历层使用的树。
    pub tileset: Tileset3D,
    /// 每个节点的 `content.uri`（相对路径），与 `tileset.tiles` 同序。
    pub content_uris: Vec<Option<String>>,
    /// `asset.version` 原样保留。
    pub version: String,
    /// 根节点的 `geometricError`。
    pub root_geometric_error: f64,
    /// 每个节点的**局部** `transform`（相对于父节点），与 `tileset.tiles` 同序。
    ///
    /// 为什么保留局部而不直接存世界矩阵：渲染时需要「节点世界矩阵」去乘
    /// glTF 里的节点变换，而世界矩阵是父链的乘积，只有局部阵才能简单地
    /// 重算；同时保留局部阵也让「改父节点变换」这类操作不会失效。
    pub content_transforms: Vec<Option<[f64; 16]>>,
}

impl TilesetJson {
    /// 有多少个节点带内容。
    pub fn content_count(&self) -> usize {
        self.content_uris.iter().filter(|u| u.is_some()).count()
    }

    /// 树的最大深度（根为 0）。
    pub fn max_depth(&self) -> u32 {
        (0..self.tileset.tiles.len() as u32)
            .map(|i| self.tileset.depth_of(i).unwrap_or(0))
            .max()
            .unwrap_or(0)
    }
}

/// 解析 `tileset.json` 文本。
pub fn parse_tileset_json(text: &str) -> Result<TilesetJson, FormatError> {
    let root: Value = serde_json::from_str(text)
        .map_err(|e| FormatError::Malformed(format!("JSON 语法错误：{e}")))?;

    let asset = root
        .get("asset")
        .ok_or_else(|| FormatError::Malformed("缺少 asset 字段".into()))?;
    let version = asset
        .get("version")
        .and_then(Value::as_str)
        .ok_or_else(|| FormatError::Malformed("缺少 asset.version".into()))?
        .to_owned();
    // Cesium 只接受 0.0 / 1.0；1.1 虽然规范已发布，但 1.1 的特性（隐式细分、
    // 元数据）本项目都没实现，接受后只会静默画错，所以这里一并拒绝。
    match version.as_str() {
        "0.0" | "1.0" => {}
        other => {
            return Err(FormatError::Malformed(format!(
                "不支持的 3D Tiles 版本 {other}（只支持 0.0 / 1.0）"
            )));
        }
    }

    // extensionsRequired 非空即拒绝：静默忽略扩展必然导致几何/材质错。
    if let Some(req) = root.get("extensionsRequired").and_then(Value::as_array)
        && !req.is_empty()
    {
        let names: Vec<&str> = req.iter().filter_map(Value::as_str).collect();
        return Err(FormatError::UnsupportedExtension(names.join(", ")));
    }

    let mut builder = Builder::new();
    let root_tile = root
        .get("root")
        .ok_or_else(|| FormatError::Malformed("缺少 root 字段".into()))?;
    let identity = identity_transform();
    let root_id = builder.walk(root_tile, None, 0.0, identity)?;
    debug_assert_eq!(root_id, 0, "根节点必须是 id 0");

    builder
        .tileset
        .validate()
        .map_err(|e| FormatError::Malformed(e.to_string()))?;
    let root_geometric_error = builder.tileset.tiles[0].geometric_error;
    Ok(TilesetJson {
        tileset: builder.tileset,
        content_uris: builder.content_uris,
        version,
        root_geometric_error,
        content_transforms: builder.transforms,
    })
}

/// 4×4 列主序单位阵。
fn identity_transform() -> [f64; 16] {
    let mut m = [0.0; 16];
    m[0] = 1.0;
    m[5] = 1.0;
    m[10] = 1.0;
    m[15] = 1.0;
    m
}

/// 列主序相乘 `a · b`。
fn mat4_mul(a: [f64; 16], b: [f64; 16]) -> [f64; 16] {
    let mut out = [0.0; 16];
    for col in 0..4 {
        for row in 0..4 {
            let mut sum = 0.0;
            for k in 0..4 {
                sum += a[k * 4 + row] * b[col * 4 + k];
            }
            out[col * 4 + row] = sum;
        }
    }
    out
}

/// 用列主序矩阵变换点（含平移）。
fn transform_point(m: &[f64; 16], p: [f64; 3]) -> [f64; 3] {
    [
        m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12],
        m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13],
        m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14],
    ]
}

/// 用列主序矩阵变换向量（忽略平移）。
fn transform_vector(m: &[f64; 16], v: [f64; 3]) -> [f64; 3] {
    [
        m[0] * v[0] + m[4] * v[1] + m[8] * v[2],
        m[1] * v[0] + m[5] * v[1] + m[9] * v[2],
        m[2] * v[0] + m[6] * v[1] + m[10] * v[2],
    ]
}

struct Builder {
    tileset: Tileset3D,
    content_uris: Vec<Option<String>>,
    /// 每个节点的局部 `transform`；节点没写 `transform` 时为 `None`
    /// （等价于单位阵，但区分「显式单位阵」与「没写」便于诊断）。
    transforms: Vec<Option<[f64; 16]>>,
}

impl Builder {
    /// 一棵空壳树：根节点会被 `walk` 第一次调用时覆盖。
    fn new() -> Self {
        Self {
            tileset: Tileset3D::new(
                BoundingVolume::Sphere {
                    center: [0.0; 3],
                    radius: 1.0,
                },
                0.0,
            ),
            content_uris: vec![None],
            transforms: vec![None],
        }
    }

    fn walk(
        &mut self,
        json: &Value,
        parent: Option<u32>,
        parent_ge: f64,
        parent_transform: [f64; 16],
    ) -> Result<u32, FormatError> {
        let ge = match json.get("geometricError") {
            Some(v) => v
                .as_f64()
                .ok_or_else(|| FormatError::Malformed("geometricError 不是数字".into()))?,
            // 缺失时继承父节点的值（Cesium 的 defaultValue 语义）。
            None => parent_ge,
        };
        if !ge.is_finite() || ge < 0.0 {
            return Err(FormatError::Malformed(format!(
                "geometricError 必须为非负有限数，实际 {ge}"
            )));
        }

        let local_transform = match json.get("transform") {
            Some(v) => parse_transform(v)?,
            None => identity_transform(),
        };
        let world_transform = mat4_mul(parent_transform, local_transform);

        let volume_json = json.get("boundingVolume").ok_or_else(|| {
            FormatError::Malformed("节点缺少 boundingVolume（3D Tiles 规范要求必有）".into())
        })?;
        let volume = parse_bounding_volume(volume_json, &world_transform)?;

        let refine = match json.get("refine").and_then(Value::as_str) {
            Some("ADD") => Refine::Add,
            Some("REPLACE") | None => Refine::Replace,
            Some(other) => {
                return Err(FormatError::Malformed(format!(
                    "未知的 refine 取值 {other}（只支持 ADD / REPLACE）"
                )));
            }
        };

        let content_uri = json
            .get("content")
            .and_then(|c| c.get("uri"))
            .and_then(Value::as_str)
            .map(str::to_owned);

        // 内容字节数未知：3D Tiles 的 `content.byteLength` 在 1.0 里不是必需字段，
        // 这里保持 0 让缓存预算只按「节点数」近似，而不是编造一个数字。
        let id = match parent {
            None => {
                // 根节点：`Builder::new()` 已经为它预留了 `content_uris[0]` 与
                // `transforms[0]` 两个占位，这里**覆盖**而不是再 push——
                // 再 push 会让两个数组比 `tiles` 长，下标整体错位一格，
                // 表现为「根的内容读成 None、叶子的内容读成根的内容」，
                // 而且完全没有任何报错。
                let mut t = Tileset3D::new(volume, ge);
                t.tiles[0].refine = refine;
                t.tiles[0].content_ready = false;
                self.tileset = t;
                self.content_uris[0] = content_uri;
                self.transforms[0] =
                    (local_transform != identity_transform()).then_some(local_transform);
                0
            }
            Some(p) => {
                let id = self
                    .tileset
                    .add_child(p, volume, ge, refine, 0, false)
                    .map_err(|e| FormatError::Malformed(e.to_string()))?;
                self.content_uris.push(content_uri);
                self.transforms
                    .push((local_transform != identity_transform()).then_some(local_transform));
                id
            }
        };

        if let Some(children) = json.get("children").and_then(Value::as_array) {
            for child in children {
                self.walk(child, Some(id), ge, world_transform)?;
            }
        }
        Ok(id)
    }
}

fn parse_transform(v: &Value) -> Result<[f64; 16], FormatError> {
    let arr = v
        .as_array()
        .ok_or_else(|| FormatError::Malformed("transform 不是数组".into()))?;
    if arr.len() != 16 {
        return Err(FormatError::Malformed(format!(
            "transform 必须是 16 个数（4×4 列主序），实际 {} 个",
            arr.len()
        )));
    }
    let mut m = [0.0; 16];
    for (i, item) in arr.iter().enumerate() {
        m[i] = item
            .as_f64()
            .ok_or_else(|| FormatError::Malformed("transform 含非数字元素".into()))?;
        if !m[i].is_finite() {
            return Err(FormatError::Malformed("transform 含非有限数".into()));
        }
    }
    Ok(m)
}

fn numeric_array(v: &Value, name: &str, len: usize) -> Result<Vec<f64>, FormatError> {
    let arr = v
        .as_array()
        .ok_or_else(|| FormatError::Malformed(format!("{name} 不是数组")))?;
    if arr.len() != len {
        return Err(FormatError::Malformed(format!(
            "{name} 必须是 {len} 个数，实际 {} 个",
            arr.len()
        )));
    }
    let mut out = Vec::with_capacity(len);
    for item in arr {
        let x = item
            .as_f64()
            .ok_or_else(|| FormatError::Malformed(format!("{name} 含非数字元素")))?;
        if !x.is_finite() {
            return Err(FormatError::Malformed(format!("{name} 含非有限数")));
        }
        out.push(x);
    }
    Ok(out)
}

fn parse_bounding_volume(v: &Value, transform: &[f64; 16]) -> Result<BoundingVolume, FormatError> {
    if let Some(b) = v.get("box") {
        let a = numeric_array(b, "box", 12)?;
        // 中心与三个半轴都要过 transform；半轴只受线性部分影响。
        let center = transform_point(transform, [a[0], a[1], a[2]]);
        let half_axes = [
            transform_vector(transform, [a[3], a[4], a[5]]),
            transform_vector(transform, [a[6], a[7], a[8]]),
            transform_vector(transform, [a[9], a[10], a[11]]),
        ];
        return Ok(BoundingVolume::Box { center, half_axes });
    }
    if let Some(s) = v.get("sphere") {
        let a = numeric_array(s, "sphere", 4)?;
        let center = transform_point(transform, [a[0], a[1], a[2]]);
        // 半径按线性部分的最大缩放放大，保证变换后仍包住原球。
        let sx = [transform[0], transform[1], transform[2]];
        let sy = [transform[4], transform[5], transform[6]];
        let sz = [transform[8], transform[9], transform[10]];
        let scale = [sx, sy, sz]
            .iter()
            .map(|c| (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt())
            .fold(0.0, f64::max);
        if a[3] <= 0.0 {
            return Err(FormatError::Malformed("sphere 半径必须为正".into()));
        }
        return Ok(BoundingVolume::Sphere {
            center,
            radius: a[3] * scale.max(1e-9),
        });
    }
    if let Some(r) = v.get("region") {
        let a = numeric_array(r, "region", 6)?;
        if a[4] > a[5] {
            return Err(FormatError::Malformed(
                "region 的 minHeight 大于 maxHeight".into(),
            ));
        }
        // region 是经纬度定义的，`transform` 对它的语义是「先转 ECEF 再变换」。
        // 本项目只在变换为单位阵时保证精确；非单位阵时拒绝而不是静默画错。
        if transform != &identity_transform() {
            return Err(FormatError::Malformed(
                "region 包围体与 transform 组合尚未支持".into(),
            ));
        }
        return Ok(BoundingVolume::Region {
            west: a[0],
            south: a[1],
            east: a[2],
            north: a[3],
            min_height: a[4],
            max_height: a[5],
        });
    }
    // 3D Tiles 1.1 允许 `boundingVolume` 为空对象表示「无包围体」，
    // 但那样的节点无法剔除；明确拒绝比静默地什么都画/都不画好。
    Err(FormatError::Malformed(
        "boundingVolume 必须包含 box / sphere / region 之一".into(),
    ))
}

/// 把一个 [`Tileset3D`] 的细化方式与内容大小回填成便于渲染的形状。
///
/// 解析出的树内容都是「未加载、0 字节」；这个函数把 `content_bytes`
/// 换成按深度递减的估计值，让 `cacheBytes` 预算在演示里真的起作用。
pub fn estimate_content_bytes(tileset: &mut Tileset3D, level0_bytes: u64) {
    for i in 0..tileset.tiles.len() {
        let depth = tileset.depth_of(i as u32).unwrap_or(0);
        let bytes = level0_bytes >> depth.min(63);
        let tile: &mut Tile3D = &mut tileset.tiles[i];
        if tile.content_bytes == 0 {
            tile.content_bytes = bytes;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use earth_streaming::TraversalView;

    const MINIMAL: &str = r#"{
      "asset": { "version": "1.0" },
      "geometricError": 500,
      "root": {
        "boundingVolume": { "sphere": [6378137, 0, 0, 100] },
        "geometricError": 500,
        "refine": "ADD",
        "children": [
          {
            "boundingVolume": { "sphere": [6378137, 0, 0, 50] },
            "geometricError": 250,
            "content": { "uri": "a.b3dm" }
          },
          {
            "boundingVolume": { "box": [6378137, 0, 0, 25,0,0, 0,25,0, 0,0,25] },
            "content": { "uri": "b.b3dm" }
          }
        ]
      }
    }"#;

    #[test]
    fn 解析最小tileset() {
        let ts = parse_tileset_json(MINIMAL).unwrap();
        assert_eq!(ts.version, "1.0");
        assert_eq!(ts.tileset.tiles.len(), 3);
        assert_eq!(ts.content_count(), 2);
        assert_eq!(ts.max_depth(), 1);
        assert_eq!(ts.root_geometric_error, 500.0);
        assert_eq!(ts.tileset.tiles[0].refine, Refine::Add);
        // 子节点 refine 缺省应为 REPLACE
        assert_eq!(ts.tileset.tiles[1].refine, Refine::Replace);
        // 子节点 geometricError 缺失时继承父节点
        assert_eq!(ts.tileset.tiles[2].geometric_error, 500.0);
        // 解析结果不应声称内容已加载
        assert!(ts.tileset.tiles.iter().all(|t| !t.content_ready));
        assert_eq!(ts.tileset.tiles[1].content_bytes, 0);
    }

    #[test]
    fn 解析结果可直接喂给遍历层() {
        // MINIMAL 的包围体在 [6378137, 0, 0]，正是 city_overview 的注视点。
        // 内容全部未加载，所以遍历应把根放进请求队列（并临时顶替为选中）。
        let ts = parse_tileset_json(MINIMAL).unwrap();
        let v = TraversalView::city_overview();
        let mut c = earth_streaming::TraversalConfig::cesium_defaults();
        c.dynamic_screen_space_error = false;
        let sel = earth_streaming::select_tiles_3d(&ts.tileset, &v, &c).unwrap();
        assert!(sel.visited > 0, "至少访问根节点");
        // 两个子节点的包围球都在注视点上、半径 25~50 m，SSE 很大必然细化；
        // 根内容未加载 → 根进请求队列，孩子也进请求队列，没有可画的节点。
        assert!(!sel.requested.is_empty(), "未加载节点应进请求队列");
        assert!(
            sel.requested.contains(&0),
            "根内容未加载，必须被请求（否则永远无法出图）：{:?}",
            sel.requested
        );
        assert!(
            sel.selected.is_empty(),
            "全部内容未加载时不该声称有节点可画：{:?}",
            sel.selected
        );
        assert!(
            sel.selected
                .iter()
                .all(|&id| (id as usize) < ts.tileset.tiles.len())
        );
        assert!(
            sel.requested
                .iter()
                .all(|&id| (id as usize) < ts.tileset.tiles.len())
        );
        // 两个集合不相交：同一个节点不可能既「已加载可画」又「待请求」。
        assert!(sel.selected.iter().all(|id| !sel.requested.contains(id)));
    }

    #[test]
    fn 版本必须受支持() {
        for v in ["1.1", "2.0", ""] {
            let text = MINIMAL.replace("\"1.0\"", &format!("\"{v}\""));
            assert!(parse_tileset_json(&text).is_err(), "版本 {v} 应被拒绝");
        }
        let text = MINIMAL.replace("\"1.0\"", "\"0.0\"");
        assert!(parse_tileset_json(&text).is_ok());
    }

    #[test]
    fn 缺少必需字段时给出明确错误() {
        let cases = [
            (r#"{"root":{}}"#, "缺少 asset"),
            (r#"{"asset":{},"root":{}}"#, "缺少 asset.version"),
            (r#"{"asset":{"version":"1.0"}}"#, "缺少 root"),
            (
                r#"{"asset":{"version":"1.0"},"root":{"geometricError":1}}"#,
                "缺少 boundingVolume",
            ),
            (
                r#"{"asset":{"version":"1.0"},"root":{"boundingVolume":{}}}"#,
                "box / sphere / region",
            ),
            (r#"{"asset":{"version":"1.0"},"root":{}"#, "JSON 语法错误"),
        ];
        for (text, needle) in cases {
            let err = parse_tileset_json(text).unwrap_err();
            assert!(
                err.to_string().contains(needle),
                "错误信息应包含「{needle}」，实际：{err}"
            );
        }
    }

    #[test]
    fn 包围体三种形式都支持() {
        let region = r#"{
          "asset": { "version": "1.0" },
          "root": {
            "boundingVolume": { "region": [0.0, -0.1, 0.1, 0.1, 0, 100] },
            "geometricError": 100
          }
        }"#;
        let ts = parse_tileset_json(region).unwrap();
        match ts.tileset.tiles[0].bounding_volume {
            BoundingVolume::Region { west, north, .. } => {
                assert_eq!(west, 0.0);
                assert!((north - 0.1).abs() < 1e-12);
            }
            other => panic!("应为 region，实际 {other:?}"),
        }

        let box_json = r#"{
          "asset": { "version": "1.0" },
          "root": {
            "boundingVolume": { "box": [1,2,3, 4,0,0, 0,5,0, 0,0,6] },
            "geometricError": 100
          }
        }"#;
        let ts = parse_tileset_json(box_json).unwrap();
        match ts.tileset.tiles[0].bounding_volume {
            BoundingVolume::Box { center, half_axes } => {
                assert_eq!(center, [1.0, 2.0, 3.0]);
                assert_eq!(half_axes[1], [0.0, 5.0, 0.0]);
            }
            other => panic!("应为 box，实际 {other:?}"),
        }
    }

    #[test]
    fn 非法包围体被拒绝() {
        let bad = [
            // sphere 半径非正
            r#"[0,0,0,0]"#,
            // box 数量不对
            r#"[0,0,0,1,0,0]"#,
            // region minHeight > maxHeight
            r#"{"region":[0,0,0.1,0.1,100,0]}"#,
        ];
        for b in bad {
            let key = if b.starts_with('{') {
                ""
            } else if b.contains(",0]") {
                "sphere"
            } else {
                "box"
            };
            let volume = if b.starts_with('{') {
                b.to_owned()
            } else if key == "sphere" {
                format!("{{\"sphere\":{b}}}")
            } else {
                format!("{{\"box\":{b}}}")
            };
            let text = format!(
                r#"{{"asset":{{"version":"1.0"}},"root":{{"boundingVolume":{volume},"geometricError":1}}}}"#
            );
            assert!(parse_tileset_json(&text).is_err(), "{b} 应被拒绝");
        }
    }

    #[test]
    fn transform逐级相乘并作用到包围体() {
        // 父节点把物体沿 +X 平移 100，子节点再平移 10 → 子节点中心应在 110。
        let text = r#"{
          "asset": { "version": "1.0" },
          "root": {
            "boundingVolume": { "sphere": [0, 0, 0, 1] },
            "geometricError": 100,
            "transform": [
              1,0,0,0,
              0,1,0,0,
              0,0,1,0,
              100,0,0,1
            ],
            "children": [{
              "boundingVolume": { "sphere": [0, 0, 0, 1] },
              "geometricError": 50,
              "transform": [
                1,0,0,0,
                0,1,0,0,
                0,0,1,0,
                10,0,0,1
              ]
            }]
          }
        }"#;
        let ts = parse_tileset_json(text).unwrap();
        let child = ts.tileset.tiles[1]
            .bounding_volume
            .bounding_sphere(6378137.0)
            .unwrap();
        assert!(
            (child.center[0] - 110.0).abs() < 1e-9,
            "实际 {:?}",
            child.center
        );
    }

    #[test]
    fn 扩展必需时拒绝() {
        let text = r#"{
          "asset": { "version": "1.0" },
          "extensionsRequired": ["3DTILES_draco_point_compression"],
          "root": { "boundingVolume": { "sphere": [0,0,0,1] }, "geometricError": 1 }
        }"#;
        let err = parse_tileset_json(text).unwrap_err();
        assert!(matches!(err, FormatError::UnsupportedExtension(_)), "{err}");
    }

    #[test]
    fn 矩阵乘法与点变换自洽() {
        let m = [
            1.0, 0.0, 0.0, 0.0, // col0
            0.0, 0.0, 1.0, 0.0, // col1
            0.0, -1.0, 0.0, 0.0, // col2
            5.0, 6.0, 7.0, 1.0, // col3
        ];
        // 这是绕 X 轴 -90° 再平移 (5,6,7)
        assert_eq!(transform_point(&m, [0.0; 3]), [5.0, 6.0, 7.0]);
        let p = transform_point(&m, [0.0, 1.0, 0.0]);
        assert!((p[1] - 6.0).abs() < 1e-12 && (p[2] - 8.0).abs() < 1e-12);
        let v = transform_vector(&m, [0.0, 1.0, 0.0]);
        assert!((v[1]).abs() < 1e-12 && (v[2] - 1.0).abs() < 1e-12);
        // 单位阵
        let id = identity_transform();
        assert_eq!(mat4_mul(id, m), m);
        assert_eq!(mat4_mul(m, id), m);
    }

    #[test]
    fn 内容字节估算按深度递减() {
        let mut ts = parse_tileset_json(MINIMAL).unwrap().tileset;
        estimate_content_bytes(&mut ts, 1024);
        assert_eq!(ts.tiles[0].content_bytes, 1024);
        assert_eq!(ts.tiles[1].content_bytes, 512);
    }
}
