# v2 并行开发交接

> `geo-core` 已完成并通过 37 条测试（含变异验证）。
> 其余 crate 可以**并行**开发，因为依赖方向严格单向。
>
> 每个 agent 开工前必读：`AGENTS.md`、`docs/design/v2-architecture.md`、
> `docs/design/v1-lessons.md`、本文档。

---

## 平台目标（重要）

**Windows / macOS / Linux / Web / Android 同步跑通**，不是 Web 优先。

因此：

- 核心 crate（`geo-core` / `geo-tiles` / `geo-layer` / `geo-render`）
  **不许出现 `#[cfg(target_*)]`**。`geo-core` 有一条测试专门扫这个，
  其他 crate 也应照做。
- 平台差异只允许出现在两处：
  1. **输入**：各 app 把 winit / web 事件翻译成 `geo-sdk::InputEvent`
  2. **数据获取**：`geo-layer::DataSource` trait 的不同实现
- 其余逻辑（LOD、调度、材质、着色器）三端共用同一份代码。

---

## 已完成的 `geo-core`（可直接用）

```rust
use geo_core::{Ellipsoid, GeoExtent, Profile, TileKey, XyzRange};

// 椭球
let e = Ellipsoid::WGS84;
let p = e.to_ecef(lon_rad, lat_rad, height_m);
let (lon, lat, h) = e.to_geodetic(p).unwrap();

// 矩形（支持跨 180° 经线）
let ext = GeoExtent::from_degrees(170.0, -10.0, -170.0, 10.0);
assert!(ext.crosses_antimeridian());

// 瓦片
let k = TileKey::new(Profile::Geographic, 6, 105, 47).unwrap();
let ext = k.extent();              // 经纬度矩形
let r   = k.xyz_range(7).unwrap(); // 覆盖的 XYZ 范围（含行号翻转）
let kids = k.children().unwrap();  // 4 个子
```

### 关键约定（务必遵守）

| 约定 | 说明 |
| --- | --- |
| `y` 从**南**往北 | `TileKey.y`、`Profile::tile_extent` 都用这个 |
| XYZ 的 `y` 从**北**往南 | 只在拼 URL 时用，靠 `geo_core::to_xyz_y` 转换 |
| Geographic 根层 `(2,1)` | L6 = 128×64，`x` 上限 `2^(L+1)-1` |
| WebMercator 根层 `(1,1)` | z6 = 64×64，覆盖到 ±85.0511° |
| `GeoExtent` 可跨经线 | `east < west` 表示绕回，`width()` 会正确处理 |

---

## 可并行的 crate

依赖关系（箭头表示"依赖"）：

```
geo-core
   ├──→ geo-tiles  ──→ geo-layer  ──→ geo-source
   └──→ geo-render ──────────────────────┘
                              └──→ geo-sdk
```

### Agent A：`geo-tiles`（LOD 遍历）

**只依赖 `geo-core`，可以立刻开工，不用等任何人。**

职责：给定相机与配置，产出「本帧要画哪些瓦片、要请求哪些瓦片」。

对应 rocky：`TileLayer.h`、VSG 的 visitor 双分派。

对外契约（建议，可调整但要写清理由）：

```rust
pub struct CameraView {
    pub eye_ecef: glam::DVec3,
    pub target_ecef: glam::DVec3,
    pub fov_y: f64,          // 垂直视场角（弧度）
    pub viewport: (u32, u32), // 像素
}

pub struct LodConfig {
    pub profile: Profile,
    pub max_level: u32,
    pub min_level: u32,
    pub max_sse: f64,        // 屏幕空间误差阈值（像素）
    pub max_tiles: usize,    // 细化队列预算
}

/// 必须通过的状态查询（缓存里有没有、在不在飞）。
pub trait TileStatus {
    fn has_data(&self, key: TileKey) -> bool;
}

pub struct FramePlan {
    /// 本帧要画的瓦片，**按深度从深到浅排序**（深层优先）。
    pub visible: Vec<TileKey>,
    /// 本帧新发现、需要请求的瓦片。
    pub requests: Vec<TileKey>,
}

/// **纯函数**：同样的输入必须给同样的输出。
pub fn traverse(view: &CameraView, cfg: &LodConfig, status: &impl TileStatus) -> FramePlan;
```

**必须避开的坑**（见 `v1-lessons.md` 第五节）：

1. 粗层（`level < min_level`）**不进 `visible`**
2. 可见性判断用矩形 3×3 采样，**不能用中心点**
3. 视锥张角用 `atan(瓦片半径/距离)`，**不能用球面角半径**
4. 距离要用**瓦片近点**，不是中心
5. 测试必须用**斜视**相机（垂直俯视测不出问题）

### Agent B：`geo-render`（网格 + 着色器 + GPU 抽象）

**只依赖 `geo-core`，可以立刻开工。**

职责：把 `TileKey` 变成可渲染的东西。

对应 rocky：`vsg/` 目录。

**核心改变（相对 v1）**：

- **每瓦片一张纹理**，不做图集 → 少一层间接
- **Mercator → 等距圆柱的变换放在着色器里**，CPU 零重投影

```wgsl
// 顶点 UV 用等距圆柱的全局 UV（u = (lon+π)/2π, v = (lat+π/2)/π）
// 片元里如果要采样 Mercator 纹理，做：
fn  mercator_v(v: f32) -> f32 {
    // 等距圆柱的 v → 墨卡托的 v
    let lat = (v - 0.5) * 3.14159265;
    return (1.0 - asinh(tan(lat)) / 3.14159265) * 0.5;
}
```

对外契约：

```rust
pub fn build_tile_mesh(key: TileKey, segments: u32) -> Mesh;
pub const EARTH_WGSL: &str = include_str!("shaders/earth.wgsl");
```

**必须避开的坑**（`v1-lessons.md` 第一、二节）：

1. `textureSample` **不能**在提前 `return` 之后 → 用 `textureSampleLevel(.., 0.0)`
2. WGSL uniform 与 Rust 结构体**逐字节对齐**
3. 独立 WGSL 模块**自带** `@group @binding` 声明
4. Reverse-Z：清屏 0.0 + `Greater` + 0..1 深度范围
5. 贴图纹理用 `Rgba8UnormSrgb`

### Agent C：`geo-layer`（Map / Layer / 数据模型）

**依赖 `geo-core` + `geo-tiles`，等 Agent A 的 `TileKey` 用法稳定后开工
（其实 `TileKey` 已在 `geo-core` 里，可以先开工）。**

对应 rocky：`Map.h`、`Layer.h`、`ImageLayer.h`。

```rust
pub struct Map { layers: Vec<Box<dyn Layer>> }

pub trait Layer {
    fn uid(&self) -> u64;
    fn is_open(&self) -> bool;
    fn open(&mut self) -> Result<(), LayerError>;
    fn close(&mut self);
    fn extent(&self) -> GeoExtent;
}

pub trait ImageLayer: Layer {
    /// **只给出「要去拿什么」，不自己发请求。**
    fn request(&self, key: TileKey) -> Option<ImageRequest>;
}

pub struct ImageRequest {
    pub key: TileKey,
    pub url: String,       // 或 file 路径
    pub max_zoom: u32,
}
```

**关键设计**：`request` 只返回「意图」，真正发请求由 `geo-source` 或 app 做。
这样 Web（异步）与原生（可阻塞）能共用同一个 `Layer` 实现。

### Agent D：`geo-source`（数据源）

**依赖 `geo-layer`。** 可以把坐标系换算集中在 `url_template` 里。

```rust
pub struct TmsSource { /* url 模板、zoom 偏移、行号翻转 */ }
impl DataSource for TmsSource { ... }
```

**必须避开的坑**：`v1-lessons.md` 第三节（三层坐标约定写错就是
「错位或缺块且不报错」）。

### Agent E：`geo-sdk`（门面）

**依赖全部。最后开工**，或先写骨架。

---

## 建议的开工顺序

1. **现在就并行**：Agent A（`geo-tiles`）、Agent B（`geo-render`）
   —— 两者都只依赖已完成的 `geo-core`，互不干扰。
2. Agent C（`geo-layer`）也可以在 `TileKey` 稳定后立即开工。
3. Agent D 等 C 的 trait 定下来。
4. Agent E 最后。

---

## 统一的开发纪律

- 每个 crate 带 `#![deny(missing_docs)]`，公开项必须有文档。
- 每条测试写清「守的是什么 bug」，不许写「测试 foo 函数」。
- 断言里的**写死数值必须说明来历**（公式、外部对照点）。
- 新测试做一次**变异验证**（改坏代码 → 确认变红 → 还原）。
- 不引入 `unsafe`（workspace 级 `deny`）。
- 不引入新的重依赖前先想清楚是否真的需要。
