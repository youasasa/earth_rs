# 新架构设计（v2）：借鉴 rocky 的分层

> 依据准则 6：**Cesium 定行为，rocky 定架构**。
> 每个模块都标注它对应 rocky 的哪个文件。

---

## 为什么推倒重来

v1 的问题不是某个 bug，是**结构**：

1. `Engine` 一个类型同时装：相机、LOD 遍历、瓦片缓存、影像拼装、重投影、
   纹理上传、图集管理。任何一处出事都要在 2000 行里找。
2. 瓦片用裸 `(level, x, y)` **三元组**，外加一个隐式的「剖分方式」全局约定。
   剖分一变，缓存/请求/渲染三处都要跟着改。
3. **数据与调度混在一起**：`deliver_imagery_xyz` 里既存取缓存、又算 plan、
   又拼 mosaic、又重投影、又投递。这条路径被调用了 583 次/秒。
4. **每张瓦片都要 CPU 重投影**（Mercator → 等距圆柱）。这是性能死结：
   Cesium 不做这件事，它让 GPU 在采样时完成变换。

所以重来不是"重写一遍相同的设计"，而是**换一套职责划分**。

---

## 分层（自下而上）

**平台目标：Windows / macOS / Linux / Web / Android 同步跑通**，不是 Web 优先。

这决定了核心库**必须完全平台无关**：
- 不 import `winit`、不 import `web-sys`、不 import `wgpu`
- 窗口事件 → 抽象为 `InputEvent` 枚举
- GPU → 抽象为 `GpuBackend` trait（wgpu 是一个实现）
- 网络 → 抽象为 `DataSource` trait（原生阻塞 / Web 异步 / 内存）

```
earth-rs/
├── crates/
│   ├── geo-core      纯计算：椭球、TileKey、Profile、GeoExtent、RTC
│   │                 依赖：glam only。**无 IO、无 GPU、无平台**
│   ├── geo-tiles     瓦片体系：LOD 遍历、可见集、缓存状态机
│   │                 依赖：geo-core。**仍无 IO/GPU**
│   ├── geo-layer     数据模型：Map / Layer / ImageLayer / ElevationLayer
│   │                 依赖：geo-core, geo-tiles。**用 Request 描述意图，不自己发请求**
│   ├── geo-source    数据源实现：TMS / 本地文件 / 内存
│   │                 依赖：geo-layer。**平台差异集中在这一层**
│   ├── geo-render    渲染：网格生成、材质、着色器、GPU 抽象
│   │                 依赖：geo-core。**定义 trait，不绑定 wgpu**
│   └── geo-sdk       门面：Engine = Map + Camera + 调度
│                     依赖：上面全部。**唯一的整合点**
├── apps/
│   ├── earth-desktop 原生窗口（winit + wgpu 原生后端）
│   ├── earth-web     wasm（web-sys + wgpu WebGPU 后端）
│   └── earth-android NativeActivity + wgpu Vulkan 后端
└── tools/            对比、回归、诊断脚本
```

### 依赖方向（严格单向，不许反向）

```
geo-core ← geo-tiles ← geo-layer ← geo-sdk
   ↑           ↑           ↑
   └── geo-render ─ geo-source ┘
```

`geo-sdk` 是唯一把上面所有东西拼起来的 crate。**下层绝不 import 上层。**

### 平台差异的收敛点（只有两处）

| 差异 | 抽象 | 实现 |
| --- | --- | --- |
| 窗口与输入 | `InputEvent` 枚举（与平台无关） | 各 app 把 winit/web 事件翻译过来 |
| 数据获取 | `DataSource` trait | 原生阻塞 / Web 异步投递 / 内存 |

**除这两处外，所有逻辑（LOD、调度、材质、着色）必须三端共用同一份代码。**

这条是硬约束：如果某段逻辑需要 `#[cfg(target_arch)]`，说明它放错了层。


---

## 模块契约

### 1. `geo-core` — 纯计算，零依赖（除 glam）

对应 rocky：`TileKey.h`、`Profile.h`、`GeoExtent.h`、`Ellipsoid.h`、`SRS.h`

```rust
/// 剖分方式。rocky 用 Profile 类层次，Rust 用枚举 + 方法。
pub enum Profile {
    Geographic,      // 等距圆柱，(2n, n)
    WebMercator,     // (n, n)
    /// 自定义：经度范围 + 起止层级，派生剖分用
    Custom { west, south, east, north, max_level },
}

/// 完整可比较的瓦片键。**不是裸三元组**。
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TileKey {
    pub level: u32,
    pub x: u32,
    pub y: u32,
    pub profile: Profile,
}
```

**要点**：
- `TileKey` 自带 `profile`，所以缓存/哈希/比较天然区分剖分方式。
  v1 的 `(level,x,y)` 在混用剖分时会串。
- `GeoExtent` 支持**跨 180° 经线**（`west > east` 表示绕回）。
  v1 用 `west < east` 硬约束，直接放弃了跨经线矩形。

### 2. `geo-tiles` — LOD 遍历

对应 rocky：`TileLayer.h` + VSG 的 visitor 双分派

```rust
/// 遍历产出的「本帧瓦片集」，不可变快照。
pub struct FrameTiles {
    pub visible: Vec<VisibleTile>,   // 按优先级排序
    pub loading: Vec<TileKey>,       // 需要请求的
}

pub struct VisibleTile {
    pub key: TileKey,
    pub sse: f64,
    /// 相机到瓦片近点的距离（不是中心点！）
    pub distance: f64,
}

pub fn traverse(camera: &Camera, config: &LodConfig, cache: &TileStatus) -> FrameTiles;
```

**要点**：`traverse` 是**纯函数**（除 `TileStatus` 这个只读输入）。
v1 的 LOD 和缓存判断缠在一起，测不了。

### 3. `geo-layer` — 数据模型

对应 rocky：`Map.h`、`Layer.h`、`ImageLayer.h`、`ElevationLayer.h`

```rust
pub struct Map {
    layers: Vec<Box<dyn Layer>>,
}

pub trait Layer {
    fn uid(&self) -> Uid;
    fn status(&self) -> &Status;
    fn open(&mut self, io: &IOOptions) -> Result<()>;
    fn close(&mut self);
    fn is_open(&self) -> bool;
    fn extent(&self) -> GeoExtent;
    /// 这个图层在某一层是否要参与渲染
    fn is_visible_at(&self, level: u32) -> bool;
}

pub trait ImageLayer: Layer {
    /// **只返回原始图片字节与它的 TileKey**，不做任何重投影。
    fn request(&mut self, key: TileKey) -> Option<ImageRequest>;
}
```

**这是最关键的一处**：`ImageLayer::request` 返回原始字节，
**重投影交给渲染层的 GPU 做**（Cesium 的做法）。v1 在 CPU 做重投影，
是帧率崩溃的根源。

### 4. `geo-render` — 渲染

对应 rocky：`vsg/` 目录、`Geometry.cpp`

```rust
/// 网格生成：只产出几何，不碰数据。
pub fn build_tile_mesh(key: TileKey, profile: &Profile) -> Mesh;

/// GPU 侧的瓦片纹理（每瓦片一张，不是图集）
pub struct TileTexture { /* ... */ }

/// **Mercator → 等距圆柱在着色器里完成**。
pub const EARTH_WGSL: &str = include_str!("shaders/earth.wgsl");
```

**核心改变**：
- **每瓦片一张纹理**（或用纹理数组），不做图集拼装 → 少一层间接。
- 顶点 UV 用**等距圆柱全局 UV**，片元里把 `v_mercator` 换成
  `asinh(tan(lat))` 的逆变换。**CPU 零重投影。**

### 5. `geo-sdk` — 门面

对应 rocky：`Context.h`、`rocky.h`

```rust
pub struct Engine {
    map: Map,
    camera: Camera,
    tiles: TileSystem,      // geo-tiles 的持有者
    renderer: Renderer,
}

impl Engine {
    pub fn update(&mut self, dt: f64) -> FrameState {
        // 顺序固定：①取帧瓦片集 ②发请求 ③上传已到的 ④提交渲染
    }
}
```

---

## 相对 v1 的取舍

| 项目 | v1 | v2 | 理由 |
| --- | --- | --- | --- |
| 瓦片键 | `(u32,u32,u32)` | `TileKey{level,x,y,profile}` | rocky |
| 影像缓存 | 图集 + mosaic | 每瓦片独立纹理 | Cesium |
| Mercator 变换 | CPU 逐像素重投影 | GPU 着色器 | Cesium（性能） |
| LOD | 混在 Engine | 纯函数 `traverse` | rocky + 可测 |
| 数据/调度 | 混在 Engine | Map / TileSystem 分离 | rocky |

**保留**：已有的正确结论（Reverse-Z、RTC 相机、WebGPU 严格性等），
这些是踩出来的，不重来。

---

## 迁移策略

不一次性删掉 v1。新建 crate，**逐模块搬**，每搬一个就有一组测试。
等 `geo-sdk` 能跑出第一帧画面，再切换 app。
