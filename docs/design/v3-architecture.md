# v3 架构：通用渲染引擎 + GIS 应用

> **任务优先级（用户明确要求）**
>
> 1. **第一任务：全方位跨平台的通用渲染引擎**（对标 VSG）
> 2. **第二任务：基于该引擎的 GIS 系统**（对标 rocky）
>
> 两者是**依赖关系**，不是同一个东西的两部分：
> rocky 的 `vcpkg.json` 里 `vsg` 是一条 dependency，`supports: !(x86|wasm32)`。
> VSG 完全不知道「地理」是什么；rocky 依赖它来实现地理。

---

## 为什么推翻 v2 结构

v2 里我把 `geo-render` 放进了 `geo-*` 家族，结果是：

- `geo-render` 的 API 围绕 `TileKey` / `Profile` 展开 —— **这是 GIS 概念，不该出现在渲染引擎里**
- 想做一个「非地理的 3D 应用」（画一堆盒子、加载 glTF）时，`geo-render` 完全用不了
- 渲染能力（管线、材质、光照、阴影、后处理）没有地方安放

VSG/rocky 的划分是对的：**渲染引擎只认识「场景、节点、几何、材质、相机」**，
GIS 层负责把「瓦片」翻译成这些通用概念。

---

## 新的分层

```
┌─────────────────────────────────────────────────────────┐
│  apps/                      各平台的壳（只做窗口 + 事件翻译）│
│    earth-desktop / earth-web / earth-android             │
└───────────────┬─────────────────────────┬───────────────┘
                │                         │
┌───────────────▼──────────┐  ┌───────────▼───────────────┐
│  gis/（第二任务）          │  │  第一任务：渲染引擎         │
│    geo-core  坐标/瓦片     │  │    render-core   场景图     │
│    geo-layer 图层模型      │  │    render-gpu    GPU 抽象   │
│    geo-tiles LOD          │  │    render-wgpu   wgpu 后端  │
│    geo-source 数据源       │  │    render-ecs    实体组件   │
│    geo-gis    把瓦片翻译   │──│                            │
└───────────────────────────┘  └───────────────────────────┘
             依赖方向：gis → render（单向，render 不认识 gis）
```

### 渲染引擎（第一任务）

目标：**任何 3D 应用都能用**，与地理无关。

| crate | 职责 | 对标 VSG |
| --- | --- | --- |
| `render-core` | 场景图（节点树、变换、可见性）、几何、材质、相机、光照 | `vsg::Node` / `Group` / `StateGroup` |
| `render-gpu` | GPU 抽象 trait（**不绑定 wgpu**），资源句柄、管线描述 | `vsg::Device` / `Pipeline` |
| `render-wgpu` | wgpu 31 的具体实现（三端共用） | — |
| `render-ecs` | ECS：Entity / Component / System | `entt` |

**核心判断标准**：换一个非地理应用（画盒子、glTF 查看器），这些 crate
**一行都不用改**就能用。

### GIS（第二任务）

| crate | 职责 | 状态 |
| --- | --- | --- |
| `geo-core` | 椭球、TileKey、Profile、GeoExtent | ✅ 完成（39 测试） |
| `geo-layer` | Map / Layer / ImageLayer | ✅ 完成（13 测试） |
| `geo-tiles` | LOD 遍历 | ✅ 完成（34 测试） |
| `geo-source` | TMS / 本地文件数据源 | 待做 |
| `geo-gis` | **把瓦片翻译成渲染引擎的 Scene/Node/Material** | 待做 |

原 `geo-render`（网格 + WGSL）拆成两半：
- **纯渲染部分**（网格生成器、着色器框架、管线）→ 移到 `render-core` / `render-gpu`
- **地理特定的 UV 换算**（墨卡托 → 等距圆柱）→ 移到 `geo-gis`

---

## 渲染引擎的最小可用面（MVP）

先做「能画出东西」，不追求完整。

### render-core

```rust
/// 场景图节点。与 VSG `vsg::Node` 对应。
pub struct Node {
    pub transform: Mat4,
    pub visible: bool,
    pub children: Vec<NodeId>,
    pub payload: Option<Payload>,
}

/// 节点上挂的东西。
pub enum Payload {
    Geometry(GeometryId),
    Camera(CameraId),
    Light(LightId),
}

/// 几何：顶点 + 索引 + 材质引用。
pub struct Geometry {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
    pub material: MaterialId,
}

pub struct Scene {
    nodes: Arena<Node>,
    geometries: Arena<Geometry>,
    materials: Arena<Material>,
    cameras: Arena<Camera>,
    lights: Arena<Light>,
}
```

### render-gpu（trait，平台无关）

```rust
pub trait Gpu {
    type Buffer; type Texture; type Pipeline; type BindGroup;
    fn create_buffer(&mut self, desc: &BufferDesc) -> Self::Buffer;
    fn create_texture(&mut self, desc: &TextureDesc) -> Self::Texture;
    fn create_pipeline(&mut self, desc: &PipelineDesc) -> Self::Pipeline;
    fn submit(&mut self, frame: &FrameDesc);
}
```

### render-ecs

对标 `entt`。Rust 里不用 `bevy_ecs` 是因为它依赖太重在 wasm 上不经量。
自己写一个够用的（`unsafe_code = deny` 下也能实现，用 `Vec<Option<T>>` +
索引复用，牺牲一点性能换零 unsafe）。

---

## 迁移计划

1. **新建 `render-core` / `render-gpu` / `render-ecs`** —— 从 `geo-render` 里
   抽出通用部分
2. **改 `geo-render` → `geo-gis`**：只保留「瓦片 → 场景节点」的翻译，
   依赖 `render-core`
3. **不删已完成的 geo-core/layer/tiles** —— 它们是第二任务的地基，测试都有
4. 三端 app 依赖 `render-*` + `geo-gis`

---

## 与 rocky 的对应关系（准则 6）

| rocky / VSG | 本项目 |
| --- | --- |
| `vsg::Node` / `Group` / `StateGroup` | `render-core::Node` |
| `vsg::Geometry` / `VertexIndexData` | `render-core::Geometry` / `Vertex` |
| `vsg::Camera` / `Viewer` | `render-core::Camera` |
| `entt` | `render-ecs` |
| `rocky::Map` / `Layer` | `geo-layer::Map` / `Layer` |
| `rocky::TileKey` / `Profile` | `geo-core::TileKey` / `Profile` |
| `rocky::TileLayer` LOD | `geo-tiles::traverse` |
| `rocky::vsg/` 里的瓦片节点 | `geo-gis` |

---

## 不变的部分

v1/v2 踩出来的**物理与规范事实**照旧适用（见 `v1-lessons.md`）：
Reverse-Z、WebGPU 严格性、RTC、textureSampleLevel、sRGB 纹理等。
它们属于渲染引擎的知识，正好是这次要沉淀进 `render-*` 的内容。
