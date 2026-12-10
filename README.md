# earth_rs

用 Rust + wgpu 重新实现 CesiumJS 的三维地球引擎。目标是一个可在 **Web / Windows / Linux / macOS / Android** 上运行的跨平台地理空间渲染引擎。

对标基线：**CesiumJS 1.146**（commit `b8d3a36`）。

> **项目状态：地基阶段。** 坐标数学与相机体系已完成并有测试覆盖；渲染层、格式解码、流式调度尚未实现。当前不能渲染任何画面。

---

## 设计原则

### 结构学 VSG，行为学 Cesium

这是本项目唯一不肯让步的架构约束。

**结构**（场景组织、遍历、命令提交）借鉴 [VSG](https://github.com/vsg-dev/VulkanSceneGraph) 的 Visitor 模式——它把「场景树只存结构」和「遍历逻辑独立成访问者」彻底分开了。CesiumJS 是单线程 `Scene.render()` 一把梭，在 WebGPU 下这个结构会卡住。

**行为**（坐标语义、SSE 公式、瓦片选择、拾取规则）严格对齐 CesiumJS 1.146 的源码行为，用它的 Sandcastle 案例做验收。

一句话：**结构是骨架，行为是血肉。** 结构受 Rust 类型系统约束不能照抄 C++，行为必须逐像素对得上。

### 依赖方向单向

```
platform   engine   scene
    ↓        ↓        ↓
        renderer        ← 只认 DrawCommand，不认识 tileset
            ↓
   streaming  formats
            ↓
          math
            ↓
          core
```

上层可依赖下层，下层永不回头。`renderer` 不知道 3D Tiles 是什么，它只知道顶点缓冲和管线。这样新增一个瓦片格式扩展，渲染层一行都不用改。

---

## Crate 分层

| Crate | 职责 | 状态 |
|---|---|---|
| `earth-core` | 基线锚点、坐标约定、精度预算、错误基类型 | ✅ 完成 |
| `earth-math` | WGS84 椭球、坐标变换、相机、包围体、**相机相对渲染** | ✅ 完成 |
| `earth-formats` | glTF 2.0 / GLB、b3dm / pnts / i3dm、Quantized-Mesh 解码 | ⬜ 待实现 |
| `earth-streaming` | 请求队列、优先级、内存预算、取消与缓存 | ⬜ 待实现 |
| `earth-renderer` | wgpu 设备协商、命令图、管线缓存、上传队列、拾取 | ⬜ 待实现 |
| `earth-scene` | 场景树与 Visitor（Cull / Update / Record） | ⬜ 待实现 |
| `earth-engine` | 地球、地形、影像、图层，对外稳定 API | ⬜ 待实现 |
| `earth-platform` | 窗口、Surface、网络、任务执行器 | ⬜ 待实现 |
| `apps/earth-viewer` | 入口程序 | 🔸 自检模式 |

---

## 两个核心问题

### 一、精度：为什么必须做相机相对渲染

地球半径 6.4×10⁶ 米，而 GPU 顶点是 f32。f32 尾数 24 位，在 6.4×10⁶ 处的 ULP 约 **0.5 米**。

如果直接把绝对 ECEF 坐标存进顶点缓冲，每个顶点的舍入误差是独立的，顶点之间会互相"撕开"——地表出现明显破碎和抖动，相机越近越明显。

解法是把变换拆成线性部分和平移部分，**在 f64 里算完再转 f32**：

```
q_eye = R·A·p  +  R·(O − C)
        ↑线性       ↑平移
```

关键在于 `R·(O − C)` 这个减法在 f64 里做。相机与资产的绝对位置都很大（10⁶ 量级），但它们的差通常只有几米到几公里，f64 的 52 位尾数足以让这个差保留毫米级精度。转 f32 上传后，GPU 看到的平移只有几公里，ULP 是微米级。

实测：地表顶点误差 **< 1 毫米**（相比直接上 f32 的 0.5 米，改善 500 倍）。这条测试在 `crates/earth-math/src/relative.rs`。

### 二、深度：Reverse-Z 与 f32 的上限

采用 Reverse-Z（近平面 → 深度 1.0，远平面 → 0.0），配 WebGPU 的 0..1 深度范围、`CompareFunction::Greater`。

实测能力边界（`near=0.1m, far=5×10⁷m`）：

- 10 公里处：1 米高差**可以**分辨
- 100 公里处：已到 f32 尾数极限，**无法**可靠区分 1 米

这不是缺陷而是物理上限。若要在地月尺度同时保住近景亚米精度，需要分层深度（多 pass 各自 near/far）或对数深度——属于后续优化项。

---

## 快速开始

```bash
# 需要 Rust 1.90+
cargo build

# 跑测试（当前 57 个）
cargo test --workspace

# 运行自检程序
cargo run -p earth-viewer
```

自检程序会打印基线锚点、椭球参数、深度约定、精度预算，并实测一次坐标往返：

```
对标基线：CesiumJS 1.146
基线 commit：b8d3a36fe98a

坐标自检（天安门 116.397°E, 39.909°N）
  ECEF = (-2178140.224, 4388411.957, 4070268.479) m
  往返误差 = 1.110e-16（应接近 0）
```

---

## 坐标约定

所有上层代码必须遵守 `earth-core::conventions`，违反会在此后某个角度、某台设备上表现为难以定位的 bug。

| 项目 | 约定 |
|---|---|
| 世界坐标 | 右手 ECEF，**f64**，单位米 |
| 经纬度 | 内部**弧度**；SDK 提供 degrees 构造器 |
| 长度 | 米 |
| 默认高程 | WGS84 椭球高（正高需显式转换） |
| 视空间 | 右手，**相机前方 -Z** |
| 裁剪深度 | `0..1`（WebGPU，**不是** OpenGL 的 -1..1） |
| 深度比较 | Reverse-Z，清屏 `0.0`，`Greater` |
| 矩阵 | **列主序**，`world = parent × local` |
| GPU 顶点 | f32，**相对资产局部原点** |

### 三个高频错误

写这个项目时踩过，也一定会有人再踩：

1. **投影矩阵 `m32` 与 `-1` 不在同一列。** 列主序下 `m32` 在第 4 列第 3 行（索引 14），`-1` 在第 3 列第 4 行（索引 11）。放反不报错，只是 `ndc = -100`、画面全黑。

2. **`P·V` 不是 `V·P`。** 写反得到 `w = 0`、`ndc = inf`，表现为"视锥把一切都剔除了"。`Camera::view_projection_matrix()` 已把顺序封死。

3. **视锥近平面在 0..1 深度下是 `row2`**，不是 OpenGL 的 `row3 + row2`。用错会得到位于相机后方的平面，所有前方物体都被剔除。

---

## 关于 `.workbuddy/`

仓库里没有 `.workbuddy/` 目录——它是工程内部数据（第三方参考缓存与开发笔记），已在 `.gitignore` 中排除。

参考基线缓存在本地 `.workbuddy/reference/`，用 `tools/ref_query.py` 查询：

```bash
# 列出某目录
python tools/ref_query.py ls cesium packages/engine/Source/Scene

# 搜索文件名
python tools/ref_query.py find cesium Tileset

# 按需拉取单个文件
python tools/ref_query.py fetch cesium packages/engine/Source/Scene/Cesium3DTileset.js
```

这个工具存在的原因：`github.com` 与 `raw.githubusercontent.com` 在部分网络环境下不可达，且 256MB 的源码包容易超时截断。按需拉单文件更可靠。

---

## 许可证

MIT OR Apache-2.0
