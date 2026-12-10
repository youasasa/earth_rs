# earth_rs

用 Rust + wgpu 重新实现 CesiumJS 的三维地球引擎。目标是一个可在 **Web / Windows / Linux / macOS / Android** 上运行的跨平台地理空间渲染引擎。

对标基线：**CesiumJS 1.146**（commit `b8d3a36`）。

> **项目状态：端到端链路已打通，并已贴上真实卫星影像。** 9 个 crate 全部落地，能离屏渲染出带真实地表纹理的地球，并能打开原生交互窗口（左键拖拽旋转地球、右键调倾角、滚轮缩放、Esc 退出）。**299 个测试通过**，clippy 零警告，fmt 干净，`wasm32-unknown-unknown` 全 workspace 编译通过。
>
> 影像数据来自在线 GIS 服务（Esri World Imagery），由 `tools/fetch_imagery.py` 一次请求获取；没有数据文件时自动回退到程序化离线底图，CI 与无网环境不受影响。
>
> 尚未实现：影像/地形瓦片的**运行时网络流式加载**（当前是一张整幅等距圆柱贴图）、3D Tiles 树遍历、GPU 拾取、Web/Android 运行后端。地球本体仍是程序化经纬网格。

---

## 快速开始

需要 Rust 1.90+。

```bash
cargo test --workspace                        # 299 个测试
cargo run -p earth-viewer                     # 自检（无 GPU 也能跑）
cargo run -p earth-viewer -- render 800 600   # 离屏渲染 → earth_render.ppm
cargo run -p earth-viewer -- render 800 600 0 40   # 指定视线中心经纬度（度）
cargo run -p earth-viewer -- window           # 打开原生交互窗口
cargo run -p earth-viewer -- help             # 全部命令

# 可选：获取真实卫星影像（需要 Pillow 与网络，一次 HTTP 请求）
python tools/fetch_imagery.py                 # → assets/earth_equirect.ppm
```

自检会打印基线锚点、椭球参数、深度约定、精度预算、北京所在瓦片、引擎装配的一帧统计、平台信息与 GPU 能力：

```
对标基线：CesiumJS 1.146
坐标自检（天安门 116.397°E, 39.909°N）
  ECEF = (-2178140.224, 4388411.957, 4070268.479) m
  往返误差 = 1.110e-16（应接近 0）
瓦片坐标自检
  北京所在瓦片：web-mercator/L3/X6/Y4
引擎装配自检（纯 CPU，无需 GPU）
  帧 1 | 1280×720 | 可见 1 / 遍历 2 / 剔除 0 | 命令 1 | 派发请求 0
平台
  当前：windows / 原生窗口：支持
```

`render` 输出 PPM（P6，零额外依赖），任何看图软件都能打开；也可：

```bash
python -c "from PIL import Image;Image.open('earth_render.ppm').save('earth.png')"
```

离屏与窗口**共用同一条渲染链路**（`Engine::update` → `FrameState` → `RenderSession`），区别只是把 Surface 的 `TextureView` 换成离屏纹理。所以 CI 能验证的东西，和用户屏幕上看到的是同一套深度与相机变换。

---

## 交互与视角

| 操作 | 行为 |
|---|---|
| 左键拖拽 | **旋转地球**：移动视线中心的经纬度，看到不同大陆 |
| 右键拖拽 | 调整相机方位 / 俯仰（倾斜视角） |
| 滚轮 | 按倍率缩放 |
| Esc | 退出 |

这里有个很容易写错的地方：拖拽若只改 `heading` / `pitch`，`center` 会永远固定在初始点，再加上画面 up 取北向，地球就只是绕地轴自转——用户会觉得「怎么拖都以北极为中心，看不到别的地方」。正确做法是让 `center` 跟着拖拽走（`OrbitCamera::pan`），相机绕地球移动。

全球视图的相机 `look_at` 目标是**地心**而不是地表 center 点：对准地表点会让球心偏出画面中心约 `a / range`（默认约 15°，相当于四分之一屏宽）。画面上方取 ECEF 地轴，并在视线接近地轴时依次回退到局部东向 / 北向，避免 Gram-Schmidt 退化出 NaN 矩阵。默认俯仰 60°（不是 90°），留足倾斜，北极不会正对画面。

用 `render [W] [H] [lon] [lat]` 可以不开窗口就对比不同视线中心：北京 / 大西洋 / 美洲 / 南半球四个视角看到的大陆完全不同，极地冰盖也会随视角移动；四个视角的球体质心都精确落在画面中心（误差 < 1 像素）。

---

## 影像数据源

`render` / `window` 会自动探测 `assets/earth_equirect.ppm`：

- **有文件** → 加载真实卫星影像并上传为 `Rgba8UnormSrgb` 纹理；
- **无文件 / 文件损坏** → 自动回退 `earth_formats::imagery::procedural_world_map`（离线程序化底图），引擎照常启动，只是观感降级。

### 数据来源

[Esri World Imagery](https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer) 的 `export` 接口，直接请求 EPSG:4326 等距圆柱整幅影像（默认 2048×1024）。公开服务、无需 API key；脚本一次请求拿全图，不批量抓瓦片，并设置可识别的 User-Agent。OSM 瓦片与 NASA GIBS 在本机网络下超时，因此未采用。

> 影像 © Esri, Maxar, Earthstar Geographics 及贡献者。仅用于本地渲染演示，请遵守服务条款并保留署名；派生的影像文件已在 `.gitignore` 中排除，**不随代码分发**。

### 两步后处理

这不是「下载完直接贴」——有两处必须处理，否则画面看起来也像个地球，但大陆全在错的位置：

1. **半幅平移**：球面网格的 `u = lon / 360°`，`u=0` 是本初子午线；标准等距圆柱地图 `x=0` 是 180° 经线。直接贴会让地球整体转 180°。脚本把左右半幅交换，使 `tex(u)` 落在 `lon = u·360°` 的地物上。
2. **极区补白**：World_Imagery 是 Web Mercator 服务，只覆盖到 ±85.0511°，导出的 4326 图上下有黑边；球面网格覆盖到 ±90°。脚本把黑边填成冰盖色，否则两极会出现黑环。

输出选 **P6 PPM**（裸 RGB）是为了让 Rust 侧零依赖自写解析——不引入 `image` / `png` / `jpeg` 解码 crate，与 viewer 输出截图的做法一致。

### 渲染侧

WGSL 新增 `@group(2)` 的 `texture_2d<f32>` + `sampler`。默认绑定一张 **1×1 白纹理**，并用 `textureDimensions` 判定是否启用影像：着色器永远有合法 binding，所有旧调用点与旧测试逐字节不变。有影像时 `albedo = texel.rgb`（不再乘 `base_color`），UV 网格调试线自动关闭；`write_texture` 按 256 字节补齐每行，非对齐宽度也正确（有专门的集成测试用 100 宽覆盖）。

---

## 设计原则

### 结构学 VSG，行为学 Cesium

这是本项目唯一不肯让步的架构约束。

**结构**（场景组织、遍历、命令提交）借鉴 [VSG](https://github.com/vsg-dev/VulkanSceneGraph) 的 Visitor 模式——它把「场景树只存结构」和「遍历逻辑独立成访问者」彻底分开。CesiumJS 是单线程 `Scene.render()` 一把梭，在 WebGPU 下这个结构会卡住。Rust 落地时 `Visitor` 必须带生命周期参数 `Visitor<'a>`，否则剔除结果里的 `&Model` 无法存入访问者。

**行为**（坐标语义、SSE 公式、瓦片剖分、相机 fov 语义）严格对齐 CesiumJS 1.146 源码。已对齐的点包括：WGS84 常量、`getScreenSpaceError` 公式、Geographic 剖分 level 0 为 2×1、WebMercator 为 1×1、瓦片 y 从南向北、60° fov 在宽屏时作用于水平方向。

一句话：**结构是骨架，行为是血肉。**

### 依赖方向单向

```
┌─ 应用 ──┐  apps/earth-viewer
├─ 平台 ──┤  earth-platform    窗口 / Surface / 任务执行器
├─ 门面 ──┤  earth-engine      Engine（CPU） + RenderSession（GPU）
├─ 场景 ──┤  earth-scene       Node + Visitor（Cull / Record）
├─ 渲染 ──┤  earth-renderer    wgpu：设备、管线、命令图、离屏读回
├─ 资源 ──┤  earth-streaming   earth-formats
├─ 数学 ──┤  earth-math
└─ 契约 ──┘  earth-core
```

上层可依赖下层，下层永不回头。`renderer` **不认识 3D Tiles**，只知道 `DrawCommand`；新增一种瓦片格式，渲染层一行都不用改。

`Engine` 是纯 CPU 的，`RenderSession` 才持有 GPU 设备。这个拆分让引擎逻辑可以在无显卡的 CI 里完整测试，也让 Web / 桌面 / Android 只是「不同的 `TextureView` 来源」。

### Crate 分层

| Crate | 职责 | 状态 |
|---|---|---|
| `earth-core` | 基线锚点、坐标约定、精度预算、错误基类型 | ✅ 完成 |
| `earth-math` | WGS84、坐标变换、相机、包围体、相机相对渲染 | ✅ 完成 |
| `earth-formats` | 顶点/网格契约、程序化椭球网格、影像数据（PPM 解析 + 离线底图） | ✅ 部分（GLB / b3dm 待做） |
| `earth-streaming` | 瓦片坐标、SSE 优先级、预算、取消、LRU 缓存、调度器 | ✅ 完成（接线演示） |
| `earth-renderer` | wgpu 设备协商、管线、命令图、纹理采样、真实绘制与读回 | ✅ 完成（拾取待做） |
| `earth-scene` | 场景树、Visitor、视锥剔除、LOD、命令录制 | ✅ 完成 |
| `earth-engine` | 引擎装配、轨道相机、帧状态、影像配置、GPU 会话 | ✅ 完成 |
| `earth-platform` | winit 窗口、Surface 配置、任务执行器 | ✅ 原生桌面 / ⬜ Web·Android |
| `apps/earth-viewer` | 自检 / 离屏出图 / 交互窗口 / 在线影像自动探测 | ✅ 完成 |

---

## 三个核心问题

### 一、精度：为什么必须做相机相对渲染

地球半径 6.4×10⁶ 米，而 GPU 顶点是 f32。f32 尾数 24 位，在 6.4×10⁶ 处的 ULP 约 **0.5 米**。

如果直接把绝对 ECEF 坐标存进顶点缓冲，每个顶点的舍入误差独立，顶点之间会互相"撕开"——地表出现破碎和抖动，相机越近越明显。

解法是把变换拆成线性部分和平移部分，**在 f64 里算完再转 f32**：

```
q_eye = R·A·p  +  R·(O − C)
        ↑线性       ↑平移
```

关键在 `R·(O − C)` 这个减法在 f64 里做。相机与资产的绝对位置都是 10⁶ 量级，但它们的差通常只有几米到几公里，f64 的 52 位尾数让这个差保留毫米级精度；转 f32 上传后 GPU 看到的平移只有几公里，ULP 是微米级。实测地表顶点误差 **< 1 毫米**（相比直接上 f32 的 0.5 米，改善 500 倍），测试在 `earth-math/src/relative.rs`。

### 二、深度：Reverse-Z 与 f32 的上限

采用 Reverse-Z（近平面 → 深度 1.0，远平面 → 0.0），配 WebGPU 的 0..1 深度范围、`CompareFunction::Greater`、清屏深度 `0.0`。**三者必须成套**，写成 1.0 或 `Less` 会让所有几何被深度测试拒掉，画面只剩背景色且不报错。

实测能力边界（`near=0.1m, far=5×10⁷m`）：10 公里处 1 米高差可分辨；100 公里处已到 f32 尾数极限。这是物理上限，若要地月尺度同时保住近景亚米精度，需要分层深度或对数深度。

### 三、流式：父瓦片必须先到

相机一转，一帧内可能冒出上千个瓦片请求。若不约束，浏览器会卡死、显存会炸，更隐蔽的是**请求雪崩**：旧请求还没回来，新视锥又产生一批，用户看到的永远是几十秒前的画面。

`earth-streaming` 用三重上限（内存字节 / 并发数 / 排队长度）+ 两级优先级解决：

- **tier 0（critical）**：祖先链瓦片，无论 SSE 多小都先派发。父瓦片没到，子瓦片画出来也是洞。
- **tier 1**：按 Cesium 的 SSE 公式排序，误差最显眼的先加载。
- `cancel_not_in(可见集)`：相机移动后当场取消上一帧视锥外的请求。
- 按**字节**计容量的 LRU 缓存，淘汰结果同步回预算，两份账本不会漂移。

调度器是纯 CPU 的，不发网络请求、不起线程、不碰 GPU；具体实现由 `earth-platform` 的 `TaskExecutor` 提供。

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
| 瓦片 y | **从南向北**；XYZ 的翻转只在 `TileId::xyz_y` |
| 球面 UV | `u = lon/360°`（`u=0` 是**本初子午线**），`v=0` 北极 / `v=1` 南极 |
| 影像纹理 | `Rgba8UnormSrgb`，行按 256 字节对齐上传 |

### 六个高频错误

都是本项目实际踩过、且不报错的坑：

1. **投影矩阵 `m32` 与 `-1` 不在同一列。** 列主序下 `m32` 在索引 14，`-1` 在索引 11。放反得到 `ndc = -100`、画面全黑。
2. **`P·V` 不是 `V·P`。** 写反得到 `w = 0`、`ndc = inf`，表现为「视锥把一切剔除了」。`Camera::view_projection_matrix()` 已封死顺序。
3. **视锥近平面在 0..1 深度下是 `row2`**，不是 OpenGL 的 `row3 + row2`。
4. **R 不能被乘两次。** `set_camera` 只传投影矩阵 `P`；视图旋转 `R` 在 `RelativeTransform.linear = R·A` 里，平移是 `R·(O−C)`。若相机传 `P·R` 而 object 又传 `R·(O−C)`，平移被旋转两次，几何直接飞出视野——**画面全空且不报任何错**。这是本项目最难查的一个 bug。
5. **拖拽只改 `heading`/`pitch` 会让北极钉在画面上方。** `OrbitCamera.center` 不随拖拽移动时，相机只是绕一个固定地表点公转，加上 up 恒取北向，地球看起来只绕地轴自转，用户会觉得「一直以北极为中心」。拖拽必须移动视线中心（`pan`）。
6. **全球视图 `look_at` 地表点会让球偏出画面中心。** 相机应看向地心；对准地表 center 点时球心偏移约 `a/range`（默认 25% 屏宽），画面像「球被推到左上角」，却完全没有报错。

另外：wgpu 读回的是 **BGRA8 sRGB**，不是 RGBA；`!(x > 0.0)` 形式的判定会放过 NaN，必须正向判定。

---

## 安全性：全项目零 `unsafe`

`Cargo.toml` 里 `[workspace.lints.rust] unsafe_code = "deny"`，所有 crate 用 `[lints] workspace = true` 继承。**写任何一个 `unsafe` 块都会编译失败**，不是「目前恰好没有」。

- GPU 交互全部走 wgpu 的安全封装；数学层用 `glam`，平台层用 `winit`。
- 窗口 Surface 是最容易冒出 `unsafe` 的地方：`Arc<Window>` 交给 `Instance::create_surface`，wgpu 会把这个 `Arc` 存进 `Surface._handle_source`，从而得到 `Surface<'static>`，**无需 `create_surface_unsafe`**。代价是 `RenderContext` 不能做成全局单例——由 `WindowApp` 同时持有窗口与会话，用所有权关系表达生命周期。
- 所有公开接口都是安全的；失败通过 `thiserror` 错误类型显式返回，非有限浮点在进入排序前被拒绝。

已用探针文件验证该 lint 确实拦得住 `unsafe` 块，随后清理。

---

## 平台状态

| 平台 | 状态 |
|---|---|
| Windows / macOS / X11 | ✅ 原生窗口（winit + wgpu） |
| Wayland | ⚠️ 需要 display handle，尚未接入 |
| Web (WASM + WebGPU) | ⬜ 类型检查通过，运行入口待接入（需 wasm-bindgen 与异步 GPU 初始化） |
| Android | ⬜ 待接入 |

`cargo check --workspace --target wasm32-unknown-unknown` 是 CI 的一个 job，保证引擎 / 场景 / 流式 / 渲染的 API 不会意外引入只能原生编译的代码。

---

## 测试与 CI

**299 个测试**：core 11 / math 46 / formats 28 / streaming 73 / renderer 28 + 3 影像集成 + 7 离屏集成 / scene 37 / engine 42 + 1 doctest / platform 23。

真实 GPU 相关的测试用「有设备才跑」的条件跳过（`try_ctx()` 返回 `None` 时打印跳过而不是失败），所以无显卡的 CI 也能绿。集成测试覆盖真实绘制、Reverse-Z 遮挡、读回字节序、引擎端到端出图（断言非背景像素数），以及影像上传前后的画面差异、非 256 对齐宽度、纯色纹理确实参与着色、清除影像后恢复初始帧。

GitHub Actions 四个 job：fmt + clippy（`-D warnings`）、Win/Linux/macOS 三平台测试、wasm32 全 workspace 检查、依赖审计（允许失败但不静默）。

---

## 关于 `.workbuddy/`

仓库里没有 `.workbuddy/` 目录——它是工程内部数据（第三方参考缓存与开发笔记），已在 `.gitignore` 中排除。离屏渲染产物 `earth_render.ppm` / `earth_render.png`、`assets/` 下的第三方影像数据（`.ppm` / `.jpg` / `.png`）同样不入库；后者可用 `python tools/fetch_imagery.py` 随时重新获取。

参考基线缓存在本地 `.workbuddy/reference/`，用 `tools/ref_query.py` 查询：

```bash
python tools/ref_query.py ls cesium packages/engine/Source/Scene
python tools/ref_query.py find cesium Tileset
python tools/ref_query.py fetch cesium packages/engine/Source/Scene/Cesium3DTileset.js
```

---

## 许可证

MIT OR Apache-2.0
