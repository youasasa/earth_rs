# earth_rs

用 Rust + wgpu 重新实现 CesiumJS 的三维地球引擎。目标是一个可在 **Web / Windows / Linux / macOS / Android** 上运行的跨平台地理空间渲染引擎。

对标基线：**CesiumJS 1.146**（commit `b8d3a36`）。

> **项目状态：端到端链路已打通，贴上真实卫星影像，实现分块 LOD 四叉树渲染、按瓦片影像图集、按瓦片的在线影像加载与脏 slot 增量上传、完整逐瓦片 `TerrainProvider`（`childTileMask` 上采样 / **水印驱动的水面着色** / 裙边 / 地形夸张）、Cesium 式 GPU ID 拾取 + 椭球射线拾取 + 地形高程拾取，以及 **3D Tiles 树遍历**（包围体 / `ADD`·`REPLACE` 细化 / `skipLevelOfDetail` / 缓存预算与 `tileset.json` 解析）。** 9 个 crate 全部落地，能离屏渲染出带真实地表纹理的地球，并能打开原生交互窗口（左键拖拽旋转地球、右键调倾角、滚轮缩放、Esc 退出）。**801 个测试通过**，clippy 零警告，fmt 干净，`wasm32-unknown-unknown` 全 workspace 编译通过。
>
> 影像有两条来源：① `tools/fetch_imagery.py` 从 Esri World Imagery `export` 一次请求取整幅等距圆柱影像；② `EARTH_ONLINE=1` 走 `tools/fetch_tiles.py` 按瓦片下载 ArcGIS `MapServer/tile` 的 Web Mercator 瓦片，经重投影写入图集。没有数据文件时自动回退到程序化离线底图，CI 与无网环境不受影响。
>
> 分块 LOD 已全链路打通：四叉树 SSE 选择 → 瓦片网格生成/缓存 → 按瓦片影像图集（裁切或在线瓦片） → 流式调度 → 每瓦片一次 draw call → 脏 slot 局部 `write_texture`。用 `EARTH_NO_LOD=1` 切回单网格基线、`EARTH_NO_ATLAS=1` 切回共享整幅贴图，两者都可做 A/B；`bench` 子命令输出同机同口径的性能对照与 Cesium 参数对照表。
>
> 可选地形位移由全局量化高程图驱动，对标 Cesium `HeightmapTerrainData` 的 `heightScale` / `heightOffset` 语义，默认关闭。
>
> 3D Tiles 已支持三类内容：`b3dm` 三角面模型（含 glTF `baseColorTexture` 采样）、`i3dm` 实例化模型、`pnts` 点云（独立的 `PointList` 管线）。**Android 后端已跑通**（Vulkan Surface + 60 fps，实测可显示真实卫星影像，见下文「Android」一节）。地球本体仍是程序化经纬网格；在线瓦片既可由平台层 Python 脚本预取到磁盘（`EARTH_ONLINE=1`），也可由 Rust 原生异步下载（`EARTH_HTTP_FETCH=1`，见下文，**含 HTTPS**）。
>
> 尚未实现（按对标 Cesium 的差距排序）：**相机飞行动画**（无 `flyTo` 缓动，只能拖拽/滚轮）、**太阳位置与昼夜**（有方向光但无时间模型）、**天空盒与星空**、**地形夸张系数**的运行时可调接口。详见「能力清单与本轮缺口」一节。

---

## 快速开始

需要 Rust 1.90+。

```bash
cargo test --workspace                        # 801 个测试
cargo run -p earth-viewer                     # 自检（无 GPU 也能跑）
cargo run -p earth-viewer -- render 800 600   # 离屏渲染 → earth_render.ppm
cargo run -p earth-viewer -- render 800 600 0 40   # 指定视线中心经纬度（度）
cargo run -p earth-viewer -- window           # 打开原生交互窗口
cargo run -p earth-viewer -- bench 60 800 600 # 同机 A/B 性能基准
cargo run -p earth-viewer -- pick 640 360     # 拾取像素 → 瓦片 ID + 经纬度
EARTH_NO_LOD=1 cargo run -p earth-viewer -- render 800 600  # 单网格基线出图
EARTH_NO_ATLAS=1 cargo run -p earth-viewer -- render 800 600  # 共享整幅贴图出图
EARTH_ONLINE=1 cargo run -p earth-viewer -- render 1200 800  # 在线瓦片影像出图
EARTH_ONLINE=1 cargo run -p earth-viewer -- bench 60 800 600 # 在线模式性能基准
EARTH_ONLINE=1 cargo run -p earth-viewer -- window           # 在线模式的交互窗口
EARTH_TERRAIN=1 cargo run -p earth-viewer -- render 1200 800 # 单张全局高程图位移（基线）
EARTH_TERRAIN=1 cargo run -p earth-viewer -- bench 60 800 600 # 全局高程图性能基准
EARTH_TERRAIN_PROVIDER=1 cargo run -p earth-viewer -- render 1200 800 # 逐瓦片 TerrainProvider
EARTH_TERRAIN_PROVIDER=1 cargo run -p earth-viewer -- pick 640 360     # 拾取带真实地形高程
EARTH_TERRAIN_PROVIDER=1 cargo run -p earth-viewer -- bench 60 800 600 # provider 性能基准
EARTH_ZOOM=0.3 cargo run -p earth-viewer -- render 1200 800 116 40  # 拉近视角近景检查
cargo run -p earth-viewer -- help             # 全部命令

# 可选：获取真实卫星影像（需要 Pillow 与网络，一次 HTTP 请求）
python tools/fetch_imagery.py                 # → assets/earth_equirect.ppm

# 可选：按瓦片下载在线影像（需要 Pillow 与网络，TSV 清单 → 并发 6 张 JPEG → P6 PPM）
# 一般由 EARTH_ONLINE=1 的 viewer 自动触发，也可手动跑：
python tools/fetch_tiles.py assets/tiles/_fetch.tsv assets/tiles 12
```

`EARTH_ONLINE=1` 时 viewer 先算一帧可见瓦片，按 Geographic 瓦片的经纬度范围推出所需 Web Mercator 瓦片清单（`assets/tiles/_fetch.tsv`），调用脚本下载到 `assets/tiles/web-mercator/L{z}/X{x}/Y{y}.ppm`，再连续多帧 `Engine::update` 渐次装配到图集。缓存命中时不再联网；脚本单次 HTTP 超时钳在 `[1, 20]` 秒，失败瓦片不致命，引擎保留离线裁切占位影像。

自检会打印基线锚点、椭球参数、深度约定、精度预算、北京所在瓦片、引擎装配的一帧统计、平台信息与 GPU 能力：

```
对标基线：CesiumJS 1.146
坐标自检（天安门 116.397°E, 39.909°N）
  ECEF = (-2178140.224, 4388411.957, 4070268.479) m
  往返误差 = 1.110e-16（应接近 0）
瓦片坐标自检
  北京所在瓦片：web-mercator/L3/X6/Y4
引擎装配自检（纯 CPU，无需 GPU）
  帧 1 | 1280×720 | 可见 1 / 遍历 2 / 剔除 0 | 命令 1 | 派发请求 6 | 瓦片 19 (L2, 绘制 19, 新生成 19) | 在线瓦片 0 / 脏区 0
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

**在线瓦片模式**改为走同一服务的 `MapServer/tile/{z}/{y}/{x}` 端点：本机实测 `export` 端点会超时，而 `tile` 端点稳定返回 200（L2 瓦片约 19 KB / 0.2 s）。这也更贴近 Cesium 的 `UrlTemplateImageryProvider` 行为。注意 ArcGIS 的 `tile` 是**先行后列**（`{z}/{y}/{x}`），与常见 XYZ 模板 `/{z}/{x}/{y}` 相反；模板层用 `{y}` 表示 XYZ 行号（0 在北）、`{southY}` 表示内核行号（0 在南）。

> 影像 © Esri, Maxar, Earthstar Geographics 及贡献者。仅用于本地渲染演示，请遵守服务条款并保留署名；派生的影像文件已在 `.gitignore` 中排除，**不随代码分发**。

### 两步后处理

这不是「下载完直接贴」——有两处必须处理，否则画面看起来也像个地球，但大陆全在错的位置：

1. **半幅平移**：球面网格的 `u = lon / 360°`，`u=0` 是本初子午线；标准等距圆柱地图 `x=0` 是 180° 经线。直接贴会让地球整体转 180°。脚本把左右半幅交换，使 `tex(u)` 落在 `lon = u·360°` 的地物上。
2. **极区补白**：World_Imagery 是 Web Mercator 服务，只覆盖到 ±85.0511°，导出的 4326 图上下有黑边；球面网格覆盖到 ±90°。脚本把黑边填成冰盖色，否则两极会出现黑环。

输出选 **P6 PPM**（裸 RGB）是为了让 Rust 侧零依赖自写解析——不引入 `image` / `png` / `jpeg` 解码 crate，与 viewer 输出截图的做法一致。

### 渲染侧

WGSL 新增 `@group(2)` 的 `texture_2d<f32>` + `sampler`。默认绑定一张 **1×1 白纹理**，并用 `textureDimensions` 判定是否启用影像：着色器永远有合法 binding，所有旧调用点与旧测试逐字节不变。有影像时 `albedo = texel.rgb`（不再乘 `base_color`），UV 网格调试线自动关闭；`write_texture` 按 256 字节补齐每行，非对齐宽度也正确（有专门的集成测试用 100 宽覆盖）。

### 按瓦片在线影像（`EARTH_ONLINE=1`）

整幅贴图只能提供固定分辨率；按瓦片模式让每个 Geographic 瓦片拿到自己的影像。因为服务给的是 Web Mercator 瓦片、而几何用 Geographic 剖分，中间必须做一次重投影：

```
GeoExtent（Geographic 瓦片 bbox）
  → zoom_for_geographic_level(L) = L + 1      Geographic L 跨 360°/2^(L+1)，对应 Mercator z=L+1
  → mercator_tile_range(extent, zoom)         ceil(u·2^z)−1 作上界，避免 u=1 取到越界列
  → TileFetchPlan: [(TileId, URL)]            URL 模板展开，{z}/{y}/{x} 先行后列
  → tools/fetch_tiles.py                      并发 6 张 JPEG → P6 PPM 磁盘缓存
  → Mosaic::new                               多张 Mercator 瓦片拼成连续大图
  → reproject_to_geographic                   逐像素反算经纬度 → lonlat_to_mercator_uv 采样
  → write_tile_image                          写入图集 slot（含 gutter 边缘复制）
```

分工与 Cesium 对齐：`earth-streaming::imagery` 是对标 `ImageryProvider` / `UrlTemplateImageryProvider` 的纯 CPU 层（URL 模板、瓦片范围、Mercator UV），`earth-engine::online_tiles` 做 `Mosaic` 与重投影（对标 `ImageryLayer._reproject` 的 Geographic↔WebMercator 重投影分支），`earth-platform::tiles` 才碰磁盘（`DiskTileCache` / `DiskMosaicTileSource` 实现 `TileDataSource`）。`TileDataSource::load` 只做「缓存齐了没」的查询并返回 `RgbaImage + version`；网络、解码、文件 IO 全在平台层，引擎层不发请求、不起线程。

重投影对超出 `WEB_MERCATOR_MAX_LATITUDE`（±85.0511°）的极区填冰盖色 `POLAR_ICE`，与整幅影像的补白策略一致。`MAX_MOSAIC_TILES = 64` 挡住异常 bbox 导致的巨幅 mosaic；`mosaic` 尺寸不一致时自动 `resample_square`。版本号取「缓存文件 mtime + 首像素指纹」，数据更新后能触发重新装配，静态时保持稳定。

调度器完成链路也升级为真实数据：`scheduler.key_of(id)` 由 `RequestId` 反查 `TileId`，数据源就绪时把 `RgbaImage::to_ppm()` 的字节交给 `scheduler.complete(id, bytes)` 写入 LRU 缓存（P6 PPM 复用自写解析器，零新增 Rust 依赖），未就绪时回退程序化占位数据。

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
| `earth-formats` | 顶点/网格契约、程序化椭球网格、影像数据、影像图集、全局/逐瓦片高程数据与带裙边网格生成 | ✅ 部分（GLB / b3dm 待做） |
| `earth-streaming` | 瓦片坐标、SSE 优先级、预算、取消、LRU 缓存、调度器、影像 URL 模板 | ✅ 完成 |
| `earth-renderer` | wgpu 设备协商、管线、命令图、纹理采样与局部上传、真实绘制、1×1 ID 拾取与读回 | ✅ 完成 |
| `earth-scene` | 场景树、Visitor、视锥剔除、LOD、命令录制 | ✅ 完成 |
| `earth-engine` | 引擎装配、轨道相机、帧状态、影像配置、在线瓦片重投影、逐瓦片 `TerrainProvider`、地形射线拾取、GPU 会话 | ✅ 完成 |
| `earth-platform` | winit 窗口、Surface 配置、任务执行器、瓦片磁盘缓存 | ✅ 原生桌面 / ✅ Web / ✅ Android |
| `apps/earth-viewer` | 自检 / 离屏出图 / 交互窗口 / 在线影像探测与预取 / 性能基准 / 像素拾取 | ✅ 完成 |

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

## 分块 LOD 与四叉树调度

单张整球网格无法做 LOD：细分度写死在 `SphereSegments` 里，靠近时不能只加密眼前那一块。现在改成**每个可见瓦片一段独立网格**，整条链路是：

```
LodView（相机 / SSE / 视口 / 半径）
  → select_tiles()            四叉树 BFS + SSE 细化 + 地平线剔除 + 视锥剔除
  → Vec<TileId>               FrameState.visible_tiles
  → TileMeshCache::ensure_with_imagery  生成/复用/裁剪 Mesh，分配图集 slot 并重映射 UV
  → TileAtlas                    从整幅影像裁切，或在线瓦片重投影后写入 slot（含 gutter）
  → Scheduler                    cancel_not_in → request → tick → complete（真实 PPM 字节）
  → RenderSession::sync_tiles    几何按 generation；影像按 dirty_since 局部 write_texture
  → GlobeRenderer                每瓦片一次 draw_indexed
```

几个关键设计：

- **全局 UV 是起点，WGSL 始终不用改。** 瓦片网格先按 `u = (lon/TAU).rem_euclid(1.0)`、`v = (π/2 − lat)/π` 生成，与整球网格、半幅平移后的等距圆柱影像三者一致；随后按图集 slot 做一次仿射重映射。所有瓦片仍共享同一张纹理与同一组 bind group（`group(0)` 相机 / `group(1)` 物体 / `group(2)` 影像），只切换 vertex/index buffer。
- **逐位无缝。** `generate_tile_mesh` 在 `ix==0 / ix==lon_n / iy==0 / iy==lat_n` 时直接取 `rect.west/east/north/south`，不做插值，相邻瓦片共用边界顶点完全相等。`GeoRect::validate` 直接拒绝跨 0° 经线的矩形，避免 UV 接缝。
- **用 Geographic 而非 WebMercator。** 影像是 EPSG:4326 等距圆柱且覆盖两极，Geographic level 0 是 `2×1`；WebMercator level 0 是 `1×1` 且到不了极区。
- **静态帧零重建。** `TileMeshCache` 只在可见集变化时递增 `generation`，`RenderSession` 比对 generation 决定是否重建 GPU buffer；`sync_tiles` 之外只做 uniform 更新。
- **地平线剔除留余量。** 判据是 `dot(n, eye_dir) > R/|eye| − horizon_margin`。余量太小会把球体轮廓咬出 2–4 px 的凹口——这个 bug 不报错、不花屏，只有像素级 A/B 才看得出来。放宽到 `(angular_radius × 0.5).min(0.32) + 0.02` 后，轮廓半径标准差从 1.21 降到 0.48，与单网格的 IoU 从 0.99552 升到 **0.99846**，「仅单网格有像素」从 590 降到 94。
- **调度器真的接上了可见集与数据源。** 每帧 `cancel_not_in(&visible_set)` 取消视锥外旧请求，`request` 按 SSE 优先级排队，`tick` 取批次；数据到达时 `key_of(id)` 反查瓦片，注入 `TileDataSource` 就把真实影像写进图集、把 PPM 字节 `complete` 进 LRU 缓存以释放并发额度，未注入时回退程序化占位数据。`max_in_flight = 6`，所以在线模式需要连续多帧 `update` 才能渐次收齐（`EARTH_ONLINE=1` 的 `render` 会跑 8 帧装配）。

### 按瓦片影像图集

几何能分级细化之后，影像也要能按瓦片给，否则无论相机多近都只能采样同一张整幅贴图。`earth-formats::atlas` 把「每瓦片一张影像」打包成**一张图集纹理**：

- 默认 32×32 = 1024 个 slot，每 slot 64×64 内容区 + 四周 2px gutter，图集 2176×2176（RGBA 约 18 MB）。`TileLodConfig::validate` 要求 `slot 数 ≥ max_tiles`，避免近景静默丢影像。
- `crop_uv` 从整幅影像按 `UvRect` 双线性裁切缩放，`u` 用 Repeat、`v` 用 ClampToEdge；`write_slot` 把内容写进 slot 并把边缘像素复制到 gutter，线性过滤不会串到隔壁 slot。
- `remap_uv` 把瓦片顶点的全局 UV 反解成局部参数 `t ∈ [0,1]`，再映射到 slot 内容区。`remap_uv` **不幂等**，所以 `TileMeshCache` 记录每个缓存网格实际用的变换，slot 一变就重新生成网格并重映射，而不是在已重映射的 UV 上再叠一次。
- **顺带修掉 0° 经线接缝**：`global_uv` 在 `lon=0` 处从 ~1 跳回 0，`east == 0` 的瓦片最东一列 UV 会与内部不连续，插值绕整幅纹理一圈形成一条窄错位带。图集 UV 由局部参数算，反解 `t` 时对 `u < u0` 的顶点补 1，接缝自然消失。
- 图集尺寸固定，`RenderSession` 调 `GlobeRenderer::update_imagery` **原地写纹理**，不重建 texture / bind group；静态帧零上传。
- 与「共享整幅贴图」的像素级 A/B：轮廓 IoU **0.999319**，球体内部平均差异 **0.659/通道**（p95 仅 4），无黑块、无错位带。GPU 集成测试把 8 个 slot 填成 8 种纯色，验证「每瓦片采样各自 slot」——量化色桶 25，而全部映射到同一 slot 的基线只有 7。

#### 脏 slot 增量上传

在线瓦片会**在可见集不变时陆续到达**，若把帧快照当成「本帧脏区」，连续多帧 `update` 却不渲染就会丢掉中间帧的内容。`TileAtlas` 因此维护写入历史：

- 每次 `blit_slot` / `write_slot_image` 记录 `(generation, slot)`，`dirty_since(since)` 回溯出自上次渲染以来的所有脏 slot 并去重，映射成 `AtlasRegion`（含 gutter 的完整 slot 矩形）；`drain_dirty` 用于单帧即时消费。
- `Engine::atlas_dirty_since` 把该能力暴露给 `RenderSession::sync_tiles`：影像同步**独立于几何同步**，按 `imagery_generation` 回溯；`None`（历史超过 `MAX_DIRTY_HISTORY = 8192` 被截断）时安全降级为整图 `update_imagery`。
- `GlobeRenderer::update_imagery_regions` 对每个 `AtlasRegion` 用 `Origin3d { x, y, z: 0 }` 发局部 `write_texture`，按 256 字节补齐 `bytes_per_row`，越界区域返回 `RenderError::Upload`；WGSL 与 bind group 完全不用改。
- 回收 slot **不递增 generation**，避免小幅相机移动导致整张图集重传；同一 slot 多次写入只产生一个脏区域。

在线瓦片 vs 离线图集基线的像素级 A/B（1200×800）：轮廓 IoU **0.999693**，球体内部平均差异 **0.371/通道**，p50 = 0、p95 = 2.333、p99 = 7.333；very dark inside 两侧均为 0；差异最大的行 `[306, 270, 271]` / 列 `[621, 623, 620]` 分散，无贯穿错位带、无黑 slot。差异主要来自在线瓦片更高分辨率带来的细节与重采样。GPU 集成测试 `局部上传只更新脏slot区域` 把 CPU 侧红→蓝而 GPU 侧保持不变，再用 `dirty_since` 得到的单个 `AtlasRegion` 局部上传，验证整体变蓝且越界区域报错。

`EARTH_NO_LOD=1` 走 `EngineConfig::without_tile_lod()` 回到单网格基线；`EARTH_NO_ATLAS=1` 把 `TileLodConfig.atlas` 置为 `None`，回到「分块网格 + 共享整幅贴图」。两条路径共用同一条 `Engine → RenderSession` 链路，便于回归对比；`EARTH_ONLINE=1` 则把图集内容来源从整幅裁切换成在线瓦片。

---

## 地形高程位移

`EARTH_TERRAIN=1` 打开可选的地形位移。地基是对标 CesiumJS 1.146 `HeightmapTerrainData` 的**量化高程数据层**（`earth-formats::terrain`）：

```text
height = sample(u16) * heightScale + heightOffset     ← 与 Cesium structure 完全一致
```

`Heightmap` 提供双线性采样、格点读取、极值统计与 `procedural()` 程序化高程图；经度方向环绕（`u` 周期）、纬度方向钳制，所以 0° 与 ±180° 不会出现高程不连续带。

**两代实现要说清**：`EARTH_TERRAIN=1` 用的是**单张覆盖全球的高程图**（`Heightmap`，#27 的位移基线），所有瓦片按经纬度查询同一张图——边界天然连续、不需要裙边，但分辨率全局固定。`EARTH_TERRAIN_PROVIDER=1` 才是**完整逐瓦片版本**（#29）：`earth-formats::terrain::HeightmapTerrainData` + `earth-engine::terrain::TerrainProvider`，每个瓦片有自己的高程图、`childTileMask` 上采样链、方形水印与裙边网格。两者共用同一个 `HeightmapStructure` 解码语义与同一个程序化高程波形，因此 A/B 对比时高程尺度一致。

### 为什么不用 `to_cartesian`

这是实现时最容易踩的静默坑。现有整球/瓦片网格用 `(a cosφ cosλ, a cosφ sinλ, b sinφ)` 参数化，φ 是**参数纬度**；`Ellipsoid::to_cartesian` 用**大地纬度**与卯酉圈曲率半径 N。两者在 WGS84 扁率下相差可达数十公里。若地形路径改用 `to_cartesian(Cartographic { height: h })`，即使 `h=0` 也不会与原网格重合，影像、逐位无缝和 A/B 基线会一起偏掉，而且不报任何错。

所以位移走：

```text
p0 = (a cosφ cosλ, a cosφ sinλ, b sinφ)         ← 与无地形路径同一个表达式
n  = normalize(p0.x/a², p0.y/a², p0.z/b²)       ← 椭球面法线
p  = p0 + n · h
```

沿法线抬升在几千米高程上与大地高定义的差别可忽略，且保证 `h=0` **逐位**回到原网格。法线改由位置网格的中心差分 `cross(dP/dt, dP/ds)` 计算（朝外，与索引绕序一致），山脊与海盆会真的参与方向光着色；极区退化三角形差分叉积为 0 时回退解析椭球法线。UV、索引、边界顶点取法全部不变，图集重映射、影像采样与「相邻瓦片逐位无缝」都有单测钉住。

开关放在 `EngineConfig.terrain: Option<Arc<Heightmap>>`，`Engine::new` 据此启用 `TileMeshCache` 的地形路径并清空网格缓存（几何变了必须重建 GPU buffer）；影像图集 generation 不变，所以**开启地形不需要重传纹理**。窗口模式由 `earth-platform` 自己构造 `Engine`，把开关放进配置正是为了那条路径也能生效。`EARTH_NO_LOD=1` 时是单网格基线，没有瓦片网格，地形自然不生效。

与 Cesium 的参数口径对照：

| 参数 | CesiumJS 1.146 | earth_rs |
|---|---|---|
| `structure.heightScale` / `heightOffset` | 默认 `1.0` / `0.0` | `HeightmapStructure`，默认同值；程序化高程用 `2·amp/65535` / `-amp` |
| `buffer` | `Uint16Array`（可配 `stride` / `isBigEndian`） | `Vec<u16>`，字节序交给磁盘层 |
| `childTileMask` | 默认 `15`；清零的位从父瓦片 `upsample` | 独立层 `15` / `max_data_level` 以上 `0` |
| `waterMask` | 方形 `Uint8Array`，255 = 水、0 = 陆、中间值渐变 | 方形 `Vec<u8>`，同语义，随 `upsample` 重采样 |
| `skirtHeight` | `createMesh` 生成裙边消除裂缝 | `provider.skirt_height = 1000 m`，四条边各一圈顶点 |
| `getLevelMaximumGeometricError` | level0 误差按 `2^level` 减半 | 同口径；level0 = `a·2π·quality / (samples·2)` |
| `TerrainProvider` LOD | 逐瓦片拉取 + `getTileDataAvailable` | 全局图基线（无 LOD）/ 逐瓦片 provider（完整版） |
| `hasWaterMask` / `hasVertexNormals` | provider 级标记 | trait 方法，法线由中心差分生成 |

### 完整逐瓦片 `TerrainProvider`（`EARTH_TERRAIN_PROVIDER=1`）

`earth-engine::terrain::TerrainProvider` 对标 Cesium `TerrainProvider.js` 的接口：`tilingScheme`、`hasWaterMask`、`hasVertexNormals`、`max_level`、`getLevelMaximumGeometricError`、`getTileDataAvailable`、`requestTileGeometry`。项目提供两个实现：

- **`ProceduralTerrainProvider`**（默认）：每瓦片 32×32 量化高程图，`max_data_level = 4` 以下生成独立数据（`childTileMask = 15`），更深的层级从最近的独立祖先 `upsample`（`createdByUpsampling = true`、`childTileMask = 0`）。高程由**只依赖全局经纬度的函数**给出，因此相邻瓦片边界格点值天然一致；`getTileDataAvailable` 沿祖先链逐级检查位掩码，与 Cesium 的 availability 链同口径。水印按「海平面以下 500 m 渐变」生成。
- **`EllipsoidTerrainProvider`**：对标 Cesium 同名类，所有瓦片高程恒 0、无水印、无裙边，但仍是逐瓦片数据，用来验证「provider 接线本身不改变画面」。

`requestTileGeometry` 在本项目是**同步纯查询**（程序化生成，无 I/O），Cesium 对应的是返回 Promise 的异步请求；异步调度仍由 `earth-streaming::Scheduler` 负责，但地形数据本身不需要网络。

网格侧 `generate_terrain_tile_mesh` 按瓦片局部 `u = ix/lon_n`、`v = iy/lat_n` 采样自己的高程图（行序北→南、列序西→东，与 Cesium heightmap 逐字一致），沿椭球面法线抬升 `h · height_exaggeration`（对标 `Globe.terrainExaggeration`），并对四条边各复制一圈边界顶点、沿法线下沉 `skirt_height` 米形成裙边。裙边 UV 与法线直接复制边界顶点，所以采样的是同一片影像、不会拉出条纹；渲染管线 `cull_mode: None`，绕序不影响可见性。主体法线用中心差分，极区退化叉积为 0 时回退解析椭球法线。

`EngineConfig.terrain_provider: Option<Arc<dyn TerrainProvider>>` 与 `terrain`（全局图）**互斥**，`validate()` 会拒绝同时启用，也拒绝 provider 的 `max_level` 小于 LOD 的 `max_level`。配置里放开关是为了让窗口模式（`earth-platform` 自己构造 `Engine`）同样生效。因 trait 对象无法按值比较，`EngineConfig` 手写了 `PartialEq`，用 `TerrainProvider::fingerprint` 比较配置指纹。

逐瓦片 provider 与全局高程图的**像素级 A/B 几乎逐像素相同**（全球视图 IoU `0.999998`、内部平均差异 `0.000/通道`；近景 IoU `0.999994`），这不是「没生效」，而是两者刻意共用同一高程函数与量化结构，画面本就应该一致；差异只来自局部 32×32 采样与裙边在球体边缘的遮缝。这个结果正好钉住「完整 provider 没有引入画面回归」，而上采样链、水印、裙边、几何误差口径与**地形高程拾取**都是新增能力。

### 像素级 A/B 与「为什么几乎看不出来」

用 `EARTH_TERRAIN=1` 的程序化高程（256×128，实际解码范围约 `[-2048, 6274] m`）与关闭地形的椭球基线做同机同口径出图：

| 口径 @ 1200×800 | 全球视图（`range=2.4e7`） | 近景（`EARTH_ZOOM=0.3`，`range=7.2e6`） |
|---|---|---|
| 轮廓 IoU | 0.999668 | 0.997420 |
| 内部平均差异 / 通道 | 0.028 | 0.180 |
| p99 / 最大 | 0.667 / 165 | 1.667 / 153 |
| 变亮 / 变暗像素 | 0.1% / 0.1% | 0.3% / 0.2% |

**这个「几乎看不出来」是物理正确的，不是链路没生效。** 8 km 相对 6.4×10⁶ m 半径是 0.12%，全球视图下位移本身是亚像素；地形参与着色靠法线坡度，而程序化高程的波长是数千公里量级，坡度不到 1°，方向光明暗变化自然只有千分之几的像素。拉近后可见集从 `L2/19 片` 变成 `L3/15 片`（与 Cesium SSE 细化一致），差异随之增大约 6 倍，正是「距离越近地形越可见」的趋势。

链路是否真的生效由单测钉住，而不是靠肉眼看图：顶点沿法线位移且高程不超范围、法线为单位向量且朝球外、UV 与索引逐字节不变、相邻瓦片位置与 UV 逐位无缝、极区退化三角形法线有限、零高程图逐位退化为椭球网格、`TileMeshCache` 启用/关闭地形时缓存失效与恢复。目视检查确认无黑块、无瓦片缝、无错位带、无几何撕裂；近景海洋区域的同心条纹是 Esri 影像自带的海底地形纹理，两张图都有，与程序化高程无关。

要看到**明显**地形起伏，下一步需要真实 DEM 数据（更短波长、更真实的山脉坡度）与更近的相机；当前 provider 是程序化高程，与 Esri 影像并非同源，这是与 Cesium 真实地形服务最本质的差距。

---

### 水印驱动的水面着色（`EARTH_TERRAIN_PROVIDER=1`）

`waterMask` 之前只存在数据层，没有参与渲染。现在它经顶点通道送进着色器：

| 层 | 改动 |
|---|---|
| `earth-formats` | 新增 36 字节 `TerrainVertex`（position/normal/uv/**water**）与 `TerrainMesh`；`generate_terrain_tile_mesh_with_water` 按瓦片局部 UV 采样 `water_at`，裙边继承边界水印 |
| `earth-renderer` | 新增 `VertexLayout::PositionNormalUvWater`、`water_pipeline`（入口 `vs_water`）与 `upload_terrain_tiles`；绘制时按 `GpuMesh.water` 切换管线 |
| `earth-engine` | `TileMeshCache.water_enabled` 在注册 provider 时探测 level0 是否带水印，整批网格统一走 36 字节；拾取用 `mesh_for_pick` 降级成 32 字节后求交 |
| WGSL | 顶点入参拆成 `vs_main`（32 字节，water 恒 0）与 `vs_water`（多读 `@location(3)`），共用 `vertex_common` |

着色本身三项叠加：色偏（海水吸收红光，偏青蓝）、高光（视线与光线的半程向量，指数 96）、`mix` 按插值后的 `water` 过渡，海岸线因此是渐变的而不是硬边。`water = 0` 时 `mix` 结果就是原色，所以**陆地像素逐位不变**。

像素级 A/B（900×600、近景 `EARTH_ZOOM=0.35`、`EARTH_NO_WATER=1` 作为对照）：135000 个采样点里中位数差异 **0.0**（陆地完全一致）、平均 2.78、p95 12.0、p99 48.7、最大 119.0，差异集中在海域；差值 >12 的像素占 4.91%，全部落在海面。

> **踩过的坑**：第一版把 `@location(3) water` 直接写进 `VsIn`，默认 32 字节管线没有绑定该属性，WGSL 里它是未定义值——实测结果是**整幅画面全黑且没有任何报错**（`wgpu` 甚至不报校验错误）。必须拆成两个顶点入口，让不提供该属性的管线走不声明它的入口。这条比"颜色算错"更难查，因为从像素到日志都只有一片黑。

---

## GPU 拾取与射线拾取

`cargo run -p earth-viewer -- pick [X] [Y] [W] [H]` 把 Cesium 的两条拾取通道合成一次调用：

```text
Scene.pick 口径  → 1×1 R32Uint ID pass → 命中的几何段 / 瓦片
Globe.pick 口径  → 屏幕射线 × WGS84 椭球 → 经纬度与 ECEF 坐标
```

**缩小视锥，而不是全屏 ID pass。** 对标 Cesium `Picking.js` 的 `createPickPerspective`：`Camera::pick_projection` 在 **clip 空间**左乘 `S·T`，把鼠标那一个像素放大成整个 `[-1,1]` NDC 范围，渲染到 1×1 framebuffer：

```text
ndc = (2x/w − 1, 1 − 2y/h)              与 pick_ray 完全同口径
T:   clip.xy -= ndc · clip.w            齐次坐标下平移
S:   clip.xy *= (w, h)                  一个像素宽 2/w → 放大到 2
P_pick = S · T · P
```

第 4 行保持 `(0,0,0,1)`，`clip.w` 与 Reverse-Z 的 `0..1` 深度、`Greater` 比较原样可用。顶点着色器仍处理全部瓦片，省掉的是光栅化面积与读回量（恒定 4 字节），这一点与 Cesium 的 pick pass 一致。`x`/`y` 是连续窗口坐标，整数像素索引由 `RenderSession::pick` 内部加 0.5 取中心——不留这个半像素差，GPU ID 与射线会错开一格。

`shaders/pick.wgsl` 的顶点变换链与 `earth.wgsl` **逐字一致**，片元只输出 `u32` 到 `R32Uint`（不做 RGBA8 编解码，也不受 sRGB 转换影响）。每个瓦片一个 256 字节对齐的 ID slot，用 `set_bind_group(2, ..., &[offset])` 的 **dynamic offset** 切换：在 pass 里逐 draw 调 `queue.write_buffer` 改同一个 uniform 是典型静默 bug——写操作在提交点执行，所有 `draw_indexed` 都会读到最后一个值。拾取用独立的相机 uniform 与 1×1 颜色/深度附件，不污染主画面的投影矩阵与深度缓冲。

`RenderSession::pick` 返回 `PickResult { pick_id, tile, position, cartographic, terrain_position, terrain_cartographic }`，GPU 未命中或越界返回 `None`。`position` / `cartographic` 永远是解析椭球交点（`height = 0`，Cesium `Camera.pickEllipsoid` 语义）；`terrain_*` 只在启用逐瓦片 provider 时由地形网格求交给出，可用 `effective_position()` / `effective_cartographic()` 优先取带高程的结果。默认视角 1280×720 的实测交叉验证：

| 像素 | GPU ID / 瓦片 | 射线经纬度 | 瓦片 bbox |
|---|---|---|---|
| `(640, 360)` | 14 / `L2 x6 y2` | 116.4883°E, 16.0384°N | lon [90,135], lat [0,45] |
| `(640, 260)` | 14 / `L2 x6 y2` | 116.5081°E, 35.7112°N | lon [90,135], lat [0,45] |
| `(640, 460)` | 13 / `L2 x6 y1` | 116.4862°E, −3.6725°N | lon [90,135], lat [−45,0] |
| `(10, 10)` | 未命中 | — | 画面外 |

经度纬度都落在 GPU ID 对应瓦片的 bbox 内；`EARTH_NO_LOD=1` 退化为 `ID 1 / 整球网格`，`EARTH_TERRAIN=1`、`EARTH_ONLINE=1` 结果一致。GPU 集成测试把「不同像素命中不同 ID」和「ID 对应瓦片包含射线经纬度」都钉成断言。

与 CesiumJS 1.146 的对照：

| 项目 | CesiumJS 1.146 | earth_rs |
|---|---|---|
| 拾取目标 | `Picking.js` 的 1×1 `pickFramebuffer` | 1×1 `R32Uint` + 1×1 `Depth32Float` |
| 视锥 | `createPickPerspective` 缩到鼠标像素 | `Camera::pick_projection` 的 clip 空间 `S·T` |
| ID 编码 | `PickId` → RGBA 颜色写进颜色缓冲 | `u32` 直接写 `R32Uint` |
| 读回 | `readPixels` 同步 | `copy_texture_to_buffer` + `map_async`，恒定 4 字节 |
| 坐标求交 | `Camera.pickEllipsoid`；`Globe.pick` 在开地形时与地形网格求交 | 两条通道都有：解析椭球 + 命中瓦片网格 Möller–Trumbore 求交 |
| 额外开销 | 一次 pick pass + 同步读回 | 同口径；本机实测 `7～14 ms`（含等 GPU 队列清空，非纯绘制耗时） |

### 地形高程拾取

对标 Cesium `Globe.pick`：GPU ID pass 命中某个瓦片后，用 `frame.camera.pick_ray` 生成射线，取 `TileMeshCache::mesh_of(tile)` 的**那一段**网格做 Möller–Trumbore 求交，交点经 `Ellipsoid::from_cartesian` 反算得到带真实高程的 `Cartographic`。`ray_mesh_intersection` 只扫描前 `segments.triangle_count()` 个三角形（主体网格），**排除裙边条带**——裙边是向下延伸的遮缝几何，让它参与拾取会在球体边缘返回明显为负的伪高程。网格顶点是 `f32`（ECEF 量级 6.4×10⁶ m，ULP ≈ 0.5 m），求交在 `f64` 下完成，交点高程带约 ±0.5 m 量化误差，与 Cesium 的 RTC / f32 顶点精度同量级。

1280×720 默认视角 `pick 640 360` 的实测：

| 通道 | ECEF (m) | 经纬度 / 高程 |
|---|---|---|
| `EARTH_TERRAIN_PROVIDER=1`（`Globe.pick` 口径） | (−2733916.070, 5486186.355, 1750295.445) | 116.4883°E, 16.0384°N, **−1874.4 m** |
| 无地形（`pickEllipsoid` 口径） | (−2734715.943, 5487800.298, 1750813.890) | 116.4883°E, 16.0384°N, 0 m |

两个 ECEF 交点相差恰好 1874.4 m 沿径向，与报出的地形高程逐位对应；经纬度完全一致，说明 GPU 命中的瓦片、射线与网格求交三者自洽。这是「地形高程拾取」而非「解析椭球拾取」的直接证据。

---

## 真实 DEM 地形（`EARTH_DEM_DIR`）

之前的地形是程序化生成的——结构（上采样、裙边、水印、`childTileMask`）都对，
但高程与影像不是同一套真实数据。现在接入了**真实 DEM**。

| 模块 | 职责 |
|---|---|
| `earth-formats::png` | 最小 PNG 解码：8 位非隔行 RGB/RGBA/灰度 + 五种反滤波（Paeth 含平局优先级） |
| `earth-formats::terrain_rgb` | Terrain-RGB 与 Terrarium 两种编码的解码、量化 |
| `earth-engine::dem_terrain` | `DemTerrainProvider`：缓存 + 祖先上采样 + 异步摄入 |

**为什么是 Terrain-RGB / Terrarium**：公开 DEM 里覆盖最广、无需密钥、
格式最简单（三个 8 位通道装一个 24 位高程）。解码就是一行公式：

```text
Terrain-RGB:  高程 = -10000 + 0.1 * (R*256² + G*256 + B)
Terrarium:    高程 = R*256 + G + B/256 - 32768
```

两种公式**差一个数量级**。混用会得到「高程全是三千万米」，看起来像
坐标问题——所以代码里是两个独立函数，并有测试专门验证它们的结果显著不同。

```bash
# 下载一批 Terrarium 瓦片（AWS Terrain Tiles，无需密钥）
mkdir -p dem_tiles/6 && for y in $(seq 22 27); do for x in $(seq 50 55); do
  mkdir -p dem_tiles/6/$x
  curl -sS -o dem_tiles/6/$x/$y.png \
    "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/6/$x/$y.png"
done; done

EARTH_DEM_DIR="$PWD/dem_tiles" cargo run -q -p earth-viewer -- render 700 500
```

出图可见青藏高原隆起、海洋因压平到海平面而呈现深蓝色水面。

### 三个坑

1. **`0` 编码不是海拔 0**。Terrarium 的 `0` 解码是 −32768 m，Terrain-RGB 的
   `0` 解码是 −10000 m。照字面使用，海底会变成深坑、海岸线出现垂直断崖。
   实现里把 `[0,0,0]` 当作海平面（与 Cesium heightmap 的 0 语义一致）。
2. **层级必须对齐**。LOD 默认 `min_level = 2`，全球视图只查询 L0/L2；而磁盘
   数据是 z=6。层级不匹配时 provider **会被查询但一次都不命中**，画面与
   无地形完全一致——A/B 差异 0.00 就是这么来的，比报错难查得多。
   现在 `attach_dem` 会把 `min_level` 抬到与数据同层。
3. **Mercator 的 z/x/y 不等于 Geographic 的 z/x/y**。前者纬度方向只有一半
   瓦片且极区截断，直接套用会让数据映射到错误的经纬度矩形。

### 与 Cesium 的差异

Cesium 用浏览器 `createImageBitmap` 解码 PNG；本项目要离线可测，所以
CPU 侧自己解（`miniz_oxide` 提供纯 Rust inflate，无 unsafe、可编译到 wasm）。
只支持 8 位非隔行——真实瓦片全是这个格式，遇到调色板/16 位会明确报
`UnsupportedExtension` 而不是解出错图。

---

## Web 运行后端（WASM + WebGPU）

Web 目标之前只过 `cargo check`，没有运行入口——因为缺三样东西：canvas 获取、
**异步** GPU 初始化、前端胶水。现在补齐了：

| 文件 | 职责 |
|---|---|
| `crates/earth-platform/src/web.rs` | canvas 获取、`devicePixelRatio` 尺寸、异步 GPU 初始化、`fetch_bytes` |
| `crates/earth-renderer/src/context.rs` | 新增 `new_headless_async` / `from_instance_async` / `from_adapter`（真 async，不再走 `pollster`） |
| `apps/earth-viewer/src/wasm.rs` | `start()` / `render_frame()` / `selftest()` 三个导出，`cdylib` 目标 |
| `web/index.html` | 页面 + `requestAnimationFrame` 循环 + 自检按钮 |

```bash
cargo install wasm-pack            # 一次性
wasm-pack build apps/earth-viewer --target web --out-dir web/pkg
python -m http.server -d web 8080  # 打开 http://localhost:8080
```

需要支持 WebGPU 的浏览器（Chrome/Edge 113+）。

### 三个必须异步的地方

1. **GPU 初始化**。原生用 `pollster::block_on`，在浏览器里会把主线程卡死——不是报错，是页面**假死**。所以加了 `new_headless_async` 与 `from_adapter`（真 `.await`）。
2. **适配器必须带 `compatible_surface` 请求**，否则可能选到无法呈现到 canvas 的 GPU，报「surface 不支持该适配器」。
3. **帧循环由 `requestAnimationFrame` 驱动**，不是 `setTimeout`（会被节流到 1 fps），也不是 Rust 侧的 `spawn_local`（浏览器只允许在 rAF 里提交帧）。

### 一个值得记住的教训

最初我判断「不能用 `wasm-bindgen-futures`，因为 0.4.80 要求 `js-sys =0.3.97`」，于是手写了几百行 Promise 桥 + 执行器。**这个判断是错的**：打开 crate 的 `Cargo.toml` 一看，0.4.80 要求的恰好是 `js-sys =0.3.107` + `wasm-bindgen =0.2.130`，与 `web-sys 0.3.107` 完全一致。

核对版本约束要读 manifest，不要凭印象。手写执行器最后全删了，只留下 `web-sys` + `wasm-bindgen-futures` 的标准组合。

### 与原生后端的差异

| 项 | 原生 | Web |
|---|---|---|
| GPU 初始化 | `pollster::block_on` | `.await`（必须） |
| 帧驱动 | winit 事件循环 | `requestAnimationFrame` |
| HTTPS | 支持（`rustls` + `ring`，Mozilla 根证书） | 浏览器代管，天然支持 |
| 瓦片下载 | 线程池 + 阻塞 socket | `fetch`（单线程，不能忙等） |

`WebFetchTransport` 的同步 `get()` 会返回明确错误，提示改用 `fetch_bytes()`——在单线程 wasm 里忙等 = 死锁，这条差异必须显式暴露而不是假装成功。

---

## 在线瓦片的原生异步下载（`EARTH_HTTP_FETCH=1`）

旧路径是「Python 预取到磁盘 → Rust 查缓存」，问题在于**必须事先知道要看哪里**。
新路径把下载搬进 Rust：固定线程池并发发请求，主线程每帧只做非阻塞的
`try_recv`，慢网络不会让帧时间抖动。

| 层 | 职责 |
|---|---|
| `earth-platform::tile_fetch` | 自写 HTTP/1.1 客户端（仅 std）、线程池下载器、`AsyncTileSource` 适配层 |
| `earth-engine::TileDataSource` | 新增 `poll()` 泵与 `is_async()` 标记 |
| `tools/tile_http_server.py` | 本地 PPM 瓦片服务，用于离线端到端验证 |

```bash
python tools/tile_http_server.py 8099 &
EARTH_HTTP_FETCH=1 \
EARTH_TILES_URL="http://127.0.0.1:8099/tiles/{z}/{x}/{y}.ppm" \
cargo run -q -p earth-viewer -- render 480 360
```

出图里能看到地球底图上若干**彩色棋盘格瓦片**——那些就是本地服务器返回的
确定性彩色 PPM，证明「请求 → 解码 → 装配进图集 → 上传 GPU」整条链路真的通了。

### 为什么不用 async/await

并发上限是 20（对齐 Cesium `loadingDescendantLimit`），20 个线程的栈开销可以
忽略，而 async 要引入 tokio 一整棵树。真正的收益（主线程零阻塞）用
「线程池 + 通道 + 每帧 `try_recv`」就能拿到，且**不新增任何依赖**、
离线可编译、`wasm32` 类型检查照样通过。

会促使项目转向 async 的临界点是：并发要上几百/几千，或需要浏览器
`fetch`（浏览器只给 Promise）。那时再换，边界已经留好了——`Transport`
是 trait，换成 async 实现不影响上层。

### 自写 HTTP 客户端

只实现「GET 一个 URL、拿到字节」：请求行 + `Host` + `Connection: close`，
响应支持 `Content-Length` 与 `chunked`，有头部/响应体上限与超时。

传输层按类型分三档：

| 类型 | 支持 | 用途 |
|---|---|---|
| `TcpHttpTransport` | 仅 http | 前置代理/网关终结 TLS 的部署；遇 `https://` 返回 `TlsUnsupported` |
| `HttpsTransport` | http + https | `rustls` + `ring`，Mozilla 根证书（编译期嵌入） |
| `DefaultTransport` | http + https | **默认**，调用方不必判断 scheme |

TLS 用 `rustls` 的 `ring` 后端而不是默认的 `aws-lc-rs`：后者要编译 C
代码（`aws-lc-sys`），Windows 上还需 NASM 才能链接。根证书用
`webpki-roots`（编译期嵌入）而非系统证书库，保证跨平台行为一致；
代价是企业私有 CA 签发的服务不被信任。

测试用 `rcgen` 在本地起自签 CA + TLS 服务器，验证「真实握手能取回响应体」
与「不受信任证书必须拒绝」——两者都不依赖外网，也不跳过证书校验
（跳过校验的测试在证书链代码写坏时照样通过，等于没测）。

### 四个静默坑

1. **`load` 传进来的是 Geographic 瓦片，provider 是 WebMercator**。直接 `provider.expand(tile)` 会因剖分不匹配返回 `Err`，而调用方把它当成「还没就绪」——下载一次都不会发出。必须走 `tile_fetch_plan` 做转换。
2. **异步源必须在 trait 上实现 `poll()`**。不实现的话下载在后台成功、`load` 永远返回 `None`，表现是「一直在请求、永远不出图」，零报错。
3. **`invalidate_tile_imagery()` 会清空交付记录**。在装配循环末尾调用它，下一帧所有瓦片被当「未交付」重新 `load`，等于把刚下载好的内容作废——症状是「装配数停在很小的数字」。
4. **通道是 FIFO，`priority` 字段形同虚设**。中心瓦片不会先到，用户会看到「盯着的区域最后才清晰」。已改成工作线程从优先队列里取最小值。

---

## 3D Tiles 树遍历

`earth-streaming::tiles3d` 是**任意形状树**的遍历器，与 `lod::select_tiles` 的 Globe 四叉树分开。两者不能合并：Globe 瓦片是规则的、几何误差按 `ge0 / 2^level` 推出来；3D Tiles 的树由 `tileset.json` 描述，每个节点自带 `boundingVolume` 与 `geometricError`，细化语义还分 `ADD` / `REPLACE`。

| 模块 | 职责 |
|---|---|
| `earth-streaming::tiles3d` | 包围体（`box` / `sphere` / `region`）→ 外接球、视锥剔除、SSE、base / skip 两套遍历、缓存预算与卸载候选 |
| `earth-formats::tiles3d_json` | `tileset.json` → `Tileset3D`，处理 `transform` 继承、`refine` 缺省、版本校验、扩展拒绝 |

```
parse_tileset_json → Tileset3D
  → select_tiles_3d(tree, view, config)
       → selected（本帧要画）
       → requested（内容未加载，按 SSE 降序）
       → ancestors（顶替空洞的已加载祖先）
       → unload_candidates（超缓存预算）
```

```bash
cargo run -q -p earth-viewer -- tiles3d assets/tileset_demo/tileset.json --write-demo
```

冒烟输出（内置 4 层 × 4 叉 = 85 节点、64 个叶子带内容，相机在包围球半径 2.2 倍处）：

```
版本 1.0 / 节点 85 / 带内容 64 / 最大深度 3 / 根几何误差 200000.0 m
[base（Cesium 默认参数）]
  选中 0 / 请求 27 / 访问 27 / 细化 11 / 剔除 0 / 跳过 0 / 耗时 0.043 ms
  第 1 轮：请求 45 个 → 标记到达，选中 0 个（其中父顶替 0 个）
  加载完成（1 轮）：选中 20 个，最深树深 3，层级分布 {2: 4, 3: 16}
[skipLevelOfDetail]
  选中 0 / 请求 21 / 访问 27 / 细化 11 / 剔除 0 / 跳过 6 / 耗时 0.009 ms
```

首帧「选中 0」是**正确**行为：全部内容都未加载，遍历把节点放进请求队列而不是假装能画；模拟内容到达后收敛到 20 个节点、最深树深 3。`skipLevelOfDetail` 下请求数从 27 降到 21、产生 6 个被跳过的节点——这就是它省内存的来源。

### 内容解码与渲染（`EARTH_TILES3D=1`）

遍历只回答「画哪些 tile」，内容要靠解码。这一层分成三块：

| 模块 | 职责 |
|---|---|
| `earth-formats::glb` | GLB 容器（magic/版本/chunk 4 字节对齐）、glTF JSON、accessor（`normalized` / `byteStride` 交错 / 越界检查）、节点 TRS 与 `matrix`、无索引自动生成、缺 `NORMAL` 时按面积加权算几何法线 |
| `earth-formats::b3dm` | 28 字节头、feature table（`BATCH_LENGTH`）、batch table、内嵌 GLB |
| `earth-engine::tiles3d_content` | 内容源 trait（内存实现 + 可扩展磁盘/网络）、解析缓存、失败缓存、把基元矩阵与 tile `transform` 相乘 |

渲染侧的关键设计是**每个 tile 一个物体槽位**：`object` uniform 改成带动态偏移的
256 字节槽数组，槽 0 给地球本体，模型从槽 1 开始。这样同一次 render pass 里
每个 tile 用自己的 `transform`，而不会因为 `queue.write_buffer` 在提交点执行
导致「所有 draw 都读到最后一个变换」。

模型走独立片元入口 `fs_model`：只吃 `base_color` + 光照，**不采样地球影像图集**。
复用 `fs_main` 会让模型被贴成地球纹理的某个像素（模型没有像样的 UV），
表现为一片黑或乱色，而且完全不报错。

```bash
EARTH_TILES3D=1 cargo run -q -p earth-viewer -- render 640 480 116.4 39.9
```

输出：地球带真实影像 + 北京上空一个 3000 km 的蓝色立方体（由 b3dm 提供），
两者共用相机与深度缓冲，遮挡正确。

#### 内容层的四个静默坑

1. **`content_bytes > 0` 不是「有内容」的判据**。3D Tiles 1.0 的 `byteLength` 不是必需字段，解析器拿不到大小只能填 0。用它判断会让带内容的 tile 被当成空 tile，`REPLACE` 永不细化，模型卡在根上且不报错。判据改成 `content_bytes > 0 || content_ready`。
2. **`requested` 必须驱动加载**。只遍历 `selected` 会永远等不到内容——选中只发生在「已加载」之后。正确顺序是：先 `ensure(requested)` 解出内容，再 `ensure(selected)` 取可画的。
3. **模型槽位不能从 0 开始**。`set_object` 会写槽 0，模型若也占 0 号槽就会被覆盖成地球的变换。实测症状是「两个盒子只剩一个」。
4. **`@location(3)` 式的输入缺失会让模型全黑**（水面着色那节已记录过同类问题）；这里是同一类：`fs_main` 的 `has_imagery` 判定会让模型误用地球纹理。

---

### 与 CesiumJS 1.146 对齐的参数（默认值逐项取自 1.146 `ConstructorOptions`）

| 参数 | Cesium 默认 | earth_rs | 说明 |
|---|---|---|---|
| `maximumScreenSpaceError` | 16 | 16 | `ge·h/(d·2tan(fov/2))`，`d` 取到包围球**表面** |
| `cacheBytes` | 512 MiB | 512 MiB | 超出后给卸载候选 |
| `maximumCacheOverflowBytes` | 512 MiB | 512 MiB | 允许超出的额外头寸 |
| `skipLevelOfDetail` | false | false | 关闭时走 base traversal |
| `baseScreenSpaceError` | 1024 | 1024 | 高于此值才进「基础遍历」，其余可跳过 |
| `skipScreenSpaceErrorFactor` | 16 | 16 | 跳过判定的 SSE 倍率 |
| `skipLevels` | 1 | 1 | 最少跳过的层级 |
| `cullWithChildrenBounds` | true | true | 父节点用子节点包围球并集剔除 |
| `loadSiblings` | false | false | 是否总是下载不可见兄弟 |
| `dynamicScreenSpaceError*` | true / 2e-4 / 24 / 0.25 | 同 | 街景远处降分辨率（`fog` 近似） |

### 写在代码里、不写在文档里的四个坑

1. **视锥平面的符号**。右/上平面的内侧法线是 `cos(h)·n̂ + sin(h)·f̂`，不是 `−`；写成减号时视锥沿该轴**反向张开**，外侧的点全判可见、正前方的点反被判出界，画面全空却零报错。`视锥侧平面随宽高比变化` 与 `视锥剔除相机背后的球` 两个测试钉住它。
2. **`REPLACE` 必须等所有可见子就绪**才让位；否则会先让位、再发现子没到，画面出现空洞。`ADD` 则相反，父永远保留并继续下探。
3. **`cullWithChildrenBounds` 与「挪动包围体」测试相冲**：父节点用的是「自己 + 子节点」的并集，只改根的位置时并集仍盖住整棵树，断言「应当剔除」必然失败——测试里要显式关掉这个优化。
4. **固定 `box` 外接球是 `|u+v+w|`**，不是最大半轴。用最大半轴会漏掉盒子角，视锥边缘的节点会闪烁。

---

## 性能基准与 Cesium 比对

`cargo run -q -p earth-viewer -- bench 60 800 600` 在同一进程、同一 GPU、同一影像、同一视口下跑两种模式各 60 帧，预热 3 帧排除着色器编译与网格生成的冷启动偏差。计时分两段：`CPU 装配` = `Engine::update`（LOD / 剔除 / 调度 / 网格生成），`渲染 + 读回` = `render_offscreen`（GPU 提交 + 同步 + 像素拷贝）。

| 指标 @ 800×600, 60 帧 | 分块 LOD（图集） | 单网格基线 |
|---|---|---|
| CPU 装配 | 0.036 ms/帧 | 0.003 ms/帧 |
| 渲染 + 读回 | 1.543 ms/帧 | 1.564 ms/帧 |
| 合计 | 1.579 ms/帧 | 1.566 ms/帧 |
| 可见瓦片 / draw call | 19 / 19 | 0 / 1 |
| 三角形 | 9728 | 9216 |
| 最深层级 | L2 | L0 |
| 缓存网格 | 19 | 0 |

数字是一次采样，缓存冷热与驱动调度会让绝对耗时有几成波动；**同一进程内两种模式的相对关系**才是稳定结论。

`EARTH_ONLINE=1 cargo run -q -p earth-viewer -- bench 60 800 600` 在瓦片全部命中磁盘缓存后跑同口径对照：分块 LOD `CPU 装配 0.058 ms/帧`、 `渲染 + 读回 1.533 ms/帧`、 `合计 1.591 ms/帧`（可见瓦片 19 / draw call 19 / 三角形 9728 / 最深 L2 / 缓存网格 19 / 末帧新生成 0 / 在线瓦片 0 / 脏区 0）；单网格基线 `0.004 + 1.448 = 1.452 ms/帧`。相对离线图集模式，装配期多出的约 0.02 ms 来自数据源查询与版本号计算，**静态帧同样是零纹理上传**——这是脏 slot 增量上传要达到的效果：渐次加载阶段的 CPU 开销不进入稳态帧。

渐次加载阶段不在 bench 计时内（bench 跑的是缓存已热的稳态），但 `render` 会明确打印「已装配 N 个可见瓦片」；`FrameStats` 里的 `online_tiles_delivered` / `dirty_atlas_regions` 可用来观察每帧到达的瓦片数与上传的脏区数。

`EARTH_TERRAIN=1 cargo run -q -p earth-viewer -- bench 60 800 600`：分块 LOD `0.038 + 1.592 = 1.630 ms/帧`，单网格基线 `0.003 + 1.450 = 1.453 ms/帧`。地形只在**网格生成时**多算一次高程采样与差分法线，静态帧同样零生成、零上传，所以稳态 CPU 装配与无地形模式（0.036～0.058 ms）在同一噪声量级；**地形位移没有引入逐帧开销**，这是它作为 CPU 侧预处理而非 GPU 变形的意义。与 Cesium 对照时注意 Cesium 的地形是逐瓦片网络瓦片 + `Globe` 的四叉树 LOD，其 `maximumScreenSpaceError=2` 比本项目的 16 更激进，且带网络 IO，绝对帧时间不可比；可比的是「地形开启前后稳态帧时间不变、瓦片数与 draw call 不变」这一结构性结论。

`EARTH_TERRAIN_PROVIDER=1 cargo run -q -p earth-viewer -- bench 60 800 600`：分块 LOD `0.040 + 1.604 = 1.644 ms/帧`（三角形 **12160**，比无地形 9728 多出 19 段 × 128 个裙边三角形），单网格基线 `0.003 + 1.500 = 1.503 ms/帧`。CPU 装配仍是 `0.040 ms/帧`，与无地形 / 全局图模式同一噪声量级：**裙边与逐瓦片高程图只在网格生成时多算一次，稳态帧零额外开销**，静态帧零纹理上传。与 Cesium 对照：Cesium 的 `TerrainProvider.getEstimatedLevelZeroGeometricErrorForAHeightmap(ellipsoid, tileImageWidth, numberOfTilesAtLevelZero)` 用 `a·2π·heightmapTerrainQuality / (tileImageWidth · numberOfTilesAtLevelZero)` 估计 level0 误差，再按 `2^level` 减半；本项目 `estimated_level_zero_geometric_error` 用同一公式（Geographic level0 是 2×1 瓦片，故分母 ×2），32 格点、quality=1.0 时 L0 = **626172 m**，`getLevelMaximumGeometricError(L) = L0 / 2^L`。`childTileMask` 默认 15、`skirtHeight` 与 `waterMask` 的语义也逐项对齐，差别仅在 Cesium 走网络瓦片、本项目程序化生成，绝对帧时间不可比。

**这份数字不能当帧率读。** 「渲染 + 读回」含约几 MB 的 PCIe 像素拷贝与 CPU/GPU 同步等待，是读回链路的耗时，不是纯 GPU 执行时间。这个全球视图下几何量基本相同（9728 vs 9216 三角形），LOD 多出 19 次 draw call 与状态切换，但图集让每个瓦片只采样一小块连续纹理、提升了纹理缓存局部性，两者几乎抵消——差距已进入采样噪声量级，不宜据此断言谁更快。真正的收益在**可细化能力**：拉近后单网格必须换更密的整球网格才追得上，而 LOD 只细化眼前几块。

与 CesiumJS 1.146 的参数对照（同为四叉树 LOD，语义对齐但默认值不同，**不要混用**）：

| 参数 | CesiumJS 1.146 | earth_rs |
|---|---|---|
| `maximumScreenSpaceError` | `Globe` = **2**；`Cesium3DTileset` = **16** | `16.0`（对齐 3DTileset；若要对齐 Globe 应为 2） |
| 瓦片缓存 | `Globe.tileCacheSize` = 100 | `TileMeshCache` 上限 1024 个网格 |
| 缓存字节 | `Cesium3DTileset.cacheBytes` = 512 MiB | `cache_bytes` = 256 MiB |
| 加载并发 | `Globe.loadingDescendantLimit` = 20 | 单帧同步遍历，无异步后代限制 |
| 预加载 | `preloadAncestors` = true / `preloadSiblings` = false | `min_level` 保底细化 |
| 影像源 | `ImageryProvider` / `UrlTemplateImageryProvider`；`ImageryLayer._reproject` 处理 Geographic↔WebMercator | `ImageryProvider` trait + `UrlTemplateImageryProvider`；`reproject_to_geographic` 做同样的重投影 |
| 影像缓存 | `ImageryLayer` 纹理缓存 + 浏览器 HTTP 缓存 | `DiskTileCache` PPM 磁盘缓存 + 调度器 LRU 字节缓存 |
| 地形数据 | `HeightmapTerrainData` / 逐瓦片 `requestTileGeometry` + `childTileMask`（默认 15） | 同名 `HeightmapTerrainData` + `TerrainProvider` trait，`upsample` 后代瓦片；真实 DEM 见下节 |
| 地形误差 | `getEstimatedLevelZeroGeometricErrorForAHeightmap`，level0 / `2^level` | 同公式，L0 = 626172 m（32 格点、quality=1.0） |
| 裙边 / 水印 | `createMesh` 的 `skirtHeight` + `waterMask` | `skirt_height=1000 m`、方形 `Vec<u8>` 水印 |
| 地形拾取 | `Globe.pick` 与地形网格求交 | `ray_mesh_intersection`（Möller–Trumbore），返回真实高程 |
| 水面着色 | `waterMask` 交给材质，`Globe` 里按 `waterMask` 混水色 | 顶点 `water` 通道 + 色偏/高光 `mix`，陆地逐像素不变 |
| 3D Tiles 遍历 | `Cesium3DTilesetBaseTraversal` / `SkipTraversal` | `tiles3d::select_tiles_3d`，两套策略同名同语义 |
| 3D Tiles 解析 | `Cesium3DTile` 递归 + `defaultValue` 继承 | `tiles3d_json::parse_tileset_json`，`transform` / `geometricError` / `refine` 逐项对齐 |

跨语言绝对帧时间不可直接比较（浏览器 JS + WebGL vs 原生 Rust + wgpu，且 Cesium 带地形/影像双层瓦片与网络 IO）。**可比的是「瓦片数 / draw call / 几何量」随相机距离的变化趋势**：本项目拉近诊断显示 `eye=2.4e7 → L2/14 片`、`1.0e7 → L3/26 片`、`8.0e6 → L4/4 片`——层级随距离变深，而瓦片数先增后减（地球张角超过 fov 后可见区域反而变小），与 Cesium 的 SSE 细化行为一致。这也是测试里断言「层级变深」而不是「瓦片数增加」的原因。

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

另外：wgpu 读回的是 **BGRA8 sRGB**，不是 RGBA；`!(x > 0.0)` 形式的判定会放过 NaN，必须正向判定；pick pass 里逐 draw 调 `queue.write_buffer` 改同一个 uniform 会让所有绘制读到最后一次写的值（改用 dynamic offset）；`pick_ray` 与 `pick_projection` 差半像素会让 GPU ID 与射线经纬度错开一格；地形位移不能用 `to_cartesian(Cartographic{height})`（参数纬度 vs 大地纬度差数十公里）；逐瓦片高程图的局部 `u` 必须**钳制**而不是像全局图那样**环绕**；裙边三角形参与射线拾取会在球体边缘返回明显为负的伪高程。

---

## 安全性：全项目零 `unsafe`

`Cargo.toml` 里 `[workspace.lints.rust] unsafe_code = "deny"`，所有 crate 用 `[lints] workspace = true` 继承。**写任何一个 `unsafe` 块都会编译失败**，不是「目前恰好没有」。

- GPU 交互全部走 wgpu 的安全封装；数学层用 `glam`，平台层用 `winit`。
- 窗口 Surface 是最容易冒出 `unsafe` 的地方：`Arc<Window>` 交给 `Instance::create_surface`，wgpu 会把这个 `Arc` 存进 `Surface._handle_source`，从而得到 `Surface<'static>`，**无需 `create_surface_unsafe`**。代价是 `RenderContext` 不能做成全局单例——由 `WindowApp` 同时持有窗口与会话，用所有权关系表达生命周期。
- 所有公开接口都是安全的；失败通过 `thiserror` 错误类型显式返回，非有限浮点在进入排序前被拒绝。

已用探针文件验证该 lint 确实拦得住 `unsafe` 块，随后清理。

---

## 能力清单与本轮缺口

按对标 CesiumJS 1.146 的分类盘点。**已实现**的部分都做过端到端实测
（原生 / Web / Android 三条路径之一以上），不是"能编译"就算。

### 已实现

| 分类 | 能力 | 验证方式 |
|---|---|---|
| 坐标 | WGS84 椭球、经纬高互转、相机相对渲染（f64→f32 RTC） | 精度测试 + 出图 |
| 渲染 | Reverse-Z 深度、sRGB 编码补齐、Surface 格式分级降级 | 三平台实测 |
| 地形 | 量化高程位移、逐瓦片 `TerrainProvider`、`waterMask` 水面着色 | 出图 + 拾取 |
| LOD | 四叉树 SSE 选择、缓存预算与卸载、分块网格、视锥剔除 | bench 对照 |
| 影像 | 整幅贴图、按瓦片图集、脏 slot 增量上传、在线瓦片（原生异步 + 预取） | 1313/1320 瓦片零失败 |
| 3D Tiles | `b3dm` / `i3dm` / `pnts`、SSE 遍历、glTF `baseColorTexture` | 四种内容同屏出图 |
| 点云 | 独立 `PointList` 管线、f64 减原点后降 f32、无颜色默认白 | 差分测试 + 变异验证 |
| 交互 | 拖拽旋转、滚轮缩放、斜面平移、GPU ID 拾取 + 射线拾取 | 自动化拖拽校验 |
| 平台 | 原生（Windows）、Web（WASM + WebGPU）、Android（Vulkan） | 三端实机截图 |

### 未实现（按观感 / 能力影响排序）

1. **相机飞行动画** — 无 `flyTo` / `zoomTo` 缓动，只有拖拽与滚轮到指定视角。
   对比 Cesium 的 `Camera.flyTo` 是体验上的代差。
2. **太阳位置与昼夜分界** — 有固定方向光，但没有基于时间/经纬度的太阳
   位置模型，因此没有晨昏线与夜面城市灯光。
3. **天空盒与星空** — 无背景环境，太空是纯清屏色。
4. **地形夸张的运行时可调** — `exaggerate` 只在构造期设，无运行时接口。
5. **矢量要素** — 无 billboard / label / polygon / clampToGround。
   `label` 的搜索结果全部来自日志与文档字符串，不是实现。

完整的剩余任务（含入口、判据、建议顺序）见 [`docs/roadmap.md`](docs/roadmap.md)。

### 尚未验证

- **点云与 glTF 贴图在 Android 上的实机观感**：逻辑与测试都覆盖了，但模拟器
  上只验证到"真实卫星影像正常显示"，没有单独把带贴图 / 点云的 tileset
  推进去看一遍。
- **在线瓦片与 DEM 在 Android 上的组合**：Web 与原生都验过，Android 只验了
  本地影像。

## 平台状态

| 平台 | 状态 |
|---|---|
| Windows / macOS / X11 | ✅ 原生窗口（winit + wgpu） |
| Wayland | ⚠️ 需要 display handle，尚未接入 |
| Web (WASM + WebGPU) | ✅ 运行入口已接入（`src/wasm.rs` + `web/index.html`），需 `wasm-pack build --target web` |
| Android | ✅ 已跑通（NativeActivity + Vulkan） |

`cargo check --workspace --target wasm32-unknown-unknown` 是 CI 的一个 job，保证引擎 / 场景 / 流式 / 渲染的 API 不会意外引入只能原生编译的代码。

### Android

Android 入口是 `android_main`（NativeActivity），不是 `main`，所以单独一个
cdylib crate `apps/earth-android`。除「EventLoop 怎么构造」外，事件处理与
渲染链路与桌面**完全共享**（`earth-platform::native::run_window_with_event_loop`）。

```bash
# 需要 Android SDK + NDK + rustup target
rustup target add x86_64-linux-android      # 模拟器；真机用 aarch64-linux-android

python tools/build_android.py                    # 构建 APK
python tools/build_android.py --install --launch # 构建 + 装 + 启动
python tools/build_android.py --abi arm64-v8a    # 真机
```

环境变量 `ANDROID_SDK_ROOT` / `ANDROID_NDK` 有默认值（指向本机
`E:/Android_environment/SDK`），其它机器需要显式设置。

`tools/build_android.py` 做四件事：`aapt2 link` → 以 **STORED** 方式写入
`lib/<abi>/*.so` → `zipalign -p 4` → `apksigner sign`。顺序不能换，
`zipalign` 必须在签名之前（否则破坏对齐），`-p 4` 不可省（Android 12+
要求 `resources.arsc` 不压缩且 4 字节对齐）。

三个 Android 特有的注意点：

| 坑 | 现象 | 原因 |
|---|---|---|
| 不主动续帧 | 画完首帧就静止，像卡死 | 桌面靠鼠标事件驱动重绘，Android 没有鼠标 → 永远没有事件 |
| 用 `clang.exe` 而不是 `.cmd` | `unknown target triple 'x86_64_linux_android24'` | `.cmd` 包装才会把 API 级别拼进 triple |
| `.so` 被压缩 | 旧 Android 装不上 | 需 STORED，或 `extractNativeLibs=true` |

实测（Android 14 / x86_64 模拟器 / Vulkan 1.1）：初始化日志全部走完、
首帧呈现、稳定 **60 fps**，`.so` 8.0 MB / APK 8.1 MB。

---

## 测试与 CI

**801 个测试**：core 11 / math 50（含 4 个拾取视锥与椭球拾取单测）/ formats 98（含 17 个图集单测、9 个全局高程图单测、9 个逐瓦片高程数据单测、6 个地形网格单测、6 个裙边网格单测、**10 个 `tileset.json` 解析单测**）/ streaming 136（含 13 个影像 URL 模板单测、**33 个 3D Tiles 遍历单测**）/ renderer 28 + 3 影像集成 + 7 离屏集成 + 8 多瓦片绘制（含 2 个 GPU ID 拾取测试）/ scene 37 / engine 99（含 13 个 TerrainProvider / 射线求交单测、3 个 provider 缓存单测、2 个拾取会话测试）+ 1 doctest / platform 28（含 5 个瓦片磁盘缓存单测）/ **runtime 72**（输入状态机、URL 模板、下载调度、`Runtime` 端到端回路）。

### `earth-runtime`：跨平台 SDK 层

`apps/` 下的三个示例（原生窗口 / Web / Android）**只负责平台相关的事**：拿窗口、
拿 GPU、把事件翻译成 `InputEvent`。帧推进、拖拽换算、瓦片调度全部在
`crates/earth-runtime`，它不依赖任何平台库（不依赖 winit / web-sys / jni）。

| 模块 | 职责 | 原先在哪 |
|---|---|---|
| `runtime` | `Runtime::update(w,h) → RuntimeFrame` 一帧到底 | 三端各写一遍 |
| `controller` | 拖拽/捏合状态机（手势重启重置、单帧上限、捏合残留） | `native.rs` 分支里 |
| `math` | 像素 → 相机量（随视口与距离换算，非固定角速度） | `earth-platform::window`，Web 端无法复用 |
| `streamer` | 在飞上限、去重、失败重试 | `index.html` 的 `pumpTiles` |
| `url_template` | `{z}/{x}/{y}` / `{reverseY}` / Cesium 别名 | 复制在 `pumpTiles` 与 `pumpDem` 两处（后者漏了 `{reverseY}`） |
| `delivered_source` | 被动接收型影像源 | `earth-platform`（零平台依赖，位置错） |
| `ImageDecoder` | 解码器由调用方注入 | 散落在各端 |

判断标准：**换一个渲染示例、换一个瓦片供应商，这段代码还要不要改？**
要改的就不该在 SDK 里（所以默认瓦片地址、URL 查询参数、状态栏 UI 都在示例里）。

真实 GPU 相关的测试用「有设备才跑」的条件跳过（`try_ctx()` 返回 `None` 时打印跳过而不是失败），所以无显卡的 CI 也能绿。集成测试覆盖真实绘制、Reverse-Z 遮挡、读回字节序、引擎端到端出图（断言非背景像素数），以及影像上传前后的画面差异、非 256 对齐宽度、纯色纹理确实参与着色、清除影像后恢复初始帧。

分块 LOD 的 GPU 集成测试（`earth-renderer/tests/tile_render.rs`）会验证每个瓦片**真的被绘制**而不是重复画第一个：全量瓦片的画面覆盖率必须明显大于单瓦片、且接近整球单网格；另外覆盖空瓦片集合与非法网格被安全拒绝、「每个瓦片采样各自的图集 slot」的纯色 A/B，以及「局部上传只更新脏 slot 区域」的红→蓝 A/B。引擎层的端到端测试验证分块路径真的上传多段几何并出图、图集模式下上传的是图集且静态帧不重复写纹理、关闭 LOD 后单网格仍可出图；在线数据源的假数据测试覆盖未就绪时保留离线占位、交付真实 PPM 字节且渐次收敛、跨帧脏区域按版本合并不丢失。地形层的单测覆盖量化解码、双线性插值与经度环绕、极值统计、程序化高程范围，以及沿法线位移、差分法线朝外、UV/索引不变、相邻瓦片逐位无缝、极区退化、零高程退化与缓存启用/关闭后的失效恢复。拾取层的纯 CPU 单测钉住「拾取视锥只覆盖目标像素、clip.w 与 Reverse-Z 深度不变、椭球交点高度为 0」；GPU 集成测试则验证不同像素命中不同 ID、ID 对应瓦片 bbox 包含射线经纬度、ID 数量不匹配被拒绝、超过初始 slot 容量可扩容，以及拾取后主画面仍正常出图。逐瓦片 provider 的单测覆盖 `childTileMask` 位语义、水印方形校验与采样、局部 UV 钳制（不环绕）、`upsample` 的常量/斜坡/水印重采样、几何误差按层级减半、独立数据层可用性链、上采样回退、相邻瓦片边界高程一致、几何误差公式，以及裙边顶点沿法线下沉、UV/法线复制、高程夸张系数线性放大、零高程退化；地形求交单测用 500 m 常量高程网格验证返回真实高程、并排除裙边三角形。

GitHub Actions 四个 job：fmt + clippy（`-D warnings`）、Win/Linux/macOS 三平台测试、wasm32 全 workspace 检查、依赖审计（允许失败但不静默）。

---

## 关于 `.workbuddy/`

仓库里没有 `.workbuddy/` 目录——它是工程内部数据（第三方参考缓存与开发笔记），已在 `.gitignore` 中排除。离屏渲染产物 `earth_render.ppm` / `earth_render.png`、`assets/` 下的第三方影像数据（`.ppm` / `.jpg` / `.png`）与 `assets/tiles/` 在线瓦片缓存 / `_fetch.tsv` 清单同样不入库；整幅影像可用 `python tools/fetch_imagery.py` 重新获取，瓦片缓存由 `EARTH_ONLINE=1` 的 viewer 自动重建。

参考基线缓存在本地 `.workbuddy/reference/`，用 `tools/ref_query.py` 查询：

```bash
python tools/ref_query.py ls cesium packages/engine/Source/Scene
python tools/ref_query.py find cesium Tileset
python tools/ref_query.py fetch cesium packages/engine/Source/Scene/Cesium3DTileset.js
```

---

## 许可证

MIT OR Apache-2.0
