# 剩余任务清单

对标 CesiumJS 1.146。按「做完之后能力/观感提升多少」排序，不是按实现难度。
每一条都写清**入口在哪、判据是什么**，避免下次又要重新调研一遍。

状态图例：`未开始` / `进行中` / `已完成`（完成后从本表删除并写进 README 的能力清单）

---

## 一、SDK 收口（本轮主题）

| # | 任务 | 状态 | 说明 |
|---|---|---|---|
| 1.1 | `earth-runtime` 独立 crate | 已完成 | `controller` / `math` / `streamer` / `url_template` / `fetch` |
| 1.2 | `Runtime` 门面（一帧到底） | 已完成 | `Runtime::update(w,h) -> RuntimeFrame` |
| 1.3 | `ImageDecoder` 注入式解码 | 已完成 | 内置 PNG/JPEG，可换平台原生解码 |
| 1.4 | 被动接收型数据源迁出平台层 | 已完成 | `delivered_source` / `delivered_content` |
| 1.5 | 瓦片坐标换算收进引擎 | 已完成 | `online_tiles::imagery_requests` + `tiles::ImageryTile` |
| 1.6 | **原生示例改用 `Runtime`** | 未开始 | `native.rs` 里仍自己维护 `DragButton` / `TouchTracker` / `apply_drag`（约 120 行），与 `InputController` 是两套实现。判据：删掉那三个类型后原生窗口行为不变（拖拽方向、捏合缩放、单帧上限）。 |
| 1.7 | **Android 示例改用 `Runtime`** | 未开始 | 同 1.6，`apps/earth-android` 与 `native.rs` 共享同一份事件处理，改 1.6 时一并收口。 |
| 1.8 | **`wasm.rs` 里的下载逻辑改用 `Runtime`** | 未开始 | `pending_tiles` / `pending_dem` / `pending_tiles3d` 仍是各写一套。地形与 3D Tiles 尚未进 SDK（只有影像进了）。 |
| 1.9 | 地形下载进 `TileStreamer` | 未开始 | 现在 `streamer` 只认影像模板。地形需要独立的模板 + 层级（**不能**像页面现在这样自己定层级，会踩「provider 被查询但一次不命中」的坑）。 |
| 1.10 | 3D Tiles 内容下载进 `TileStreamer` | 未开始 | 按 uri 去重（不是按坐标），与影像的记账方式不同，需要 `Streamer` 支持两种键类型。 |
| 1.11 | `docs/runtime-design.md` 更新 | 未开始 | 文档尾部还留着「需要你确认的两点」（都已定了：独立 crate、`ureq`）。应改成「已落地 + 后续」。 |

---

## 二、观感缺口（对标 Cesium 差距最大）

| # | 任务 | 状态 | 入口 / 判据 |
|---|---|---|---|
| 2.1 | **相机飞行动画**（`flyTo`） | 未开始 | 入口：`OrbitCamera` 加插值；`Runtime` 加 `fly_to(lon, lat, range, duration)`。Cesium 用 Van Wijk 螺旋插值，避免近距时「直飞穿地」。判据：起点到终点的**距离插值单调**且不过球心（有单测）。 |
| 2.2 | **太阳位置与昼夜分界** | 未开始 | 入口：`earth-renderer/src/globe.rs` 的方向光参数 + `earth.wgsl` 的面着色。需要「时间 + 经纬度 → 太阳方向」的模型（Cesium 用 `Simon1994PlanetaryPositions`，可先用简化的太阳赤纬+时角公式）。判据：给 12:00 的地方时，面向太阳的画面比背面亮；北极在 6 月是永昼。 |
| 2.3 | 夜面城市灯光 | 未开始 | 依赖 2.2。需要一张夜间灯光贴图（`earth_equirect_night`），在 `dot(n, sun) < 0` 时混入。 |
| 2.4 | **天空盒与星空** | 未开始 | 现在太空是纯清屏色。最小实现：一张等距圆柱星空图 + 一个远平面立方体（或全屏 quad 按视线方向采样）。判据：转动相机时星空跟着转（不是贴在屏幕上）。 |
| 2.5 | 地形夸张运行时可调 | 未开始 | 现在只在构造期设（`?exaggerate=`）。需要 `Runtime::set_terrain_exaggeration(f)` 并触发网格重建（`invalidate_terrain_meshes`）。 |
| 2.6 | 大气散射精度 | 部分 | 现在是「边缘辉光」（`1-|dot(n,view)|` 的幂函数），不是沿视线积分。远看效果接近，贴地时缺少地平线附近的大气层厚度感。判据：贴地视角下地平线附近应有明显的蓝白渐变带。 |

---

## 三、功能缺口（Cesium 有、这边没有）

| # | 任务 | 状态 | 说明 |
|---|---|---|---|
| 3.1 | **矢量要素** | 未开始 | 无 `billboard` / `label` / `polygon` / `polyline` / `clampToGround`。这是「做业务地图」的硬缺口——大多数实际项目需要的不是 3D Tiles，而是点线面。建议先做 `billboard`（贴图告示牌，用于 POI 标注）。 |
| 3.2 | `cmpt` 复合瓦片 | 未开始 | `tiles3d_content::parse_tile_content` 按魔数分派，只认 `b3dm` / `pnts` / `i3dm`。`cmpt` 是「一个瓦片装多种内容」的容器，真实 Cesium ion 导出的数据里常见。 |
| 3.3 | glTF 扩展 | 未开始 | 只支持 `baseColorTexture`。缺 `KHR_materials_unlit`（Cesium 常用来做「不受光照的影像贴图」）、`KHR_texture_transform`、`KHR_draco_mesh_compression`。 |
| 3.4 | 地形夸张 + 水面在 3D Tiles 上的适配 | 未开始 | 现在 3D Tiles 模型是直接贴椭球面，地形起伏后模型会陷进山里或飘在空中。Cesium 靠 `clampToGround` / `HeightReference` 解决。 |
| 3.5 | GPU instancing | 未开始 | `i3dm` 在解析期展开成 N 个 primitive（每实例一次 draw call）。几百个实例够用，几十万个会卡。 |
| 3.6 | **点的大小** | 未开始 | WGSL 的 `@builtin(point_size)` 在多数后端不可靠，现在一律 1 px。点云在小屏上几乎不可见。需改成「实例化的屏幕对齐小 quad」，或至少给一个可调的像素尺寸（用 quad 实现）。 |
| 3.7 | 多视口 / 分屏 | 未开始 | `RenderSession` 绑死一个 surface。Cesium 的 `Scene` 支持一个 `Viewer` 多相机。 |

---

## 四、平台

| # | 任务 | 状态 | 说明 |
|---|---|---|---|
| 4.1 | Wayland | 未开始 | `InstanceDescriptor::new_with_display_handle` 需要原始指针，与 `unsafe_code = "deny"` 冲突。要么在 `earth-platform` 单点 `#[allow(unsafe_code)]` 并写明理由，要么等 wgpu 提供安全接口。 |
| 4.2 | macOS 实测 | 未开始 | 代码路径与 Windows 相同（都是 winit + wgpu），但没有实机验证过。CI 有 `cargo check`。 |
| 4.3 | **Android 上的点云 / 贴图 / 在线瓦片组合** | 未开始 | 见 README「尚未验证」。模拟器有 SwiftShader 限制，需要真机。 |
| 4.4 | Android 触控板 / 鼠标 | 未开始 | Android 上只处理了 `WindowEvent::Touch`。外接鼠标的滚轮事件是否派发未验证。 |

---

## 五、工程

| # | 任务 | 状态 | 说明 |
|---|---|---|---|
| 5.1 | CI 跑真 GPU 测试 | 未开始 | 现有 3 个 GPU 测试用 `gpu_lock()` 串行化，但 CI 里要么跳过要么依赖软件渲染。 |
| 5.2 | 性能基线归档 | 未开始 | `bench` 子命令能用，但没有跨版本的历史数据，退化无从对比。建议输出 JSON 存档 + 一条对比脚本。 |
| 5.3 | 内存上限 | 未开始 | `max_tiles` 默认 1024，图集容量按它算。没有「总量」概念——瓦片网格 + 图集 + 3D Tiles 几何各自都不设上限，长时间漫游会缓慢上涨。 |
| 5.4 | 发布 crate | 未开始 | 9 个 crate 全是 `0.1.0` + path 依赖。要发布得先定版本策略与 feature 划分（Web 端需要的 features 与原生不同）。 |

---

## 建议的下一步

按「用户能直接感知」排序，我建议：

1. **3.1 矢量要素（先做 billboard）** — 大多数真实项目要的是 POI 标注，不是 3D Tiles。
2. **2.2 + 2.3 太阳与昼夜** — 观感提升最大，且不需要新资产（太阳方向可算，夜间灯光一张贴图）。
3. **1.6 + 1.7 原生/Android 改用 `Runtime`** — 纯重构，但把「两套输入实现」消除掉，之后再改交互只需要改一处。
4. **2.1 `flyTo`** — 体验代差，且实现独立、风险低。

不做（明确记录，避免反复讨论）：MSAA（FXAA 已够）、四叉树以外的剖分方案（Geographic 够用）、离线瓦片打包工具（`tools/fetch_tiles.py` 已覆盖）。
