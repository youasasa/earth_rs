# earth_rs 开发准则（强制，每次会话必须遵守）

> 这份文件是本项目的**硬约束**。每次开工前先读一遍，每完成一段工作
> 回头对照检查。违反任何一条，改动就不许提交。

---

## 准则 1：提交必须百分百没问题

- `cargo test --workspace`、`cargo clippy --workspace --all-targets -- -D warnings`、
  `cargo fmt --all -- --check`、`cargo build -p earth-viewer --target
  wasm32-unknown-unknown` **四项全绿**才允许 commit。
- 改完一个文件就跑一次对应 crate 的测试。**不许攒到最后一起跑**
  ——攒着跑的结果是「不知道是哪次改动弄坏的」。
- 测试红了**不许改测试来迁就代码**，先判断哪个是对的：
  - 测试锁的是错误行为 → 改测试，并在注释里写清**为什么原来那条是错的**；
  - 代码有 bug → 改代码。
- **批量替换（`sed`/脚本）之后必须回头重跑全量测试**。踩过：批量改
  `geometric_error_level0` 把测试里「故意非法」的值也改成了合法值，
  `assert!(..is_err())` 静默失效，测试变假绿。

## 准则 2：先查源码/文档，不许靠猜

- 涉及 Cesium 的任何行为（默认值、公式、枚举、手势映射），**先读
  `node_modules/cesium/Build/CesiumUnminified/Cesium.js`**，或读它的
  公开 API 文档。不许凭印象、不许「大概是」。
- 涉及**架构设计**（模块划分、数据模型、调度流程、生命周期），先读
  **rocky**：`E:\myself\project\rust\temp\rocky-main`。见准则 6。
- 涉及本项目的行为，先读现有实现和测试注释，再动手。
- **找不到依据就停下来问**，不要用三次试错代替一次查证。
  （血泪：`pitch` 语义猜了 4 次、`SSE` 参数猜了 3 次、`geometric_error`
  猜了 2 次，全都是「先改再试」，浪费掉整轮时间。）
- 结论要带证据：贴出源码行号、实测数值表，或日志片段。

## 准则 3：测试要能真的抓住 bug

- 新测试写完，**做一次变异验证**：把代码改坏，确认测试变红，再改回来。
  抓不住的测试等于没写。
- 判据要用**量化指标**，不能只用「变了 / 没变」：
  - 拖 200 px 应该转多少度（对照 Cesium 公式，给容差）；
  - 覆盖率、绿块占比、层级深度、亮度差（给阈值）。
- 反例（踩过）：只判断「heading 变了」，于是「拖 200 px 转 64°（过度）」
  和「拉近后转 0.5°（拖不动）」都被判通过。
- 断言不许写死「当前实现恰好产生的值」而不说明理由。写死的值必须
  附带**这个数为什么是对的**。

## 准则 4：一切以 Cesium 为正确答案，必须双端对比

- 任何视觉/交互改动，**必须**与同机位的 Cesium 并排对比，用数字说话：
  - `python tools/compare_cesium_view.py --both` —— 画面（层级/覆盖率/亮度）
  - `python tools/compare_mouse.py` —— 交互（真实鼠标事件 + 映射配置）
  - `python tools/zoom_ladder.py` —— 逐级缩放（绿块/覆盖率/层级）
- **对比之前先确认基准是对的**。踩过：`cesium_ref.html` 的 pitch 换算
  写错，地球只露画面底部一角，此前所有「与 Cesium 对比」的结论都不可信。
  正确做法是从 earth_rs 直接导出 **ECEF 相机位置**喂给 Cesium，不做换算。
- 不同缩放级别都要看。单张截图看不出的缺陷（绿块、左右黑边、层级跳变）
  只有逐级看才暴露。

## 准则 5：单次休眠不超过 20 秒

- 任何 `sleep`、轮询超时、`TaskOutput` 的 `timeout` 一律 ≤ 20000 毫秒。
- 需要等更久就拆成多次短轮询，或 `run_in_background` + 短间隔检查。

## 准则 6：架构借鉴 rocky，行为对标 Cesium

`E:\myself\project\rust\temp\rocky-main`（C++/VSG 的 3D 地理引擎）是本项目
**架构**上的参照。Cesium 定「做到什么效果」，rocky/VSG 定「怎么组织代码」。

### 任务优先级（用户明确要求，2026-12-13）

1. **第一任务：全方位跨平台的通用渲染引擎**（对标 **VSG**）
2. **第二任务：基于该引擎的 GIS 系统**（对标 **rocky**）

**这是依赖关系，不是同一个东西的两部分。** 证据：rocky 的 `vcpkg.json` 里
`vsg` 是一条 `dependency`，`supports: !(x86|wasm32)` —— VSG 完全不知道
「地理」是什么，rocky 依赖它来实现地理。

**由此推出的硬约束**：

- 渲染引擎的 crate（`render-*`）**不许出现任何地理概念**：不得 import
  `geo-core`，不得出现 `TileKey` / `Profile` / 经纬度 / 墨卡托。
- 判断标准：**换一个非地理应用（画盒子、glTF 查看器）能不能一行不改地用？**
  不能就说明渲染层里混进了地理概念。
- 地理概念只允许出现在 `geo-*` 里；`geo-gis` 负责把瓦片翻译成通用的
  场景节点 / 几何 / 材质。

### 分工

| 参照 | 决定什么 | 例 |
| --- | --- | --- |
| **Cesium** | 外部行为：屏幕上的结果、交互手感、默认值 | 拖 200 px 转多少度、SSE 公式、LOD 层级 |
| **rocky** | GIS 层的内部分层：数据模型、调度流程、生命周期 | Map/Layer 分离、TileKey 带 Profile |
| **VSG** | 渲染引擎的组织：场景图、节点、几何、GPU 抽象 | `vsg::Node` / `Geometry` / `Device` |
| **entt** | ECS 组件模型 | Entity=ID、Component=纯数据、System=纯逻辑 |

**判据**：用户能"看见"的差异 → 找 Cesium；只有开发者能"看见"的差异
（耦合、重复、状态机混乱）→ 找 rocky / VSG。

### 必须对齐的 rocky 设计

- **`TileKey = (level, x, y, Profile)`**，不是裸 `(level,x,y)`。
  `Profile` 定义剖分方式（Geographic / Mercator / 自定义），`TileKey`
  自己是**完整可比较、可哈希**的键。`src/rocky/TileKey.h`。
- **`Map` 是纯数据模型**（有序 `Layer` 集合），**渲染由 ECS 系统驱动**。
  数据与调度、数据与渲染三者分离。`src/rocky/Map.h`、`src/rocky/ECS.h`。
  → **不许再把"数据 + 调度 + 上传"塞进同一个 `Engine` 里。**
- **图层类型分层**：`ImageLayer` / `ElevationLayer` / `FeatureLayer`
  各自有 `Layer` 基类与生命周期，数据源（`TMSImageLayer`、`GDALImageLayer`、
  `MBTilesImageLayer`…）只是**图层的实现**，不是散落的函数。
- **`TileKey` 体系贯穿全链条**：缓存、LOD 遍历、数据源请求、渲染提交
  都用同一个 `TileKey`，不做坐标换算（换算只发生在**边界**：拼 URL 时）。

### 必须对齐的 ECS 设计（rocky `src/rocky/ecs/`）

rocky 用 `entt` 做 ECS，组件清单在 `ECS.h`：`Transform` / `Line` /
`Polygon` / `Label` / `Mesh` / `Model` / `Decal` / `TerrainAnchor` /
`Visibility` / `Highlight` / `Declutter` / `PixelScale` / `Optics`。

**核心思想：组合而非继承。** 一个对象要「贴地」就挂 `TerrainAnchor`，
要「远距离简化」就挂 `LOD`，不需要为每种组合写子类。

本项目的 ECS 放 `render-ecs`，对标 `entt`：
- Entity 只是索引 ID（不是对象）
- Component 是纯数据 struct，无方法
- System 是纯函数，按「拥有哪组组件」筛选实体

**注意 Rust 的代价**：workspace 是 `unsafe_code = deny`，所以不能用
`bevy_ecs` 那种 `Any` + 向下转型。用「索引 + `Vec<Option<T>>` 组件池」
实现，牺牲少量性能换零 unsafe。

### 借鉴时的纪律

- **不照抄 C++ 语法**，抄的是**职责划分和对象边界**。Rust 有所有权和
  trait，能表达得更严格（例：`Profile` 用枚举 + trait object 而非继承）。
- 参考 rocky/VSG 时**先读再写**：涉及某个概念（Profile、Layer、ECS、
  Node、Geometry）就先打开对应 `.h` 看它的字段和契约，不许凭"大概是这样"。
- 每个模块落地时在注释里写清**对应 rocky/VSG 的哪个文件**，但**引用必须
  名副其实**：写了「对应 xxx.h」就必须真的对齐它的机制，不许只抄接口形状。
  （自查教训：v2 里有 32 处「对应 rocky xxx.h」，但 ECS 一行没写，
  属于"贴标签"。）

---

## 附：本项目的已知坑（累积记录，遇到新的往里加）

### 坐标系与瓦片

- Geographic 剖分是 `(2n, n)`，**不是** XYZ 的 `(n, n)`。
  `L6` 有 128 列 × 64 行，`x` 上限是 `2^(L+1)-1`。
- `TileId.y` 从**南**往北；URL 里的 `y` 从**北**往南，转发时必须翻转。
- 已验证：`imagery_requests` 给出的 `z/x/y` 与标准 Web Mercator 一致
  （北京 L6→z7 给 `(105,47)`、`(105,48)`，标准答案含 `(105,48)`）。

### 渲染

- `textureSample` 不能出现在「提前 return 的分支」之后 —— WebGPU 会判
  编译失败，原生 wgpu 却容忍。用 `textureSampleLevel(.., 0.0)`。
- 加新 render pipeline 本身没问题；若整 pass 归零，去查 error scope 和
  WGSL 的绑定声明，别怀疑管线数量。
- 无地形路径**也必须生成裙边**，否则相邻层级接缝露出背景色（放大后
  边缘变黑）。
- Surface 格式不能写死，必须从 caps 里挑（`choose_surface_format`）。

### 相机与交互

- 拖动灵敏度用**屏幕比例**归一化（对标 Cesium `rotate3D` 的
  `dx / clientWidth * 2π`），**不随距离衰减**。按地球视半径换算会导致
  拉近后拖不动（实测 300 km 时 200 px 只转 0.5°，Cesium 是 61°）。
- 鼠标映射（与 Cesium 运行时配置逐条对齐，已实测一致）：
  - 左键拖动 = 旋转（heading + pitch）
  - 右键拖动 = 缩放（只吃纵向位移）
  - 中键拖动 / Ctrl+左 / Ctrl+右 = 倾斜（只改 pitch）
  - 滚轮 = 缩放
  - Shift+左键 = look
- `dy == 0.0` 这种等零判断要换成阈值（`|dy| < 1.0`）——浏览器亚像素
  坐标会让「纯横向拖动」带上 0.2~0.5 px 的纵向抖动。

### Web 瓦片调度（2026-12-12 排查，全部实测）

- **去重必须同时看「在飞」和「已有」。** 只看在飞 → 下载完清了标记，
  下一轮又排出来 → 无限重复下载（实测帧率 13 fps，`cached` 与
  `requested` 里出现完全相同的 key）。判据固化在
  `earth_engine::online_tiles::needs_imagery_request`。
- **缺张时不要投递。** `Mosaic::new` 给缺失 region 填**纯黑**，投出去
  就是画面上一个黑方块，比低清占位糟得多。缺张时保持上一版，记进
  `incomplete_geo`，由 `retry_incomplete_imagery()` 每帧重试。
- **`set_view` 必须走 `OrbitCamera::set_range`**，不能直接赋 `range`
  —— 直赋绕过 `clamp()`，与滚轮缩放行为不一致，NaN/负数还会进渲染层。
- **影像缓存必须有上限**（`earth_runtime::LruImageCache`，2048 张≈512 MB）。
  裸 `HashMap` 漫游久了会把标签页 OOM 掉。
  `contains` 故意不刷新 LRU，否则「被检查过」的瓦片会挤掉真在用的。
- **`fetch` 必须有超时 + `AbortController`**。headless 下个别响应会让
  `arrayBuffer()` 永不 resolve，卡满并发上限后整个下载停摆。
- **`pending_imagery` 空列表要返回 `[]`**，不能是 `[""]`：页面拿到空
  字符串 → `Number` 得 NaN → 发出无效请求，白占一个并发名额。

### 测试判据的坑

- **不要从截图像素反推「是不是占位填充」。** 试过「偏绿」（把河北山区
  真实植被报成缺陷）和「大片均匀色块」（高清农田/水面本就平坦，
  L08/L09 报 73%），都不行。**用引擎里的 `incomplete_imagery_count()`**：
  每张不完整瓦片必然在画面上留黑，这个数直接对应缺陷。
- **「深色」要分「真黑」和「海洋」。** 深海约 `(9,13,40)`，用
  `max(r,g,b)<12` 或宽松阈值都会误判。真黑判据用三通道都 < 10。
- **等待收敛不能只看瓦片数。** 瓦片集稳定但影像还在下载时截图，拍到
  的是中间态（大片黑）。要同时要求 `inFlight==0 && requested==0`。

### 批量替换的坑（踩了两次）

`分块lod非法参数被拒绝` 里「故意非法」的 `geometric_error_level0`
被 `sed` 改成合法值两次，`assert!(is_err())` 静默失效。
**写测试用「自洽但非法」的表达式**（`let zero = 77067.3 - 77067.3;`），
批量替换的文本模式匹配不到；再加一条 `assert_eq!` 钉住前提。

### 服务重启（踩了多次）

`tools/serve_web.py` 是独立进程，**改完前端必须重启**，否则测的是旧
文件；Windows 的 bash 里没有 `pkill`，要按命令行匹配进程后停掉再起。

### 工具链

- Web 预览必须用 `python tools/serve_web.py 8080`，不能用
  `python -m http.server`（Windows 注册表把 `.js` 的 MIME 改坏了）。
- 推送 GitHub 用直连：`git -c http.proxy= -c https.proxy= push`。
