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

### 工具链

- Web 预览必须用 `python tools/serve_web.py 8080`，不能用
  `python -m http.server`（Windows 注册表把 `.js` 的 MIME 改坏了）。
- 推送 GitHub 用直连：`git -c http.proxy= -c https.proxy= push`。
