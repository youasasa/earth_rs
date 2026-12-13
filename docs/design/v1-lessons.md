# v1 遗留知识（删代码前抢救）

> v1 的约 5.5 万行代码要删掉重写，但**踩坑换来的结论必须留下**。
> 这些不是"实现细节"，是**事实**——物理的、规范的、第三方服务的。
> 新代码必须绕开同样的坑。

---

## 一、WebGPU / naga 的严格性（原生会容忍，Web 直接失败）

### `textureSample` 不能出现在「提前 return 的分支」之后

WebGPU 规范要求隐含 LOD 由屏幕空间导数算出；「部分线程已 return」的位置
算导数没有意义。Chrome/Tint 直接判编译失败：

```
'textureSample' must only be called from uniform control flow
```

**原生 DX12/Vulkan 容忍**——所以 `cargo test` 全绿、Web 全黑。

修法：`textureSampleLevel(t, s, uv, 0.0)`（显式 mip，不需要导数）。

> **规律**：原生绿、Web 黑时，先怀疑「WebGPU 严格性」，而不是渲染逻辑。

> **补充（v2 实测，2026-12-13）**：`naga 31` **不会**拒绝分支内的
> `textureSample` —— 实测 `if (k > 0.5) { return ...; }` 之后调
> `textureSample` 校验通过（返回 `None`）。
>
> 所以**不能只靠 naga 校验来防这个坑**。浏览器端的 Tint 校验更严，
> Web 上仍会炸。防线必须是「naga 校验 + **源码扫描**」两条：
> 扫源码里是否出现子串 `textureSample(`（`textureSampleLevel(` 不含
> 该子串，所以检查是精确的）。
>
> 这也修正了「原生容忍」的说法：**naga 本身就不拦**，所以原生端
> 连 naga 这关都过不了的问题它没报——这不是"原生 wgpu 容忍"，
> 而是"naga 没实现这条约束"。

### Rust 结构体与 WGSL uniform 必须逐字节对齐

WGSL 的 `Camera` 加了 `star_depth`（112 字节），Rust 侧漏了（96 字节）。
原生 wgpu 容忍「buffer 比着色器大」，**Web 严格拒绝**，并让整条管线变成
`invalid due to a previous error`。

### 独立 WGSL 模块必须自带绑定声明

把 `earth.wgsl` 里的函数搬进新模块时漏了
`@group(0) @binding(0) var<uniform> camera`，naga 报
`no definition in scope for identifier: camera`，而 `on_uncaptured_error`
只写 `log::error!` —— **没装 logger 就完全看不见**。

### 三道防线（务必保留）

- `RenderError::Validation` + `wait_error_scope`（原生 push + 阻塞 pop）
- **Web 上 push 后立即 pop**：wgpu 文档写明「pop 同步生效，future 不必 await」，
  结果异步打 console。曾有版本为了「避免作用域挂着吞错误」而彻底关掉校验，
  结果 Web 一有创建期错误就彻底瞎了。
- `report_shader_errors`：`get_compilation_info()` 把 naga 原始消息打到
  console + `document.title`（自动化读不到 console 时靠 title 取证据）。

### Surface 格式不能写死

浏览器 WebGPU 在部分机器上只给 `[Bgra8Unorm, Rgba8Unorm, Rgba16Float]`，
**一个 sRGB 都没有**。必须从 caps 里分级降级挑选，再传给渲染器。
非 sRGB 格式由着色器自己补 gamma（transfer function 由**格式**决定，
而非 color_space）。

### `alpha_mode` 必须显式设置但不能硬要 `Opaque`

Android 能力列表常只有 `Inherit`；硬设 `Opaque` 会让 configure 静默失败，
`get_current_texture` panic（`Surface is not configured for presentation`）。

### Surface 要用 `window.inner_size()` 配置

不能用配置里的初值：Android 上配置值只是建议尺寸，首帧会写到错误尺寸。

---

## 二、深度与相机

### Reverse-Z 三件套

清屏深度 `0.0`、`compare: Greater`、WebGPU 的 `0..1` 深度范围。缺一不可。

### `Camera::cesium_fov` 把 60° fov 定义在**宽**的一侧

1206×620 时垂直 fov 只有 32.8°。任何「按屏幕比例换算角度」的代码都必须
用它，不能硬写 60°。

### 星空背景：几何放 far plane，靠正常深度测试让地球覆盖

Cesium `SkyBoxVS.glsl` 用 `czm_entireFrustum.y * position`。
实现：全屏三角形 + 深度 `Greater` + 不写深度。
`star_depth` 只需 **> 0**：清屏值是 0.0，`0 > 0` 为假会整片剔除；
实测 1e-6 / 0.999 / 1.0 三种取值画出来**逐像素相同**。

### RTC（相机相对渲染）

绝对 ECEF 坐标转 f32 只剩 0.5 m 精度，而点间距常在米级。
必须**先在 f64 里减原点再降 f32**。
`RelativeTransform::compute(m, camera_eye, camera_to_ecef)` 的第 2 个参数
是**相机位置**，物体原点来自 `m` 的平移列（传错过一次）。

---

## 三、瓦片与坐标系

### Geographic 剖分是 `(2n, n)`，不是 XYZ 的 `(n, n)`

`L6` 有 128 列 × 64 行，`x` 上限是 `2^(L+1)-1`。按 `1<<z` 校验会把合法值
判成越界（z=10 时 x 上限是 2048）。

### `TileId.y` 从**南**往北；URL 里的 `y` 从**北**往南

转发时必须翻转。三层换算约定（层级 +1、行号翻转、一张 Geographic 覆盖
多张 Mercator）集中在**一处**，写错就是「错位或缺块且不报错」。

### `mercator_tile_range` 的上下界不能混用 `n` 和 `n-1`

```rust
let lower = |v| v.floor().max(0.0).min(nf);          // 错：上界是 n
let upper = |v| (v.ceil() as i64 - 1).clamp(0, n-1); // 对：上界是 n-1
```

`value == 1.0` 时 `lower` 给 `n`、`upper` 给 `n-1`，`y_max < y_min` 成立，
函数报「矩形退化为零面积」。触发条件是瓦片贴 Web Mercator 边界
（±85.05°、±180°）——**实测 `L8(0,0)` 必然失败**，表现为绿方块（永远拿
不到影像，保持占位色）。

### 拼装输出尺寸不能等于源瓦片边长

一张 Geographic 通常由 2×N 张 Mercator 拼成，输出还是 256² 的话分辨率
白丢一半以上。要用 `tile_size × max(columns, rows)`（乘 `columns` 单独不够：
「1 列 × 2 行」时纵向不够，下半部分采样越界变黑）。

### `GeoExtent` 无法表示跨 180° 经线的矩形

`east > west` 的硬约束使 `west=170°, east=-170°` 非法。本项目里不是缺陷
（Geographic 列号 `x ∈ [0, 2^(L+1))` 直接映射，单块瓦片不绕回），但要
知道这个限制。**v2 应该支持绕回**（用 `west > east` 表示）。

---

## 四、影像调度（v1 最难的一组 bug）

### 去重必须同时看「在飞」和「已有」

只看在飞 → 下载完清了标记，下一轮又被排出来 → **无限重复下载**。
实测帧率 13 fps，`cached` 与 `requested` 里出现完全相同的 key。

### 缺张时不要投递

`Mosaic::new` 给缺失 region 填**纯黑**，投出去就是画面上一个黑方块，
比低清占位糟得多。

### 「请求中」标记只在「整块拼齐」时清 → 死锁

投递了但同块其它张还没到 → 标记留着 → 再也不被请求。
`started=0`、`failed=0`、`missing` 一路涨到 680。

### 一张贴图被多块瓦片共用 → 有些瓦片永远不被拼装

`deliver_imagery_xyz` 只在**某块瓦片自己的贴图下载完成**时才尝试拼它。
但一张 Mercator 常被多个 Geographic 共用，它是在为**别的** geo 下载的
过程中到达的。于是那些「自己需要的贴图全都由别人的请求带回来了」的
geo，**永远不会被拼装**。实测：`7/209/89..93` 需要的 8 张贴图全在缓存，
这 5 张却一直显示程序化底图 → 画面最左一列**竖条糊带**。

### `pending_imagery` 空列表要返回 `[]`，不能是 `[""]`

`format!("[\"{}\"]", "")` 生成 `[""]`，页面 `split('/').map(Number)` 得 NaN，
发出一个 URL 含 `NaN` 的请求，白占一个并发名额。

### `fetch` 必须有超时 + `AbortController`

headless 下个别响应会让 `arrayBuffer()` 永不 resolve，卡满并发上限后整个
下载停摆。

### 下载额度要按层级从深到浅排

`visible_tiles()` 按 TileId 升序，粗层排前面。`max` 通常只有 8，于是
**深层瓦片永远轮不到**。实测 `pending` 前两项是 `zoom=4`（L3 瓦片），
而可见集里有 L7/L8。

### 影像缓存必须有上限

一张 256² RGBA 占 256 KB，全球深层级数百万张 → 漫游久了 OOM。

---

## 五、LOD

### 粗层（`level < min_level`）不进结果集

它们只是细化途中的中间节点。让它们既可见又细分，背面粗瓦片会占满队列
预算，导致近距时可见瓦片归零、LOD 静默退化成单网格。

### 可见性判断不能用中心点

粗瓦片跨赤道时中心在南半球却被相机看得见。用矩形 3×3 采样，
任一点朝向相机即可见。

### 视锥张角不能用球面角半径

`angular_radius` 是球面上的角半径（L2≈31.8°），贴地时同一瓦片在视野里
能占满屏幕。用 `atan(瓦片半径/距离)`，并对低空额外放宽。

### 测 LOD 必须用斜视相机

垂直俯视时 L0 的采样点恰好能通过，bug 测不出来。

### 图集槽位数 ≥ `max_tiles`（配置校验）

`AtlasConfig` 与 `max_tiles` 有硬约束，而 `MAX_IMAGE_PIXELS`（8.4M）
又限制了图集尺寸。三者互相牵制——**v2 用每瓦片独立纹理，绕开整个问题**。

---

## 六、材质

- glTF 材质是 **primitive 级**字段（同 mesh 不同 primitive 可有不同材质），
  不能按 mesh 缓存。
- 缺 `baseColorFactor` 用白色 `[1,1,1,1]`：乘法着色下等于不改变本色。
- **贴图纹理必须 `Rgba8UnormSrgb`**：用 Unorm 时采样值停在编码空间，
  与线性 `base_color` 相乘后整体偏亮。实测 128 贴图：sRGB→94，Unorm→139。

---

## 七、渲染测试的判据

### 「非背景像素 > N」在删掉 `pass.draw` 后照样通过

地球本体贡献几万像素。要**与对照帧差分**，且变色的场景还得要求
**变亮**而非「有差异」（把默认值写成 0 是变黑，差分抓不住）。

### 不要从截图像素反推「是不是占位填充」

试过「偏绿」（把河北山区的真实植被报成缺陷）和「大片均匀色块」
（高清农田/水面本就平坦，报 73%），都不行。
**用引擎里的权威指标**：`incomplete_imagery_count()` ——
每张不完整瓦片必然在画面上留黑。

### 「深色」要分「真黑」和「海洋」

深海约 `(9,13,40)`，用 `max(r,g,b) < 12` 或宽松阈值都会误判。
真黑判据用三通道都 `< 10`。

### 等待收敛不能只看瓦片数

瓦片集稳定但影像还在下载时截图，拍到的是中间态（大片黑）。
要同时要求 `inFlight == 0 && requested == 0`。

---

## 八、工程环境

### Web 预览必须用 `python tools/serve_web.py`，不能用 `python -m http.server`

Windows 注册表把 `.js` 的 Content-Type 改坏了，`mimetypes.guess_type('a.js')`
返回 `text/plain`，浏览器严格 MIME 检查拒绝加载 ES module
（`Expected a JavaScript-or-Wasm module script`）。
`serve_web.py` 在进程内 `add_type` 强制覆盖 `.js/.mjs/.wasm`。

### `serve_web.py` 是独立进程，改完前端必须重启

Windows 的 bash 里没有 `pkill`，要按命令行匹配进程后停掉再起。

### `tools/build_web.sh` 有导出校验

比对 Rust 的 `#[wasm_bindgen]` 与 JS 的 `export function`。
属性写进文档注释行（`/// xx.#[wasm_bindgen]`）会导致函数**静默不导出**。
这个坑踩过两次。

### 批量替换之后必须重跑全量测试

`分块lod非法参数被拒绝` 里「故意非法」的 `geometric_error_level0`
被 `sed` 改成合法值**两次**，`assert!(is_err())` 静默失效。
写测试要用「自洽但非法」的表达式（`let zero = 77067.3 - 77067.3;`），
批量替换的文本模式匹配不到。

### HTTPS 用 `rustls + ring` + `webpki-roots`

编译期嵌入，不读系统证书库。`default-features = false` 必加，
否则拉回 `aws-lc-rs`（要编 C 代码 + Windows 需 NASM）。

### 网络并非全通

`www.baidu.com` 200、`crates.io` 403（API 限流但 cargo 可拉包）、
`github.com` 直连常超时、`tile.openstreetmap.org` 完全不可达。
写依赖外网的测试必须能容忍不可达（标 `#[ignore]` 或把 Timeout 视为通过）。

### 推送 GitHub

本机 git 的 `http.proxy=31180` / `https.proxy=31181` 已失效；
`$HTTPS_PROXY` 指向的代理对 `github.com:443` 返回 `CONNECT tunnel failed, 502`。
`curl --noproxy '*' https://github.com` 返回 200，**直连可用**。
正确做法：`git -c http.proxy= -c https.proxy= push`。

### 本机工具链

- Android 全套在 `E:/Android_environment/`（SDK / NDK 27.2 / AVD
  `Android_x86_64`（Android 14、**Vulkan 1.1 可用**）/ JDK 在
  `Android Studio/jbr`）。
- rustup 官方源 10s 超时，用
  `RUSTUP_DIST_SERVER=https://mirrors.tuna.tsinghua.edu.cn/rustup`（0.43s）。
- Python 两套：`python` 是 3.13（无第三方包）；需要 `websocket-client` /
  `cryptography` 时用 `E:/myself/pythonEnvironment/anaconda3/python.exe`。

### Android 模拟器全黑是环境限制

SwiftShader(goldfish Vulkan) 合成层不送交换链到显示层。
离屏自检证明 GPU 输出正确（非背景 20.2%，与 Web 端 20.7% 一致）
而 screencap 只��纯黑。不要再在这上面耗时间。

---

## 九、Cesium 的权威数值（v2 直接复用）

### 交互灵敏度（`rotate3D`，源码 235805 行起）

```text
_rotateFactor = 1 / maximumRadius            (R = 6378137)
_rotateRateRangeAdjustment = maximumRadius
_maximumRotateRate = 1.77
_minimumRotateRate = 1 / 5000
maximumMovementRatio = 0.1

rotateRate = clamp(range / R, 1/5000, 1.77)
deltaPhi   = rotateRate * (dx / clientWidth)  * 2π
deltaTheta = rotateRate * (dy / clientHeight) * π
```

**实测验证**：`rotateRight` 改的是**视线中心沿经度移动**，不是 `heading`。
12000 km 拖 250 px：经度 `116.39° → 23.39°`，`heading` 几乎不动。
→ **v2 的左键拖动必须落到「中心点移动」，不是「方位角」。**

### 缩放限制

`minimumZoomDistance = 1`（1 米）、`maximumZoomDistance = Infinity`。

---

## 十、v1 的结构性教训（这就是要重做的原因）

1. **2000 行的 `Engine` 同时装**：相机、LOD 遍历、瓦片缓存、影像拼装、
   重投影、纹理上传、图集管理。任何一处出事都要在两千行里找。
2. **CPU 逐像素重投影**：每张瓦片 `25600~102400` 像素 × 双线性采样，
   52 张就是 1300 万次采样/轮。这是帧率崩溃的**结构性**原因，
   不是某个 bug。→ **v2 交给 GPU。**
3. **`(level,x,y)` 裸三元组** + 隐式全局剖分约定，剖分一变三处都要改。
4. **每帧遍历可见集重算 plan**：52 张 × `imagery_requests`（要算 rect +
   十几张瓦片范围），实测单独这一项就把帧率从 56 压到 14。
