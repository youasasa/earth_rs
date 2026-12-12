# earth-runtime 分层设计

## 要解决的问题

当前 `web/index.html` 780 行里，约 240 行是与平台无关的通用逻辑：

| 逻辑 | 现状位置 | 行数 | 是否通用 |
|---|---|---|---|
| 瓦片下载队列（在飞限制、去重、重试） | `web/index.html` `pumpTiles` | ~35 | **通用** |
| 瓦片 URL 模板展开（`{z}/{x}/{y}` 等） | `web/index.html` | ~10 | **通用** |
| DEM 下载队列 | `web/index.html` `pumpDem` | ~40 | **通用** |
| 3D Tiles 内容下载队列 | `web/index.html` `pumpTiles3d` | ~30 | **通用** |
| 拖拽→相机（平移/倾斜判定、增量换算） | `earth-platform/native.rs` | ~60 | **通用** |
| 滚轮/捏合→缩放 | 同上 + JS | ~40 | **通用** |
| 触摸手势状态机（多指、捏合） | `earth-platform/native.rs` | ~110 | **通用** |
| URL 参数解析 | `web/index.html` | ~40 | 示例专属 |
| 状态栏/日志展示 | `web/index.html` | ~150 | 示例专属 |
| 事件绑定到 DOM | `web/index.html` | ~120 | 示例专属 |
| winit 事件 → 输入事件 | `earth-platform/native.rs` | ~80 | **平台专属** |
| `fetch` 调用 | `web/index.html` | ~20 | **平台专属** |

结论：**通用逻辑约 285 行被重复散落在两个平台入口里**，这正是要抽出来的部分。

## 分层

```
┌─────────────────────────────────────────────────────┐
│ 示例层（web/index.html、apps/earth-viewer）          │
│  URL 参数、状态栏、DOM 事件绑定                        │
└──────────────────────┬──────────────────────────────┘
                       │ 只调 SDK 的公开 API
┌──────────────────────▼──────────────────────────────┐
│ earth-runtime                 ← 新增，纯通用         │
│  ├ Runtime        引擎 + 输入 + 流，每帧 pump()      │
│  ├ InputController 拖拽/缩放状态机 → 相机操作         │
│  ├ TileStreamer    下载队列：模板展开、在飞、去重、重试│
│  └ HttpFetcher     trait（平台注入）                 │
└──────────────────────┬──────────────────────────────┘
                       │ Engine / FrameState
┌──────────────────────▼──────────────────────────────┐
│ earth-engine（已有）                                  │
└─────────────────────────────────────────────────────┘
```

## 唯一需要平台注入的东西

```rust
/// 把「下载」抽象成一个 trait——这是 SDK 唯一的平台依赖。
///
/// 三种平台的实现：
/// - 原生：`std::thread` + `ureq`（同步 HTTP）
/// - Web：把请求交给 JS，JS 用 `fetch` 下载后调 `deliver_bytes`
/// - Android：同原生
///
/// SDK 自己**不认识** HTTP、不认识 fetch、不认识线程池，
/// 只认识「请求 → 若干帧后拿到字节」。
pub trait HttpFetcher: Send + Sync {
    /// 发起请求。可以立即完成（原生缓存命中），也可以排队。
    fn request(&self, url: &str);
    /// 每帧调用：把已完成的请求搬出来。
    ///
    /// 返回 `(url, Result<bytes, error>)`。SDK 负责把结果送回对应的
    /// 等待者——平台层不需要知道谁在等。
    fn poll(&self) -> Vec<(String, Result<Vec<u8>, String>)>;
}
```

关键在于：**`poll` 而不是回调**。回调会把平台层的线程模型泄露给 SDK；轮询让 SDK 三端行为一致，也让测试可以完全同步地驱动（塞一个 `MockFetcher` 进去）。

## Runtime 的公开接口

```rust
pub struct Runtime {
    engine: Engine,
    input: InputController,
    streamer: TileStreamer,
}

impl Runtime {
    /// 装配。`fetcher` 为 `None` 时只用本地/内置数据。
    pub fn new(config: RuntimeConfig, fetcher: Option<Box<dyn HttpFetcher>>) -> Result<Self>;

    /// 每帧调用一次：推进下载、推进动画。
    ///
    /// 返回需要 redraw 与否——静止且无下载时返回 false，
    /// 平台层据此跳过重绘（省电）。
    pub fn tick(&mut self) -> TickResult;

    /// 产生一帧。内部先调用 `tick` 保证数据是最新的。
    pub fn update(&mut self, width: u32, height: u32) -> Result<FrameState>;

    /// 输入事件入口。平台层只负责把原生事件翻译成这几条。
    pub fn on_input(&mut self, event: InputEvent);

    /// 相机飞行到指定位置（动画）。
    pub fn fly_to(&mut self, target: CameraTarget, duration: Duration);
}

/// 与平台无关的输入事件。
///
/// 刻意**不**包含「鼠标左键」「TouchPhase」这类平台概念——
/// 那些由平台层翻译：
/// - winit `MouseInput(Left)` → `InputEvent::DragStart { kind: Pan }`
/// - winit `Touch(Started)`   → `InputEvent::DragStart { kind: Pan }`（单指）
/// - winit `MouseWheel`       → `InputEvent::Zoom { ticks }`
/// - JS `wheel`               → 同上
pub enum InputEvent {
    /// 开始拖拽。
    DragStart { kind: DragKind, at: (f64, f64) },
    /// 拖拽中移动。
    DragMove { at: (f64, f64) },
    /// 结束拖拽。
    DragEnd,
    /// 缩放（正数拉远、负数拉近）。
    Zoom { delta: f64 },
}

/// 拖拽的语义，与设备无关。
pub enum DragKind {
    /// 旋转视角（heading/pitch）。
    Orbit,
    /// 平移地球（移动视线中心）。
    Pan,
}
```

**`DragKind` 的判定留在平台层**，因为「左键是 Orbit、单指是 Pan」是平台惯例；但**执行**（增量换算、状态机、增量上限）在 SDK 里，这才是代码量的大头。

## 三端示例的最终形态

### Web（`index.html`）

```js
import { Runtime } from './pkg/earth_wasm.js';

const rt = Runtime.create({ tiles: DEFAULT_TILES });
// SDK 回调：需要下载什么
rt.set_fetch_hook((url) => fetch(url).then(r => r.arrayBuffer())
  .then(b => rt.deliver_bytes(url, new Uint8Array(b)))
  .catch(e => rt.deliver_error(url, String(e))));

canvas.addEventListener('pointerdown', e => rt.input_drag_start('pan', e.offsetX, e.offsetY));
canvas.addEventListener('pointermove', e => rt.input_drag_move(e.offsetX, e.offsetY));
canvas.addEventListener('pointerup',   () => rt.input_drag_end());
canvas.addEventListener('wheel', e => rt.input_zoom(-e.deltaY / 100));

function loop() {
  if (rt.update(w, h)) { /* 状态栏 */ }
  requestAnimationFrame(loop);
}
```

### 原生（`apps/earth-viewer`）

```rust
let mut rt = Runtime::new(config, Some(Box::new(NativeFetcher::new())))?;
// winit 事件直接翻译
WindowEvent::MouseInput { state, button, .. } => rt.on_input(InputEvent::DragStart {
    kind: DragKind::from_mouse(button)?, at: pos,
}),
WindowEvent::CursorMoved { position, .. } => rt.on_input(InputEvent::DragMove { at: position.into() }),
WindowEvent::MouseWheel { delta, .. } => rt.on_input(InputEvent::Zoom { delta: ticks(delta) }),
```

### Android

与原生完全相同——`Touch` 翻译成 `DragStart/DragMove/DragEnd`，捏合由 SDK 内的 `PinchTracker` 处理（平台层只喂多指位置）。

## 这个设计刻意不做的事

1. **不内置 HTTP 客户端**。原生用什么 HTTP 库是使用者的选择；SDK 只认 `HttpFetcher`。
2. **不内置窗口/事件循环**。那属于 `earth-platform`。
3. **不解析 URL 参数**。那是示例的事。
4. **不在 SDK 里写死任何瓦片服务地址**。默认值放在示例里。
5. **不做 UI**。状态栏、按钮全部在示例。

## 迁移步骤与风险

1. 新建 `crates/earth-runtime`，先把 `InputController` 搬进去——它已有完整测试（6 条手势测试），搬迁后测试跟着走。
2. 再搬 `TileStreamer`。JS 里的模板展开、在飞限制原样翻译成 Rust，加单元测试。
3. 三端入口各改一遍，示例缩短。
4. 全量测试 + 三端实测。

**风险**：`pending_tiles` 这类 wasm 导出函数是 JS 直接调用的，改成 SDK 内部逻辑后导出签名会变——需要同步改 `build_web.sh` 的导出校验（那个脚本会比对 Rust 的 `#[wasm_bindgen]` 与 JS 的 `export function`）。

## 落地情况

设计已全部实现（2026-12-12），两点当时的疑问后来都定了：

1. **独立 crate**：`crates/earth-runtime` 独立存在。`earth-engine` 保持「纯数据与
   逻辑」，runtime 承担「时间推进、下载调度」这类有状态驱动逻辑。
2. **原生 HTTP 后端用 `ureq`**，通过 `HttpFetcher` trait 注入，SDK 本身不认识它。

实际接口与本文设计的差异，只在于多了一个 `ImageDecoder`（解码器也做成注入式）——
这一点写设计时漏了，实现时才发现 SDK 内置解码器等于给所有平台选一种最慢的方案。

**还没做的迁移**见 [`roadmap.md`](roadmap.md) 第一节 1.6~1.11：原生示例与 Android
仍然各维护一份 `DragButton` / `TouchTracker`，`wasm.rs` 的地形与 3D Tiles 下载
也还没进 SDK。
