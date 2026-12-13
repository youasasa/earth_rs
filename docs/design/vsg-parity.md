# VSG 机制对照表（第一任务：通用渲染引擎）

> 依据：`vsg-dev/VulkanSceneGraph` 的 `master` 分支头文件源码（2026-12-13 抓取）。
> 每一条都附 VSG 的原始声明，便于核对。**凡是本文件没列出的 VSG 机制，
> 就是本项还没对齐，不要假设已经做到。**

---

## 0. 一句话概括 VSG

> VSG 把场景图**遍历成一条扁平的 `Command` 列表**，再一次性提交。

```cpp
class Command {
    virtual void record(CommandBuffer& commandBuffer) const = 0;   // 一条 vkCmd*
};
```

这是整个引擎的心脏。渲染不是「遍历时就画」，而是「遍历时**收集命令**」，
最后统一 record。好处：

- 命令可以先**排序/合并**（状态最小化）再执行
- 后端无关（`Command` 只依赖 `CommandBuffer` 抽象）
- VSG 里还能多线程 record（每个 `CommandBuffer` 独立）

### 本项目的一条硬约束：**不能依赖多线程 record**

VSG 在多线程 record 上是自由的（Vulkan 的 `VkCommandBuffer` 可跨线程）。但
**WebGPU 不行**：`GPUDevice` / `GPUQueue` / `GPUCommandEncoder` 都是
**单线程对象**，不能跨 Worker 共享。

所以本项目的 `Command` 抽象必须满足：

- **允许**顺序 record（三端通用路径，必须有）
- **不依赖**多线程（不能把「每个 worker 各录一份」当成架构前提）

排序/合并仍然可以做——那是单线程内对命令列表重排，与多线程无关。

**本项目的差距**：`SceneRenderer::draw` 是「边遍历边 `pass.draw_indexed()`」，
没有命令收集阶段，因此无法排序、无法多线程。

---

## 1. 场景图节点体系

| VSG 类 | 职责 | 本项目 |
| --- | --- | --- |
| `vsg::Node` | 基类：`boundingSphere` / `getBound()` / `traverse()` | `render_core::Node` |
| `vsg::Group` | `children` 容器 | 同上（`children: Vec<Handle>`） |
| `vsg::MatrixTransform` | 带 4×4 变换的组 | `Node.local_transform` |
| **`vsg::StateGroup`** | **带渲染状态的组** | **完全没有** |
| `vsg::DepthSorted` | 标记子树进深度排序 bin | 没有 |
| `vsg::Switch` | 按 mask 开关子节点 | 没有（只有 `visible` bool） |
| `vsg::LOD` / `PagedLOD` | 距离切换 / 分页加载 | 没有（GIS 层需要） |
| `vsg::Geometry` | 叶子：顶点/索引 | `render_core::Geometry` |
| `vsg::Command` | 叶子：单条命令 | 没有 |

### `StateGroup` 的行为（原文）

```cpp
/// StateGroup is a Group node that manages a list of StateCommands that are used
/// during the RecordTraversal for applying state to subgraphs.
/// When the RecordTraversal encounters the StateGroup its StateGroup::stateCommands
/// are pushed to the appropriate vsg::State stacks and when a Command is encountered
/// during the RecordTraversal the current head of these State stacks are applied.
/// After traversing the StateGroup's subgraph the StateGroup::stateCommands are popped
/// from the vsg::State stacks.
class StateGroup : public Inherit<Group, StateGroup> {
    StateCommands stateCommands;
    ref_ptr<ArrayState> prototypeArrayState;
};
```

**关键**：状态是**栈式继承**的。进入 `StateGroup` 就 push，离开就 pop。
子节点自动继承父节点的状态。

> 这正是「材质」该走的路：材质不是挂在 Geometry 上，而是挂在
> `StateGroup` 上，多个 Geometry 共享一个 StateGroup 就共享材质。

**本项目现状**：`Geometry.material: Handle` —— 每个几何直接引用材质。
没有继承、没有共享、没法「切材质只改一处」。

---

## 2. `StateCommand`：状态也是命令

```cpp
class StateCommand : public Inherit<Object, StateCommand> {
    uint32_t slot = 0;
};
```

子类（`vsg::commands::*`）：

- `BindPipeline` —— 绑定管线
- `BindDescriptorSet` —— 绑定描述符集（uniform / 纹理）
- `BindVertexBuffers` —— 绑定顶点缓冲
- `BindIndexBuffer` —— 绑定索引缓冲
- `PushConstants` / `SetViewport` / `SetScissor`

**关键设计**：状态**不是**管线的属性，而是**独立的命令节点**。
所以「同一个管线 + 不同描述符集」是两条独立的命令，可以自由组合。

**本项目现状**：`SceneRenderer` 里把 `set_bind_group` / `set_vertex_buffer`
写死在 `draw` 循环里，无法单独排序或复用。

---

## 3. `RecordTraversal`：遍历 + 剔除 + 记录

```cpp
class RecordTraversal : public Object {
    Mask traversalMask = MASK_ALL;
    float intensityMinimum = 0.001f;      // 光照强度阈值

    ref_ptr<RecordedCommandBuffers> recordedCommandBuffers;
    State* getState();                    // 当前 State（含投影/模型视图矩阵）
    CommandBuffer* getCommandBuffer();

    // 场景图节点
    void apply(const Group&);
    void apply(const StateGroup&);
    void apply(const LOD&);
    void apply(const DepthSorted&);
    void apply(const Switch&);
    // 叶子
    void apply(const Geometry&);
    // **光照是场景图节点**
    void apply(const Light&);
    void apply(const AmbientLight&);
    void apply(const DirectionalLight&);
    void apply(const PointLight&);
    void apply(const SpotLight&);
    // 变换
    void apply(const MatrixTransform&);

    void addToBin(int32_t binNumber, double value, const Node* node);
    void clearBins();
    std::vector<std::pair<int32_t, NodePath>> bins;
};
```

### 三个必须对齐的机制

**① 视锥剔除在遍历里做**

`RecordTraversal` 不只是遍历——它**同时做视锥剔除**。节点不在视锥内就
不往下走，也不生成命令。

> 本项目现在**完全没有剔除**。地球引擎里瓦片几千个，不剔除会卡死。
> 相机相对渲染（RTC）也要靠这里的 `MatrixTransform` 叠出来。

**② `bins` 深度排序桶**

`addToBin(binNumber, depth, node)` —— 按 `binNumber` 分桶，桶内按
`depth` 排序。透明物体必须从远到近画，不透明物体从近到远（减少过绘制）。

**③ 光照是场景图节点，不是资源池**

`apply(const DirectionalLight&)` —— VSG 把灯当**节点**遍历，收集到
`ViewDependentState`，再统一传给着色器。

> **本项目现状**：`Light` 塞在 `Resources` 池里，`SceneRenderer` 里
> `resources.lights().find(...)` 手动取第一盏。这与 VSG 的机制**完全不同**，
> 注释里写的「对应 `vsg::DirectionalLight`」是**贴标签**（准则 6 明令禁止）。

---

## 4. `Viewer::compile` 与 `CommandGraph`

VSG 的帧流程（`Viewer::compile()`）：

```text
CommandGraph（含 View / Bin / 子图）
    ↓ accept(RecordTraversal)
RecordTraversal 遍历 → 填 bins → record 成 CommandBuffers
    ↓
按 CommandBuffer 顺序 submit
```

`vsg::View` 负责：视锥、视口、`ViewDependentState`（含收集到的灯光）。

---

## 5. 与 Cesium 的分工（准则 6）

| 参照 | 决定什么 | 本项目已对齐的 |
| --- | --- | --- |
| **VSG** | 场景图、命令图、GPU 抽象 | `Arena+Handle` 场景图、`Gpu` trait |
| **Cesium** | 屏幕上的效果、默认值、交互手感 | `CameraController` 的 pan/zoom 系数 |

**未对齐的 VSG 机制（按重要性）**：

1. **`Command` 抽象 + 命令列表** —— 整个渲染架构的基础缺失
2. **`StateGroup` 状态栈** —— 材质共享与继承
3. **视锥剔除** —— 性能必需
4. **`Light` 作为场景节点** —— 当前是资源池里的死数据
5. **`bins` 深度排序** —— 透明物体
6. **`LOD` / `PagedLOD`** —— GIS 层需要（第二任务）

---

## 6. 建议的实施顺序

**不做**：现在调光源方向向量（那是给临时着色器调参，
等材质系统落地后整个着色器都会重写）。

**要做，按依赖顺序**：

| 阶段 | 内容 | 为什么排这个位置 |
| --- | --- | --- |
| **A** | `Command` 抽象 + 命令收集 | 一切的基础；没有它后面全是补丁 |
| **B** | `StateGroup` + 状态栈 | 材质能在 A 之上自然表达 |
| **C** | 材质 → 状态命令 | 把 `Material` 接进管线 |
| **D** | 视锥剔除（在遍历里） | 依赖 A（剔除影响生成哪些命令） |
| **E** | `Light` 改成场景节点 | 依赖 B（灯光进 `ViewDependentState`） |
| **F** | `bins` 深度排序 | 依赖 A |

---

## 附：本项缺口的自查清单

每完成一个阶段，回来在对应行打勾，并写明「对齐到 VSG 的哪个文件/类」。

- [x] A. `Command` trait + `CommandBuffer` → `crates/render-core/src/command.rs`，逐项对应 `vsg::commands::*`
- [x] B. `StateGroup` 节点 + `State` 栈 → `crates/render-core/src/state.rs` + `Payload::StateGroup`
  - `StateStack` / `StateStacks` 逐项对照 `include/vsg/vk/State.h`
  - 遍历逻辑对照 `RecordTraversal::apply(const StateGroup&)` 的
    `push → traverse → pop`
  - **已知差异**：VSG 的 `Geometry` 可以完全靠状态栈提供材质；本项目的
    `Geometry::material` 是必填 `Handle`，表达不了「无材质」。所以当前
    几何自带材质总是优先，`StateGroup` 只在几何没有材质句柄时生效。
    要完全对齐需把 `Geometry::material` 改成 `Option<Handle>`。
- [x] C. `Material` → `BindDescriptorSet` 命令
- [x] D. 遍历时视锥剔除 → `Scene::visible_geometries_culled` + `Camera::sphere_visible`，对应 `vsg::CullGroup`
- [x] E. `Light` 作为场景节点 → `Payload::Light` + `Scene::collect_lights`，对应 `vsg::DirectionalLight`/`vsg::AmbientLight`
- [x] F. `bins` 深度排序桶 → `crates/render-core/src/bins.rs`，逐行对照 `include/vsg/nodes/Bin.h` + `src/vsg/nodes/Bin.cpp`
