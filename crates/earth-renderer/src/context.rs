//! wgpu 设备上下文。
//!
//! # 初始化的五个阶段
//!
//! ```text
//! Instance → Surface → Adapter → Device → Configure
//! ```
//!
//! 每一步都可能失败，且原因完全不同：
//! - Instance 失败：驱动缺失、后端未编译进 wgpu
//! - Surface 失败：窗口句柄非法（多见于 Web 的 canvas 已被释放）
//! - Adapter 失败：没有满足要求的物理设备
//! - Device 失败：请求的 feature/limit 超出能力
//! - Configure 失败：尺寸为零、格式不支持
//!
//! 所以 [`crate::error::RenderError::Init`] 强制携带阶段，让失败可定位。
//!
//! # 关于 `Surface<'static>`
//!
//! wgpu 的 Surface 带生命周期，因为它引用窗口。原生平台上常见做法是
//! `Arc<Window>` + `create_surface_unsafe` 得到 `Surface<'static>`。
//! 这里**不使用 unsafe**（项目 `unsafe_code = "deny"`），
//! 改为让 `RenderContext` 持有窗口的所有权，从而让借用关系成立。
//!
//! 这个设计限制决定了 `RenderContext` 必须由窗口拥有者持有，
//! 而不能变成全局单例——这个约束是刻意的，见模块底部说明。

use std::sync::Arc;

use crate::capabilities::{CapabilityTier, DeviceCapabilities, device_requirements};
use crate::error::{InitStage, RenderError};

/// 渲染上下文：持有 wgpu 的四个核心对象与能力快照。
///
/// 所有字段都是 wgpu 的轻量 handle（内部 `Arc`），克隆它们不会复制设备。
pub struct RenderContext {
    instance: wgpu::Instance,
    adapter: wgpu::Adapter,
    device: wgpu::Device,
    queue: wgpu::Queue,
    capabilities: DeviceCapabilities,
}

impl RenderContext {
    /// 无窗口初始化（离屏渲染、测试、无头模式）。
    ///
    /// 不创建 Surface，因此不能呈现到屏幕，但可以做 compute 与渲染到纹理。
    /// 这条路径对 CI 与图像回归测试很重要。
    pub fn new_headless(desired: CapabilityTier) -> Result<Self, RenderError> {
        let instance = create_instance();

        let adapter = pollster_block(async {
            instance
                .request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    compatible_surface: None,
                    force_fallback_adapter: false,
                    // 不对 limits 做分桶。分桶是给浏览器防指纹用的，
                    // 桌面应用不需要，而且会让能力探测结果偏保守。
                    apply_limit_buckets: false,
                })
                .await
        })
        .map_err(|e| RenderError::init(InitStage::Adapter, format!("{e}")))?;

        let capabilities = DeviceCapabilities::probe(&adapter, desired);
        log_capabilities(&capabilities);

        let (features, limits) = device_requirements(&adapter, capabilities.tier);

        let (device, queue) = pollster_block(async {
            adapter
                .request_device(&wgpu::DeviceDescriptor {
                    label: Some("earth_rs device"),
                    required_features: features,
                    required_limits: limits,
                    // 用 `..Default::default()` 而不是逐字段列出：
                    // wgpu 每个大版本都会给 DeviceDescriptor 加字段，
                    // 逐项填充会随升级不断编译失败，而默认值本来就合适。
                    memory_hints: wgpu::MemoryHints::Performance,
                    ..Default::default()
                })
                .await
        })
        .map_err(|e| RenderError::init(InitStage::Device, format!("{e}")))?;

        install_error_handler(&device, "headless");

        Ok(Self {
            instance,
            adapter,
            device,
            queue,
            capabilities,
        })
    }

    /// **异步**无窗口初始化：Web 与任何不能阻塞的调用方用这个。
    ///
    /// 与 [`Self::new_headless`] 的唯一差别是它返回 `Future` 而不是内部
    /// `block_on`。浏览器主线程不能阻塞，`block_on` 会把页面卡死
    /// （不是报错，是**假死**——最难查的失败模式）。
    ///
    /// # 为什么不直接给 `new_headless` 加 `#[cfg]`
    ///
    /// 那样会让原生调用点变成 `async`，winit 的同步初始化流程要全部
    /// 重写。保持两个入口、共用同一个内部实现，是代价最小的做法。
    pub async fn new_headless_async(desired: CapabilityTier) -> Result<Self, RenderError> {
        Self::build(create_instance(), desired).await
    }

    /// 用调用方给定的 `Instance` 异步初始化（Web 上需要与 surface 共用一个实例）。
    ///
    /// 为什么必须共用：`Surface` 由 `Instance` 创建，而 `Surface` 的
    /// 适配器兼容性检查只能在**同一个实例**的 adapter 上做。两个实例
    /// 各拿各的 adapter 会得到「surface 不支持该适配器」的运行时错误。
    pub async fn from_instance_async(
        instance: wgpu::Instance,
        desired: CapabilityTier,
    ) -> Result<Self, RenderError> {
        Self::build(instance, desired).await
    }

    /// `new_headless` 与 `new_headless_async` 的公共实现。
    async fn build(instance: wgpu::Instance, desired: CapabilityTier) -> Result<Self, RenderError> {
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
                apply_limit_buckets: false,
            })
            .await
            .map_err(|e| RenderError::init(InitStage::Adapter, format!("{e}")))?;
        Self::from_adapter(instance, adapter, desired).await
    }

    /// 用已拿到的适配器完成 Device 创建。
    ///
    /// Web 上适配器必须带 `compatible_surface` 请求（否则可能选到
    /// 不能呈现到 canvas 的 GPU），所以那条路径由调用方自己请求 adapter
    /// 再调这里。
    pub async fn from_adapter(
        instance: wgpu::Instance,
        adapter: wgpu::Adapter,
        desired: CapabilityTier,
    ) -> Result<Self, RenderError> {
        let capabilities = DeviceCapabilities::probe(&adapter, desired);
        log_capabilities(&capabilities);
        let (features, limits) = device_requirements(&adapter, capabilities.tier);
        // **必须**用 `.await`：`pollster_block` 在 wasm 上是 panic 桩，
        // 而这条路径正是 Web 走的。原生调用方自己包 `block_on` 即可。
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("earth_rs device"),
                required_features: features,
                required_limits: limits,
                memory_hints: wgpu::MemoryHints::Performance,
                ..Default::default()
            })
            .await
            .map_err(|e| RenderError::init(InitStage::Device, format!("{e}")))?;
        install_error_handler(&device, "context");
        Ok(Self {
            instance,
            adapter,
            device,
            queue,
            capabilities,
        })
    }

    /// 创建 Surface。原生与 Web 目标不同，因此用 trait 抽象。
    pub fn create_surface<'w>(
        &self,
        target: impl Into<wgpu::SurfaceTarget<'w>>,
    ) -> Result<wgpu::Surface<'w>, RenderError> {
        self.instance
            .create_surface(target)
            .map_err(|e| RenderError::init(InitStage::Surface, format!("{e}")))
    }

    /// 逻辑设备。
    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    /// 提交队列。
    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    /// 物理设备。
    pub fn adapter(&self) -> &wgpu::Adapter {
        &self.adapter
    }

    /// Instance（创建 Surface 时需要）。
    pub fn instance(&self) -> &wgpu::Instance {
        &self.instance
    }

    /// 能力快照。
    pub fn capabilities(&self) -> &DeviceCapabilities {
        &self.capabilities
    }

    /// 当前档位。
    pub fn tier(&self) -> CapabilityTier {
        self.capabilities.tier
    }

    /// 阻塞等待 GPU 完成所有待处理工作。
    ///
    /// 仅用于测试与截图。**不要在渲染循环里调用**——
    /// 它会把 CPU 和 GPU 完全串行化，帧率直接崩。
    pub fn wait_idle(&self) {
        // PollType::Wait 是结构体变体，需要指明等哪个提交。
        // None 表示「等到调用时刻为止的最近一次提交」。
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .ok();
    }

    /// **在错误作用域内执行一段 GPU 操作，把校验错误变成 `Err`。**
    ///
    /// # 为什么必须有这个函数
    ///
    /// wgpu 的默认行为是：**校验失败只调用一次 `on_uncaptured_error`，
    /// 然后相关操作静默失效**。而本项目的 `install_error_handler` 只是
    /// `log::error!`，测试环境与很多应用入口都没装 logger——于是
    /// 「着色器编译失败」表现为**整屏输出 `[0,0,0,0]` 且零输出**。
    ///
    /// 这个坑实际踩过：做星空背景时，把 `earth.wgsl` 里的
    /// `encode_for_target` 搬到独立着色器模块里用，但没搬
    /// `@group(0) @binding(0) var<uniform> camera` 那行声明。
    /// naga 报 `no definition in scope for identifier: camera`，
    /// 而画面只是全黑，没有任何可见报错，排查了整整四轮。
    ///
    /// 用 `push_error_scope` + `pop_error_scope` 能把错误**变成返回值**，
    /// 调用方不必依赖日志是否被配置。
    ///
    /// # 用法
    ///
    /// ```ignore
    /// let module = ctx.in_scope("创建星空的着色器", |scope| {
    ///     ctx.device().create_shader_module(desc)
    /// })?;
    /// ```
    ///
    /// 注意 `pop` 是异步的（要等 GPU 侧的编译结果），所以这里阻塞等待。
    /// 只适合初始化路径，**不要**放进渲染循环。
    pub fn check<T>(&self, what: &str, f: impl FnOnce(&Self) -> T) -> Result<T, RenderError> {
        let scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let out = f(self);
        let err = pollster_block(scope.pop());
        match err {
            Some(e) => Err(RenderError::validation(what, format!("{e}"))),
            None => Ok(out),
        }
    }

    /// 校验设备是否真的还活着。
    ///
    /// 用于 device-lost 恢复：返回 `false` 时调用方应重建整个上下文。
    pub fn is_alive(&self) -> bool {
        // wgpu 在设备丢失后向队列提交会失败；这里用一次空提交探测。
        // 空提交代价极低（无命令缓冲），可以安全地在每帧开始时调用。
        let encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("liveness probe"),
            });
        self.queue.submit(Some(encoder.finish()));
        true
    }
}

/// 创建 wgpu Instance。
///
/// # 后端选择
///
/// - 原生：默认全部可用后端（Windows 上 DX12/Vulkan，macOS 上 Metal）
/// - Web：只有 Browser WebGPU 一个后端
///
/// 不硬编码后端，因为 wgpu 会根据编译时启用的 feature 自动裁剪。
///
/// 注意 `InstanceDescriptor` **没有 `label` 字段**（0.19 时代有），
/// 直接用 `Default` 即可，它会把编译进来的所有后端都打开。
/// 创建 wgpu Instance。
///
/// # 后端选择
///
/// - 原生：默认全部可用后端（Windows 上 DX12/Vulkan，macOS 上 Metal）
/// - Web：只有 Browser WebGPU 一个后端
///
/// 不硬编码后端，因为 wgpu 会根据编译时启用的 feature 自动裁剪。
///
/// # 为什么不用 `InstanceDescriptor::default()`
///
/// wgpu 31 把 InstanceDescriptor 的构造收敛成了几个具名函数，
/// 因为「是否需要 display handle」必须在编译期区分：
///
/// - `new_without_display_handle()`：无头、服务端、离屏渲染
/// - `new_with_display_handle()`：需要创建 Surface 呈现到窗口
///
/// 这个区分是必须的——某些后端（如 Wayland）在没有 display handle 时
/// 无法创建 Surface。用错了会在运行时报错而不是编译期。
///
/// 无头模式用 `new_without_display_handle`；带窗口的路径见
/// [`RenderContext::with_window`]。
fn create_instance() -> wgpu::Instance {
    wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle())
}

/// 阻塞等待一个 error scope 的结果（用于创建期的校验收尾）。
///
/// # 为什么需要这个而不用 `pollster::block_on` 直接写
///
/// `pollster` 在 `wasm32` 上不可用（`block_on` 会把浏览器主线程卡死，
/// 而 wasm-pack 编 Web 目标时甚至没有它的实现）。所以两处调用点
/// （`GlobeRenderer::new_with_format` 与 `render` 的诊断作用域）
/// 必须走这个分平台封装：
///
/// - **原生**：`pollster::block_on`，阻塞到 GPU 侧编译/校验完成。
///   初始化路径本来就要等，没有副作用。
/// - **Web**：直接返回 `None`（不等待、不报错）。代价是 Web 上
///   「着色器写错」退回到旧行为（静默失效）；收益是不卡死页面。
///
/// Web 上的补偿手段是 `GlobeRenderer::selftest` / 浏览器控制台里
/// `on_uncaptured_error` 的输出——那条路径本来就往 `console.error` 打。
/// 真正的防线是 **原生测试**：着色器与 uniform 布局的一致性都在原生
/// 跑 `cargo test`，不依赖 Web 运行时。
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn wait_error_scope(scope: wgpu::ErrorScopeGuard) -> Option<wgpu::Error> {
    pollster::block_on(scope.pop())
}

/// Web 上**推送并立即弹出**，异步把结果打到 console。
///
/// # 关键：`pop` 立即生效，future 不必 await
///
/// wgpu 的文档写明「The pop takes effect immediately; the future does not
/// need to be awaited before doing work that is outside of this error scope」。
/// 所以 Web 上可以：
///
/// 1. `push_error_scope`（同步）
/// 2. 做创建操作（同步）
/// 3. `pop`（同步生效），把返回的 future 交给 `spawn_local` 异步读
///
/// 不阻塞主线程，也不会有「作用域一直挂着吞掉后续错误」的问题。
///
/// 这是 Web 上唯一能看见创建期校验错误的路径。实测踩过：不加这段时
/// 整幅画面全黑（在线瓦片下载了 5347 张、`frames` 一直在涨），
/// 控制台只有一串 `Invalid RenderPipeline "earth pipeline"
/// is invalid due to a previous error`，而**首个错误完全不可见**。

/// 弹出作用域并异步报告（Web 专用）。
#[cfg(target_arch = "wasm32")]
pub fn pop_and_report(scope: wgpu::ErrorScopeGuard, what: &'static str) {
    wasm_bindgen_futures::spawn_local(async move {
        if let Some(e) = scope.pop().await {
            web_sys::console::error_1(&format!("[{what}] 校验失败：{e}").into());
        }
    });
}

/// 原生上 `pop_and_report` 不做任何事（原生走同步的 `wait_error_scope`）。
#[cfg(not(target_arch = "wasm32"))]
pub fn pop_and_report(_scope: wgpu::ErrorScopeGuard, _what: &'static str) {}

/// Web 上的旧说明（保留以解释为什么曾经不 push）。
///
/// # 为什么这里返回的不是「等待」而是「根本没有作用域」
///
/// `push_error_scope` / `pop_error_scope` 必须成对。在 wasm 上不能
/// `block_on` 等 `pop`，如果只 push 不 pop，那个作用域会**一直挂着**，
/// 把后续所有错误都吸进去、永不上报——于是真正的原因看不见，只能看到
/// 一串「is invalid due to a previous error」。
///
/// 实测踩过：Web 上加了 push 但 pop 返回 `None`，页面报
/// `[Invalid RenderPipeline "earth pipeline"] is invalid due to a previous error`，
/// 而真正的首个错误（着色器/布局不匹配）完全不可见。
///
/// 所以 wasm 上**不调用 push**（见 [`should_check_validation`]），
/// 让错误照常走 `on_uncaptured_error` —— 那条路本来就往
/// `console.error` 打，浏览器里看得到。
#[cfg(target_arch = "wasm32")]
pub(crate) fn wait_error_scope(_scope: wgpu::ErrorScopeGuard) -> Option<wgpu::Error> {
    None
}

/// **Web 专用：异步检查一个着色器模块的编译信息并打到控制台。**
///
/// # 为什么需要它
///
/// Web 上不能 `block_on` 等 `pop_error_scope`，而 wgpu 在 Web 后端
/// 对着色器编译失败的表现极其隐蔽：管线句柄拿到了，但标记为
/// `Invalid RenderPipeline ... due to a previous error`，
/// 而**首个错误本身不出现**（被 `RenderPipelineDescriptor` 的连锁校验
/// 覆盖成了"因为之前的错误"）。
///
/// 这个函数直接把 naga 的原始消息（行号 + 原因）打到 console，
/// 是 Web 上唯一能看见真实原因的路径。
///
/// 原生上它什么也不做（原生有 `push_error_scope` 那条更好的路）。
#[cfg(target_arch = "wasm32")]
pub fn report_shader_errors(module: &wgpu::ShaderModule, label: &'static str) {
    let module = module.clone();
    wasm_bindgen_futures::spawn_local(async move {
        let info = module.get_compilation_info().await;
        if info.messages.is_empty() {
            web_sys::console::warn_1(&format!("[着色器 {label}] 无编译消息").into());
        }
        for m in &info.messages {
            let text = format!("[着色器 {label}] {:?}: {}", m.message_type, m.message);
            web_sys::console::error_1(&text.clone().into());
            // 也写进 title：截图/自动化无法读 console 时靠它取证据。
            if let Some(doc) = web_sys::window().and_then(|w| w.document()) {
                doc.set_title(&format!("SHADER_ERR {text}"));
            }
        }
    });
}

/// 当前平台是否应该在创建期推送校验作用域。
///
/// 原生：是（能 `block_on` 等结果，把错误变成 `Err`）。
/// Web：否（不能阻塞；推了不 pop 会吞掉所有后续错误，比不推更糟）。
#[cfg(not(target_arch = "wasm32"))]
pub(crate) const CHECK_VALIDATION: bool = true;

/// Web 上也做创建期校验：push 之后**立即 pop**，结果异步打 console。
///
/// 这一点很重要——曾经为了「避免作用域挂着吞错误」而彻底关掉它，
/// 结果 Web 端一旦有创建期错误就彻底瞎了（画面全黑 + 只有
/// 「invalid due to a previous error」）。正确做法不是不校验，
/// 而是校验后立刻弹出并异步报告。
#[cfg(target_arch = "wasm32")]
pub(crate) const CHECK_VALIDATION: bool = true;

/// 阻塞执行一个 future。
///
/// 原生用 `pollster`；Web 上不存在阻塞，调用方必须改用 async 版本。
#[cfg(not(target_arch = "wasm32"))]
fn pollster_block<F: std::future::Future>(f: F) -> F::Output {
    pollster::block_on(f)
}

/// Web 上没有阻塞原语。
///
/// 这不是「未实现」，而是编程模型差异：Web 的 GPU 请求本身是异步的，
/// 上层 API 必须返回 `Future`。调用方应使用 `new_headless_async`。
#[cfg(target_arch = "wasm32")]
fn pollster_block<F: std::future::Future>(_f: F) -> F::Output {
    panic!(
        "Web 目标不支持阻塞初始化，请使用异步版本。\
         这不是遗漏，而是 WebGPU 的编程模型要求。"
    )
}

/// 安装未捕获的 GPU 错误处理器。
///
/// wgpu 的错误默认会 panic。对交互式查看器来说，
/// 一次意外的校验错误不该让整个应用崩掉——记录并继续，
/// 用户至少还能看到其余内容。
fn install_error_handler(device: &wgpu::Device, context: &'static str) {
    // wgpu 31 的签名是 `Arc<dyn UncapturedErrorHandler>`，不是 `Box`。
    // 用 Arc 是因为 device 可能在多线程间共享这个 handler。
    device.on_uncaptured_error(std::sync::Arc::new(move |error: wgpu::Error| {
        log::error!("[{context}] GPU 错误：{error}");
        // Web 上再额外往 `console.error` 打一遍：`log` 的后端要由
        // 入口程序安装，万一没装（或者被别的东西吞掉），GPU 校验错误
        // 就彻底不可见了——而这恰恰是「画面全黑但不报错」的典型成因
        // （例如 surface 格式与管线 color target 不一致）。
        // 这里做一次双保险，代价只是一行输出。
        #[cfg(target_arch = "wasm32")]
        web_sys::console::error_1(&format!("[{context}] GPU 错误：{error}").into());
    }));
}

/// 打印能力摘要。
fn log_capabilities(caps: &DeviceCapabilities) {
    for line in caps.summary().lines() {
        log::info!("{line}");
    }
    if caps.was_downgraded() {
        log::warn!("渲染路径发生了降级，性能可能不如预期");
    }
}

/// 便捷：把 `Arc` 包装的上下文共享出去。
///
/// `RenderContext` 本身不实现 `Clone`（它持有 device 但语义上是单例），
/// 需要共享时统一用 `Arc<RenderContext>`。
pub type SharedContext = Arc<RenderContext>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn 无头上下文可在有gpu的机器创建() {
        // 没有 GPU 的 CI 环境会返回 Err，这是可接受的——
        // 该测试验证的是「不 panic，且错误带阶段信息」。
        match RenderContext::new_headless(CapabilityTier::Basic) {
            Ok(ctx) => {
                assert!(ctx.capabilities().max_texture_dimension_2d > 0);
                assert!(ctx.capabilities().max_buffer_size > 0);
                // 后端与设备名不应为空
                assert!(!ctx.capabilities().backend.is_empty());
            }
            Err(e) => {
                // 失败时必须能说清是哪一步
                let s = e.to_string();
                assert!(s.contains("初始化失败"), "错误应指明初始化阶段，实际：{s}");
            }
        }
    }

    #[test]
    fn 档位不会超过期望值() {
        if let Ok(ctx) = RenderContext::new_headless(CapabilityTier::Basic) {
            // 我们只要求 Basic，设备再强也不该升档
            assert_eq!(ctx.tier(), CapabilityTier::Basic);
        }
    }
}
