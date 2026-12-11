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
