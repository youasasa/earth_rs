//! 设备能力探测与渲染路径分级。
//!
//! # 为什么需要分级而不是「全开」
//!
//! 常见错误是创建 Device 时把所有 `adapter.features()` 都请求一遍。
//! 后果有两个：
//!
//! 1. **Web 上直接失败**：WebGPU 的 `GPUDevice` 只暴露有限的 feature 集，
//!    多要一个不存在的就整个初始化失败。
//! 2. **无法预期行为**：设备恰好支持某 feature 就让某条代码路径生效，
//!    换台机器表现不同，bug 无法复现。
//!
//! 正确做法是**声明我们真正需要什么**，然后验证设备是否满足；
//! 不满足就降级到下一档，降级也做不到才报错。
//!
//! # 三档渲染路径
//!
//! | 档位 | 内容 | 条件 |
//! |---|---|---|
//! | [`CapabilityTier::Basic`] | CPU 剔除 + 普通 draw_indexed | WebGPU 最低要求即可 |
//! | [`CapabilityTier::Batched`] | 共享几何 + 实例化 | 支持实例化与足够的缓冲绑定 |
//! | [`CapabilityTier::Compute`] | GPU 剔除 + 间接绘制 | 支持 compute + indirect |
//!
//! 档位只降不升：探测到 `Compute` 就说明 `Basic` 的能力也具备。
//! 代码里按「至少是哪一档」判断，不要按「正好是哪一档」判断——
//! 后者会在跨设备时出现漏判。

use std::fmt;

/// 渲染路径档位。
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum CapabilityTier {
    /// 基础路径：CPU 剔除，每个物体一次 `draw_indexed`。
    ///
    /// 这是**必须支持**的底线。任何满足 WebGPU 最低要求的设备都能跑。
    Basic = 0,
    /// 批处理路径：共享几何的实例化绘制。
    ///
    /// 地球表面的瓦片、点云的粒子都走这条路径，
    /// 能把绘制调用数从数千降到数十。
    Batched = 1,
    /// GPU 驱动路径：compute 剔除 + 间接绘制。
    ///
    /// 剔除在 GPU 上做，CPU 完全不参与。适合十万级粒子的点云。
    Compute = 2,
}

impl CapabilityTier {
    /// 可读名称。
    pub fn label(self) -> &'static str {
        match self {
            Self::Basic => "基础（CPU 剔除）",
            Self::Batched => "批处理（实例化）",
            Self::Compute => "GPU 驱动（compute + 间接）",
        }
    }

    /// 是否至少达到某档。
    ///
    /// **判断能力时应该用这个，而不是 `==`。**
    pub fn at_least(self, other: Self) -> bool {
        self >= other
    }
}

impl fmt::Display for CapabilityTier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

/// 探测得到的设备能力快照。
///
/// 保存的是**决策结果**而非原始 `wgpu::Features`：
/// 上层只需要知道「能不能做 GPU 剔除」，不需要知道具体依赖哪个 feature bit。
#[derive(Debug, Clone)]
pub struct DeviceCapabilities {
    /// 后端名称，例如 `Dx12`、`Vulkan`、`Metal`、`Browser WebGPU`。
    pub backend: String,
    /// 设备名称。
    pub device_name: String,
    /// 设备类型（独显 / 核显 / 软件模拟）。
    pub device_type: String,
    /// 实际启用的渲染档位。
    pub tier: CapabilityTier,
    /// 纹理尺寸上限（单边像素）。
    pub max_texture_dimension_2d: u32,
    /// 单个缓冲区大小上限（字节）。
    pub max_buffer_size: u64,
    /// 每帧可用 uniform 缓冲总量（字节）。
    pub max_uniform_buffer_binding_size: u64,
    /// 是否支持 `multi_draw_indirect_count`（桌面专有）。
    ///
    /// 有它就能一次提交几千个绘制调用只用一个命令；
    /// 没有则要退化成固定数量间接绘制 + `instance_count = 0` 表示剔除。
    pub supports_multi_draw_indirect_count: bool,
    /// 是否支持间接绘制的首实例偏移。
    ///
    /// 省掉一次绑定切换，但不是必需。
    pub supports_indirect_first_instance: bool,
    /// 降级过程中产生的说明。
    ///
    /// 空表示按最高可用档位运行。非空说明发生过降级，
    /// 原因应出现在启动日志里，否则用户无法理解为什么性能不如预期。
    pub notes: Vec<String>,
}

impl DeviceCapabilities {
    /// 由 wgpu 的 Adapter 探测能力。
    ///
    /// `desired` 是期望的档位。若设备不满足就自动降级，
    /// 并把降级原因记进 [`Self::notes`]。
    ///
    /// # 判定条件
    ///
    /// - `Basic`：无条件成立（WebGPU 规范保证）
    /// - `Batched`：`max_buffer_size >= 256MB` 且支持实例化所需的最小缓冲绑定数
    /// - `Compute`：具备 compute 管线 + 间接绘制 + storage buffer
    ///
    /// 这里刻意不用 feature bit 判断 compute——WebGPU 把 compute 定为核心能力，
    /// 只有 `INDIRECT_FIRST_INSTANCE` 这类才是可选。判据用 **limits** 更可靠。
    pub fn probe(adapter: &wgpu::Adapter, desired: CapabilityTier) -> Self {
        let info = adapter.get_info();
        let limits = adapter.limits();
        let features = adapter.features();
        let mut notes = Vec::new();

        // --- 逐档评估 ---
        let mut achieved = CapabilityTier::Basic;

        // Batched：需要足够的缓冲大小与绑定数量
        let batched_ok = limits.max_buffer_size >= 256 * 1024 * 1024
            && limits.max_storage_buffers_per_shader_stage >= 1;
        if batched_ok {
            achieved = CapabilityTier::Batched;
        } else if desired.at_least(CapabilityTier::Batched) {
            notes.push(format!(
                "期望批处理路径，但 max_buffer_size={} 或 storage buffer 不足",
                limits.max_buffer_size
            ));
        }

        // Compute：需要间接绘制 + 足够的 storage buffer
        // 注意 WebGPU 的 compute 是核心能力，但间接绘制的缓冲数量受限。
        let compute_ok = batched_ok
            && limits.max_storage_buffers_per_shader_stage >= 4
            && limits.max_compute_workgroup_size_x >= 64;
        if compute_ok {
            achieved = CapabilityTier::Compute;
        } else if desired.at_least(CapabilityTier::Compute) {
            notes.push(format!(
                "期望 GPU 剔除，但 storage buffers={} 或 workgroup size={} 不足",
                limits.max_storage_buffers_per_shader_stage, limits.max_compute_workgroup_size_x
            ));
        }

        // 取「设备能给」与「我们想要」的较小值
        let tier = achieved.min(desired);
        if tier < desired {
            notes.push(format!("已降级：{desired} → {tier}"));
        }

        Self {
            backend: format!("{:?}", info.backend),
            device_name: info.name,
            device_type: format!("{:?}", info.device_type),
            tier,
            max_texture_dimension_2d: limits.max_texture_dimension_2d,
            max_buffer_size: limits.max_buffer_size,
            max_uniform_buffer_binding_size: limits.max_uniform_buffer_binding_size,
            supports_multi_draw_indirect_count: features
                .contains(wgpu::Features::MULTI_DRAW_INDIRECT_COUNT),
            supports_indirect_first_instance: features
                .contains(wgpu::Features::INDIRECT_FIRST_INSTANCE),
            notes,
        }
    }

    /// 是否支持给定尺寸的纹理。
    ///
    /// 用于在申请影像瓦片时提前拒绝超大请求，
    /// 而不是等到 `create_texture` 失败才发现。
    pub fn supports_texture(&self, width: u32, height: u32) -> bool {
        let max = self.max_texture_dimension_2d;
        width <= max && height <= max && width > 0 && height > 0
    }

    /// 降级是否发生过。
    pub fn was_downgraded(&self) -> bool {
        !self.notes.is_empty()
    }

    /// 生成多行诊断摘要，适合在启动时打印一次。
    pub fn summary(&self) -> String {
        let mut s = String::new();
        s.push_str(&format!("后端: {} / {}\n", self.backend, self.device_name));
        s.push_str(&format!("设备类型: {}\n", self.device_type));
        s.push_str(&format!("渲染档位: {}\n", self.tier));
        s.push_str(&format!("纹理上限: {} px\n", self.max_texture_dimension_2d));
        s.push_str(&format!(
            "缓冲上限: {:.1} MB\n",
            self.max_buffer_size as f64 / (1024.0 * 1024.0)
        ));
        if !self.notes.is_empty() {
            s.push_str("降级说明:\n");
            for n in &self.notes {
                s.push_str(&format!("  - {n}\n"));
            }
        }
        s
    }
}

/// 构造创建 Device 时需要的 `Features` 与 `Limits`。
///
/// # 原则：只要真正需要的
///
/// 这里返回的 `Features` 必须与代码里实际用到的能力一一对应。
/// 多要一个 feature 在桌面可能没事（设备支持），在 Web 上却会直接失败。
///
/// `Limits` 用 `downlevel_webgl2_defaults()` 之外的起点：
/// 用 adapter 给的上限，但**不请求超过 WebGPU 基线太多的值**，
/// 避免在低端移动设备上申请失败。
pub fn device_requirements(
    adapter: &wgpu::Adapter,
    tier: CapabilityTier,
) -> (wgpu::Features, wgpu::Limits) {
    let available = adapter.features();
    let adapter_limits = adapter.limits();

    // 基础路径不需要任何可选 feature
    let mut required = wgpu::Features::empty();

    // 批处理与 GPU 剔除都只依赖 compute，而 compute 是 WebGPU 核心能力，
    // 不需要额外 feature bit。这里只在档位够时才考虑可选特性。
    if tier.at_least(CapabilityTier::Compute) {
        // 间接绘制的首实例偏移能省一次绑定切换，但不是必需，
        // 有就用，没有就不请求——避免因此导致初始化失败。
        if available.contains(wgpu::Features::INDIRECT_FIRST_INSTANCE) {
            required |= wgpu::Features::INDIRECT_FIRST_INSTANCE;
        }
    }

    // 深度纹理的 32 位浮点采样：Reverse-Z 需要高精度深度，
    // 但 DEPTH32_FLOAT_STENCIL8 在 WebGPU 里是可选的。
    // 不请求它也能用 Depth32Float，故不加入。

    // 限制：取 adapter 能力与我们的需求中的较小值。
    //
    // 用结构体初始化而不是先 Default 再逐字段赋值：
    // 后者在 wgpu 新增字段时容易漏配，而且 clippy 会警告。
    // `..Default::default()` 保证未来新增的字段自动取合理默认。
    let limits = wgpu::Limits {
        max_buffer_size: adapter_limits.max_buffer_size.min(1 << 30),
        max_texture_dimension_2d: adapter_limits.max_texture_dimension_2d.min(16384),
        max_storage_buffers_per_shader_stage: adapter_limits
            .max_storage_buffers_per_shader_stage
            .min(if tier.at_least(CapabilityTier::Compute) {
                8
            } else {
                4
            }),
        max_uniform_buffer_binding_size: adapter_limits.max_uniform_buffer_binding_size,
        ..Default::default()
    };

    (required, limits)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn 档位可比较且at_least正确() {
        assert!(CapabilityTier::Compute.at_least(CapabilityTier::Basic));
        assert!(CapabilityTier::Batched.at_least(CapabilityTier::Basic));
        assert!(!CapabilityTier::Basic.at_least(CapabilityTier::Compute));
        assert!(CapabilityTier::Basic.at_least(CapabilityTier::Basic));
    }

    fn fake_caps(tier: CapabilityTier, max_tex: u32) -> DeviceCapabilities {
        DeviceCapabilities {
            backend: "Test".into(),
            device_name: "Fake".into(),
            device_type: "DiscreteGpu".into(),
            tier,
            max_texture_dimension_2d: max_tex,
            max_buffer_size: 1 << 30,
            max_uniform_buffer_binding_size: 65536,
            supports_multi_draw_indirect_count: false,
            supports_indirect_first_instance: false,
            notes: vec![],
        }
    }

    #[test]
    fn 纹理尺寸检查含边界() {
        let c = fake_caps(CapabilityTier::Basic, 8192);
        assert!(c.supports_texture(8192, 8192), "边界值应通过");
        assert!(!c.supports_texture(8193, 100), "超一像素应拒绝");
        assert!(!c.supports_texture(0, 100), "零尺寸应拒绝");
        assert!(c.supports_texture(1, 1));
    }

    #[test]
    fn 未降级时无说明() {
        let c = fake_caps(CapabilityTier::Basic, 4096);
        assert!(!c.was_downgraded());
        assert!(!c.summary().contains("降级"));
    }

    #[test]
    fn 降级说明会出现在摘要中() {
        let mut c = fake_caps(CapabilityTier::Basic, 4096);
        c.notes.push("已降级：Compute → Basic".into());
        assert!(c.was_downgraded());
        let s = c.summary();
        assert!(s.contains("降级说明"));
        assert!(s.contains("Compute → Basic"));
    }

    #[test]
    fn 所有档位都有可读名称() {
        for t in [
            CapabilityTier::Basic,
            CapabilityTier::Batched,
            CapabilityTier::Compute,
        ] {
            assert!(!t.label().is_empty());
            assert!(!t.to_string().is_empty());
        }
    }
}
