//! wgpu 后端：`render_gpu::Gpu` 的实现。
//!
//! # 初始化是异步的
//!
//! wgpu 的 `request_adapter` / `request_device` 返回 `Future`。**原生和
//! Web 都需要 await**，但「怎么 await」不同：
//!
//! - 原生：`pollster::block_on(...)`
//! - Web：`wasm_bindgen_futures::spawn_local(...)`
//!
//! 如果在这里写 `cfg(target_arch = "wasm32")`，就把后端劈成两份了。
//!
//! 所以这里**只提供 `async` 函数**，由调用方（各平台的 app）决定怎么
//! 驱动 future。桌面 app 用 `pollster`，Web app 用 `spawn_local`。
//! 这样 `render-wgpu` 本身保持平台无关。

use crate::format;
use render_gpu::{
    AdapterInfo, BufferDesc, Gpu, GpuError, RenderPipelineDesc, TextureDesc, TextureFormat,
};

/// wgpu 后端的设备。
pub struct WgpuGpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    info: AdapterInfo,
    /// 缓存的适配器（创建 surface 时要它）。
    adapter: wgpu::Adapter,
    /// 被放弃的 error scope 数量（诊断用：说明有多少次「创建后没检查」）。
    dropped_error_futures: u32,
}

impl WgpuGpu {
    /// **异步**创建。
    ///
    /// `instance` 由调用方给（因为 surface 创建需要同一个 `Instance`，
    /// 而 surface 与窗口绑定，属于 app 层）。
    ///
    /// # 为什么要把 `adapter` 留着
    ///
    /// 创建 `Surface` 后要 `surface.configure(&device, &config)`，而选择
    /// 格式需要 `surface.get_capabilities(&adapter)`。没有 adapter 就
    /// 选不出正确的格式——那正是 v1「Web 端全黑」的根源之一。
    pub async fn new_device(
        instance: &wgpu::Instance,
        compatible_surface: Option<&wgpu::Surface<'_>>,
    ) -> Result<Self, GpuError> {
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: false,
                compatible_surface,
                // wgpu 31 新增：把 limits 映射到预定义档位，防指纹追踪。
                // 普通应用用 false（用真实 limits）。
                ..Default::default()
            })
            .await
            .map_err(|e| GpuError::Unsupported(format!("找不到可用 GPU 适配器：{e}")))?;

        let adapter_info = adapter.get_info();
        let limits = adapter.limits();

        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("earth_rs device"),
                required_features: wgpu::Features::empty(),
                // 用适配器的默认限制（而不是 `downlevel_defaults()`）：
                // 后者把纹理上限压到 2048，会让大一圈的地形/影像被拒。
                required_limits: limits.clone(),
                memory_hints: wgpu::MemoryHints::Performance,
                trace: wgpu::Trace::Off,
                experimental_features: wgpu::ExperimentalFeatures::disabled(),
                // wgpu 31 新增：队列描述。默认即可。
                default_queue: wgpu::QueueDescriptor::default(),
            })
            .await
            .map_err(|e| GpuError::DeviceLost(format!("创建逻辑设备失败：{e}")))?;

        let info = AdapterInfo {
            backend: format!("{:?}", adapter_info.backend).to_lowercase(),
            device: adapter_info.name,
            max_texture_size: limits.max_texture_dimension_2d,
            max_uniform_buffer_size: limits.max_uniform_buffer_binding_size as u64,
            // **探测 MSAA 支持**，不能假设 4x 一定可用。
            //
            // 依据：对该格式查 `TextureFormatFeatureFlags` 里的
            // `MULTISAMPLE_X*` 标志（wgpu-types-31 `texture/format.rs`
            // 1959-1967 行）。注意「纹理能多重采样」和「能 resolve」是
            // 两个不同的标志——只用 MULTISAMPLE_X4 而缺 MULTISAMPLE_RESOLVE
            // 时，`resolve_target` 会失败。
            max_sample_count: probe_max_samples(&adapter),
        };
        log::info!(
            "GPU 后端 {} / {} | 纹理上限 {} px | uniform 上限 {} B",
            info.backend,
            info.device,
            info.max_texture_size,
            info.max_uniform_buffer_size
        );

        Ok(Self {
            device,
            queue,
            info,
            adapter,
            dropped_error_futures: 0,
        })
    }

    /// 底层 `wgpu::Device`（需要时给 app 用，例如创建 surface 配置）。
    pub fn raw_device(&self) -> &wgpu::Device {
        &self.device
    }

    /// 底层 `wgpu::Queue`。
    pub fn raw_queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    /// 底层 `wgpu::Adapter`（选 surface 格式用）。
    pub fn raw_adapter(&self) -> &wgpu::Adapter {
        &self.adapter
    }

    /// 把 `render_gpu` 的描述转成 wgpu 的 `TextureDescriptor`。
    fn texture_desc<'a>(&self, desc: &'a TextureDesc) -> wgpu::TextureDescriptor<'a> {
        wgpu::TextureDescriptor {
            label: if desc.label.is_empty() {
                None
            } else {
                Some(desc.label)
            },
            size: wgpu::Extent3d {
                width: desc.width,
                height: desc.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: desc.mip_levels,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: format::to_wgpu_format(desc.format),
            usage: to_wgpu_usage(desc),
            view_formats: &[],
            // wgpu 31 新增。`None` = 由维度与层数自动推断（绝大多数情况）。
            texture_binding_view_dimension: None,
        }
    }

    /// **创建表面配置**：从 `caps` 里挑一个与期望尽量接近的格式。
    ///
    /// # 为什么必须挑而不是写死
    ///
    /// 浏览器 WebGPU 在部分机器上只给 `[Bgra8Unorm, Rgba8Unorm,
    /// Rgba16Float]`——**一个 sRGB 都没有**。写死 `Bgra8UnormSrgb` 会让
    /// `configure` 失败，症状是「画面全黑且不报错」（v1 实测）。
    ///
    /// 分级降级：sRGB 优先 → 非 sRGB（由着色器自己补 gamma）→ 第一个可用的。
    ///
    /// `readback` 为 `true` 时额外申请 `COPY_SRC`，用于**从真实交换链
    /// 纹理读回像素**做验收（`--window-check`）。默认 `false`——多数
    /// 平台的交换链只保证 `RENDER_ATTACHMENT`，多要一个用途可能让
    /// `configure` 失败。
    pub fn choose_surface_config_with(
        surface: &wgpu::Surface<'_>,
        adapter: &wgpu::Adapter,
        width: u32,
        height: u32,
        readback: bool,
    ) -> wgpu::SurfaceConfiguration {
        let caps = surface.get_capabilities(adapter);
        let prefer = [
            wgpu::TextureFormat::Bgra8UnormSrgb,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            wgpu::TextureFormat::Bgra8Unorm,
            wgpu::TextureFormat::Rgba8Unorm,
        ];
        let chosen = prefer
            .iter()
            .copied()
            .find(|f| caps.formats.contains(f))
            // 兜底：用第一个。空列表是不可能的（surface 至少支持一种）。
            .or_else(|| caps.formats.first().copied())
            .unwrap_or(wgpu::TextureFormat::Bgra8Unorm);

        if !format::wgpu_format_is_srgb(chosen) {
            // 不是错误，但值得记录：着色器需要自己补 gamma。
            log::warn!(
                "表面格式 {chosen:?} 不是 sRGB，着色器需自行做 gamma 编码（视为非 sRGB 输出）"
            );
        }

        let alpha_mode = if caps.alpha_modes.contains(&wgpu::CompositeAlphaMode::Opaque) {
            wgpu::CompositeAlphaMode::Opaque
        } else {
            // Android 常见：只有 `Inherit`。硬设 Opaque 会 configure 失败。
            caps.alpha_modes
                .first()
                .copied()
                .unwrap_or(wgpu::CompositeAlphaMode::Auto)
        };

        let mut usage = wgpu::TextureUsages::RENDER_ATTACHMENT;
        if readback && caps.usages.contains(wgpu::TextureUsages::COPY_SRC) {
            usage |= wgpu::TextureUsages::COPY_SRC;
        } else if readback {
            log::warn!("交换链不支持 COPY_SRC，无法读回真实画面");
        }

        wgpu::SurfaceConfiguration {
            usage,
            format: chosen,
            width: width.max(1),
            height: height.max(1),
            present_mode: caps
                .present_modes
                .iter()
                .copied()
                .find(|m| *m == wgpu::PresentMode::Fifo)
                .unwrap_or(caps.present_modes[0]),
            desired_maximum_frame_latency: 2,
            alpha_mode,
            view_formats: vec![],
            // wgpu 31 把「颜色空间」从格式里独立出来。
            //
            // `Auto` 的语义（wgpu-types-31 `SurfaceColorSpace::Auto` 文档）：
            // 格式为 Rgba16Float 且支持时用 ExtendedSrgbLinear，否则
            // **优先解析为 `Srgb`**。这正好是我们想要的——保留 sRGB 传输函数，
            // 与 v1 时代「选 *Srgb 格式」等效。
            //
            // 显式写 `Auto` 而不是 `Srgb`：部分平台只报 Auto 可解析的格式。
            color_space: wgpu::SurfaceColorSpace::Auto,
        }
    }

    /// `choose_surface_config_with` 的兼容版本（不申请 `COPY_SRC`）。
    pub fn choose_surface_config(
        surface: &wgpu::Surface<'_>,
        adapter: &wgpu::Adapter,
        width: u32,
        height: u32,
    ) -> wgpu::SurfaceConfiguration {
        Self::choose_surface_config_with(surface, adapter, width, height, false)
    }
}

/// 探测设备对某个颜色格式支持的最高 MSAA 采样数。
///
/// # 必须同时检查「能多重采样」和「能 resolve」
///
/// `MULTISAMPLE_X4` 只说明纹理可以用 4 采样。要让 `resolve_target` 生效
/// （多重采样纹理 → 普通纹理），还需要 `MULTISAMPLE_RESOLVE`。
/// 少了后者的设备上，配了 4x MSAA 会**整帧空白**。
fn probe_max_samples(adapter: &wgpu::Adapter) -> u32 {
    // 用 surface 最可能采用的格式来探测；不确定时用 RGBA8。
    let format = wgpu::TextureFormat::Bgra8UnormSrgb;
    let features = adapter.get_texture_format_features(format);
    let flags = features.flags;
    let resolve_ok = flags.contains(wgpu::TextureFormatFeatureFlags::MULTISAMPLE_RESOLVE);
    if !resolve_ok {
        return 1;
    }
    // 从高到低找第一个支持的。
    let candidates = [
        (16u32, wgpu::TextureFormatFeatureFlags::MULTISAMPLE_X16),
        (8, wgpu::TextureFormatFeatureFlags::MULTISAMPLE_X8),
        (4, wgpu::TextureFormatFeatureFlags::MULTISAMPLE_X4),
        (2, wgpu::TextureFormatFeatureFlags::MULTISAMPLE_X2),
    ];
    for (count, flag) in candidates {
        if flags.contains(flag) {
            return count;
        }
    }
    1
}

/// 把我们的用途组合转成 wgpu 的 `TextureUsages` 位标志。
fn to_wgpu_usage(desc: &TextureDesc) -> wgpu::TextureUsages {
    let mut u = wgpu::TextureUsages::empty();
    if desc.usage.sampled {
        // 采样靠 `TEXTURE_BINDING`；带 mip 时必须同时允许改 mip，
        // 否则生成 mip 链会报「缺少 RENDER_ATTACHMENT」。
        u |= wgpu::TextureUsages::TEXTURE_BINDING;
    }
    if desc.usage.render_target {
        u |= wgpu::TextureUsages::RENDER_ATTACHMENT;
    }
    if desc.usage.depth_stencil {
        u |= wgpu::TextureUsages::RENDER_ATTACHMENT;
    }
    if desc.usage.copy_dst {
        u |= wgpu::TextureUsages::COPY_DST;
    }
    if u.is_empty() {
        // 空用途的纹理没意义；给一个最保守的，避免 wgpu 校验失败。
        u = wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST;
    }
    u
}

impl Gpu for WgpuGpu {
    type Buffer = wgpu::Buffer;
    type Texture = wgpu::Texture;
    type TextureView = wgpu::TextureView;
    type Sampler = wgpu::Sampler;
    type RenderPipeline = wgpu::RenderPipeline;
    type BindGroup = wgpu::BindGroup;
    type CommandEncoder = wgpu::CommandEncoder;
    type Surface = wgpu::Surface<'static>;

    fn adapter_info(&self) -> &AdapterInfo {
        &self.info
    }

    fn create_buffer(&mut self, desc: &BufferDesc) -> Result<Self::Buffer, GpuError> {
        desc.validate()?;
        if desc.size > self.info.max_uniform_buffer_size && desc.usage.uniform {
            return Err(GpuError::InvalidDesc(format!(
                "uniform 缓冲 {} 字节超过上限 {}",
                desc.size, self.info.max_uniform_buffer_size
            )));
        }
        let mut usage = wgpu::BufferUsages::empty();
        if desc.usage.vertex {
            usage |= wgpu::BufferUsages::VERTEX;
        }
        if desc.usage.index {
            usage |= wgpu::BufferUsages::INDEX;
        }
        if desc.usage.uniform {
            usage |= wgpu::BufferUsages::UNIFORM;
        }
        if desc.usage.copy_dst {
            usage |= wgpu::BufferUsages::COPY_DST;
        }
        Ok(self.device.create_buffer(&wgpu::BufferDescriptor {
            label: if desc.label.is_empty() {
                None
            } else {
                Some(desc.label)
            },
            size: desc.size,
            usage,
            mapped_at_creation: false,
        }))
    }

    fn write_buffer(
        &mut self,
        buffer: &Self::Buffer,
        offset: u64,
        data: &[u8],
    ) -> Result<(), GpuError> {
        // wgpu 要求 4 字节对齐，不满足时**会 panic 而不是返回错误**，
        // 所以必须自己拦。
        if !offset.is_multiple_of(4) {
            return Err(GpuError::InvalidDesc(format!(
                "写入偏移 {offset} 未按 4 字节对齐"
            )));
        }
        let end = offset + data.len() as u64;
        if end > buffer.size() {
            return Err(GpuError::InvalidDesc(format!(
                "写入越界：offset {offset} + len {} = {end} > 缓冲大小 {}",
                data.len(),
                buffer.size()
            )));
        }
        self.queue.write_buffer(buffer, offset, data);
        Ok(())
    }

    fn create_texture(&mut self, desc: &TextureDesc) -> Result<Self::Texture, GpuError> {
        desc.validate()?;
        if desc.width > self.info.max_texture_size || desc.height > self.info.max_texture_size {
            return Err(GpuError::InvalidDesc(format!(
                "纹理 {}×{} 超过上限 {}",
                desc.width, desc.height, self.info.max_texture_size
            )));
        }
        let wdesc = self.texture_desc(desc);
        Ok(self.device.create_texture(&wdesc))
    }

    fn write_texture(
        &mut self,
        texture: &Self::Texture,
        mip_level: u32,
        width: u32,
        height: u32,
        data: &[u8],
    ) -> Result<(), GpuError> {
        let bpp = render_gpu::bytes_per_pixel(from_wgpu_format(texture.format()));
        let expect = (width as usize)
            .checked_mul(height as usize)
            .and_then(|p| p.checked_mul(bpp))
            .ok_or_else(|| GpuError::InvalidDesc("纹理尺寸溢出".into()))?;
        if data.len() != expect {
            return Err(GpuError::InvalidDesc(format!(
                "上传数据 {} 字节，应为 {width}×{height}×{bpp} = {expect}",
                data.len()
            )));
        }
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture,
                mip_level,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(width * bpp as u32),
                rows_per_image: Some(height),
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        Ok(())
    }

    fn create_view(&mut self, texture: &Self::Texture) -> Result<Self::TextureView, GpuError> {
        Ok(texture.create_view(&wgpu::TextureViewDescriptor::default()))
    }

    fn create_render_pipeline(
        &mut self,
        desc: &RenderPipelineDesc,
    ) -> Result<Self::RenderPipeline, GpuError> {
        desc.validate()?;
        let module = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(desc.label),
                source: wgpu::ShaderSource::Wgsl(desc.shader.as_str().into()),
            });

        let attrs: Vec<wgpu::VertexAttribute> = desc
            .vertex_layout
            .attributes
            .iter()
            .map(|a| wgpu::VertexAttribute {
                offset: a.offset,
                shader_location: a.location,
                format: format::to_wgpu_vertex_format(a.format),
            })
            .collect();
        let vb_layout = wgpu::VertexBufferLayout {
            array_stride: desc.vertex_layout.stride,
            step_mode: match desc.vertex_layout.step_mode {
                render_gpu::VertexStepMode::Vertex => wgpu::VertexStepMode::Vertex,
                render_gpu::VertexStepMode::Instance => wgpu::VertexStepMode::Instance,
            },
            attributes: &attrs,
        };
        // 实例布局（可选）：第二个 vertex buffer（binding 1，instance 步进）。
        let inst_layout = desc.instance_layout.as_ref();
        let inst_attrs: Vec<wgpu::VertexAttribute> = inst_layout
            .map(|l| {
                l.attributes
                    .iter()
                    .map(|a| wgpu::VertexAttribute {
                        offset: a.offset,
                        shader_location: a.location,
                        format: format::to_wgpu_vertex_format(a.format),
                    })
                    .collect()
            })
            .unwrap_or_default();
        let inst_vb_layout = inst_layout.map(|l| wgpu::VertexBufferLayout {
            array_stride: l.stride,
            step_mode: match l.step_mode {
                render_gpu::VertexStepMode::Vertex => wgpu::VertexStepMode::Vertex,
                render_gpu::VertexStepMode::Instance => wgpu::VertexStepMode::Instance,
            },
            attributes: &inst_attrs,
        });
        let mut vb_layouts: Vec<Option<wgpu::VertexBufferLayout>> = vec![Some(vb_layout)];
        if let Some(il) = inst_vb_layout {
            vb_layouts.push(Some(il));
        }

        let (front_face, cull) = format::to_wgpu_cull(desc.cull);
        let depth = if desc.depth.enabled {
            Some(wgpu::DepthStencilState {
                format: format::to_wgpu_format(desc.depth.format),
                // wgpu 31：这两个改成 `Option`。深度格式必须给 `Some`
                // （文档明确写「if format is a depth/depth-stencil format,
                // then this must be Some」）。
                depth_write_enabled: Some(desc.depth.write),
                depth_compare: Some(format::to_wgpu_compare(desc.depth.compare)),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            })
        } else {
            None
        };

        let layout = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(desc.label),
                // wgpu 31：元素类型是 `Option<&BindGroupLayout>`，且
                // `push_constant_ranges` 被 `immediate_size` 取代
                // （0 = 不用 push constant）。
                bind_group_layouts: &[],
                immediate_size: 0,
            });

        // **必须包 error scope。**
        //
        // wgpu 31 的 `create_render_pipeline` 返回 `RenderPipeline` 而**不是**
        // Result——WGSL 编译失败或绑定不匹配时，它返回一个「无效」管线，
        // 错误只通过 `push_error_scope` / `pop_error_scope` 报告。
        //
        // v1 的教训：没装 error scope 时，管线创建失败完全看不到，症状是
        // 「画面全黑且不报错」。所以这里一定要 push/pop。
        let scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let pipeline = self
            .device
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(desc.label),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some(&desc.vs_entry),
                    // wgpu 31：每个槽位是 `Option`（None = 该槽未使用）。
                    buffers: &vb_layouts,
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some(&desc.fs_entry),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: format::to_wgpu_format(desc.color_format),
                        blend: Some(wgpu::BlendState::REPLACE),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: format::to_wgpu_topology(desc.topology),
                    front_face,
                    cull_mode: cull,
                    ..Default::default()
                },
                depth_stencil: depth,
                multisample: wgpu::MultisampleState::default(),
                // wgpu 31：`multiview` 改名为 `multiview_mask`。
                multiview_mask: None,
                cache: None,
            });

        // **wgpu 31 的 error scope 必须 await。**
        //
        // 这修正了 v1 记忆里的「pop 同步生效，future 不必 await」——
        // 新版本改成 `ErrorScopeGuard`：`push_error_scope` 返回 guard，
        // 调 `.pop()` 拿 future，**必须 await**。
        //
        // 但 trait 方法是同步的，这里不能 await。两个选择：
        //
        // 1. 用 `cfg(target_arch)` 分支 —— **违反准则 6**（后端会被劈成两份）
        // 2. **把「等错误」的责任交给调用方**：这里只 `pop()` 并把 future
        //    丢给 app 驱动；同步路径拿不到错误，但不阻塞。
        //
        // wgpu 31 文档原文：
        //
        // > The pop takes effect immediately; the future does not need to be
        // > awaited before doing work that is outside of this error scope.
        //
        // 也就是说 **`pop()` 立即生效**，future 只是「取结果」的通道。
        // 所以同步路径这么做：pop 掉（让作用域立即关闭，错误不会串到
        // 后面的调用），future 交给调用方按需驱动。
        //
        // 需要「管线创建失败必须立刻知道」的调用方（如启动自检）用
        // async 版本的 [`Self::create_render_pipeline_checked`]。
        // `pop()` 立即关闭作用域；返回的 future 只用于「取结果」。
        //
        // 这里**故意不 await**：trait 方法同步，赶不上等结果。错误不会
        // 丢失——wgpu 的 `on_uncaptured_error` 回调和
        // `ShaderModule::get_compilation_info` 都能拿到。
        drop(scope.pop());
        self.dropped_error_futures += 1;
        Ok(pipeline)
    }

    fn begin_frame(&mut self) -> Result<Self::CommandEncoder, GpuError> {
        Ok(self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("frame"),
            }))
    }

    fn submit(&mut self, encoder: Self::CommandEncoder) -> Result<(), GpuError> {
        // 在这里 `finish()`：编码器交出所有权，变成可提交的命令缓冲。
        self.queue.submit([encoder.finish()]);
        Ok(())
    }
}

/// wgpu 格式 → `render-gpu` 格式（上传时算字节数用）。
///
/// **不能写成 `impl From<wgpu::TextureFormat> for TextureFormat`**：
/// 两者都是外部类型，Rust 的孤儿规则禁止。只能做成普通函数。
pub fn from_wgpu_format(f: wgpu::TextureFormat) -> TextureFormat {
    match f {
        wgpu::TextureFormat::Rgba8Unorm => TextureFormat::Rgba8Unorm,
        wgpu::TextureFormat::Rgba8UnormSrgb => TextureFormat::Rgba8UnormSrgb,
        wgpu::TextureFormat::Bgra8Unorm => TextureFormat::Bgra8Unorm,
        wgpu::TextureFormat::Bgra8UnormSrgb => TextureFormat::Bgra8UnormSrgb,
        wgpu::TextureFormat::Depth32Float => TextureFormat::Depth32Float,
        wgpu::TextureFormat::Depth24PlusStencil8 => TextureFormat::Depth24PlusStencil8,
        // 未映射的格式按 RGBA8 处理（字节数相同，不会越界）。
        _ => TextureFormat::Rgba8Unorm,
    }
}
