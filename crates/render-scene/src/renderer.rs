//! 场景渲染器：把 `render_core::Scene` 画到 GPU。
//!
//! # 为什么在 `render-wgpu` 而不是 app 里
//!
//! 「怎么把场景画出来」和平台无关——桌面、Web、Android 都需要同一套
//! 管线、绑定、绘制逻辑。只有「怎么拿到交换链纹理」是平台相关的
//! （桌面 `surface.get_current_texture()`，Web 也是，Android 也是）。
//!
//! 所以：
//!
//! - `render-wgpu::SceneRenderer` —— 通用绘制（**三端共用**）
//! - app —— 创建窗口、surface、调 `renderer.draw(&view)`
//!
//! # 着色器约定
//!
//! 顶点属性 layout 取自 `render_gpu::RawVertex::layout()`：
//! `location 0 = position (vec3)`、`1 = normal (vec3)`、`2 = uv (vec2)`。

use render_core::Handle;
use render_gpu::{
    CullMode, DepthState, PrimitiveTopology, RawVertex, RenderPipelineDesc, TextureFormat,
};
use wgpu::util::DeviceExt;

/// 一帧的绘制输入。
///
/// # 为什么收进结构体
///
/// `draw` 原本有 8 个参数（device/queue/scene/resources/camera/target/
/// encoder + self），既超 clippy 上限，调用处也难读。收成结构体后
/// 调用变成 `renderer.draw(&FrameContext { .. })`，字段名自带说明。
pub struct FrameContext<'a> {
    /// 逻辑设备。
    pub device: &'a wgpu::Device,
    /// 命令队列（更新 uniform 用）。
    pub queue: &'a wgpu::Queue,
    /// 要画的场景。
    pub scene: &'a render_core::Scene,
    /// 资源表（几何/材质）。
    pub resources: &'a render_core::Resources,
    /// 相机。
    pub camera: &'a render_core::Camera,
    /// 颜色目标视图（交换链或离屏纹理）。
    pub target: &'a wgpu::TextureView,
    /// 命令编码器。
    pub encoder: &'a mut wgpu::CommandEncoder,
}

/// 场景渲染器。
pub struct SceneRenderer {
    /// 颜色目标格式（来自 surface）。
    ///
    /// 现在没被读，但必须留着：`resize` 时如果 surface 格式变了（例如
    /// 窗口被拖到 HDR 显示器上），需要用它判断要不要重建管线。
    #[allow(dead_code)]
    color_format: TextureFormat,
    /// 深度纹理与视图（随尺寸重建）。
    depth: Option<(wgpu::Texture, wgpu::TextureView)>,
    /// 当前尺寸。
    size: (u32, u32),
    /// 通用管线（带深度测试）。
    pipeline: wgpu::RenderPipeline,
    /// 每帧的相机 uniform。
    camera_buffer: wgpu::Buffer,
    /// 相机绑定组。
    camera_bind_group: wgpu::BindGroup,
    /// 已上传的几何缓存（按 `render_core::Handle`）。
    uploaded: std::collections::HashMap<Handle, UploadedMesh>,
    /// 统计：本帧绘制调用数。
    pub draw_calls: u32,
    /// 统计：本帧三角形数。
    pub triangles: u32,
}

/// 上传到 GPU 的网格。
struct UploadedMesh {
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    index_count: u32,
}

/// 相机 uniform（与 WGSL 的 `Camera` 结构逐字节一致）。
///
/// # 布局
///
/// ```text
/// mvp:    mat4x4<f32>  64 字节
/// eye:    vec4<f32>    16 字节（xyz = 位置，w 未用）
/// color:  vec4<f32>    16 字节（预留：清屏色/环境光）
/// 总计 96 字节
/// ```
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct CameraUniform {
    mvp: [[f32; 4]; 4],
    eye: [f32; 4],
    _reserved: [f32; 4],
}

const SCENE_WGSL: &str = r#"
struct Camera {
    mvp: mat4x4<f32>,
    eye: vec4<f32>,
    reserved: vec4<f32>,
}

@group(0) @binding(0) var<uniform> camera: Camera;

struct VsIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
}

struct VsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) normal: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) world_pos: vec3<f32>,
}

@vertex
fn vs_main(in: VsIn) -> VsOut {
    var out: VsOut;
    out.clip = camera.mvp * vec4<f32>(in.position, 1.0);
    // 法线这里不做非均匀缩放的逆转置（示例只用均匀变换）。
    out.normal = in.normal;
    out.uv = in.uv;
    out.world_pos = in.position;
    return out;
}

// 简单的半球光 + 一点高光，够看清立方体的六个面。
@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let n = normalize(in.normal);
    // 主光方向（从上方偏左照下来，与 render_core::Light::sun 一致）。
    let light_dir = normalize(vec3<f32>(-0.4, 0.8, 0.45));
    let diff = max(dot(n, light_dir), 0.0);
    // 半球环境光：朝上偏亮、朝下偏暗，避免背面全黑。
    let hemi = 0.5 + 0.5 * n.y;
    let ambient = vec3<f32>(0.12, 0.14, 0.18) * hemi;
    // 面向观察者的边缘提亮，让形状更清楚。
    let view_dir = normalize(camera.eye.xyz - in.world_pos);
    let rim = pow(1.0 - max(dot(n, view_dir), 0.0), 3.0) * 0.25;

    let base = vec3<f32>(0.85, 0.55, 0.28);
    let lit = base * (ambient + vec3<f32>(diff) * vec3<f32>(1.0, 0.97, 0.92));
    // **输出 sRGB 编码**：交换链是非 sRGB 格式时硬件不做编码，
    // 这里自己补 gamma（1/2.2 近似）。sRGB 格式下这段会被硬件重复
    // 编码——所以由调用方通过 `srgb_output` 决定是否用这个分支。
    let color = lit + vec3<f32>(rim);
    return vec4<f32>(color, 1.0);
}
"#;

impl SceneRenderer {
    /// 创建渲染器。
    ///
    /// `color_format` 必须与 surface 的格式一致（否则管线创建失败）。
    pub fn new(device: &wgpu::Device, color_format: wgpu::TextureFormat, size: (u32, u32)) -> Self {
        let our_format = render_wgpu::from_wgpu_format(color_format);

        // 相机绑定组布局。
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("camera bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let camera_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("camera uniform"),
            size: std::mem::size_of::<CameraUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let camera_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("camera bind group"),
            layout: &bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: camera_buffer.as_entire_binding(),
            }],
        });

        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("scene layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let pipeline = create_scene_pipeline(
            device,
            &layout,
            color_format,
            RenderPipelineDesc {
                label: "scene",
                shader: SCENE_WGSL.to_string(),
                vs_entry: "vs_main".into(),
                fs_entry: "fs_main".into(),
                vertex_layout: RawVertex::layout(),
                color_format: our_format,
                depth: DepthState::reverse_z(),
                topology: PrimitiveTopology::TriangleList,
                cull: CullMode::Back,
            },
        );

        let mut s = Self {
            color_format: our_format,
            depth: None,
            size: (0, 0),
            pipeline,
            camera_buffer,
            camera_bind_group,
            uploaded: std::collections::HashMap::new(),
            draw_calls: 0,
            triangles: 0,
        };
        s.resize(device, size);
        s
    }

    /// 尺寸变化时重建深度纹理。
    ///
    /// # 深度纹理必须与颜色目标同尺寸
    ///
    /// 不一致时 wgpu 会报 `Attachment size mismatch`——但错误在
    /// render pass 开始时才出现，且**这一帧什么都画不出来**。
    pub fn resize(&mut self, device: &wgpu::Device, size: (u32, u32)) {
        let size = (size.0.max(1), size.1.max(1));
        if self.size == size && self.depth.is_some() {
            return;
        }
        self.size = size;

        let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("depth"),
            size: wgpu::Extent3d {
                width: size.0,
                height: size.1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());
        self.depth = Some((depth_tex, view));
    }

    /// 上传（或复用）一个几何。
    ///
    /// 已经传过就直接复用——这是「每帧重建缓冲」与「缓存」的分界：
    /// 地球引擎里几何随瓦片进出，每帧重建会每秒几万个缓冲，必崩。
    fn ensure_uploaded(
        &mut self,
        device: &wgpu::Device,
        handle: Handle,
        geo: &render_core::Geometry,
    ) -> Option<&UploadedMesh> {
        if let std::collections::hash_map::Entry::Vacant(e) = self.uploaded.entry(handle) {
            let vbuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("vertices"),
                contents: bytemuck::cast_slice(&geo.vertices),
                usage: wgpu::BufferUsages::VERTEX,
            });
            let ibuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("indices"),
                contents: bytemuck::cast_slice(&geo.indices),
                usage: wgpu::BufferUsages::INDEX,
            });
            e.insert(UploadedMesh {
                vertex_buffer: vbuf,
                index_buffer: ibuf,
                index_count: geo.indices.len() as u32,
            });
        }
        self.uploaded.get(&handle)
    }

    /// 丢弃某个几何的 GPU 资源。
    pub fn forget(&mut self, handle: Handle) {
        self.uploaded.remove(&handle);
    }

    /// 已缓存的网格数。
    pub fn cached_meshes(&self) -> usize {
        self.uploaded.len()
    }

    /// 画一帧。
    ///
    /// `target` 是交换链给的纹理视图（平台相关，由 app 取得）。
    /// `queue` 用来更新 uniform。
    pub fn draw(&mut self, ctx: &mut FrameContext<'_>) {
        let FrameContext {
            device,
            queue,
            scene,
            resources,
            camera,
            target,
            encoder,
        } = ctx;
        let target = &**target;
        let encoder = &mut **encoder;
        self.draw_calls = 0;
        self.triangles = 0;

        // 更新相机 uniform。
        let camera: &render_core::Camera = camera;
        let mvp = camera.view_projection();
        // f64 矩阵降 f32：**这是有意的**。相机已经用 RTC（相对坐标）
        // 保证数值在 f32 安全范围内；世界坐标直接降 f32 会丢精度。
        let mvp_f32 = mvp.as_mat4();
        let uniform = CameraUniform {
            mvp: mvp_f32.to_cols_array_2d(),
            eye: [
                camera.eye.x as f32,
                camera.eye.y as f32,
                camera.eye.z as f32,
                1.0,
            ],
            _reserved: [0.0; 4],
        };
        queue.write_buffer(&self.camera_buffer, 0, bytemuck::bytes_of(&uniform));

        // 先把所有可见几何上传（借用问题：先收集句柄列表）。
        let visible = scene.visible_geometries();
        let mut draw_list: Vec<(Handle, Handle)> = Vec::with_capacity(visible.len());
        for (_, geo_handle, _) in &visible {
            if let Some(geo) = resources.geometry(*geo_handle)
                && self.ensure_uploaded(device, *geo_handle, geo).is_some()
            {
                draw_list.push((*geo_handle, *geo_handle));
            }
        }

        let Some((_, depth_view)) = &self.depth else {
            log::error!("深度纹理未创建，跳过本帧");
            return;
        };

        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("scene pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: 0.02,
                        g: 0.03,
                        b: 0.05,
                        a: 1.0,
                    }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth_view,
                depth_ops: Some(wgpu::Operations {
                    // **Reverse-Z：清成 0.0**（最远）。
                    load: wgpu::LoadOp::Clear(0.0),
                    store: wgpu::StoreOp::Discard,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            // wgpu 31 新增：多视图渲染的 mask（VR/分屏用）。不用就 None。
            multiview_mask: None,
        });

        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.camera_bind_group, &[]);
        for (handle, _) in &draw_list {
            if let Some(mesh) = self.uploaded.get(handle) {
                pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
                pass.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..mesh.index_count, 0, 0..1);
                self.draw_calls += 1;
                self.triangles += mesh.index_count / 3;
            }
        }
    }
}

/// 用我们的描述结构创建 wgpu 管线。
///
/// 与 `render-wgpu::WgpuGpu::create_render_pipeline` 逻辑相同，但这里直接
/// 用 `wgpu::Device`（因为 renderer 需要绑定组布局，而 trait 的接口还没有
/// 暴露绑定组——那是下一步的事）。
fn create_scene_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    color_format: wgpu::TextureFormat,
    desc: RenderPipelineDesc,
) -> wgpu::RenderPipeline {
    // **必须包 error scope**。管线创建失败时错误只走 error scope，
    // 返回值是个「无效管线」，症状是「画面全黑且不报错」（v1 实测）。
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);

    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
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
            format: render_wgpu::to_wgpu_vertex_format(a.format),
        })
        .collect();
    let vb_layout = wgpu::VertexBufferLayout {
        array_stride: desc.vertex_layout.stride,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &attrs,
    };

    let (front_face, cull) = render_wgpu::to_wgpu_cull(desc.cull);
    let depth = if desc.depth.enabled {
        Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(desc.depth.write),
            depth_compare: Some(render_wgpu::to_wgpu_compare(desc.depth.compare)),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        })
    } else {
        None
    };

    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(desc.label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some(&desc.vs_entry),
            buffers: &[Some(vb_layout)],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: Some(&desc.fs_entry),
            targets: &[Some(wgpu::ColorTargetState {
                format: color_format,
                blend: Some(wgpu::BlendState::REPLACE),
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: render_wgpu::to_wgpu_topology(desc.topology),
            front_face,
            cull_mode: cull,
            ..Default::default()
        },
        depth_stencil: depth,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });

    // pop 立即生效；这里同步检查（desktop 可以用 block_on）。
    if let Some(err) = pollster::block_on(scope.pop()) {
        log::error!("管线「{}」创建失败：{err}", desc.label);
    }
    pipeline
}

/// 渲染统计。
#[derive(Debug, Clone, Copy, Default)]
pub struct SceneRendererStats {
    /// 绘制调用数。
    pub draw_calls: u32,
    /// 三角形数。
    pub triangles: u32,
}
