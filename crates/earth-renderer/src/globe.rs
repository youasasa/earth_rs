//! 地球表面渲染器。
//!
//! # 这一层做什么
//!
//! 接收 [`earth_formats::Mesh`] 与相机，把画面画出来。
//! 它是 renderer crate 里**唯一**真正调用 wgpu 绘制 API 的地方。
//!
//! # 分块 LOD 后的职责
//!
//! 一次可以上传多段几何（每个瓦片一段），绘制时对每段各发一次
//! `draw_indexed`。所有瓦片共享同一份相机 / 物体 / 影像绑定，
//! 纹理是一张图集（瓦片顶点带**图集 UV**）；未启用图集时则是整幅
//! 等距圆柱影像（全局 UV）。两种情况下分块对 WGSL 都完全透明：
//! 采样器看到的只是一次普通的 2D 纹理采样，着色器一行都不用改。
//!
//! # 深度：Reverse-Z 的完整落实
//!
//! 三处必须一致，任何一处错了都是「画面全黑」或「深度完全错乱」：
//!
//! | 位置 | 取值 |
//! |---|---|
//! | 投影矩阵 | 近平面 → 1.0，远平面 → 0.0 |
//! | 深度附件清屏值 | `0.0` |
//! | 深度比较函数 | `Greater` |
//! | 深度附件格式 | `Depth32Float`（不能用 `Depth24Plus`，精度不够） |
//!
//! # 关于 uniform 的可见性
//!
//! struct 字段顺序必须与 WGSL 一致，且遵守 std140 对齐规则：
//! 每个 `vec4` 占 16 字节，`mat4x4` 占 64 字节。
//! 少一个 padding 字段，值会整体错位——表现为「画面扭曲成一片」。

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use earth_formats::{Mesh, TerrainMesh, atlas::AtlasRegion, imagery::RgbaImage};
use wgpu::util::DeviceExt;

use crate::context::RenderContext;
use crate::error::RenderError;

/// 深度格式。
///
/// 必须是 32 位浮点：Reverse-Z 的近平面精度优势依赖浮点的
/// 非均匀分布。`Depth24Plus` 是定点格式，Reverse-Z 在它上面
/// 几乎不带来改善。
const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

/// 带水印顶点的属性描述（36 字节，position + normal + uv + water）。
///
/// `water` 用独立的 `Float32`（不是塞进 `uv.w`）：顶点缓冲里 x 分量相邻，
/// 采样插值按三角形线性，和普通标量属性完全一样，不需要任何特殊处理。
const WATER_VERTEX_ATTRIBUTES: [wgpu::VertexAttribute; 4] = [
    wgpu::VertexAttribute {
        offset: 0,
        shader_location: 0,
        format: wgpu::VertexFormat::Float32x3,
    },
    wgpu::VertexAttribute {
        offset: 12,
        shader_location: 1,
        format: wgpu::VertexFormat::Float32x3,
    },
    wgpu::VertexAttribute {
        offset: 24,
        shader_location: 2,
        format: wgpu::VertexFormat::Float32x2,
    },
    wgpu::VertexAttribute {
        offset: 32,
        shader_location: 3,
        format: wgpu::VertexFormat::Float32,
    },
];

/// 颜色格式。sRGB 保证 Gamma 正确。
/// 渲染管线的颜色目标格式。
///
/// **公开**是因为 platform 层配置窗口 Surface 时必须用同一个格式：
/// wgpu 的 `RenderPipeline` 与 color attachment 格式必须一致，
/// 不一致会在第一次绘制时报错（或静默给出错误颜色）。
/// 让两处引用同一个常量，而不是各自硬编码。
pub const COLOR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Bgra8UnormSrgb;

/// 相机 uniform。必须与 WGSL 的 `Camera` 结构一致。
///
/// **只含投影矩阵**，不含视图旋转。旋转属于每个物体自己的
/// [`ObjectUniform::linear`]，这样同一帧里所有物体可以复用一份相机 uniform。
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct CameraUniform {
    /// 投影矩阵 P。
    projection: [[f32; 4]; 4],
}

impl CameraUniform {
    fn new(projection: [[f32; 4]; 4]) -> Self {
        Self { projection }
    }
}

/// 物体 uniform。必须与 WGSL 的 `Object` 结构一致。
///
/// # 对齐说明
///
/// `vec4` 在 std140 下占 16 字节。两个 `vec4` 共 32 字节。
/// 用 `vec4` 而非 `vec3` 是因为 `vec3` 在 std140 下也会占 16 字节，
/// 显式写 `vec4` 更不容易搞错。
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct ObjectUniform {
    /// 世界→眼空间旋转 R 乘资产局部旋转 A。
    linear: [[f32; 4]; 4],
    /// 眼空间平移 R·(O−C)，**已乘过 R**。
    translation: [f32; 4],
    /// 基础颜色。
    base_color: [f32; 4],
}

/// 上传到 GPU 的**一段**几何。
///
/// 分块 LOD 下每帧有几十个这样的对象。它们共享同一个 object uniform
/// （地球本体的变换对所有瓦片都相同），因此这里只持有顶点/索引缓冲，
/// 不再各自创建 uniform 与绑定组——否则瓦片数一多，绑定组数量会
/// 随瓦片线性增长，而实际内容完全一样。
struct GpuMesh {
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    index_count: u32,
    /// 顶点是否带水印通道（36 字节 / `PositionNormalUvWater`）。
    ///
    /// 每段几何单独记录而不是整个 session 一个开关：地形 provider 下
    /// 某些瓦片可能没有 `waterMask`，降到 32 字节能省一点带宽；混用两种
    /// 布局时只需在绘制前 `set_pipeline` 切换，不影响其它瓦片。
    water: bool,
}

/// 拾取目标格式：`u32` 直接写物体 ID，不做 RGBA8 编解码。
pub const PICK_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Uint;

/// 拾取 ID uniform 的字节数，必须与 `pick.wgsl` 的 `PickId` 一致。
const PICK_ID_BYTES: u64 = 16;

/// Cesium 式 1×1 拾取 pass 的全部资源。
///
/// 与颜色 pass 完全隔离：独立的相机 uniform（拾取视锥投影）、独立的
/// 1×1 颜色/深度附件，因此拾取不会污染主画面的 uniform 或深度缓冲。
struct PickPass {
    pipeline: wgpu::RenderPipeline,
    camera_uniform: wgpu::Buffer,
    camera_bind_group: wgpu::BindGroup,
    id_bgl: wgpu::BindGroupLayout,
    ids: wgpu::Buffer,
    id_bind_group: wgpu::BindGroup,
    id_capacity: usize,
    /// 动态偏移步长，等于 `min_uniform_buffer_offset_alignment`（通常 256）。
    stride: u32,
    color_texture: wgpu::Texture,
    color_view: wgpu::TextureView,
    // 必须持有纹理本身，否则 view 会悬空；字段本身不需要被读取。
    #[allow(dead_code, reason = "仅用于保持 1×1 深度纹理的存活")]
    depth_texture: wgpu::Texture,
    depth_view: wgpu::TextureView,
}

impl PickPass {
    fn new(
        ctx: &RenderContext,
        camera_bgl: &wgpu::BindGroupLayout,
        object_bgl: &wgpu::BindGroupLayout,
    ) -> Result<Self, RenderError> {
        let device = ctx.device();
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("pick shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/pick.wgsl").into()),
        });

        let id_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pick id bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: std::num::NonZeroU64::new(PICK_ID_BYTES),
                },
                count: None,
            }],
        });

        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pick pipeline layout"),
            bind_group_layouts: &[Some(camera_bgl), Some(object_bgl), Some(&id_bgl)],
            immediate_size: 0,
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("pick pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                // 只用 position，但 stride 仍是完整 Vertex 的 32 字节：
                // pick pass 与颜色 pass 画的是同一批顶点缓冲。
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: earth_formats::Vertex::STRIDE,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &[wgpu::VertexAttribute {
                        offset: 0,
                        shader_location: 0,
                        format: wgpu::VertexFormat::Float32x3,
                    }],
                })],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: PICK_FORMAT,
                    // 整数格式不允许混合。
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Greater),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let camera_uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pick camera uniform"),
            size: std::mem::size_of::<CameraUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let camera_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pick camera bind group"),
            layout: camera_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: camera_uniform.as_entire_binding(),
            }],
        });

        let stride = device.limits().min_uniform_buffer_offset_alignment;
        let (ids, id_bind_group, id_capacity) = make_id_buffer(ctx, &id_bgl, 64, stride);

        let color_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("pick color"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: PICK_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: Some(wgpu::TextureViewDimension::D2),
        });
        let color_view = color_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let depth_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("pick depth"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
            texture_binding_view_dimension: Some(wgpu::TextureViewDimension::D2),
        });
        let depth_view = depth_texture.create_view(&wgpu::TextureViewDescriptor::default());

        Ok(Self {
            pipeline,
            camera_uniform,
            camera_bind_group,
            id_bgl,
            ids,
            id_bind_group,
            id_capacity,
            stride,
            color_texture,
            color_view,
            depth_texture,
            depth_view,
        })
    }
}

/// 分配一段「每 slot 一个 ID」的动态偏移 uniform 缓冲。
fn make_id_buffer(
    ctx: &RenderContext,
    bgl: &wgpu::BindGroupLayout,
    capacity: usize,
    stride: u32,
) -> (wgpu::Buffer, wgpu::BindGroup, usize) {
    let size = u64::from(stride) * capacity as u64;
    let buffer = ctx.device().create_buffer(&wgpu::BufferDescriptor {
        label: Some("pick ids"),
        size,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let bind_group = ctx.device().create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("pick id bind group"),
        layout: bgl,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: &buffer,
                offset: 0,
                // 绑定范围只取一个 PickId（16 字节）；实际读哪一段由
                // set_bind_group 的 dynamic offset 决定。
                size: std::num::NonZeroU64::new(PICK_ID_BYTES),
            }),
        }],
    });
    (buffer, bind_group, capacity)
}

/// 地球表面渲染器。
///
/// 持有管线与屏幕尺寸相关的资源。屏幕尺寸变化时需要重建深度纹理，
/// 通过 [`Self::resize`] 更新。
///
/// # 多网格 / 多绘制命令
///
/// [`Self::upload_tiles`] 一次替换整批瓦片，[`Self::render`] 对每段几何
/// 各发一次 `draw_indexed`。相机（group 0）、物体（group 1）、影像
/// （group 2）三组绑定在整个 pass 里只设一次，状态切换开销与瓦片数无关。
/// 旧的单网格入口 [`Self::upload_mesh`] 保留为「只有一个瓦片」的特例，
/// 因此已有调用点与测试逐字节兼容。
pub struct GlobeRenderer {
    pipeline: wgpu::RenderPipeline,
    /// 带水印通道（36 字节顶点）的同款管线。
    ///
    /// 两套管线的着色器、绑定组、深度状态完全一致，只差顶点布局。
    /// 放在这里而不是临时创建，是因为 `create_render_pipeline` 会编译
    /// 着色器，每帧调用就是几百毫秒的卡顿。
    water_pipeline: wgpu::RenderPipeline,
    camera_uniform: wgpu::Buffer,
    camera_bind_group: wgpu::BindGroup,
    object_uniform: wgpu::Buffer,
    object_bind_group: wgpu::BindGroup,
    tiles: Vec<GpuMesh>,
    total_indices: u64,
    depth_view: Option<wgpu::TextureView>,
    size: (u32, u32),
    // 分组 2：影像。纹理必须自己持有，否则 bind group 里的 view 会悬空。
    imagery_bgl: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    imagery_texture: wgpu::Texture,
    imagery_bind_group: wgpu::BindGroup,
    imagery_size: (u32, u32),
    /// 1×1 GPU ID 拾取 pass，与颜色 pass 资源隔离。
    pick: PickPass,
}

impl GlobeRenderer {
    /// 创建渲染器。
    ///
    /// 会立即编译着色器并创建管线。着色器有语法错误会在这里暴露，
    /// 而不是等到第一次绘制。
    pub fn new(ctx: &RenderContext, width: u32, height: u32) -> Result<Self, RenderError> {
        let device = ctx.device();

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("earth shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/earth.wgsl").into()),
        });

        // --- 绑定组布局 ---
        //
        // 分组 0：相机（全局，每帧一次）
        // 分组 1：物体（每物体一次）
        //
        // 分开的好处是相机 uniform 每帧只写一次，
        // 而物体 uniform 可以按需更新，减少带宽。
        let camera_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("camera bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let object_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("object bgl"),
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

        // --- 分组 2：影像纹理 ---
        //
        // 永远保持一个合法的绑定：默认 1×1 白色纹理。这样调用方可以完全
        // 不碰影像 API，渲染结果与加影像之前一致（WGSL 用
        // `textureDimensions` 判定是否启用影像，无需额外的 uniform 字段）。
        let imagery_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("imagery bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("imagery sampler"),
            // u 在接缝处 u=0 与 u=1 是同一条经线，Repeat 让线性过滤
            // 跨接缝时取到正确的相邻像素，不会出现一条竖直色差线。
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });

        let white = RgbaImage::solid(1, 1, [255, 255, 255, 255])
            .map_err(|e| RenderError::Upload(format!("默认影像构造失败：{e}")))?;
        let imagery_texture = create_imagery_texture(ctx, 1, 1)?;
        write_rgba_texture(ctx, &imagery_texture, &white)?;
        let imagery_bind_group =
            make_imagery_bind_group(ctx, &imagery_texture, &imagery_bgl, &sampler);

        // --- 管线 ---
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("earth pipeline layout"),
            bind_group_layouts: &[Some(&camera_bgl), Some(&object_bgl), Some(&imagery_bgl)],
            immediate_size: 0,
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("earth pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: earth_formats::Vertex::STRIDE,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    // 必须与 earth_formats::Vertex 的字段顺序一致：
                    // position(3) + normal(3) + uv(2)
                    attributes: &[
                        wgpu::VertexAttribute {
                            offset: 0,
                            shader_location: 0,
                            format: wgpu::VertexFormat::Float32x3,
                        },
                        wgpu::VertexAttribute {
                            offset: 12,
                            shader_location: 1,
                            format: wgpu::VertexFormat::Float32x3,
                        },
                        wgpu::VertexAttribute {
                            offset: 24,
                            shader_location: 2,
                            format: wgpu::VertexFormat::Float32x2,
                        },
                    ],
                })],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: COLOR_FORMAT,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                // 逆时针为正面（与 sphere.rs 生成的绕序一致）
                front_face: wgpu::FrontFace::Ccw,
                // 地球从外部看才需要渲染。关掉背面剔除会多画一半三角形，
                // 但也避免了绕序写错导致地球消失——首版选择关掉更稳妥。
                cull_mode: None,
                ..Default::default()
            },
            // Reverse-Z：近处深度值更大，所以用 Greater
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Greater),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        // --- 相机 uniform ---
        let camera_uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("camera uniform"),
            size: std::mem::size_of::<CameraUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let camera_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("camera bind group"),
            layout: &camera_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: camera_uniform.as_entire_binding(),
            }],
        });

        // --- 物体 uniform：所有瓦片共享一份 ---
        //
        // 地球本体是一个刚体，R·A 与 R·(O−C) 对每个瓦片都相同。
        // 把 uniform 提到渲染器级别后，group 1 在整个 render pass 里
        // 只需 set 一次；瓦片数从 1 涨到几百也不会多出绑定组。
        let object_data = ObjectUniform {
            linear: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            translation: [0.0, 0.0, 0.0, 0.0],
            base_color: [1.0, 1.0, 1.0, 1.0],
        };
        let object_uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("object uniform"),
            contents: bytemuck::bytes_of(&object_data),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let object_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("object bind group"),
            layout: &object_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: object_uniform.as_entire_binding(),
            }],
        });

        // 同一份着色器、同一组绑定，只把顶点布局换成 36 字节（含 water 通道）。
        // 单独建一条管线而不是用可选的着色器变体，是为了让
        // 「有没有水印」只影响顶点流，不影响着色逻辑本身。
        let water_pipeline = {
            let vertex_buffers = [Some(wgpu::VertexBufferLayout {
                array_stride: earth_formats::TerrainVertex::STRIDE,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &WATER_VERTEX_ATTRIBUTES,
            })];
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("earth pipeline (water)"),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    // 带水印的入口才会读 @location(3)。
                    entry_point: Some("vs_water"),
                    buffers: &vertex_buffers,
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_main"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: COLOR_FORMAT,
                        // 必须与主管线一致：`BlendMode::None` 对应
                        // `replace`。写 `ALPHA_BLENDING` 会让片元的 rgb
                        // 与 alpha=1 相乘后混到清屏色上，整幅画面变成
                        // 纯背景色——而且不报错，只有像素级测试能发现。
                        blend: Some(wgpu::BlendState::REPLACE),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    // wgpu 31 这两项是 Option：None 表示沿用默认（写深度 / Less），
                    // 本项目必须显式给 Some，否则 Reverse-Z 会静默退回普通 Z。
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Greater),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            })
        };

        let pick = PickPass::new(ctx, &camera_bgl, &object_bgl)?;

        let mut renderer = Self {
            pipeline,
            water_pipeline,
            camera_uniform,
            camera_bind_group,
            object_uniform,
            object_bind_group,
            tiles: Vec::new(),
            total_indices: 0,
            depth_view: None,
            size: (0, 0),
            imagery_bgl,
            sampler,
            imagery_texture,
            imagery_bind_group,
            imagery_size: (1, 1),
            pick,
        };
        renderer.resize(ctx, width, height);
        Ok(renderer)
    }

    /// 上传**单个**网格（旧入口，等价于只上传一个瓦片）。
    ///
    /// 保留它是为了让「先看到地球」的调用点与全部既有测试不受影响；
    /// 分块 LOD 路径请直接用 [`Self::upload_tiles`]。
    pub fn upload_mesh(
        &mut self,
        ctx: &RenderContext,
        mesh: &Mesh,
        color: [f32; 4],
    ) -> Result<(), RenderError> {
        self.upload_tiles(ctx, &[mesh], color)
    }

    /// 用一批瓦片网格**整体替换**当前几何。
    ///
    /// # 为什么是整体替换而不是增量
    ///
    /// LOD 每帧选出的瓦片集可能完全不同（相机一转，上一帧的瓦片大半
    /// 作废）。增量更新要维护句柄映射、处理父瓦片被四个子瓦片替换的
    /// 情况，复杂度高且容易留下「已删除却仍被绘制」的幽灵网格。
    /// 瓦片数在几十到几百量级、每段几何只有几百个顶点，整批重建
    /// GPU buffer 的成本远低于把状态机写错的风险。
    ///
    /// 调用方负责只在瓦片集真的变化时调用（见
    /// `earth-engine::RenderSession::sync_tiles`），静态画面不会每帧重建。
    pub fn upload_tiles(
        &mut self,
        ctx: &RenderContext,
        meshes: &[&Mesh],
        color: [f32; 4],
    ) -> Result<(), RenderError> {
        for (i, m) in meshes.iter().enumerate() {
            m.validate()
                .map_err(|e| RenderError::Upload(format!("瓦片[{i}] 网格非法：{e}")))?;
        }

        let device = ctx.device();
        let mut tiles = Vec::with_capacity(meshes.len());
        let mut total_indices = 0u64;
        for m in meshes {
            let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("tile vertices"),
                contents: m.vertex_bytes(),
                usage: wgpu::BufferUsages::VERTEX,
            });
            let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("tile indices"),
                contents: m.index_bytes(),
                usage: wgpu::BufferUsages::INDEX,
            });
            let index_count = m.indices.len() as u32;
            total_indices += u64::from(index_count);
            tiles.push(GpuMesh {
                vertex_buffer,
                index_buffer,
                index_count,
                water: false,
            });
        }
        self.commit_tiles(ctx, tiles, total_indices, color);
        Ok(())
    }

    /// 用一批**带水印**的地形网格整体替换当前几何。
    ///
    /// 与 [`Self::upload_tiles`] 的唯一区别是顶点步长 36 字节并多一个
    /// `water` 属性；绘制时会自动切到 `water_pipeline`。
    /// 与默认格式混用是允许的：`GpuMesh.water` 逐段记录，绘制前按需要
    /// `set_pipeline` 切换（同 key 的连续瓦片只切一次）。
    pub fn upload_terrain_tiles(
        &mut self,
        ctx: &RenderContext,
        meshes: &[&TerrainMesh],
        color: [f32; 4],
    ) -> Result<(), RenderError> {
        for (i, m) in meshes.iter().enumerate() {
            m.validate()
                .map_err(|e| RenderError::Upload(format!("地形瓦片[{i}] 网格非法：{e}")))?;
        }

        let device = ctx.device();
        let mut tiles = Vec::with_capacity(meshes.len());
        let mut total_indices = 0u64;
        for m in meshes {
            let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("terrain tile vertices"),
                contents: m.vertex_bytes(),
                usage: wgpu::BufferUsages::VERTEX,
            });
            let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("terrain tile indices"),
                contents: m.index_bytes(),
                usage: wgpu::BufferUsages::INDEX,
            });
            let index_count = m.indices.len() as u32;
            total_indices += u64::from(index_count);
            tiles.push(GpuMesh {
                vertex_buffer,
                index_buffer,
                index_count,
                water: true,
            });
        }
        self.commit_tiles(ctx, tiles, total_indices, color);
        Ok(())
    }

    /// 把已建好的 GPU 几何与物体 uniform 一起提交。
    fn commit_tiles(
        &mut self,
        ctx: &RenderContext,
        tiles: Vec<GpuMesh>,
        total_indices: u64,
        color: [f32; 4],
    ) {
        let object_data = ObjectUniform {
            linear: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            translation: [0.0, 0.0, 0.0, 0.0],
            base_color: color,
        };
        ctx.queue()
            .write_buffer(&self.object_uniform, 0, bytemuck::bytes_of(&object_data));

        self.tiles = tiles;
        self.total_indices = total_indices;
    }

    /// 当前瓦片（几何段）数量，也就是一帧里的 draw call 数。
    pub fn tile_count(&self) -> usize {
        self.tiles.len()
    }

    /// 当前上传的索引总数（三角形数 = `total_index_count() / 3`）。
    ///
    /// 供性能面板统计几何吞吐量，不需要额外遍历 GPU 资源。
    pub fn total_index_count(&self) -> u64 {
        self.total_indices
    }

    /// 更新相机投影矩阵。
    ///
    /// **只传投影矩阵 P**，不要传 `P·V` 或 `P·(R·A)`。
    /// 视图旋转属于每个物体自己的 `linear`（见 [`Self::set_object`]），
    /// 这样同一帧里所有物体共用一份相机 uniform。
    ///
    /// 传错的后果：几何位置完全错乱，通常表现为「什么都看不到」。
    pub fn set_camera(&self, ctx: &RenderContext, projection: [[f32; 4]; 4]) {
        let data = CameraUniform::new(projection);
        ctx.queue()
            .write_buffer(&self.camera_uniform, 0, bytemuck::bytes_of(&data));
    }

    /// 调整尺寸。会重建深度纹理。
    ///
    /// 尺寸为 0 时（窗口最小化）不创建纹理——创建 0 尺寸纹理
    /// 在多数后端会直接报错。
    pub fn resize(&mut self, ctx: &RenderContext, width: u32, height: u32) {
        if width == 0 || height == 0 {
            self.depth_view = None;
            self.size = (width, height);
            return;
        }
        if self.size == (width, height) && self.depth_view.is_some() {
            return;
        }

        let texture = ctx.device().create_texture(&wgpu::TextureDescriptor {
            label: Some("depth texture"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
            texture_binding_view_dimension: Some(wgpu::TextureViewDimension::D2),
        });

        self.depth_view = Some(texture.create_view(&wgpu::TextureViewDescriptor::default()));
        self.size = (width, height);
    }

    /// 更新物体的完整相对变换与颜色。
    ///
    /// # 参数
    ///
    /// - `rel`：由 [`earth_math::relative::RelativeTransform::compute`] 产出的
    ///   相对变换。其 `linear` 已含世界→相机的旋转 R，
    ///   `translation` 已乘过 R。
    /// - `color`：基础颜色。
    ///
    /// # 为什么必须整体传进来
    ///
    /// `linear` 和 `translation` 必须**成对**使用：`translation` 是
    /// `R·(O−C)`，其 R 与 `linear` 里的 R 是同一个。只改其中一个
    /// 会让两者不自洽，几何跑到错误位置。
    pub fn set_object(
        &self,
        ctx: &RenderContext,
        rel: &earth_math::relative::RelativeTransform,
        color: [f32; 4],
    ) {
        let l = rel.linear;
        let data = ObjectUniform {
            linear: [
                [l[0][0], l[0][1], l[0][2], 0.0],
                [l[1][0], l[1][1], l[1][2], 0.0],
                [l[2][0], l[2][1], l[2][2], 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            translation: [
                rel.translation[0],
                rel.translation[1],
                rel.translation[2],
                0.0,
            ],
            base_color: color,
        };
        // 所有瓦片共享这一份 uniform，写一次即可。
        ctx.queue()
            .write_buffer(&self.object_uniform, 0, bytemuck::bytes_of(&data));
    }

    /// 上传地球影像纹理，替换当前影像。
    ///
    /// **安全接口**：全程走 wgpu 的 `write_texture`，没有裸指针，也不要求
    /// 调用方保证任何生命周期——纹理由 `GlobeRenderer` 自己持有，
    /// 绑定组里的 view 由 wgpu 内部计数。
    ///
    /// # 行对齐
    ///
    /// WebGPU 要求多行纹理拷贝的 `bytes_per_row` 是 256 的倍数。这里按行
    /// 补齐后一次上传，避免把「2048 宽 × 4 恰好对齐」当成通用规律
    /// （换成 1920 宽就会验证失败）。
    pub fn set_imagery(
        &mut self,
        ctx: &RenderContext,
        image: &RgbaImage,
    ) -> Result<(), RenderError> {
        let texture = create_imagery_texture(ctx, image.width(), image.height())?;
        write_rgba_texture(ctx, &texture, image)?;
        let bind_group = make_imagery_bind_group(ctx, &texture, &self.imagery_bgl, &self.sampler);
        self.imagery_texture = texture;
        self.imagery_bind_group = bind_group;
        self.imagery_size = (image.width(), image.height());
        Ok(())
    }

    /// 更新影像内容，尺寸不变时**原地写纹理**，不重建 texture / bind group。
    ///
    /// 图集模式下尺寸固定、内容随相机移动变化，每次都重建一张几十 MB
    /// 的纹理既浪费显存又拖慢 LOD 切换。尺寸变了才退回
    /// [`Self::set_imagery`] 重建。
    pub fn update_imagery(
        &mut self,
        ctx: &RenderContext,
        image: &RgbaImage,
    ) -> Result<(), RenderError> {
        if self.imagery_size != (image.width(), image.height()) {
            return self.set_imagery(ctx, image);
        }
        write_rgba_texture(ctx, &self.imagery_texture, image)
    }

    /// 只把 `regions` 里的像素矩形写入已存在的影像纹理。
    ///
    /// 图集模式下相机移动通常只影响几个 slot，整张 2176×2176 纹理约
    /// 19 MB；按 68×68 的脏矩形上传只有几十 KB。这里**不重建 texture
    /// 与 bind group**，只发若干次带 `origin` 的 `write_texture`。
    ///
    /// 尺寸不匹配（首次绑定、切换到整幅贴图）时退回
    /// [`Self::set_imagery`] 做一次全量重建，保证不会出现「只写了一小块、
    /// 其余还是黑」的状态。
    pub fn update_imagery_regions(
        &mut self,
        ctx: &RenderContext,
        image: &RgbaImage,
        regions: &[AtlasRegion],
    ) -> Result<(), RenderError> {
        if self.imagery_size != (image.width(), image.height()) {
            return self.set_imagery(ctx, image);
        }
        let (w, h) = self.imagery_size;
        for r in regions {
            if r.width == 0 || r.height == 0 {
                continue;
            }
            if r.right() > w || r.bottom() > h {
                return Err(RenderError::Upload(format!(
                    "图集脏区域 ({}, {}, {}, {}) 超出纹理 {}×{}",
                    r.x, r.y, r.width, r.height, w, h
                )));
            }
            write_rgba_region(ctx, &self.imagery_texture, image, r)?;
        }
        Ok(())
    }

    /// 清除影像，回到 1×1 白纹理与 UV 网格调试视图。
    pub fn clear_imagery(&mut self, ctx: &RenderContext) -> Result<(), RenderError> {
        let white = RgbaImage::solid(1, 1, [255, 255, 255, 255])
            .map_err(|e| RenderError::Upload(format!("默认影像构造失败：{e}")))?;
        self.set_imagery(ctx, &white)
    }

    /// 当前影像尺寸。`(1, 1)` 表示未上传真实影像。
    pub fn imagery_size(&self) -> (u32, u32) {
        self.imagery_size
    }

    /// 是否已上传真实影像。
    pub fn has_imagery(&self) -> bool {
        self.imagery_size.0 > 1 || self.imagery_size.1 > 1
    }

    /// 绘制一帧。
    ///
    /// `target` 是 swapchain 或离屏纹理的视图。已上传的每段几何
    /// （[`Self::tile_count`] 个瓦片）各产生一次 `draw_indexed`。
    ///
    /// # 清屏值
    ///
    /// 颜色用深蓝黑（不是纯黑，便于区分「没画」和「画黑了」）。
    /// **深度清 `0.0`**——这是 Reverse-Z 的要求，写成 1.0 会让
    /// 所有几何被深度测试拒掉，画面只剩背景色。
    pub fn render(
        &self,
        ctx: &RenderContext,
        target: &wgpu::TextureView,
    ) -> Result<(), RenderError> {
        if self.depth_view.is_none() {
            return Err(RenderError::SurfaceUnavailable("尺寸为零，跳过绘制".into()));
        }
        if self.tiles.is_empty() {
            return Err(RenderError::InvalidHandle("尚未上传网格".into()));
        }

        let mut encoder = ctx
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("earth encoder"),
            });

        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("earth pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.02,
                            g: 0.03,
                            b: 0.06,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: self.depth_view.as_ref().expect("已检查非空"),
                    depth_ops: Some(wgpu::Operations {
                        // Reverse-Z：清 0.0 = 无穷远
                        load: wgpu::LoadOp::Clear(0.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });

            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.camera_bind_group, &[]);
            pass.set_bind_group(1, &self.object_bind_group, &[]);
            pass.set_bind_group(2, &self.imagery_bind_group, &[]);
            // 分块 LOD：每段几何一次 draw call。三组绑定只设一次，
            // 每瓦片仅切换 vertex/index buffer，状态切换成本最低。
            //
            // 带水印的地形瓦片用另一条管线（36 字节顶点）。按需切换而不是
            // 「每瓦片都设一次」：同一批瓦片布局通常一致，连续同类只切一次。
            let mut pipeline_is_water = false;
            for mesh in &self.tiles {
                if mesh.water != pipeline_is_water {
                    if mesh.water {
                        pass.set_pipeline(&self.water_pipeline);
                    } else {
                        pass.set_pipeline(&self.pipeline);
                    }
                    pipeline_is_water = mesh.water;
                }
                pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
                pass.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..mesh.index_count, 0, 0..1);
            }
        }

        ctx.queue().submit(Some(encoder.finish()));
        Ok(())
    }

    /// 执行一次 GPU ID 拾取 pass，把每个瓦片的 ID 写进 1×1 的 `R32Uint` 目标。
    ///
    /// # 为什么用 dynamic offset 而不是逐次 `write_buffer`
    ///
    /// `queue.write_buffer` 在**提交点**执行，而 render pass 里的多次
    /// `draw_indexed` 属于同一次提交。若在 pass 里每画一个瓦片就改同一个
    /// uniform，所有绘制都会读到最后一次写的值——典型且不报错的静默 bug。
    /// 正确做法是每段几何占一个 256 字节对齐的 slot，用
    /// `set_bind_group(2, ..., &[offset])` 在录制时切换绑定范围。
    ///
    /// `ids` 必须与 [`Self::tile_count`] 等长，与 [`Self::upload_tiles`]
    /// 的顺序一一对应；`0` 保留给「不可拾取 / 未命中」。
    pub fn render_pick(
        &mut self,
        ctx: &RenderContext,
        projection: [[f32; 4]; 4],
        ids: &[u32],
    ) -> Result<(), RenderError> {
        if self.tiles.is_empty() {
            return Err(RenderError::InvalidHandle("尚未上传网格，无法拾取".into()));
        }
        if ids.len() != self.tiles.len() {
            return Err(RenderError::Upload(format!(
                "拾取 ID 数 {} 与几何段数 {} 不一致",
                ids.len(),
                self.tiles.len()
            )));
        }

        let pick = &mut self.pick;
        let tiles = &self.tiles;
        let object_bg = &self.object_bind_group;

        // 拾取相机用独立的 uniform，不覆盖主画面的投影矩阵。
        let cam = CameraUniform::new(projection);
        ctx.queue()
            .write_buffer(&pick.camera_uniform, 0, bytemuck::bytes_of(&cam));

        if ids.len() > pick.id_capacity {
            let cap = (ids.len() * 2).max(pick.id_capacity * 2);
            let (buf, bg, capacity) = make_id_buffer(ctx, &pick.id_bgl, cap, pick.stride);
            pick.ids = buf;
            pick.id_bind_group = bg;
            pick.id_capacity = capacity;
        }

        let stride = pick.stride as usize;
        let mut data = vec![0u8; stride * ids.len()];
        for (i, &id) in ids.iter().enumerate() {
            data[i * stride..i * stride + 4].copy_from_slice(&id.to_le_bytes());
        }
        ctx.queue().write_buffer(&pick.ids, 0, &data);

        let mut encoder = ctx
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("pick encoder"),
            });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("pick pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &pick.color_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        // R32Uint 清成 0；wgpu 按格式的 sample_type 把
                        // Color 的 f64 分量转成 u32（见 wgpu-hal conv）。
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.0,
                            g: 0.0,
                            b: 0.0,
                            a: 0.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &pick.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        // 与主 pass 相同的 Reverse-Z 清屏值。
                        load: wgpu::LoadOp::Clear(0.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });

            pass.set_pipeline(&pick.pipeline);
            pass.set_bind_group(0, &pick.camera_bind_group, &[]);
            pass.set_bind_group(1, object_bg, &[]);
            for (i, mesh) in tiles.iter().enumerate() {
                let offset = (i as u32).saturating_mul(pick.stride);
                pass.set_bind_group(2, &pick.id_bind_group, &[offset]);
                pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
                pass.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..mesh.index_count, 0, 0..1);
            }
        }
        ctx.queue().submit(Some(encoder.finish()));
        Ok(())
    }

    /// 读回 1×1 拾取目标的 ID。`0` 表示该像素没有命中任何几何。
    pub fn read_pick(&self, ctx: &RenderContext) -> Result<u32, RenderError> {
        let buffer = ctx.device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("pick readback"),
            size: 256,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = ctx
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("pick readback encoder"),
            });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.pick.color_texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    // 单行拷贝也填 256 对齐值，避免不同后端的宽松校验差异。
                    bytes_per_row: Some(256),
                    rows_per_image: Some(1),
                },
            },
            wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
        ctx.queue().submit(Some(encoder.finish()));

        let slice = buffer.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        ctx.wait_idle();
        let data = slice
            .get_mapped_range()
            .map_err(|e| RenderError::Upload(format!("拾取读回失败：{e}")))?;
        let id = u32::from_le_bytes([data[0], data[1], data[2], data[3]]);
        drop(data);
        buffer.unmap();
        Ok(id)
    }

    /// 渲染拾取视锥并读回 ID，一次调用完成 Cesium `Scene.pick` 的 GPU 部分。
    pub fn pick_at(
        &mut self,
        ctx: &RenderContext,
        projection: [[f32; 4]; 4],
        ids: &[u32],
    ) -> Result<u32, RenderError> {
        self.render_pick(ctx, projection, ids)?;
        self.read_pick(ctx)
    }

    /// 当前是否可绘制。
    pub fn is_ready(&self) -> bool {
        !self.tiles.is_empty() && self.depth_view.is_some()
    }

    /// 当前尺寸。
    pub fn size(&self) -> (u32, u32) {
        self.size
    }
}

/// 创建一张可作为采样源 + 拷贝目标的 sRGB 纹理。
fn create_imagery_texture(
    ctx: &RenderContext,
    width: u32,
    height: u32,
) -> Result<wgpu::Texture, RenderError> {
    if width == 0 || height == 0 {
        return Err(RenderError::Upload("影像尺寸不能为零".into()));
    }
    let max = ctx.device().limits().max_texture_dimension_2d;
    if width > max || height > max {
        return Err(RenderError::Upload(format!(
            "影像 {width}×{height} 超过设备 2D 纹理上限 {max}"
        )));
    }
    Ok(ctx.device().create_texture(&wgpu::TextureDescriptor {
        label: Some("earth imagery"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        // sRGB：采样时自动线性化，输出到 sRGB 附件时再编码回来，
        // 因此卫星影像的观感与源 JPEG 一致，不会整体偏暗。
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: Some(wgpu::TextureViewDimension::D2),
    }))
}

/// 把 RGBA 字节写入纹理，自动做 256 字节行对齐。
fn write_rgba_texture(
    ctx: &RenderContext,
    texture: &wgpu::Texture,
    image: &RgbaImage,
) -> Result<(), RenderError> {
    let width = image.width() as usize;
    let height = image.height() as usize;
    let row_bytes = width * 4;
    let padded = row_bytes.div_ceil(256) * 256;
    let total = padded
        .checked_mul(height)
        .ok_or_else(|| RenderError::Upload("影像行缓冲大小溢出".into()))?;
    let mut data = vec![0u8; total];
    let src = image.as_slice();
    for y in 0..height {
        let from = y * row_bytes;
        let to = y * padded;
        data[to..to + row_bytes].copy_from_slice(&src[from..from + row_bytes]);
    }
    ctx.queue().write_texture(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &data,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(padded as u32),
            rows_per_image: Some(image.height()),
        },
        wgpu::Extent3d {
            width: image.width(),
            height: image.height(),
            depth_or_array_layers: 1,
        },
    );
    Ok(())
}

/// 把 RGBA 图的一个子矩形写入纹理，自动做 256 字节行对齐。
///
/// 与 [`write_rgba_texture`] 的区别是带 `origin`：只更新图集里的一个
/// slot，不动其余像素。WebGPU 要求多行拷贝的 `bytes_per_row` 为 256 的
/// 倍数，所以仍然要按行补齐，但补齐的是 68×4=272→512 字节，而不是
/// 整张图 2176×4 的 8704 字节。
fn write_rgba_region(
    ctx: &RenderContext,
    texture: &wgpu::Texture,
    image: &RgbaImage,
    r: &AtlasRegion,
) -> Result<(), RenderError> {
    let w = r.width as usize;
    let h = r.height as usize;
    let row_bytes = w * 4;
    let padded = row_bytes.div_ceil(256) * 256;
    let total = padded
        .checked_mul(h)
        .ok_or_else(|| RenderError::Upload("图集区域行缓冲大小溢出".into()))?;
    let mut data = vec![0u8; total];
    let src = image.as_slice();
    let full_w = image.width() as usize;
    for ly in 0..h {
        let from = ((r.y as usize + ly) * full_w + r.x as usize) * 4;
        let to = ly * padded;
        data[to..to + row_bytes].copy_from_slice(&src[from..from + row_bytes]);
    }
    ctx.queue().write_texture(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d {
                x: r.x,
                y: r.y,
                z: 0,
            },
            aspect: wgpu::TextureAspect::All,
        },
        &data,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(padded as u32),
            rows_per_image: Some(r.height),
        },
        wgpu::Extent3d {
            width: r.width,
            height: r.height,
            depth_or_array_layers: 1,
        },
    );
    Ok(())
}

/// 用给定纹理重建分组 2 的绑定组。
fn make_imagery_bind_group(
    ctx: &RenderContext,
    texture: &wgpu::Texture,
    bgl: &wgpu::BindGroupLayout,
    sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    ctx.device().create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("imagery bind group"),
        layout: bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    })
}

/// 便捷：把 `earth_math` 的 f64 投影矩阵转成 f32 数组。
///
/// 注意传进来的应该是**相对空间**的 `P · (R·A)`。
pub fn to_f32_matrix(m: glam::Mat4) -> [[f32; 4]; 4] {
    m.to_cols_array_2d()
}

/// 供离屏渲染使用的纹理包。
pub struct OffscreenTarget {
    /// 颜色纹理。
    pub texture: wgpu::Texture,
    /// 颜色视图（作为渲染目标）。
    pub view: wgpu::TextureView,
    /// 尺寸。
    pub size: (u32, u32),
}

impl OffscreenTarget {
    /// 创建离屏颜色目标。用于测试与截图。
    pub fn new(ctx: &RenderContext, width: u32, height: u32) -> Self {
        let texture = ctx.device().create_texture(&wgpu::TextureDescriptor {
            label: Some("offscreen color"),
            size: wgpu::Extent3d {
                width: width.max(1),
                height: height.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: COLOR_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: Some(wgpu::TextureViewDimension::D2),
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        Self {
            texture,
            view,
            size: (width, height),
        }
    }

    /// 把渲染结果读回 CPU（BGRA8 sRGB 字节）。
    ///
    /// 同步等待 GPU，仅用于测试与截图。
    pub fn read_back(&self, ctx: &RenderContext) -> Result<Vec<u8>, RenderError> {
        let (w, h) = self.size;
        // 每行字节数必须 256 对齐（WebGPU 规范要求）
        let unpadded = w as usize * 4;
        let align = 256usize;
        let padded = unpadded.div_ceil(align) * align;

        let buffer = ctx.device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: (padded * h as usize) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut encoder = ctx
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("readback encoder"),
            });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded as u32),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        ctx.queue().submit(Some(encoder.finish()));

        let slice = buffer.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        ctx.wait_idle();

        let data = slice
            .get_mapped_range()
            .map_err(|e| RenderError::Upload(format!("读回失败：{e}")))?;
        // 去掉行尾 padding
        let mut out = Vec::with_capacity(unpadded * h as usize);
        for row in 0..h as usize {
            let start = row * padded;
            out.extend_from_slice(&data[start..start + unpadded]);
        }
        drop(data);
        buffer.unmap();
        Ok(out)
    }
}

/// 共享的渲染器句柄。
pub type SharedRenderer = Arc<GlobeRenderer>;
