//! **真实 GPU 上的集成测试**：不是 mock，是真的创建设备、管线、纹理。
//!
//! # 为什么必须有这一层
//!
//! `format.rs` 的单测只验证「映射表对不对」，但它们**证明不了**
//! 「这组描述真的能被 wgpu 接受」。v1 的教训：`cargo test` 全绿、
//! Web 全黑，因为从没有一次「真的创建过管线」。
//!
//! # 无 GPU 时跳过
//!
//! 用 `wgpu::Instance::new` 找不到适配器时直接 return 并打印原因，
//! 不判失败——CI 容器里通常没有 GPU。

use render_gpu::{
    BufferDesc, BufferUsage, CullMode, DepthState, Gpu, PrimitiveTopology, RawVertex,
    RenderPipelineDesc, TextureDesc, TextureFormat,
};
use render_wgpu::WgpuGpu;

/// 尝试创建一个 headless 设备。失败返回 `None`（打印原因）。
fn try_device() -> Option<WgpuGpu> {
    // wgpu 31：`Instance::new` 收值，`InstanceDescriptor` 无 `Default`，
    // 要显式给出全部字段（`backends` 是位标志，不是枚举）。
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::all(),
        flags: wgpu::InstanceFlags::default(),
        memory_budget_thresholds: wgpu::MemoryBudgetThresholds::default(),
        backend_options: wgpu::BackendOptions::default(),
        // headless：没有窗口，也就不需要 display 连接。
        // （有窗口时要传 `winit` 的 `OwnedDisplayHandle`。）
        display: None,
    });
    match pollster::block_on(WgpuGpu::new_device(&instance, None)) {
        Ok(g) => Some(g),
        Err(e) => {
            eprintln!("跳过：本次环境没有可用 GPU（{e}）");
            None
        }
    }
}

/// 最小可用 WGSL：一个全屏三角形，纯色输出。
///
/// 刻意**不用** `textureSample`，因为它需要绑定组，而本测试只验证管线。
const MINIMAL_WGSL: &str = r#"
struct Camera { mvp: mat4x4<f32> }
@group(0) @binding(0) var<uniform> camera: Camera;

struct VsIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
}

struct VsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs_main(in: VsIn) -> VsOut {
    var out: VsOut;
    out.clip = camera.mvp * vec4<f32>(in.position, 1.0);
    out.uv = in.uv;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    return vec4<f32>(in.uv, 0.5, 1.0);
}
"#;

/// **管线能在真 GPU 上创建成功。**
///
/// 这条覆盖了单测覆盖不到的东西：WGSL 语法、顶点布局与着色器 `@location`
/// 的匹配、深度状态、目标格式。任何一处不对，这里会失败。
#[test]
fn 真实创建渲染管线() {
    let Some(mut gpu) = try_device() else {
        return;
    };
    let desc = RenderPipelineDesc {
        label: "headless-test",
        shader: MINIMAL_WGSL.to_string(),
        vs_entry: "vs_main".to_string(),
        fs_entry: "fs_main".to_string(),
        vertex_layout: RawVertex::layout(),
        instance_layout: None,
        color_format: TextureFormat::Bgra8UnormSrgb,
        depth: DepthState::reverse_z(),
        topology: PrimitiveTopology::TriangleList,
        cull: CullMode::Back,
    };
    let r = gpu.create_render_pipeline(&desc);
    assert!(
        r.is_ok(),
        "管线创建失败：{:?}（这类失败在 v1 里表现为「画面全黑且不报错」）",
        r.err()
    );
}

/// **顶点缓冲能在真 GPU 上创建并写入。**
#[test]
fn 真实创建顶点缓冲() {
    let Some(mut gpu) = try_device() else {
        return;
    };
    let verts = [
        RawVertex {
            position: [0.0, 0.0, 0.0],
            normal: [0.0, 0.0, 1.0],
            uv: [0.0, 0.0],
            color: [1.0, 1.0, 1.0, 1.0],
        },
        RawVertex {
            position: [1.0, 0.0, 0.0],
            normal: [0.0, 0.0, 1.0],
            uv: [1.0, 0.0],
            color: [1.0, 1.0, 1.0, 1.0],
        },
    ];
    let bytes = bytemuck::cast_slice(&verts);
    let desc = BufferDesc {
        size: bytes.len() as u64,
        usage: BufferUsage::vertex(),
        label: "verts",
    };
    let buf = gpu.create_buffer(&desc).expect("创建顶点缓冲");
    gpu.write_buffer(&buf, 0, bytes).expect("写入顶点数据");
}

/// **纹理能在真 GPU 上创建、上传、建视图。**
///
/// 用 sRGB 格式 + 生成 mip——这两项在 Web 后端上最容易出问题。
#[test]
fn 真实创建纹理并上传() {
    let Some(mut gpu) = try_device() else {
        return;
    };
    let (w, h) = (16u32, 16u32);
    let desc = TextureDesc::sampled_with_mips(w, h, TextureFormat::Rgba8UnormSrgb).with_label("t");
    let tex = gpu.create_texture(&desc).expect("创建纹理");
    let data = vec![128u8; (w * h * 4) as usize];
    gpu.write_texture(&tex, 0, w, h, &data).expect("上传纹理");
    let _view = gpu.create_view(&tex).expect("创建视图");
}

/// **上传字节数不对必须报错**（不是静默截断）。
#[test]
fn 上传字节数不符被拒() {
    let Some(mut gpu) = try_device() else {
        return;
    };
    let desc = TextureDesc::sampled_2d(8, 8, TextureFormat::Rgba8UnormSrgb);
    let tex = gpu.create_texture(&desc).expect("创建纹理");
    let wrong = vec![0u8; 100]; // 应该是 8*8*4 = 256
    let r = gpu.write_texture(&tex, 0, 8, 8, &wrong);
    assert!(r.is_err(), "字节数不符应报错，实际 {r:?}");
}

/// 未对齐的 buffer 写入必须被拒（wgpu 会 panic 而不是返回错误）。
#[test]
fn 未对齐写入被拒() {
    let Some(mut gpu) = try_device() else {
        return;
    };
    let desc = BufferDesc {
        size: 64,
        usage: BufferUsage::uniform(),
        label: "u",
    };
    let buf = gpu.create_buffer(&desc).expect("创建");
    let r = gpu.write_buffer(&buf, 2, &[0u8; 4]);
    assert!(r.is_err(), "offset=2 未对齐，应报错而不是让 wgpu panic");
}

/// 驱动扩展：`TextureDesc::with_label`（测试里用）。
trait WithLabel {
    fn with_label(self, l: &'static str) -> Self;
}
impl WithLabel for TextureDesc {
    fn with_label(mut self, l: &'static str) -> Self {
        self.label = l;
        self
    }
}
