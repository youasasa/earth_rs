//! **离屏读回测试**：真的画，真的读像素。
//!
//! # 为什么必须有
//!
//! 「app 启动了、日志正常、进程没崩」**证明不了画出了东西**。v1 的教训：
//! 一次管线创建失败导致整帧全黑，日志里只有一行「初始化完成」。
//!
//! 这里把场景画到离屏纹理，然后读回像素做量化检查：
//! - 非背景像素占比（证明几何真的画出来了）
//! - 暖色像素占比（证明光照/着色在工作）
//!
//! # 无 GPU 时跳过
//!
//! 找不到适配器时打印原因并返回，不判失败。

use glam::DVec3;
use render_core::{Camera, Geometry, Material, Node, Payload, Resources, Scene};
use render_scene::SceneRenderer;

/// 创建一个 headless 设备。
fn try_device() -> Option<(wgpu::Device, wgpu::Queue)> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::all(),
        flags: wgpu::InstanceFlags::default(),
        memory_budget_thresholds: wgpu::MemoryBudgetThresholds::default(),
        backend_options: wgpu::BackendOptions::default(),
        display: None,
    });
    match pollster::block_on(render_wgpu::WgpuGpu::new_device(&instance, None)) {
        Ok(g) => Some((g.raw_device().clone(), g.raw_queue().clone())),
        Err(e) => {
            eprintln!("跳过：本环境没有可用 GPU（{e}）");
            None
        }
    }
}

/// 搭一个「原点处的立方体」的场景。
fn build_scene() -> (Scene, Resources) {
    let mut scene = Scene::new();
    let mut res = Resources::new();
    let mat = res.add_material(Material::solid(glam::Vec4::new(0.85, 0.55, 0.28, 1.0)));
    let geo = res
        .add_geometry(Geometry {
            material: mat,
            ..render_core::unit_cube()
        })
        .expect("立方体合法");
    scene.add(Node {
        payload: Some(Payload::Geometry(geo)),
        ..Default::default()
    });
    (scene, res)
}

/// 渲染一帧到离屏纹理，返回 RGBA8 像素。
fn render_to_buffer(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    scene: &Scene,
    res: &Resources,
    camera: &Camera,
    size: (u32, u32),
) -> Vec<u8> {
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let color = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("offscreen color"),
        size: wgpu::Extent3d {
            width: size.0,
            height: size.1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let view = color.create_view(&wgpu::TextureViewDescriptor::default());

    let mut renderer = SceneRenderer::new(device, format, size);
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("offscreen"),
    });
    renderer.draw(&mut render_scene::FrameContext {
        device,
        queue,
        scene,
        resources: res,
        camera,
        target: &view,
        encoder: &mut enc,
    });

    // 拷贝到可读缓冲。**每行字节数必须对齐 256**（wgpu 与 WebGPU 的硬要求），
    // 不对齐会报 `CopyToBuffer` 校验失败。
    let bytes_per_pixel = 4u32;
    let unpadded = size.0 * bytes_per_pixel;
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let padded = unpadded.div_ceil(align) * align;
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback"),
        size: (padded * size.1) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    enc.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &color,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded),
                rows_per_image: Some(size.1),
            },
        },
        wgpu::Extent3d {
            width: size.0,
            height: size.1,
            depth_or_array_layers: 1,
        },
    );
    queue.submit([enc.finish()]);

    let slice = buffer.slice(..);
    slice.map_async(wgpu::MapMode::Read, |_| {});
    // wgpu 31：`PollType::Wait` 变成带字段的变体，用 `wait_indefinitely()`。
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("等待 GPU 完成");

    // wgpu 31：`get_mapped_range` 返回 `Result`（以前直接返回 view）。
    let data = slice.get_mapped_range().expect("映射成功");
    // 去掉每行的 padding。
    let mut out = Vec::with_capacity((unpadded * size.1) as usize);
    for row in 0..size.1 {
        let start = (row * padded) as usize;
        out.extend_from_slice(&data[start..start + unpadded as usize]);
    }
    drop(data);
    buffer.unmap();
    out
}

/// 与背景差异明显的像素数。
fn count_non_bg(pixels: &[u8]) -> (usize, [u8; 3]) {
    let bg = [pixels[0], pixels[1], pixels[2]];
    let n = pixels
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| {
            (px[0] as i32 - bg[0] as i32).abs()
                + (px[1] as i32 - bg[1] as i32).abs()
                + (px[2] as i32 - bg[2] as i32).abs()
                > 30
        })
        .count();
    (n, bg)
}

/// **立方体真的画出来了。**
///
/// # 判据的来历（不是拍脑袋定的）
///
/// 相机在 (2.2, 1.6, 3.0)，到原点距离 `√(2.2²+1.6²+3²) = 4.05`。
/// 90° 视场下该距离处的视野宽度 `2 × 4.05 × tan(45°) = 8.10`。
///
/// 立方体边长 1，正面投影约占 `(1/8.10)² = 1.52%`；斜着看能见到三个面，
/// 约 **2.1%**。
///
/// 实测 2.58%（略高：斜看的三个面 + 边缘抗锯齿）。所以阈值取 **1.5%**——
/// 低于理论值的 3/4，留足余量，但足以抓住「完全没画」或「只画了一点边」。
///
/// 早先我把阈值写成 3%，高于理论上限，属于**测试写错**，不是渲染错。
#[test]
fn 立方体真的画出来了() {
    let Some((device, queue)) = try_device() else {
        return;
    };
    let (scene, res) = build_scene();
    let size = (256u32, 256u32);
    let camera = Camera::new(
        DVec3::new(2.2, 1.6, 3.0),
        DVec3::ZERO,
        DVec3::Y,
        Camera::fov_y_from_horizontal(90f64.to_radians(), size),
        size,
    );
    let pixels = render_to_buffer(&device, &queue, &scene, &res, &camera, size);
    assert_eq!(pixels.len(), (size.0 * size.1 * 4) as usize);

    let (non_bg, bg) = count_non_bg(&pixels);
    let total = (size.0 * size.1) as usize;
    let ratio = non_bg as f64 / total as f64;

    // 暖色像素：R 明显大于 B（立方体是橙褐色，背景是深蓝）。
    let warm = pixels
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| px[0] as i32 > px[2] as i32 + 20)
        .count();
    let warm_ratio = warm as f64 / total as f64;

    eprintln!(
        "背景 {bg:?} | 非背景 {non_bg}/{total} = {:.1}% | 暖色 {warm} = {:.1}%",
        ratio * 100.0,
        warm_ratio * 100.0
    );
    assert!(
        ratio > 0.015,
        "非背景像素只占 {:.2}%，立方体没画出来（理论上限约 2.1%，背景 {bg:?}）",
        ratio * 100.0
    );
    assert!(
        warm_ratio > 0.012,
        "暖色像素只占 {:.2}%——几何画了但着色不对（基色应为橙褐，理论约 2.1%）",
        warm_ratio * 100.0
    );
}

/// **隐藏立方体后画面应该全是背景。**
///
/// 这是上一条的对照：如果「隐藏了还有像素」，说明可见性剪枝没生效，
/// 或者绘制列表取错了地方。
#[test]
fn 隐藏后画面全空() {
    let Some((device, queue)) = try_device() else {
        return;
    };
    let (mut scene, res) = build_scene();
    let child = scene.get(scene.root()).unwrap().children[0];
    scene.get_mut(child).unwrap().visible = false;

    let size = (128u32, 128u32);
    let camera = Camera::new(
        DVec3::new(2.2, 1.6, 3.0),
        DVec3::ZERO,
        DVec3::Y,
        Camera::fov_y_from_horizontal(90f64.to_radians(), size),
        size,
    );
    let pixels = render_to_buffer(&device, &queue, &scene, &res, &camera, size);
    let (non_bg, bg) = count_non_bg(&pixels);
    assert_eq!(
        non_bg, 0,
        "隐藏后不该有任何非背景像素，实际 {non_bg} 个（背景 {bg:?}）"
    );
}

/// **相机移开后立方体出画**。
///
/// 验证「世界矩阵 → MVP → 裁剪」这条链路：相机转向别处时，同一个立方体
/// 应该完全不在画面里。如果它还在，说明视图矩阵没生效。
#[test]
fn 相机移开后立方体出画() {
    let Some((device, queue)) = try_device() else {
        return;
    };
    let (scene, res) = build_scene();
    let size = (128u32, 128u32);

    // 相机背对立方体（站在 +Z 看向更远的 +Z）。
    let camera = Camera::new(
        DVec3::new(0.0, 0.0, 5.0),
        DVec3::new(0.0, 0.0, 10.0),
        DVec3::Y,
        Camera::fov_y_from_horizontal(60f64.to_radians(), size),
        size,
    );
    let pixels = render_to_buffer(&device, &queue, &scene, &res, &camera, size);
    let (non_bg, bg) = count_non_bg(&pixels);
    assert_eq!(
        non_bg, 0,
        "相机背对时不该看到立方体，实际 {non_bg} 个非背景像素（背景 {bg:?}）"
    );
}

/// **转 180° 后仍然画得出东西**（只验证不崩、像素完整）。
///
/// 这条不判断「该画多少个像素」——背面剔除的取舍可能因配置而变，
/// 但管线必须能处理这种输入。
#[test]
fn 翻转立方体能正常渲染() {
    let Some((device, queue)) = try_device() else {
        return;
    };
    let (mut scene, res) = build_scene();
    let child = scene.get(scene.root()).unwrap().children[0];
    scene.get_mut(child).unwrap().local_transform =
        glam::DMat4::from_rotation_x(std::f64::consts::PI);

    let size = (128u32, 128u32);
    let camera = Camera::new(
        DVec3::new(2.2, 1.6, 3.0),
        DVec3::ZERO,
        DVec3::Y,
        Camera::fov_y_from_horizontal(90f64.to_radians(), size),
        size,
    );
    let pixels = render_to_buffer(&device, &queue, &scene, &res, &camera, size);
    assert_eq!(pixels.len(), (size.0 * size.1 * 4) as usize);
    let (non_bg, _) = count_non_bg(&pixels);
    eprintln!("翻转后非背景像素 {non_bg} 个（背面剔除会把外表面剔掉）");
}
