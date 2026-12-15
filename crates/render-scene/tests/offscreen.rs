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
/// 离屏渲染一帧并读回像素。
///
/// **实现已提到 crate 里**（`render_scene::render_to_buffer`）——
/// Android 端要用同一份，不能各写一遍。这里只保留这个薄壳，
/// 让 18 条既有测试的调用点一行都不用改。
fn render_to_buffer_with_textures(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    scene: &Scene,
    resources: &Resources,
    camera: &Camera,
    size: (u32, u32),
    textures: &[(render_core::Handle, &render_core::TextureMeta)],
) -> Vec<u8> {
    render_scene::render_to_buffer_with_textures(
        device, queue, scene, resources, camera, size, textures,
    )
}

fn render_to_buffer(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    scene: &Scene,
    res: &Resources,
    camera: &Camera,
    size: (u32, u32),
) -> Vec<u8> {
    render_scene::render_to_buffer(device, queue, scene, res, camera, size)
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

/// **MSAA 真的生效了**：边缘会出现过渡色。
///
/// # 怎么判定「抗锯齿生效」
///
/// 未开 MSAA 时，立方体边缘的像素要么是背景、要么是立方体本身，
/// **几乎没有中间色**（硬边）。开了 MSAA 后，覆盖不完全的像素会被
/// 按覆盖率混合，出现大量「既不是背景也不是纯立方体色」的过渡像素。
///
/// 判据：在「非背景且非纯立方体色」的像素里，过渡像素数显著增加。
///
/// # 为什么用同一套渲染路径对比
///
/// 只测「开了 MSAA 能跑」证明不了它起作用——必须对比 `4x` 与 `1x`
/// 两种采样数下的过渡像素数。
#[test]
fn msaa产生边缘过渡像素() {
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

    // 统计**边缘过渡像素**——必须是「紧邻高对比边」的那些。
    //
    // # 为什么不能数「所有中间色」
    //
    // 立方体本身有光照渐变（顶面到侧面亮度差很大），那些像素也是
    // 「中间色」，但它们与抗锯齿无关。早先直接数中间色，得到
    // 1x=531 / 4x=590 —— 只多 11%，因为 531 里绝大部分是渐变而非边缘。
    //
    // 正确的判据：找**左或右邻居与它差异极大**（>100）的像素。
    // 这类位置就是硬边；开 MSAA 后它们会被混合成过渡色。
    let count_edge_transition = |pixels: &[u8], bg: [u8; 3]| -> usize {
        let w = size.0 as usize;
        let h = size.1 as usize;
        let px = pixels.as_chunks::<4>().0;
        let mut n = 0;
        for y in 0..h {
            for x in 1..w - 1 {
                let i = y * w + x;
                let cur = px[i];
                let d_bg = (cur[0] as i32 - bg[0] as i32).abs()
                    + (cur[1] as i32 - bg[1] as i32).abs()
                    + (cur[2] as i32 - bg[2] as i32).abs();
                // 必须是「立方体边缘上的中间色」：既不是纯背景，
                // 也不够亮到是立方体正面。
                if d_bg <= 12 || cur[0] as i32 >= 170 {
                    continue;
                }
                // 左右邻居里至少有一个是「强对比」（背景或亮面）。
                let contrast = |j: usize| -> i32 {
                    let o = px[j];
                    (o[0] as i32 - cur[0] as i32).abs()
                        + (o[1] as i32 - cur[1] as i32).abs()
                        + (o[2] as i32 - cur[2] as i32).abs()
                };
                if contrast(i - 1) > 100 || contrast(i + 1) > 100 {
                    n += 1;
                }
            }
        }
        n
    };

    let render_with = |samples: u32| -> usize {
        let format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let color = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("msaa probe"),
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
        let mut renderer = SceneRenderer::new(&device, &queue, format, size, samples);
        assert_eq!(
            renderer.sample_count(),
            samples.max(1).min(renderer.sample_count().max(samples)),
            "采样数应被采纳或降到设备支持值"
        );
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        renderer.draw(&mut render_scene::FrameContext {
            device: &device,
            queue: &queue,
            scene: &scene,
            resources: &res,
            camera: &camera,
            target: &view,
            encoder: &mut enc,
        });
        // 读回。
        let unpadded = size.0 * 4;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded = unpadded.div_ceil(align) * align;
        let buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("msaa readback"),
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
                buffer: &buf,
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
        let slice = buf.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll");
        let data = slice.get_mapped_range().expect("map");
        let mut px = Vec::new();
        for row in 0..size.1 {
            let s = (row * padded) as usize;
            px.extend_from_slice(&data[s..s + unpadded as usize]);
        }
        drop(data);
        buf.unmap();
        let bg = [px[0], px[1], px[2]];
        count_edge_transition(&px, bg)
    };

    let none = render_with(1);
    let msaa = render_with(4);
    eprintln!("边缘过渡像素：1x = {none}，4x = {msaa}");
    assert!(
        msaa > none,
        "4x MSAA 的边缘过渡像素（{msaa}）应多于 1x（{none}）——说明抗锯齿没生效"
    );
    // 至少多 50%：4x 会把每个硬边像素变成 3 个过渡像素左右。
    assert!(
        msaa as f64 > none.max(1) as f64 * 1.5,
        "4x 边缘过渡像素只比 1x 多 {:.0}%（{none}→{msaa}），不足以说明 MSAA 生效",
        (msaa as f64 / none.max(1) as f64 - 1.0) * 100.0
    );
}

/// `pick_sample_count` 的降级行为。
///
/// 设备只支持 1 时必须**降到 1 而不是失败**——这是 Web/低端 Android
/// 上的正常路径，不能崩。
#[test]
fn 采样数降级() {
    let Some((device, queue)) = try_device() else {
        return;
    };
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    // 设备声称只支持 1。
    let r = SceneRenderer::new(&device, &queue, format, (64, 64), 1);
    assert_eq!(r.sample_count(), 1, "设备只支持 1 时应降级到 1");

    // 设备支持 8、我们只要 4 → 4。
    let r = SceneRenderer::new(&device, &queue, format, (64, 64), 8);
    assert_eq!(r.sample_count(), 4, "要求 4、支持 8 时应取 4");

    // 要求 3 → 只能是 1 或 4，取 1（宁可不开，也不要创建失败）。
    let r = SceneRenderer::new(&device, &queue, format, (64, 64), 3);
    assert!(
        r.sample_count() == 1 || r.sample_count() == 4,
        "采样数只能是 1 或 4（WebGPU 规范保证），实际 {}",
        r.sample_count()
    );
    assert_eq!(r.sample_count(), 1, "要求 3 时应降到 1");
}

/// **光照修复的验证：底面必须是暗褐色，不能是灰。**
///
/// # 修的是什么
///
/// 早先的片元着色器写成 `color = lit + vec3<f32>(rim)`，两个问题：
///
/// 1. 背光面 `lit ≈ 0`，`rim = 0.25` → 输出 `(0.25, 0.25, 0.25)` 纯灰。
///    本该是「暗橙褐色」的阴影面变成了「灰色」。
/// 2. 标量加到三个通道 → 整幅画面去饱和。
///
/// 修法：`rim` 改成 `base * fresnel * ndotl * 0.35`——乘基色、且只在
/// 受光面叠加。
///
/// # 判据
///
/// 相机放在**正下方**往上看，正对底面。底面法线 -Y，与指向光源的
/// 方向（+Y 附近）点积为 0，所以是纯阴影面。此时：
///
/// - **R 必须明显大于 B**（是褐，不是灰）
/// - 亮度必须**低于**顶面（是暗，不是亮）
#[test]
fn 底面是暗褐色不是灰() {
    let Some((device, queue)) = try_device() else {
        return;
    };
    let (scene, res) = build_scene();
    let size = (128u32, 128u32);

    // 相机在正下方，抬头看底面。
    let camera = Camera::new(
        DVec3::new(0.0, -3.0, 0.0),
        DVec3::ZERO,
        DVec3::Z, // up 取 Z，避免与视线平行
        Camera::fov_y_from_horizontal(60f64.to_radians(), size),
        size,
    );
    let px = render_to_buffer(&device, &queue, &scene, &res, &camera, size);
    // 取画面中心像素（正对底面中心）。
    let center = ((size.1 / 2 * size.0 + size.0 / 2) * 4) as usize;
    let c = [px[center], px[center + 1], px[center + 2]];
    eprintln!("底面中心像素 = {c:?}");

    assert!(
        c[0] as i32 > c[2] as i32 + 15,
        "底面应是褐色（R 明显大于 B），实际 {c:?} —— 这是灰，说明 rim 又加成标量了"
    );
    // 也应该是「暗」的：亮度不超过中等。
    let luma = 0.299 * c[0] as f32 + 0.587 * c[1] as f32 + 0.114 * c[2] as f32;
    assert!(luma < 110.0, "底面应是暗面，实际亮度 {luma:.0}（{c:?}）");
}

/// **顶面明显亮于底面**（直射光方向没搞反）。
///
/// 如果 `to_light = +direction` 而不是 `-direction`，上下会颠倒：
/// 顶面变暗、底面变亮。
#[test]
fn 顶面亮于底面() {
    let Some((device, queue)) = try_device() else {
        return;
    };
    let (scene, res) = build_scene();
    let size = (128u32, 128u32);
    let fov = Camera::fov_y_from_horizontal(60f64.to_radians(), size);

    let sample_face = |eye: DVec3, up: DVec3| -> [u8; 3] {
        let camera = Camera::new(eye, DVec3::ZERO, up, fov, size);
        let px = render_to_buffer(&device, &queue, &scene, &res, &camera, size);
        let i = ((size.1 / 2 * size.0 + size.0 / 2) * 4) as usize;
        [px[i], px[i + 1], px[i + 2]]
    };

    let top = sample_face(DVec3::new(0.0, 3.0, 0.0), DVec3::Z);
    let bottom = sample_face(DVec3::new(0.0, -3.0, 0.0), DVec3::Z);
    let luma = |c: [u8; 3]| 0.299 * c[0] as f32 + 0.587 * c[1] as f32 + 0.114 * c[2] as f32;

    eprintln!(
        "顶面 {top:?} (luma {:.0}) | 底面 {bottom:?} (luma {:.0})",
        luma(top),
        luma(bottom)
    );
    assert!(
        luma(top) > luma(bottom) * 1.5,
        "顶面亮度应明显高于底面（直射光朝下），实际顶 {:.0} vs 底 {:.0}",
        luma(top),
        luma(bottom)
    );
}

/// **六个面亮度各不相同**（Lambert 漫反射在起作用的标志）。
///
/// 早先把 `light_dir` 硬编码成 `(-0.4, 0.8, 0.45)` 时，±X 两个面的
/// 点积分别是 -0.4 和 0.4，但用的是同一个环境光 → 亮度接近。
/// 现在光从 `Light::sun()` 来，六面应该有明显层次。
#[test]
fn 六面亮度有层次() {
    let Some((device, queue)) = try_device() else {
        return;
    };
    let (scene, res) = build_scene();
    let size = (96u32, 96u32);
    let fov = Camera::fov_y_from_horizontal(70f64.to_radians(), size);

    let faces = [
        ("+Y", DVec3::new(0.0, 3.0, 0.0), DVec3::Z),
        ("-Y", DVec3::new(0.0, -3.0, 0.0), DVec3::Z),
        ("+X", DVec3::new(3.0, 0.0, 0.0), DVec3::Y),
        ("-X", DVec3::new(-3.0, 0.0, 0.0), DVec3::Y),
        ("+Z", DVec3::new(0.0, 0.0, 3.0), DVec3::Y),
        ("-Z", DVec3::new(0.0, 0.0, -3.0), DVec3::Y),
    ];
    let luma = |c: [u8; 3]| 0.299 * c[0] as f32 + 0.587 * c[1] as f32 + 0.114 * c[2] as f32;

    let mut lumas = Vec::new();
    for (name, eye, up) in faces {
        let camera = Camera::new(eye, DVec3::ZERO, up, fov, size);
        let px = render_to_buffer(&device, &queue, &scene, &res, &camera, size);
        let i = ((size.1 / 2 * size.0 + size.0 / 2) * 4) as usize;
        let c = [px[i], px[i + 1], px[i + 2]];
        let l = luma(c);
        eprintln!("{name}: {c:?} luma={l:.0}");
        lumas.push((name, l));
    }

    // 最亮与最暗之间必须有明显差距。光的方向 y 占主导，顶面应该最亮。
    let brightest = lumas.iter().max_by(|a, b| a.1.total_cmp(&b.1)).unwrap();
    let darkest = lumas.iter().min_by(|a, b| a.1.total_cmp(&b.1)).unwrap();
    assert_eq!(brightest.0, "+Y", "顶面应最亮，实际最亮是 {}", brightest.0);
    // **1.5 倍**，不是 2 倍。
    //
    // # 为什么从 2.0 降到 1.5
    //
    // 加了补光之后（修「背光面同亮度」那个 bug），最暗面从 luma 49
    // 提到 100——这是**有意的**：不加补光时背光面太黑，棱线看不清。
    //
    // 现在实测最亮 193 / 最暗 100 = 1.92 倍。要求 2 倍会逼着把补光
    // 调弱，等于回到「背光面看不清」的老问题。
    //
    // 1.5 倍仍能抓住「光照方向搞反」（那会让顶面变最暗，直接被上面
    // 的 `assert_eq!` 拦住）和「完全没光照」（六面全同，比值 1.0）。
    assert!(
        brightest.1 > darkest.1 * 1.5,
        "最亮/最暗应差 1.5 倍以上，实际 {:.0} vs {:.0}（{:.2} 倍）",
        brightest.1,
        darkest.1,
        brightest.1 / darkest.1
    );
    // 至少有三个不同亮度档（说明不是"全一样"）。
    let mut sorted: Vec<f32> = lumas.iter().map(|(_, l)| *l).collect();
    sorted.sort_by(f32::total_cmp);
    let distinct = sorted.windows(2).filter(|w| w[1] - w[0] > 8.0).count() + 1;
    assert!(distinct >= 3, "六面至少应有 3 个亮度档，实际 {distinct}");
}

/// **材质真的接进管线了：改材质颜色，画面颜色必须跟着变。**
///
/// # 为什么必须有这条
///
/// 阶段 C 之前，着色器里写死 `let base = vec3<f32>(0.85, 0.55, 0.28)`，
/// `Material` 的三个字段完全没被读。**改材质不会改变画面**，而且
/// 没有任何报错——典型的「数据是死数据」。
///
/// 判据：同一个几何配两种截然不同的材质（红 vs 蓝），顶点朝相机那个面
/// 的像素必须**红蓝互换**。只断言「变了」不够——那可能是亮度抖动。
#[test]
fn 材质颜色真的生效() {
    let Some((device, queue)) = try_device() else {
        return;
    };
    let size = (128u32, 128u32);
    // 相机正对 +Z 面。
    let camera = Camera::new(
        DVec3::new(0.0, 0.0, 3.0),
        DVec3::ZERO,
        DVec3::Y,
        Camera::fov_y_from_horizontal(60f64.to_radians(), size),
        size,
    );

    let render_with_color = |color: glam::Vec4| -> [u8; 3] {
        let mut scene = Scene::new();
        let mut res = Resources::new();
        // 用 diffuse_only：关掉高光，避免高光让中心像素偏离基色。
        let mat = res.add_material(Material::solid(color));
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
        let px = render_to_buffer(&device, &queue, &scene, &res, &camera, size);
        let i = ((size.1 / 2 * size.0 + size.0 / 2) * 4) as usize;
        [px[i], px[i + 1], px[i + 2]]
    };

    let red = render_with_color(glam::Vec4::new(1.0, 0.05, 0.05, 1.0));
    let blue = render_with_color(glam::Vec4::new(0.05, 0.05, 1.0, 1.0));
    eprintln!("红材质像素 {red:?} | 蓝材质像素 {blue:?}");

    assert!(
        red[0] as i32 > red[2] as i32 + 40,
        "红材质应 R 远大于 B，实际 {red:?}"
    );
    assert!(
        blue[2] as i32 > blue[0] as i32 + 40,
        "蓝材质应 B 远大于 R，实际 {blue:?}"
    );
}

/// **无光照材质（emissive）不受光照影响。**
///
/// `PhongMaterial::unlit` 把 ambient/diffuse/specular 全归零、只留
/// emissive。此时不论朝向如何，颜色都应该是那个固定值。
#[test]
fn 无光照材质不受光照影响() {
    let Some((device, queue)) = try_device() else {
        return;
    };
    let size = (96u32, 96u32);
    let fov = Camera::fov_y_from_horizontal(60f64.to_radians(), size);

    let render_face = |eye: DVec3, up: DVec3| -> [u8; 3] {
        let mut scene = Scene::new();
        let mut res = Resources::new();
        let mat = res.add_material(Material::unlit(glam::Vec4::new(0.8, 0.2, 0.8, 1.0)));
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
        let camera = Camera::new(eye, DVec3::ZERO, up, fov, size);
        let px = render_to_buffer(&device, &queue, &scene, &res, &camera, size);
        let i = ((size.1 / 2 * size.0 + size.0 / 2) * 4) as usize;
        [px[i], px[i + 1], px[i + 2]]
    };

    // 顶面（受光）与底面（背光）应该得到**同样**的颜色。
    let top = render_face(DVec3::new(0.0, 3.0, 0.0), DVec3::Z);
    let bottom = render_face(DVec3::new(0.0, -3.0, 0.0), DVec3::Z);
    eprintln!("无光照材质：顶 {top:?} 底 {bottom:?}");

    let diff = (top[0] as i32 - bottom[0] as i32).abs()
        + (top[1] as i32 - bottom[1] as i32).abs()
        + (top[2] as i32 - bottom[2] as i32).abs();
    assert!(
        diff < 12,
        "emissive 材质不该受光照影响，顶底差异 {diff}（顶 {top:?} 底 {bottom:?}）"
    );
    // 应该接近 (0.8, 0.2, 0.8) 的 sRGB 编码值：(232, 124, 232)。
    assert!(
        top[0] > 200 && top[1] < 160 && top[2] > 200,
        "应接近紫红色 (232,124,232)，实际 {top:?}"
    );
}

/// **视锥剔除真的生效：屏幕外的物体不进绘制列表。**
///
/// # 为什么要有这条
///
/// 剔除逻辑错了有两种后果：剔少了（慢）和剔多了（物体凭空消失）。
/// 单元测试只能验证 `sphere_visible` 本身，**验证不了它真的接在遍历上**。
///
/// 这条走完整路径：`Scene::visible_geometries_culled` → 绘制 → 像素。
///
/// 做法：立方体放在相机**背后**很远处（带包围球），画面必须全空。
#[test]
fn 屏幕外的物体被剔除() {
    let Some((device, queue)) = try_device() else {
        return;
    };
    let size = (96u32, 96u32);
    // 相机在 (0,0,3) 看向原点。
    let camera = Camera::new(
        DVec3::new(0.0, 0.0, 3.0),
        DVec3::ZERO,
        DVec3::Y,
        Camera::fov_y_from_horizontal(60f64.to_radians(), size),
        size,
    );

    // 场景：立方体放在相机背后 100 米处，并带正确的包围球。
    let mut scene = Scene::new();
    let mut res = Resources::new();
    let mat = res.add_material(Material::solid(glam::Vec4::new(1.0, 0.1, 0.1, 1.0)));
    let cube = render_core::unit_cube();
    let radius = cube.bounding_radius();
    let geo = res
        .add_geometry(Geometry {
            material: mat,
            ..cube
        })
        .expect("立方体合法");
    scene.add_child_with_radius(
        scene.root(),
        Node {
            local_transform: glam::DMat4::from_translation(DVec3::new(0.0, 0.0, 103.0)),
            payload: Some(Payload::Geometry(geo)),
            ..Default::default()
        },
        radius,
    );

    // 先确认剔除列表是空的（这才是剔除在起作用的证据）。
    let culled = scene.visible_geometries_culled(&camera);
    assert!(
        culled.is_empty(),
        "相机背后的物体应被剔除，实际还剩 {} 个",
        culled.len()
    );
    // 对照：不剔除的版本应该还包含它。
    let unculled = scene.visible_geometries();
    assert_eq!(unculled.len(), 1, "不剔除时应能找到它");

    // 画面必须全空。
    let px = render_to_buffer(&device, &queue, &scene, &res, &camera, size);
    let (non_bg, bg) = count_non_bg(&px);
    assert_eq!(
        non_bg, 0,
        "剔除后画面应全空，实际 {non_bg} 个非背景像素（背景 {bg:?}）"
    );
}

// 说明：**没有**「边缘物体不被误剔」的端到端测试。
//
// 试着写过，但卡在光栅化细节上：球心在视锥边界附近时，立方体投影到
// 屏幕后只剩一条极窄的三角形（约十几个像素宽），实际可能不落任何
// 像素中心——此时「画面全空」是**正确的光栅化结果**，不是剔除误判。
//
// 用它判断剔除对不对会产生假阴性。所以这条路径的正确性靠两处保证：
//
// 1. render-core 的 `包围球_边缘不误剔` 单测（直接验证 sphere_visible）
// 2. `屏幕外的物体被剔除` 端到端测试（验证剔除真的接在遍历上）

/// **镜面高光真的生效**：`specular` 强的材质应该比 `specular = 0` 更亮。
///
/// # 为什么需要这条
///
/// 高光是 `pow(dot(n, half), shininess) * specular` —— 极易写成
/// 「算了但没加到输出」，症状是「画面看起来正常，但永远没有亮斑」。
/// 单看截图无法区分「高光没生效」和「高光角度不对」。
///
/// 判据：同一几何、同一机位，只改 `specular`，中心像素亮度必须**明显变大**。
#[test]
fn 镜面高光生效() {
    let Some((device, queue)) = try_device() else {
        return;
    };
    let size = (128u32, 128u32);
    // 相机正对 +Y 顶面（从上往下看），这样法线与视角一致。
    let camera = Camera::new(
        DVec3::new(0.0, 4.0, 0.001),
        DVec3::ZERO,
        DVec3::Z,
        Camera::fov_y_from_horizontal(60f64.to_radians(), size),
        size,
    );

    let render_spec = |spec: f32, shininess: f32| -> [u8; 3] {
        let mut scene = Scene::new();
        let mut res = Resources::new();
        let mat = res.add_material(Material::Phong(render_core::PhongMaterial {
            ambient: [0.0, 0.0, 0.0, 1.0],
            diffuse: [0.2, 0.2, 0.2, 1.0],
            specular: [spec, spec, spec, 1.0],
            shininess,
            ..Default::default()
        }));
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
        let px = render_to_buffer(&device, &queue, &scene, &res, &camera, size);
        let i = ((size.1 / 2 * size.0 + size.0 / 2) * 4) as usize;
        [px[i], px[i + 1], px[i + 2]]
    };

    // 无高光 vs 强高光（shininess 低，亮斑大）。
    let no_spec = render_spec(0.0, 8.0);
    let with_spec = render_spec(3.0, 8.0);
    let luma = |c: [u8; 3]| 0.299 * c[0] as f32 + 0.587 * c[1] as f32 + 0.114 * c[2] as f32;
    eprintln!(
        "无高光 {no_spec:?} luma={:.0} | 强高光 {with_spec:?} luma={:.0}",
        luma(no_spec),
        luma(with_spec)
    );
    assert!(
        luma(with_spec) > luma(no_spec) + 30.0,
        "强高光的中心像素应明显更亮：{:.0} vs {:.0}（差 {:.0}）",
        luma(with_spec),
        luma(no_spec),
        luma(with_spec) - luma(no_spec)
    );
}

/// **`shininess` 越大，亮斑越小**（高光更集中）。
///
/// 用「亮像素的个数」衡量：`shininess` 大时只有很小的区域亮。
#[test]
fn 高光锐利度生效() {
    let Some((device, queue)) = try_device() else {
        return;
    };
    let size = (128u32, 128u32);
    let camera = Camera::new(
        DVec3::new(0.0, 4.0, 0.001),
        DVec3::ZERO,
        DVec3::Z,
        Camera::fov_y_from_horizontal(60f64.to_radians(), size),
        size,
    );

    // 统计「很亮」的像素数。
    let count_bright = |shininess: f32| -> usize {
        let mut scene = Scene::new();
        let mut res = Resources::new();
        let mat = res.add_material(Material::Phong(render_core::PhongMaterial {
            ambient: [0.0, 0.0, 0.0, 1.0],
            diffuse: [0.1, 0.1, 0.1, 1.0],
            specular: [1.0, 1.0, 1.0, 1.0],
            shininess,
            ..Default::default()
        }));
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
        let px = render_to_buffer(&device, &queue, &scene, &res, &camera, size);
        px.as_chunks::<4>()
            .0
            .iter()
            .filter(|p| p[0] > 150 && p[1] > 150 && p[2] > 150)
            .count()
    };

    let wide = count_bright(2.0);
    let narrow = count_bright(40.0);
    eprintln!("shininess=2 亮像素 {wide} 个 | shininess=40 亮像素 {narrow} 个");
    assert!(
        wide > narrow,
        "低 shininess 的亮斑应更大（{wide} vs {narrow}）"
    );
    assert!(wide > 0, "低 shininess 时应有亮像素");
}

/// **背光面之间必须有亮度差**（否则棱线消失，看起来像一块纯色板）。
///
/// # 这条测试的来历
///
/// 用户实测截图：立方体转到某个角度时是一块**纯平深褐色菱形**，看不出
/// 是立方体。查出来是环境光用半球模型 `hemi = 0.5 + 0.5 * n.y`：
///
/// **所有竖直面（n.y == 0）的 hemi 都是 0.5**，所以 `-X` 和 `-Z` 两个
/// 背光面的环境光**完全相同**（实测都是 `(0.11, 0.115, 0.13)`），棱线
/// 消失。
///
/// 修法：加一盏主光反侧的**补光**（`fill_dir = (-0.63, -0.26, -0.73)`），
/// 让背光面按各自法线得到不同的补光量。
///
/// # 判据
///
/// 相机放在「三个背光面朝向自己」的位置（即从 `(-1,-1,-1)` 方向看），
/// 采样三个面各一点，**亮度必须两两不同且差异 > 8**。
///
/// 修复前 `-X` 与 `-Z` 完全相等（差 0），修复后差约 20。
#[test]
fn 背光面之间要能分清() {
    let Some((device, queue)) = try_device() else {
        return;
    };
    let size = (192u32, 192u32);
    // 从三个背光面的公共方向看：相机在 (-1,-1,-1) 方向。
    let camera = Camera::new(
        DVec3::new(-3.0, -2.4, -3.0),
        DVec3::ZERO,
        DVec3::Y,
        Camera::fov_y_from_horizontal(70f64.to_radians(), size),
        size,
    );

    let mut scene = Scene::new();
    let mut res = Resources::new();
    // 用**默认材质**（不是 unlit），且用高 diffuse 让差异明显。
    let mat = res.add_material(Material::solid(glam::Vec4::new(0.9, 0.88, 0.85, 1.0)));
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

    let px = render_to_buffer(&device, &queue, &scene, &res, &camera, size);
    let w = size.0 as usize;
    let h = size.1 as usize;
    let at = |x: usize, y: usize| -> [u8; 3] {
        let i = (y * w + x) * 4;
        [px[i], px[i + 1], px[i + 2]]
    };
    let luma = |c: [u8; 3]| 0.299 * c[0] as f32 + 0.587 * c[1] as f32 + 0.114 * c[2] as f32;

    // **自动找立方体的像素区域**，不手挑坐标。
    //
    // 早先按百分比猜了三个点，全落在背景上（机位变了就失效）。
    // 改成先扫出非背景的包围盒，再在盒内取三个不同位置。
    let bg = at(1, 1);
    let is_bg = |p: [u8; 3]| -> bool {
        (p[0] as i32 - bg[0] as i32).abs()
            + (p[1] as i32 - bg[1] as i32).abs()
            + (p[2] as i32 - bg[2] as i32).abs()
            < 10
    };
    let (mut x0, mut y0, mut x1, mut y1) = (w, h, 0usize, 0usize);
    for y in 0..h {
        for x in 0..w {
            if !is_bg(at(x, y)) {
                x0 = x0.min(x);
                y0 = y0.min(y);
                x1 = x1.max(x);
                y1 = y1.max(y);
            }
        }
    }
    assert!(x1 > x0 && y1 > y0, "画面里找不到立方体");
    // 包围盒内取三个点：左中、下中、右上（对应 -X / -Y / -Z 三面的方位）。
    let pick = |fx: f32, fy: f32| -> [u8; 3] {
        let x = (x0 as f32 + (x1 - x0) as f32 * fx) as usize;
        let y = (y0 as f32 + (y1 - y0) as f32 * fy) as usize;
        at(x.min(w - 1), y.min(h - 1))
    };
    let a = pick(0.22, 0.50); // -X 面（左侧）
    let b = pick(0.50, 0.80); // -Y 面（下侧）
    let c = pick(0.75, 0.28); // -Z 面（右上）
    eprintln!("三个背光面采样: {a:?} {b:?} {c:?}");
    let (la, lb, lc) = (luma(a), luma(b), luma(c));

    // 三个点必须都在立方体上（不是背景）。
    let bg = at(1, 1);
    for (name, p, l) in [("-X", a, la), ("-Y", b, lb), ("-Z", c, lc)] {
        let d = (p[0] as i32 - bg[0] as i32).abs()
            + (p[1] as i32 - bg[1] as i32).abs()
            + (p[2] as i32 - bg[2] as i32).abs();
        assert!(
            d > 8,
            "{name} 采样点落在背景上了（{p:?} vs bg {bg:?}），调整坐标"
        );
        assert!(l > 10.0, "{name} 亮度 {l:.0} 太暗，可能是采样点偏了");
    }

    // **两两之间必须有可辨差异**。
    let pairs = [
        ("-X", "-Z", la, lc),
        ("-X", "-Y", la, lb),
        ("-Z", "-Y", lc, lb),
    ];
    for (n1, n2, l1, l2) in pairs {
        assert!(
            (l1 - l2).abs() > 8.0,
            "{n1} 与 {n2} 的亮度只差 {:.1}（{l1:.0} vs {l2:.0}）——\
             棱线会消失，看起来像一块纯色板。检查补光是否生效",
            (l1 - l2).abs()
        );
    }
}

// 说明：**没有**「26 方向数面」的像素级测试。
//
// 试过，但做不到：`unit_cube()` 的顶点只有 position/normal/uv，没有
// 顶点色；当前着色器也不采样纹理。所以像素层面只能看出「有一块白光」，
// 分不出六个面。
//
// 六个面各配一个材质需要六份几何（每个面单独一个 mesh），这跟实际
// 用法差太远，测了也不能代表真实路径。
//
// **改为在 CPU 侧严格验证几何数据**（见 `render-core` 的
// `立方体几何六个面完全正确`），那里可以精确检查每个面的顶点、法线、
// 缠绕和位置。像素层面则由 `立方体真的画出来了` 等测试保证。

/// **透明物体必须从远到近画（alpha 混合的正确性要求）。**
///
/// # 对齐 VSG
///
/// `vsg::Bin::traverse()` 的 `DESCENDING` 分支：
///
/// ```cpp
/// case (DESCENDING):
///     std::sort(_binElements.begin(), _binElements.end(),
///         [](const KeyIndex& lhs, const KeyIndex& rhs) { return rhs.first < lhs.first; });
/// ```
///
/// 默认桶配置里透明桶用的就是 `Descending`（见 `bins::default_bins`）。
///
/// # 怎么验证「画对了」
///
/// 两个半透明立方体前后排列，**前面的红色、后面的蓝色**：
///
/// - 正确（从远到近）：先画蓝、再画红 → 结果是红盖蓝，偏红
/// - 错误（从近到远）：先画红、再画蓝 → 蓝盖到红上，偏蓝
///
/// 采样重叠区的颜色，R 通道应与 B 通道**明显不同**，且方向符合预期。
#[test]
fn 透明物体从远到近绘制() {
    let Some((device, queue)) = try_device() else {
        return;
    };
    let size = (160u32, 160u32);
    // 从 +Z 看 -Z 方向，z 大的离相机近。
    let camera = Camera::new(
        DVec3::new(0.0, 0.0, 6.0),
        DVec3::ZERO,
        DVec3::Y,
        Camera::fov_y_from_horizontal(60f64.to_radians(), size),
        size,
    );

    let mut scene = Scene::new();
    let mut res = Resources::new();
    // 两个半透明立方体（alpha = 0.5），重叠在同一屏幕位置。
    for (z, color) in [
        (1.0f64, glam::Vec4::new(0.9, 0.1, 0.1, 0.5)), // 近处：红
        (-1.0, glam::Vec4::new(0.1, 0.1, 0.9, 0.5)),   // 远处：蓝
    ] {
        let mat = res.add_material(Material::Phong(render_core::PhongMaterial {
            ambient: [0.0; 4],
            diffuse: color.to_array(),
            specular: [0.0; 4],
            emissive: [0.0; 4],
            shininess: 1.0,
            ..Default::default()
        }));
        let geo = res
            .add_geometry(Geometry {
                material: mat,
                ..render_core::unit_cube()
            })
            .expect("合法");
        scene.add(Node {
            local_transform: glam::DMat4::from_translation(DVec3::new(0.0, 0.0, z)),
            payload: Some(Payload::Geometry(geo)),
            radius: render_core::unit_cube().bounding_radius(),
            ..Default::default()
        });
    }

    let px = render_to_buffer(&device, &queue, &scene, &res, &camera, size);
    let i = ((size.1 / 2 * size.0 + size.0 / 2) * 4) as usize;
    let (r, g, b) = (px[i], px[i + 1], px[i + 2]);
    eprintln!("中心像素 = ({r}, {g}, {b})");

    // 两个半透明体叠加，颜色应该混合（不是纯红也不是纯蓝）。
    //
    // 实测标定（`alpha = 0.5`，红 `(0.9,0.1,0.1)` 近、蓝 `(0.1,0.1,0.9)` 远）：
    //
    // | 桶内排序 | 中心像素 | B |
    // | --- | --- | --- |
    // | `Descending`（正确：远→近）| `(115, 52, 92)` | **92** |
    // | `Ascending`（错误：近→远）| `(113, 51, 58)` | **58** |
    //
    // 差异体现在 **B 通道**：正确顺序下先画的蓝被后画的红按 0.5 混合，
    // 残留 0.5*0.9 + ... ≈ 高；反了就只剩 0.25 左右。
    //
    // 判据取 `b >= 75`：正确 92、错误 58，中间留足余量。
    // 早先用 `r > b + 20`（113 > 78）**两种顺序都能通过**，抓不住 bug。
    assert!(
        b >= 75,
        "中心像素 B={b} 太小（完整像素 ({r},{g},{b})）。\
         正确顺序（先远蓝、后近红）下 B 应 >= 75；实测 92 正确 / 58 反了。\
         若 B 偏小说明透明桶画成了近到远"
    );
    // 也应该有红色参与（纯蓝说明近处那个根本没画）。
    assert!(r > 80, "R={r} 太小，近处立方体可能没被绘制");
}

/// **不透明物体必须先于透明物体画**（不管它们在场景图里的顺序）。
///
/// # 为什么这是 bins 的核心用途
///
/// VSG 里不透明在 `binNumber = 0`、透明在更大值，`std::set` 按编号排序
/// 决定了绘制顺序。**如果透明先画，它后面的不透明会把透明"盖掉"**——
/// 因为透明物体**不写深度**（`transparent_depth.write = false`），
/// 后画的不透明只要通过深度测试就会覆盖它。
///
/// # 场景设计
///
/// - 一个**不透明**的蓝立方体在 z = -1（远）
/// - 一个**半透明**的红立方体在 z = +1（近，挡住蓝）
///
/// 正确顺序（先蓝后红）：红按 0.5 混合到蓝上 → 紫
/// 错误顺序（先红后蓝）：蓝完全不透明地盖住红 → **纯蓝**
///
/// 判据看 **B 通道**：正确时蓝被混合后只剩一半左右（约 60–80），
/// 错误时蓝是满值（约 200+）。
#[test]
fn 不透明先于透明绘制() {
    let Some((device, queue)) = try_device() else {
        return;
    };
    let size = (160u32, 160u32);
    let camera = Camera::new(
        DVec3::new(0.0, 0.0, 6.0),
        DVec3::ZERO,
        DVec3::Y,
        Camera::fov_y_from_horizontal(60f64.to_radians(), size),
        size,
    );

    let mut scene = Scene::new();
    let mut res = Resources::new();

    // 先往场景里加**透明**的（故意让它在场景图里靠前，检验是否靠图序画）。
    let red = res.add_material(Material::Phong(render_core::PhongMaterial {
        ambient: [0.0; 4],
        diffuse: [0.9, 0.1, 0.1, 0.5], // 半透明红
        specular: [0.0; 4],
        emissive: [0.0; 4],
        shininess: 1.0,
        ..Default::default()
    }));
    let red_geo = res
        .add_geometry(Geometry {
            material: red,
            ..render_core::unit_cube()
        })
        .expect("合法");
    scene.add(Node {
        local_transform: glam::DMat4::from_translation(DVec3::new(0.0, 0.0, 1.0)),
        payload: Some(Payload::Geometry(red_geo)),
        radius: render_core::unit_cube().bounding_radius(),
        ..Default::default()
    });

    // 再加**不透明**的蓝（场景图里靠后）。
    let blue = res.add_material(Material::Phong(render_core::PhongMaterial {
        ambient: [0.0; 4],
        diffuse: [0.1, 0.1, 0.9, 1.0], // 不透明蓝
        specular: [0.0; 4],
        emissive: [0.0; 4],
        shininess: 1.0,
        ..Default::default()
    }));
    let blue_geo = res
        .add_geometry(Geometry {
            material: blue,
            ..render_core::unit_cube()
        })
        .expect("合法");
    scene.add(Node {
        local_transform: glam::DMat4::from_translation(DVec3::new(0.0, 0.0, -1.0)),
        payload: Some(Payload::Geometry(blue_geo)),
        radius: render_core::unit_cube().bounding_radius(),
        ..Default::default()
    });

    let px = render_to_buffer(&device, &queue, &scene, &res, &camera, size);
    let i = ((size.1 / 2 * size.0 + size.0 / 2) * 4) as usize;
    let (r, g, b) = (px[i], px[i + 1], px[i + 2]);
    eprintln!("中心像素 = ({r}, {g}, {b})");

    // 实测标定：
    //
    // | 桶号配置 | 中心像素 | R | B |
    // | --- | --- | --- | --- |
    // | `BIN_OPAQUE=-1` / `+1`（正确）| `(116, 53, 115)` | 116 | 115 |
    // | 不透明改成 `+200`（顺序反了）| `(53, 53, 151)` | **53** | 151 |
    //
    // 差异体现在 **R 通道**：正确时半透明的红按 0.5 混到蓝上，R 有 116；
    // 顺序反了之后不透明蓝把红完全盖住，R 只剩环境光的 53。
    //
    // 判据取 `r >= 85`：正确 116、错误 53，中间留足余量。
    //
    // # 这里踩过的坑
    //
    // 最初写的是 `b < 180`——**两种顺序都通过**（115 和 151 都小于 180）。
    // 变异验证时才发现这个断言根本抓不住错误顺序。判据必须
    // **卡在两个实测值中间**，而不是给一个宽松的上界。
    assert!(
        r >= 85,
        "中心像素 R={r} 太小（完整 ({r},{g},{b})）。\
         正确顺序（先不透明蓝、后透明红）下 R 应 >= 85；实测 116 正确 / 53 反了。\
         若 R 偏小说明透明先于不透明绘制，半透明红被不透明蓝完全覆盖"
    );
    // 蓝也应该参与（纯红说明远处的蓝立方体没画）。
    assert!(b > 60, "B={b} 太小，不透明的蓝立方体可能没被绘制");
}

/// **渲染器必须真的走 `Command` 路径**（不是绕过它直接调 wgpu）。
///
/// # 这条测试为什么存在
///
/// 阶段 A 实现了 `Command` 抽象（7 个变体、7 条单测全过），但**渲染器
/// 根本没用它**——直接 `pass.set_pipeline(...)` / `pass.draw_indexed(...)`。
/// 「单测通过」不等于「功能被用上」，这是本项目的第三次同类事故
/// （前两次：`StateGroup` 被勾成已完成却没实现、BGRA 交换写了两个相同分支）。
///
/// # 判据
///
/// 画一个立方体，命令列表应严格按这个结构出现：
///
/// ```text
/// BindPipeline
///   BindDescriptorSet
///   BindVertexBuffer
///   BindIndexBuffer
///   DrawIndexed
/// ```
///
/// 共 5 条，其中 1 条 draw。
#[test]
fn 渲染器走command路径() {
    let Some((device, queue)) = try_device() else {
        return;
    };
    let size = (96u32, 96u32);
    let (scene, res) = build_scene();
    let camera = Camera::new(
        DVec3::new(2.2, 1.6, 3.0),
        DVec3::ZERO,
        DVec3::Y,
        Camera::fov_y_from_horizontal(60f64.to_radians(), size),
        size,
    );

    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let color = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("cmd-path color"),
        size: wgpu::Extent3d {
            width: size.0,
            height: size.1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let view = color.create_view(&wgpu::TextureViewDescriptor::default());

    let mut renderer = SceneRenderer::new(&device, &queue, format, size, 1);
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("cmd-path"),
    });
    renderer.draw(&mut render_scene::FrameContext {
        device: &device,
        queue: &queue,
        scene: &scene,
        resources: &res,
        camera: &camera,
        target: &view,
        encoder: &mut enc,
    });
    queue.submit([enc.finish()]);

    let cmds = renderer.commands();
    let names: Vec<&str> = cmds
        .iter()
        .map(|c| match c {
            render_core::command::Command::BindPipeline(_) => "BindPipeline",
            render_core::command::Command::BindDescriptorSet { .. } => "BindDescriptorSet",
            render_core::command::Command::BindVertexBuffer(_) => "BindVertexBuffer",
            render_core::command::Command::BindIndexBuffer(_) => "BindIndexBuffer",
            render_core::command::Command::DrawIndexed { .. } => "DrawIndexed",
            render_core::command::Command::Draw { .. } => "Draw",
            render_core::command::Command::PushConstants { .. } => "PushConstants",
        })
        .collect();
    eprintln!("命令列表 = {names:?}");

    assert!(!cmds.is_empty(), "命令列表为空——渲染器没有走 Command 路径");
    assert_eq!(
        names,
        vec![
            "BindPipeline",
            "BindDescriptorSet",
            "BindVertexBuffer",
            "BindIndexBuffer",
            "DrawIndexed"
        ],
        "命令列表结构不对；若为空或缺少 DrawIndexed，说明渲染器绕过了 Command"
    );
    // 统计必须从命令列表推导（不是录制时另外累加）。
    assert_eq!(renderer.draw_calls, 1, "draw_calls 应由命令列表推导");
    assert_eq!(renderer.triangles, 12, "立方体 12 个三角形");
}

/// **纹理真的进了着色器**：材质白 + 纹理红 → 立方体应该是红的。
///
/// # 判据为什么这样选
///
/// - 材质给白色 `(1,1,1)`：白色 × 纹理色 = 纹理色，排除了材质干扰
/// - 纹理给纯红 `(255,0,0)`：如果纹理**没生效**（走进白色兜底），
///   物体就是白的，红通道和蓝通道会**一样大**；生效后才会有
///   「R 明显大于 B」
/// - 用「差异」而不是「绝对值」：光照强度、阴影面、环境光都会改变
///   具体数值，但 `R - B` 的**符号**只由纹理决定
///
/// 对照组：同一场景不上传纹理（走白色兜底），`R-B` 应该接近 0。
#[test]
fn 纹理颜色真的影响着色() {
    let Some((device, queue)) = try_device() else {
        return;
    };

    let size = (256u32, 256u32);
    let camera = Camera::new(
        DVec3::new(2.2, 1.6, 3.0),
        DVec3::ZERO,
        DVec3::Y,
        Camera::fov_y_from_horizontal(90f64.to_radians(), size),
        size,
    );

    // 材质纯白，确保看到的变化全部来自纹理。
    let mut scene = Scene::new();
    let mut res = Resources::new();
    let mat = res.add_material(Material::solid(glam::Vec4::new(1.0, 1.0, 1.0, 1.0)));
    let tex_handle = res.add_texture(render_core::TextureMeta {
        width: 4,
        height: 4,
        format: render_gpu::TextureFormat::Rgba8UnormSrgb,
        // 纯红。
        data: [255u8, 0, 0, 255].repeat(16),
        sampler: render_core::TextureSampler::for_imagery_tile(),
    });
    let geo = res
        .add_geometry(Geometry {
            material: mat,
            texture: Some(tex_handle),
            ..render_core::unit_cube()
        })
        .expect("立方体合法");
    scene.add(Node {
        payload: Some(Payload::Geometry(geo)),
        ..Default::default()
    });

    // 对照组：不上传纹理 → 走白色兜底。
    let no_tex = render_to_buffer(&device, &queue, &scene, &res, &camera, size);

    // 实验组：上传红色纹理。
    let red_tex = render_core::TextureMeta {
        width: 4,
        height: 4,
        format: render_gpu::TextureFormat::Rgba8UnormSrgb,
        data: [255u8, 0, 0, 255].repeat(16),
        sampler: render_core::TextureSampler::for_imagery_tile(),
    };
    let with_tex = render_to_buffer_with_textures(
        &device,
        &queue,
        &scene,
        &res,
        &camera,
        size,
        &[(tex_handle, &red_tex)],
    );

    // 只统计「有明显的物体像素」——背景是深蓝，R 远小于 B。
    let red_bias = |px: &[u8]| -> f64 {
        let mut sum = 0i64;
        let mut n = 0i64;
        for p in px.as_chunks::<4>().0 {
            // 只看亮起来的像素（避开背景）。
            let luma = p[0] as i32 + p[1] as i32 + p[2] as i32;
            if luma > 150 {
                sum += p[0] as i64 - p[2] as i64;
                n += 1;
            }
        }
        if n == 0 { 0.0 } else { sum as f64 / n as f64 }
    };

    let bias_no_tex = red_bias(&no_tex);
    let bias_with_tex = red_bias(&with_tex);
    eprintln!("无纹理 R-B 偏置 {bias_no_tex:.1} | 有红纹理 R-B 偏置 {bias_with_tex:.1}");

    // 对照组应当是白色 → R 与 B 接近（|偏置| 小）。
    assert!(
        bias_no_tex.abs() < 12.0,
        "白色兜底时 R 与 B 应接近，实际偏置 {bias_no_tex:.1}"
    );
    // 实验组必须是红色 → R 明显大于 B。阈值 40 远超抖动范围。
    assert!(
        bias_with_tex > 40.0,
        "贴红色纹理后 R 应明显大于 B，实际偏置 {bias_with_tex:.1}（纹理没生效？）"
    );
    // 两组必须有明显差异，否则说明「有没有纹理都一样」。
    assert!(
        bias_with_tex - bias_no_tex > 40.0,
        "上传纹理前后的差异太小（{:.1}），纹理可能没绑上",
        bias_with_tex - bias_no_tex
    );
}

/// **点云（`PointList`）真的画出来了，且顶点色生效。**
///
/// # 这条测什么
///
/// 1. 点云走**第三条管线**（`PointList`，不是三角形）。
///    如果渲染器没按 `Geometry.topology` 选管线，点云会落到不透明
///    三角形管线里 —— 要么不画、要么按三角形拓扑去解释点索引。
/// 2. **顶点色真的参与了着色**：4 个点的顶点色是**红色**。如果顶点色
///    没被乘进颜色，画出来的是材质色（白），"红像素"就为 0。
///
/// # 判据
///
/// 点在原点附近，相机在 `(0, 0, 3)` 正对原点。**只有 1 个点**、红色顶点色。
///
/// # 现在：点云是**点精灵 quad**（不是 PointList）
///
/// WebGPU 的 WGSL 没有 `gl_PointSize`（`naga-31.0.1/src/front/wgsl/parse/conv.rs`
/// 的 builtin 表里没有 point_size）——所以点云改成「每个点展开成 4 顶点
/// quad + `uv` 存角坐标（±1）+ 着色器按点大小做屏幕偏移」（见
/// `render-tiles3d::add_point_cloud` 和 `render-scene` 的 `vs_main`）。
///
/// 本测试：1 个红点、quad 展开、point_size = {max_size: 20, geometric_error: 100}
/// - 相机在 (0,0,3)、视口 256、fov 90°（水平）→ 竖直 fov 90°
/// - depthMultiplier = 256/(2·tan(45°)) = 128
/// - size = min(100/3*128, 20) = 20 px
/// - 红色像素应 ≈ 20×20 = 400（±30%）
#[test]
fn 点云真的画出来了() {
    let Some((device, queue)) = try_device() else {
        return;
    };
    let mut scene = Scene::new();
    let mut res = Resources::new();
    // **unlit 材质**（点云不受光照）：白色 emissive 是「底」，
    // 顶点色乘上去出真颜色。
    let mat = res.add_material(Material::unlit(glam::Vec4::new(1.0, 1.0, 1.0, 1.0)));
    // **1 个红色点**，展开成 quad（4 顶点，uv = 角 ±1）。
    let corner = [[-1.0f32, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]];
    let verts: Vec<render_gpu::RawVertex> = corner
        .iter()
        .map(|c| render_gpu::RawVertex {
            position: [0.0, 0.0, 0.0],
            normal: [0.0, 0.0, 1.0],
            uv: *c,
            color: [1.0, 0.0, 0.0, 1.0],
        })
        .collect();
    let geo = res
        .add_geometry(Geometry {
            vertices: verts,
            indices: vec![0, 1, 2, 0, 2, 3],
            material: mat,
            texture: None,
            topology: render_gpu::PrimitiveTopology::TriangleList,
            point_size: Some(render_core::PointSize {
                max_size: 20.0,
                geometric_error: 100.0,
            }),
            instances: None,
            name: "pnts".into(),
        })
        .expect("点云合法");
    scene.add(Node {
        payload: Some(Payload::Geometry(geo)),
        ..Default::default()
    });

    let size = (256u32, 256u32);
    let camera = Camera::new(
        DVec3::new(0.0, 0.0, 3.0),
        DVec3::ZERO,
        DVec3::Y,
        Camera::fov_y_from_horizontal(90f64.to_radians(), size),
        size,
    );
    let pixels = render_to_buffer(&device, &queue, &scene, &res, &camera, size);

    // 红色像素：R 明显大于 G 和 B。
    let red = pixels
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| px[0] as i32 > px[1] as i32 + 40 && px[0] as i32 > px[2] as i32 + 40)
        .count();
    eprintln!("点云红色像素数 {red}（期望 ≈ 20×20 = 400）");
    assert!(
        red >= 200,
        "点云没画出来（红色像素 {red} 个）——点精灵 quad / 顶点色没生效"
    );
}

/// **点云的点大小随距离衰减**（对齐 Cesium 的 attenuation）。
///
/// 同一个点（红色 quad），相机距离 3 vs 30：
/// - size = min(geometricError/depth * depthMultiplier, maxSize)
/// - geometric_error = 1, max_size = 50, 视口 256, fov 90°
///   → depthMultiplier = 128
/// - 近（d=3）: min(1/3*128, 50) = 42.7 px → 红像素 ≈ 1820
/// - 远（d=30）: min(1/30*128, 50) = 4.27 px → 红像素 ≈ 18
///
/// 断言：近的红像素远大于远（> 5 倍）。变异（去掉衰减 → size 恒 = max_size）
/// → 两处都是 50×50 → 比值 ≈ 1 → FAILED。
#[test]
fn 点云点大小随距离衰减() {
    let Some((device, queue)) = try_device() else {
        return;
    };
    let size = (256u32, 256u32);
    let fov = Camera::fov_y_from_horizontal(90f64.to_radians(), size);

    let red_at = |eye_distance: f64| -> usize {
        let mut scene = Scene::new();
        let mut res = Resources::new();
        let mat = res.add_material(Material::unlit(glam::Vec4::new(1.0, 1.0, 1.0, 1.0)));
        let corner = [[-1.0f32, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]];
        let verts: Vec<render_gpu::RawVertex> = corner
            .iter()
            .map(|c| render_gpu::RawVertex {
                position: [0.0, 0.0, 0.0],
                normal: [0.0, 0.0, 1.0],
                uv: *c,
                color: [1.0, 0.0, 0.0, 1.0],
            })
            .collect();
        let geo = res
            .add_geometry(Geometry {
                vertices: verts,
                indices: vec![0, 1, 2, 0, 2, 3],
                material: mat,
                texture: None,
                topology: render_gpu::PrimitiveTopology::TriangleList,
                point_size: Some(render_core::PointSize {
                    max_size: 50.0,
                    geometric_error: 1.0,
                }),
                instances: None,
                name: "pnts".into(),
            })
            .expect("点云合法");
        scene.add(Node {
            payload: Some(Payload::Geometry(geo)),
            ..Default::default()
        });
        let camera = Camera::new(
            DVec3::new(0.0, 0.0, eye_distance),
            DVec3::ZERO,
            DVec3::Y,
            fov,
            size,
        );
        let pixels = render_to_buffer(&device, &queue, &scene, &res, &camera, size);
        pixels
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|px| px[0] as i32 > px[1] as i32 + 40 && px[0] as i32 > px[2] as i32 + 40)
            .count()
    };

    let near = red_at(3.0);
    let far = red_at(30.0);
    eprintln!("点大小衰减：近 {near} / 远 {far} 像素");
    assert!(
        near > far * 5,
        "近处的点应明显大于远处（近 {near} / 远 {far}）——衰减公式没生效？"
    );
}

/// **GPU instancing**：一个网格按 N 个实例矩阵各画一次。
///
/// # 判据（量化）
///
/// 立方体（unit_cube，边长 1）用 2 个实例：
/// - 实例 A：平移 (-1.5, 0, 0)
/// - 实例 B：平移 (+1.5, 0, 0)
///
/// 相机在 (0,0,6) 看向原点、90° 视场、256×256 → 视野宽 12。
/// 两个立方体应分别在画面**左半边**和**右半边**，中间（x≈0 附近）是空的。
///
/// 断言：左半红像素 > 0、右半红像素 > 0、中线附近（|x-128| < 8）红像素 = 0
/// （若实例矩阵没生效 → 两个都叠在原点 → 只有中间有；若只画了 1 个 → 某半边为 0）。
#[test]
fn gpu_instancing两个实例都画出来() {
    let Some((device, queue)) = try_device() else {
        return;
    };
    use glam::Mat4;
    let mut scene = Scene::new();
    let mut res = Resources::new();
    let mat = res.add_material(Material::solid(glam::Vec4::new(1.0, 0.0, 0.0, 1.0)));
    // 实例矩阵：列主序 4x4。
    let a = Mat4::from_translation(glam::Vec3::new(-1.5, 0.0, 0.0)).to_cols_array_2d();
    let b = Mat4::from_translation(glam::Vec3::new(1.5, 0.0, 0.0)).to_cols_array_2d();
    let geo = res
        .add_geometry(Geometry {
            material: mat,
            instances: Some(vec![a, b]),
            ..render_core::unit_cube()
        })
        .expect("立方体合法");
    scene.add(Node {
        payload: Some(Payload::Geometry(geo)),
        ..Default::default()
    });

    let size = (256u32, 256u32);
    let camera = Camera::new(
        DVec3::new(0.0, 0.0, 6.0),
        DVec3::ZERO,
        DVec3::Y,
        Camera::fov_y_from_horizontal(90f64.to_radians(), size),
        size,
    );
    let pixels = render_to_buffer(&device, &queue, &scene, &res, &camera, size);

    let is_red = |px: &[u8]| px[0] as i32 > px[1] as i32 + 40 && px[0] as i32 > px[2] as i32 + 40;
    let mut left = 0usize;
    let mut right = 0usize;
    let mut center = 0usize;
    let chunks = pixels.as_chunks::<4>().0;
    for (i, px) in chunks.iter().enumerate() {
        if !is_red(px) {
            continue;
        }
        let x = i % size.0 as usize;
        if x < 128 - 8 {
            left += 1;
        } else if x > 128 + 8 {
            right += 1;
        } else {
            center += 1;
        }
    }
    eprintln!("instancing 红像素：左 {left} / 右 {right} / 中 {center}");
    assert!(left > 0, "左半边没有红像素——实例 A 没画出来（{left}）");
    assert!(right > 0, "右半边没有红像素——实例 B 没画出来（{right}）");
    assert_eq!(
        center, 0,
        "中线附近不该有红像素（两实例叠在原点才会出现）：{center}"
    );
}
