//! 离屏渲染：画到一张普通纹理里，再读回 CPU。
//!
//! # 用途
//!
//! 1. **自动化测试**：`cargo test` 里不需要窗口就能验证画面
//! 2. **真机/模拟器自检**：Android 模拟器用 SwiftShader（软件 Vulkan），
//!    `adb screencap` 拿到的合成层是**纯黑**——但离屏渲染走的是另一条
//!    路径（不走合成层），能拿到真实像素
//!
//! 第 2 条是 Android 端能验证画面正确性的唯一办法。
//!
//! # 为什么放在 crate 里而不是测试文件里
//!
//! 早先这段逻辑只存在于 `tests/offscreen.rs`，于是 Android app 想用就得
//! **复制一份**。三份离屏代码（测试、Android、将来的 iOS）必然分叉——
//! 复制出来的那份一旦和测试那份不一致，两边的结论就都不能信了。

use render_core::{Camera, Resources, Scene};

/// 离屏渲染一帧并读回像素。
///
/// 返回 `width * height * 4` 字节的 **RGBA** 数据（无行填充）。
///
/// # 格式说明
///
/// 这里固定用 `Rgba8UnormSrgb`（**不是** BGRA）：
///
/// - 离屏纹理是我们自己创建的，不像交换链那样受平台约束
/// - RGBA 的字节顺序与直觉一致，测试里不用再记「第 0 个字节是蓝」
///
/// 交换链那边仍可能是 BGRA（取决于平台给什么），那是
/// [`crate::SceneRenderer`] 的 `color_format` 负责的，与此处无关。
pub fn render_to_buffer(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    scene: &Scene,
    resources: &Resources,
    camera: &Camera,
    size: (u32, u32),
) -> Vec<u8> {
    render_to_buffer_with_textures(device, queue, scene, resources, camera, size, &[])
}

/// 带纹理上传的离屏渲染。
///
/// `textures` 是 `(句柄, 纹理数据)` —— 在 `draw` 之前逐张上传。
/// 几何的 `texture` 字段指向的句柄必须在这里出现过，否则会退化成
/// 白色兜底（**不会报错**，只是看起来「没贴图」）。
///
/// # 为什么是独立函数而不是给原函数加参数
///
/// 原函数的 18 个调用点都不需要纹理；加必填参数会让它们全都要改
/// （而且改的全是无关噪音）。
pub fn render_to_buffer_with_textures(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    scene: &Scene,
    resources: &Resources,
    camera: &Camera,
    size: (u32, u32),
    textures: &[(render_core::Handle, &render_core::TextureMeta)],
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

    // 固定用 4x：既能验证 MSAA 路径，又不依赖设备。
    // 不支持 4x 的设备上 `pick_sample_count` 会降到 1，仍然能跑。
    let mut renderer = crate::SceneRenderer::new(device, queue, format, size, 4);
    // **上传必须在 draw 之前**：`draw` 是按句柄取已上传的纹理，
    // 没上传就用白色兜底。
    for (handle, meta) in textures {
        renderer
            .upload_texture(device, queue, *handle, meta)
            .expect("测试纹理应能上传");
    }
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("offscreen"),
    });
    renderer.draw(&mut crate::FrameContext {
        device,
        queue,
        scene,
        resources,
        camera,
        target: &view,
        encoder: &mut enc,
    });

    // 拷贝到可读缓冲。**每行字节数必须对齐 256**（wgpu 与 WebGPU 的硬
    // 要求），不对齐会报 `CopyToBuffer` 校验失败。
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
    // 回调要求 `Send`，所以用 `Arc<AtomicBool>`（`Rc<Cell>` 不行）。
    let mapped = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    {
        let flag = mapped.clone();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            if r.is_ok() {
                flag.store(true, std::sync::atomic::Ordering::Release);
            }
        });
    }

    // **先非阻塞轮询，别一上来就 `wait_indefinitely`。**
    //
    // # 为什么（踩过的坑）
    //
    // 原本这里直接 `poll(PollType::wait_indefinitely())`。在桌面和原生
    // 测试上完全正常，`cargo test` 18 条离屏测试全绿。
    //
    // 但在 **Android 模拟器（SwiftShader 软件 Vulkan）上，它会让宿主机
    // 的 qemu 进程直接消失**——不是 Android 里的应用崩溃（连 logcat 都
    // 抓不到），是模拟器整个进程没了。表现为「装上 APK 一启动，设备就从
    // `adb devices` 里消失了」，非常难判断。
    //
    // 定位办法：把这段临时停用 → 应用不再崩 → 确认就是这里。
    //
    // # 现在的策略
    //
    // 1. 非阻塞 `Poll`，每轮 `yield` 一下，最多 `MAX_POLL` 轮
    // 2. 仍没映射成功才兜底 `Wait`（桌面正常路径几乎不会走到）
    //
    // 这样任何平台都不会**无条件**无限阻塞，给了上层一个收敛上限。
    const MAX_POLL: usize = 10_000;
    let mut done = false;
    for _ in 0..MAX_POLL {
        if mapped.load(std::sync::atomic::Ordering::Acquire) {
            done = true;
            break;
        }
        let _ = device.poll(wgpu::PollType::Poll);
        // 让出执行权：SwiftShader 是软件渲染，进度靠 CPU 时间片推进。
        std::thread::yield_now();
    }
    if !done {
        // 兜底：桌面/真实 GPU 上正常一次就完；只有极慢的软件渲染会走到这。
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("等待 GPU 完成");
    }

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

/// 画面的粗略指标，用来判断「到底画出了东西没有」。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrameMetrics {
    /// 与背景（众数色）差异明显的像素数。
    pub non_bg: usize,
    /// 非背景像素占比（0~1）。
    pub coverage: f64,
    /// 全图平均亮度（0~255）。
    pub mean_luma: f64,
    /// 背景色（众数）。
    pub bg: [u8; 3],
}

/// 算 [`FrameMetrics`]。
///
/// # 为什么背景取**众数**而不是角落
///
/// 角落可能是地球的一部分、也可能是星空里的星点——取角落当背景色会
/// 把整幅真实内容判成「非背景」或反之。众数是「画面里出现最多的颜色」，
/// 在「大面积背景 + 小物体」的场景下天然正确。
pub fn frame_metrics(pixels: &[u8]) -> FrameMetrics {
    let mut hist: std::collections::HashMap<[u8; 3], usize> = std::collections::HashMap::new();
    let n = pixels.len() / 4;
    for i in 0..n {
        let p = [pixels[i * 4], pixels[i * 4 + 1], pixels[i * 4 + 2]];
        *hist.entry(p).or_insert(0) += 1;
    }
    let bg = hist
        .iter()
        .max_by_key(|(_, c)| **c)
        .map(|(c, _)| *c)
        .unwrap_or([0, 0, 0]);

    let mut non_bg = 0usize;
    let mut luma_sum = 0.0f64;
    for i in 0..n {
        let (r, g, b) = (pixels[i * 4], pixels[i * 4 + 1], pixels[i * 4 + 2]);
        // 与背景的曼哈顿距离 > 24 才算「不同」——留够抗锯齿/抖动的余量。
        let d = (r as i32 - bg[0] as i32).abs()
            + (g as i32 - bg[1] as i32).abs()
            + (b as i32 - bg[2] as i32).abs();
        if d > 24 {
            non_bg += 1;
        }
        // Rec.709 亮度。
        luma_sum += 0.2126 * r as f64 + 0.7152 * g as f64 + 0.0722 * b as f64;
    }

    FrameMetrics {
        non_bg,
        coverage: if n == 0 {
            0.0
        } else {
            non_bg as f64 / n as f64
        },
        mean_luma: if n == 0 { 0.0 } else { luma_sum / n as f64 },
        bg,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 纯色画面：非背景占比 0。
    #[test]
    fn 纯色画面没有内容() {
        let px: Vec<u8> = (0..100).flat_map(|_| [10u8, 20, 30, 255]).collect();
        let m = frame_metrics(&px);
        assert_eq!(m.non_bg, 0);
        assert_eq!(m.bg, [10, 20, 30]);
        assert!((m.coverage - 0.0).abs() < 1e-9);
    }

    /// 中间有一块亮色：占比按面积算。
    #[test]
    fn 中间有方块() {
        // 20×20 = 400 像素，其中 10×10 = 100 像素是白的。
        let mut px = Vec::new();
        for y in 0..20 {
            for x in 0..20 {
                let inside = (5..15).contains(&x) && (5..15).contains(&y);
                px.extend_from_slice(if inside {
                    &[255u8, 255, 255, 255]
                } else {
                    &[0u8, 0, 0, 255]
                });
            }
        }
        let m = frame_metrics(&px);
        assert_eq!(m.bg, [0, 0, 0], "背景应是众数（300 个黑）");
        assert_eq!(m.non_bg, 100);
        assert!((m.coverage - 0.25).abs() < 1e-9, "100/400 = 0.25");
    }

    /// 空输入不 panic。
    #[test]
    fn 空输入不panic() {
        let m = frame_metrics(&[]);
        assert_eq!(m.non_bg, 0);
        assert!((m.coverage - 0.0).abs() < 1e-9);
        assert!((m.mean_luma - 0.0).abs() < 1e-9);
    }
}
