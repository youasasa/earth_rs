//! 非 sRGB 渲染目标的回归测试。
//!
//! # 为什么需要这个测试
//!
//! 浏览器 WebGPU 在部分机器上只提供非 sRGB 的 Surface 格式：
//! `[Bgra8Unorm, Rgba8Unorm, Rgba16Float]`。管线如果写死
//! `Bgra8UnormSrgb`，这些机器一帧都画不出来（整个 pass 被判无效，
//! 画面全黑且只在控制台留一行 validation error）。
//!
//! 修复分两步，这里各钉一条：
//!
//! 1. **格式可传入**：`GlobeRenderer::new_with_format` 能按任意格式建管线。
//!    这曾经导致过更隐蔽的问题——着色器新增了片元侧的 uniform 读取，
//!    而 `camera_bgl` 的 visibility 还是只有 `VERTEX`，结果片元读到未定义
//!    数据、整幅全黑。任何格式都画不出来的那种全黑。
//! 2. **颜色不偏暗**：非 sRGB 格式不做硬件编码，着色器必须自己补 gamma，
//!    否则画面明显发暗、对比度低。
//!
//! # 判据为什么是「两种格式输出接近」
//!
//! 绝对数值依赖驱动（通道顺序、舍入都可能不同），但**同一个场景在
//! sRGB 与非 sRGB 目标上的视觉结果应当基本一致**——差异只来自编码精度，
//! 远小于「忘了补 gamma」造成的整体压暗（后者会让亮度掉三成以上）。
//! 这个判据不假设具体数值，对驱动差异不敏感。

use earth_formats::imagery::RgbaImage;
use earth_formats::sphere;
use earth_math::camera::Camera;
use earth_math::ellipsoid::{Cartographic, Ellipsoid};
use earth_math::relative::RelativeTransform;
use earth_renderer::globe::OffscreenTarget;
use earth_renderer::{CapabilityTier, GlobeRenderer, RenderContext};
use glam::{DMat4, DVec3};

const W: u32 = 320;
const H: u32 = 240;

fn try_ctx() -> Option<RenderContext> {
    RenderContext::new_headless(CapabilityTier::Basic).ok()
}

fn camera_over_earth() -> Camera {
    let e = Ellipsoid::WGS84;
    let eye = e.to_cartesian(Cartographic::from_degrees(116.39, 39.91, 2.0e7).unwrap());
    Camera::look_at(eye, DVec3::ZERO, DVec3::Z, 60.0_f64.to_radians(), W, H).unwrap()
}

/// 用指定格式渲染一帧，返回读回的 BGRA 字节。
fn render_with_format(ctx: &RenderContext, format: wgpu::TextureFormat) -> Vec<u8> {
    let mut r = GlobeRenderer::new_with_format(ctx, W, H, format).expect("渲染器应可创建");
    let mesh = sphere::generate_ellipsoid(
        &Ellipsoid::WGS84,
        sphere::SphereSegments::new(48, 24).unwrap(),
    )
    .unwrap();
    r.upload_mesh(ctx, &mesh, [1.0, 1.0, 1.0, 1.0]).unwrap();
    // 纯红纹理：色相完全由它决定，任何「没采样到影像」都会立刻暴露。
    let red = RgbaImage::solid(100, 50, [255, 0, 0, 255]).unwrap();
    r.set_imagery(ctx, &red).unwrap();

    let cam = camera_over_earth();
    r.set_camera(ctx, cam.projection_matrix().unwrap().to_cols_array_2d());
    let rel = RelativeTransform::compute(DMat4::IDENTITY, cam.eye, cam.camera_to_ecef).unwrap();
    r.set_object(ctx, &rel, [1.0, 1.0, 1.0, 1.0]);

    let target = OffscreenTarget::new_with_format(ctx, W, H, format);
    r.render(ctx, &target.view).expect("绘制应成功");
    target.read_back(ctx).expect("读回应成功")
}

/// 统计「球体内容像素」的平均亮度与偏红程度。
fn summarize(px: &[u8]) -> (f64, f64) {
    let mut luma_sum = 0.0;
    let mut content = 0usize;
    let mut reddish = 0usize;
    for p in px.as_chunks::<4>().0 {
        let (b, _g, r) = (i32::from(p[0]), i32::from(p[1]), i32::from(p[2]));
        // 排除深蓝背景（清屏色 0.02/0.03/0.06）。
        if b + r > 150 {
            content += 1;
            luma_sum += f64::from(r) * 0.3 + f64::from(b) * 0.1;
            if r > b + 30 {
                reddish += 1;
            }
        }
    }
    if content == 0 {
        return (0.0, 0.0);
    }
    (luma_sum / content as f64, reddish as f64 / content as f64)
}

#[test]
fn 非srgb目标也能画出内容() {
    let Some(ctx) = try_ctx() else {
        println!("跳过：无可用 GPU");
        return;
    };
    let px = render_with_format(&ctx, wgpu::TextureFormat::Bgra8Unorm);
    let (luma, red_ratio) = summarize(&px);
    println!(
        "Bgra8Unorm  平均亮度 {luma:.2}  偏红占比 {:.1}%",
        red_ratio * 100.0
    );

    // 内容像素必须有足够亮度：全黑（管线/pass 不匹配）会直接归零。
    assert!(
        luma > 20.0,
        "非 sRGB 目标画不出内容（平均亮度 {luma:.2}）：检查 camera_bgl 的 \
         visibility 是否包含 FRAGMENT"
    );
    // 红色纹理必须生效，说明影像采样链路正常。
    assert!(
        red_ratio > 0.5,
        "红色纹理未生效（偏红占比 {:.1}%）",
        red_ratio * 100.0
    );
}

#[test]
fn 两种格式亮度接近() {
    let Some(ctx) = try_ctx() else {
        println!("跳过：无可用 GPU");
        return;
    };
    let (srgb_luma, _) = summarize(&render_with_format(
        &ctx,
        wgpu::TextureFormat::Bgra8UnormSrgb,
    ));
    let (linear_luma, _) = summarize(&render_with_format(&ctx, wgpu::TextureFormat::Bgra8Unorm));
    println!("sRGB 目标 {srgb_luma:.2}  /  非 sRGB 目标 {linear_luma:.2}");

    // 忘了补 gamma 时非 sRGB 会明显更暗（亮度差通常 > 30%）。
    let ratio = linear_luma / srgb_luma.max(1e-6);
    assert!(
        (0.85..=1.18).contains(&ratio),
        "两种格式亮度相差过大（比值 {ratio:.3}）：非 sRGB 路径可能没做 sRGB 编码"
    );
}
