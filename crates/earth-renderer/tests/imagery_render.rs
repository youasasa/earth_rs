//! 影像纹理集成测试：真正上传纹理、画一帧、读回像素比较。
//!
//! # 为什么必须测「非 256 对齐」的宽度
//!
//! WebGPU 要求多行纹理拷贝的 `bytes_per_row` 是 256 的倍数。
//! 用 2048 宽（2048×4 = 8192，正好 32×256）测试永远发现不了补齐逻辑的
//! 错误；一旦换成 100 宽（400 字节/行）就会验证失败。这里刻意用 100 宽。
//!
//! # 判据
//!
//! 不假设具体的通道顺序和 sRGB 数值，只比较「同一相机下、唯一变量是
//! 影像绑定」的两帧像素差异。这样对驱动差异不敏感。

use earth_formats::imagery::{RgbaImage, procedural_world_map};
use earth_formats::sphere;
use earth_math::camera::Camera;
use earth_math::ellipsoid::{Cartographic, Ellipsoid};
use earth_math::relative::RelativeTransform;
use earth_renderer::globe::OffscreenTarget;
use earth_renderer::{CapabilityTier, GlobeRenderer, RenderContext};
use glam::{DMat4, DVec3};

const W: u32 = 320;
const H: u32 = 240;
const WHITE: [f32; 4] = [1.0, 1.0, 1.0, 1.0];

fn try_ctx() -> Option<RenderContext> {
    RenderContext::new_headless(CapabilityTier::Basic).ok()
}

/// 相机在 2 万公里高空看向地心，地球舒适地落在画面中间。
fn camera_over_earth() -> Camera {
    let e = Ellipsoid::WGS84;
    let eye = e.to_cartesian(Cartographic::from_degrees(116.39, 39.91, 2.0e7).unwrap());
    Camera::look_at(eye, DVec3::ZERO, DVec3::Z, 60.0_f64.to_radians(), W, H).unwrap()
}

/// 建好渲染器、网格、相机与相对变换。
fn setup(ctx: &RenderContext) -> (GlobeRenderer, [[f32; 4]; 4], RelativeTransform) {
    let mut r = GlobeRenderer::new(ctx, W, H).unwrap();
    let mesh = sphere::generate_ellipsoid(
        &Ellipsoid::WGS84,
        sphere::SphereSegments::new(48, 24).unwrap(),
    )
    .unwrap();
    r.upload_mesh(ctx, &mesh, WHITE).unwrap();

    let cam = camera_over_earth();
    let rel = RelativeTransform::compute(DMat4::IDENTITY, cam.eye, cam.camera_to_ecef).unwrap();
    let proj = cam.projection_matrix().unwrap().to_cols_array_2d();
    r.set_camera(ctx, proj);
    r.set_object(ctx, &rel, WHITE);
    (r, proj, rel)
}

fn render(ctx: &RenderContext, r: &GlobeRenderer) -> Vec<u8> {
    let target = OffscreenTarget::new(ctx, W, H);
    r.render(ctx, &target.view).unwrap();
    target.read_back(ctx).unwrap()
}

/// 两帧之间差异明显的像素数。
fn differing_pixels(a: &[u8], b: &[u8]) -> usize {
    a.as_chunks::<4>()
        .0
        .iter()
        .zip(b.as_chunks::<4>().0.iter())
        .filter(|(x, y)| {
            let d = i32::from(x[0]).abs_diff(i32::from(y[0]))
                + i32::from(x[1]).abs_diff(i32::from(y[1]))
                + i32::from(x[2]).abs_diff(i32::from(y[2]));
            d > 30
        })
        .count()
}

#[test]
fn 默认绑定白纹理且可清除() {
    let Some(ctx) = try_ctx() else {
        println!("跳过：无可用 GPU");
        return;
    };
    let (mut r, _, _) = setup(&ctx);
    assert!(!r.has_imagery(), "初始应为 1×1 白纹理");
    assert_eq!(r.imagery_size(), (1, 1));

    let img = procedural_world_map(100, 50).unwrap();
    r.set_imagery(&ctx, &img).unwrap();
    assert!(r.has_imagery());
    assert_eq!(r.imagery_size(), (100, 50));

    r.clear_imagery(&ctx).unwrap();
    assert!(!r.has_imagery(), "清除后应回到无影像状态");
    assert_eq!(r.imagery_size(), (1, 1));
}

#[test]
fn 上传非对齐宽度影像后画面明显改变() {
    let Some(ctx) = try_ctx() else {
        println!("跳过：无可用 GPU");
        return;
    };
    let (mut r, _, _) = setup(&ctx);
    let before = render(&ctx, &r);

    // 100 宽 → 400 字节/行 → 必须补齐到 512；这段路径用 2048 宽测不到。
    let img = procedural_world_map(100, 50).unwrap();
    r.set_imagery(&ctx, &img).unwrap();
    let after = render(&ctx, &r);

    let diff = differing_pixels(&before, &after);
    println!("影像前后差异像素：{diff} / {}", W * H);
    assert!(diff > 2000, "画面几乎没变（{diff} 像素），纹理可能没被采样",);

    // 清除后应回到与初始帧一致（白纹理 + UV 网格）。
    r.clear_imagery(&ctx).unwrap();
    let cleared = render(&ctx, &r);
    let back = differing_pixels(&before, &cleared);
    assert!(back < 50, "清除影像后未恢复初始画面，差异 {back} 像素");
}

#[test]
fn 影像颜色确实参与着色() {
    let Some(ctx) = try_ctx() else {
        println!("跳过：无可用 GPU");
        return;
    };
    let (mut r, _, _) = setup(&ctx);
    // 纯红纹理。base_color 设为白色，因此输出色相完全由纹理决定。
    let red = RgbaImage::solid(100, 50, [255, 0, 0, 255]).unwrap();
    r.set_imagery(&ctx, &red).unwrap();
    let pixels = render(&ctx, &r);

    // 读回是 BGRA8。统计「球体内容像素」中红色通道明显高于蓝色的比例。
    let mut reddish = 0usize;
    let mut content = 0usize;
    for px in pixels.as_chunks::<4>().0 {
        let (b, _g, rr) = (i32::from(px[0]), i32::from(px[1]), i32::from(px[2]));
        // 排除深蓝背景 (B≈69, G≈48, R≈39)
        if (b - 69).abs() + (rr - 39).abs() > 20 {
            content += 1;
            if rr > b + 30 {
                reddish += 1;
            }
        }
    }
    assert!(content > 1000, "球面内容像素太少：{content}");
    assert!(
        reddish > content / 2,
        "红色纹理未生效：红色像素 {reddish} / 内容像素 {content}"
    );
}
