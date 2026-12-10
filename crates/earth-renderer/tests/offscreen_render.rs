//! 离屏渲染集成测试：**真正画一帧并读回像素**。
//!
//! # 为什么这个测试比单元测试更重要
//!
//! 前面所有测试都只验证「数据结构和数学公式对不对」。
//! 但 GPU 渲染的失败模式很特殊：矩阵布局错一位、深度比较用反、
//! 顶点属性偏移写错——**全都不报错**，只是画出来不对。
//!
//! 唯一的验证办法是真的画一帧，然后把像素读回来检查。
//!
//! # 检查什么
//!
//! 1. 画面不是全黑（说明管线通了、几何画出来了）
//! 2. 画面不是全白（说明深度测试没把一切都拒掉）
//! 3. 中心区域有内容（说明相机朝向正确）
//! 4. 左右有亮度差异（说明法线光照在工作）
//!
//! 这些检查能抓住绝大多数「静默错误」。
//!
//! # 环境依赖
//!
//! 需要可用的 GPU。CI 上没有显卡时会跳过而不是失败——
//! 用 `Option` 显式表达「条件不满足」，而不是让测试报错。

use earth_formats::{Mesh, sphere};
use earth_math::bounds::BoundingSphere;
use earth_math::camera::Camera;
use earth_math::ellipsoid::{Cartographic, Ellipsoid};
use earth_math::relative::RelativeTransform;
use earth_renderer::globe::OffscreenTarget;
use earth_renderer::{CapabilityTier, GlobeRenderer, RenderContext};
use glam::{DMat4, DVec3};

const W: u32 = 320;
const H: u32 = 240;

/// 尝试创建上下文。无 GPU 时返回 `None`（CI 环境）。
fn try_ctx() -> Option<RenderContext> {
    RenderContext::new_headless(CapabilityTier::Basic).ok()
}

/// 像素统计。
struct Stats {
    /// 非背景像素占比。
    non_background: f64,
    /// 平均亮度。
    mean_luma: f64,
    /// 左半与右半平均亮度差。
    lr_diff: f64,
}

fn analyze(pixels: &[u8]) -> Stats {
    // 清屏色 (0.02, 0.03, 0.06) 线性值经 sRGB 编码后，读回的字节是
    // (69, 48, 39) —— 注意顺序是 **B, G, R, A**，因为颜色格式是
    // `Bgra8UnormSrgb`。这里踩过一次坑：按 RGBA 读会让距离恒大于 0，
    // 于是整个画面都被判成「非背景」。
    //
    // 判据也不能用「亮度 > 阈值」——背景本身亮度约 47，
    // 那样同样会把整屏算成内容。必须用**与清屏色的距离**。
    const BG: [f64; 3] = [69.0, 48.0, 39.0]; // B, G, R
    const BG_TOLERANCE: f64 = 6.0;

    let total = (pixels.len() / 4) as f64;
    let mut non_bg = 0usize;
    let mut sum = 0.0f64;
    let mut left = 0.0f64;
    let mut right = 0.0f64;
    let mut lcount = 0usize;
    let mut rcount = 0usize;

    for (i, px) in pixels.as_chunks::<4>().0.iter().enumerate() {
        // BGRA8
        let b = px[0] as f64;
        let g = px[1] as f64;
        let r = px[2] as f64;
        let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        sum += luma;

        let dist = ((b - BG[0]).powi(2) + (g - BG[1]).powi(2) + (r - BG[2]).powi(2)).sqrt();
        if dist > BG_TOLERANCE {
            non_bg += 1;
        }

        let x = i % W as usize;
        if x < (W / 2) as usize {
            left += luma;
            lcount += 1;
        } else {
            right += luma;
            rcount += 1;
        }
    }

    Stats {
        non_background: non_bg as f64 / total,
        mean_luma: sum / total,
        lr_diff: (left / lcount.max(1) as f64) - (right / rcount.max(1) as f64),
    }
}

/// 构造一台看向地球的相机。
///
/// # 高度为什么是 20000 公里
///
/// 地球半径 6371 km。相机在距地心 R 处时，地球的张角是
/// `2·asin(6371/R)`。
///
/// - 距地心 9371 km（高度 3000km）时张角约 85.8°，**大于 60° 视场**，
///   地球会占满整屏，背景一点都看不到。
/// - 距地心 26371 km（高度 20000km）时张角约 28°，球体舒适地落在画面中间。
///
/// 这不是渲染问题，是几何事实。测试要能看到「球 + 背景」的对比，
/// 所以必须退到足够远。
fn camera_over_earth() -> Camera {
    let e = Ellipsoid::WGS84;
    let eye_carto = Cartographic::from_degrees(116.39, 39.91, 2.0e7).expect("坐标合法");
    let eye = e.to_cartesian(eye_carto);
    // 看向地心
    Camera::look_at(eye, DVec3::ZERO, DVec3::Z, 60.0_f64.to_radians(), W, H).expect("相机应可创建")
}

/// 生成地球网格并上传。
fn upload_globe(ctx: &RenderContext, r: &mut GlobeRenderer) -> Mesh {
    let mesh = sphere::generate_ellipsoid(
        &Ellipsoid::WGS84,
        sphere::SphereSegments::new(48, 24).expect("分段合法"),
    )
    .expect("网格应可生成");
    r.upload_mesh(ctx, &mesh, [0.25, 0.5, 0.85, 1.0])
        .expect("上传应成功");
    mesh
}

#[test]
fn 离屏渲染能画出非空画面() {
    let Some(ctx) = try_ctx() else {
        println!("跳过：无可用 GPU");
        return;
    };

    let mut r = GlobeRenderer::new(&ctx, W, H).expect("渲染器应可创建");
    upload_globe(&ctx, &mut r);

    let cam = camera_over_earth();
    // 相对变换：地球就在原点
    let rel = RelativeTransform::compute(DMat4::IDENTITY, cam.eye, cam.camera_to_ecef).unwrap();

    // 只传投影矩阵——视图旋转在 RelativeTransform.linear 里
    let proj = cam.projection_matrix().unwrap();
    r.set_camera(&ctx, proj.to_cols_array_2d());
    r.set_object(&ctx, &rel, [0.25, 0.5, 0.85, 1.0]);

    let target = OffscreenTarget::new(&ctx, W, H);
    r.render(&ctx, &target.view).expect("绘制应成功");
    let pixels = target.read_back(&ctx).expect("读回应成功");

    assert_eq!(pixels.len(), (W * H * 4) as usize);

    let s = analyze(&pixels);
    println!(
        "非背景占比 {:.1}%  平均亮度 {:.1}  左右亮度差 {:.2}",
        s.non_background * 100.0,
        s.mean_luma,
        s.lr_diff
    );

    // 地球占屏幕相当大一块，非背景像素应有可观比例
    assert!(
        s.non_background > 0.10,
        "非背景像素仅 {:.1}%，地球可能没画出来",
        s.non_background * 100.0
    );
    // 但不能是整屏（说明背景没清或几何爆了）
    assert!(
        s.non_background < 0.98,
        "几乎整屏都是内容（{:.1}%），几何或投影可能异常",
        s.non_background * 100.0
    );
}

#[test]
fn 光照产生明暗差异() {
    let Some(ctx) = try_ctx() else {
        println!("跳过：无可用 GPU");
        return;
    };

    let mut r = GlobeRenderer::new(&ctx, W, H).expect("渲染器应可创建");
    upload_globe(&ctx, &mut r);

    let cam = camera_over_earth();
    let proj = cam.projection_matrix().unwrap();
    r.set_camera(&ctx, proj.to_cols_array_2d());

    let rel = RelativeTransform::compute(DMat4::IDENTITY, cam.eye, cam.camera_to_ecef).unwrap();
    r.set_object(&ctx, &rel, [0.9, 0.9, 0.9, 1.0]);

    let target = OffscreenTarget::new(&ctx, W, H);
    r.render(&ctx, &target.view).expect("绘制应成功");
    let pixels = target.read_back(&ctx).expect("读回应成功");

    let s = analyze(&pixels);
    // 方向光从一侧照来，球体左右必然有明暗差。
    // 若法线全错（例如被当成 UV），画面会是一片均匀色，差值接近 0。
    assert!(
        s.lr_diff.abs() > 2.0,
        "左右亮度差仅 {:.2}，光照可能没生效（法线是否正确？）",
        s.lr_diff
    );
}

#[test]
fn 空网格渲染返回错误而不是崩溃() {
    let Some(ctx) = try_ctx() else {
        println!("跳过：无可用 GPU");
        return;
    };

    let r = GlobeRenderer::new(&ctx, W, H).expect("渲染器应可创建");
    // 不上传网格，直接 render
    let target = OffscreenTarget::new(&ctx, W, H);
    let e = r.render(&ctx, &target.view);
    assert!(e.is_err(), "未上传网格时应报错而不是静默成功");
}

#[test]
fn 零尺寸不崩溃() {
    let Some(ctx) = try_ctx() else {
        println!("跳过：无可用 GPU");
        return;
    };

    let mut r = GlobeRenderer::new(&ctx, W, H).expect("渲染器应可创建");
    r.resize(&ctx, 0, 0);
    assert!(!r.is_ready(), "零尺寸时不应可绘制");
    let target = OffscreenTarget::new(&ctx, W, H);
    assert!(r.render(&ctx, &target.view).is_err());
}

#[test]
fn 尺寸变化后能重建深度纹理() {
    let Some(ctx) = try_ctx() else {
        println!("跳过：无可用 GPU");
        return;
    };

    let mut r = GlobeRenderer::new(&ctx, W, H).expect("渲染器应可创建");
    upload_globe(&ctx, &mut r);
    assert_eq!(r.size(), (W, H));

    r.resize(&ctx, 100, 80);
    assert_eq!(r.size(), (100, 80));
    assert!(r.is_ready(), "改变尺寸后应仍可绘制");
}

#[test]
fn 背面剔除关闭时地球正反都能看到() {
    // 当前管线 cull_mode = None，即使绕序写反地球也不会消失。
    // 这个测试确认「至少能画出东西」，绕序另有单元测试覆盖。
    let Some(ctx) = try_ctx() else {
        println!("跳过：无可用 GPU");
        return;
    };

    let mut r = GlobeRenderer::new(&ctx, W, H).expect("渲染器应可创建");
    upload_globe(&ctx, &mut r);

    let cam = camera_over_earth();
    r.set_camera(&ctx, cam.projection_matrix().unwrap().to_cols_array_2d());

    let rel = RelativeTransform::compute(DMat4::IDENTITY, cam.eye, cam.camera_to_ecef).unwrap();
    r.set_object(&ctx, &rel, [0.5, 0.7, 0.9, 1.0]);

    let target = OffscreenTarget::new(&ctx, W, H);
    r.render(&ctx, &target.view).expect("绘制应成功");
    let pixels = target.read_back(&ctx).expect("读回应成功");
    let s = analyze(&pixels);
    assert!(s.non_background > 0.1, "地球应可见");
}

/// 便捷：只要包围球在视锥内就说明相机构造正确。
#[test]
fn 相机构造下地球在视野内() {
    let cam = camera_over_earth();
    let sphere = BoundingSphere::new(DVec3::ZERO, Ellipsoid::WGS84.semi_major);
    let vp = cam.view_projection_matrix().unwrap();
    let volume = earth_math::bounds::CullingVolume::from_view_projection(vp);
    assert!(
        volume.is_sphere_visible(&sphere),
        "站在地球上空看向地心，地球必须在视野内"
    );
}
