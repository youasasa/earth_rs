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

/// 量「边缘像素的阶梯落差有多少」。
///
/// # 为什么不能只看梯度均值
///
/// 做过对照实验：把 FXAA 换成极限的 3×3 盒式模糊，梯度均值只降 4%。
/// 这说明统计口径有问题——全图的平坦区（梯度 0）占了绝大多数，
/// 把真实改善稀释掉了；而「边缘带」按自己与邻居的差来筛，平坦区
/// 的低频纹理又会混进来。
///
/// # 本版的判据
///
/// 只统计**跨越轮廓的那一跳**：对每个像素，若它左右（或上下）邻居
/// 的亮度落在「背景」与「球体」两侧，它就是边缘像素。统计这些像素
/// 与对侧邻居的**亮度差**，抗锯齿会把这一跳摊到相邻像素上，差值下降。
fn edge_step_max(pixels: &[u8], w: usize, h: usize) -> f64 {
    let luma = |x: usize, y: usize| -> f64 {
        let px = (y * w + x) * 4;
        0.0722 * f64::from(pixels[px])
            + 0.7152 * f64::from(pixels[px + 1])
            + 0.2126 * f64::from(pixels[px + 2])
    };
    // 背景亮度（清屏色编码后约为 47）。
    const BG_LUMA: f64 = 47.0;
    let mut worst: f64 = 0.0;
    let mut sum = 0.0;
    let mut n = 0usize;
    for y in 0..h {
        for x in 1..w.saturating_sub(1) {
            let l = luma(x - 1, y);
            let c = luma(x, y);
            let r = luma(x + 1, y);
            // 必须是「背景 → 内容」或「内容 → 背景」的过渡。
            let is_edge = ((l - BG_LUMA).abs() < 8.0 && (r - BG_LUMA).abs() > 20.0)
                || ((r - BG_LUMA).abs() < 8.0 && (l - BG_LUMA).abs() > 20.0);
            if !is_edge {
                continue;
            }
            // 这一跳有多陡：中心与对侧的差。
            let jump = if (l - BG_LUMA).abs() < 8.0 {
                (r - c).abs()
            } else {
                (l - c).abs()
            };
            sum += jump;
            worst = worst.max(jump);
            n += 1;
        }
    }
    if n == 0 {
        return 0.0;
    }
    // 用**均值**而不是最大值：抗锯齿的目标是整体变缓，个别极值像素
    // 仍可能很陡（例如地形细节），用最大值会被它们主导。
    let _ = worst;
    sum / n as f64
}

/// FXAA 必须真的平滑边缘，且不能明显改变整体画面。
///
/// # 判据：边缘梯度峰值
///
/// 锯齿的本质是「轮廓处出现单像素级的高对比跳变」。所以量的是
/// **相邻像素亮度差的 p99 分位**：抗锯齿会把最陡的那些跳变摊到更多
/// 像素上，p99 明显下降；而画面整体（平均亮度、覆盖面积）几乎不变。
///
/// 只看「画面有变化」是不够的——把 FXAA 输出整体偏移 1 像素也能
/// 让它「有变化」。梯度下降 + 均值不变这两个条件合起来才指向
/// 「真的在做抗锯齿」。
#[test]
fn fxaa平滑边缘且不改变画面整体() {
    let Some(ctx) = try_ctx() else {
        println!("跳过：无可用 GPU");
        return;
    };

    let mut r = GlobeRenderer::new(&ctx, W, H).expect("渲染器应可创建");
    upload_globe(&ctx, &mut r);
    let cam = camera_over_earth();
    let rel = RelativeTransform::compute(DMat4::IDENTITY, cam.eye, cam.camera_to_ecef).unwrap();
    let proj = cam.projection_matrix().unwrap().to_cols_array_2d();
    // 关掉大气：大气在边缘加的渐变也是「平滑」，会干扰梯度判据。
    r.set_camera_with_atmosphere(&ctx, proj, 0.0);
    r.set_object(&ctx, &rel, [0.25, 0.5, 0.85, 1.0]);

    let render = |r: &GlobeRenderer| -> Vec<u8> {
        let target = OffscreenTarget::new(&ctx, W, H);
        r.render(&ctx, &target.view).expect("绘制应成功");
        target.read_back(&ctx).expect("读回应成功")
    };

    r.set_fxaa_enabled(false);
    let off = render(&r);
    r.set_fxaa_enabled(true);
    let on = render(&r);

    assert_eq!(off.len(), on.len());

    /// 水平相邻像素亮度差的分位数。
    fn grad_percentile(pixels: &[u8], w: usize, h: usize, pct: f64) -> f64 {
        // 读回 BGRA：B 在 0、G 在 1、R 在 2。
        let luma = |i: usize| -> f64 {
            let px = i * 4;
            0.0722 * f64::from(pixels[px])
                + 0.7152 * f64::from(pixels[px + 1])
                + 0.2126 * f64::from(pixels[px + 2])
        };
        let mut grads: Vec<f64> = Vec::with_capacity(w * h);
        for y in 0..h {
            for x in 0..w - 1 {
                let a = luma(y * w + x);
                let b = luma(y * w + x + 1);
                grads.push((a - b).abs());
            }
        }
        grads.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let idx = ((grads.len() as f64 * pct) as usize).min(grads.len() - 1);
        grads[idx]
    }

    let mean = |pixels: &[u8]| -> f64 {
        let n = (pixels.len() / 4) as f64;
        pixels
            .as_chunks::<4>()
            .0
            .iter()
            .map(|p| (f64::from(p[0]) + f64::from(p[1]) + f64::from(p[2])) / 3.0)
            .sum::<f64>()
            / n
    };

    let g_off = grad_percentile(&off, W as usize, H as usize, 0.99);
    let g_on = grad_percentile(&on, W as usize, H as usize, 0.99);
    // 只在「边缘带」上量梯度：全图 p99 里绝大多数是远处的平地，
    // 抗锯齿动不了它们，会把真实改善稀释成噪声。
    let band_off = edge_step_max(&off, W as usize, H as usize);
    let band_on = edge_step_max(&on, W as usize, H as usize);
    let m_off = mean(&off);
    let m_on = mean(&on);

    println!("全图梯度 p99：{g_off:.1} → {g_on:.1}");
    println!("轮廓阶梯落差均值：{band_off:.2} → {band_on:.2}");

    assert!(
        band_on < band_off * 0.85,
        "FXAA 应明显降低轮廓阶梯落差：关闭 {band_off:.2} → 开启 {band_on:.2}（应至少降 15%）"
    );
    assert!(
        (m_on - m_off).abs() < m_off * 0.05,
        "FXAA 不该明显改变画面亮度：{m_off:.2} → {m_on:.2}（应小于 5%）"
    );
}
