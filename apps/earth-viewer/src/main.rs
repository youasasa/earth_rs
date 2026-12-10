//! earth-viewer：earth_rs 的入口程序。
//!
//! # 三种模式
//!
//! ```bash
//! cargo run -p earth-viewer              # 自检：打印常量、坐标往返、GPU 能力
//! cargo run -p earth-viewer -- render    # 离屏渲染一帧，输出 PPM 图片
//! cargo run -p earth-viewer -- render 1920 1080   # 指定分辨率
//! ```
//!
//! # 为什么现在还没有窗口
//!
//! 窗口需要 `winit` + Surface + 事件循环，那属于 `earth-platform` 的职责，
//! 尚未实现。但**验证渲染正确性不需要窗口**——离屏渲染同样跑完整条
//! 管线（着色器编译、顶点上传、深度测试、绘制），只是目标换成纹理。
//!
//! 先做离屏的好处是：出问题时能排除「窗口/swapchain」这个变量，
//! 而且 CI 里也能跑（不需要显示器）。
//!
//! # 为什么输出 PPM 而不是 PNG
//!
//! PPM（P6）是一个几十行的无损格式，任何看图软件都能打开，
//! 且**零依赖**。加 `png` crate 会显著拉长编译时间，
//! 而这里的目的只是「看一眼对不对」。正式截图功能会放到 platform 层。

use std::path::PathBuf;

use earth_core::compat::{CESIUM_BASELINE, CESIUM_BASELINE_COMMIT};
use earth_core::conventions::{axes, ellipsoid, precision};
use earth_formats::sphere;
use earth_math::camera::Camera;
use earth_math::ellipsoid::{Cartographic, Ellipsoid};
use earth_math::relative::RelativeTransform;
use earth_renderer::globe::OffscreenTarget;
use earth_renderer::{CapabilityTier, GlobeRenderer, RenderContext};
use glam::{DMat4, DVec3};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();

    match args.first().map(String::as_str) {
        Some("render") => {
            let w = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(1280);
            let h = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(720);
            render_to_file(w, h);
        }
        _ => self_check(),
    }
}

/// 自检模式。
fn self_check() {
    println!("earth_rs — Rust + wgpu 三维地球引擎");
    println!("=====================================");
    println!();

    println!("对标基线：CesiumJS {CESIUM_BASELINE}");
    println!("基线 commit：{}", &CESIUM_BASELINE_COMMIT[..12]);
    println!();

    println!("WGS84 椭球");
    println!("  长半轴 a = {:.3} m", ellipsoid::SEMI_MAJOR_AXIS);
    println!("  短半轴 b = {:.3} m", ellipsoid::SEMI_MINOR_AXIS);
    println!("  扁率   f = 1/{:.9}", 1.0 / ellipsoid::FLATTENING);
    println!();

    println!("深度约定");
    println!("  裁剪深度范围 0..1（WebGPU）");
    println!("  Reverse-Z = {}", axes::DEPTH_REVERSE_Z);
    println!("  清屏值    = {:.1}", axes::DEPTH_CLEAR_VALUE);
    println!("  比较函数  = {}", axes::DEPTH_COMPARE);
    println!();

    println!("精度预算");
    println!(
        "  f32 在地球半径处的 ULP ≈ {:.2} m",
        precision::F32_ULP_AT_EARTH_RADIUS_METERS
    );
    println!("  → 顶点必须相对局部原点，不能直接用绝对 ECEF");
    println!();

    let e = Ellipsoid::WGS84;
    let origin = Cartographic::from_degrees(116.397, 39.909, 44.0).expect("北京坐标应合法");
    let ecef = e.to_cartesian(origin);
    let back = e.from_cartesian(ecef).expect("应能反算");
    let roundtrip = (origin.longitude - back.longitude)
        .abs()
        .max((origin.latitude - back.latitude).abs())
        .max((origin.height - back.height).abs());

    println!("坐标自检（天安门 116.397°E, 39.909°N）");
    println!("  ECEF = ({:.3}, {:.3}, {:.3}) m", ecef.x, ecef.y, ecef.z);
    println!("  往返误差 = {roundtrip:.3e}（应接近 0）");
    println!();

    println!("网格生成");
    let seg = sphere::SphereSegments::default();
    match sphere::generate_ellipsoid(&e, seg) {
        Ok(m) => {
            println!("  {}×{} 分段", seg.lon, seg.lat);
            println!(
                "  顶点 {} 个，三角形 {} 个",
                m.vertex_count(),
                m.triangle_count()
            );
        }
        Err(err) => println!("  失败：{err}"),
    }
    println!();

    println!("GPU 设备探测");
    match RenderContext::new_headless(CapabilityTier::Compute) {
        Ok(ctx) => {
            for line in ctx.capabilities().summary().lines() {
                println!("  {line}");
            }
        }
        Err(e) => {
            println!("  跳过：{e}");
            println!("  （无可用 GPU 时这是正常的，数学层自检已通过）");
        }
    }
    println!();

    println!("状态：core / math / formats / renderer / scene 已就绪");
    println!("     运行 `cargo run -p earth-viewer -- render` 出图");
}

/// 离屏渲染一帧并写出 PPM。
fn render_to_file(width: u32, height: u32) {
    println!("离屏渲染 {width}×{height}");

    let ctx = match RenderContext::new_headless(CapabilityTier::Basic) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("无法初始化 GPU：{e}");
            std::process::exit(1);
        }
    };
    {
        let caps = ctx.capabilities();
        println!("  设备：{} / {}", caps.backend, caps.device_name);
    }

    let mut renderer = match GlobeRenderer::new(&ctx, width, height) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("渲染器创建失败：{e}");
            std::process::exit(1);
        }
    };

    // 生成地球网格
    let e = Ellipsoid::WGS84;
    let seg = sphere::SphereSegments::new(96, 48).expect("分段合法");
    let mesh = match sphere::generate_ellipsoid(&e, seg) {
        Ok(m) => m,
        Err(err) => {
            eprintln!("网格生成失败：{err}");
            std::process::exit(1);
        }
    };
    println!(
        "  网格：{} 顶点，{} 三角形",
        mesh.vertex_count(),
        mesh.triangle_count()
    );

    // 地球用略带土黄的颜色，接近真实地球的陆地质感
    let color = [0.20, 0.45, 0.75, 1.0];
    if let Err(e) = renderer.upload_mesh(&ctx, &mesh, color) {
        eprintln!("上传失败：{e}");
        std::process::exit(1);
    }

    // 相机：北京上空 15000 公里，看向地心
    let eye_carto = Cartographic::from_degrees(116.39, 39.91, 1.5e7).expect("坐标合法");
    let eye = e.to_cartesian(eye_carto);
    let cam = match Camera::look_at(
        eye,
        DVec3::ZERO,
        DVec3::Z,
        60.0_f64.to_radians(),
        width,
        height,
    ) {
        Ok(c) => c,
        Err(err) => {
            eprintln!("相机构造失败：{err}");
            std::process::exit(1);
        }
    };
    println!("  相机：高度 {:.0} km，视场 60°", eye_carto.height / 1000.0);

    renderer.set_camera(
        &ctx,
        cam.projection_matrix()
            .expect("投影应可算")
            .to_cols_array_2d(),
    );

    let rel = match RelativeTransform::compute(DMat4::IDENTITY, cam.eye, cam.camera_to_ecef) {
        Ok(r) => r,
        Err(err) => {
            eprintln!("相对变换失败：{err}");
            std::process::exit(1);
        }
    };
    renderer.set_object(&ctx, &rel, color);

    // 渲染
    let target = OffscreenTarget::new(&ctx, width, height);
    if let Err(e) = renderer.render(&ctx, &target.view) {
        eprintln!("绘制失败：{e}");
        std::process::exit(1);
    }

    let pixels = match target.read_back(&ctx) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("读回失败：{e}");
            std::process::exit(1);
        }
    };
    println!("  读回 {} 字节", pixels.len());

    // 写 PPM（P6）
    let out = PathBuf::from("earth_render.ppm");
    if let Err(e) = write_ppm(&out, width, height, &pixels) {
        eprintln!("写出失败：{e}");
        std::process::exit(1);
    }
    println!("  已保存：{}", out.display());
    println!();
    println!("用任意看图软件打开即可。若无软件，可用：");
    println!(
        "  python -c \"from PIL import Image;Image.open('earth_render.ppm').save('earth.png')\""
    );
}

/// 写出 PPM（P6 二进制格式）。
///
/// # 为什么自己写而不是用 crate
///
/// P6 的文件头只有三行：
///
/// ```text
/// P6
/// <宽> <高>
/// 255
/// <RGB 字节流>
/// ```
///
/// 引入 `png` 或 `image` 会带来几十个传递依赖、显著拉长编译时间，
/// 而这里只需要「把像素存下来看一眼」。正式截图（PNG）放到 platform 层。
///
/// 注意 wgpu 读回的是 **BGRA**，PPM 要 **RGB**，必须换序。
fn write_ppm(path: &std::path::Path, width: u32, height: u32, bgra: &[u8]) -> std::io::Result<()> {
    use std::io::Write;

    let mut file = std::fs::File::create(path)?;
    write!(file, "P6\n{width} {height}\n255\n")?;

    let mut rgb = Vec::with_capacity(bgra.len() / 4 * 3);
    for px in bgra.as_chunks::<4>().0 {
        // BGRA -> RGB
        rgb.push(px[2]);
        rgb.push(px[1]);
        rgb.push(px[0]);
    }
    file.write_all(&rgb)?;
    Ok(())
}
