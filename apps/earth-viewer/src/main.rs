//! earth-viewer：earth_rs 的入口程序。
//!
//! # 四种模式
//!
//! ```bash
//! cargo run -p earth-viewer                       # 自检（无 GPU 也能跑）
//! cargo run -p earth-viewer -- render            # 离屏渲染一帧 → earth_render.ppm
//! cargo run -p earth-viewer -- render 1920 1080  # 指定分辨率
//! cargo run -p earth-viewer -- window            # 原生窗口：拖拽 / 滚轮 / Esc
//! cargo run -p earth-viewer -- help              # 帮助
//! ```
//!
//! # 为什么三种渲染入口共用同一条链路
//!
//! 离屏渲染与窗口渲染都走 [`Engine::update`] → [`FrameState`] →
//! [`RenderSession`]。窗口只是把 Surface 的 `TextureView` 传进来，
//! 深度、相机相对变换、命令图完全一致。
//! 所以「离屏出图正确」就等价于「窗口出图正确」，
//! CI 里能验证的东西和用户屏幕上看到的东西不会分化。
//!
//! # 为什么输出 PPM 而不是 PNG
//!
//! PPM（P6）是一个几十行的无损格式，零额外依赖。
//! 加 `png` / `image` 会拉长编译时间，而这里的目的只是「看一眼对不对」。

use std::path::PathBuf;

use earth_core::compat::{CESIUM_BASELINE, CESIUM_BASELINE_COMMIT};
use earth_core::conventions::{axes, ellipsoid, precision};
use earth_engine::{Engine, EngineConfig, RenderSession};
use earth_formats::sphere;
use earth_math::ellipsoid::{Cartographic, Ellipsoid};
use earth_platform::{Platform, WindowConfig};
use earth_renderer::{CapabilityTier, RenderContext};
use earth_streaming::{TilingScheme, tile_at};

/// 在线影像资源路径（由 `tools/fetch_imagery.py` 从 Esri World Imagery 获取）。
const IMAGERY_FILE: &str = "assets/earth_equirect.ppm";

fn main() {
    if let Err(e) = dispatch() {
        eprintln!("earth-viewer: {e}");
        std::process::exit(1);
    }
}

fn dispatch() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("render") => {
            let w = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(1280);
            let h = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(720);
            // 可选的第 3、4 个参数：视线中心经纬度（度）。
            // 用于验证「旋转地球」是否真的看到不同大陆，而不必开窗口拖拽。
            let view = match (args.get(3), args.get(4)) {
                (Some(lon), Some(lat)) => match (lon.parse::<f64>(), lat.parse::<f64>()) {
                    (Ok(lon), Ok(lat)) => Some((lon, lat)),
                    _ => None,
                },
                _ => None,
            };
            render_to_file(w, h, view)?;
        }
        Some("window") => run_window_mode()?,
        Some("help") | Some("--help") | Some("-h") => print_usage(),
        Some(other) => {
            print_usage();
            return Err(format!("未知命令：{other}").into());
        }
        None => self_check(),
    }
    Ok(())
}

fn print_usage() {
    println!("earth_rs — Rust + wgpu 三维地球引擎");
    println!();
    println!("用法：");
    println!("  cargo run -p earth-viewer                       自检（常量、坐标、装配链路）");
    println!(
        "  cargo run -p earth-viewer -- render [W] [H] [lon] [lat]   离屏渲染 → earth_render.ppm"
    );
    println!("  cargo run -p earth-viewer -- window              原生窗口（拖拽/滚轮/Esc）");
    println!("  cargo run -p earth-viewer -- help                 本帮助");
    println!();
    println!("可选：python tools/fetch_imagery.py 从在线 GIS 获取真实卫星影像，");
    println!("      生成 {IMAGERY_FILE}；文件不存在时自动回退程序化离线底图。");
}

/// 探测在线影像资源。文件不存在时返回 `None`，引擎会自动回退。
fn online_imagery() -> Option<PathBuf> {
    let path = PathBuf::from(IMAGERY_FILE);
    path.is_file().then_some(path)
}

/// 把影像配置挂到引擎配置上，并打印当前使用的数据源。
fn with_imagery(config: EngineConfig) -> EngineConfig {
    match online_imagery() {
        Some(path) => {
            println!(
                "  影像：{}（Esri World Imagery / 在线 GIS 数据）",
                path.display()
            );
            config.with_imagery_path(path)
        }
        None => {
            println!("  影像：程序化离线底图");
            println!("       运行 `python tools/fetch_imagery.py` 可获取真实卫星影像");
            config
        }
    }
}

/// 自检模式：不需要 GPU，也不需要窗口。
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

    println!("瓦片坐标自检");
    if let Ok(t) = tile_at(
        TilingScheme::WebMercator,
        origin.longitude,
        origin.latitude,
        3,
    ) {
        println!("  北京所在瓦片：{}", t.to_path());
        if let Ok(xyz_y) = t.xyz_y() {
            println!("  XYZ 服务行号（y=0 在北）：{xyz_y}");
        }
    }
    println!();

    println!("影像数据源");
    match online_imagery() {
        Some(p) => println!("  在线 GIS 影像：{}（已就绪）", p.display()),
        None => println!("  未找到 {IMAGERY_FILE}，将回退程序化离线底图"),
    }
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

    println!("引擎装配自检（纯 CPU，无需 GPU）");
    match Engine::with_defaults() {
        Ok(mut engine) => match engine.update(1280, 720) {
            Ok(frame) => println!("  {}", frame.summary()),
            Err(err) => println!("  失败：{err}"),
        },
        Err(err) => println!("  失败：{err}"),
    }
    println!();

    println!("平台");
    let platform = Platform::current();
    println!(
        "  当前：{} / 原生窗口：{}",
        platform.kind().label(),
        if platform.supports_native_window() {
            "支持"
        } else {
            "不支持"
        }
    );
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
            println!("  （无可用 GPU 时这是正常的，以上 CPU 自检已通过）");
        }
    }
    println!();

    println!("下一步：");
    println!("  cargo run -p earth-viewer -- render     离屏出图");
    println!("  cargo run -p earth-viewer -- window     打开交互窗口");
}

/// 离屏渲染一帧并写出 PPM。走与窗口模式完全相同的 Engine → RenderSession 链路。
fn render_to_file(
    width: u32,
    height: u32,
    view: Option<(f64, f64)>,
) -> Result<(), Box<dyn std::error::Error>> {
    let config = EngineConfig::desktop().with_segments(sphere::SphereSegments::new(96, 48)?)?;
    println!("离屏渲染 {width}×{height}");
    let config = with_imagery(config);
    let mut engine = Engine::new(config)?;
    if let Some((lon, lat)) = view {
        engine.camera_mut().set_center_degrees(lon, lat)?;
        println!("  视角中心：{lon:.2}°, {lat:.2}°");
    }
    let mut session = RenderSession::new(engine.config(), width, height)?;

    for line in session.ctx().capabilities().summary().lines() {
        println!("  {line}");
    }

    session.upload(&engine)?;
    let frame = engine.update(width, height)?;
    println!("  {}", frame.summary());

    let pixels = session.render_offscreen(&engine, &frame)?;
    println!("  读回 {} 字节（BGRA8 sRGB）", pixels.len());

    let out = PathBuf::from("earth_render.ppm");
    write_ppm(&out, width, height, &pixels)?;
    println!("  已保存：{}", out.display());
    println!();
    println!("用任意看图软件打开即可。若无软件，可用：");
    println!(
        "  python -c \"from PIL import Image;Image.open('earth_render.ppm').save('earth.png')\""
    );
    Ok(())
}

/// 打开原生交互窗口。
fn run_window_mode() -> Result<(), Box<dyn std::error::Error>> {
    let platform = Platform::current();
    if !platform.supports_native_window() {
        return Err(format!(
            "当前平台 {} 不支持原生窗口（Web/Android 后端尚未接入）",
            platform.kind().label()
        )
        .into());
    }
    println!("启动原生窗口：{}", WindowConfig::desktop().title);
    println!("  左键拖拽 = 旋转地球（改变视线中心，看到不同大陆）");
    println!("  右键拖拽 = 调整方位 / 俯仰，滚轮 = 缩放，Esc = 退出");
    let engine_config = with_imagery(EngineConfig::desktop());
    earth_platform::run_window(WindowConfig::desktop(), engine_config)?;
    Ok(())
}

/// 写出 PPM（P6 二进制格式）。
///
/// 注意 wgpu 读回的是 **BGRA**（且经过 sRGB 编码），
/// PPM 要 **RGB**，必须换序；`as_chunks::<4>()` 保证按像素遍历，
/// 长度不足 4 的尾部会被忽略（正常情况不会出现）。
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
