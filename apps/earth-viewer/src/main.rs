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

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use earth_core::compat::{CESIUM_BASELINE, CESIUM_BASELINE_COMMIT};
use earth_core::conventions::{axes, ellipsoid, precision};
use earth_engine::{
    Engine, EngineConfig, FrameState, ProceduralTerrainProvider, RenderSession, TerrainProvider,
    extent_from_rect, geographic_rect,
};
use earth_formats::{sphere, terrain::Heightmap};
use earth_math::ellipsoid::{Cartographic, Ellipsoid};
use earth_platform::{DiskMosaicTileSource, DiskTileCache, Platform, WindowConfig};
use earth_renderer::{CapabilityTier, RenderContext};
use earth_streaming::{TilingScheme, arcgis_world_imagery, tile_at};

/// 在线影像资源路径（由 `tools/fetch_imagery.py` 从 Esri World Imagery 获取）。
const IMAGERY_FILE: &str = "assets/earth_equirect.ppm";
/// 按瓦片在线影像的磁盘缓存根目录。
const TILE_CACHE_DIR: &str = "assets/tiles";
/// 批量抓取脚本与临时 spec 文件。
#[cfg(not(target_arch = "wasm32"))]
const FETCH_SCRIPT: &str = "tools/fetch_tiles.py";
const FETCH_SPEC: &str = "assets/tiles/_fetch.tsv";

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
        Some("pick") => {
            let w = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(1280);
            let h = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(720);
            let x = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(w / 2);
            let y = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(h / 2);
            run_pick(x, y, w, h)?;
        }
        Some("bench") => {
            let n = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(60);
            let w = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(800);
            let h = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(600);
            run_bench(n, w, h)?;
        }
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
    println!("  cargo run -p earth-viewer -- pick [X] [Y] [W] [H] 拾取像素 → 瓦片 ID + 经纬度");
    println!("  cargo run -p earth-viewer -- bench [N] [W] [H]    性能基准（LOD vs 单网格 A/B）");
    println!("  cargo run -p earth-viewer -- help                 本帮助");
    println!();
    println!("环境变量：");
    println!("  EARTH_NO_LOD=1     关闭分块 LOD（单网格基线）");
    println!("  EARTH_NO_ATLAS=1   关闭按瓦片图集（共享整幅贴图）");
    println!("  EARTH_ONLINE=1     接入按瓦片在线影像（Esri World Imagery）");
    println!("  EARTH_TERRAIN=1    启用单张全局程序化高程图（分块 LOD 下生效）");
    println!("  EARTH_TERRAIN_PROVIDER=1  启用逐瓦片 TerrainProvider（裙边/上采样/水印）");
    println!("  EARTH_ZOOM=0.3     出图前按倍率拉近视角（<1 拉近，用于近景检查）");
    println!();
    println!("可选：python tools/fetch_imagery.py 从在线 GIS 获取真实卫星影像，");
    println!("      生成 {IMAGERY_FILE}；文件不存在时自动回退程序化离线底图。");
    println!();
    println!("按瓦片在线影像：EARTH_ONLINE=1 cargo run -p earth-viewer -- render 1200 800");
    println!("      首次会调 tools/fetch_tiles.py 批量下载 Mercator 瓦片到 {TILE_CACHE_DIR}，");
    println!("      经重投影写入图集 slot；之后 window / bench 直接命中缓存，可离线运行。");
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

/// A/B 开关：`EARTH_NO_LOD=1` 时走单网格基线。
///
/// 只用于出图对比与性能基线，不改变默认行为。放在 viewer 而不是
/// 引擎配置里，是为了让「同一份代码、同一台机器」的对比不需要改代码。
fn apply_env_overrides(config: EngineConfig) -> EngineConfig {
    let mut out = config;
    if std::env::var_os("EARTH_NO_LOD").is_some() {
        println!("  分块 LOD：已关闭（单网格基线模式）");
        out = out.without_tile_lod();
    }
    if std::env::var_os("EARTH_NO_ATLAS").is_some() {
        println!("  按瓦片影像图集：已关闭（共享整幅贴图基线模式）");
        let mut lod = out.tile_lod;
        lod.atlas = None;
        out.tile_lod = lod;
    }
    if std::env::var_os("EARTH_TERRAIN").is_some() {
        // 程序化高程图：对标 Cesium HeightmapTerrainData 的量化高程语义，
        // 不依赖外部地形数据，A/B 出图可随时复现。
        const AMP: f64 = 8000.0;
        let hm = Heightmap::procedural(256, 128, AMP).expect("程序化高程图参数恒合法");
        let (lo, hi) = (hm.min_height(), hm.max_height());
        println!("  地形：程序化高程图 256×128，高程 [{lo:.0}, {hi:.0}] m");
        if !out.tile_lod.enabled {
            println!("        注意：EARTH_NO_LOD=1 时是单网格基线，地形不生效");
        }
        out = out.with_heightmap(Arc::new(hm));
    }
    if std::env::var_os("EARTH_TERRAIN_PROVIDER").is_some() {
        // 对标 Cesium TerrainProvider + HeightmapTerrainData：
        // 每个瓦片自己的高程图、childTileMask 上采样链、水印与裙边。
        // 与上面的全局高程图互斥（with_terrain_provider 会清掉它）。
        let p = ProceduralTerrainProvider::desktop();
        println!(
            "  地形：逐瓦片 provider（{}），每瓦片 {}×{} 格点，L{} 以上上采样，裙边 {:.0} m，水印 {}",
            p.name(),
            p.samples,
            p.samples,
            p.max_data_level,
            p.skirt_height,
            if p.has_water_mask() { "开" } else { "关" }
        );
        println!(
            "        几何误差 L0 = {:.0} m（Cesium getEstimatedLevelZeroGeometricErrorForAHeightmap 口径）",
            p.level_maximum_geometric_error(0)
        );
        if !out.tile_lod.enabled {
            println!("        注意：EARTH_NO_LOD=1 时是单网格基线，逐瓦片地形不生效");
        }
        out = out.with_terrain_provider(Arc::new(p));
    }
    out
}

/// `EARTH_ONLINE=1` 时构造按瓦片的 Esri World Imagery 数据源。
///
/// 数据源本身不发网络请求：它由 `DiskMosaicTileSource` 读磁盘缓存、
/// 拼 Mercator mosaic 并重投影成 Geographic 瓦片。批量下载由
/// [`prefetch_tiles`] 调 `tools/fetch_tiles.py` 完成。
fn online_source() -> Option<Arc<DiskMosaicTileSource>> {
    std::env::var_os("EARTH_ONLINE")?;
    println!("  在线瓦片：Esri World Imagery（Web Mercator → Geographic 重投影）");
    println!("            缓存目录 {TILE_CACHE_DIR}");
    Some(Arc::new(DiskMosaicTileSource::new(
        arcgis_world_imagery(),
        DiskTileCache::new(TILE_CACHE_DIR),
        128,
    )))
}

/// 把数据源注入引擎。未启用时构造过程与旧路径逐字相同。
fn build_engine(
    config: EngineConfig,
    source: &Option<Arc<DiskMosaicTileSource>>,
) -> Result<Engine, Box<dyn std::error::Error>> {
    let mut engine = Engine::new(config)?;
    if let Some(s) = source {
        engine = engine.with_tile_source(s.clone());
    }
    Ok(engine)
}

/// 按当前帧的可见瓦片批量预取缺失的 Mercator 瓦片。
///
/// 返回「需要下载」的张数（>0 表示缓存内容可能变了，调用方应
/// `invalidate_tile_imagery()` 让下一帧重新装配）。已缓存的会被跳过，
/// 所以第二次运行几乎是零请求。
fn prefetch_tiles(
    source: &DiskMosaicTileSource,
    frame: &FrameState,
) -> Result<usize, Box<dyn std::error::Error>> {
    let mut plan: Vec<(String, String)> = Vec::new();
    for &tile in &frame.visible_tiles {
        let extent = extent_from_rect(geographic_rect(tile)?)?;
        for (id, url) in source.missing_plan(tile, extent)? {
            plan.push((id.to_path(), url));
        }
    }
    plan.sort();
    plan.dedup();
    if plan.is_empty() {
        println!("  在线瓦片：全部命中磁盘缓存，无需下载");
        return Ok(0);
    }
    let spec = PathBuf::from(FETCH_SPEC);
    if let Some(parent) = spec.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let body = plan
        .iter()
        .map(|(p, u)| format!("{p}\t{u}"))
        .collect::<Vec<_>>()
        .join("\n");
    std::fs::write(&spec, body)?;
    println!(
        "  在线瓦片：{} 张待下载（并发 6，单次 HTTP 超时 12s）",
        plan.len()
    );
    run_fetch_script(&spec, TILE_CACHE_DIR)?;
    Ok(plan.len())
}

/// 启动 Python 批量抓取脚本（仅原生目标）。
#[cfg(not(target_arch = "wasm32"))]
fn run_fetch_script(spec: &Path, root: &str) -> Result<(), Box<dyn std::error::Error>> {
    let script = PathBuf::from(FETCH_SCRIPT);
    if !script.is_file() {
        return Err(format!("抓取脚本不存在：{}", script.display()).into());
    }
    let script_s = script.to_string_lossy().to_string();
    let spec_s = spec.to_string_lossy().to_string();
    let mut last_launch_error = String::new();
    // Windows 上解释器可能是 `python` / `py -3` / `python3`，逐个尝试启动。
    for (prog, prefix) in [
        ("python", Vec::<&str>::new()),
        ("py", vec!["-3"]),
        ("python3", Vec::<&str>::new()),
    ] {
        let mut cmd = std::process::Command::new(prog);
        cmd.args(prefix.iter().copied());
        cmd.args([script_s.as_str(), spec_s.as_str(), root, "12"]);
        match cmd.status() {
            Ok(status) if status.success() => return Ok(()),
            Ok(status) => return Err(format!("抓取脚本失败：{prog} 退出码 {status}").into()),
            Err(e) => last_launch_error = format!("{prog} 启动失败：{e}"),
        }
    }
    Err(format!("无法启动 Python 抓取脚本：{last_launch_error}").into())
}

/// wasm 目标没有子进程，明确报错而不是静默跳过在线影像。
#[cfg(target_arch = "wasm32")]
fn run_fetch_script(_spec: &Path, _root: &str) -> Result<(), Box<dyn std::error::Error>> {
    Err("wasm 目标不能启动子进程抓取瓦片；请在桌面端运行或预置磁盘缓存".into())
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
    println!("  cargo run -p earth-viewer -- bench      同机 A/B 性能基准");
}

/// 同机同口径性能基准：分块 LOD vs 单网格基线。
///
/// 分两段计时，因为它们对应完全不同的瓶颈：
///
/// - `CPU` = `Engine::update`：四叉树 LOD、地平线/视锥剔除、瓦片网格生成、
///   场景剔除、命令录制、流式调度。纯 CPU，与显卡无关。
/// - `渲染 + 读回` = `render_offscreen`：GPU 提交 + 同步等待 + 像素读回。
///   **包含读回开销**（约几 MB 的 PCIe 拷贝），所以不是纯粹的 GPU 时间，
///   这一点在与 Cesium 比对时必须说清楚，不能拿它当帧率。
///
/// 两种模式在同一进程、同一设备、同一影像、同一视口下各跑相同的帧数，
/// 预热 3 帧排除首次着色器编译 / 网格生成的冷启动偏差。
fn run_bench(frames: usize, width: u32, height: u32) -> Result<(), Box<dyn std::error::Error>> {
    let frames = frames.max(1);
    println!();
    println!("性能基准：{frames} 帧 @ {width}×{height}（同机同口径 A/B）");
    println!("==================================================");
    let source = online_source();

    for (label, lod_enabled) in [("分块 LOD", true), ("单网格基线", false)] {
        let base = EngineConfig::desktop().with_segments(sphere::SphereSegments::new(96, 48)?)?;
        let base = with_imagery(base);
        let config = if lod_enabled {
            base
        } else {
            base.without_tile_lod()
        };
        let config = apply_env_overrides(config);
        let mut engine = build_engine(config, &source)?;
        let mut session = RenderSession::new(engine.config(), width, height)?;
        if let Some(src) = &source {
            let probe = engine.update(width, height)?;
            if prefetch_tiles(src, &probe)? > 0 {
                engine.invalidate_tile_imagery();
            }
        }
        session.upload(&engine)?;

        // 预热：排除首次管线编译与瓦片网格生成的冷启动开销。
        for _ in 0..3 {
            let f = engine.update(width, height)?;
            session.render_offscreen(&engine, &f)?;
        }

        let mut cpu_ms = 0.0f64;
        let mut draw_ms = 0.0f64;
        let mut last = None;
        for _ in 0..frames {
            let t0 = Instant::now();
            let f = engine.update(width, height)?;
            let t1 = Instant::now();
            session.render_offscreen(&engine, &f)?;
            let t2 = Instant::now();
            cpu_ms += t1.duration_since(t0).as_secs_f64() * 1000.0;
            draw_ms += t2.duration_since(t1).as_secs_f64() * 1000.0;
            last = Some(f);
        }
        let Some(f) = last else {
            return Ok(());
        };
        let n = frames as f64;
        println!();
        println!("  {label}");
        println!(
            "    CPU 装配（LOD/剔除/调度/网格生成）：{:>8.3} ms/帧",
            cpu_ms / n
        );
        println!(
            "    渲染 + 读回（含 GPU 同步）        ：{:>8.3} ms/帧",
            draw_ms / n
        );
        println!(
            "    合计                              ：{:>8.3} ms/帧",
            (cpu_ms + draw_ms) / n
        );
        println!(
            "    可见瓦片 {} | draw call {} | 三角形 {} | 最深 L{} | 缓存网格 {} | 末帧新生成 {} | 在线瓦片 {} | 脏区 {}",
            f.stats.visible_tiles,
            session.tile_count(),
            session.total_index_count() / 3,
            f.stats.lod_max_level,
            engine.tile_meshes().len(),
            f.stats.tiles_generated,
            f.stats.online_tiles_delivered,
            f.stats.dirty_atlas_regions,
        );
        println!(
            "    纹理上传策略：{}",
            if f.stats.dirty_atlas_regions > 0 {
                "按脏 slot 增量 write_texture"
            } else {
                "静态帧零上传（或全量基线）"
            }
        );
        if let Some((lo, hi)) = engine.terrain_range() {
            println!("    地形：全局程序化高程 [{lo:.0}, {hi:.0}] m（沿椭球法线位移）");
        }
        // 单网格基线没有瓦片网格，provider 实际不生效；只在 LOD 分支打印，
        // 避免「配置里带着 provider」被误读为「基线也开了地形」。
        if lod_enabled && let Some(p) = &engine.config().terrain_provider {
            println!(
                "    地形：逐瓦片 provider {} | 裙边 {:.0} m | 几何误差 L0 {:.0} m | 水印 {}",
                p.name(),
                p.skirt_height(),
                p.level_maximum_geometric_error(0),
                if p.has_water_mask() { "开" } else { "关" }
            );
        }
    }

    println!();
    println!("口径：同一进程 / 同一 GPU / 同一影像 / 同一视口；预热 3 帧。");
    println!("      「渲染 + 读回」含像素拷贝与同步等待，不是纯 GPU 执行时间。");
    println!();
    println!("与 CesiumJS 1.146 的参数对照（同为四叉树 LOD）：");
    println!("  参数                          Cesium Globe / 3D Tiles      earth_rs");
    println!("  maximumScreenSpaceError       Globe=2 / 3DTileset=16       16（对齐 3DTileset）");
    println!("  瓦片缓存                      Globe.tileCacheSize=100       网格缓存上限 1024");
    println!("  缓存字节                      3DTileset.cacheBytes=512 MiB   cache_bytes=256 MiB");
    println!("  loadingDescendantLimit        Globe=20                      无（单帧同步遍历）");
    println!("  预加载                        preloadAncestors=true          min_level 保底");
    println!(
        "  childTileMask                 HeightmapTerrainData=15       独立层 15 / 以上 0（上采样）"
    );
    println!(
        "  skirtHeight                   createMesh 生成裙边             provider.skirt_height=1000 m"
    );
    println!(
        "  跨语言绝对帧时间不可直接比较，可比的是「瓦片数 / draw call / 几何量」随距离的变化趋势。"
    );
    Ok(())
}

/// 离屏渲染一帧并写出 PPM。走与窗口模式完全相同的 Engine → RenderSession 链路。
fn render_to_file(
    width: u32,
    height: u32,
    view: Option<(f64, f64)>,
) -> Result<(), Box<dyn std::error::Error>> {
    let config = EngineConfig::desktop().with_segments(sphere::SphereSegments::new(96, 48)?)?;
    println!("离屏渲染 {width}×{height}");
    let config = apply_env_overrides(with_imagery(config));
    let source = online_source();
    let mut engine = build_engine(config, &source)?;
    if let Some((lon, lat)) = view {
        engine.camera_mut().set_center_degrees(lon, lat)?;
        println!("  视角中心：{lon:.2}°, {lat:.2}°");
    }
    if let Some(factor) = std::env::var("EARTH_ZOOM")
        .ok()
        .and_then(|s| s.parse::<f64>().ok())
    {
        engine.camera_mut().zoom(factor);
        println!(
            "  拉近倍率：{factor}（相机距离 {:.3e} m）",
            engine.camera().range
        );
    }
    let mut session = RenderSession::new(engine.config(), width, height)?;

    for line in session.ctx().capabilities().summary().lines() {
        println!("  {line}");
    }

    session.upload(&engine)?;
    if let Some(src) = &source {
        // 先跑一帧拿到可见集，据此批量预取缺失的 Mercator 瓦片。
        let probe = engine.update(width, height)?;
        if prefetch_tiles(src, &probe)? > 0 {
            engine.invalidate_tile_imagery();
            println!("  在线瓦片：已触发下一帧重新装配");
        }
        // 渐次装配：`max_in_flight=6`，一帧只完成 6 个请求，需要几帧
        // 才能把 19 个可见瓦片全部换成在线影像。这些帧**不渲染**，
        // 正好走 `atlas_dirty_since` 的跨帧合并路径；最终帧一次上传。
        for _ in 0..8 {
            engine.update(width, height)?;
        }
        println!(
            "  在线瓦片：已装配 {} 个可见瓦片（渐次加载完成）",
            engine.delivered_tile_count()
        );
    }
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

/// 拾取一个像素，打印 GPU 命中的瓦片与射线求交得到的经纬度。
///
/// 对标 Cesium `Scene.pick` + `Camera.pickEllipsoid` 的组合：
/// 1×1 R32Uint ID pass 回答「点中了谁」，解析椭球射线回答「点在哪」。
fn run_pick(x: u32, y: u32, width: u32, height: u32) -> Result<(), Box<dyn std::error::Error>> {
    let config = EngineConfig::desktop().with_segments(sphere::SphereSegments::new(96, 48)?)?;
    println!("拾取像素 ({x}, {y})，视口 {width}×{height}");
    let config = apply_env_overrides(with_imagery(config));
    let source = online_source();
    let mut engine = build_engine(config, &source)?;
    if let Some(factor) = std::env::var("EARTH_ZOOM")
        .ok()
        .and_then(|s| s.parse::<f64>().ok())
    {
        engine.camera_mut().zoom(factor);
        println!("  拉近倍率：{factor}");
    }
    let mut session = RenderSession::new(engine.config(), width, height)?;
    for line in session.ctx().capabilities().summary().lines() {
        println!("  {line}");
    }
    session.upload(&engine)?;
    if let Some(src) = &source {
        let probe = engine.update(width, height)?;
        prefetch_tiles(src, &probe)?;
        for _ in 0..8 {
            engine.update(width, height)?;
        }
    }
    let frame = engine.update(width, height)?;
    println!("  {}", frame.summary());

    let t0 = std::time::Instant::now();
    let result = session.pick(&engine, &frame, x, y)?;
    println!(
        "  拾取耗时：{:.3} ms（1×1 R32Uint + 4 字节读回，含同步等待）",
        t0.elapsed().as_secs_f64() * 1000.0
    );

    match result {
        Some(hit) => {
            println!("  拾取结果：{}", hit.summary());
            if let Some(p) = hit.effective_position() {
                let which = if hit.terrain_position.is_some() {
                    "地形交点 / Globe.pick"
                } else {
                    "椭球交点 / pickEllipsoid"
                };
                println!("  ECEF（{which}）：({:.3}, {:.3}, {:.3}) m", p.x, p.y, p.z);
            }
            if let Some(h) = hit.terrain_height_m() {
                println!("  地形高程：{h:.1} m（射线与命中瓦片网格求交；椭球通道恒为 0）");
            }
        }
        None => println!("  拾取结果：未命中（背景 / 屏幕外）"),
    }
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
    let engine_config = apply_env_overrides(with_imagery(EngineConfig::desktop()));
    let source = online_source();
    if let Some(src) = &source {
        // 预取默认视角需要的瓦片，窗口起来后首帧就能看到在线影像。
        // 相机转动后新进入视野的瓦片若没缓存，会保留离线裁切的占位，
        // 与 Cesium「未到达的瓦片用地表兜底」一致。
        let mut probe = build_engine(engine_config.clone(), &Some(Arc::clone(src)))?;
        let frame = probe.update(1280, 720)?;
        prefetch_tiles(src, &frame)?;
    }
    let dyn_source: Option<Arc<dyn earth_engine::TileDataSource>> =
        source.map(|s| s as Arc<dyn earth_engine::TileDataSource>);
    earth_platform::run_window(WindowConfig::desktop(), engine_config, dyn_source)?;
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
