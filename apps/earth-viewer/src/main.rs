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
    Engine, EngineConfig, FrameState, OrbitCamera, ProceduralTerrainProvider, RenderSession,
    TerrainProvider, extent_from_rect, geographic_rect,
};
use earth_formats::{sphere, terrain::Heightmap};
use earth_math::camera::Camera;
use earth_math::ellipsoid::{Cartographic, Ellipsoid};
use earth_platform::{DiskMosaicTileSource, DiskTileCache, Platform, WindowConfig};
use earth_renderer::{CapabilityTier, RenderContext};
use earth_streaming::{TilingScheme, UrlTemplateImageryProvider, arcgis_world_imagery, tile_at};
use glam::DVec3;

/// 在线影像资源路径（由 `tools/fetch_imagery.py` 从 Esri World Imagery 获取）。
const IMAGERY_FILE: &str = "assets/earth_equirect.ppm";
/// 按瓦片在线影像的磁盘缓存根目录。
const TILE_CACHE_DIR: &str = "assets/tiles";
/// 批量抓取脚本与临时 spec 文件。
#[cfg(not(target_arch = "wasm32"))]
const FETCH_SCRIPT: &str = "tools/fetch_tiles.py";
const FETCH_SPEC: &str = "assets/tiles/_fetch.tsv";
/// 3D Tiles 演示用 tileset.json 路径（`--write-demo` 时生成）。
const TILESET_DEMO: &str = "assets/tileset_demo/tileset.json";

/// 桌面/服务器的命令行入口。
///
/// Android 下**不编译**：那里的入口是 `android_main`（见 `android.rs`），
/// 由 `android-activity` 在 Activity 创建时调用。两者同时存在会让 linker
/// 出现两个 `main` 符号。
#[cfg(not(target_os = "android"))]
/// `window --tiles <模板>` 传入的在线瓦片地址。
///
/// 用 `OnceLock` 而不是进程环境变量：见 `dispatch` 里 `window` 分支的
/// 说明（Windows shell 的 `&` 截断、`unsafe_code = deny`）。
static CLI_TILES: std::sync::OnceLock<String> = std::sync::OnceLock::new();

fn main() {
    if let Err(e) = dispatch() {
        eprintln!("earth-viewer: {e}");
        std::process::exit(1);
    }
}

#[cfg(not(target_os = "android"))]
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
        Some("decode-image") => {
            // 实测图片解码：给定文件路径，打印尺寸与像素统计。
            //
            // 存在的理由：在线影像瓦片是 JPEG，而单元测试只能用手写的小
            // JPEG（几百字节、系数全零）。真实瓦片的色度子采样、渐进式
            // 扫描、EXIF 段都是单元测试覆盖不到的，必须在命令行用真数据
            // 验一遍。
            let path = args.get(1).ok_or("用法：decode-image <文件>")?;
            let bytes = std::fs::read(path)?;
            let img = earth_formats::jpeg::decode_image(&bytes)?;
            let mut sum = [0u64; 3];
            let n = u64::from(img.width()) * u64::from(img.height());
            for px in img.as_slice().as_chunks::<4>().0 {
                sum[0] += u64::from(px[0]);
                sum[1] += u64::from(px[1]);
                sum[2] += u64::from(px[2]);
            }
            println!(
                "{}: {}×{}，均值 RGB = ({:.1}, {:.1}, {:.1})",
                path,
                img.width(),
                img.height(),
                sum[0] as f64 / n as f64,
                sum[1] as f64 / n as f64,
                sum[2] as f64 / n as f64
            );
        }
        Some("window") => {
            // `window [--tiles <模板>]`
            //
            // 有了它才能「开箱即用连在线瓦片」：
            //   earth-viewer window --tiles "https://webst01.is.autonavi.com/appmaptile?style=6&x={x}&y={y}&z={z}"
            //
            // # 为什么不走环境变量
            //
            // Windows 的 cmd 把模板里的 `&` 当命令分隔符
            // （`set URL=...&x={x}&y={y}` 会被截断），PowerShell 又有
            // `HTTPS_PROXY` / `https_proxy` 视作同一个键的老问题。
            // 命令行参数不经过 shell 解析，最稳。
            //
            // 用 `OnceLock` 而不是 `std::env::set_var`：后者在 Rust 2024
            // 是 `unsafe`（多线程下改环境不安全），而本项目
            // `unsafe_code = "deny"`。这里只读一次、之后不变，正合 OnceLock。
            if let Some(tpl) = args.iter().position(|a| a == "--tiles") {
                let Some(v) = args.get(tpl + 1) else {
                    return Err("用法：window --tiles <URL模板>".into());
                };
                let _ = CLI_TILES.set(v.clone());
            }
            run_window_mode()?
        }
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
        Some("tiles3d") => {
            let path = args.get(1).map(String::as_str).unwrap_or(TILESET_DEMO);
            let rebuild = args.iter().any(|a| a == "--write-demo");
            run_tiles3d(path, rebuild)?;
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
    println!(
        "  cargo run -p earth-viewer -- tiles3d [JSON]       3D Tiles 树遍历（缺省用内置演示 tileset）"
    );
    println!("  cargo run -p earth-viewer -- help                 本帮助");
    println!();
    println!("环境变量：");
    println!("  EARTH_NO_LOD=1     关闭分块 LOD（单网格基线）");
    println!("  EARTH_NO_ATLAS=1   关闭按瓦片图集（共享整幅贴图）");
    println!("  EARTH_ONLINE=1     接入按瓦片在线影像（Esri World Imagery）");
    println!(
        "  EARTH_HTTP_FETCH=1 Rust 原生异步下载瓦片（配合 EARTH_TILES_URL，支持 http 与 https）"
    );
    println!("  EARTH_TERRAIN=1    启用单张全局程序化高程图（分块 LOD 下生效）");
    println!("  EARTH_TERRAIN_PROVIDER=1  启用逐瓦片 TerrainProvider（裙边/上采样/水印）");
    println!("  EARTH_NO_WATER=1   关闭 provider 的 waterMask（水面着色 A/B 用）");
    println!("  EARTH_TILES3D=1    渲染 3D Tiles 演示内容（b3dm，北京上空一个立方体）");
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
        // EARTH_NO_WATER=1 关掉水印，用于水面着色的像素级 A/B。
        let water = std::env::var_os("EARTH_NO_WATER").is_none();
        let p = if water {
            ProceduralTerrainProvider::desktop()
        } else {
            ProceduralTerrainProvider::new(4, 32, 8000.0, 1.0, 1000.0, 1.0, false)
                .expect("关闭水印的默认参数必然合法")
        };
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

/// 构造**真正走网络**的瓦片源（`EARTH_HTTP_FETCH=1`）。
///
/// 与 `EARTH_ONLINE` 的区别：那条路径靠 Python 预取到磁盘、Rust 只读文件；
/// 这条是 Rust 自己发 HTTP 请求、后台线程池并发、主线程零阻塞。
///
/// 模板来自 `EARTH_TILES_URL`，**http 与 https 都支持**（`DefaultTransport`
/// 会按 scheme 自动选择是否走 TLS）。默认指向本地回环的 PPM 服务，
/// 方便离线验证整条链路。
///
/// `EARTH_IMAGERY_FORMAT` 可选 `ppm`（默认）/ `png`：决定下载回来的字节
/// 按哪种格式解码。真实的公共瓦片服务多为 PNG/JPEG，而本项目内置的
/// 解码器只覆盖 PPM 与 PNG。
fn http_tile_source()
-> Result<Option<Arc<dyn earth_engine::TileDataSource>>, Box<dyn std::error::Error>> {
    // 命令行 `--tiles` 优先于环境变量：前者不经过 shell 解析，可靠得多。
    let cli = CLI_TILES.get();
    if cli.is_none() && std::env::var_os("EARTH_HTTP_FETCH").is_none() {
        return Ok(None);
    }
    let template = cli
        .cloned()
        .or_else(|| std::env::var("EARTH_TILES_URL").ok())
        .unwrap_or_else(|| "http://127.0.0.1:8099/tiles/{z}/{x}/{y}.ppm".to_owned());
    // 不再拒绝 https：`DefaultTransport` 内部用 rustls 处理。
    let scheme = if template.starts_with("https://") {
        "HTTPS（rustls）"
    } else {
        "HTTP"
    };
    println!("  在线瓦片：Rust 原生 {scheme} 下载（{template}）");
    println!("            并发 {} / 超时 8 s / 队列 512", 20);
    let provider = UrlTemplateImageryProvider::new(&template, TilingScheme::WebMercator, 19, 256)?;
    let cfg = earth_platform::FetcherConfig {
        max_in_flight: 20,
        ..Default::default()
    };
    let src = earth_platform::tile_fetch::AsyncTileSource::new(
        provider,
        // 用 DefaultTransport 而不是 TcpHttpTransport：真实的在线影像
        // 服务（ArcGIS / Esri / 天地图…）几乎全是 https，纯 HTTP 传输器
        // 会在遇到 https URL 时返回 TlsUnsupported，等于在线功能不可用。
        Arc::new(earth_platform::DefaultTransport::new()),
        cfg,
    )?;
    Ok(Some(Arc::new(src)))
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
    if std::env::var_os("EARTH_TILES3D").is_some() {
        attach_demo_tiles3d(&mut engine)?;
    }
    // 原生 HTTP 下载源优先级高于磁盘源：两者都开时以网络为准。
    if let Some(src) = http_tile_source()? {
        engine = engine.with_tile_source(src);
    }
    // 真实 DEM **最后**挂：它在 `apply_env_overrides` 装好程序化 provider
    // 之后才执行，所以能正确顶替掉演示用的程序化高程。
    attach_dem(&mut engine)?;
    Ok(engine)
}

/// 从磁盘目录加载真实 DEM 瓦片（`EARTH_DEM_DIR`）。
///
/// 目录约定与 `tools/fetch_tiles.py` 一致：`<dir>/terrarium/{z}/{x}/{y}.png`。
/// 每张瓦片是 Terrarium 编码（AWS Terrain Tiles / Mapzen 的默认编码）。
///
/// # 为什么先读磁盘而不是直接下网络
///
/// 原生后端的自写 HTTP 客户端不支持 TLS，而公开 DEM 服务几乎都是 HTTPS。
/// 磁盘路径把「下载」与「解码/渲染」解耦：下载可以用 curl / 浏览器 /
/// Web 端 fetch，解码与渲染这段是纯 CPU、可离线验证的。
fn attach_dem(engine: &mut Engine) -> Result<(), Box<dyn std::error::Error>> {
    let Some(dir) = std::env::var_os("EARTH_DEM_DIR") else {
        return Ok(());
    };
    let root = PathBuf::from(dir);
    println!("  DEM：从 {} 读取 Terrarium 瓦片", root.display());

    // Terrarium 的垂直分辨率是 1/256 m，用 0.25 m 量化足以保住地形细节，
    // 同时 u16 量程覆盖 0…16383 m（足够珠峰）。
    let structure = earth_formats::terrain::HeightmapStructure::new(0.25, 0.0)?;
    let raster = earth_formats::terrain_rgb::TerrainRgbProvider::new(
        "file/{z}/{x}/{y}.png",
        14,
        256,
        structure,
    )?
    .with_name("terrarium-local");
    let provider = std::sync::Arc::new(earth_engine::dem_terrain::DemTerrainProvider::new(
        raster, 14, 1000.0, 1.0,
    ));

    let mut loaded = 0usize;
    let mut h_min = f64::INFINITY;
    let mut h_max = f64::NEG_INFINITY;
    for entry in walk_png(&root) {
        // 路径形如 .../<z>/<x>/<y>.png
        let Some(y) = entry
            .file_stem()
            .and_then(|s| s.to_str())
            .and_then(|s| s.parse::<u32>().ok())
        else {
            continue;
        };
        let Some(x) = entry
            .parent()
            .and_then(|p| p.file_name())
            .and_then(|s| s.to_str())
            .and_then(|s| s.parse::<u32>().ok())
        else {
            continue;
        };
        let Some(z) = entry
            .parent()
            .and_then(|p| p.parent())
            .and_then(|p| p.file_name())
            .and_then(|s| s.to_str())
            .and_then(|s| s.parse::<u32>().ok())
        else {
            continue;
        };

        let Ok(bytes) = std::fs::read(&entry) else {
            continue;
        };
        let Ok(img) = earth_formats::png::decode_png(&bytes) else {
            continue;
        };
        // 磁盘上是 Terrarium 编码：必须用 `decode_terrarium`，
        // 不能用 Terrain-RGB 的公式（两者差一个数量级）。
        let heights = earth_formats::terrain_rgb::decode_terrarium(&img);
        for &h in &heights {
            h_min = h_min.min(h);
            h_max = h_max.max(h);
        }
        // 磁盘上是 Web Mercator 的 z/x/y，本项目的四叉树是 Geographic。
        // 两者的 level 不能直接等同：Mercator 在纬度方向只有一半瓦片，
        // 且极区被截断。演示里取一个近似映射：
        //
        //   Geographic level = z，但 x 需要按经度重算、y 按纬度重算。
        //
        // 这里用「Mercator tile → 经纬度矩形 → Geographic tile」做精确映射，
        // 避免出现「数据摄入了但渲染时一块都对不上」这种看起来像 bug
        // 的现象（第一版就是直接把 z/x/y 当 Geographic 用，
        // 结果 A/B 差异为 0——数据在缓存里但没有任何一个可见瓦片命中）。
        let Ok(mercator_rect) =
            earth_streaming::TileId::new(TilingScheme::WebMercator, z, x, y).and_then(|t| t.rect())
        else {
            continue;
        };
        // Mercator → 经纬度（radians），再取该矩形中心所在的 Geographic 瓦片。
        let (lon, lat) = match mercator_to_lonlat(
            (x as f64 + 0.5) / 2f64.powi(z as i32),
            (y as f64 + 0.5) / 2f64.powi(z as i32),
        ) {
            Some(v) => v,
            None => continue,
        };
        let _ = mercator_rect;
        let geo = match geographic_tile_of(lon, lat, z) {
            Some((gx, gy)) => (z, gx, gy),
            None => continue,
        };
        let Ok(tile) = earth_streaming::TileId::new(TilingScheme::Geographic, geo.0, geo.1, geo.2)
        else {
            continue;
        };
        if provider
            .ingest_heights(&heights, img.width(), img.height(), tile)
            .is_ok()
        {
            loaded += 1;
        }
    }

    if loaded == 0 {
        println!("        未找到可解码的瓦片，地形保持程序化生成");
        return Ok(());
    }
    println!(
        "        已摄入 {loaded} 张瓦片，高程 [{h_min:.0}, {h_max:.0}] m（provider = {}）",
        provider_name(&provider)
    );
    // 直接替换 provider：`with_terrain_provider` 会清掉全局高程图与
    // 程序化 provider，这正是想要的——真实 DEM 优先级最高。
    // 注意必须在 `apply_env_overrides` 之后调用，否则会被
    // `EARTH_TERRAIN_PROVIDER` 装的程序化 provider 覆盖回去。
    engine.set_terrain_provider(provider);

    // 关键：把保底层级抬到与磁盘数据同层。
    //
    // LOD 默认 `min_level = 2`，全球视图只查询 L0/L2 的瓦片；
    // 而磁盘上的 Terrarium 是 z=6。层级不匹配时 provider 会被查询、
    // 但**一次都不会命中缓存**，画面与无地形完全一致
    // （第一版 A/B 差异 0.00 就是这个原因）。
    //
    // 抬到 6 之后全球视图就是 2^6×2^5 = 4096 个瓦片——远超 `max_tiles`，
    // 会被截断，但至少命中的那部分能真正显示出地形。真实部署应当
    // 按「相机距离 → 目标层级」动态调 min_level，这里只做演示。
    let mut lod = engine.config().tile_lod;
    lod.min_level = lod.min_level.max(6);
    lod.max_tiles = lod.max_tiles.max(512);
    engine.set_tile_lod(lod)?;
    Ok(())
}

/// Web Mercator 归一化坐标 `(u, v)` → 经纬度（弧度）。
///
/// Mercator 的 `v` 以 `[WEB_MERCATOR_MAX_LATITUDE, -WEB_MERCATOR_MAX_LATITUDE]`
/// 为范围，纬度用反双曲正切还原。超出范围返回 `None`（极区）。
fn mercator_to_lonlat(u: f64, v: f64) -> Option<(f64, f64)> {
    use std::f64::consts::PI;
    if !(0.0..=1.0).contains(&u) || !(0.0..=1.0).contains(&v) {
        return None;
    }
    let lon = (u * 2.0 - 1.0) * PI;
    // y 从北到南：v=0 → 北。
    let n = PI * (1.0 - 2.0 * v);
    let lat = n.sinh().atan();
    if !lat.is_finite() {
        return None;
    }
    Some((lon, lat))
}

/// 经纬度（弧度）与层级 → Geographic 剖分的 `(x, y)`。
///
/// Geographic level L 是 `2L × L` 个瓦片（经度 2L 列、纬度 L 行），
/// `y` 从南向北。
fn geographic_tile_of(lon: f64, lat: f64, level: u32) -> Option<(u32, u32)> {
    use std::f64::consts::PI;
    if level > 24 {
        return None;
    }
    let cols = 2u32 << level; // 2^(level+1)
    let rows = 1u32 << level; // 2^level
    let u = (lon + PI) / (2.0 * PI);
    let v = (lat + PI / 2.0) / PI; // 0 = 南
    if !(0.0..=1.0).contains(&u) || !(0.0..=1.0).contains(&v) {
        return None;
    }
    let x = (u * f64::from(cols)).floor() as u32;
    let y = (v * f64::from(rows)).floor() as u32;
    Some((x.min(cols - 1), y.min(rows - 1)))
}

/// 取 provider 名称（`TerrainProvider::name` 需要 trait 在作用域里）。
fn provider_name(p: &std::sync::Arc<earth_engine::dem_terrain::DemTerrainProvider>) -> String {
    use earth_engine::terrain::TerrainProvider as _;
    p.name().to_owned()
}

/// 递归列出目录下所有 `.png`。
fn walk_png(root: &std::path::Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in rd.flatten() {
            let p = entry.path();
            if p.is_dir() {
                stack.push(p);
            } else if p.extension().is_some_and(|e| e == "png") {
                out.push(p);
            }
        }
    }
    out.sort();
    out
}

/// 给引擎挂一个内置的 3D Tiles 演示：北京上空的一栋「楼」，由 b3dm 提供。
///
/// 与 `tiles3d` 子命令的区别：那个子命令只跑**遍历**并打印统计；
/// 这里把 b3dm 真正解成几何并渲染出来，用来验证「选中的 tile 真的画了」。
fn attach_demo_tiles3d(engine: &mut Engine) -> Result<(), Box<dyn std::error::Error>> {
    let e = Ellipsoid::WGS84;
    // 北京上空 500 km 处放一个 3000 km 的立方体：
    // 20000 km 的全球视图下约 100 px，足够一眼看见。
    let center = e.to_cartesian(Cartographic::from_degrees(116.4, 39.9, 5.0e5)?);
    let size = 3.0e6_f32;
    let h = size * 0.5;
    // 每个面给 (法线, 世界轴 u, 世界轴 v)，且 **u × v == 法线**。
    // 绕序必须满足这一点，否则面法线朝内：glTF 没有 NORMAL 时由几何算
    // 法线，内法线会让整个立方体在光照下变成纯黑球（不报错，
    // 只有像素测试或肉眼能发现）。
    let faces = [
        ([1.0f32, 0.0, 0.0], [0.0f32, 1.0, 0.0], [0.0f32, 0.0, -1.0]),
        ([-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
        ([0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]),
        ([0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
        ([0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
        ([0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]),
    ];
    let mut pos: Vec<f32> = Vec::new();
    let mut idx: Vec<u16> = Vec::new();
    for (n, u, v) in faces {
        let base = (pos.len() / 3) as u16;
        for (su, sv) in [(-1.0f32, -1.0f32), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
            pos.push((n[0] + u[0] * su + v[0] * sv) * h);
            pos.push((n[1] + u[1] * su + v[1] * sv) * h);
            pos.push((n[2] + u[2] * su + v[2] * sv) * h);
        }
        idx.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    let mut bin = Vec::new();
    for c in &pos {
        bin.extend_from_slice(&c.to_le_bytes());
    }
    let idx_off = bin.len();
    for i in &idx {
        bin.extend_from_slice(&i.to_le_bytes());
    }
    let nv = pos.len() / 3;
    let json = format!(
        r#"{{"asset":{{"version":"2.0","generator":"earth_rs demo"}},"scenes":[{{"nodes":[0]}}],"scene":0,
        "nodes":[{{"mesh":0}}],"meshes":[{{"primitives":[{{"attributes":{{"POSITION":0}},"indices":1}}]}}],
        "accessors":[{{"bufferView":0,"componentType":5126,"count":{nv},"type":"VEC3"}},
                     {{"bufferView":1,"componentType":5123,"count":{ni},"type":"SCALAR"}}],
        "bufferViews":[{{"buffer":0,"byteOffset":0,"byteLength":{pl}}},
                       {{"buffer":0,"byteOffset":{idx_off},"byteLength":{il}}}],
        "buffers":[{{"byteLength":{total}}}]}}"#,
        ni = idx.len(),
        pl = pos.len() * 4,
        il = idx.len() * 2,
        total = bin.len()
    );
    let mut jb = json.into_bytes();
    while jb.len() % 4 != 0 {
        jb.push(b' ');
    }
    while bin.len() % 4 != 0 {
        bin.push(0);
    }
    let glb_len = 12 + 8 + jb.len() + 8 + bin.len();
    let mut glb = Vec::new();
    glb.extend_from_slice(&earth_formats::glb::GLB_MAGIC.to_le_bytes());
    glb.extend_from_slice(&2u32.to_le_bytes());
    glb.extend_from_slice(&(glb_len as u32).to_le_bytes());
    glb.extend_from_slice(&(jb.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
    glb.extend_from_slice(&jb);
    glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x004E_4942u32.to_le_bytes());
    glb.extend_from_slice(&bin);
    let b3dm = earth_formats::b3dm::build_b3dm(&glb, 1, &["demo-building".to_string()]);

    let text = format!(
        r#"{{"asset":{{"version":"1.0","generator":"earth_rs demo"}},"geometricError":5000000,
          "root":{{"boundingVolume":{{"sphere":[{x},{y},{z},{r}]}},
                   "geometricError":5000000,
                   "transform":[1,0,0,0, 0,1,0,0, 0,0,1,0, {x},{y},{z},1],
                   "content":{{"uri":"building.b3dm"}}}}}}"#,
        x = center.x,
        y = center.y,
        z = center.z,
        r = f64::from(size)
    );
    let tileset = Arc::new(earth_formats::tiles3d_json::parse_tileset_json(&text)?);
    let mut src = earth_engine::tiles3d_content::MemoryContentSource::new();
    src.insert("building.b3dm", b3dm);
    println!(
        "  3D Tiles：{} 个节点，内嵌 b3dm 立方体（{} km）",
        tileset.tileset.tiles.len(),
        size / 1e3
    );
    engine.attach_tiles3d(tileset, Arc::new(src));
    Ok(())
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
        // 近距视角：分块 LOD 的收益（视锥剔除、按需细分）只在拉近时才体现，
        // 全球视图下 19 个 draw call 反而比单网格的 1 个更贵。没有这个
        // 开关就只能测到 "LOD 更慢" 这个片面结论。
        if let Some(factor) = std::env::var("EARTH_ZOOM")
            .ok()
            .and_then(|s| s.parse::<f64>().ok())
        {
            engine.camera_mut().zoom(factor);
            println!(
                "  视角：拉近倍率 {factor}（距中心 {:.3e} m）",
                engine.camera().range
            );
        }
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
    // 原生 HTTP 下载是异步的：必须多推进几帧，让请求发出 → 完成 → 泵进缓存
    // → 装配进图集。这与在线瓦片预取的「渐次装配」是同一个时序问题，
    // 只是数据来源从磁盘换成了网络。
    if engine.tile_source_is_async() {
        // 异步下载的时序：第 1 帧派发请求 → 后台线程完成 → 下一帧 poll
        // 搬进缓存 → 同帧 `load` 命中并写 slot。所以每帧都要推进，
        // 直到「已交付数」不再增长（而不是等它等于可见瓦片数：
        // 极区/边缘瓦片可能合法地没有影像）。
        let mut last = 0usize;
        let mut stalled = 0;
        for _ in 0..400 {
            engine.update(width, height)?;
            let now = engine.delivered_tile_count();
            if now == last {
                // 调度器每帧只派发有限个请求，19 个可见瓦片要多轮才到齐，
                // 所以停滞判定要给足够余量。
                stalled += 1;
                if stalled >= 30 {
                    break;
                }
            } else {
                stalled = 0;
                last = now;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        // **不要**在这里调 `invalidate_tile_imagery()`：它会清空
        // `tile_delivery`，下一帧把所有瓦片当成「未交付」重新 `load`，
        // 对异步源等于把刚下载好的内容作废（还要再下载一遍）。
        // 这正是「装配数停在 3」的元凶。
        println!(
            "  在线瓦片：已装配 {} 个可见瓦片（Rust 原生 HTTP 下载）",
            engine.delivered_tile_count()
        );
    }

    // 3D Tiles 的内容在第一帧才解析（遍历发现未加载 → 请求 → 解出），
    // 第二帧才会进入 selected。这里多推进几帧，与 Cesium
    // `requestTileGeometry` 的跨帧时序一致。
    if engine.tiles3d_active() {
        for _ in 0..3 {
            engine.update(width, height)?;
        }
        println!(
            "  3D Tiles：已解析 {} 个内容",
            engine.tiles3d_loaded_count()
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
    // 文案必须与 `DragKind::for_mouse_button` 的实际映射一致。
    // 早先这里写「右键 = 调整方位/俯仰」，那是 VSG 惯例；改成 Cesium
    // 默认之后右键是缩放，文案没跟着改，用户按提示操作会得到相反的结果。
    println!("  左键拖拽 = 旋转地球（改变视线中心，看到不同大陆）");
    println!("  中键拖拽 = 倾斜（只改俯仰角）");
    println!("  右键拖拽 = 缩放（纵向拖动改变距离），滚轮 = 缩放");
    println!("  Ctrl+左/右键 = 倾斜，Shift+左键 = 精细观察，Esc = 退出");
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
    // **HTTP 在线瓦片必须单独接一次。**
    //
    // 早先这里只挂了磁盘缓存源（`online_source`），`http_tile_source`
    // 只在 `build_engine` 里被调用——而 `build_engine` 在窗口模式下
    // **只有 `source` 存在时才走**。于是 `window --tiles <url>` 传进来
    // 的模板被完全忽略，窗口永远是离线底图，且不报任何错（只是
    // 没有「在线瓦片：...」那行输出）。
    //
    // `render` 模式没这个问题，因为它无条件走 `build_engine`。
    let http_source = http_tile_source()?;
    let dyn_source: Option<Arc<dyn earth_engine::TileDataSource>> = match http_source {
        // 网络源优先于磁盘缓存：`build_engine` 里也是这个优先级。
        Some(s) => Some(s),
        None => source.map(|s| s as Arc<dyn earth_engine::TileDataSource>),
    };
    earth_platform::run_window(WindowConfig::desktop(), engine_config, dyn_source)?;
    Ok(())
}

/// 3D Tiles 演示 tileset：北京上空一块 200 km 见方的城市区域。
///
/// 用固定数据而不是随机数，保证每次生成逐字节相同、可做 A/B 与截图比对。
/// 结构对应真实地形/城市 tileset 的典型形状：根 + 4 层四叉树，
/// 每层 4 个子节点、分四个象限，`geometricError` 每层减半（规范建议），
/// 只有叶子带 `content`。中间层 `REPLACE`，符合「子全部就绪才让位」的语义。
fn demo_tileset_json() -> String {
    // 北京（116.4°E, 39.9°N）的 WGS84 ECEF 中心。
    let lon = 116.4_f64.to_radians();
    let lat = 39.9_f64.to_radians();
    let r = 6_378_137.0_f64;
    let (sl, cl) = lat.sin_cos();
    let (so, co) = lon.sin_cos();
    let c = [r * cl * co, r * cl * so, r * sl];
    // 局部东/北方向（球面近似，演示足够）。
    let east = [-so, co, 0.0];
    let north = [-sl * co, -sl * so, cl];
    let up = [cl * co, cl * so, sl];

    let root_half = 1.0e5_f64;
    // 根几何误差取 200 km 量级：相机在 2.2 倍包围球半径（约 311 km）处，
    // 根节点 SSE = 2e5·720/(1.1e5·2·tan18°) ≈ 3.6e5 px，远大于 16，
    // 因此会一路细化到叶子。若只给 512 m，根 SSE 只有 1 px，整棵树都不细化。
    let root_ge = 2.0e5_f64;

    /// 局部 ENU 基（东 / 北 / 上），沿子树递归时保持不变。
    #[derive(Clone, Copy)]
    struct Basis {
        east: [f64; 3],
        north: [f64; 3],
        up: [f64; 3],
    }

    /// 递归生成一个节点。
    fn node(c: [f64; 3], basis: Basis, half: f64, ge: f64, depth: u32, level: u32) -> String {
        let Basis { east, north, up } = basis;
        let thickness = half * 0.05;
        let mut s = format!(
            "{{\"boundingVolume\":{{\"box\":[{cx:.3},{cy:.3},{cz:.3},{ax:.3},{ay:.3},{az:.3},{bx:.3},{by:.3},{bz:.3},{ux:.3},{uy:.3},{uz:.3}]}},\"geometricError\":{ge:.3},\"refine\":\"REPLACE\"",
            cx = c[0],
            cy = c[1],
            cz = c[2],
            ax = east[0] * half,
            ay = east[1] * half,
            az = east[2] * half,
            bx = north[0] * half,
            by = north[1] * half,
            bz = north[2] * half,
            ux = up[0] * thickness,
            uy = up[1] * thickness,
            uz = up[2] * thickness,
        );
        if depth == level {
            s.push_str(&format!(
                ",\"content\":{{\"uri\":\"L{level}/{ge:.0}.b3dm\"}}"
            ));
        } else {
            let child_half = half * 0.5;
            let mut children = Vec::with_capacity(4);
            for (sx, sy) in [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
                let child_c = [
                    c[0] + (east[0] * sx + north[0] * sy) * child_half,
                    c[1] + (east[1] * sx + north[1] * sy) * child_half,
                    c[2] + (east[2] * sx + north[2] * sy) * child_half,
                ];
                children.push(node(child_c, basis, child_half, ge * 0.5, depth + 1, level));
            }
            s.push_str(",\"children\":[");
            s.push_str(&children.join(","));
            s.push(']');
        }
        s.push('}');
        s
    }

    let root = node(c, Basis { east, north, up }, root_half, root_ge, 0, 3);
    format!(
        "{{\"asset\":{{\"version\":\"1.0\",\"generator\":\"earth_rs demo\"}},\"geometricError\":{root_ge:.1},\"root\":{root}}}"
    )
}

/// 运行 3D Tiles 树遍历并把结果打印成可读报告。
fn run_tiles3d(path: &str, write_demo: bool) -> Result<(), Box<dyn std::error::Error>> {
    let path = PathBuf::from(path);
    if write_demo || !path.is_file() {
        if !write_demo {
            return Err(format!(
                "找不到 {}；加 --write-demo 可生成内置演示 tileset",
                path.display()
            )
            .into());
        }
        if let Some(dir) = path.parent()
            && !dir.as_os_str().is_empty()
        {
            std::fs::create_dir_all(dir)?;
        }
        std::fs::write(&path, demo_tileset_json())?;
        println!("  已生成演示 tileset：{}", path.display());
    }

    let text = std::fs::read_to_string(&path)?;
    let parsed = earth_formats::tiles3d_json::parse_tileset_json(&text)?;
    println!("  文件：{}", path.display());
    println!(
        "  版本 {} / 节点 {} / 带内容 {} / 最大深度 {} / 根几何误差 {:.1} m",
        parsed.version,
        parsed.tileset.tiles.len(),
        parsed.content_count(),
        parsed.max_depth(),
        parsed.root_geometric_error
    );

    // 相机：视线中心取根包围球中心，距离 = 2.2 倍包围球半径，
    // 这样整块区域的张角约 2·atan(1/2.2) ≈ 49°，落在 60° 视场内。
    let sphere = parsed.tileset.tiles[0]
        .bounding_volume
        .bounding_sphere(6_378_137.0)?;
    let ellipsoid = Ellipsoid::WGS84;
    let carto = ellipsoid
        .from_cartesian(DVec3::from_slice(&sphere.center))
        .ok_or_else(|| "根包围球中心不在椭球附近，无法确定视线中心".to_string())?;
    let orbit = OrbitCamera::new(
        carto.longitude.to_degrees(),
        carto.latitude.to_degrees(),
        sphere.radius * 2.2,
    )?;
    let cam = orbit.to_camera(&ellipsoid, 1280, 720)?;
    let (fwd, up) = (cam.forward(), cam.up());

    let view = earth_streaming::TraversalView {
        camera_position: [cam.eye.x, cam.eye.y, cam.eye.z],
        camera_forward: [fwd.x, fwd.y, fwd.z],
        camera_up: [up.x, up.y, up.z],
        vertical_fov: Camera::cesium_fov(1280, 720),
        viewport_height: 720,
        viewport_width: 1280,
        planet_radius: ellipsoid.semi_minor,
    };
    println!(
        "  相机：{:.4}°E {:.4}°N 上方 {:.0} km，fov {:.1}°",
        carto.longitude.to_degrees(),
        carto.latitude.to_degrees(),
        orbit.range / 1e3,
        view.vertical_fov.to_degrees()
    );

    let defaults = earth_streaming::TraversalConfig::cesium_defaults();
    let skip = earth_streaming::TraversalConfig {
        skip_level_of_detail: true,
        ..defaults
    };
    for (label, cfg) in [
        ("base（Cesium 默认参数）", defaults),
        ("skipLevelOfDetail", skip),
    ] {
        let t0 = Instant::now();
        let sel = earth_streaming::select_tiles_3d(&parsed.tileset, &view, &cfg)?;
        let dt = t0.elapsed();
        println!();
        println!("  [{label}]");
        println!(
            "    选中 {} / 请求 {} / 访问 {} / 细化 {} / 剔除 {} / 跳过 {} / 耗时 {:.3} ms",
            sel.selected.len(),
            sel.requested.len(),
            sel.visited,
            sel.refined,
            sel.culled,
            sel.skipped,
            dt.as_secs_f64() * 1e3
        );
        println!(
            "    最深树深 {} / 最大 SSE {:.1} px / 有效阈值 {:.1} px / 层级分布 {:?}",
            sel.max_level_reached, sel.max_sse, sel.adjusted_sse, sel.level_histogram
        );
        println!(
            "    Cesium 对照：maximumScreenSpaceError={:.0} cacheBytes={} baseScreenSpaceError={:.0} skipLevels={}",
            cfg.maximum_screen_space_error,
            cfg.cache_bytes,
            cfg.base_screen_space_error,
            cfg.skip_levels
        );

        // 模拟流式加载：每轮把上一轮请求的节点标记为已到，直到不再有新请求。
        // 这正是引擎里 `scheduler.complete` 做的事，这里用它验证遍历会收敛，
        // 并观察 REPLACE 细化「子未就绪时父顶替 → 子到齐后父让位」的全过程。
        let mut tree = parsed.tileset.clone();
        earth_formats::tiles3d_json::estimate_content_bytes(&mut tree, 1 << 20);
        let mut rounds = 0;
        loop {
            let cur = earth_streaming::select_tiles_3d(&tree, &view, &cfg)?;
            if cur.requested.is_empty() || rounds >= 12 {
                println!(
                    "    加载完成（{rounds} 轮）：选中 {} 个，最深树深 {}，层级分布 {:?}",
                    cur.selected.len(),
                    cur.max_level_reached,
                    cur.level_histogram
                );
                break;
            }
            for &id in &cur.requested {
                tree.set_content_ready(id, true)?;
            }
            println!(
                "    第 {} 轮：请求 {} 个 → 标记到达，选中 {} 个（其中父顶替 {} 个）",
                rounds + 1,
                cur.requested.len(),
                cur.selected.len(),
                cur.ancestors.len()
            );
            rounds += 1;
        }
    }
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
