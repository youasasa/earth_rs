//! Web 地形链路的端到端验证（原生跑，不需要浏览器）。
//!
//! # 验证什么
//!
//! Web 端的地形流程是：JS 下载 Terrarium PNG → `decode_terrarium` →
//! `ingest_heights` → provider 缓存 → `request_tile_geometry` → 网格生成。
//!
//! 这里用**同一份编码函数**（复制自 `tools/dem_http_server.py` 的公式）
//! 造一张合成的 Terrarium 图，走完整条链路，断言最终网格的顶点确实被
//! 抬升了。这样即使浏览器里没条件验证，也能确认 Rust 侧逻辑正确。
//!
//! # 为什么要复制编码公式而不是引用 Python
//!
//! 测试必须能在 `cargo test` 里独立跑，不能依赖外部进程。公式只有三行，
//! 复制比启动子进程更可靠——而且**互逆性本身就是要验证的东西**。

use earth_engine::dem_terrain::DemTerrainProvider;
use earth_engine::terrain::TerrainProvider;
use earth_formats::imagery::RgbaImage;
use earth_formats::terrain::HeightmapStructure;
use earth_formats::terrain_rgb::{TerrainRgbProvider, decode_terrarium};
use earth_streaming::{TileId, TilingScheme};

/// Terrarium 编码（与 `tools/dem_http_server.py` 保持一致）。
fn encode(h: f64) -> [u8; 4] {
    let v = ((h + 32768.0) * 256.0).round().clamp(0.0, 16777215.0) as u32;
    [
        ((v >> 16) & 0xFF) as u8,
        ((v >> 8) & 0xFF) as u8,
        (v & 0xFF) as u8,
        255,
    ]
}

fn make_terrain_image(w: u32, h: u32, peak: f64) -> RgbaImage {
    let mut data = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            // 简单的中心凸起：中心高、边缘低，便于断言「确实被抬升」。
            let cx = (x as f64 - f64::from(w) / 2.0) / (f64::from(w) / 2.0);
            let cy = (y as f64 - f64::from(h) / 2.0) / (f64::from(h) / 2.0);
            let r = (cx * cx + cy * cy).sqrt();
            let height = (peak * (1.0 - r).max(0.0)).round();
            data.extend_from_slice(&encode(height));
        }
    }
    RgbaImage::new(w, h, data).expect("图像尺寸与数据长度一致")
}

fn provider() -> DemTerrainProvider {
    // 与 `apps/earth-viewer/src/wasm.rs::build_terrain_provider` 同样的参数。
    let structure = HeightmapStructure::new(0.25, 0.0).expect("量化结构合法");
    let raster = TerrainRgbProvider::new("{z}/{x}/{y}.png", 14, 256, structure)
        .expect("模板含三个占位符")
        .with_name("test");
    DemTerrainProvider::new(raster, 14, 1000.0, 1.0)
}

#[test]
fn terrarium编码解码互逆() {
    for h in [-8000.0, -100.0, 0.0, 100.0, 8848.0] {
        let [r, g, b, _] = encode(h);
        let back = f64::from(r) * 256.0 + f64::from(g) + f64::from(b) / 256.0 - 32768.0;
        assert!((back - h).abs() < 0.01, "{h} 编码后解出 {back}");
    }
}

#[test]
fn 摄入后provider能返回带高程的瓦片() {
    let p = provider();
    let img = make_terrain_image(256, 256, 3000.0);
    let id = TileId::new(TilingScheme::Geographic, 6, 104, 45).expect("坐标合法");

    // 摄入前：没有数据，且没有祖先可上采样 → None。
    assert!(
        p.request_tile_geometry(id).is_none(),
        "未摄入时不应凭空返回数据"
    );

    let heights = decode_terrarium(&img);
    p.ingest_heights(&heights, 256, 256, id).expect("摄入成功");

    let tile = p.request_tile_geometry(id).expect("摄入后应能取到");
    assert_eq!(tile.id, id);
    assert!(!tile.upsampled, "精确命中不应标记为上采样");

    // 关键断言：高程确实非零。全 0 意味着编码或解码有一边错了，
    // 那种情况下画面会「有地形但没有起伏」，肉眼几乎看不出来。
    let (min, max) = (tile.data.min_height(), tile.data.max_height());
    assert!(max > 1000.0, "峰值应超过 1000 m，实际 [{min:.1}, {max:.1}]");
    assert!(min < max, "必须有起伏");
}

#[test]
fn 子瓦片能从已缓存祖先上采样() {
    let p = provider();
    let parent = TileId::new(TilingScheme::Geographic, 6, 104, 45).expect("坐标合法");
    let img = make_terrain_image(256, 256, 2000.0);
    p.ingest_heights(&decode_terrarium(&img), 256, 256, parent)
        .expect("摄入成功");

    // 父级有数据，子级没有 → 应上采样而不是返回 None。
    // 返回 None 会让引擎退回椭球面，表现是「拉近后地形突然消失」。
    let child = TileId::new(TilingScheme::Geographic, 7, 208, 90).expect("坐标合法");
    let tile = p
        .request_tile_geometry(child)
        .expect("应从祖先上采样出数据");
    assert!(tile.upsampled, "这条路径必须标记为上采样");
}

#[test]
fn 层级超出范围返回none() {
    let p = provider();
    // z=15 超过 provider 的 max_level(14)：应明确返回 None，
    // 而不是给出错误的数据。
    let id = TileId::new(TilingScheme::Geographic, 15, 100, 45);
    if let Ok(id) = id {
        assert!(p.request_tile_geometry(id).is_none());
    }
}
