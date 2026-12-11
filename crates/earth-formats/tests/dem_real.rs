//! 用真实下载的 DEM 瓦片做回归（瓦片不在仓库里，缺失时跳过）。
//!
//! 这条测试的价值：单测里的 PNG 是手工构造的 stored-deflate，覆盖的是
//! **格式逻辑**；真实瓦片用的是动态 Huffman + 各种滤波器组合，覆盖的是
//! **真实数据**。两者都过，才能说解码器可用。

use earth_formats::png::decode_png;
use earth_formats::terrain_rgb::{decode_terrain_rgb, decode_terrarium};

#[test]
fn 真实dem瓦片可解码且高程合理() {
    let path = std::env::var("DEM_TILE").unwrap_or_else(|_| "/tmp/dem.png".to_owned());
    let Ok(bytes) = std::fs::read(&path) else {
        println!("跳过：找不到 {path}（用 curl 下载一张 Terrarium 瓦片再来）");
        return;
    };
    let img = decode_png(&bytes).expect("真实 PNG 应可解码");
    assert!(img.width() >= 2 && img.height() >= 2);
    assert_eq!(img.width(), img.height(), "瓦片应是方形");

    // Terrarium 编码：高程 = R*256 + G + B/256 - 32768
    let terrarium = decode_terrarium(&img);
    let min = terrarium.iter().cloned().fold(f64::INFINITY, f64::min);
    let max = terrarium.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    println!(
        "Terrarium 高程范围 [{min:.1}, {max:.1}] m，{}×{}",
        img.width(),
        img.height()
    );
    // 地球上任何一张瓦片的高程都在 [-12000, 9000]；超出说明公式或
    // 通道顺序错了（例如把 Terrarium 当 Terrain-RGB 解会得到
    // 数千万米的荒谬值）。
    assert!(min > -12_000.0 && max < 9_000.0, "高程范围不合理");

    // Terrain-RGB 公式解同一张图会得到完全不同的量级——这是有意的
    // 反差检查，防止两种编码在代码里被混用。
    let rgb = decode_terrain_rgb(&img, true);
    let rgb_max = rgb.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    println!("Terrain-RGB 公式解同一图的最大值 {rgb_max:.0} m");
    assert!(
        (rgb_max - max).abs() > 100.0,
        "两种编码结果不应接近，否则说明公式被混用了"
    );
}
