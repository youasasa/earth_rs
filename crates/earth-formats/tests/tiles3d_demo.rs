//! 3D Tiles 演示数据的解析回归。
//!
//! # 为什么需要
//!
//! `tools/make_tiles3d_demo.py` 手工拼 b3dm 与 GLB 字节。手工拼二进制最容易
//! 出错的地方是**对齐与长度字段**：GLB 的 chunk 要 4 字节对齐、b3dm 头部
//! 的四个长度字段要自洽。任何一处写错，解析器都会给出一个和真实原因无关
//! 的报错（"magic 不对" / "越界"），排查要绕很远。
//!
//! 所以生成的数据必须在 CI 里被真正解析一遍。
//!
//! # 数据不存在时跳过
//!
//! `web/tiles3d/` 是生成产物（见 `.gitignore`），CI 里可能没有。
//! 缺失时打印跳过信息而不是失败——生成脚本本身在 README 里有说明。

use std::path::Path;

fn demo_dir() -> Option<std::path::PathBuf> {
    // 从 crate 目录向上找到仓库根，再进 web/tiles3d。
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let dir = root.join("web/tiles3d");
    dir.is_dir().then_some(dir)
}

#[test]
fn 演示tileset能解析() {
    let Some(dir) = demo_dir() else {
        println!("跳过：web/tiles3d 不存在（运行 python tools/make_tiles3d_demo.py）");
        return;
    };
    let text = std::fs::read_to_string(dir.join("tileset.json")).expect("应能读取");
    let tileset = earth_formats::tiles3d_json::parse_tileset_json(&text).expect("tileset 应合法");

    let uris: Vec<String> = tileset.content_uris.iter().flatten().cloned().collect();
    // 3 个 b3dm + 1 个 pnts + 3 个 i3dm 引用（同一份 i3dm 内容被三个
    // tile 引用，用来演示「一份模板多处摆放」）。
    // 3 b3dm（红/绿/蓝）+ 1 带贴图 b3dm + 1 pnts + 3 i3dm 引用
    assert_eq!(uris.len(), 8, "演示数据应有 8 个内容引用，实际 {uris:?}");

    // 同一份 i3dm 被引用 3 次不是笔误，而是演示数据的核心意图：
    // 一份模板 + 多个 tile 变换 = 实例化摆放。若生成脚本被改成只引用
    // 一次，i3dm 的「模板复用」路径就没有被测到，必须失败。
    let i3dm_refs = uris.iter().filter(|u| u.ends_with(".i3dm")).count();
    assert_eq!(
        i3dm_refs, 3,
        "同一份 i3dm 应被 3 个 tile 引用，实际 {i3dm_refs}"
    );

    // 三种格式都要在演示里出现——这是「解析器真的能处理 3D Tiles 1.0
    // 全部三种内容类型」的回归锚点。
    assert!(uris.iter().any(|u| u.ends_with(".b3dm")), "缺 b3dm");
    assert!(uris.iter().any(|u| u.ends_with(".pnts")), "缺 pnts");
    assert!(uris.iter().any(|u| u.ends_with(".i3dm")), "缺 i3dm");
}

#[test]
fn 演示点云能解出点与颜色() {
    let Some(dir) = demo_dir() else {
        println!("跳过：web/tiles3d 不存在");
        return;
    };
    let bytes = std::fs::read(dir.join("cloud.pnts")).expect("应能读取 cloud.pnts");
    let p = earth_formats::pnts::parse_pnts(&bytes).expect("pnts 应解析成功");
    // 8×8×8 的栅格
    assert_eq!(p.len(), 512, "演示点云应有 512 个点");
    assert!(p.colors.is_some(), "演示点云应带颜色");
    // RTC_CENTER 必须存在：绝对 ECEF 存 f32 会丢精度，演示数据用的是
    // 「RTC_CENTER + 局部偏移」这条标准路径。
    assert!(p.rtc_center.is_some(), "演示点云应带 RTC_CENTER");
    // 包围球半径应接近栅格对角的一半（spread=6e5，边长 6e5，
    // 半个对角 ≈ 5.2e5）。
    let (_, r) = p.bounding_sphere().expect("非空点云应有包围球");
    assert!(
        (4.0e5..7.0e5).contains(&r),
        "包围球半径 {r} 不在合理范围（栅格对角线量级）"
    );
}

#[test]
fn 演示i3dm能解出实例() {
    let Some(dir) = demo_dir() else {
        println!("跳过：web/tiles3d 不存在");
        return;
    };
    let bytes = std::fs::read(dir.join("instanced.i3dm")).expect("应能读取 instanced.i3dm");
    let i = earth_formats::i3dm::parse_i3dm(&bytes).expect("i3dm 应解析成功");
    assert_eq!(i.len(), 3, "演示 i3dm 应有 3 个实例");
    assert!(i.glb.is_some(), "演示 i3dm 应为内嵌 GLB 模式");
    // 12 三角形 × 3 实例
    assert_eq!(i.total_triangles(), Some(36));
    // 三个实例位置必须两两不同（否则说明 POSITION 没读对）
    let a = i.instances[0].translation();
    let b = i.instances[1].translation();
    let c = i.instances[2].translation();
    assert!(
        (a[0] - b[0]).abs() + (a[1] - b[1]).abs() > 1.0,
        "实例 0 与 1 位置应不同：{a:?} vs {b:?}"
    );
    assert!(
        (b[0] - c[0]).abs() + (b[1] - c[1]).abs() > 1.0,
        "实例 1 与 2 位置应不同：{b:?} vs {c:?}"
    );
}

#[test]
fn 演示b3dm能解出几何() {
    let Some(dir) = demo_dir() else {
        println!("跳过：web/tiles3d 不存在");
        return;
    };

    let mut total_triangles = 0usize;
    for name in ["red.b3dm", "green.b3dm", "blue.b3dm"] {
        let path = dir.join(name);
        let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("读取 {name} 失败：{e}"));
        let b = earth_formats::b3dm::parse_b3dm(&bytes)
            .unwrap_or_else(|e| panic!("{name} 解析失败：{e}"));
        // 0 表示没有逐要素属性——演示几何不需要，这是合法值。
        assert_eq!(b.batch_length, 0, "{name} 的 BATCH_LENGTH 应为 0");

        // `parse_b3dm` 内部已经把内嵌 GLB 解析成 `GlbSnippet`，
        // 这里直接用它，不必也不能再调 `parse_glb`。
        assert!(
            b.glb.triangle_count() > 0,
            "{name} 应含三角形，实际 0（顶点写错了？）"
        );
        total_triangles += b.glb.triangle_count();
    }
    // 每个盒子 12 个三角形。
    assert_eq!(total_triangles, 36, "三个盒子应有 36 个三角形");
}

/// 演示里那个带贴图的 b3dm 必须真的带出解码后的贴图。
///
/// 这是「glTF 贴图采样」这条链路的第一个锚点：解析器如果把
/// `baseColorTexture` 丢了，渲染层再正确也没图可采样，而表现只是
/// 「模型颜色是纯白」，与「模型本来就没贴图」完全一样。
#[test]
fn 演示带贴图的b3dm能解出棋盘贴图() {
    let Some(dir) = demo_dir() else {
        println!("跳过：web/tiles3d 不存在");
        return;
    };
    let bytes = std::fs::read(dir.join("textured.b3dm")).expect("应能读取 textured.b3dm");
    let b = earth_formats::b3dm::parse_b3dm(&bytes).expect("textured.b3dm 应解析成功");
    assert!(b.glb.triangle_count() > 0, "应含三角形");

    let tex = b
        .glb
        .primitives
        .iter()
        .find_map(|p| p.material.as_ref()?.base_color_texture.as_ref())
        .expect("演示数据里的带贴图模型必须解出 baseColorTexture");

    // 棋盘是 64×64。
    assert_eq!((tex.image.width(), tex.image.height()), (64, 64));

    // 必须真的是彩色棋盘，不是一张纯色图。
    //
    // 判据：统计不同的像素值数量。解错格式（例如把 RGBA 当 RGB 读）
    // 会得到通道错位但仍然"有花纹"的图，所以还要检查至少出现 3 种
    // 明显不同的颜色 —— 演示用的调色板正是 4 种。
    let px = tex.image.as_slice();
    let mut colors: Vec<[u8; 3]> = px
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| [c[0], c[1], c[2]])
        .collect();
    colors.sort_unstable();
    colors.dedup();
    assert!(
        colors.len() >= 3,
        "棋盘贴图应有多种颜色，实际只有 {} 种（解码错？）",
        colors.len()
    );
}
