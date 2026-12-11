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
    assert_eq!(uris.len(), 3, "演示数据应有 3 个内容，实际 {uris:?}");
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
