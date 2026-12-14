//! 用真实的 3D Tiles 素材验证加载器。
//!
//! 用法：`cargo run -p render-tiles3d --example inspect -- <tileset 目录>`

fn main() {
    let Some(dir) = std::env::args().nth(1) else {
        eprintln!("用法：inspect <tileset 目录>");
        return;
    };
    let path = std::path::Path::new(&dir);

    match render_tiles3d::load_tileset(path) {
        Ok(l) => {
            println!("加载成功：{dir}");
            println!("  瓦片访问数 : {}", l.stats.tiles_visited);
            println!("  内容加载数 : {}", l.stats.contents_loaded);
            println!("  跳过       : {}", l.stats.skipped);
            println!("  几何数     : {}", l.resources.geometry_count());
            println!("  材质数     : {}", l.resources.material_count());
            let verts: usize = l
                .resources
                .geometries()
                .map(|(_, g)| g.vertices.len())
                .sum();
            let tris: usize = l
                .resources
                .geometries()
                .map(|(_, g)| g.indices.len() / 3)
                .sum();
            println!("  顶点总数   : {verts}");
            println!("  三角面总数 : {tris}");
            if !l.stats.errors.is_empty() {
                println!("  错误（{} 条）:", l.stats.errors.len());
                for e in l.stats.errors.iter().take(10) {
                    println!("    - {e}");
                }
            }
        }
        Err(e) => println!("加载失败：{e}"),
    }
}
