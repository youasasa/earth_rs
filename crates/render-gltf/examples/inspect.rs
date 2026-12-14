//! 用真实的 glTF/GLB 文件验证加载器。
//!
//! 用法：`cargo run -p render-gltf --example inspect -- <文件路径>`

fn main() {
    let Some(path) = std::env::args().nth(1) else {
        eprintln!("用法：inspect <文件.glb|文件.gltf>");
        return;
    };
    let bytes = match std::fs::read(&path) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("读不到 {path}：{e}");
            return;
        }
    };
    let dir = std::path::Path::new(&path).parent();
    let is_glb = path.to_ascii_lowercase().ends_with(".glb");

    let result = if is_glb {
        render_gltf::load_glb(&bytes, dir)
    } else {
        match std::str::from_utf8(&bytes) {
            Ok(s) => render_gltf::load_gltf_json(s, dir),
            Err(_) => {
                eprintln!("不是合法 UTF-8");
                return;
            }
        }
    };

    match result {
        Ok(l) => {
            println!("加载成功：{path}");
            println!("  场景节点数 : {}", l.scene.len());
            println!("  几何数     : {}", l.resources.geometry_count());
            println!("  材质数     : {}", l.resources.material_count());
            println!("  纹理数     : {}", l.resources.texture_count());
            let mut verts = 0usize;
            let mut tris = 0usize;
            for (_, g) in l.resources.geometries() {
                verts += g.vertices.len();
                tris += g.indices.len() / 3;
            }
            println!("  顶点总数   : {verts}");
            println!("  三角面总数 : {tris}");
        }
        Err(e) => println!("加载失败：{e}"),
    }
}
