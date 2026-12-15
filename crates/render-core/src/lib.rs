//! `render-core` — 场景图 + 几何 + 材质 + 相机 + 光照。
//!
//! # 第一任务（通用渲染引擎）的核心
//!
//! **不含任何地理概念**，也不含任何后端代码：
//!
//! - 不认识经纬度、瓦片、墨卡托（那些在 `geo-*`）
//! - 不认识 wgpu / Vulkan（通过 `render_gpu::Gpu` trait 抽象）
//!
//! 换一个应用（画盒子、glTF 查看器、分子可视化）这些都能直接用。
//!
//! # 与 VSG 的对应
//!
//! | 本 crate | VSG |
//! | --- | --- |
//! | [`scene::Node`] / [`scene::Scene`] | `vsg::Node` / `vsg::Group` |
//! | [`geometry::Geometry`] | `vsg::Geometry` + `vsg::VertexIndexData` |
//! | [`geometry::Material`] | `vsg::PhongMaterial` |
//! | [`camera::Camera`] | `vsg::Camera` + `vsg::Perspective` |
//! | [`arena::Arena`] | `vsg::ref_ptr` 的对象池（**机制不同**，见下） |
//!
//! # 相对 VSG 的一处关键差异：不用引用计数
//!
//! VSG 用 `vsg::ref_ptr<T>`（共享指针），场景图里到处是共享与环。
//! Rust 里照搬会变成 `Rc<RefCell<T>>`，然后遍历时到处 `borrow()` panic。
//!
//! 本项目用 **Arena + 句柄**：节点存在连续数组里，互相引用用 `Handle`
//! （8 字节下标 + 世代）。好处是没有借用冲突、缓存友好、删除不悬空。
//! 见 [`arena`] 的说明。

#![deny(missing_docs)]

pub mod arena;
pub mod bins;
pub mod camera;
pub mod command;
pub mod controller;
pub mod geometry;
pub mod interaction;
pub mod light;
pub mod material;
pub mod scene;
pub mod state;

pub use arena::{Arena, Handle};
pub use camera::{Camera, CameraError};
pub use command::{Command, CommandList};
pub use controller::{CameraController, Viewpoint};
pub use geometry::{
    AddressMode, FilterMode, Geometry, MeshError, PointSize, Resources, TextureError, TextureMeta,
    TextureSampler, unit_cube,
};
pub use light::{Light, LightSet};
pub use material::{Material, PbrMaterial, PhongMaterial, TexCoordIndices};
pub use scene::{Node, Payload, Scene};

#[cfg(test)]
mod tests {
    /// **本 crate 不得出现平台条件编译，也不得依赖 wgpu。**
    ///
    /// 这是「三端共用 + 可换后端」两条约束的共同前提。
    #[test]
    fn 平台与后端无关() {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/src");
        let mut offenders = Vec::new();
        for entry in std::fs::read_dir(dir).expect("读 src") {
            let path = entry.expect("目录项").path();
            if path.extension().is_some_and(|e| e == "rs") {
                let text = std::fs::read_to_string(&path).expect("读文件");
                let mut in_test = false;
                for (i, line) in text.lines().enumerate() {
                    let code = line.trim_start();
                    if code.starts_with("mod tests") {
                        in_test = true;
                    }
                    if in_test || code.starts_with("//") {
                        continue;
                    }
                    if code.contains("cfg(target_") || code.contains("cfg(not(target_") {
                        offenders.push(format!("{}:{}: {}", path.display(), i + 1, code));
                    }
                }
            }
        }
        assert!(
            offenders.is_empty(),
            "render-core 不得有平台条件编译：\n{}",
            offenders.join("\n")
        );
    }

    /// `Cargo.toml` 的 `[dependencies]` 里不得有 wgpu。
    #[test]
    fn 不依赖wgpu() {
        let manifest = concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml");
        let text = std::fs::read_to_string(manifest).expect("读 Cargo.toml");
        let mut in_deps = false;
        for line in text.lines() {
            let t = line.trim();
            if t.starts_with('[') {
                in_deps = t == "[dependencies]";
                continue;
            }
            if in_deps && t.starts_with("wgpu") {
                panic!("render-core 不得直接依赖 wgpu（应走 render-gpu 抽象）：{t}");
            }
        }
    }

    /// **本 crate 不得依赖 geo-***（渲染引擎不认识地理）。
    #[test]
    fn 不依赖geo() {
        let manifest = concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml");
        let text = std::fs::read_to_string(manifest).expect("读 Cargo.toml");
        let mut in_deps = false;
        for line in text.lines() {
            let t = line.trim();
            if t.starts_with('[') {
                in_deps = t == "[dependencies]";
                continue;
            }
            if in_deps && t.starts_with("geo-") {
                panic!("渲染引擎不得依赖 GIS crate（准则 6）：{t}");
            }
        }
    }

    /// 端到端：建场景 → 加立方体 → 遍历出可见几何。
    ///
    /// 这条验证三个模块能拼起来用，是「画第一个立方体」的最小路径。
    #[test]
    fn 场景加立方体能遍历出几何() {
        use super::*;
        use glam::{DVec3, Vec4};

        let mut scene = Scene::new();
        let mut res = Resources::new();

        let mat = res.add_material(Material::solid(Vec4::new(1.0, 0.5, 0.2, 1.0)));
        let mut cube = unit_cube();
        cube.material = mat;
        let geo = res.add_geometry(cube).expect("立方体应合法");

        let node = scene.add(Node {
            local_transform: glam::DMat4::from_translation(DVec3::new(5.0, 0.0, 0.0)),
            payload: Some(Payload::Geometry(geo)),
            name: "cube".into(),
            ..Default::default()
        });

        let visible = scene.visible_geometries();
        assert_eq!(visible.len(), 1, "应有 1 个可见几何");
        let (node_h, geo_h, world) = visible[0];
        assert_eq!(node_h, node);
        assert_eq!(geo_h, geo);

        // 世界矩阵带平移。
        let t = world.w_axis.truncate();
        assert!((t.x - 5.0).abs() < 1e-12, "应在 x=5，实际 {t:?}");

        // 几何能查到材质。
        let g = res.geometry(geo_h).expect("几何应存在");
        assert!(res.material(g.material).is_some());
        assert_eq!(g.triangle_count(), 12, "立方体 12 个三角形");
    }

    /// 相机能看到立方体（端到端投影验证）。
    #[test]
    fn 相机能看到原点附近的立方体() {
        use super::*;
        use glam::DVec3;

        let cam = Camera::new(
            DVec3::new(0.0, 0.0, 5.0),
            DVec3::ZERO,
            DVec3::Y,
            60f64.to_radians(),
            (800, 600),
        );
        // 原点在视锥内。
        let (ndc, w) = cam.project(DVec3::ZERO);
        assert!(cam.contains_ndc(ndc, w), "原点应可见，ndc={ndc:?}");
        // 立方体角点 (0.5, 0.5, 0.5) 也应可见。
        let corner = DVec3::new(0.5, 0.5, 0.5);
        let (ndc, w) = cam.project(corner);
        assert!(cam.contains_ndc(ndc, w), "角点应可见，ndc={ndc:?}");
    }
}
