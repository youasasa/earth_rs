//! `render-gpu` — GPU 抽象层。
//!
//! # 这一层做什么
//!
//! 定义「GPU 能做什么」，**不定义「怎么做」**。具体后端（wgpu / Vulkan /
//! Metal）是 [`device::Gpu`] trait 的实现，放在 `render-wgpu` 等 crate。
//!
//! # 为什么不直接绑 wgpu
//!
//! 因为将来会有第二个后端。这不是假想：
//!
//! - Web 端 WebGPU 的严格性比原生高，有些优化只能在后端里做
//! - Android 的 wgpu/Vulkan 有已知问题（v1 实测：SwiftShader 合成层
//!   不送交换链）
//! - 某些平台要原生后端才能零拷贝
//!
//! trait 的代价是一层虚调用，收益是 `render-core` 的渲染逻辑**一份代码
//! 跑所有后端**。
//!
//! # 对应的 VSG 概念
//!
//! | 本 crate | VSG |
//! | --- | --- |
//! | [`device::Gpu`] | `vsg::Device` |
//! | [`desc::TextureDesc`] | `vsg::ImageInfo` / `vsg::ImageView` 的描述部分 |
//! | [`desc::BufferDesc`] | `vsg::BufferInfo` |
//! | [`device::RenderPipelineDesc`] | `vsg::GraphicsPipeline` |
//!
//! # 平台无关
//!
//! 只依赖 `glam` / `bytemuck` / `thiserror`。不含 wgpu、窗口、IO。

#![deny(missing_docs)]

pub mod desc;
pub mod device;

pub use desc::{
    BufferDesc, BufferUsage, GpuError, RawVertex, TextureDesc, TextureFormat, TextureUsage,
    VertexAttribute, VertexFormat, VertexLayout, VertexStepMode, bytes_per_pixel, mip_level_count,
};
pub use device::{
    AdapterInfo, CompareFunction, CullMode, DepthState, Gpu, PrimitiveTopology, RenderPipelineDesc,
    attr,
};

#[cfg(test)]
mod tests {
    /// **本 crate 必须平台无关**（准则 6：三端共用同一份渲染逻辑）。
    ///
    /// 一旦这里出现 `cfg(target_*)`，就意味着「换个平台要改渲染代码」，
    /// 那 `render-core` 也就没法共用。
    #[test]
    fn 不得出现平台条件编译() {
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
            "render-gpu 不得有平台条件编译：\n{}",
            offenders.join("\n")
        );
    }

    /// **本 crate 不得依赖 wgpu**（否则抽象就白做了）。
    #[test]
    fn 不得依赖wgpu() {
        let manifest = concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml");
        let text = std::fs::read_to_string(manifest).expect("读 Cargo.toml");
        // 只看 [dependencies] 段（dev-dependencies 里出现是允许的，
        // 例如未来要用 naga 校验着色器）。
        let mut in_deps = false;
        for line in text.lines() {
            let t = line.trim();
            if t.starts_with('[') {
                in_deps = t == "[dependencies]";
                continue;
            }
            if in_deps && (t.starts_with("wgpu") || t.contains("wgpu ")) {
                panic!("render-gpu 的 [dependencies] 不得含 wgpu，实测行：{t}");
            }
        }
    }
}
