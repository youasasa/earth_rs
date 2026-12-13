//! `render-wgpu` — `render-gpu` trait 的 wgpu 31 实现。
//!
//! # 三端共用
//!
//! 同一份代码跑原生（Vulkan/Metal/DX12）和 Web（WebGPU）。**不含任何
//! `cfg(target_*)`** —— 平台差异交给调用方：
//!
//! - 异步 initial 化：本 crate 只给 `async fn`，桌面 app 用 `pollster`，
//!   Web app 用 `wasm_bindgen_futures::spawn_local`
//! - 窗口/表面：由 app 创建 `wgpu::Surface` 后传进来
//!
//! # 为什么把 wgpu 挡在这一层
//!
//! 上一层的 `render-core` 只认识 `render_gpu::Gpu` trait。将来要换后端
//! （比如 Android 上改用原生 Vulkan），只需要再加一个实现，`render-core`
//! 一行不改。
//!
//! # 对应的 VSG 概念
//!
//! 对应 VSG 的 Vulkan 后端实现（`vsg::Device` 的 Vulkan 实现）。

#![deny(missing_docs)]

pub mod backend;
pub mod format;

pub use backend::{WgpuGpu, from_wgpu_format};
pub use format::{
    to_wgpu_compare, to_wgpu_cull, to_wgpu_format, to_wgpu_topology, to_wgpu_vertex_format,
};

#[cfg(test)]
mod tests {
    /// **本 crate 不得出现平台条件编译。**
    ///
    /// 这是「三端共用同一份渲染实现」的前提。一旦这里出现
    /// `cfg(target_arch)`，就意味着桌面/Web 走不同代码路径——
    /// 那 v1 「原生绿、Web 黑」的坑会必然重现。
    ///
    /// 允许的例外：`cfg(test)`（测试模块）。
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
            "render-wgpu 不得有平台条件编译（应把差异推给调用方）：\n{}",
            offenders.join("\n")
        );
    }

    /// 后端实现的 `Gpu` trait 已被 `impl`，且编译期类型正确。
    ///
    /// 不做运行期检查（需要真 GPU）；这一条只验证「trait 被实现了」
    /// 这个编译期事实，防止有人改 trait 后忘同步实现。
    #[test]
    fn 实现了gpu_trait() {
        fn assert_impl<T: render_gpu::Gpu>() {}
        assert_impl::<super::WgpuGpu>();
    }
}
