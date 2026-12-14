//! `render-scene` — 把场景图画到 GPU。
//!
//! # 定位
//!
//! 「怎么画」是通用的（桌面/Web/Android 一样），「拿到画布」是平台
//! 相关的。本 crate 只管前者：
//!
//! - 三端共用：管线、绑定、深度缓冲、绘制调用
//! - 平台相关（交给 app）：创建窗口、surface、每帧取纹理
//!
//! # 为什么单独一个 crate 而不是塞进 `render-wgpu`
//!
//! `render-wgpu` 是**后端实现**（`Gpu` trait 的 wgpu 版），它不该认识
//! 场景图。否则将来加第二个后端时，场景绘制逻辑又要重写一遍。
//!
//! 分层：
//!
//! ```text
//! render-core（场景图）
//!       ↓
//! render-scene（怎么画）  ← 本 crate
//!       ↓
//! render-wgpu（wgpu 后端）+ render-gpu（抽象）
//! ```

#![deny(missing_docs)]

pub mod offscreen;
pub mod renderer;
pub mod texture;

pub use offscreen::{
    FrameMetrics, frame_metrics, render_to_buffer, render_to_buffer_with_textures,
};
pub use renderer::{FrameContext, SceneRenderer, SceneRendererStats};
pub use texture::{GpuTexture, TextureUploadError, upload_texture};

#[cfg(test)]
mod tests {
    /// **本 crate 不得有平台条件编译**（三端共用同一份绘制逻辑）。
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
            "render-scene 不得有平台条件编译：\n{}",
            offenders.join("\n")
        );
    }

    /// 着色器里**不得出现裸 `textureSample(`**（WebGPU 严格性）。
    ///
    /// 实测 naga 31 不拦这种写法，所以必须靠源码扫描兜底。
    #[test]
    fn 着色器不用裸texturesample() {
        let src = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/src/renderer.rs"))
            .expect("读 renderer.rs");
        // 只看 WGSL 常量里的内容（以 `r#"` 开头的段落）。
        for line in src.lines() {
            let t = line.trim();
            if t.starts_with("//") {
                continue;
            }
            assert!(
                !t.contains("textureSample("),
                "发现裸 textureSample（应改用 textureSampleLevel）：{t}"
            );
        }
    }
}
