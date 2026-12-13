//! `geo-render` — 渲染层：瓦片网格、着色器、GPU 抽象。
//!
//! 对应 rocky `src/rocky/vsg/`（几何与顶点格式的组织方式）与 `Geometry.cpp`：
//! 只抄**职责划分**，不抄 C++ 语法。
//!
//! # 本层最核心的改动（相对 v1）
//!
//! v1 在 CPU 上逐像素重投影（Mercator → 等距圆柱），每张瓦片
//! 25600~102400 像素 × 双线性采样，52 张就是 1300 万次采样/帧 —— 这是帧率
//! 崩溃的**结构性**原因（`docs/design/v1-lessons.md` 第十节）。
//!
//! v2 把变换放到 GPU（与 Cesium 一致）：
//!
//! - 顶点 UV 用**等距圆柱的全局 UV**（[`mesh::Vertex::uv`]）；
//! - 片元里把 v 换算成墨卡托的 v 再采样（[`EARTH_WGSL`]，公式见
//!   [`shader::equirect_v_to_mercator_v`]）；
//! - CPU 侧零重投影，每张瓦片只上传一张原图。
//!
//! # 硬约束
//!
//! - **不 import `wgpu` / `winit` / `web-sys`**，不出现 `#[cfg(target_*)]`。
//!   三端（Windows / Web / Android）共用这一份代码，GPU 调用留在各 app 里。
//!   有测试扫源码（见 `purity` 模块）。
//! - 不用 `unsafe`（workspace 级 `deny`）。
//! - 公开项必须有文档（`#![deny(missing_docs)]`）。
//!
//! # 模块
//!
//! - [`mesh`] — 网格生成（顶点、索引、裙边、顶点布局）
//! - [`shader`] — 等距圆柱 UV ↔ 墨卡托 UV 的换算（着色器公式的 CPU 镜像）
//! - [`uniform`] — uniform 结构与 WGSL 的字节布局契约
//! - [`gpu`] — GPU 抽象：数据契约 + [`GpuBackend`] 关联类型（不绑定 wgpu）

#![deny(missing_docs)]

pub mod gpu;
pub mod mesh;
pub mod shader;
pub mod uniform;

pub use gpu::{GpuBackend, PipelineDesc, earth_pipeline};
pub use mesh::{Mesh, TileMeshOptions, Vertex, build_tile_mesh};
pub use uniform::{FrameUniform, TileUniform};

/// 地球瓦片的 WGSL 源码（`src/shaders/earth.wgsl`）。
///
/// 编译期嵌入，app 直接 `device.create_shader_module(wgpu::ShaderModuleDescriptor {
/// source: wgpu::ShaderSource::Wgsl(EARTH_WGSL.into()), .. })`。
///
/// 绑定布局见 [`gpu::EARTH_BINDINGS`]，uniform 布局见 [`uniform`]。
pub const EARTH_WGSL: &str = include_str!("shaders/earth.wgsl");

#[cfg(test)]
mod purity {
    /// **本 crate 必须完全平台无关。**
    ///
    /// 一旦这里出现 `cfg(target_*)` 或 `wgpu`/`winit`/`web_sys` 的 import，
    /// 三端共用同一份渲染逻辑的约束就破了（`docs/design/v2-architecture.md`
    /// 「平台差异的收敛点只有两处」）。这条测试扫源码，判据是「命中零次」。
    ///
    /// 只查**代码行**：注释与文档里大量提到 wgpu（那是必要的说明），
    /// 所以先去掉注释再查。
    #[test]
    fn 不得出现平台相关代码() {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/src");
        let mut offenders = Vec::new();
        for entry in std::fs::read_dir(dir).expect("读 src 目录") {
            let path = entry.expect("目录项").path();
            if path.extension().is_none_or(|e| e != "rs") {
                continue;
            }
            let text = std::fs::read_to_string(&path).expect("读文件");
            // 跳过本测试模块本身（它的字符串字面量里必然出现被查的关键词）。
            let mut in_test_mod = false;
            for (i, line) in text.lines().enumerate() {
                let code = line.trim_start();
                if code.starts_with("mod purity") {
                    in_test_mod = true;
                }
                if in_test_mod {
                    continue;
                }
                if code.starts_with("//") {
                    continue;
                }
                for needle in [
                    "cfg(target_",
                    "cfg(not(target_",
                    "wgpu::",
                    "use wgpu",
                    "winit",
                    "web_sys",
                    "web-sys",
                ] {
                    if code.contains(needle) {
                        offenders.push(format!(
                            "{}:{}: {needle} ← {}",
                            path.display(),
                            i + 1,
                            line.trim()
                        ));
                    }
                }
            }
        }
        assert!(
            offenders.is_empty(),
            "geo-render 不得出现平台相关代码（它会破坏三端共用）：\n{}",
            offenders.join("\n")
        );
    }
}

#[cfg(test)]
mod wgsl_validation {
    use super::EARTH_WGSL;

    /// 用 naga（wgpu 自己的着色器前端）**真的解析并校验**一遍 `earth.wgsl`。
    ///
    /// 为什么值得引入这个 dev 依赖（准则 3）：v1 的两次「原生绿、Web 黑」
    /// 都是编译期错误 —— 非一致控制流里的隐含 LOD、漏了 `@group/@binding`。
    /// 纯文本扫描抓不住，只有真正的 WGSL 前端能。
    fn validate(src: &str) -> Result<naga::valid::ModuleInfo, String> {
        let module = naga::front::wgsl::parse_str(src)
            .map_err(|e| format!("解析失败：\n{}", e.emit_to_string(src)))?;
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        );
        validator
            .validate(&module)
            .map_err(|e| format!("校验失败：{e:?}"))
    }

    /// 着色器必须能通过 naga 的解析 + 校验，且两个入口都在。
    #[test]
    fn earth着色器通过naga校验() {
        // 校验会检查入口签名、绑定、类型对齐、一致控制流等（v1 踩过的坑全在这）。
        let _info = validate(EARTH_WGSL).expect("earth.wgsl 必须能通过 naga 校验");
        let module = naga::front::wgsl::parse_str(EARTH_WGSL).expect("再解析一次");
        let mut stages: Vec<(String, naga::ShaderStage)> = module
            .entry_points
            .iter()
            .map(|e| (e.name.clone(), e.stage))
            .collect();
        stages.sort_by(|a, b| a.0.cmp(&b.0));
        assert_eq!(
            stages,
            vec![
                ("fs_main".to_string(), naga::ShaderStage::Fragment),
                ("vs_main".to_string(), naga::ShaderStage::Vertex),
            ],
            "入口函数必须是 vs_main / fs_main"
        );
    }

    /// **对照实验：naga 31 不校验「隐含 LOD 采样落在非一致控制流里」这条**。
    ///
    /// 实测（四种形态全部通过校验：`if` 分支内赋值 / `if` 分支内 `let` /
    /// 参与乘法 / 分支内 `return`）：naga 与原生 DX12/Vulkan 一样**宽容**。
    /// 而 Chrome/Tint 会直接判编译失败 —— 这正是 v1「`cargo test` 全绿、Web
    /// 全黑」的机制。
    ///
    /// 这条测试钉住这个事实，有两个作用：
    ///
    /// 1. 说明为什么必须有**源码扫描**（[`crate::shader`] 里的
    ///    `不得出现裸的texture_sample调用`）兜底 —— 只靠 naga 校验是不够的；
    /// 2. 哪天 naga 开始报这条错，这里会变红，提醒我们「守卫变强了，
    ///    可以放宽文本扫描」。
    #[test]
    fn naga当前不校验非一致控制流里的隐含lod采样() {
        let good = "let color = textureSampleLevel(tile_texture, tile_sampler, tile_texture_uv(in.uv), 0.0);";
        assert!(
            EARTH_WGSL.contains(good),
            "着色器结构变了，请同步这条对照实验"
        );
        let bad = concat!(
            "var color = vec4<f32>(0.0, 0.0, 0.0, 1.0);\n    ",
            "if (in.uv.x >= 0.0) {\n        ",
            "color = textureSample(tile_texture, tile_sampler, tile_texture_uv(in.uv));\n    }"
        );
        let mutated = EARTH_WGSL.replace(good, bad);
        let result = validate(&mutated);
        assert!(
            result.is_ok(),
            "naga 开始校验这条了（守卫变强）：请更新本测试的结论，并确认源码扫描仍然必要。实际：{result:?}"
        );
    }

    /// 源码扫描是「非一致控制流里的隐含 LOD」唯一可自动化的兜底。
    ///
    /// 与上面那条对照实验配对：naga 放过，文本扫描必须抓住。
    #[test]
    fn 源码扫描能抓住隐含lod采样() {
        let good = "textureSampleLevel(tile_texture, tile_sampler, tile_texture_uv(in.uv), 0.0)";
        let mutated = EARTH_WGSL.replace(good, "textureSample(tile_texture, tile_sampler, in.uv)");
        let code = crate::shader::layout_probe::strip_comments(&mutated);
        assert!(
            code.lines().any(|l| l.contains("textureSample(")),
            "变异后的源码应当被扫描命中（否则守卫无效）"
        );
    }

    /// 漏掉 `@group/@binding` 的独立 WGSL 模块必须被拒绝（v1 的
    /// 「no definition in scope」）。这条同样是守卫自检。
    #[test]
    fn naga会拒绝缺少绑定声明的着色器() {
        let mutated = EARTH_WGSL.replace(
            "@group(0) @binding(0) var<uniform> frame: Frame;",
            "// 故意删掉绑定声明",
        );
        let err = validate(&mutated).expect_err("naga 必须拒绝缺少绑定的变异体");
        assert!(
            err.contains("no definition") || err.contains("undeclared"),
            "错误信息应指出变量未定义，实际：{err}"
        );
    }
}
