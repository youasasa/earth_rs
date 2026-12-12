//! 渲染层错误。
//!
//! # 为什么把阶段写进错误
//!
//! wgpu 初始化有五步（Instance → Surface → Adapter → Device → Configure），
//! 每步都可能失败。只报「初始化失败」等于没报错——
//! 用户看到的是黑屏，开发看到的是无从下手的日志。
//!
//! 所以 [`RenderError::Init`] 强制携带 [`InitStage`]，
//! 让「卡在哪一步」变成类型信息而不是靠猜。

use thiserror::Error;

/// 设备初始化的阶段。
///
/// 顺序即实际执行顺序，便于按阶段定位问题。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InitStage {
    /// 创建 wgpu Instance。
    Instance,
    /// 创建 Surface（窗口句柄绑定）。
    Surface,
    /// 请求 Adapter（物理设备）。
    Adapter,
    /// 请求 Device 与 Queue（逻辑设备）。
    Device,
    /// 配置 Surface（格式、尺寸、呈现模式）。
    Configure,
}

impl InitStage {
    /// 人类可读名称，用于日志与错误信息。
    pub fn label(self) -> &'static str {
        match self {
            Self::Instance => "创建 Instance",
            Self::Surface => "创建 Surface",
            Self::Adapter => "请求 Adapter",
            Self::Device => "请求 Device",
            Self::Configure => "配置 Surface",
        }
    }
}

impl std::fmt::Display for InitStage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.label())
    }
}

/// 渲染层错误。
#[derive(Debug, Error)]
pub enum RenderError {
    /// 初始化在某个阶段失败。
    #[error("初始化失败（{stage}）：{reason}")]
    Init {
        /// 失败阶段。
        stage: InitStage,
        /// 具体原因，尽量包含 wgpu 原始信息。
        reason: String,
    },

    /// 设备请求的能力不被支持。
    ///
    /// 与 [`RenderError::Init`] 区分：这不是设备坏了，
    /// 而是我们要求的 feature / limit 超出了它的能力。
    /// 调用方可以据此降级到更低的渲染路径。
    #[error("设备不支持所需能力：{what}")]
    UnsupportedCapability {
        /// 缺失的能力名称。
        what: String,
    },

    /// Surface 尺寸为零或不可用，本帧应跳过绘制。
    ///
    /// 这不是错误，是正常状态（窗口最小化、切到后台）。
    /// 单独成变体是为了让调用方能安全地「跳过而不是崩溃」。
    #[error("Surface 暂不可用：{0}")]
    SurfaceUnavailable(String),

    /// 缓冲区或纹理上传失败。
    #[error("资源上传失败：{0}")]
    Upload(String),

    /// 引用了已释放或从未创建的资源句柄。
    #[error("无效资源句柄：{0}")]
    InvalidHandle(String),

    /// **wgpu 校验失败**（着色器编译不过、绑定不匹配、附件状态冲突……）。
    ///
    /// # 为什么单独成变体
    ///
    /// 这类失败在 wgpu 的默认路径下是**静默的**：它只调一次
    /// `on_uncaptured_error`（本项目的实现是 `log::error!`），
    /// 随后相关 draw / pipeline 直接失效。没装 logger 的环境里
    /// 就表现为「画面全黑、零报错」。
    ///
    /// 项目里实际踩过：把 `earth.wgsl` 的 `encode_for_target` 搬到独立
    /// 着色器模块，漏了 `camera` 的绑定声明，naga 报
    /// `no definition in scope for identifier: camera`，
    /// 而屏幕只是全黑——排查了四轮才定位。
    ///
    /// 把校验错误做成显式变体，调用方（尤其测试）就能把它当失败处理，
    /// 而不是依赖「有没有人装了 logger」这种环境前提。
    #[error("{what} 校验失败：{detail}")]
    Validation {
        /// 失败的操作描述（例如「创建星空着色器」）。
        what: String,
        /// wgpu 的原始错误文本。
        detail: String,
    },
}

impl RenderError {
    /// 构造初始化错误。
    pub fn init(stage: InitStage, reason: impl Into<String>) -> Self {
        Self::Init {
            stage,
            reason: reason.into(),
        }
    }

    /// 构造校验错误。
    ///
    /// `what` 应说明**在做什么**（不是「出错了」），
    /// 这样日志里能直接看出是哪一步的着色器/管线。
    pub fn validation(what: impl Into<String>, detail: impl Into<String>) -> Self {
        Self::Validation {
            what: what.into(),
            detail: detail.into(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn 错误信息包含阶段() {
        let e = RenderError::init(InitStage::Adapter, "没有可用的图形后端");
        let s = e.to_string();
        assert!(s.contains("请求 Adapter"), "应含阶段名：{s}");
        assert!(s.contains("没有可用的图形后端"), "应含原因：{s}");
    }

    #[test]
    fn 所有阶段都有标签() {
        for stage in [
            InitStage::Instance,
            InitStage::Surface,
            InitStage::Adapter,
            InitStage::Device,
            InitStage::Configure,
        ] {
            assert!(!stage.label().is_empty());
        }
    }

    #[test]
    fn 能力不足与初始化失败可区分() {
        let cap = RenderError::UnsupportedCapability {
            what: "PUSH_CONSTANTS".into(),
        };
        assert!(matches!(cap, RenderError::UnsupportedCapability { .. }));
        // 调用方靠这个区分「降级」还是「放弃」
    }

    /// 校验错误必须同时说清「在做什么」和「wgpu 说了什么」。
    ///
    /// # 这条测的是一个真实的排查成本
    ///
    /// 着色器编译失败时 wgpu 只给出一句 naga 原文
    /// （`no definition in scope for identifier: camera`），
    /// 单看它不知道是哪个着色器、哪一步。加上 `what` 之后
    /// 日志能直接定位到 `创建星空着色器`。
    #[test]
    fn 校验错误带操作描述与原文() {
        let e = RenderError::validation(
            "创建星空着色器",
            "no definition in scope for identifier: `camera`",
        );
        let s = e.to_string();
        assert!(s.contains("创建星空着色器"), "应含操作描述：{s}");
        assert!(s.contains("`camera`"), "应含 wgpu 原文：{s}");
        assert!(
            matches!(e, RenderError::Validation { .. }),
            "必须是 Validation 变体，调用方靠它区分「可降级」与「代码有 bug」"
        );
    }
}
