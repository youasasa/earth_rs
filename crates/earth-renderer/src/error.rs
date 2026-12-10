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
}

impl RenderError {
    /// 构造初始化错误。
    pub fn init(stage: InitStage, reason: impl Into<String>) -> Self {
        Self::Init {
            stage,
            reason: reason.into(),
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
}
