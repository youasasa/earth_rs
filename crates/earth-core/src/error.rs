//! 跨 crate 的错误与诊断。
//!
//! # 设计取舍
//!
//! 这里**不**试图定义一个穷尽所有情况的巨型错误枚举。那种枚举会随项目膨胀到
//! 上百个变体，每个 crate 都要 `use` 全部，最终谁都不敢改。
//!
//! 取而代之：
//! - [`EarthError`] 只描述**跨层可见的失败类别**（解析、IO、GPU、坐标、预算）。
//! - 每个 crate 用自己的 `thiserror` 枚举表达细节，通过 `#[from]` 挂到对应类别下。
//! - [`Diagnostic`] 承载“不致命但需要告知”的情况，例如
//!   “这个 tileset 用了未知可选扩展，已忽略”。

use thiserror::Error;

/// 诊断级别。
///
/// 区分 `Warning` 与 `Info` 的意义：前者意味着“数据可能显示不正确”，
/// 后者只是“我们做了个降级决定”。混在一起会让日志失去信噪比。
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum DiagnosticLevel {
    /// 纯信息，例如“使用了备用影像源”。
    Info,
    /// 数据可能不完整或不准确，但引擎继续工作。
    Warning,
    /// 已按明确降级策略处理，但输出会与基线不同。
    Degraded,
}

impl DiagnosticLevel {
    /// 单字符标记，便于日志前缀。
    pub fn marker(self) -> &'static str {
        match self {
            Self::Info => "i",
            Self::Warning => "!",
            Self::Degraded => "~",
        }
    }
}

/// 一条诊断信息。
///
/// `path` 指向数据来源（URL、文件路径、tile 坐标），
/// 让用户能定位到“哪个资产的哪一部分出问题”，而不是只有一句错误。
#[derive(Debug, Clone)]
pub struct Diagnostic {
    /// 级别。
    pub level: DiagnosticLevel,
    /// 简短原因。
    pub message: String,
    /// 相关路径或标识；可能为空。
    pub path: Option<String>,
}

impl Diagnostic {
    /// 创建诊断。
    pub fn new(level: DiagnosticLevel, message: impl Into<String>) -> Self {
        Self {
            level,
            message: message.into(),
            path: None,
        }
    }

    /// 附加路径。
    pub fn with_path(mut self, path: impl Into<String>) -> Self {
        self.path = Some(path.into());
        self
    }

    /// 快捷构造：警告。
    pub fn warn(message: impl Into<String>) -> Self {
        Self::new(DiagnosticLevel::Warning, message)
    }

    /// 快捷构造：降级。
    pub fn degraded(message: impl Into<String>) -> Self {
        Self::new(DiagnosticLevel::Degraded, message)
    }

    /// 快捷构造：信息。
    pub fn info(message: impl Into<String>) -> Self {
        Self::new(DiagnosticLevel::Info, message)
    }
}

impl std::fmt::Display for Diagnostic {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "[{}] {}", self.level.marker(), self.message)?;
        if let Some(path) = &self.path {
            write!(f, " ({path})")?;
        }
        Ok(())
    }
}

/// 跨层可见的失败类别。
///
/// 注意每个变体都是**带上下文的**：只报 `ParseError` 而不说哪个文件，
/// 在生产环境里等于没有报错。
#[derive(Debug, Error)]
pub enum EarthError {
    /// 数据格式解析失败。
    #[error("解析失败：{reason}")]
    Parse {
        /// 失败原因。
        reason: String,
        /// 来源路径。
        source_path: Option<String>,
    },

    /// 资源获取失败（网络、文件系统）。
    #[error("资源获取失败：{reason}")]
    Fetch {
        /// 失败原因。
        reason: String,
        /// 请求的 URL 或路径。
        url: String,
    },

    /// GPU 资源或管线创建失败。
    #[error("GPU 错误：{0}")]
    Gpu(String),

    /// 坐标或几何计算失败（例如把地心点反算成经纬度）。
    #[error("坐标计算失败：{0}")]
    Coordinate(String),

    /// 超出预算（内存、纹理、绘制调用数）。
    #[error("资源预算超限：{what} 需要 {needed}，上限 {limit}")]
    Budget {
        /// 资源种类。
        what: &'static str,
        /// 需求量。
        needed: u64,
        /// 上限。
        limit: u64,
    },

    /// 平台能力不足（例如 Web 环境缺少某 feature）。
    #[error("平台能力不足：{0}")]
    Capability(String),

    /// 数据要求的必需扩展未被支持。
    ///
    /// 与 [`EarthError::Parse`] 区分：这不是数据坏了，而是我们能力不够。
    /// 调用方可以据此决定是报错还是跳过该瓦片。
    #[error("缺少必需扩展 {extension}：{context}")]
    UnsupportedRequiredExtension {
        /// 扩展名称。
        extension: String,
        /// 出现位置。
        context: String,
    },
}

impl EarthError {
    /// 构造解析错误并附带来源。
    pub fn parse(reason: impl Into<String>, source_path: impl Into<String>) -> Self {
        Self::Parse {
            reason: reason.into(),
            source_path: Some(source_path.into()),
        }
    }

    /// 构造获取错误。
    pub fn fetch(reason: impl Into<String>, url: impl Into<String>) -> Self {
        Self::Fetch {
            reason: reason.into(),
            url: url.into(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn 诊断显示含路径() {
        let d = Diagnostic::warn("未知可选扩展").with_path("tiles/0/0/0.b3dm");
        let s = d.to_string();
        assert!(s.contains('!'));
        assert!(s.contains("tiles/0/0/0.b3dm"));
    }

    #[test]
    fn 级别可排序() {
        // Info < Warning < Degraded，便于按严重度过滤
        assert!(DiagnosticLevel::Info < DiagnosticLevel::Warning);
        assert!(DiagnosticLevel::Warning < DiagnosticLevel::Degraded);
    }

    #[test]
    fn 必需扩展错误与解析错误可区分() {
        let e = EarthError::UnsupportedRequiredExtension {
            extension: "EXT_meshopt_compression".into(),
            context: "model.glb".into(),
        };
        assert!(matches!(
            e,
            EarthError::UnsupportedRequiredExtension { .. }
        ));
        // Display 里必须出现扩展名，否则日志无法排查
        assert!(e.to_string().contains("EXT_meshopt_compression"));
    }
}
