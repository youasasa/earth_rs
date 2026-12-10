//! 引擎配置。
//!
//! # 为什么配置要在构造时完整校验
//!
//! 引擎的很多参数（颜色、预算、SSE 阈值）一旦非法，表现都不是崩溃，
//! 而是「画面偏暗」「请求永远发不出去」「LOD 一直停在最粗层」这类
//! 慢性问题。放在 `EngineConfig::validate` 里一次性拒绝，比在三个
//! 不同 crate 里各查一半要可靠。

use std::path::PathBuf;

use earth_formats::sphere::SphereSegments;
use earth_math::ellipsoid::Ellipsoid;
use earth_renderer::CapabilityTier;

use crate::EngineError;

/// 引擎配置。
#[derive(Debug, Clone, PartialEq)]
pub struct EngineConfig {
    /// 地球椭球。
    pub ellipsoid: Ellipsoid,
    /// 地球本体网格细分度。
    pub segments: SphereSegments,
    /// 地球基色（线性 RGBA）。
    pub base_color: [f32; 4],
    /// 期望的渲染能力档位（设备不支持时会自动降级）。
    pub capability_tier: CapabilityTier,
    /// 瓦片缓存字节上限。
    pub cache_bytes: u64,
    /// 同时进行的资源请求上限。
    pub max_in_flight: usize,
    /// 排队请求上限。
    pub max_queued: usize,
    /// 最大屏幕空间误差（像素），Cesium 默认 16。
    pub max_screen_space_error: f64,
    /// 等距圆柱影像 PPM 路径。
    ///
    /// `None`、文件不存在或文件损坏时，引擎自动回退到程序化离线底图，
    /// 而不是启动失败——这样 CI 与无网环境始终能编译、测试、出图。
    pub imagery_path: Option<PathBuf>,
}

impl EngineConfig {
    /// 构造并校验。
    pub fn new() -> Result<Self, EngineError> {
        let c = Self {
            ellipsoid: Ellipsoid::WGS84,
            segments: SphereSegments::default(),
            base_color: [0.20, 0.45, 0.75, 1.0],
            capability_tier: CapabilityTier::Basic,
            cache_bytes: 256 * 1024 * 1024,
            max_in_flight: 6,
            max_queued: 512,
            max_screen_space_error: 16.0,
            imagery_path: None,
        };
        c.validate()?;
        Ok(c)
    }

    /// 桌面开发默认配置。
    pub fn desktop() -> Self {
        Self::new().expect("默认配置恒合法")
    }

    /// 校验所有参数。
    pub fn validate(&self) -> Result<(), EngineError> {
        // 重新走一次 SphereSegments::new，防止有人用结构体字面量绕过校验
        SphereSegments::new(self.segments.lon, self.segments.lat)?;
        for (i, c) in self.base_color.iter().enumerate() {
            if !c.is_finite() || !(0.0..=1.0).contains(c) {
                return Err(EngineError::InvalidConfig(format!(
                    "base_color[{i}] = {c} 超出 [0,1]"
                )));
            }
        }
        if !self.ellipsoid.semi_major.is_finite()
            || !self.ellipsoid.semi_minor.is_finite()
            || self.ellipsoid.semi_major <= 0.0
            || self.ellipsoid.semi_minor <= 0.0
            || self.ellipsoid.semi_minor > self.ellipsoid.semi_major
        {
            return Err(EngineError::InvalidConfig("椭球参数非法".into()));
        }
        if self.cache_bytes == 0 || self.max_in_flight == 0 || self.max_queued == 0 {
            return Err(EngineError::InvalidConfig(
                "缓存字节 / 并发 / 排队上限都必须非零".into(),
            ));
        }
        if !self.max_screen_space_error.is_finite() || self.max_screen_space_error <= 0.0 {
            return Err(EngineError::InvalidConfig(
                "最大屏幕空间误差必须为正的有限数".into(),
            ));
        }
        Ok(())
    }

    /// 设置网格细分度。
    pub fn with_segments(mut self, segments: SphereSegments) -> Result<Self, EngineError> {
        self.segments = segments;
        self.validate()?;
        Ok(self)
    }

    /// 设置基色。
    pub fn with_color(mut self, color: [f32; 4]) -> Result<Self, EngineError> {
        self.base_color = color;
        self.validate()?;
        Ok(self)
    }

    /// 设置流式预算。
    pub fn with_streaming_budget(
        mut self,
        cache_bytes: u64,
        max_in_flight: usize,
        max_queued: usize,
    ) -> Result<Self, EngineError> {
        self.cache_bytes = cache_bytes;
        self.max_in_flight = max_in_flight;
        self.max_queued = max_queued;
        self.validate()?;
        Ok(self)
    }

    /// 构造 [`earth_streaming::ResourceBudget`] 所需的三元组。
    pub fn budget_params(&self) -> (u64, usize, usize) {
        (self.cache_bytes, self.max_in_flight, self.max_queued)
    }

    /// 指定等距圆柱影像 PPM 文件。
    ///
    /// 路径本身不做校验：数据可能还没下载，或用户只想先跑起来看看。
    /// 真正的加载与回退在 [`crate::Engine::new`] 里完成，并把结果写入
    /// `Engine::diagnostics()`。
    pub fn with_imagery_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.imagery_path = Some(path.into());
        self
    }
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self::desktop()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn 默认配置合法() {
        let c = EngineConfig::desktop();
        c.validate().unwrap();
        assert_eq!(c.budget_params().0, 256 * 1024 * 1024);
        assert_eq!(c.max_screen_space_error, 16.0);
    }

    #[test]
    fn 非法颜色被拒绝() {
        let c = EngineConfig::desktop();
        assert!(c.clone().with_color([1.5, 0.0, 0.0, 1.0]).is_err());
        assert!(c.clone().with_color([f32::NAN, 0.0, 0.0, 1.0]).is_err());
        assert!(c.clone().with_color([-0.1, 0.0, 0.0, 1.0]).is_err());
    }

    #[test]
    fn 零预算被拒绝() {
        let c = EngineConfig::desktop();
        assert!(c.clone().with_streaming_budget(0, 1, 1).is_err());
        assert!(c.clone().with_streaming_budget(100, 0, 1).is_err());
        assert!(c.clone().with_streaming_budget(100, 1, 0).is_err());
    }

    #[test]
    fn 非法细分度被拒绝() {
        let c = EngineConfig::desktop();
        let bad = SphereSegments { lon: 2, lat: 2 };
        assert!(
            c.with_segments(bad).is_err(),
            "结构体字面量绕过校验也应被拦住"
        );
    }

    #[test]
    fn 非法椭球被拒绝() {
        let mut c = EngineConfig::desktop();
        c.ellipsoid = Ellipsoid {
            semi_major: -1.0,
            semi_minor: 1.0,
        };
        assert!(c.validate().is_err());
    }

    #[test]
    fn 合法修改可通过() {
        let c = EngineConfig::desktop()
            .with_segments(SphereSegments::new(96, 48).unwrap())
            .unwrap()
            .with_color([0.1, 0.2, 0.3, 1.0])
            .unwrap()
            .with_streaming_budget(1024, 2, 8)
            .unwrap();
        assert_eq!(c.segments.lon, 96);
        assert_eq!(c.budget_params(), (1024, 2, 8));
    }

    #[test]
    fn sse阈值必须为正有限数() {
        let mut c = EngineConfig::desktop();
        c.max_screen_space_error = 0.0;
        assert!(c.validate().is_err());
        c.max_screen_space_error = f64::INFINITY;
        assert!(c.validate().is_err());
    }

    #[test]
    fn 影像路径不影响配置合法性() {
        let c = EngineConfig::desktop();
        assert!(c.imagery_path.is_none());
        let c = c.with_imagery_path("assets/earth_equirect.ppm");
        assert_eq!(
            c.imagery_path.as_deref(),
            Some(std::path::Path::new("assets/earth_equirect.ppm"))
        );
        c.validate().unwrap();
    }
}
