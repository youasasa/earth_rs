//! 影像图层：只描述「要拿什么」，不自己发请求。
//!
//! 对应 rocky `src/rocky/ImageLayer.h`。
//!
//! # 为什么 `request` 只返回「意图」
//!
//! Web 端只能用异步 `fetch`，原生端可以同步读文件。如果 `ImageLayer`
//! 自己发请求，就得为两种平台写两套实现——而它们除了「怎么拿字节」
//! 之外**完全一样**（拼 URL、算坐标、选层级）。
//!
//! 所以这里把职责切开：
//!
//! - `ImageLayer::request(key)` → 给出 [`ImageRequest`]（URL + 坐标）
//! - 真正去拿字节是 app 的事（Web 用 `fetch`，原生用阻塞 IO）
//! - 拿回来之后交给 [`ImageLayer::accept`] 解码/处理
//!
//! 这样三端共用同一份图层逻辑。见 `v2-architecture.md`
//! 「平台差异的收敛点」。

use crate::layer::{Layer, LayerError};
use geo_core::{Profile, TileKey};

/// 一次影像请求的「意图」。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageRequest {
    /// 要投给哪个瓦片。**注意**：可能不是最初的 key，而是
    /// `best_available_tile_key` 回退后的祖先。
    pub key: TileKey,
    /// 数据源能理解的地址（URL / 文件路径 / 内存键）。
    pub uri: String,
    /// 期望的像素边长（通常是 256）。
    pub tile_size: u32,
}

/// 解码后的影像（RGBA8，行优先，左上原点）。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedImage {
    /// 宽（像素）。
    pub width: u32,
    /// 高（像素）。
    pub height: u32,
    /// RGBA8 像素，长度必须是 `width * height * 4`。
    pub rgba: Vec<u8>,
}

impl DecodedImage {
    /// 校验尺寸与缓冲区长度一致。
    pub fn validate(&self) -> Result<(), LayerError> {
        let expect = (self.width as usize)
            .checked_mul(self.height as usize)
            .and_then(|p| p.checked_mul(4))
            .ok_or_else(|| LayerError::InvalidConfig("影像尺寸溢出".into()))?;
        if self.rgba.len() != expect {
            return Err(LayerError::InvalidConfig(format!(
                "影像缓冲区长度 {} 与尺寸 {}×{}×4 = {} 不符",
                self.rgba.len(),
                self.width,
                self.height,
                expect
            )));
        }
        Ok(())
    }

    /// 单色空白影像（诊断/占位用）。
    pub fn solid(width: u32, height: u32, rgba: [u8; 4]) -> Self {
        let n = (width as usize) * (height as usize);
        let mut buf = Vec::with_capacity(n * 4);
        for _ in 0..n {
            buf.extend_from_slice(&rgba);
        }
        Self {
            width,
            height,
            rgba: buf,
        }
    }
}

/// 影像图层。
///
/// 在 [`Layer`] 的基础上增加「怎么拿一张图」。
pub trait ImageLayer: Layer {
    /// 为某个瓦片生成请求。
    ///
    /// 返回 `None` 表示：这一块**不需要**请求（没有数据、或已被裁掉）。
    /// 这与「请求失败」是两回事——前者不该记成错误。
    ///
    /// 实现里应先调 `best_available_tile_key`，把 key 换成实际能拿到的
    /// 那一层，再拼 URI。
    fn request(&mut self, key: TileKey) -> Option<ImageRequest>;

    /// 收到数据后处理（解码 + 可选的处理）。
    ///
    /// 默认返回 `SourceUnavailable`，鼓励实现显式处理。
    /// 处理的**结果按 `request.key` 归位**，不要用最初的 key。
    fn accept(&mut self, req: &ImageRequest, bytes: &[u8]) -> Result<DecodedImage, LayerError>;

    /// 无数据区域的代表色（rocky 的 `noDataColor`）。
    ///
    /// 用于识别「这张图其实是空白占位」，避免把全黑/全透明贴上去。
    fn no_data_color(&self) -> Option<[u8; 4]> {
        None
    }

    /// 图层是否参与某个层级的渲染。
    ///
    /// 与 `may_have_data` 不同：后者问「这块有没有数据」，这里问
    /// 「这个层级要不要画这一层」（用于按缩放级别开关图层）。
    fn is_visible_at(&self, level: u32) -> bool {
        let (min, max) = self.level_range();
        level >= min && level <= max
    }

    /// 该图层偏好的剖分。
    ///
    /// 大多数影像服务是 Web Mercator（XYZ），而引擎内部多用 Geographic。
    /// 这个信息让缓存能提前知道要不要做坐标换算。
    fn preferred_profile(&self) -> Profile {
        self.profile()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn 影像缓冲长度校验() {
        let ok = DecodedImage {
            width: 2,
            height: 2,
            rgba: vec![0; 16],
        };
        assert!(ok.validate().is_ok());

        let bad = DecodedImage {
            width: 2,
            height: 2,
            rgba: vec![0; 15],
        };
        let err = bad.validate().unwrap_err();
        assert!(
            matches!(err, LayerError::InvalidConfig(_)),
            "长度不符应报 InvalidConfig，实际 {err:?}"
        );
    }

    #[test]
    fn 实色影像长度正确() {
        let img = DecodedImage::solid(4, 3, [10, 20, 30, 255]);
        assert_eq!(img.rgba.len(), 4 * 3 * 4);
        assert!(img.validate().is_ok());
    }

    /// 尺寸过大导致乘法溢出时不能 panic。
    #[test]
    fn 尺寸溢出返回错误() {
        let img = DecodedImage {
            width: u32::MAX,
            height: u32::MAX,
            rgba: Vec::new(),
        };
        assert!(img.validate().is_err(), "极大尺寸应返回错误而不是 panic");
    }
}
