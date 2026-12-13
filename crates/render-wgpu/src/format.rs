//! 格式映射：`render-gpu` 的格式 ↔ `wgpu::TextureFormat`。
//!
//! # 为什么单独一个文件
//!
//! 映射表看着简单，错了后果严重：
//!
//! - `Rgba8UnormSrgb` 写成 `Rgba8Unorm` → 影像整体偏亮（v1 实测 128 的
//!   贴图：sRGB→94，Unorm→139）
//! - `Bgra8Unorm` 与 `Bgra8UnormSrgb` 混用 → 颜色偏亮/偏暗
//! - 深度格式写错 → 创建管线失败，错误信息只有「格式不匹配」
//!
//! 所以映射集中在一处，并有测试逐项比对。

use render_gpu::{CompareFunction, CullMode, PrimitiveTopology, TextureFormat};

/// `render-gpu` 格式 → wgpu 格式。
pub fn to_wgpu_format(f: TextureFormat) -> wgpu::TextureFormat {
    match f {
        TextureFormat::Rgba8Unorm => wgpu::TextureFormat::Rgba8Unorm,
        TextureFormat::Rgba8UnormSrgb => wgpu::TextureFormat::Rgba8UnormSrgb,
        TextureFormat::Bgra8Unorm => wgpu::TextureFormat::Bgra8Unorm,
        TextureFormat::Bgra8UnormSrgb => wgpu::TextureFormat::Bgra8UnormSrgb,
        TextureFormat::Depth32Float => wgpu::TextureFormat::Depth32Float,
        TextureFormat::Depth24PlusStencil8 => wgpu::TextureFormat::Depth24PlusStencil8,
    }
}

/// 比较函数 → wgpu。
pub fn to_wgpu_compare(c: CompareFunction) -> wgpu::CompareFunction {
    match c {
        CompareFunction::Less => wgpu::CompareFunction::Less,
        CompareFunction::LessEqual => wgpu::CompareFunction::LessEqual,
        CompareFunction::Greater => wgpu::CompareFunction::Greater,
        CompareFunction::GreaterEqual => wgpu::CompareFunction::GreaterEqual,
        CompareFunction::Always => wgpu::CompareFunction::Always,
        CompareFunction::Never => wgpu::CompareFunction::Never,
    }
}

/// 图元类型 → wgpu。
pub fn to_wgpu_topology(t: PrimitiveTopology) -> wgpu::PrimitiveTopology {
    match t {
        PrimitiveTopology::TriangleList => wgpu::PrimitiveTopology::TriangleList,
        PrimitiveTopology::TriangleStrip => wgpu::PrimitiveTopology::TriangleStrip,
        PrimitiveTopology::LineList => wgpu::PrimitiveTopology::LineList,
        PrimitiveTopology::LineStrip => wgpu::PrimitiveTopology::LineStrip,
        PrimitiveTopology::PointList => wgpu::PrimitiveTopology::PointList,
    }
}

/// 剔除模式 → wgpu 的 `front_face` + `cull_mode`。
///
/// 返回 `(front_face, cull_mode)`。
///
/// # `front_face` 用 `Ccw`
///
/// 我们的几何按右手坐标系生成：从物体外部看顶点逆时针（几何法线 =
/// `(v1-v0) × (v2-v0)` 指向外侧），所以配 `FrontFace::Ccw` + 剔除
/// `Back` 是正确的——外表面被保留、内表面被剔除。
///
/// # 这里踩过一次误判，记下来避免重犯
///
/// 现象：立方体看起来"缺了一个面"。我当时推断是 WebGPU 视口 Y 轴向下
/// 让屏幕缠绕反转，于是改成 `FrontFace::Cw`。**结果更糟**——画面变成
/// 能看穿立方体、看到内壁。
///
/// 真正的原因是**立方体在旋转**：转到某些角度时只有一个面朝相机
/// （实测 t=3s 只有 +Y、t=5s 只有 +Z），看起来就像"缺面"。
///
/// 教训：**画面异常先排除「场景本身的动态状态」，再怀疑管线配置**。
/// 只画一帧静止的场景（`--screenshot` 会转 8 帧）比盯着动画看可靠。
pub fn to_wgpu_cull(c: CullMode) -> (wgpu::FrontFace, Option<wgpu::Face>) {
    match c {
        CullMode::None => (wgpu::FrontFace::Ccw, None),
        CullMode::Back => (wgpu::FrontFace::Ccw, Some(wgpu::Face::Back)),
        CullMode::Front => (wgpu::FrontFace::Ccw, Some(wgpu::Face::Front)),
    }
}

/// wgpu 格式是否 sRGB 编码。
///
/// # 为什么不用 `wgpu::TextureFormat::is_srgb()`
///
/// wgpu 31 没有这个方法。而且新版本把「颜色空间」从格式里独立出来了
/// （`SurfaceColorSpace`），所以要按格式显式判断。
pub fn wgpu_format_is_srgb(f: wgpu::TextureFormat) -> bool {
    matches!(
        f,
        wgpu::TextureFormat::Rgba8UnormSrgb | wgpu::TextureFormat::Bgra8UnormSrgb
    )
}

/// 顶点格式 → wgpu。
pub fn to_wgpu_vertex_format(f: render_gpu::VertexFormat) -> wgpu::VertexFormat {
    match f {
        render_gpu::VertexFormat::Float32x2 => wgpu::VertexFormat::Float32x2,
        render_gpu::VertexFormat::Float32x3 => wgpu::VertexFormat::Float32x3,
        render_gpu::VertexFormat::Float32x4 => wgpu::VertexFormat::Float32x4,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **所有格式都必须有映射，且 sRGB 不能丢。**
    ///
    /// 这是最容易错、后果最隐蔽的一处：sRGB 丢了画面整体偏亮，
    /// 而且不报错。
    #[test]
    fn srgb格式不能退化成unorm() {
        assert_eq!(
            to_wgpu_format(TextureFormat::Rgba8UnormSrgb),
            wgpu::TextureFormat::Rgba8UnormSrgb,
            "Rgba8UnormSrgb 必须映射到 sRGB 格式"
        );
        assert_eq!(
            to_wgpu_format(TextureFormat::Bgra8UnormSrgb),
            wgpu::TextureFormat::Bgra8UnormSrgb
        );
        // 对照：非 sRGB 的不能变成 sRGB。
        assert_eq!(
            to_wgpu_format(TextureFormat::Rgba8Unorm),
            wgpu::TextureFormat::Rgba8Unorm
        );
    }

    /// 深度格式映射正确。
    #[test]
    fn 深度格式映射() {
        assert_eq!(
            to_wgpu_format(TextureFormat::Depth32Float),
            wgpu::TextureFormat::Depth32Float
        );
        assert_eq!(
            to_wgpu_format(TextureFormat::Depth24PlusStencil8),
            wgpu::TextureFormat::Depth24PlusStencil8
        );
    }

    /// **Reverse-Z 的 `Greater` 必须原样映射。**
    ///
    /// 映射成 `Less` 会让整个深度测试失效（画面要么全空要么全错乱），
    /// 且不报错。
    #[test]
    fn reverse_z映射正确() {
        assert_eq!(
            to_wgpu_compare(CompareFunction::Greater),
            wgpu::CompareFunction::Greater,
            "Greater 不能变成 Less"
        );
    }

    /// 所有比较函数都有映射。
    #[test]
    fn 全比较函数映射() {
        let pairs = [
            (CompareFunction::Less, wgpu::CompareFunction::Less),
            (CompareFunction::LessEqual, wgpu::CompareFunction::LessEqual),
            (CompareFunction::Greater, wgpu::CompareFunction::Greater),
            (
                CompareFunction::GreaterEqual,
                wgpu::CompareFunction::GreaterEqual,
            ),
            (CompareFunction::Always, wgpu::CompareFunction::Always),
            (CompareFunction::Never, wgpu::CompareFunction::Never),
        ];
        for (ours, theirs) in pairs {
            assert_eq!(to_wgpu_compare(ours), theirs, "{ours:?} 映射错误");
        }
    }

    /// 剔除模式：`None` 必须真的不剔除。
    ///
    /// `front_face` 必须是 `Ccw`（右手系几何 + 逆时针缠绕）。
    ///
    /// 曾误改成 `Cw`，导致能看穿立方体看到内壁——已回退。
    #[test]
    fn 剔除模式映射() {
        let (ff, cull) = to_wgpu_cull(CullMode::None);
        assert_eq!(ff, wgpu::FrontFace::Ccw, "front_face 必须是 Ccw");
        assert_eq!(cull, None, "None 必须真的不剔除");
        let (_, cull) = to_wgpu_cull(CullMode::None);
        assert_eq!(cull, None, "None 必须真的不剔除");

        let (_, cull) = to_wgpu_cull(CullMode::Back);
        assert_eq!(cull, Some(wgpu::Face::Back));

        let (_, cull) = to_wgpu_cull(CullMode::Front);
        assert_eq!(cull, Some(wgpu::Face::Front));
    }

    /// 顶点格式映射。
    #[test]
    fn 顶点格式映射() {
        use render_gpu::VertexFormat as VF;
        assert_eq!(
            to_wgpu_vertex_format(VF::Float32x3),
            wgpu::VertexFormat::Float32x3
        );
        assert_eq!(
            to_wgpu_vertex_format(VF::Float32x2),
            wgpu::VertexFormat::Float32x2
        );
        assert_eq!(
            to_wgpu_vertex_format(VF::Float32x4),
            wgpu::VertexFormat::Float32x4
        );
    }

    /// 图元类型映射。
    #[test]
    fn 图元类型映射() {
        assert_eq!(
            to_wgpu_topology(PrimitiveTopology::TriangleList),
            wgpu::PrimitiveTopology::TriangleList
        );
        assert_eq!(
            to_wgpu_topology(PrimitiveTopology::LineStrip),
            wgpu::PrimitiveTopology::LineStrip
        );
    }
}
