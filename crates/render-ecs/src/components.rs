//! 内置组件。对标 rocky `src/rocky/ecs/` 下的组件文件。
//!
//! # 组件就是纯数据
//!
//! 没有方法（除了极少的 `new`/便捷构造），没有对其他组件的引用，
//! 没有「我是谁」的自我认知。行为全在 System 里。
//!
//! # 与 rocky 的对应
//!
//! | 本文件 | rocky |
//! | --- | --- |
//! | `Transform` | `ecs/Transform.h` |
//! | `Visibility` | `ecs/Visibility.h` |
//! | `Mesh` | `ecs/Mesh.h` |
//! | `Label` | `ecs/Label.h` |
//! | `Line` | `ecs/Line.h` |
//! | `Model` | `ecs/Model.h` |
//!
//! rocky 的 `TerrainAnchor` / `Decal` / `Declutter` / `Highlight` /
//! `PixelScale` / `Optics` 是**地理或 GUI 相关**的，按准则 6 的
//! 「渲染层不许有地理概念」，它们属于 `geo-gis`，不放在这里。

use glam::{DMat4, DVec3, Vec4};

/// 变换：位置 + 局部矩阵。
///
/// 对标 rocky `ecs/Transform.h`。rocky 用 `GeoPoint position` + `dmat4
/// localMatrix` + `radius` + 各种剔除开关；这里先取通用部分，
/// 地理坐标由 `geo-gis` 翻译成 ECEF 后填进来。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Transform {
    /// 世界坐标（**渲染坐标系**，不是经纬度）。
    ///
    /// 用 f64：绝对坐标降到 f32 会丢精度（ECEF 米级坐标转 f32 只剩 0.5 m）。
    pub translation: DVec3,
    /// 局部旋转/缩放矩阵（不含平移）。
    pub local: DMat4,
    /// 包围球半径（世界单位），用于剔除。0 表示未提供。
    pub radius: f64,
    /// **修订号**：变了就说明需要重算世界矩阵。
    ///
    /// 与 rocky 的 `revision` 同义。避免每帧对整棵树重算矩阵。
    pub revision: u32,
}

impl Default for Transform {
    fn default() -> Self {
        Self {
            translation: DVec3::ZERO,
            local: DMat4::IDENTITY,
            radius: 0.0,
            revision: 0,
        }
    }
}

impl Transform {
    /// 只有平移的变换。
    pub fn from_translation(t: DVec3) -> Self {
        Self {
            translation: t,
            ..Default::default()
        }
    }

    /// 标记已修改（递增 revision）。
    pub fn dirty(&mut self) {
        self.revision = self.revision.wrapping_add(1);
    }

    /// 世界矩阵。
    pub fn matrix(&self) -> DMat4 {
        DMat4::from_translation(self.translation) * self.local
    }
}

/// 可见性。
///
/// 对标 rocky `ecs/Visibility.h`。`visible=false` 的节点及其子树不提交。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Visibility {
    /// 是否可见。
    pub visible: bool,
}

impl Visibility {
    /// 可见。
    pub fn shown() -> Self {
        Self { visible: true }
    }
    /// 隐藏。
    pub fn hidden() -> Self {
        Self { visible: false }
    }
}

/// 网格：几何在资源表里的索引。
///
/// 对标 rocky `ecs/Mesh.h`。**组件里只存索引，不存顶点**——顶点在
/// 单独的 `Geometry` 表里，多个实体可共享同一份几何。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mesh {
    /// 几何资源 id。
    pub geometry: u64,
    /// 材质资源 id（0 表示默认材质）。
    pub material: u64,
}

/// 文本标注。
///
/// 对标 rocky `ecs/Label.h`（rocky 的 Label 有 `text` / `font` / `pixelOffset`
/// / `alignment` / `declutter` 等；这里先取核心几项）。
#[derive(Debug, Clone, PartialEq)]
pub struct Label {
    /// 文本内容。
    pub text: String,
    /// 文字颜色（RGBA，线性空间）。
    pub color: Vec4,
    /// 字号（像素）。
    pub pixel_size: f32,
    /// 是否参与「防重叠」（rocky 的 `Declutter`）。
    ///
    /// 关闭时标签会直接叠在一起。
    pub declutter: bool,
}

impl Label {
    /// 用文本构造，默认白字 14 px、参与防重叠。
    pub fn new(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            color: Vec4::ONE,
            pixel_size: 14.0,
            declutter: true,
        }
    }
}

/// 折线。
///
/// 对标 rocky `ecs/Line.h`。**顶点存在这里**（不是索引），因为折线通常
/// 是「一个实体一条线」的用法，不需要共享。
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Line {
    /// 顶点序列（渲染坐标系）。
    pub points: Vec<DVec3>,
    /// 线宽（像素）。
    pub width: f32,
    /// 颜色（RGBA）。
    pub color: Vec4,
}

impl Line {
    /// 从点序列构造。
    pub fn new(points: Vec<DVec3>) -> Self {
        Self {
            points,
            width: 1.0,
            color: Vec4::ONE,
        }
    }
}

/// 外部模型（glTF 等）的句柄。
///
/// 对标 rocky `ecs/Model.h`。只存「加载后的资源 id」，不存原始字节。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Model {
    /// 已加载模型的 id。
    pub id: u64,
    /// 该模型在源文件里的节点索引（glTF 一个文件多个节点）。
    pub node: u32,
}
