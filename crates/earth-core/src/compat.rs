//! 对 CesiumJS 基线的版本锚点与能力清单。
//!
//! # 为什么必须锚定到具体 commit
//!
//! CesiumJS 的 `main` 分支是移动的（调研时已是 1.148.1）。如果只说“对标 1.146”而
//! 不锁 commit，那么任何行为对照都会在不同时间给出不同答案。
//! 这里把 tag、commit、乃至每个模块的规模都钉死，作为唯一事实来源。
//!
//! # 能力清单的用途
//!
//! 宣称“支持 3D Tiles 1.1”必须附带支持范围。否则“能读 GLB”会被误读成“全规范兼容”。
//! [`CompatFeature`] 用显式枚举替代模糊宣称，[`CompatStatus`] 区分
//! “没做”、“做了但窄”、“完整”。

/// 基线版本号（CesiumJS tag）。
pub const CESIUM_BASELINE: &str = "1.146";

/// 基线对应的 git tag。
pub const CESIUM_BASELINE_TAG: &str = "1.146";

/// 基线 tag 指向的 commit SHA。
///
/// 所有行为对照应以这个 commit 为准，而不是 `main`。
pub const CESIUM_BASELINE_COMMIT: &str = "b8d3a36fe98a3e432eb89253c95d5f20e605e0f1";

/// 基线源码规模快照，用于判断覆盖率进度。
pub mod baseline_scale {
    /// `packages/engine/Source` 下总文件数。
    pub const ENGINE_SOURCE_FILES: usize = 1835;
    /// `Scene` 目录（含 Model / Controllers / GltfPipeline）js 文件数。
    pub const SCENE_JS_MODULES: usize = 521;
    /// `Shaders` 目录文件数。
    pub const SHADER_FILES: usize = 319;
    /// `engine/Source/Core` 下文件数。
    pub const CORE_FILES: usize = 272;
    /// `Assets` 目录文件数（内置影像、字体、模型）。
    pub const ASSET_FILES: usize = 205;
    /// `DataSources` 目录文件数。
    pub const DATASOURCE_FILES: usize = 109;
    /// `Renderer` 目录文件数。
    pub const RENDERER_FILES: usize = 46;
    /// `packages/core/Source` 下 js 模块数。
    pub const PKG_CORE_MODULES: usize = 181;
}

/// 一项能力的兼容状态。
///
/// 关键设计：**没有 `Full` 这个词**。“完整”是不可验证的宣称，
/// 每次都要说明范围。所以我们用 `Scoped` 强制附带范围描述。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CompatStatus {
    /// 未实现。
    Missing,
    /// 部分实现，附带范围说明。
    ///
    /// 例如 3D Tiles 内容格式只支持 b3dm 与 GLB，不支持 i3dm / cmpt。
    Scoped(&'static str),
    /// 已实现，并且有对应的对照测试覆盖。
    ///
    /// 这里的“已实现”指该能力在基线对照测试中通过，不指规范全部条款。
    Verified,
}

/// 兼容能力的分类枚举。
///
/// 只列**会对外宣称**的能力。内部重构不算能力。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CompatFeature {
    // --- 数学与坐标 ---
    /// WGS84 椭球、Cartographic ↔ ECEF 往返。
    EllipsoidWgs84,
    /// ENU（东-北-天）局部框架。
    LocalEnuFrame,
    /// 相机相对渲染（f64 计算，f32 上传）。
    CameraRelativeRendering,
    /// Reverse-Z 深度投影。
    ReverseZDepth,

    // --- 瓦片与选择 ---
    /// 3D Tiles 显式树遍历与 SSE 选择。
    TilesetExplicitTraversal,
    /// 3D Tiles 1.1 隐式瓦片（subtree）。
    TilesetImplicitSubdivision,
    /// REPLACE 语义的事务式覆盖选择。
    TilesetReplaceRefinement,
    /// ADD 语义。
    TilesetAddRefinement,

    // --- 内容格式 ---
    /// glTF 2.0 静态模型。
    GltfStaticModel,
    /// b3dm 瓦片内容。
    ContentB3dm,
    /// pnts 点云。
    ContentPnts,
    /// i3dm 实例化模型。
    ContentI3dm,
    /// cmpt 复合内容。
    ContentCmpt,

    // --- 地形与影像 ---
    /// Quantized-Mesh 地形。
    TerrainQuantizedMesh,
    /// TMS / XYZ 影像。
    ImageryTmsXyz,
    /// WMTS 影像。
    ImageryWmts,

    // --- 拾取与元数据 ---
    /// GPU ID 拾取。
    GpuPicking,
    /// Batch Table 属性查询。
    BatchTableMetadata,

    // --- 平台 ---
    /// Web 平台（WASM + WebGPU）。
    PlatformWeb,
    /// Windows 桌面。
    PlatformWindows,
    /// Linux 桌面。
    PlatformLinux,
    /// macOS 桌面。
    PlatformMacos,
    /// Android。
    PlatformAndroid,
}

/// 一张能力清单：把 [`CompatFeature`] 映射到 [`CompatStatus`]。
///
/// 用一层包装而不是裸 `HashMap`，是为了在构建时就要求
/// **每个 feature 都必须显式给出状态**，不能靠默认值蒙混。
#[derive(Debug, Clone)]
pub struct CapabilityManifest {
    entries: Vec<(CompatFeature, CompatStatus)>,
}

impl CapabilityManifest {
    /// 构造清单。要求调用方给出**全部**能力的状态。
    ///
    /// 缺少任何一项都会在 [`CapabilityManifest::new`] 返回 `Err`，
    /// 这样“忘记声明”会立刻暴露，而不是默默变成 Missing。
    pub fn new(entries: Vec<(CompatFeature, CompatStatus)>) -> Result<Self, &'static str> {
        for feature in CompatFeature::ALL {
            let count = entries.iter().filter(|(f, _)| *f == *feature).count();
            if count == 0 {
                return Err("能力清单缺少条目");
            }
            if count > 1 {
                return Err("能力清单存在重复条目");
            }
        }
        Ok(Self { entries })
    }

    /// 查询某项能力的状态。
    pub fn status(&self, feature: CompatFeature) -> Option<&CompatStatus> {
        self.entries
            .iter()
            .find(|(f, _)| *f == feature)
            .map(|(_, s)| s)
    }

    /// 统计已通过验证的能力数量。
    pub fn verified_count(&self) -> usize {
        self.entries
            .iter()
            .filter(|(_, s)| matches!(s, CompatStatus::Verified))
            .count()
    }

    /// 总能力数。
    pub fn total_count(&self) -> usize {
        self.entries.len()
    }

    /// 生成人类可读的进度摘要。
    pub fn summary(&self) -> String {
        format!(
            "CesiumJS {} 兼容进度：{}/{} 项已验证",
            CESIUM_BASELINE,
            self.verified_count(),
            self.total_count()
        )
    }
}

impl CompatFeature {
    /// 全部能力，顺序稳定，用于清单校验与遍历。
    pub const ALL: &'static [CompatFeature] = &[
        CompatFeature::EllipsoidWgs84,
        CompatFeature::LocalEnuFrame,
        CompatFeature::CameraRelativeRendering,
        CompatFeature::ReverseZDepth,
        CompatFeature::TilesetExplicitTraversal,
        CompatFeature::TilesetImplicitSubdivision,
        CompatFeature::TilesetReplaceRefinement,
        CompatFeature::TilesetAddRefinement,
        CompatFeature::GltfStaticModel,
        CompatFeature::ContentB3dm,
        CompatFeature::ContentPnts,
        CompatFeature::ContentI3dm,
        CompatFeature::ContentCmpt,
        CompatFeature::TerrainQuantizedMesh,
        CompatFeature::ImageryTmsXyz,
        CompatFeature::ImageryWmts,
        CompatFeature::GpuPicking,
        CompatFeature::BatchTableMetadata,
        CompatFeature::PlatformWeb,
        CompatFeature::PlatformWindows,
        CompatFeature::PlatformLinux,
        CompatFeature::PlatformMacos,
        CompatFeature::PlatformAndroid,
    ];

    /// 人类可读名称。
    pub fn label(self) -> &'static str {
        match self {
            Self::EllipsoidWgs84 => "WGS84 椭球",
            Self::LocalEnuFrame => "ENU 局部框架",
            Self::CameraRelativeRendering => "相机相对渲染",
            Self::ReverseZDepth => "Reverse-Z 深度",
            Self::TilesetExplicitTraversal => "3D Tiles 显式树遍历",
            Self::TilesetImplicitSubdivision => "3D Tiles 隐式瓦片",
            Self::TilesetReplaceRefinement => "REPLACE 细化",
            Self::TilesetAddRefinement => "ADD 细化",
            Self::GltfStaticModel => "glTF 2.0 静态模型",
            Self::ContentB3dm => "b3dm 内容",
            Self::ContentPnts => "pnts 点云",
            Self::ContentI3dm => "i3dm 实例",
            Self::ContentCmpt => "cmpt 复合",
            Self::TerrainQuantizedMesh => "Quantized-Mesh 地形",
            Self::ImageryTmsXyz => "TMS / XYZ 影像",
            Self::ImageryWmts => "WMTS 影像",
            Self::GpuPicking => "GPU ID 拾取",
            Self::BatchTableMetadata => "Batch Table 属性",
            Self::PlatformWeb => "Web (WASM + WebGPU)",
            Self::PlatformWindows => "Windows 桌面",
            Self::PlatformLinux => "Linux 桌面",
            Self::PlatformMacos => "macOS 桌面",
            Self::PlatformAndroid => "Android",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn full_manifest(status: CompatStatus) -> CapabilityManifest {
        CapabilityManifest::new(
            CompatFeature::ALL
                .iter()
                .map(|f| (*f, status.clone()))
                .collect(),
        )
        .expect("清单应完整")
    }

    #[test]
    fn 清单缺项应报错() {
        let mut entries: Vec<_> = CompatFeature::ALL
            .iter()
            .map(|f| (*f, CompatStatus::Missing))
            .collect();
        entries.pop();
        assert!(CapabilityManifest::new(entries).is_err());
    }

    #[test]
    fn 清单重复应报错() {
        let mut entries: Vec<_> = CompatFeature::ALL
            .iter()
            .map(|f| (*f, CompatStatus::Missing))
            .collect();
        entries.push((CompatFeature::PlatformWeb, CompatStatus::Missing));
        assert!(CapabilityManifest::new(entries).is_err());
    }

    #[test]
    fn 进度统计正确() {
        let m = full_manifest(CompatStatus::Verified);
        assert_eq!(m.verified_count(), CompatFeature::ALL.len());
        assert!(m.summary().contains("1.146"));
    }

    #[test]
    fn 基线锚点不可漂移() {
        // 一旦有人误改基线，这个测试必须失败而不是静默通过。
        assert_eq!(CESIUM_BASELINE, "1.146");
        assert_eq!(
            CESIUM_BASELINE_COMMIT,
            "b8d3a36fe98a3e432eb89253c95d5f20e605e0f1"
        );
    }
}
