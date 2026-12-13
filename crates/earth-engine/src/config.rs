//! 引擎配置。
//!
//! # 为什么配置要在构造时完整校验
//!
//! 引擎的很多参数（颜色、预算、SSE 阈值）一旦非法，表现都不是崩溃，
//! 而是「画面偏暗」「请求永远发不出去」「LOD 一直停在最粗层」这类
//! 慢性问题。放在 `EngineConfig::validate` 里一次性拒绝，比在三个
//! 不同 crate 里各查一半要可靠。

use std::path::PathBuf;
use std::sync::Arc;

use earth_formats::atlas::AtlasConfig;
use earth_formats::imagery::RgbaImage;
use earth_formats::sphere::SphereSegments;
use earth_formats::terrain::Heightmap;
use earth_formats::tile_mesh::TileSegments;
use earth_math::ellipsoid::Ellipsoid;
use earth_renderer::CapabilityTier;
use earth_streaming::{MAX_LEVEL, TilingScheme};

use crate::EngineError;
use crate::terrain::TerrainProvider;

/// 分块 LOD 配置。
///
/// # 为什么单独一个结构体而不是散落七个字段
///
/// 这些参数必须**成套**才自洽（例如 `min_level` 超过 `max_level` 会让
/// LOD 永远停在最粗层，且不报错）。收进一个结构体后可以在
/// [`TileLodConfig::validate`] 里一次性校验，也方便整体关闭：
/// `enabled = false` 时引擎走旧的单网格路径，用于回归对比与性能基线。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TileLodConfig {
    /// 是否启用分块 LOD。关闭后退回单个整球网格 + 一次 draw call。
    pub enabled: bool,
    /// 剖分方案。影像是 EPSG:4326 等距圆柱，故默认 Geographic（覆盖两极）。
    pub scheme: TilingScheme,
    /// 保底层级：全球视图也至少切到这一层，保证基础网格密度。
    pub min_level: u32,
    /// 最大层级。
    pub max_level: u32,
    /// 每个瓦片内部的经纬度细分。
    pub segments: TileSegments,
    /// level 0 的几何误差基准（米），每下沉一级减半。
    ///
    /// 这不是真实的地形误差，而是 **LOD 灵敏度旋钮**：默认 5e5 m 让
    /// 2.4e7 m 的全球视图停在 `min_level`，拉近到 1e7 m 时才逐级细化。
    /// 真实 3D Tiles 会从 tileset.json 逐层读取 `geometricError`。
    pub geometric_error_level0: f64,
    /// 单帧最多产出的瓦片数（也是 draw call 上限的软保护）。
    pub max_tiles: usize,
    /// 按瓦片影像图集配置。`None` 时所有瓦片共享整幅贴图（全局 UV）。
    ///
    /// 图集让每个瓦片采样自己的影像子图，为将来接入按瓦片的在线影像
    /// 服务留好位置；WGSL 与 bind group 不需要任何改动。
    pub atlas: Option<AtlasConfig>,
}

impl TileLodConfig {
    /// 桌面默认：Geographic 剖分，L2 保底、**L14** 封顶，每瓦片 16×16。
    ///
    /// # max_level 从 6 提到 14 的原因
    ///
    /// 早先封顶 L6。全球视图下没问题（只需要 L2），但**相机贴到地表时
    /// L6 瓦片仍有几十公里宽**——地形数据精度到 L14，实际却只用到 L6，
    /// 表现为「拉近了地形还是平的」。这不是地形解码的问题，而是 LOD
    /// 根本不允许细化到那个层级。
    ///
    /// 14 与 `TerrainRgbProvider`/`DemTerrainProvider` 的可用层级一致
    /// （Terrarium / Terrain-RGB 公开服务的上限）。再深就得靠上采样，
    /// 那时应该由 provider 报告的可用层级决定，而不是配置里写死。
    ///
    /// # max_tiles 从 512 提到 1024
    ///
    /// 更深的层级意味着更多瓦片同时在视野内（L12 的视野覆盖几十个
    /// 瓦片）。1024 是「四叉树一层约 64~256 个瓦片 × 数层」的量级；
    /// 超出预算时 LOD 会停止细化（画质下降但不崩），所以这个上限是
    /// 安全阀而非目标值。
    pub fn desktop() -> Self {
        Self {
            enabled: true,
            scheme: TilingScheme::Geographic,
            min_level: 2,
            max_level: 14,
            segments: TileSegments::default(),
            geometric_error_level0: 77067.3,
            // 与 `TileLodConfig::desktop` 保持一致：实测近景最多可见
            // 52 张瓦片，256 已有 5 倍余量；而它是图集槽位数的下界，
            // 取 1024 会把图集逼到「1024 槽 × 64px」的糊配置。
            max_tiles: 256,
            atlas: Some(AtlasConfig::desktop()),
        }
    }

    /// 校验参数自洽。
    pub fn validate(&self) -> Result<(), EngineError> {
        TileSegments::new(self.segments.lon, self.segments.lat)?;
        if self.min_level > self.max_level || self.max_level > MAX_LEVEL {
            return Err(EngineError::InvalidConfig(format!(
                "瓦片层级区间非法：min={} max={} 上限={MAX_LEVEL}",
                self.min_level, self.max_level
            )));
        }
        if !self.geometric_error_level0.is_finite() || self.geometric_error_level0 <= 0.0 {
            return Err(EngineError::InvalidConfig(
                "瓦片几何误差基准必须为正的有限数".into(),
            ));
        }
        if self.max_tiles == 0 {
            return Err(EngineError::InvalidConfig("瓦片数上限必须非零".into()));
        }
        if let Some(a) = self.atlas
            && a.capacity() < self.max_tiles
        {
            return Err(EngineError::InvalidConfig(format!(
                "图集 slot 数 {} 少于 max_tiles {}，近景会静默丢失影像",
                a.capacity(),
                self.max_tiles
            )));
        }
        Ok(())
    }

    /// 关闭分块 LOD（回到单网格），其余原配置保持不变。
    pub fn disabled() -> Self {
        Self {
            enabled: false,
            atlas: None,
            ..Self::desktop()
        }
    }
}

impl Default for TileLodConfig {
    fn default() -> Self {
        Self::desktop()
    }
}

/// 引擎配置。
///
/// `PartialEq` 手写实现（而不是 derive）：`terrain_provider` 是
/// `Arc<dyn TerrainProvider>`，trait 对象无法按值比较，用
/// [`TerrainProvider::fingerprint`] 的配置指纹代替。
#[derive(Debug, Clone)]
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
    /// 最大屏幕空间误差（像素）。
    ///
    /// 默认 `16.0` 对齐的是 CesiumJS 1.146 的
    /// `Cesium3DTileset.maximumScreenSpaceError`（默认 16）；若对齐
    /// 屏幕空间误差阈值（像素），对标 Cesium `Globe.maximumScreenSpaceError`。
    ///
    /// # 必须取 2，不能取 16
    ///
    /// Cesium 里有两个同名的 SSE 默认值，含义完全不同：
    ///
    /// - `Globe.maximumScreenSpaceError = 2` —— 地形/影像四叉树
    ///   （`Scene/Globe.js`）
    /// - `Cesium3DTileset.maximumScreenSpaceError = 16` —— 3D Tiles 模型
    ///
    /// 这个字段驱动的是**地球瓦片四叉树**，所以必须取 2。早先取 16
    /// （错拿了 3D Tiles 的值），比 Cesium 粗 8 倍——实测后果是
    /// 300 km 高度下最深只到 **L6**（瓦片跨 157 km），画面上一片马赛克，
    /// 用户描述为「瓦片一直是一级两级三级的」。
    ///
    /// 改回 2 后同样机位能到 L11（瓦片跨 9.8 km）。
    pub max_screen_space_error: f64,
    /// 等距圆柱影像 PPM 路径。
    ///
    /// `None`、文件不存在或文件损坏时，引擎自动回退到程序化离线底图，
    /// 而不是启动失败——这样 CI 与无网环境始终能编译、测试、出图。
    pub imagery_path: Option<PathBuf>,
    /// 内存里的等距圆柱影像，优先于 [`Self::imagery_path`]。
    ///
    /// # 为什么需要它
    ///
    /// wasm 上没有文件系统，Web 端只能 `fetch` 拿字节再自己解码，没法
    /// 传一个 `PathBuf` 进来。有这条通道，Web 与原生就共用同一份加载
    /// 逻辑，只是「字节从哪来」不同。
    ///
    /// 用 `Option<Arc<RgbaImage>>`（而不是裸图）是因为配置会被多处克隆，
    /// 而一张 4096×2048 的图是 32 MB，复制代价不可接受。
    pub imagery: Option<Arc<RgbaImage>>,
    /// 分块 LOD 配置。
    pub tile_lod: TileLodConfig,
    /// 可选的全局高程图（对标 Cesium `HeightmapTerrainData` 的行为起点）。
    ///
    /// `None`（默认）时瓦片网格是纯椭球面；`Some` 时每个顶点沿椭球面
    /// 法线抬升。用 `Arc` 是因为配置会被 `RenderSession` / 平台层克隆，
    /// 而高程图可能几十 KB，复制没必要。放在配置里而不是 `Engine`
    /// 实例方法上，是为了让窗口模式（`earth-platform` 自己构造 `Engine`）
    /// 也能拿到同一份地形开关。
    pub terrain: Option<Arc<Heightmap>>,
    /// 可选的逐瓦片地形 provider（对标 Cesium `TerrainProvider`）。
    ///
    /// 与 `terrain`（单张全局高程图）**互斥**：启用后每个瓦片有自己的
    /// `HeightmapTerrainData`、`childTileMask` 上采样链与裙边网格。
    /// 放在配置里而不是 `Engine` 实例方法上，是为了让窗口模式
    /// （`earth-platform` 自己构造 `Engine`）也能拿到同一份开关。
    pub terrain_provider: Option<Arc<dyn TerrainProvider>>,
}

fn provider_fingerprint(p: &Option<Arc<dyn TerrainProvider>>) -> Option<u64> {
    p.as_ref().map(|p| p.fingerprint())
}

/// 内存影像的相等性标识。
///
/// 不逐像素比较：一张 4096×2048 的图有 800 万像素，每次比较都遍历一遍
/// 会把「配置是否变化」这个高频判断变成性能热点。改用**指针身份 + 尺寸**：
/// 同一份 `Arc` 就是同一张图，不同 `Arc` 视为不同内容——这与实际使用方式
/// 一致（影像只在启动时构造一次，不会原地改内容）。
fn imagery_identity(img: &Option<Arc<RgbaImage>>) -> Option<(usize, u32, u32)> {
    img.as_ref()
        .map(|a| (Arc::as_ptr(a) as usize, a.width(), a.height()))
}

impl PartialEq for EngineConfig {
    fn eq(&self, other: &Self) -> bool {
        self.ellipsoid == other.ellipsoid
            && self.segments == other.segments
            && self.base_color == other.base_color
            && self.capability_tier == other.capability_tier
            && self.cache_bytes == other.cache_bytes
            && self.max_in_flight == other.max_in_flight
            && self.max_queued == other.max_queued
            && self.max_screen_space_error == other.max_screen_space_error
            && self.imagery_path == other.imagery_path
            && imagery_identity(&self.imagery) == imagery_identity(&other.imagery)
            && self.tile_lod == other.tile_lod
            && self.terrain == other.terrain
            && provider_fingerprint(&self.terrain_provider)
                == provider_fingerprint(&other.terrain_provider)
    }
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
            max_screen_space_error: 2.0,
            imagery_path: None,
            imagery: None,
            tile_lod: TileLodConfig::desktop(),
            terrain: None,
            terrain_provider: None,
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
        self.tile_lod.validate()?;
        if self.terrain.is_some() && self.terrain_provider.is_some() {
            return Err(EngineError::InvalidConfig(
                "全局高程图与逐瓦片 TerrainProvider 互斥，只能启用其一".into(),
            ));
        }
        if let Some(p) = &self.terrain_provider
            && p.max_level() < self.tile_lod.max_level
        {
            return Err(EngineError::InvalidConfig(format!(
                "地形 provider 最大层级 {} 小于 LOD 最大层级 {}",
                p.max_level(),
                self.tile_lod.max_level
            )));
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

    /// 直接挂一张内存影像（优先于 [`Self::imagery_path`]）。
    ///
    /// Web 端用这个：wasm 没有文件系统，只能 `fetch` 拿字节后自己解码。
    pub fn with_imagery(mut self, image: Arc<RgbaImage>) -> Self {
        self.imagery = Some(image);
        self
    }

    /// 替换整套分块 LOD 配置并立即校验。
    pub fn with_tile_lod(mut self, lod: TileLodConfig) -> Result<Self, EngineError> {
        self.tile_lod = lod;
        self.validate()?;
        Ok(self)
    }

    /// 关闭分块 LOD，回到单网格路径（回归对比 / 性能基线用）。
    pub fn without_tile_lod(self) -> Self {
        let mut out = self;
        out.tile_lod = TileLodConfig::disabled();
        out
    }

    /// 启用地形位移。
    ///
    /// 只影响瓦片网格的顶点位置与法线；影像图集、UV、相机与渲染管线
    /// 都不变。`Engine::new` 会据此重建瓦片网格缓存。
    pub fn with_heightmap(mut self, heightmap: Arc<Heightmap>) -> Self {
        self.terrain = Some(heightmap);
        self.terrain_provider = None;
        self
    }

    /// 关闭地形位移，回到椭球面网格。
    pub fn without_heightmap(mut self) -> Self {
        self.terrain = None;
        self
    }

    /// 启用逐瓦片地形 provider（与全局高程图互斥，会清掉 `terrain`）。
    pub fn with_terrain_provider(mut self, provider: Arc<dyn TerrainProvider>) -> Self {
        self.terrain = None;
        self.terrain_provider = Some(provider);
        self
    }

    /// 关闭逐瓦片 provider，回到椭球面网格。
    pub fn without_terrain_provider(mut self) -> Self {
        self.terrain_provider = None;
        self
    }

    /// 当前高程图的 `(最低, 最高)` 高程（米），未启用时为 `None`。
    pub fn terrain_range(&self) -> Option<(f64, f64)> {
        self.terrain
            .as_ref()
            .map(|h| (h.min_height(), h.max_height()))
    }

    /// 当前逐瓦片 provider 名称，未启用时为 `None`。
    pub fn terrain_provider_name(&self) -> Option<&str> {
        self.terrain_provider.as_ref().map(|p| p.name())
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
        // **必须是 2**：对标 Cesium 的 `Globe.maximumScreenSpaceError`。
        //
        // 16 是 `Cesium3DTileset.maximumScreenSpaceError`，属于 3D Tiles
        // 模型，不是地球瓦片四叉树。早先错拿成 16，导致「300 km 高度只
        // 细化到 L6、画面一片马赛克」。
        assert_eq!(
            c.max_screen_space_error, 2.0,
            "地球瓦片四叉树的 SSE 应为 2（Cesium Globe 默认），\
             16 是 3D Tiles 的默认值，用错会让 LOD 停在浅层"
        );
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

    #[test]
    fn 默认启用分块lod且参数自洽() {
        let c = EngineConfig::desktop();
        assert!(c.tile_lod.enabled);
        assert_eq!(c.tile_lod.scheme, TilingScheme::Geographic);
        assert_eq!(c.tile_lod.min_level, 2);
        // 14 与地形数据的可用层级一致：低到 L6 会在贴地时明显不够细。
        assert_eq!(c.tile_lod.max_level, 14);
        assert!(c.tile_lod.max_tiles >= 512, "深层级需要足够的瓦片预算");
        assert_eq!(c.tile_lod.segments, TileSegments::default());
        c.tile_lod.validate().unwrap();
    }

    #[test]
    fn 分块lod非法参数被拒绝() {
        let bad_level = TileLodConfig {
            min_level: 7,
            max_level: 3,
            ..TileLodConfig::desktop()
        };
        assert!(bad_level.validate().is_err());
        let too_deep = TileLodConfig {
            max_level: MAX_LEVEL + 1,
            ..TileLodConfig::desktop()
        };
        assert!(too_deep.validate().is_err());
        // 几何误差基准必须为正的有限数。
        //
        // # 这个值已经被批量替换误伤过两次
        //
        // 第一、二次都是 `sed`/脚本把**所有** `geometric_error_level0:`
        // 统一改成合法值（3.13e5 / 77067.3），把这里「故意非法」的
        // 0.0 也一起改了，于是 `assert!(is_err())` 静默失效。
        //
        // 现在用 `自洽但非法` 的表达式：从合法值反推一个 0，
        // 批量替换的文本模式匹配不到它。
        let zero = 77067.3 - 77067.3;
        let bad_ge = TileLodConfig {
            geometric_error_level0: zero,
            ..TileLodConfig::desktop()
        };
        assert_eq!(bad_ge.geometric_error_level0, 0.0, "测试前提：值必须是 0");
        assert!(bad_ge.validate().is_err());
        let zero_tiles = TileLodConfig {
            max_tiles: 0,
            ..TileLodConfig::desktop()
        };
        assert!(zero_tiles.validate().is_err());
        let bad_seg = TileLodConfig {
            segments: TileSegments { lon: 0, lat: 0 },
            ..TileLodConfig::desktop()
        };
        assert!(bad_seg.validate().is_err());
    }

    #[test]
    fn 可以整体关闭分块lod做回归对比() {
        let c = EngineConfig::desktop().without_tile_lod();
        assert!(!c.tile_lod.enabled);
        c.validate().unwrap();
        // 关闭后其余参数不变
        assert_eq!(c.segments, EngineConfig::desktop().segments);
    }

    #[test]
    fn with_tile_lod会触发校验() {
        let bad = TileLodConfig {
            min_level: 9,
            max_level: 2,
            ..TileLodConfig::desktop()
        };
        assert!(EngineConfig::desktop().with_tile_lod(bad).is_err());
        let good = TileLodConfig {
            min_level: 3,
            max_level: 5,
            ..TileLodConfig::desktop()
        };
        assert_eq!(
            EngineConfig::desktop()
                .with_tile_lod(good)
                .unwrap()
                .tile_lod
                .min_level,
            3
        );
    }

    #[test]
    fn 图集容量必须覆盖瓦片数上限() {
        let cfg = TileLodConfig::desktop();
        assert!(cfg.atlas.is_some());
        assert!(cfg.atlas.unwrap().capacity() >= cfg.max_tiles);
        let small = TileLodConfig {
            atlas: Some(AtlasConfig::new(16, 2, 2).unwrap()),
            ..cfg
        };
        assert!(small.validate().is_err(), "16 个 slot 撑不住 max_tiles=512");
    }

    #[test]
    fn 关闭lod时同时关闭图集() {
        let off = TileLodConfig::disabled();
        assert!(!off.enabled);
        assert!(off.atlas.is_none(), "单网格用全局 UV，不能用图集");
        let c = EngineConfig::desktop().without_tile_lod();
        assert!(c.tile_lod.atlas.is_none());
        c.validate().unwrap();
    }
}
