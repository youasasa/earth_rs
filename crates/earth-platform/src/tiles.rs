//! 在线影像瓦片的**磁盘缓存**与 `TileDataSource` 实现。
//!
//! # 为什么网络不在 Rust 侧
//!
//! 项目约束是核心 crate 纯 CPU、零新增依赖，`wasm32-unknown-unknown`
//! 也必须能编译。真正发 HTTP、解 JPEG 的工作交给
//! `tools/fetch_tiles.py`（Pillow 已用于整幅影像），脚本把解码结果写成
//! P6 PPM；Rust 侧只读磁盘、拼 mosaic、重投影。这个分工与 Cesium
//! 把 `requestImage` 委托给浏览器 `Resource` 是一致的：provider 负责
//! URL，I/O 由平台层提供。
//!
//! # 运行时链路
//!
//! ```text
//! Engine 可见集 → tile_fetch_plan() → (TileId, URL) 列表
//!   → tools/fetch_tiles.py 下载并写 PPM 到 DiskTileCache
//!   → DiskMosaicTileSource::load() 拼 mosaic + 重投影
//!   → TileAtlas::write_slot_image() 写图集 slot（登记脏区域）
//! ```
//!
//! 未就绪的瓦片返回 `None`，引擎保留离线裁切的占位内容；瓦片到达后
//! 只重写对应 slot，纹理按脏区域增量上传。这正是 Cesium 的
//! 「低清占位 → 高清瓦片渐次替换」行为。
//!
//! # 路径安全
//!
//! 缓存路径完全由 [`TileId::to_path`] 生成（固定格式，无用户输入），
//! 不存在路径穿越。写文件用「临时文件 + rename」，避免下载一半被读到。

use std::fs;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use earth_engine::{Mosaic, MosaicTile, TileDataSource, reproject_to_geographic, tile_fetch_plan};
use earth_formats::imagery::RgbaImage;
use earth_streaming::{
    GeoExtent, ImageryProvider, StreamingError, TileId, UrlTemplateImageryProvider,
    mercator_tile_range,
};

use crate::PlatformError;

/// 极区冰盖色（与 `tools/fetch_imagery.py` 一致）。
pub const POLAR_ICE: [u8; 4] = [232, 239, 245, 255];

/// 按瓦片坐标组织的磁盘缓存。
#[derive(Debug, Clone)]
pub struct DiskTileCache {
    root: PathBuf,
}

impl DiskTileCache {
    /// 指定缓存根目录（不存在时按需创建）。
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    /// 根目录。
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// 某个瓦片的 PPM 路径，形如 `<root>/web-mercator/L3/X2/Y1.ppm`。
    pub fn path_for(&self, tile: TileId) -> PathBuf {
        self.root.join(tile.to_path()).with_extension("ppm")
    }

    /// 读取已缓存的瓦片；不存在或损坏返回 `None`（不是错误，触发回退）。
    pub fn read(&self, tile: TileId) -> Option<RgbaImage> {
        RgbaImage::load_ppm(self.path_for(tile)).ok()
    }

    /// 是否已缓存。
    pub fn has(&self, tile: TileId) -> bool {
        self.path_for(tile).is_file()
    }

    /// 写入瓦片（原子替换）。
    pub fn write(&self, tile: TileId, image: &RgbaImage) -> Result<(), PlatformError> {
        let path = self.path_for(tile);
        let parent = path
            .parent()
            .ok_or_else(|| PlatformError::TileIo("缓存路径没有父目录".into()))?;
        fs::create_dir_all(parent).map_err(|e| PlatformError::TileIo(e.to_string()))?;
        let tmp = path.with_extension("tmp");
        fs::write(&tmp, image.to_ppm()).map_err(|e| PlatformError::TileIo(e.to_string()))?;
        // Windows 的 rename 不能覆盖已存在文件，先删旧文件。
        if path.exists() {
            fs::remove_file(&path).map_err(|e| PlatformError::TileIo(e.to_string()))?;
        }
        fs::rename(&tmp, &path).map_err(|e| PlatformError::TileIo(e.to_string()))?;
        Ok(())
    }

    /// 文件修改时间（纳秒），用于生成内容版本；不存在返回 0。
    pub fn mtime_ns(&self, tile: TileId) -> u64 {
        fs::metadata(self.path_for(tile))
            .and_then(|m| m.modified())
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map_or(0, |d| d.as_nanos() as u64)
    }

    /// 已缓存的 PPM 文件数（诊断用，递归遍历）。
    pub fn count(&self) -> usize {
        fn walk(dir: &Path, n: &mut usize) {
            let Ok(entries) = fs::read_dir(dir) else {
                return;
            };
            for e in entries.flatten() {
                let p = e.path();
                if p.is_dir() {
                    walk(&p, n);
                } else if p.extension().is_some_and(|x| x == "ppm") {
                    *n += 1;
                }
            }
        }
        let mut n = 0;
        walk(&self.root, &mut n);
        n
    }
}

/// 用磁盘缓存 + URL 模板实现的按瓦片影像数据源。
///
/// `out_size` 是重投影输出的正方形边长；图集 `write_slot_image` 会再
/// 缩放到 slot 内容区，所以这里取 128 只是「比 64 略高一点」的采样密度，
/// 避免二次缩放损失太多细节。
#[derive(Debug, Clone)]
pub struct DiskMosaicTileSource {
    provider: UrlTemplateImageryProvider,
    cache: DiskTileCache,
    out_size: u32,
    polar_color: [u8; 4],
}

impl DiskMosaicTileSource {
    /// 构造。`out_size == 0` 会被钳到 1，避免零尺寸图。
    pub fn new(provider: UrlTemplateImageryProvider, cache: DiskTileCache, out_size: u32) -> Self {
        Self {
            provider,
            cache,
            out_size: out_size.max(1),
            polar_color: POLAR_ICE,
        }
    }

    /// 自定义极区填充色。
    pub fn with_polar_color(mut self, color: [u8; 4]) -> Self {
        self.polar_color = color;
        self
    }

    /// provider（只读）。
    pub fn provider(&self) -> &UrlTemplateImageryProvider {
        &self.provider
    }

    /// 缓存（只读，供 viewer 预取时直接写入）。
    pub fn cache(&self) -> &DiskTileCache {
        &self.cache
    }

    /// 为某个 Geographic 瓦片生成需要下载的 `(TileId, URL)` 列表。
    ///
    /// viewer 用它驱动 `tools/fetch_tiles.py`；已缓存的瓦片会被跳过。
    pub fn fetch_plan(
        &self,
        tile: TileId,
        extent: GeoExtent,
    ) -> Result<Vec<(TileId, String)>, StreamingError> {
        tile_fetch_plan(&self.provider, extent, tile.level)
    }

    /// 只返回**尚未缓存**的请求，避免重复下载。
    pub fn missing_plan(
        &self,
        tile: TileId,
        extent: GeoExtent,
    ) -> Result<Vec<(TileId, String)>, StreamingError> {
        Ok(self
            .fetch_plan(tile, extent)?
            .into_iter()
            .filter(|(id, _)| !self.cache.has(*id))
            .collect())
    }

    /// 把一张已解码的 Mercator 瓦片写入缓存。
    pub fn store(&self, tile: TileId, image: &RgbaImage) -> Result<(), PlatformError> {
        self.cache.write(tile, image)
    }
}

impl TileDataSource for DiskMosaicTileSource {
    fn name(&self) -> &str {
        self.provider.name()
    }

    fn load(&self, tile: TileId, extent: GeoExtent) -> Option<(RgbaImage, u64)> {
        // zoom 与 range 只依赖 extent 和 Geographic 层级，与 provider 无关。
        let level = tile.level;
        let plan = tile_fetch_plan(&self.provider, extent, level).ok()?;
        if plan.is_empty() {
            return None;
        }
        let zoom = plan[0].0.level;
        let range = mercator_tile_range(extent, zoom).ok()?;
        let mut mosaic_tiles = Vec::with_capacity(plan.len());
        let mut version: u64 = 0;
        for (id, _) in &plan {
            // 任意一张缺失就判定为「尚未就绪」，保留离线占位，
            // 不拼出半张黑图的 mosaic。
            let image = self.cache.read(*id)?;
            version = version.wrapping_add(self.cache.mtime_ns(*id));
            // 同时把内容指纹算进版本：文件系统时间精度有限（Windows
            // 常见 100 ns），连续两次快速覆盖写可能拿到同一个 mtime。
            if let Some(p) = image.pixel(0, 0) {
                version = version.wrapping_add(
                    u64::from(p[0]) * 3
                        + u64::from(p[1]) * 5
                        + u64::from(p[2]) * 7
                        + u64::from(p[3]) * 11,
                );
            }
            mosaic_tiles.push(MosaicTile {
                x: id.x,
                y_xyz: id.xyz_y().ok()?,
                image,
            });
        }
        let mosaic = Mosaic::new(range, &mosaic_tiles, self.provider.tile_size()).ok()?;
        let image =
            reproject_to_geographic(&mosaic, extent, self.out_size, self.polar_color).ok()?;
        Some((image, version))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use earth_streaming::{TilingScheme, arcgis_world_imagery};

    fn temp_root(tag: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!("earth_rs_tiles_{tag}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&p);
        p
    }

    fn merc(level: u32, x: u32, y_south: u32) -> TileId {
        TileId::new(TilingScheme::WebMercator, level, x, y_south).unwrap()
    }

    fn geo(level: u32, x: u32, y: u32) -> TileId {
        TileId::new(TilingScheme::Geographic, level, x, y).unwrap()
    }

    #[test]
    fn 缓存路径由瓦片坐标决定且不含用户输入() {
        let c = DiskTileCache::new("assets/tiles");
        let p = c.path_for(merc(3, 2, 1));
        assert_eq!(p, Path::new("assets/tiles/web-mercator/L3/X2/Y1.ppm"));
    }

    #[test]
    fn 读写往返且原子替换生效() {
        let root = temp_root("rw");
        let c = DiskTileCache::new(&root);
        let t = merc(2, 1, 0);
        assert!(!c.has(t));
        assert!(c.read(t).is_none());
        let a = RgbaImage::solid(4, 4, [11, 22, 33, 255]).unwrap();
        c.write(t, &a).unwrap();
        assert!(c.has(t));
        assert_eq!(c.read(t).unwrap().pixel(0, 0), Some([11, 22, 33, 255]));
        // 覆盖写
        let b = RgbaImage::solid(4, 4, [99, 88, 77, 255]).unwrap();
        c.write(t, &b).unwrap();
        assert_eq!(c.read(t).unwrap().pixel(0, 0), Some([99, 88, 77, 255]));
        assert_eq!(c.count(), 1);
        assert!(c.mtime_ns(t) > 0);
        assert!(
            !c.path_for(t).with_extension("tmp").exists(),
            "临时文件应已清理"
        );
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn 缺失瓦片时数据源返回未就绪() {
        let root = temp_root("miss");
        let src = DiskMosaicTileSource::new(arcgis_world_imagery(), DiskTileCache::new(&root), 16);
        let extent = GeoExtent::from_degrees(0.0, 0.0, 45.0, 45.0).unwrap();
        assert!(src.load(geo(2, 4, 2), extent).is_none());
        assert!(!src.missing_plan(geo(2, 4, 2), extent).unwrap().is_empty());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn 瓦片齐备后返回重投影影像且版本稳定() {
        let root = temp_root("ready");
        let cache = DiskTileCache::new(&root);
        let src = DiskMosaicTileSource::new(arcgis_world_imagery(), cache.clone(), 16);
        let extent = GeoExtent::from_degrees(0.0, 0.0, 45.0, 45.0).unwrap();
        let g = geo(2, 4, 2);
        let plan = src.fetch_plan(g, extent).unwrap();
        assert!(!plan.is_empty());
        let img = RgbaImage::solid(8, 8, [40, 80, 120, 255]).unwrap();
        for (id, _) in &plan {
            cache.write(*id, &img).unwrap();
        }
        assert!(
            src.missing_plan(g, extent).unwrap().is_empty(),
            "全部命中缓存"
        );
        let (out, v1) = src.load(g, extent).expect("瓦片齐备应就绪");
        assert_eq!((out.width(), out.height()), (16, 16));
        assert_eq!(out.pixel(8, 8), Some([40, 80, 120, 255]));
        let (_, v2) = src.load(g, extent).unwrap();
        assert_eq!(v1, v2, "文件内容没变，版本应稳定");
        // 覆盖写后版本变化，触发引擎重写 slot
        let img2 = RgbaImage::solid(8, 8, [200, 100, 50, 255]).unwrap();
        for (id, _) in &plan {
            cache.write(*id, &img2).unwrap();
        }
        let (out2, v3) = src.load(g, extent).unwrap();
        assert_eq!(out2.pixel(8, 8), Some([200, 100, 50, 255]));
        assert_ne!(v1, v3, "瓦片更新后版本应变化");
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn 请求计划url来自provider且层级匹配() {
        let src = DiskMosaicTileSource::new(
            arcgis_world_imagery(),
            DiskTileCache::new(temp_root("plan")),
            16,
        );
        let extent = GeoExtent::from_degrees(-90.0, -45.0, -45.0, 0.0).unwrap();
        let plan = src.fetch_plan(geo(2, 2, 1), extent).unwrap();
        assert!(!plan.is_empty());
        for (id, url) in plan {
            assert_eq!(id.level, 3);
            assert!(url.starts_with("https://server.arcgisonline.com/"));
            assert!(url.contains("/tile/3/"));
        }
    }
}
