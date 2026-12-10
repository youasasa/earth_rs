//! 按瓦片影像的纹理图集。
//!
//! # 为什么需要这一层
//!
//! 分块 LOD 的第一版里，每个瓦片是一段独立网格，但**所有瓦片共享一张
//! 整幅等距圆柱贴图**（顶点带全局 UV）。几何能分级细化，影像却不能：
//! 无论相机多近，采样的都是同一张 2048×1024 图。Cesium 的 `ImageryLayer`
//! 是按瓦片给纹理的，层级越深影像越清晰。
//!
//! 这里把「每个瓦片一张影像」打包成**一张图集纹理**：
//!
//! - 每个瓦片占图集里的一个 slot，slot 内容是从整幅影像裁出并缩放到
//!   固定尺寸的子图；
//! - 瓦片顶点的 UV 由全局 UV **重映射**到该 slot 的内容区；
//! - WGSL 与 bind group 一行都不用改——采样器看到的仍是一张普通
//!   2D 纹理，只是里面装的是拼好的瓦片。
//!
//! 这样既保留了「一次绑定、每瓦片一次 draw call」的低状态切换开销，
//! 又为将来接入按瓦片的在线影像服务留好了位置：只需把
//! [`crop_uv`] 换成网络返回的瓦片图，其余链路不变。
//!
//! # gutter（边缘留白）不能省
//!
//! 相邻 slot 在图集里紧挨着。线性过滤采样到 slot 边界时会取到隔壁
//! slot 的像素，表现为瓦片边缘一圈细色边。所以每个 slot 四周留
//! `gutter` 像素，内容区用边缘像素向外复制；UV 只映射到内容区内部，
//! 采样永远不会越过 slot 边界。
//!
//! # UV 接缝的额外收益
//!
//! `tile_mesh::global_uv` 在 `lon = 0` 处从 ~1 跳回 0，因此 `east == 0`
//! 的瓦片最东一列顶点 UV 会与内部不连续，插值时绕整幅纹理走一圈，
//! 形成一条很窄的错位带。图集 UV 由**瓦片局部参数** `t ∈ [0,1]` 计算，
//! 而不是直接沿用 `global_uv` 的返回值，所以顺带修掉了这个接缝：
//! 反推 `t` 时若发现 `u < u0` 就加 1，把它拉回连续区间。

use std::collections::HashMap;
use std::f64::consts::{FRAC_PI_2, PI, TAU};

use crate::{FormatError, Mesh, imagery::RgbaImage, tile_mesh::GeoRect};

/// 默认每个 slot 的内容区边长（像素）。
pub const DEFAULT_TILE_SIZE: u32 = 64;
/// 默认每个 slot 单侧留白像素数。
pub const DEFAULT_GUTTER: u32 = 2;
/// 默认图集每边 slot 数（容量 = 平方）。
pub const DEFAULT_SLOTS_PER_SIDE: u32 = 32;

/// 图集布局参数。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AtlasConfig {
    /// 内容区边长（像素）。
    pub tile_size: u32,
    /// 内容区四周各留多少像素。
    pub gutter: u32,
    /// 每边 slot 数。
    pub slots_per_side: u32,
}

impl AtlasConfig {
    /// 构造并校验。
    pub fn new(tile_size: u32, gutter: u32, slots_per_side: u32) -> Result<Self, FormatError> {
        if tile_size == 0 || slots_per_side == 0 {
            return Err(FormatError::param(
                "图集 tile_size / slots_per_side 不能为 0",
            ));
        }
        if tile_size > 1024 || gutter > 16 || slots_per_side > 128 {
            return Err(FormatError::param("图集参数超过安全上限"));
        }
        let c = Self {
            tile_size,
            gutter,
            slots_per_side,
        };
        // 用 RgbaImage 的大小上限反查，避免构造时才失败。
        let dim = u64::from(c.dimension());
        if dim * dim > crate::imagery::MAX_IMAGE_PIXELS {
            return Err(FormatError::param("图集尺寸超过影像像素上限"));
        }
        Ok(c)
    }

    /// 桌面默认：64px 内容 + 2px 留白，32×32 = 1024 个 slot。
    pub fn desktop() -> Self {
        Self::new(DEFAULT_TILE_SIZE, DEFAULT_GUTTER, DEFAULT_SLOTS_PER_SIDE)
            .expect("默认图集配置恒合法")
    }

    /// 单个 slot 的边长（含两侧留白）。
    pub fn slot_size(&self) -> u32 {
        self.tile_size + 2 * self.gutter
    }

    /// 图集边长（正方形）。
    pub fn dimension(&self) -> u32 {
        self.slot_size() * self.slots_per_side
    }

    /// slot 总数。
    pub fn capacity(&self) -> usize {
        (self.slots_per_side as usize).saturating_mul(self.slots_per_side as usize)
    }
}

/// 全局 UV 矩形（`u0 < u1`，允许 `u1 > 1` 表示跨越接缝）。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UvRect {
    /// 西边界 u。
    pub u0: f64,
    /// 北边界 v。
    pub v0: f64,
    /// 东边界 u（可能 > 1）。
    pub u1: f64,
    /// 南边界 v。
    pub v1: f64,
}

impl UvRect {
    /// 由经纬度矩形换算。
    ///
    /// 东边界跨越 `u` 接缝（`lon = 0` 处 `u` 从 1 跳回 0）时给 `u1` 加 1，
    /// 使 `u0 < u1` 恒成立，后续插值不会反向绕地球一圈。
    pub fn from_geo(rect: GeoRect) -> Self {
        let u0 = (rect.west / TAU).rem_euclid(1.0);
        let mut u1 = (rect.east / TAU).rem_euclid(1.0);
        if u1 <= u0 {
            u1 += 1.0;
        }
        Self {
            u0,
            v0: (FRAC_PI_2 - rect.north) / PI,
            u1,
            v1: (FRAC_PI_2 - rect.south) / PI,
        }
    }

    /// 宽（u 跨度）。
    pub fn width(&self) -> f64 {
        self.u1 - self.u0
    }

    /// 高（v 跨度）。
    pub fn height(&self) -> f64 {
        self.v1 - self.v0
    }

    /// 校验。
    pub fn validate(&self) -> Result<(), FormatError> {
        let all = [self.u0, self.v0, self.u1, self.v1];
        if all.iter().any(|v| !v.is_finite()) {
            return Err(FormatError::param("UV 矩形含非有限数"));
        }
        if self.width() <= 0.0 || self.height() <= 0.0 {
            return Err(FormatError::param("UV 矩形宽高必须为正"));
        }
        if self.width() > 1.0 + 1e-9 || self.height() > 1.0 + 1e-9 {
            return Err(FormatError::param("UV 矩形跨度超过整幅影像"));
        }
        Ok(())
    }
}

/// 瓦片局部 UV → 图集 UV 的仿射变换：`atlas_uv = offset + t * scale`。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UvTransform {
    /// 图集 UV 原点（slot 内容区左上角）。
    pub offset: [f64; 2],
    /// 局部 `[0,1]` 在图集 UV 里的跨度。
    pub scale: [f64; 2],
}

impl UvTransform {
    /// 应用变换。
    pub fn apply(&self, t: [f64; 2]) -> [f64; 2] {
        [
            self.offset[0] + t[0] * self.scale[0],
            self.offset[1] + t[1] * self.scale[1],
        ]
    }
}

/// 双线性采样一个像素。
///
/// `u` 用 `Repeat`（跨 0/1 接缝时取到正确邻像素），`v` 用 `ClampToEdge`
/// （两极之外没有影像）。坐标按像素中心对齐：`u=0` 对应第 0 列中心。
fn sample(src: &RgbaImage, u: f64, v: f64) -> [u8; 4] {
    let w = f64::from(src.width());
    let h = f64::from(src.height());
    let x = u.rem_euclid(1.0) * w - 0.5;
    let y = (v.clamp(0.0, 1.0) * h - 0.5).clamp(0.0, h - 1.0);
    let x0 = x.floor();
    let y0 = y.floor();
    let fx = x - x0;
    let fy = y - y0;

    let px = |xi: f64, yi: f64| -> [u8; 4] {
        let cx = (xi.rem_euclid(w) as u32).min(src.width() - 1);
        let cy = (yi.max(0.0) as u32).min(src.height() - 1);
        src.pixel(cx, cy).unwrap_or([0, 0, 0, 255])
    };
    let a = px(x0, y0);
    let b = px(x0 + 1.0, y0);
    let c = px(x0, y0 + 1.0);
    let d = px(x0 + 1.0, y0 + 1.0);
    let mut out = [0u8; 4];
    for k in 0..4 {
        let top = f64::from(a[k]) * (1.0 - fx) + f64::from(b[k]) * fx;
        let bottom = f64::from(c[k]) * (1.0 - fx) + f64::from(d[k]) * fx;
        out[k] = (top * (1.0 - fy) + bottom * fy).round().clamp(0.0, 255.0) as u8;
    }
    out
}

/// 从整幅影像按 UV 矩形裁出并缩放到 `size × size` 的子图。
pub fn crop_uv(src: &RgbaImage, rect: UvRect, size: u32) -> Result<RgbaImage, FormatError> {
    rect.validate()?;
    if size == 0 {
        return Err(FormatError::param("裁切尺寸不能为 0"));
    }
    let pixels = (size as usize)
        .checked_mul(size as usize)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| FormatError::param("裁切尺寸溢出"))?;
    let mut data = Vec::with_capacity(pixels);
    for y in 0..size {
        let tv = (f64::from(y) + 0.5) / f64::from(size);
        let v = rect.v0 + tv * rect.height();
        for x in 0..size {
            let tu = (f64::from(x) + 0.5) / f64::from(size);
            let u = rect.u0 + tu * rect.width();
            data.extend_from_slice(&sample(src, u, v));
        }
    }
    RgbaImage::new(size, size, data)
}

/// 把网格的全局 UV 重映射到某个图集 slot 的内容区。
///
/// # 为什么能从 UV 反推局部参数
///
/// 顶点 UV 是 `tile_mesh::global_uv` 产出的全局值。已知瓦片的
/// [`UvRect`]，就能解出 `t = (u − u0)/(u1 − u0)`。`lon = 0` 接缝处
/// `global_uv` 会跳回 0，这里对 `u < u0` 的顶点补 1，恢复连续。
/// 位置与法线完全不动，所以几何拼接不受影响。
pub fn remap_uv(mesh: &mut Mesh, rect: UvRect, t: &UvTransform) -> Result<(), FormatError> {
    rect.validate()?;
    let du = rect.width();
    let dv = rect.height();
    for v in &mut mesh.vertices {
        let mut u = f64::from(v.uv[0]);
        if u < rect.u0 - 1e-9 {
            u += 1.0;
        }
        let tu = ((u - rect.u0) / du).clamp(0.0, 1.0);
        let tv = ((f64::from(v.uv[1]) - rect.v0) / dv).clamp(0.0, 1.0);
        let [au, av] = t.apply([tu, tv]);
        v.uv = [au as f32, av as f32];
    }
    mesh.validate()
}

/// 按瓦片的影像图集。
///
/// 纯 CPU：只维护一张 [`RgbaImage`] 与 key→slot 映射，上传显存由
/// `earth-renderer` 负责。key 用 `u64` 是为了不依赖上层的 `TileId`。
#[derive(Debug)]
pub struct TileAtlas {
    image: RgbaImage,
    config: AtlasConfig,
    /// key → slot 索引。
    slots: HashMap<u64, usize>,
    /// 本帧可见 key 的顺序，用于稳定分配。
    order: Vec<u64>,
    generation: u64,
    writes: u64,
}

impl TileAtlas {
    /// 创建空图集（全黑，之后由 [`Self::ensure`] 填充）。
    pub fn new(config: AtlasConfig) -> Result<Self, FormatError> {
        let dim = config.dimension();
        let image = RgbaImage::solid(dim, dim, [0, 0, 0, 255])?;
        Ok(Self {
            image,
            config,
            slots: HashMap::new(),
            order: Vec::new(),
            generation: 0,
            writes: 0,
        })
    }

    /// 图集图像（可直接交给渲染器上传）。
    pub fn image(&self) -> &RgbaImage {
        &self.image
    }

    /// 布局参数。
    pub fn config(&self) -> &AtlasConfig {
        &self.config
    }

    /// 内容变化版本号。渲染器据此决定是否重新上传纹理。
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// 累计写入的 slot 次数（诊断用）。
    pub fn writes(&self) -> u64 {
        self.writes
    }

    /// 已占用的 slot 数。
    pub fn used_slots(&self) -> usize {
        self.slots.len()
    }

    /// 某个 key 当前占用的 slot 索引。
    pub fn slot_of(&self, key: u64) -> Option<usize> {
        self.slots.get(&key).copied()
    }

    /// 某个 key 当前对应的 UV 变换。
    pub fn transform(&self, key: u64) -> Option<UvTransform> {
        let &slot = self.slots.get(&key)?;
        Some(self.slot_transform(slot))
    }

    fn slot_transform(&self, slot: usize) -> UvTransform {
        let ss = self.config.slot_size();
        let dim = self.config.dimension();
        let sx = (slot % self.config.slots_per_side as usize) as u32;
        let sy = (slot / self.config.slots_per_side as usize) as u32;
        let origin_x = sx * ss + self.config.gutter;
        let origin_y = sy * ss + self.config.gutter;
        let s = f64::from(self.config.tile_size) / f64::from(dim);
        UvTransform {
            offset: [
                f64::from(origin_x) / f64::from(dim),
                f64::from(origin_y) / f64::from(dim),
            ],
            scale: [s, s],
        }
    }

    /// 确保 `keys` 中每个瓦片都有 slot 与影像内容，返回本次新写入数。
    ///
    /// # 稳定分配
    ///
    /// 已存在的 key 保留原 slot，只回收不在 `keys` 里的 slot。这样
    /// 相机静止或小幅移动时，缓存的网格不需要重新重映射 UV。
    /// 超过容量时只处理前 `capacity` 个 key，多余的 key 没有 slot，
    /// 调用方应让它们退回整幅贴图路径，而不是画出错位内容。
    pub fn ensure(
        &mut self,
        keys: &[u64],
        rects: &[UvRect],
        src: &RgbaImage,
    ) -> Result<u64, FormatError> {
        if keys.len() != rects.len() {
            return Err(FormatError::param("keys 与 rects 长度不一致"));
        }
        let cap = self.config.capacity();
        let visible: Vec<u64> = keys.iter().copied().take(cap).collect();
        let mut keep: HashMap<u64, usize> = HashMap::new();
        for &k in &visible {
            if let Some(&slot) = self.slots.get(&k) {
                keep.insert(k, slot);
            }
        }
        let removed = self.slots.len() - keep.len();
        let occupied: std::collections::HashSet<usize> = keep.values().copied().collect();
        let mut free: Vec<usize> = (0..cap).filter(|s| !occupied.contains(s)).collect();
        free.reverse(); // pop 从小索引开始，slot 分配确定性更好
        self.slots = keep;
        self.order = visible.clone();

        let mut written = 0u64;
        for (i, &key) in visible.iter().enumerate() {
            if self.slots.contains_key(&key) {
                continue;
            }
            let Some(slot) = free.pop() else {
                break;
            };
            self.write_slot(slot, rects[i], src)?;
            self.slots.insert(key, slot);
            written += 1;
        }
        if written > 0 || removed > 0 {
            self.generation = self.generation.wrapping_add(1);
        }
        self.writes = self.writes.saturating_add(written);
        Ok(written)
    }

    /// 把某个 UV 矩形的影像写入指定 slot（含 gutter 边缘复制）。
    pub fn write_slot(
        &mut self,
        slot: usize,
        rect: UvRect,
        src: &RgbaImage,
    ) -> Result<(), FormatError> {
        if slot >= self.config.capacity() {
            return Err(FormatError::param("slot 索引越界"));
        }
        let tile = crop_uv(src, rect, self.config.tile_size)?;
        let ss = self.config.slot_size();
        let g = self.config.gutter;
        let dim = self.config.dimension();
        let sx = (slot % self.config.slots_per_side as usize) as u32 * ss;
        let sy = (slot / self.config.slots_per_side as usize) as u32 * ss;
        let data = self.image.as_mut_slice();
        for ly in 0..ss {
            let cy = ly.saturating_sub(g).min(self.config.tile_size - 1);
            for lx in 0..ss {
                let cx = lx.saturating_sub(g).min(self.config.tile_size - 1);
                let px = tile.pixel(cx, cy).unwrap_or([0, 0, 0, 255]);
                let x = sx + lx;
                let y = sy + ly;
                let i = (u64::from(y) * u64::from(dim) + u64::from(x)) as usize * 4;
                data[i..i + 4].copy_from_slice(&px);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tile_mesh::global_uv;

    fn geo(west: f64, south: f64, east: f64, north: f64) -> GeoRect {
        GeoRect::new(west, south, east, north).unwrap()
    }

    #[test]
    fn 配置校验与尺寸计算() {
        assert!(AtlasConfig::new(0, 2, 8).is_err());
        assert!(AtlasConfig::new(64, 2, 0).is_err());
        assert!(AtlasConfig::new(2048, 2, 8).is_err());
        let c = AtlasConfig::desktop();
        assert_eq!(c.slot_size(), 68);
        assert_eq!(c.dimension(), 68 * 32);
        assert_eq!(c.capacity(), 1024);
        assert!(c.dimension() as u64 * c.dimension() as u64 <= crate::imagery::MAX_IMAGE_PIXELS);
    }

    #[test]
    fn uv矩形跨接缝时东边界加一() {
        // east = 0 的西半球瓦片：u0=0.75, u1 从 0 补到 1
        let r = UvRect::from_geo(geo(-std::f64::consts::FRAC_PI_2, -0.2, 0.0, 0.2));
        assert!((r.u0 - 0.75).abs() < 1e-12);
        assert!((r.u1 - 1.0).abs() < 1e-12);
        assert!(r.width() > 0.0);
        // 东半球瓦片不跨接缝
        let r2 = UvRect::from_geo(geo(0.0, -0.2, std::f64::consts::FRAC_PI_2, 0.2));
        assert!((r2.u0).abs() < 1e-12);
        assert!((r2.u1 - 0.25).abs() < 1e-12);
        r.validate().unwrap();
        r2.validate().unwrap();
    }

    #[test]
    fn uv矩形校验拒绝非法跨度() {
        let bad = UvRect {
            u0: 0.5,
            v0: 0.0,
            u1: 0.5,
            v1: 0.5,
        };
        assert!(bad.validate().is_err());
        let nan = UvRect {
            u0: f64::NAN,
            v0: 0.0,
            u1: 0.5,
            v1: 0.5,
        };
        assert!(nan.validate().is_err());
        let too_wide = UvRect {
            u0: 0.0,
            v0: 0.0,
            u1: 1.5,
            v1: 0.5,
        };
        assert!(too_wide.validate().is_err());
    }

    #[test]
    fn 双线性采样遵循u环绕与v钳制() {
        // 4×2 渐变图：每行 R 从 0 到 255，G 表示行号
        let mut rgb = Vec::new();
        for y in 0..2 {
            for x in 0..4 {
                rgb.extend_from_slice(&[(x * 255 / 3) as u8, (y * 100) as u8, 0]);
            }
        }
        let img = RgbaImage::from_rgb(4, 2, &rgb).unwrap();
        let a = sample(&img, 0.0, 0.0);
        let b = sample(&img, 1.0, 0.0);
        assert_eq!(a[0], b[0], "u=0 与 u=1 应采到同一列");
        assert_eq!(a[1], 0);
        let top = sample(&img, 0.5, -1.0);
        assert_eq!(top[1], 0, "v 越界应钳到第一行");
        let bottom = sample(&img, 0.5, 2.0);
        assert_eq!(bottom[1], 100, "v 越界应钳到最后一行");
    }

    #[test]
    fn 裁切尺寸与内容正确() {
        let img = RgbaImage::solid(8, 8, [10, 20, 30, 255]).unwrap();
        let r = UvRect {
            u0: 0.25,
            v0: 0.25,
            u1: 0.75,
            v1: 0.75,
        };
        let tile = crop_uv(&img, r, 4).unwrap();
        assert_eq!((tile.width(), tile.height()), (4, 4));
        assert_eq!(tile.pixel(0, 0), Some([10, 20, 30, 255]));
        assert!(crop_uv(&img, r, 0).is_err());
    }

    #[test]
    fn 变换把局部uv映射到slot内容区() {
        let mut atlas = TileAtlas::new(AtlasConfig::new(16, 2, 4).unwrap()).unwrap();
        let img = RgbaImage::solid(8, 8, [7, 8, 9, 255]).unwrap();
        let r = UvRect {
            u0: 0.0,
            v0: 0.0,
            u1: 0.5,
            v1: 0.5,
        };
        assert_eq!(atlas.ensure(&[1], &[r], &img).unwrap(), 1);
        let t = atlas.transform(1).unwrap();
        assert_eq!(t.apply([0.0, 0.0]), t.offset);
        let end = t.apply([1.0, 1.0]);
        assert!(end[0] > t.offset[0] && end[0] < 1.0);
        assert!(end[1] > t.offset[1] && end[1] < 1.0);
        // 内容区落在第 0 个 slot 的 gutter 之后
        assert_eq!(t.offset[0], 2.0 / 80.0);
        assert_eq!(t.offset[1], 2.0 / 80.0);
        assert_eq!(t.scale, [16.0 / 80.0, 16.0 / 80.0]);
    }

    #[test]
    fn 稳定分配与回收() {
        let mut atlas = TileAtlas::new(AtlasConfig::new(16, 2, 2).unwrap()).unwrap();
        let img = RgbaImage::solid(8, 8, [1, 2, 3, 255]).unwrap();
        let r = UvRect {
            u0: 0.0,
            v0: 0.0,
            u1: 0.5,
            v1: 0.5,
        };
        assert_eq!(atlas.ensure(&[10, 11], &[r, r], &img).unwrap(), 2);
        let s10 = atlas.slots[&10];
        let s11 = atlas.slots[&11];
        // 只留 11、新进 12：11 的 slot 不变，12 复用 10 的 slot
        assert_eq!(atlas.ensure(&[11, 12], &[r, r], &img).unwrap(), 1);
        assert_eq!(atlas.slots[&11], s11);
        assert_eq!(atlas.slots[&12], s10);
        assert!(!atlas.slots.contains_key(&10));
        // 同一可见集重复调用零写入、generation 不变
        let g = atlas.generation();
        assert_eq!(atlas.ensure(&[11, 12], &[r, r], &img).unwrap(), 0);
        assert_eq!(atlas.generation(), g);
        assert_eq!(atlas.used_slots(), 2);
    }

    #[test]
    fn 超出容量时只处理前若干个() {
        let mut atlas = TileAtlas::new(AtlasConfig::new(16, 2, 2).unwrap()).unwrap();
        let img = RgbaImage::solid(8, 8, [1, 2, 3, 255]).unwrap();
        let r = UvRect {
            u0: 0.0,
            v0: 0.0,
            u1: 0.5,
            v1: 0.5,
        };
        let keys = [1u64, 2, 3, 4, 5, 6];
        let rects = [r; 6];
        assert_eq!(atlas.ensure(&keys, &rects, &img).unwrap(), 4);
        assert_eq!(atlas.used_slots(), 4);
        assert!(atlas.transform(6).is_none());
    }

    #[test]
    fn 重映射修复零度经线接缝() {
        use crate::tile_mesh::{TileSegments, generate_tile_mesh};
        use earth_math::ellipsoid::Ellipsoid;

        let rect = geo(-std::f64::consts::FRAC_PI_2, -0.2, 0.0, 0.2);
        let uv = UvRect::from_geo(rect);
        let t = UvTransform {
            offset: [0.25, 0.25],
            scale: [0.1, 0.1],
        };
        let mut mesh =
            generate_tile_mesh(&Ellipsoid::WGS84, rect, TileSegments::new(4, 2).unwrap()).unwrap();
        let stride = 5;
        // 最东一列原本 u=0，内部接近 1；重映射后应连续接近内容区右边缘
        let before = mesh.vertices[stride - 1].uv[0];
        remap_uv(&mut mesh, uv, &t).unwrap();
        let inner = mesh.vertices[stride - 2].uv[0];
        let edge = mesh.vertices[stride - 1].uv[0];
        assert!(before < 0.01, "接缝顶点原本应跳回 0");
        assert!(edge > inner, "重映射后不再反向绕行");
        assert!(edge <= (t.offset[0] + t.scale[0] + 1e-6) as f32);
        // 全局 UV 约定本身不被修改
        assert!((global_uv(0.0, 0.0)[0]).abs() < 1e-12);
    }

    #[test]
    fn 重映射后网格仍然合法且u递增() {
        use crate::tile_mesh::{TileSegments, generate_tile_mesh};
        use earth_math::ellipsoid::Ellipsoid;

        let rect = geo(0.1, -0.3, 0.9, 0.3);
        let uv = UvRect::from_geo(rect);
        let t = UvTransform {
            offset: [0.5, 0.5],
            scale: [0.05, 0.05],
        };
        let mut mesh =
            generate_tile_mesh(&Ellipsoid::WGS84, rect, TileSegments::new(8, 4).unwrap()).unwrap();
        remap_uv(&mut mesh, uv, &t).unwrap();
        mesh.validate().unwrap();
        let stride = 9;
        for ix in 1..stride {
            assert!(mesh.vertices[ix].uv[0] >= mesh.vertices[ix - 1].uv[0]);
        }
        assert!(mesh.vertices[0].uv[0] >= t.offset[0] as f32);
    }
}
