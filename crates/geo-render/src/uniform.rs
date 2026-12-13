//! uniform 结构与 **WGSL 的字节布局契约**。
//!
//! # 为什么这个文件值得单独存在
//!
//! v1 在这里栽过两次（`docs/design/v1-lessons.md` 第一节）：
//!
//! - Rust 结构体漏了一个字段（96 字节，WGSL 那边是 112）：原生 wgpu 容忍
//!   「缓冲比着色器大」，**Web 严格拒绝**，整条管线变成
//!   `invalid due to a previous error`，而错误信息里根本看不到「字段漏了」。
//! - 结构体顺序与 WGSL 不一致：所有数值都错，但不 panic、不报错。
//!
//! 所以这里做的不是「定义两个 struct」，而是**把布局本身变成可测试的东西**：
//! 本文件的测试会去解析 `shaders/earth.wgsl` 里的 `struct` 定义，按 WGSL 的
//! 对齐规则算出每个字段的偏移，再与 `std::mem::offset_of!` 逐字段比对。
//! 顺序、名字、大小、隐式 padding 任何一处不同都会红。
//!
//! # 两个 uniform 的分工
//!
//! - [`FrameUniform`]：每帧一份（矩阵、相机、太阳、椭球）。
//! - [`TileUniform`]：每张瓦片一份（本瓦片的 UV 矩形、墨卡托范围、图源类型）。
//!
//! 拆开是为了让 per-frame 的数据每帧只写一次，per-tile 的数据随瓦片常驻；
//! 也避免「往 frame 里塞 per-tile 字段」这种把 bug 藏起来的设计。

use bytemuck::{Pod, Zeroable};
use geo_core::{TileKey, lat_to_mercator_y};

/// 每帧一份的 uniform，与 `earth.wgsl` 的 `struct Frame` 逐字节一致。
///
/// ```text
/// 偏移  大小  字段
///    0    64  view_proj   mat4x4<f32>   相机相对（RTC）的视图投影，平移为零
///   64    16  eye_position vec4<f32>    xyz = 相机在 RTC 空间的位置（米）
///   80    16  sun_direction vec4<f32>   xyz = 太阳方向，w = 环境光系数
///   96    16  ellipsoid     vec4<f32>   xyz = 椭球半径 (a,b,c)（米）
///  112    16  rtc_offset    vec4<f32>   xyz = RTC 原点的 ECEF 坐标（米）
///  ---   128  合计
/// ```
///
/// 用 `vec4` 而不是 `vec3` 装 xyz 是**故意的**：WGSL 里 `vec3<f32>` 的对齐是
/// 16、大小是 12，紧跟着一个 `f32` 时会「好像能塞进去」但实际上有隐式
/// padding —— 那正是 v1 字节数对不上的根源。统一用 `vec4` 让布局一眼可算。
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Pod, Zeroable)]
pub struct FrameUniform {
    /// 相机相对（RTC）的视图投影矩阵，**平移为零**。
    ///
    /// 平移必须为零：绝对 ECEF 是 6.4e6 米量级，f32 的 ulp 是 0.5 米，
    /// 把它塞进矩阵等于把精度直接扔掉。相机与顶点都要先减 RTC 原点。
    pub view_proj: [[f32; 4]; 4],
    /// xyz = 相机在 RTC 空间中的位置（米）；w 未用。
    ///
    /// 当前着色器只用 `rtc_offset` / `ellipsoid`，这个字段留给接下来要加的
    /// 大气与雾（需要「像素到相机的距离」）。放在同一份 uniform 里，避免
    /// 每加一个效果就多一次绑定。
    pub eye_position: [f32; 4],
    /// xyz = 太阳方向（RTC 空间，已归一化）；w = 环境光系数（0..1）。
    pub sun_direction: [f32; 4],
    /// xyz = 椭球半径 `(a, b, c)`（米）；w 未用。
    pub ellipsoid: [f32; 4],
    /// xyz = RTC 原点的 ECEF 坐标（米）；w 未用。
    ///
    /// 由 app 在 **f64** 里算好再降 f32（通常是瓦片中心点的 ECEF）。
    pub rtc_offset: [f32; 4],
}

impl FrameUniform {
    /// 字节数。等于 `earth.wgsl` 里 `struct Frame` 的大小。
    pub const SIZE: usize = 128;
}

/// 每张瓦片一份的 uniform，与 `earth.wgsl` 的 `struct TileData` 逐字节一致。
///
/// ```text
/// 偏移  大小  字段
///    0    16  uv_rect     vec4<f32>   u0, v0, u1, v1（等距圆柱全局 UV）
///   16     8  mercator_y  vec2<f32>   x = 北边界（小），y = 南边界（大）
///   24     4  mode        f32         0 = 等距圆柱纹理，1 = 墨卡托纹理
///   28     4  opacity     f32
///  ---    32  合计
/// ```
///
/// 注意 `mercator_y` 是 `vec2`（对齐 8）：它后面紧跟两个 `f32`，正好填满
/// 32 字节，没有任何隐式 padding —— 这条也被测试钉住。
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Pod, Zeroable)]
pub struct TileUniform {
    /// 本瓦片在等距圆柱全局 UV 中的矩形：`u0, v0, u1, v1`。
    pub uv_rect: [f32; 4],
    /// 本瓦片的墨卡托 v 范围 `[北, 南]`（「0 = 北」约定，见
    /// [`crate::shader::equirect_v_to_mercator_v`]）。
    pub mercator_y: [f32; 2],
    /// 图源类型：[`Self::MODE_EQUIRECT`] 或 [`Self::MODE_MERCATOR`]。
    pub mode: f32,
    /// 不透明度（0..=1）。
    pub opacity: f32,
}

impl TileUniform {
    /// 字节数。等于 `earth.wgsl` 里 `struct TileData` 的大小。
    pub const SIZE: usize = 32;

    /// `mode` 取值：纹理是等距圆柱（Geographic 图源）。
    pub const MODE_EQUIRECT: f32 = 0.0;
    /// `mode` 取值：纹理是墨卡托（XYZ 图源）。
    pub const MODE_MERCATOR: f32 = 1.0;

    /// 按瓦片算出 uniform：UV 矩形来自 `TileKey::extent()`，墨卡托范围来自
    /// `geo_core::lat_to_mercator_y`（与 `earth.wgsl` 的公式同源）。
    ///
    /// `mode` 传 [`Self::MODE_EQUIRECT`] / [`Self::MODE_MERCATOR`]，
    /// 其它值按「大于 0.5 即墨卡托」处理（与着色器的判断一致）。
    pub fn for_tile(key: TileKey, mode: f32) -> Self {
        let e = key.extent();
        let [u0, v0] = crate::shader::equirect_uv(e.west(), e.south());
        let [u1, v1] = crate::shader::equirect_uv(e.east(), e.north());
        let north = lat_to_mercator_y(e.north()) as f32;
        let south = lat_to_mercator_y(e.south()) as f32;
        Self {
            uv_rect: [u0, v0, u1, v1],
            mercator_y: [north, south],
            mode,
            opacity: 1.0,
        }
    }

    /// 等距圆柱全局 UV → 本瓦片的纹理坐标。**`earth.wgsl` 的 `tile_texture_uv` 的镜像**。
    ///
    /// 约定：`t = 0` 对应图像第一行（北），`t = 1` 对应最后一行（南）——
    /// 与 wgpu 上传图像时的行序一致，app 不用翻转图片。
    pub fn tile_texture_uv(&self, uv_global: [f32; 2]) -> [f32; 2] {
        let width = (self.uv_rect[2] - self.uv_rect[0]).max(1e-9);
        let u = (uv_global[0] - self.uv_rect[0]) / width;
        // 等距圆柱：v 从南 0 到北 1，图像坐标要翻过来（北 = 0）。
        let mut t =
            (self.uv_rect[3] - uv_global[1]) / (self.uv_rect[3] - self.uv_rect[1]).max(1e-9);
        if self.mode > 0.5 {
            let merc = crate::shader::equirect_v_to_mercator_v(uv_global[1]);
            t = (merc - self.mercator_y[0]) / (self.mercator_y[1] - self.mercator_y[0]).max(1e-9);
        }
        [u.clamp(0.0, 1.0), t.clamp(0.0, 1.0)]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shader::layout_probe;
    use geo_core::Profile;

    /// Rust 结构体的每个字段偏移与 WGSL 的解析结果**逐个相等**，总大小也相等。
    ///
    /// 这条是 v1「96 vs 112 字节」的直接守卫：漏字段 → 字段表长度不同 →
    /// 红；顺序换了 → 名字对不上 → 红；加了一个隐式 padding → 偏移不同 → 红。
    fn assert_matches_wgsl(wgsl_struct: &str, fields: &[(&str, usize)], rust_size: usize) {
        let (parsed, wgsl_size) = layout_probe::struct_layout(crate::EARTH_WGSL, wgsl_struct);
        assert_eq!(
            parsed.len(),
            fields.len(),
            "WGSL 的 struct {wgsl_struct} 有 {} 个字段，Rust 侧只有 {} 个（漏字段就是 v1 的 96 vs 112）",
            parsed.len(),
            fields.len()
        );
        for (i, (name, offset)) in fields.iter().enumerate() {
            let (wgsl_name, wgsl_ty, wgsl_off) = &parsed[i];
            assert_eq!(
                wgsl_name, name,
                "第 {i} 个字段名不一致：WGSL 是 {wgsl_name}，Rust 是 {name}"
            );
            assert_eq!(
                wgsl_off, offset,
                "字段 {name}（{wgsl_ty}）偏移不一致：WGSL {wgsl_off}，Rust {offset}"
            );
        }
        assert_eq!(
            wgsl_size, rust_size,
            "struct {wgsl_struct} 总字节数不一致：WGSL {wgsl_size}，Rust {rust_size}"
        );
    }

    /// **`FrameUniform` 必须与 `struct Frame` 逐字节一致**（含字段顺序）。
    #[test]
    fn frame字节布局与wgsl一致() {
        assert_eq!(std::mem::size_of::<FrameUniform>(), FrameUniform::SIZE);
        assert_matches_wgsl(
            "Frame",
            &[
                ("view_proj", std::mem::offset_of!(FrameUniform, view_proj)),
                (
                    "eye_position",
                    std::mem::offset_of!(FrameUniform, eye_position),
                ),
                (
                    "sun_direction",
                    std::mem::offset_of!(FrameUniform, sun_direction),
                ),
                ("ellipsoid", std::mem::offset_of!(FrameUniform, ellipsoid)),
                ("rtc_offset", std::mem::offset_of!(FrameUniform, rtc_offset)),
            ],
            std::mem::size_of::<FrameUniform>(),
        );
        // 显式钉住数值：偏移 0/64/80/96/112、总 128。
        assert_eq!(std::mem::offset_of!(FrameUniform, view_proj), 0);
        assert_eq!(std::mem::offset_of!(FrameUniform, eye_position), 64);
        assert_eq!(std::mem::offset_of!(FrameUniform, sun_direction), 80);
        assert_eq!(std::mem::offset_of!(FrameUniform, ellipsoid), 96);
        assert_eq!(std::mem::offset_of!(FrameUniform, rtc_offset), 112);
        // uniform 缓冲的大小必须是 16 的倍数（WGSL 的 uniform 对齐要求）。
        assert_eq!(FrameUniform::SIZE % 16, 0);
    }

    /// **`TileUniform` 必须与 `struct TileData` 逐字节一致**。
    #[test]
    fn tile字节布局与wgsl一致() {
        assert_eq!(std::mem::size_of::<TileUniform>(), TileUniform::SIZE);
        assert_matches_wgsl(
            "TileData",
            &[
                ("uv_rect", std::mem::offset_of!(TileUniform, uv_rect)),
                ("mercator_y", std::mem::offset_of!(TileUniform, mercator_y)),
                ("mode", std::mem::offset_of!(TileUniform, mode)),
                ("opacity", std::mem::offset_of!(TileUniform, opacity)),
            ],
            std::mem::size_of::<TileUniform>(),
        );
        assert_eq!(std::mem::offset_of!(TileUniform, uv_rect), 0);
        assert_eq!(std::mem::offset_of!(TileUniform, mercator_y), 16);
        assert_eq!(std::mem::offset_of!(TileUniform, mode), 24);
        assert_eq!(std::mem::offset_of!(TileUniform, opacity), 28);
        assert_eq!(TileUniform::SIZE % 16, 0);
    }

    /// bytemuck 的 `Pod` 要求「无 padding 且全零合法」：`bytes_of` 必须能直接
    /// 丢进 `queue.write_buffer`。
    #[test]
    fn 两个uniform都能直接转字节() {
        let f = FrameUniform::default();
        assert_eq!(bytemuck::bytes_of(&f).len(), FrameUniform::SIZE);
        let t = TileUniform::default();
        assert_eq!(bytemuck::bytes_of(&t).len(), TileUniform::SIZE);
        // 全零必须合法（Pod 契约）：零化的 TileUniform 是 (0,0,0,0)/(0,0)/0/0。
        let z: TileUniform = bytemuck::Zeroable::zeroed();
        assert_eq!(z.uv_rect, [0.0; 4]);
        assert_eq!(z.mode, 0.0);
    }

    /// **瓦片纹理坐标在四个角上必须落在 (0,0)/(1,0)/(0,1)/(1,1)**。
    ///
    /// 这是「等距圆柱 UV → 瓦片纹理坐标」的端到端判据：
    /// - 西北角 (u0, v1) → (0, 0)（图像左上）；
    /// - 东南角 (u1, v0) → (1, 1)（图像右下）。
    ///
    /// 两种图源都必须满足；东西翻转或南北翻转都会让某两个角对不上。
    #[test]
    fn 四角映射到纹理四角() {
        for profile in [Profile::Geographic, Profile::WebMercator] {
            for level in [0u32, 1, 4] {
                let (nx, ny) = profile.tiles_at(level);
                for (x, y) in [(0, 0), (nx / 2, ny / 2), (nx - 1, ny - 1)] {
                    let k = TileKey::new(profile, level, x, y).expect("合法瓦片");
                    for mode in [TileUniform::MODE_EQUIRECT, TileUniform::MODE_MERCATOR] {
                        let u = TileUniform::for_tile(k, mode);
                        // Web 墨卡托 L0 的南北边界正好是 ±85.05°，
                        // 与图片一致，四种情况都应该是精确的角点。
                        let sw = u.tile_texture_uv([u.uv_rect[0], u.uv_rect[1]]);
                        let nw = u.tile_texture_uv([u.uv_rect[0], u.uv_rect[3]]);
                        let ne = u.tile_texture_uv([u.uv_rect[2], u.uv_rect[3]]);
                        let se = u.tile_texture_uv([u.uv_rect[2], u.uv_rect[1]]);
                        let eps = 2e-3;
                        for (name, got, want) in [
                            ("西南", sw, [0.0, 1.0]),
                            ("西北", nw, [0.0, 0.0]),
                            ("东北", ne, [1.0, 0.0]),
                            ("东南", se, [1.0, 1.0]),
                        ] {
                            assert!(
                                (got[0] - want[0]).abs() < eps && (got[1] - want[1]).abs() < eps,
                                "{profile:?} L{level}({x},{y}) mode={mode} 的{name}角映射到 {got:?}，应为 {want:?}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// **墨卡托纹理的已知纬度必须落在墨卡托真值上**。
    ///
    /// 这条抓的是「把等距圆柱 v 直接当墨卡托 v 用」的错误 —— 那种写法在
    /// 赤道附近看不出来，但高纬度会整体偏移。量化对照：纬度 60° 处
    ///
    /// ```text
    /// 等距圆柱给出的纹理 v = 1 - (60+90)/180      = 0.1667
    /// 墨卡托真值          = (1 - asinh(tan 60°)/π)/2 = 0.2904
    /// ```
    ///
    /// 相差 0.124，在 256² 的瓦片上就是 32 个像素 —— 用 1e-5 的门限可以
    /// 明确区分两者。
    #[test]
    fn 墨卡托纹理在已知纬度上正确() {
        let k = TileKey::new(Profile::WebMercator, 0, 0, 0).expect("合法");
        let u = TileUniform::for_tile(k, TileUniform::MODE_MERCATOR);
        let uv = u.tile_texture_uv([0.5, 0.5]); // 赤道、本初子午线
        assert!(
            (uv[0] - 0.5).abs() < 1e-5 && (uv[1] - 0.5).abs() < 1e-5,
            "墨卡托 L0 的中心应映射到 (0.5, 0.5)，实际 {uv:?}"
        );
        let v_60 = crate::shader::equirect_uv(0.0, 60.0_f64.to_radians())[1];
        let uv60 = u.tile_texture_uv([0.5, v_60]);
        let true_v =
            (1.0 - (std::f64::consts::PI / 3.0).tan().asinh() / std::f64::consts::PI) * 0.5;
        assert!(
            (0.1666 - uv60[1] as f64).abs() > 0.1,
            "等距圆柱 v 直接当纹理坐标会给 0.1667，实现却给了 {}（看起来就是没做换算）",
            uv60[1]
        );
        assert!(
            (uv60[1] as f64 - true_v).abs() < 1e-5,
            "60° 处应是墨卡托真值 {true_v}，实际 {}",
            uv60[1]
        );
    }

    /// `for_tile` 的 uv 矩形必须与网格顶点的 UV 范围完全吻合（同一套坐标）。
    #[test]
    fn uv矩形与网格uv范围吻合() {
        let k = TileKey::new(Profile::Geographic, 5, 40, 20).expect("合法");
        let mesh = crate::mesh::build_tile_mesh(k, &Default::default());
        let u = TileUniform::for_tile(k, TileUniform::MODE_EQUIRECT);
        let mut min = [f32::INFINITY; 2];
        let mut max = [f32::NEG_INFINITY; 2];
        for v in &mesh.vertices {
            for axis in 0..2 {
                min[axis] = min[axis].min(v.uv[axis]);
                max[axis] = max[axis].max(v.uv[axis]);
            }
        }
        for axis in 0..2 {
            assert!(
                (u.uv_rect[axis] - min[axis]).abs() < 1e-6,
                "轴 {axis} 的最小 UV 不一致：uniform {} vs 网格 {}",
                u.uv_rect[axis],
                min[axis]
            );
            assert!(
                (u.uv_rect[axis + 2] - max[axis]).abs() < 1e-6,
                "轴 {axis} 的最大 UV 不一致：uniform {} vs 网格 {}",
                u.uv_rect[axis + 2],
                max[axis]
            );
        }
    }
}
