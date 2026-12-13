//! 等距圆柱 UV 与墨卡托 UV 的换算：**`shaders/earth.wgsl` 的 CPU 镜像**。
//!
//! 为什么要有镜像：着色器里的公式没法在 `cargo test` 里直接跑，但它是整个
//! 渲染层最容易错、错了又最难查的一段（错了就是「影像整体错位几十公里」，
//! 不 panic、不报错）。所以同样的公式在 Rust 里再写一遍，用已知纬度点做
//! 单元测试：
//!
//! - `0°` → 墨卡托 v = `0.5`（赤道在正中）；
//! - `±atan(sinh π)`（±85.0511°）→ `0` / `1`（墨卡托方图的上下边界）；
//! - `±90°` → clamp 后仍是 `0` / `1`（极区瓦片不产生 NaN/inf）。
//!
//! 两份实现的一致性靠三条测试守着：字面量比对（[`PI`]、[`MERCATOR_MAX_LAT`]）
//! 与「逐项数值比对」。
//!
//! 归一化公式的出处：
//! - `WebMercatorProjection.geodeticLatitudeToMercatorAngle`
//!   （Cesium.js:61056）：`0.5*log((1+sin φ)/(1-sin φ))`，等价于 `asinh(tan φ)`；
//! - `czm_latitudeToWebMercatorFraction`（Cesium.js:74034）把它归一化到瓦片；
//! - `GlobeVS` 的 `get2DMercatorYPositionFraction`（Cesium.js:203967）
//!   在换算前先 clamp 到最大纬度。

use geo_core::{MERCATOR_MAX_LAT, TileKey};

/// π（f32）。
///
/// WGSL 侧用字面量 `3.14159265358979`；有测试比对两者的 f32 位模式。
pub const PI: f32 = std::f32::consts::PI;

/// Web Mercator 的最大纬度（弧度，f32）。
///
/// 直接取 `geo_core::MERCATOR_MAX_LAT`：CPU 侧的 `Profile::tile_extent`
/// 用的就是它，GPU 侧必须同一个边界，否则最北/最南一行瓦片的采样会差半个
/// 纹素。
pub const MERCATOR_MAX_LAT_F32: f32 = MERCATOR_MAX_LAT as f32;

/// 经纬度（弧度）→ **等距圆柱全局 UV**。
///
/// ```text
/// u = (lon + π) / 2π      0 在 -180°，1 在 +180°
/// v = (lat + π/2) / π     0 在南极，  1 在北极
/// ```
///
/// 这是顶点的 UV（[`crate::mesh::Vertex::uv`]），也是片元换算墨卡托的输入。
pub fn equirect_uv(lon_rad: f64, lat_rad: f64) -> [f32; 2] {
    let u = (lon_rad + std::f64::consts::PI) / std::f64::consts::TAU;
    let v = (lat_rad + std::f64::consts::FRAC_PI_2) / std::f64::consts::PI;
    [u as f32, v as f32]
}

/// 等距圆柱 v → 墨卡托 v（**0 = 北 / 图像第一行，1 = 南**）。
///
/// ```text
/// lat = clamp((v - 0.5) * π, ±MERCATOR_MAX_LAT)   // 极区必须 clamp
/// v'  = (1 - asinh(tan lat) / π) / 2
/// ```
///
/// 与 `earth.wgsl` 的 `equirect_v_to_mercator_v` 逐字对应（`shader.rs` 的
/// 测试比对两者在多个纬度上的取值）。
pub fn equirect_v_to_mercator_v(v: f32) -> f32 {
    let lat = ((v - 0.5) * PI).clamp(-MERCATOR_MAX_LAT_F32, MERCATOR_MAX_LAT_F32);
    (1.0 - lat.tan().asinh() / PI) * 0.5
}

/// 某块瓦片的墨卡托 v 范围 `[北, 南]`（都是「0 = 北」约定）。
///
/// 墨卡托 y 随纬度单调**递减**，所以返回值第一项小于第二项。
/// 分母 `南 - 北` 恒为正，着色器里不会出现除零。
pub fn mercator_y_range(key: TileKey) -> [f32; 2] {
    let e = key.extent();
    let north = geo_core::lat_to_mercator_y(e.north());
    let south = geo_core::lat_to_mercator_y(e.south());
    [north as f32, south as f32]
}

/// 测试用的 WGSL 源码解析工具。
///
/// 只在 `cargo test` 下编译。目的：把 WGSL 的 `struct` **真的解析出来**，
/// 与 Rust 的 `size_of` / `offset_of` 逐字段比对，而不是「数一数有几行」。
#[cfg(test)]
pub(crate) mod layout_probe {
    /// 解析出来的一个字段：`(名字, 类型, 字节偏移)`。
    pub type Field = (String, String, usize);

    /// 去掉 `//` 行注释与 `/* */` 块注释。
    ///
    /// 扫描类测试必须先剥注释：注释里会写到被查的关键字（比如「不要用
    /// textureSample」），不剥就会误报。
    pub fn strip_comments(src: &str) -> String {
        let mut out = String::with_capacity(src.len());
        let bytes = src.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i] == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
                while i < bytes.len() && bytes[i] != b'\n' {
                    i += 1;
                }
            } else if bytes[i] == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
                i += 2;
                while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                    i += 1;
                }
                i = (i + 2).min(bytes.len());
            } else {
                out.push(bytes[i] as char);
                i += 1;
            }
        }
        out
    }

    /// 类型的 `(大小, 对齐)`，按 WGSL 规则。
    fn type_layout(ty: &str) -> (usize, usize) {
        match ty {
            "f32" => (4, 4),
            "vec2<f32>" => (8, 8),
            "vec3<f32>" => (12, 16),
            "vec4<f32>" => (16, 16),
            "mat4x4<f32>" => (64, 16),
            other => panic!("layout_probe 不认识的类型：{other}（新增类型时补在这里）"),
        }
    }

    fn align_up(v: usize, a: usize) -> usize {
        v.div_ceil(a) * a
    }

    /// 解析 `struct <name> { ... }`，返回 `(字段表, 结构体字节大小)`。
    ///
    /// 大小按 **uniform 地址空间**算：结构体的对齐向上取整到 16（WGSL 规定，
    /// uniform 里的结构体成员必须满足 `RequiredAlignOf = 16`）。
    pub fn struct_layout(src: &str, name: &str) -> (Vec<Field>, usize) {
        let src = strip_comments(src);
        let head = format!("struct {name} {{");
        let start = src
            .find(&head)
            .unwrap_or_else(|| panic!("WGSL 里找不到 {head}"));
        let body = &src[start + head.len()..];
        let end = body.find('}').expect("结构体没有闭合的 }");
        let mut fields = Vec::new();
        let mut offset = 0usize;
        let mut max_align = 1usize;
        for line in body[..end].lines() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let (field, ty) = line
                .split_once(':')
                .unwrap_or_else(|| panic!("字段行格式不对：{line}"));
            let ty = ty.trim().trim_end_matches(',').trim();
            let (size, align) = type_layout(ty);
            offset = align_up(offset, align);
            fields.push((field.trim().to_string(), ty.to_string(), offset));
            offset += size;
            max_align = max_align.max(align);
        }
        (fields, align_up(offset, max_align.max(16)))
    }

    /// 解析 `const <name>: f32 = <literal>;`。
    pub fn const_f32(src: &str, name: &str) -> f32 {
        let src = strip_comments(src);
        let head = format!("const {name}: f32 = ");
        let start = src
            .find(&head)
            .unwrap_or_else(|| panic!("WGSL 里找不到 {head}"));
        let rest = &src[start + head.len()..];
        let end = rest.find(';').expect("常量没有分号");
        rest[..end]
            .trim()
            .parse::<f32>()
            .unwrap_or_else(|e| panic!("常量 {name} 无法解析为 f32：{e}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use geo_core::Profile;

    /// **已知纬度点的墨卡托换算必须对**（这是整层最容易静默出错的公式）。
    ///
    /// 判据（可量化，全部有外部对照）：
    /// - 赤道 → 0.5：墨卡托方图的纵向正中就是赤道；
    /// - ±atan(sinh π) = ±85.0511287798066° → 0 / 1：这是 Cesium
    ///   `WebMercatorProjection.MaximumLatitude`（Cesium.js:61119）的定义，
    ///   即墨卡托方图的上下边界；
    /// - ±90° → clamp 后仍是 0 / 1，且**不能是 NaN**（极区瓦片走这条路）。
    #[test]
    fn 等距圆柱v转墨卡托v在已知纬度上正确() {
        let v_of = |lat_deg: f64| {
            let v = equirect_uv(0.0, lat_deg.to_radians())[1];
            equirect_v_to_mercator_v(v)
        };

        assert!(
            (v_of(0.0) - 0.5).abs() < 1e-6,
            "赤道应映射到 0.5，实际 {}",
            v_of(0.0)
        );

        // Cesium 的 MaximumLatitude：atan(sinh(π))。
        let max_lat_deg = std::f64::consts::PI.sinh().atan().to_degrees();
        assert!(
            (max_lat_deg - 85.051_128_779_806_6).abs() < 1e-9,
            "atan(sinh π) 应等于 85.0511287798066°，实际 {max_lat_deg}"
        );
        assert!(
            v_of(max_lat_deg).abs() < 1e-6,
            "北边界 {max_lat_deg}° 应映射到 0（图像第一行），实际 {}",
            v_of(max_lat_deg)
        );
        assert!(
            (v_of(-max_lat_deg) - 1.0).abs() < 1e-6,
            "南边界应映射到 1，实际 {}",
            v_of(-max_lat_deg)
        );

        // 极区：clamp 之后不能出 inf/NaN。
        //
        // 容差 1e-5 而不是 0：`geo_core::MERCATOR_MAX_LAT` 取的是
        // 1.4844228873491045，比数学上的 `atan(sinh π)`（1.4844222297453324）
        // 大 6.6e-7 rad ≈ 3.8e-5°。而 `asinh(tan lat)` 在该纬度附近对 lat 的
        // 导数是 1/cos lat ≈ 11.5，所以 v 会越界约 1.2e-6 —— 实测
        // `1.0000012`。这是**已知且无害**的偏差（只影响 clamp 边界上的
        // 墨卡托图源，那种瓦片根本不存在），但不能写成 `0.0..=1.0` 硬断言。
        for lat in [-90.0_f64, -89.999, 89.999, 90.0] {
            let v = v_of(lat);
            assert!(v.is_finite(), "{lat}° 算出非有限值 {v}");
            assert!(
                (-1e-5..=1.0 + 1e-5).contains(&v),
                "{lat}° 算出越界值 {v}（允许 ±1e-5 的 clamp 边界偏差）"
            );
        }

        // 单调性：v 随纬度升高而严格减小（否则影像会上下颠倒）。
        let mut prev = f32::INFINITY;
        for lat in [-80.0_f64, -40.0, -1.0, 0.0, 1.0, 40.0, 80.0] {
            let v = v_of(lat);
            assert!(v < prev, "{lat}° 处不单调：{v} >= {prev}");
            prev = v;
        }
    }

    /// 等距圆柱 UV 的端点必须精确落在 0 / 1（否则最外一圈瓦片会缺一条缝）。
    #[test]
    fn 等距圆柱uv端点精确() {
        let uv = equirect_uv(-std::f64::consts::PI, -std::f64::consts::FRAC_PI_2);
        assert!(
            (uv[0] - 0.0).abs() < 1e-7,
            "西边界 u 应为 0，实际 {}",
            uv[0]
        );
        assert!(
            (uv[1] - 0.0).abs() < 1e-7,
            "南边界 v 应为 0，实际 {}",
            uv[1]
        );
        let uv = equirect_uv(std::f64::consts::PI, std::f64::consts::FRAC_PI_2);
        assert!(
            (uv[0] - 1.0).abs() < 1e-7,
            "东边界 u 应为 1，实际 {}",
            uv[0]
        );
        assert!(
            (uv[1] - 1.0).abs() < 1e-7,
            "北边界 v 应为 1，实际 {}",
            uv[1]
        );
    }

    /// 瓦片的墨卡托 v 范围必须「北小南大」，且落在 [0, 1] 内（±1e-5）。
    ///
    /// 方向搞反就是整个影像南北翻转（v1 踩过：`TileId.y` 与 XYZ 行号方向相反）。
    /// 容差 1e-5 的原因见 `等距圆柱v转墨卡托v在已知纬度上正确`：geo-core 的
    /// `MERCATOR_MAX_LAT` 比 `atan(sinh π)` 大 6.6e-7 rad，极区瓦片（Geographic
    /// 覆盖到 ±90°）clamp 之后 v 会越界约 1.2e-6。
    #[test]
    fn 墨卡托v范围方向正确() {
        for profile in [Profile::Geographic, Profile::WebMercator] {
            for level in [0u32, 2, 5] {
                let (nx, ny) = profile.tiles_at(level);
                for (x, y) in [(0, 0), (nx / 2, ny / 2), (nx - 1, ny - 1)] {
                    let k = TileKey::new(profile, level, x, y).expect("合法瓦片");
                    let [north, south] = mercator_y_range(k);
                    assert!(
                        north < south,
                        "{k:?} 的墨卡托 v 必须北小南大，实际 north={north} south={south}"
                    );
                    for v in [north, south] {
                        assert!(
                            (-1e-5..=1.0 + 1e-5).contains(&v),
                            "{k:?} 墨卡托 v={v} 越界（允许 ±1e-5 的 clamp 偏差）"
                        );
                    }
                }
            }
        }
        // 整张 Web Mercator L0 瓦片正好铺满 [0, 1]。
        let k = TileKey::new(Profile::WebMercator, 0, 0, 0).expect("合法");
        let [north, south] = mercator_y_range(k);
        assert!(north.abs() < 1e-5, "Web 墨卡托 L0 北界应为 0，实际 {north}");
        assert!(
            (south - 1.0).abs() < 1e-5,
            "Web 墨卡托 L0 南界应为 1，实际 {south}"
        );
    }

    /// **WGSL 里不得出现裸的 textureSample**（v1-lessons 第一节）。
    ///
    /// 隐含 LOD 的采样只能在一致控制流里；一旦前面有提前 return，Chrome/Tint
    /// 直接判编译失败，而原生 DX12/Vulkan 容忍 —— `cargo test` 全绿、Web 全黑。
    /// `textureSampleLevel(` 不含子串 `textureSample(`，所以这个检查是精确的。
    #[test]
    fn 不得出现裸的texture_sample调用() {
        let code = layout_probe::strip_comments(crate::EARTH_WGSL);
        let hits: Vec<&str> = code
            .lines()
            .filter(|l| l.contains("textureSample("))
            .collect();
        assert!(
            hits.is_empty(),
            "earth.wgsl 出现裸 textureSample（必须用 textureSampleLevel）：{hits:?}"
        );
        assert!(
            code.contains("textureSampleLevel("),
            "earth.wgsl 应当至少有一处 textureSampleLevel"
        );
    }

    /// WGSL 的常量必须与 CPU 侧一致（否则 CPU 算的瓦片范围与 GPU 采样错位）。
    #[test]
    fn wgsl常量与rust一致() {
        let pi = layout_probe::const_f32(crate::EARTH_WGSL, "PI");
        assert_eq!(
            pi.to_bits(),
            PI.to_bits(),
            "WGSL 的 PI 与 f32::consts::PI 不一致"
        );
        let max_lat = layout_probe::const_f32(crate::EARTH_WGSL, "MERCATOR_MAX_LAT");
        assert_eq!(
            max_lat.to_bits(),
            MERCATOR_MAX_LAT_F32.to_bits(),
            "WGSL 的 MERCATOR_MAX_LAT 必须等于 geo_core::MERCATOR_MAX_LAT 降 f32 后的值"
        );
    }

    /// WGSL 里的换算函数必须存在且签名正确。
    #[test]
    fn wgsl里有换算函数() {
        let code = layout_probe::strip_comments(crate::EARTH_WGSL);
        assert!(
            code.contains("fn equirect_v_to_mercator_v(v: f32) -> f32"),
            "earth.wgsl 缺少 equirect_v_to_mercator_v"
        );
        assert!(
            code.contains("asinh(tan(lat))"),
            "换算必须用 asinh(tan lat)（墨卡托的解析形式）"
        );
    }
}
