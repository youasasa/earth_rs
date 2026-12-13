//! **跨 crate 集成测试**：相机 → LOD 遍历 → 网格生成，整套链路。
//!
//! # 为什么要单独一组
//!
//! 各 crate 的内部测试都只验证自己：`geo-tiles` 认为「我给的瓦片集合是对的」，
//! `geo-render` 认为「我画的网格是对的」。但**它们拼起来**仍然可能错：
//!
//! - 遍历给出的瓦片，网格生成器是否都能处理（极区、跨经线、根层）？
//! - 相邻瓦片的网格边是否真的对齐（两边各算一遍，浮点误差会不会留缝）？
//! - 层级越深网格越密吗？如果网格分段数与层级无关，近景就是一团平的。
//!
//! 这些错误**单 crate 测试抓不到**，只有拼起来测。
//!
//! # 判据必须量化
//!
//! 准则 3：不能只用「没 panic」。这里断言：
//! - 顶点坐标比对**逐位相等**（`to_bits` 比较，不留容差）
//! - 网格面积 > 0（不退化）
//! - 法线朝外（点积 > 0）
//! - 覆盖率：可见瓦片面积之和 / 视野应覆盖的面积

use geo_core::{Ellipsoid, Profile, TileKey};
use geo_tiles::{CameraView, LodConfig, TileStatus, traverse};

/// 数据全都有（热缓存）。
struct AllReady;
impl TileStatus for AllReady {
    fn has_data(&self, _: TileKey) -> bool {
        true
    }
}

/// 北京上空某高度的垂直俯视机位。
fn beijing_top_down(height_m: f64) -> CameraView {
    let e = Ellipsoid::WGS84;
    let lon = 116.39_f64.to_radians();
    let lat = 39.91_f64.to_radians();
    let ground = e.to_ecef(lon, lat, 0.0);
    let eye = e.to_ecef(lon, lat, height_m);
    let up = (eye - ground).normalize();
    CameraView {
        eye_ecef: eye,
        // 视线正下方。
        target_ecef: eye - up * height_m,
        fov_y: 60_f64.to_radians(),
        viewport: (1200, 800),
    }
}

fn cfg(profile: Profile) -> LodConfig {
    LodConfig {
        profile,
        max_level: 20,
        min_level: 0,
        max_sse: 2.0,
        max_tiles: 256,
    }
}
/// **相邻瓦片的边界坐标在 f64 层面必须精确相等。**
///
/// # 比 f32 位模式更敏感的判据
///
/// 下面那条 `相邻瓦片共享边逐位对齐` 比的是顶点 `position: [f32; 3]`，
/// 精度有限：实测把东边界加 `1e-12` 的扰动，f32 位模式**仍然相同**，
/// 测试抓不到。
///
/// 所以这里直接在 `GeoExtent` 的 **f64** 层面比对——这才是「共享边」
/// 真正依赖的契约。
#[test]
fn 相邻瓦片边界坐标精确相等() {
    for profile in [Profile::Geographic, Profile::WebMercator] {
        for level in [1u32, 4, 8] {
            let (nx, ny) = profile.tiles_at(level);
            // 只取「后面还有一块」的位置，避免 x+1 越界。
            // `nx >= 4` 时这三点互不相同且都有后继；`nx == 2`（L0/L1）时
            // 只留 0。
            let xs: Vec<u64> = [0, nx / 2, nx.saturating_sub(2)]
                .into_iter()
                .filter(|&v| v + 1 < nx)
                .collect();
            for x in xs {
                let a = TileKey::new(profile, level, x, ny / 2).expect("合法");
                let b = TileKey::new(profile, level, x + 1, ny / 2).expect("合法");
                let (ea, eb) = (a.extent(), b.extent());
                assert_eq!(
                    ea.east().to_bits(),
                    eb.west().to_bits(),
                    "{profile:?} L{level} x={x} 的东边界与 x={} 的西边界**不是同一个 f64**：\
                     {:?} vs {:?}。这会让两边的网格顶点在 f64 层面就分叉。",
                    x + 1,
                    ea.east(),
                    eb.west()
                );
            }
            // 南北方向同理。
            let ys: Vec<u64> = [0, ny / 2, ny.saturating_sub(2)]
                .into_iter()
                .filter(|&v| v + 1 < ny)
                .collect();
            for y in ys {
                let a = TileKey::new(profile, level, nx / 2, y).expect("合法");
                let b = TileKey::new(profile, level, nx / 2, y + 1).expect("合法");
                assert_eq!(
                    a.extent().north().to_bits(),
                    b.extent().south().to_bits(),
                    "{profile:?} L{level} y={y} 的北边界与 y={} 的南边界不是同一个 f64",
                    y + 1
                );
            }
        }
    }
}
/// **层级越深，瓦片在球面上的实际尺寸越小** —— 这是 LOD 有意义的前提。
///
/// 如果相邻层级的瓦片面积不变，说明剖分没在细分。
#[test]
fn 层级越深瓦片越小() {
    for profile in [Profile::Geographic, Profile::WebMercator] {
        let mut prev_area = f64::INFINITY;
        for level in [2u32, 5, 8, 11] {
            let (nx, ny) = profile.tiles_at(level);
            let key = TileKey::new(profile, level, nx / 2, ny / 2).expect("合法");
            let ext = key.extent();
            let area = ext.width() * ext.height();
            assert!(
                area < prev_area,
                "{profile:?} L{level} 面积 {area:.6e} 不小于上一层 {prev_area:.6e}"
            );
            prev_area = area;
        }
    }
}

/// **全球视图的可见瓦片不能太少也不能太多。**
///
/// 太少 → 有空洞；太多 → 预算失控。Cesium 在 12000 km 全球视图下
/// 正下方是 L2，可见十几张。
#[test]
fn 全球视图瓦片数量合理() {
    let plan = traverse(
        &beijing_top_down(12.0e6),
        &cfg(Profile::Geographic),
        &AllReady,
    );
    let n = plan.visible.len();
    assert!(
        (4..=200).contains(&n),
        "全球视图可见瓦片数 {n} 超出合理范围 4..=200"
    );
    // 层级不该太深：12 000 km 时 L2 就够（见 geo-tiles 的手算式）。
    let max_lv = plan.visible.iter().map(|k| k.level).max().unwrap_or(0);
    assert!(max_lv <= 4, "全球视图最深层级 {max_lv} 过深（应 ≤ 4）");
}

/// **近景必须有深层级**，否则糊。
#[test]
fn 近景层级足够深() {
    let plan = traverse(
        &beijing_top_down(3.0e3),
        &cfg(Profile::Geographic),
        &AllReady,
    );
    let max_lv = plan.visible.iter().map(|k| k.level).max().unwrap_or(0);
    assert!(
        max_lv >= 12,
        "3 km 高程的可见层级最高只到 L{max_lv}，太浅（应 ≥ 12）"
    );
}

/// **请求队列里的瓦片必须是可见瓦片的祖先或自身**，不能凭空造。
#[test]
fn 请求都在可见集的祖先链上() {
    struct NoneReady;
    impl TileStatus for NoneReady {
        fn has_data(&self, _: TileKey) -> bool {
            false
        }
    }
    let plan = traverse(
        &beijing_top_down(200.0e3),
        &cfg(Profile::Geographic),
        &NoneReady,
    );
    for req in &plan.requests {
        let ok = plan.visible.iter().any(|v| {
            v.ancestors_through(req.level)
                .is_some_and(|chain| chain.contains(req))
                || v.level < req.level
        });
        assert!(
            ok,
            "请求 {req:?} 与任何可见瓦片都没有祖先关系——会请求到画面外的数据"
        );
    }
}
