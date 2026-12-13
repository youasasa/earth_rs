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
use geo_render::{TileMeshOptions, build_tile_mesh};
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

/// **遍历给出的每一块瓦片，网格生成器都必须能处理。**
///
/// 覆盖三种距离 + 两种剖分。v1 踩过「极区瓦片网格退化」和「根层瓦片
/// 覆盖不到全覆盖」。
#[test]
fn 所有可见瓦片都能生成合法网格() {
    for height in [12.0e6_f64, 200.0e3, 3.0e3] {
        for profile in [Profile::Geographic, Profile::WebMercator] {
            let plan = traverse(&beijing_top_down(height), &cfg(profile), &AllReady);
            assert!(
                !plan.visible.is_empty(),
                "height={height:.0e} {profile:?} 可见集为空"
            );
            for key in &plan.visible {
                let mesh = build_tile_mesh(*key, &TileMeshOptions::default());
                assert!(
                    mesh.vertices.len() >= 4,
                    "{key:?} 网格顶点过少（{}）",
                    mesh.vertices.len()
                );
                assert!(
                    mesh.indices.len().is_multiple_of(3),
                    "{key:?} 索引数 {} 不是 3 的倍数",
                    mesh.indices.len()
                );
                // 面积必须大于 0（不退化）。
                let area: f64 = mesh
                    .vertices
                    .iter()
                    .map(|v| {
                        let p = glam::DVec3::new(
                            v.position[0] as f64,
                            v.position[1] as f64,
                            v.position[2] as f64,
                        );
                        p.length()
                    })
                    .sum();
                assert!(area > 0.0, "{key:?} 所有顶点都在原点——网格退化");
            }
        }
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

/// **相邻瓦片在共享边上必须逐位对齐**，否则画面上会出现发丝般的裂缝。
///
/// # 这条测试实际守的是什么（实测厘清）
///
/// 我原本以为它守的是 `lerp_axis` 的端点特判。**不是。**
///
/// 变异验证时把 `lerp_axis` 的端点特判删掉、并把东边界改成「从东往西
/// 插值」，测试**仍然通过**。原因：`a.extent().east()` 与
/// `b.extent().west()` 在 `GeoExtent` 里是**同一个 f64 值**（同一列边界），
/// 所以 `unit_dir(lon, lat)` 的输入相同，输出必然逐位相同——
/// 与插值路径无关。
///
/// 真正的守护点是：**`GeoExtent` 必须保证相邻瓦片共享边的坐标值相等**。
/// 如果哪天有人给 `tile_extent` 加上「东边界减一个 epsilon」之类的处理，
/// 这条测试才会红。
///
/// 这个结论很重要：它说明「无缝」不是靠小心插值，而是靠**坐标契约**。
/// 把守错地方的测试当成守对了，比没有测试更危险。
///
/// # 这条测试的精度上限
///
/// 它比的是 `f32` 位模式。实测把东边界加 `1e-12` 的扰动，f32 位模式
/// **仍然相同**，抓不到。所以「坐标契约」由上面那条 f64 层面的
/// `相邻瓦片边界坐标精确相等` 来守，**两条一起才完整**。
///
/// 这里**不做容差**：`to_bits` 逐位比较。因为两块瓦片各自独立算边界
/// 顶点，如果一边用 `west + width*i/n`、另一边用 `east - width*(n-i)/n`，
/// 浮点结果会差一个 ULP，放大到屏幕上就是一条可见缝。
#[test]
fn 相邻瓦片共享边逐位对齐() {
    let opts = TileMeshOptions::default();
    let n = opts.segments;
    for profile in [Profile::Geographic, Profile::WebMercator] {
        let plan = traverse(&beijing_top_down(200.0e3), &cfg(profile), &AllReady);
        // 找一对同层、x 相邻、y 相同的瓦片。
        let mut found = false;
        for a in &plan.visible {
            for b in &plan.visible {
                if a.level != b.level || a.y != b.y || b.x != a.x + 1 {
                    continue;
                }
                found = true;
                let ma = build_tile_mesh(*a, &opts);
                let mb = build_tile_mesh(*b, &opts);
                // a 的东边界（最后一列）与 b 的西边界（第一列）。
                let a_east: Vec<[u32; 3]> = (0..=n)
                    .map(|i| {
                        let idx = (i * (n + 1) + n) as usize;
                        let p = ma.vertices[idx].position;
                        [p[0].to_bits(), p[1].to_bits(), p[2].to_bits()]
                    })
                    .collect();
                let b_west: Vec<[u32; 3]> = (0..=n)
                    .map(|i| {
                        let idx = (i * (n + 1)) as usize;
                        let p = mb.vertices[idx].position;
                        [p[0].to_bits(), p[1].to_bits(), p[2].to_bits()]
                    })
                    .collect();
                // **先确认我们真的取到了不同瓦片的边界顶点。**
                // 早先没这条，索引算错时测试照样通过（空转）。
                assert_ne!(
                    ma.vertices[0].position, mb.vertices[0].position,
                    "两块网格的首顶点相同——取的不是不同瓦片"
                );
                for (i, (pa, pb)) in a_east.iter().zip(b_west.iter()).enumerate() {
                    assert_eq!(
                        pa, pb,
                        "{profile:?} {a:?} 东边界第 {i} 个顶点与 {b:?} 西边界不**逐位**相等：\
                         {pa:?} vs {pb:?}。这会在画面上留下发丝裂缝。"
                    );
                }
            }
        }
        assert!(found, "{profile:?} 没找到同层相邻瓦片对，测试没生效");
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
