//! 分块 LOD 渲染集成测试：**真的画多个瓦片并读回像素**。
//!
//! # 这里要抓的静默 bug
//!
//! `GlobeRenderer` 改成遍历 `Vec<GpuMesh>` 之后，最容易犯的错是：
//! 绑定组只设一次，但循环里忘了切换 vertex/index buffer，结果
//! **所有 draw call 都在重复画第一个瓦片**。画面不会黑、不报错，
//! 只是地球少了一多半——和之前「R 被乘两次」是同一类问题。
//!
//! 所以这里不只检查「画面非空」，还做两个对照：
//!
//! 1. 全量瓦片 vs 单个瓦片：覆盖率必须显著不同（证明每段都画了）；
//! 2. 全量瓦片 vs 整球单网格：覆盖率必须接近（证明拼接无缺块）。
//!
//! 无 GPU 的 CI 环境跳过而不是失败。

use std::f64::consts::{FRAC_PI_2, PI};

use earth_formats::{
    Mesh,
    atlas::{AtlasConfig, AtlasRegion, TileAtlas, UvRect, UvTransform, remap_uv},
    imagery::RgbaImage,
    sphere,
    tile_mesh::{GeoRect, TileSegments, generate_tile_mesh},
};
use earth_math::camera::Camera;
use earth_math::ellipsoid::{Cartographic, Ellipsoid};
use earth_math::relative::RelativeTransform;
use earth_renderer::globe::OffscreenTarget;
use earth_renderer::{CapabilityTier, GlobeRenderer, ModelDraw, RenderContext};
use glam::{DMat4, DVec3};

const W: u32 = 320;
const H: u32 = 240;
const COLOR: [f32; 4] = [0.25, 0.5, 0.85, 1.0];
/// Geographic level 1：4 列 × 2 行，铺满全球。
const NX: u64 = 4;
const NY: u64 = 2;

fn try_ctx() -> Option<RenderContext> {
    RenderContext::new_headless(CapabilityTier::Basic).ok()
}

fn camera_over_earth() -> Camera {
    let e = Ellipsoid::WGS84;
    let eye = e.to_cartesian(Cartographic::from_degrees(116.39, 39.91, 2.0e7).expect("坐标合法"));
    Camera::look_at(eye, DVec3::ZERO, DVec3::Z, 60.0_f64.to_radians(), W, H).expect("相机应可创建")
}

/// 距地表 1500 km 的斜视相机。
///
/// 用于需要模型占据可观像素的测试：20000 km 高空下几百公里的立方体
/// 只有二十来个像素，颜色统计会被噪声主导。
fn near_camera() -> Camera {
    let e = Ellipsoid::WGS84;
    Camera::look_at(
        e.to_cartesian(Cartographic::from_degrees(116.39, 39.91, 1.5e6).unwrap()),
        e.to_cartesian(Cartographic::from_degrees(116.39, 39.91, 0.0).unwrap()),
        DVec3::Z,
        60.0_f64.to_radians(),
        W,
        H,
    )
    .expect("相机应可创建")
}

/// 视线正对 level-1 瓦片边界（经度 90°、纬度 0°），
/// 用于验证拾取 ID 会随像素跨瓦片而切换。
fn camera_over_tile_boundary() -> Camera {
    let e = Ellipsoid::WGS84;
    let eye = e.to_cartesian(Cartographic::from_degrees(90.0, 0.0, 2.0e7).expect("坐标合法"));
    Camera::look_at(eye, DVec3::ZERO, DVec3::Z, 60.0_f64.to_radians(), W, H).expect("相机应可创建")
}

/// 设置相机与物体变换。
///
/// **大气散射显式关闭**（强度 0）。这些用例验证的是几何、图集 slot 采样、
/// 深度与剔除，判据多为「像素颜色桶数量」「特定位置是否变色」——
/// 大气给球体边缘加的蓝色渐变会额外制造大量颜色，把这类判据搅乱
/// （实测：`图集模式下每个瓦片采样各自的slot` 因此失败）。
///
/// 大气本身由 `earth-engine` 的「大气辉光只加在边缘且不污染正面」覆盖，
/// 那里用开/关两态差分，不受其它因素干扰。
fn setup(r: &GlobeRenderer, ctx: &RenderContext, cam: &Camera) {
    let rel = RelativeTransform::compute(DMat4::IDENTITY, cam.eye, cam.camera_to_ecef).unwrap();
    r.set_camera_with_atmosphere(
        ctx,
        cam.projection_matrix().unwrap().to_cols_array_2d(),
        0.0,
    );
    r.set_object(ctx, &rel, COLOR);
}

/// Geographic level 1 的全部 8 个经纬度矩形。
///
/// 边界用 `-π + k·dlon` 这种统一表达式，保证相邻瓦片的 `east` 与
/// `west` 逐位相同（见 `tile_mesh` 的无缝拼接测试）。
fn global_rects() -> Vec<GeoRect> {
    let dlon = 2.0 * PI / NX as f64;
    let dlat = PI / NY as f64;
    let mut out = Vec::new();
    for y in 0..NY {
        for x in 0..NX {
            out.push(
                GeoRect::new(
                    -PI + x as f64 * dlon,
                    -FRAC_PI_2 + y as f64 * dlat,
                    -PI + (x + 1) as f64 * dlon,
                    -FRAC_PI_2 + (y + 1) as f64 * dlat,
                )
                .expect("瓦片矩形合法"),
            );
        }
    }
    out
}

/// 生成 Geographic level 1 的全部 8 个瓦片网格。
fn global_tiles() -> Vec<Mesh> {
    let e = Ellipsoid::WGS84;
    let seg = TileSegments::new(16, 16).unwrap();
    global_rects()
        .iter()
        .map(|&rect| generate_tile_mesh(&e, rect, seg).expect("瓦片网格应可生成"))
        .collect()
}

/// 统计与清屏色明显不同的像素数（BGRA8 sRGB）。
fn non_background(pixels: &[u8]) -> usize {
    const BG: [f64; 3] = [69.0, 48.0, 39.0]; // B, G, R
    let mut n = 0;
    for px in pixels.as_chunks::<4>().0 {
        let dist = ((f64::from(px[0]) - BG[0]).powi(2)
            + (f64::from(px[1]) - BG[1]).powi(2)
            + (f64::from(px[2]) - BG[2]).powi(2))
        .sqrt();
        if dist > 6.0 {
            n += 1;
        }
    }
    n
}

fn render_pixels(ctx: &RenderContext, r: &GlobeRenderer, cam: &Camera) -> Vec<u8> {
    setup(r, ctx, cam);
    let target = OffscreenTarget::new(ctx, W, H);
    r.render(ctx, &target.view).expect("绘制应成功");
    target.read_back(ctx).expect("读回应成功")
}

/// 量化颜色桶数（RGB 各取高 3 位），用来衡量画面颜色多样性。
///
/// 读回是 **BGRA8 sRGB**，所以 R 在索引 2、B 在索引 0。
fn color_buckets(pixels: &[u8]) -> usize {
    let mut seen = [false; 512];
    for px in pixels.as_chunks::<4>().0 {
        let r = (px[2] >> 5) as usize;
        let g = (px[1] >> 5) as usize;
        let b = (px[0] >> 5) as usize;
        seen[(r << 6) | (g << 3) | b] = true;
    }
    seen.iter().filter(|&&v| v).count()
}

/// 球内（与清屏色明显不同）像素的平均 **RGB**。
///
/// 读回是 BGRA8 sRGB，所以 R 在索引 2、B 在索引 0。
fn mean_rgb(pixels: &[u8]) -> (f64, f64, f64) {
    const BG: [f64; 3] = [69.0, 48.0, 39.0]; // B, G, R
    let mut sum = [0f64; 3];
    let mut n = 0f64;
    for px in pixels.as_chunks::<4>().0 {
        let dist = ((f64::from(px[0]) - BG[0]).powi(2)
            + (f64::from(px[1]) - BG[1]).powi(2)
            + (f64::from(px[2]) - BG[2]).powi(2))
        .sqrt();
        if dist > 20.0 {
            sum[0] += f64::from(px[2]); // R
            sum[1] += f64::from(px[1]); // G
            sum[2] += f64::from(px[0]); // B
            n += 1.0;
        }
    }
    if n == 0.0 {
        return (0.0, 0.0, 0.0);
    }
    (sum[0] / n, sum[1] / n, sum[2] / n)
}

#[test]
fn 多瓦片上传产生对应数量的绘制资源() {
    let Some(ctx) = try_ctx() else {
        println!("跳过：无可用 GPU");
        return;
    };
    let mut r = GlobeRenderer::new(&ctx, W, H).unwrap();
    assert_eq!(r.tile_count(), 0);
    assert!(!r.is_ready(), "未上传几何时不可绘制");

    let tiles = global_tiles();
    let refs: Vec<&Mesh> = tiles.iter().collect();
    r.upload_tiles(&ctx, &refs, COLOR).unwrap();

    assert_eq!(r.tile_count(), 8);
    assert_eq!(r.total_index_count(), 8 * 16 * 16 * 2 * 3);
    assert!(r.is_ready());

    // 旧入口必须仍然等价于「一个瓦片」
    let whole = sphere::generate_ellipsoid(
        &Ellipsoid::WGS84,
        sphere::SphereSegments::new(48, 24).unwrap(),
    )
    .unwrap();
    r.upload_mesh(&ctx, &whole, COLOR).unwrap();
    assert_eq!(r.tile_count(), 1);
    assert_eq!(r.total_index_count(), 48 * 24 * 2 * 3);
}

#[test]
fn 每个瓦片都真的被绘制而不是重复画第一个() {
    let Some(ctx) = try_ctx() else {
        println!("跳过：无可用 GPU");
        return;
    };
    let cam = camera_over_earth();
    let tiles = global_tiles();
    let mut r = GlobeRenderer::new(&ctx, W, H).unwrap();

    // 全量 8 个瓦片
    let refs: Vec<&Mesh> = tiles.iter().collect();
    r.upload_tiles(&ctx, &refs, COLOR).unwrap();
    let full = non_background(&render_pixels(&ctx, &r, &cam));

    // 只上传正对相机的一个瓦片（0..90°E, 0..90°N，含中国）
    r.upload_tiles(&ctx, &[&tiles[NX as usize + 2]], COLOR)
        .unwrap();
    let single = non_background(&render_pixels(&ctx, &r, &cam));

    println!("全量瓦片非背景 {full} px，单瓦片 {single} px");
    assert!(single > 100, "单个瓦片本身也应画出可见区域");
    assert!(
        full > single * 2,
        "全量应明显大于单瓦片，否则说明循环里没切换 buffer（全 {full} / 单 {single}）"
    );
}

#[test]
fn 分块拼接覆盖率接近整球单网格() {
    let Some(ctx) = try_ctx() else {
        println!("跳过：无可用 GPU");
        return;
    };
    let cam = camera_over_earth();
    let mut r = GlobeRenderer::new(&ctx, W, H).unwrap();

    let whole = sphere::generate_ellipsoid(
        &Ellipsoid::WGS84,
        sphere::SphereSegments::new(48, 24).unwrap(),
    )
    .unwrap();
    r.upload_mesh(&ctx, &whole, COLOR).unwrap();
    let whole_n = non_background(&render_pixels(&ctx, &r, &cam));

    let tiles = global_tiles();
    let refs: Vec<&Mesh> = tiles.iter().collect();
    r.upload_tiles(&ctx, &refs, COLOR).unwrap();
    let tiled_n = non_background(&render_pixels(&ctx, &r, &cam));

    println!("整球 {whole_n} px，8 瓦片拼接 {tiled_n} px");
    let tiled = tiled_n as f64;
    let whole = whole_n as f64;
    assert!(
        tiled > whole * 0.9,
        "分块后不应出现明显缺块（整球 {whole_n} / 分块 {tiled_n}）"
    );
    assert!(
        tiled > whole * 0.8 && tiled < whole * 1.3,
        "覆盖率量级应一致，避免瓦片整体错位或重复覆盖"
    );
}

#[test]
fn 空瓦片集合与非法网格被安全拒绝() {
    let Some(ctx) = try_ctx() else {
        println!("跳过：无可用 GPU");
        return;
    };
    let mut r = GlobeRenderer::new(&ctx, W, H).unwrap();
    let cam = camera_over_earth();
    setup(&r, &ctx, &cam);

    // 空集合：render 明确报错而不是崩溃
    r.upload_tiles(&ctx, &[], COLOR).unwrap();
    assert_eq!(r.tile_count(), 0);
    assert!(!r.is_ready());
    let target = OffscreenTarget::new(&ctx, W, H);
    assert!(r.render(&ctx, &target.view).is_err());

    // 非法网格：整体上传失败，且不破坏已有状态
    let tiles = global_tiles();
    let refs: Vec<&Mesh> = tiles.iter().collect();
    r.upload_tiles(&ctx, &refs, COLOR).unwrap();
    let bad = Mesh {
        vertices: vec![],
        indices: vec![0, 1, 2],
    };
    assert!(r.upload_tiles(&ctx, &[&bad], COLOR).is_err());
    assert_eq!(r.tile_count(), 8, "失败的上传不应清空已有瓦片");
}

/// 图集链路的 GPU 验证：每个瓦片必须采样**自己**的 slot。
///
/// 这里要抓的静默 bug 是「UV 重映射没生效，所有瓦片都采样图集同一个
/// 角落」。画面不会黑、不报错，只是所有瓦片长得一模一样。做法是把
/// 8 个 slot 填成 8 种纯色，再和「全部重映射到同一个 slot」的基线
/// 比较量化颜色桶数。
#[test]
fn 图集模式下每个瓦片采样各自的slot() {
    let Some(ctx) = try_ctx() else {
        println!("跳过：无可用 GPU");
        return;
    };
    let cam = camera_over_earth();
    let mut r = GlobeRenderer::new(&ctx, W, H).unwrap();
    setup(&r, &ctx, &cam);

    let mut atlas = TileAtlas::new(AtlasConfig::new(16, 2, 4).unwrap()).unwrap();
    let keys: Vec<u64> = (0..8).collect();
    let rects = vec![
        UvRect {
            u0: 0.0,
            v0: 0.0,
            u1: 0.5,
            v1: 0.5,
        };
        8
    ];
    let src = RgbaImage::solid(4, 4, [0, 0, 0, 255]).unwrap();
    atlas.ensure(&keys, &rects, &src).unwrap();
    assert_eq!(atlas.used_slots(), 8);

    let palette: [[u8; 4]; 8] = [
        [230, 40, 40, 255],
        [40, 220, 60, 255],
        [50, 70, 240, 255],
        [240, 220, 40, 255],
        [40, 220, 220, 255],
        [230, 60, 220, 255],
        [240, 240, 240, 255],
        [240, 140, 40, 255],
    ];
    let full = UvRect {
        u0: 0.0,
        v0: 0.0,
        u1: 1.0,
        v1: 1.0,
    };
    for (i, c) in palette.iter().enumerate() {
        let slot = atlas.slot_of(keys[i]).unwrap();
        let solid = RgbaImage::solid(4, 4, *c).unwrap();
        atlas.write_slot(slot, full, &solid).unwrap();
    }
    r.set_imagery(&ctx, atlas.image()).unwrap();

    let geo = global_rects();
    let tiles = global_tiles();
    let mut meshes: Vec<Mesh> = tiles.clone();
    for (i, m) in meshes.iter_mut().enumerate() {
        let t = atlas.transform(keys[i]).unwrap();
        remap_uv(m, UvRect::from_geo(geo[i]), &t).unwrap();
    }
    let refs: Vec<&Mesh> = meshes.iter().collect();
    r.upload_tiles(&ctx, &refs, COLOR).unwrap();
    let atlas_buckets = color_buckets(&render_pixels(&ctx, &r, &cam));

    // 基线：所有瓦片都重映射到第一个 slot（remap_uv 不幂等，从原始网格开始）
    let only: UvTransform = atlas.transform(keys[0]).unwrap();
    let mut single: Vec<Mesh> = tiles;
    for (i, m) in single.iter_mut().enumerate() {
        remap_uv(m, UvRect::from_geo(geo[i]), &only).unwrap();
    }
    let refs2: Vec<&Mesh> = single.iter().collect();
    r.upload_tiles(&ctx, &refs2, COLOR).unwrap();
    let single_buckets = color_buckets(&render_pixels(&ctx, &r, &cam));

    println!("图集多 slot 色桶 {atlas_buckets}，单 slot 基线 {single_buckets}");
    assert!(
        atlas_buckets > single_buckets * 2,
        "各瓦片应采样不同 slot（多 {atlas_buckets} / 单 {single_buckets}）"
    );
}

#[test]
fn 局部上传只更新脏slot区域() {
    let Some(ctx) = try_ctx() else {
        println!("跳过：无可用 GPU");
        return;
    };
    let cam = camera_over_earth();
    let mut r = GlobeRenderer::new(&ctx, W, H).unwrap();
    setup(&r, &ctx, &cam);

    let mut atlas = TileAtlas::new(AtlasConfig::new(16, 2, 4).unwrap()).unwrap();
    let keys: Vec<u64> = (0..8).collect();
    let rects = vec![
        UvRect {
            u0: 0.0,
            v0: 0.0,
            u1: 0.5,
            v1: 0.5,
        };
        8
    ];
    let src = RgbaImage::solid(4, 4, [0, 0, 0, 255]).unwrap();
    atlas.ensure(&keys, &rects, &src).unwrap();
    let slot = atlas.slot_of(keys[0]).unwrap();
    let t = atlas.transform(keys[0]).unwrap();

    // 所有 8 段网格都重映射到同一个 slot：画面颜色完全由该 slot 决定，
    // 于是「局部上传是否生效」可以用整体平均色直接判定。
    let geo = global_rects();
    let mut meshes = global_tiles();
    for (i, m) in meshes.iter_mut().enumerate() {
        remap_uv(m, UvRect::from_geo(geo[i]), &t).unwrap();
    }
    let refs: Vec<&Mesh> = meshes.iter().collect();
    r.upload_tiles(&ctx, &refs, COLOR).unwrap();

    let full = UvRect {
        u0: 0.0,
        v0: 0.0,
        u1: 1.0,
        v1: 1.0,
    };
    let red = RgbaImage::solid(4, 4, [220, 30, 30, 255]).unwrap();
    atlas.write_slot(slot, full, &red).unwrap();
    let gen_red = atlas.generation();
    r.set_imagery(&ctx, atlas.image()).unwrap();
    let base = mean_rgb(&render_pixels(&ctx, &r, &cam));
    assert!(base.0 > base.2 + 30.0, "初始应为红色主导：{base:?}");

    // 只改 CPU 侧图集、不通知 GPU：画面必须保持红色。
    let blue = RgbaImage::solid(4, 4, [30, 30, 220, 255]).unwrap();
    atlas.write_slot(slot, full, &blue).unwrap();
    let unchanged = mean_rgb(&render_pixels(&ctx, &r, &cam));
    assert!(
        (unchanged.0 - base.0).abs() < 6.0 && (unchanged.2 - base.2).abs() < 6.0,
        "CPU 改图集不应自动改变 GPU 纹理：{unchanged:?} vs {base:?}"
    );

    // 按版本回溯只得到这一个 slot 的脏区域，局部上传后整体变蓝。
    let regions = atlas.dirty_since(gen_red).unwrap();
    assert_eq!(regions.len(), 1);
    assert_eq!(regions[0], atlas.slot_region(slot));
    r.update_imagery_regions(&ctx, atlas.image(), &regions)
        .unwrap();
    let updated = mean_rgb(&render_pixels(&ctx, &r, &cam));
    assert!(
        updated.2 > updated.0 + 30.0,
        "局部上传后应为蓝色主导：{updated:?}"
    );

    // 越界脏区域必须被安全拒绝，而不是越界写纹理。
    let bad = [AtlasRegion {
        x: 1000,
        y: 1000,
        width: 4,
        height: 4,
    }];
    assert!(r.update_imagery_regions(&ctx, atlas.image(), &bad).is_err());
}

#[test]
fn 拾取pass逐瓦片写入各自编号且不污染主画面() {
    let Some(ctx) = try_ctx() else {
        println!("跳过：无可用 GPU");
        return;
    };
    let cam = camera_over_tile_boundary();
    let mut r = GlobeRenderer::new(&ctx, W, H).unwrap();
    let tiles = global_tiles();
    let refs: Vec<&Mesh> = tiles.iter().collect();
    r.upload_tiles(&ctx, &refs, COLOR).unwrap();
    setup(&r, &ctx, &cam);

    let ids: Vec<u32> = (1..=tiles.len() as u32).collect();
    // 3×3 采样覆盖可见半球，验证 dynamic offset 让每段几何写出自己的 ID。
    let mut hits = std::collections::BTreeSet::new();
    let mut center_id = 0u32;
    for iy in 0..3 {
        for ix in 0..3 {
            // 地球在 2e7 高度下只占画面中心约 ±0.43 NDC，采样必须收窄到
            // [0.32, 0.68]，否则射线根本打不到椭球（CPU 与 GPU 都是 0）。
            let px = 0.32 + 0.18 * ix as f64;
            let py = 0.32 + 0.18 * iy as f64;
            let pp = cam
                .pick_projection(W as f64 * px, H as f64 * py)
                .unwrap()
                .to_cols_array_2d();
            let id = r.pick_at(&ctx, pp, &ids).unwrap();
            // CPU 射线（Globe.pick 口径）与 GPU ID（Scene.pick 口径）
            // 必须对齐：射线命中时 GPU 也要命中，且 ID 对应的瓦片矩形
            // 必须包含该经纬度。
            let c =
                cam.pick_ellipsoid_cartographic(&Ellipsoid::WGS84, W as f64 * px, H as f64 * py);
            if let Some(c) = c {
                assert!(id != 0, "CPU 射线命中但 GPU ID 为 0");
                let x = (id - 1) % NX as u32;
                let y = (id - 1) / NX as u32;
                let lon = c.longitude.to_degrees();
                let lat = c.latitude.to_degrees();
                let west = -180.0 + 90.0 * x as f64;
                let south = -90.0 + 90.0 * y as f64;
                assert!(
                    lon >= west - 1e-6
                        && lon <= west + 90.0 + 1e-6
                        && lat >= south - 1e-6
                        && lat <= south + 90.0 + 1e-6,
                    "GPU 瓦片 {id} 与 CPU 射线 ({lon:.2}, {lat:.2}) 不一致"
                );
            }
            if ix == 1 && iy == 1 {
                center_id = id;
            }
            if id != 0 {
                assert!((1..=tiles.len() as u32).contains(&id), "拾取到未知 ID {id}");
                hits.insert(id);
            }
        }
    }
    assert!(
        center_id >= 1 && center_id <= tiles.len() as u32,
        "画面中心应命中某个瓦片，实际 {center_id}"
    );
    assert!(
        hits.len() >= 2,
        "不同像素应命中不同瓦片（dynamic offset 生效），实际 {hits:?}"
    );

    // 画面外的角落不命中任何几何。
    let bg = cam.pick_projection(1.0, 1.0).unwrap().to_cols_array_2d();
    assert_eq!(r.pick_at(&ctx, bg, &ids).unwrap(), 0, "背景应返回 0");

    // 拾取用独立相机 uniform 与 1×1 附件，不能污染主画面。
    let pixels = render_pixels(&ctx, &r, &cam);
    assert!(
        non_background(&pixels) > 1000,
        "拾取后主画面仍应正常出图，实际 {}",
        non_background(&pixels)
    );
}

#[test]
fn 拾取id数量不匹配被拒绝且超过初始容量可扩容() {
    let Some(ctx) = try_ctx() else {
        println!("跳过：无可用 GPU");
        return;
    };
    let cam = camera_over_earth();
    let mut r = GlobeRenderer::new(&ctx, W, H).unwrap();
    let tiles = global_tiles();
    let refs: Vec<&Mesh> = tiles.iter().collect();
    r.upload_tiles(&ctx, &refs, COLOR).unwrap();
    setup(&r, &ctx, &cam);
    let pp = cam
        .pick_projection(W as f64 * 0.5, H as f64 * 0.5)
        .unwrap()
        .to_cols_array_2d();

    assert!(
        r.pick_at(&ctx, pp, &[1, 2, 3]).is_err(),
        "ID 数必须等于几何段数"
    );

    // 80 段 > 初始 64 个 slot，触发 ID 缓冲扩容后仍应能拾取。
    let many: Vec<Mesh> = (0..10).flat_map(|_| global_tiles()).collect();
    let refs: Vec<&Mesh> = many.iter().collect();
    r.upload_tiles(&ctx, &refs, COLOR).unwrap();
    let ids: Vec<u32> = (1..=many.len() as u32).collect();
    let id = r.pick_at(&ctx, pp, &ids).unwrap();
    assert!(
        (1..=many.len() as u32).contains(&id),
        "扩容后 ID 非法：{id}"
    );
}

/// 构造一个边长为 `size` 米、围绕原点的单位立方体（12 个三角形）。
fn unit_box(size: f64) -> Mesh {
    let h = size * 0.5;
    let faces = [
        ([-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
        ([1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]),
        ([0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]),
        ([0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
        ([0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
        ([0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]),
    ];
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    for (n, u, v) in faces {
        let base = vertices.len() as u32;
        for (su, sv) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
            let p = [
                ((n[0] + u[0] * su + v[0] * sv) * h) as f32,
                ((n[1] + u[1] * su + v[1] * sv) * h) as f32,
                ((n[2] + u[2] * su + v[2] * sv) * h) as f32,
            ];
            let nf = [n[0] as f32, n[1] as f32, n[2] as f32];
            let uv = [((su + 1.0) * 0.5) as f32, ((sv + 1.0) * 0.5) as f32];
            vertices.push(earth_formats::Vertex::new(p, nf, uv));
        }
        // 两个三角形。-Z 面绕序相反，所以统一用双面剔除关掉（管线本来就是 cull None）。
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    Mesh { vertices, indices }
}

/// 平移矩阵（列主序）→ `DMat4`。
fn translation_dmat(t: DVec3) -> DMat4 {
    DMat4::from_translation(t)
}

/// 平移矩阵（列主序）。
fn translation_matrix(t: DVec3) -> [f64; 16] {
    let mut m = [0.0; 16];
    m[0] = 1.0;
    m[5] = 1.0;
    m[10] = 1.0;
    m[15] = 1.0;
    m[12] = t.x;
    m[13] = t.y;
    m[14] = t.z;
    m
}

#[test]
fn 模型瓦片各自带变换绘制到正确位置() {
    let Some(ctx) = try_ctx() else {
        println!("跳过：无可用 GPU");
        return;
    };
    let mut r = GlobeRenderer::new(&ctx, W, H).expect("渲染器应可创建");
    // 用贴近地表的相机：20000 km 高空下 400 km 的偏移只有 0.011 NDC，
    // 两个盒子会在屏幕上重合，测不出「各自位置」。
    let cam = Camera::look_at(
        Ellipsoid::WGS84.to_cartesian(Cartographic::from_degrees(116.39, 39.91, 1.2e6).unwrap()),
        Ellipsoid::WGS84.to_cartesian(Cartographic::from_degrees(116.39, 39.91, 0.0).unwrap()),
        DVec3::Z,
        60.0_f64.to_radians(),
        W,
        H,
    )
    .expect("相机应可创建");
    setup(&r, &ctx, &cam);
    // 相机正下方（北京上空）的地表点，沿**当地东向**左右各偏 400 km。
    // 不能用世界 +Y/-Y：那个方向在 40°N 处与地表东向差 40° 的经线切向，
    // 偏移 400 km 后模型会跑到视线之外（实测只画出 4 个像素）。
    let e = Ellipsoid::WGS84;
    let carto = Cartographic::from_degrees(116.39, 39.91, 0.0).unwrap();
    let center = e.to_cartesian(carto);
    let west_dir = e.east_north_up_rotation(carto) * DVec3::new(-1.0, 0.0, 0.0);
    let east_dir = e.east_north_up_rotation(carto) * DVec3::new(1.0, 0.0, 0.0);
    // 1.2e6 高度、60° 垂直视场下，画面半宽约 700 km；
    // 偏移 4e5 m 落在 ±0.35 NDC 左右，两块清晰分离。
    let offset = 4.0e5;
    let box_mesh = unit_box(2.5e5);
    let west = center + west_dir * offset;
    let east = center + east_dir * offset;

    // 只画这两个模型（不画地球），背景应占多数、两块各占一部分。
    // 每个模型的相对变换必须用它**自己的**原点（transform 的平移列）。
    let west_rel =
        RelativeTransform::compute(translation_dmat(west), cam.eye, cam.camera_to_ecef).unwrap();
    let east_rel =
        RelativeTransform::compute(translation_dmat(east), cam.eye, cam.camera_to_ecef).unwrap();
    let models = [
        ModelDraw {
            mesh: &box_mesh,
            transform: translation_matrix(west),
            relative: west_rel,
            base_color: COLOR,
            base_color_texture: None,
        },
        ModelDraw {
            mesh: &box_mesh,
            transform: translation_matrix(east),
            relative: east_rel,
            base_color: COLOR,
            base_color_texture: None,
        },
    ];
    r.upload_models(&ctx, &models, COLOR).expect("上传应成功");
    assert_eq!(r.tile_count(), 2);

    let pixels = render_pixels(&ctx, &r, &cam);
    let covered = non_background(&pixels);
    assert!(covered > 200, "两个立方体应画出可观像素，实际 {covered}");

    // 左右两半分别统计：两个模型必须**各自**出现在自己的那一侧。
    // 若动态偏移没生效（都读最后一个槽位），两个盒子会重叠在同一处，
    // 其中一侧会完全空着——这正是要抓的静默 bug。
    let (left, right) = half_coverage(&pixels);
    assert!(left > 50, "左侧应包含西边的立方体，实际 {left}");
    assert!(right > 50, "右侧应包含东边的立方体，实际 {right}");
}

#[test]
fn 单个模型放在视野中心时覆盖画面中心() {
    let Some(ctx) = try_ctx() else {
        println!("跳过：无可用 GPU");
        return;
    };
    let mut r = GlobeRenderer::new(&ctx, W, H).expect("渲染器应可创建");
    let cam = camera_over_earth();
    setup(&r, &ctx, &cam);
    let rel = RelativeTransform::compute(DMat4::IDENTITY, cam.eye, cam.camera_to_ecef).unwrap();
    let e = Ellipsoid::WGS84;
    let center = e.to_cartesian(Cartographic::from_degrees(116.39, 39.91, 0.0).unwrap());
    let box_mesh = unit_box(4.0e5);
    let models = [ModelDraw {
        mesh: &box_mesh,
        transform: translation_matrix(center),
        relative: rel,
        base_color: COLOR,
        base_color_texture: None,
    }];
    r.upload_models(&ctx, &models, COLOR).expect("上传应成功");
    let pixels = render_pixels(&ctx, &r, &cam);
    // 画面中心 (W/2, H/2) 附近必须被模型覆盖。
    let idx = ((H / 2) * W + W / 2) as usize * 4;
    let px = &pixels[idx..idx + 4];
    let bg = [69u8, 48, 39];
    let d: i32 = (0..3).map(|k| (px[k] as i32 - bg[k] as i32).abs()).sum();
    assert!(d > 20, "画面中心应被模型覆盖，实际像素 {px:?}");
}

#[test]
fn 模型管线不采地球影像且地球共存时都可见() {
    let Some(ctx) = try_ctx() else {
        println!("跳过：无可用 GPU");
        return;
    };
    let mut r = GlobeRenderer::new(&ctx, W, H).expect("渲染器应可创建");
    // 拉近到地表上方 1500 km：20000 km 高空下 300 km 的盒子不到 10 px，
    // 测不出「模型用自己的底色」。
    let cam = Camera::look_at(
        Ellipsoid::WGS84.to_cartesian(Cartographic::from_degrees(116.39, 39.91, 1.5e6).unwrap()),
        Ellipsoid::WGS84.to_cartesian(Cartographic::from_degrees(116.39, 39.91, 0.0).unwrap()),
        DVec3::Z,
        60.0_f64.to_radians(),
        W,
        H,
    )
    .expect("相机应可创建");
    setup(&r, &ctx, &cam);
    let _rel = RelativeTransform::compute(DMat4::IDENTITY, cam.eye, cam.camera_to_ecef).unwrap();

    // 先给地球一张纯绿贴图：若模型误用主管线采样它，模型也会变绿。
    let mut data = vec![0u8; 4 * 4 * 4];
    for px in data.as_chunks_mut::<4>().0 {
        px[0] = 0;
        px[1] = 255;
        px[2] = 0;
        px[3] = 255;
    }
    let img = RgbaImage::new(4, 4, data).unwrap();
    r.set_imagery(&ctx, &img).expect("贴图上传应成功");

    let e = Ellipsoid::WGS84;
    let carto = Cartographic::from_degrees(116.39, 39.91, 0.0).unwrap();
    let center = e.to_cartesian(carto);
    let up = e.surface_normal_at(carto);
    let box_center = center + up * 3.0e5;
    let box_mesh = unit_box(6.0e5);
    let model_rel =
        RelativeTransform::compute(translation_dmat(box_center), cam.eye, cam.camera_to_ecef)
            .unwrap();

    // 地球瓦片（一个整球网格）+ 模型共存。
    let globe = sphere::generate_ellipsoid(
        &e,
        earth_formats::sphere::SphereSegments::new(64, 32).unwrap(),
    )
    .unwrap();
    let draws = [ModelDraw {
        mesh: &box_mesh,
        transform: translation_matrix(box_center),
        relative: model_rel,
        base_color: COLOR,
        base_color_texture: None,
    }];
    r.upload_models_with_globe(&ctx, &draws, &[&globe], COLOR)
        .expect("上传应成功");
    assert_eq!(r.tile_count(), 2, "应有 1 段地球 + 1 段模型");

    let pixels = render_pixels(&ctx, &r, &cam);
    const BG: [i32; 3] = [69, 48, 39];
    // 统计「像模型底色」和「像绿色贴图」的像素。
    let mut model_like = 0;
    let mut green_like = 0;
    for px in pixels.as_chunks::<4>().0.iter() {
        let d: i32 = (0..3).map(|k| (px[k] as i32 - BG[k]).abs()).sum();
        if d <= 18 {
            continue;
        }
        let (b, g, rr) = (px[0] as i32, px[1] as i32, px[2] as i32);
        if g > rr + 40 && g > b + 40 {
            green_like += 1;
        } else if (rr as f64 - b as f64).abs() < 80.0 && g > 100 {
            model_like += 1;
        }
    }
    assert!(green_like > 200, "地球应显示绿色贴图，实际 {green_like}");
    assert!(
        model_like > 100,
        "模型应显示自己的底色而不是地球贴图，实际 {model_like}"
    );
    // 模型像素不应该是绿的：那是「误采样了地球影像」的典型症状。
    let ratio = model_like as f64 / (model_like + green_like) as f64;
    assert!(
        ratio > 0.05,
        "模型像素占比过低（{ratio:.3}），可能被贴图覆盖"
    );
}

/// 左右两半的非背景像素数。
fn half_coverage(pixels: &[u8]) -> (usize, usize) {
    const BG: [i32; 3] = [69, 48, 39];
    let mut left = 0;
    let mut right = 0;
    for (i, px) in pixels.as_chunks::<4>().0.iter().enumerate() {
        let d: i32 = (0..3).map(|k| (px[k] as i32 - BG[k]).abs()).sum();
        if d > 18 {
            if (i as u32) % W < W / 2 {
                left += 1;
            } else {
                right += 1;
            }
        }
    }
    (left, right)
}

// ---------------------------------------------------------------------------
// 逐模型材质色
// ---------------------------------------------------------------------------
//
// 这组测试抓的是「所有模型被涂成同一个颜色」这个 bug。
//
// 单看 `upload_models` 的签名（每个 `ModelDraw` 都带 `base_color`）会以为
// 它天然生效，但实测发现：只要写 uniform 时用了外层的 `color` 参数而不是
// `m.base_color`，编译、运行、画面**全都正常**，只是颜色不对——典型的
// 静默 bug。只有真的读像素才能发现。

/// 统计画面里「以某个色相为主」的像素数。
///
/// 判据是最强通道与次强通道之差超过 `margin`，这样对光照明暗不敏感：
/// 红色立方体的亮面与暗面都在 R 通道上显著领先 G/B。
fn dominant_pixels(pixels: &[u8], channel: usize, margin: i32) -> usize {
    let mut n = 0;
    for px in pixels.as_chunks::<4>().0 {
        // 读回是 BGRA8：0=B, 1=G, 2=R。
        let v = [px[0] as i32, px[1] as i32, px[2] as i32];
        let me = v[channel];
        let others: i32 = v
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != channel)
            .map(|(_, x)| *x)
            .max()
            .unwrap_or(0);
        if me > 30 && me - others > margin {
            n += 1;
        }
    }
    n
}

#[test]
fn 两个模型各自用自己的材质色而不是共用同一个() {
    let Some(ctx) = try_ctx() else {
        println!("跳过：无可用 GPU");
        return;
    };
    let mut r = GlobeRenderer::new(&ctx, W, H).expect("渲染器应可创建");
    // 必须用**近距**相机：`camera_over_earth` 在 20000 km 高空，
    // 250 km 的立方体在 1280×720 画面里只有 20 来个像素，统计量太小，
    // 断言会被噪声左右。1500 km 高度下同一立方体占到几百像素。
    let cam = near_camera();
    setup(&r, &ctx, &cam);

    let e = Ellipsoid::WGS84;
    let carto = Cartographic::from_degrees(116.39, 39.91, 0.0).unwrap();
    let center = e.to_cartesian(carto);
    let enu = e.east_north_up_rotation(carto);
    // 偏移放大到 1.6e6，让两块在近距画面上仍分居左右。
    let west = center + (enu * DVec3::new(-1.0, 0.0, 0.0)) * 1.6e6;
    let east = center + (enu * DVec3::new(1.0, 0.0, 0.0)) * 1.6e6;
    let box_mesh = unit_box(6.0e5);

    // 纯红与纯蓝：色相差距最大，最不容易被光照混淆。
    let red: [f32; 4] = [0.95, 0.05, 0.05, 1.0];
    let blue: [f32; 4] = [0.05, 0.05, 0.95, 1.0];
    let models = [
        ModelDraw {
            mesh: &box_mesh,
            transform: translation_matrix(west),
            relative: RelativeTransform::compute(
                translation_dmat(west),
                cam.eye,
                cam.camera_to_ecef,
            )
            .unwrap(),
            base_color: red,
            base_color_texture: None,
        },
        ModelDraw {
            mesh: &box_mesh,
            transform: translation_matrix(east),
            relative: RelativeTransform::compute(
                translation_dmat(east),
                cam.eye,
                cam.camera_to_ecef,
            )
            .unwrap(),
            base_color: blue,
            base_color_texture: None,
        },
    ];
    // 注意外层 color 故意给一个既不是红也不是蓝的值：若实现误用了它，
    // 下面的红/蓝断言会同时失败，一眼看出是「没读 per-model 颜色」。
    r.upload_models(&ctx, &models, [0.2, 0.8, 0.3, 1.0])
        .expect("上传应成功");

    let pixels = render_pixels(&ctx, &r, &cam);
    let n_red = dominant_pixels(&pixels, 2, 25);
    let n_blue = dominant_pixels(&pixels, 0, 25);
    let n_green = dominant_pixels(&pixels, 1, 25);

    assert!(
        n_red > 50,
        "应画出偏红的像素（西侧模型的材质色），实际 {n_red}"
    );
    assert!(
        n_blue > 50,
        "应画出偏蓝的像素（东侧模型的材质色），实际 {n_blue}"
    );
    // 外层 color 是绿色；若它盖掉了 per-model 颜色，绿色像素会占多数。
    // 盒体本身没有绿色分量，出现大量绿色只能说明用错了颜色源。
    assert!(
        n_green < n_red.min(n_blue),
        "绿色像素 {n_green} 不该多于红 {n_red} / 蓝 {n_blue}——\
         说明 per-model 颜色被外层的全局 color 覆盖了"
    );
}

#[test]
fn 相同颜色的两个模型与共用颜色结果一致() {
    // 反向对照：两个模型都给白色时，画面不该出现任何明显的色偏。
    // 这能证明上一条测试里"红/蓝差异"确实来自 base_color，
    // 而不是光照方向造成的巧合。
    let Some(ctx) = try_ctx() else {
        println!("跳过：无可用 GPU");
        return;
    };
    let mut r = GlobeRenderer::new(&ctx, W, H).expect("渲染器应可创建");
    let cam = near_camera();
    setup(&r, &ctx, &cam);

    let e = Ellipsoid::WGS84;
    let carto = Cartographic::from_degrees(116.39, 39.91, 0.0).unwrap();
    let center = e.to_cartesian(carto);
    let enu = e.east_north_up_rotation(carto);
    let west = center + (enu * DVec3::new(-1.0, 0.0, 0.0)) * 1.6e6;
    let east = center + (enu * DVec3::new(1.0, 0.0, 0.0)) * 1.6e6;
    let box_mesh = unit_box(6.0e5);
    let white: [f32; 4] = [1.0, 1.0, 1.0, 1.0];

    let models = [
        ModelDraw {
            mesh: &box_mesh,
            transform: translation_matrix(west),
            relative: RelativeTransform::compute(
                translation_dmat(west),
                cam.eye,
                cam.camera_to_ecef,
            )
            .unwrap(),
            base_color: white,
            base_color_texture: None,
        },
        ModelDraw {
            mesh: &box_mesh,
            transform: translation_matrix(east),
            relative: RelativeTransform::compute(
                translation_dmat(east),
                cam.eye,
                cam.camera_to_ecef,
            )
            .unwrap(),
            base_color: white,
            base_color_texture: None,
        },
    ];
    r.upload_models(&ctx, &models, white).expect("上传应成功");
    let pixels = render_pixels(&ctx, &r, &cam);

    // 白色在等量光照下三通道接近，色偏应当很小。
    let n_red = dominant_pixels(&pixels, 2, 60);
    let n_blue = dominant_pixels(&pixels, 0, 60);
    assert!(
        n_red < 30 && n_blue < 30,
        "白色模型不该有明显色偏，实际 红={n_red} 蓝={n_blue}"
    );
}
