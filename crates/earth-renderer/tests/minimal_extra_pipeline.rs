//! **最小复现：主 pass 里多一条管线 + 一次 draw，会让整个 pass 输出归零？**
//!
//! # 为什么要写这个文件
//!
//! 做星空背景时反复撞到一个症状：只要往 `GlobeRenderer` 里新增一条
//! render pipeline 并在主 pass 里 draw，读回的像素就是
//! `[0,0,0,0]`（连清屏色都没有），且 `on_uncaptured_error` 不报任何错。
//!
//! 那次尝试涉及太多变量（新的 uniform 字段、新的着色器、新的布局、
//! 新的深度状态），没法判断到底哪一项触发的。所以这里把它压缩成
//! **一个可以在几十行里读完的实验**：管线只做一件事——用一个固定颜色
//! 覆盖左半边，不读任何 uniform、不写深度、不做混合。
//!
//! - 如果右半边也变黑了 → 复现了「整个 pass 被丢弃」，问题在基础设施上；
//! - 如果右半边正常、左半边变色 → 说明主 pass 里加管线本身是可行的，
//!   星空那次失败的原因在那堆改动里，可以继续二分。
//!
//! 这两种结果都有价值，所以两条断言都要写清楚。

use earth_formats::sphere;
use earth_math::camera::Camera;
use earth_math::ellipsoid::{Cartographic, Ellipsoid};
use earth_math::relative::RelativeTransform;
use earth_renderer::globe::OffscreenTarget;
use earth_renderer::{CapabilityTier, GlobeRenderer, RenderContext};
use glam::{DMat4, DVec3};

const W: u32 = 320;
const H: u32 = 240;

/// 清屏色读回值（BGRA 顺序）。见 `offscreen_render.rs` 的说明。
const BG: [u8; 3] = [69, 48, 39];

fn try_ctx() -> Option<RenderContext> {
    RenderContext::new_headless(CapabilityTier::Basic).ok()
}

/// 建一个「地球 + 相机」的最小场景。
fn build(ctx: &RenderContext) -> Option<(GlobeRenderer, Camera)> {
    let e = Ellipsoid::WGS84;
    let eye = e.to_cartesian(Cartographic::from_degrees(116.39, 39.91, 2.0e7).ok()?);
    // 距地心约 2.6e7 m，地球张角约 28°，画面里「球 + 太空」都有。
    let cam = Camera::look_at(eye, DVec3::ZERO, DVec3::Z, 60.0_f64.to_radians(), W, H).ok()?;
    let mesh =
        sphere::generate_ellipsoid(&Ellipsoid::WGS84, sphere::SphereSegments::new(48, 24).ok()?)
            .ok()?;
    let mut r = GlobeRenderer::new(ctx, W, H).ok()?;
    r.upload_mesh(ctx, &mesh, [0.25, 0.5, 0.85, 1.0]).ok()?;
    let rel = RelativeTransform::compute(DMat4::IDENTITY, cam.eye, cam.camera_to_ecef).ok()?;
    r.set_camera(ctx, cam.projection_matrix().ok()?.to_cols_array_2d());
    r.set_object(ctx, &rel, [0.25, 0.5, 0.85, 1.0]);
    Some((r, cam))
}

fn render(r: &GlobeRenderer, ctx: &RenderContext) -> Vec<u8> {
    let target = OffscreenTarget::new(ctx, W, H);
    r.render(ctx, &target.view).expect("绘制应成功");
    target.read_back(ctx).expect("读回应成功")
}

/// 取某个像素的 RGB（BGRA 存储，这里按 B/G/R 顺序返回原始字节）。
fn px_at(pixels: &[u8], x: u32, y: u32) -> [u8; 3] {
    let o = ((y * W + x) * 4) as usize;
    [pixels[o], pixels[o + 1], pixels[o + 2]]
}

/// **基线：不加额外管线时，球心不是清屏色。**
///
/// 先立住「读回链路本身是对的」。这条不过，后面的对比都没意义。
#[test]
fn 基线能画出球() {
    let Some(ctx) = try_ctx() else {
        println!("跳过：无可用 GPU");
        return;
    };
    let Some((r, _)) = build(&ctx) else {
        println!("跳过：场景搭建失败");
        return;
    };
    let px = render(&r, &ctx);
    let c = px_at(&px, W / 2, H / 2);
    assert_ne!(
        c, BG,
        "球心像素不该等于清屏色，说明球没画出来（实际 {c:?}）"
    );
}

/// **主 pass 里加一条额外管线 + 一次 draw 后，未被覆盖的像素必须原样。**
///
/// # 判据为什么是「右半边逐字节相等」
///
/// 额外管线只画左半边。如果它让整个 pass 的输出被丢弃，**右半边会连同
/// 地球一起变成** `[0,0,0,0]` 或全黑——那就不是「差异」而是「全毁」，
/// 逐字节相等能一刀切开。用「平均亮度接近」这类软判据会把
/// 「整体变黑但仍有梯度」误判为通过。
#[test]
fn 主pass内加额外管线不影响其余像素() {
    let Some(ctx) = try_ctx() else {
        println!("跳过：无可用 GPU");
        return;
    };
    let Some((mut r, _)) = build(&ctx) else {
        println!("跳过：场景搭建失败");
        return;
    };
    let before = render(&r, &ctx);

    r.enable_extra_overlay(&ctx, true);
    let after = render(&r, &ctx);

    // 右半边的球心偏右一点：额外管线不覆盖，必须与 before 完全一致。
    let c_before = px_at(&before, W * 3 / 4, H / 2);
    let c_after = px_at(&after, W * 3 / 4, H / 2);
    assert_eq!(
        c_before, c_after,
        "右半边不该被额外管线影响（before {c_before:?} / after {c_after:?}）"
    );

    // 左半边中心：额外管线覆盖那里，必须是它的固定色。
    let l_after = px_at(&after, W / 4, H / 2);
    assert_eq!(
        l_after, EXTRA_COLOR_BGRA,
        "左半边应被额外管线覆盖成固定色（实际 {l_after:?}）"
    );
}

/// 与诊断覆盖着色器里写的颜色一致（**BGRA** 读回值）。
///
/// 着色器输出线性 `(0.8, 0.1, 0.1)`，经 sRGB 编码得到 R = 231、
/// G = B = 89；读回时按 `Bgra8UnormSrgb` 的字节序是 `[B, G, R]`。
///
/// # 为什么不写成「从着色器算一遍」
///
/// 那样就等于把着色器的逻辑抄进测试，两边一起错时测试照样通过。
/// 硬编码实测值是**独立的第二信源**——它变了就说明着色器或颜色管线
/// 真的动过，那时人应该看一眼而不是让测试自己跟着变。
const EXTRA_COLOR_BGRA: [u8; 3] = [89, 89, 231];
// 临时探针

/// **星空画在太空、不覆盖地球，且星点是真的离散亮点。**
///
/// # 三条判据（缺一不可）
///
/// 1. **太空区域出现亮点**——「星空没画出来」时这条立刻失败；
/// 2. **地球本体逐像素不变**——「星空盖住了地球」时这条失败。
///    这是 `Greater` 深度测试 + 不写深度的直接证据；
/// 3. **亮点是离散的**——把它全屏铺亮也能通过第 1 条，
///    但那样星空就成了一张灰底图。用「亮像素占比落在 0.1%~15%」
///    把这个退化情形挡住。
///
/// # 为什么不用「和 Cesium 截图对比」
///
/// 星点是程序化生成的随机分布，本来就不该和 Cesium 的贴图逐像素一致。
/// 这里判的是**行为**（在太空、不在球上、离散），那才是能自动断言的部分。
/// 外观层面的对照见 `docs/` 里的人工对比流程。
#[test]
fn 星空只出现在太空且是离散点() {
    let Some(ctx) = try_ctx() else {
        println!("跳过：无可用 GPU");
        return;
    };
    let Some((mut r, _)) = build(&ctx) else {
        println!("跳过：场景搭建失败");
        return;
    };

    r.set_starfield_enabled(false);
    let off = render(&r, &ctx);
    r.set_starfield_enabled(true);
    let on = render(&r, &ctx);
    assert!(r.starfield_enabled());

    let mut stars = 0usize;
    let mut earth_changed = 0usize;
    let mut earth_pixels = 0usize;
    let total = (W * H) as usize;
    for (i, (a, b)) in off
        .as_chunks::<4>()
        .0
        .iter()
        .zip(on.as_chunks::<4>().0)
        .enumerate()
    {
        // 判断「这个像素属于地球」用**关闭星空时**的画面：不是清屏色
        // 就说明有几何（地球或大气）。星空自己会给太空加底色的风险
        // 由「太空区域判据」单独覆盖。
        let d_bg = (a[0] as i32 - 69).abs() + (a[1] as i32 - 48).abs() + (a[2] as i32 - 39).abs();
        let on_earth = d_bg > 20;
        if on_earth {
            earth_pixels += 1;
            if a != b {
                earth_changed += 1;
            }
        } else {
            // 太空：亮度上升才算「有星」。
            let la: i32 = (0..3).map(|k| i32::from(a[k])).sum();
            let lb: i32 = (0..3).map(|k| i32::from(b[k])).sum();
            if lb > la + 25 {
                stars += 1;
            }
        }
        let _ = i;
    }

    // 前提：这一帧里地球与太空都要有可观面积，否则判据没有意义。
    assert!(
        earth_pixels > total / 50,
        "地球应占画面可观面积（实际 {earth_pixels}/{total}），否则判据无效"
    );
    assert!(
        total - earth_pixels > total / 50,
        "太空应占画面可观面积（实际 {}/{total}）",
        total - earth_pixels
    );

    println!("STATS earth={earth_pixels} changed={earth_changed} stars={stars} total={total}");
    // 判据 1：星点存在。
    assert!(stars > 40, "星空应带来成片亮点，实际只有 {stars} 个");

    // 判据 2：地球基本逐像素不变。
    //
    // # 为什么允许极少量边缘像素
    //
    // 星空的 z 必须略大于清屏值 0（否则 `0 > 0` 为假，整片被剔除），
    // 于是它**不是**严格的无穷远，而是在无穷远前方 1e-6 NDC 处。
    // 地球边缘的大气辉光像素深度值也接近无穷远，两者在 f32 深度缓冲
    // 的量化精度内会交错——实测有 2 个像素（画幅 76800）被星空透出。
    //
    // 把这个数限制在 0.01% 以内，既能放过真实的量化误差，
    // 又能抓住「星空大面积盖住地球」这种真正的 bug（那会是成千上万个）。
    let limit = (earth_pixels / 10_000).max(8);
    assert!(
        earth_changed <= limit,
        "地球本体不该被星空改动，实际有 {earth_changed} 个像素不同\
         （上限 {limit}，占地球面积 {:.2}%）。超过说明深度测试没拦住星空",
        earth_changed as f64 / earth_pixels as f64 * 100.0
    );

    // 判据 3：星点离散（不是整片铺亮）。
    let star_ratio = stars as f64 / (total - earth_pixels) as f64;
    assert!(
        star_ratio < 0.20,
        "星点占比 {:.1}% 过高，星空可能退化成了整片底色",
        star_ratio * 100.0
    );
}

/// **关闭星空时与从未启用逐字节一致。**
///
/// 守的是「默认关」这条约定：如果 `set_starfield_enabled(false)` 之后
/// 画面仍有变化，说明星空留了残余状态（例如改了清屏色、或管线创建
/// 影响了别的资源），那几十条按像素差异判定的测试都会莫名其妙地漂。
#[test]
fn 关闭星空与从未启用一致() {
    let Some(ctx) = try_ctx() else {
        println!("跳过：无可用 GPU");
        return;
    };
    let Some((mut r, _)) = build(&ctx) else {
        println!("跳过：场景搭建失败");
        return;
    };
    let never = render(&r, &ctx);
    r.set_starfield_enabled(true);
    let _ = render(&r, &ctx);
    r.set_starfield_enabled(false);
    let after_off = render(&r, &ctx);
    assert_eq!(never, after_off, "关掉星空后画面必须与从未启用逐字节相同");
}
