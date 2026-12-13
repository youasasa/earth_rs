// =============================================================================
// earth.wgsl —— 地球瓦片着色器（v2）
//
// 职责划分对应 rocky `src/rocky/vsg/`：本文件只负责「把顶点摆到屏幕上 + 采样
// 一张瓦片纹理」。LOD 遍历、瓦片缓存、纹理上传都在别的层，不在这里。
//
// # 核心改动：Mercator → 等距圆柱的变换在 GPU 上完成
//
// v1 在 CPU 上逐像素重投影（Mercator → 等距圆柱），每张瓦片 25600~102400
// 像素 × 双线性采样，52 张就是 1300 万次采样/帧。这是帧率崩溃的结构性原因
// （docs/design/v1-lessons.md 第十节）。
//
// v2 的做法（与 Cesium 一致）：顶点 UV 用**等距圆柱的全局 UV**
// （u = (lon+π)/2π，v = (lat+π/2)/π），片元采样时再把 v 非线性地换算成墨卡托
// 的 v。CPU 侧零重投影，每张瓦片只上传一张原图。
//
// 归一化公式的出处（准则 2）：
//   - Cesium `WebMercatorProjection.geodeticLatitudeToMercatorAngle`
//     （Cesium.js:61056）是 `0.5*log((1+sinφ)/(1-sinφ))`，即 asinh(tan φ)；
//   - 采样用的瓦片内归一化见 `czm_latitudeToWebMercatorFraction`
//     （Cesium.js:74034）与 `GlobeVS` 的 `get2DMercatorYPositionFraction`
//     （Cesium.js:203967）。
//
// # 三个必须遵守的 WebGPU 严格性约束（v1 实测踩过）
//
// 1. 采样只用 `textureSampleLevel(.., 0.0)`，绝不用隐含 LOD 的 textureSample。
//    隐含 LOD 要靠屏幕空间导数算出来，一旦采样点落在**非一致控制流**里
//    （例如前面有提前 return），Chrome/Tint 直接判编译失败，而原生
//    DX12/Vulkan 却容忍 —— 于是 `cargo test` 全绿、Web 一片全黑。
// 2. 本文件是独立 WGSL 模块，**必须自带** `@group(0) @binding(..)` 声明。
//    漏了 naga 报 "no definition in scope"，而线上的 on_uncaptured_error
//    只写 log::error!，没装 logger 就完全看不见。
// 3. 两个 uniform struct 的字段顺序与字节布局必须与
//    `crates/geo-render/src/uniform.rs` 里的 Rust 结构体逐字节一致。
//    v1 漏了一个字段（96 vs 112 字节）：原生容忍、Web 严格拒绝，整条管线变成
//    "invalid due to a previous error"。有测试锁死（见 uniform.rs）。
// =============================================================================

// -----------------------------------------------------------------------------
// 绑定
// -----------------------------------------------------------------------------

// 每帧一份。
struct Frame {
    // 相机相对（RTC）的视图投影矩阵：**平移为零**，只含旋转与投影。
    //
    // 为什么平移必须为零：绝对 ECEF 坐标是 6.4e6 米量级，f32 在这里的
    // ulp 是 0.5 米；把平移塞进 f32 矩阵会立刻丢精度。位置与相机都先在
    // f64 里减掉 RTC 原点（`rtc_offset`），再降 f32 进矩阵。
    view_proj: mat4x4<f32>,
    // xyz = 相机在 RTC 空间中的位置（米）；w 未用。
    //
    // 当前片元只用 `rtc_offset` 与 `ellipsoid`，这个字段留给接下来要加的
    // 大气/雾（需要「像素到相机的距离」）。放进同一个 struct 是为了避免
    // 每加一个效果就多一份 uniform 与一次绑定。
    eye_position: vec4<f32>,
    // xyz = 太阳方向（RTC 空间，已归一化）；w = 环境光系数（0..1）。
    sun_direction: vec4<f32>,
    // xyz = 椭球半径 (a, b, c)（米）；w 未用。
    ellipsoid: vec4<f32>,
    // xyz = RTC 原点的 ECEF 坐标（米，由 app 在 f64 中算出）；w 未用。
    rtc_offset: vec4<f32>,
};

// 每张瓦片一份。
struct TileData {
    // u0, v0, u1, v1：本瓦片在**等距圆柱全局 UV** 中的矩形。
    uv_rect: vec4<f32>,
    // 本瓦片的墨卡托 v 范围：x = 北边界（较小），y = 南边界（较大）。
    // 约定与 `equirect_v_to_mercator_v` 一致：v = 0 在北极（图像第一行）。
    mercator_y: vec2<f32>,
    // 0 = 纹理是等距圆柱（Geographic 图源），1 = 纹理是墨卡托（XYZ 图源）。
    mode: f32,
    // 不透明度。
    opacity: f32,
};

@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var<uniform> tile: TileData;
@group(0) @binding(2) var tile_sampler: sampler;
@group(0) @binding(3) var tile_texture: texture_2d<f32>;

// -----------------------------------------------------------------------------
// 常量
// -----------------------------------------------------------------------------

// π。f32 只需 ~9 位有效数字，这里多写是为了与 CPU 侧的公式逐字对照。
const PI: f32 = 3.14159265358979;

// Web Mercator 覆盖的最大纬度（弧度），取自 `geo_core::MERCATOR_MAX_LAT`。
//
// 与 Cesium 的 `czm_webMercatorMaxLatitude = 1.4844222297453324`
// （Cesium.js:73751）相差 6.6e-7 rad ≈ 3.8e-5°：只影响 clamp 边界，
// 不影响任何一片瓦片内部的采样。这里跟 geo-core 走，保证 CPU 与 GPU
// 用的是同一个边界（有测试比对字面量）。
const MERCATOR_MAX_LAT: f32 = 1.484422206878662;

// -----------------------------------------------------------------------------
// UV 换算
// -----------------------------------------------------------------------------

// 等距圆柱 v → 墨卡托 v。
//
// 推导：
//   等距圆柱 v = (lat + π/2)/π      →  lat = (v - 0.5) * π
//   墨卡托   v = (1 - asinh(tan lat)/π) / 2      （v = 0 在北、1 在南，
//                                                 与图像行号同向）
//
// 为什么必须 clamp：极区瓦片（Geographic 最北/最南一行）的 lat 正好是 ±π/2，
// tan(±π/2) 在 f32 里是 ±1.6e16，asinh 后约 ±38，v 会算成 -5.5 / 6.5 这种
// 值。Cesium 在 `get2DMercatorYPositionFraction`（Cesium.js:203967）里也是
// 先 clamp 到 ±czm_webMercatorMaxLatitude 再换算，这里照做。
fn equirect_v_to_mercator_v(v: f32) -> f32 {
    let lat = clamp((v - 0.5) * PI, -MERCATOR_MAX_LAT, MERCATOR_MAX_LAT);
    return (1.0 - asinh(tan(lat)) / PI) * 0.5;
}

// 等距圆柱全局 UV → 本瓦片的纹理坐标。
//
// 纹理约定：**t = 0 对应图像第一行（北），t = 1 对应最后一行（南）**。
// 这与 wgpu 上传图像时「行序即纹理 t 序」一致，app 不需要翻转图片。
//
// 两种图源分别处理：
//   - 等距圆柱（Geographic 图源）：v 线性于纬度，只要按瓦片范围归一化并翻转；
//   - 墨卡托（XYZ 图源）：先把纬度拉成墨卡托 y，再按瓦片的墨卡托 v 范围归一化。
//     这一步就是 v1 在 CPU 上逐像素做的事，现在只在片元里算 3 个除法。
fn tile_texture_uv(uv_global: vec2<f32>) -> vec2<f32> {
    let width = max(tile.uv_rect.z - tile.uv_rect.x, 1e-9);
    let u = (uv_global.x - tile.uv_rect.x) / width;
    // 等距圆柱：v 从南 0 到北 1，图像坐标要翻过来（北 = 0）。
    var t = (tile.uv_rect.w - uv_global.y) / max(tile.uv_rect.w - tile.uv_rect.y, 1e-9);
    if (tile.mode > 0.5) {
        let merc = equirect_v_to_mercator_v(uv_global.y);
        t = (merc - tile.mercator_y.x) / max(tile.mercator_y.y - tile.mercator_y.x, 1e-9);
    }
    return clamp(vec2<f32>(u, t), vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 1.0));
}

// -----------------------------------------------------------------------------
// 顶点 / 片元
// -----------------------------------------------------------------------------

struct VertexIn {
    // 单位球上的方向（ECEF 方向，Z 轴指向北极）。半径由 uniform 给。
    @location(0) position: vec3<f32>,
    // 法线。球面时等于 position。
    @location(1) normal: vec3<f32>,
    // 等距圆柱全局 UV。
    @location(2) uv: vec2<f32>,
};

struct VertexOut {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) normal: vec3<f32>,
    @location(1) uv: vec2<f32>,
};

@vertex
fn vs_main(in: VertexIn) -> VertexOut {
    var out: VertexOut;
    // 单位方向 × 椭球半径 = ECEF 尺度的位置，再减 RTC 原点得到瓦片局部坐标。
    //
    // 精度说明（v1-lessons 第二节 RTC）：这一步在 f32 里做，`position * a`
    // 约为 6.4e6 米，ulp 是 0.5 米，减掉同量级的 rtc_offset 后残差带 0.5 米
    // 量级的绝对误差。1e4 米以上视距下这远小于一个像素；贴地（< 1 km）时
    // 需要改成「CPU 用 f64 烘进顶点缓冲」的变体，那是后续 mesh 版本的事。
    let p_local = in.position * frame.ellipsoid.xyz - frame.rtc_offset.xyz;
    out.clip_position = frame.view_proj * vec4<f32>(p_local, 1.0);
    // 椭球法线 = normalize(d / (a², b², c²))；球面时退化成 d 本身。
    out.normal = normalize(in.normal / (frame.ellipsoid.xyz * frame.ellipsoid.xyz));
    out.uv = in.uv;
    return out;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    // 必须用显式 LOD 的采样（见文件头约束 1）：这一行不在任何分支里，
    // 但保持 textureSampleLevel 的写法可以让后续加分支时不会突然炸掉。
    let color = textureSampleLevel(tile_texture, tile_sampler, tile_texture_uv(in.uv), 0.0);

    // 简单日照明暗：Lambert + 环境光（Cesium 的 EN 光照的极简版）。
    let n = normalize(in.normal);
    let sun = normalize(frame.sun_direction.xyz);
    let lambert = max(dot(n, sun), 0.0);
    let ambient = clamp(frame.sun_direction.w, 0.0, 1.0);
    let light = ambient + (1.0 - ambient) * lambert;

    // 输出**线性**颜色：tile_texture 是 Rgba8UnormSrgb，采样时已自动解码到
    // 线性空间；surface 格式若没有 sRGB（部分浏览器只给非 sRGB），由 app 在
    // 最后一步补 gamma（transfer function 由格式决定，不由 color_space 决定）。
    return vec4<f32>(color.rgb * light, color.a * tile.opacity);
}
