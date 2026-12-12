// 星空背景着色器。
//
// # 方案来自 Cesium 的 `SkyBoxVS.glsl`
//
//     vec3 p = czm_viewRotation * (czm_temeToPseudoFixed * (czm_entireFrustum.y * position));
//     gl_Position = czm_projection * vec4(p, 1.0);
//
// 即「把几何放到远裁剪面上」，靠**正常深度测试**让地球覆盖它。
// 不需要独立的 render pass，也不需要把深度比较改成 Always——
// 那两种做法本项目都试过，都因为绕开深度而让 draw 被静默丢弃。
//
// 这里用全屏三角形而不是立方体：反正后面要按「视线方向」算星点，
// 用三角形省掉 24 个顶点的立方体定义。far plane 的 NDC 由 CPU 侧
// 算好放进 `camera.star_depth.x`（等价于 Cesium 的 `czm_entireFrustum.y`）。
//
// # 【必须注意】独立 WGSL 模块要自己声明所有绑定
//
// 这不是可选的美德，是项目的血泪教训：把 `earth.wgsl` 里的
// `encode_for_target` 搬过来用，却漏了 `camera` 的 uniform 声明，
// naga 报 `no definition in scope for identifier: camera`，
// 而当时错误被 `on_uncaptured_error` + 没装 logger 吞掉，
// 表现是**整屏 `[0,0,0,0]` 且零输出**，为此排查了四轮。
//
// 现在 `GlobeRenderer::new_with_format` 把所有着色器创建包在
// `push_error_scope` 里，这类错误会直接变成 `Validation` 返回值。

// 与 `earth.wgsl` 的 `Camera` 逐字段一致（Rust 侧是 `CameraUniform`）。
// 一致性由 `globe.rs` 里的 `uniform_layout_tests` 守着。
struct Camera {
    projection: mat4x4<f32>,
    encode_srgb: vec4<f32>,
    sun: vec4<f32>,
    // 只用到 `.x`：far plane 对应的 NDC 深度（本项目 Reverse-Z → 0.0）。
    star_depth: vec4<f32>,
};

@group(0) @binding(0) var<uniform> camera: Camera;

fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    let lo = c * 12.92;
    let hi = 1.055 * pow(max(c, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.4)) - 0.055;
    return select(hi, lo, c <= vec3<f32>(0.0031308));
}

fn encode_for_target(c: vec3<f32>) -> vec3<f32> {
    return select(c, linear_to_srgb(c), camera.encode_srgb.x > 0.5);
}

/// 伪随机 `0..1`。
///
/// # 为什么不用整数位运算哈希
///
/// 第一版用 PCG 变体（`bitcast<u32>` + 乘加）。对负坐标 `bitcast`
/// 会得到极大的无符号数，乘加后溢出成 Inf/NaN，整块输出 0——
/// 症状与「着色器编译失败」一模一样（全黑且无报错），
/// 当时误判成 pass 结构问题，白查了很久。
///
/// `fract(sin(...))` 对任意有限输入都有界。跨后端的 `sin` 精度略有
/// 差异，但星点位置对精度完全不敏感。
fn hash21(p: vec2<f32>) -> f32 {
    return fract(sin(dot(p, vec2<f32>(127.1, 311.7))) * 43758.5453);
}

struct StarOut {
    @builtin(position) clip_position: vec4<f32>,
    // 屏幕空间坐标（`0..1`），片元里用来切网格算星点。
    @location(0) screen: vec2<f32>,
};

@vertex
fn vs_star(@builtin(vertex_index) vi: u32) -> StarOut {
    // 覆盖整个 NDC 的大三角形（比两个小三角形少一条内部对角线，
    // 也避免不同后端在共享边上的插值差异）。
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0),
    );
    let p = pos[vi];
    var out: StarOut;
    // z 落在 far plane 上。Cesium 用 `czm_entireFrustum.y * position`
    // 把几何放到 far；这里直接写 far 的 NDC（见 camera.star_depth.x）。
    //
    // 必须 **> 清屏深度 0.0** 才能让 `Greater` 通过（`0 > 0` 是假）。
    // 用 1e-6 而不是 0：位移量远小于任何真实几何的深度差，
    // 不会让星空盖住地球。
    out.clip_position = vec4<f32>(p, camera.star_depth.x, 1.0);
    // NDC (-1,1) → (0,1)
    out.screen = p * 0.5 + vec2<f32>(0.5);
    return out;
}

@fragment
fn fs_star(in: StarOut) -> @location(0) vec4<f32> {
    // 星点用「按像素划分的网格」：每个格子最多一颗星，格内有随机偏移。
    //
    // 网格密度固定（不随相机距离变），所以缩放时星星不闪烁——
    // 这一点比「按方向采样 cubemap」更适合我们的无 cubemap 现状。
    let cells = 220.0;
    let g = in.screen * cells;
    let id = floor(g);
    let f = fract(g);

    let r1 = hash21(id);
    // 只有约 12% 的格子有星，其余是空。
    if r1 > 0.12 {
        return vec4<f32>(encode_for_target(vec3<f32>(0.02, 0.03, 0.06)), 1.0);
    }

    // 星点在格内的位置与亮度。
    let center = vec2<f32>(hash21(id + vec2<f32>(1.7, 9.2)), hash21(id + vec2<f32>(8.3, 2.8)));
    let d = length(f - center);
    // 半径按亮度分层：亮星更大（真实观测里也是这样，人眼对亮星的光斑更大）。
    let brightness = hash21(id + vec2<f32>(4.1, 6.5));
    let radius = mix(0.03, 0.10, brightness);
    let disc = 1.0 - smoothstep(radius * 0.5, radius, d);

    // 色温：略偏暖/偏冷，来自第三个哈希。
    let tint = hash21(id + vec2<f32>(2.3, 7.7));
    let color = mix(vec3<f32>(0.85, 0.9, 1.0), vec3<f32>(1.0, 0.92, 0.8), tint);
    let rgb = color * disc * mix(0.25, 1.0, brightness) * 2.2;

    // 背景色与 `RenderPass` 的清屏色一致：星空不改变「没有星的地方」的亮度，
    // 否则整幅画面会被抬亮，按像素差异判定的测试会集体漂移。
    let bg = vec3<f32>(0.02, 0.03, 0.06);
    return vec4<f32>(encode_for_target(bg + rgb), 1.0);
}
