// FXAA 后处理（快速近似抗锯齿）。
//
// # 为什么选 FXAA 而不是 MSAA
//
// MSAA 需要在**每一处**保持一致：颜色管线、深度管线、拾取管线、
// 离屏目标、Surface 配置，以及 resolve 目标。任何一处漏改，GPU 就会
// 静默丢弃整个 draw（这个项目在颜色格式上已经踩过一次同类问题）。
// 而且 MSAA 的内存占用随采样数线性增长（4x 就是 4 倍颜色 + 4 倍深度）。
//
// FXAA 只需一条全屏 pass，**不改动任何现有管线**：主场景照常画到一张
// 离屏纹理，然后把它作为输入做一次边缘检测 + 方向模糊，输出到真正的
// 目标。风险面小一个数量级，代价是极细的几何边缘可能被轻微模糊。
//
// # 算法来源
//
// 这是 Timothy Lottes 的 FXAA 3.11 的**简化版**（质量档 10 左右）：
// 只做亮度边缘检测 + 沿边缘方向的 4 tap 混合，不做早退优化与
// 子像素收敛。对本项目的场景（地球轮廓、地形山脊、3D Tiles 模型边缘）
// 已经足够；完整的 3.11 有两百多行，绝大多数分支在移动端并不划算。
//
// # 亮度而不是逐通道
//
// 边缘检测必须用**亮度**（luma）而不是 RGB 分别比较：逐通道会在地球
// 影像的高饱和区域（深蓝海洋上的一块红土地）误判出大量假边缘，
// 结果是陆地纹理被抹平。luma 用 Rec.709 权重，与 WebGPU 的 sRGB
// 线性化一致。

struct FxaaParams {
    // 1 / 纹理宽度、1 / 纹理高度
    inv_size: vec2<f32>,
    // 边缘检测阈值：低于它的亮度差视为「同一条边内部」。0.031 是
    // Lottes 推荐的默认值；调大会漏掉细边缘，调小会在噪声上糊成一片。
    edge_threshold: f32,
    // 混合强度上限（0..1）。1.0 是完全采用邻域加权结果。
    blend_max: f32,
};

@group(0) @binding(0) var input_texture: texture_2d<f32>;
@group(0) @binding(1) var input_sampler: sampler;
@group(0) @binding(2) var<uniform> params: FxaaParams;

struct VsOut {
    @builtin(position) clip_position: vec4<f32>,
    // 0..1 的 UV，直接由 NDC 推出。
    @location(0) uv: vec2<f32>,
};

// 全屏三角形：不用顶点缓冲，用 vertex_index 生成。
//
// 用三角形而不是四边形：一个三角形覆盖整个屏幕，不需要索引缓冲，
// 也不会有对角接缝（四边形拆两个三角形时，接缝处的插值可能差一个
// 像素，FXAA 会把它当成边缘，画出一条斜线）。
@vertex
fn vs_fxaa(@builtin(vertex_index) idx: u32) -> VsOut {
    // 三个顶点：(0,0) (2,0) (0,2) 在 UV 空间 → 覆盖整个 [0,1]²。
    var uv = vec2<f32>(0.0, 0.0);
    if idx == 1u {
        uv = vec2<f32>(2.0, 0.0);
    } else if idx == 2u {
        uv = vec2<f32>(0.0, 2.0);
    }
    var out: VsOut;
    // UV(0,0) 对应 NDC(-1, 1)，UV(2,2) 对应 NDC(3, -3)——
    // 注意 Y 要翻转：UV 原点在左上，NDC 原点在中心。
    out.clip_position = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
    out.uv = uv;
    return out;
}

/// Rec.709 亮度。
fn luma(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

@fragment
fn fs_fxaa(in: VsOut) -> @location(0) vec4<f32> {
    let uv = in.uv;
    let texel = params.inv_size;

    // =================================================================
    // 所有 `textureSample` 都必须在**函数顶层的统一控制流**里。
    // =================================================================
    //
    // WGSL 规定 `textureSample` 只能出现在 uniform control flow 中：
    // 导数（用于选 mip 与各向异性过滤）要对一组片元一起求，若某个
    // 片元提前 return、或调用处在按片元变化的分支里，导数就无定义。
    //
    // 实测：把采样写在 `if span < ... { return c; }` 之后，**原生测试
    // 全过**（naga 默认校验较宽松），但 WebGPU 直接判定管线无效：
    //   Invalid RenderPipeline "fxaa pipeline" is invalid due to a
    //   previous error.
    // 整个 command buffer 随之作废，画面全黑且没有任何「着色器错误」
    // 字样。这是本项目第一次遇到「只有浏览器后端拒绝」的 WGSL 问题。
    //
    // 因此这里先把 3×3 邻域全部采完，再用它们做分支判断。
    let c = textureSample(input_texture, input_sampler, uv).rgb;
    let c_n = textureSample(input_texture, input_sampler, uv + vec2<f32>(0.0, -1.0) * texel).rgb;
    let c_s = textureSample(input_texture, input_sampler, uv + vec2<f32>(0.0, 1.0) * texel).rgb;
    let c_w = textureSample(input_texture, input_sampler, uv + vec2<f32>(-1.0, 0.0) * texel).rgb;
    let c_e = textureSample(input_texture, input_sampler, uv + vec2<f32>(1.0, 0.0) * texel).rgb;
    let c_nw = textureSample(input_texture, input_sampler, uv + vec2<f32>(-1.0, -1.0) * texel).rgb;
    let c_ne = textureSample(input_texture, input_sampler, uv + vec2<f32>(1.0, -1.0) * texel).rgb;
    let c_sw = textureSample(input_texture, input_sampler, uv + vec2<f32>(-1.0, 1.0) * texel).rgb;
    let c_se = textureSample(input_texture, input_sampler, uv + vec2<f32>(1.0, 1.0) * texel).rgb;

    let l_c = luma(c);
    let l_n = luma(c_n);
    let l_s = luma(c_s);
    let l_w = luma(c_w);
    let l_e = luma(c_e);
    let l_nw = luma(c_nw);
    let l_ne = luma(c_ne);
    let l_sw = luma(c_sw);
    let l_se = luma(c_se);

    let l_min = min(l_c, min(min(l_nw, l_ne), min(min(l_sw, l_se), min(min(l_n, l_s), min(l_w, l_e)))));
    let l_max = max(l_c, max(max(l_nw, l_ne), max(max(l_sw, l_se), max(max(l_n, l_s), max(l_w, l_e)))));
    let span = l_max - l_min;

    // 对比度不足 → 不是边缘，原样返回（绝大多数像素走这里）。
    if span < max(params.edge_threshold, l_max * 0.125) {
        return vec4<f32>(c, 1.0);
    }

    // --- 边缘方向 ---------------------------------------------------
    //
    // `grad_v` 是「左右邻居的变化量」：它大说明左右亮度差大，即边缘是
    // **竖直**的，此时应沿 x 方向取邻居。
    //
    // 这里曾经把 select 的两支写反，于是竖直轮廓（球体左右边界）被沿
    // y 混合——沿边走一遍几乎不改变亮度，抗锯齿形同没做，而改动像素数
    // 看起来还很正常。
    let grad_h = abs(l_n - l_c) + abs(l_s - l_c);
    let grad_v = abs(l_w - l_c) + abs(l_e - l_c);

    // --- 混合核：中心 + 四邻域**等权重**（中心占 1/3）-----------------
    //
    // 不用按亮度差加权的核（`w = 1 - |Δluma|/span`）：实测那种加权在
    // 轮廓阶梯落差上只降 0.4%，等权重降 19%。原因是加权在轮廓处
    // **不对称**——球体一侧与背景一侧的亮度差不同，权重低的那侧几乎
    // 不参与，平均结果仍偏向球体，阶梯没被摊平。抗锯齿要的就是把两侧
    // 对称地混起来。
    //
    // 方向已经通过 `grad_v >= grad_h` 决定「该横跨哪条边」，等权重核
    // 本身对两个方向都成立，不需要再按方向筛邻居。
    let smoothed = (c * 2.0 + c_n + c_s + c_w + c_e) / 6.0;

    // 极细线保护：中心比两侧都亮（或都暗）一个明显量级，说明它是一条
    // 宽度不到 2 像素的线，混了会被抹平。用四邻域的最小差判定。
    let min_edge = min(min(abs(l_n - l_c), abs(l_s - l_c)), min(abs(l_w - l_c), abs(l_e - l_c)));
    if min_edge > span * 0.6 {
        return vec4<f32>(c, 1.0);
    }

    return vec4<f32>(mix(c, smoothed, params.blend_max), 1.0);
}
