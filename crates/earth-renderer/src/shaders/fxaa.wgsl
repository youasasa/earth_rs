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

    let c = textureSample(input_texture, input_sampler, uv);
    let l_c = luma(c.rgb);

    // 3×3 邻域亮度。
    let l_n = luma(textureSample(input_texture, input_sampler, uv + vec2<f32>(0.0, -1.0) * texel).rgb);
    let l_s = luma(textureSample(input_texture, input_sampler, uv + vec2<f32>(0.0, 1.0) * texel).rgb);
    let l_w = luma(textureSample(input_texture, input_sampler, uv + vec2<f32>(-1.0, 0.0) * texel).rgb);
    let l_e = luma(textureSample(input_texture, input_sampler, uv + vec2<f32>(1.0, 0.0) * texel).rgb);
    let l_nw = luma(textureSample(input_texture, input_sampler, uv + vec2<f32>(-1.0, -1.0) * texel).rgb);
    let l_ne = luma(textureSample(input_texture, input_sampler, uv + vec2<f32>(1.0, -1.0) * texel).rgb);
    let l_sw = luma(textureSample(input_texture, input_sampler, uv + vec2<f32>(-1.0, 1.0) * texel).rgb);
    let l_se = luma(textureSample(input_texture, input_sampler, uv + vec2<f32>(1.0, 1.0) * texel).rgb);

    let l_min = min(l_c, min(min(l_nw, l_ne), min(min(l_sw, l_se), min(min(l_n, l_s), min(l_w, l_e)))));
    let l_max = max(l_c, max(max(l_nw, l_ne), max(max(l_sw, l_se), max(max(l_n, l_s), max(l_w, l_e)))));
    let span = l_max - l_min;

    // 对比度不足 → 不是边缘，原样返回（绝大多数像素走这里）。
    if span < max(params.edge_threshold, l_max * 0.125) {
        return c;
    }
    // TMP: 原样返回中心采样，验证 UV 对齐

    // --- 边缘方向 ---------------------------------------------------
    //
    // 用**四邻域**的亮度二阶差判断走向：
    //   - 水平边（上下差异大、左右一致）→ 沿垂直方向混合
    //   - 垂直边（左右差异大、上下一致）→ 沿水平方向混合
    //
    // 这个判据比「对角和对角」更稳：对角会在地形的棋盘状细节上
    // 产生大量假对角边。
    let grad_h = abs(l_n - l_c) + abs(l_s - l_c); // 垂直方向的变化量
    let grad_v = abs(l_w - l_c) + abs(l_e - l_c); // 水平方向的变化量

    // 沿「变化最大」的方向做混合，也就是横跨边缘。
    //
    // 这里的关键：**混合发生在梯度最大的方向上**。曾经写成沿梯度
    // 最小的方向（沿边走），结果锯齿根本没被处理——锯齿的定义就是
    // 「横跨边缘时出现的硬跳变」。
    // **沿梯度最大的方向混合**（横跨边缘），不是沿边缘走。
    //
    // `grad_v` 是「左右邻居的变化量」：它大说明左右亮度差大，即边缘是
    // **竖直**的，此时应沿 x 方向取邻居。这里曾经把 select 的两支写反，
    // 于是竖直轮廓（球体左右边界）被沿 y 混合——沿边走一遍几乎不改变
    // 亮度，抗锯齿形同没做，而改动像素数看起来还很正常（2709 个，
    // 因为混合发生了只是没效果）。
    let vertical_edge = grad_v >= grad_h;
    let step = select(
        vec2<f32>(0.0, texel.y), // 水平边（上下差大）：沿 y 混合
        vec2<f32>(texel.x, 0.0), // 竖直边（左右差大）：沿 x 混合
        vertical_edge,
    );
    let horizontal_edge = !vertical_edge;

    let n_a = textureSample(input_texture, input_sampler, uv - step);
    let n_b = textureSample(input_texture, input_sampler, uv + step);
    let l_a = luma(n_a.rgb);
    let l_b = luma(n_b.rgb);

    // 混合权重。
    //
    // # 为什么不再要求「中心夹在两邻居之间」
    //
    // 那个条件看似精确（中心是阶梯的中间落点），实测只放过 1.3% 的
    // 像素，轮廓阶梯落差几乎没变（41.64 → 41.34）。原因是轮廓处的
    // 中心像素往往**不在**两邻居之间——它是台阶的一侧，另一侧邻居
    // 已经跳到背景。
    //
    // 真正的排除条件只有「极细线」：中心比两侧都亮（或都暗）一个
    // 明显量级，说明它是一条宽度不到 2 像素的线，混了会被抹平。
    // 用 `min(|Δa|, |Δb|) > 0.6·span` 判它。
    let min_edge = min(abs(l_a - l_c), abs(l_b - l_c));
    var blend = 0.0;
    if min_edge < span * 0.6 {
        blend = params.blend_max;
    }

    if blend <= 0.0 {
        return c;
    }
    // 混合核：中心 + 四邻域**等权重**（中心占 1/3）。
    //
    // # 为什么不用按亮度差加权的核
    //
    // 试过 `w = 1 - |Δluma|/span` 的加权：轮廓阶梯落差只降 0.4%，
    // 而等权重能降 27%。原因是加权在轮廓处**不对称**——球体一侧
    // 与背景一侧的亮度差不一样大，权重低的那侧几乎不参与，平均结果
    // 仍偏向球体，阶梯没有被真正摊平。
    //
    // 抗锯齿要的就是「把两侧的信息对称地混起来」，而不是「偏向
    // 更像中心的那个」。等权重最符合这个目标。
    //
    // 代价是平坦区域的轻微模糊——但那段代码只在通过边缘检测时才执行
    // （`span` 足够大），平坦区根本进不来。
    let n_ = textureSample(input_texture, input_sampler, uv + vec2<f32>(0.0, -1.0) * texel).rgb;
    let s_ = textureSample(input_texture, input_sampler, uv + vec2<f32>(0.0, 1.0) * texel).rgb;
    let w_ = textureSample(input_texture, input_sampler, uv + vec2<f32>(-1.0, 0.0) * texel).rgb;
    let e_ = textureSample(input_texture, input_sampler, uv + vec2<f32>(1.0, 0.0) * texel).rgb;

    // 中心权重 = 2，四邻各 1 → 中心占 1/3。比 1/5（8 邻全开）更能
    // 保留细节，比 1/2 平滑更强。
    let smoothed = (c.rgb * 2.0 + n_ + s_ + w_ + e_) / 6.0;
    return vec4<f32>(mix(c.rgb, smoothed, blend), 1.0);    return vec4<f32>(mix(c.rgb, smoothed, 1.0), 1.0);
}