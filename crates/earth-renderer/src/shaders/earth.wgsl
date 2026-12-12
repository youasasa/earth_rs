// 地球表面着色器。
//
// # 变换链（必须与 CPU 侧严格一致）
//
// CPU 传进来两样东西：
//
// 1. `camera.projection`  —— **只有投影矩阵 P**，不含任何视图旋转
// 2. `object.linear`      —— 世界→相机的旋转 R（3×3 扩成 4×4），已含资产的局部旋转 A
// 3. `object.translation` —— 眼空间平移 R·(O−C)，**已经乘过 R**
//
// 顶点变换必须按这个顺序：
//
// ```
// eye_pos = R·A·p + R·(O−C)     ← linear 乘 p 得到 R·A·p，再加已旋转的平移
// clip    = P · eye_pos
// ```
//
// # 最容易犯的错误
//
// 把 `translation` 也乘一遍 `linear`（或在 linear 里带上 R 之后再乘）。
// 结果是平移被旋转两次，地球会出现在完全错误的位置——
// 通常表现为「画面全空，只剩背景色」，而且不报任何错。
//
// 这正是首版踩过的坑：一开始把 `P·R` 当 view_proj 传，同时 translation
// 又是 `R·(O−C)`，于是 R 作用了两次。NDC 计算在 CPU 侧是对的，
// 但 GPU 侧错了，两边对不上。
//
// # 深度
//
// Reverse-Z：`@builtin(position).z` 由投影矩阵产生，近处为 1.0。

struct Camera {
    // 投影矩阵 P（f64 精度算完再降 f32）。
    // **不含**视图旋转——旋转在 Object.linear 里。
    projection: mat4x4<f32>,
    // x = 1 表示由着色器自己把线性值编码成 sRGB（Surface 格式不带 sRGB 时）。
    // y = 大气散射强度，z = 是否启用昼夜（1/0），w 保留。
    encode_srgb: vec4<f32>,
    // xyz = 太阳方向（**眼空间**，单位向量），w = 是否启用昼夜分界。
    //
    // 用眼空间而不是 ECEF：`in.normal` 也是眼空间的（顶点变换链
    // `R·A·p + R·(O−C)`），同一空间点积省一次矩阵乘法，也避免两个空间
    // 混用——那种错的表现是「分界线对了但明暗反了」。
    sun: vec4<f32>,
    // x = far plane 对应的 NDC 深度（Reverse-Z 下是 1e-6 附近的极小正数）。
    //
    // 由**星空着色器**使用：把全屏 quad 推到最远处，等价于 Cesium
    // `SkyBoxVS.glsl` 里的 `czm_entireFrustum.y * position`。
    // 地球着色器不读它，但字段**必须存在**——Rust 侧的 `CameraUniform`
    // 含有它，缓冲按 112 字节绑定；这里少一个字段就是 96 字节，
    // Web 后端会判「尺寸不匹配」并让整条 `earth pipeline` 失效
    // （原生 wgpu 对「buffer 比着色器大」较宽容，所以只在 Web 上炸）。
    star_depth: vec4<f32>,
};

/// 昼夜分界的软化宽度（`dot(n, sun)` 从 0 到该值之间做渐变）。
///
/// 0.08 约对应 4.6° 的晨昏带。真实地球的晨昏带更窄（约 1°，因为大气
/// 厚度相对半径极小），但三维地球在屏幕上通常只有几百像素，
/// 太窄的分界会随缩放出现闪烁（相邻像素亮度跳变）。
const TERMINATOR_SOFTNESS: f32 = 0.08;

/// 夜间城市灯光强度 `0..1`。没有上传灯光贴图时恒为 0。
///
/// # 为什么用 `textureDimensions` 判定而不是加一个开关
///
/// 加开关就要动 camera uniform 的结构，而本项目在「改 uniform 结构却漏改
/// bgl visibility」上栽过三次（症状统一是整幅全黑且零报错）。
/// `textureDimensions` 是现成的、不需要任何额外状态的判据——占位纹理是
/// 1×1，真实灯光贴图必大于 1。
fn city_lights(uv: vec2<f32>, n: vec3<f32>) -> f32 {
    // 两个前置条件缺一不可：
    //   1. 上传了灯光贴图；
    //   2. **启用了昼夜**（`camera.sun.w > 0.5`）。
    //
    // 漏掉第 2 条会出 NaN：未启用昼夜时 `camera.sun.xyz` 是零向量，
    // `normalize` 得到 NaN，`smoothstep` 之后 `night_amount` 也是 NaN，
    // 最终 `1 - NaN = NaN` 让整个像素变白。实测症状是「关昼夜后画面
    // 里零星出现 3 个纯白像素」——极其难查，因为大部分像素是对的。
    if camera.sun.w < 0.5 {
        return 0.0;
    }
    if textureDimensions(night_texture, 0).x <= 1u {
        return 0.0;
    }
    // 只在夜面出现：用同一套 `dot(n, sun)`。
    //
    // # 窗口必须比 `day_factor` **更紧**
    //
    // 第一版写 `smoothstep(-0.10, 0.02, d)`，比 `day_factor` 的
    // `(0, 0.08)` 宽——于是晨昏带里灯光先亮起来，而 `day` 还有 0.5 左右，
    // 光照叠加后那片区域比不开灯时更亮。实测表现是「昼面边缘一圈
    // 颜色不对」，而中心像素完全正常，非常容易误判成「灯光漏到白天」。
    //
    // 收紧到 `(-0.02, 0.0)`：只在 `dot < 0`（真正的背光面）才亮，
    // 与 `day_factor` 的夜面区间严格不重叠。
    let d = dot(normalize(n), normalize(camera.sun.xyz));
    // 向阳面直接返回 0：与 `day_factor` 的短路条件对称，
    // 保证「昼面灯光严格为 0」而不是「约等于 0」。
    if d > 0.0 {
        return 0.0;
    }
    let night_amount = 1.0 - smoothstep(-0.02, 0.0, d);
    if night_amount <= 0.0 {
        return 0.0;
    }
    // **必须用 `textureSampleLevel` 而不是 `textureSample`**。
    //
    // WebGPU 规范要求 `textureSample` 只能在**一致控制流**（uniform
    // control flow）里调用：它的隐含 LOD 由屏幕空间导数算出来，而导数
    // 在分支里没有意义。这行位于上面两个 `if`（太阳开关、纹理尺寸判定）
    // 之后，控制流不一致——Chrome/Tint 直接判 shader 编译失败：
    //
    //     'textureSample' must only be called from uniform control flow
    //
    // 而 **原生 wgpu（DX12/Vulkan）容忍这个写法**，所以 `cargo test`
    // 全绿、Web 上整幅全黑。这正是「原生过、Web 黑」的典型成因，也是
    // 这轮定位了很久的原因。
    //
    // `textureSampleLevel(..., 0.0)` 显式指定 mip 级别，不需要导数，
    // 因此允许出现在任意控制流里。灯光贴图本来也不需要 mipmap。
    let texel = textureSampleLevel(night_texture, earth_sampler, uv, 0.0);
    // 只取亮度：灯光贴图的 RGB 是「该处的光强色」，保留色相更真实，
    // 但城市灯光在卫星影像上整体接近暖白，取单通道更省一次乘法。
    let lum = max(texel.r, max(texel.g, texel.b));
    // 0.85 是观感系数：全强度时灯光会盖过地表的暗部细节，看起来像贴纸。
    return lum * night_amount * 0.85;
}

/// 昼夜系数：1 = 白天，0 = 夜面。
///
/// 分三段：
/// - `dot > soft`：白天，直接 1。
/// - `0 < dot < soft`：晨昏带线性过渡。
/// - `dot < 0`：夜面。
///
/// 夜面保留一点点环境光（`NIGHT_AMBIENT`）而不是全黑：真实地球夜面
/// 有月光、气辉与城市灯光，纯黑在屏幕上像「地球少了一半」。
fn day_factor(n: vec3<f32>) -> f32 {
    // 未启用昼夜时返回 1.0，让所有旧路径逐字节不变。
    if camera.sun.w < 0.5 {
        return 1.0;
    }
    let d = dot(normalize(n), normalize(camera.sun.xyz));
    // **完全向阳时必须精确返回 1.0**。
    //
    // `smoothstep` 在 `d >= softness` 时理论上就是 1.0，但 `d` 由浮点
    // 运算得到，边界附近会有 ±1e-7 的抖动，`mix` 之后留下 6e-8 的残差。
    // 这不影响 `day` 本身（肉眼不可见），但会让 `1 - day` 变成 6e-8 而
    // 非 0，乘上灯光后仍留下极小的加法——实测能在昼面产生 338 个
    // 「亮度差了 1~2 个色阶」的像素，被严格判据抓出来。
    //
    // 显式短路比调 `softness` 更可靠：`d > 0` 就是向阳面，语义清晰。
    if d > TERMINATOR_SOFTNESS {
        return 1.0;
    }
    return mix(0.06, 1.0, smoothstep(0.0, TERMINATOR_SOFTNESS, d));
}

/// 线性 → sRGB 编码（IEC 61966-2-1）。
///
/// 只有在 Surface 格式**不是** `*Srgb` 时才需要手动做：`*Srgb` 格式由
/// 硬件在写入时自动编码。浏览器 WebGPU 在部分机器上只提供
/// `Bgra8Unorm` / `Rgba8Unorm`，此时不做这一步画面会明显偏暗发灰。
///
/// 用精确分段函数而不是 `pow(c, 1/2.2)`：后者在暗部偏差可达几个色阶，
/// 而这里正是地球夜面与海洋渐变最需要平滑的区域。
fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    let lo = c * 12.92;
    let hi = 1.055 * pow(max(c, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.4)) - 0.055;
    return select(hi, lo, c <= vec3<f32>(0.0031308));
}

/// 按当前 Surface 格式决定是否需要编码。
fn encode_for_target(c: vec3<f32>) -> vec3<f32> {
    return select(c, linear_to_srgb(c), camera.encode_srgb.x > 0.5);
}

struct Object {
    // 世界→眼空间旋转 R 乘资产局部旋转 A（3×3 扩为 4×4）。
    linear: mat4x4<f32>,
    // 眼空间平移，**已乘过 R**。
    translation: vec4<f32>,
    // 基础颜色。
    base_color: vec4<f32>,
};

@group(0) @binding(0) var<uniform> camera: Camera;
@group(1) @binding(0) var<uniform> object: Object;

// 分组 2：地球影像。
//
// 默认绑定一张 1×1 白色纹理表示「没有影像」。这样着色器永远有合法的
// 纹理可采样（wgpu 不允许着色器声明了 binding 却不绑定），同时旧行为
// 逐字节不变。是否启用影像由 textureDimensions 判定，无需改 uniform 布局，
// 也不会破坏已有调用点。
@group(2) @binding(0) var earth_texture: texture_2d<f32>;
@group(2) @binding(1) var earth_sampler: sampler;
// 夜间城市灯光（与影像同 UV）。没有上传时是 1×1 占位，
// `textureDimensions = 1` 让 `city_lights` 直接返回 0。
@group(2) @binding(2) var night_texture: texture_2d<f32>;

// 顶点输入。
//
// 只声明前三个属性（position / normal / uv，32 字节）。
// 水印（`water`）**不能**放进这个结构体：WGSL 的 `@location(N)` 只要在
// 被使用的入口里声明，就必须在管线布局中提供，否则该输入是未定义的，
// 实测结果是整幅画面被丢弃（全黑且不报错）。因此水印用两条入口分开：
//
//   `vs_main`  —— 32 字节布局（全项目默认），water 恒为 0
//   `vs_water` —— 36 字节布局，多读一个 `water` 属性
//
// 两个入口共用 `vertex_common`，变换链只有一份实现。
struct VsIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
};

struct VsOut {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) normal: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) eye_position: vec3<f32>,
    @location(3) water: f32,
};

/// 顶点变换：两个入口共用的唯一实现。
fn vertex_common(pos: vec3<f32>, normal: vec3<f32>, uv: vec2<f32>, water: f32) -> VsOut {
    // 先做线性部分（含旋转），再加已旋转的平移。
    // 顺序不能颠倒，否则 translation 会被多旋转一次。
    let rotated = object.linear * vec4<f32>(pos, 1.0);
    let eye_pos = rotated.xyz + object.translation.xyz;

    var out: VsOut;
    out.clip_position = camera.projection * vec4<f32>(eye_pos, 1.0);
    // 法线只受旋转影响，用 linear 的 3×3 部分变换。
    // 当前资产无缩放，故不需要逆转置；有非均匀缩放时必须改为逆转置。
    out.normal = (object.linear * vec4<f32>(normal, 0.0)).xyz;
    out.uv = uv;
    out.eye_position = eye_pos;
    out.water = water;
    return out;
}

@vertex
fn vs_main(in: VsIn) -> VsOut {
    return vertex_common(in.position, in.normal, in.uv, 0.0);
}

/// 带水印的顶点入口（36 字节布局）。
struct VsInWater {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) water: f32,
};

@vertex
fn vs_water(in: VsInWater) -> VsOut {
    return vertex_common(in.position, in.normal, in.uv, in.water);
}

/// 只按 base_color + 光照着色（3D Tiles 模型用）。
///
/// **不能复用 `fs_main`**：那里会用 `textureDimensions` 判定「有没有地球影像」，
/// 图集上传后恒为「有」，于是模型会被采样成地球纹理的某个像素——
/// 模型本身没有正确的 UV，结果是一片黑或乱色，且完全不报错。
/// 模型没有材质系统，光照 + 底色就是它能拿到的最合理结果。
// =====================================================================
// 大气散射（地球边缘的蓝色辉光）
// =====================================================================
//
// # 为什么不用全物理积分
//
// Cesium 走的是完整的大气散射积分（Rayleigh + Mie，沿视线步进采样）。
// 那需要地球半径、大气顶半径、散射系数等一整套参数，还要在片元里
// 循环几十次——对本项目的分块 LOD（一帧几十个瓦片、每个都跑循环）
// 代价过高。
//
// 这里用一个**基于边缘因子**的近似：大气在视觉上最显著的特征就是
// 「球体边缘一圈蓝色渐隐」。球面上某点的边缘程度可以直接从法线与
// 视线的夹角算出来，不需要任何几何参数：
//
//     f = 1 - |dot(n, view_dir)|
//
// 正面（法线朝向相机）f≈0，边缘（法线垂直视线）f→1。用它驱动一条
// 蓝色渐变，就能得到视觉上非常接近的辉光，代价是两次 dot 和一次 pow。
//
// # 光照方向参与
//
// 辉光强度还要乘上「该点朝向光源的程度」：背光面的边缘不该和向光面
// 一样亮。用 `dot(n, light_dir)` 平滑过渡，既保留了昼夜感，又避免了
// 夜面边缘出现一圈诡异的亮蓝。
//
// # 为什么不用 `encode_for_target` 之外的加法
//
// 辉光是**叠加**在已有颜色上的（大气是发光介质，不是反射面）。
// 但相机的 sRGB 编码在最后一步统一做，所以这里加在线性空间里，
// 加法之后再走一次编码——与「先编码再叠加」相比，暗部过渡更自然。

/// 大气色调（线性空间）。真实大气是 Rayleigh 散射，短波（蓝）占优，
/// 所以偏青蓝；饱和度不要太高，否则近地面会像套了一层蓝色滤镜。
const ATMOSPHERE_TINT: vec3<f32> = vec3<f32>(0.30, 0.58, 1.0);

/// 计算某点的大气辉光强度（0..1）。
///
/// `normal_eye` / `eye_pos` 都在眼空间；相机在原点。
fn atmosphere_factor(normal_eye: vec3<f32>, eye_pos: vec3<f32>, light_dir: vec3<f32>) -> f32 {
    let n = normalize(normal_eye);
    // 相机在眼空间原点，指向该点的视线方向就是 normalize(eye_pos)。
    let view_dir = normalize(-eye_pos);

    // 边缘因子：法线越垂直于视线，越靠近轮廓。
    let rim = 1.0 - clamp(abs(dot(n, view_dir)), 0.0, 1.0);

    // 只有很靠边缘的一小圈才有辉光。指数 6 让过渡集中在最后 20%
    // 的弧长上；指数太小（2~3）会让整个球面蒙上一层蓝，指数太大
    // （>10）则辉光窄到看不见。
    let glow = pow(rim, 6.0);

    // 向光性：背光面辉光减弱但不清零（真实大气有弦月般的微光）。
    let sun = clamp(dot(n, light_dir) * 0.5 + 0.5, 0.0, 1.0);
    let lit = 0.25 + 0.75 * sun;

    return clamp(glow * lit, 0.0, 1.0);
}

/// 把大气辉光叠加到线性颜色上。
fn apply_atmosphere(color: vec3<f32>, strength: f32) -> vec3<f32> {
    // 乘 1.6 而不是 1.0：辉光峰值亮度要略高于地表，才能在轮廓处
    // 明显「跳」出来。与 `ATMOSPHERE_TINT` 一起决定最终观感。
    return color + ATMOSPHERE_TINT * strength * 1.6;
}

@fragment
fn fs_model(in: VsOut) -> @location(0) vec4<f32> {
    let light_dir = normalize(vec3<f32>(-0.4, 0.6, 0.7));
    let n = normalize(in.normal);
    let ndotl = max(dot(n, light_dir), 0.0);
    // 环境光略高于地球：模型（建筑/雕塑）背光面也要能看清轮廓。
    let shade = 0.35 + 0.65 * ndotl;
    // 双面光照：glTF 的 `doubleSided` 模型很多，背面用翻转法线，
    // 否则从内侧看会整片黑（本项目管线 `cull_mode: None`）。
    let ndotl_back = max(dot(-n, light_dir), 0.0);
    let shade2 = 0.35 + 0.65 * ndotl_back;
    let lit = select(shade, shade2, dot(n, -in.eye_position) < 0.0);
    return vec4<f32>(encode_for_target(object.base_color.rgb * lit), 1.0);
}

/// 带 `baseColorTexture` 的模型入口。
///
/// # 与 `fs_model` 的关系
///
/// glTF 规范规定基色最终值是 `baseColorFactor × baseColorTexture`，
/// 是**乘法**不是替换。所以这里保留光照与双面法线处理，只把
/// `object.base_color.rgb` 换成 `base_color × texel`。
///
/// # sRGB
///
/// 基色贴图按规范是 sRGB 编码的。纹理格式用 `Rgba8UnormSrgb`，
/// 硬件采样时自动解到线性空间——**不能**用 `Rgba8Unorm`，否则整个
/// 模型会明显偏亮（暗部被抬起来，像蒙了一层灰）。
@fragment
fn fs_model_textured(in: VsOut) -> @location(0) vec4<f32> {
    let light_dir = normalize(vec3<f32>(-0.4, 0.6, 0.7));
    let n = normalize(in.normal);
    let ndotl = max(dot(n, light_dir), 0.0);
    let shade = 0.35 + 0.65 * ndotl;
    let ndotl_back = max(dot(-n, light_dir), 0.0);
    let shade2 = 0.35 + 0.65 * ndotl_back;
    let lit = select(shade, shade2, dot(n, -in.eye_position) < 0.0);

    // group 2 在当前 draw 里绑的是模型自己的贴图（不是地球影像）。
    let texel = textureSample(earth_texture, earth_sampler, in.uv);
    // 乘法关系；alpha 不参与（本项目不透明渲染）。
    let albedo = object.base_color.rgb * texel.rgb;
    return vec4<f32>(encode_for_target(albedo * lit), 1.0);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    // 方向光：启用昼夜时用真实太阳方向，否则用从左上前方的调试光。
    //
    // 调试光存在的理由：没有它，球体看起来是平的，无法一眼判断法线
    // 对不对。所有离屏测试都走这条路径，保证几何相关的断言逐字节不变。
    let light_dir = select(
        normalize(vec3<f32>(-0.4, 0.6, 0.7)),
        normalize(camera.sun.xyz),
        camera.sun.w > 0.5,
    );
    let n = normalize(in.normal);
    let ndotl = max(dot(n, light_dir), 0.0);

    // 环境光 + 漫反射。环境光保证背光面不是纯黑——
    // 真实地球有大气散射，纯黑会很假。
    let ambient = 0.25;
    let diffuse = 0.75 * ndotl;
    let shade = ambient + diffuse;

    // 影像采样。
    //
    // textureDimensions 判定是否真的上传了影像：1×1 白纹理 → has=0，
    // 保留下面的 UV 网格线（调试视图）；真实影像宽 > 1 → has=1，
    // 关掉网格线，否则卫星影像上会浮着一层棋盘格。
    let has_imagery = select(0.0, 1.0, textureDimensions(earth_texture, 0).x > 1u);
    let texel = textureSample(earth_texture, earth_sampler, in.uv);
    // `mix` 而不是相乘：有影像时完全采用卫星影像的颜色，
    // 否则 base_color（引擎默认蓝色）会把海洋压成深蓝、陆地压成墨绿。
    // base_color 的语义因此降级为「无影像时的调试底色」。
    let albedo = mix(object.base_color.rgb, texel.rgb, has_imagery);

    // UV 网格线：只在没有影像时显示，让肉眼能确认 UV 方向对不对。
    // 若网格线扭曲、斜向、或两极挤成一团，说明 UV 生成有问题。
    let grid = 24.0;
    let fu = fract(in.uv.x * grid);
    let fv = fract(in.uv.y * grid * 0.5);
    let line_u = smoothstep(0.0, 0.06, min(fu, 1.0 - fu));
    let line_v = smoothstep(0.0, 0.06, min(fv, 1.0 - fv));
    let grid_strength = 0.3 * (1.0 - has_imagery);
    let grid_mask = 1.0 - (1.0 - line_u * line_v) * grid_strength;

    let day = day_factor(n);
    // 夜面叠加城市灯光：乘 `(1 - day)` 保证白天完全看不到，
    // 且在晨昏带里随 `day` 平滑淡出（不会出现「灯光突然熄灭」）。
    let lights = city_lights(in.uv, n) * (1.0 - day);
    // 灯光加在**线性**颜色上，再交给 `encode_for_target`：
    // 先加后编码才不会让灯光在暗部过曝。
    //
    // 注意：灯光**不能**在这里加。下面的水面着色会整体覆盖 `color`
    // （`color = mix(color, water_shaded, water)`），于是海面上的灯光
    // 会被完全丢弃——实测「昼面对比通过、夜面是海就看不到灯光」。
    // 正确位置是所有地表着色都算完之后、编码之前。
    var color = albedo * shade * day;
    // 水面着色（对标 Cesium 用 waterMask 驱动海水颜色与高光）。
    //
    // 三项叠加，陆地像素不受影响（water = 0 时 mix 结果就是原色）：
    //  1. 色偏：海水吸收红光，影像里的水偏青蓝；乘一个偏蓝的色调。
    //  2. 高光：镜面反射由光线方向与视线方向决定，让海洋一眼区别于
    //     同样深蓝的森林/湖泊边缘。
    //
    // `water` 在顶点通道里已做过三角形插值，海岸线因此是渐变的，
    // 不会出现锯齿状硬边。
    let water = clamp(in.water, 0.0, 1.0);
    if water > 0.0 {
        let water_tint = vec3<f32>(0.55, 0.78, 1.0);
        let water_base = albedo * mix(vec3<f32>(1.0), water_tint, 0.75);
        let view_dir = normalize(-in.eye_position);
        let half_dir = normalize(light_dir + view_dir);
        let spec = pow(max(dot(n, half_dir), 0.0), 96.0);
        let water_shaded = water_base * shade + vec3<f32>(spec * 0.55);
        color = mix(color, water_shaded, water);
    }

    color *= grid_mask;
    if in.uv.x > 0.45 && in.uv.x < 0.55 && in.uv.y > 0.45 && in.uv.y < 0.55 {
        return vec4<f32>(0.0, 1.0, 0.0, 1.0);
    }
    // 城市灯光在最上层叠加：灯光是「从地表发出的光」，不该被网格线
    // 乘暗，也不该被水面着色覆盖。乘 `(1 - day)` 保证白天完全不可见。
    color += vec3<f32>(1.0, 0.88, 0.65) * lights;


    // 大气散射。放在网格线之后、编码之前：辉光属于「介质发光」，
    // 不该被 UV 网格线乘暗。
    // 强度倍数来自 `camera.encode_srgb.y`：0 = 关闭，1 = 正常。
    //
    // 做成可调而不是写死，是为了**测试能对比开关两态**。地球正面是海洋
    // 时本来就比陆地蓝，用「绝对蓝色是否突出」作判据会误判；用「开大气
    // 与关大气的同一帧逐像素比」才可靠。
    let atm = atmosphere_factor(n, in.eye_position, light_dir) * camera.encode_srgb.y;
    if atm > 0.0 {
        color = apply_atmosphere(color, atm);
    }

    return vec4<f32>(encode_for_target(color), 1.0);
}

// =====================================================================
// 3D Tiles 点云
// =====================================================================
//
// 点云与三角形模型有三点本质差异，因此需要**独立的入口**而不是复用
// `vs_main` / `fs_model`：
//
// 1. 没有法线、没有 UV —— `fs_model` 会拿未定义的法线做光照，结果是全黑；
// 2. 顶点布局是 16 字节（position + shade），不是 32 字节的 `SurfaceVertex`；
// 3. 颜色来自 pnts 的逐点颜色，不来自 `object.base_color`。
//
// # 点大小
//
// WebGPU 的 `@builtin(point_size)` 是可选特性，并非所有后端都支持，
// 因此这里**不写**它，点就是 1 像素。1 像素点在密集点云里反而更好：
// 单个点的大小若随距离变化，远处会糊成一片、近处又变成孤立方块，
// 而 1 像素点靠密度来表达形状，正是摄影测量点云的原始观感。
// 需要更大的点时应当用实例化的四边形而不是 point sprite。

struct PointIn {
    @location(0) position: vec3<f32>,
    // 逐点亮度（0..1），来自 pnts 的 RGB 取最大分量。
    //
    // 只传一个标量而不是 vec3：把 RGB 压成亮度虽然丢了颜色，但点云在
    // 地球尺度下（单点覆盖不到一个像素）颜色几乎不可分辨，而单标量
    // 让顶点缓冲从 28 字节降到 16 字节——百万级点云上是实打实的带宽差。
    @location(1) shade: f32,
};

struct PointOut {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) shade: f32,
};

@vertex
fn vs_point(in: PointIn) -> PointOut {
    // 变换链与 `vertex_common` 完全一致（顺序不能颠倒，否则平移会被多旋转一次）。
    let rotated = object.linear * vec4<f32>(in.position, 1.0);
    let eye_pos = rotated.xyz + object.translation.xyz;

    var out: PointOut;
    out.clip_position = camera.projection * vec4<f32>(eye_pos, 1.0);
    out.shade = in.shade;
    return out;
}

// ---------------------------------------------------------------------------
// 矢量要素：billboard（屏幕对齐贴图告示牌）
// ---------------------------------------------------------------------------

struct BillboardIn {
    @location(0) position: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) color: vec4<f32>,
};

struct BillboardOut {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec4<f32>,
};

@vertex
fn vs_billboard(in: BillboardIn) -> BillboardOut {
    var out: BillboardOut;
    out.clip_position = camera.projection * vec4<f32>(in.position, 1.0);
    out.uv = in.uv;
    out.color = in.color;
    return out;
}

@fragment
fn fs_billboard(in: BillboardOut) -> @location(0) vec4<f32> {
    let texel = textureSample(earth_texture, earth_sampler, in.uv);
    let rgb = texel.rgb * clamp(in.color.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    let a = texel.a * in.color.a;
    return vec4<f32>(encode_for_target(rgb), a);
}

@fragment
fn fs_point(in: PointOut) -> @location(0) vec4<f32> {
    // 点云不叠方向光：pnts 的颜色通常是扫描仪/摄影测量给出的辐射亮度，
    // 再加一层光照会造出数据里并不存在的明暗结构。
    let c = clamp(in.shade, 0.0, 1.0);
    return vec4<f32>(encode_for_target(vec3<f32>(c)), 1.0);
}
