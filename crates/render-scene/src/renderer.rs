//! 场景渲染器：把 `render_core::Scene` 画到 GPU。
//!
//! # 为什么在 `render-wgpu` 而不是 app 里
//!
//! 「怎么把场景画出来」和平台无关——桌面、Web、Android 都需要同一套
//! 管线、绑定、绘制逻辑。只有「怎么拿到交换链纹理」是平台相关的
//! （桌面 `surface.get_current_texture()`，Web 也是，Android 也是）。
//!
//! 所以：
//!
//! - `render-wgpu::SceneRenderer` —— 通用绘制（**三端共用**）
//! - app —— 创建窗口、surface、调 `renderer.draw(&view)`
//!
//! # 着色器约定
//!
//! 顶点属性 layout 取自 `render_gpu::RawVertex::layout()`：
//! `location 0 = position (vec3)`、`1 = normal (vec3)`、`2 = uv (vec2)`。

use render_core::Handle;
use render_gpu::{
    CullMode, DepthState, PrimitiveTopology, RawVertex, RenderPipelineDesc, TextureFormat,
};
use wgpu::util::DeviceExt;

/// 一帧的绘制输入。
///
/// # 为什么收进结构体
///
/// `draw` 原本有 8 个参数（device/queue/scene/resources/camera/target/
/// encoder + self），既超 clippy 上限，调用处也难读。收成结构体后
/// 调用变成 `renderer.draw(&FrameContext { .. })`，字段名自带说明。
pub struct FrameContext<'a> {
    /// 逻辑设备。
    pub device: &'a wgpu::Device,
    /// 命令队列（更新 uniform 用）。
    pub queue: &'a wgpu::Queue,
    /// 要画的场景。
    pub scene: &'a render_core::Scene,
    /// 资源表（几何/材质）。
    pub resources: &'a render_core::Resources,
    /// 相机。
    pub camera: &'a render_core::Camera,
    /// 颜色目标视图（交换链或离屏纹理）。
    pub target: &'a wgpu::TextureView,
    /// 命令编码器。
    pub encoder: &'a mut wgpu::CommandEncoder,
}

/// 场景渲染器。
pub struct SceneRenderer {
    /// 颜色目标格式（来自 surface）。
    ///
    /// 现在没被读，但必须留着：`resize` 时如果 surface 格式变了（例如
    /// 窗口被拖到 HDR 显示器上），需要用它判断要不要重建管线。
    #[allow(dead_code)]
    color_format: TextureFormat,
    /// 深度纹理与视图（随尺寸重建）。
    ///
    /// 开了 MSAA 时这张深度纹理也是**多重采样**的——采样数必须与颜色
    /// 附件一致，否则 render pass 校验失败。
    depth: Option<(wgpu::Texture, wgpu::TextureView)>,
    /// **多重采样颜色附件**（仅 `sample_count > 1` 时存在）。
    ///
    /// 渲染先写到这里，再 `resolve` 到交换链纹理。`sample_count == 1`
    /// 时直接画到交换链，没有这个中间纹理。
    msaa_color: Option<(wgpu::Texture, wgpu::TextureView)>,
    /// 实际使用的采样数。
    ///
    /// **不是配置值**，而是「设备支持的」与「想要的」取小——
    /// 见 [`Self::pick_sample_count`]。
    sample_count: u32,
    /// 当前尺寸。
    size: (u32, u32),
    /// **不透明管线**（带深度测试 + 深度写入，`BlendState::REPLACE`）。
    pipeline: wgpu::RenderPipeline,
    /// **透明管线**（alpha 混合，**不写深度**）。
    ///
    /// 混合参数与 VSG `ColorBlendState` 一致；见 `create_scene_pipeline`
    /// 调用处的注释。
    transparent_pipeline: wgpu::RenderPipeline,
    /// **点云管线**（`PrimitiveTopology::PointList`）。
    ///
    /// 点没有正反面，所以 `cull: CullMode::None`。
    /// 其余与不透明管线一样（写深度、REPLACE）。
    point_pipeline: wgpu::RenderPipeline,
    /// 共享的绑定组布局（每个物体的 bind group 都用它创建）。
    frame_bgl: wgpu::BindGroupLayout,

    /// **已上传的纹理**（按 `render_core::Handle`）。
    ///
    /// 与 `uploaded`（几何）同样按句柄缓存。纹理上传比几何更贵
    /// （要分配 GPU 内存 + 拷贝像素），更不能每帧重传。
    uploaded_textures: std::collections::HashMap<Handle, crate::texture::GpuTexture>,

    /// **白色兜底纹理**（1×1）。
    ///
    /// 没有纹理的几何也必须绑一个，因为描述符集合的每个槽都要有值
    /// ——这是 Vulkan/WebGPU 的硬性要求，不能「空着不绑」。
    /// 白色相乘后等于不改变材质本色。
    white_texture: crate::texture::GpuTexture,

    /// 已上传的几何缓存（按 `render_core::Handle`）。
    uploaded: std::collections::HashMap<Handle, UploadedMesh>,
    /// **渲染桶**（对齐 VSG `RecordTraversal` 的 `bins`）。
    ///
    /// 不透明进 `BIN_OPAQUE`（不排序），透明进 `BIN_TRANSPARENT`
    /// （从远到近）。每帧 `clear` 后重新填——桶本身和排序设置保留复用。
    bins: render_core::bins::Bins,
    /// **本帧的命令列表**（对齐 VSG `vsg::CommandBuffer` 的录制产物）。
    ///
    /// 每帧 `clear` 后重新填，容量复用。
    commands: render_core::command::CommandList,
    /// 统计：本帧绘制调用数。
    ///
    /// 由 [`Self::commands`] 推导（`Command::is_draw()` 计数），不是录制
    /// 过程中累加的——两处口径容易不一致。
    pub draw_calls: u32,
    /// 统计：本帧三角形数。
    pub triangles: u32,
}

/// 上传到 GPU 的网格。
struct UploadedMesh {
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    index_count: u32,
    /// **实例变换 buffer**（第二个 vertex buffer，slot 1，instance 步进）。
    ///
    /// 每实例一个 4×4 矩阵（列主序，64 字节）。非实例化几何也用
    /// 一个「单位矩阵」的 1-实例 buffer——因为 pipeline 声明了
    /// instance layout，**每次 draw 都必须绑 slot 1**。
    instance_buffer: wgpu::Buffer,
    /// 实例数（draw 的 `instances` 参数）。
    instance_count: u32,
    /// **每个物体独立的 uniform**（含它自己的 `model` 矩阵）。
    ///
    /// # 为什么不能共用一份
    ///
    /// `queue.write_buffer` 在 render pass 记录期间调用时，**写入会被
    /// 推迟到 submit 之前**——所有 draw 最终读到的是最后写进去的那份。
    /// 共用一份 buffer 的结果是「所有物体都用最后一个物体的 model 矩阵」，
    /// 症状是它们全叠在同一个位置。
    ///
    /// 正确方案有两种：① 每物体一份 buffer（这里采用，简单且无竞态）；
    /// ② 一份大 buffer + `dynamic offset`（物体成千上万时更省）。
    frame_buffer: wgpu::Buffer,
    /// 与上面 buffer 配套的绑定组。
    bind_group: wgpu::BindGroup,
}

/// 每帧 uniform（与 WGSL 的 `Frame` 结构**逐字节一致**）。
///
/// # 布局（WebGPU 的 uniform 对齐规则）
///
/// ```text
/// mvp:            mat4x4<f32>  64 字节  (offset 0)
/// model:          mat4x4<f32>  64 字节  (offset 64)
/// eye:            vec4<f32>    16 字节  (offset 128)
/// sun_direction:  vec4<f32>    16 字节  (offset 144)  xyz = 光的传播方向
/// sun_color:      vec4<f32>    16 字节  (offset 160)
/// ambient:        vec4<f32>    16 字节  (offset 176)
/// 总计 192 字节
/// ```
///
/// # 为什么每个 vec4 都占满 16 字节
///
/// WebGPU 的 uniform 里，`vec3<f32>` 的**对齐**是 16 字节但**大小**是 12
/// 字节。如果 Rust 侧按 12 字节排布，后面的字段会整体错位，表现为
/// 「光照方向读到一个垃圾值」——而且不报错。
///
/// 所以这里一律用 `[f32; 4]` 承载 vec3，第 4 个分量空闲。
///
/// # 为什么 model 矩阵也要传
///
/// 顶点着色器需要算**世界坐标**（给 `view_dir` 和点光距离用）。
/// 只传 `mvp` 的话，`in.position` 是物体局部坐标，`eye - 局部坐标`
/// 得到的视线方向是错的——立方体在原点附近时误差不明显，换成地球
/// 瓦片（坐标几百万米）就彻底错。
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct FrameUniform {
    mvp: [[f32; 4]; 4],
    model: [[f32; 4]; 4],
    eye: [f32; 4],
    /// xyz = 光的**传播方向**（从光源指向物体，与 `Light::Directional` 一致）。
    sun_direction: [f32; 4],
    /// rgb = 光色，a = 强度。
    sun_color: [f32; 4],
    /// rgb = 环境光颜色。
    ambient: [f32; 4],
    /// 材质：ambient / diffuse / specular / emissive（各 16 字节）。
    ///
    /// 对应 VSG `vsg::PhongMaterial` 的四个 vec4，顺序一致。
    mat_ambient: [f32; 4],
    mat_diffuse: [f32; 4],
    mat_specular: [f32; 4],
    mat_emissive: [f32; 4],
    /// x = shininess, y = alpha_mask, z = alpha_cutoff, w = 填充。
    mat_params: [f32; 4],
    /// 点云的点大小参数（仅 `PointList` 几何用）：
    /// x = 最大像素大小（maximumAttenuation），y = geometricError，
    /// z = **每米屏幕像素数**（viewportHeight / (2·tan(fov/2))），
    /// w = 填充。非点云几何填 0（shader 里若 point_size 为 0 就是 1px）。
    point_params: [f32; 4],
    /// 视口尺寸（像素）：x = 宽，y = 高。（点精灵的屏幕偏移换算用）
    viewport: [f32; 4],
}

const SCENE_WGSL: &str = r#"
struct Frame {
    mvp: mat4x4<f32>,
    model: mat4x4<f32>,
    eye: vec4<f32>,
    sun_direction: vec4<f32>,
    sun_color: vec4<f32>,
    ambient: vec4<f32>,
    // 材质（对应 vsg::PhongMaterial 的四个 vec4 + 参数）
    mat_ambient: vec4<f32>,
    mat_diffuse: vec4<f32>,
    mat_specular: vec4<f32>,
    mat_emissive: vec4<f32>,
    // x=shininess, y=alpha_mask, z=alpha_cutoff
    mat_params: vec4<f32>,
    // 点云的点大小参数（见 FrameUniform 的注释）
    point_params: vec4<f32>,
    // 视口尺寸（像素）：x = 宽, y = 高
    viewport: vec4<f32>,
}

@group(0) @binding(0) var<uniform> frame: Frame;

// **基础色纹理**（对应 VSG `vsg::DescriptorImage`）。
//
// 没有纹理的物体也绑 here：绑的是一张 1×1 的**白色**纹理，
// 相乘后等于不改变本色。这是 VSG 的常规做法——描述符集合里
// 每个槽都必须有值，不能「空着」，所以用默认纹理兜底。
@group(0) @binding(1) var base_tex: texture_2d<f32>;
@group(0) @binding(2) var base_sampler: sampler;

struct VsIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    // 顶点色（RGBA，0..1）。默认白色 `[1,1,1,1]`：与材质色相乘时不改变本色。
    // 点云（pnts）用它做逐点上色。
    @location(3) color: vec4<f32>,
    // **实例变换矩阵**（GPU instancing，每实例一个 4×4，列主序）。
    // 4 个属性 = 矩阵的 4 列（location 4-7，instance 步进）。
    // 非实例化几何绑的是「1 个单位矩阵」——乘上去等于没乘。
    // 对应 VSG 的 vsg_Translation / vsg_Rotation / vsg_Scale
    // （location 7/8/9，instance 步进）。
    @location(4) inst_col0: vec4<f32>,
    @location(5) inst_col1: vec4<f32>,
    @location(6) inst_col2: vec4<f32>,
    @location(7) inst_col3: vec4<f32>,
}

struct VsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) normal: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) world_pos: vec3<f32>,
    @location(3) color: vec4<f32>,
}


@vertex
fn vs_main(in: VsIn) -> VsOut {
    var out: VsOut;
    // **实例矩阵**（列主序 4 列）。
    let inst = mat4x4<f32>(in.inst_col0, in.inst_col1, in.inst_col2, in.inst_col3);
    // 局部坐标 → 实例坐标（scale/rotate/translate 都在实例矩阵里）→
    // 再乘 model 搬到世界。非实例化时 inst = 单位阵。
    let local = inst * vec4<f32>(in.position, 1.0);
    let world = frame.model * local;
    out.clip = frame.mvp * world;
    // 法线用 model × 实例矩阵的旋转部分变换（假设无「非均匀缩放」以外的
    // 扭曲——VSG 的 shader 同样如此：`normal = rotate(rot, normal)`）。
    out.normal = (frame.model * (inst * vec4<f32>(in.normal, 0.0))).xyz;
    out.uv = in.uv;
    out.world_pos = world.xyz;
    out.color = in.color;

    // **点精灵**（点云）：`point_params.x > 0` 时，这个顶点是某个点的
    // quad 的角（`in.uv` 存的是角坐标 ±1）。按点大小做**屏幕空间偏移**：
    //   size_px = clamp(geometricError/depth * depthMultiplier, 1, maxSize)
    // 对齐 Cesium 的 `getPointSizeFromAttenuation`（Cesium.js 157934）。
    // 为什么不用 gl_PointSize：WebGPU/WGSL 没有这个 builtin
    // （naga-31.0.1/src/front/wgsl/parse/conv.rs 的 builtin 表里没有）——
    // 只能把点展开成 quad 再在 NDC 里偏移（OSG 点精灵的思路）。
    if frame.point_params.x > 0.0 {
        let depth = max(distance(world.xyz, frame.eye.xyz), 1e-3);
        let size_px = clamp(
            frame.point_params.y / depth * frame.point_params.z,
            1.0,
            frame.point_params.x,
        );
        let ndc_per_px = vec2<f32>(
            2.0 / max(frame.viewport.x, 1.0),
            2.0 / max(frame.viewport.y, 1.0),
        );
        // 角坐标是 ±1（quad 的 4 个角）→ 乘 0.5 使 quad 的总宽度恰为
        // `size_px`（对齐 Cesium 的 `gl_PointSize` 语义：那个数就是像素尺寸）。
        out.clip = vec4<f32>(
            out.clip.x + in.uv.x * 0.5 * size_px * ndc_per_px.x * out.clip.w,
            out.clip.y + in.uv.y * 0.5 * size_px * ndc_per_px.y * out.clip.w,
            out.clip.z,
            out.clip.w,
        );
    }
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let n = normalize(in.normal);

    // **指向光源的向量** = -传播方向。
    //
    // `Light::Directional.direction` 定义的是「光往哪走」（太阳朝下照就
    // 是 y 为负）。Lambert 需要的是「从表面指向光源」，所以取反。
    // 搞反的症状：整个物体背面亮、正面黑。
    let to_light = normalize(-frame.sun_direction.xyz);
    let ndotl = max(dot(n, to_light), 0.0);

    // **环境光：常数项 + 微弱的方向变化**（对齐 Cesium 的做法）。
    //
    // # 为什么不用半球光
    //
    // 原本用 `hemi = 0.5 + 0.5 * n.y`，问题很严重：
    // **所有竖直面（n.y == 0）的 hemi 都是 0.5，环境光完全相同**。
    //
    // 实测：立方体转到「-X / -Y / -Z 三个背光面朝向相机」时，
    // -X 与 -Z 的亮度算出来都是 `(0.11, 0.115, 0.13)` —— **一模一样**。
    // 于是两个面之间的棱线完全消失，看起来像一个纯色多边形
    // （用户实测截图里那个"深褐色菱形"就是这个）。
    //
    // # Cesium 怎么做的
    //
    // `GlobeFS.glsl`：
    //
    // ```glsl
    // float diffuseIntensity = clamp(
    //     czm_getLambertDiffuse(czm_lightDirectionEC, normal) * 5.0 + 0.3,
    //     0.0, 1.0);
    // ```
    //
    // 背光面靠一个**常数 0.3** 兜底，不做方向性变化——简单但不会出现
    // 「两个面亮度相同」的退化。
    //
    // 这里折中：常数项为主（保证背光面有基础的区分度靠的是**漫反射在
    // 掠射角仍有残留**），再叠一点点天光方向。
    let up_light = 0.75 + 0.25 * n.y; // 竖直面 0.75，朝上 1.0，朝下 0.5
    let ambient = frame.ambient.rgb * up_light;

    // **补光（fill light）**：从主光的**反方向**来的弱光。
    //
    // # 为什么必须有
    //
    // 只靠主光时，所有背光面都没直射光，环境光的差异又只取决于 `n.y`
    // （竖直面全是同一个值）。实测：立方体转到「-X / -Y / -Z 朝相机」
    // 时，-X 与 -Z 的亮度完全相同，棱线消失，看起来像一块纯色板。
    //
    // 加一盏反方向弱光后，背光面之间也有了角度差：
    //
    //   dot(-X, fill) ≠ dot(-Z, fill)
    //
    // 这是 3D 渲染的标准做法（主光 + 补光 + 环境光三件套），不是补丁。
    //
    // 强度取主光的 50%：既能分开面，又不至于让背光面看着像受光面。
    // 方向取在主光的**反侧偏下** `(-0.63, -0.26, -0.73)`。
    //
    // 三个背光面的 fill 值实测（×0.5）：`-Z = 0.365`、`-X = 0.315`、
    // `-Y = 0.130`——各不相同且都不太暗，棱线能看出来。
    //
    // 强度取 0.5 而不是 0.22：0.22 时背光面整体偏黑（实测 #06 帧平均
    // 亮度只有 85），区分度也在 2 档以内，看起来仍然像一块板。
    //
    // 早先试过 `(0.7, 0.25, 0.6)`（与主光同向），三个面 fill 全是 0，
    // 等于没加——补光必须在主光的**反侧**。
    let fill_dir = normalize(vec3<f32>(-0.63, -0.26, -0.73));
    let fill = max(dot(n, fill_dir), 0.0) * 0.5;

    let diffuse_total = ndotl + fill;

    // **材质来自 uniform**，不再写死在着色器里。
    //
    // 对应 VSG 的 `materialValue`：材质是「状态」，由 StateGroup 挂在
    // 场景图上，遍历时推进 uniform。
    // **基础色 = 材质色 × 纹理色**。
    //
    // 对应 VSG 的采样路径：`vsg::DescriptorImage` 把纹理绑到片元的
    // `sampler2D`，材质里的 `diffuse` 与采样结果相乘。
    //
    // 用 `textureSampleLevel(.., 0.0)` 而**不是** `textureSample`：
    // 后者要靠屏幕空间导数算 LOD，不能出现在「提前 return 的分支」之后，
    // WebGPU 会直接判编译失败（原生 wgpu 却容忍）。这条坑本项目踩过。
    let texel = textureSampleLevel(base_tex, base_sampler, in.uv, 0.0);
    // 顶点色（RGBA，默认白色 → 不改变本色）也乘进来：
    // 这样点云可以用逐点颜色；普通模型（白色顶点色）不受影响。
    let base = frame.mat_diffuse.rgb * texel.rgb * in.color.rgb;
    let mat_ambient = frame.mat_ambient.rgb;
    let mat_specular = frame.mat_specular.rgb;
    // 自发光同样乘**顶点色**——**这是 unlit 材质下顶点色唯一能生效的路径**。
    //
    // 推导（`Material::unlit` 的字段值，见 `render-core/src/material.rs`）：
    //   ambient = 0, diffuse = 0, specular = 0, emissive = color
    // 于是：
    //   base = mat_diffuse * texel * vertex_color = 0
    //   direct = sun * diffuse_total → 0
    //   rim = base * ... → 0
    //   specular = mat_specular * ... → 0
    //   color = base * (ambient + direct) + specular + rim + emissive
    //         = 0 + 0 + 0 + emissive
    // 若不乘顶点色，`emissive = mat_emissive` → 所有点都是**同一个材质色**
    // （点云的逐点颜色丢失，实测点云测试「红色像素 0 个」）。
    // 乘顶点色后：unlit + 顶点色 → 真正的逐点颜色。
    // 对普通材质（emissive 多为 0）无影响。
    let emissive = frame.mat_emissive.rgb * in.color.rgb;
    let shininess = max(frame.mat_params.x, 1.0);

    // 直射光：颜色 × 强度 × 法线夹角。
    let direct = frame.sun_color.rgb * frame.sun_color.a * diffuse_total;

    // **边缘光**：只对受光面叠加，且乘 base color 而不是加到 RGB 上。
    //
    // 早先写成 `color = lit + vec3<f32>(rim)`：
    //   ① 背光面 lit≈0，加 0.25 后变成纯灰 (0.25,0.25,0.25)——
    //      本该是暗褐色阴影，实际是"灰"
    //   ② 标量加到三个通道 → 整体去饱和
    // 现在乘 base 并乘 ndotl，背光面不再被提亮。
    let view_dir = normalize(frame.eye.xyz - in.world_pos);
    let fresnel = pow(1.0 - max(dot(n, view_dir), 0.0), 3.0);
    let rim = base * fresnel * ndotl * 0.35;

    // **Blinn-Phong 高光**：半角向量与法线的夹角。
    //
    // 用 Blinn-Phong（half vector）而不是原始 Phong（反射向量）：
    // 前者在高光边缘更平滑，且少一次 reflect 计算。
    let half_vec = normalize(to_light + view_dir);
    let spec_amount = pow(max(dot(n, half_vec), 0.0), shininess) * ndotl;
    let specular = mat_specular * spec_amount;

    // 环境光乘材质的 ambient 反射色（不同材质对环境光的响应不同）。
    let color = base * (ambient * mat_ambient + direct) + specular + rim + emissive;

    // 输出材质的 alpha，不是写死 1.0。
    // 混合公式 src_alpha*src + (1-src_alpha)*dst 在源 alpha 恒为 1 时
    // 退化成 REPLACE，于是排序和混合都看不出区别。
    //
    // 取 diffuse.a 与 emissive.a 的较大者：Material::unlit 把颜色只放进
    // emissive（diffuse 全 0，照 VSG 做法），只看 diffuse.a 会让所有
    // 无光照材质变成全透明。Rust 侧 PhongMaterial::alpha() 用同样的规则。
    let out_alpha = max(frame.mat_diffuse.a, frame.mat_emissive.a);
    return vec4<f32>(color, out_alpha);
}
"#;

impl SceneRenderer {
    /// 创建渲染器。
    ///
    /// `color_format` 必须与 surface 的格式一致（否则管线创建失败）。
    ///
    /// `max_sample_count` 来自 `render_gpu::AdapterInfo::max_sample_count`
    /// （设备实际支持的最高值）。**不要传 4 了事**：Web / 低端 Android
    /// 上可能只有 1，写死会让纹理创建失败、整帧空白。
    /// `queue` 用来建那张 1×1 白色兜底纹理（`create_texture_with_data`
    /// 需要一个 queue）。渲染器本身用它，后续的纹理热更新也一样。
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        color_format: wgpu::TextureFormat,
        size: (u32, u32),
        max_sample_count: u32,
    ) -> Self {
        let our_format = render_wgpu::from_wgpu_format(color_format);
        // 想要 4x，但取设备支持的。
        let sample_count = Self::pick_sample_count(max_sample_count, 4);

        // 每帧 uniform 的绑定组布局（每个物体各建一份 bind group）。
        let frame_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("frame bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // **基础色纹理**。
                //
                // `visibility` 只给 `FRAGMENT`：VSG 的
                // `DescriptorSetLayoutBinding::stageFlags` 在这里就是
                // `VK_SHADER_STAGE_FRAGMENT_BIT`（见
                // `TransferTask.cpp` 里 `dstStageMask` 的注释与用法）。
                //
                // 给成 `NONE` 或漏掉 → 着色器读不到，**整幅黑且不报错**。
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("scene layout"),
            bind_group_layouts: &[Some(&frame_bgl)],
            immediate_size: 0,
        });

        // **管线的采样数必须与实际附件一致**。
        // 不一致时 wgpu 报 `Sample count mismatch`，整帧画不出东西。
        let pipeline = create_scene_pipeline(
            device,
            &layout,
            color_format,
            sample_count,
            RenderPipelineDesc {
                label: "scene",
                shader: SCENE_WGSL.to_string(),
                vs_entry: "vs_main".into(),
                fs_entry: "fs_main".into(),
                vertex_layout: RawVertex::layout(),
                // **所有场景管线都带实例布局**（binding 1）：非实例化几何
                // 绑一个「单位矩阵」的 1-实例 buffer，实例化几何绑自己的。
                instance_layout: Some(render_gpu::VertexLayout::instance_matrix()),
                color_format: our_format,
                depth: DepthState::reverse_z(),
                topology: PrimitiveTopology::TriangleList,
                cull: CullMode::Back,
            },
            // 不透明：直接覆盖（`BlendState::REPLACE`）。
            None,
        );

        // **透明管线**：alpha 混合，且**关掉深度写入**。
        //
        // 混合参数逐项照抄 VSG `ColorBlendState::configureAttachments(true)`
        // （`src/vsg/state/ColorBlendState.cpp`）：
        //
        // ```cpp
        // srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
        // dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        // colorBlendOp        = VK_BLEND_OP_ADD;
        // srcAlphaBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
        // dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;      // <- 注意：不是 ONE_MINUS_SRC_ALPHA
        // alphaBlendOp        = VK_BLEND_OP_ADD;
        // ```
        //
        // **alpha 通道用 `ZERO` 而不是 `ONE_MINUS_SRC_ALPHA`**：多个透明面
        // 叠加时 alpha 不累加（保持源 alpha），这是 VSG 的选择。wgpu 的
        // `PREMULTIPLIED_ALPHA_BLENDING` 里 alpha 用的是
        // `ONE_MINUS_SRC_ALPHA`，**两者不同**，不能直接拿来用。
        //
        // 关深度写入的原因：透明面之间不应该互相遮挡（先画远的、
        // 后画近的，靠混合累出正确结果）。深度**测试**保留——透明面
        // 仍要被不透明物体遮挡。
        // **关掉深度写入**：透明面之间不该互相遮挡。
        // 深度**测试**保留——透明面仍要被不透明物体挡住。
        let mut transparent_depth = DepthState::reverse_z();
        transparent_depth.write = false;
        let transparent_pipeline = create_scene_pipeline(
            device,
            &layout,
            color_format,
            sample_count,
            RenderPipelineDesc {
                label: "scene-transparent",
                shader: SCENE_WGSL.to_string(),
                vs_entry: "vs_main".into(),
                fs_entry: "fs_main".into(),
                vertex_layout: RawVertex::layout(),
                // **所有场景管线都带实例布局**（binding 1）：非实例化几何
                // 绑一个「单位矩阵」的 1-实例 buffer，实例化几何绑自己的。
                instance_layout: Some(render_gpu::VertexLayout::instance_matrix()),
                color_format: our_format,
                depth: transparent_depth,
                topology: PrimitiveTopology::TriangleList,
                cull: CullMode::Back,
            },
            Some(wgpu::BlendState {
                color: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::SrcAlpha,
                    dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                    operation: wgpu::BlendOperation::Add,
                },
                alpha: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::SrcAlpha,
                    dst_factor: wgpu::BlendFactor::Zero,
                    operation: wgpu::BlendOperation::Add,
                },
            }),
        );

        // **点云管线**（PointList）：点没有正反面 → 不剔除。
        let point_pipeline = create_scene_pipeline(
            device,
            &layout,
            color_format,
            sample_count,
            RenderPipelineDesc {
                label: "scene-point",
                shader: SCENE_WGSL.to_string(),
                vs_entry: "vs_main".into(),
                fs_entry: "fs_main".into(),
                vertex_layout: RawVertex::layout(),
                // **所有场景管线都带实例布局**（binding 1）：非实例化几何
                // 绑一个「单位矩阵」的 1-实例 buffer，实例化几何绑自己的。
                instance_layout: Some(render_gpu::VertexLayout::instance_matrix()),
                color_format: our_format,
                depth: DepthState::reverse_z(),
                // 点精灵 quad（4 顶点 2 三角形）——不再是 PointList
                // （WebGPU 的 WGSL 没有 gl_PointSize，见 `add_point_cloud`）。
                topology: PrimitiveTopology::TriangleList,
                cull: CullMode::None,
            },
            None,
        );

        let mut s = Self {
            color_format: our_format,
            depth: None,
            msaa_color: None,
            sample_count,
            size: (0, 0),
            pipeline,
            frame_bgl,
            uploaded_textures: std::collections::HashMap::new(),
            white_texture: create_white_texture(device, queue),
            uploaded: std::collections::HashMap::new(),
            bins: render_core::bins::default_bins(),
            commands: render_core::command::CommandList::new(),
            transparent_pipeline,
            point_pipeline,
            draw_calls: 0,
            triangles: 0,
        };
        s.resize(device, size);
        s
    }

    /// 选实际使用的采样数。
    ///
    /// # 只允许 1 或 4，不是「2 的幂都行」
    ///
    /// WebGPU 规范只保证 `Depth32Float` 支持 **1 和 4** 采样（实测错误：
    /// `Sample count 2 is not supported by format Depth32Float on this
    /// device. The WebGPU spec guarantees [1, 4] samples are supported`）。
    ///
    /// 2 和 8 需要 `TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES` 之类的
    /// 扩展能力。为了让三端行为一致，**统一只用 1 或 4**：
    ///
    /// - 设备支持 ≥ 4 → 4
    /// - 否则 → 1（宁可不抗锯齿，也不要创建失败导致整帧空白）
    pub fn pick_sample_count(supported: u32, want: u32) -> u32 {
        if want >= 4 && supported >= 4 { 4 } else { 1 }
    }

    /// 实际使用的采样数（1 = 未开抗锯齿）。
    pub fn sample_count(&self) -> u32 {
        self.sample_count
    }

    /// 尺寸变化时重建深度纹理与多重采样目标。
    ///
    /// # 三个附件的尺寸与采样数必须全部一致
    ///
    /// - 颜色附件（交换链，采样数 1）
    /// - **多重采样颜色纹理**（采样数 N）
    /// - 深度纹理（**采样数 N**，不是 1）
    ///
    /// 深度纹理的采样数写成 1 会报 `Sample count mismatch`——这个错误
    /// 在 render pass 开始时才出现，且**这一帧什么都画不出来**。
    pub fn resize(&mut self, device: &wgpu::Device, size: (u32, u32)) {
        let size = (size.0.max(1), size.1.max(1));
        if self.size == size && self.depth.is_some() {
            return;
        }
        self.size = size;
        let extent = wgpu::Extent3d {
            width: size.0,
            height: size.1,
            depth_or_array_layers: 1,
        };

        // 深度：采样数跟随颜色附件。
        let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("depth"),
            size: extent,
            mip_level_count: 1,
            sample_count: self.sample_count,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());
        self.depth = Some((depth_tex, view));

        // 多重采样颜色目标：只在 sample_count > 1 时需要。
        self.msaa_color = if self.sample_count > 1 {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("msaa color"),
                size: extent,
                mip_level_count: 1,
                sample_count: self.sample_count,
                dimension: wgpu::TextureDimension::D2,
                // 与交换链同格式：resolve 要求源与目标是同格式。
                format: render_wgpu::to_wgpu_format(self.color_format),
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let v = tex.create_view(&wgpu::TextureViewDescriptor::default());
            Some((tex, v))
        } else {
            None
        };
    }

    /// 上传（或复用）一个几何。
    ///
    /// 已经传过就直接复用——这是「每帧重建缓冲」与「缓存」的分界：
    /// 地球引擎里几何随瓦片进出，每帧重建会每秒几万个缓冲，必崩。
    fn ensure_uploaded(
        &mut self,
        device: &wgpu::Device,
        handle: Handle,
        geo: &render_core::Geometry,
    ) -> Option<&UploadedMesh> {
        if let std::collections::hash_map::Entry::Vacant(e) = self.uploaded.entry(handle) {
            let vbuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("vertices"),
                contents: bytemuck::cast_slice(&geo.vertices),
                usage: wgpu::BufferUsages::VERTEX,
            });
            let ibuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("indices"),
                contents: bytemuck::cast_slice(&geo.indices),
                usage: wgpu::BufferUsages::INDEX,
            });
            // **实例变换**（GPU instancing）：有 `instances` 就传 N 个矩阵；
            // 没有就传 1 个单位矩阵（管线声明了 instance layout，
            // 每次 draw 都得绑 slot 1）。
            let (inst_bytes, instance_count): (Vec<u8>, u32) = match &geo.instances {
                Some(list) if !list.is_empty() => {
                    (bytemuck::cast_slice(list).to_vec(), list.len() as u32)
                }
                _ => {
                    let identity: [[f32; 4]; 4] = glam::Mat4::IDENTITY.to_cols_array_2d();
                    (bytemuck::cast_slice(&[identity]).to_vec(), 1)
                }
            };
            let instance_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("instances"),
                contents: &inst_bytes,
                usage: wgpu::BufferUsages::VERTEX,
            });
            let frame_buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("object frame uniform"),
                size: std::mem::size_of::<FrameUniform>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            // 有贴图就用自己的，没有就用共享的白色兜底图。
            //
            // **必须绑定**：描述符集合里不能有空槽。白色相乘等于不变。
            let tex = geo
                .texture
                .and_then(|h| self.uploaded_textures.get(&h))
                .unwrap_or(&self.white_texture);
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("object frame bg"),
                layout: &self.frame_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: frame_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&tex.view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Sampler(&tex.sampler),
                    },
                ],
            });
            e.insert(UploadedMesh {
                vertex_buffer: vbuf,
                index_buffer: ibuf,
                index_count: geo.indices.len() as u32,
                instance_buffer,
                instance_count,
                frame_buffer,
                bind_group,
            });
        }
        self.uploaded.get(&handle)
    }

    /// 上传一张纹理（按句柄缓存，重复调用直接复用）。
    ///
    /// # 为什么要显式调用而不是在 `draw` 里自动上传
    ///
    /// 上传要 `queue.write_texture`，是**昂贵的**一次性动作（分配 GPU
    /// 内存 + 拷贝像素）。放在 `draw` 里意味着每帧都要检查一遍所有
    /// 几何的纹理——地球漫游时几何有几千个，每帧遍历一遍纯属浪费。
    ///
    /// 由调用方在「加载完瓦片 / 改完贴图」时调一次，之后 `draw`
    /// 只按句柄取。
    ///
    /// 对应 VSG 的 `TransferTask`：上传是**独立阶段**，不在录制遍历里。
    pub fn upload_texture(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        handle: Handle,
        meta: &render_core::TextureMeta,
    ) -> Result<(), crate::texture::TextureUploadError> {
        if self.uploaded_textures.contains_key(&handle) {
            return Ok(());
        }
        let tex = crate::texture::upload_texture(device, queue, meta)?;
        self.uploaded_textures.insert(handle, tex);
        Ok(())
    }

    /// 已缓存的纹理数（诊断用）。
    pub fn cached_textures(&self) -> usize {
        self.uploaded_textures.len()
    }

    /// 丢弃某个几何的 GPU 资源。
    pub fn forget(&mut self, handle: Handle) {
        self.uploaded.remove(&handle);
    }

    /// 已缓存的网格数。
    pub fn cached_meshes(&self) -> usize {
        self.uploaded.len()
    }

    /// 本帧生成/回放的命令列表（诊断用）。
    ///
    /// 只在 [`Self::draw`] 之后有效。用途：
    /// - 测试里断言「渲染器真的走了 `Command` 路径」，而不是绕过它
    ///   直接调 wgpu（阶段 A 一度就是「实现了但没用上」）
    /// - 排查「画了但看不见」时，先看命令数量对不对
    pub fn commands(&self) -> &[render_core::command::Command] {
        self.commands.commands()
    }

    /// 画一帧。
    ///
    /// `target` 是交换链给的纹理视图（平台相关，由 app 取得）。
    /// `queue` 用来更新 uniform。
    pub fn draw(&mut self, ctx: &mut FrameContext<'_>) {
        let FrameContext {
            device,
            queue,
            scene,
            resources,
            camera,
            target,
            encoder,
        } = ctx;
        let target = &**target;
        let encoder = &mut **encoder;
        self.draw_calls = 0;
        self.triangles = 0;

        let camera: &render_core::Camera = camera;
        // f64 矩阵降 f32：**这是有意的**。相机已经用 RTC（相对坐标）
        // 保证数值在 f32 安全范围内；世界坐标直接降 f32 会丢精度。
        let vp = camera.view_projection().as_mat4();

        // **遍历场景图收集光源**（对齐 VSG `RecordTraversal::apply(Light)`）。
        //
        // # 与旧做法的区别
        //
        // 旧版从 `resources.lights()`（资源池）里手动找第一盏平行光。
        // 现在灯是场景图节点：跟着节点走、受 `visible` 影响、方向经世界
        // 矩阵变换。这才是 VSG 的机制。
        let mut lights = scene.collect_lights();
        // 着色器里只有一盏平行光的槽位，截断到 1。
        lights.truncate(1, 0);
        let (sun_dir, sun_color) = match lights.first_directional() {
            Some(render_core::Light::Directional {
                direction,
                color,
                intensity,
            }) => (*direction, *color * *intensity),
            // 场景里没灯时用默认太阳，避免整片全黑。
            _ => {
                if let render_core::Light::Directional {
                    direction,
                    color,
                    intensity,
                } = render_core::Light::sun()
                {
                    (direction, color * intensity)
                } else {
                    unreachable!("Light::sun() 必然是 Directional")
                }
            }
        };
        // 环境光：从场景的 Ambient 灯取，没有就用默认值。
        let ambient = lights
            .ambient
            .as_ref()
            .map(|l| {
                let r = l.radiance();
                [r[0], r[1], r[2], 1.0]
            })
            .unwrap_or([0.16, 0.18, 0.22, 1.0]);

        // **带视锥剔除的遍历 + 填 bins**（对齐 VSG `RecordTraversal`）。
        //
        // VSG 的流程：
        //   遍历（顺手剔除） → `addToBin` 塞进桶 → 桶内排序 → 按桶号录制
        //
        // 为什么分桶而不是全局排一次：
        // - 不透明顺序不影响正确性（深度测试处理），排序是纯开销
        // - **透明必须从远到近**，否则 alpha 混合结果错
        // - 不透明必须先于透明画
        // **带状态栈的遍历**：`StateGroup` 里设的材质会被子树继承。
        //
        // 对齐 VSG `RecordTraversal::apply(const StateGroup&)`：
        // `state->push → traverse → state->pop`。
        //
        // 闭包同时回答两件事（因为 `Scene` 拿不到 `Resources`）：
        // - 几何自带材质（`Geometry::material`）
        // - `StateGroup` 的状态命令列表
        let visible = scene.visible_geometries_with_state(camera, |h| {
            let own = resources.geometry(h).map(|g| g.material);
            (own, resources.state_group(h).map(|v| v.as_slice()))
        });
        self.bins.clear();
        let eye = camera.eye;
        // `(线性下标 -> (几何句柄, 材质))`。Bin 里存下标当 payload，
        // 排序后按下标取回——避免 Bin 依赖 PhongMaterial 这种上层类型。
        let mut payload: Vec<(Handle, render_core::PhongMaterial)> =
            Vec::with_capacity(visible.len());

        for (node_h, geo_handle, world, inherited_material) in &visible {
            let Some(geo) = resources.geometry(*geo_handle) else {
                continue;
            };
            if self.ensure_uploaded(device, *geo_handle, geo).is_none() {
                continue;
            }
            // **材质解析**（对齐 VSG 的优先级）：
            //
            // 1. 遍历给出的 `inherited_material`——它已经是
            //    「几何自带材质，否则状态栈顶」的结果
            // 2. 都没有 → VSG 默认材质（diffuse 0.9）
            //
            // # 与 VSG 的差异
            //
            // VSG 的 `Geometry` 可以**不带** `Pipeline`，完全靠状态栈；
            // 本项目的 `Geometry::material` 是必填的 `Handle`，表达不了
            // 「无材质」。所以这里的 `inherited_material` 实际总是
            // 「几何自带」，`StateGroup` 只在几何没有材质句柄时才生效。
            //
            // 要在不破坏现有 API 的前提下支持完全继承，得把
            // `Geometry::material` 改成 `Option<Handle>`——那是更大的改动，
            // 留到确实需要时再做。
            // **`to_phong()` 而不是 `as_phong()`**：
            // `as_phong()` 对 `Material::Pbr` 返回 `None`，会让 glTF 的
            // 材质**静默退化成默认灰白**（`unwrap_or_default`）。
            //
            // glTF 2.0 的材质全是 PBR（`pbrMetallicRoughness`），
            // 没有 Phong 这种「传统光照」。VSG 的做法是切到独立的
            // PBR 着色器（`vsgXchange/src/gltf/Builder.cpp:478`），
            // 我们只有 Phong 管线，所以先做**近似映射**——见
            // `Material::to_phong` 的注释（明确写了是近似、不是等价）。
            let mat = inherited_material
                .and_then(|h| resources.material(h))
                .map(|m| m.to_phong())
                .unwrap_or_default();

            // **深度 = 相机到物体中心的距离**。
            //
            // VSG 用 `state->modelviewMatrixStack.top()` 变换后的 `-z`
            // （见 `Bin::add`）。对单个物体，欧氏距离与 `-z` 的排序结果
            // 一致；对球面分布的场景（地球瓦片）欧氏距离更稳。
            let center = world.w_axis.truncate();
            let depth = (center - eye).length();

            // 透明判据：`alpha() < 1`（`diffuse.a` 与 `emissive.a` 取大）。
            //
            // 不能用 `mat.diffuse[3]`：`Material::unlit` 的 diffuse 全 0
            // （颜色只在 emissive），会被误判成透明。
            let bin_no = if mat.alpha() < 1.0 {
                render_core::bins::BIN_TRANSPARENT
            } else {
                render_core::bins::BIN_OPAQUE
            };

            let slot = payload.len() as u64;
            payload.push((*geo_handle, mat));
            self.bins
                .get_mut(bin_no)
                .expect("default_bins 里应有这两个桶")
                .add_with_payload(world.as_mat4().to_cols_array_2d(), depth, *node_h, slot);
        }

        // **按桶号升序、桶内已排好序**，按桶分组成多个绘制批次。
        //
        // 每个桶对应一条管线：
        // - `BIN_OPAQUE`     → 不透明管线（REPLACE，写深度）
        // - `BIN_TRANSPARENT`→ 透明管线（alpha 混合，不写深度）
        //
        // 分成「批次」而不是一个扁平列表，是因为不同桶要用不同管线，
        // 中途要 `set_pipeline` 切一次。
        let mut batches: Vec<DrawBatch> = Vec::with_capacity(self.bins.len());
        for bin in self.bins.iter_mut() {
            let is_transparent = bin.bin_number == render_core::bins::BIN_TRANSPARENT;
            // 该桶里可能既有三角形又有**点云**（PointList）——按
            // 几何的 `topology` 分流到不同批次：
            // 三角形的走 Opaque/Transparent，点云走 Point。
            let mut tri_items = Vec::with_capacity(bin.len());
            let mut point_items = Vec::new();
            for (matrix, _node, slot) in bin.sort() {
                let Some((h, mat)) = payload.get(slot as usize) else {
                    continue;
                };
                // 查几何的 topology：点云（pnts）是 PointList。
                // 点云（pnts）现在是**点精灵 quad**（TriangleList + point_size），
                // 不再是 PointList —— 按 `point_size.is_some()` 判别。
                let is_point = resources
                    .geometry(*h)
                    .map(|g| g.point_size.is_some())
                    .unwrap_or(false);
                if is_point {
                    point_items.push((*h, matrix, *mat));
                } else {
                    tri_items.push((*h, matrix, *mat));
                }
            }
            if !tri_items.is_empty() {
                let kind = if is_transparent {
                    PipelineKind::Transparent
                } else {
                    PipelineKind::Opaque
                };
                batches.push((kind, tri_items));
            }
            if !point_items.is_empty() {
                batches.push((PipelineKind::Point, point_items));
            }
        }

        let Some((_, depth_view)) = &self.depth else {
            log::error!("深度纹理未创建，跳过本帧");
            return;
        };

        // # MSAA 的附件关系
        //
        // ```text
        // 无 MSAA：  view ────────────────────────→ 交换链
        // 有 MSAA：  msaa_view ──resolve──→ view ──→ 交换链
        // ```
        //
        // 有 MSAA 时 `view` 变成 **resolve 目标**，不再是绘制目标。
        // 两处细节：
        //
        // 1. `resolve_target` 写了就**一定会被写**，与 `ops` 无关
        // 2. MSAA 纹理是临时的，`store: Discard` 省带宽（内容已被 resolve 掉）
        let (color_view, resolve_view, store) = match &self.msaa_color {
            Some((_, msaa_view)) => (msaa_view, Some(target), wgpu::StoreOp::Discard),
            None => (target, None, wgpu::StoreOp::Store),
        };

        // **在 pass 开始之前**把每个物体的 uniform 写好。
        //
        // 在 pass 记录期间调 `queue.write_buffer` 是不行的：写入会被推迟
        // 到 submit 之前，所有 draw 都读到最后一次写入的值。
        for (_kind, items) in &batches {
            for (handle, model, mat) in items {
                if let Some(mesh) = self.uploaded.get(handle) {
                    let uniform = FrameUniform {
                        mvp: (vp * glam::Mat4::from_cols_array_2d(model)).to_cols_array_2d(),
                        model: *model,
                        eye: [
                            camera.eye.x as f32,
                            camera.eye.y as f32,
                            camera.eye.z as f32,
                            1.0,
                        ],
                        sun_direction: [sun_dir[0], sun_dir[1], sun_dir[2], 0.0],
                        sun_color: [sun_color.x, sun_color.y, sun_color.z, sun_color.w],
                        ambient,
                        mat_ambient: mat.ambient,
                        mat_diffuse: mat.diffuse,
                        mat_specular: mat.specular,
                        mat_emissive: mat.emissive,
                        mat_params: [mat.shininess, mat.alpha_mask, mat.alpha_mask_cutoff, 0.0],
                        // 点云的点大小参数（对齐 Cesium 的 attenuation）：
                        // x = max_size, y = geometric_error, z = depthMultiplier
                        //   (= viewport height / (2·tan(fov/2))，Cesium 的
                        //    `context.drawingBufferHeight / frustum.sseDenominator`)
                        point_params: {
                            let ps = resources.geometry(*handle).and_then(|g| g.point_size);
                            let depth_mul = camera.viewport.1 as f32
                                / (2.0 * (camera.fov_y as f32 * 0.5).tan());
                            match ps {
                                Some(ps) => [ps.max_size, ps.geometric_error, depth_mul, 0.0],
                                None => [0.0, 0.0, 0.0, 0.0],
                            }
                        },
                        viewport: [camera.viewport.0 as f32, camera.viewport.1 as f32, 0.0, 0.0],
                    };
                    queue.write_buffer(&mesh.frame_buffer, 0, bytemuck::bytes_of(&uniform));
                }
            }
        }

        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("scene pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: color_view,
                resolve_target: resolve_view,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: 0.02,
                        g: 0.03,
                        b: 0.05,
                        a: 1.0,
                    }),
                    store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth_view,
                depth_ops: Some(wgpu::Operations {
                    // **Reverse-Z：清成 0.0**（最远）。
                    load: wgpu::LoadOp::Clear(0.0),
                    store: wgpu::StoreOp::Discard,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            // wgpu 31 新增：多视图渲染的 mask（VR/分屏用）。不用就 None。
            multiview_mask: None,
        });

        // **收集命令**（对齐 VSG 的 `CommandBuffer` 录制流程）。
        //
        // VSG 的帧流程是两段式的：
        //
        // ```text
        // 遍历 → 填 bins + 生成 Command 列表
        //      → 按 bin 顺序逐条 record 到 Vulkan command buffer
        //      → submit
        // ```
        //
        // 早先这个渲染器是「遍历 → 直接调 wgpu」一体的，`Command` 抽象
        // （阶段 A）虽然实现了、单测也过了，但**完全没被用上**——等于
        // 只是"贴了标签"。现在拆成两段。
        //
        // # 为什么值得拆
        //
        // - 命令列表可以**先记录后回放**（VSG 靠这个做多线程录制）
        // - `Command::is_draw()` / `CommandList::triangles()` 能直接给出统计，
        //   不必在录制过程中额外累加
        // - 将来接 `Commands` 节点（`vsg::Commands`）时不用再改渲染器
        self.commands.clear();
        for (kind, items) in &batches {
            // 管线用句柄索引区分：0 = 不透明，1 = 透明，2 = 点云。
            let pipeline_idx = match kind {
                PipelineKind::Opaque => 0,
                PipelineKind::Transparent => 1,
                PipelineKind::Point => 2,
            };
            self.commands
                .push(render_core::command::Command::BindPipeline(
                    Handle::from_index_generation(pipeline_idx, 0),
                ));
            for (handle, _, _) in items {
                if self.uploaded.contains_key(handle) {
                    // `Command` 里的句柄就是 `Handle`（VSG 存裸指针，
                    // 我们存索引+世代）。
                    self.commands
                        .push(render_core::command::Command::BindDescriptorSet {
                            slot: 0,
                            set: *handle,
                        });
                    self.commands
                        .push(render_core::command::Command::BindVertexBuffer(*handle));
                    self.commands
                        .push(render_core::command::Command::BindIndexBuffer(*handle));
                    let (index_count, instances) = self
                        .uploaded
                        .get(handle)
                        .map(|m| (m.index_count, m.instance_count))
                        .unwrap_or((0, 1));
                    self.commands
                        .push(render_core::command::Command::DrawIndexed {
                            index_count,
                            first_index: 0,
                            base_vertex: 0,
                            instances,
                        });
                }
            }
        }

        // **回放命令**：`Command` → 具体的 wgpu 调用。
        //
        // VSG 里这一步是 `command->record(*commandBuffer)`；这里由渲染器
        // 解释执行——因为我们的 `Command` 是纯数据，没有虚函数。
        for cmd in self.commands.commands() {
            match cmd {
                render_core::command::Command::BindPipeline(which) => {
                    pass.set_pipeline(match which.index() {
                        1 => &self.transparent_pipeline,
                        2 => &self.point_pipeline,
                        _ => &self.pipeline,
                    });
                }
                render_core::command::Command::BindDescriptorSet { set, .. } => {
                    if let Some(mesh) = self.uploaded.get(set) {
                        pass.set_bind_group(0, &mesh.bind_group, &[]);
                    }
                }
                render_core::command::Command::BindVertexBuffer(handle) => {
                    if let Some(mesh) = self.uploaded.get(handle) {
                        pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
                        // **实例 buffer（slot 1）**：管线声明了 instance layout，
                        // 每次 draw 都要绑（非实例化几何绑的是「1 个单位矩阵」）。
                        pass.set_vertex_buffer(1, mesh.instance_buffer.slice(..));
                    }
                }
                render_core::command::Command::BindIndexBuffer(handle) => {
                    if let Some(mesh) = self.uploaded.get(handle) {
                        pass.set_index_buffer(
                            mesh.index_buffer.slice(..),
                            wgpu::IndexFormat::Uint32,
                        );
                    }
                }
                render_core::command::Command::DrawIndexed {
                    index_count,
                    instances,
                    ..
                } => {
                    pass.draw_indexed(0..*index_count, 0, 0..*instances);
                }
                _ => {}
            }
        }

        // 统计直接来自命令列表——不在录制过程中累加，避免两处口径不一致。
        self.draw_calls = self.commands.draw_calls() as u32;
        self.triangles = self.commands.triangles() as u32;
    }
}

/// 绘制批次的管线种类。
///
/// 原先用 `bool`（是否透明）区分两种管线；点云（`PointList`）是第三种，
/// 所以改成枚举。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PipelineKind {
    /// 不透明三角形（REPLACE，写深度）。
    Opaque,
    /// 透明三角形（alpha 混合，不写深度）。
    Transparent,
    /// 点云（`PointList`，不剔除）。
    Point,
}

/// 一个绘制批次：`(管线种类, 该桶里排好序的绘制项)`。
///
/// 按管线种类分组是因为不同种类要用**不同的管线**，录制时要中途
/// `set_pipeline`。
type DrawBatch = (
    PipelineKind,
    Vec<(Handle, [[f32; 4]; 4], render_core::PhongMaterial)>,
);

/// 用我们的描述结构创建 wgpu 管线。
///
/// 与 `render-wgpu::WgpuGpu::create_render_pipeline` 逻辑相同，但这里直接
/// 用 `wgpu::Device`（因为 renderer 需要绑定组布局，而 trait 的接口还没有
/// 暴露绑定组——那是下一步的事）。
fn create_scene_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    color_format: wgpu::TextureFormat,
    sample_count: u32,
    desc: RenderPipelineDesc,
    blend: Option<wgpu::BlendState>,
) -> wgpu::RenderPipeline {
    // **必须包 error scope**。管线创建失败时错误只走 error scope，
    // 返回值是个「无效管线」，症状是「画面全黑且不报错」（v1 实测）。
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);

    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(desc.label),
        source: wgpu::ShaderSource::Wgsl(desc.shader.as_str().into()),
    });

    let attrs: Vec<wgpu::VertexAttribute> = desc
        .vertex_layout
        .attributes
        .iter()
        .map(|a| wgpu::VertexAttribute {
            offset: a.offset,
            shader_location: a.location,
            format: render_wgpu::to_wgpu_vertex_format(a.format),
        })
        .collect();
    let vb_layout = wgpu::VertexBufferLayout {
        array_stride: desc.vertex_layout.stride,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &attrs,
    };
    // 实例布局（可选）：第二个 vertex buffer（binding 1，instance 步进）。
    let inst_layout = desc.instance_layout.as_ref();
    let inst_attrs: Vec<wgpu::VertexAttribute> = inst_layout
        .map(|l| {
            l.attributes
                .iter()
                .map(|a| wgpu::VertexAttribute {
                    offset: a.offset,
                    shader_location: a.location,
                    format: render_wgpu::to_wgpu_vertex_format(a.format),
                })
                .collect()
        })
        .unwrap_or_default();
    let inst_vb_layout = inst_layout.map(|l| wgpu::VertexBufferLayout {
        array_stride: l.stride,
        step_mode: match l.step_mode {
            render_gpu::VertexStepMode::Vertex => wgpu::VertexStepMode::Vertex,
            render_gpu::VertexStepMode::Instance => wgpu::VertexStepMode::Instance,
        },
        attributes: &inst_attrs,
    });
    let mut vb_layouts: Vec<Option<wgpu::VertexBufferLayout>> = vec![Some(vb_layout)];
    if let Some(il) = inst_vb_layout {
        vb_layouts.push(Some(il));
    }

    let (front_face, cull) = render_wgpu::to_wgpu_cull(desc.cull);
    let depth = if desc.depth.enabled {
        Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(desc.depth.write),
            depth_compare: Some(render_wgpu::to_wgpu_compare(desc.depth.compare)),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        })
    } else {
        None
    };

    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(desc.label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some(&desc.vs_entry),
            buffers: &vb_layouts,
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: Some(&desc.fs_entry),
            targets: &[Some(wgpu::ColorTargetState {
                format: color_format,
                blend: Some(blend.unwrap_or(wgpu::BlendState::REPLACE)),
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: render_wgpu::to_wgpu_topology(desc.topology),
            front_face,
            cull_mode: cull,
            ..Default::default()
        },
        depth_stencil: depth,
        // **采样数必须与颜色/深度附件的采样数一致**。
        // 不一致时报 `Sample count mismatch`，整帧画不出东西。
        multisample: wgpu::MultisampleState {
            count: sample_count,
            mask: !0,
            alpha_to_coverage_enabled: false,
        },
        multiview_mask: None,
        cache: None,
    });

    // **`pop()` 立即生效，future 不必 await。**
    //
    // # 这里修掉一个 Web 必崩的 bug
    //
    // 早先写的是 `pollster::block_on(scope.pop())`。`pollster::block_on`
    // 阻塞等待用的是 `Condvar::wait`，而 **wasm 是单线程**——
    // `std::sys::sync::condvar::no_threads::Condvar::wait` 会直接
    // `panic!("condvar wait not supported")`。
    //
    // 实测 Web 端报：
    //
    // ```text
    // RuntimeError: unreachable
    //   at <pollster::Signal>::wait
    //   at <std::sys::sync::condvar::no_threads::Condvar>::wait
    // ```
    //
    // 而且**整帧没画**（渲染器构造就崩了），看起来像「Web 端渲染坏了」。
    //
    // # 为什么可以不等
    //
    // wgpu 31 的 `ErrorScopeGuard::pop()` 文档：
    //
    // > The pop takes effect immediately; the future does not need to be
    // > awaited before doing work that is outside of this error scope.
    //
    // 也就是说 `pop()` 一调用作用域就关了，future 只是「取结果」的通道。
    // 丢弃它 → 错误不会静默丢失，它会走 `device.on_uncaptured_error`
    // 回调（Web 上由 app 装成 `console.error`）。真正的「创建失败要
    // 立刻知道」场合另有 `create_render_pipeline_checked`（async）。
    //
    // **不能用 `cfg(target_arch)` 分叉**——准则 6：核心 crate 不得出现
    // 平台条件编译，否则 Web/原生迟早各长一套。
    drop(scope.pop());
    pipeline
}

/// 造一张 1×1 的白色纹理，供没有贴图的物体兜底使用。
///
/// # 为什么必须有
///
/// Vulkan / WebGPU 的描述符集合里**每个槽都必须绑一个有效资源**，
/// 不能「这个物体没纹理就不绑」。所以要么给每个无纹理物体单独造一张
/// 白图（浪费），要么共享一张（这里）。
///
/// 白色 × 材质色 = 材质色，等于不改变外观。
///
/// # 为什么不用 `queue.write_texture`
///
/// `SceneRenderer::new` 的签名里没有 `queue`，而且加参数会波及
/// 三端所有调用点。`create_texture_with_data` 在创建时就带数据，
/// 不需要 queue。
fn create_white_texture(device: &wgpu::Device, queue: &wgpu::Queue) -> crate::texture::GpuTexture {
    use wgpu::util::DeviceExt as _;
    let meta = render_core::TextureMeta {
        width: 1,
        height: 1,
        // 兜底图是**颜色**，用 sRGB 格式与真实贴图保持一致——
        // 格式不同会导致管线在切物体时状态变化更多。
        format: render_gpu::TextureFormat::Rgba8UnormSrgb,
        data: vec![255, 255, 255, 255],
        sampler: render_core::TextureSampler::for_imagery_tile(),
    };
    let texture = device.create_texture_with_data(
        queue,
        &wgpu::TextureDescriptor {
            label: Some("white fallback"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        },
        wgpu::util::TextureDataOrder::LayerMajor,
        &meta.data,
    );
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("white fallback sampler"),
        address_mode_u: wgpu::AddressMode::ClampToEdge,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });
    crate::texture::GpuTexture {
        view,
        sampler,
        size: (1, 1),
    }
}

/// 渲染统计。
#[derive(Debug, Clone, Copy, Default)]
pub struct SceneRendererStats {
    /// 绘制调用数。
    pub draw_calls: u32,
    /// 三角形数。
    pub triangles: u32,
}
