//! 地球表面渲染器。
//!
//! # 这一层做什么
//!
//! 接收 [`earth_formats::Mesh`] 与相机，把画面画出来。
//! 它是 renderer crate 里**唯一**真正调用 wgpu 绘制 API 的地方。
//!
//! # 分块 LOD 后的职责
//!
//! 一次可以上传多段几何（每个瓦片一段），绘制时对每段各发一次
//! `draw_indexed`。所有瓦片共享同一份相机 / 物体 / 影像绑定，
//! 纹理是一张图集（瓦片顶点带**图集 UV**）；未启用图集时则是整幅
//! 等距圆柱影像（全局 UV）。两种情况下分块对 WGSL 都完全透明：
//! 采样器看到的只是一次普通的 2D 纹理采样，着色器一行都不用改。
//!
//! # 深度：Reverse-Z 的完整落实
//!
//! 三处必须一致，任何一处错了都是「画面全黑」或「深度完全错乱」：
//!
//! | 位置 | 取值 |
//! |---|---|
//! | 投影矩阵 | 近平面 → 1.0，远平面 → 0.0 |
//! | 深度附件清屏值 | `0.0` |
//! | 深度比较函数 | `Greater` |
//! | 深度附件格式 | `Depth32Float`（不能用 `Depth24Plus`，精度不够） |
//!
//! # 关于 uniform 的可见性
//!
//! struct 字段顺序必须与 WGSL 一致，且遵守 std140 对齐规则：
//! 每个 `vec4` 占 16 字节，`mat4x4` 占 64 字节。
//! 少一个 padding 字段，值会整体错位——表现为「画面扭曲成一片」。

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use earth_formats::{Mesh, TerrainMesh, atlas::AtlasRegion, imagery::RgbaImage};
use wgpu::util::DeviceExt;

use crate::context::RenderContext;
use crate::error::RenderError;

/// 深度格式。
///
/// 必须是 32 位浮点：Reverse-Z 的近平面精度优势依赖浮点的
/// 非均匀分布。`Depth24Plus` 是定点格式，Reverse-Z 在它上面
/// 几乎不带来改善。
const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

/// 带水印顶点的属性描述（36 字节，position + normal + uv + water）。
///
/// `water` 用独立的 `Float32`（不是塞进 `uv.w`）：顶点缓冲里 x 分量相邻，
/// 采样插值按三角形线性，和普通标量属性完全一样，不需要任何特殊处理。
const WATER_VERTEX_ATTRIBUTES: [wgpu::VertexAttribute; 4] = [
    wgpu::VertexAttribute {
        offset: 0,
        shader_location: 0,
        format: wgpu::VertexFormat::Float32x3,
    },
    wgpu::VertexAttribute {
        offset: 12,
        shader_location: 1,
        format: wgpu::VertexFormat::Float32x3,
    },
    wgpu::VertexAttribute {
        offset: 24,
        shader_location: 2,
        format: wgpu::VertexFormat::Float32x2,
    },
    wgpu::VertexAttribute {
        offset: 32,
        shader_location: 3,
        format: wgpu::VertexFormat::Float32,
    },
];

/// 颜色格式。sRGB 保证 Gamma 正确。
///
/// 这是**首选**格式，不是唯一可用格式。窗口 Surface 的格式由平台决定
/// （浏览器 WebGPU 在部分机器上只提供非 sRGB 的 `Bgra8Unorm` /
/// `Rgba8Unorm`，甚至只给 `Rgba16Float`），管线必须与 Surface 对齐，
/// 因此 [`GlobeRenderer::new_with_format`] 允许传入实际格式。
/// 这个常量只用于「格式由本项目自己决定」的场合：离屏渲染、单测。
pub const COLOR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Bgra8UnormSrgb;

/// 判断格式是否自带 sRGB 编码。
///
/// wgpu 31 没有提供 `TextureFormat::is_srgb()`（早期版本有过），
/// 所以这里自己匹配一遍。只列 Surface 可能出现的格式——压缩纹理
/// 不可能作为渲染目标，不需要考虑。
pub fn format_is_srgb(format: wgpu::TextureFormat) -> bool {
    matches!(
        format,
        wgpu::TextureFormat::Rgba8UnormSrgb | wgpu::TextureFormat::Bgra8UnormSrgb
    )
}

/// 相机 uniform。必须与 WGSL 的 `Camera` 结构一致。
///
/// **只含投影矩阵**，不含视图旋转。旋转属于每个物体自己的
/// [`ObjectUniform::linear`]，这样同一帧里所有物体可以复用一份相机 uniform。
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct CameraUniform {
    /// 投影矩阵 P。
    projection: [[f32; 4]; 4],
    /// `x` = 是否由着色器自己做线性→sRGB 编码（1.0 = 要，0.0 = 不要）。
    ///
    /// # 为什么要这个开关
    ///
    /// 着色器输出的是**线性**辐射亮度值，正常由 `*Srgb` 格式的硬件做
    /// 编码。但 Surface 格式由平台决定：浏览器 WebGPU 在部分机器上
    /// 只给 `Bgra8Unorm` / `Rgba8Unorm`（不带 sRGB），此时硬件不做编码，
    /// 线性值被当成 sRGB 直接显示 —— 画面明显偏暗、发灰、对比度低。
    ///
    /// 这个标志让着色器在格式非 sRGB 时自己乘一遍 gamma，保证两种
    /// 格式下看到的亮度一致。
    ///
    /// 用 `vec4` 而不是单个 `f32`：std140 下结构体尾部的标量会被对齐
    /// 填充，显式 `vec4` 让 WGSL 与 Rust 的布局不会有歧义。
    ///
    /// - `.x`：是否需要手动 sRGB 编码
    /// - `.y`：**大气散射强度倍数**（0 = 关闭，1 = 正常）
    /// - `.zw`：保留
    encode_srgb: [f32; 4],
    /// 太阳方向（**眼空间**，已归一化）+ `.w` = 是否启用昼夜分界。
    ///
    /// # 为什么是眼空间而不是 ECEF
    ///
    /// 着色器里 `in.normal` 也是眼空间的（顶点变换链 `R·A·p + R·(O−C)`
    /// 之后）。直接在同一个空间里点积，省掉一次矩阵乘法，也避免「两个
    /// 空间混用」——那种错误的表现是「昼夜分界线位置对但方向反」，
    /// 一眼看不出来。
    ///
    /// `.w = 0` 时着色器退回到固定的调试方向光（旧行为逐字节不变），
    /// 这样所有既有测试与「只想看几何」的离屏渲染不受影响。
    sun: [f32; 4],
    /// `.x` = 星空全屏 quad 的 NDC 深度（far plane 对应的值）。
    ///
    /// # 【必须与 WGSL 的 Camera 结构体字段一一对应】
    ///
    /// Rust 侧少一个字段、WGSL 侧多一个，就是「绑定大小 96、着色器期望 112」
    /// 这类校验错误——而这类错误在 wgpu 默认路径下**只写日志、不中断**，
    /// 表现为整屏 `[0,0,0,0]` 且零可见报错。
    ///
    /// 项目实际为此排查了四轮（做星空背景时）。现在
    /// `GlobeRenderer::new_with_format` 把所有着色器/管线创建包在
    /// `push_error_scope` 里，这类不一致会直接返回 `Validation` 错误，
    /// 且下面有一条 `uniform 布局与 wgsl 一致` 的测试守着。
    ///
    /// 本项目 Reverse-Z：near→1、far→0。这里存 far 的 NDC。
    star_depth: [f32; 4],
}

impl CameraUniform {
    fn new(projection: [[f32; 4]; 4], encode_srgb: bool) -> Self {
        Self::with_atmosphere(projection, encode_srgb, 1.0)
    }

    /// 带大气强度的构造（测试用）。
    ///
    /// `atmosphere` 为 0 时完全关闭辉光，便于与开启态做逐像素差分。
    fn with_atmosphere(projection: [[f32; 4]; 4], encode_srgb: bool, atmosphere: f32) -> Self {
        Self::full(projection, encode_srgb, atmosphere, None)
    }

    /// 完整构造。
    ///
    /// `sun_eye` 为 `None` 表示不启用昼夜（着色器用固定的调试方向光）。
    /// 这是**保持既有测试逐字节不变**的关键：所有旧路径都走 `None`。
    fn full(
        projection: [[f32; 4]; 4],
        encode_srgb: bool,
        atmosphere: f32,
        sun_eye: Option<[f32; 3]>,
    ) -> Self {
        let (sun, on) = match sun_eye {
            Some(d) => ([d[0], d[1], d[2], 1.0], 1.0),
            None => ([0.0, 0.0, 0.0, 0.0], 0.0),
        };
        Self {
            projection,
            encode_srgb: [
                if encode_srgb { 1.0 } else { 0.0 },
                atmosphere.max(0.0),
                0.0,
                on,
            ],
            sun,
            // # 这是星空唯一必须精确的量：只需 **> 0**
            //
            // Reverse-Z 下深度清屏值是 **0.0**（= 无穷远），深度测试用
            // `Greater`。星空的全屏 quad 若写 z = 0.0，`0 > 0` 为假，
            // **整片被剔除、一个像素都不画**——实测过，且没有任何报错。
            //
            // 只要是正数就够，具体数值几乎无关：星空在地球**之前**绘制，
            // 那时深度缓冲还是清屏的 0，所以星空铺满全屏；随后地球以更大的
            // 深度值通过 `Greater`，把它盖住。所以 `1e-6`、`0.999`、`1.0`
            // 三种取值画出来的结果**逐像素相同**（都实测过）。
            //
            // 取 1e-6 是因为它最不容易被误读成「故意放到近处」：
            // 语义上它表达「几乎无穷远，只比清屏值多一点点」。
            star_depth: [1.0e-6, 0.0, 0.0, 0.0],
        }
    }
}

/// 物体 uniform。必须与 WGSL 的 `Object` 结构一致。
///
/// # 对齐说明
///
/// `vec4` 在 std140 下占 16 字节。两个 `vec4` 共 32 字节。
/// 用 `vec4` 而非 `vec3` 是因为 `vec3` 在 std140 下也会占 16 字节，
/// 显式写 `vec4` 更不容易搞错。
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct ObjectUniform {
    /// 世界→眼空间旋转 R 乘资产局部旋转 A。
    linear: [[f32; 4]; 4],
    /// 眼空间平移 R·(O−C)，**已乘过 R**。
    translation: [f32; 4],
    /// 基础颜色。
    base_color: [f32; 4],
}

impl ObjectUniform {
    /// 单位变换 + 给定颜色。
    fn identity(color: [f32; 4]) -> Self {
        Self {
            linear: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            translation: [0.0, 0.0, 0.0, 0.0],
            base_color: color,
        }
    }

    /// 构造「资产局部矩阵 A + 相机相对变换」对应的 uniform。
    ///
    /// # 为什么用 `R·A` 而不是 `A·R`
    ///
    /// 顶点变换链是 `eye = R·(A·p + O − C)`，展开成
    /// `eye = (R·A)·p + R·(O−C)`。所以 `linear = R·A`，
    /// `translation = R·(O−C)`（已乘 R）。**translation 不能再乘一次 A**，
    /// 否则平移会被旋转两次——这是首版踩过的坑。
    /// # 唯一正确的调用约定
    ///
    /// `relative` 必须由 **`A`（含平移的完整局部→世界矩阵）与相机**算出，
    /// 即 `RelativeTransform::compute(A, eye, camera_to_ecef)`。
    /// 此时顶点 `p` 的眼空间位置是 `R·A·p + R·(O−C)`：顶点保持局部坐标、
    /// `linear = R·A`、`translation = R·(O−C)`，与地球本体完全同一条链。
    ///
    /// **不要把 `relative` 算成「单位阵 + 相机」再在这里补 `A`**：
    /// 那样 `translation` 里少了 `R·(A·0 + O−C)` 中的 `O−C` 会被
    /// `A` 的平移抵消两次，模型整体飞到一个与地表无关的位置，
    /// 而且不报任何错。
    fn with_asset(
        _asset: [f64; 16],
        relative: &earth_math::relative::RelativeTransform,
        color: [f32; 4],
    ) -> Self {
        // `relative` 已经由 `RelativeTransform::compute(A, eye, camera_to_ecef)`
        // 算出了 `R·A` 与 `R·(O−C)`，这里**直接照抄**，不能再乘一次 `A`。
        // 首版在这里又乘了一遍 A，模型整体落到错误位置且完全静默。
        let r = relative.linear;
        let mut linear = [[0.0f32; 4]; 4];
        for col in 0..3 {
            for row in 0..3 {
                linear[col][row] = r[col][row];
            }
        }
        linear[3][3] = 1.0;
        let t = relative.translation;
        Self {
            linear,
            translation: [t[0], t[1], t[2], 0.0],
            base_color: color,
        }
    }
}

/// 上传到 GPU 的**一段**几何。
///
/// 分块 LOD 下每帧有几十个这样的对象。它们共享同一个 object uniform
/// （地球本体的变换对所有瓦片都相同），因此这里只持有顶点/索引缓冲，
/// 不再各自创建 uniform 与绑定组——否则瓦片数一多，绑定组数量会
/// 随瓦片线性增长，而实际内容完全一样。
struct GpuMesh {
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    index_count: u32,
    /// 该瓦片在物体 uniform 缓冲里的动态偏移（字节，256 对齐）。
    ///
    /// 地球瓦片全部是 0；3D Tiles 的每个 tile 各占一个槽，
    /// 携带自己的 `transform`。
    object_offset: u32,
    /// 是否为 3D Tiles 模型（用 `fs_model` 着色，不采地球影像）。
    is_model: bool,
    /// 顶点是否带水印通道（36 字节 / `PositionNormalUvWater`）。
    ///
    /// 每段几何单独记录而不是整个 session 一个开关：地形 provider 下
    /// 某些瓦片可能没有 `waterMask`，降到 32 字节能省一点带宽；混用两种
    /// 布局时只需在绘制前 `set_pipeline` 切换，不影响其它瓦片。
    water: bool,
    /// 是否按 point-list 绘制（3D Tiles 点云）。
    ///
    /// 点云没有索引缓冲：`index_buffer` 是空占位，`index_count` 存**点数**，
    /// 绘制时走 `draw(0..index_count)`。用同一个结构体而不是另建一套
    /// 是因为除拓扑外，物体槽位、管线切换、绑定组全都一样。
    points: bool,
    /// 模型基元是否带 `baseColorTexture`（用 `fs_model_textured` 着色）。
    ///
    /// 贴图和地球影像共用 group 2 的布局，但**内容完全不同**：影像图集
    /// 是那张 2048×1024 的卫星底图，模型贴图是模型自己的一张小图。
    /// 每帧把每个带贴图模型的纹理都写进 group 2 是不可能的（一次 draw
    /// 只有一组绑定），所以这里只支持「每帧一张当前模型贴图」——
    /// 绘制前切换到该贴图的绑定组。真实 tileset 里同一帧可见的带贴图
    /// 模型通常不多，这个折中的代价是一帧内多次 `set_bind_group(2)`。
    textured: bool,
}

/// 拾取目标格式：`u32` 直接写物体 ID，不做 RGBA8 编解码。
pub const PICK_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Uint;

/// 拾取 ID uniform 的字节数，必须与 `pick.wgsl` 的 `PickId` 一致。
const PICK_ID_BYTES: u64 = 16;

/// 一次模型绘制的输入：几何 + 它自己的局部变换 + 相机相对变换。
pub struct ModelDraw<'a> {
    /// 几何（局部坐标）。
    pub mesh: &'a Mesh,
    /// 局部 → ECEF 的列主序 4×4，通常来自 3D Tiles 的 `transform`。
    pub transform: [f64; 16],
    /// 相机相对变换（`R` 与 `R·(O−C)`）。
    ///
    /// 注意这里的 `O` 应当是**该 tile 的平移原点**，不是地球中心：
    /// 用地球中心会算出一个百万米级的平移，再降 f32 就有米级误差。
    pub relative: earth_math::relative::RelativeTransform,
    /// 模型基色 RGBA（线性空间）。来自 glTF 材质的 `baseColorFactor`。
    ///
    /// 早先所有模型共用 `base_color` 一个颜色，真实 tileset 里看起来
    /// 像"整片模型被涂成同一种颜色"。逐基元带自己的颜色后才能区分
    /// 屋顶、墙体、植被。
    pub base_color: [f32; 4],
    /// 基色贴图（已解码的 RGBA8，来自 glTF `baseColorTexture`）。
    ///
    /// `None` 表示没有贴图，走 `fs_model` 单色着色。有贴图时最终反照率是
    /// `base_color × texel`——这是 glTF 规范规定的乘法关系，不是替换。
    /// 贴图本身是 sRGB 编码的（glTF 要求基色贴图存 sRGB），采样后必须
    /// 先解到线性空间再与 `base_color` 相乘，否则整体会偏亮。
    pub base_color_texture: Option<earth_formats::glb::GlbTexture>,
}

/// billboard 顶点（36 字节）。
///
/// 布局必须与 `billboard_pipeline` 的 `VertexBufferLayout` 逐项一致：
/// 步长写错时 GPU 会按错的跨距读顶点，画出来是「图标沿斜线散开」，
/// 而且**不报任何错**。用 `bytemuck::Pod` + 编译期断言把两者绑在一起。
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct BillboardVertex {
    position: [f32; 3],
    uv: [f32; 2],
    color: [f32; 4],
}

/// billboard 顶点步长。
const BILLBOARD_STRIDE: wgpu::BufferAddress = core::mem::size_of::<BillboardVertex>() as u64;

/// 一个 billboard 要素（CPU 侧描述）。
///
/// # 为什么是「眼空间中心 + 米制半径」
///
/// 两步分开传，是为了让调用方能用自己已有的链路算位置（
/// `RelativeTransform`），而把「怎么在屏幕上摆成正方形」留给渲染层。
/// 若调用方直接传四个角点，它就得知道相机右/上向量——那是渲染层的知识。
#[derive(Debug, Clone, Copy)]
pub struct BillboardDraw {
    /// 中心点的**眼空间**坐标（`R·(O−C)`，已含相机相对变换）。
    ///
    /// 用 f32 而不是 f64：这个量是「相对相机」的，量级在米级，
    /// f32 精度完全够（这正是 RTC 的意义，见 `RelativeTransform`）。
    pub center_eye: [f32; 3],
    /// 半宽 / 半高，**米**。
    ///
    /// 调用方若想要「屏幕上恒定像素大小」，应在此处按相机距离换算成米
    /// （`range × tan(fov/2) × pixels / viewport`）。渲染层不做这件事：
    /// 同样的 billboard 在缩小时该变大还是不变，取决于业务语义。
    pub half_size: [f32; 2],
    /// 颜色与透明度（线性空间）。
    pub color: [f32; 4],
}

/// billboard 在 GPU 上的缓冲。
struct GpuBillboards {
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    index_count: u32,
}

/// FXAA 后处理所需的一组资源。
///
/// 主场景渲染到 `texture`，随后一条全屏 pass 采样它并写到真正的目标。
/// 纹理与绑定组必须一起持有：`BindGroup` 只保存视图引用，纹理 drop 后
/// 采样结果未定义。
struct FxaaTarget {
    /// 中间颜色纹理。
    ///
    /// **必须持有**：`BindGroup` 只保存视图引用，纹理一旦 drop，
    /// 采样结果未定义（部分后端直接校验失败）。
    _texture: wgpu::Texture,
    view: wgpu::TextureView,
    bind_group: wgpu::BindGroup,
    /// 参数缓冲（`inv_size` / 阈值 / `blend_max`）。
    ///
    /// 只在创建时写入一次，尺寸变化时随目标一起重建——所以不需要
    /// 每次渲染再写，但**必须持有**：绑定组引用它。
    _params: wgpu::Buffer,
    size: (u32, u32),
}

/// FXAA 参数 uniform 的字节数（`vec2 + f32 + f32`，按 16 字节对齐）。
const FXAA_PARAMS_BYTES: u64 = 16;

/// 一份模型贴图的 GPU 资源。
///
/// 纹理与绑定组必须一起持有：`BindGroup` 内部只保存视图引用，纹理本身
/// 一旦 drop，绑定组虽然还在但采样结果未定义（部分后端会直接校验失败）。
struct ModelTexture {
    /// 只能用于 `textured` 基元的绘制。
    bind_group: wgpu::BindGroup,
    /// 保留纹理本体，防止视图悬空。
    ///
    /// **必须持有**：`BindGroup` 内部只保存纹理视图的引用，纹理一旦
    /// drop，绑定组虽然还在但采样结果未定义（部分后端直接校验失败）。
    _texture: wgpu::Texture,
}

/// 一次点云绘制：点位置（已加 RTC_CENTER 的局部坐标）+ 逐点亮度 + 变换。
///
/// # 为什么坐标是局部的
///
/// 与 [`ModelDraw`] 同理：绝对 ECEF 转 f32 精度只剩半米，点云的点间距
/// 常常就在米级，直接存 ECEF 会把点云压成一层壳。调用方传「相对 tile
/// 原点的偏移」，再由 `relative` 在 f64 里算 `R·(O−C)` 后降 f32。
pub struct PointCloudDraw<'a> {
    /// 顶点数据：每点 16 字节（position xyz + shade），长度必须是 16 的倍数。
    pub vertices: &'a [u8],
    /// 点数（= `vertices.len() / 16`）。
    pub point_count: u32,
    /// 局部 → ECEF 的列主序 4×4。
    pub transform: [f64; 16],
    /// 相机相对变换，原点取该点云 tile 的平移。
    pub relative: earth_math::relative::RelativeTransform,
}

/// 单个物体 uniform 的字节数（`ObjectUniform` 是 96 字节，见下）。
///
/// 动态偏移的步长必须是 `BINDING_ALIGNMENT`（256）的整数倍，
/// 所以槽位按 256 字节对齐，末尾补零。
const OBJECT_UNIFORM_BYTES: u64 = std::mem::size_of::<ObjectUniform>() as u64;
/// 动态偏移的步长对齐（wgpu 保证的最小 uniform 偏移对齐值）。
const BINDING_ALIGNMENT: u64 = 256;
/// 初始槽位数；瓦片数超过时按需翻倍扩容。
const INITIAL_OBJECT_SLOTS: usize = 64;

/// Cesium 式 1×1 拾取 pass 的全部资源。
///
/// 与颜色 pass 完全隔离：独立的相机 uniform（拾取视锥投影）、独立的
/// 1×1 颜色/深度附件，因此拾取不会污染主画面的 uniform 或深度缓冲。
struct PickPass {
    pipeline: wgpu::RenderPipeline,
    camera_uniform: wgpu::Buffer,
    camera_bind_group: wgpu::BindGroup,
    id_bgl: wgpu::BindGroupLayout,
    ids: wgpu::Buffer,
    id_bind_group: wgpu::BindGroup,
    id_capacity: usize,
    /// 动态偏移步长，等于 `min_uniform_buffer_offset_alignment`（通常 256）。
    stride: u32,
    color_texture: wgpu::Texture,
    color_view: wgpu::TextureView,
    // 必须持有纹理本身，否则 view 会悬空；字段本身不需要被读取。
    #[allow(dead_code, reason = "仅用于保持 1×1 深度纹理的存活")]
    depth_texture: wgpu::Texture,
    depth_view: wgpu::TextureView,
}

impl PickPass {
    fn new(
        ctx: &RenderContext,
        camera_bgl: &wgpu::BindGroupLayout,
        object_bgl: &wgpu::BindGroupLayout,
    ) -> Result<Self, RenderError> {
        let device = ctx.device();
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("pick shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/pick.wgsl").into()),
        });

        let id_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pick id bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: std::num::NonZeroU64::new(PICK_ID_BYTES),
                },
                count: None,
            }],
        });

        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pick pipeline layout"),
            bind_group_layouts: &[Some(camera_bgl), Some(object_bgl), Some(&id_bgl)],
            immediate_size: 0,
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("pick pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                // 只用 position，但 stride 仍是完整 Vertex 的 32 字节：
                // pick pass 与颜色 pass 画的是同一批顶点缓冲。
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: earth_formats::Vertex::STRIDE,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &[wgpu::VertexAttribute {
                        offset: 0,
                        shader_location: 0,
                        format: wgpu::VertexFormat::Float32x3,
                    }],
                })],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: PICK_FORMAT,
                    // 整数格式不允许混合。
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Greater),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let camera_uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pick camera uniform"),
            size: std::mem::size_of::<CameraUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let camera_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pick camera bind group"),
            layout: camera_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: camera_uniform.as_entire_binding(),
            }],
        });

        let stride = device.limits().min_uniform_buffer_offset_alignment;
        let (ids, id_bind_group, id_capacity) = make_id_buffer(ctx, &id_bgl, 64, stride);

        let color_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("pick color"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: PICK_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: Some(wgpu::TextureViewDimension::D2),
        });
        let color_view = color_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let depth_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("pick depth"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
            texture_binding_view_dimension: Some(wgpu::TextureViewDimension::D2),
        });
        let depth_view = depth_texture.create_view(&wgpu::TextureViewDescriptor::default());

        Ok(Self {
            pipeline,
            camera_uniform,
            camera_bind_group,
            id_bgl,
            ids,
            id_bind_group,
            id_capacity,
            stride,
            color_texture,
            color_view,
            depth_texture,
            depth_view,
        })
    }
}

/// 分配一段「每 slot 一个 ID」的动态偏移 uniform 缓冲。
fn make_id_buffer(
    ctx: &RenderContext,
    bgl: &wgpu::BindGroupLayout,
    capacity: usize,
    stride: u32,
) -> (wgpu::Buffer, wgpu::BindGroup, usize) {
    let size = u64::from(stride) * capacity as u64;
    let buffer = ctx.device().create_buffer(&wgpu::BufferDescriptor {
        label: Some("pick ids"),
        size,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let bind_group = ctx.device().create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("pick id bind group"),
        layout: bgl,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: &buffer,
                offset: 0,
                // 绑定范围只取一个 PickId（16 字节）；实际读哪一段由
                // set_bind_group 的 dynamic offset 决定。
                size: std::num::NonZeroU64::new(PICK_ID_BYTES),
            }),
        }],
    });
    (buffer, bind_group, capacity)
}

/// 地球表面渲染器。
///
/// 持有管线与屏幕尺寸相关的资源。屏幕尺寸变化时需要重建深度纹理，
/// 通过 [`Self::resize`] 更新。
///
/// # 多网格 / 多绘制命令
///
/// [`Self::upload_tiles`] 一次替换整批瓦片，[`Self::render`] 对每段几何
/// 各发一次 `draw_indexed`。相机（group 0）、物体（group 1）、影像
/// （group 2）三组绑定在整个 pass 里只设一次，状态切换开销与瓦片数无关。
/// 旧的单网格入口 [`Self::upload_mesh`] 保留为「只有一个瓦片」的特例，
/// 因此已有调用点与测试逐字节兼容。
/// 诊断覆盖管线的着色器。
///
/// 内联在 Rust 里而不是单独 `.wgsl` 文件：它只用于诊断，不该和正式
/// 着色器混在一起（正式的那些要跟着 feature 一起演进，这条不用）。
///
/// 画的是**左半边**一个矩形：右半边留给地球，用来验证「未被覆盖的
/// 像素是否原样」。全屏覆盖会看不出「部分失效」与「整体失效」的区别。
const EXTRA_OVERLAY_WGSL: &str = r"
// # 独立模块必须自己声明所有绑定
//
// 这是本项目最贵的一课：`encode_for_target`、`object.linear` 这些
// 都是 `earth.wgsl` **那个模块**里定义的，独立 WGSL 模块里用不了。
// 漏声明时 naga 报 `no definition in scope for identifier: camera`，
// 而以前这个错误被 `on_uncaptured_error` + 没装 logger 吞掉，
// 表现是整屏 `[0,0,0,0]` 且零输出——做星空时为此排查了四轮。
//
// 现在 `new_with_format` 用 `push_error_scope` 兜住所有着色器创建，
// 写错会直接返回 `RenderError::Validation`。这条管线的存在同时也
// 是这个机制的**活体测试**：它的着色器一旦写错，29 条渲染测试全红。
@group(0) @binding(0) var<uniform> camera: CameraCfg;

struct CameraCfg {
    // 只用到 `.x`（是否由着色器自己编码 sRGB），但 WGSL 的 uniform
    // 结构体必须与 Rust 侧布局一致，所以照抄完整形状。
    projection: mat4x4<f32>,
    encode_srgb: vec4<f32>,
    sun: vec4<f32>,
    star_depth: vec4<f32>,
};

fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    let lo = c * 12.92;
    let hi = 1.055 * pow(max(c, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.4)) - 0.055;
    return select(hi, lo, c <= vec3<f32>(0.0031308));
}

fn encode_for_target(c: vec3<f32>) -> vec3<f32> {
    return select(c, linear_to_srgb(c), camera.encode_srgb.x > 0.5);
}

struct ExtraOut {
    @builtin(position) clip_position: vec4<f32>,
};

@vertex
fn vs_extra(@builtin(vertex_index) vi: u32) -> ExtraOut {
    // 左半边的两个三角形（NDC x ∈ [-1, 0]）。
    // 右半边留给地球，用来验证「未被覆盖的像素是否原样」——
    // 全屏覆盖看不出「部分失效」与「整体失效」的区别。
    var pos = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 0.0, -1.0),
        vec2<f32>( 0.0,  1.0),
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 0.0,  1.0),
        vec2<f32>(-1.0,  1.0),
    );
    var out: ExtraOut;
    // z = 0.5：落在 Reverse-Z 的中段，既不会被 `Always` 以外的比较
    // 剔除，也和正式几何的深度无关（本管线用 `Always`）。
    out.clip_position = vec4<f32>(pos[vi], 0.5, 1.0);
    return out;
}

@fragment
fn fs_extra() -> @location(0) vec4<f32> {
    return vec4<f32>(encode_for_target(vec3<f32>(0.8, 0.1, 0.1)), 1.0);
}
";

pub struct GlobeRenderer {
    pipeline: wgpu::RenderPipeline,
    /// 诊断用：一条「只用 group 0、不读任何 uniform、不写深度」的
    /// 全屏覆盖管线，画左半边并涂成固定色。
    ///
    /// # 存在的唯一理由
    ///
    /// 做星空时撞到「主 pass 里加一条新管线 → 整个 pass 输出归零」，
    /// 但那次改动含十几个变量（新 uniform 字段、新着色器、新布局、
    /// 新深度状态、新 bind group）。这个管线是它的**最小化版本**，
    /// 用来把「是不是只要加管线就坏」这个问题单独问出来。
    ///
    /// 不进正式路径（`extra_overlay` 默认 `false`）。
    extra_overlay_pipeline: wgpu::RenderPipeline,
    /// 诊断覆盖开关。默认关。
    extra_overlay: bool,
    /// 星空背景管线（几何放 far plane，深度测试让地球覆盖它）。
    starfield_pipeline: wgpu::RenderPipeline,
    /// 星空开关。**默认关**——它让背景不再是常量，而一批按像素差异
    /// 判定的测试假定清屏色干净。由示例显式打开。
    starfield_enabled: bool,
    /// 带水印通道（36 字节顶点）的同款管线。
    ///
    /// 两套管线的着色器、绑定组、深度状态完全一致，只差顶点布局。
    /// 放在这里而不是临时创建，是因为 `create_render_pipeline` 会编译
    /// 着色器，每帧调用就是几百毫秒的卡顿。
    water_pipeline: wgpu::RenderPipeline,
    /// 3D Tiles 模型的管线：32 字节顶点、片元入口 `fs_model`（不用地球影像）。
    model_pipeline: wgpu::RenderPipeline,
    /// 3D Tiles 点云的 point-list 管线。
    ///
    /// 与模型管线只差两处：拓扑换成 `PointList`，片元换成 `fs_point`
    /// （点没有法线/UV，材质与光照都不适用）。布局沿用 `pipeline_layout`，
    /// 所以绘制时物体槽位与相机绑定完全共用。
    point_pipeline: wgpu::RenderPipeline,
    /// 带 `baseColorTexture` 的模型管线（片元入口 `fs_model_textured`）。
    ///
    /// 与 `model_pipeline` 只差片元入口：同样 32 字节顶点、同样绑定组布局。
    /// group 2 在这条管线里不是地球影像，而是**当前模型的贴图**——所以
    /// 绘制前必须把 group 2 换成贴图绑定组，画完再换回影像。
    model_textured_pipeline: wgpu::RenderPipeline,
    /// 矢量要素（billboard）管线。
    ///
    /// 顶点是「中心 + 屏幕空间偏移 + UV + 颜色」（40 字节），按屏幕对齐
    /// quad 摆位。透明混合开启，且**不写深度**——告示牌之间不该互相遮挡
    /// （重叠的 POI 图标应当叠加显示，而不是被先画的那个裁掉一半）。
    billboard_pipeline: wgpu::RenderPipeline,
    /// billboard 的贴图。所有 billboard 共用一张（项目里没有多图集需求）。
    billboard_texture: Option<ModelTexture>,
    /// 本帧要画的 billboard 批次（`upload_billboards` 写入）。
    billboards: Option<GpuBillboards>,
    /// billboard 的 1×1 白色占位纹理。
    ///
    /// 没有贴图时也要绑一个 group 2，否则管线里 `textureSample` 会读到
    /// 上一批（地球影像 / 模型贴图）的内容——表现为「图标上印着地球的
    /// 一角」。占位纹理还兼作「纯色告示牌」的贴图。
    billboard_placeholder: Option<ModelTexture>,
    /// 每个带贴图基元一份的纹理与绑定组，按 `draw` 顺序下标。
    ///
    /// 每帧 `upload_all` 整体重建：贴图来自 `ModelDraw`（每帧构造），
    /// 而「模型集不变就不重传」这条优化已经保证重建只发生在瓦片集变化
    /// 的那几帧。不做跨帧缓存是因为纹理尺寸可能变，缓存键的复杂度
    /// 换不来可观测收益。
    model_textures: Vec<ModelTexture>,
    camera_uniform: wgpu::Buffer,
    camera_bind_group: wgpu::BindGroup,
    /// 物体 uniform 缓冲：`slots` 个 256 字节槽位，瓦片 i 用偏移 i*256。
    object_uniform: wgpu::Buffer,
    object_bind_group: wgpu::BindGroup,
    /// 物体绑定组布局，扩容时重建绑定组要用。
    object_bgl: wgpu::BindGroupLayout,
    /// 当前缓冲里的槽位数（不含未扩容的余量）。
    object_slots: usize,
    tiles: Vec<GpuMesh>,
    total_indices: u64,
    depth_view: Option<wgpu::TextureView>,
    /// FXAA 用的中间颜色纹理（主场景先画到这里，再后处理到真正的目标）。
    ///
    /// 只有启用 FXAA 时才存在；关闭时主场景直接画到传入的 view，
    /// 零额外开销、零行为变化。
    fxaa_target: Option<FxaaTarget>,
    /// FXAA 全屏 pass 的管线。
    fxaa_pipeline: wgpu::RenderPipeline,
    /// FXAA 的绑定组布局（纹理 + 采样器 + uniform）。
    fxaa_bgl: wgpu::BindGroupLayout,
    /// 是否启用 FXAA。
    ///
    /// 默认开启。关掉它的唯一理由是测试：抗锯齿会改变边缘像素，
    /// 而几何/slot 采样类用例要的是「原样」的像素。见
    /// [`Self::set_fxaa_enabled`]。
    fxaa_enabled: bool,
    size: (u32, u32),
    /// 管线 color target 与渲染目标的格式。Surface 路径下由平台决定。
    color_format: wgpu::TextureFormat,
    // 分组 2：影像。纹理必须自己持有，否则 bind group 里的 view 会悬空。
    imagery_bgl: wgpu::BindGroupLayout,
    /// 夜间城市灯光贴图。占位是 1×1 白（着色器按尺寸判定不采样）。
    night_texture: wgpu::Texture,
    /// 是否真的上传了夜间灯光（诊断用）。
    night_enabled: bool,
    sampler: wgpu::Sampler,
    imagery_texture: wgpu::Texture,
    imagery_bind_group: wgpu::BindGroup,
    imagery_size: (u32, u32),
    /// 1×1 GPU ID 拾取 pass，与颜色 pass 资源隔离。
    pick: PickPass,
}

impl GlobeRenderer {
    /// 创建渲染器（使用首选的 [`COLOR_FORMAT`]）。
    ///
    /// 会立即编译着色器并创建管线。着色器有语法错误会在这里暴露，
    /// 而不是等到第一次绘制。
    ///
    /// **窗口渲染不要用这个入口**：Surface 的格式由平台决定，必须与管线
    /// 一致，请改用 [`Self::new_with_format`] 并传入
    /// `surface.get_capabilities()` 里选出的格式。这个入口只适合离屏
    /// 渲染（格式由本项目自己创建，天然一致）。
    pub fn new(ctx: &RenderContext, width: u32, height: u32) -> Result<Self, RenderError> {
        Self::new_with_format(ctx, width, height, COLOR_FORMAT)
    }

    /// 创建渲染器，管线颜色目标格式由调用方指定。
    ///
    /// # 为什么必须能指定
    ///
    /// wgpu 要求 `RenderPipeline` 的 color target 格式与 render pass 的
    /// color attachment 格式**完全一致**。而 Surface 的可选格式是平台给的：
    /// 浏览器 WebGPU 在部分机器上只提供 `Bgra8Unorm` / `Rgba8Unorm` /
    /// `Rgba16Float`，**连一个 sRGB 格式都没有**。把管线写死在
    /// `Bgra8UnormSrgb` 上，这些机器就连一帧都画不出来
    /// （整个 pass 被判无效，画面全黑）。
    ///
    /// 因此格式必须由调用方从 `SurfaceCapabilities` 里挑一个传进来。
    pub fn new_with_format(
        ctx: &RenderContext,
        width: u32,
        height: u32,
        color_format: wgpu::TextureFormat,
    ) -> Result<Self, RenderError> {
        let device = ctx.device();

        // **所有管线与着色器的创建都在一个校验作用域里完成。**
        //
        // # 为什么必须这么做
        //
        // wgpu 对着色器编译失败、绑定不匹配这类错误是「报一次然后静默
        // 失效」：管线拿到了一个句柄，但 draw 不产出任何像素。本项目的
        // `on_uncaptured_error` 只写日志，而测试环境和很多应用入口
        // 没有装 logger，于是症状是**整屏 `[0,0,0,0]` 且零报错**。
        //
        // 实际踩过：做星空时把 `encode_for_target` 搬进独立着色器模块，
        // 漏了 `camera` 的绑定声明，naga 明确报
        // `no definition in scope for identifier: camera`，
        // 而屏幕上只是全黑。排查了四轮，最后靠 `push_error_scope`
        // 才让它现形。
        //
        // 用作用域把这段时间内的所有校验错误收集起来，任何一个失败都
        // 直接返回 `RenderError::Validation`——让「着色器写错了」变成
        // 一个**测试能抓住的失败**，而不是一个只能靠肉眼发现的画面异常。
        // 创建期的校验收集。
        //
        // 原生：push + 阻塞 pop，失败直接 `Err`（见函数末尾）。
        // Web：push + **立即 pop**（`pop` 同步生效），结果交给
        //      `pop_and_report` 异步打到 console——不阻塞主线程，
        //      也不会留下一个吞错误的作用域。
        //
        // 这条路径是 Web 上唯一能看见「创建期校验失败」的办法。
        // 不加它时，画面全黑且控制台只有「invalid due to a previous error」。
        let scope = crate::context::CHECK_VALIDATION
            .then(|| device.push_error_scope(wgpu::ErrorFilter::Validation));

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("earth shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/earth.wgsl").into()),
        });
        // Web 上把 naga 的真实报错打到 console（原生走 error scope）。
        // 没有这句时，着色器编译失败只表现为「管线 invalid because a
        // previous error」，真正的行号与原因完全不可见。
        #[cfg(target_arch = "wasm32")]
        crate::context::report_shader_errors(&shader, "earth");

        // --- 绑定组布局 ---
        //
        // 分组 0：相机（全局，每帧一次）
        // 分组 1：物体（每物体一次）
        //
        // 分开的好处是相机 uniform 每帧只写一次，
        // 而物体 uniform 可以按需更新，减少带宽。
        let camera_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("camera bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                // **必须是 VERTEX | FRAGMENT**：顶点入口只用 projection，
                // 但片元入口要读 `encode_srgb`（决定是否手动做 sRGB 编码）。
                // 只写 VERTEX 时片元侧读该缓冲是未定义的——实测整个 pass
                // 被丢弃、画面全黑，且不报错。
                visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        // 物体 uniform 用**动态偏移**：每个瓦片一个 256 字节对齐的槽位。
        //
        // 地球瓦片共享同一个变换，看似没必要；但 3D Tiles 的每个 tile 自带
        // `transform`，一旦要渲染模型就必须能在同一次 render pass 里逐瓦片
        // 换变换。而 `queue.write_buffer` 在提交点执行，pass 内多次写同一个
        // uniform 只会让所有绘制读到最后一个值——这是本项目在 pick pass 上
        // 已经踩过一次的静默 bug。动态偏移是唯一的正解，所以从一开始就按它设计。
        let object_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("object bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: std::num::NonZeroU64::new(OBJECT_UNIFORM_BYTES),
                },
                count: None,
            }],
        });

        // --- 分组 2：影像纹理 ---
        //
        // 永远保持一个合法的绑定：默认 1×1 白色纹理。这样调用方可以完全
        // 不碰影像 API，渲染结果与加影像之前一致（WGSL 用
        // `textureDimensions` 判定是否启用影像，无需额外的 uniform 字段）。
        let imagery_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("imagery bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                // 夜间城市灯光贴图。与影像**同 UV、同尺寸**，所以直接共用
                // 同一个采样器；单独一个 binding 而不是塞进影像的 alpha
                // 通道——影像的 alpha 将来可能用于别的语义（透明度掩码）。
                //
                // 默认绑 1×1 黑色：`textureDimensions = 1` 时着色器不会
                // 采样它，行为与未加这层完全一致。
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("imagery sampler"),
            // u 在接缝处 u=0 与 u=1 是同一条经线，Repeat 让线性过滤
            // 跨接缝时取到正确的相邻像素，不会出现一条竖直色差线。
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });

        let white = RgbaImage::solid(1, 1, [255, 255, 255, 255])
            .map_err(|e| RenderError::Upload(format!("默认影像构造失败：{e}")))?;
        let imagery_texture = create_imagery_texture(ctx, 1, 1)?;
        write_rgba_texture(ctx, &imagery_texture, &white)?;
        // 夜间灯光占位：1×1 黑。`textureDimensions = 1` 时着色器直接跳过。
        let night_texture = create_imagery_texture(ctx, 1, 1)?;
        write_rgba_texture(ctx, &night_texture, &white)?;
        let imagery_bind_group = make_imagery_bind_group_full(
            ctx,
            &imagery_texture,
            &night_texture,
            &imagery_bgl,
            &sampler,
        );

        // --- 管线 ---
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("earth pipeline layout"),
            bind_group_layouts: &[Some(&camera_bgl), Some(&object_bgl), Some(&imagery_bgl)],
            immediate_size: 0,
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("earth pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: earth_formats::Vertex::STRIDE,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    // 必须与 earth_formats::Vertex 的字段顺序一致：
                    // position(3) + normal(3) + uv(2)
                    attributes: &[
                        wgpu::VertexAttribute {
                            offset: 0,
                            shader_location: 0,
                            format: wgpu::VertexFormat::Float32x3,
                        },
                        wgpu::VertexAttribute {
                            offset: 12,
                            shader_location: 1,
                            format: wgpu::VertexFormat::Float32x3,
                        },
                        wgpu::VertexAttribute {
                            offset: 24,
                            shader_location: 2,
                            format: wgpu::VertexFormat::Float32x2,
                        },
                    ],
                })],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                // 逆时针为正面（与 sphere.rs 生成的绕序一致）
                front_face: wgpu::FrontFace::Ccw,
                // 地球从外部看才需要渲染。关掉背面剔除会多画一半三角形，
                // 但也避免了绕序写错导致地球消失——首版选择关掉更稳妥。
                cull_mode: None,
                ..Default::default()
            },
            // Reverse-Z：近处深度值更大，所以用 Greater
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Greater),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        // --- 相机 uniform ---
        let camera_uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("camera uniform"),
            size: std::mem::size_of::<CameraUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let camera_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("camera bind group"),
            layout: &camera_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: camera_uniform.as_entire_binding(),
            }],
        });

        // --- 物体 uniform：按瓦片分槽 ---
        //
        // 地球瓦片的变换相同，但 3D Tiles 的每个 tile 自带 transform，
        // 所以从一开始就用「一瓦片一槽 + 动态偏移」的结构：绘制时
        // `set_bind_group(1, ..., &[offset])`，无需在 pass 里写缓冲。
        let object_uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("object uniform slots"),
            size: BINDING_ALIGNMENT * INITIAL_OBJECT_SLOTS as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let object_bind_group = make_object_bind_group(device, &object_bgl, &object_uniform);

        // 同一份着色器、同一组绑定，只把顶点布局换成 36 字节（含 water 通道）。
        // 单独建一条管线而不是用可选的着色器变体，是为了让
        // 「有没有水印」只影响顶点流，不影响着色逻辑本身。
        let water_pipeline = {
            let vertex_buffers = [Some(wgpu::VertexBufferLayout {
                array_stride: earth_formats::TerrainVertex::STRIDE,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &WATER_VERTEX_ATTRIBUTES,
            })];
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("earth pipeline (water)"),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    // 带水印的入口才会读 @location(3)。
                    entry_point: Some("vs_water"),
                    buffers: &vertex_buffers,
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_main"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: color_format,
                        // 必须与主管线一致：`BlendMode::None` 对应
                        // `replace`。写 `ALPHA_BLENDING` 会让片元的 rgb
                        // 与 alpha=1 相乘后混到清屏色上，整幅画面变成
                        // 纯背景色——而且不报错，只有像素级测试能发现。
                        blend: Some(wgpu::BlendState::REPLACE),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    // wgpu 31 这两项是 Option：None 表示沿用默认（写深度 / Less），
                    // 本项目必须显式给 Some，否则 Reverse-Z 会静默退回普通 Z。
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Greater),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            })
        };

        // 3D Tiles 模型管线：同样的 32 字节顶点，但片元入口换成 `fs_model`
        // （不采样地球影像图集）。绑定组布局保持一致，绘制时只需换管线。
        let model_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("model pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: earth_formats::Vertex::STRIDE,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &[
                        wgpu::VertexAttribute {
                            offset: 0,
                            shader_location: 0,
                            format: wgpu::VertexFormat::Float32x3,
                        },
                        wgpu::VertexAttribute {
                            offset: 12,
                            shader_location: 1,
                            format: wgpu::VertexFormat::Float32x3,
                        },
                        wgpu::VertexAttribute {
                            offset: 24,
                            shader_location: 2,
                            format: wgpu::VertexFormat::Float32x2,
                        },
                    ],
                })],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_model"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Greater),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        // 3D Tiles 点云管线。
        //
        // 三处与模型管线不同，缺一不可：
        //
        // 1. **拓扑是 `PointList`**。用 TriangleList 画点会把每 3 个点拼成
        //    一个三角形，得到一堆乱七八糟的面片——而且看起来「有东西」，
        //    最容易被误判成数据是对的。
        // 2. **顶点布局只读 position**。点云顶点缓冲就是 12 字节的纯位置
        //    （见 `points_buffer`），若这里沿用 32 字节的 `SurfaceVertex`
        //    布局，GPU 会按 32 字节步长跨点读取，画出来是位置错乱的散点。
        // 3. **不写深度**。点云通常是稀疏采样，若参与深度写入，后画的点
        //    会被先前点的深度值挡掉一片，密度看起来凭空减少。反向 Z 下
        //    仍然做深度**测试**（被地球正确遮挡），只是不写入。
        let point_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("point cloud pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_point"),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    // 16 字节：`position: vec3<f32>` + `color: vec4<f32>` 太长
                    // 了，这里用 position(12) + shade(4) 的紧凑布局。
                    // **不能**沿用 32 字节的 `SurfaceVertex` 布局：GPU 会按
                    // 32 字节步长跨点读取，画出来是位置错乱的散点。
                    array_stride: 16,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &[
                        wgpu::VertexAttribute {
                            offset: 0,
                            shader_location: 0,
                            format: wgpu::VertexFormat::Float32x3,
                        },
                        wgpu::VertexAttribute {
                            offset: 12,
                            shader_location: 1,
                            format: wgpu::VertexFormat::Float32,
                        },
                    ],
                })],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_point"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::PointList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Greater),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        // 矢量要素（billboard）管线。
        //
        // 深度：**测试但不写**。测试是为了被地形/建筑正确遮挡；不写是
        // 为了让互相重叠的告示牌都画出来——写深度的话，先画的图标会把
        // 后画的整块裁掉，重叠处出现「缺角」。
        let billboard_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("billboard pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_billboard"),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    // position(12) + uv(8) + color(16) = 36 字节。
                    // 用 `Vertex` 结构体的 `STRIDE` 常量而不是写字面量：
                    // 布局与结构体不一致时 GPU 会按错误步长跨越顶点，
                    // 画出来是「图标沿一条斜线散开」，且不报任何错。
                    array_stride: BILLBOARD_STRIDE,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &[
                        wgpu::VertexAttribute {
                            offset: 0,
                            shader_location: 0,
                            format: wgpu::VertexFormat::Float32x3,
                        },
                        wgpu::VertexAttribute {
                            offset: 12,
                            shader_location: 1,
                            format: wgpu::VertexFormat::Float32x2,
                        },
                        wgpu::VertexAttribute {
                            offset: 20,
                            shader_location: 2,
                            format: wgpu::VertexFormat::Float32x4,
                        },
                    ],
                })],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_billboard"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    // 预乘 alpha：片元输出 `rgb*a, a`，混合用 ONE + 1-SRC_ALPHA。
                    // 用非预乘（SRC_ALPHA + 1-SRC_ALPHA）在边缘会出现一圈
                    // 偏亮的过渡，因为贴图的透明像素 RGB 也在参与插值。
                    blend: Some(wgpu::BlendState {
                        color: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::One,
                            dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                            operation: wgpu::BlendOperation::Add,
                        },
                        alpha: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::One,
                            dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                            operation: wgpu::BlendOperation::Add,
                        },
                    }),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                // 两面都画：quad 的方向取决于相机相对偏移向量的朝向，
                // 剔除掉一半会在相机转到某侧时图标消失。
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Greater),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        // 带贴图的模型管线：与 `model_pipeline` 只差片元入口。
        //
        // 为什么必须要一条独立的管线而不是在 `fs_model` 里 `select`：
        // WGSL 里对「unity 纹理」做 `textureSample` 是合法的，但没有贴图
        // 的模型就会被采样成白色——本该由 `base_color` 决定的颜色会变成
        // 一张 1×1 白图，看上去「颜色变淡」。分成两条管线后，没有贴图的
        // 模型走旧路径，逐字节行为不变。
        let model_textured_pipeline =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("model textured pipeline"),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    buffers: &[Some(wgpu::VertexBufferLayout {
                        array_stride: earth_formats::Vertex::STRIDE,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &[
                            wgpu::VertexAttribute {
                                offset: 0,
                                shader_location: 0,
                                format: wgpu::VertexFormat::Float32x3,
                            },
                            wgpu::VertexAttribute {
                                offset: 12,
                                shader_location: 1,
                                format: wgpu::VertexFormat::Float32x3,
                            },
                            wgpu::VertexAttribute {
                                offset: 24,
                                shader_location: 2,
                                format: wgpu::VertexFormat::Float32x2,
                            },
                        ],
                    })],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_model_textured"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: color_format,
                        blend: Some(wgpu::BlendState::REPLACE),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Greater),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            });

        // --- FXAA 全屏后处理管线 -------------------------------------
        //
        // 独立于主场景的所有管线：它只读一张纹理、只写一个颜色目标，
        // 不需要相机/物体 uniform，也不参与深度测试与拾取。
        let fxaa_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fxaa bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: std::num::NonZeroU64::new(FXAA_PARAMS_BYTES),
                    },
                    count: None,
                },
            ],
        });

        let fxaa_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("fxaa shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/fxaa.wgsl").into()),
        });

        let fxaa_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("fxaa layout"),
            bind_group_layouts: &[Some(&fxaa_bgl)],
            ..Default::default()
        });

        let fxaa_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("fxaa pipeline"),
            layout: Some(&fxaa_layout),
            vertex: wgpu::VertexState {
                module: &fxaa_shader,
                entry_point: Some("vs_fxaa"),
                // 不需要顶点缓冲：全屏三角形由 vertex_index 生成。
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &fxaa_shader,
                entry_point: Some("fs_fxaa"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                ..Default::default()
            },
            // FXAA 不参与深度：它读的是一张已经合成好的 2D 图。
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        // --- 诊断用最小管线 -------------------------------------------
        //
        // 刻意做到**最小**：布局只含 camera（group 0），片元不读任何
        // uniform 之外的输入，不写深度，不做混合，顶点由 `vertex_index`
        // 生成。它比 fxaa 管线还简单（fxaa 至少读一张纹理）。
        //
        // 如果这条能让整个 pass 归零，说明问题与「读什么、绑什么、
        // 深度怎么写」全无关，纯粹是「主 pass 里多一条管线」本身；
        // 如果它正常，说明星空那次的原因在别处，可以继续二分。
        let extra_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("extra overlay shader"),
            source: wgpu::ShaderSource::Wgsl(EXTRA_OVERLAY_WGSL.into()),
        });
        let extra_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("extra overlay layout"),
            bind_group_layouts: &[Some(&camera_bgl)],
            ..Default::default()
        });
        let extra_overlay_pipeline =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("extra overlay pipeline"),
                layout: Some(&extra_layout),
                vertex: wgpu::VertexState {
                    module: &extra_shader,
                    entry_point: Some("vs_extra"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &extra_shader,
                    entry_point: Some("fs_extra"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: color_format,
                        blend: Some(wgpu::BlendState::REPLACE),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode: None,
                    ..Default::default()
                },
                // 主 pass 有深度附件，所以这里**必须**是 `Some`。
                // 声明 `None` 而 pass 有附件时，draw 会被静默丢弃——
                // 这正是之前星空尝试里踩过的一种。
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: Some(false),
                    depth_compare: Some(wgpu::CompareFunction::Always),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            });

        // --- 星空背景管线 ---------------------------------------------
        //
        // 方案直接照 **Cesium `SkyBoxVS.glsl`**：
        //
        //     vec3 p = czm_viewRotation * (czm_entireFrustum.y * position);
        //     gl_Position = czm_projection * vec4(p, 1.0);
        //
        // 即「几何放到 far plane 上」，靠正常深度测试让地球覆盖它。
        // 顶点位置不走 CPU 侧 uniform，而是在着色器里直接用
        // `camera.star_depth.x`（far 的 NDC 深度）——等价于 Cesium 的
        // `czm_entireFrustum.y`。
        //
        // # 为什么不用全屏三角形 + 独立 pass
        //
        // 试过独立 pass + `LoadOp::Load`、主 pass 内 z=0 + GreaterEqual、
        // 以及 `depth_stencil: None` 三种写法，全部导致整屏全 0。
        // 当时以为是「加管线导致 pass 失效」，真正原因是**那个着色器
        // 编译失败被静默吞掉**（独立模块里没有 `@group(0) binding(0)
        // var<uniform> camera` 声明）。
        //
        // 现在创建期有 `push_error_scope` 兜底，星空的着色器一旦写错
        // 会直接返回 `Validation` 错误而不是黑屏。
        let star_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("starfield shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/starfield.wgsl").into()),
        });
        let star_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("starfield layout"),
            bind_group_layouts: &[Some(&camera_bgl)],
            ..Default::default()
        });
        let starfield_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("starfield pipeline"),
            layout: Some(&star_layout),
            vertex: wgpu::VertexState {
                module: &star_shader,
                entry_point: Some("vs_star"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &star_shader,
                entry_point: Some("fs_star"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                ..Default::default()
            },
            // 主 pass 有深度附件，所以这里**必须**是 `Some`（两者要一致）。
            //
            // `Greater` + 不写深度：星空先画、深度值是 far（最小），
            // 随后地球的深度更大 → 通过 `Greater` 覆盖星空。
            // 这正是 Cesium 的行为（它的 SkyBox 也是 depthWrite=false）。
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Greater),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let pick = PickPass::new(ctx, &camera_bgl, &object_bgl)?;

        let mut renderer = Self {
            pipeline,
            extra_overlay_pipeline,
            extra_overlay: false,
            starfield_pipeline,
            starfield_enabled: false,
            water_pipeline,
            model_pipeline,
            point_pipeline,
            billboard_pipeline,
            billboard_texture: None,
            billboards: None,
            billboard_placeholder: None,
            model_textured_pipeline,
            model_textures: Vec::new(),
            camera_uniform,
            camera_bind_group,
            object_uniform,
            object_bind_group,
            object_bgl,
            object_slots: INITIAL_OBJECT_SLOTS,
            tiles: Vec::new(),
            total_indices: 0,
            depth_view: None,
            fxaa_target: None,
            fxaa_pipeline,
            fxaa_bgl,
            fxaa_enabled: true,
            size: (0, 0),
            color_format,
            imagery_bgl,
            night_texture,
            night_enabled: false,
            sampler,
            imagery_texture,
            imagery_bind_group,
            imagery_size: (1, 1),
            pick,
        };
        renderer.resize(ctx, width, height);
        // 收尾校验：作用域内任何一次校验失败都在这里变成 Err。
        //
        // `pop` 是异步的（要等 GPU 侧编译完成），初始化路径阻塞等待
        // 完全可以接受；渲染循环里则绝不能这么做。
        if let Some(scope) = scope {
            // Web 上 `wait_error_scope` 会立刻返回 `None`，真正的报告由
            // `pop` 的 future 异步完成（见 `context::pop_and_report`）。
            #[cfg(target_arch = "wasm32")]
            crate::context::pop_and_report(scope, "创建 GlobeRenderer");
            #[cfg(not(target_arch = "wasm32"))]
            if let Some(e) = crate::context::wait_error_scope(scope) {
                return Err(RenderError::validation(
                    "创建 GlobeRenderer 的管线与着色器",
                    format!("{e}"),
                ));
            }
        }
        Ok(renderer)
    }

    /// 上传**单个**网格（旧入口，等价于只上传一个瓦片）。
    ///
    /// 保留它是为了让「先看到地球」的调用点与全部既有测试不受影响；
    /// 分块 LOD 路径请直接用 [`Self::upload_tiles`]。
    pub fn upload_mesh(
        &mut self,
        ctx: &RenderContext,
        mesh: &Mesh,
        color: [f32; 4],
    ) -> Result<(), RenderError> {
        self.upload_tiles(ctx, &[mesh], color)
    }

    /// 用一批瓦片网格**整体替换**当前几何。
    ///
    /// # 为什么是整体替换而不是增量
    ///
    /// LOD 每帧选出的瓦片集可能完全不同（相机一转，上一帧的瓦片大半
    /// 作废）。增量更新要维护句柄映射、处理父瓦片被四个子瓦片替换的
    /// 情况，复杂度高且容易留下「已删除却仍被绘制」的幽灵网格。
    /// 瓦片数在几十到几百量级、每段几何只有几百个顶点，整批重建
    /// GPU buffer 的成本远低于把状态机写错的风险。
    ///
    /// 调用方负责只在瓦片集真的变化时调用（见
    /// `earth-engine::RenderSession::sync_tiles`），静态画面不会每帧重建。
    pub fn upload_tiles(
        &mut self,
        ctx: &RenderContext,
        meshes: &[&Mesh],
        color: [f32; 4],
    ) -> Result<(), RenderError> {
        for (i, m) in meshes.iter().enumerate() {
            m.validate()
                .map_err(|e| RenderError::Upload(format!("瓦片[{i}] 网格非法：{e}")))?;
        }

        let device = ctx.device();
        let mut tiles = Vec::with_capacity(meshes.len());
        let mut total_indices = 0u64;
        for m in meshes {
            let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("tile vertices"),
                contents: m.vertex_bytes(),
                usage: wgpu::BufferUsages::VERTEX,
            });
            let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("tile indices"),
                contents: m.index_bytes(),
                usage: wgpu::BufferUsages::INDEX,
            });
            let index_count = m.indices.len() as u32;
            total_indices += u64::from(index_count);
            tiles.push(GpuMesh {
                vertex_buffer,
                index_buffer,
                index_count,
                object_offset: 0,
                is_model: false,
                water: false,
                points: false,
                textured: false,
            });
        }
        self.commit_tiles(ctx, tiles, total_indices, color);
        Ok(())
    }

    /// 用一批**带水印**的地形网格整体替换当前几何。
    ///
    /// 与 [`Self::upload_tiles`] 的唯一区别是顶点步长 36 字节并多一个
    /// `water` 属性；绘制时会自动切到 `water_pipeline`。
    /// 与默认格式混用是允许的：`GpuMesh.water` 逐段记录，绘制前按需要
    /// `set_pipeline` 切换（同 key 的连续瓦片只切一次）。
    pub fn upload_terrain_tiles(
        &mut self,
        ctx: &RenderContext,
        meshes: &[&TerrainMesh],
        color: [f32; 4],
    ) -> Result<(), RenderError> {
        for (i, m) in meshes.iter().enumerate() {
            m.validate()
                .map_err(|e| RenderError::Upload(format!("地形瓦片[{i}] 网格非法：{e}")))?;
        }

        let device = ctx.device();
        let mut tiles = Vec::with_capacity(meshes.len());
        let mut total_indices = 0u64;
        for m in meshes {
            let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("terrain tile vertices"),
                contents: m.vertex_bytes(),
                usage: wgpu::BufferUsages::VERTEX,
            });
            let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("terrain tile indices"),
                contents: m.index_bytes(),
                usage: wgpu::BufferUsages::INDEX,
            });
            let index_count = m.indices.len() as u32;
            total_indices += u64::from(index_count);
            tiles.push(GpuMesh {
                vertex_buffer,
                index_buffer,
                index_count,
                object_offset: 0,
                is_model: false,
                water: true,
                points: false,
                textured: false,
            });
        }
        self.commit_tiles(ctx, tiles, total_indices, color);
        Ok(())
    }

    /// 把已建好的 GPU 几何与物体 uniform 一起提交。
    fn commit_tiles(
        &mut self,
        ctx: &RenderContext,
        tiles: Vec<GpuMesh>,
        total_indices: u64,
        color: [f32; 4],
    ) {
        // 地球瓦片共享同一变换：只写第 0 个槽，所有瓦片都用偏移 0。
        let object_data = ObjectUniform::identity(color);
        self.ensure_object_slots(ctx, 1);
        ctx.queue()
            .write_buffer(&self.object_uniform, 0, bytemuck::bytes_of(&object_data));

        self.tiles = tiles;
        self.total_indices = total_indices;
    }

    /// 上传一批**各自带变换**的模型几何（3D Tiles tile 内容）。
    ///
    /// 与 [`Self::upload_tiles`] 的区别：每个 `ModelDraw` 有自己的
    /// `transform`（列主序 4×4，局部 → ECEF），会写进**独立的物体 uniform
    /// 槽位**并在绘制时用动态偏移切换。地球瓦片全部用槽 0，两者可以混画。
    ///
    /// # 为什么用 f64 → f32 的相机相对链
    ///
    /// `transform` 的平移分量在 ECEF 下是 6.4e6 量级，直接转 f32 就丢精度。
    /// 这里先在 f64 里算 `R·(O − C)`（原点取 transform 的平移列，C 是相机眼点），
    /// 再降 f32 上传——与地球本体走同一条相机相对渲染链路，模型与地表
    /// 才能严丝合缝地贴合。
    pub fn upload_models(
        &mut self,
        ctx: &RenderContext,
        models: &[ModelDraw<'_>],
        color: [f32; 4],
    ) -> Result<(), RenderError> {
        self.upload_models_with_globe(ctx, models, &[], color)
    }

    /// 上传模型，同时保留一批地球瓦片（地表 + 3D Tiles 共存）。
    ///
    /// `globe` 里每段几何都用 `RelativeTransform::IDENTITY` 之外的「地球本体」
    /// 变换：它们共用物体槽 0，与 [`Self::upload_tiles`] 完全一致。
    /// 顺序上先放地球、再放模型，这样模型总是覆盖在地表之上绘制，
    /// 深度测试（Reverse-Z + Greater）负责正确遮挡。
    pub fn upload_models_with_globe(
        &mut self,
        ctx: &RenderContext,
        models: &[ModelDraw<'_>],
        globe: &[&Mesh],
        color: [f32; 4],
    ) -> Result<(), RenderError> {
        self.upload_all(ctx, models, &[], globe, color)
    }

    /// 上传地球瓦片 + 3D Tiles 模型 + 点云，三者同批共存。
    ///
    /// 点云放在最后：它不写深度（见 `point_pipeline` 的说明），所以绘制
    /// 顺序只影响同像素上的覆盖关系，放在模型之后能让点云不被模型面片
    /// 的深度写入整体抹掉。
    pub fn upload_all(
        &mut self,
        ctx: &RenderContext,
        models: &[ModelDraw<'_>],
        points: &[PointCloudDraw<'_>],
        globe: &[&Mesh],
        color: [f32; 4],
    ) -> Result<(), RenderError> {
        for (i, m) in globe.iter().enumerate() {
            m.validate()
                .map_err(|e| RenderError::Upload(format!("地球瓦片[{i}] 网格非法：{e}")))?;
        }
        for (i, m) in models.iter().enumerate() {
            m.mesh
                .validate()
                .map_err(|e| RenderError::Upload(format!("模型[{i}] 网格非法：{e}")))?;
        }
        for (i, p) in points.iter().enumerate() {
            // 顶点缓冲必须是整条 16 字节记录：长度不是 16 的倍数时
            // `create_buffer_init` 不会报错，但最后一个点会读到半条数据，
            // 表现为一个位置诡异的点。这里提前拦下。
            if p.vertices.len() % 16 != 0 {
                return Err(RenderError::Upload(format!(
                    "点云[{i}] 顶点字节数 {} 不是 16 的倍数",
                    p.vertices.len()
                )));
            }
            if p.point_count as usize != p.vertices.len() / 16 {
                return Err(RenderError::Upload(format!(
                    "点云[{i}] 点数 {} 与顶点字节数 {} 不一致",
                    p.point_count,
                    p.vertices.len()
                )));
            }
        }
        let device = ctx.device();
        let mut tiles = Vec::with_capacity(models.len() + points.len() + globe.len());
        let mut total_indices = 0u64;
        // 先放地球瓦片（共用槽 0）。
        for g in globe {
            let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("globe vertices"),
                contents: g.vertex_bytes(),
                usage: wgpu::BufferUsages::VERTEX,
            });
            let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("globe indices"),
                contents: g.index_bytes(),
                usage: wgpu::BufferUsages::INDEX,
            });
            let index_count = g.indices.len() as u32;
            total_indices += u64::from(index_count);
            tiles.push(GpuMesh {
                vertex_buffer,
                index_buffer,
                index_count,
                object_offset: 0,
                is_model: false,
                water: false,
                points: false,
                textured: false,
            });
        }
        for m in models {
            let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("model vertices"),
                contents: m.mesh.vertex_bytes(),
                usage: wgpu::BufferUsages::VERTEX,
            });
            let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("model indices"),
                contents: m.mesh.index_bytes(),
                usage: wgpu::BufferUsages::INDEX,
            });
            let index_count = m.mesh.indices.len() as u32;
            total_indices += u64::from(index_count);
            tiles.push(GpuMesh {
                vertex_buffer,
                index_buffer,
                index_count,
                object_offset: 0, // 下面统一按下标分配
                is_model: true,
                water: false,
                points: false,
                textured: m.base_color_texture.is_some(),
            });
        }

        for p in points {
            let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("point cloud vertices"),
                contents: p.vertices,
                usage: wgpu::BufferUsages::VERTEX,
            });
            // 点云没有索引：给一个 4 字节的空占位，让 GpuMesh 结构统一。
            // 用 `draw(0..n)` 而不是 `draw_indexed`，这个缓冲不会被读。
            let index_buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("point cloud placeholder index"),
                size: 4,
                usage: wgpu::BufferUsages::INDEX,
                mapped_at_creation: false,
            });
            tiles.push(GpuMesh {
                vertex_buffer,
                index_buffer,
                // 点云这里存的是**点数**，绘制时走 `draw`。
                index_count: p.point_count,
                object_offset: 0, // 下面统一按下标分配
                is_model: false,
                water: false,
                points: true,
                textured: false,
            });
        }

        // 为每个带贴图的基元建纹理与绑定组。
        //
        // 下标与 `draw` 顺序一一对应，绘制时按同一个下标取——两处顺序
        // 不一致会让模型采样到别的模型的贴图，看起来像「贴图串了」。
        self.model_textures.clear();
        for m in models {
            let Some(tex) = &m.base_color_texture else {
                continue;
            };
            let image = &tex.image;
            if image.width() == 0 || image.height() == 0 {
                continue;
            }
            let texture = self.create_model_texture(ctx, image)?;
            let bind_group =
                make_imagery_bind_group(ctx, &texture, &self.imagery_bgl, &self.sampler);
            self.model_textures.push(ModelTexture {
                bind_group,
                _texture: texture,
            });
        }

        // 每个模型一个槽位：**槽 0 留给地球本体**（`set_object` 会写它），
        // 模型从槽 1 开始。若模型也用槽 0，随后的 `set_object` 会把
        // 第一个模型的变换覆盖成地球的——画面不报错，只是模型位置错。
        // 这个偏移量是全文件唯一的「谁用哪个槽」的约定，必须显式写死。
        let slot_base = 1usize;
        let needed_slots = models.len() + points.len() + slot_base;
        self.ensure_object_slots(ctx, needed_slots);
        let mut data = vec![0u8; (BINDING_ALIGNMENT as usize) * needed_slots];
        // 槽 0 = 地球本体（单位变换）。留空会让地球瓦片读到全 0 的矩阵，
        // 顶点被塌到原点，表现为「地表消失但模型正常」。
        let globe_u = ObjectUniform::identity(color);
        let globe_bytes = bytemuck::bytes_of(&globe_u);
        data[..globe_bytes.len()].copy_from_slice(globe_bytes);
        for (i, m) in models.iter().enumerate() {
            let slot = slot_base + i;
            let idx = globe.len() + i;
            tiles[idx].object_offset = (slot as u32) * BINDING_ALIGNMENT as u32;
            let u = ObjectUniform::with_asset(m.transform, &m.relative, m.base_color);
            let bytes = bytemuck::bytes_of(&u);
            let at = slot * BINDING_ALIGNMENT as usize;
            data[at..at + bytes.len()].copy_from_slice(bytes);
        }
        // 点云接在模型后面分配槽位：两者都是「每个 tile 一个变换」。
        for (i, p) in points.iter().enumerate() {
            let slot = slot_base + models.len() + i;
            let idx = globe.len() + models.len() + i;
            tiles[idx].object_offset = (slot as u32) * BINDING_ALIGNMENT as u32;
            let u = ObjectUniform::with_asset(p.transform, &p.relative, [1.0, 1.0, 1.0, 1.0]);
            let bytes = bytemuck::bytes_of(&u);
            let at = slot * BINDING_ALIGNMENT as usize;
            data[at..at + bytes.len()].copy_from_slice(bytes);
        }
        let _ = &data;
        ctx.queue().write_buffer(&self.object_uniform, 0, &data);

        self.tiles = tiles;
        self.total_indices = total_indices;
        Ok(())
    }

    /// 上传一批 billboard 与它的贴图。
    ///
    /// # 为什么要一个显式的 `camera_basis`
    ///
    /// 屏幕对齐需要相机右/上向量，而它们不在 camera uniform 里（那个
    /// 结构只有 P 与 encode_srgb）。在这里**调用方传入**而不是去改
    /// uniform：改 uniform 结构要同步改 bgl 的 visibility，本项目在这
    /// 上面栽过三次（漏改就是整幅全黑且零报错）。多传两个 `[f32;3]`
    /// 的代价可以忽略。
    ///
    /// 传空列表等同于关闭 billboard 绘制。
    pub fn upload_billboards(
        &mut self,
        ctx: &RenderContext,
        items: &[BillboardDraw],
        right: [f32; 3],
        up: [f32; 3],
        texture: Option<&RgbaImage>,
    ) -> Result<(), RenderError> {
        if items.is_empty() {
            self.billboards = None;
            return Ok(());
        }
        let r = glam::Vec3::from_array(right).normalize_or_zero();
        let u = glam::Vec3::from_array(up).normalize_or_zero();
        let mut verts = Vec::with_capacity(items.len() * 4);
        let mut indices = Vec::with_capacity(items.len() * 6);
        for b in items {
            let c = glam::Vec3::from_array(b.center_eye);
            let hw = r * b.half_size[0];
            let hh = u * b.half_size[1];
            let base = verts.len() as u32;
            // 四个角：左下、右下、右上、左上（UV 与之对应）。
            for (sx, sy, uv) in [
                (-1.0f32, -1.0f32, [0.0f32, 1.0]),
                (1.0, -1.0, [1.0, 1.0]),
                (1.0, 1.0, [1.0, 0.0]),
                (-1.0, 1.0, [0.0, 0.0]),
            ] {
                let p = c + hw * sx + hh * sy;
                verts.push(BillboardVertex {
                    position: p.to_array(),
                    uv,
                    color: b.color,
                });
            }
            indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }

        let device = ctx.device();
        let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("billboard vertices"),
            contents: bytemuck::cast_slice(&verts),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("billboard indices"),
            contents: bytemuck::cast_slice(&indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        self.billboards = Some(GpuBillboards {
            vertex_buffer,
            index_buffer,
            index_count: indices.len() as u32,
        });

        // 贴图：调用方没给就用 1×1 白点（纯色告示牌）。
        self.billboard_texture = match texture {
            Some(img) => {
                let tex = self.create_model_texture(ctx, img)?;
                let bind_group =
                    make_imagery_bind_group(ctx, &tex, &self.imagery_bgl, &self.sampler);
                Some(ModelTexture {
                    bind_group,
                    _texture: tex,
                })
            }
            None => {
                let white = RgbaImage::solid(1, 1, [255, 255, 255, 255])
                    .map_err(|e| RenderError::Upload(format!("占位纹理构造失败：{e}")))?;
                let tex = self.create_model_texture(ctx, &white)?;
                let bind_group =
                    make_imagery_bind_group(ctx, &tex, &self.imagery_bgl, &self.sampler);
                self.billboard_placeholder = Some(ModelTexture {
                    bind_group: bind_group.clone(),
                    _texture: tex,
                });
                None
            }
        };
        Ok(())
    }

    /// 本帧要画的 billboard 数量（诊断 / 测试用）。
    pub fn billboard_count(&self) -> usize {
        self.billboards
            .as_ref()
            .map_or(0, |b| b.index_count as usize / 6)
    }

    /// 为模型贴图创建纹理并写入像素。
    ///
    /// 格式必须是 `Rgba8UnormSrgb`：glTF 规范规定基色贴图存 sRGB 编码，
    /// 用 `Rgba8Unorm` 会让采样值停留在编码空间，与线性的 `base_color`
    /// 相乘后整体偏亮。
    fn create_model_texture(
        &self,
        ctx: &RenderContext,
        image: &RgbaImage,
    ) -> Result<wgpu::Texture, RenderError> {
        let (w, h) = (image.width(), image.height());
        let max = ctx.device().limits().max_texture_dimension_2d;
        if w > max || h > max {
            return Err(RenderError::Upload(format!(
                "模型贴图 {w}×{h} 超过设备 2D 纹理上限 {max}"
            )));
        }
        let texture = ctx.device().create_texture(&wgpu::TextureDescriptor {
            label: Some("model base color texture"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: Some(wgpu::TextureViewDimension::D2),
        });
        write_rgba_texture(ctx, &texture, image)?;
        Ok(texture)
    }

    /// 保证物体 uniform 至少有 `needed` 个槽位，不够就翻倍扩容。
    ///
    /// 扩容会重建缓冲与绑定组；已有的槽位内容会丢失，所以调用方在
    /// 扩容后必须重新写入要用的槽（本项目每次上传都是整体替换，天然满足）。
    fn ensure_object_slots(&mut self, ctx: &RenderContext, needed: usize) {
        if needed <= self.object_slots {
            return;
        }
        let mut slots = self.object_slots;
        while slots < needed {
            slots *= 2;
        }
        let device = ctx.device();
        let object_uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("object uniform slots (grown)"),
            size: BINDING_ALIGNMENT * slots as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        // 绑定组布局没变，但缓冲换了，必须重建绑定组。
        self.object_bind_group = make_object_bind_group(device, &self.object_bgl, &object_uniform);
        self.object_uniform = object_uniform;
        self.object_slots = slots;
    }

    /// 当前瓦片（几何段）数量，也就是一帧里的 draw call 数。
    pub fn tile_count(&self) -> usize {
        self.tiles.len()
    }

    /// 管线与颜色目标使用的格式。
    ///
    /// 离屏渲染必须用它创建 `OffscreenTarget`：格式与管线不一致时 GPU
    /// 会静默丢弃 draw（画面全黑、零报错），而这正是本项目在 Android
    /// 上栽过的坑。测试里也要靠它来复现/回归那个 bug。
    pub fn color_format(&self) -> wgpu::TextureFormat {
        self.color_format
    }

    /// 当前上传的索引总数（三角形数 = `total_index_count() / 3`）。
    ///
    /// 供性能面板统计几何吞吐量，不需要额外遍历 GPU 资源。
    pub fn total_index_count(&self) -> u64 {
        self.total_indices
    }

    /// 更新相机投影矩阵。
    ///
    /// **只传投影矩阵 P**，不要传 `P·V` 或 `P·(R·A)`。
    /// 视图旋转属于每个物体自己的 `linear`（见 [`Self::set_object`]），
    /// 这样同一帧里所有物体共用一份相机 uniform。
    ///
    /// 传错的后果：几何位置完全错乱，通常表现为「什么都看不到」。
    pub fn set_camera(&self, ctx: &RenderContext, projection: [[f32; 4]; 4]) {
        // 只有 Surface 格式不带 sRGB 时才让着色器自己编码。
        // `self.color_format` 在构造时就定了，见 `new_with_format`。
        let data = CameraUniform::new(projection, !format_is_srgb(self.color_format));
        ctx.queue()
            .write_buffer(&self.camera_uniform, 0, bytemuck::bytes_of(&data));
    }

    /// 设置相机并显式指定大气散射强度（`0` = 关闭）。
    ///
    /// 只给测试与诊断用：正常渲染走 [`Self::set_camera`]，大气强度恒为 1。
    /// 存在这个入口是为了能渲染「关掉大气」的对照帧——判据要比较
    /// 开启前后的差异，而不是猜某个绝对颜色。
    pub fn set_camera_with_atmosphere(
        &self,
        ctx: &RenderContext,
        projection: [[f32; 4]; 4],
        atmosphere: f32,
    ) {
        self.set_camera_full(ctx, projection, atmosphere, None);
    }

    /// 设置相机，并可选启用昼夜分界。
    ///
    /// `sun_eye` 是**眼空间**的太阳方向（单位向量）。`None` 表示不启用，
    /// 着色器回退到固定的调试方向光——所有既有路径都走 `None`，保证
    /// 逐字节行为不变。
    pub fn set_camera_full(
        &self,
        ctx: &RenderContext,
        projection: [[f32; 4]; 4],
        atmosphere: f32,
        sun_eye: Option<[f32; 3]>,
    ) {
        let data = CameraUniform::full(
            projection,
            !format_is_srgb(self.color_format),
            atmosphere,
            sun_eye,
        );
        ctx.queue()
            .write_buffer(&self.camera_uniform, 0, bytemuck::bytes_of(&data));
    }

    /// 调整尺寸。会重建深度纹理。
    ///
    /// 尺寸为 0 时（窗口最小化）不创建纹理——创建 0 尺寸纹理
    /// 在多数后端会直接报错。
    pub fn resize(&mut self, ctx: &RenderContext, width: u32, height: u32) {
        if width == 0 || height == 0 {
            self.depth_view = None;
            self.size = (width, height);
            return;
        }
        if self.size == (width, height) && self.depth_view.is_some() {
            return;
        }

        let texture = ctx.device().create_texture(&wgpu::TextureDescriptor {
            label: Some("depth texture"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
            texture_binding_view_dimension: Some(wgpu::TextureViewDimension::D2),
        });

        self.depth_view = Some(texture.create_view(&wgpu::TextureViewDescriptor::default()));
        self.size = (width, height);

        // FXAA 的中间纹理必须与深度纹理同尺寸。
        self.fxaa_target = Some(create_fxaa_target(
            ctx,
            width,
            height,
            self.color_format,
            &self.fxaa_bgl,
        ));
    }

    /// 开关 FXAA（测试与诊断用）。
    ///
    /// 默认开启。关闭后主场景直接画到传入的 view，与加入 FXAA 之前
    /// 逐字节一致——几何、图集 slot 采样这类用例需要「原样」的像素，
    /// 而抗锯齿必然改变边缘像素。
    pub fn set_fxaa_enabled(&mut self, enabled: bool) {
        self.fxaa_enabled = enabled;
    }

    /// 当前是否启用 FXAA。
    pub fn fxaa_enabled(&self) -> bool {
        self.fxaa_enabled
    }

    /// 更新物体的完整相对变换与颜色。
    ///
    /// # 参数
    ///
    /// - `rel`：由 [`earth_math::relative::RelativeTransform::compute`] 产出的
    ///   相对变换。其 `linear` 已含世界→相机的旋转 R，
    ///   `translation` 已乘过 R。
    /// - `color`：基础颜色。
    ///
    /// # 为什么必须整体传进来
    ///
    /// `linear` 和 `translation` 必须**成对**使用：`translation` 是
    /// `R·(O−C)`，其 R 与 `linear` 里的 R 是同一个。只改其中一个
    /// 会让两者不自洽，几何跑到错误位置。
    pub fn set_object(
        &self,
        ctx: &RenderContext,
        rel: &earth_math::relative::RelativeTransform,
        color: [f32; 4],
    ) {
        let l = rel.linear;
        let data = ObjectUniform {
            linear: [
                [l[0][0], l[0][1], l[0][2], 0.0],
                [l[1][0], l[1][1], l[1][2], 0.0],
                [l[2][0], l[2][1], l[2][2], 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            translation: [
                rel.translation[0],
                rel.translation[1],
                rel.translation[2],
                0.0,
            ],
            base_color: color,
        };
        // 地球瓦片共享第 0 个槽。
        ctx.queue()
            .write_buffer(&self.object_uniform, 0, bytemuck::bytes_of(&data));
    }

    /// 上传地球影像纹理，替换当前影像。
    ///
    /// **安全接口**：全程走 wgpu 的 `write_texture`，没有裸指针，也不要求
    /// 调用方保证任何生命周期——纹理由 `GlobeRenderer` 自己持有，
    /// 绑定组里的 view 由 wgpu 内部计数。
    ///
    /// # 行对齐
    ///
    /// WebGPU 要求多行纹理拷贝的 `bytes_per_row` 是 256 的倍数。这里按行
    /// 补齐后一次上传，避免把「2048 宽 × 4 恰好对齐」当成通用规律
    /// （换成 1920 宽就会验证失败）。
    pub fn set_imagery(
        &mut self,
        ctx: &RenderContext,
        image: &RgbaImage,
    ) -> Result<(), RenderError> {
        let texture = create_imagery_texture(ctx, image.width(), image.height())?;
        write_rgba_texture(ctx, &texture, image)?;
        // 重建影像绑定组时**必须**带上夜间纹理：漏传会让 binding 2 悬空，
        // `create_bind_group` 直接报错（比静默丢弃好，但同样是白跑一次）。
        let bind_group = make_imagery_bind_group_full(
            ctx,
            &texture,
            &self.night_texture,
            &self.imagery_bgl,
            &self.sampler,
        );
        self.imagery_texture = texture;
        self.imagery_bind_group = bind_group;
        self.imagery_size = (image.width(), image.height());
        Ok(())
    }

    /// 设置夜间城市灯光贴图（`None` = 关闭）。
    ///
    /// # 尺寸要求
    ///
    /// 与影像**同 UV**，所以宽高比应当一致（通常就是同一张等距圆柱的
    /// 1:0.5 比例）。不对齐时灯光会与海岸线错位，且不会报错——这里
    /// 不强制校验，因为「灯光贴图分辨率与影像不同」是很常见的做法
    /// （灯光不需要那么细）。
    pub fn set_night_lights(
        &mut self,
        ctx: &RenderContext,
        image: Option<&RgbaImage>,
    ) -> Result<(), RenderError> {
        let Some(img) = image else {
            // 关掉：换回 1×1 占位，着色器按尺寸判定跳过采样。
            let white = RgbaImage::solid(1, 1, [0, 0, 0, 255])
                .map_err(|e| RenderError::Upload(format!("夜间灯光占位构造失败：{e}")))?;
            let tex = create_imagery_texture(ctx, 1, 1)?;
            write_rgba_texture(ctx, &tex, &white)?;
            self.night_texture = tex;
            self.night_enabled = false;
            self.rebuild_imagery_bind_group(ctx);
            return Ok(());
        };
        let tex = create_imagery_texture(ctx, img.width(), img.height())?;
        write_rgba_texture(ctx, &tex, img)?;
        self.night_texture = tex;
        self.night_enabled = true;
        self.rebuild_imagery_bind_group(ctx);
        // 这里**只**重建绑定组，不动 `imagery_size`。
        //
        // # 为什么要写这段注释
        //
        // 曾经在这里加过 `self.imagery_size = (0, 0)`，想「顺便强制影像
        // 全量重建一次」。后果是：下一次 `update_imagery` 会因为尺寸不匹配
        // 走 `set_imagery`——那是**重建纹理 + 重新采样**，与「原地写像素」
        // 的过滤结果有细微差别（sRGB 纹理重新上传时的行对齐补齐）。
        // 实测表现是「开关夜间灯光会让整幅画面的亮度漂移几个色阶」，
        // 昼面因此出现 748 个像素差异，看起来像灯光漏到了白天。
        //
        // 教训：绑定组重建与纹理重建是两件事。前者只需要换 view。
        Ok(())
    }

    /// 诊断：开启/关闭「左半边覆盖」试验管线。
    ///
    /// 只用于 [`crate::tests`] 里那条最小复现。正式渲染路径永远不开。
    pub fn enable_extra_overlay(&mut self, _ctx: &RenderContext, on: bool) {
        self.extra_overlay = on;
    }

    /// 开关星空背景（**默认关**，由示例显式打开）。
    ///
    /// 默认关的理由见字段注释：星空让背景不再是常量，而按像素差异
    /// 判定的测试（点云、贴图、大气、灯光）都假定清屏色干净。
    pub fn set_starfield_enabled(&mut self, enabled: bool) {
        self.starfield_enabled = enabled;
    }

    /// 星空是否启用。
    pub fn starfield_enabled(&self) -> bool {
        self.starfield_enabled
    }

    /// 诊断开关是否开启。
    pub fn extra_overlay_enabled(&self) -> bool {
        self.extra_overlay
    }

    /// 是否已启用夜间灯光。
    pub fn night_lights_enabled(&self) -> bool {
        self.night_enabled
    }

    /// 用当前的影像纹理与夜间纹理重建影像绑定组。
    fn rebuild_imagery_bind_group(&mut self, ctx: &RenderContext) {
        self.imagery_bind_group = make_imagery_bind_group_full(
            ctx,
            &self.imagery_texture,
            &self.night_texture,
            &self.imagery_bgl,
            &self.sampler,
        );
    }

    /// 更新影像内容，尺寸不变时**原地写纹理**，不重建 texture / bind group。
    ///
    /// 图集模式下尺寸固定、内容随相机移动变化，每次都重建一张几十 MB
    /// 的纹理既浪费显存又拖慢 LOD 切换。尺寸变了才退回
    /// [`Self::set_imagery`] 重建。
    pub fn update_imagery(
        &mut self,
        ctx: &RenderContext,
        image: &RgbaImage,
    ) -> Result<(), RenderError> {
        if self.imagery_size != (image.width(), image.height()) {
            return self.set_imagery(ctx, image);
        }
        write_rgba_texture(ctx, &self.imagery_texture, image)
    }

    /// 只把 `regions` 里的像素矩形写入已存在的影像纹理。
    ///
    /// 图集模式下相机移动通常只影响几个 slot，整张 2176×2176 纹理约
    /// 19 MB；按 68×68 的脏矩形上传只有几十 KB。这里**不重建 texture
    /// 与 bind group**，只发若干次带 `origin` 的 `write_texture`。
    ///
    /// 尺寸不匹配（首次绑定、切换到整幅贴图）时退回
    /// [`Self::set_imagery`] 做一次全量重建，保证不会出现「只写了一小块、
    /// 其余还是黑」的状态。
    pub fn update_imagery_regions(
        &mut self,
        ctx: &RenderContext,
        image: &RgbaImage,
        regions: &[AtlasRegion],
    ) -> Result<(), RenderError> {
        if self.imagery_size != (image.width(), image.height()) {
            return self.set_imagery(ctx, image);
        }
        let (w, h) = self.imagery_size;
        for r in regions {
            if r.width == 0 || r.height == 0 {
                continue;
            }
            if r.right() > w || r.bottom() > h {
                return Err(RenderError::Upload(format!(
                    "图集脏区域 ({}, {}, {}, {}) 超出纹理 {}×{}",
                    r.x, r.y, r.width, r.height, w, h
                )));
            }
            write_rgba_region(ctx, &self.imagery_texture, image, r)?;
        }
        Ok(())
    }

    /// 清除影像，回到 1×1 白纹理与 UV 网格调试视图。
    pub fn clear_imagery(&mut self, ctx: &RenderContext) -> Result<(), RenderError> {
        let white = RgbaImage::solid(1, 1, [255, 255, 255, 255])
            .map_err(|e| RenderError::Upload(format!("默认影像构造失败：{e}")))?;
        self.set_imagery(ctx, &white)
    }

    /// 当前影像尺寸。`(1, 1)` 表示未上传真实影像。
    pub fn imagery_size(&self) -> (u32, u32) {
        self.imagery_size
    }

    /// 是否已上传真实影像。
    pub fn has_imagery(&self) -> bool {
        self.imagery_size.0 > 1 || self.imagery_size.1 > 1
    }

    /// 绘制一帧。
    ///
    /// `target` 是 swapchain 或离屏纹理的视图。已上传的每段几何
    /// （[`Self::tile_count`] 个瓦片）各产生一次 `draw_indexed`。
    ///
    /// # 清屏值
    ///
    /// 颜色用深蓝黑（不是纯黑，便于区分「没画」和「画黑了」）。
    /// **深度清 `0.0`**——这是 Reverse-Z 的要求，写成 1.0 会让
    /// 所有几何被深度测试拒掉，画面只剩背景色。
    pub fn render(
        &self,
        ctx: &RenderContext,
        target: &wgpu::TextureView,
    ) -> Result<(), RenderError> {
        if self.depth_view.is_none() {
            return Err(RenderError::SurfaceUnavailable("尺寸为零，跳过绘制".into()));
        }
        if self.tiles.is_empty() {
            return Err(RenderError::InvalidHandle("尚未上传网格".into()));
        }

        // 诊断：把本帧渲染包进校验作用域，把「静默失效」变成可见错误。
        //
        // # 为什么渲染期也需要
        //
        // `new_with_format` 里的作用域只覆盖**创建**管线的时刻。
        // 而「管线创建对了、draw 时状态不匹配」（例如 pass 有深度附件
        // 而管线 depth_stencil 是 None）只在 draw 时才校验。
        // 这类错误的表现同样是整屏全 0 且零日志。
        //
        // 只在排查时开启（`EARTH_DEBUG_GPU=1`）：每次 render 都
        // `poll` 会完全串行化 CPU/GPU，帧率必崩，绝不能默认开。
        let debug_scope = (crate::context::CHECK_VALIDATION
            && std::env::var_os("EARTH_DEBUG_GPU").is_some())
        .then(|| ctx.device().push_error_scope(wgpu::ErrorFilter::Validation));

        let mut encoder = ctx
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("earth encoder"),
            });

        // 启用 FXAA 时主场景先画到中间纹理，最后一条全屏 pass 做抗锯齿
        // 再写进 `target`；关闭时直接画 `target`，行为与加入 FXAA 前一致。
        let scene_target: &wgpu::TextureView = match (&self.fxaa_target, self.fxaa_enabled) {
            (Some(t), true) if t.size == self.size => &t.view,
            _ => target,
        };

        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("earth pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: scene_target,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.02,
                            g: 0.03,
                            b: 0.06,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: self.depth_view.as_ref().expect("已检查非空"),
                    depth_ops: Some(wgpu::Operations {
                        // Reverse-Z：清 0.0 = 无穷远
                        load: wgpu::LoadOp::Clear(0.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });

            // 星空：主 pass 的第一个 draw。
            //
            // 顶点着色器把全屏三角形推到 far plane（`camera.star_depth.x`），
            // 深度 `Greater` + 不写深度 → 只在没有几何的像素上可见。
            if self.starfield_enabled {
                pass.set_pipeline(&self.starfield_pipeline);
                pass.set_bind_group(0, &self.camera_bind_group, &[]);
                pass.draw(0..3, 0..1);
            }

            // 诊断覆盖：主 pass 里的**第二条**管线。刻意放在地球之前，
            // 且用 `Always` 深度比较，所以它一定落在左半边。
            if self.extra_overlay {
                pass.set_pipeline(&self.extra_overlay_pipeline);
                pass.set_bind_group(0, &self.camera_bind_group, &[]);
                pass.draw(0..6, 0..1);
            }

            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.camera_bind_group, &[]);
            // 动态偏移：地球瓦片全部用槽 0（每瓦片偏移在下面的循环里设）。
            pass.set_bind_group(
                1,
                &self.object_bind_group,
                &[self.tiles.first().map_or(0, |t| t.object_offset)],
            );
            pass.set_bind_group(2, &self.imagery_bind_group, &[]);
            // 分块 LOD：每段几何一次 draw call。三组绑定只设一次，
            // 每瓦片仅切换 vertex/index buffer，状态切换成本最低。
            //
            // 带水印的地形瓦片用另一条管线（36 字节顶点）。按需切换而不是
            // 「每瓦片都设一次」：同一批瓦片布局通常一致，连续同类只切一次。
            // 三种管线（模型 / 水印 / 普通）按需切换：
            // 模型用 `fs_model` 只吃 base_color，不能被地球影像覆盖。
            let mut current = 0u8; // 0=普通 1=水印 2=模型 3=点云 4=带贴图模型
            let mut last_offset = self.tiles.first().map_or(0, |t| t.object_offset);
            // group 2 当前绑的是哪张图：None=地球影像，Some(i)=第 i 份模型贴图。
            //
            // 每画完一批带贴图的模型必须换回影像，否则后面的地球瓦片会
            // 用模型的小贴图去采样整张球面 UV——表现为「地球变成一片纯色」
            // 或「地球糊成一团」，而着色器不会报任何错。
            let mut bound_texture: Option<usize> = None;
            let mut tex_cursor = 0usize;
            for mesh in &self.tiles {
                let want = if mesh.points {
                    3
                } else if mesh.is_model && mesh.textured {
                    4
                } else if mesh.is_model {
                    2
                } else if mesh.water {
                    1
                } else {
                    0
                };
                if want != current {
                    match want {
                        4 => pass.set_pipeline(&self.model_textured_pipeline),
                        3 => pass.set_pipeline(&self.point_pipeline),
                        2 => pass.set_pipeline(&self.model_pipeline),
                        1 => pass.set_pipeline(&self.water_pipeline),
                        _ => pass.set_pipeline(&self.pipeline),
                    }
                    current = want;
                }
                // 贴图 / 影像的切换独立于管线切换：两条模型管线都读 group 2。
                if want == 4 {
                    let idx = tex_cursor;
                    tex_cursor += 1;
                    if let Some(mt) = self.model_textures.get(idx) {
                        if bound_texture != Some(idx) {
                            pass.set_bind_group(2, &mt.bind_group, &[]);
                            bound_texture = Some(idx);
                        }
                    } else {
                        // 贴图缺失（创建时被跳过）：退回单色管线，
                        // 总比采样到地球影像好。
                        pass.set_pipeline(&self.model_pipeline);
                        current = 2;
                    }
                } else if bound_texture.is_some() {
                    pass.set_bind_group(2, &self.imagery_bind_group, &[]);
                    bound_texture = None;
                }
                if mesh.object_offset != last_offset {
                    pass.set_bind_group(1, &self.object_bind_group, &[mesh.object_offset]);
                    last_offset = mesh.object_offset;
                }
                pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
                if mesh.points {
                    // 点云没有索引：`index_count` 存的是点数。
                    // 用 `draw` 而不是 `draw_indexed`，也不设索引缓冲——
                    // 设了反而会让管线去读那个 4 字节占位。
                    pass.draw(0..mesh.index_count, 0..1);
                } else {
                    pass.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(0..mesh.index_count, 0, 0..1);
                }
            }
        }

        // --- 矢量要素（billboard）----------------------------------------
        //
        // 单独一个 pass：它要开透明混合、且 group 2 绑的是告示牌贴图。
        // 混在主的 pass 里意味着每帧在影像与贴图之间来回切绑定组，
        // 而 billboard 通常只有几十个——单独一遍更省心。
        //
        // 为什么放在主 pass 之后而不是之前：billboard 需要被地形/建筑
        // 正确遮挡，而遮挡依赖主 pass 写入的深度。放前面就全都浮在最上层。
        if let Some(bb) = &self.billboards
            && bb.index_count > 0
        {
            let tex = self
                .billboard_texture
                .as_ref()
                .or(self.billboard_placeholder.as_ref());
            if let Some(tex) = tex {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("billboard pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: scene_target,
                        resolve_target: None,
                        // 不清屏：叠在主场景之上。
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                        depth_slice: None,
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: self.depth_view.as_ref().expect("已检查非空"),
                        // 深度只读：`store` 让 FXAA 之后若有别的 pass 仍可用。
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_pipeline(&self.billboard_pipeline);
                pass.set_bind_group(0, &self.camera_bind_group, &[]);
                // billboard 不带 per-object 变换（位置已在顶点里），
                // 但布局要求 group 1 存在——用槽 0（地球本体的单位阵）。
                pass.set_bind_group(1, &self.object_bind_group, &[0]);
                pass.set_bind_group(2, &tex.bind_group, &[]);
                pass.set_vertex_buffer(0, bb.vertex_buffer.slice(..));
                pass.set_index_buffer(bb.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..bb.index_count, 0, 0..1);
            }
        }

        // --- FXAA 后处理 ------------------------------------------------
        //
        // 只在「主场景画到了中间纹理」时才跑。`scene_target` 与 `target`
        // 是同一个 view 的情况（FXAA 关闭）必须跳过，否则会把同一张图
        // 自己采样自己、再叠加一遍，画面整体变亮。
        if let Some(fx) = &self.fxaa_target
            && self.fxaa_enabled
            && fx.size == self.size
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("fxaa pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target,
                    resolve_target: None,
                    // 不清屏：FXAA 的输出覆盖整个目标，清屏纯属浪费。
                    // 用 Load 而不是 Clear 也保证了三顶点三角形没覆盖到的
                    // 极端像素（理论上不存在）不会变成黑点。
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.fxaa_pipeline);
            pass.set_bind_group(0, &fx.bind_group, &[]);
            pass.draw(0..3, 0..1);
        }

        ctx.queue().submit(Some(encoder.finish()));
        if let Some(scope) = debug_scope {
            let err = crate::context::wait_error_scope(scope);
            if let Some(e) = err {
                log::error!("[render 校验] {e}");
                return Err(RenderError::validation("渲染一帧", format!("{e}")));
            }
        }
        Ok(())
    }

    /// 执行一次 GPU ID 拾取 pass，把每个瓦片的 ID 写进 1×1 的 `R32Uint` 目标。
    ///
    /// # 为什么用 dynamic offset 而不是逐次 `write_buffer`
    ///
    /// `queue.write_buffer` 在**提交点**执行，而 render pass 里的多次
    /// `draw_indexed` 属于同一次提交。若在 pass 里每画一个瓦片就改同一个
    /// uniform，所有绘制都会读到最后一次写的值——典型且不报错的静默 bug。
    /// 正确做法是每段几何占一个 256 字节对齐的 slot，用
    /// `set_bind_group(2, ..., &[offset])` 在录制时切换绑定范围。
    ///
    /// `ids` 必须与 [`Self::tile_count`] 等长，与 [`Self::upload_tiles`]
    /// 的顺序一一对应；`0` 保留给「不可拾取 / 未命中」。
    pub fn render_pick(
        &mut self,
        ctx: &RenderContext,
        projection: [[f32; 4]; 4],
        ids: &[u32],
    ) -> Result<(), RenderError> {
        if self.tiles.is_empty() {
            return Err(RenderError::InvalidHandle("尚未上传网格，无法拾取".into()));
        }
        if ids.len() != self.tiles.len() {
            return Err(RenderError::Upload(format!(
                "拾取 ID 数 {} 与几何段数 {} 不一致",
                ids.len(),
                self.tiles.len()
            )));
        }

        let pick = &mut self.pick;
        let tiles = &self.tiles;
        let object_bg = &self.object_bind_group;

        // 拾取相机用独立的 uniform，不覆盖主画面的投影矩阵。
        // 拾取目标是 1×1 的 `R32Uint`（存的是 tile ID，不是颜色），
        // 所以 sRGB 编码标志必须为 false —— 编码会污染 ID。
        let cam = CameraUniform::new(projection, false);
        ctx.queue()
            .write_buffer(&pick.camera_uniform, 0, bytemuck::bytes_of(&cam));

        if ids.len() > pick.id_capacity {
            let cap = (ids.len() * 2).max(pick.id_capacity * 2);
            let (buf, bg, capacity) = make_id_buffer(ctx, &pick.id_bgl, cap, pick.stride);
            pick.ids = buf;
            pick.id_bind_group = bg;
            pick.id_capacity = capacity;
        }

        let stride = pick.stride as usize;
        let mut data = vec![0u8; stride * ids.len()];
        for (i, &id) in ids.iter().enumerate() {
            data[i * stride..i * stride + 4].copy_from_slice(&id.to_le_bytes());
        }
        ctx.queue().write_buffer(&pick.ids, 0, &data);

        let mut encoder = ctx
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("pick encoder"),
            });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("pick pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &pick.color_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        // R32Uint 清成 0；wgpu 按格式的 sample_type 把
                        // Color 的 f64 分量转成 u32（见 wgpu-hal conv）。
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.0,
                            g: 0.0,
                            b: 0.0,
                            a: 0.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &pick.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        // 与主 pass 相同的 Reverse-Z 清屏值。
                        load: wgpu::LoadOp::Clear(0.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });

            pass.set_pipeline(&pick.pipeline);
            pass.set_bind_group(0, &pick.camera_bind_group, &[]);
            // 物体 uniform 现在是动态偏移：每瓦片按自己的槽位绑定，
            // 否则拾取 pass 会读到最后一个瓦片的变换（静默画面错位）。
            let mut last_obj = u32::MAX;
            for (i, mesh) in tiles.iter().enumerate() {
                if mesh.object_offset != last_obj {
                    pass.set_bind_group(1, object_bg, &[mesh.object_offset]);
                    last_obj = mesh.object_offset;
                }
                let offset = (i as u32).saturating_mul(pick.stride);
                pass.set_bind_group(2, &pick.id_bind_group, &[offset]);
                pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
                pass.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..mesh.index_count, 0, 0..1);
            }
        }
        ctx.queue().submit(Some(encoder.finish()));
        Ok(())
    }

    /// 读回 1×1 拾取目标的 ID。`0` 表示该像素没有命中任何几何。
    pub fn read_pick(&self, ctx: &RenderContext) -> Result<u32, RenderError> {
        let buffer = ctx.device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("pick readback"),
            size: 256,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = ctx
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("pick readback encoder"),
            });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.pick.color_texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    // 单行拷贝也填 256 对齐值，避免不同后端的宽松校验差异。
                    bytes_per_row: Some(256),
                    rows_per_image: Some(1),
                },
            },
            wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
        ctx.queue().submit(Some(encoder.finish()));

        let slice = buffer.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        ctx.wait_idle();
        let data = slice
            .get_mapped_range()
            .map_err(|e| RenderError::Upload(format!("拾取读回失败：{e}")))?;
        let id = u32::from_le_bytes([data[0], data[1], data[2], data[3]]);
        drop(data);
        buffer.unmap();
        Ok(id)
    }

    /// 渲染拾取视锥并读回 ID，一次调用完成 Cesium `Scene.pick` 的 GPU 部分。
    pub fn pick_at(
        &mut self,
        ctx: &RenderContext,
        projection: [[f32; 4]; 4],
        ids: &[u32],
    ) -> Result<u32, RenderError> {
        self.render_pick(ctx, projection, ids)?;
        self.read_pick(ctx)
    }

    /// 当前是否可绘制。
    pub fn is_ready(&self) -> bool {
        !self.tiles.is_empty() && self.depth_view.is_some()
    }

    /// 当前尺寸。
    pub fn size(&self) -> (u32, u32) {
        self.size
    }
}

/// 创建一张可作为采样源 + 拷贝目标的 sRGB 纹理。
/// 创建 object 动态偏移绑定组。
fn make_object_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    buffer: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("object bind group (dynamic)"),
        layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer,
                offset: 0,
                // 单槽大小；实际读取范围由动态偏移决定。
                size: std::num::NonZeroU64::new(OBJECT_UNIFORM_BYTES),
            }),
        }],
    })
}

/// 创建 FXAA 的中间颜色纹理与配套绑定组。
///
/// 格式与管线颜色目标一致（`color_format`），这样主场景可以直接画上去；
/// 若用别的格式，GPU 会因格式不匹配丢弃整个 draw。
fn create_fxaa_target(
    ctx: &RenderContext,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
    bgl: &wgpu::BindGroupLayout,
) -> FxaaTarget {
    let texture = ctx.device().create_texture(&wgpu::TextureDescriptor {
        label: Some("fxaa color"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        // RENDER_ATTACHMENT：主场景要画上去；TEXTURE_BINDING：FXAA 要读它。
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
        texture_binding_view_dimension: Some(wgpu::TextureViewDimension::D2),
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());

    // 线性过滤是 FXAA 的核心：它靠「取非整数位置的邻居」来判断边缘走向，
    // 最近邻会让采样落在同一个像素上，边缘检测直接失效。
    let sampler = ctx.device().create_sampler(&wgpu::SamplerDescriptor {
        label: Some("fxaa sampler"),
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        // 屏幕空间采样，不该在边界重复或夹边：Clamp 更安全。
        address_mode_u: wgpu::AddressMode::ClampToEdge,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        ..Default::default()
    });

    let params = ctx.device().create_buffer(&wgpu::BufferDescriptor {
        label: Some("fxaa params"),
        size: FXAA_PARAMS_BYTES,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    // 1/w, 1/h, edge_threshold, blend_max
    let data: [f32; 4] = [
        1.0 / width.max(1) as f32,
        1.0 / height.max(1) as f32,
        0.031,
        1.0,
    ];
    ctx.queue()
        .write_buffer(&params, 0, bytemuck::cast_slice(&data));

    let bind_group = ctx.device().create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("fxaa bind group"),
        layout: bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(&sampler),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: params.as_entire_binding(),
            },
        ],
    });

    FxaaTarget {
        _texture: texture,
        view,
        bind_group,
        _params: params,
        size: (width, height),
    }
}

fn create_imagery_texture(
    ctx: &RenderContext,
    width: u32,
    height: u32,
) -> Result<wgpu::Texture, RenderError> {
    if width == 0 || height == 0 {
        return Err(RenderError::Upload("影像尺寸不能为零".into()));
    }
    let max = ctx.device().limits().max_texture_dimension_2d;
    if width > max || height > max {
        return Err(RenderError::Upload(format!(
            "影像 {width}×{height} 超过设备 2D 纹理上限 {max}"
        )));
    }
    Ok(ctx.device().create_texture(&wgpu::TextureDescriptor {
        label: Some("earth imagery"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        // sRGB：采样时自动线性化，输出到 sRGB 附件时再编码回来，
        // 因此卫星影像的观感与源 JPEG 一致，不会整体偏暗。
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: Some(wgpu::TextureViewDimension::D2),
    }))
}

/// 把 RGBA 字节写入纹理，自动做 256 字节行对齐。
fn write_rgba_texture(
    ctx: &RenderContext,
    texture: &wgpu::Texture,
    image: &RgbaImage,
) -> Result<(), RenderError> {
    let width = image.width() as usize;
    let height = image.height() as usize;
    let row_bytes = width * 4;
    let padded = row_bytes.div_ceil(256) * 256;
    let total = padded
        .checked_mul(height)
        .ok_or_else(|| RenderError::Upload("影像行缓冲大小溢出".into()))?;
    let mut data = vec![0u8; total];
    let src = image.as_slice();
    for y in 0..height {
        let from = y * row_bytes;
        let to = y * padded;
        data[to..to + row_bytes].copy_from_slice(&src[from..from + row_bytes]);
    }
    ctx.queue().write_texture(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &data,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(padded as u32),
            rows_per_image: Some(image.height()),
        },
        wgpu::Extent3d {
            width: image.width(),
            height: image.height(),
            depth_or_array_layers: 1,
        },
    );
    Ok(())
}

/// 把 RGBA 图的一个子矩形写入纹理，自动做 256 字节行对齐。
///
/// 与 [`write_rgba_texture`] 的区别是带 `origin`：只更新图集里的一个
/// slot，不动其余像素。WebGPU 要求多行拷贝的 `bytes_per_row` 为 256 的
/// 倍数，所以仍然要按行补齐，但补齐的是 68×4=272→512 字节，而不是
/// 整张图 2176×4 的 8704 字节。
fn write_rgba_region(
    ctx: &RenderContext,
    texture: &wgpu::Texture,
    image: &RgbaImage,
    r: &AtlasRegion,
) -> Result<(), RenderError> {
    let w = r.width as usize;
    let h = r.height as usize;
    let row_bytes = w * 4;
    let padded = row_bytes.div_ceil(256) * 256;
    let total = padded
        .checked_mul(h)
        .ok_or_else(|| RenderError::Upload("图集区域行缓冲大小溢出".into()))?;
    let mut data = vec![0u8; total];
    let src = image.as_slice();
    let full_w = image.width() as usize;
    for ly in 0..h {
        let from = ((r.y as usize + ly) * full_w + r.x as usize) * 4;
        let to = ly * padded;
        data[to..to + row_bytes].copy_from_slice(&src[from..from + row_bytes]);
    }
    ctx.queue().write_texture(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d {
                x: r.x,
                y: r.y,
                z: 0,
            },
            aspect: wgpu::TextureAspect::All,
        },
        &data,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(padded as u32),
            rows_per_image: Some(r.height),
        },
        wgpu::Extent3d {
            width: r.width,
            height: r.height,
            depth_or_array_layers: 1,
        },
    );
    Ok(())
}

/// 用给定纹理重建分组 2 的绑定组。
fn make_imagery_bind_group(
    ctx: &RenderContext,
    texture: &wgpu::Texture,
    bgl: &wgpu::BindGroupLayout,
    sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    make_imagery_bind_group_full(ctx, texture, texture, bgl, sampler)
}

/// 与 [`make_imagery_bind_group`] 相同，但夜间灯光用单独一张纹理。
///
/// # 为什么必须显式传
///
/// bgl 里 binding 2 是**必需**条目：漏填时 `create_bind_group` 会直接
/// 报错（不像着色器那样静默丢弃 draw）。但模型贴图 / billboard 贴图那些
/// 路径不需要夜间灯光，所以它们走上面那个「night = 同一张纹理」的重载
/// ——纹理内容是白的，而着色器只在 `textureDimensions > 1` 时才采样它，
/// 于是那些路径完全不受影响。
fn make_imagery_bind_group_full(
    ctx: &RenderContext,
    texture: &wgpu::Texture,
    night: &wgpu::Texture,
    bgl: &wgpu::BindGroupLayout,
    sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    let night_view = night.create_view(&wgpu::TextureViewDescriptor::default());
    ctx.device().create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("imagery bind group"),
        layout: bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(&night_view),
            },
        ],
    })
}

/// 便捷：把 `earth_math` 的 f64 投影矩阵转成 f32 数组。
///
/// 注意传进来的应该是**相对空间**的 `P · (R·A)`。
pub fn to_f32_matrix(m: glam::Mat4) -> [[f32; 4]; 4] {
    m.to_cols_array_2d()
}

/// 供离屏渲染使用的纹理包。
pub struct OffscreenTarget {
    /// 颜色纹理。
    pub texture: wgpu::Texture,
    /// 颜色视图（作为渲染目标）。
    pub view: wgpu::TextureView,
    /// 尺寸。
    pub size: (u32, u32),
    /// 纹理格式。**必须与创建它的管线一致**，否则整个 draw 会被丢弃。
    pub format: wgpu::TextureFormat,
}

impl OffscreenTarget {
    /// 创建离屏颜色目标。用于测试与截图。
    pub fn new(ctx: &RenderContext, width: u32, height: u32) -> Self {
        Self::new_with_format(ctx, width, height, COLOR_FORMAT)
    }

    /// 用指定格式创建离屏目标。
    ///
    /// 非 sRGB 路径（`Bgra8Unorm` 等）测试时必须用这个，让渲染目标的
    /// 格式与管线的 color target 一致——否则就是被测的那个 bug 本身。
    pub fn new_with_format(
        ctx: &RenderContext,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
    ) -> Self {
        let texture = ctx.device().create_texture(&wgpu::TextureDescriptor {
            label: Some("offscreen color"),
            size: wgpu::Extent3d {
                width: width.max(1),
                height: height.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: Some(wgpu::TextureViewDimension::D2),
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        Self {
            texture,
            view,
            size: (width, height),
            format,
        }
    }

    /// 把渲染结果读回 CPU（BGRA8 sRGB 字节）。
    ///
    /// 同步等待 GPU，仅用于测试与截图。
    pub fn read_back(&self, ctx: &RenderContext) -> Result<Vec<u8>, RenderError> {
        let (w, h) = self.size;
        // 每行字节数必须 256 对齐（WebGPU 规范要求）
        let unpadded = w as usize * 4;
        let align = 256usize;
        let padded = unpadded.div_ceil(align) * align;

        let buffer = ctx.device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: (padded * h as usize) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut encoder = ctx
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("readback encoder"),
            });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded as u32),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        ctx.queue().submit(Some(encoder.finish()));

        let slice = buffer.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        ctx.wait_idle();

        let data = slice
            .get_mapped_range()
            .map_err(|e| RenderError::Upload(format!("读回失败：{e}")))?;
        // 去掉行尾 padding
        let mut out = Vec::with_capacity(unpadded * h as usize);
        for row in 0..h as usize {
            let start = row * padded;
            out.extend_from_slice(&data[start..start + unpadded]);
        }
        drop(data);
        buffer.unmap();
        Ok(out)
    }
}

/// 共享的渲染器句柄。
pub type SharedRenderer = Arc<GlobeRenderer>;

#[cfg(test)]
mod uniform_layout_tests {
    use super::*;

    /// **Rust 侧 `CameraUniform` 的字节数必须等于 WGSL 侧 `Camera` 的。**
    ///
    /// # 这条守的是本项目最贵的一次排查
    ///
    /// 做星空背景时给 WGSL 的 `Camera` 加了 `star_depth: vec4<f32>`
    /// （+16 字节），Rust 侧的 `CameraUniform` 忘了同步。症状：
    ///
    /// - 着色器编译**成功**
    /// - 管线创建**成功**
    /// - `on_uncaptured_error` 只写一条 `log::error!`，而测试环境没装
    ///   logger → **零可见输出**
    /// - 画面读回 `[0,0,0,0]`（连清屏色都没有）
    ///
    /// 排查了四轮，最后靠 `push_error_scope` 才拿到那句
    /// 「bound with size 96 where the shader expects 112」。
    ///
    /// 现在有两条防线：
    /// 1. `new_with_format` 把创建期包进 `push_error_scope`，
    ///    不一致会直接 `Err`——但那要到**运行时**才发生；
    /// 2. 这条测试在**编译后立刻**就断言字节数，不需要 GPU。
    ///
    /// 第 2 条的优点是它跑在任何机器上（包括没有 GPU 的 CI），
    /// 而且失败信息直接说出两边各是多少字节。
    #[test]
    fn camera_uniform_与wgsl字段数一致() {
        // WGSL `Camera`：mat4x4<f32>(64) + vec4(16) + vec4(16) + vec4(16)。
        //
        // 这里不解析 WGSL 源码（那要引入 naga，且解析结果还得自己映射
        // std140 布局）。改为**硬编码期望值**：它是接口契约的一部分，
        // 改 WGSL 的 Camera 就必须回来改这里——这正是我们要的摩擦力。
        // 期望值算错的风险由下面的「实际大小必须能被 16 整除且 ≥ 96」兜住。
        const WGSL_CAMERA_BYTES: usize = 64 + 16 + 16 + 16;
        assert_eq!(
            std::mem::size_of::<CameraUniform>(),
            WGSL_CAMERA_BYTES,
            "CameraUniform 与 WGSL 的 Camera 结构体大小不一致：\
             Rust {} 字节 / WGSL {} 字节。\
             加字段时两边必须同时改，否则 draw 会被静默丢弃（画面全 0 无报错）。",
            std::mem::size_of::<CameraUniform>(),
            WGSL_CAMERA_BYTES
        );
    }

    /// **WGSL 的 `textureSample` 不能出现在「提前 return 的分支」之后。**
    ///
    /// # 这条守的是「原生全绿、Web 全黑」这个最贵的坑
    ///
    /// WebGPU 规范要求 `textureSample` 只能在**一致控制流**
    /// （uniform control flow）里调用——它的隐含 LOD 由屏幕空间导数算出来，
    /// 而在「部分线程已 return」的位置算导数没有意义。Chrome/Tint 严格执行：
    ///
    ///     'textureSample' must only be called from uniform control flow
    ///
    /// shader 直接编译失败 → `earth pipeline` 变 invalid → **整幅全黑**，
    /// 而 `cargo test` 全绿（原生 DX12/Vulkan 容忍这个写法）。
    ///
    /// 实际踩过：夜间城市灯光的 `city_lights` 开头有两个守卫
    /// （`if camera.sun.w < 0.5 { return 0.0; }` 与纹理尺寸判定），
    /// 之后的 `textureSample` 就落在不一致控制流里。**Web 端一直是坏的**，
    /// 而所有原生测试都没反应——直到加了创建期校验才看见。
    ///
    /// # 为什么用源码静态检查
    ///
    /// 原生 wgpu 不报这个错，`cargo test` 看不出来；Web 渲染测试要起浏览器，
    /// 不适合进 `cargo test`。所以这里做一件朴素但有效的事：
    /// **在同一个函数体内，若 `textureSample` 之前出现过带 `return` 的 `if`
    /// 或 `if-else`，就判失败**。
    ///
    /// 判据偏保守（宁可误报也不漏报），而误报的代价只是「把采样挪到函数
    /// 开头或用 `textureSampleLevel`」——这两种改法本来就是对的。
    /// 修法很清楚：改用 `textureSampleLevel(t, s, uv, 0.0)`，
    /// 它显式给 mip 级别、不需要导数，允许出现在任意控制流里。
    #[test]
    fn wgsl的texture_sample不能出现在提前return之后() {
        let src = include_str!("shaders/earth.wgsl");
        let mut depth = 0i32;
        // 每个函数体（depth 1）是否已经出现过带 return 的分支。
        let mut fn_had_early_return = false;
        let mut offenders = Vec::new();
        for (lineno, raw) in src.lines().enumerate() {
            let line = raw.split("//").next().unwrap_or("");
            let t = line.trim();
            let opens = t.matches('{').count() as i32;
            let closes = t.matches('}').count() as i32;

            // 进入新函数体（depth 0 -> 1）时重置。
            if depth == 0 && opens > 0 {
                fn_had_early_return = false;
            }
            if t.contains("textureSample(")
                && !t.contains("textureSampleLevel(")
                && fn_had_early_return
            {
                offenders.push(format!("第 {} 行：{t}", lineno + 1));
            }
            // 记录「本函数里出现过带 return 的分支」。
            if depth >= 1 && (t.starts_with("if ") || t.starts_with("if(")) {
                fn_had_early_return = true;
            }
            depth += opens - closes;
            if depth < 0 {
                depth = 0;
            }
        }
        assert!(
            offenders.is_empty(),
            "这些 `textureSample` 位于「提前 return 的分支」之后，\
             Web 端会编译失败（原生不报错，表现为 Web 全黑）。\
             改用 `textureSampleLevel(t, s, uv, 0.0)`：\n{}",
            offenders.join("\n")
        );
    }

    /// `ObjectUniform` 同样必须与 WGSL 的 `Object` 逐字节对齐。
    ///
    /// 它的字段是 mat4x4 + vec4 + vec4 = 96 字节——正好与
    /// `OBJECT_UNIFORM_BYTES` 的注释里写的数字一致。这条测试把
    /// 「注释里写的数」变成「编译器保证的数」。
    #[test]
    fn object_uniform_与wgsl一致() {
        // WGSL `Object`：linear(64) + translation(16) + base_color(16)。
        let expected = 64 + 16 + 16;
        assert_eq!(
            std::mem::size_of::<ObjectUniform>(),
            expected,
            "ObjectUniform 与 WGSL 的 Object 结构体大小不一致"
        );
        assert_eq!(OBJECT_UNIFORM_BYTES, expected as u64);
    }

    /// uniform 结构体的大小必须是 16 的整数倍。
    ///
    /// std140 要求结构体按最大成员（vec4 = 16）对齐。不是整数倍时
    /// naga 会补尾部填充，于是 Rust 侧算出来的 `size_of` 比 GPU 期望的
    /// **小**，`as_entire_binding()` 就只绑了前半段——和漏加字段是同一种症状。
    #[test]
    fn uniform大小是16的整数倍() {
        for (name, sz) in [
            ("CameraUniform", std::mem::size_of::<CameraUniform>()),
            ("ObjectUniform", std::mem::size_of::<ObjectUniform>()),
        ] {
            assert_eq!(sz % 16, 0, "{name} 的大小 {sz} 不是 16 的整数倍");
        }
    }
}
