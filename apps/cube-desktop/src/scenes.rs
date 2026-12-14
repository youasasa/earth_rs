//! 分阶段示例场景：每个 VSG 阶段一个，可肉眼验证。
//!
//! # 为什么要有这个
//!
//! 单测只能验证「数值对不对」，验证不了「看起来对不对」。每个阶段都要
//! 有能直接看到效果的东西，否则「做对了」只是自我感觉。
//!
//! 用法：`cargo run -p cube-desktop -- --scene <名字>`
//!
//! | 名字 | 验证什么 | 该看到什么 |
//! | --- | --- | --- |
//! | `cube` | 基础渲染 | 一个转动的橙褐色立方体，三面明暗分明 |
//! | `materials` | 阶段 B/C 材质 | 一排立方体，**颜色各不相同**（红/绿/蓝/白/紫）|
//! | `unlit` | 阶段 C 无光照 | 左边立方体受光照、右边**自发光的紫红**不受影响 |
//! | `culling` | 阶段 D 剔除 | 一圈立方体，**只有屏幕内的被画**（转相机看边缘）|
//! | `lights` | 阶段 E 光源节点 | 一个立方体 + **跟随变换的灯**（关掉灯会变暗）|
//! | `matte` | 阶段 E 材质+光源 | 三个立方体，不同材质对同一盏灯反应不同 |

use glam::{DMat4, DVec3, Vec4};
use render_core::{
    Geometry, Handle, Light, Material, Node, Payload, PhongMaterial, Resources, Scene,
};

/// 一个场景及其需要动画的节点。
pub struct DemoScene {
    /// 场景。
    pub scene: Scene,
    /// 资源表。
    pub resources: Resources,
    /// 需要绕 Y 轴自转的节点。
    pub spinners: Vec<Handle>,
    /// 相机初始位置。
    pub eye: DVec3,
    /// 相机初始目标。
    pub target: DVec3,
    /// 一句话说明（打印到 log，也显示在标题栏）。
    pub description: &'static str,
    /// 每个 spinner 的**初始相位偏移**（弧度）。
    ///
    /// # 为什么需要
    ///
    /// 所有立方体同步自转时，它们在任何时刻都处于同一姿态——`lights`
    /// 场景的三个立方体于是"看起来一样的明暗"，统计亮度跨度只有
    /// 11~14，图像上难以分辨面向。
    ///
    /// 给每个错开 120°，任意时刻总有两三个面处于不同朝向。
    pub spin_offsets: Vec<f64>,
}

/// 可用的场景名（供 `--help` 和错误提示）。
pub const SCENE_NAMES: &[&str] = &[
    "cube",
    "materials",
    "unlit",
    "culling",
    "lights",
    "matte",
    "texture",
];

/// 搭一个场景。
///
/// 未知名字时回退到 `cube` 并打警告——示例程序不该因为参数写错就退出。
pub fn build(name: &str) -> DemoScene {
    match name {
        "texture" => texture_demo(),
        "materials" => materials_demo(),
        "unlit" => unlit_demo(),
        "culling" => culling_demo(),
        "lights" => lights_demo(),
        "matte" => matte_demo(),
        other => {
            if other != "cube" {
                log::warn!(
                    "未知场景「{other}」，可用的：{}。回退到 cube。",
                    SCENE_NAMES.join(", ")
                );
            }
            cube_demo()
        }
    }
}

// ---------------------------------------------------------------------------
// 纹理：棋盘格贴图
// ---------------------------------------------------------------------------

/// 生成一张棋盘格 RGBA8 纹理。
///
/// # 为什么用棋盘格而不是纯色
///
/// 纯色只能验证「纹理通道通不通」，看不出 **UV 是否正确**。
/// 棋盘格的格子边界能直接暴露三类问题：
///
/// - UV 上下颠倒（格子错位）
/// - UV 缩放错（格子大小不均）
/// - 采样器寻址错（边缘出现拉伸条纹）
fn checker_texture(size: u32, cells: u32) -> render_core::TextureMeta {
    let cell_px = size / cells;
    let mut data = Vec::with_capacity((size * size * 4) as usize);
    for y in 0..size {
        for x in 0..size {
            let dark = ((x / cell_px) + (y / cell_px)).is_multiple_of(2);
            if dark {
                // 深蓝灰，与背景区分开。
                data.extend_from_slice(&[40, 60, 90, 255]);
            } else {
                // 暖白。
                data.extend_from_slice(&[235, 220, 190, 255]);
            }
        }
    }
    render_core::TextureMeta {
        width: size,
        height: size,
        format: render_gpu::TextureFormat::Rgba8UnormSrgb,
        data,
        sampler: render_core::TextureSampler::for_imagery_tile(),
    }
}

/// 建一个**空的 3D Tiles 场景**（给调度器用）。
///
/// # 为什么不再一次性加载
///
/// `--tiles` 现在走**调度器**：按 SSE 只加载可见瓦片。
/// 一次性把整棵树读进来会：
/// 1. 和调度器重复加载（同一瓦片读两次）
/// 2. 失去「按需加载」的意义
///
/// 所以这里只建**空场景 + 相机位置**（从 tileset 的根包围球算）。
/// 瓦片由 `TilesRuntime::update` 每帧按需加载。
pub fn empty_tiles_scene(dir: &str) -> Option<DemoScene> {
    // 用根包围球算相机位置：从球外看过去。
    let (center, radius) = render_tiles3d::read_tileset_root_sphere(std::path::Path::new(dir))?;
    let c = DVec3::new(center[0], center[1], center[2]);

    let mut scene = Scene::new();
    add_lights(&mut scene);

    Some(DemoScene {
        scene,
        resources: Resources::new(),
        spinners: Vec::new(),
        eye: c + DVec3::new(radius * 0.5, radius * 0.3, radius * 0.8),
        target: c,
        description: "3D Tiles（调度器）",
        spin_offsets: Vec::new(),
    })
}

/// 加载一个 3D Tiles 目录（读 `tileset.json` + 所有 b3dm）。
///
/// # 一次性加载整棵树
///
/// 这是**加载器**不是调度器：一次性把所有瓦片读进来画出来。
/// 真正的按需调度要等瓦片调度器（那是另一层）。
///
/// # 相机
///
/// 3D Tiles 的坐标是 **ECEF 米**（地球中心为原点），
/// 远处的瓦片可能在几千公里外。这里用「所有顶点的包围盒中心」
/// 当观察目标、包围盒尺寸 × 2 当距离。
#[allow(dead_code)]
/// 一次性加载整个 tileset（保留：离线预览/调试用；`--tiles` 走调度器）。
pub fn load_tileset(dir: &str) -> Option<DemoScene> {
    let path = std::path::Path::new(dir);
    let loaded = match render_tiles3d::load_tileset(path) {
        Ok(l) => l,
        Err(e) => {
            log::error!("3D Tiles 加载失败：{e}");
            return None;
        }
    };

    log::info!(
        "3D Tiles：{} 瓦片访问 / {} 内容加载 / {} 跳过 / {} 几何",
        loaded.stats.tiles_visited,
        loaded.stats.contents_loaded,
        loaded.stats.skipped,
        loaded.resources.geometry_count()
    );
    for e in &loaded.stats.errors {
        log::warn!("  跳过：{e}");
    }

    // 求包围盒：遍历所有顶点位置。
    let mut min = DVec3::splat(f64::INFINITY);
    let mut max = DVec3::splat(f64::NEG_INFINITY);
    let mut any = false;
    for (_, g) in loaded.resources.geometries() {
        for v in &g.vertices {
            let p = DVec3::new(
                v.position[0] as f64,
                v.position[1] as f64,
                v.position[2] as f64,
            );
            min = min.min(p);
            max = max.max(p);
            any = true;
        }
    }
    if !any {
        min = DVec3::splat(-1.0);
        max = DVec3::splat(1.0);
    }
    let center = (min + max) * 0.5;
    let extent = ((max - min).length()).max(1e-6);

    let mut scene = loaded.scene;
    add_lights(&mut scene);

    Some(DemoScene {
        scene,
        resources: loaded.resources,
        spinners: Vec::new(),
        // 从包围盒外看过去。
        eye: center + DVec3::new(extent * 0.3, extent * 0.2, extent * 0.9),
        target: center,
        description: "3D Tiles",
        spin_offsets: Vec::new(),
    })
}

/// 加载一个真实的 glTF / GLB 文件。
///
/// # 坐标系
///
/// glTF 是 **Y-up**，我们的场景也是 Y-up（相机 `eye=(2.2,1.6,3.0)`），
/// **无需转换**。
///
/// 对照 VSG：它默认 Z-up，所以要多一层 `rootTransform`
/// （`vsgXchange/src/gltf/Builder.cpp:1926` → `Y_UP→Z_UP` 矩阵）。
///
/// # 相机
///
/// 模型的包围盒未知，用「顶点坐标极值的最大绝对值 × 3」当观察距离，
/// 保证无论模型多大都装得进画面。
pub fn load_model(path: &str) -> Option<DemoScene> {
    let bytes = std::fs::read(path).ok()?;
    let dir = std::path::Path::new(path).parent();

    let loaded = if path.to_ascii_lowercase().ends_with(".glb") {
        render_gltf::load_glb(&bytes, dir)
    } else {
        let text = std::str::from_utf8(&bytes).ok()?;
        render_gltf::load_gltf_json(text, dir)
    };

    let loaded = match loaded {
        Ok(l) => l,
        Err(e) => {
            log::error!("glTF 加载失败：{e}");
            return None;
        }
    };

    // 用顶点极值估一个观察距离。
    let mut extent: f64 = 0.0;
    for (_, g) in loaded.resources.geometries() {
        for v in &g.vertices {
            for c in [v.position[0], v.position[1], v.position[2]] {
                extent = extent.max((c as f64).abs());
            }
        }
    }
    if extent < 1e-6 {
        extent = 1.0;
    }
    let dist = extent * 3.0;

    let mut scene = loaded.scene;
    add_lights(&mut scene);

    log::info!(
        "模型：{} 个几何、{} 顶点、观察距离 {:.3}",
        loaded.resources.geometry_count(),
        loaded
            .resources
            .geometries()
            .map(|(_, g)| g.vertices.len())
            .sum::<usize>(),
        dist
    );

    Some(DemoScene {
        scene,
        resources: loaded.resources,
        spinners: Vec::new(),
        eye: DVec3::new(dist * 0.6, dist * 0.5, dist),
        target: DVec3::ZERO,
        description: "glTF 模型",
        spin_offsets: Vec::new(),
    })
}

fn texture_demo() -> DemoScene {
    let mut scene = Scene::new();
    let mut resources = Resources::new();
    add_lights(&mut scene);

    // **材质给纯白**：白色 × 纹理色 = 纹理色，看到的就是贴图本身。
    let mat = resources.add_material(Material::solid(Vec4::new(1.0, 1.0, 1.0, 1.0)));
    let tex = resources.add_texture(checker_texture(256, 8));

    let geo = resources
        .add_geometry(Geometry {
            material: mat,
            texture: Some(tex),
            ..render_core::unit_cube()
        })
        .expect("立方体几何合法");
    let cube = scene.add_child_with_radius(
        scene.root(),
        Node {
            payload: Some(Payload::Geometry(geo)),
            name: "textured_cube".into(),
            ..Default::default()
        },
        render_core::unit_cube().bounding_radius(),
    );

    DemoScene {
        scene,
        resources,
        spinners: vec![cube],
        eye: DVec3::new(2.2, 1.6, 3.0),
        target: DVec3::ZERO,
        description: "纹理：棋盘格贴图（验证 UV 与采样器）",
        spin_offsets: vec![0.0],
    }
}

// ---------------------------------------------------------------------------
// 共用工具
// ---------------------------------------------------------------------------

/// 加一盏太阳 + 一盏环境光（都是**场景图节点**）。
fn add_lights(scene: &mut Scene) {
    scene.add(Node {
        payload: Some(Payload::Light(Light::sun())),
        name: "sun".into(),
        ..Default::default()
    });
    scene.add(Node {
        payload: Some(Payload::Light(Light::ambient())),
        name: "ambient".into(),
        ..Default::default()
    });
}

/// 加一个立方体到场景，返回节点句柄。
///
/// `radius` 用 `unit_cube()` 的包围球——**剔除需要它**，
/// 不填（=0）时该物体永远不会被剔除。
fn add_cube(
    scene: &mut Scene,
    resources: &mut Resources,
    mat: Handle,
    translate: DVec3,
    name: &str,
) -> Handle {
    let geo = resources
        .add_geometry(Geometry {
            material: mat,
            ..render_core::unit_cube()
        })
        .expect("立方体几何合法");
    scene.add_child_with_radius(
        scene.root(),
        Node {
            local_transform: DMat4::from_translation(translate),
            payload: Some(Payload::Geometry(geo)),
            name: name.into(),
            ..Default::default()
        },
        render_core::unit_cube().bounding_radius(),
    )
}

// ---------------------------------------------------------------------------
// 基础：一个立方体
// ---------------------------------------------------------------------------

fn cube_demo() -> DemoScene {
    let mut scene = Scene::new();
    let mut resources = Resources::new();
    add_lights(&mut scene);

    let mat = resources.add_material(Material::solid(Vec4::new(0.85, 0.55, 0.28, 1.0)));
    let cube = add_cube(&mut scene, &mut resources, mat, DVec3::ZERO, "cube");

    DemoScene {
        scene,
        resources,
        spinners: vec![cube],
        eye: DVec3::new(2.2, 1.6, 3.0),
        target: DVec3::ZERO,
        description: "基础渲染：一个立方体，三面明暗分明",
        spin_offsets: vec![0.0],
    }
}

// ---------------------------------------------------------------------------
// 阶段 B/C：材质
// ---------------------------------------------------------------------------

/// **材质真的生效**：一排立方体，颜色各不相同。
///
/// 如果材质没接进管线（阶段 C 之前的样子），它们会**全是同一个橙褐色**
/// ——着色器里写死的那个值。
fn materials_demo() -> DemoScene {
    let mut scene = Scene::new();
    let mut resources = Resources::new();
    add_lights(&mut scene);

    // 五种差异极大的颜色，肉眼一眼能分辨。
    let colors = [
        ("红", Vec4::new(0.9, 0.15, 0.12, 1.0)),
        ("绿", Vec4::new(0.15, 0.85, 0.25, 1.0)),
        ("蓝", Vec4::new(0.15, 0.3, 0.95, 1.0)),
        ("白", Vec4::new(0.95, 0.95, 0.95, 1.0)),
        ("紫", Vec4::new(0.7, 0.2, 0.9, 1.0)),
    ];
    let mut spinners = Vec::new();
    for (i, (name, c)) in colors.iter().enumerate() {
        let mat = resources.add_material(Material::solid(*c));
        // 沿 X 轴排开，间距 1.4（立方体边长 1，留缝）。
        let x = (i as f64 - 2.0) * 1.4;
        let h = add_cube(
            &mut scene,
            &mut resources,
            mat,
            DVec3::new(x, 0.0, 0.0),
            name,
        );
        spinners.push(h);
    }

    DemoScene {
        scene,
        resources,
        spinners,
        eye: DVec3::new(0.0, 3.2, 8.5),
        target: DVec3::ZERO,
        description: "材质（阶段 B/C）：五色立方体。若是同色说明材质没接进管线",
        spin_offsets: vec![0.0; 5],
    }
}

// ---------------------------------------------------------------------------
// 阶段 C：无光照材质
// ---------------------------------------------------------------------------

/// **`Material::unlit` 不受光照影响**：左边受光、右边自发光。
fn unlit_demo() -> DemoScene {
    let mut scene = Scene::new();
    let mut resources = Resources::new();
    add_lights(&mut scene);

    // 左：普通材质（受光，明暗随朝向变化）。
    let lit = resources.add_material(Material::solid(Vec4::new(0.85, 0.55, 0.28, 1.0)));
    let left = add_cube(
        &mut scene,
        &mut resources,
        lit,
        DVec3::new(-1.3, 0.0, 0.0),
        "lit",
    );
    // 右：自发光（颜色恒定，与朝向无关）。
    let unlit = resources.add_material(Material::unlit(Vec4::new(0.85, 0.2, 0.85, 1.0)));
    let right = add_cube(
        &mut scene,
        &mut resources,
        unlit,
        DVec3::new(1.3, 0.0, 0.0),
        "unlit",
    );

    DemoScene {
        scene,
        resources,
        spinners: vec![left, right],
        eye: DVec3::new(0.0, 2.4, 7.0),
        target: DVec3::ZERO,
        description: "无光照材质（阶段 C）：左边随朝向明暗变化，右边紫红恒定不变",
        spin_offsets: vec![0.0, 0.0],
    }
}

// ---------------------------------------------------------------------------
// 阶段 D：视锥剔除
// ---------------------------------------------------------------------------

/// **视锥剔除**：一圈立方体，只有视野内的被画。
///
/// 验证方法：把相机转向边缘，视野外的立方体应该**完全不出现**（不是
/// 画在画面外，而是根本没进绘制列表）。标题栏的 `tri` 数会随着视野
/// 里立方体数量变化。
fn culling_demo() -> DemoScene {
    let mut scene = Scene::new();
    let mut resources = Resources::new();
    add_lights(&mut scene);

    // 沿一个大圆摆 24 个立方体，半径 12。
    let count = 24;
    let radius = 12.0;
    let mut spinners = Vec::new();
    for i in 0..count {
        let a = i as f64 / count as f64 * std::f64::consts::TAU;
        // 交替颜色，便于数个数。
        let c = if i % 2 == 0 {
            Vec4::new(0.9, 0.3, 0.2, 1.0)
        } else {
            Vec4::new(0.2, 0.5, 0.9, 1.0)
        };
        let mat = resources.add_material(Material::solid(c));
        let pos = DVec3::new(a.cos() * radius, 0.0, a.sin() * radius);
        spinners.push(add_cube(
            &mut scene,
            &mut resources,
            mat,
            pos,
            &format!("ring{i}"),
        ));
    }

    DemoScene {
        scene,
        resources,
        spinners,
        // **斜上方俯视**，不是正上方。
        //
        // 正上方（`eye = (0, 18, 0.001)`）会踩到 `pitch` 的钳制边界
        // （`MAX_PITCH = 89.5°`）——视图矩阵在接近 ±90° 时退化，画面
        // 直接全空。这是相机设计的保护，不是剔除的锅。
        //
        // 改成 40° 左右的俯角：能看到圆环的大半，视野外的部分被剔除。
        eye: DVec3::new(0.0, 15.0, 18.0),
        target: DVec3::ZERO,
        description: "视锥剔除（阶段 D）：24 个立方体绕圈，只有视野内的被绘制",
        spin_offsets: (0..count).map(|i| i as f64 * 0.4).collect(),
    }
}

// ---------------------------------------------------------------------------
// 阶段 E：光源是场景图节点
// ---------------------------------------------------------------------------

/// **光源跟着节点变换**：主灯是场景图节点，相机绕着看时会看到明暗变化。
///
/// 验证方法：`L` 键切换灯的可见性（示例程序里的开关），关掉后应该变暗。
fn lights_demo() -> DemoScene {
    let mut scene = Scene::new();
    let mut resources = Resources::new();

    // 只有太阳，不放环境光——环境光会掩盖「灯有没有生效」。
    scene.add(Node {
        payload: Some(Payload::Light(Light::sun())),
        name: "sun".into(),
        ..Default::default()
    });

    // 三个立方体，用同一材质，验证「同一盏灯照不同朝向」。
    //
    // 材质色用中等饱和的橙褐 `(0.75, 0.45, 0.22)`，不用接近白的颜色。
    //
    // 早先用的 `(0.8, 0.75, 0.7)` 太接近白：受光面与背光面的亮度差被
    // 压缩到 14（实测 P10=211、P90=225），三个立方体叠在一起看起来
    // 各面几乎同色，棱线很难辨。
    //
    // 饱和的基色会把「受光量差异」放大成更大的亮度差——这是材质颜色
    // 与光照交互的正常结果，不是渲染问题。
    let mat = resources.add_material(Material::solid(Vec4::new(0.75, 0.45, 0.22, 1.0)));
    let mut spinners = Vec::new();
    for i in 0..3 {
        let x = (i as f64 - 1.0) * 1.6;
        spinners.push(add_cube(
            &mut scene,
            &mut resources,
            mat,
            DVec3::new(x, 0.0, 0.0),
            &format!("cube{i}"),
        ));
    }

    DemoScene {
        scene,
        resources,
        spinners,
        eye: DVec3::new(0.0, 2.8, 8.0),
        target: DVec3::ZERO,
        description: "光源节点（阶段 E）：同一盏太阳照三个立方体，明暗随朝向变化",
        // 三个立方体**错开 120°**：同步自转时它们永远同姿态，画面里
        // 三块的明暗完全一样，看不出"朝向不同所以明暗不同"。
        spin_offsets: vec![
            0.0,
            std::f64::consts::TAU / 3.0,
            std::f64::consts::TAU * 2.0 / 3.0,
        ],
    }
}

// ---------------------------------------------------------------------------
// 阶段 E：材质 × 光源
// ---------------------------------------------------------------------------

/// **不同材质对同一盏灯反应不同**：哑光 vs 亮面的高光差异。
///
/// # 构图说明（调了 4 次机位后的结论）
///
/// 高光只出现在「法线平分光源方向与视线方向」的位置。要把顶面的高光
/// 拍出来，相机必须靠近那个反射方向——**这时相机几乎在物体正上方**，
/// 下方物体必然被推到画面边缘。
///
/// 试过的机位：
///
/// | 机位 | 结果 |
/// | --- | --- |
/// | `(0, 2.2, 9)` 正面 | 高光不可见（`dot(n,half)=0.775`，`^15 ≈ 0.02`）|
/// | `(-4.2, 5.5, -2.4)` 严格反射方向 | 高光过曝成纯白一片 |
/// | `(-3.6, 4.8, 0.9)` 折中（采用）| 高光明显但不过曝；侧后方的物体偏出画面 |
///
/// 最终只放两个物体（哑光 + 亮面），对比清楚。自发光的效果看
/// `--scene unlit`。
fn matte_demo() -> DemoScene {
    let mut scene = Scene::new();
    let mut resources = Resources::new();
    add_lights(&mut scene);

    // ① 哑光：无高光、暗环境。
    let dull = resources.add_material(Material::Phong(PhongMaterial {
        ambient: [0.15, 0.15, 0.15, 1.0],
        diffuse: [0.8, 0.3, 0.3, 1.0],
        specular: [0.0, 0.0, 0.0, 1.0],
        shininess: 1.0,
        ..Default::default()
    }));
    // ② 亮面：明显的高光。
    //
    // # `shininess` 为什么用 8 而不是 VSG 默认的 100
    //
    // Blinn-Phong 的高光是 `dot(n, half)^shininess`。实测这个机位下
    // 三个可见面的 `dot(n, half)` 最大只有 0.775：
    //
    //   - `shininess = 100` → `0.775^100 ≈ 0`，**完全看不到高光**
    //   - `shininess = 15`  → `0.775^15 ≈ 0.022`，仍偏弱
    //
    // 配合下面调过的机位（`dot(n,half) = 0.946`）后 `0.946^15 ≈ 0.43`，
    // 亮斑明显。
    //
    // 不是缺陷：VSG 默认 100 意味着「只有法线几乎正对半角向量才亮」，
    // 真实场景里需要精心布光才看得到。示例为了让效果可见，调低到 8。
    let shiny = resources.add_material(Material::Phong(PhongMaterial {
        ambient: [0.3, 0.3, 0.3, 1.0],
        diffuse: [0.25, 0.35, 0.8, 1.0],
        specular: [1.0, 1.0, 1.0, 1.0],
        shininess: 15.0,
        ..Default::default()
    }));
    // 只放两个：**同一个光源下，哑光 vs 亮面的对比**。
    //
    // 早先还想放第三个（自发光），但高光需要特定机位，那个角度下三个
    // 物体排不下（红的一直出画面）。两个物体够说明问题：
    // 哑光面均匀、亮面有高光亮斑。
    // 自发光的效果单独看 `--scene unlit`。
    let mut spinners = Vec::new();
    for (i, (name, m)) in [("哑光", dull), ("亮面", shiny)].into_iter().enumerate() {
        let x = (i as f64 - 0.5) * 1.8;
        spinners.push(add_cube(
            &mut scene,
            &mut resources,
            m,
            DVec3::new(x, 0.0, 0.0),
            name,
        ));
    }

    DemoScene {
        scene,
        resources,
        spinners,
        // **机位要放在「高光反射方向」上**，否则亮面立方体看不到高光。
        //
        // 顶面法线 `(0,1,0)`，光照来向（`to_light`）`(0.6, 0.72, 0.35)`，
        // 反射方向 `R = 2(n·L)n - L = (-0.6, 0.72, -0.35)`。
        //
        // 严格放在 `R × 7`（`(-4.2, 5.5, -2.4)`）时 `dot(n,half) = 1.0`，
        // 高光过曝成纯白一片，反而看不出"蓝色物体上的白色亮斑"。
        // 折中到 `(-3.6, 4.8, 0.9)`：`dot(n,half) = 0.946`，配
        // `shininess=15` 得 spec ≈ 0.43，亮斑明显但不过曝。
        //
        // 这不是"调参凑效果"——高光本来就在「法线平分光源与视线」的
        // 位置。之前那个 `(0, 2.2, 9.0)` 机位在这个光源下算出的
        // `dot(n, half) = 0.775`，`shininess=8` 时 spec 只有 0.13，
        // 而且分散在整个面上看不出来。
        eye: DVec3::new(-3.6, 4.8, 0.9),
        target: DVec3::ZERO,
        description: "材质×光源（阶段 E）：左哑光无高光，右亮面有白色高光斑",
        spin_offsets: vec![0.0, std::f64::consts::PI / 4.0],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 每个场景名都能构建出来，且几何数 > 0。
    ///
    /// # 为什么测这个
    ///
    /// 示例场景是给人看的，写错名字或资源没加进去时没人会立刻发现——
    /// 打开程序只看到一片背景，还以为是渲染坏了。
    #[test]
    fn 所有场景都能构建() {
        for name in SCENE_NAMES {
            let d = build(name);
            assert!(d.resources.geometry_count() > 0, "场景「{name}」没有几何");
            assert!(d.scene.len() >= 2, "场景「{name}」至少要有一个根+子节点");
            assert!(
                (d.eye - d.target).length() > 0.1,
                "场景「{name}」的相机和目标是同一个点"
            );
        }
    }

    /// 未知场景名回退到 cube，不 panic。
    #[test]
    fn 未知场景回退() {
        let d = build("不存在的场景");
        assert_eq!(d.resources.geometry_count(), 1, "应回退到单立方体场景");
    }

    /// **`materials` 场景里每个立方体的材质颜色都不同。**
    ///
    /// 这条验证的是「场景真的用了多种材质」——如果全是同一个句柄，
    /// 示例就演示不出材质生效。
    #[test]
    fn 材质场景颜色各异() {
        let d = build("materials");
        let mut colors = Vec::new();
        for &h in &d.spinners {
            let geo_handle = match d.scene.get(h).and_then(|n| n.payload) {
                Some(Payload::Geometry(g)) => g,
                _ => panic!("spinner 应是几何节点"),
            };
            let geo = d.resources.geometry(geo_handle).expect("几何存在");
            let mat = d.resources.material(geo.material).expect("材质存在");
            let p = mat.as_phong().expect("应是 Phong");
            colors.push(p.diffuse);
        }
        assert_eq!(colors.len(), 5);
        // 两两不同。
        for i in 0..colors.len() {
            for j in (i + 1)..colors.len() {
                assert_ne!(
                    colors[i], colors[j],
                    "第 {i} 和第 {j} 个立方体颜色相同，演示不出材质差异"
                );
            }
        }
    }

    /// **`culling` 场景里的立方体都有包围球**（否则剔除不生效）。
    #[test]
    fn 剔除场景都有包围球() {
        let d = build("culling");
        for &h in &d.spinners {
            let n = d.scene.get(h).expect("节点存在");
            assert!(
                n.radius > 0.0,
                "剔除场景的立方体必须有包围球，实际 radius={}",
                n.radius
            );
        }
    }

    /// 所有场景里的灯都是**场景图节点**（不是资源池）。
    ///
    /// `collect_lights` 能收集到非空集合，说明灯确实挂在场景图上。
    #[test]
    fn 场景里的灯是节点() {
        for name in ["cube", "materials", "lights", "matte"] {
            let d = build(name);
            let set = d.scene.collect_lights();
            assert!(!set.is_empty(), "场景「{name}」应至少有一盏灯节点");
        }
    }
}
