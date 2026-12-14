//! 材质：**与后端无关**的着色参数。
//!
//! 严格对齐 VSG `include/vsg/state/material.h` 的三个结构：
//!
//! | 本模块 | VSG |
//! | --- | --- |
//! | [`PhongMaterial`] | `vsg::PhongMaterial` |
//! | [`PbrMaterial`] | `vsg::PbrMaterial` |
//! | [`TexCoordIndices`] | `vsg::TexCoordIndices` |
//!
//! # 为什么不自己发明字段
//!
//! 上一版的 `Material` 只有一个 `base_color: Vec4`。对着 VSG 一看就知道
//! 差距——VSG 的 `PhongMaterial` 有 7 个字段，`PbrMaterial` 有 9 个。
//!
//! 自创的字段名会带来两个问题：
//!
//! 1. **默认值没依据**。「基色白色」是拍的，VSG 的 `diffuse` 默认是
//!    `(0.9, 0.9, 0.9, 1)`——不是纯白，是有意的（纯白在强光下会过曝）。
//! 2. **将来接 glTF 时对不上**。glTF 2.0 的 PBR 参数
//!    （`baseColorFactor` / `metallicFactor` / `roughnessFactor`）与 VSG
//!    的 `PbrMaterial` 一一对应，自创字段要再做一层翻译。
//!
//! # 三个结构的关系
//!
//! ```text
//! PhongMaterial  —— 传统光照模型（简单，适合线框/标注/调试）
//! PbrMaterial    —— 物理基渲染（glTF 用这个）
//! TexCoordIndices—— 七张贴图各自用哪一组 UV
//! ```
//!
//! 两者**不互转**——选哪个由着色器决定，不是运行时换算。

use bytemuck::{Pod, Zeroable};
use glam::Vec4;

/// 传统 Phong 材质。
///
/// 对应 `vsg::PhongMaterial`。字段顺序、默认值**逐项对齐**。
///
/// # 为什么默认 diffuse 不是纯白
///
/// VSG 给的是 `(0.9, 0.9, 0.9, 1.0)`。纯白 `(1,1,1)` 在强光下会过曝到
/// 失去层次；0.9 留了一点余量。
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct PhongMaterial {
    /// 环境光反射色。
    pub ambient: [f32; 4],
    /// 漫反射色。**这是通常意义上的「物体颜色」**。
    pub diffuse: [f32; 4],
    /// 高光反射色。
    pub specular: [f32; 4],
    /// 自发光色（不受光照影响，直接加到输出）。
    pub emissive: [f32; 4],
    /// 高光指数。越大高光越集中。
    pub shininess: f32,
    /// alpha 遮罩开关（1 = 用 alpha，0 = 不用）。
    pub alpha_mask: f32,
    /// alpha 裁剪阈值（alpha < 该值直接丢弃片元）。
    pub alpha_mask_cutoff: f32,
    /// 填充，保证 16 字节对齐（WebGPU uniform 要求）。
    pub _padding: f32,
}

impl Default for PhongMaterial {
    /// 默认值**逐项照抄** `vsg::PhongMaterial`。
    fn default() -> Self {
        Self {
            ambient: [1.0, 1.0, 1.0, 1.0],
            diffuse: [0.9, 0.9, 0.9, 1.0],
            specular: [0.2, 0.2, 0.2, 1.0],
            emissive: [0.0, 0.0, 0.0, 0.0],
            shininess: 100.0,
            alpha_mask: 1.0,
            alpha_mask_cutoff: 0.5,
            _padding: 0.0,
        }
    }
}

impl PhongMaterial {
    /// 纯漫反射材质（最常用：只关心颜色，不要高光）。
    ///
    /// `specular` 置 0 而不是用默认的 0.2——标注、瓦片这类图形不需要
    /// 高光，加了反而让边缘发白。
    pub fn diffuse_only(color: Vec4) -> Self {
        Self {
            diffuse: color.to_array(),
            specular: [0.0; 4],
            shininess: 1.0,
            ..Default::default()
        }
    }

    /// 自发光材质（不受光照，颜色原样输出）。
    ///
    /// 用于线框、调试标记——它们不该被场景光照影响。
    pub fn unlit(color: Vec4) -> Self {
        Self {
            ambient: [0.0; 4],
            diffuse: [0.0; 4],
            specular: [0.0; 4],
            emissive: color.to_array(),
            shininess: 1.0,
            ..Default::default()
        }
    }

    /// 材质自身的 alpha（取 `diffuse.a` 与 `emissive.a` 的较大者）。
    ///
    /// # 为什么不能只看 `diffuse.a`
    ///
    /// **`Material::unlit` 把 `diffuse` 全设为 0、颜色只放进 `emissive`**
    /// （照 VSG 的做法：无光照 = 只有自发光）。所以它的
    /// `diffuse.a == 0`，只看 `diffuse.a` 会把所有 unlit 材质判成
    /// **完全透明**——实测 `--scene unlit` 的 72 帧全部变成纯背景色。
    ///
    /// 取两者最大是安全的：任何一路有颜色，alpha 就该生效。
    pub fn alpha(&self) -> f32 {
        self.diffuse[3].max(self.emissive[3])
    }

    /// 是否完全不透明。
    ///
    /// 全不透明的物体进不透明桶（不排序、先画），透明的才需要深度排序。
    /// 这是 `bins` 分桶的判断依据。
    ///
    /// # 为什么只看 `alpha()`，不看 `alpha_mask`
    ///
    /// VSG 的 `PhongMaterial::alphaMask` 默认就是 **1.0**（表示"启用
    /// alpha 测试"），不是"关闭"。拿它判断透明会得出"默认材质都是透明"
    /// 的荒谬结论——实测我最初写成 `alpha_mask == 0.0 && ...`，结果
    /// **默认材质和 unlit 全被判成透明**，两条单测同时失败。
    ///
    /// `alphaMask` 影响的是**片元是否被丢弃**（cutout），与"是否参与
    /// alpha 混合"是两件事。这里只判混合需求：`alpha >= 1` 就该用
    /// `REPLACE` 而不是混合。
    pub fn is_opaque(&self) -> bool {
        self.alpha() >= 1.0
    }

    /// 字节大小。
    pub const SIZE: u64 = std::mem::size_of::<PhongMaterial>() as u64;
}

/// 物理基渲染（PBR）材质。
///
/// 对应 `vsg::PbrMaterial`。glTF 2.0 的材质参数直接映射到这里。
///
/// # 与 `PhongMaterial` 的关系
///
/// 两者**不互转**。选哪个由着色器决定：
///
/// - `createPhongShaderSet()` 读 `PhongMaterial`
/// - `createPhysicsBasedRenderingShaderSet()` 读 `PbrMaterial`
///
/// 本项目先用 Phong（实现简单、够地球和标注用），PBR 的字段先定义好，
/// 等接 glTF 时直接用。
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct PbrMaterial {
    /// 基色。**这是 PBR 的「物体颜色」**（对应 glTF `baseColorFactor`）。
    pub base_color_factor: [f32; 4],
    /// 自发光（对应 glTF `emissiveFactor`）。
    pub emissive_factor: [f32; 4],
    /// 漫反射（非金属的近似，VSG 扩展字段）。
    pub diffuse_factor: [f32; 4],
    /// 镜面反射（VSG 扩展字段）。
    pub specular_factor: [f32; 4],
    /// 金属度 0..1（glTF `metallicFactor`）。
    pub metallic_factor: f32,
    /// 粗糙度 0..1（glTF `roughnessFactor`）。
    pub roughness_factor: f32,
    /// alpha 遮罩开关。
    pub alpha_mask: f32,
    /// alpha 裁剪阈值。
    pub alpha_mask_cutoff: f32,
}

impl Default for PbrMaterial {
    /// 默认值**逐项照抄** `vsg::PbrMaterial`。
    fn default() -> Self {
        Self {
            base_color_factor: [1.0, 1.0, 1.0, 1.0],
            emissive_factor: [0.0, 0.0, 0.0, 1.0],
            diffuse_factor: [0.9, 0.9, 0.9, 1.0],
            specular_factor: [0.2, 0.2, 0.2, 1.0],
            metallic_factor: 1.0,
            roughness_factor: 1.0,
            alpha_mask: 1.0,
            alpha_mask_cutoff: 0.5,
        }
    }
}

impl PbrMaterial {
    /// 非金属材质（大多数物体：石头、木头、瓦片）。
    pub fn dielectric(color: Vec4, roughness: f32) -> Self {
        Self {
            base_color_factor: color.to_array(),
            metallic_factor: 0.0,
            roughness_factor: roughness,
            ..Default::default()
        }
    }

    /// 金属材质。
    pub fn metal(color: Vec4, roughness: f32) -> Self {
        Self {
            base_color_factor: color.to_array(),
            metallic_factor: 1.0,
            roughness_factor: roughness,
            ..Default::default()
        }
    }

    /// 字节大小。
    pub const SIZE: u64 = std::mem::size_of::<PbrMaterial>() as u64;
}

/// 七张贴图各自用哪一组 UV。
///
/// 对应 `vsg::TexCoordIndices`。值的含义是「`texCoord[N]` 里的 N」。
///
/// # 为什么需要这个
///
/// 一个网格可能有多组 UV（一张烘焙的光照图、一张平铺的细节图，
/// 两者的 UV 拉伸方式不同）。VSG 用「每个贴图类型各自指定用第几组」
/// 来解决，而不是假设所有贴图共用 UV0。
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
pub struct TexCoordIndices {
    /// 漫反射贴图。
    pub diffuse_map: i32,
    /// 细节贴图。
    pub detail_map: i32,
    /// 法线贴图。
    pub normal_map: i32,
    /// 环境光遮蔽。
    pub ao_map: i32,
    /// 自发光贴图。
    pub emissive_map: i32,
    /// 高光贴图。
    pub specular_map: i32,
    /// 金属度-粗糙度贴图（glTF 用这个）。
    pub mr_map: i32,
}

impl Default for TexCoordIndices {
    /// 全部用第 0 组（最常见）。
    fn default() -> Self {
        Self {
            diffuse_map: 0,
            detail_map: 0,
            normal_map: 0,
            ao_map: 0,
            emissive_map: 0,
            specular_map: 0,
            mr_map: 0,
        }
    }
}

impl TexCoordIndices {
    /// 字节大小。
    pub const SIZE: u64 = std::mem::size_of::<TexCoordIndices>() as u64;

    /// 用到的最大 UV 组索引（用于校验顶点是否有足够的 UV 组）。
    pub fn max_uv_set(&self) -> i32 {
        [
            self.diffuse_map,
            self.detail_map,
            self.normal_map,
            self.ao_map,
            self.emissive_map,
            self.specular_map,
            self.mr_map,
        ]
        .into_iter()
        .max()
        .unwrap_or(0)
    }
}

/// 场景里挂的材质。
///
/// 对应 VSG 里「`StateGroup` 上挂的 `materialValue` / `PhongMaterialValue`
/// 之类的 `Value` 对象」——材质是**状态**，不是几何的属性。
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Material {
    /// 传统光照模型。
    Phong(PhongMaterial),
    /// 物理基渲染。
    Pbr(PbrMaterial),
}

impl Default for Material {
    fn default() -> Self {
        Self::Phong(PhongMaterial::default())
    }
}

impl Material {
    /// 纯色（Phong，无高光）。
    pub fn solid(color: Vec4) -> Self {
        Self::Phong(PhongMaterial::diffuse_only(color))
    }

    /// 无光照纯色。
    pub fn unlit(color: Vec4) -> Self {
        Self::Phong(PhongMaterial::unlit(color))
    }

    /// 是否不透明（决定进哪个 bin）。
    pub fn is_opaque(&self) -> bool {
        match self {
            Material::Phong(p) => p.is_opaque(),
            Material::Pbr(p) => p.alpha_mask == 0.0 && p.base_color_factor[3] >= 1.0,
        }
    }

    /// 材质自身的 alpha（决定混合权重）。
    pub fn alpha(&self) -> f32 {
        match self {
            Material::Phong(p) => p.alpha(),
            Material::Pbr(p) => p.base_color_factor[3],
        }
    }

    /// 取 Phong 参数（非 Phong 材质返回 `None`）。
    pub fn as_phong(&self) -> Option<&PhongMaterial> {
        match self {
            Material::Phong(p) => Some(p),
            _ => None,
        }
    }

    /// 任意材质 → `PhongMaterial`（用于「只有 Phong 管线」时兜底）。
    ///
    /// # 为什么需要这个
    ///
    /// VSG 对 glTF 用的是**独立的一套 PBR 着色器**
    /// （`vsgXchange/src/gltf/Builder.cpp:478`
    /// `vsg_material->shaderSet = getOrCreatePbrShaderSet()`），
    /// 不是把 PBR 塞进 Phong 管线。
    ///
    /// 我们目前只有 Phong 管线（PBR 着色器是另一项工程），所以加载
    /// glTF 时**只能把 PBR 参数近似映射成 Phong**，否则
    /// `as_phong()` 返回 `None`、材质**静默退化成默认灰白**
    /// （渲染器 `renderer.rs:848` 的 `unwrap_or_default`）。
    ///
    /// # 近似规则（来自 glTF 2.0 规范）
    ///
    /// | PBR → Phong | 依据 |
    /// | --- | --- |
    /// | `diffuse = baseColor.rgb` | 非金属的漫反射色就是基色 |
    /// | `ambient = baseColor.rgb * 0.2` | 环境光取基色的小比例 |
    /// | `specular = 白色 × (1 - roughness)` | 越光滑高光越亮 |
    /// | `shininess = (1 - roughness)² × 256 + 1` | 粗糙度→高光指数 |
    /// | `emissive = emissiveFactor` | 直接对应 |
    ///
    /// **这是近似，不是等价**：PBR 的金属度/能量守恒在 Phong 下没有
    /// 对应物。要精确显示 PBR 需要真正的 PBR 着色器（后续工作）。
    pub fn to_phong(&self) -> PhongMaterial {
        match self {
            Material::Phong(p) => *p,
            Material::Pbr(p) => {
                let base = p.base_color_factor;
                let rough = p.roughness_factor.clamp(0.0, 1.0);

                // 高光强度：粗糙度越高、高光越散。
                let spec = 1.0 - rough;
                // 高光指数：粗糙度 0 → 256（很亮的小点），1 → 1（几乎无高光）。
                let shininess = spec * spec * 255.0 + 1.0;

                PhongMaterial {
                    // 环境光取基色的 20%，与其他光照一起决定暗部。
                    ambient: [base[0] * 0.2, base[1] * 0.2, base[2] * 0.2, base[3]],
                    diffuse: base,
                    specular: [spec, spec, spec, 1.0],
                    emissive: p.emissive_factor,
                    shininess,
                    alpha_mask: p.alpha_mask,
                    alpha_mask_cutoff: p.alpha_mask_cutoff,
                    _padding: 0.0,
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **默认值必须逐项等于 VSG 的定义。**
    ///
    /// 这条测试的价值在于：将来有人"顺手调整"默认值时会被拦下，
    /// 而默认值直接影响画面（diffuse 改成纯白会让强光下过曝）。
    #[test]
    fn phong默认值与vsg一致() {
        let m = PhongMaterial::default();
        assert_eq!(m.ambient, [1.0, 1.0, 1.0, 1.0]);
        assert_eq!(m.diffuse, [0.9, 0.9, 0.9, 1.0], "VSG 是 0.9 不是 1.0");
        assert_eq!(m.specular, [0.2, 0.2, 0.2, 1.0]);
        assert_eq!(m.emissive, [0.0, 0.0, 0.0, 0.0]);
        assert_eq!(m.shininess, 100.0);
        assert_eq!(m.alpha_mask, 1.0);
        assert_eq!(m.alpha_mask_cutoff, 0.5);
    }

    /// PBR 默认值也与 VSG 一致。
    #[test]
    fn pbr默认值与vsg一致() {
        let m = PbrMaterial::default();
        assert_eq!(m.base_color_factor, [1.0, 1.0, 1.0, 1.0]);
        assert_eq!(m.emissive_factor, [0.0, 0.0, 0.0, 1.0]);
        assert_eq!(m.diffuse_factor, [0.9, 0.9, 0.9, 1.0]);
        assert_eq!(m.specular_factor, [0.2, 0.2, 0.2, 1.0]);
        assert_eq!(m.metallic_factor, 1.0);
        assert_eq!(m.roughness_factor, 1.0);
    }

    /// **结构体字节数是 16 的倍数**（WebGPU uniform 对齐要求）。
    ///
    /// 不对齐时字段会错位，而且**不报错**——着色器读到一个垃圾值。
    /// `PhongMaterial` 有 4 个 vec4（64）+ 4 个 f32（16）= 80 字节。
    #[test]
    fn 结构体对齐() {
        assert_eq!(
            PhongMaterial::SIZE,
            80,
            "PhongMaterial 应 80 字节（4×16 + 4×4）"
        );
        assert_eq!(PhongMaterial::SIZE % 16, 0, "必须是 16 的倍数");
        assert_eq!(
            PbrMaterial::SIZE,
            80,
            "PbrMaterial 应 80 字节（4×16 + 4×4）"
        );
        assert_eq!(PbrMaterial::SIZE % 16, 0);
        assert_eq!(TexCoordIndices::SIZE, 28, "7 个 i32");
    }

    /// `diffuse_only` 关掉高光（标注/瓦片不需要）。
    #[test]
    fn 纯漫反射无高光() {
        let m = PhongMaterial::diffuse_only(Vec4::new(1.0, 0.0, 0.0, 1.0));
        assert_eq!(m.diffuse, [1.0, 0.0, 0.0, 1.0]);
        assert_eq!(m.specular, [0.0; 4], "不应有高光");
    }

    /// `unlit` 只留自发光，环境/漫反射/高光全归零。
    #[test]
    fn 无光照材质() {
        let m = PhongMaterial::unlit(Vec4::new(0.0, 1.0, 0.0, 1.0));
        assert_eq!(m.emissive, [0.0, 1.0, 0.0, 1.0]);
        assert_eq!(m.diffuse, [0.0; 4], "无光照不该有漫反射");
        assert_eq!(m.ambient, [0.0; 4]);
        assert_eq!(m.specular, [0.0; 4]);
    }

    /// **opaque 判定**：只看 `alpha()`，不看 `alpha_mask`。
    ///
    /// 这个判定决定物体进不进深度排序桶。判错会让不透明物体被排序
    /// （浪费）或者透明物体不排序（画错）。
    ///
    /// # 旧版本是错的
    ///
    /// 最初写成 `alpha_mask == 0.0 && alpha >= 1.0`。但 VSG 的
    /// `PhongMaterial::alphaMask` **默认就是 1.0**（表示"启用"），
    /// 于是**默认材质被判成透明**——`--scene unlit` 的 72 帧全部渲染
    /// 成纯背景色。
    ///
    /// `alphaMask` 管的是片元丢弃（cutout），与"是否参与 alpha 混合"
    /// 是两件事，不该混在一个判定里。
    #[test]
    fn 不透明判定() {
        // 默认材质 diffuse.a = 1 → 不透明。
        assert!(
            PhongMaterial::default().is_opaque(),
            "默认材质 alpha=1，必须判为不透明"
        );

        // alpha_mask 开着也仍然是「不透明」（只是片元可能被 cutout 丢弃）。
        let with_mask = PhongMaterial {
            alpha_mask: 1.0,
            diffuse: [1.0, 1.0, 1.0, 1.0],
            ..Default::default()
        };
        assert!(with_mask.is_opaque(), "alpha_mask 不影响混合判定");

        // diffuse.a < 1：半透明。
        let semi = PhongMaterial {
            diffuse: [1.0, 1.0, 1.0, 0.5],
            ..Default::default()
        };
        assert!(!semi.is_opaque(), "diffuse.a < 1 时是半透明");

        // unlit 把颜色放 emissive、diffuse 全 0，必须仍判为不透明。
        let unlit = PhongMaterial::unlit(glam::Vec4::new(1.0, 0.0, 1.0, 1.0));
        assert!(unlit.is_opaque(), "unlit 的 alpha 取自 emissive.a");
    }

    /// `TexCoordIndices` 默认全 0，`max_uv_set` 也是 0。
    #[test]
    fn 贴图uv默认() {
        let t = TexCoordIndices::default();
        assert_eq!(t.max_uv_set(), 0);
        assert_eq!(t.diffuse_map, 0);
        assert_eq!(t.mr_map, 0);
    }

    /// `max_uv_set` 取七个里的最大值。
    #[test]
    fn 最大uv组() {
        let t = TexCoordIndices {
            diffuse_map: 0,
            normal_map: 2,
            mr_map: 1,
            ..Default::default()
        };
        assert_eq!(t.max_uv_set(), 2);
    }

    /// `Material` 枚举的便捷构造。
    #[test]
    fn 枚举构造() {
        let m = Material::solid(Vec4::new(1.0, 0.5, 0.25, 1.0));
        assert!(m.as_phong().is_some());
        assert_eq!(m.as_phong().unwrap().diffuse, [1.0, 0.5, 0.25, 1.0]);

        let u = Material::unlit(Vec4::ONE);
        assert_eq!(u.as_phong().unwrap().emissive, [1.0; 4]);

        let p = Material::Pbr(PbrMaterial::metal(Vec4::ONE, 0.3));
        assert!(p.as_phong().is_none(), "PBR 材质不该取出 Phong");
    }
}

#[cfg(test)]
mod alpha_tests {
    use super::*;
    use glam::Vec4;

    /// **`Material::unlit` 必须被判为不透明。**
    ///
    /// # 这个 bug 怎么来的
    ///
    /// `unlit` 照 VSG 的做法把颜色只放进 `emissive`、`diffuse` 全 0。
    /// 于是 `diffuse.a == 0`。如果用 `diffuse.a < 1` 判断透明，**所有
    /// 无光照材质都会被当成完全透明**——实测 72 帧全部渲染成纯背景色。
    ///
    /// 正确判据是 `max(diffuse.a, emissive.a)`。
    #[test]
    fn unlit材质不透明() {
        let m = PhongMaterial::unlit(Vec4::new(0.85, 0.2, 0.85, 1.0));
        assert_eq!(m.diffuse[3], 0.0, "前提：unlit 的 diffuse 确实是 0");
        assert_eq!(m.alpha(), 1.0, "alpha 应取 emissive.a");
        assert!(m.is_opaque(), "unlit 材质不该被判成透明");
    }

    /// **半透明的 Phong 材质要被判为透明**（走透明桶 + 混合）。
    #[test]
    fn 半透明材质判为透明() {
        let m = PhongMaterial {
            diffuse: [0.9, 0.1, 0.1, 0.5],
            ..Default::default()
        };
        assert!((m.alpha() - 0.5).abs() < 1e-6);
        assert!(!m.is_opaque(), "alpha=0.5 应为透明");
    }

    /// **完全不透明的 Phong 材质判为不透明**（回归：默认材质）。
    #[test]
    fn 默认材质不透明() {
        let m = PhongMaterial::default();
        assert!(m.is_opaque(), "默认材质 diffuse.a 应为 1");
    }

    /// **`alpha_mask` 不影响「是否透明」的判定。**
    ///
    /// `alphaMask` 管的是「片元是否被丢弃」（cutout），与「是否参与 alpha
    /// 混合」是两件事。默认值就是 1.0（启用），如果拿它判透明，默认材质
    /// 都会被当成透明的。
    #[test]
    fn alpha裁剪不影响不透明判定() {
        let m = PhongMaterial {
            alpha_mask: 1.0,
            alpha_mask_cutoff: 0.5,
            ..Default::default()
        };
        assert!(
            m.is_opaque(),
            "alpha_mask 只管片元丢弃，alpha=1 时仍应进不透明桶"
        );
    }
}
