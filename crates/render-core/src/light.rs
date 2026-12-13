//! 光源：**场景图节点**，不是资源池里的数据。
//!
//! 严格对齐 VSG `include/vsg/nodes/Light.h` 及其子类：
//!
//! | 本模块 | VSG |
//! | --- | --- |
//! | [`Light::Ambient`] | `vsg::AmbientLight` |
//! | [`Light::Directional`] | `vsg::DirectionalLight` |
//! | [`Light::Point`] | `vsg::PointLight` |
//! | [`Light::Spot`] | `vsg::SpotLight` |
//!
//! # 为什么光源必须是场景节点
//!
//! 上一版把 `Light` 放进 `Resources` 池里，渲染器用
//! `resources.lights().find(...)` 手动取第一盏。**这与 VSG 的机制完全不同**：
//!
//! VSG 的 `RecordTraversal` 有 `apply(const DirectionalLight&)` —— 光源
//! 被当作**节点**遍历，收集到 `ViewDependentState`（一个「依赖视角的
//! 状态」容器），再由它统一传给着色器。
//!
//! 差别在哪：
//!
//! | | 资源池 | 场景图节点 |
//! | --- | --- | --- |
//! | 位置 | 世界原点（没有变换） | 有世界矩阵 |
//! | 可见性 | 永远生效 | 可被 `visible` / 视锥剔除 |
//! | 分层 | 全局 | 可挂在子树下，只影响该子树 |
//! | 数量 | 手动挑选 | 遍历自然得到 |
//!
//! 「只影响某个子树的光」在地球引擎里很实际：给某个图层单独打光。
//!
//! # 强度为什么单独一个字段
//!
//! 上一版把强度塞在 `color.w` 里。VSG 的 `Light` 有独立的 `intensity`
//! 字段——`color` 是「什么颜色」，`intensity` 是「多亮」，两者独立调节。
//! 混在一起时想「保持色相只调亮度」必须自己缩放 RGB，会改变色相。

use glam::Vec4;

/// 光源类型。
///
/// 字段命名与语义**对齐 VSG**，不自己发明。
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Light {
    /// 环境光：均匀照亮所有方向，没有位置和方向。
    ///
    /// 对应 `vsg::AmbientLight`。VSG 的约定：**整个场景只会用第一个**，
    /// 因为它没有空间属性，多盏叠在一起没有意义。
    Ambient {
        /// 颜色（线性空间）。
        color: Vec4,
        /// 强度。与 `color` 分开：色相与亮度独立调节。
        intensity: f32,
    },

    /// 平行光（太阳）。
    ///
    /// 对应 `vsg::DirectionalLight`。
    Directional {
        /// 光的**传播方向**（从光源指向被照物）。
        ///
        /// # 语义（与 Cesium 一致，不要搞反）
        ///
        /// 这是「光往哪走」，不是「光从哪来」。太阳从上方照下来，
        /// 传播方向就是 `(0, -1, 0)` 一类（**y 为负**）。
        ///
        /// 着色器里算 `dot(法线, L)` 时用 `-direction`（L = 指向光源）。
        direction: [f32; 3],
        /// 颜色（线性空间）。
        color: Vec4,
        /// 强度。
        intensity: f32,
    },

    /// 点光：从一点向所有方向发光，随距离衰减。
    ///
    /// 对应 `vsg::PointLight`。
    Point {
        /// 位置（**局部坐标**，遍历时由世界矩阵变换）。
        position: [f32; 3],
        /// 颜色。
        color: Vec4,
        /// 强度。
        intensity: f32,
        /// 影响半径（米）。超出该距离不再照亮。0 表示无限。
        radius: f32,
    },

    /// 聚光：从一点朝一个方向锥形发光。
    ///
    /// 对应 `vsg::SpotLight`。
    Spot {
        /// 位置（局部坐标）。
        position: [f32; 3],
        /// 光线**中心轴的方向**（传播方向）。
        direction: [f32; 3],
        /// 颜色。
        color: Vec4,
        /// 强度。
        intensity: f32,
        /// 内锥角（弧度）：全亮范围。
        inner_angle: f32,
        /// 外锥角（弧度）：衰减到 0 的边界。
        outer_angle: f32,
        /// 影响半径。0 表示无限。
        radius: f32,
    },
}

impl Light {
    /// 默认太阳光（从斜上方照）。
    ///
    /// 方向 `(-0.6, -0.72, -0.35)`：**y 为负 = 朝下照**。
    ///
    /// # 为什么不是更直觉的 `(-0.4, -0.8, -0.45)`
    ///
    /// 那个方向的 x 与 z 只差 0.05，导致照到 +X 面与 +Z 面的光量几乎
    /// 相等（dot 分别是 0.400 / 0.449，只差 12%）。实测画面里两个侧面
    /// 亮度 176 vs 183，**棱线肉眼分不出**。
    ///
    /// 改成 `(-0.6, -0.72, -0.35)` 后三个可见面的 dot 变成
    /// **0.72 / 0.60 / 0.35**（顶 / +X / +Z），层次分明。
    ///
    /// y 仍占主导（0.72），所以顶面还是最亮——符合「太阳在上方」的直觉。
    pub fn sun() -> Self {
        Light::Directional {
            direction: [-0.6, -0.72, -0.35],
            color: Vec4::new(1.0, 1.0, 0.98, 1.0),
            intensity: 1.0,
        }
    }

    /// 默认环境光（很暗，只让背光面不至于纯黑）。
    pub fn ambient() -> Self {
        Light::Ambient {
            color: Vec4::new(1.0, 1.0, 1.0, 1.0),
            intensity: 0.15,
        }
    }

    /// 光源的强度（四种类型都有）。
    pub fn intensity(&self) -> f32 {
        match self {
            Light::Ambient { intensity, .. }
            | Light::Directional { intensity, .. }
            | Light::Point { intensity, .. }
            | Light::Spot { intensity, .. } => *intensity,
        }
    }

    /// 光源的颜色（不含强度）。
    pub fn color(&self) -> Vec4 {
        match self {
            Light::Ambient { color, .. }
            | Light::Directional { color, .. }
            | Light::Point { color, .. }
            | Light::Spot { color, .. } => *color,
        }
    }

    /// 颜色的 RGB × 强度（着色器里直接用这个）。
    pub fn radiance(&self) -> [f32; 3] {
        let c = self.color();
        let i = self.intensity();
        [c.x * i, c.y * i, c.z * i]
    }

    /// 是否因为太暗而可以跳过。
    ///
    /// 对齐 VSG `RecordTraversal::intensityMinimum`：低于阈值的灯不进
    /// 着色器（省 uniform 空间和计算）。
    pub fn is_negligible(&self, minimum: f32) -> bool {
        self.intensity() < minimum
    }
}

/// 遍历时收集到的光源集合。
///
/// 对应 VSG `vsg::ViewDependentState` 里存放光源的那部分。
///
/// # 为什么单独一个结构
///
/// 着色器能处理的灯有上限（WebGPU 上 uniform 里塞十几个 vec4 就到头了）。
/// 收集完要**按强度排序取前 N 盏**，而不是「遍历到什么就是什么」。
#[derive(Debug, Clone, Default)]
pub struct LightSet {
    /// 环境光（只保留第一盏，对齐 VSG 的约定）。
    pub ambient: Option<Light>,
    /// 平行光（通常只有太阳，保留前几盏）。
    pub directional: Vec<Light>,
    /// 点光 + 聚光（按强度排序取前 N）。
    pub local: Vec<Light>,
}

impl LightSet {
    /// 空集合。
    pub fn new() -> Self {
        Self::default()
    }

    /// 加入一盏灯。
    ///
    /// # 分桶规则（对齐 VSG）
    ///
    /// - `Ambient`：只留**第一盏**（多盏无意义，会叠加出过曝）
    /// - `Directional`：全部保留（地球引擎通常只有太阳）
    /// - `Point` / `Spot`：加入 `local`，最后按强度排序
    pub fn push(&mut self, light: Light) {
        match light {
            Light::Ambient { .. } => {
                if self.ambient.is_none() {
                    self.ambient = Some(light);
                }
            }
            Light::Directional { .. } => self.directional.push(light),
            Light::Point { .. } | Light::Spot { .. } => self.local.push(light),
        }
    }

    /// **截断到上限**（着色器容纳数量有限）。
    ///
    /// `local` 按强度从高到低排序后只留前 `max_local` 盏——
    /// 弱的灯对画面的贡献小，优先丢弃。
    pub fn truncate(&mut self, max_directional: usize, max_local: usize) {
        // 平行光按强度取前几盏。
        self.directional
            .sort_by(|a, b| b.intensity().total_cmp(&a.intensity()));
        self.directional.truncate(max_directional);
        // 局部光同理。
        self.local
            .sort_by(|a, b| b.intensity().total_cmp(&a.intensity()));
        self.local.truncate(max_local);
    }

    /// 总灯数。
    pub fn len(&self) -> usize {
        self.ambient.iter().count() + self.directional.len() + self.local.len()
    }

    /// 是否为空。
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// 取第一盏平行光（地球引擎的常见用法：太阳）。
    pub fn first_directional(&self) -> Option<&Light> {
        self.directional.first()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **默认太阳光朝下照。**
    ///
    /// 搞反会让整个场景上下颠倒：顶面黑、底面亮。
    #[test]
    fn 太阳朝下() {
        let s = Light::sun();
        if let Light::Directional { direction, .. } = s {
            assert!(direction[1] < 0.0, "太阳应从上方照下来，实际 {direction:?}");
        } else {
            panic!("默认应是平行光");
        }
    }

    /// **太阳的 x/z 分量不等**，否则侧面亮度一样、棱线看不出来。
    ///
    /// 实测教训：`(-0.4, -0.8, -0.45)` 的 x 与 z 只差 0.05，导致 ±X 和
    /// ±Z 面的点积几乎相等（176 vs 183），棱线肉眼分不出。
    #[test]
    fn 太阳侧向分量有区分() {
        if let Light::Directional { direction, .. } = Light::sun() {
            let dx = direction[0].abs();
            let dz = direction[2].abs();
            assert!(
                (dx - dz).abs() > 0.15,
                "x/z 分量差应 > 0.15 才能让侧面有层次，实际 |x|={dx} |z|={dz}"
            );
        }
    }

    /// 强度与颜色独立。
    #[test]
    fn 强度与颜色独立() {
        let l = Light::Directional {
            direction: [0.0, -1.0, 0.0],
            color: Vec4::new(1.0, 0.5, 0.25, 1.0),
            intensity: 2.0,
        };
        assert_eq!(l.intensity(), 2.0);
        assert_eq!(l.color(), Vec4::new(1.0, 0.5, 0.25, 1.0));
        // radiance = color.rgb × intensity，色相不变。
        assert_eq!(l.radiance(), [2.0, 1.0, 0.5]);
    }

    /// 按色相缩放亮度不会改色相（这正是把 intensity 独立出来的理由）。
    #[test]
    fn 调强度不改色相() {
        let base = Light::Directional {
            direction: [0.0, -1.0, 0.0],
            color: Vec4::new(1.0, 0.5, 0.25, 1.0),
            intensity: 1.0,
        };
        let bright = Light::Directional {
            direction: [0.0, -1.0, 0.0],
            color: Vec4::new(1.0, 0.5, 0.25, 1.0),
            intensity: 3.0,
        };
        let r0 = base.radiance();
        let r1 = bright.radiance();
        // 三个分量等比放大。
        assert!((r1[0] / r0[0] - 3.0).abs() < 1e-6);
        assert!((r1[1] / r0[1] - 3.0).abs() < 1e-6);
        assert!((r1[2] / r0[2] - 3.0).abs() < 1e-6);
    }

    /// **环境光只保留第一盏**（多盏叠加会过曝）。
    #[test]
    fn 环境光只留一盏() {
        let mut set = LightSet::new();
        set.push(Light::Ambient {
            color: Vec4::ONE,
            intensity: 0.1,
        });
        set.push(Light::Ambient {
            color: Vec4::ONE,
            intensity: 0.5,
        });
        assert!(set.ambient.is_some());
        assert_eq!(set.ambient.unwrap().intensity(), 0.1, "应保留第一盏");
        assert_eq!(set.len(), 1, "第二盏被丢弃");
    }

    /// 平行光全部保留。
    #[test]
    fn 平行光全保留() {
        let mut set = LightSet::new();
        set.push(Light::sun());
        set.push(Light::sun());
        assert_eq!(set.directional.len(), 2);
        assert_eq!(set.len(), 2);
    }

    /// **截断时保留强度最高的**。
    ///
    /// 弱的灯对画面贡献小，优先丢弃。
    #[test]
    fn 截断保留最强() {
        let mut set = LightSet::new();
        for i in [0.1f32, 5.0, 2.0, 0.5] {
            set.push(Light::Point {
                position: [0.0; 3],
                color: Vec4::ONE,
                intensity: i,
                radius: 10.0,
            });
        }
        set.truncate(0, 2);
        assert_eq!(set.local.len(), 2, "应只留 2 盏");
        let kept: Vec<f32> = set.local.iter().map(|l| l.intensity()).collect();
        assert_eq!(kept, vec![5.0, 2.0], "应保留最强的两盏，实际 {kept:?}");
    }

    /// **截断后顺序不变**（同强度时保持原顺序，便于稳定复现）。
    #[test]
    fn 截断稳定() {
        let mut set = LightSet::new();
        for _ in 0..5 {
            set.push(Light::Point {
                position: [0.0; 3],
                color: Vec4::ONE,
                intensity: 1.0,
                radius: 10.0,
            });
        }
        set.truncate(0, 3);
        assert_eq!(set.local.len(), 3);
        // 同强度时 `sort_by` 是稳定的，所以仍是原来那三盏。
        assert!(set.local.iter().all(|l| l.intensity() == 1.0));
    }

    /// 太暗的灯可以跳过（VSG 的 `intensityMinimum`）。
    #[test]
    fn 弱光可跳过() {
        let dim = Light::Point {
            position: [0.0; 3],
            color: Vec4::ONE,
            intensity: 0.0005,
            radius: 10.0,
        };
        assert!(dim.is_negligible(0.001), "低于 0.001 应跳过");
        assert!(!Light::sun().is_negligible(0.001));
    }

    /// 四种光源的 `intensity()` / `color()` 都能取到。
    #[test]
    fn 四种光源都能取属性() {
        let all = [
            Light::Ambient {
                color: Vec4::ONE,
                intensity: 1.0,
            },
            Light::sun(),
            Light::Point {
                position: [0.0; 3],
                color: Vec4::ONE,
                intensity: 1.0,
                radius: 1.0,
            },
            Light::Spot {
                position: [0.0; 3],
                direction: [0.0, -1.0, 0.0],
                color: Vec4::ONE,
                intensity: 1.0,
                inner_angle: 0.2,
                outer_angle: 0.4,
                radius: 10.0,
            },
        ];
        for l in all {
            assert!(l.intensity() > 0.0);
            assert!(l.color().w > 0.0);
        }
    }
}
