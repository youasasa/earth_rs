//! 全项目坐标、单位与矩阵约定。
//!
//! # 为什么单独成文件
//!
//! 三维地球引擎最常见的灾难不是算法错，而是**约定不一致**：
//! 有人以为视空间是左手系，有人以为是右手系；有人传弧度，有人传角度；
//! 有人在对数深度里用 `0.0` 清屏，有人用 `1.0`。
//! 这类 bug 不会编译报错，只会在某一帧、某个角度、某台设备上出现。
//!
//! 所以把约定写成代码常量 + 文档 + 测试，让每个 crate 都引用同一份。
//!
//! # 与 CesiumJS 1.146 的关系
//!
//! 这里的约定与 CesiumJS 保持一致（右手 ECEF、视空间 -Z、弧度），
//! 唯一刻意不同的是 **裁剪深度采用 Reverse-Z**，因为 wgpu 的 WebGPU 语义是 0..1，
//! 而 Reverse-Z 在 0..1 区间上对近平面精度的改善远大于 0..1 的正向分布。
//! CesiumJS 在 WebGL 下用的是反向深度 + 浮点深度纹理，思路一致。

/// 地球椭球：WGS84（EPSG:4978 的基准椭球）。
pub mod ellipsoid {
    /// 长半轴 a，单位米。
    ///
    /// 与 CesiumJS `Ellipsoid.WGS84.radii.x` 完全一致。
    pub const SEMI_MAJOR_AXIS: f64 = 6_378_137.0;

    /// 短半轴 b，单位米。
    ///
    /// 由扁率 f = 1/298.257223563 推导：b = a(1 - f)。
    pub const SEMI_MINOR_AXIS: f64 = 6_356_752.314_245_179;

    /// 扁率 f。
    pub const FLATTENING: f64 = 1.0 / 298.257_223_563;

    /// 第一偏心率平方 e²。
    ///
    /// **推导值，不硬编码。** 手抄这类常数几乎必然写错一位数字，
    /// 而错误只在极区或高海拔才显现，极难排查。
    /// 这里改成 `const fn` 直接算：既有编译期常量性，又永远与 a、f 自洽。
    pub const fn eccentricity_squared() -> f64 {
        let f = FLATTENING;
        2.0 * f - f * f
    }

    /// 第二偏心率平方 e'² = e² / (1 - e²)。
    pub const fn second_eccentricity_squared() -> f64 {
        let e2 = eccentricity_squared();
        e2 / (1.0 - e2)
    }
}

/// 坐标系方向约定。
pub mod axes {
    /// 世界坐标（ECEF）为右手系，f64，单位米。
    ///
    /// - +X 指向赤道与本初子午线交点（经度 0°，纬度 0°）
    /// - +Y 指向赤道与东经 90° 交点
    /// - +Z 指向北极
    pub const WORLD_IS_RIGHT_HANDED: bool = true;

    /// 视空间为右手系，**相机前方为 -Z**。
    ///
    /// 这是 OpenGL / WebGL / Vulkan 的传统约定，与 CesiumJS 一致。
    /// 注意与某些引擎的 +Z 前向不同，写投影矩阵时极易搞错。
    pub const VIEW_FORWARD_IS_NEGATIVE_Z: bool = true;

    /// 裁剪空间深度范围为 `[0.0, 1.0]`（WebGPU 语义）。
    ///
    /// 这**不是** OpenGL 的 `[-1.0, 1.0]`。写投影矩阵时若沿用 OpenGL 公式，
    /// 几何体会被近平面裁掉一半。
    pub const CLIP_DEPTH_ZERO_TO_ONE: bool = true;

    /// 采用 Reverse-Z：近平面映射到深度 1.0，远平面映射到 0.0。
    ///
    /// 因此清屏深度必须是 `0.0`，深度比较函数必须是 `Greater`（不是 `Less`）。
    pub const DEPTH_REVERSE_Z: bool = true;

    /// Reverse-Z 下的清屏深度值。
    pub const DEPTH_CLEAR_VALUE: f32 = 0.0;

    /// Reverse-Z 下的深度比较方式。
    ///
    /// 取值为 `wgpu::CompareFunction::Greater`，此处用字符串避免本层依赖 wgpu。
    pub const DEPTH_COMPARE: &str = "Greater";
}

/// 单位约定。
pub mod units {
    /// 内部角度一律用**弧度**。
    ///
    /// SDK 对外提供 degrees 构造器，但内核不做角度换算。
    pub const ANGLE_IS_RADIANS: bool = true;

    /// 长度一律用**米**。
    pub const LENGTH_IS_METERS: bool = true;

    /// 默认高程基准为 WGS84 椭球高。
    ///
    /// 正高（orthometric height）数据必须经过显式的大地水准面模型转换，
    /// 不能直接当椭球高使用。
    pub const HEIGHT_DATUM_IS_ELLIPSOID: bool = true;
}

/// 矩阵约定。
pub mod matrices {
    /// 矩阵按**列主序**存储（column-major），与 WGSL 的 `mat4x4<f32>` 内存布局一致。
    ///
    /// glam 默认也是列主序，因此 `Mat4` 可直接 `bytemuck` 后传给 GPU。
    /// 若改用行主序实现，每处上传都要转置，必然出错。
    pub const COLUMN_MAJOR: bool = true;

    /// 变换组合顺序：`world = parent * local`。
    ///
    /// 即父变换左乘子变换。CesiumJS 的 `Matrix4.multiply(parent, local, result)`
    /// 语义相同。
    pub const COMPOSE_PARENT_TIMES_LOCAL: bool = true;

    /// 法线变换使用线性部分的**逆转置**。
    ///
    /// 非均匀缩放下直接用模型矩阵变换法线会导致光照错误。
    pub const NORMAL_USES_INVERSE_TRANSPOSE: bool = true;
}

/// 地理坐标数据源约定。
pub mod geographic {
    /// 中国区域的 GCJ-02 / BD-09 坐标**不是** WGS84。
    ///
    /// 引擎内核只接受 WGS84。任何偏转坐标系必须在 provider 层显式转换，
    /// 并附带诊断信息。否则整幅底图会偏移数百米而表面上“看起来正常”。
    pub const NON_WGS84_MUST_DECLARE: bool = true;
}

/// 渲染精度预算。
pub mod precision {
    /// GPU 顶点坐标使用 f32。
    pub const GPU_VERTEX_IS_F32: bool = true;

    /// CPU 世界坐标使用 f64。
    pub const CPU_WORLD_IS_F64: bool = true;

    /// f32 在 6.4e6 米量级（地球半径）的最小可分辨间隔，单位米。
    ///
    /// f32 尾数 24 位，6.4e6 处的 ULP 约为 `2^-23 * 2^23 ≈ 1` 米量级。
    /// 这意味着把绝对 ECEF 坐标直接放进 f32 顶点，
    /// 顶点抖动就在 1 米量级 —— 地表会出现明显“雪花”。
    ///
    /// 这正是必须做相机相对渲染的定量理由。
    pub const F32_ULP_AT_EARTH_RADIUS_METERS: f32 = 0.5;

    /// 顶点坐标必须相对某个局部原点，而不是绝对 ECEF。
    pub const VERTICES_LOCAL_TO_ORIGIN: bool = true;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn 椭球参数自洽() {
        // b 必须由 a 与 f 推导出来，不能独立填写
        let b = ellipsoid::SEMI_MAJOR_AXIS * (1.0 - ellipsoid::FLATTENING);
        assert!((b - ellipsoid::SEMI_MINOR_AXIS).abs() < 1e-6);

        // e² = 2f - f²
        let f = ellipsoid::FLATTENING;
        let e2 = ellipsoid::eccentricity_squared();
        assert!((e2 - (2.0 * f - f * f)).abs() < 1e-18);

        // e'² = e² / (1 - e²)
        let ep2 = ellipsoid::second_eccentricity_squared();
        assert!((ep2 - e2 / (1.0 - e2)).abs() < 1e-18);

        // 与高精度参考值对照（10 位有效数字即可判定）
        assert!((e2 - 0.006_694_379_990_141_317).abs() < 1e-16);
        assert!((ep2 - 0.006_739_496_742_276_435).abs() < 1e-15);
    }

    #[test]
    fn 与cesium常量一致() {
        // 这些数字直接取自 CesiumJS 1.146 Ellipsoid.WGS84
        assert_eq!(ellipsoid::SEMI_MAJOR_AXIS, 6_378_137.0);
        // CesiumJS 的 b = 6356752.3142451793；f64 无法表示全部末位，截到可表示精度
        assert!((ellipsoid::SEMI_MINOR_AXIS - 6_356_752.314_245_179).abs() < 1e-9);
    }

    #[test]
    fn 精度预算能被验证() {
        // f32 在 6.4e6 处的 ULP 应落在 0.25~1.0 米之间
        let v: f32 = 6_400_000.0;
        let next = f32::from_bits(v.to_bits() + 1);
        let ulp = next - v;
        assert!(ulp > 0.25 && ulp < 1.0, "实际 ULP = {ulp}");

        // 常量预算必须与实际测得的 ULP 同量级，不能虚报
        const {
            assert!(precision::F32_ULP_AT_EARTH_RADIUS_METERS <= 1.0);
            assert!(precision::F32_ULP_AT_EARTH_RADIUS_METERS > 0.25);
        }
    }

    #[test]
    fn 反z约定必须成对() {
        // 开了 Reverse-Z 就必须用 0.0 清屏 + Greater 比较，三者不能拆。
        // 用 const 断言：如果将来有人改了其中一个而没改其余，编译就失败。
        const {
            assert!(axes::DEPTH_REVERSE_Z);
            assert!(axes::DEPTH_CLEAR_VALUE == 0.0);
        }
        assert_eq!(axes::DEPTH_COMPARE, "Greater");
    }
}
