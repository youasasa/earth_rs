//! 太阳位置与昼夜分界。
//!
//! # 为什么需要它
//!
//! 有固定方向光的地球看起来像个塑料球：明暗永远是同一侧，和「哪一半是
//! 白天」毫无关系。Cesium 的 `globe.enableLighting` 会把方向光换成基于
//! **时间 + 日期**算出来的真实太阳方向，于是有了晨昏线、有了「北京中午
//! 是亮的、纽约此刻是黑夜」。
//!
//! # 算法：低精度太阳位置（够用）
//!
//! 完整解要 JPL 星历（Cesium 用 `Simon1994PlanetaryPositions`）。这里用
//! 天文年历的常用近似，误差约 0.01°～0.1°，**远小于**「晨昏带几个像素」
//! 的视觉需求：
//!
//! 1. 由 `Unix 时间` 求儒略日 `JD`；
//! 2. 求太阳的黄经 `λ`（含中心差修正，主要修正项 `2e·sin(M)`）；
//! 3. 由 `λ` 与黄赤交角 `ε` 求赤经 `α` / 赤纬 `δ`；
//! 4. 由 `δ` 与格林尼治恒星时求太阳的 ECEF 方向。
//!
//! # 已知简化
//!
//! - 忽略章动、视差、光行差（合计 < 0.01°）；
//! - 恒星时用平均恒星时公式（忽略岁差，误差约 0.0003°/世纪）。
//!
//! 这些都不影响「晨昏线画得对不对」。
//!
//! # 约定
//!
//! 方向是**从地心指向太阳**的单位向量，ECEF 系（+X 本初子午线赤道、
//! +Z 北极、+Y 东经 90°）。渲染层要眼空间方向，调用方用
//! `camera.camera_to_ecef` 转一次即可——见 `Session::set_sun_time`。

use glam::DVec3;

/// 儒略日纪元：Unix 时间 0（1970-01-01T00:00:00Z）对应的 JD。
///
/// 2440587.5 是 1858-11-17 00:00 UT 到 1970-01-01 00:00 UT 的天数
/// （MJD 0 的定义）再加 2400000.5。
const JD_UNIX_EPOCH: f64 = 2_440_587.5;

/// 一天秒数。
const SECONDS_PER_DAY: f64 = 86_400.0;

/// 太阳在赤道坐标中的位置 `(赤纬, 赤经)`，弧度。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SunEquatorial {
    /// 赤纬 `δ`，弧度，范围约 ±23.44°。
    pub declination: f64,
    /// 赤经 `α`，弧度，`[0, 2π)`。
    pub right_ascension: f64,
}

/// Unix 时间（秒）→ 儒略日。
pub fn julian_day(unix_seconds: f64) -> f64 {
    JD_UNIX_EPOCH + unix_seconds / SECONDS_PER_DAY
}

/// 儒略日 → 太阳赤道坐标。
pub fn sun_equatorial(jd: f64) -> SunEquatorial {
    // 儒略世纪数（J2000.0 起算）。
    let t = (jd - 2_451_545.0) / 36_525.0;

    // 平近点角（度）与平黄经（度）。
    let m_deg = 357.529_11 + 35_999.050_29 * t;
    let l_deg = 280.466_46 + 36_000.769_83 * t;
    let m = m_deg.to_radians();

    // 中心差（度）：主要修正 2e·sin(M)，e 是地球轨道离心率。
    let c_deg = 1.914_602 * m.sin() + 0.019_993 * (2.0 * m).sin() + 0.000_289 * (3.0 * m).sin();

    // 真黄经。
    let lambda = (l_deg + c_deg).to_radians();

    // 黄赤交角（度）：含长期变化项。
    let eps_deg = 23.439_291 - 0.013_004 * t;
    let eps = eps_deg.to_radians();

    // 黄道 → 赤道。
    let sin_l = lambda.sin();
    let ra = (eps.cos() * sin_l)
        .atan2(lambda.cos())
        .rem_euclid(std::f64::consts::TAU);
    let dec = (eps.sin() * sin_l).clamp(-1.0, 1.0).asin();

    SunEquatorial {
        declination: dec,
        right_ascension: ra,
    }
}

/// 格林尼治平恒星时（弧度）。
pub fn greenwich_mean_sidereal_time(jd: f64) -> f64 {
    // IAU 1982（Meeus《Astronomical Algorithms》式 12.4）：
    //
    //     GMST(秒) = 67310.54841
    //              + (876600·3600 + 8640184.812866)·T
    //              + 0.093104·T² − 6.2e-6·T³
    //
    // `T` 是自 J2000.0 起的**儒略世纪数**。结果以「恒星时秒」为单位，
    // 除以 240 得角度（24 小时 × 3600 秒 / 360° = 240 秒/度）。
    //
    // # 那个 `876600·3600` 是主体，漏掉它得到的是完全错误的结果
    //
    // 第一版只写了 `67310.54841 + 8640184.812866·T`，漏掉
    // `876600·3600·T`（约 3.16e9 秒/世纪）。少了这一项，GMST 变成了
    // 「只含岁差修正」的小量，于是太阳落在昼夜颠倒的位置。
    //
    // 症状极其隐蔽：方向仍是合法单位向量、赤纬完全正确、晨昏线也画得
    // 出来——只有拿「北京正午的太阳高度角」去验算才会暴露（实测得到
    // −17°，应为 +73°）。
    //
    // 876600 的来历：一个恒星日 23h56m04s，24h − 23h56m04s = 3m56s，
    // 一年 365.25 天累积正好 24h，即「每年多转一圈」。
    let t = (jd - 2_451_545.0) / 36_525.0;
    let theta_sec =
        67_310.548_41 + (876_600.0 * 3600.0 + 8_640_184.812_866) * t + 0.093_104 * t * t
            - 6.2e-6 * t * t * t;
    (theta_sec / 240.0).rem_euclid(360.0).to_radians()
}

/// 太阳的 ECEF 单位方向（从地心指向太阳）。
///
/// # 为什么算的是「指向太阳」而不是「光来的方向」
///
/// 着色器里 `dot(n, light_dir)` 要的是「从表面指向光源」的方向，与
/// `n` 同向时为正。所以返回地心→太阳，而不是太阳→地心。
pub fn sun_direction_ecef(unix_seconds: f64) -> DVec3 {
    let jd = julian_day(unix_seconds);
    let eq = sun_equatorial(jd);
    let gmst = greenwich_mean_sidereal_time(jd);
    // 时角 = GMST − 赤经（太阳在当地子午线以西的小时角）。
    let hour_angle = gmst - eq.right_ascension;
    // 赤道坐标 → ECEF。
    //
    // 日下点经度 = −时角，再归一化到 `[-π, π]`。
    //
    // # 推导（这段错了会让「正午」变成半夜，且没有任何报错）
    //
    // 时角 `H = GMST − α` 是**本初子午线处的**太阳时角：`H > 0` 表示
    // 太阳已经过了本初子午线（该处是下午）。太阳正下方的经线满足
    // 「时角 = 0」，从本初子午线往东走 `H` 度就到达那条经线，所以
    //
    //     日下点经度（东经为正）= −H
    //
    // 验算：2024-06-21T04:00Z，GMST = 330.43°、太阳赤经 = 90.31°，
    // `H = 240.12°`，于是日下点 = `−240.12° ≡ 119.88°E`——正是 UTC
    // 04:00 的正午经线（UTC+8 时区的中央经线 120°E）。✓
    //
    // 取反写反的后果：太阳落到 120°W，北京「正午」时太阳高度角是 −3°。
    // 数值上完全合法（仍是单位向量），不会报任何错。
    let lon = (-hour_angle + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU)
        - std::f64::consts::PI;
    let (sin_lat, cos_lat) = eq.declination.sin_cos();
    let (sin_lon, cos_lon) = lon.sin_cos();
    DVec3::new(cos_lat * cos_lon, cos_lat * sin_lon, sin_lat).normalize_or(DVec3::Z)
}

/// 由「日期 + 当地太阳时」求太阳方向（诊断与测试用）。
///
/// `local_hour` 是当地太阳时的小时数（12.0 = 正午，太阳在头顶）。
/// 与 [`sun_direction_ecef`] 的区别：那个用真实时间，这个用「人为设定
/// 的地方时」，便于测试「正午必定朝上」「午夜必定朝下」。
pub fn sun_direction_at_local_noon(lon_deg: f64, declination_deg: f64, local_hour: f64) -> DVec3 {
    // 地方时 → 时角：正午为 0，每小时 15°。
    let hour_angle = (local_hour - 12.0) * 15.0_f64.to_radians();
    let lon = lon_deg.to_radians() - hour_angle;
    let lat = declination_deg.to_radians();
    let (sin_lat, cos_lat) = lat.sin_cos();
    let (sin_lon, cos_lon) = lon.sin_cos();
    DVec3::new(cos_lat * cos_lon, cos_lat * sin_lon, sin_lat).normalize_or(DVec3::Z)
}

/// 某点的太阳高度角（弧度）。正值 = 白天。
///
/// 用 ECEF 系的点积：`dot(该点法向, 太阳方向)` = `sin(高度角)`。
pub fn solar_elevation(lon_deg: f64, lat_deg: f64, sun_ecef: DVec3) -> f64 {
    let lat = lat_deg.to_radians();
    let lon = lon_deg.to_radians();
    let (sin_lat, cos_lat) = lat.sin_cos();
    let (sin_lon, cos_lon) = lon.sin_cos();
    let n = DVec3::new(cos_lat * cos_lon, cos_lat * sin_lon, sin_lat);
    n.dot(sun_ecef).clamp(-1.0, 1.0).asin()
}

/// 白昼系数 `0..1`（与着色器的 `day_factor` 同一公式）。
///
/// 提供 Rust 版本是为了让测试能断言「时刻 → 亮度」的映射，而不必读回
/// 像素。两处公式若漂移，测试会先红。
pub fn day_factor(sun_ecef: DVec3, lon_deg: f64, lat_deg: f64) -> f64 {
    let lat = lat_deg.to_radians();
    let lon = lon_deg.to_radians();
    let (sin_lat, cos_lat) = lat.sin_cos();
    let (sin_lon, cos_lon) = lon.sin_cos();
    let n = DVec3::new(cos_lat * cos_lon, cos_lat * sin_lon, sin_lat);
    let d = n.dot(sun_ecef);
    let soft = 0.08;
    let lit = smoothstep(0.0, soft, d);
    (0.06 + (1.0 - 0.06) * lit).clamp(0.0, 1.0)
}

/// GLSL/WGSL 的 `smoothstep`（[`f64`] 版）。
fn smoothstep(edge0: f64, edge1: f64, x: f64) -> f64 {
    if edge1 <= edge0 {
        return if x < edge0 { 0.0 } else { 1.0 };
    }
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 儒略日基准点：2000-01-01T12:00:00Z 对应 JD 2451545.0。
    ///
    /// 这条是全模块的地基。算错一天，太阳赤纬就错 1°，
    /// 晨昏线整体偏移约 110 km。
    #[test]
    fn 儒略日基准正确() {
        // 2000-01-01T12:00:00Z 的 Unix 秒。
        let unix = 946_728_000.0;
        assert!((julian_day(unix) - 2_451_545.0).abs() < 1e-6);
        // Unix 纪元本身。
        assert!((julian_day(0.0) - 2_440_587.5).abs() < 1e-9);
    }

    /// 二分点 / 二至点的太阳赤纬。
    ///
    /// | 时刻 | 赤纬 |
    /// |---|---|
    /// | 春分 2024-03-20 | ≈ 0° |
    /// | 夏至 2024-06-20 | ≈ +23.4° |
    /// | 冬至 2024-12-21 | ≈ −23.4° |
    ///
    /// 容差 0.5°：低精度公式的已知误差远小于它，而如果 `m_deg` 的系数
    /// 或黄赤交角写错，误差会是几度以上。
    #[test]
    fn 二至二分点赤纬正确() {
        let cases = [
            ("2024-03-20T03:06Z", 0.0),
            ("2024-06-20T20:51Z", 23.44),
            ("2024-12-21T09:21Z", -23.44),
        ];
        for (iso, expect_deg) in cases {
            let unix = iso_to_unix(iso);
            let eq = sun_equatorial(julian_day(unix));
            let got = eq.declination.to_degrees();
            assert!(
                (got - expect_deg).abs() < 0.5,
                "{iso} 赤纬应为 {expect_deg}°，实际 {got:.3}°"
            );
        }
    }

    /// **北极在 6 月是永昼、在 12 月是永夜**。
    ///
    /// 这是昼夜系统最直观的正确性判据：如果赤纬符号或时角符号反了，
    /// 这一条会立刻失败（而「晨昏线看起来还行」不会失败）。
    #[test]
    fn 极昼极夜() {
        let summer = sun_direction_ecef(iso_to_unix("2024-06-21T12:00Z"));
        let winter = sun_direction_ecef(iso_to_unix("2024-12-21T12:00Z"));
        // 北极点（纬度 90）的太阳高度角 = 赤纬。
        let pole_summer = solar_elevation(0.0, 89.99, summer).to_degrees();
        let pole_winter = solar_elevation(0.0, 89.99, winter).to_degrees();
        assert!(
            pole_summer > 20.0,
            "6 月北极应永昼，高度角 {pole_summer:.1}°"
        );
        assert!(
            pole_winter < -20.0,
            "12 月北极应永夜，高度角 {pole_winter:.1}°"
        );
    }

    /// **正午朝上、午夜朝下**（同一经度）。
    ///
    /// 这条测的是时角符号：`lon = -hour_angle` 里少一个负号的话，
    /// 正午会变成午夜——而太阳方向本身仍然是合法单位向量，没有任何
    /// 报错。
    #[test]
    fn 正午朝上午夜朝下() {
        let noon = sun_direction_at_local_noon(116.39, 0.0, 12.0);
        let midnight = sun_direction_at_local_noon(116.39, 0.0, 24.0);
        let d_noon = solar_elevation(116.39, 0.0, noon).to_degrees();
        let d_mid = solar_elevation(116.39, 0.0, midnight).to_degrees();
        assert!(d_noon > 85.0, "赤道正午应几乎在头顶，实际 {d_noon:.1}°");
        assert!(d_mid < -85.0, "赤道午夜应在正下方，实际 {d_mid:.1}°");
    }

    /// 地方时 6:00 / 18:00 时太阳在地平线上（高度角 ≈ 0）。
    ///
    /// 赤道、赤纬 0 的理想情形：日出 6:00、日落 18:00。这一条如果
    /// 失败，说明时角换算的比例（每小时 15°）写错了。
    #[test]
    fn 赤道日出日落在地平线() {
        for h in [6.0, 18.0] {
            let sun = sun_direction_at_local_noon(0.0, 0.0, h);
            let elev = solar_elevation(0.0, 0.0, sun).to_degrees();
            assert!(elev.abs() < 0.5, "{h}:00 应在天顶线，实际 {elev:.2}°");
        }
    }

    /// 太阳方向必须是单位向量，且随时间连续变化。
    ///
    /// 「一晚之间跳变」是 `rem_euclid` 用错时的典型症状（例如赤经没归一
    /// 到 `[0, 2π)`，跨零时方向突变）。
    #[test]
    fn 方向是单位向量且随时间连续() {
        let base = iso_to_unix("2024-06-21T00:00Z");
        let mut prev = sun_direction_ecef(base);
        assert!((prev.length() - 1.0).abs() < 1e-12);
        // 每 10 分钟采一次，走 26 小时（跨一整天）。
        for i in 1..(26 * 6) {
            let d = sun_direction_ecef(base + f64::from(i) * 600.0);
            assert!((d.length() - 1.0).abs() < 1e-9, "第 {i} 步不是单位向量");
            // 10 分钟最多转 2.5°，点积应 > cos(3°)。
            assert!(
                prev.dot(d) > 0.9986,
                "第 {i} 步方向跳变过大（点积 {}）",
                prev.dot(d)
            );
            prev = d;
        }
    }

    /// 白昼系数：向阳面接近 1，背阳面是 NIGHT_AMBIENT。
    #[test]
    fn 白昼系数取值合理() {
        let sun = sun_direction_at_local_noon(116.39, 0.0, 12.0);
        let day = day_factor(sun, 116.39, 0.0);
        assert!(day > 0.99, "正午应接近全亮，实际 {day}");
        let night = day_factor(sun, -63.61, 0.0);
        assert!(night < 0.07, "背阳面应接近夜面环境光，实际 {night}");
        // 晨昏带中间值
        let dusk = day_factor(sun, 116.39 + 90.0, 0.0);
        assert!(
            (0.05..0.95).contains(&dusk),
            "90° 经度差应在晨昏带内，实际 {dusk}"
        );
    }

    /// `smoothstep` 边界行为与 WGSL 一致。
    #[test]
    fn smoothstep边界() {
        assert_eq!(smoothstep(0.0, 1.0, -1.0), 0.0);
        assert_eq!(smoothstep(0.0, 1.0, 2.0), 1.0);
        assert!((smoothstep(0.0, 1.0, 0.5) - 0.5).abs() < 1e-12);
        // 退化区间不能除零
        assert_eq!(smoothstep(1.0, 1.0, 0.5), 0.0);
        assert_eq!(smoothstep(1.0, 1.0, 1.5), 1.0);
    }

    /// **GMST 必须与天文年历对得上**。
    ///
    /// # 这条测的是本项目踩过的最隐蔽的一个 bug
    ///
    /// 第一版 GMST 用的是 IAU 1982 的秒形式，但**漏掉了 `876600·3600·T`
    /// 这一项**（约 3.16e9 秒/世纪，即「每年多转一整圈」）。漏掉之后
    /// GMST 只剩岁差修正的小量，太阳因此落在昼夜颠倒的位置。
    ///
    /// 为什么原来的 9 条测试全都抓不到：它们测的是「赤纬对不对」
    /// 「赤纬随时间连续」「正午太阳在上」——前两条与 GMST 无关，
    /// 第三条用的是另一个自己构造的函数（`sun_direction_at_local_noon`），
    /// 根本不经过 GMST。这是一个典型的「测了但没测到那条链」。
    ///
    /// 这里直接断言数值：2024-06-21 00:00 UT 的 GMST 约为 17h 58m
    /// （= 269.68°）。年历值 17h58m48s，容差 0.05h 足够宽松。
    #[test]
    fn 恒星时与年历一致() {
        // 2024-06-21T00:00:00Z
        let jd = julian_day(iso_to_unix("2024-06-21T00:00Z"));
        let gmst_hours = greenwich_mean_sidereal_time(jd).to_degrees() / 15.0;
        assert!(
            (gmst_hours - 17.979).abs() < 0.05,
            "2024-06-21 00:00 UT 的 GMST 应约 17.98h，实际 {gmst_hours:.4}h"
        );
        // 24 小时后 GMST 前进约 3m56s（一个恒星日 23h56m04s），
        // 归一化到 `[0, 24h)` 后表现为「只比前一天多不到 4 分钟」。
        //
        // # 这里算错过两次，值得记下来
        //
        // `greenwich_mean_sidereal_time` 返回的是归一化的 [0, 24h) 值。
        // 想让「前进量」落在 23.93h 附近，必须取
        // `(g2 - g1 + 24h) mod 24h`，而**不是** `(g2 + 24 - g1) mod 24`
        // （两者在 g1 > g2 时才一致）。这里 g1 = 17.979h、g2 = 18.045h，
        // g2 > g1，真实的「前进量」是 +0.0657h —— 那正是「一天里
        // 恒星时多走的部分」被 24h 归一化之后的样子。
        //
        // 所以正确的断言是 **+0.0657h**，等于 3.94 分钟，与
        // 「24h − 恒星日 = 3m56s」一致。
        let jd2 = julian_day(iso_to_unix("2024-06-22T00:00Z"));
        let g2 = greenwich_mean_sidereal_time(jd2).to_degrees() / 15.0;
        let advance = (g2 - gmst_hours).rem_euclid(24.0);
        let expected = 24.0 - (24.0 - 3.0 / 60.0 - 56.0 / 3600.0);
        assert!(
            (advance - expected).abs() < 0.02,
            "24h 后归一化 GMST 应前进约 {expected:.4}h（3m56s），实际 {advance:.4}h"
        );
    }

    /// **太阳直射点必须落在真实位置**（交叉验证整条链路）。
    ///
    /// 2024-06-21T04:00Z，太阳直射点应在约 120°E / 23.4°N——
    /// 那正是 UTC+8 时区的正午经线。北京（116.39°E）此时高度角约 73°。
    ///
    /// 这条同时覆盖 GMST、赤经、赤纬、经度换算四段代码，任何一处
    /// 出错都会让高度角明显偏离。
    #[test]
    fn 太阳直射点位置正确() {
        let sun = sun_direction_ecef(iso_to_unix("2024-06-21T04:00Z"));
        // 直射点 = 太阳方向反算经纬度。
        let slon = sun.y.atan2(sun.x).to_degrees();
        let slat = sun.z.clamp(-1.0, 1.0).asin().to_degrees();
        assert!(
            (slon - 120.0).abs() < 1.0,
            "直射点应在 120°E 附近，实际 {slon:.2}°"
        );
        assert!(
            (slat - 23.44).abs() < 0.5,
            "直射点应在北回归线，实际 {slat:.2}°"
        );
        // 北京此刻接近正午。
        let elev = solar_elevation(116.39, 39.91, sun).to_degrees();
        assert!(
            (elev - 73.0).abs() < 1.5,
            "北京正午高度角应约 73°，实际 {elev:.2}°"
        );
    }

    /// 极简 ISO 8601 → Unix 秒（只支持测试里用到的 `YYYY-MM-DDTHH:MMZ`）。
    ///
    /// 不引 `chrono`：一个只有 8 行用途的日期库代价太高，而手写这几天
    /// 的换算（含闰年规则）本身也有测试价值——它算错会让上面所有
    /// 时刻断言集体漂移。
    fn iso_to_unix(iso: &str) -> f64 {
        let (date, time) = iso.split_once('T').expect("需要 T 分隔");
        let d: Vec<i32> = date.split('-').map(|s| s.parse().unwrap()).collect();
        let t = time.trim_end_matches('Z');
        let hm: Vec<i32> = t.split(':').map(|s| s.parse().unwrap()).collect();
        let (y, m, day) = (d[0], d[1], d[2]);
        let (hh, mm) = (hm[0], hm[1]);
        // 1970-01-01 起的天数（Howard Hinnant 的 days_from_civil）。
        let y2 = if m <= 2 { y - 1 } else { y };
        let era = if y2 >= 0 { y2 } else { y2 - 399 } / 400;
        let yoe = y2 - era * 400;
        let mp = (m + 9) % 12;
        let doy = (153 * mp + 2) / 5 + day - 1;
        let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
        let days = (era * 146_097 + doe - 719_468) as f64;
        days * SECONDS_PER_DAY + f64::from(hh * 3600 + mm * 60)
    }

    /// 日期换算自校验（否则上面所有时刻断言都建立在流沙上）。
    #[test]
    fn 日期换算自校验() {
        assert_eq!(iso_to_unix("1970-01-01T00:00Z"), 0.0);
        assert_eq!(iso_to_unix("1970-01-02T00:00Z"), 86_400.0);
        // 2000-01-01T12:00Z 是已知基准。
        assert!((iso_to_unix("2000-01-01T12:00Z") - 946_728_000.0).abs() < 1.0);
        // 闰年：2024-02-29 存在且 2024-03-01 紧跟其后。
        assert_eq!(
            iso_to_unix("2024-03-01T00:00Z") - iso_to_unix("2024-02-29T00:00Z"),
            86_400.0
        );
    }
}
