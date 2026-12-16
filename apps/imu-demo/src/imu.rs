//! 串口 IMU（MPU-6050）→ 姿态 → 世界坐标旋转。
//!
//! # 数据格式（串口每行一条 ASCII）
//!
//! | 一行内容 | 含义 |
//! | --- | --- |
//! | `q,w,x,y,z`（或 `Q:` / `QUAT` 前缀） | 四元数，**标量在前**（推荐） |
//! | `Q4 x y z w` | 四元数，**标量在后** |
//! | `pitch,roll,yaw`（3 个数，度） | 欧拉角 → 四元数 |
//! | `a,ax,ay,az` 或 `A: ax ay az` | 加速度计三轴（任意单位）→ 倾角 |
//!
//! 分隔符（空格 / 逗号 / 冒号 / 等号）都接受。
//!
//! # 轴向
//!
//! 姿态用**加速度计的「向上」**来对齐：[`Quat::from_accel`] 构造 q 使
//! `q · (acc 方向) = 世界 +Y`。所以**不假定芯片哪根轴朝上**——板子
//! 平放、竖放、侧放都行，只要 acc 指的方向就是它自己的「上」。
//!
//! 渲染世界是 X 右 / Y 上 / -Z 前（glam 右手系）。

/// 四元数（标量在前）。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Quat {
    /// 标量。
    pub w: f64,
    /// x。
    pub x: f64,
    /// y。
    pub y: f64,
    /// z。
    pub z: f64,
}

impl Quat {
    /// 单位四元数。
    pub const IDENTITY: Quat = Quat {
        w: 1.0,
        x: 0.0,
        y: 0.0,
        z: 0.0,
    };

    /// 构造（不归一化）。
    pub fn new(w: f64, x: f64, y: f64, z: f64) -> Self {
        Self { w, x, y, z }
    }

    /// 归一化；模长非法（0 / NaN）时返回 None。
    pub fn normalized(self) -> Option<Quat> {
        let n = (self.w * self.w + self.x * self.x + self.y * self.y + self.z * self.z).sqrt();
        if !n.is_finite() || n < 1e-9 {
            return None;
        }
        Some(Quat::new(self.w / n, self.x / n, self.y / n, self.z / n))
    }

    /// 转成 glam 的 `DQuat`（渲染层用）。
    pub fn to_glam(self) -> glam::DQuat {
        glam::DQuat::from_xyzw(self.x, self.y, self.z, self.w)
    }

    /// 欧拉角（度）→ 四元数：`q = q_z(yaw) * q_y(roll) * q_x(pitch)`。
    pub fn from_euler_deg(pitch: f64, roll: f64, yaw: f64) -> Quat {
        let (p, r, y) = (
            pitch.to_radians() * 0.5,
            roll.to_radians() * 0.5,
            yaw.to_radians() * 0.5,
        );
        let (sp, cp) = (p.sin(), p.cos());
        let (sr, cr) = (r.sin(), r.cos());
        let (sy, cy) = (y.sin(), y.cos());
        Quat::new(
            cp * cr * cy + sp * sr * sy,
            sp * cr * cy - cp * sr * sy,
            cp * sr * cy + sp * cr * sy,
            cp * cr * sy - sp * sr * cy,
        )
        .normalized()
        .unwrap_or(Quat::IDENTITY)
    }

    /// 加速度计读数 → 姿态四元数（**不假定哪根轴朝上**）。
    ///
    /// # 语义：把世界 +Y（上）对齐到加速度计的「向上」
    ///
    /// 加速度计测的是比力：静止时读数方向 = 向上。这里构造一个四元数
    /// q，把世界 +Y 转到 **acc 方向**（单位向量间的「最短弧旋转」）。
    ///
    /// - 平放（acc≈(0,0,+1g)，即 Z 轴朝上）→ q 把世界 Y 转到传感器 Z：
    ///   传感器的 Z 就对应世界的「上」。
    /// - 板子怎么装都行：只要 acc 指向世界 Y，立方体就正放。
    ///
    /// 只还原 roll/pitch（yaw 由陀螺仪积分给，加速度计不可观）。
    pub fn from_accel(ax: f64, ay: f64, az: f64) -> Option<Quat> {
        let g = (ax * ax + ay * ay + az * az).sqrt();
        if !g.is_finite() || g < 1e-6 {
            return None;
        }
        // 「向上」 = 归一化 acc（加速度计测比力，静止时指向向上，
        // 手机平放 az=+1g）。这是**传感器坐标系里的向上**。
        let up = [ax / g, ay / g, az / g];
        // 构造 q，使 **q · up = 世界 +Y**（把传感器的「上」转到世界的「上」）。
        // 最短弧：轴 = up × Y，角 = acos(up·Y)。
        let dot = up[1].clamp(-1.0, 1.0);
        if dot > 0.999_999 {
            return Some(Quat::IDENTITY); // up 已经朝世界 Y
        }
        if dot < -0.999_999 {
            // up 与世界 Y 反向 → 绕 X 转 180°。
            return Some(Quat::new(0.0, 1.0, 0.0, 0.0));
        }
        // 把 up 转到世界 Y 的轴：(−up_z, 0, up_x) 对 up=(0,0,1) 得 (-1,0,0)，
        // 即**绕 X 转 -90°**——它把 Z 转到 +Y（+90° 则转 Z 到 -Y，反了）。
        let axis = [-up[2], 0.0, up[0]];
        let angle = dot.acos();
        let sin = angle.sin();
        let (nx, nz) = (axis[0] / sin, axis[2] / sin);
        let half = angle * 0.5;
        let s = half.sin();
        Some(Quat::new(half.cos(), nx * s, 0.0, nz * s))
    }
}

/// 四元数乘法（公开给 main.rs 的校准用）。
pub fn mul_quat(a: Quat, b: Quat) -> Quat {
    mul(a, b)
}

/// 四元数乘法 `a * b`（Hamilton，先 b 后 a）。
fn mul(a: Quat, b: Quat) -> Quat {
    Quat {
        w: a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
        x: a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        y: a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        z: a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
    }
}

/// 解析一行 IMU 文本 → 姿态四元数（已转到世界坐标系）。
///
/// 返回 None 表示「不认识这行」（调用方跳过，不当作错误）。
pub fn parse_line(line: &str) -> Option<Quat> {
    let line = line.trim();
    if line.is_empty() || line.starts_with('#') {
        return None;
    }
    let lower = line.to_ascii_lowercase();
    let is_quat_wfirst = lower.starts_with("q:")
        || lower.starts_with("q=")
        || lower.starts_with("q ")
        || lower.starts_with("q,")
        || lower.starts_with("quat");
    let is_quat_wlast = lower.starts_with("q4");
    let is_accel_tagged = lower.starts_with("a:")
        || lower.starts_with("a=")
        || lower.starts_with("a ")
        || lower.starts_with("a,");
    // STM32（用户的固件）每行：`ACC ax ay az | GYRO gx gy gz`。
    // 这是「加速度 + 角速度」的合并行——不能按 3 个数字当欧拉角了。
    if lower.starts_with("acc ") || lower.starts_with("acc,") || lower.starts_with("acc:") {
        return parse_acc_gyro_line(line);
    }

    // 取所有数字（跳过前缀字母/标点）。
    // **但 `Q4` 前缀里的「4」不是数据**——要先剥掉 Q4 两个字符。
    let body = if is_quat_wlast { &line[2..] } else { line };
    let nums: Vec<f64> = body
        .split(|c: char| {
            !(c.is_ascii_digit() || c == '.' || c == '-' || c == '+' || c == 'e' || c == 'E')
        })
        .filter_map(|s| s.parse::<f64>().ok())
        .collect();

    if is_quat_wlast {
        if nums.len() >= 4 {
            return Quat::new(nums[3], nums[0], nums[1], nums[2]).normalized();
        }
        return None;
    }
    if is_quat_wfirst {
        if nums.len() >= 4 {
            return Quat::new(nums[0], nums[1], nums[2], nums[3]).normalized();
        }
        return None;
    }
    if is_accel_tagged {
        if nums.len() >= 3 {
            return Quat::from_accel(nums[0], nums[1], nums[2]);
        }
        return None;
    }
    // 无前缀：按字段个数猜。
    match nums.len() {
        // 3 个 → 欧拉角（度）：pitch, roll, yaw。直接当世界姿态用。
        3 => Some(Quat::from_euler_deg(nums[0], nums[1], nums[2])),
        // 4 个 → 四元数（标量在前），直接当世界姿态用。
        4 => Quat::new(nums[0], nums[1], nums[2], nums[3]).normalized(),
        _ => None,
    }
}

/// 解析 **`ACC ax ay az | GYRO gx gy gz`** 格式的行（STM32 固件输出）。
///
/// 只返回**加速度部分**算的倾角四元数（roll/pitch）；角速度（gyro）在
/// 这里**不用**（没有时间戳无法积分）。要按时间积分 gyro，用
/// [`GyroIntegrator`] 单独喂。
///
/// 每行必须是 6 个数字（`ACC` 后 3 个、`GYRO` 后 3 个，中间 `|` 分隔）。
pub fn parse_acc_gyro_line(line: &str) -> Option<Quat> {
    let (acc, _gyro) = split_acc_gyro(line)?;
    Quat::from_accel(acc[0], acc[1], acc[2])
}

/// 把 `ACC a b c | GYRO gx gy gz` 拆成 `(加速度 3 元, 角速度 3 元)`。
pub fn split_acc_gyro(line: &str) -> Option<([f64; 3], [f64; 3])> {
    let lower = line.to_ascii_lowercase();
    let bar = lower.find('|')?;
    // 左边：ACC + 3 个数；右边：GYRO + 3 个数。
    let nums = |s: &str| -> Vec<f64> {
        s.split(|c: char| {
            !(c.is_ascii_digit() || c == '.' || c == '-' || c == '+' || c == 'e' || c == 'E')
        })
        .filter_map(|x| x.parse::<f64>().ok())
        .collect()
    };
    let a = nums(&line[..bar]);
    let g = nums(&line[bar + 1..]);
    if a.len() < 3 || g.len() < 3 {
        return None;
    }
    Some(([a[0], a[1], a[2]], [g[0], g[1], g[2]]))
}

/// **角速度积分器**：用陀螺仪读数（任意单位）按时间积分出姿态变化。
///
/// 5 Hz 的串口输出意味着**每次读数间隔 200ms**——直接「把每行当一个
/// 姿态」会看到 5 帧/秒的跳变。积分器就是把「角速度 × 时间」累积成
/// 旋转，每帧（60fps）都能插出中间姿态。
///
/// # 单位
///
/// MPU-6050 原始陀螺仪读数是 **LSB**（灵敏度由满量程决定，常见
/// ±2000dps → 16.4 LSB/(°/s)）。[`GyroIntegrator::new`] 的 `lsb_per_dps`
/// 就是这个换算系数；`get_gyro()` 若已换算成 °/s，传 1.0 即可。
///
/// # 只积分差分（不积分绝对量）
///
/// 陀螺仪有零偏（静止时读数不为 0），直接积分会越转越快。这里采用
/// **短时差分**：每帧只取「本次读数 × dt」累加到四元数，并让姿态
/// 一点点衰回到「加速度计给出的绝对倾角」——这样既能 60fps 平滑，
/// 又不会越积越偏。
pub struct GyroIntegrator {
    /// 当前姿态（世界坐标系，四元数）。
    pub attitude: Quat,
    /// 上一帧时间。
    last: std::time::Instant,
    /// 每度/秒对应的原始读数（LSB/(°/s)）；若已是 °/s 就传 1.0。
    pub lsb_per_dps: f64,
    /// 衰减系数（每秒把姿态拉回加速度计倾角的比例，0..1）。
    pub correction: f64,
    /// 是否已经用第一帧加速度计对齐过（首次直接跳到绝对姿态）。
    ///
    /// # 为什么需要
    ///
    /// 从 `Quat::IDENTITY` 起步、靠 `correction` 慢慢收敛的话，板子
    /// 一开始是竖着的、姿态差 150°，要 30 秒才对齐——**一插上电立方体
    /// 是歪的**。所以第一次收到数据直接设成加速度计姿态：立刻正放。
    pub initialized: bool,
}

impl GyroIntegrator {
    /// 构造。
    pub fn new(lsb_per_dps: f64) -> Self {
        Self {
            attitude: Quat::IDENTITY,
            last: std::time::Instant::now(),
            lsb_per_dps: if lsb_per_dps > 0.0 { lsb_per_dps } else { 1.0 },
            correction: 0.02,
            initialized: false,
        }
    }

    /// 每帧调用：喂最新陀螺仪读数（3 轴原始值）与加速度计倾角，
    /// 返回 **平滑后的姿态**（世界坐标系）。
    ///
    /// `dt` 是距上次调用的秒数。`accel_quat` 是加速度计算的绝对倾角
    /// （给 [`GyroIntegrator::correction`] 做衰减目标）。
    pub fn step(&mut self, gyro: [f64; 3], accel_quat: Quat, dt: f64) -> Quat {
        if !self.initialized {
            // 第一帧：直接用加速度计给出的绝对姿态（立刻对齐，不慢慢漂）。
            self.initialized = true;
            self.attitude = accel_quat;
            return accel_quat;
        }
        let _ = self.last;
        self.last = std::time::Instant::now();
        let dt = dt.clamp(0.0, 0.1);
        // 角速度（°/s）→ 弧度/秒 → 这一帧转过的四元数增量。
        let k = self.lsb_per_dps;
        let (gx, gy, gz) = (gyro[0] / k, gyro[1] / k, gyro[2] / k);
        let half = 0.5 * dt;
        let dq = Quat::new(
            1.0,
            gx.to_radians() * half,
            gy.to_radians() * half,
            gz.to_radians() * half,
        );
        // 传感器坐标系里的旋转增量：attitude = attitude * dq
        // （先做 dq 再姿态；四元数乘法顺序按 Hamilton：q_new = q * dq）。
        let integrated = mul(self.attitude, dq).normalized().unwrap_or(self.attitude);
        // 衰减：往加速度计倾角靠一点（防止零偏累积）。
        let a = (self.correction * dt).clamp(0.0, 1.0);
        let blended = nlerp(integrated, accel_quat, a);
        self.attitude = blended;
        blended
    }
}

/// 四元数球面线性插值（简化为 nlerp：先线性后归一化，够用）。
fn nlerp(a: Quat, b: Quat, t: f64) -> Quat {
    let t = t.clamp(0.0, 1.0);
    Quat::new(
        a.w + (b.w - a.w) * t,
        a.x + (b.x - a.x) * t,
        a.y + (b.y - a.y) * t,
        a.z + (b.z - a.z) * t,
    )
    .normalized()
    .unwrap_or(a)
}

/// 姿态四元数 → 三个轴（传感器本地 X/Y/Z）在世界坐标里的方向。
///
/// 给「实时打印 XYZ 轴」用：`q · X` 是立方体 X 轴在世界里指哪。
/// 单位向量。
pub fn axes_world(q: Quat) -> [[f64; 3]; 3] {
    let g = q.to_glam();
    let v = |a: glam::DVec3| {
        let r = g * a;
        [r.x, r.y, r.z]
    };
    [v(glam::DVec3::X), v(glam::DVec3::Y), v(glam::DVec3::Z)]
}

/// 没有硬件时的**模拟**姿态源（`--imu demo`）。
///
/// 绕世界 Y 轴匀速转（yaw），画面里能看到立方体在转——用来验证
/// 「解析 → 姿态 → 节点 local_transform → 渲染」整条链路。
pub struct DemoImu {
    /// 角速度（度/秒）。
    pub speed_deg: f64,
    /// 累计角度（度）。
    pub yaw: f64,
}

impl DemoImu {
    /// 构造。
    pub fn new(speed_deg: f64) -> Self {
        Self {
            speed_deg,
            yaw: 0.0,
        }
    }

    /// 推进 `dt` 秒并返回当前姿态（世界坐标系）。
    pub fn step(&mut self, dt: f64) -> Quat {
        self.yaw = (self.yaw + self.speed_deg * dt) % 360.0;
        Quat::from_euler_deg(0.0, 0.0, self.yaw)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 四元数（标量在前）能解析并归一化；`Q4` 是标量在后。
    ///
    /// `parse_line` 的 4 数/四元数分支直接返回归一化后的四元数
    /// （不再叠加任何基底变换），所以输入单位四元数就得到单位四元数。
    #[test]
    fn 解析四元数行() {
        let q = parse_line("q,1,0,0,0").expect("单位四元数");
        // 模长应为 1（归一化）。
        let n = (q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z).sqrt();
        assert!((n - 1.0).abs() < 1e-9, "模长应为 1：{n}");
        // 非单位输入 → 归一化到同样的模长 1。
        let q2 = parse_line("Q: 2, 0, 0, 0").expect("归一化");
        let n2 = (q2.w * q2.w + q2.x * q2.x + q2.y * q2.y + q2.z * q2.z).sqrt();
        assert!((n2 - 1.0).abs() < 1e-9);
        // 归一化后二者等价：q == q2。
        assert!(
            (q.w - q2.w).abs() < 1e-9
                && (q.x - q2.x).abs() < 1e-9
                && (q.y - q2.y).abs() < 1e-9
                && (q.z - q2.z).abs() < 1e-9,
            "2,0,0,0 归一化后应等于单位四元数的结果"
        );
        // Q4：x y z w 顺序（w 在后）→ 与 q, 输入等价（同一个四元数）。
        let q3 = parse_line("Q4 0 0 0 1").expect("w 在后");
        assert!(
            (q3.w - q.w).abs() < 1e-9
                && (q3.x - q.x).abs() < 1e-9
                && (q3.y - q.y).abs() < 1e-9
                && (q3.z - q.z).abs() < 1e-9,
            "Q4 的 w 在后应等价于 q 的标量在前：{q3:?} vs {q:?}"
        );
    }

    /// 3 个数 → 欧拉角（度）。绕 Z 转 90° 应该把 X 轴转到 Y。
    #[test]
    fn 解析欧拉角行() {
        let qs = Quat::from_euler_deg(0.0, 0.0, 90.0);
        let vs = qs.to_glam() * glam::DVec3::X;
        assert!(
            (vs.y - 1.0).abs() < 1e-9 && vs.x.abs() < 1e-9,
            "绕 Z 90° 应把 X 转到 Y：{vs:?}"
        );
        // 解析也能走通（3 个数不带前缀 → 欧拉角）
        assert!(parse_line("0,0,90").is_some(), "3 个数应被识别为欧拉角");
    }

    /// 加速度计：芯片平放（0,0,+1g，Z 朝上）→ **最终姿态 q** 应把
    /// 传感器的「上」（+Z）映射到世界 +Y（`q·Z == Y`）——这样立方体
    /// 才是正放的（这就是渲染要的效果）。
    #[test]
    fn 解析加速度行() {
        let q = parse_line("a,0,0,1").expect("加速计");
        let up_world = q.to_glam() * glam::DVec3::Z;
        assert!(
            (up_world - glam::DVec3::Y).length() < 1e-9,
            "平放时传感器 Z 应映射到世界 Y：{up_world:?}"
        );
    }

    /// **任意安装朝向**：from_accel 把 `acc` 方向转到世界 +Y。
    /// 三个不同朝向（Z 朝上 / Y 朝上 / X 朝上）都应让 `q·acĉ = Y`。
    #[test]
    fn 任意安装朝向都对齐到世界y() {
        for acc in [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]] {
            let q = Quat::from_accel(acc[0], acc[1], acc[2]).expect("姿态");
            let a = glam::DVec3::new(acc[0], acc[1], acc[2]).normalize();
            let got = q.to_glam() * a;
            assert!(
                (got - glam::DVec3::Y).length() < 1e-9,
                "acc={acc:?} 应转到世界 Y，实际 {got:?}"
            );
        }
    }

    /// DemoImu 会转：dt 推进后姿态改变（绕 Y 转 90° 时 X 指到 ±Z）。
    #[test]
    fn 模拟imu会转() {
        let mut demo = DemoImu::new(90.0);
        let q0 = demo.step(0.0);
        // 模长 1（总是归一的姿态量）。
        let n = (q0.w * q0.w + q0.x * q0.x + q0.y * q0.y + q0.z * q0.z).sqrt();
        assert!((n - 1.0).abs() < 1e-9);
        // 让姿态变化：再走 90°（1 秒 × 90°/s）。同一个世界向量经过两个
        // 姿态的朝向应该不同——判据直接比较向量夹角，不依赖「w 应为 1」。
        let q1 = demo.step(1.0);
        let v0 = q0.to_glam() * glam::DVec3::X;
        let v1 = q1.to_glam() * glam::DVec3::X;
        assert!(
            (v1 - v0).length() > 0.1,
            "姿态应随时间改变：v0={v0:?} v1={v1:?}"
        );
        // 转 90° 后，这个向量应转到与 v0 垂直的方向（点积≈0）。
        assert!(
            v0.dot(v1).abs() < 0.05,
            "90° 应让向量垂直：dot={}",
            v0.dot(v1)
        );
    }

    /// **STM32 固件格式**：`ACC ax ay az | GYRO gx gy gz`。
    /// 只取加速度部分（倾角）；`split_acc_gyro` 两者都能拆出来。
    #[test]
    fn 解析acc_gyro行() {
        let q = parse_line("ACC 0.12 -0.03 9.81 | GYRO 1.5 -2.0 0.3").expect("acc/gyro 行");
        // 加速度近似平放（0,0,1g 归一化）→ 传感器 Z（上）映射到世界 Y。
        let up = q.to_glam() * glam::DVec3::Z;
        assert!(
            (up - glam::DVec3::Y).length() < 0.1,
            "平放时传感器 Z 应 ≈ 世界 Y：{up:?}"
        );
        let (a, g) = split_acc_gyro("ACC 0.12 -0.03 9.81 | GYRO 1.5 -2.0 0.3").unwrap();
        assert!((a[0] - 0.12).abs() < 1e-9 && (a[2] - 9.81).abs() < 1e-9);
        assert!((g[0] - 1.5).abs() < 1e-9 && (g[2] - 0.3).abs() < 1e-9);
        // 行不完整 → None
        assert!(parse_line("ACC 0.1 0.2 | GYRO 1 2 3").is_none());
    }

    /// **GyroIntegrator**：陀螺仪绕 Z 转 90°/s，1 秒后姿态应转过 ≈90°。
    ///
    /// `lsb_per_dps = 1.0`（读数已是 °/s），`correction = 0`（不衰减，
    /// 单独看积分）。积分 1 秒 → 累积 90°：把 X 转到 Y（绕 Z 轴）。
    #[test]
    fn 陀螺仪积分转90度() {
        let mut integ = GyroIntegrator::new(1.0);
        integ.correction = 0.0; // 只看积分，不被加速度计拉回
        let accel = Quat::IDENTITY;
        // 60 帧，每帧 1/60 s，绕 Z 轴 90°/s。
        let mut q = integ.attitude;
        for _ in 0..60 {
            q = integ.step([0.0, 0.0, 90.0], accel, 1.0 / 60.0);
        }
        // 姿态把世界 X 转过去应 ≈ Y（±15%）。
        let v = q.to_glam() * glam::DVec3::X;
        let v0 = accel.to_glam() * glam::DVec3::X;
        // 相对初始姿态测转角：v0 与 v 的夹角约 90°。
        let cos = v0.normalize().dot(v.normalize());
        assert!(cos.abs() < 0.25, "应转过 ≈90°（cos 应 ≈0）：cos={cos}");
    }

    /// **真实读数（COM6 实测）**：`ACC -0.33 -0.86 -0.34 | GYRO ...`。
    ///
    /// 这是 STM32 当前静止时的真实输出（2026-12-17 实测）：最大分量
    /// 在 **-Y**，说明板子是竖着放的（不是 Z 朝上）。验证：
    /// `parse_line` 能读出来，且姿态满足 **`q · acĉ ≈ 世界 Y`**——
    /// 「把传感器的向上转到世界向上」。
    ///
    /// 这是「任意安装朝向都对齐到世界 Y」的硬判据：如果实现错了
    /// （例如假设 Z 朝上），`q·acĉ` 就不会等于 Y。
    #[test]
    fn 真实读数对齐到世界y() {
        let line = "ACC -0.33 -0.86 -0.34 | GYRO 3.89 3.20 0.69";
        let q = parse_line(line).expect("解析真实行");
        let a = glam::DVec3::new(-0.33, -0.86, -0.34).normalize();
        let got = q.to_glam() * a;
        assert!(
            (got - glam::DVec3::Y).length() < 1e-9,
            "真实读数应把 acc 方向转到世界 Y，实际 {got:?}"
        );
        // 模长 1（合法四元数）。
        let n = (q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z).sqrt();
        assert!((n - 1.0).abs() < 1e-9, "模长应为 1：{n}");
    }

    /// **平放**（`ACC 0 0 1`：Z 朝上）→ 立方体正放。
    ///
    /// 物理语义：传感器的「上」（+Z）要映射到世界的「上」（+Y）——
    /// `q·Z = +Y`。X 轴在水平面内保持朝世界 +X。
    /// （立方体是各向对称的，Y/Z 互换不改变「看起来正放」。
    #[test]
    fn 平放时立方体正放() {
        let q = parse_line("ACC 0.00 0.00 1.00 | GYRO 0.00 0.00 0.00").expect("平放行应能解析");
        let ax = axes_world(q);
        // X 轴朝世界 +X
        assert!(
            (ax[0][0] - 1.0).abs() < 1e-6 && ax[0][1].abs() < 1e-6,
            "X 轴应朝世界 +X：{:?}",
            ax[0]
        );
        // Z 轴（传感器的上）→ 世界 +Y
        assert!(
            (ax[2][1] - 1.0).abs() < 1e-6 && ax[2][0].abs() < 1e-6,
            "Z 轴应朝世界 +Y（上）：{:?}",
            ax[2]
        );
        // Y 轴在水平面内（世界 Y 分量为 0）
        assert!(
            ax[1][1].abs() < 1e-6,
            "Y 轴应在水平面内（世界 Y 分量为 0）：{:?}",
            ax[1]
        );
    }

    /// 不认识的行 → None（不 panic）。
    #[test]
    fn 无效行返回none() {
        assert!(parse_line("").is_none());
        assert!(parse_line("hello world").is_none());
        assert!(parse_line("# comment").is_none());
        assert!(parse_line("a,0,0").is_none(), "加速计要 3 个数");
    }
}
