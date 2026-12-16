//! **S2 几何**（`3DTILES_bounding_volume_S2` 用）。
//!
//! # 对应 Cesium
//!
//! `web/cesium/Cesium.js` 的 `S2Cell`（171063-171240 行）：
//! - `S2Cell.fromToken`：十六进制 token → 64 位 `cellId`
//! - `S2Cell.prototype.getCenter`：cell 中心（单位球 → WGS84）
//! - `S2Cell.prototype.getVertex`：4 个顶点
//! - `S2Cell.prototype.getLevel`：由 sentinel 位算层级
//!
//! # 这里只做什么
//!
//! - 把 token 解析成 `cellId`
//! - 由 `cellId` 算出中心与 4 个顶点的**经纬度**（弧度）
//! - 给出一个**保守包围球**（用 4 个顶点 + 中心 + 高度范围）
//!
//! 不做：精确的 `distanceToCamera`（Cesium 的 6 个包围平面 + 边缘法线），
//! 那是精确 LOD 判定用的。这里给 `BoundingVolume::to_sphere` 用的
//! 保守球——SSE 判定只需要「中心 + 半径」。

/// S2 最大层级。
pub const MAX_LEVEL: u32 = 30;

/// 64 位 cellId。
pub type CellId = u64;

/// token（1-16 位十六进制）→ cellId（左对齐到 64 位）。
///
/// 对应 Cesium 的 `S2Cell.getIdFromToken`（171131 行）：
/// `BigInt("0x" + token + "0".repeat(16 - token.length))`
pub fn cell_id_from_token(token: &str) -> Option<CellId> {
    if token.is_empty() || token.len() > 16 {
        return None;
    }
    if !token.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let padded = format!("{token}{}", "0".repeat(16 - token.len()));
    u64::from_str_radix(&padded, 16).ok()
}

/// cellId → token（去掉末尾的 0，只保留到有效位）。
///
/// 对应 Cesium 的 `S2Cell.getTokenFromId`（171135 行）。
pub fn token_from_cell_id(cell_id: CellId) -> String {
    let hex = format!("{cell_id:x}");
    hex.trim_end_matches('0').to_string()
}

/// 由 sentinel 位算层级。
///
/// 对应 Cesium 的 `S2Cell.getLevel`（171144 行）：
/// 最低位 1 的位位置 `lsb_pos`，`level = 30 - (lsb_pos >> 1)`。
pub fn level_of(cell_id: CellId) -> u32 {
    let lsb_pos = cell_id.trailing_zeros();
    MAX_LEVEL - (lsb_pos >> 1)
}

/// S2 cellId 是否合法：`cellId > 0`、face 0..5、lowest set bit 在奇数位。
pub fn is_valid_id(cell_id: CellId) -> bool {
    if cell_id == 0 {
        return false;
    }
    // face 占高 3 位（位 61-63）
    if cell_id >> 61 > 5 {
        return false;
    }
    let lowest_set_bit = cell_id & cell_id.wrapping_neg();
    // Cesium: 0x1555555555555555（偶数位是 0，奇数位是 1）
    (lowest_set_bit & 0x1555_5555_5555_5555) != 0
}

/// S2 的 `fromFacePositionLevel`：face + Hilbert position + level → cellId。
///
/// 对应 Cesium `S2Cell.fromFacePositionLevel`（171209 行）。
pub fn from_face_position_level(face: u32, position: u64, level: u32) -> Option<CellId> {
    if face > 5 || level > MAX_LEVEL {
        return None;
    }
    let max_position = 1u64.checked_shl(2 * level)?;
    if position >= max_position {
        return None;
    }
    // bit 布局：face(3 位) | position(2*level 位) | sentinel(1) | 0
    let sentinel_shift = 2 * (MAX_LEVEL - level);
    let cell_id = ((face as u64) << (2 * MAX_LEVEL + 1))
        | (position << (sentinel_shift + 1))
        | (1u64 << sentinel_shift);
    Some(cell_id)
}

/// 2D Hilbert 索引编码（Cesium 的 `HilbertOrder.encode2D`，50021 行）。
pub fn hilbert_encode2d(level: u32, x: u32, y: u32) -> Option<u64> {
    if level < 1 {
        return None;
    }
    let n = 1u32 << level;
    if x >= n || y >= n {
        return None;
    }
    let mut px = x;
    let mut py = y;
    let mut index: u64 = 0;
    let mut s = n / 2;
    while s > 0 {
        let rx = if (px & s) > 0 { 1u32 } else { 0 };
        let ry = if (py & s) > 0 { 1u32 } else { 0 };
        index += (((3 * rx) ^ ry) as u64) * (s as u64) * (s as u64);
        hilbert_rotate(n, &mut px, &mut py, rx, ry);
        s /= 2;
    }
    Some(index)
}

fn hilbert_rotate(n: u32, x: &mut u32, y: &mut u32, rx: u32, ry: u32) {
    if ry == 0 {
        if rx == 1 {
            *x = n - 1 - *x;
            *y = n - 1 - *y;
        }
        std::mem::swap(x, y);
    }
}

// ---------------------------------------------------------------------------
// 坐标变换（对齐 Cesium S2Cell 的实现）
// ---------------------------------------------------------------------------

/// 查找表：`S2_LOOKUP_IJ[(position<<2)+orientation] = (ij<<2)+orientation`。
///
/// Cesium 是运行时生成（`generateLookupTable`，171362 行）。这里用 `OnceLock`
/// 复用同一份生成逻辑，避免每次 decode 都重算。
fn lookup_ij() -> &'static [u32; 256 * 16] {
    use std::sync::OnceLock;
    static TABLE: OnceLock<[u32; 256 * 16]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut table = [0u32; 256 * 16];
        for original_orientation in 0..4u32 {
            generate_lookup_ij_cell(
                0,
                0,
                0,
                original_orientation,
                0,
                original_orientation,
                &mut table,
            );
        }
        table
    })
}

fn generate_lookup_ij_cell(
    level: u32,
    i: u32,
    j: u32,
    original_orientation: u32,
    position: u32,
    orientation: u32,
    table: &mut [u32; 256 * 16],
) {
    if level == 4 {
        let ij = (i << 4) + j;
        table[((position << 2) + original_orientation) as usize] = (ij << 2) + orientation;
        return;
    }
    let position_to_ij = [[0u32, 1, 3, 2], [0, 2, 3, 1], [3, 2, 0, 1], [3, 1, 0, 2]];
    let position_to_orientation_mask = [1u32, 0, 0, 3];
    let r = position_to_ij[orientation as usize];
    let next_level = level + 1;
    for k in 0..4u32 {
        generate_lookup_ij_cell(
            next_level,
            (i << 1) + (r[k as usize] >> 1),
            (j << 1) + (r[k as usize] & 1),
            original_orientation,
            (position << 2) + k,
            orientation ^ position_to_orientation_mask[k as usize],
            table,
        );
    }
}

/// cellId → (face, i, j)。
///
/// 对应 Cesium `convertCellIdToFaceIJ`（171250 行）：按 4 位一组查表解码。
fn cell_id_to_face_ij(cell_id: CellId) -> (u32, u32, u32) {
    let table = lookup_ij();
    let face = (cell_id >> 61) as u32;
    let mut bits = face & 1;
    let mut i: u32 = 0;
    let mut j: u32 = 0;
    for k in (0..8usize).rev() {
        // Cesium: `const numberOfBits = k === 7 ? S2_MAX_LEVEL - 7 * S2_LOOKUP_BITS : S2_LOOKUP_BITS;`
        // S2_MAX_LEVEL=30, S2_LOOKUP_BITS=4 → 30 - 28 = 2。
        let number_of_bits = if k == 7 { 2 } else { 4 };
        let extract_mask = (1u64 << (2 * number_of_bits)) - 1;
        let extracted = (cell_id >> (k * 8 + 1)) & extract_mask;
        bits += (extracted as u32) << 2;
        bits = table[bits as usize];
        let offset = (k * 4) as u32;
        i += (bits >> 6) << offset;
        j += ((bits >> 2) & 0xf) << offset;
        bits &= 3;
    }
    (face, i, j)
}

/// 由 cellId + level 得 faceSiTi → 单位球上的 (x,y,z)。
fn cell_id_to_center_face_si_ti(cell_id: CellId, level: u32) -> (u32, u32, u32) {
    let (face, i, j) = cell_id_to_face_ij(cell_id);
    let is_leaf = level == 30;
    let should_correct = !is_leaf && ((i as u64 ^ (cell_id >> 2)) & 1) != 0;
    let correction = if is_leaf {
        1
    } else if should_correct {
        2
    } else {
        0
    };
    (face, (i << 1) + correction, (j << 1) + correction)
}

/// 单位球坐标：由 (face, u, v) 得笛卡尔。
fn face_uv_to_xyz(face: u32, u: f64, v: f64) -> [f64; 3] {
    match face {
        0 => [1.0, u, v],
        1 => [-u, 1.0, v],
        2 => [-u, -v, 1.0],
        3 => [-1.0, -v, -u],
        4 => [v, -1.0, -u],
        _ => [v, u, -1.0],
    }
}

/// ST → UV（`convertSTtoUV`）。
fn st_to_uv(s: f64) -> f64 {
    if s >= 0.5 {
        (4.0 * s * s - 1.0) / 3.0
    } else {
        (1.0 - 4.0 * (1.0 - s) * (1.0 - s)) / 3.0
    }
}

/// 单位球上的 (x,y,z)（已归一化）→ 经纬度（弧度） + 高度 0 的 WGS84 ECEF。
fn unit_xyz_to_geodetic(xyz: [f64; 3]) -> (f64, f64) {
    let len = (xyz[0] * xyz[0] + xyz[1] * xyz[1] + xyz[2] * xyz[2]).sqrt();
    let (x, y, z) = (xyz[0] / len, xyz[1] / len, xyz[2] / len);
    // 单位球上的经纬度：lon = atan2(y, x), lat = asin(z)
    let lon = y.atan2(x);
    let lat = z.clamp(-1.0, 1.0).asin();
    (lon, lat)
}

/// S2 cell 的中心（经纬度，弧度）。
pub fn center(cell_id: CellId) -> Option<(f64, f64)> {
    if !is_valid_id(cell_id) {
        return None;
    }
    let level = level_of(cell_id);
    let (face, si, ti) = cell_id_to_center_face_si_ti(cell_id, level);
    let max_siti = 1u32 << 31;
    let s = (si as f64) / (max_siti as f64);
    let t = (ti as f64) / (max_siti as f64);
    let u = st_to_uv(s);
    let v = st_to_uv(t);
    let xyz = face_uv_to_xyz(face, u, v);
    Some(unit_xyz_to_geodetic(xyz))
}

/// S2 cell 的 4 个顶点（经纬度，弧度）。
pub fn vertices(cell_id: CellId) -> Option<[(f64, f64); 4]> {
    if !is_valid_id(cell_id) {
        return None;
    }
    let level = level_of(cell_id);
    let (face, i, j) = cell_id_to_face_ij(cell_id);
    let cell_size = 1i64 << (30 - level);
    let ij = [i as i64, j as i64];
    let mut uv = [[0.0f64; 2]; 2];
    for d in 0..2usize {
        let ij_low = ij[d] & -cell_size;
        let ij_high = ij_low + cell_size;
        let st = |ijv: i64| (ijv as f64) / (1u32 << 30) as f64;
        uv[d][0] = st_to_uv(st(ij_low));
        uv[d][1] = st_to_uv(st(ij_high));
    }
    let mut out = [(0.0, 0.0); 4];
    for index in 0..4usize {
        let y = (index >> 1) & 1;
        let ux = uv[0][y ^ (index & 1)];
        let vy = uv[1][y];
        let xyz = face_uv_to_xyz(face, ux, vy);
        out[index] = unit_xyz_to_geodetic(xyz);
    }
    Some(out)
}

/// S2 扩展（`3DTILES_bounding_volume_S2`）的参数。
#[derive(Debug, Clone)]
pub struct BoundingVolumeS2 {
    /// S2 cell 的十六进制 token。
    pub token: String,
    /// 最小高度（米）。
    pub minimum_height: f64,
    /// 最大高度（米）。
    pub maximum_height: f64,
}

impl BoundingVolumeS2 {
    /// 由 token + 高度范围构造。
    pub fn new(token: impl Into<String>, minimum_height: f64, maximum_height: f64) -> Self {
        Self {
            token: token.into(),
            minimum_height,
            maximum_height,
        }
    }

    /// cell 中心（经纬度弧度）。
    pub fn center(&self) -> Option<(f64, f64)> {
        let id = cell_id_from_token(&self.token)?;
        center(id)
    }

    /// cell 的 4 个顶点（经纬度弧度）。
    pub fn vertices(&self) -> Option<[(f64, f64); 4]> {
        let id = cell_id_from_token(&self.token)?;
        vertices(id)
    }

    /// 保守包围球 `(中心 ECEF, 半径)`。
    ///
    /// 用 4 个顶点的经纬度（在 min/max 高度处）+ 中心 + 高度范围，取
    /// 所有点的包围球：中心取点的平均，半径取最大距离（保守）。
    pub fn to_sphere(
        &self,
        to_ecef: impl Fn(f64, f64, f64) -> [f64; 3],
    ) -> Option<([f64; 3], f64)> {
        let c = self.center()?;
        let vs = self.vertices()?;
        let mut pts: Vec<[f64; 3]> = Vec::new();
        // 中心（高/低两个高度）
        pts.push(to_ecef(c.0, c.1, self.minimum_height));
        pts.push(to_ecef(c.0, c.1, self.maximum_height));
        for (lon, lat) in vs {
            pts.push(to_ecef(lon, lat, self.minimum_height));
            pts.push(to_ecef(lon, lat, self.maximum_height));
        }
        let n = pts.len() as f64;
        let center = [
            pts.iter().map(|p| p[0]).sum::<f64>() / n,
            pts.iter().map(|p| p[1]).sum::<f64>() / n,
            pts.iter().map(|p| p[2]).sum::<f64>() / n,
        ];
        let r = pts
            .iter()
            .map(|p| {
                let d = [p[0] - center[0], p[1] - center[1], p[2] - center[2]];
                (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
            })
            .fold(0.0f64, f64::max);
        Some((center, r))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **token ↔ cellId**：Cesium 的 `S2Cell.getIdFromToken` 是
    /// 「token + 补 0 到 16 位」；`getTokenFromId` 是「去尾 0」。
    #[test]
    fn token与cell_id互转() {
        let id = cell_id_from_token("89c25").expect("合法 token");
        // token "89c25" 补 0 到 16 位 = 0x89c2500000000000
        assert_eq!(id, 0x89c2_5000_0000_0000);
        assert_eq!(token_from_cell_id(id), "89c25");
        assert!(cell_id_from_token("zzz").is_none());
        assert!(cell_id_from_token("").is_none());
        assert!(cell_id_from_token("0123456789abcdef0").is_none());
    }

    /// **层级**：lsb 位置 → level。
    ///
    /// 根面 cell（level 0）的 sentinel 在 bit 60 → 30 - 30 = 0。
    #[test]
    fn 层级由sentinel位决定() {
        // level 0: sentinel 在 bit 60
        let id0 = 1u64 << 60;
        assert_eq!(level_of(id0), 0);
        // level 1: sentinel 在 bit 58
        let id1 = 1u64 << 58;
        assert_eq!(level_of(id1), 1);
        // leaf (level 30): sentinel 在 bit 0
        let id30 = 1u64;
        assert_eq!(level_of(id30), 30);
    }

    /// **有效 id 校验**：0、face > 5、sentinel 位不在奇数位 → 无效。
    #[test]
    fn 校验cell_id合法() {
        assert!(!is_valid_id(0), "0 无效");
        // face = 6（超过 5）无效
        assert!(!is_valid_id(6u64 << 61), "face=6 无效");
        // face=0 的根 cell（1<<60）有效
        assert!(is_valid_id(1u64 << 60));
        // sentinel 在偶数位（bit 59）→ 无效
        assert!(!is_valid_id(1u64 << 59));
    }

    /// **中心与顶点**：根级别 face 0 的中心应在 (1,0,0) → 经纬度 (0,0)。
    ///
    /// face 0 覆盖 +x 方向，根 cell 中心是单位球 (1,0,0) → lon=0, lat=0。
    #[test]
    fn 根face中心在赤道本初子午线() {
        let face0_root = 1u64 << 60; // level 0, face 0
        let (lon, lat) = center(face0_root).expect("有中心");
        // 中心在面中心附近：lon/lat 应很小
        assert!(
            lon.abs() < 0.01 && lat.abs() < 0.01,
            "face0 根中心应在 (0,0) 附近，实际 ({lon}, {lat})"
        );
        let vs = vertices(face0_root).expect("有顶点");
        // 4 个顶点应分布在这个面内：经度/纬度绝对值 < 1（约 57°）
        for (i, (vlon, vlat)) in vs.iter().enumerate() {
            assert!(
                vlon.abs() < 0.9 && vlat.abs() < 0.9,
                "顶点 {i} 应在面内，实际 ({vlon}, {vlat})"
            );
        }
    }

    /// **保守包围球**：中心在 (0,0)、半径应 > 0；覆盖 4 顶点与中心。
    #[test]
    fn s2包围球覆盖中心与顶点() {
        let s2 = BoundingVolumeS2::new("89c25", 0.0, 100.0);
        let (c, r) = s2.to_sphere(crate::wgs84::geodetic_to_ecef).expect("有球");
        assert!(r > 0.0, "半径应为正");
        // 球心是顶点平均（在 WGS84 表面附近，但平均点会略向内收），
        // 所以用「距地心 ≈ WGS84 半径」做宽松的上限验证。
        let d = (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt();
        assert!(d > 6.0e6, "球心应在 WGS84 表面附近（约 6.37e6），实际 {d}");
        // 用 cell 中心验证：它到球心的距离 <= r。
        let (lon, lat) = s2.center().expect("中心");
        let p = crate::wgs84::geodetic_to_ecef(lon, lat, 50.0);
        let dd = ((p[0] - c[0]).powi(2) + (p[1] - c[1]).powi(2) + (p[2] - c[2]).powi(2)).sqrt();
        assert!(dd <= r + 1.0, "cell 中心应在球内：dd={dd}, r={r}");
    }

    /// **Hilbert 2D 编码**：level 1 的 4 个位置 (0,0)(0,1)(1,1)(1,0) 应编码为
    /// 0,1,2,3（Cesium 的 Hilbert 序）。
    #[test]
    fn hilbert_2d_level1() {
        assert_eq!(hilbert_encode2d(1, 0, 0), Some(0));
        assert_eq!(hilbert_encode2d(1, 0, 1), Some(1));
        assert_eq!(hilbert_encode2d(1, 1, 1), Some(2));
        assert_eq!(hilbert_encode2d(1, 1, 0), Some(3));
        assert!(hilbert_encode2d(1, 2, 0).is_none(), "越界应 None");
    }

    /// **from_face_position_level**：face0 + position 0 + level 0 → 根 cell。
    #[test]
    fn 由面位置层级构造cell_id() {
        let id = from_face_position_level(0, 0, 0).expect("合法");
        assert_eq!(id, 1u64 << 60, "face0 根 cell 应为 1<<60");
        assert_eq!(level_of(id), 0);
        // position 越界
        assert!(
            from_face_position_level(0, 4, 1).is_none(),
            "level1 只有 4 个位置"
        );
        // face 越界
        assert!(from_face_position_level(6, 0, 0).is_none());
    }
}
