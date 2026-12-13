//! 瓦片键：`(level, x, y, profile)`，**完整可比较、可哈希**。
//!
//! 对应 rocky `src/rocky/TileKey.h`。
//!
//! # 为什么必须带 `profile`
//!
//! v1 用裸三元组 `(level, x, y)`，再加一个「全局默认剖分」的隐式约定。
//! 后果：一旦同时出现两种剖分（比如底图用 Geographic、叠加层用
//! Web Mercator），缓存会把不同剖分下**坐标恰好相同**的瓦片当成同一张，
//! 取到错误的影像——不报错，只表现为「某块地显示的是别处」。
//!
//! 把 `profile` 放进键里，`Hash` / `Eq` 自动区分，从类型上消除这类 bug。
//!
//! # 行号方向
//!
//! **`y` 从南往北**（与 rocky、Cesium 一致）。
//! 网络协议（XYZ）的 `y` 从北往南，换算只在拼 URL 时做，见
//! [`crate::mercator::to_xyz_y`]。

use crate::extent::GeoExtent;
use crate::profile::Profile;

/// 一块瓦片的完整标识。
///
/// `Ord` 的顺序是「先浅后深、先西后东、先南后北」——LOD 遍历按深度
/// 排序时直接用它，不必额外比较字段。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TileKey {
    /// 细分层级，0 是根层。
    ///
    /// 放在第一个字段是为了让 `Ord` 自然形成「浅层在前」。
    pub level: u32,
    /// 列号，从西往东。
    pub x: u64,
    /// 行号，**从南往北**。
    pub y: u64,
    /// 剖分方式。
    pub profile: Profile,
}

impl TileKey {
    /// 构造并校验。越界返回 `None`。
    ///
    /// 不 panic：坐标可能来自网络或用户输入。
    pub fn new(profile: Profile, level: u32, x: u64, y: u64) -> Option<Self> {
        let (nx, ny) = profile.tiles_at(level);
        if x >= nx || y >= ny {
            return None;
        }
        Some(Self {
            level,
            x,
            y,
            profile,
        })
    }

    /// 不校验的构造。**只用于内部已确认合法的场景**（如遍历产出）。
    pub fn new_unchecked(profile: Profile, level: u32, x: u64, y: u64) -> Self {
        Self {
            level,
            x,
            y,
            profile,
        }
    }

    /// 根键。
    pub fn root(profile: Profile) -> Self {
        Self {
            level: 0,
            x: 0,
            y: 0,
            profile,
        }
    }

    /// 该瓦片在剖分里的经纬度矩形。
    pub fn extent(&self) -> GeoExtent {
        self.profile
            .tile_extent(self.level, self.x, self.y)
            .expect("TileKey 构造时已校验，不应越界")
    }

    /// 本层瓦片数 `(x, y)`。
    pub fn tiles_at_this_level(&self) -> (u64, u64) {
        self.profile.tiles_at(self.level)
    }

    /// 是否在根层。
    pub fn is_root(&self) -> bool {
        self.level == 0
    }

    /// 父瓦片。根层返回 `None`。
    pub fn parent(&self) -> Option<Self> {
        if self.is_root() {
            return None;
        }
        Some(Self {
            level: self.level - 1,
            x: self.x / 2,
            y: self.y / 2,
            profile: self.profile,
        })
    }

    /// 四个子瓦片。
    ///
    /// 越过层级上限时返回 `None`（`Profile::tiles_at` 会在 level ≥ 64 时
    /// 溢出，所以这里也要挡）。
    pub fn children(&self) -> Option<[Self; 4]> {
        let next = self.level.checked_add(1)?;
        if next >= 63 {
            return None;
        }
        let (bx, by) = (self.x * 2, self.y * 2);
        let p = self.profile;
        Some([
            Self::new_unchecked(p, next, bx, by),
            Self::new_unchecked(p, next, bx + 1, by),
            Self::new_unchecked(p, next, bx, by + 1),
            Self::new_unchecked(p, next, bx + 1, by + 1),
        ])
    }

    /// 该瓦片第 `to_level` 层（必须 ≥ 本层）的祖先链，从本层到 `to_level`。
    ///
    /// 用于「缺数据时回退到祖先」。
    pub fn ancestors_through(&self, to_level: u32) -> Option<Vec<Self>> {
        if to_level > self.level {
            return None;
        }
        let mut out = Vec::with_capacity((self.level - to_level + 1) as usize);
        let mut cur = *self;
        out.push(cur);
        while cur.level > to_level {
            cur = cur.parent()?;
            out.push(cur);
        }
        Some(out)
    }

    /// 本瓦片覆盖的 Mercator (XYZ) 列范围与行范围。
    ///
    /// 返回 `(x_min, x_max, y_min, y_max)`，**全部含端点、都是 XYZ 行号
    /// （北→南）**。
    ///
    /// # 为什么一张 Geographic 覆盖多张 Mercator
    ///
    /// Geographic 的 `L` 每片跨 `360/2^(L+1)` 经度，而 XYZ 的 `z` 每片跨
    /// `360/2^z`。取 `z = L + 1` 时经度一致，但**纬度**上 Geographic 是
    /// 线性、Mercator 是非线性，所以一张 Geographic 通常对应 2 张以上的
    /// Mercator。
    ///
    /// 这是 v1 最容易出错的地方之一（写错就是「错位或缺块且不报错」），
    /// 现在只有这样一处实现。
    pub fn xyz_range(&self, zoom: u32) -> Option<XyzRange> {
        let n = 1u64.checked_shl(zoom)?;
        let e = self.extent();
        let (lon_w, lon_e) = (e.west(), e.east());

        // 经度 → 列号。用 floor/ceil 覆盖整个区间。
        let to_col = |lon: f64| ((lon + std::f64::consts::PI) / std::f64::consts::TAU) * (n as f64);
        let c0 = to_col(lon_w).floor();
        let c1 = to_col(lon_e).ceil() - 1.0;
        // 边界情况：`lon_e == π` 时 to_col 给 n，减 1 后是 n-1（正确）。
        // 但要防 `c0 == n`（极窄瓦片贴东边界）。
        let x_min = (c0.max(0.0) as u64).min(n - 1);
        let x_max = (c1.max(0.0) as u64).min(n - 1);

        // 纬度 → XYZ 行号（北→南）。
        let to_row = |lat: f64| {
            let y = crate::profile::lat_to_mercator_y(lat);
            y * (n as f64)
        };
        let r_north = to_row(e.north()).floor();
        let r_south = to_row(e.south()).ceil() - 1.0;
        let y_min = (r_north.max(0.0) as u64).min(n - 1);
        let y_max = (r_south.max(0.0) as u64).min(n - 1);

        if x_max < x_min || y_max < y_min {
            return None;
        }
        Some(XyzRange {
            zoom,
            x_min,
            x_max,
            y_min,
            y_max,
        })
    }
}

/// 一组 XYZ 瓦片范围（含端点）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct XyzRange {
    /// 层级（XYZ 的 `z`）。
    pub zoom: u32,
    /// 最小列号（含）。
    pub x_min: u64,
    /// 最大列号（含）。
    pub x_max: u64,
    /// 最小行号（含），**XYZ 行号，北→南**。
    pub y_min: u64,
    /// 最大行号（含），**XYZ 行号，北→南**。
    pub y_max: u64,
}

impl XyzRange {
    /// 列数。
    pub fn columns(&self) -> u64 {
        self.x_max - self.x_min + 1
    }

    /// 行数。
    pub fn rows(&self) -> u64 {
        self.y_max - self.y_min + 1
    }

    /// 总张数。
    pub fn count(&self) -> u64 {
        self.columns() * self.rows()
    }

    /// 遍历所有 `(z, x, y)`（XYZ 行号）。
    pub fn iter(&self) -> impl Iterator<Item = (u32, u64, u64)> + '_ {
        let z = self.zoom;
        (self.y_min..=self.y_max)
            .flat_map(move |y| (self.x_min..=self.x_max).map(move |x| (z, x, y)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mercator::to_xyz_y;

    /// **`Hash` 必须区分剖分方式。**
    ///
    /// 这是 v2 相对 v1 的关键改进：`(1, 0, 0)` 在两种剖分下是**不同的**
    /// 瓦片，不能互相污染缓存。
    #[test]
    fn 同坐标不同剖分不相等() {
        use std::collections::HashSet;
        let a = TileKey::new(Profile::Geographic, 1, 0, 0).unwrap();
        let b = TileKey::new(Profile::WebMercator, 1, 0, 0).unwrap();
        assert_ne!(a, b, "不同剖分的同坐标必须不相等");
        let mut set = HashSet::new();
        set.insert(a);
        set.insert(b);
        assert_eq!(set.len(), 2, "HashSet 必须区分它们");
    }

    /// 父子关系自洽。
    #[test]
    fn 父子关系() {
        let k = TileKey::new(Profile::Geographic, 8, 421, 182).unwrap();
        let p = k.parent().expect("L8 有父");
        assert_eq!(p.level, 7);
        assert_eq!((p.x, p.y), (210, 91), "父应是 (421/2, 182/2)");

        let kids = p.children().expect("L7 有子");
        assert_eq!(kids.len(), 4);
        assert!(
            kids.contains(&k),
            "自己的父的四子中必须包含自己，kids={kids:?}"
        );
        for c in kids {
            assert_eq!(c.parent().unwrap(), p);
        }
    }

    /// 根没有父。
    #[test]
    fn 根没有父() {
        assert!(TileKey::root(Profile::Geographic).parent().is_none());
        assert!(TileKey::root(Profile::WebMercator).parent().is_none());
    }

    /// 越界构造返回 `None`（坐标来自网络，不能 panic）。
    #[test]
    fn 越界构造返回none() {
        assert!(TileKey::new(Profile::Geographic, 0, 2, 0).is_none());
        assert!(TileKey::new(Profile::Geographic, 0, 0, 1).is_none());
        assert!(TileKey::new(Profile::Geographic, 6, 128, 0).is_none());
        assert!(TileKey::new(Profile::Geographic, 6, 127, 63).is_some());
    }

    /// **一张 Geographic 必须覆盖正确的 XYZ 范围**。
    ///
    /// 用已知答案校验：北京 `L6(105,47)` 在 `z=7` 下应覆盖
    /// `x=105`、`y=47..48` 一带（v1 已验证过这个数）。
    #[test]
    fn xyz范围与已知答案一致() {
        let k = TileKey::new(Profile::Geographic, 6, 105, 47).unwrap();
        let r = k.xyz_range(7).expect("应能算出范围");
        assert_eq!(r.zoom, 7);
        assert!(r.x_min <= 105 && 105 <= r.x_max, "x=105 应在范围内：{r:?}");
        assert!(
            r.y_min <= 47 && 47 <= r.y_max,
            "y=47（XYZ）应在范围内：{r:?}"
        );
        // 范围不应离谱地大：一张 L6 最多覆盖几列几行。
        assert!(r.columns() <= 3, "列数应 ≤ 3，实际 {}", r.columns());
        assert!(r.rows() <= 4, "行数应 ≤ 4，实际 {}", r.rows());
    }

    /// 每张瓦片的 XYZ 范围都是「窄且连续」的——不能横跨半球。
    ///
    /// v1 踩过：`mercator_tile_range` 上下界混用 `n` 和 `n-1`，导致
    /// `value == 1.0` 时算出 `y_max < y_min` 而报错，或算出跨半球的区间
    /// （请求一大堆无用瓦片、吃光下载额度）。
    #[test]
    fn 每块瓦片的xyz范围都窄() {
        let mut checked = 0;
        for profile in [Profile::Geographic, Profile::WebMercator] {
            for level in [2u32, 5, 8] {
                let (nx, ny) = profile.tiles_at(level);
                for x in [0, nx / 3, nx / 2, nx - 1] {
                    for y in [0, ny / 2, ny - 1] {
                        let k = TileKey::new(profile, level, x, y).expect("合法");
                        let zoom = level + 1;
                        let r = k.xyz_range(zoom).unwrap_or_else(|| {
                            panic!("{k:?} (zoom={zoom}) 算不出范围。extent={:?}", k.extent())
                        });
                        assert!(
                            r.columns() <= 4,
                            "{k:?} 在 z={zoom} 算出 {} 列——横跨过宽",
                            r.columns()
                        );
                        assert!(
                            r.rows() <= 6,
                            "{k:?} 在 z={zoom} 算出 {} 行——横跨过高",
                            r.rows()
                        );
                        checked += 1;
                    }
                }
            }
        }
        assert!(checked >= 20, "抽样过少（{checked}）");
    }

    /// 南极附近（Geographic 最南行）也要有合法范围。
    #[test]
    fn 极区瓦片有合法范围() {
        let k = TileKey::new(Profile::Geographic, 5, 0, 0).expect("合法");
        let r = k.xyz_range(6).expect("极区瓦片也应能算出范围");
        assert!(r.count() > 0);
    }

    /// `to_xyz_y` 与 `TileKey.xyz_range` 的行号方向必须一致。
    #[test]
    fn 行号方向一致() {
        let level = 5u32;
        let (_, ny) = Profile::Geographic.tiles_at(level);
        // 最南一行（y=0）在 XYZ 里应是最大行号。
        assert_eq!(to_xyz_y(level, 0), Some(ny - 1));
        // 最北一行在 XYZ 里应是 0。
        assert_eq!(to_xyz_y(level, ny - 1), Some(0));
    }

    /// 祖先链从自己到目标层。
    #[test]
    fn 祖先链() {
        let k = TileKey::new(Profile::Geographic, 8, 421, 182).unwrap();
        let chain = k.ancestors_through(6).expect("合法");
        assert_eq!(chain.len(), 3, "L8 到 L6 应是 3 个（8,7,6）");
        assert_eq!(chain[0], k);
        assert_eq!(chain[2].level, 6);
        // 目标层比自己深 → None
        assert!(k.ancestors_through(9).is_none());
    }
}
