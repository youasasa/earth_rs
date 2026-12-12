//! 瓦片 URL 模板：把 `{z}/{x}/{y}` 这类占位符展开成真实地址。
//!
//! # 为什么单独一个模块
//!
//! 这段逻辑原先复制在 `web/index.html` 的 `pumpTiles` 和 `pumpDem` 里，
//! 两处各自实现了一遍 `replace('{z}', z).replace('{level}', z)...`。
//! 复制带来的问题很具体：**DEM 那份漏了 `{reverseY}`**，于是用 TMS
//! 风格的高程服务时行号全错，画面上地形南北颠倒——而且不报错。
//!
//! 现在只有一份实现，三端共用，且有测试逐条覆盖各个别名。
//!
//! # 支持的占位符
//!
//! | 占位符 | 含义 |
//! |---|---|
//! | `{z}` `{level}` | 层级 |
//! | `{x}` `{column}` | 列号（西→东） |
//! | `{y}` `{row}` | 行号（**北→南**，XYZ 约定） |
//! | `{reverseY}` | 行号（**南→北**，TMS 约定） |
//!
//! 别名是为了兼容 Cesium 风格的模板（`{level}/{column}/{row}`）与
//! ArcGIS 的 TMS 行号（`{z}/{reverseY}/{x}`）。

/// 一个瓦片在 XYZ（Web Mercator / Geographic 通用）体系下的坐标。
///
/// 与 `earth_streaming::TileId` 的区别：那个带 TilingScheme 与地理校验，
/// 是引擎内部用的；这里是**网络协议层面**的裸坐标，只用来拼 URL。
///
/// 需要 `Hash`：`TileStreamer` 用它做「已交付 / 在飞」的集合键。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TileXyz {
    pub z: u8,
    pub x: u32,
    pub y: u32,
}

impl TileXyz {
    pub fn new(z: u8, x: u32, y: u32) -> Self {
        Self { z, x, y }
    }

    /// TMS 约定的行号：从南往北，与 XYZ 相反。
    ///
    /// `2^z - 1 - y`。
    ///
    /// # 非法输入不 panic
    ///
    /// `y` 应当小于 `2^z`。但拼 URL 是个「尽量别崩」的位置——真实的
    /// 输入可能来自半配置好的模板或越界瓦片，为一次越界让整个渲染循环
    /// panic 不值得。这里对越界做饱和处理：
    ///
    /// - `y >= 2^z`：返回 0（当作最南那一行）
    /// - `z > 31`：按 32 层算（`1u32 << 32` 会溢出）
    pub fn tms_y(&self) -> u32 {
        let z = u32::from(self.z).min(31);
        // 用 u64 中转，避免 `1u32 << 32` 的 panic。
        let n = 1u64 << z;
        (n - 1).saturating_sub(u64::from(self.y)) as u32
    }
}

/// 展开模板。
///
/// 不含任何占位符时原样返回——调用方给的可能是已经拼好的完整地址
/// （例如从 tileset.json 里读出的绝对 uri）。
pub fn expand(url_template: &str, tile: TileXyz) -> String {
    let mut out = url_template.to_owned();
    let pairs: [(&str, String); 6] = [
        ("{z}", tile.z.to_string()),
        ("{level}", tile.z.to_string()),
        ("{x}", tile.x.to_string()),
        ("{column}", tile.x.to_string()),
        ("{y}", tile.y.to_string()),
        ("{row}", tile.y.to_string()),
    ];
    for (pat, val) in pairs {
        out = out.replace(pat, &val);
    }
    // `{reverseY}` 必须最后替换。
    //
    // 若先替换它，`{y}` 的替换会把 `{reverseY}` 里的 `{y}` 也吃掉吗？
    // 不会——`{reverseY}` 不含子串 `{y}`（大写的 Y）。但反过来，
    // 若有人写了 `{y}` 的别名 `{row}`，`{row}` 也不含 `{y}`。
    // 这里放在最后只是为了让「先精确、后泛化」的顺序一目了然，
    // 且将来若加入 `{y_plus_one}` 之类不会出错。
    out = out.replace("{reverseY}", &tile.tms_y().to_string());
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 标准 XYZ 模板。
    #[test]
    fn 展开xyz() {
        let t = TileXyz::new(5, 26, 12);
        assert_eq!(
            expand("https://x/{z}/{x}/{y}.png", t),
            "https://x/5/26/12.png"
        );
    }

    /// Cesium 风格别名。
    #[test]
    fn 展开cesium别名() {
        let t = TileXyz::new(3, 4, 5);
        assert_eq!(
            expand("https://x/{level}/{column}/{row}.jpg", t),
            "https://x/3/4/5.jpg"
        );
    }

    /// TMS 行号与 XYZ 相反。
    ///
    /// z=2 时共 4 行：XYZ 的 y=0（最北）对应 TMS 的 3（最南）。
    /// 这条曾经因为 DEM 的模板实现漏了 `{reverseY}` 而导致地形南北颠倒。
    #[test]
    fn 展开反y() {
        let t = TileXyz::new(2, 1, 0);
        assert_eq!(t.tms_y(), 3, "y=0 是最北，TMS 里应为最后一行");
        assert_eq!(expand("https://x/{z}/{reverseY}/{x}", t), "https://x/2/3/1");
        // 最南的行
        let s = TileXyz::new(2, 1, 3);
        assert_eq!(s.tms_y(), 0);
    }

    /// 没有占位符时原样返回（绝对 uri 的常见情形）。
    #[test]
    fn 无占位符原样返回() {
        let t = TileXyz::new(1, 0, 0);
        assert_eq!(
            expand("https://x/fixed/tile.png", t),
            "https://x/fixed/tile.png"
        );
    }

    /// 同一模板里多个占位符都要替换。
    #[test]
    fn 多个占位符全部替换() {
        let t = TileXyz::new(4, 8, 15);
        assert_eq!(
            expand("https://x/{z}?x={x}&y={y}&ry={reverseY}", t),
            "https://x/4?x=8&y=15&ry=0"
        );
    }

    /// 高逐层级不能溢出。
    ///
    /// `1u32 << 32` 会 panic；用 u64 中转后至少到 31 层是安全的。
    #[test]
    fn 高层级不溢出() {
        let t = TileXyz::new(31, 0, 0);
        // 不 panic 即可，值本身没有实际意义（真实服务不会有 31 层瓦片）。
        let _ = t.tms_y();
        let t2 = TileXyz::new(31, 0, (1u32 << 31) - 1);
        assert_eq!(t2.tms_y(), 0);
    }

    /// 查询参数里的花括号不能被误伤（真实服务偶见）。
    ///
    /// 例如高德的 `?style=6` 不含花括号，但有些服务会写
    /// `?token={apiKey}`。这个函数不负责替换未知占位符，
    /// 未知的必须原样保留，交给调用方或服务端处理。
    #[test]
    fn 未知占位符原样保留() {
        let t = TileXyz::new(1, 1, 1);
        assert_eq!(
            expand("https://x/{z}/{x}/{y}?key={apiKey}", t),
            "https://x/1/1/1?key={apiKey}"
        );
    }
}
