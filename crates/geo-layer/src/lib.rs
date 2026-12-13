//! `geo-layer` — 数据模型层。
//!
//! 对应 rocky：`Map.h`、`Layer.h`、`TileLayer.h`、`ImageLayer.h`。
//!
//! # 职责
//!
//! **只描述「有什么数据、要拿什么」，不自己发请求、不碰 GPU。**
//!
//! 这一层是「三端共用」的关键：平台差异（Web 异步 / 原生阻塞）被隔离到
//! `ImageLayer::request` 返回的 [`ImageRequest`] 上，实际取字节由 app 做。
//!
//! # 模块
//!
//! - [`layer`] — `Layer` trait、`LayerStatus`、`best_available_tile_key`
//! - [`image`] — `ImageLayer` trait、`ImageRequest`、`DecodedImage`
//! - [`map`] — `Map`（图层有序集合）

#![deny(missing_docs)]

pub mod image;
pub mod layer;
pub mod map;

pub use image::{DecodedImage, ImageLayer, ImageRequest};
pub use layer::{Layer, LayerError, LayerStatus};
pub use map::Map;

#[cfg(test)]
mod tests {
    use super::*;
    use geo_core::{Profile, TileKey};

    /// 一个最小的测试图层：数据只到 L2，范围北京附近。
    struct StubLayer {
        uid: u64,
        status: LayerStatus,
        max_data: u32,
        open_calls: usize,
    }

    impl StubLayer {
        fn new(uid: u64, max_data: u32) -> Self {
            Self {
                uid,
                status: LayerStatus::Unopened,
                max_data,
                open_calls: 0,
            }
        }
    }

    impl Layer for StubLayer {
        fn uid(&self) -> u64 {
            self.uid
        }
        fn name(&self) -> &str {
            "stub"
        }
        fn status(&self) -> &LayerStatus {
            &self.status
        }
        fn open(&mut self) -> Result<(), LayerError> {
            self.open_calls += 1;
            self.status = LayerStatus::Open;
            Ok(())
        }
        fn close(&mut self) {
            self.status = LayerStatus::Unopened;
        }
        fn extent(&self) -> geo_core::GeoExtent {
            geo_core::GeoExtent::from_degrees(115.0, 39.0, 117.0, 41.0)
        }
        fn profile(&self) -> Profile {
            Profile::Geographic
        }
        fn level_range(&self) -> (u32, u32) {
            (0, 20)
        }
        fn max_data_level(&self) -> u32 {
            self.max_data
        }
    }

    /// 一个总是打开失败的图层。
    struct FailingLayer {
        uid: u64,
        status: LayerStatus,
    }
    impl FailingLayer {
        fn new(uid: u64) -> Self {
            Self {
                uid,
                status: LayerStatus::Failed("测试".into()),
            }
        }
    }
    impl Layer for FailingLayer {
        fn uid(&self) -> u64 {
            self.uid
        }
        fn name(&self) -> &str {
            "failing"
        }
        fn status(&self) -> &LayerStatus {
            &self.status
        }
        fn open(&mut self) -> Result<(), LayerError> {
            Err(LayerError::OpenFailed {
                name: "failing".into(),
                reason: "测试".into(),
            })
        }
        fn close(&mut self) {}
        fn extent(&self) -> geo_core::GeoExtent {
            geo_core::GeoExtent::whole_earth()
        }
        fn profile(&self) -> Profile {
            Profile::WebMercator
        }
        fn level_range(&self) -> (u32, u32) {
            (0, 10)
        }
    }

    /// **`best_available_tile_key` 必须回退到有数据的祖先。**
    ///
    /// 这是 v1 完全缺失的能力：数据只到 L12 时，L16 的请求会疯狂 404，
    /// 而画面上那块永远空白。
    #[test]
    fn 回退到可用祖先() {
        let layer = StubLayer::new(1, 2);
        // 请求 L5（数据只到 L2），应回退到 L2 的祖先。
        // 北京 116°E,39°N 在 L5 是 x=52（(116+180)/360×64 = 52.6）、y=22。
        let req = TileKey::new(Profile::Geographic, 5, 52, 22).expect("合法");
        let got = layer.best_available_tile_key(req).expect("应有回退");
        assert_eq!(
            got.level, 2,
            "应回退到 max_data_level=2，实际 L{}",
            got.level
        );
        // 且必须是 req 的祖先（同样的经纬度区域）。
        let chain = req.ancestors_through(got.level).expect("合法");
        assert!(
            chain.contains(&got),
            "回退结果必须是自己的祖先，{got:?} 不在 {chain:?} 中"
        );
    }

    /// 层级在范围内且相交时，直接返回原 key。
    #[test]
    fn 可用时返回原key() {
        let layer = StubLayer::new(1, 20);
        let req = TileKey::new(Profile::Geographic, 5, 52, 22).expect("合法");
        assert_eq!(layer.best_available_tile_key(req), Some(req));
    }

    /// 范围外的瓦片不应被判定为「可能有数据」。
    #[test]
    fn 范围外瓦片剪枝() {
        let layer = StubLayer::new(1, 20);
        // 南美洲（与北京范围不相交）。
        let far = TileKey::new(Profile::Geographic, 5, 10, 10).expect("合法");
        assert!(
            !layer.may_have_data(far),
            "范围外瓦片不应被判为有数据：{:?}",
            far.extent()
        );
        let near = TileKey::new(Profile::Geographic, 5, 52, 22).expect("合法");
        assert!(layer.may_have_data(near), "北京瓦片应被判为有数据");
    }

    /// 层级超出 `level_range` 时剪枝。
    #[test]
    fn 层级范围外剪枝() {
        let layer = StubLayer::new(1, 20);
        let too_deep = TileKey::new(Profile::Geographic, 25, 0, 0).expect("合法");
        assert!(!layer.may_have_data(too_deep), "L25 超出 max_level=20");
    }

    /// **`Map::open_all` 遇到失败图层不能中断。**
    ///
    /// 一张底图挂了不该让整个地图打不开。
    #[test]
    fn 打开失败不中断其它图层() {
        let mut map = Map::new();
        map.add(Box::new(StubLayer::new(1, 20)));
        map.add(Box::new(FailingLayer::new(2)));
        map.add(Box::new(StubLayer::new(3, 20)));
        let failed = map.open_all();
        assert_eq!(failed, 1, "应有 1 个失败");
        assert_eq!(map.open_count(), 2, "其余 2 个应成功打开");
    }

    /// uid 分配不重复，且不是 0。
    #[test]
    fn uid分配不重复() {
        let mut map = Map::new();
        let a = map.allocate_uid();
        let b = map.allocate_uid();
        let c = map.allocate_uid();
        assert_ne!(a, 0);
        assert_ne!(a, b);
        assert_ne!(b, c);
        assert_ne!(a, c);
    }

    /// 图层顺序：后面的在上层。
    #[test]
    fn 图层顺序保持插入序() {
        let mut map = Map::new();
        map.add(Box::new(StubLayer::new(1, 20)));
        map.add(Box::new(StubLayer::new(2, 20)));
        map.add(Box::new(StubLayer::new(3, 20)));
        let uids: Vec<u64> = map.iter().map(|l| l.uid()).collect();
        assert_eq!(uids, vec![1, 2, 3]);

        // 移到顶层
        assert!(map.move_to_top(1));
        let uids: Vec<u64> = map.iter().map(|l| l.uid()).collect();
        assert_eq!(uids, vec![2, 3, 1], "1 应被移到最上");
    }

    /// 移除与查找。
    #[test]
    fn 移除与查找() {
        let mut map = Map::new();
        map.add(Box::new(StubLayer::new(7, 20)));
        assert!(map.get(7).is_some());
        assert!(map.remove(7).is_some());
        assert!(map.get(7).is_none());
        assert!(map.is_empty());
        // 移除不存在的 uid 返回 None
        assert!(map.remove(999).is_none());
    }

    /// 空 Map 的范围是 `None`，不是 panic。
    #[test]
    fn 空map范围是none() {
        let map = Map::new();
        assert!(map.extent().is_none());
    }

    /// 多图层范围的纬度取并集。
    #[test]
    fn 多图层纬度并集() {
        let mut map = Map::new();
        map.add(Box::new(StubLayer::new(1, 20)));
        let e = map.extent().expect("非空");
        assert!(
            (e.south().to_degrees() - 39.0).abs() < 1e-6,
            "南界应为 39，实际 {}",
            e.south().to_degrees()
        );
        assert!(
            (e.north().to_degrees() - 41.0).abs() < 1e-6,
            "北界应为 41，实际 {}",
            e.north().to_degrees()
        );
    }
}
