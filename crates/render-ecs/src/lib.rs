//! `render-ecs` — 实体组件系统。对标 [`entt`](https://github.com/skypjack/entt)。
//!
//! # 这是什么
//!
//! **组合而非继承。** 一个对象要「贴地」就挂 `TerrainAnchor`，要「远距离
//! 简化」就挂 `LOD`，不需要为每种组合写子类。地理引擎的对象能力是**正交
//! 组合爆炸**的（贴地 × 可见 × 防重叠 × 距离简化 × 高亮），继承会写出
//! 2⁵ 个子类。
//!
//! # 三个角色
//!
//! ```text
//! Entity    —— 只是一个 8 字节的 ID，不是对象
//! Component —— 纯数据 struct，无方法
//! System    —— 纯函数，按「拥有哪组组件」筛选实体
//! ```
//!
//! # 平台无关
//!
//! 本 crate 只依赖 `glam` 和 `thiserror`。不含 GPU、窗口、IO。
//! 三端（桌面 / Web / Android）共用同一份逻辑。
//!
//! # 为什么不用 `bevy_ecs`
//!
//! 它的 `World` 依赖 `Any` + 向下转型，核心处需要 `unsafe`。本 workspace
//! 是 `unsafe_code = deny`。这里的实现全用安全代码（组件池
//! `Vec<Option<T>>`），代价是多一层判空、删除不压缩——对本项目的实体量
//! 完全够用。

#![deny(missing_docs)]

pub mod components;
pub mod entity;
pub mod system;

pub use components::{Label, Line, Mesh, Model, Transform, Visibility};
pub use entity::{Entity, EntityError, World};
pub use system::{Schedule, ScheduleError, System, for_each2};

#[cfg(test)]
mod tests {
    use super::*;
    use glam::DVec3;

    /// 一个简单的测试系统：给所有带 Transform 的实体上移 1 米。
    struct MoveSystem {
        ran: u32,
    }
    impl System for MoveSystem {
        fn name(&self) -> &'static str {
            "move"
        }
        fn run(&mut self, world: &mut World, _dt: f32) {
            self.ran += 1;
            for e in world.entities_with::<Transform>() {
                if let Some(t) = world.get_mut::<Transform>(e) {
                    t.translation.z += 1.0;
                }
            }
        }
    }

    /// **销毁后 generation 必须变化，旧引用不能操作到新实体。**
    ///
    /// 这是 ECS 最经典的 bug：复用槽位后，旧句柄误伤新对象。
    #[test]
    fn 销毁后旧句柄失效() {
        let mut w = World::new();
        let a = w.spawn();
        w.insert(a, Transform::from_translation(DVec3::new(1.0, 2.0, 3.0)))
            .unwrap();
        assert!(w.is_alive(a));

        assert!(w.despawn(a), "销毁应成功");
        assert!(!w.is_alive(a), "销毁后 is_alive 必须为假");
        assert!(w.get::<Transform>(a).is_none(), "销毁后取组件应为 None");
        // 不允许给死实体挂组件。
        assert_eq!(
            w.insert(a, Transform::default()),
            Err(EntityError::NotAlive),
            "给失效实体 insert 必须报错"
        );

        // 再创建：应复用槽位但 generation 不同。
        let b = w.spawn();
        assert_eq!(b.index(), a.index(), "应复用同一槽位（省内存）");
        assert_ne!(b.generation(), a.generation(), "generation 必须递增");
        assert_ne!(a, b, "旧句柄与新实体必须不相等");
        assert!(!w.is_alive(a), "旧句柄仍然失效");
        assert!(w.is_alive(b));
        // 关键：旧句柄取不到新实体的数据。
        w.insert(b, Transform::from_translation(DVec3::ZERO))
            .unwrap();
        assert!(
            w.get::<Transform>(a).is_none(),
            "旧句柄不能看到新实体的组件——槽位复用会误伤"
        );
    }

    /// 槽位复用生效：反复创建/销毁，槽数不增长。
    #[test]
    fn 槽位复用不泄漏() {
        let mut w = World::new();
        for _ in 0..1000 {
            let e = w.spawn();
            w.insert(e, Visibility::shown()).ok();
            w.despawn(e);
        }
        assert_eq!(
            w.slot_capacity(),
            1,
            "反复创建/销毁后槽数应保持 1，实际 {}（说明没复用）",
            w.slot_capacity()
        );
        assert_eq!(w.live_count(), 0);
    }

    /// 销毁实体时，它身上的所有组件都要清掉。
    #[test]
    fn 销毁清空全部组件() {
        let mut w = World::new();
        let e = w.spawn();
        w.insert(e, Transform::default()).unwrap();
        w.insert(e, Visibility::shown()).unwrap();
        w.insert(e, Label::new("测试")).unwrap();
        assert_eq!(w.count::<Transform>(), 1);
        assert_eq!(w.count::<Visibility>(), 1);
        assert_eq!(w.count::<Label>(), 1);

        w.despawn(e);
        assert_eq!(w.count::<Transform>(), 0, "Transform 应被清空");
        assert_eq!(w.count::<Visibility>(), 0, "Visibility 应被清空");
        assert_eq!(w.count::<Label>(), 0, "Label 应被清空");
    }

    /// `entities_with` 只返回**存活**实体。
    ///
    /// # 这条测试要跳过一层陷阱
    ///
    /// 直觉写法是「spawn 两个、despawn 一个、查总数应为 1」。但那样
    /// **测不出过滤逻辑**：`despawn` 已经把池清空了，即使
    /// `entities_with` 里完全没有 `is_alive` 检查，池里也只剩一个
    /// 有值的槽——测试照样通过。
    ///
    /// 实测：把 `is_alive` 判断删掉，上面那种写法**不变红**。
    ///
    /// 所以这里**手工制造「池里有值但实体已死」的矛盾状态**：先直接对
    /// 池写入，再让 generation 前进（模拟槽位被复用但旧组件残留）。
    /// 只有真的做了 `is_alive` 检查才能得到正确结果。
    #[test]
    fn 查询只返回存活实体() {
        let mut w = World::new();
        let a = w.spawn();
        let b = w.spawn();
        w.insert(a, Visibility::shown()).unwrap();
        w.insert(b, Visibility::shown()).unwrap();
        assert_eq!(w.entities_with::<Visibility>().len(), 2);

        // 正常销毁后应该只剩一个。
        w.despawn(a);
        let got = w.entities_with::<Visibility>();
        assert_eq!(got.len(), 1, "销毁的实体不该出现在查询里，实际 {got:?}");
        assert_eq!(got[0], b);

        // **关键一步**：制造「池里有值但实体已死」的矛盾。
        // 给 a 原来那个槽（现在已回收）直接塞组件——如果 `entities_with`
        // 不做 `is_alive` 检查，就会把它当成活实体返回。
        w.insert_unchecked_for_test(a.index(), Visibility::shown());
        assert_eq!(w.count::<Visibility>(), 2, "池里应有 2 个值");
        let got = w.entities_with::<Visibility>();
        assert_eq!(
            got.len(),
            1,
            "池里有 2 个值但只有 1 个活实体，查询必须返回 1，实际 {got:?}\
             —— 说明 entities_with 没做存活过滤"
        );
        assert_eq!(got[0], b);
    }

    /// 双组件查询要**同时满足**。
    #[test]
    fn 双组件查询是交集() {
        let mut w = World::new();
        let a = w.spawn();
        let b = w.spawn();
        let c = w.spawn();
        w.insert(a, Transform::default()).unwrap();
        w.insert(
            a,
            Mesh {
                geometry: 1,
                material: 0,
            },
        )
        .unwrap();
        w.insert(b, Transform::default()).unwrap();
        w.insert(
            c,
            Mesh {
                geometry: 2,
                material: 0,
            },
        )
        .unwrap();

        let got = w.entities_with2::<Transform, Mesh>();
        assert_eq!(got.len(), 1, "只有 a 同时有两个组件，实际 {got:?}");
        assert_eq!(got[0], a);
    }

    /// 调度顺序遵循依赖声明，与添加顺序无关。
    #[test]
    fn 调度遵循依赖顺序() {
        struct Named(&'static str, &'static [&'static str]);
        impl System for Named {
            fn name(&self) -> &'static str {
                self.0
            }
            fn run(&mut self, _: &mut World, _: f32) {}
            fn after(&self) -> &'static [&'static str] {
                self.1
            }
        }
        let mut s = Schedule::new();
        // 故意乱序添加：submit 依赖 cull，cull 依赖 transform。
        s.add(Box::new(Named("submit", &["cull"])));
        s.add(Box::new(Named("transform", &[])));
        s.add(Box::new(Named("cull", &["transform"])));

        let order = s.execution_order().expect("无环");
        assert_eq!(order, vec!["transform", "cull", "submit"], "实际 {order:?}");
    }

    /// **依赖成环必须报错**，不能静默给出部分顺序。
    #[test]
    fn 依赖成环报错() {
        struct Named(&'static str, &'static [&'static str]);
        impl System for Named {
            fn name(&self) -> &'static str {
                self.0
            }
            fn run(&mut self, _: &mut World, _: f32) {}
            fn after(&self) -> &'static [&'static str] {
                self.1
            }
        }
        let mut s = Schedule::new();
        s.add(Box::new(Named("a", &["b"])));
        s.add(Box::new(Named("b", &["a"])));
        let err = s.execution_order().unwrap_err();
        assert!(
            matches!(err, ScheduleError::Cycle(_)),
            "应报循环依赖，实际 {err:?}"
        );
    }

    /// 依赖了不存在的 System 必须报错。
    #[test]
    fn 依赖不存在报错() {
        struct Named(&'static str, &'static [&'static str]);
        impl System for Named {
            fn name(&self) -> &'static str {
                self.0
            }
            fn run(&mut self, _: &mut World, _: f32) {}
            fn after(&self) -> &'static [&'static str] {
                self.1
            }
        }
        let mut s = Schedule::new();
        s.add(Box::new(Named("a", &["ghost"])));
        let err = s.execution_order().unwrap_err();
        assert!(
            matches!(
                err,
                ScheduleError::UnknownDependency {
                    system: "a",
                    missing: "ghost"
                }
            ),
            "应报未知依赖，实际 {err:?}"
        );
    }

    /// 重名必须报错（否则依赖解析会指错对象）。
    #[test]
    fn 重名报错() {
        struct Named(&'static str);
        impl System for Named {
            fn name(&self) -> &'static str {
                self.0
            }
            fn run(&mut self, _: &mut World, _: f32) {}
        }
        let mut s = Schedule::new();
        s.add(Box::new(Named("same")));
        s.add(Box::new(Named("same")));
        assert!(matches!(
            s.execution_order().unwrap_err(),
            ScheduleError::DuplicateName("same")
        ));
    }

    /// 调度真的会跑 System。
    #[test]
    fn 调度执行system() {
        let mut w = World::new();
        let e = w.spawn();
        w.insert(e, Transform::from_translation(DVec3::ZERO))
            .unwrap();

        let mut s = Schedule::new();
        s.add(Box::new(MoveSystem { ran: 0 }));
        s.run(&mut w, 0.016).expect("无依赖");
        s.run(&mut w, 0.016).expect("无依赖");

        let t = w.get::<Transform>(e).unwrap();
        assert!(
            (t.translation.z - 2.0).abs() < 1e-12,
            "跑两次应上移 2 米，实际 {}",
            t.translation.z
        );
    }

    /// `for_each2` 要能改到两个组件。
    #[test]
    fn 双组件遍历() {
        let mut w = World::new();
        let a = w.spawn();
        w.insert(a, Transform::from_translation(DVec3::new(1.0, 0.0, 0.0)))
            .unwrap();
        w.insert(a, Visibility::shown()).unwrap();

        for_each2::<Transform, Visibility>(&mut w, |_, t, v| {
            t.translation.x *= 2.0;
            v.visible = false;
        });

        let t = w.get::<Transform>(a).unwrap();
        let v = w.get::<Visibility>(a).unwrap();
        assert!(
            (t.translation.x - 2.0).abs() < 1e-12,
            "Transform 应被改到 2"
        );
        assert!(!v.visible, "Visibility 应被改到 false");
    }

    /// `Transform::dirty` 递增 revision。
    #[test]
    fn 变换脏标记() {
        let mut t = Transform::default();
        assert_eq!(t.revision, 0);
        t.dirty();
        assert_eq!(t.revision, 1);
        t.dirty();
        assert_eq!(t.revision, 2);
    }

    /// 空组件类型的查询返回空，不 panic。
    #[test]
    fn 空查询不panic() {
        let w = World::new();
        assert!(w.entities_with::<Transform>().is_empty());
        assert!(w.entities_with2::<Transform, Mesh>().is_empty());
        assert_eq!(w.count::<Label>(), 0);
    }

    /// `despawn` 无效实体返回 false，不 panic。
    #[test]
    fn 销毁无效实体返回false() {
        let mut w = World::new();
        assert!(!w.despawn(Entity::EMPTY));
        let e = w.spawn();
        w.despawn(e);
        assert!(!w.despawn(e), "重复销毁应返回 false");
    }

    /// **本 crate 必须平台无关**（准则 6：三端共用）。
    #[test]
    fn 不得出现平台条件编译() {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/src");
        let mut offenders = Vec::new();
        for entry in std::fs::read_dir(dir).expect("读 src") {
            let path = entry.expect("目录项").path();
            if path.extension().is_some_and(|e| e == "rs") {
                let text = std::fs::read_to_string(&path).expect("读文件");
                let mut in_test = false;
                for (i, line) in text.lines().enumerate() {
                    let code = line.trim_start();
                    if code.starts_with("mod tests") {
                        in_test = true;
                    }
                    if in_test || code.starts_with("//") {
                        continue;
                    }
                    if code.contains("cfg(target_") || code.contains("cfg(not(target_") {
                        offenders.push(format!("{}:{}: {}", path.display(), i + 1, code));
                    }
                }
            }
        }
        assert!(
            offenders.is_empty(),
            "render-ecs 不得有平台条件编译：\n{}",
            offenders.join("\n")
        );
    }
}
