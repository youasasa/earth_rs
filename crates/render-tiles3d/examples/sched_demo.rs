//! 用真实的 tileset 验证调度器：不同相机位置下加载的瓦片数不同。
//!
//! 用法：`cargo run -p render-tiles3d --example sched_demo -- <tileset 目录>`

use glam::DVec3;
use render_tiles3d::{CameraState, SchedulerConfig, TileScheduler};

fn main() {
    let Some(dir) = std::env::args().nth(1) else {
        eprintln!("用法：sched_demo <tileset 目录>");
        return;
    };
    let path = std::path::Path::new(&dir).join("tileset.json");
    let mut sched = match TileScheduler::from_tileset_file(&path, SchedulerConfig::default()) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("加载 tileset 失败：{e}");
            return;
        }
    };

    println!("tileset: {dir}");
    let mut scene = render_core::Scene::new();
    let mut resources = render_core::Resources::new();

    // 模拟「相机离得远」和「相机离得近」两种视角。
    // 用 tileset 的根包围球中心当参考点。
    let root_center = root_center(&sched);

    for (label, dist) in [("很远", 5e6_f64), ("中等", 5e5), ("很近", 5e4)] {
        let cam = CameraState::new(root_center + DVec3::new(dist, 0.0, 0.0), 1080.0, 1.0);

        // 逐帧推进：每帧「update → 加载该帧请求的瓦片」。
        let mut first_req = 0usize;
        for frame_i in 0..16 {
            let u = sched.update(&cam);
            if frame_i == 0 {
                first_req = u.to_request.len();
            }
            for id in &u.to_request {
                let _ = sched.load_from_disk(&mut scene, &mut resources, id);
            }
        }
        // 最后再 update 一次看收敛后的可见集。
        let u = sched.update(&cam);
        println!(
            "  [{label}] 距离 {dist:.0} m → 可见 {} 个, 首帧请求 {} 个, 缓存 {}",
            u.visible.len(),
            first_req,
            sched.cached_count()
        );
    }

    println!(
        "统计: 请求 {} / 加载 {} / 失败 {} / 释放 {}",
        sched.stats().requests_total,
        sched.stats().loaded_total,
        sched.stats().failed_total,
        sched.stats().evicted_total
    );
}

/// 根包围球的中心。
fn root_center(sched: &TileScheduler) -> DVec3 {
    // 用根瓦片的包围球中心当参考点——相机围着它转。
    let Some((c, _r)) = sched
        .root()
        .bounding_volume
        .to_sphere(render_tiles3d::wgs84::geodetic_to_ecef)
    else {
        return DVec3::ZERO;
    };
    DVec3::new(c[0], c[1], c[2])
}
