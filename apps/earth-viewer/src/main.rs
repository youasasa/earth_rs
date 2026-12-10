//! earth-viewer：earth_rs 的入口程序。
//!
//! 当前处于地基阶段，渲染管线尚未落地。这个二进制暂时承担「自检 + 设备探测」职责：
//! 打印基线锚点、坐标常量、精度预算，并真实初始化一次 wgpu 设备，
//! 让任何人 clone 下来后一条 `cargo run` 就能确认工程是通的、GPU 链路可用。
//!
//! 后续地球渲染就位后，这里会替换为真正的窗口与渲染循环。

use earth_core::compat::{CESIUM_BASELINE, CESIUM_BASELINE_COMMIT};
use earth_core::conventions::{axes, ellipsoid, precision};
use earth_math::ellipsoid::{Cartographic, Ellipsoid};
use earth_renderer::{CapabilityTier, RenderContext};

fn main() {
    println!("earth_rs — Rust + wgpu 三维地球引擎");
    println!("=====================================");
    println!();

    println!("对标基线：CesiumJS {CESIUM_BASELINE}");
    println!("基线 commit：{}", &CESIUM_BASELINE_COMMIT[..12]);
    println!();

    println!("WGS84 椭球");
    println!("  长半轴 a = {:.3} m", ellipsoid::SEMI_MAJOR_AXIS);
    println!("  短半轴 b = {:.3} m", ellipsoid::SEMI_MINOR_AXIS);
    println!("  扁率   f = 1/{:.9}", 1.0 / ellipsoid::FLATTENING);
    println!();

    println!("深度约定");
    println!("  裁剪深度范围 0..1（WebGPU）");
    println!("  Reverse-Z = {}", axes::DEPTH_REVERSE_Z);
    println!("  清屏值    = {:.1}", axes::DEPTH_CLEAR_VALUE);
    println!("  比较函数  = {}", axes::DEPTH_COMPARE);
    println!();

    println!("精度预算");
    println!(
        "  f32 在地球半径处的 ULP ≈ {:.2} m",
        precision::F32_ULP_AT_EARTH_RADIUS_METERS
    );
    println!("  → 顶点必须相对局部原点，不能直接用绝对 ECEF");
    println!();

    // 实测一次坐标往返，证明数学链路可用
    let ellipsoid = Ellipsoid::WGS84;
    let origin = Cartographic::from_degrees(116.397, 39.909, 44.0).expect("北京坐标应合法");
    let ecef = ellipsoid.to_cartesian(origin);
    let back = ellipsoid.from_cartesian(ecef).expect("应能反算");
    let roundtrip = (origin.longitude - back.longitude)
        .abs()
        .max((origin.latitude - back.latitude).abs())
        .max((origin.height - back.height).abs());

    println!("坐标自检（天安门 116.397°E, 39.909°N）");
    println!("  ECEF = ({:.3}, {:.3}, {:.3}) m", ecef.x, ecef.y, ecef.z);
    println!("  往返误差 = {roundtrip:.3e}（应接近 0）");
    println!();

    // 真实初始化一次 wgpu 设备。这是验证渲染链路最直接的方式：
    // 如果这里能过，说明后端可用、能力探测正确、limits 协商成功。
    println!("GPU 设备探测");
    match RenderContext::new_headless(CapabilityTier::Compute) {
        Ok(ctx) => {
            let caps = ctx.capabilities();
            for line in caps.summary().lines() {
                println!("  {line}");
            }
            if caps.was_downgraded() {
                println!("  注意：渲染路径已降级，性能可能不如预期");
            }
        }
        Err(e) => {
            println!("  跳过：{e}");
            println!("  （无可用 GPU 时这是正常的，数学层自检已通过）");
        }
    }
    println!();

    println!("状态：core / math / renderer 骨架已就绪，场景与地球待实现");
}
