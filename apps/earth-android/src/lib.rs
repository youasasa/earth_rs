//! earth_rs 的 Android 入口。
//!
//! 在 Android 上，系统通过 `ANativeActivity_onCreate` 回调进入 `.so`，
//! `android-activity` 把它包装成 `android_main(app)`。事件循环必须
//! 绑定这个 `AndroidApp`，因此入口与桌面（`main` + 命令行参数）不同，
//! 单独成 crate。
//!
//! 构建与打包见 `apps/earth-android/README.md`。

#![cfg(target_os = "android")]
// `#[unsafe(no_mangle)]` 会被 `unsafe_code = "deny"` 拦下。这里按项目规范做
// 单点豁免：FFI 入口必须导出固定的 C 符号供 `android-activity` 调用，
// 而函数体内**没有任何 unsafe 操作**——只是符号导出这一点需要标注。
// 安全前提：`android_main` 是 `android-activity` 的约定入口，签名固定，
// 由它在 `ANativeActivity_onCreate` 里调用。
#![allow(unsafe_code)]

use earth_engine::EngineConfig;
use earth_platform::{WindowConfig, run_android_window};
use winit::platform::android::activity::AndroidApp;

/// Android 入口（由 `android-activity` 在 Activity 创建后调用）。
///
/// 整个函数体只用安全 API；`#[unsafe(no_mangle)]` 只是「被系统以 C ABI
/// 调用」这一点的标注，符合项目 `unsafe_code = "deny"` 下允许的
/// 单点豁免。
#[unsafe(no_mangle)]
pub fn android_main(app: AndroidApp) {
    println!("earth_rs: android_main 进入");

    // 初值用手机典型分辨率。真实 Surface 尺寸由系统决定并触发 resize。
    let window = match WindowConfig::new("earth_rs", 1080, 1920) {
        Ok(w) => w,
        Err(e) => {
            eprintln!("earth_rs: 窗口配置非法：{e}");
            return;
        }
    };

    eprintln!("earth_rs: 调用 run_android_window");
    if let Err(e) = run_android_window(app, window, EngineConfig::desktop(), None) {
        eprintln!("earth_rs: 事件循环异常退出：{e}");
    }
    println!("earth_rs: android_main 返回");
}
