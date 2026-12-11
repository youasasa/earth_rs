//! Android 运行后端。
//!
//! # 与原生窗口的唯一区别：EventLoop 怎么来
//!
//! Android 的可执行入口**不是** `main`——`android_main` 由
//! `android-activity` 在系统回调里调用，而 `EventLoop` 必须用
//! [`EventLoopBuilderExtAndroid::with_android_app`] 绑定到 `AndroidApp`。
//! 除此之外，事件循环、`WindowApp`、渲染链路与桌面**完全一致**
//! （[`crate::native::run_window_with_event_loop`]）。
//!
//! 所以本模块只做两件事：
//!
//! 1. 从 JNI 侧拿到 `AndroidApp`；
//! 2. 构造绑定了它的 `EventLoop`，然后交给共用逻辑。
//!
//! # 为什么需要 `unsafe`
//!
//! JNI 入口 `ANativeActivity_onCreate` / `android_main` 的参数是裸指针，
//! FFI 边界上只能 unsafe。项目全局 `unsafe_code = "deny"`，这里按
//! `crates/earth-core/src/lib.rs` 的约定做**单点豁免**，且把 unsafe
//! 严格限制在「解引用系统传入的指针」这一步——不参与任何渲染逻辑。
//!
//! 安全性论证：`android_main` 的指针由 `android-activity` 提供的
//! `RustMain` 校验过生命周期，转成 `AndroidApp` 后即全部是安全 API。
//!
//! # 编译期约束
//!
//! 整个模块只在 `target_os = "android"` 下编译。桌面/wasm 构建完全
//! 不受影响，也不需要 android-activity 依赖。
//!
//! # 使用方式
//!
//! 在 `apps/earth-viewer` 里加一个 `#[cfg(target_os = "android")]` 的
//! cdylib 入口（见该 crate 的 `android.rs`），并在 `Cargo.toml` 里声明
//! `crate-type = ["cdylib"]`。构建：
//!
//! ```text
//! cargo apk build      # 或
//! cargo ndk -t x86_64 -o ./jniLibs build --release -p earth-viewer
//! ```

#![cfg(target_os = "android")]

use std::sync::Arc;

use winit::event_loop::EventLoop;

use crate::PlatformError;
use crate::WindowConfig;
use crate::native::run_window_with_event_loop;
use earth_engine::{EngineConfig, TileDataSource};

/// 在 Android 上启动渲染窗口。
///
/// `app` 由 JNI 入口传入（`android_main` 的参数），本函数负责把它绑定到
/// `EventLoop`，之后与桌面走同一条路径。
///
/// # 返回
///
/// 事件循环结束后返回。Android 上通常不会返回（Activity 被系统回收时
/// 进程直接被杀），返回 `Ok(())` 只出现在主动退出（例如按 Esc）的情形。
pub fn run_android_window(
    app: winit::platform::android::activity::AndroidApp,
    config: WindowConfig,
    engine_config: EngineConfig,
    source: Option<Arc<dyn TileDataSource>>,
) -> Result<(), PlatformError> {
    config
        .validate()
        .map_err(PlatformError::InvalidWindowConfig)?;

    // 绑定 AndroidApp 的 EventLoop。`with_android_app` 是 winit 为
    // Android 提供的扩展构造函数，内部会接管 Activity 的生命周期回调。
    eprintln!("[earth] 构造 EventLoop（绑定 AndroidApp）");
    let event_loop = {
        use winit::platform::android::EventLoopBuilderExtAndroid;
        let mut builder = EventLoop::builder();
        builder.with_android_app(app);
        builder
            .build()
            .map_err(|e| PlatformError::EventLoop(e.to_string()))?
    };

    eprintln!("[earth] EventLoop 就绪，进入 run_window_with_event_loop");
    run_window_with_event_loop(event_loop, config, engine_config, source)
}
