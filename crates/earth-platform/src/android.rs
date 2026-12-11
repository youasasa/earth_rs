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
    mut engine_config: EngineConfig,
    source: Option<Arc<dyn TileDataSource>>,
) -> Result<(), PlatformError> {
    config
        .validate()
        .map_err(PlatformError::InvalidWindowConfig)?;

    // --- 从 APK 的 `assets/` 读入全球影像 -----------------------------
    //
    // 不读也能跑，但引擎会退化成**程序化底图**：一片绿色斑块，看起来
    // 「能渲染但不像地球」。这种降级极易被误判成渲染管线坏了，所以
    // 有影像就一定要加载。
    //
    // `assets/` 里的文件在 APK 中是压缩存储的，必须走 `AssetManager`
    // （`ndk` crate 已由 winit/android-activity 引入），不能用普通
    // `std::fs` 读——后者在 APK 内根本看不到这些文件。
    if let Some(img) = load_asset_imagery(&app, "earth_equirect.png") {
        eprintln!(
            "[earth] 已从 assets 载入影像 {}×{}",
            img.width(),
            img.height()
        );
        engine_config = engine_config.with_imagery(Arc::new(img));
    } else {
        eprintln!("[earth] assets 里没有可用影像，退回程序化底图");
    }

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

/// 从 APK 的 `assets/` 读出并解码一张 PNG 影像。
///
/// 返回 `None` 表示「没有 / 读不出 / 解不了」，调用方据此退回程序化底图。
/// 不返回 `Err`：影像缺失不该让整个应用起不来。
fn load_asset_imagery(
    app: &winit::platform::android::activity::AndroidApp,
    name: &str,
) -> Option<earth_formats::imagery::RgbaImage> {
    use std::ffi::CString;

    // SAFETY 说明：`asset_manager()` 返回系统给的原生指针，`ndk` 的安全
    // 封装要求调用方保证它与 Activity 同生命周期。这里在 Activity 存活
    // 期间同步读完就丢弃引用，不做任何跨生命周期的持有。项目
    // `unsafe_code = "deny"`，本模块已按 FFI 约定做单点豁免（见文件头）。
    let mgr = app.asset_manager();
    let cname = CString::new(name).ok()?;
    let mut asset = mgr.open(&cname)?;
    // `buffer()` 一次拿到整块数据，比逐块 `read` 简单也不会漏读。
    let bytes = asset.buffer().ok()?;
    match earth_formats::png::decode_png(bytes) {
        Ok(img) => Some(img),
        Err(e) => {
            eprintln!("[earth] assets/{name} 解码失败：{e}");
            None
        }
    }
}
