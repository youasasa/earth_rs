#!/usr/bin/env python3
"""构建 Android APK（交叉编译 + 打包 + 对齐 + 签名）。

# 为什么不用 Gradle / cargo-apk

目标只是「把 `.so` 装进一个 NativeActivity APK 里跑起来」：
没有 Java 代码、没有资源、没有 AAR 依赖。Gradle 会为了三个文件
拉起一个完整的构建系统（下载几百 MB 依赖），而 `aapt2 link` +
`zipalign` + `apksigner` 三条命令就够了。

等将来需要 Java 侧能力（权限申请、传感器、文件选择器）时再考虑
Gradle 或 `cargo-apk`。

# 四个必须按顺序做的步骤

1. **`aapt2 link`**：把 manifest 编译成二进制并生成 `resources.arsc`。
2. **放进 `.so`**：Python `zipfile` 以 **STORED**（不压缩）写入
   `lib/<abi>/`。压缩过的 `.so` 在旧 Android 上装不上。
3. **`zipalign -p 4`**：Android 12+ 强制要求 `resources.arsc`
   不压缩且 4 字节对齐，**不对齐会直接安装失败**：
   `Failure [-124: ... requires the resources.arsc ... aligned on a
   4-byte boundary]`。
4. **`apksigner sign`**：必须在 zipalign **之后**——反过来会破坏对齐。

# 用法

    python tools/build_android.py                    # release，x86_64
    python tools/build_android.py --abi arm64-v8a    # 真机
    python tools/build_android.py --install          # 装到已连接的设备

环境变量（有默认值，指向本机 SDK）：
    ANDROID_SDK_ROOT   默认 E:/Android_environment/SDK
    ANDROID_NDK        默认 $ANDROID_SDK_ROOT/ndk/<最新>
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
APP_DIR = REPO / "apps" / "earth-android"
ANDROID_DIR = REPO / "android"

# ABI → (rust target, jniLibs 目录名)
ABI_MAP = {
    "x86_64": ("x86_64-linux-android", "x86_64"),
    "arm64-v8a": ("aarch64-linux-android", "arm64-v8a"),
}


def find_sdk() -> Path:
    env = os.environ.get("ANDROID_SDK_ROOT") or os.environ.get("ANDROID_HOME")
    if env:
        return Path(env)
    for cand in (Path("E:/Android_environment/SDK"), Path.home() / "AppData/Local/Android/Sdk"):
        if cand.is_dir():
            return cand
    raise SystemExit("找不到 Android SDK：设置 ANDROID_SDK_ROOT")


def find_ndk(sdk: Path) -> Path:
    if env := os.environ.get("ANDROID_NDK"):
        return Path(env)
    ndk_dir = sdk / "ndk"
    if not ndk_dir.is_dir():
        raise SystemExit(f"{ndk_dir} 不存在：请用 sdkmanager 安装 NDK")
    # 取版本号最大的那个。
    versions = sorted(
        (p for p in ndk_dir.iterdir() if p.is_dir()),
        key=lambda p: [int(x) if x.isdigit() else 0 for x in p.name.split(".")],
    )
    if not versions:
        raise SystemExit("NDK 目录为空")
    return versions[-1]


def find_build_tools(sdk: Path) -> Path:
    bt = sdk / "build-tools"
    versions = sorted(
        (p for p in bt.iterdir() if p.is_dir()),
        key=lambda p: [int(x) if x.isdigit() else 0 for x in p.name.split(".")],
    )
    if not versions:
        raise SystemExit("build-tools 为空")
    return versions[-1]


def find_jdk(sdk: Path) -> Path | None:
    """apksigner 需要 java。优先用 Android Studio 自带的 JBR。"""
    for cand in (
        sdk.parent / "Android Studio" / "jbr",
        Path("C:/Program Files/Android/Android Studio/jbr"),
    ):
        if (cand / "bin" / "java.exe").is_file():
            return cand
    return None


def run(cmd: list[str], **kw) -> None:
    print("  $", " ".join(str(c) for c in cmd))
    r = subprocess.run(cmd, **kw)  # noqa: S603
    if r.returncode != 0:
        raise SystemExit(f"命令失败（{r.returncode}）：{cmd[0]}")


def build_so(ndk: Path, rust_target: str, release: bool) -> Path:
    """交叉编译出一个 `.so`，返回路径。"""
    toolchain = ndk / "toolchains" / "llvm" / "prebuilt" / "windows-x86_64"
    if not toolchain.is_dir():
        # 非 Windows 主机
        toolchain = next((ndk / "toolchains" / "llvm" / "prebuilt").iterdir())
    bindir = toolchain / "bin"
    api = "24"  # minSdk
    # 注意：**文件名用连字符**（`x86_64-linux-android24-clang`），
    # 而环境变量名用下划线（`CC_x86_64_linux_android`）。两者不能混。
    stem = bindir / f"{rust_target}{api}-clang"
    # **Windows 上必须用 `.cmd` 包装，不能用同目录的 `clang.exe`。**
    #
    # `clang.exe` 需要显式 `--target=x86_64-linux-android`（没有 API 级别
    # 后缀），而 `x86_64-linux-android24-clang.cmd` 内部会转成
    # `--target=x86_64-linux-android24` —— 这个带 `24` 的 triple 才是
    # 工具链认识的形式。直接喂 `.exe` 并让 cc-rs 自己拼 triple，
    # 会得到 `unknown target triple 'x86_64_linux_android24'` 这种
    # 难以理解的错误（下划线 vs 连字符也错了）。
    # **不能用 `Path.with_suffix`**：它会把这串里的 `-android24-clang`
    # 当成后缀整体替换，得到 `x86_64_linux_android24-clang.cmd`（下划线
    # 也错了），cc-rs 拼出的 triple 自然无法识别。用字符串拼接。
    cmd_path = Path(f"{stem}.cmd")
    cc = cmd_path if cmd_path.is_file() else stem

    env = {
        **os.environ,
        "PATH": f"{bindir}{os.pathsep}{os.environ.get('PATH', '')}",
    }
    key = rust_target.replace("-", "_")
    # **用工具名而不是绝对路径**。
    #
    # cc-rs 与 cargo 把这些环境变量原样传给 shell 与 clang 子进程。在
    # MSYS/Git Bash 下，`E://Android_environment//...` 这种反斜杠绝对路径
    # 会被当成「需要转换的 Windows 路径」而处理失败；反过来用 `E:/...`
    # 正斜杠在 cmd 里又不认。直接给工具名（`x86_64-linux-android24-clang.cmd`）
    # 由 PATH 解析，两边都正确。
    env[f"CC_{key}"] = cc.name
    env[f"AR_{key}"] = "llvm-ar.exe"
    env[f"CARGO_TARGET_{key.upper()}_LINKER"] = cc.name

    cmd = ["cargo", "build", "-p", "earth-android", "--target", rust_target]
    if release:
        cmd.append("--release")
    # 调试用：确认 cc-rs 会看到这些变量。
    print(f"  CC_{key} = {env.get(f'CC_{key}')}")
    print(f"  AR_{key} = {env.get(f'AR_{key}')}")
    run(cmd, cwd=REPO, env=env)

    profile = "release" if release else "debug"
    so = REPO / "target" / rust_target / profile / "libearth_viewer_android.so"
    if not so.is_file():
        raise SystemExit(f"构建产物缺失：{so}")
    return so


def make_apk(sdk: Path, ndk: Path, so: Path, abi_dir: str, out: Path) -> Path:
    bt = find_build_tools(sdk)
    build = ANDROID_DIR / "build"
    build.mkdir(parents=True, exist_ok=True)
    platform = sdk / "platforms" / "android-34" / "android.jar"
    if not platform.is_file():
        raise SystemExit(f"缺少 {platform}（sdkmanager 'platforms;android-34'）")

    manifest = ANDROID_DIR / "app" / "src" / "main" / "AndroidManifest.xml"
    raw = build / "app-unsigned.apk"
    print("[1/4] aapt2 link")
    run(
        [
            str(bt / "aapt2.exe"),
            "link",
            "-o",
            str(raw),
            "-I",
            str(platform),
            "--manifest",
            str(manifest),
            "--min-sdk-version",
            "24",
            "--target-sdk-version",
            "34",
        ]
    )

    print("[2/4] 放入 .so 与 assets")
    with_so = build / "app-with-so.apk"
    assets = ANDROID_DIR / "app" / "src" / "main" / "assets"
    with zipfile.ZipFile(raw) as zin, zipfile.ZipFile(
        with_so, "w", zipfile.ZIP_DEFLATED
    ) as zout:
        for it in zin.infolist():
            zout.writestr(it, zin.read(it.filename))
        # assets 必须放在 `assets/` 前缀下——Android 的 AssetManager 只认
        # 这个路径。缺了影像，引擎会退化成程序化底图（绿色斑块），
        # 看起来「能渲染但不像地球」，极易被误判成贴图管线坏了。
        if assets.is_dir():
            for f in sorted(assets.rglob("*")):
                if f.is_file():
                    rel = f.relative_to(assets).as_posix()
                    zout.write(f, f"assets/{rel}")
                    print(f"    assets/{rel} ({f.stat().st_size} 字节)")
        # Android 12+ 要求 .so 不压缩或 extractNativeLibs=true。
        # 用 STORED 最稳，代价是 APK 变大（`.so` 本身是压缩过的 ELF）。
        zout.write(so, f"lib/{abi_dir}/{so.name}", compress_type=zipfile.ZIP_STORED)

    print("[3/4] zipalign -p 4")
    aligned = build / "app-aligned.apk"
    run([str(bt / "zipalign.exe"), "-f", "-p", "4", str(with_so), str(aligned)])

    print("[4/4] apksigner sign")
    ks = build / "debug.keystore"
    if not ks.is_file():
        jdk = find_jdk(sdk)
        keytool = (jdk / "bin" / "keytool.exe") if jdk else Path("keytool.exe")
        run(
            [
                str(keytool),
                "-genkeypair",
                "-keystore",
                str(ks),
                "-alias",
                "androiddebugkey",
                "-storepass",
                "android",
                "-keypass",
                "android",
                "-keyalg",
                "RSA",
                "-keysize",
                "2048",
                "-validity",
                "10000",
                "-dname",
                "CN=Android Debug,O=Android,C=US",
            ]
        )
    shutil.copy(aligned, out)
    env = dict(os.environ)
    if jdk := find_jdk(sdk):
        env["JAVA_HOME"] = str(jdk)
        env["PATH"] = f"{jdk / 'bin'}{os.pathsep}{env.get('PATH', '')}"
    run(
        [
            str(bt / "apksigner.bat"),
            "sign",
            "--ks",
            str(ks),
            "--ks-pass",
            "pass:android",
            "--key-pass",
            "pass:android",
            "--ks-key-alias",
            "androiddebugkey",
            str(out),
        ],
        env=env,
    )
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--abi", default="x86_64", choices=sorted(ABI_MAP))
    ap.add_argument("--debug", action="store_true", help="debug 构建（更快，体积大）")
    ap.add_argument("--install", action="store_true", help="装到已连接设备")
    ap.add_argument("--launch", action="store_true", help="安装后启动")
    args = ap.parse_args()

    sdk = find_sdk()
    ndk = find_ndk(sdk)
    rust_target, abi_dir = ABI_MAP[args.abi]
    print(f"SDK={sdk}\nNDK={ndk}\nABI={args.abi} → {rust_target}")

    so = build_so(ndk, rust_target, release=not args.debug)
    print(f"  .so: {so} ({so.stat().st_size / 1e6:.1f} MB)")

    out = ANDROID_DIR / "build" / "earth-rs.apk"
    make_apk(sdk, ndk, so, abi_dir, out)
    print(f"\nAPK: {out} ({out.stat().st_size / 1e6:.1f} MB)")

    if args.install or args.launch:
        adb = sdk / "platform-tools" / "adb.exe"
        run([str(adb), "install", "-r", str(out)])
        if args.launch:
            run(
                [
                    str(adb),
                    "shell",
                    "am",
                    "start",
                    "-n",
                    "rs.earth.android/android.app.NativeActivity",
                ]
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
