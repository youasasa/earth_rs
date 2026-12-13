#!/usr/bin/env python
"""窗口路径验收：真实交换链 vs 离屏渲染。

## 为什么需要这个

`verify_frames.py` / `verify_interact.py` 都是**离屏渲染**：自建一个
格式正确的纹理当渲染目标，再拷回 CPU。这证明不了真实窗口能画——真实
窗口走的是：

    surface.get_capabilities() → 挑格式/alpha_mode/color_space/usage
    → surface.configure()      → 交换链纹理
    → get_current_texture()    → 渲染 → present()

任何一步配错（格式没有 sRGB、alpha_mode 不存在、COPY_SRC 未申请），
症状都是**画面全黑且不报错**。离屏测试全部通过、真实窗口一片黑——
这是最典型的假绿灯。

## 判据

1. **真实交换链能读回画面**（不是全黑、不是全同色）
2. **与离屏渲染的同一场景画面接近**（结构一致：覆盖率、包围盒相近）
3. **颜色通道没有互换**（R/B 互换会让暖橙变蓝——`Bgra8` 处理错的典型症状）

## 用法

    python tools/verify_window.py
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXE = ROOT / "target" / "debug" / "cube-desktop.exe"
OUT = ROOT / "tests" / "window"

BG = (39, 48, 63)


def load(path: Path):
    from PIL import Image

    im = Image.open(path).convert("RGB")
    return im, im.load(), im.size


def stats(path: Path) -> dict:
    """算内容区的基本指标。"""
    _, px, (w, h) = load(path)

    def is_bg(c) -> bool:
        return abs(c[0] - BG[0]) + abs(c[1] - BG[1]) + abs(c[2] - BG[2]) < 20

    n = 0
    x0, y0, x1, y1 = w, h, -1, -1
    r_sum = b_sum = 0
    for y in range(0, h, 2):
        for x in range(0, w, 2):
            c = px[x, y]
            if is_bg(c):
                continue
            n += 1
            r_sum += c[0]
            b_sum += c[2]
            x0, y0 = min(x0, x), min(y0, y)
            x1, y1 = max(x1, x), max(y1, y)
    return {
        "coverage": n / ((w // 2) * (h // 2)) if n else 0.0,
        "bbox": (x0, y0, x1, y1) if n else (0, 0, 0, 0),
        "pixels": n,
        "mean_r": r_sum / n if n else 0,
        "mean_b": b_sum / n if n else 0,
        "size": (w, h),
    }


def mean_abs_diff(a: Path, b: Path) -> float:
    """两张同尺寸图逐像素的平均绝对差（0..255）。"""
    _, pa, (wa, ha) = load(a)
    _, pb, (wb, hb) = load(b)
    if (wa, ha) != (wb, hb):
        return 255.0
    total = 0
    n = 0
    for y in range(0, ha, 2):
        for x in range(0, wa, 2):
            ca, cb = pa[x, y], pb[x, y]
            total += abs(ca[0] - cb[0]) + abs(ca[1] - cb[1]) + abs(ca[2] - cb[2])
            n += 3
    return total / n if n else 255.0


def run_window(scene: str, out: Path) -> bool:
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()
    r = subprocess.run(
        [str(EXE), "--scene", scene, "--window-check", str(out)],
        capture_output=True,
        text=True,
        errors="replace",
        timeout=20,
    )
    ok = "已从交换链读回" in (r.stdout + r.stderr)
    if not ok:
        print(f"  真实窗口读回失败（exit={r.returncode}）")
        for line in (r.stdout + r.stderr).splitlines()[-6:]:
            print(f"    {line}")
    return ok


def run_offscreen(scene: str, out: Path) -> bool:
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()
    r = subprocess.run(
        [str(EXE), "--scene", scene, "--screenshot", str(out)],
        capture_output=True,
        text=True,
        errors="replace",
        timeout=20,
    )
    return out.exists() and r.returncode == 0


def main() -> int:
    problems: list[str] = []
    print("=== 窗口路径验收 ===")

    for scene in ("cube", "materials"):
        print(f"\n场景 {scene}：")
        wf = OUT / f"{scene}_window.png"
        of = OUT / f"{scene}_offscreen.png"

        if not run_window(scene, wf):
            problems.append(f"{scene}: 真实交换链读回失败")
            continue
        if not run_offscreen(scene, of):
            problems.append(f"{scene}: 离屏渲染失败")
            continue

        ws, os_ = stats(wf), stats(of)
        print(
            f"  窗口   覆盖率 {ws['coverage']:.2%}  内容 {ws['pixels']} px  "
            f"均值 R={ws['mean_r']:.0f} B={ws['mean_b']:.0f}  尺寸 {ws['size']}"
        )
        print(
            f"  离屏   覆盖率 {os_['coverage']:.2%}  内容 {os_['pixels']} px  "
            f"均值 R={os_['mean_r']:.0f} B={os_['mean_b']:.0f}  尺寸 {os_['size']}"
        )

        # **1. 窗口画面不能是空的。**
        if ws["pixels"] < 100:
            problems.append(
                f"{scene}: 真实窗口画面几乎是空的（{ws['pixels']} px）"
                f"——交换链配置可能失败"
            )
            continue

        # **2. 与离屏的结构应接近。**
        #
        # 窗口和离屏用**同一个 controller、同一个相机**，所以覆盖率
        # 应该很接近。差太多说明其中一条路径的相机/视口参数不一致。
        rel = abs(ws["coverage"] - os_["coverage"]) / max(os_["coverage"], 1e-9)
        if rel > 0.15:
            problems.append(
                f"{scene}: 窗口覆盖率 {ws['coverage']:.2%} 与离屏 "
                f"{os_['coverage']:.2%} 差 {rel:.0%}（应 <15%）"
                f"——两条路径的相机或视口可能不一致"
            )

        # **3. 颜色必须与离屏逐像素接近**（不只是「R>B」这种粗判）。
        #
        # # 为什么不能只比 R/B 大小
        #
        # 早先的判据是 `mean_R > mean_B`。这个判据**抓不住通道交换**：
        # 背景色 `(39,48,63)` 交换后是 `(63,48,39)`，R=63 仍大于 B=39，
        # 照样通过。实测我确实把通道多交换了一次，而判据毫无反应。
        #
        # 现在直接算两张图的**平均绝对差（MAE）**：窗口和离屏用同一个
        # controller、同一个相机、同一个场景，逐像素应该几乎一样
        # （允许 ±8 的抗锯齿/时序差异）。通道一乱，MAE 立刻上到几十。
        mae = mean_abs_diff(wf, of)
        print(f"  与离屏的平均绝对差 MAE = {mae:.2f}（应 < 8）")
        if mae > 8.0:
            problems.append(
                f"{scene}: 窗口与离屏的 MAE={mae:.1f}（应 <8）"
                f"——画面不一致，可能是通道顺序、gamma 或视口参数不同"
            )

    if problems:
        print("\n问题：")
        for p in problems:
            print(f"  x {p}")
        return 1
    print("\n全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
