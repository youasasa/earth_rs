#!/usr/bin/env python
"""交互链路验收：程序化鼠标事件 → 相机状态 → 画面。

## 为什么单独一个脚本

`verify_frames.py` 验证的是「渲染结果对吗」，它用 `--orbit` 直接改
`CameraController`，**完全绕过了事件处理**。而用户真正操作走的是：

    WindowEvent → on_mouse_button_kind / on_cursor_moved / on_wheel
                → controller.rotate / pan / zoom
                → 画面

这条链路里任何一环写错（按钮映射反了、增量符号错了、归一化用错视口），
渲染测试都发现不了。

## 判据（每一条都有明确的物理含义）

| 步骤 | 检查 | 依据 |
| --- | --- | --- |
| 拖拽旋转 | heading 变化 > 0.3 rad，**距离不变**（误差 <0.5%）| 球面轨道旋转 |
| 继续拖 | heading **同方向**继续变 | 不能来回抖 |
| 右键平移 | heading / pitch **不变**（误差 <0.01）| 平移只移动中心 |
| 滚轮拉近 | 距离变小，3 格约 1.3~1.6 倍 | Google Earth 手感 |
| 滚轮拉远 | 距离变大 | 同上 |
| 拖到极限 | pitch 钳制在 ±MAX_PITCH，**无 NaN** | 防万向锁 |

## 用法

    python tools/verify_interact.py
"""

from __future__ import annotations

import math
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXE = ROOT / "target" / "debug" / "cube-desktop.exe"
OUT_DIR = ROOT / "tests" / "interact"

# 与 `earth_rs::controller` 的 `MAX_PITCH` 一致。
MAX_PITCH = math.pi / 2 - 0.0087266

# 解析 `[interact] 01 01_drag_orbit eye=(x,y,z) dist=d heading=h pitch=p`
LINE_RE = re.compile(
    r"\[interact\]\s+(\d+)\s+(\S+)\s+"
    r"eye=\(([-\d.]+),([-\d.]+),([-\d.]+)\)\s+"
    r"dist=([-\d.]+)\s+heading=([-\d.]+)\s+pitch=([-\d.]+)"
)


def run(scene: str = "cube") -> list[dict]:
    """跑一次交互脚本，解析出每一步的状态。"""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for f in OUT_DIR.glob("*.png"):
        f.unlink()
    prefix = str(OUT_DIR / "s")
    r = subprocess.run(
        [str(EXE), "--scene", scene, "--interact", prefix],
        capture_output=True,
        text=True,
        errors="replace",
    )
    steps: list[dict] = []
    for line in r.stdout.splitlines() + r.stderr.splitlines():
        m = LINE_RE.search(line)
        if not m:
            continue
        steps.append(
            {
                "step": int(m.group(1)),
                "label": m.group(2),
                "eye": (float(m.group(3)), float(m.group(4)), float(m.group(5))),
                "dist": float(m.group(6)),
                "heading": float(m.group(7)),
                "pitch": float(m.group(8)),
            }
        )
    return steps


def check(steps: list[dict]) -> list[str]:
    """逐条判据检查，返回问题列表。"""
    problems: list[str] = []
    by_step = {s["step"]: s for s in steps}

    if len(steps) < 7:
        return [f"只拿到 {len(steps)} 步，应有 7 步（交互脚本没跑完整？）"]

    init = by_step[0]
    orbit1 = by_step[1]
    orbit2 = by_step[2]
    pan = by_step[3]
    zin = by_step[4]
    zout = by_step[5]
    clamp = by_step[6]

    # **所有状态必须是有限数**（NaN / Inf 会让画面直接消失）。
    for s in steps:
        for k in ("dist", "heading", "pitch"):
            if not math.isfinite(s[k]):
                problems.append(f"步骤 {s['step']} 的 {k} 不是有限数：{s[k]}")
        for v in s["eye"]:
            if not math.isfinite(v):
                problems.append(f"步骤 {s['step']} 的 eye 含非有限值：{s['eye']}")

    # **拖拽旋转**：heading 明显变化，距离不变。
    d_heading = abs(orbit1["heading"] - init["heading"])
    if d_heading < 0.3:
        problems.append(
            f"拖 200 px 后 heading 只变了 {d_heading:.3f} rad（应 > 0.3）"
            f"——拖不动或归一化算错"
        )
    if d_heading > 3.5:
        problems.append(
            f"拖 200 px 后 heading 变了 {d_heading:.2f} rad（> π，过度）"
            f"——灵敏度太高"
        )
    if init["dist"] > 0:
        rel = abs(orbit1["dist"] - init["dist"]) / init["dist"]
        if rel > 0.005:
            problems.append(
                f"旋转时距离变了 {rel:.2%}（应 <0.5%）——轨道旋转不该改距离"
            )

    # **继续拖**：heading 沿同一方向继续变（不能回弹）。
    d2 = orbit2["heading"] - orbit1["heading"]
    d1 = orbit1["heading"] - init["heading"]
    if d1 * d2 <= 0:
        problems.append(
            f"继续拖拽时 heading 方向反了（第一次 {d1:+.3f}，第二次 {d2:+.3f}）"
        )

    # **右键平移**：朝向不变，距离几乎不变。
    if abs(pan["heading"] - orbit2["heading"]) > 0.01:
        problems.append(
            f"平移改变了 heading（{orbit2['heading']:.4f} -> {pan['heading']:.4f}）"
            f"——右键应该只移动中心，不转视角"
        )
    if abs(pan["pitch"] - orbit2["pitch"]) > 0.01:
        problems.append(
            f"平移改变了 pitch（{orbit2['pitch']:.4f} -> {pan['pitch']:.4f}）"
        )
    if abs(pan["dist"] - orbit2["dist"]) / orbit2["dist"] > 0.02:
        problems.append(
            f"平移让距离变了 {pan['dist'] / orbit2['dist'] - 1:.2%}"
            f"（应 <2%）——平移不该缩放"
        )

    # **滚轮拉近**：3 格，距离应缩小到约 1/1.35² ~ 1/1.35³。
    ratio_in = pan["dist"] / zin["dist"]
    if not (1.2 < ratio_in < 1.9):
        problems.append(
            f"上滚 3 格后距离比 {ratio_in:.2f}（应在 1.2~1.9）"
            f"——缩放步长不合理（Google Earth 约 5~6 格翻倍）"
        )

    # **滚轮拉远**：6 格，距离应变大。
    ratio_out = zout["dist"] / zin["dist"]
    if ratio_out < 1.5:
        problems.append(
            f"下滚 6 格后距离只变大 {ratio_out:.2f} 倍（应 >1.5）——拉不远"
        )

    # **俯仰钳制**：pitch 不超过 MAX_PITCH，且在边界附近。
    if abs(clamp["pitch"]) > MAX_PITCH + 1e-6:
        problems.append(
            f"pitch={clamp['pitch']:.6f} 超出 MAX_PITCH={MAX_PITCH:.6f}"
            f"——万向锁会让画面翻转/消失"
        )
    if abs(clamp["pitch"]) < MAX_PITCH * 0.9:
        problems.append(
            f"拖 800 px 后 pitch={clamp['pitch']:.4f}，没到钳制边界"
            f"（{MAX_PITCH:.4f}）——可能垂直拖拽没生效"
        )

    # **画面不能空**（每步都要有内容）。
    pngs = sorted(OUT_DIR.glob("s_*.png"))
    if len(pngs) != len(steps):
        problems.append(f"截图数 {len(pngs)} 与步骤数 {len(steps)} 不符")
    for p in pngs:
        if p.stat().st_size < 2000:
            problems.append(f"{p.name} 文件过小（{p.stat().st_size}B），可能是空画面")

    return problems


def main() -> int:
    print("=== 交互链路验收 ===")
    steps = run("cube")
    for s in steps:
        print(
            f"  {s['step']:02d} {s['label']:18} "
            f"eye=({s['eye'][0]:6.2f},{s['eye'][1]:6.2f},{s['eye'][2]:6.2f}) "
            f"dist={s['dist']:6.3f} heading={s['heading']:+.3f} pitch={s['pitch']:+.3f}"
        )

    problems = check(steps)
    if problems:
        print("\n问题：")
        for p in problems:
            print(f"  x {p}")
        return 1
    print(f"\n全部通过（{len(steps)} 步）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
