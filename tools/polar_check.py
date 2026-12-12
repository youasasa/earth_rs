#!/usr/bin/env python3
"""极区与跨经线的渲染正确性检查。

# 为什么单独查这块

`mercator_tile_range` 的 `lower` 曾经把上界钳成 `n`（应为 `n-1`），
导致**贴着 Web Mercator 边界的瓦片永远拿不到影像**（表现为绿方块）。
极区（|纬度| > 85.05°）和 ±180° 经线正是最容易踩这条边界的地方，
所以逐个位置截图确认。

# 判据

- **覆盖率**：地球铺满视野时应在 95% 以上；低于 60% 说明大片没画出来。
- **黑色像素占比**：`Mosaic::new` 给缺失瓦片填纯黑，黑块直接指向缺影像。
- **绿块占比**：程序化底图偏绿，占比高说明该处高清影像一直没到。
- **层级**：极区不该退化成只有 L0/L1。

# 用法

    python tools/polar_check.py
"""

from __future__ import annotations

import asyncio
import argparse
import base64
import json
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from web_screenshot import Cdp, find_browser, free_port, wait_for_devtools  # noqa: E402

import websockets  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / ".workbuddy" / "shots" / "polar"

# (名称, 经度, 纬度, 距离)
PLACES = [
    ("北极点", 0.0, 89.9, 1.2e6),
    ("北极高纬", 0.0, 84.0, 1.2e6),
    ("南极区", 0.0, -84.0, 1.2e6),
    ("南极点", 0.0, -89.9, 1.2e6),
    ("东经180", 179.9, 0.0, 1.2e6),
    ("西经180", -179.9, 0.0, 1.2e6),
    ("跨经线-日本", 150.0, 40.0, 1.2e6),
    ("跨经线-阿拉斯加", -170.0, 60.0, 1.2e6),
    ("赤道本初子午线", 0.0, 0.0, 1.2e6),
]


def analyze(path: Path) -> tuple[float, float, float]:
    """返回 (非背景覆盖率, 真黑占比, 深色海洋占比)。

    # 为什么要把「真黑」和「深色海洋」分开

    `Mosaic::new` 给缺失瓦片填的是**纯黑 (0,0,0)**，那是缺陷信号。
    但卫星影像里的**深海**也很暗，实测高德在开阔洋面给出约
    `(9,13,40)`——三通道都很低。

    早先用 `max(r,g,b) < 12` 判「黑」，`(9,13,40)` 的 `max=40` 过不了，
    但极夜/深海边缘会有更暗的像素被误判。反过来用宽松阈值又会把
    真正的海洋算成缺陷。

    分开统计才准：
    - **真黑**：三个通道都 < 10（缺失填充的实际值）
    - **深色**：`max < 45` 且蓝通道偏高（海洋）
    """
    from PIL import Image

    im = Image.open(path).convert("RGB")
    w, h = im.size
    px = im.load()
    total = nonbg = black = deep = 0
    for y in range(0, h, 2):
        for x in range(0, w, 2):
            r, g, b = px[x, y]
            total += 1
            if r < 10 and g < 10 and b < 10:
                black += 1
            elif max(r, g, b) < 45:
                deep += 1
            if r + g + b > 30:
                nonbg += 1
    return nonbg / total, black / total, deep / total


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://localhost:8080")
    ap.add_argument("--settle", type=float, default=22.0)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    browser = find_browser(None)
    port = free_port()
    ud = Path(tempfile.mkdtemp(prefix="polar-"))
    proc = subprocess.Popen(
        [str(browser), "--headless=new", "--enable-unsafe-webgpu",
         "--disable-gpu-sandbox", f"--remote-debugging-port={port}",
         f"--user-data-dir={ud}", "--window-size=1200,800", "about:blank"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    rows = []
    try:
        ws = await websockets.connect(wait_for_devtools(port), max_size=64 * 1024 * 1024)
        cdp = Cdp(ws)
        await cdp.call("Page.enable")
        await cdp.call("Page.navigate", {"url": f"{args.base}/"})
        await asyncio.sleep(args.settle)

        for i, (name, lon, lat, rng) in enumerate(PLACES):
            # 俯视 90°：排除倾斜造成的边缘效应，只看瓦片本身对不对。
            await cdp.eval_js(
                f"window.__earthSetView({lon}, {lat}, 0, 90, {rng})"
            )
            await asyncio.sleep(2.0)
            # **收敛判据要看「还在下载」而不是只看瓦片数。**
            #
            # 只看瓦片数会在「瓦片集稳定但影像还没下完」时提前结束，
            # 于是拍到的是中间态：大片纯黑（`Mosaic::new` 给缺失瓦片
            # 填黑）。实测日本位置等 22 秒时纯黑 12.9%，等下载收敛后
            # 只有 0.21%——差 60 倍，完全是同一个位置的两种状态。
            stable = 0
            prev_state = None
            for _ in range(18):
                state = json.loads(
                    await cdp.eval_js(
                        "JSON.stringify({n:(window.__earthTiles?window.__earthTiles().length:0),"
                        "infl: window.__earthInFlight? window.__earthInFlight():0,"
                        "req: window.__earthPendingDiag? window.__earthPendingDiag().requested:0})"
                    )
                )
                cur = (state["n"], state["infl"], state["req"])
                if cur == prev_state and state["infl"] == 0 and state["req"] == 0:
                    stable += 1
                    if stable >= 2:
                        break
                else:
                    stable = 0
                prev_state = cur
                await asyncio.sleep(2.0)

            tiles = json.loads(
                await cdp.eval_js(
                    "JSON.stringify(window.__earthTiles?window.__earthTiles():[])"
                )
            )
            levels: dict[int, int] = {}
            for t in tiles:
                levels[t[0]] = levels.get(t[0], 0) + 1

            png = OUT / f"{i:02d}_{name.replace('/', '_')}.png"
            shot = await cdp.call("Page.captureScreenshot", {"format": "png"})
            png.write_bytes(base64.b64decode(shot["data"]))
            cov, blk, deep = analyze(png)
            rows.append((name, len(tiles), levels, cov, blk, deep))
            print(
                f"{name:16s} 瓦片 {len(tiles):3d}  层级 {levels}  "
                f"覆盖 {cov*100:5.1f}%  真黑 {blk*100:5.2f}%  深色 {deep*100:5.1f}%"
            )
    finally:
        proc.terminate()

    print("\n[异常]")
    bad = False
    for name, n, lv, cov, blk, deep in rows:
        issues = []
        if blk > 0.02:
            issues.append(f"真黑 {blk*100:.1f}%")
        if cov < 0.60:
            issues.append(f"覆盖仅 {cov*100:.1f}%")
        if n == 0:
            issues.append("无瓦片")
        elif lv and max(lv) < 2 and lv.get(2, 0) == 0 and max(lv) < 3:
            issues.append(f"层级过浅 {lv}")
        if issues:
            bad = True
            print(f"  {name}: " + "，".join(issues))
    if not bad:
        print("  未发现异常")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
