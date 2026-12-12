#!/usr/bin/env python3
"""逐级缩放截图：从全球一路拉到街道，每一级都截一张。

# 为什么需要它

用户反馈「缩放到每一级都能看到绿方块，地图左右两边又是黑的」。这类
缺陷**只在特定缩放级别出现**——单张截图看不出来，必须逐级看。

「绿方块」通常是**没有影像的瓦片被填了占位色**（本项目占位色是绿色系），
「左右变黑」通常是**瓦片没覆盖到视野边缘**。

# 输出

`.workbuddy/shots/zoom/L{z}.png` 逐级截图，并打印每级的：
瓦片数、层级分布、覆盖率、以及画面里**绿色像素占比**（绿方块量化指标）。

# 用法

    python tools/zoom_ladder.py            # 默认 8 级
    python tools/zoom_ladder.py --steps 12
"""

from __future__ import annotations

import argparse
import asyncio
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
OUT = ROOT / ".workbuddy" / "shots" / "zoom"

# 从全球到街道级的一组距离（米）。等比递减，每级约 2.2 倍。
RANGES = [
    2.4e7,   # 全球
    1.1e7,   # 洲际
    5.0e6,   # 大区
    2.2e6,   # 国家
    1.0e6,   # 省
    4.5e5,   # 城市
    2.0e5,   # 城区
    9.0e4,   # 街区
    4.0e4,   # 近景
    1.8e4,   # 街道
]


def coverage(path: Path) -> tuple[float, float]:
    """返回 (非背景覆盖率, 纯黑占比)。

    # 为什么不再统计「绿块」

    试过两版判据，都不靠谱：

    1. 「偏绿」→ 把河北山区的真实植被报成缺陷（L05~L07 恒报 1.8~3.2%，
       而那些绿散布在整个画面 bbox，是真实地表）。
    2. 「大片颜色一致的色块」→ 深层层级的高清农田/水面本来就平坦，
       L08/L09 报 73%，完全失去区分度。

    结论：**从截图像素反推「是不是占位填充」是不可行的**。真正可靠的
    指标在引擎里：`incomplete_imagery_count()` —— 有多少张 Geographic
    瓦片因为缺 Mercator 片而必须填纯黑。那个数直接对应画面上的黑块。

    这里只做最基础的两件事：覆盖率，以及**真黑**（三通道都 < 10，
    即 `Mosaic::new` 的缺失填充色）占比。
    """
    from PIL import Image

    im = Image.open(path).convert("RGB")
    w, h = im.size
    px = im.load()
    total = nonbg = black = 0
    for y in range(0, h, 2):
        for x in range(0, w, 2):
            r, g, b = px[x, y]
            total += 1
            if r < 10 and g < 10 and b < 10:
                black += 1
            if r + g + b > 30:
                nonbg += 1
    return nonbg / total, black / total


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://localhost:8080")
    ap.add_argument("--steps", type=int, default=len(RANGES))
    ap.add_argument("--settle", type=float, default=14.0)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    browser = find_browser(None)
    port = free_port()
    ud = Path(tempfile.mkdtemp(prefix="zoom-"))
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
        # 固定俯视（pitch 90），排除倾斜带来的边缘效应。
        await cdp.call("Page.navigate", {
            "url": f"{args.base}/?view=116.39,39.91,0,90,{RANGES[0]}"
        })
        await asyncio.sleep(args.settle)

        for i, rng in enumerate(RANGES[: args.steps]):
            # 用 setView 精确跳级，避免滚轮累积误差。
            await cdp.eval_js(
                f"window.__earthSetView(116.39, 39.91, 0, 90, {rng})"
            )
            await asyncio.sleep(2.0)
            # 等瓦片下载收敛：轮询可见瓦片数连续两帧不变。
            prev = -1
            for _ in range(12):
                n = json.loads(
                    await cdp.eval_js(
                        "JSON.stringify((window.__earthTiles?window.__earthTiles():[]).length)"
                    )
                )
                if n == prev:
                    break
                prev = n
                await asyncio.sleep(2.0)

            tiles = json.loads(
                await cdp.eval_js(
                    "JSON.stringify(window.__earthTiles?window.__earthTiles():[])"
                )
            )
            levels: dict[int, int] = {}
            for t in tiles:
                levels[t[0]] = levels.get(t[0], 0) + 1

            png = OUT / f"z{i:02d}.png"
            shot = await cdp.call("Page.captureScreenshot", {"format": "png"})
            png.write_bytes(base64.b64decode(shot["data"]))
            cov, blk = coverage(png)
            # **权威判据**：引擎里仍不完整的瓦片数（每张都会在画面上留黑）。
            incomplete = int(
                json.loads(
                    await cdp.eval_js(
                        "JSON.stringify(window.__earthIncomplete? window.__earthIncomplete():-1)"
                    )
                )
            )
            rows.append((i, rng, len(tiles), levels, blk, cov, incomplete))
            print(
                f"L{i:02d} range={rng:9.0e}  瓦片 {len(tiles):4d}  "
                f"层级 {levels}  真黑 {blk*100:5.2f}%  覆盖 {cov*100:5.1f}%  "
                f"不完整 {incomplete}"
            )
    finally:
        proc.terminate()

    # 汇总：哪几级出现明显绿块 / 覆盖不足。
    print("\n[异常级别]")
    bad = False
    for i, rng, n, lv, blk, cov, inc in rows:
        issues = []
        if inc > 0:
            issues.append(f"缺影像瓦片 {inc} 张（画面有黑块）")
        if blk > 0.005:
            issues.append(f"真黑 {blk*100:.2f}%")
        if cov < 0.85:
            issues.append(f"覆盖仅 {cov*100:.1f}%")
        if n == 0:
            issues.append("无瓦片")
        if issues:
            bad = True
            print(f"  L{i:02d} range={rng:.1e}: " + "，".join(issues))
    if not bad:
        print("  未发现异常")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
