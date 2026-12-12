#!/usr/bin/env python3
"""准则 4 的双端对比：earth_rs Web ↔ Cesium，同一机位、同一瓦片源。

# 为什么必须有这个脚本

本项目声称「行为学 Cesium」，但「像不像」不能靠感觉。实际教训：
操作器、瓦片加载、边缘处理都曾自我感觉良好（导出函数测一遍就以为
对了），一和 Cesium 并排就发现全是错的——左键该是旋转不是平移、
LOD 停在 L2 导致满屏马赛克、边缘有黑缝。

所以每次改完渲染/交互，跑这个脚本，用**数字**回答「这次改对了没有」。

# 比什么

两类都对数据源差异不敏感：

1. **瓦片层级分布** —— 最直接的清晰度指标。
   Cesium 同机位用 13 个瓦片就能铺满清晰画面，因为它们是深层级；
   若我们的 13 个瓦片全是 L2，画面必然糊。差 3 级以上判失败。
2. **画面几何** —— 地球包围盒、非背景覆盖率、平均亮度。
   抓「没画出来 / 画歪了 / 整体变黑」。

纯度：两边都用高德 `style=6` 卫星瓦片，同一 lon/lat/pitch/range。

# 与 `compare_cesium_perf.py` 的区别

那个比的是「几何代价」（瓦片数/三角形数，跨语言公平）；
这个比的是「画面结果」（层级深度/覆盖率/亮度，判断对不对）。

# 已知差距（2026-12-12 实测，待修）

同一机位 `116.39,39.91,0,60,12000000`：

| 指标 | earth_rs | Cesium |
| --- | --- | --- |
| 瓦片数 | 13 | 13（但都是深层级） |
| 最深层级 | **L2** | 深层级（画面清晰） |
| 覆盖率 | 36.9% | 31.8% |
| 平均亮度 | 29.2 | 18.1 |

覆盖率与亮度接近，**层级是硬伤**：L2 瓦片跨 25000 km，画面必然糊。
根因是 `config.max_screen_space_error` 仍是 16（Cesium `Globe` 默认是 2）。
改成 2 后实测能到 L9、画面明显清晰，但会连带暴露图集/并发配套不足
（`earth-runtime` 的投递回路测试红），需要一起改。

# 用法

    python tools/compare_cesium_view.py --ours          # 只看 earth_rs
    python tools/compare_cesium_view.py --both          # 双端对比并判定
    python tools/compare_cesium_view.py --both \\
        --view 116.39,39.91,0,75,300000                 # 换机位
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from web_screenshot import Cdp, find_browser, free_port, wait_for_devtools  # noqa: E402

import websockets  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SHOTS = ROOT / ".workbuddy" / "shots"

# earth_rs 的瓦片清单：`web/index.html` 把 `visible_tiles_json()` 挂到 window。
OURS_TILES_JS = "JSON.stringify(window.__earthTiles ? window.__earthTiles() : [])"

# Cesium 侧：递归数 `globe._surface._tilesToRender` 里数据已就绪的瓦片。
# 内部字段名带下划线，压缩构建里可能改名——取不到时返回空数组而不是抛错，
# 由调用方按「Cesium 数据缺失」处理（只报告、不判定）。
CESIUM_TILES_JS = """
(() => {
  try {
    const s = window.__viewer.scene.globe._surface;
    const out = [];
    const walk = (t, d) => {
      if (!t || d > 30) return;
      // 用 `_level` 判定：Cesium 1.146 的 QuadtreeTile 没有 `dataUsed` 字段。
      if (t._level !== undefined) out.push([t._level, t._x, t._y]);
      for (const c of (t.children || [])) walk(c, d + 1);
    };
    for (const r of (s._tilesToRender || [])) walk(r, 0);
    return JSON.stringify(out);
  } catch (e) { return JSON.stringify([]); }
})()
"""


def analyze_png(path: Path) -> dict:
    """量画面几何：覆盖率、平均亮度、地球包围盒（归一化）。"""
    from PIL import Image

    im = Image.open(path).convert("RGB")
    w, h = im.size
    px = im.load()
    # 背景取众数：星空/边缘星点会让「角落取样」不可靠。
    hist: Counter = Counter()
    for y in range(0, h, 8):
        for x in range(0, w, 8):
            hist[px[x, y]] += 1
    bg = hist.most_common(1)[0][0]

    non_bg = 0
    total = 0
    luma = 0.0
    minx, miny, maxx, maxy = w, h, -1, -1
    for y in range(0, h, 2):
        for x in range(0, w, 2):
            r, g, b = px[x, y]
            total += 1
            luma += 0.299 * r + 0.587 * g + 0.114 * b
            if abs(r - bg[0]) + abs(g - bg[1]) + abs(b - bg[2]) > 24:
                non_bg += 1
                minx, maxx = min(minx, x), max(maxx, x)
                miny, maxy = min(miny, y), max(maxy, y)
    out: dict = {
        "size": [w, h],
        "non_bg_ratio": non_bg / total if total else 0.0,
        "mean_luma": luma / total if total else 0.0,
    }
    if maxx >= 0:
        out["bbox"] = [minx / w, miny / h, (maxx + 1) / w, (maxy + 1) / h]
    return out


async def probe(url: str, tiles_js: str, out_png: Path, settle: float) -> dict:
    browser = find_browser(None)
    port = free_port()
    ud = Path(tempfile.mkdtemp(prefix="cmp-"))
    proc = subprocess.Popen(
        [
            str(browser), "--headless=new", "--enable-unsafe-webgpu",
            "--disable-gpu-sandbox", f"--remote-debugging-port={port}",
            f"--user-data-dir={ud}", "--window-size=1200,800", "about:blank",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    raw = "[]"
    try:
        ws = await websockets.connect(wait_for_devtools(port), max_size=64 * 1024 * 1024)
        cdp = Cdp(ws)
        await cdp.call("Page.enable")
        await cdp.call("Page.navigate", {"url": url})
        await asyncio.sleep(settle)
        raw = await cdp.eval_js(tiles_js)
        shot = await cdp.call("Page.captureScreenshot", {"format": "png"})
        out_png.parent.mkdir(parents=True, exist_ok=True)
        out_png.write_bytes(base64.b64decode(shot["data"]))
    finally:
        proc.terminate()
    try:
        tiles = json.loads(raw)
    except Exception:
        tiles = []
    return {
        "tiles": tiles,
        "levels": dict(sorted(Counter(t[0] for t in tiles).items())),
        "geom": analyze_png(out_png),
        "png": str(out_png),
    }


def report(name: str, r: dict) -> None:
    lv = r["levels"]
    deep = max(lv) if lv else 0
    g = r["geom"]
    print(f"[{name}]")
    print(f"  瓦片 {len(r['tiles'])} 个 | 层级分布 {lv} | 最深 L{deep}")
    print(
        f"  覆盖率 {g['non_bg_ratio'] * 100:.1f}% | 平均亮度 {g['mean_luma']:.1f}"
        f" | 包围盒 {g.get('bbox')}"
    )
    print(f"  截图 {r['png']}")


def judge(ours: dict, cesium: dict) -> int:
    fails: list[str] = []
    ours_deep = max(ours["levels"]) if ours["levels"] else 0
    ces_deep = max(cesium["levels"]) if cesium["levels"] else 0

    # 1) 层级深度：差 3 级以上，地面就会糊成马赛克。
    if ces_deep and ours_deep + 3 < ces_deep:
        fails.append(
            f"最深层级 L{ours_deep} 比 Cesium 的 L{ces_deep} 浅 {ces_deep - ours_deep} 级"
            " —— LOD 偏浅，画面会糊"
        )

    # 2) 覆盖率：差 10 个百分点以上，说明几何或相机对不上。
    d = abs(ours["geom"]["non_bg_ratio"] - cesium["geom"]["non_bg_ratio"])
    if d > 0.10:
        fails.append(
            f"非背景覆盖率差 {d * 100:.1f} 个百分点"
            f"（ours {ours['geom']['non_bg_ratio'] * 100:.1f}% / "
            f"cesium {cesium['geom']['non_bg_ratio'] * 100:.1f}%）"
        )

    # 3) 亮度：抓「整体变黑 / 双重 gamma」这类渲染失效。
    dl = abs(ours["geom"]["mean_luma"] - cesium["geom"]["mean_luma"])
    if dl > 12.0:
        fails.append(
            f"平均亮度差 {dl:.1f}"
            f"（ours {ours['geom']['mean_luma']:.1f} / "
            f"cesium {cesium['geom']['mean_luma']:.1f}）"
        )

    if fails:
        print("\n✗ 与 Cesium 的差异超出容差：", file=sys.stderr)
        for f in fails:
            print(f"  - {f}", file=sys.stderr)
        return len(fails)
    print("\n✓ 与 Cesium 的结构指标一致")
    return 0


async def run(args: argparse.Namespace) -> int:
    lon, lat, _heading, pitch, rng = args.view.split(",")
    tag = args.view.replace(",", "_")
    ours_url = (
        f"{args.base}/?view={args.view}" + (f"&{args.extra}" if args.extra else "")
    )
    cesium_url = (
        f"{args.base}/cesium_ref.html?lon={lon}&lat={lat}&pitch={pitch}&range={rng}"
    )

    ours = await probe(ours_url, OURS_TILES_JS, SHOTS / f"cmp_ours_{tag}.png", args.settle)
    report("earth_rs", ours)
    if not args.both:
        return 0

    cesium = await probe(
        cesium_url, CESIUM_TILES_JS, SHOTS / f"cmp_cesium_{tag}.png", args.settle
    )
    report("Cesium", cesium)
    if not cesium["tiles"]:
        print(
            "\n⚠ 取不到 Cesium 的瓦片清单（内部字段可能改名），只报告不判定",
            file=sys.stderr,
        )
        return 0
    return judge(ours, cesium)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://localhost:8080")
    ap.add_argument(
        "--view", default="116.39,39.91,0,60,12000000", help="lon,lat,heading,pitch,range"
    )
    ap.add_argument("--extra", default="", help="额外 query 参数，如 stars=1")
    ap.add_argument("--settle", type=float, default=20.0)
    ap.add_argument("--ours", action="store_true", help="只跑 earth_rs")
    ap.add_argument("--both", action="store_true", help="双端对比并判定")
    args = ap.parse_args()
    return asyncio.run(run(args))


if __name__ == "__main__":
    sys.exit(main())
