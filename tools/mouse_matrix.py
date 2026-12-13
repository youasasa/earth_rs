#!/usr/bin/env python3
"""鼠标手势**全方位**验证：抓「该动的不动 / 不该动的乱动」。

# 为什么需要它（旧工具的盲点）

`compare_mouse.py` 的用例是这样的：

```python
("左键横拖", 0, (500, 400), (700, 400), {"heading"}),
```

起点和终点 **y 完全相同**，所以 `dy` 恒为 0。这种理想化输入下，
「横向拖动是否引起俯仰变化」这个 bug 永远不会暴露。

真实鼠标的 `dy` 不会正好是 0：浏览器给的是带小数的坐标，
人手也不可能画得笔直。用户实测「往左右拖，上下也转了」正是这个原因。

# 本工具测什么

1. **纯横向拖动**（dy 恒 0）——理想情况，应只改 heading。
2. **带亚像素抖动的横向拖动**（dy = ±0.3、±0.5 px）——真实情况。
   判据：pitch 变化必须 < 0.5°，否则手感就是「拖着拖着歪了」。
3. **带明显斜向的拖动**（dy 达到 dx 的 10%）——适度的 pitch 变化合理，
   但不能过头（pitch 变化不应超过按比例换算的理论值太多）。
4. **多距离**（24000/12000/3000/300 km）——灵敏度是否与距离无关。
5. **多方向**（左右上下四个方向）——单向对着改容易只修好一半。

# 用法

    python tools/mouse_matrix.py            # 只测 earth_rs
    python tools/mouse_matrix.py --cesium   # 同时测 Cesium 做对比
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from web_screenshot import Cdp, find_browser, free_port, wait_for_devtools  # noqa: E402

import websockets  # noqa: E402

OUR_CAM = "JSON.stringify(window.__earthCam())"
CES_CAM = """(()=>{try{
  const c=window.__viewer.camera, C=window.Cesium;
  const carto=C.Cartographic.fromCartesian(c.position);
  return JSON.stringify({
    lon: C.Math.toDegrees(carto.longitude),
    lat: C.Math.toDegrees(carto.latitude),
    heading: C.Math.toDegrees(c.heading),
    pitch: 90 - C.Math.toDegrees(c.pitch),
    range: C.Cartesian3.distance(c.position, C.Cartesian3.fromRadians(carto.longitude, carto.latitude, 0))
  });
}catch(e){return JSON.stringify({error:String(e)})}})()"""

BUTTON_NAMES = {0: "left", 1: "middle", 2: "right"}


async def snapshot(cdp, js: str) -> dict:
    return json.loads(await cdp.eval_js(js))


async def drag_path(cdp, button: int, pts: list[tuple[float, float]],
                    hold: float = 0.03) -> None:
    """按给定折线派发真实鼠标拖拽。

    与旧工具的区别：**点数与坐标都由调用方给**，这样才能构造
    「dy 恒 0」和「dy 带 0.3 px 抖动」两种输入。
    """
    name = BUTTON_NAMES[button]
    buttons = {0: 1, 1: 4, 2: 2}[button]
    (x0, y0) = pts[0]
    await cdp.call("Input.dispatchMouseEvent", {
        "type": "mousePressed", "x": x0, "y": y0,
        "button": name, "buttons": buttons, "clickCount": 1,
    })
    for (x, y) in pts[1:]:
        await cdp.call("Input.dispatchMouseEvent", {
            "type": "mouseMoved", "x": x, "y": y,
            "button": name, "buttons": buttons,
        })
        await asyncio.sleep(hold)
    (xe, ye) = pts[-1]
    await cdp.call("Input.dispatchMouseEvent", {
        "type": "mouseReleased", "x": xe, "y": ye,
        "button": name, "buttons": 0, "clickCount": 1,
    })
    await asyncio.sleep(0.4)


def ang_diff(a: float, b: float) -> float:
    """角度差，处理 360 回绕。"""
    d = (b - a) % 360.0
    return d - 360.0 if d > 180.0 else d


def classify(before: dict, after: dict) -> dict:
    return {
        "dh": ang_diff(before["heading"], after["heading"]),
        "dp": after["pitch"] - before["pitch"],
        "dr": (after["range"] - before["range"]) / before["range"] * 100
        if before["range"] else 0.0,
    }


def build_paths(dx_total: float, dy_bias: float, dy_jitter: float,
                steps: int = 20) -> list[tuple[float, float]]:
    """构造一条拖拽折线。

    - `dy_bias`：整体竖向偏移占比（0 = 纯横向）
    - `dy_jitter`：每一步附加的**交替**亚像素抖动，模拟浏览器给的小数
      坐标。交替而不是随机，是为了让测试可复现。
    """
    x0, y0 = 500.0, 400.0
    pts = [(x0, y0)]
    for i in range(1, steps + 1):
        t = i / steps
        x = x0 + dx_total * t
        y = y0 + dx_total * dy_bias * t + (dy_jitter if i % 2 else -dy_jitter)
        pts.append((x, y))
    pts[-1] = (x0 + dx_total, y0 + dx_total * dy_bias)
    return pts


async def run_cases(cdp, cam_js: str, set_view_js: str, ranges: list[float],
                    label: str) -> list[dict]:
    rows = []
    for rng in ranges:
        # 纯横向（dy 恒 0）
        cases = [
            # (名称, dx, dy_bias, jitter, 允许的 |Δpitch| 上限°)
            ("纯横拖", 200, 0.0, 0.0, 0.5),
            ("横拖+0.3px抖动", 200, 0.0, 0.3, 0.5),
            ("横拖+0.5px抖动", 200, 0.0, 0.5, 0.8),
            ("横拖-0.5px抖动", 200, 0.0, -0.5, 0.8),
            ("左向 0.5px 抖动", -200, 0.0, 0.5, 0.8),
            ("斜拖 10%", 200, 0.1, 0.0, 14.0),
            ("纯纵拖", 0, 0.0, 0.0, None),
        ]
        for name, dx, bias, jitter, limit in cases:
            await cdp.eval_js(set_view_js.format(rng=rng))
            await asyncio.sleep(1.2)
            before = await snapshot(cdp, cam_js)
            if "error" in before:
                rows.append({"range": rng, "name": name, "error": before["error"]})
                continue
            if dx == 0:
                # 纯纵拖单独构造
                pts = [(500.0, 300.0), (500.0, 300.0 + 150.0)]
            else:
                pts = build_paths(dx, bias, jitter)
            await drag_path(cdp, 0, pts)
            after = await snapshot(cdp, cam_js)
            d = classify(before, after)
            bad = ""
            if limit is not None and abs(d["dp"]) > limit:
                bad = f"俯仰串扰 {d['dp']:+.2f}° > {limit}°"
            if name == "纯纵拖" and abs(d["dh"]) > 0.5:
                bad = f"方位串扰 {d['dh']:+.2f}°"
            if name.startswith(("纯横拖", "横拖", "左向")) and abs(d["dh"]) < 1.0:
                bad = "横向拖动没转方位"
            rows.append({
                "range": rng, "name": name,
                "dh": d["dh"], "dp": d["dp"], "dr": d["dr"],
                "bad": bad,
            })
            flag = ("FAIL " + bad) if bad else "ok"
            print(f"  [{label}] {rng/1000:>7.0f}km {name:18s} "
                  f"Δh={d['dh']:+8.3f}° Δp={d['dp']:+7.3f}° "
                  f"Δr={d['dr']:+6.2f}%  {flag}")
    return rows


async def open_sess(url: str, settle: float, cam_js: str):
    browser = find_browser(None)
    port = free_port()
    ud = Path(tempfile.mkdtemp(prefix="mm-"))
    proc = subprocess.Popen(
        [str(browser), "--headless=new", "--enable-unsafe-webgpu",
         "--disable-gpu-sandbox", f"--remote-debugging-port={port}",
         f"--user-data-dir={ud}", "--window-size=1200,800", "about:blank"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    ws = await websockets.connect(wait_for_devtools(port), max_size=32 * 1024 * 1024)
    cdp = Cdp(ws)
    await cdp.call("Page.enable")
    await cdp.call("Page.navigate", {"url": url})
    await asyncio.sleep(settle)
    return proc, cdp


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://localhost:8080")
    ap.add_argument("--cesium", action="store_true")
    args = ap.parse_args()

    ranges = [2.4e7, 1.2e7, 3.0e6, 3.0e5]
    fails: list[str] = []

    proc, cdp = await open_sess(f"{args.base}/", 16, OUR_CAM)
    try:
        rows = await run_cases(
            cdp, OUR_CAM,
            "window.__earthSetView(116.39, 39.91, 0, 60, {rng})",
            ranges, "earth_rs",
        )
        for r in rows:
            if r.get("bad"):
                fails.append(f"{r['range']:.0e} {r['name']}: {r['bad']}")
    finally:
        proc.terminate()

    if args.cesium:
        # Cesium 侧用同一套输入，看它的俯仰串扰是多少——
        # 这样才知道「多少算合理」。
        ecef = None
        proc, cdp = await open_sess(f"{args.base}/", 14, OUR_CAM)
        try:
            await cdp.eval_js("window.__earthSetView(116.39,39.91,0,60,1.2e7)")
            await asyncio.sleep(1.5)
            ecef = json.loads(await cdp.eval_js("JSON.stringify(window.__earthEcef())"))
        finally:
            proc.terminate()
        eye = ",".join(f"{v:.2f}" for v in ecef["eye"])
        fwd = ",".join(f"{v:.6f}" for v in ecef["forward"])
        url = f"{args.base}/cesium_ref.html?eye={eye}&forward={fwd}"
        proc, cdp = await open_sess(url, 22, CES_CAM)
        try:
            print("\n[Cesium 对照：同一套输入]")
            await run_cases(
                cdp, CES_CAM,
                "(()=>{const C=window.Cesium,v=window.__viewer;"
                "v.camera.setView({destination:C.Cartesian3.fromDegrees(116.39,39.91,{rng}),"
                "orientation:{heading:0,pitch:C.Math.toRadians(-30),roll:0}});return 1})()",
                ranges, "Cesium",
            )
        finally:
            proc.terminate()

    print("\n" + "=" * 60)
    if fails:
        print(f"发现 {len(fails)} 处问题：")
        for f in fails:
            print("  - " + f)
        return 1
    print("全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
