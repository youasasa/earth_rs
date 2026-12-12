"""用实测法标定 Cesium 的 pitch 与 range，使其画面与 earth_rs 一致。

# 为什么用实测而不是读文档

Cesium 的 `setView` / `lookAt` 在 pitch 语义上有历史包袱（`camera.pitch`
是「视线与局部水平面夹角，-90° 为正下方」，而 `HeadingPitchRange.pitch`
的符号约定与之相关但经过多次重写）。压缩后的 `Cesium.js` 里这两个
函数互相调用，靠读代码推断容易错。

实测更可靠：直接改变量、截图、量地球包围盒，找到与 earth_rs 匹配的
(pitch, range)。

# 输出

打印每个候选值下的地球包围盒（归一化），人工或用脚本挑最接近的。
"""

import asyncio
import json
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from web_screenshot import Cdp, find_browser, free_port, wait_for_devtools  # noqa: E402

import websockets  # noqa: E402


async def shoot(cdp, pitch_deg: float, range_m: float) -> dict:
    # 与 `web/cesium_ref.html` 同一套算法：ENU 偏移 → ECEF → setView。
    # `pitch_deg` 这里就是 Cesium 的 camera.pitch（负值向下）。
    js = f"""
    (() => {{
      const v = window.__viewer;
      const C = window.Cesium;
      const target = C.Cartesian3.fromDegrees(116.39, 39.91, 0);
      const enu = C.Transforms.eastNorthUpToFixedFrame(target);
      // 由 cesiumPitch 反推 earth_rs 的高度角：earth = -cesiumPitch。
      const earthPitch = C.Math.toRadians(-({pitch_deg}));
      const off = new C.Cartesian3(
        0,
        -{range_m} * Math.cos(earthPitch),
        {range_m} * Math.sin(earthPitch)
      );
      const eye = C.Matrix4.multiplyByPoint(enu, off, new C.Cartesian3());
      v.camera.setView({{
        destination: eye,
        orientation: {{ heading: 0, pitch: C.Math.toRadians({pitch_deg}), roll: 0 }},
      }});
      return JSON.stringify({{
        pitch: C.Math.toDegrees(v.camera.pitch),
        height: v.camera.positionCartographic.height,
        range: C.Cartesian3.distance(eye, target),
      }});
    }})()
    """
    r = await cdp.eval_js(js)
    await asyncio.sleep(2.5)
    return json.loads(r)


async def measure(cdp) -> dict:
    """在地球上量包围盒（用 Cesium 的 canvas 像素）。"""
    js = """
    (() => {
      const c = window.__viewer.scene.canvas;
      const g = c.getContext('webgl2') || c.getContext('webgl');
      const w = c.width, h = c.height;
      const px = new Uint8Array(w * h * 4);
      g.readPixels(0, 0, w, h, g.RGBA, g.UNSIGNED_BYTE, px);
      let minx = w, maxx = -1, miny = h, maxy = -1, n = 0;
      // readPixels 是上下翻转的（GL 原点在左下），y 要翻回来。
      for (let y = 0; y < h; y++) {
        for (let x = 0; x < w; x++) {
          const i = (y * w + x) * 4;
          const s = px[i] + px[i+1] + px[i+2];
          if (s > 60) {
            n++;
            if (x < minx) minx = x;
            if (x > maxx) maxx = x;
            const yy = h - 1 - y;
            if (yy < miny) miny = yy;
            if (yy > maxy) maxy = yy;
          }
        }
      }
      return JSON.stringify({
        w, h, ratio: n / (w * h),
        bbox: maxx < 0 ? null : [minx/w, miny/h, (maxx+1)/w, (maxy+1)/h],
      });
    })()
    """
    return json.loads(await cdp.eval_js(js))


async def main() -> int:
    browser = find_browser(None)
    port = free_port()
    ud = Path(tempfile.mkdtemp(prefix="cesium-cal-"))
    proc = subprocess.Popen(
        [
            str(browser), "--headless=new", "--enable-unsafe-webgpu",
            "--disable-gpu-sandbox", f"--remote-debugging-port={port}",
            f"--user-data-dir={ud}", "--window-size=1200,800", "about:blank",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    ws = await websockets.connect(wait_for_devtools(port), max_size=64 * 1024 * 1024)
    cdp = Cdp(ws)
    await cdp.call("Page.enable")
    await cdp.call("Page.navigate", {"url": "http://localhost:8080/cesium_ref.html"})
    await asyncio.sleep(16)

    for pitch in (-20, -30, -40, -50, -60, -70, -80):
        info = await shoot(cdp, pitch, 1.2e7)
        m = await measure(cdp)
        print(f"传入 {pitch:5.0f}° → 实际 {info['pitch']:7.2f}° | 高度 {info['height']/1e6:5.2f}e6 "
              f"| range {info['range']/1e6:5.2f}e6")

    proc.terminate()
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
