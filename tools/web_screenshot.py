#!/usr/bin/env python3
"""用无头 Chromium + CDP 给 Web 版截图，用于自动验证渲染结果。

# 为什么不用 `--screenshot` + `--virtual-time-budget`

那是**虚拟时间**：浏览器把定时器立刻推进，但网络请求与 GPU 初始化是真实
异步的，虚拟时间跑完时 wasm 往往还没加载完，截到的是「初始化中…」的
空白页（实测确实如此）。

改成 CDP 驱动：先连上 Chrome DevTools Protocol，**轮询页面里的真实状态**
（帧号持续增长 = 渲染循环在跑），确认稳定后再 `Page.captureScreenshot`。
这比"睡 N 秒"可靠得多——慢机器不会再误判为失败。

# 用法

    python tools/web_screenshot.py                    # 截默认页面
    python tools/web_screenshot.py --url "http://localhost:8080/?imagery="
    python tools/web_screenshot.py --check            # 加像素断言，退出码有意义

# 判定依据

截图后统计画布区域的**非背景像素占比**与**平均亮度**：
- 非背景占比接近 0 → 什么都没画出来（全黑）
- 亮度极低        → 可能是 gamma 没补偿（非 sRGB surface 未做编码）
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

WINDOWS_CANDIDATES = [
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
]


def find_browser(explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit)
        if not p.is_file():
            raise SystemExit(f"指定的浏览器不存在：{p}")
        return p
    for cand in WINDOWS_CANDIDATES:
        if cand.is_file():
            return cand
    found = shutil.which("chrome") or shutil.which("msedge")
    if found:
        return Path(found)
    raise SystemExit("找不到 Chrome / Edge。用 --browser 指定路径。")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_for_devtools(port: int, timeout: float = 40.0) -> str:
    """等待 DevTools 端点就绪，返回 webSocketDebuggerUrl。"""
    deadline = time.time() + timeout
    last_err: Exception | None = None
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(
                f"http://127.0.0.1:{port}/json/list", timeout=2
            ) as r:
                targets = json.load(r)
            for t in targets:
                if t.get("type") == "page" and t.get("webSocketDebuggerUrl"):
                    return t["webSocketDebuggerUrl"]
        except Exception as e:  # noqa: BLE001 - 启动期各种连接错误都正常
            last_err = e
        time.sleep(0.3)
    raise SystemExit(f"DevTools 未就绪：{last_err}")


class Cdp:
    """极简 CDP 客户端：只需要 Runtime.evaluate 与 Page.captureScreenshot。"""

    def __init__(self, ws):
        self.ws = ws
        self.next_id = 0

    async def call(self, method: str, params: dict | None = None) -> dict:
        self.next_id += 1
        mid = self.next_id
        await self.ws.send(json.dumps({"id": mid, "method": method, "params": params or {}}))
        # 期间会收到事件消息，必须跳过它们直到拿到同 id 的响应。
        while True:
            raw = json.loads(await self.ws.recv())
            if raw.get("id") == mid:
                if "error" in raw:
                    raise RuntimeError(f"{method} 失败：{raw['error']}")
                return raw.get("result", {})

    async def eval_js(self, expr: str):
        r = await self.call(
            "Runtime.evaluate",
            {"expression": expr, "returnByValue": True, "awaitPromise": True},
        )
        if r.get("exceptionDetails"):
            raise RuntimeError(f"JS 异常：{r['exceptionDetails']}")
        return r.get("result", {}).get("value")


async def capture(
    url: str, out: Path, budget: float, min_frames: int, settle: float = 1.5
) -> dict:
    import websockets

    browser = find_browser(BROWSER_OVERRIDE)
    port = free_port()
    user_data = Path(tempfile.mkdtemp(prefix="earth-shot-"))
    cmd = [
        str(browser),
        "--headless=new",
        "--enable-unsafe-webgpu",
        "--disable-gpu-sandbox",
        f"--remote-debugging-port={port}",
        f"--user-data-dir={user_data}",
        "--window-size=1200,800",
        "--hide-scrollbars",
        "about:blank",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        ws_url = await asyncio.to_thread(wait_for_devtools, port)
        async with websockets.connect(ws_url, max_size=64 << 20) as ws:
            cdp = Cdp(ws)
            await cdp.call("Page.enable")
            await cdp.call("Runtime.enable")
            await cdp.call("Log.enable")
            logs = []
            await cdp.call("Page.navigate", {"url": url})

            # 轮询真实状态：等 render_frame 把帧号推起来。
            #
            # 注意**不能**直接 eval `selftest()`：它是 ES module 的导入，
            # 不在全局作用域里（`import {selftest}` 只在该模块内可见）。
            # 改读页面 `#fps` 文本——那是渲染循环自己在写的状态，
            # 形如 "58 fps | 帧 435 | 三角形 4096 | 瓦片 12"。
            deadline = time.time() + budget
            frames = 0
            stable_since = None
            fps_text = ""
            while time.time() < deadline:
                await asyncio.sleep(0.3)
                try:
                    txt = await cdp.eval_js(
                        "(document.getElementById('fps')||{}).textContent||''"
                    )
                    # 顺带取在线瓦片统计：它是 ES module 的导入，
                    # 不能直接 eval，所以借页面暴露的 URL 传参不方便，
                    # 改由页面自己在 status 里写出来（见 index.html）。
                    try:
                        stats = await cdp.eval_js(
                            "(window.__earthStats && window.__earthStats())||null"
                        )
                    except Exception:
                        stats = None
                except Exception:  # noqa: BLE001 - 导航过程中偶尔取不到
                    continue
                fps_text = txt or ""
                m = re.search(r"帧\s*(\d+)", fps_text)
                f = int(m.group(1)) if m else 0
                if f >= min_frames:
                    # 再多等一小会儿，让 LOD 与影像图集稳定下来。
                    if stable_since is None:
                        stable_since = time.time()
                    elif time.time() - stable_since > settle:
                        frames = f
                        break
                frames = f

            # 页面 #msg 里显示的是启动失败原因 / 诊断提示。
            try:
                page_msg = await cdp.eval_js(
                    "(()=>{const m=document.getElementById('msg');"
                    "return (m&&m.style.display!=='none')?m.textContent:''})()"
                )
            except Exception:
                page_msg = ""
            shot = await cdp.call(
                "Page.captureScreenshot", {"format": "png", "captureBeyondViewport": False}
            )
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(base64.b64decode(shot["data"]))
            return {
                "frames": frames,
                "status": {"fps_text": fps_text, "online": stats},
                "page_msg": page_msg,
            }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        shutil.rmtree(user_data, ignore_errors=True)


def analyze(png: Path) -> tuple[float, float, int]:
    """返回 (画布内非背景像素占比, 平均亮度, 采样点数)。

    画布区域按当前页面布局取 x∈[3%,97%]、y∈[18%,88%]；中间那块 CSS 背景
    是 `#05070a`（比引擎清屏色更深），所以判据不能只认引擎清屏色——
    改为「明显亮于画布背景」：三通道之和 > 90 才算内容像素。
    纯黑画布 (5,7,10) 之和为 22，远低于阈值；深色海洋 (10,30,60) 则在
    阈值附近，会被算进内容——这正是我们想看到的。
    """
    from PIL import Image

    im = Image.open(png).convert("RGB")
    w, h = im.size
    px = im.load()
    x0, x1 = int(w * 0.03), int(w * 0.97)
    y0, y1 = int(h * 0.18), int(h * 0.88)

    total = 0
    content = 0
    luma_sum = 0.0
    step = 2
    for y in range(y0, y1, step):
        for x in range(x0, x1, step):
            r, g, b = px[x, y]
            total += 1
            luma_sum += 0.299 * r + 0.587 * g + 0.114 * b
            if r + g + b > 90:
                content += 1
    if total == 0:
        return (0.0, 0.0, 0)
    return (content / total, luma_sum / total, total)


BROWSER_OVERRIDE: str | None = None


def main() -> int:
    global BROWSER_OVERRIDE
    ap = argparse.ArgumentParser(description="无头 Chromium 截图 + 像素判定")
    ap.add_argument("--url", default="http://localhost:8080/")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--budget", type=float, default=45.0, help="最长等待秒数")
    ap.add_argument("--min-frames", type=int, default=20)
    ap.add_argument(
        "--settle",
        type=float,
        default=1.5,
        help="帧数达标后再等多久（秒）。异步资源（地形/瓦片）需要更久",
    )
    ap.add_argument("--browser", default=None)
    ap.add_argument("--check", action="store_true", help="做像素断言，失败时退出码非 0")
    args = ap.parse_args()
    BROWSER_OVERRIDE = args.browser

    root = Path(__file__).resolve().parent.parent
    out = args.out or (root / ".workbuddy" / "shots" / "web.png")

    info = asyncio.run(
        capture(args.url, out, args.budget, args.min_frames, args.settle)
    )
    print(f"[shot] → {out}")
    print(f"[shot] 帧号 {info['frames']}")
    print(f"[shot] 状态栏：{info['status'].get('fps_text', '(空)')}")
    if info.get("page_msg"):
        print(f"[shot] 页面提示：{info['page_msg'][:400]}")
    if info["status"].get("online"):
        print(f"[shot] 在线瓦片：{info['status']['online']}")

    ratio, luma, n = analyze(out)
    print(f"[shot] 非背景占比 {ratio * 100:.1f}%  平均亮度 {luma:.1f}  采样 {n}")

    if not args.check:
        return 0

    ok = True
    if info["frames"] < args.min_frames:
        print(f"[shot] ✗ 帧号只有 {info['frames']}：渲染循环没跑起来", file=sys.stderr)
        ok = False
    if ratio < 0.05:
        print("[shot] ✗ 几乎没有内容像素：画面全黑", file=sys.stderr)
        ok = False
    elif ratio > 0.95:
        print("[shot] ✗ 几乎整屏都是内容：背景没清或投影异常", file=sys.stderr)
        ok = False
    if luma < 8.0:
        print(f"[shot] ✗ 平均亮度 {luma:.1f} 过低", file=sys.stderr)
        ok = False
    if ok:
        print("[shot] ✓ 通过")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
