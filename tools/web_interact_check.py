#!/usr/bin/env python3
"""用无头 Chromium + CDP 验证 Web 端的鼠标交互是否正确。

# 为什么要专门写这个

交互"对不对"截图看不出来。早期 Web 端的拖拽 bug 是：左键拖动调的是
`rotate`（改 heading/pitch），于是地球绕固定点公转、北极始终钉在画面
上方，**画面每帧都在变**，所以截图和 fps 全都正常——只有真的拖一下、
把相机状态读出来，才能发现"视线中心压根没动"。

这个脚本做的事：
  1. 启动页面，等渲染循环跑起来；
  2. 读 `camera_state()` 作为基线；
  3. 用 CDP `Input.dispatchMouseEvent` 模拟左键拖拽；
  4. 确认 **lon/lat 变了**（平移生效），而 pitch 基本不变；
  5. 模拟右键拖拽，确认 **pitch/heading 变了**（倾斜生效），lon/lat 不变；
  6. 模拟滚轮，确认 range 按预期方向变化。

任一条不满足就非零退出。

# 用法

    python tools/web_interact_check.py
    python tools/web_interact_check.py --url "http://localhost:8080/"
"""

from __future__ import annotations

import argparse
import asyncio
import json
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


class CDP:
    """极简 CDP 客户端：只用 JSON over WebSocket 的那十几个消息。"""

    def __init__(self, ws_url: str) -> None:
        from websocket import create_connection  # type: ignore

        self.ws = create_connection(ws_url, timeout=30)
        self.next_id = 1

    def call(self, method: str, **params) -> dict:
        mid = self.next_id
        self.next_id += 1
        self.ws.send(json.dumps({"id": mid, "method": method, "params": params}))
        while True:
            msg = json.loads(self.ws.recv())
            if msg.get("id") == mid:
                if "error" in msg:
                    raise RuntimeError(f"{method} 失败：{msg['error']}")
                return msg.get("result", {})

    def eval(self, expr: str):
        r = self.call(
            "Runtime.evaluate",
            expression=expr,
            returnByValue=True,
            awaitPromise=True,
        )
        res = r.get("result", {})
        if res.get("subtype") == "error":
            raise RuntimeError(f"JS 错误：{res.get('description')}")
        return res.get("value")

    def close(self) -> None:
        self.ws.close()


def wait_for_devtools(port: int, timeout: float = 20.0) -> str:
    """轮询 /json/list，拿**页面** target 的 webSocketDebuggerUrl。

    注意不能用 `/json/version`：那是浏览器级端点（Browser 域），
    在上面调 `Runtime.enable` 会报 "'Runtime.enable' wasn't found"。
    交互模拟需要的 `Runtime` / `Input` 域都挂在页面 target 上。
    """
    deadline = time.time() + timeout
    last = ""
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(
                f"http://127.0.0.1:{port}/json/list", timeout=1
            ) as r:
                targets = json.loads(r.read())
            for t in targets:
                if t.get("type") == "page" and t.get("webSocketDebuggerUrl"):
                    return t["webSocketDebuggerUrl"]
        except Exception as e:  # noqa: BLE001
            last = str(e)
        time.sleep(0.2)
    raise SystemExit(f"DevTools 页面端点未就绪：{last}")


def wait_frames(cdp: CDP, min_frames: int, timeout: float = 45.0) -> dict:
    """轮询页面真实帧号，等渲染循环跑起来。"""
    deadline = time.time() + timeout
    last = {}
    while time.time() < deadline:
        try:
            st = cdp.eval("window.__earthStats ? window.__earthStats() : null")
            if st and st.get("frames", 0) >= min_frames:
                return st
            last = st or {}
        except Exception:  # noqa: BLE001
            pass
        time.sleep(0.3)
    raise SystemExit(f"渲染循环未启动，最后状态：{last}")


def canvas_box(cdp: CDP) -> tuple[float, float, float, float]:
    box = cdp.eval(
        "(() => { const c = document.getElementById('earth');"
        " const r = c.getBoundingClientRect();"
        " return {x: r.x, y: r.y, w: r.width, h: r.height}; })()"
    )
    return box["x"], box["y"], box["w"], box["h"]


def drag(cdp: CDP, x: float, y: float, dx: float, dy: float, button: str = "left") -> None:
    """模拟一次拖拽：按下 → 分若干步移动 → 抬起。

    分步移动很重要：一次性 dispatch 一个大 delta 与真实鼠标一帧推几个
    像素的行为不同，而且某些实现会做增量钳制。
    """
    buttons = 1 if button == "left" else 2
    cdp.call(
        "Input.dispatchMouseEvent",
        type="mousePressed",
        x=x,
        y=y,
        button=button,
        buttons=buttons,
        clickCount=1,
    )
    steps = 10
    for i in range(1, steps + 1):
        cdp.call(
            "Input.dispatchMouseEvent",
            type="mouseMoved",
            x=x + dx * i / steps,
            y=y + dy * i / steps,
            button=button,
            buttons=buttons,
        )
    cdp.call(
        "Input.dispatchMouseEvent",
        type="mouseReleased",
        x=x + dx,
        y=y + dy,
        button=button,
        buttons=0,
        clickCount=1,
    )


def wheel(cdp: CDP, x: float, y: float, delta_y: float) -> None:
    cdp.call(
        "Input.dispatchMouseEvent",
        type="mouseWheel",
        x=x,
        y=y,
        deltaX=0,
        deltaY=delta_y,
        buttons=0,
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8080/")
    ap.add_argument("--browser", default=None)
    ap.add_argument("--headed", action="store_true", help="显示浏览器窗口")
    args = ap.parse_args()

    try:
        import websocket  # noqa: F401
    except ImportError:
        print("需要 websocket-client：pip install websocket-client", file=sys.stderr)
        return 2

    browser = find_browser(args.browser)
    port = free_port()
    profile = tempfile.mkdtemp(prefix="earth-cdp-")
    cmd = [
        str(browser),
        f"--remote-debugging-port={port}",
        f"--user-data-dir={profile}",
        # WebGPU 在无头模式下需要这个开关，否则 requestAdapter 返回 null。
        "--enable-unsafe-webgpu",
        "--enable-features=Vulkan",
        "--use-angle=default",
        "--no-first-run",
        "--no-default-browser-check",
        "--window-size=1280,900",
    ]
    if not args.headed:
        cmd.append("--headless=new")
    cmd.append(args.url)

    proc = subprocess.Popen(  # noqa: S603
        cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    cdp: CDP | None = None
    try:
        ws_url = wait_for_devtools(port)
        cdp = CDP(ws_url)
        cdp.call("Runtime.enable")
        cdp.call("Page.enable")

        print(f"页面：{args.url}")
        st = wait_frames(cdp, 5)
        print(f"  渲染循环已启动：帧 {st.get('frames')}，画布 {st.get('canvas')}")

        # 关掉在线瓦片/地形，减少噪声（它们不影响相机，但会让状态轮询变慢）。
        base = cdp.eval("window.__earthCam()")
        print(f"  基线：lon={base['lon']:.3f} lat={base['lat']:.3f} "
              f"heading={base['heading']:.2f}° pitch={base['pitch']:.2f}° "
              f"range={base['range']:.3e}")

        cx, cy, cw, ch = canvas_box(cdp)
        px, py = cx + cw / 2, cy + ch / 2
        print(f"  画布中心：({px:.0f}, {py:.0f})  尺寸 {cw:.0f}×{ch:.0f}")

        failures: list[str] = []

        # --- 1) 左键拖拽：应平移视线中心 ---
        drag(cdp, px, py, 200, 100, button="left")
        time.sleep(0.3)
        after_pan = cdp.eval("window.__earthCam()")
        dlon = after_pan["lon"] - base["lon"]
        dlat = after_pan["lat"] - base["lat"]
        dpitch = abs(after_pan["pitch"] - base["pitch"])
        print(f"\n[左键拖拽 (+200,+100)]")
        print(f"  Δlon={dlon:+.4f}°  Δlat={dlat:+.4f}°  |Δpitch|={dpitch:.4f}°")
        if abs(dlon) < 1.0 and abs(dlat) < 1.0:
            failures.append(
                f"左键拖拽后视线中心几乎没动（Δlon={dlon:+.4f} Δlat={dlat:+.4f}）"
                "——说明拖拽走的是 rotate 而不是 pan"
            )
        if dlon >= 0:
            failures.append(f"右拖后经度应减小（中心向西移），实际 Δlon={dlon:+.4f}")
        if dlat <= 0:
            failures.append(f"下拖后纬度应增大（中心向北移），实际 Δlat={dlat:+.4f}")
        if dpitch > 5.0:
            failures.append(f"左键拖拽不该改变俯仰，实际 |Δpitch|={dpitch:.2f}°")
        # 幅度也要卡：全球视图下拖 200 px 约对应 20~60° 经度。
        # 太小说明拖不动，太大说明「一下甩出去半圈」——两种都不能用。
        if abs(dlon) > 90.0:
            failures.append(
                f"左键拖 200 px 转了 {abs(dlon):.1f}° 经度，太灵敏（应 < 90°）"
            )
        if abs(dlat) > 70.0:
            failures.append(
                f"左键拖 100 px 转了 {abs(dlat):.1f}° 纬度，太灵敏（应 < 70°）"
            )

        # --- 2) 右键拖拽：应倾斜视角 ---
        before_orbit = after_pan
        drag(cdp, px, py, 150, 80, button="right")
        time.sleep(0.3)
        after_orbit = cdp.eval("window.__earthCam()")
        dhead = abs(after_orbit["heading"] - before_orbit["heading"])
        dpitch2 = abs(after_orbit["pitch"] - before_orbit["pitch"])
        dlon2 = abs(after_orbit["lon"] - before_orbit["lon"])
        print(f"\n[右键拖拽 (+150,+80)]")
        print(f"  |Δheading|={dhead:.4f}°  |Δpitch|={dpitch2:.4f}°  |Δlon|={dlon2:.6f}°")
        if dhead < 1.0 and dpitch2 < 1.0:
            failures.append("右键拖拽后方位角与俯仰都没变——倾斜没生效")
        if dlon2 > 1e-6:
            failures.append(f"右键拖拽不该移动视线中心，实际 |Δlon|={dlon2:.6f}°")

        # --- 2b) 右键菜单必须被吃掉 ---
        #
        # 用户描述：「右键拖拽时浏览器的右键菜单也一起弹出来」。
        #
        # # 为什么不用 CDP 的 dispatchMouseEvent 验证
        #
        # `Input.dispatchMouseEvent` 只走浏览器的输入管线，**不会派发
        # `contextmenu`**——原生菜单在浏览器内核之外，CDP 也看不到它弹没弹。
        # 早先按这条路写，探测数组永远是空的，等于什么都没验证却"通过"了。
        #
        # 改成在页面里手工 `new MouseEvent('contextmenu', {bubbles, cancelable})`
        # 并 dispatch。`cancelable: true` 是必须的——只有 cancelable 的事件
        # 才能被 `preventDefault()` 标记为 `defaultPrevented`，非 cancelable
        # 的事件即使调了 preventDefault 也读不出效果。
        probe_js = """
        (x, y) => {
          const t = document.elementFromPoint(x, y) || document.body;
          const ev = new MouseEvent('contextmenu', {
            bubbles: true, cancelable: true, view: window,
            clientX: x, clientY: y, button: 2
          });
          t.dispatchEvent(ev);
          return { prevented: ev.defaultPrevented, on: t.id || t.tagName };
        }
        """
        inside = cdp.eval(f"({probe_js})({px}, {py})")
        print("\n[右键菜单拦截]")
        print(
            f"  画布内 @({px:.0f},{py:.0f}) 命中 {inside['on']}，"
            f"defaultPrevented={inside['prevented']}"
        )
        if not inside["prevented"]:
            failures.append(
                "画布内右键时 contextmenu 的默认行为没有被取消，"
                "浏览器右键菜单会弹出来打断拖拽"
            )

        # 画布**外**（顶栏）应当保持浏览器默认行为，不能把整页右键都禁掉。
        bar_y = max(cy - ch / 2 - 30, 5)
        outside = cdp.eval(f"({probe_js})({cx + 20}, {bar_y})")
        print(
            f"  画布外 @({cx + 20:.0f},{bar_y:.0f}) 命中 {outside['on']}，"
            f"defaultPrevented={outside['prevented']}"
        )
        if outside["prevented"]:
            failures.append(
                "画布外的右键也被禁用了，会破坏页面其他区域的正常右键菜单"
            )

        # --- 3) 滚轮向上：应拉近 ---
        before_zoom = after_orbit
        wheel(cdp, px, py, -100)  # deltaY < 0 = 向上滚
        time.sleep(0.3)
        after_zoom = cdp.eval("window.__earthCam()")
        ratio = after_zoom["range"] / before_zoom["range"]
        print(f"\n[滚轮向上]")
        print(f"  range {before_zoom['range']:.3e} → {after_zoom['range']:.3e} "
              f"(×{ratio:.4f})")
        if ratio >= 0.999:
            failures.append(f"向上滚应拉近（range 变小），实际 ×{ratio:.4f}")
        # 一格滚轮按 ZOOM_BASE=1.1 应该是 ×0.909 左右，不能一次缩到头
        if ratio < 0.5:
            failures.append(f"单格滚轮缩放幅度过大（×{ratio:.4f}），滚轮太灵敏")

        # --- 4) 滚轮向下：应拉远 ---
        before_out = after_zoom
        wheel(cdp, px, py, 100)
        time.sleep(0.3)
        after_out = cdp.eval("window.__earthCam()")
        ratio2 = after_out["range"] / before_out["range"]
        print(f"\n[滚轮向下]")
        print(f"  range {before_out['range']:.3e} → {after_out['range']:.3e} "
              f"(×{ratio2:.4f})")
        if ratio2 <= 1.001:
            failures.append(f"向下滚应拉远（range 变大），实际 ×{ratio2:.4f}")

        # --- 5) 跟手性：拉近之后同样的像素位移应转更小的角度 ---
        #
        # 这是「拖拽难受」最常见的原因：灵敏度写死，全球视图下还行，
        # 一拉近地球在屏幕上变大，同样的拖拽就把相机甩到几十公里外。
        # 正确行为是角度随缩放**自动变小**，让地表始终跟着鼠标走。
        print("\n[跟手性：拉近后拖同样距离]")
        far = cdp.eval("window.__earthCam()")
        # 连续滚轮拉近到约为原来 1/30 的距离。
        for _ in range(12):
            wheel(cdp, px, py, -100)
        time.sleep(0.5)
        near = cdp.eval("window.__earthCam()")

        def pan_degrees() -> float:
            b = cdp.eval("window.__earthCam()")
            drag(cdp, px, py, 100, 0, button="left")
            time.sleep(0.25)
            a = cdp.eval("window.__earthCam()")
            # 经度可能跨 ±180 回绕，按最短弧取差。
            d = a["lon"] - b["lon"]
            while d > 180.0:
                d -= 360.0
            while d < -180.0:
                d += 360.0
            return abs(d)

        far_deg = pan_degrees()
        # 再拉近一档，重测。
        for _ in range(10):
            wheel(cdp, px, py, -100)
        time.sleep(0.5)
        closer = cdp.eval("window.__earthCam()")
        near_deg = pan_degrees()
        print(f"  range {far['range']:.3e}：拖 100 px → {far_deg:.3f}°")
        print(f"  range {closer['range']:.3e}：拖 100 px → {near_deg:.3f}°")
        if closer["range"] >= far["range"] * 0.5:
            failures.append(
                f"滚轮拉近没生效（{far['range']:.3e} → {closer['range']:.3e}）"
            )
        elif near_deg >= far_deg * 0.9:
            failures.append(
                f"拉近后拖拽灵敏度没有减小（{far_deg:.3f}° → {near_deg:.3f}°），"
                "说明灵敏度是写死的固定角速度，不是跟手"
            )

        print()
        if failures:
            print("失败：")
            for f in failures:
                print(f"  ✗ {f}")
            return 1
        print("全部通过：左键平移、右键倾斜、滚轮缩放的符号与幅度都符合预期。")
        return 0
    finally:
        if cdp is not None:
            try:
                cdp.close()
            except Exception:  # noqa: BLE001
                pass
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        shutil.rmtree(profile, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
