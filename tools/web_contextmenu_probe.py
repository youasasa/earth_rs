#!/usr/bin/env python3
"""诊断：真实右键在画布上时，浏览器菜单到底有没有被挡住。

# 为什么需要单独的诊断脚本

之前用 `new MouseEvent('contextmenu')` 验证，通过了但真机仍弹菜单。
原因是那个事件是**页面自己造的**，走的路径和浏览器原生派发不同：
原生 `contextmenu` 由浏览器内核在鼠标手势结束时触发，可能：

- 坐标是 `screenX/screenY` 或带滚动偏移的 `pageX/pageY`；
- 在触控板/某些驱动上，`contextmenu` 可能早于 `pointerup`；
- 某些扩展会先插入自己的监听器。

这里的做法是：连上 CDP，在**真实鼠标手势**（Input.dispatchMouseEvent
的 pressed → released）之后，从页面里读三项事实：

1. 浏览器是否真的弹了菜单（用 `window.__menuOpen` 探测不到，但可以
   看 `document.activeElement` 与页面是否失焦来间接判断）；
2. 我们注册的监听器有没有被调用、看到的是哪个 target、坐标多少；
3. `getBoundingClientRect()` 与事件坐标是否在同一坐标系。

更可靠的是直接**读事件日志**：页面里挂一个最外层（window，capture）
的探测器，记录每个 contextmenu 的坐标、target、是否 cancelable。

用法：
    python tools/web_contextmenu_probe.py
    python tools/web_contextmenu_probe.py --url "http://localhost:8080/"
"""

from __future__ import annotations

import argparse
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
    raise SystemExit("找不到 Chrome / Edge。")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class CDP:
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


def wait_for_page(port: int, timeout: float = 20.0) -> str:
    deadline = time.time() + timeout
    last = ""
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(  # noqa: S310
                f"http://127.0.0.1:{port}/json/list", timeout=1
            ) as r:
                for t in json.loads(r.read()):
                    if t.get("type") == "page" and t.get("webSocketDebuggerUrl"):
                        return t["webSocketDebuggerUrl"]
        except Exception as e:  # noqa: BLE001
            last = str(e)
        time.sleep(0.2)
    raise SystemExit(f"DevTools 页面端点未就绪：{last}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8080/")
    ap.add_argument("--browser", default=None)
    args = ap.parse_args()

    try:
        import websocket  # noqa: F401
    except ImportError:
        print("需要 websocket-client：pip install websocket-client", file=sys.stderr)
        return 2

    browser = find_browser(args.browser)
    port = free_port()
    profile = tempfile.mkdtemp(prefix="earth-ctx-")
    cmd = [
        str(browser),
        f"--remote-debugging-port={port}",
        f"--user-data-dir={profile}",
        "--enable-unsafe-webgpu",
        "--enable-features=Vulkan",
        "--no-first-run",
        "--no-default-browser-check",
        "--window-size=1280,900",
        # 关键：不要加载任何扩展。如果"浏览器自带监听器"是某扩展注入的，
        # 这个模式下就不该复现——用它来区分「页面代码问题」和「环境问题」。
        "--disable-extensions",
        "--headless=new",
        args.url,
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)  # noqa: S603
    cdp = None
    try:
        cdp = CDP(wait_for_page(port))
        cdp.call("Runtime.enable")

        # 等渲染循环起来。
        deadline = time.time() + 45
        while time.time() < deadline:
            st = cdp.eval("window.__earthStats ? window.__earthStats() : null")
            if st and st.get("frames", 0) >= 5:
                break
            time.sleep(0.3)

        # 装一个「最外层」探测器：
        #   - window + capture，保证比页面自己的监听更早执行；
        #   - 记录坐标、target、cancelable、以及冒泡结束后的 defaultPrevented；
        #   - 用 setTimeout(0) 把「冒泡完成后的状态」也记下来。
        cdp.eval(
            """
            (() => {
              window.__ctxLog = [];
              window.addEventListener('contextmenu', (e) => {
                const rec = {
                  phase_capture: true,
                  x: e.clientX, y: e.clientY,
                  pageX: e.pageX, pageY: e.pageY,
                  target: e.target && (e.target.id || e.target.tagName),
                  cancelable: e.cancelable,
                  preventedAtCapture: e.defaultPrevented,
                };
                window.__ctxLog.push(rec);
                // 冒泡结束后再看一次默认行为是否被取消
                setTimeout(() => {
                  rec.preventedAfterBubble = e.defaultPrevented;
                  const r = (e.target && e.target.getBoundingClientRect)
                    ? e.target.getBoundingClientRect() : null;
                  if (r) {
                    rec.rect = {l: r.left, t: r.top, w: r.width, h: r.height};
                    rec.inRect = (
                      e.clientX >= r.left && e.clientX <= r.right &&
                      e.clientY >= r.top && e.clientY <= r.bottom
                    );
                  }
                }, 0);
              }, true);
            })()
            """
        )

        box = cdp.eval(
            "(() => { const c=document.getElementById('earth');"
            " const r=c.getBoundingClientRect();"
            " return {x:r.x,y:r.y,w:r.width,h:r.height,"
            "   dpr: window.devicePixelRatio,"
            "   scrollX: window.scrollX, scrollY: window.scrollY}; })()"
        )
        print(f"画布 rect: x={box['x']:.1f} y={box['y']:.1f} "
              f"w={box['w']:.1f} h={box['h']:.1f}  dpr={box['dpr']}")
        print(f"页面滚动: ({box['scrollX']}, {box['scrollY']})")

        px = box["x"] + box["w"] / 2
        py = box["y"] + box["h"] / 2
        print(f"测试点（画布中心）: ({px:.1f}, {py:.1f})\n")

        # 真实鼠标手势：按下 → 移动几像素 → 松开。
        # 移动几像素很重要：真实拖拽一定是带 moves 的，纯 press+release
        # 可能被识别成"点击"而不是"拖拽手势"。
        cdp.call(
            "Input.dispatchMouseEvent",
            type="mousePressed", x=px, y=py,
            button="right", buttons=2, clickCount=1,
        )
        for i in range(1, 6):
            cdp.call(
                "Input.dispatchMouseEvent",
                type="mouseMoved", x=px + i * 3, y=py + i * 2,
                button="right", buttons=2,
            )
        cdp.call(
            "Input.dispatchMouseEvent",
            type="mouseReleased", x=px + 15, y=py + 10,
            button="right", buttons=0, clickCount=1,
        )
        time.sleep(0.5)

        log = cdp.eval("window.__ctxLog") or []
        print(f"捕获到 {len(log)} 个 contextmenu 事件：")
        for i, rec in enumerate(log, 1):
            print(f"  [{i}] target={rec['target']} "
                  f"({rec['x']:.0f},{rec['y']:.0f}) "
                  f"cancelable={rec['cancelable']}")
            print(f"      capture 阶段 prevented={rec['preventedAtCapture']}")
            if "preventedAfterBubble" in rec:
                print(f"      冒泡后 prevented={rec['preventedAfterBubble']}")
            if "rect" in rec:
                r = rec["rect"]
                print(f"      target rect=({r['l']:.0f},{r['t']:.0f},"
                      f"{r['w']:.0f}x{r['h']:.0f}) inRect={rec['inRect']}")

        if not log:
            print("\n⚠ 一个 contextmenu 都没捕获到。")
            print("  这说明 CDP 的 dispatchMouseEvent 不会触发 contextmenu")
            print("  （浏览器内核之外的原生行为），这与真机不同——")
            print("  也就是说，**无法用无头方式复现真机的右键菜单**。")
            print("  下面改用手工构造事件，验证 listener 逻辑本身。")
            res = cdp.eval(
                """
                (() => {
                  const c = document.getElementById('earth');
                  const r = c.getBoundingClientRect();
                  const x = r.left + r.width / 2, y = r.top + r.height / 2;
                  const t = document.elementFromPoint(x, y);
                  const ev = new MouseEvent('contextmenu', {
                    bubbles: true, cancelable: true, view: window,
                    clientX: x, clientY: y, button: 2,
                  });
                  (t || c).dispatchEvent(ev);
                  return {target: t && (t.id || t.tagName),
                          prevented: ev.defaultPrevented};
                })()
                """
            )
            print(f"  手工事件：target={res['target']} "
                  f"prevented={res['prevented']}")
            ok_basic = bool(res["prevented"])
        else:
            bad = [r for r in log if not r.get("preventedAfterBubble")]
            if bad:
                print(f"\n✗ {len(bad)} 个事件的默认行为没有被取消")
                return 1
            print("\n✓ 全部 contextmenu 都被取消，浏览器菜单不应弹出")
            ok_basic = True

        # --- 第二阶段：模拟真机最坏时序 -----------------------------------
        #
        # 真机上让用户崩溃的组合是：
        #   1. 右键按下；
        #   2. 拖动，指针**移出画布**到页面空白处；
        #   3. 松开 → pointerup；
        #   4. 浏览器在**松开位置**（已在画布外）派发 contextmenu。
        #
        # 此时坐标判据失效（不在 canvas 内）。必须靠「右键手势标记」兜住。
        # 这里用真实的 pointerdown/pointerup + 手工 contextmenu 复现，
        # 关键在顺序：contextmenu 必须在 pointerup **之后**同步派发，
        # 才能暴露「pointerup 把标记清掉」的 bug。
        print("\n[最坏时序：右键拖出画布后松开]")
        res = cdp.eval(
            """
            (() => {
              const c = document.getElementById('earth');
              const st = document.getElementById('stage');
              const r = c.getBoundingClientRect();
              const sx = r.left + r.width / 2, sy = r.top + r.height / 2;
              // 松手位置：故意放到画布外（画布下方 40px 的舞台空白处）
              const ex = r.left + r.width / 2;
              const ey = Math.min(r.bottom + 40, window.innerHeight - 5);

              const cap = {
                bubbles: true, cancelable: true, view: window,
                button: 2, buttons: 2, pointerId: 1,
                pointerType: 'mouse', isPrimary: true,
              };
              st.dispatchEvent(new PointerEvent('pointerdown', {
                ...cap, clientX: sx, clientY: sy,
              }));
              // 模拟拖动过程（Rust 侧据此倾斜视角）
              for (let i = 1; i <= 5; i++) {
                st.dispatchEvent(new PointerEvent('pointermove', {
                  ...cap, clientX: sx + i * 4, clientY: sy + i * 6,
                }));
              }
              st.dispatchEvent(new PointerEvent('pointerup', {
                ...cap, buttons: 0, clientX: ex, clientY: ey,
              }));

              // 紧接着（同一 tick）派发 contextmenu —— 这就是真机时序。
              // target 取松手点下方的元素，通常是 stage 或 body。
              const t = document.elementFromPoint(ex, ey);
              const ev = new MouseEvent('contextmenu', {
                bubbles: true, cancelable: true, view: window,
                clientX: ex, clientY: ey, button: 2,
              });
              (t || document.body).dispatchEvent(ev);

              return {
                target: t && (t.id || t.tagName),
                at: [Math.round(ex), Math.round(ey)],
                insideCanvas: ex >= r.left && ex <= r.right &&
                              ey >= r.top && ey <= r.bottom,
                prevented: ev.defaultPrevented,
              };
            })()
            """
        )
        print(f"  松手点 ({res['at'][0]},{res['at'][1]}) 命中 {res['target']}"
              f"，在画布内={res['insideCanvas']}")
        print(f"  contextmenu.prevented={res['prevented']}")
        if not res["prevented"]:
            print("  ✗ 拖出画布松手后菜单会被弹出——手势标记没有兜住")
            return 1
        print("  ✓ 手势标记兜住了，拖到哪儿松手都不会弹菜单")

        # 画布外**未按下右键**时的普通右键，应当保持浏览器默认行为。
        print("\n[画布外普通右键（未拖拽）]")
        res2 = cdp.eval(
            """
            (() => {
              const c = document.getElementById('earth');
              const r = c.getBoundingClientRect();
              const x = 30, y = 8;   // 顶栏区域
              const t = document.elementFromPoint(x, y);
              const ev = new MouseEvent('contextmenu', {
                bubbles: true, cancelable: true, view: window,
                clientX: x, clientY: y, button: 2,
              });
              (t || document.body).dispatchEvent(ev);
              return {target: t && (t.id || t.tagName),
                      prevented: ev.defaultPrevented};
            })()
            """
        )
        print(f"  顶栏 ({30},{8}) 命中 {res2['target']}，"
              f"prevented={res2['prevented']}")
        if res2["prevented"]:
            print("  ✗ 顶栏右键被误禁用了")
            return 1
        print("  ✓ 顶栏右键保持浏览器默认行为")

        # --- 第四阶段：一次性消费不能有副作用 -----------------------------
        #
        # 「待拦截」标记的坑：如果它被设置后没有及时消费（例如右键按下后
        # 在窗口外松开，没有产生 contextmenu），残留的标记会吞掉之后某个
        # 无关的右键。反过来，如果消费时机写错（比如连读两次都拦），
        # 又会把下一次本该放行的右键也拦掉。
        #
        # 这里连着做两次右键拖拽 → 各派发一次 contextmenu，两次都必须
        # 被拦；然后再在顶栏右键一次（无手势），必须放行。
        print("\n[连续两次拖拽 + 顶栏右键]")

        def right_drag_then_menu() -> bool:
            return cdp.eval(
                """
                (() => {
                  const c = document.getElementById('earth');
                  const st = document.getElementById('stage');
                  const r = c.getBoundingClientRect();
                  const sx = r.left + r.width / 2, sy = r.top + r.height / 2;
                  const cap = {
                    bubbles: true, cancelable: true, view: window,
                    button: 2, buttons: 2, pointerId: 1,
                    pointerType: 'mouse', isPrimary: true,
                  };
                  st.dispatchEvent(new PointerEvent('pointerdown', {
                    ...cap, clientX: sx, clientY: sy }));
                  st.dispatchEvent(new PointerEvent('pointermove', {
                    ...cap, clientX: sx + 20, clientY: sy + 12 }));
                  st.dispatchEvent(new PointerEvent('pointerup', {
                    ...cap, buttons: 0, clientX: sx + 20, clientY: sy + 12 }));
                  // 在画布外派发，验证靠的是手势标记而不是区域判据。
                  const x = 20, y = window.innerHeight - 5;
                  const ev = new MouseEvent('contextmenu', {
                    bubbles: true, cancelable: true, view: window,
                    clientX: x, clientY: y, button: 2 });
                  (document.elementFromPoint(x, y) || document.body)
                    .dispatchEvent(ev);
                  return ev.defaultPrevented;
                })()
                """
            )

        first = right_drag_then_menu()
        second = right_drag_then_menu()
        # 两次拖拽之后，顶栏的普通右键必须恢复默认行为。
        bar = cdp.eval(
            """
            (() => {
              const ev = new MouseEvent('contextmenu', {
                bubbles: true, cancelable: true, view: window,
                clientX: 30, clientY: 8, button: 2 });
              (document.elementFromPoint(30, 8) || document.body)
                .dispatchEvent(ev);
              return ev.defaultPrevented;
            })()
            """
        )
        print(f"  第 1 次拖拽后 prevented={first}（应 True）")
        print(f"  第 2 次拖拽后 prevented={second}（应 True）")
        print(f"  随后顶栏右键 prevented={bar}（应 False）")
        if not first or not second:
            print("  ✗ 手势标记没有稳定拦截每一次拖拽")
            return 1
        if bar:
            print("  ✗ 拖拽后顶栏右键被误拦（标记没有正确消费）")
            return 1
        print("  ✓ 一次性消费正确，不影响后续普通右键")

        return 0 if ok_basic else 1
    finally:
        if cdp is not None:
            try:
                cdp.ws.close()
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
