#!/usr/bin/env python3
"""抓取页面控制台输出（调试 Web 启动失败用）。

`screenshot` 只能看到最终画面；页面卡在「初始化中…」时，真正的原因在
控制台里（wasm 的 `log::error!` 已经接到 `console.error`，见
`earth-platform/src/web_log.rs`）。这个脚本把控制台消息原样打出来。

用法：
    python tools/web_console.py "http://localhost:8080/?dem=..."
"""

import asyncio
import json
import sys
import time

from web_screenshot import Cdp, free_port, find_browser, wait_for_devtools

import subprocess
import tempfile
import shutil
from pathlib import Path


async def run(url: str, seconds: float) -> int:
    browser = find_browser(None)
    port = free_port()
    user_data = Path(tempfile.mkdtemp(prefix="earth-console-"))
    proc = subprocess.Popen(
        [
            str(browser),
            "--headless=new",
            "--enable-unsafe-webgpu",
            "--disable-gpu-sandbox",
            f"--remote-debugging-port={port}",
            f"--user-data-dir={user_data}",
            "--window-size=1200,800",
            "about:blank",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        ws_url = await asyncio.to_thread(wait_for_devtools, port)
        import websockets

        async with websockets.connect(ws_url, max_size=64 << 20) as ws:
            cdp = Cdp(ws)
            await cdp.call("Runtime.enable")
            await cdp.call("Log.enable")
            await cdp.call("Page.enable")
            await cdp.call("Page.navigate", {"url": url})

            end = time.time() + seconds
            # 主动轮询而不是等事件：`Cdp.call` 会吃掉中间事件，
            # 所以改成每次调用后把攒下的事件也读出来不好实现；
            # 这里用 Runtime.evaluate 拉一个由页面记录的错误数组。
            while time.time() < end:
                await asyncio.sleep(0.5)
            try:
                # **优先读 `__errors`/`__earthLogs` 两个约定**：
                # `__earthLogs` 是 v1 `earth-platform` 的；`__errors`
                # 是 `web-cube` 页面自己收集的（panic 走的是 JS 的
                # `error` 事件，不经 `log` crate，所以不在 __earthLogs 里）。
                logs = await cdp.eval_js(
                    "((window.__earthLogs||[]).concat(window.__errors||[])).slice(-40)"
                )
            except Exception as e:
                logs = [f"(取日志失败: {e})"]
            for line in logs or []:
                print(line)
            try:
                msg = await cdp.eval_js(
                    "(()=>{const m=document.getElementById('msg');"
                    "return m?m.textContent:''})()"
                )
            except Exception:
                msg = ""
            if not logs:
                try:
                    msg2 = await cdp.eval_js(
                        "(()=>{const m=document.getElementById('err');"
                        "return m?m.textContent:''})()"
                    )
                    if msg2:
                        msg = msg2
                except Exception:
                    pass
            if msg:
                print("--- 页面提示 ---")
                print(msg)
            return 0
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        shutil.rmtree(user_data, ignore_errors=True)


if __name__ == "__main__":
    url = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8080/"
    secs = 12.0
    raise SystemExit(asyncio.run(run(url, secs)))
