#!/usr/bin/env python3
"""给 `web/` 起一个 MIME 类型正确的静态服务器。

# 为什么不能直接用 `python -m http.server`

Windows 上（以及任何 `.js` 的 Content-Type 被改坏过的系统）会出现：

    Failed to load module script: Expected a JavaScript-or-Wasm module
    script but the server responded with a MIME type of "text/plain".

原因不是页面写错了，而是 `http.server` 用 `mimetypes.guess_type()` 推断
类型，而 `mimetypes` 在 Windows 上会**读注册表** `HKCR\\.js` 的
`Content Type`。很多软件（旧版 Office、某些编辑器、部分安装包）把这个
值改成了 `text/plain`，于是 Python 就把 `.js` 当成纯文本发出去 ——
ES module 在严格 MIME 检查下被浏览器直接拒绝，页面白屏。

实测本机 Python 3.13：

    >>> mimetypes.guess_type('a.js')
    ('text/plain', None)          # 错
    >>> mimetypes.guess_type('a.mjs')
    ('text/javascript', None)     # 对

`.mjs` 之所以对，是因为它不在注册表里，走的 Python 内置表。

# 做法

不去改系统注册表（那是全局副作用，而且需要管理员权限），而是**在进程内
覆盖**这几个扩展名的映射。这是 `mimetypes` 官方提供的扩展点，只影响本
脚本，不动任何系统配置。

# 用法

    python tools/serve_web.py            # 默认 8080，服务 web/
    python tools/serve_web.py 8000       # 指定端口
    python tools/serve_web.py --root .   # 改服务根目录

然后浏览器打开 http://localhost:8080 。

需要支持 WebGPU 的浏览器（Chrome / Edge 113+），并且**不能**用
`file://` 打开 —— 那样 ES module 与 fetch 都会被 CORS 拦死。
"""

from __future__ import annotations

import argparse
import functools
import mimetypes
import sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

# --- 关键：在任何 guess_type 调用之前覆盖映射 -------------------------------
#
# `add_type(..., strict=True)` 会写进 types_map，优先级高于注册表读到的值。
# `.wasm` 一并钉住：它决定了浏览器是否走 WebAssembly.instantiateStreaming
# 这条快路径（MIME 不对会退化成把整个字节数组读进内存再实例化）。
for ext, mime in (
    (".js", "text/javascript"),
    (".mjs", "text/javascript"),
    (".wasm", "application/wasm"),
    (".json", "application/json"),
    (".css", "text/css"),
    (".html", "text/html"),
    (".svg", "image/svg+xml"),
    (".map", "application/json"),
):
    mimetypes.add_type(mime, ext, strict=True)


class Handler(SimpleHTTPRequestHandler):
    """在标准处理器上加两件事：正确的 MIME、禁止缓存、明确的日志前缀。"""

    def guess_type(self, path: str) -> str:
        # 不让基类再回退到注册表：`add_type` 已经覆盖了需要的扩展名，
        # 这里显式再查一遍，保证 `.js` 不会在某种 Python 版本上又被
        # 注册表的值盖掉。
        ext = Path(path).suffix.lower()
        known = {
            ".js": "text/javascript",
            ".mjs": "text/javascript",
            ".wasm": "application/wasm",
        }
        if ext in known:
            return known[ext]
        return super().guess_type(path)

    def end_headers(self) -> None:
        # 开发时最忌讳浏览器拿缓存里的旧 wasm 跟新 HTML 配对，
        # 那会造出「改了代码却没生效」的假象。
        self.send_header("Cache-Control", "no-store, must-revalidate")
        super().end_headers()

    def log_message(self, fmt: str, *args: object) -> None:
        sys.stderr.write(f"[serve-web] {fmt % args}\n")


def main() -> int:
    default_root = Path(__file__).resolve().parent.parent / "web"

    parser = argparse.ArgumentParser(description="MIME 正确的 web/ 静态服务器")
    parser.add_argument("port", nargs="?", type=int, default=8080)
    parser.add_argument(
        "--root",
        type=Path,
        default=default_root,
        help=f"服务根目录（默认 {default_root}）",
    )
    args = parser.parse_args()

    root: Path = args.root.resolve()
    if not (root / "index.html").is_file():
        sys.stderr.write(f"错误：{root} 下没有 index.html，路径对吗？\n")
        return 1
    # **不写死产物名**：wasm-pack 的产物名跟随 crate 名
    # （`cube-web` → `cube_web.js`，历史的 `earth-viewer-wasm` →
    # `earth_viewer_wasm.js`）。只要 `pkg/` 下有任意 .js 就算构建好了。
    pkg_js = sorted((root / "pkg").glob("*.js")) if (root / "pkg").is_dir() else []
    if not pkg_js:
        sys.stderr.write(
            f"错误：{root}/pkg 下没有构建产物（*.js）。\n"
            "先构建，例如：wasm-pack build apps/cube-web --target web "
            "--out-dir ../../web-cube/pkg --dev\n"
        )
        return 1

    handler = functools.partial(Handler, directory=str(root))
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler)
    url = f"http://localhost:{args.port}"
    sys.stderr.write(
        f"[serve-web] 根目录 {root}\n"
        f"[serve-web] 打开 {url}   （需要 Chrome/Edge 113+ 且支持 WebGPU）\n"
        f"[serve-web] Ctrl+C 停止\n"
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        sys.stderr.write("\n[serve-web] 已停止\n")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
