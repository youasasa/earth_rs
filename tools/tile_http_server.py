#!/usr/bin/env python3
"""最小的瓦片 HTTP 服务器：给 `EARTH_HTTP_FETCH=1` 做端到端验证。

只服务 PPM（P6），因为 Rust 侧的解码器不引入 JPEG/PNG 依赖。
按 `{z}/{x}/{y}` 生成**确定性的彩色瓦片**：颜色由 z/x/y 派生，
这样肉眼能立刻看出「瓦片错位」或「全部同一张」。

用法：
    python tools/tile_http_server.py [port] [--root DIR]

默认 8099 端口，路径 `/tiles/{z}/{x}/{y}.ppm`。
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

TILE = 128


def tile_bytes(z: int, x: int, y: int) -> bytes:
    """按 z/x/y 生成确定性的彩色 PPM 瓦片。

    颜色用哈希而非线性映射：相邻瓦片颜色差异大，拼接错位一眼可见。
    """
    digest = hashlib.sha256(f"{z}/{x}/{y}".encode()).digest()
    r, g, b = digest[0], digest[1], digest[2]
    header = f"P6\n{TILE} {TILE}\n255\n".encode()
    body = bytearray()
    for py in range(TILE):
        for px in range(TILE):
            # 加一点棋盘格，方便判断瓦片边界与朝向。
            check = 18 if ((px // 16 + py // 16) % 2 == 0) else 0
            body += bytes(
                (
                    min(255, r + check),
                    min(255, g + check),
                    min(255, b + check),
                )
            )
    return header + bytes(body)


class Handler(BaseHTTPRequestHandler):
    root: Path | None = None

    def do_GET(self) -> None:  # noqa: N802 (http.server 约定)
        path = self.path.split("?", 1)[0]
        if not path.startswith("/tiles/"):
            self.send_error(404, "not found")
            return
        rel = path[len("/tiles/") :]
        parts = rel.split("/")
        if len(parts) != 3 or not parts[2].endswith(".ppm"):
            self.send_error(400, "bad tile path")
            return
        try:
            z, x = int(parts[0]), int(parts[1])
            y = int(parts[2][: -len(".ppm")])
        except ValueError:
            self.send_error(400, "bad tile numbers")
            return

        if self.root is not None:
            f = self.root / f"{z}/{x}/{y}.ppm"
            if not f.is_file():
                self.send_error(404, "tile not on disk")
                return
            data = f.read_bytes()
        else:
            data = tile_bytes(z, x, y)

        self.send_response(200)
        self.send_header("Content-Type", "image/x-portable-pixmap")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        # CORS：Web 页面跑在 8080，瓦片跑在 8099，浏览器视为不同源。
        # 没有这个头，`fetch` 会被拦在 CORS 检查上——表现是**每个请求都
        # 失败**，而服务端日志里却是 200（浏览器根本不让脚本读响应）。
        # 这是开发用服务器，放开到 `*` 无妨。
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(data)

    def do_OPTIONS(self) -> None:  # noqa: N802 (http.server 约定)
        """预检请求。带自定义头的跨源请求会先发 OPTIONS。"""
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "*")
        self.send_header("Access-Control-Max-Age", "600")
        self.end_headers()

    def log_message(self, fmt: str, *args) -> None:
        # 只打印简要请求行，避免刷屏。
        sys.stderr.write("[tile-http] " + fmt % args + "\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("port", nargs="?", type=int, default=8099)
    ap.add_argument("--root", type=Path, default=None)
    args = ap.parse_args()

    Handler.root = args.root
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"serving tiles on http://127.0.0.1:{args.port}/tiles/{{z}}/{{x}}/{{y}}.ppm")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
