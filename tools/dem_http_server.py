#!/usr/bin/env python3
"""给 Web 端地形验证用的合成 Terrarium DEM 瓦片服务器。

# 为什么自己生成而不是下载真实数据

依赖网络、依赖第三方服务可用性、还可能被限流。而这里要验证的是
**链路**：下载 → 解码 → `ingest_heights` → 网格重建 → 画面出现起伏。
用确定性的合成高程就能完整覆盖这条链路，而且结果可复现——同一组
参数永远生成同一张图，A/B 对比才有意义。

# 高程怎么造

每个瓦片按 `z/x/y` 播种，生成**脊状山脊**：把几个不同频率的正弦叠加
后取绝对值再反转，得到尖锐的山峰与低洼的谷地，比噪声更像山脉。
相邻瓦片共用一个基础频率，所以跨瓦片边界是连续的——否则接缝处会出现
断崖，看起来像"地形 bug"而不是"地形"。

# Terrarium 编码

    height = R * 256 + G + B / 256 - 32768

反解（给定 h）：

    v = (h + 32768) * 256      # 量化到 1/256 m
    R = floor(v / 65536)
    G = floor(v / 256) % 256
    B = v % 256

与 `earth-formats/src/terrain_rgb.rs::decode_terrarium_pixel` 严格互逆。

# 用法

    python tools/dem_http_server.py [port]
    # 页面：?dem=http://localhost:8098/{z}/{x}/{y}.png
"""

from __future__ import annotations

import argparse
import math
import sys
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SIZE = 256
# 高程幅度：±6000 m。珠峰 8848 m，这里不追求真实，只要起伏明显。
AMPLITUDE = 6000.0


def encode_terrarium(h: float) -> tuple[int, int, int]:
    """把米制高程编码成 Terrarium RGB。"""
    v = int(round((h + 32768.0) * 256.0))
    v = max(0, min(0xFFFFFF, v))
    return (v >> 16) & 0xFF, (v >> 8) & 0xFF, v & 0xFF


def height_at(z: int, x: int, y: int, px: int, py: int) -> float:
    """按瓦片坐标 + 像素位置算高程（米）。

    用**全局经纬度**而不是瓦片内局部坐标做输入：这样相邻瓦片在边界处
    取到相同的值，天然无缝。这是关键——用局部坐标会让每个瓦片都从 0 开始，
    边界处出现整齐的断崖。

    # 坐标系：Geographic（不是 XYZ）

    本项目用 **Geographic** 剖分，`tiles_at_level` 返回 `(2n, n)` ——
    经度方向是 2 倍列数，因为等距圆柱贴图是 2:1。所以 z=10 时
    合法范围是 x∈[0,2048)、y∈[0,1024)，**不是** x∈[0,1024)。

    这一点很容易搞错：按 XYZ 的 `1<<z` 校验会把合法的 x（例如 1685）
    判成越界，浏览器侧则表现为「地形瓦片全部 400」。
    """
    n = 1 << z
    nx, ny = n * 2, n
    # 像素中心对应的全局归一化坐标 (0..1)
    gx = (x + (px + 0.5) / SIZE) / nx
    gy = (y + (py + 0.5) / SIZE) / ny
    # 映射到弧度，让频率在不同层级下视觉一致
    lon = gx * 2.0 * math.pi
    lat = (0.5 - gy) * math.pi

    # 三组不同频率的正弦叠加，再取绝对值造出尖锐山脊。
    #
    # 频率要**跟着全局坐标**走（不是瓦片局部坐标），否则跨瓦片不连续。
    # 但全局频率也不能太高：z=2 时一张瓦片覆盖 90° 经度，256px 里要想
    # 看出几道山脊，角频率需要到 ~40 量级。这里取 12/34/82 三档叠加，
    # 在低层级也有可辨识的起伏。
    a = math.sin(lon * 12.0 + z) * math.cos(lat * 12.0)
    b = math.sin(lon * 34.0 - lat * 26.0) * 0.45
    c = math.sin(lon * 82.0 + lat * 58.0) * 0.18
    ridge = 1.0 - abs(a + b + c) / 1.63  # 0..1，脊线处接近 1

    # 再乘一个低频包络，让地形有"高原区"和"平原区"的分别
    envelope = 0.55 + 0.45 * math.sin(lon * 2.3 + 1.1) * math.cos(lat * 1.9)
    return (ridge * envelope * 2.0 - 0.75) * AMPLITUDE


def png_chunk(tag: bytes, data: bytes) -> bytes:
    return (
        len(data).to_bytes(4, "big")
        + tag
        + data
        + zlib.crc32(tag + data).to_bytes(4, "big")
    )


def render_tile(z: int, x: int, y: int) -> bytes:
    """生成一张 256×256 的 Terrarium PNG。"""
    raw = bytearray()
    for py in range(SIZE):
        raw.append(0)  # 每行的过滤类型：0 = None
        for px in range(SIZE):
            r, g, b = encode_terrarium(height_at(z, x, y, px, py))
            raw += bytes((r, g, b))

    ihdr = (
        SIZE.to_bytes(4, "big")
        + SIZE.to_bytes(4, "big")
        + bytes((8, 2, 0, 0, 0))  # 8 位、真彩 RGB、默认压缩/过滤/隔行
    )
    return (
        b"\x89PNG\r\n\x1a\n"
        + png_chunk(b"IHDR", ihdr)
        + png_chunk(b"IDAT", zlib.compress(bytes(raw), 6))
        + png_chunk(b"IEND", b"")
    )


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802 (http.server 约定)
        path = self.path.split("?", 1)[0]
        parts = [p for p in path.split("/") if p]
        if len(parts) != 3 or not parts[2].endswith(".png"):
            self.send_error(404, "expected /{z}/{x}/{y}.png")
            return
        try:
            z = int(parts[0])
            x = int(parts[1])
            y = int(parts[2][:-4])
        except ValueError:
            self.send_error(400, "bad coords")
            return
        n = 1 << z
        # Geographic 剖分：经度方向 2 倍列数，纬度方向 n 行。
        nx, ny = n * 2, n
        if not (0 <= z <= 14 and 0 <= x < nx and 0 <= y < ny):
            self.send_error(400, "coords out of range")
            return

        data = render_tile(z, x, y)
        self.send_response(200)
        self.send_header("Content-Type", "image/png")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        # 页面在 8080，这里是 8098，跨源；不放开会被 CORS 拦掉。
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, fmt: str, *args: object) -> None:
        sys.stderr.write("[dem-http] " + fmt % args + "\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("port", nargs="?", type=int, default=8098)
    args = ap.parse_args()
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"serving synthetic Terrarium DEM on http://127.0.0.1:{args.port}/{{z}}/{{x}}/{{y}}.png")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
