#!/usr/bin/env python3
"""按瓦片批量下载在线影像，解码 JPEG 并写成 earth_rs 可读的 P6 PPM。

数据源
------
Esri World Imagery（ArcGIS Server `MapServer/tile/{z}/{y}/{x}`，Web Mercator）：

    https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/3/2/1

服务公开、无需 API key；请保持低请求量并设置可识别的 User-Agent。
影像 © Esri, Maxar, Earthstar Geographics 等贡献者，仅用于本地渲染演示。

为什么放在 Python 侧
--------------------
earth_rs 的核心 crate 保持纯 CPU、零新增依赖，wasm32 也要能编译。
HTTP 与 JPEG 解码属于平台 I/O，交给本脚本（Pillow 已用于整幅影像），
Rust 侧只读磁盘缓存、拼 mosaic、重投影。这与 Cesium 把
`ImageryProvider.requestImage` 委托给浏览器 `Resource` 的分工一致。

输入格式
--------
一个 TSV 文件，每行两段：

    <瓦片相对路径>\t<URL>

相对路径由 `TileId::to_path()` 生成（例如 `web-mercator/L3/X2/Y1`），
脚本在 `<root>/<path>.ppm` 写出。路径不含用户输入，不存在穿越风险。

用法
----
    python tools/fetch_tiles.py <spec.tsv> <cache_root> [timeout_seconds]

单次 HTTP 超时会被钳到 [1, 20] 秒，遵守项目的等待上限约定。
依赖：Pillow（`pip install pillow`）。
"""

from __future__ import annotations

import concurrent.futures
import io
import sys
import urllib.request
from pathlib import Path

from PIL import Image

USER_AGENT = "earth_rs/0.1 (local rendering demo; low-volume tile fetch)"
MAX_WORKERS = 6


def fetch_one(root: Path, rel: str, url: str, timeout: int) -> tuple[str, str]:
    """下载并解码一张瓦片，返回 (状态, 相对路径)。"""
    out = root / f"{rel}.ppm"
    if out.is_file():
        return ("cached", rel)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read()
        img = Image.open(io.BytesIO(body)).convert("RGB")
    except Exception as exc:  # noqa: BLE001 - 单张失败不应中断整批
        return (f"err:{type(exc).__name__}:{exc}", rel)

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    try:
        with tmp.open("wb") as f:
            f.write(f"P6\n{img.width} {img.height}\n255\n".encode("ascii"))
            f.write(img.tobytes())
        if out.exists():
            out.unlink()
        tmp.rename(out)
    except Exception as exc:  # noqa: BLE001
        return (f"write_err:{exc}", rel)
    return ("ok", rel)


def main() -> int:
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    spec = Path(sys.argv[1])
    root = Path(sys.argv[2])
    timeout = min(max(int(sys.argv[3]) if len(sys.argv) > 3 else 12, 1), 20)
    if not spec.is_file():
        print(f"spec 文件不存在：{spec}", file=sys.stderr)
        return 2

    items: list[tuple[str, str]] = []
    for line in spec.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.split("\t", 1)
        if len(parts) != 2:
            print(f"忽略非法行：{line[:80]}", file=sys.stderr)
            continue
        items.append((parts[0], parts[1]))

    root.mkdir(parents=True, exist_ok=True)
    print(f"在线瓦片：{len(items)} 张待取，根目录 {root}，单次超时 {timeout}s")
    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        results = list(
            pool.map(lambda it: fetch_one(root, it[0], it[1], timeout), items)
        )

    ok = sum(1 for s, _ in results if s == "ok")
    cached = sum(1 for s, _ in results if s == "cached")
    failed = [(s, p) for s, p in results if s not in ("ok", "cached")]
    print(f"  新下载 {ok} 张 / 命中缓存 {cached} 张 / 失败 {len(failed)} 张")
    for s, p in failed[:8]:
        print(f"  失败 {p}: {s}", file=sys.stderr)
    if len(failed) > 8:
        print(f"  ...另有 {len(failed) - 8} 张失败", file=sys.stderr)
    print("数据来源：Esri World Imagery — 仅限本地演示，请遵守服务条款并保留署名")
    # 部分失败不是致命错误：earth_rs 会保留离线裁切的占位影像。
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
