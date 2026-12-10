#!/usr/bin/env python3
"""从在线 GIS 服务获取全球影像，转换为 earth_rs 球面 UV 可直接采样的纹理。

数据源
------
Esri World Imagery（ArcGIS Server `export` 接口，EPSG:4326 直出）：

    https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/export

影像 © Esri, Maxar, Earthstar Geographics 等贡献者，仅用于本地渲染演示。
公开服务无需 API key；请保持低请求量，并设置可识别的 User-Agent。
本脚本**一次请求**拿整幅图，不批量抓瓦片。

为什么要后处理
--------------
1. **半幅平移**：`sphere.rs` 定义 `u = lon / 360°`，`u=0` 是本初子午线；
   而标准等距圆柱地图 `x=0` 对应 180° 经线。直接贴会让地球整体转 180°。
   把左右半幅交换后，`tex(u)` 正好落在 `lon = u·360°` 的地物上。

2. **极区补白**：World_Imagery 是 Web Mercator 服务，覆盖到 ±85.0511°，
   导出的 4326 图在最上/最下若干行是纯黑。球面网格覆盖到 ±90°，
   必须把黑边填成冰盖色，否则两极会出现黑环。

输出
----
P6 PPM（RGB，8 bit）。选它是因为 Rust 侧可以零依赖自写解析，
与 `earth-viewer` 输出 PPM 的做法一致；不引入 png/jpeg 解码 crate。

用法
----
    python tools/fetch_imagery.py                      # 默认 2048x1024
    python tools/fetch_imagery.py --size 4096 2048
    python tools/fetch_imagery.py --out assets/my.ppm

依赖：Pillow（`pip install pillow`）。仅用于 JPEG 解码，Rust 侧无依赖。
"""

from __future__ import annotations

import argparse
import io
import sys
import urllib.request
from pathlib import Path

from PIL import Image

EXPORT_URL = (
    "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/export"
)
USER_AGENT = "earth_rs/0.1 (local rendering demo; low-volume)"
ICE = (232, 239, 245)
# 黑边判定：三个通道都很暗。深海约 (19, 65, 66)，不会被误判。
BLACK_MAX = 24
# 只检查上下各 6% 的行，避免把中低纬的暗色地物当成极区黑边。
POLAR_FRACTION = 0.06


def fetch(width: int, height: int, timeout: int) -> Image.Image:
    url = (
        f"{EXPORT_URL}?bbox=-180,-90,180,90&bboxSR=4326"
        f"&size={width},{height}&imageSR=4326&format=jpg&f=image"
    )
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read()
    img = Image.open(io.BytesIO(body)).convert("RGB")
    if img.size != (width, height):
        print(f"警告：服务返回 {img.size}，期望 {(width, height)}", file=sys.stderr)
    return img


def align_to_sphere_uv(img: Image.Image) -> Image.Image:
    """左右半幅交换，使 x=0 对应 0° 经线（与 sphere.rs 的 u 定义一致）。"""
    w, h = img.size
    half = w // 2
    if half * 2 != w:
        raise ValueError("影像宽度必须为偶数，才能整幅平移半个地球")
    out = Image.new("RGB", (w, h))
    out.paste(img.crop((half, 0, w, h)), (0, 0))  # 东半球 → 左半
    out.paste(img.crop((0, 0, half, h)), (half, 0))  # 西半球 → 右半
    return out


def fill_polar_black(img: Image.Image) -> int:
    """把极区黑边填成冰盖色，返回替换的像素数。"""
    w, h = img.size
    band = max(1, int(h * POLAR_FRACTION))
    px = img.load()
    replaced = 0
    for y in list(range(0, band)) + list(range(h - band, h)):
        for x in range(w):
            r, g, b = px[x, y]
            if max(r, g, b) < BLACK_MAX:
                px[x, y] = ICE
                replaced += 1
    return replaced


def write_ppm(img: Image.Image, path: Path) -> None:
    w, h = img.size
    with path.open("wb") as f:
        f.write(f"P6\n{w} {h}\n255\n".encode("ascii"))
        f.write(img.tobytes())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", nargs=2, type=int, metavar=("W", "H"),
                        default=[2048, 1024], help="输出尺寸（默认 2048 1024）")
    parser.add_argument("--out", type=Path,
                        default=Path("assets/earth_equirect.ppm"),
                        help="输出 PPM 路径")
    parser.add_argument("--timeout", type=int, default=15,
                        help="单次 HTTP 超时秒数（上限 20）")
    args = parser.parse_args()

    width, height = args.size
    timeout = min(max(args.timeout, 1), 20)  # 遵守「单次等待不超过 20 秒」
    if width < 2 or height < 2 or width % 2 != 0:
        parser.error("尺寸必须为正偶数宽、至少 2 高")

    print(f"请求在线影像：{width}x{height} EPSG:4326（超时 {timeout}s）")
    try:
        img = fetch(width, height, timeout)
    except Exception as exc:  # noqa: BLE001 - 网络错误统一给可读提示
        print(f"获取失败：{exc}", file=sys.stderr)
        print("离线时 earth_rs 会自动回退到程序化底图，不影响编译与测试。",
              file=sys.stderr)
        return 1

    img = align_to_sphere_uv(img)
    replaced = fill_polar_black(img)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_ppm(img, args.out)

    print(f"半幅平移完成：x=0 对应 0° 经线")
    print(f"极区补白：{replaced} 像素")
    print(f"已写出 {args.out}（{args.out.stat().st_size} 字节，P6 RGB）")
    print("数据来源：Esri World Imagery — 仅限本地演示，请遵守服务条款并保留署名")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
