#!/usr/bin/env python3
"""生成一套自包含的 3D Tiles 测试数据（tileset.json + b3dm + 内嵌 glb）。

# 为什么需要

`assets/tileset_demo/tileset.json` 引用 `${L3}/25000.b3dm`，但仓库里
**没有对应的 b3dm 文件**（第三方数据不随代码发布）。要验证 Web 端的
3D Tiles 链路（下载 → 解析 b3dm → 解出 glTF → 生成网格 → 渲染），
必须有一份能真正解析成功的内容。

这里手工构造最小但**完全合规**的 b3dm：
  - 28 字节头（magic `b3dm`、版本、byteLength、FT/FTJSON/BT/BTJSON 长度）
  - Feature Table JSON：`{"BATCH_LENGTH":0}`（0 表示没有逐要素属性）
  - 内嵌一个 glTF 2.0 二进制容器（GLB），几何是一个盒子

# 坐标

每个 b3dm 放一个盒子在 **ECEF 坐标**（地心直角坐标）附近，通过
`tileset.json` 的 RTC_CENTER 或 tile transform 定位到地表。这里用
最简单的方式：glTF 顶点直接写 ECEF 坐标（b3dm 允许这样，虽然精度
不如 RTC_CENTER；对几百米大小的演示几何完全够用）。

# 用法

    python tools/make_tiles3d_demo.py [输出目录]
    # 默认 assets/tileset_web/
    # 页面：?tileset=http://localhost:8080/tiles3d/tileset.json
"""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

# --- GLB 构造 --------------------------------------------------------------

def make_box_glb(center: tuple[float, float, float], size: float, color: tuple[float, float, float]) -> bytes:
    """构造一个只含一个盒子的 GLB（glTF 2.0 二进制）。

    盒子用 12 个三角形（6 面 × 2）显式写出，不用索引——
    索引版要多一个 bufferView，而这里追求的是「最小可解析」。
    """
    cx, cy, cz = center
    h = size / 2.0
    # 8 个角点
    corners = [
        (cx - h, cy - h, cz - h), (cx + h, cy - h, cz - h),
        (cx + h, cy + h, cz - h), (cx - h, cy + h, cz - h),
        (cx - h, cy - h, cz + h), (cx + h, cy - h, cz + h),
        (cx + h, cy + h, cz + h), (cx - h, cy + h, cz + h),
    ]
    # 6 个面，每面 2 个三角形（逆时针，从外部看）
    faces = [
        (0, 1, 2), (0, 2, 3),  # -Z
        (4, 6, 5), (4, 7, 6),  # +Z
        (0, 4, 5), (0, 5, 1),  # -Y
        (3, 2, 6), (3, 6, 7),  # +Y
        (0, 3, 7), (0, 7, 4),  # -X
        (1, 5, 6), (1, 6, 2),  # +X
    ]

    positions: list[float] = []
    normals: list[float] = []
    for a, b, c in faces:
        pa, pb, pc = corners[a], corners[b], corners[c]
        # 面法线 = (pb-pa) × (pc-pa)，归一化
        ux, uy, uz = (pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2])
        vx, vy, vz = (pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2])
        nx, ny, nz = (uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx)
        ln = (nx * nx + ny * ny + nz * nz) ** 0.5 or 1.0
        nx, ny, nz = nx / ln, ny / ln, nz / ln
        for p in (pa, pb, pc):
            positions.extend(p)
            normals.extend((nx, ny, nz))

    pos_bytes = struct.pack(f"<{len(positions)}f", *positions)
    nrm_bytes = struct.pack(f"<{len(normals)}f", *normals)
    # 4 字节对齐
    while len(pos_bytes) % 4:
        pos_bytes += b"\x00"
    while len(nrm_bytes) % 4:
        nrm_bytes += b"\x00"
    blob = pos_bytes + nrm_bytes
    while len(blob) % 4:
        blob += b"\x00"

    vertex_count = len(positions) // 3
    gltf = {
        "asset": {"version": "2.0", "generator": "earth_rs demo"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{
            "primitives": [{
                "attributes": {"POSITION": 0, "NORMAL": 1},
                "mode": 4,
            }]
        }],
        "materials": [{
            "pbrMetallicRoughness": {
                "baseColorFactor": [color[0], color[1], color[2], 1.0],
                "metallicFactor": 0.0,
                "roughnessFactor": 0.9,
            }
        }],
        "buffers": [{"byteLength": len(blob)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(pos_bytes), "target": 34962},
            {"buffer": 0, "byteOffset": len(pos_bytes), "byteLength": len(nrm_bytes), "target": 34962},
        ],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": vertex_count,
                "type": "VEC3",
                "min": [min(c[0] for c in corners), min(c[1] for c in corners), min(c[2] for c in corners)],
                "max": [max(c[0] for c in corners), max(c[1] for c in corners), max(c[2] for c in corners)],
            },
            {
                "bufferView": 1,
                "componentType": 5126,
                "count": vertex_count,
                "type": "VEC3",
            },
        ],
    }
    # 材质挂上去（注意 primitives 里要引用）
    gltf["meshes"][0]["primitives"][0]["material"] = 0

    json_bytes = json.dumps(gltf, separators=(",", ":")).encode()
    while len(json_bytes) % 4:
        json_bytes += b" "

    # GLB 容器
    chunk0 = struct.pack("<I", len(json_bytes)) + b"JSON" + json_bytes
    chunk1 = struct.pack("<I", len(blob)) + b"BIN\x00" + blob
    body = chunk0 + chunk1
    header = b"glTF" + struct.pack("<II", 2, 12 + len(body))
    return header + body


def make_b3dm(glb: bytes) -> bytes:
    """把 GLB 包进 b3dm 容器（28 字节头）。"""
    ft_json = json.dumps({"BATCH_LENGTH": 0}, separators=(",", ":")).encode()
    while len(ft_json) % 8:
        ft_json += b" "
    # 头部之后各段都要 8 字节对齐
    header_len = 28
    bt_json = b""
    total = header_len + len(ft_json) + len(glb) + len(bt_json)
    header = (
        b"b3dm"
        + struct.pack("<I", 1)          # version
        + struct.pack("<I", total)      # byteLength
        + struct.pack("<I", len(ft_json))
        + struct.pack("<I", 0)          # featureTableBinaryByteLength
        + struct.pack("<I", len(bt_json))
        + struct.pack("<I", 0)          # batchTableBinaryByteLength
    )
    return header + ft_json + glb


# --- tileset 构造 ----------------------------------------------------------

def ecef(lon_deg: float, lat_deg: float, height: float) -> tuple[float, float, float]:
    """经纬度 → ECEF（WGS84）。"""
    import math

    a = 6378137.0
    f = 1 / 298.257223563
    e2 = f * (2 - f)
    lon = math.radians(lon_deg)
    lat = math.radians(lat_deg)
    sin_lat, cos_lat = math.sin(lat), math.cos(lat)
    n = a / math.sqrt(1 - e2 * sin_lat * sin_lat)
    x = (n + height) * cos_lat * math.cos(lon)
    y = (n + height) * cos_lat * math.sin(lon)
    z = (n * (1 - e2) + height) * sin_lat
    return (x, y, z)


def main() -> int:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("assets/tileset_web")
    root.mkdir(parents=True, exist_ok=True)
    content_dir = root
    content_dir.mkdir(parents=True, exist_ok=True)

    # 三个不同颜色的盒子，**拉开距离**摆放。
    #
    # 早先三个盒子经度只差 0.2°（约 18 km），而尺寸是 100~140 万米——
    # 它们完全重叠在一起，绿盒与蓝盒被红盒整个盖住，画面上看起来
    # 只有"一个方块"，而且颜色是三者叠出来的灰蓝。想验证"每个模型有
    # 自己的材质色"时会被这个假象误导。
    #
    # 现在按经度 100°、60°、115° 分开，间距数千公里，三个盒子在全球
    # 视图下各自可见。
    #
    # 高度 800 km、尺寸 100~140 万米：全球视图下约几十像素，一眼可见。
    # 真实数据当然贴着地表，但演示需要"看得见"——埋在地表下或者只有
    # 几米大小的盒子，在 2400 万米的视距下就是亚像素，等于没画。
    specs = [
        ("red.b3dm", (100.0, 40.0), 1.2e6, (0.9, 0.15, 0.15)),
        ("green.b3dm", (60.0, 20.0), 1.0e6, (0.15, 0.85, 0.25)),
        ("blue.b3dm", (115.0, -10.0), 1.4e6, (0.2, 0.4, 0.95)),
    ]
    children = []
    for name, (lon, lat), size, color in specs:
        c = ecef(lon, lat, 8.0e5)
        glb = make_box_glb(c, size, color)
        b3dm = make_b3dm(glb)
        (content_dir / name).write_bytes(b3dm)
        # 包围盒：盒子半径 size/2，用 box 描述（中心 + 三个半轴向量）
        h = size / 2.0 * 1.5
        children.append({
            "boundingVolume": {
                "box": [c[0], c[1], c[2], h, 0, 0, 0, h, 0, 0, 0, h]
            },
            "geometricError": 0,
            "content": {"uri": name},
        })
        print(f"  {name}: {len(b3dm)} 字节，ECEF ({c[0]:.0f}, {c[1]:.0f}, {c[2]:.0f})")

    tileset = {
        "asset": {"version": "1.0", "generator": "earth_rs demo"},
        # 根节点覆盖整个地球：这样任何视角下都不会因包围体剔除而消失。
        "geometricError": 1.0e7,
        "root": {
            "boundingVolume": {"sphere": [0.0, 0.0, 0.0, 1.0e7]},
            "geometricError": 1.0e6,
            "refine": "ADD",
            "children": children,
        },
    }
    (root / "tileset.json").write_text(
        json.dumps(tileset, indent=2), encoding="utf-8"
    )
    print(f"生成完成：{root}/tileset.json + {len(specs)} 个 b3dm")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
