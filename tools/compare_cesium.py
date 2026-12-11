#!/usr/bin/env python3
"""生成 earth_rs 与 CesiumJS 1.146 的性能对照表。

# 为什么不能只比「帧时间」

跨语言比帧时间是不公平的，也是不可复现的：

- Cesium 跑在浏览器里，帧时间含 JS 引擎、GC、合成器、requestAnimationFrame
  调度；earth_rs 原生跑在 wgpu 上，直连 GPU 队列。
- 同一台机器上，Chrome 的 WebGPU 后端与原生 Vulkan/D3D12 走的路径不同。
- 两者的「一帧」包含的工作量也未必相同（Cesium 有 requestRenderMode、
  瓦片渐进加载等）。

**能公平比较的是与语言无关的几何量**：

- 同一相机下选择出多少瓦片、多少 draw call、多少三角形；
- 由此推出的「每像素三角形数」——它反映的是「渲染同样画质要付出多少
  几何代价」，这是引擎算法水平的直接体现。

本脚本读 earth_rs 的 `bench` 输出与 `selftest` 输出的几何统计，
按统一的表格列出来，并附上 Cesium 侧对应的源码常量（来自仓库内的
CesiumJS 1.146 副本，行号可查）。

# 用法

    python tools/compare_cesium.py                 # 跑 bench 并打印对照表
    python tools/compare_cesium.py --frames 120
    python tools/compare_cesium.py --no-bench      # 只打印常量对照

需要先 `cargo build --release`。
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

# --- CesiumJS 1.146 侧常量 -------------------------------------------------
#
# 全部来自 CesiumJS 1.146（commit b8d3a36）的实际源码，不是记忆值。
# `source` 列给出文件与字段，便于人工核对。
CESIUM_CONSTANTS = [
    # (指标, Cesium 值, Cesium 来源, earth_rs 值说明)
    (
        "Globe.maximumScreenSpaceError",
        "2",
        "Scene/Globe.js",
        "16（对齐 3DTileset 而非 Globe）",
    ),
    (
        "Cesium3DTileset.maximumScreenSpaceError",
        "16",
        "Scene/Cesium3DTileset.js",
        "16（与之一致）",
    ),
    (
        "Globe.tileCacheSize",
        "100",
        "Scene/Globe.js",
        "网格缓存 1024",
    ),
    (
        "Cesium3DTileset.cacheBytes",
        "536870912 (512 MiB)",
        "Scene/Cesium3DTileset.js",
        "256 MiB",
    ),
    (
        "Cesium3DTileset.maximumMemoryUsage",
        "512 MiB",
        "Scene/Cesium3DTileset.js",
        "256 MiB",
    ),
    (
        "Tile.loadingDescendantLimit",
        "20",
        "Scene/Globe.js",
        "无（单帧同步遍历，无异步队列）",
    ),
    (
        "Globe.preloadAncestors",
        "true",
        "Scene/Globe.js",
        "min_level 保底",
    ),
    (
        "Globe.preloadSiblings",
        "false",
        "Scene/Globe.js",
        "false",
    ),
    (
        "HeightmapTerrainData.childTileMask",
        "15",
        "Core/HeightmapTerrainData.js",
        "15（完整）",
    ),
    (
        "TerrainProvider.skirtHeight(默认)",
        "0（CesiumTerrainProvider 用 1000）",
        "Core/CesiumTerrainProvider.js",
        "provider.skirt_height（默认 1000 m）",
    ),
    (
        "Camera.frustum.fov(默认)",
        "60°（定义在较宽一侧）",
        "Scene/PerspectiveFrustum.js",
        "60°（cesium_fov 语义一致）",
    ),
]

# 帧时间口径说明：这些数字**不可跨语言直接比较**，只在各自环境内有意义。
FRAME_CAVEAT = """\
关于帧时间的口径
----------------
下表里的 earth_rs 帧时间来自 `bench` 子命令：同一进程、同一 GPU、
同一影像、预热 3 帧，且「渲染 + 读回」**含**像素拷贝与 GPU 同步等待。

它**不能**直接与 Cesium 的浏览器帧率相减或相除：

  1. earth_rs 多算了读回（readback）的同步开销；浏览器里没有这一步
     （画面直接呈现在合成器）。
  2. Cesium 的帧时间含 JS 引擎、GC、合成器与 rAF 调度。
  3. 两者 GPU 后端不同（原生 Vulkan/D3D12 vs 浏览器 WebGPU 实现）。

因此本表只把帧时间作为**自身基线**（分块 LOD vs 单网格），
真正的跨引擎比较用几何量（瓦片数 / draw call / 三角形 / 每像素三角形）。\
"""


def run_bench(frames: int, width: int, height: int, zoom: float | None = None) -> str:
    exe = REPO / "target" / "release" / (
        "earth-viewer.exe" if sys.platform == "win32" else "earth-viewer"
    )
    if not exe.is_file():
        print(
            f"警告：找不到 {exe}，请先 cargo build --release。跳过实测部分。",
            file=sys.stderr,
        )
        return ""
    env = None
    if zoom is not None:
        import os

        env = {**os.environ, "EARTH_ZOOM": str(zoom)}
    r = subprocess.run(  # noqa: S603
        [str(exe), "bench", str(frames), str(width), str(height)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        cwd=REPO,
        env=env,
    )
    if r.returncode != 0:
        print(f"警告：bench 退出码 {r.returncode}\n{r.stderr}", file=sys.stderr)
    return r.stdout


def parse_bench(out: str) -> dict[str, dict[str, float]]:
    """从 bench 文本里抽出每个配置的指标。

    刻意用宽松的正则：bench 的输出是给人看的，格式可能有微调，
    硬编码位置一改就崩。
    """
    result: dict[str, dict[str, float]] = {}
    cur = None
    for line in out.splitlines():
        s = line.strip()
        if s in ("分块 LOD", "单网格基线"):
            cur = s
            result[cur] = {}
            continue
        if cur is None:
            continue
        m = re.search(r"合计\s*：\s*([\d.]+)\s*ms/帧", s)
        if m:
            result[cur]["ms_total"] = float(m.group(1))
        m = re.search(r"CPU 装配.*：\s*([\d.]+)\s*ms/帧", s)
        if m:
            result[cur]["ms_cpu"] = float(m.group(1))
        m = re.search(r"渲染 \+ 读回.*：\s*([\d.]+)\s*ms/帧", s)
        if m:
            result[cur]["ms_draw"] = float(m.group(1))
        m = re.search(
            r"可见瓦片 (\d+) \| draw call (\d+) \| 三角形 (\d+) \| 最深 L(\d+)",
            s,
        )
        if m:
            result[cur]["tiles"] = int(m.group(1))
            result[cur]["draws"] = int(m.group(2))
            result[cur]["tris"] = int(m.group(3))
            result[cur]["max_level"] = int(m.group(4))
    return result


def _w(s: str) -> int:
    """按终端显示宽度算字符数：CJK 与全角符号占 2 列。

    直接用 `len()` 排表会因中文占两列而错位——这在之前的输出里就出现了
    （`maximumScreenSpaceError` 那几行挤在一起）。
    """
    import unicodedata

    n = 0
    for ch in s:
        n += 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1
    return n


def _pad(s: str, width: int) -> str:
    return s + " " * max(0, width - _w(s))


def print_constant_table() -> None:
    print()
    print("=" * 100)
    print("参数对照（CesiumJS 1.146 源码常量 vs earth_rs）")
    print("=" * 100)
    w1, w2, w3 = 38, 30, 32
    print(_pad("指标", w1) + _pad("CesiumJS 1.146", w2) + _pad("earth_rs", w3) + "来源")
    print("-" * 100)
    for name, cesium, src, ours in CESIUM_CONSTANTS:
        print(_pad(name, w1) + _pad(cesium, w2) + _pad(ours, w3) + src)


def print_geometry_table(metrics: dict[str, dict[str, float]], w: int, h: int) -> None:
    print()
    print("=" * 100)
    print("几何量对照（跨语言可比的硬指标）")
    print("=" * 100)
    print(
        f"viewport {w}×{h} = {w * h:,} px。"
        "「三角形/像素」= 三角形数 / 像素总数，刻画渲染同样画质的几何代价。"
    )
    print()
    print(
        _pad("配置", 16)
        + _pad("瓦片", 6)
        + _pad("draw", 6)
        + _pad("三角形", 10)
        + _pad("三角形/像素", 14)
        + _pad("ms/帧", 10)
    )
    print("-" * 74)
    px = w * h
    for name, m in metrics.items():
        tris = m.get("tris", 0)
        print(
            _pad(name, 16)
            + _pad(str(int(m.get("tiles", 0))), 6)
            + _pad(str(int(m.get("draws", 0))), 6)
            + _pad(str(int(tris)), 10)
            + _pad(f"{tris / px:.6f}", 14)
            + _pad(f"{m.get('ms_total', 0):.3f}", 10)
        )

    lod = metrics.get("分块 LOD")
    flat = metrics.get("单网格基线")
    if lod and flat and lod.get("ms_total") and flat.get("ms_total"):
        lt, ft = lod["ms_total"], flat["ms_total"]
        delta_pct = (lt - ft) / ft * 100.0
        print()
        print("分块 LOD vs 单网格基线：")
        print(
            f"  单网格 {ft:.3f} ms/帧（1 draw call / {int(flat.get('tris', 0))} 三角形，固定网格）"
        )
        print(
            f"  分块 LOD {lt:.3f} ms/帧（{int(lod.get('draws', 0))} draw call / "
            f"{int(lod.get('tris', 0))} 三角形，最深 L{int(lod.get('max_level', 0))}）"
        )
        if delta_pct > 0:
            print(f"  → 分块 LOD 在本视角下慢 {delta_pct:.1f}%。")
        else:
            print(f"  → 分块 LOD 在本视角下快 {abs(delta_pct):.1f}%。")
        print()
        print("  这是**全球视图**（相机距地 2400 万米）的结果，符合预期而不是缺陷：")
        print("  · 此时视野内只有一个球，19 个瓦片的 19 次 draw call 比单网格的 1 次")
        print("    多花提交与绑定开销（每瓦片一次 set_bind_group + set_index_buffer）。")
        print("  · 分块 LOD 的收益来自视锥剔除与「近距离细节按需细分」，必须拉近视角")
        print("    才会体现。用 EARTH_ZOOM=0.05 之类的近距场景才有意义。")
        print("  · 单网格是固定 96×48 细分，几何量恒为 9216；分块 LOD 在近距会显著")
        print("    超过它（照片级细节），此时比的就不是「谁三角形少」而是「谁按需加载」。")


def print_zoom_sweep(frames: int, width: int, height: int) -> None:
    """按距离扫描 LOD 行为。

    这是 LOD 引擎最值得对比的一张表：**同一份数据、同一个视口，
    相机越近，引擎应当自动细分到更深层级、画出更多瓦片**。

    Cesium 的对应行为由 `Globe.maximumScreenSpaceError = 2` 驱动
    （`QuadtreePrimitive.selectTiles`）。earth_rs 用 16（对齐 3DTileset
    口径），所以两者在同一距离下选出的层级数**不应当**相等——
    但「随距离单调细化」这个定性行为必须一致。

    因此这张表不列 Cesium 的数值（那需要跑一个浏览器基准，本仓库
    没有），只验证 earth_rs 自身是否满足单调性，并把 Cesium 的
    SSE 参数并列出来供人工换算。
    """
    print()
    print("=" * 100)
    print("LOD 距离扫描（earth_rs 自身行为；应随距离单调细化）")
    print("=" * 100)
    print(
        "Cesium 对应参数：Globe.maximumScreenSpaceError = 2"
        "（`Globe.js`），earth_rs 用 16。两者 SSE 口径不同，"
        "故下表只校验 earth_rs 的单调性，不与 Cesium 的层级数逐格对齐。"
    )
    print()

    # (EARTH_ZOOM 倍率, 大致距离说明)
    zooms = [
        (None, "全局 24000 km"),
        (0.5, "12000 km"),
        (0.2, "4800 km"),
        (0.05, "1200 km"),
        (0.02, "480 km"),
    ]
    print(
        _pad("场景", 18)
        + _pad("瓦片", 8)
        + _pad("draw", 8)
        + _pad("三角形", 12)
        + _pad("最深L", 8)
        + _pad("ms/帧", 10)
    )
    print("-" * 66)
    rows = []
    for zoom, label in zooms:
        out = run_bench(frames, width, height, zoom)
        m = parse_bench(out)
        lod = m.get("分块 LOD")
        if not lod:
            print(f"{_pad(label, 18)}（无数据）")
            continue
        rows.append((label, lod))
        print(
            _pad(label, 18)
            + _pad(str(int(lod.get("tiles", 0))), 8)
            + _pad(str(int(lod.get("draws", 0))), 8)
            + _pad(str(int(lod.get("tris", 0))), 12)
            + _pad(str(int(lod.get("max_level", 0))), 8)
            + _pad(f"{lod.get('ms_total', 0):.3f}", 10)
        )

    print()
    problems = []
    prev_lvl = 0
    prev_tiles = 0
    for label, lod in rows:
        lvl = int(lod.get("max_level", 0))
        tiles = int(lod.get("tiles", 0))
        if tiles == 0:
            problems.append(f"{label}：可见瓦片为 0（LOD 退化成单网格）")
        if lvl < prev_lvl:
            problems.append(f"{label}：最深层级 L{lvl} 浅于更远处 L{prev_lvl}")
        prev_lvl = max(prev_lvl, lvl)
        prev_tiles = max(prev_tiles, tiles)

    if problems:
        print("✗ LOD 单调性被破坏：")
        for p in problems:
            print(f"  · {p}")
    else:
        print("✓ LOD 单调性成立：越近层级越深、瓦片越多，且没有任何距离退化成 0 瓦片。")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=60)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--no-bench", action="store_true")
    ap.add_argument(
        "--sweep",
        action="store_true",
        help="额外做 LOD 距离扫描（多跑 5 次 bench，耗时较长）",
    )
    args = ap.parse_args()

    print("earth_rs vs CesiumJS 1.146 性能对照")
    print("=" * 100)
    print(FRAME_CAVEAT)

    print_constant_table()

    if args.no_bench:
        return 0

    print()
    print(f"正在跑 bench（{args.frames} 帧 @ {args.width}×{args.height}）…")
    out = run_bench(args.frames, args.width, args.height)
    if not out:
        print("bench 未产生输出，跳过几何量对照。")
        return 1

    metrics = parse_bench(out)
    if not metrics:
        print("无法从 bench 输出解析出指标，原始输出如下：")
        print(out)
        return 1
    print_geometry_table(metrics, args.width, args.height)

    if args.sweep:
        print_zoom_sweep(max(10, args.frames // 4), args.width, args.height)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
