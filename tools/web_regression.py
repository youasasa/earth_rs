#!/usr/bin/env python3
"""Web 端像素级回归基线：固定机位截图 + 与基线/参考图对比。

# 为什么需要它

本项目有大批「按像素差异判定」的原生测试，但**原生 wgpu 与浏览器
WebGPU 的行为并不一致**。实际踩过的例子：

- `textureSample` 在非一致控制流里：DX12/Vulkan 容忍，Chrome/Tint
  直接判 shader 编译失败 -> 整幅全黑，而 845 条原生测试全绿。
- Surface 格式（浏览器可能只给 `Bgra8Unorm`，没有 sRGB）、
  `on_uncaptured_error` 的可见性、`block_on` 可用性，三端都不同。

这些失败模式**只有真的在浏览器里画一帧才能发现**。所以这里建一条
可重复的回归线：固定机位 -> 截图 -> 与基线比 -> 差异超阈值就失败。

# 与 Cesium 的对比是「结构性」的

`--reference` 可以指向 Cesium Sandcastle 在同一机位下的截图。两者
**不该逐像素一致**（影像数据源、光照模型、大气参数都不同）。所以比
的是对数据源不敏感、但对「没画出来 / 画歪了 / 比例错了」敏感的量：

- 非背景覆盖率（地球在画面里占多大）
- 平均亮度（有没有整体变黑或双重 gamma）
- 地球轮廓的归一化包围盒（位置与尺寸）

# 用法

    # 建立基线
    python tools/web_regression.py --url "http://localhost:8080/" --save

    # 回归对比
    python tools/web_regression.py --url "http://localhost:8080/"

    # 顺带和 Cesium 参考图比结构
    python tools/web_regression.py --url "..." --reference cesium_beijing.png
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
BASE_DIR = ROOT / "tests" / "web_baseline"
SHOT_TOOL = Path(__file__).resolve().parent / "web_screenshot.py"

# 固定机位：北京，俯仰 60°，距离 1.2e7 m。
#
# # 为什么是这组数
#
# - **北京**：陆地/海洋混合。纯海洋视角看不出贴图错位与海岸线对齐问题。
# - **pitch 60°**：斜视才能同时看到地平线与地表。垂直俯视时 LOD 与
#   地平线剔除的 bug 测不出来（项目记忆：测 LOD 必须用斜视）。
# - **range 1.2e7**：地球约占画面 1/3，地球与太空都有可观面积，
#   星空/大气/背景都能验证。
VIEW = (116.39, 39.91, 0.0, 60.0, 1.2e7)


def shot(url: str, budget: float) -> Path:
    """调现有截图工具拍一张，返回 PNG 路径。"""
    out = Path(tempfile.mkdtemp(prefix="earth-reg-")) / "shot.png"
    # 复用 `web_screenshot.py`：它已经处理了「等真实帧号起来再截」，
    # 自己写会踩 `--virtual-time-budget` 只能截到「初始化中…」的坑。
    r = subprocess.run(
        [sys.executable, str(SHOT_TOOL), "--url", url, "--out", str(out),
         "--budget", str(budget)],
        capture_output=True,
        text=True,
        check=False,
    )
    if not out.exists():
        print(r.stdout[-2000:], file=sys.stderr)
        print(r.stderr[-2000:], file=sys.stderr)
        raise SystemExit("截图失败")
    return out


def analyze(png: Path) -> dict:
    """算结构性指标。

    # 画布区域的取法与 `web_screenshot.analyze` 一致
    #
    # 页面上下有状态栏，画布只占中间那块。直接对全图取会混入 HTML 背景
    # 与状态栏文字，指标随 UI 改版漂移。
    """
    im = Image.open(png).convert("RGB")
    w, h = im.size
    px = im.load()
    x0, x1 = int(w * 0.03), int(w * 0.97)
    y0, y1 = int(h * 0.18), int(h * 0.88)

    # 背景色取**出现次数最多的颜色**，而不是某个角。
    #
    # # 为什么不能用角落
    #
    # 角落里确实是太空，但打开星空之后那里会有星点——于是「背景色」
    # 取成了某颗星的颜色，整幅画都被判成「非背景」，地球包围盒扩到全屏。
    # 实测踩过：加星空后包围盒从 `[0.161, 0, 0.840, 1]` 变成
    # `[0, 0, 0.999, 1]`，看起来像「地球爆屏」。
    #
    # 太空是画布上面积最大的同色区域（地球最多占 ~60%），所以众数
    # 一定是太空底色，与有没有星星无关。
    from collections import Counter  # noqa: PLC0415

    hist = Counter()
    for y in range(y0, y1, 4):
        for x in range(x0, x1, 4):
            hist[px[x, y]] += 1
    bg = hist.most_common(1)[0][0]
    border = 24  # 与背景的曼哈顿距离阈值

    total = 0
    non_bg = 0
    luma = 0.0
    # 逐列 / 逐行统计「内容像素数」，用于算包围盒。
    #
    # # 为什么不用「任意一个内容像素的最值」
    #
    # 打开星空后，最边缘的一颗星就会把包围盒拉到全屏。实测：
    # 地球本应占 `[0.161, 0, 0.840, 1]`，加了星空后变成 `[0, 0, 0.999, 1]`，
    # 判据误报「地球爆屏」。
    #
    # 改成「该列/该行至少 2% 是内容像素」才算边界：地球边缘的列有几十个
    # 内容像素，而稀疏星点在任意一列里通常只有 1~2 个（被 2% 阈值滤掉）。
    cols = [0] * (x1 - x0)
    rows = [0] * (y1 - y0)

    for y in range(y0, y1, 2):
        for x in range(x0, x1, 2):
            r, g, b = px[x, y]
            total += 1
            luma += 0.299 * r + 0.587 * g + 0.114 * b
            if abs(r - bg[0]) + abs(g - bg[1]) + abs(b - bg[2]) > border:
                non_bg += 1
                cols[x - x0] += 1
                rows[y - y0] += 1

    if total == 0:
        return {"size": [w, h], "non_bg_ratio": 0.0, "mean_luma": 0.0}

    # 每列/行的采样数：step=2 → 行数或列数的一半。
    #
    # 阈值取 **20%**：穿过地球的列有几十上百个内容像素（远高于 20%），
    # 而星空背景下的列只有零星几颗星（远低于 20%）。2% 太低——
    # 实测星空每列能碰到好几颗星，包围盒照样被拉到全屏。
    col_need = max(3, int((y1 - y0) / 2 * 0.20))
    row_need = max(3, int((x1 - x0) / 2 * 0.20))
    xs = [i for i, c in enumerate(cols) if c >= col_need]
    ys = [i for i, c in enumerate(rows) if c >= row_need]

    out = {
        "size": [w, h],
        "non_bg_ratio": non_bg / total,
        "mean_luma": luma / total,
    }
    if xs and ys:
        # 归一化到画布区域，与视口大小无关。
        cw = (x1 - x0) or 1
        chh = (y1 - y0) or 1
        out["bbox"] = [xs[0] / cw, ys[0] / chh, (xs[-1] + 1) / cw, (ys[-1] + 1) / chh]
    return out


def compare(now: dict, base: dict, label: str) -> list[str]:
    """比较两组指标，返回不通过的原因（空 = 通过）。"""
    fails: list[str] = []

    # 1) 覆盖率：地球占多大。差 5 个百分点以上说明相机/投影/几何变了。
    #    这条能抓住「地球根本没画出来」（0% vs 27%）与「爆屏」。
    dn = abs(now["non_bg_ratio"] - base["non_bg_ratio"])
    if dn > 0.05:
        fails.append(
            f"{label}：非背景占比变化 {dn * 100:.1f} 个百分点"
            f"（{base['non_bg_ratio'] * 100:.1f}% → {now['non_bg_ratio'] * 100:.1f}%）"
        )

    # 2) 平均亮度。这条抓「整体变黑」（shader 失效）与「双重 gamma」。
    dl = abs(now["mean_luma"] - base["mean_luma"])
    if dl > 8.0:
        fails.append(
            f"{label}：平均亮度变化 {dl:.1f}"
            f"（{base['mean_luma']:.1f} → {now['mean_luma']:.1f}）"
        )

    # 3) 地球包围盒：最直接的「画歪了」判据。
    if "bbox" in base and "bbox" in now:
        for i, axis in enumerate(("左", "上", "右", "下")):
            d = abs(now["bbox"][i] - base["bbox"][i])
            if d > 0.04:
                fails.append(
                    f"{label}：地球包围盒{axis}边界偏移 {d * 100:.1f}%"
                    f"（{base['bbox'][i]:.3f} → {now['bbox'][i]:.3f}）"
                )
    return fails


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8080/")
    ap.add_argument("--name", default="beijing_60deg")
    ap.add_argument("--save", action="store_true", help="写入/覆盖基线")
    ap.add_argument("--reference", default=None, help="Cesium 参考图（结构对比）")
    ap.add_argument("--budget", type=float, default=45.0)
    args = ap.parse_args()

    BASE_DIR.mkdir(parents=True, exist_ok=True)
    shot_png = BASE_DIR / f"{args.name}.png"
    meta = BASE_DIR / f"{args.name}.json"

    # 机位通过 URL 参数注入，保证每次截图是同一视角。
    url = args.url
    if "view=" not in url:
        sep = "&" if "?" in url else "?"
        url = f"{url}{sep}view={','.join(str(v) for v in VIEW)}"

    png = shot(url, args.budget)
    now = analyze(png)
    print("本次指标：", json.dumps(now, ensure_ascii=False))

    if args.save:
        shot_png.write_bytes(png.read_bytes())
        meta.write_text(json.dumps(now, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"基线已写入 {shot_png}")
        return 0

    if not meta.exists():
        print(f"没有基线（{meta}）。先跑一次 --save 建立基线。", file=sys.stderr)
        return 2

    base = json.loads(meta.read_text(encoding="utf-8"))
    fails = compare(now, base, "相对基线")
    if fails:
        print("✗ 回归失败：", file=sys.stderr)
        for f in fails:
            print(f"  - {f}", file=sys.stderr)
        print(f"  本次截图：{png}", file=sys.stderr)
        return 1
    print("✓ 与基线一致")

    # 可选：与 Cesium 参考图做结构对比。
    if args.reference:
        ref = analyze(Path(args.reference))
        print("Cesium 参考指标：", json.dumps(ref, ensure_ascii=False))
        diffs = compare(now, ref, "与 Cesium")
        if diffs:
            print("与 Cesium 的结构差异（供人工判断，不影响退出码）：")
            for d in diffs:
                print(f"  · {d}")
        else:
            print("✓ 与 Cesium 的结构指标一致")
    return 0


if __name__ == "__main__":
    sys.exit(main())
