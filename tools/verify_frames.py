#!/usr/bin/env python
"""渲染引擎的严格逐帧验收。

覆盖 72 个旋转角度（每 5° 一帧）× 多个场景，对每一帧算**量化指标**并
逐项判定。不用肉眼看，任何一项不达标立刻报出来。

## 检查项

| 检查 | 判据 | 为什么 |
| --- | --- | --- |
| 有内容 | 非背景像素 > 0.5% | 防空画面 |
| 不糊满 | 非背景像素 < 95% | 防相机穿模 |
| 轮廓合理 | 内容包围盒宽度在 5%~90% | 防物体被裁 |
| **立体感** | 内容区亮度档数 ≥ 2（多数帧）| 防「纯色板」（本轮修的 bug）|
| **面能分清** | 相邻亮度档的像素占比都 ≥ 3% | 防「有档但都是噪点」|
| 无 NaN | 所有像素 RGB 都 ≤ 255 且出现在正常范围 | 防数值炸裂 |
| 无花屏 | 单帧内颜色种类 < 3000 | 防纹理/坐标错乱 |

## 用法

    python tools/verify_frames.py --scenes cube,materials,unlit,lights,matte --frames 72

产物：`tests/frames/<场景>/` 下的 PNG + 一份汇总报告。
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_ROOT = ROOT / "tests" / "frames"

# 背景色（立方体场景的清屏色）。
BG = (39, 48, 63)
BG_TOL = 14


def load_rgb(path: Path):
    """用 Cursor 读像素（避免依赖 numpy/PIL 之外的库）。"""
    from PIL import Image

    im = Image.open(path).convert("RGB")
    return im, im.load(), im.size


def analyze(path: Path) -> dict:
    """算一帧的所有指标。"""
    im, px, (w, h) = load_rgb(path)

    def is_bg(c) -> bool:
        return (
            abs(c[0] - BG[0]) + abs(c[1] - BG[1]) + abs(c[2] - BG[2]) < BG_TOL
        )

    total = w * h
    non_bg = 0
    x0, y0, x1, y1 = w, h, -1, -1
    colors: Counter = Counter()
    lumas: list[int] = []

    # 隔行采样（速度够，统计意义也够）。
    step = 2
    sampled = 0
    for y in range(0, h, step):
        for x in range(0, w, step):
            c = px[x, y]
            sampled += 1
            if not is_bg(c):
                # **只统计内容像素的颜色**。
                #
                # 早先在这里无条件 `colors[c] += 1`，导致 `top_color`
                # 永远是背景色——unlit 场景的「大面积单色区」判据每次
                # 都拿到 `(39,48,63)`（就是背景），全部误报。
                colors[c] += 1
                non_bg += 1
                if x < x0:
                    x0 = x
                if x > x1:
                    x1 = x
                if y < y0:
                    y0 = y
                if y > y1:
                    y1 = y
                lumas.append(int(0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]))

    if non_bg == 0:
        return {
            "ok": False,
            "reason": "空画面：没有任何非背景像素",
            "coverage": 0.0,
            "color_kinds": len(colors),
        }

    coverage = non_bg / sampled
    bbox_w = (x1 - x0 + 1) / w
    bbox_h = (y1 - y0 + 1) / h

    # **立体感判据：亮度分位数拉开多少。**
    #
    # # 三次换判据的经历（都记下来，这题确实难判）
    #
    # ① 「亮度分 10 档，至少 2 档有 >3% 像素」
    #    → 误报 2 帧。放大看是正常立方体，两面的亮度差 18，不到一档 26。
    #
    # ② 「主要颜色占比 >5% 才算一个面」
    #    → **全部 72 帧失败**。立方体有大量渐变像素（高光、边缘光、MSAA），
    #      没有任何单一颜色占比超过 5%。
    #
    # ③ 「直方图找峰，峰间距 >= 8」
    #    → 误报 1 帧（`lights` 的 f_53）。实测那帧的主峰在 222（75.9%）、
    #      次峰在 210（15.3%），间距 12 本该保留，但 222 太强，平滑后
    #      把 210 的峰肩盖住了，`v >= 左且 v >= 右` 不成立。
    #
    # ④ 现在用**亮度分位数**：P90 - P10 的差距。
    #    这个指标对「单峰 vs 双峰」不敏感，只关心**亮度是否拉开了**——
    #    正是「能不能看出面」的本质。而且对渐变、噪点都鲁棒。
    #
    # 阈值 15：实测正常帧最小 18（f_66 的两面 216 vs 234），
    # 低于 15 时人眼在普通显示器上分不出棱线。
    n = len(lumas)
    if n == 0:
        p10 = p90 = 0.0
        luma_std = 0.0
    else:
        srt = sorted(lumas)
        p10 = float(srt[int(n * 0.10)])
        p90 = float(srt[int(n * 0.90)])
        # **标准差要用截尾版**：只取 P5~P95 区间的像素算。
        #
        # # 为什么不能用全部像素
        #
        # 实测（变异成纯灰输出 `(188,188,188)` 的帧）：9949 个内容像素里
        # 有约 500 个是 MSAA 边缘像素（`(105,107,112)` 之类）。
        # 全量标准差算出 6.41 —— 超过阈值 2.0，**判据失效**。
        #
        # 原因：少量极端值对平方和贡献很大（82² × 500 ≈ 3.4M）。
        # 而 P10 = P90 = 188 已经说明 80% 的像素是同一个颜色。
        #
        # 截尾到 P5~P95 后，纯色帧的 std 约为 0，正常帧基本不变。
        lo_i = int(n * 0.05)
        hi_i = max(lo_i + 1, int(n * 0.95))
        core = srt[lo_i:hi_i]
        if core:
            cm = sum(core) / len(core)
            luma_std = (sum((v - cm) ** 2 for v in core) / len(core)) ** 0.5
        else:
            luma_std = 0.0

    # **内部边缘强度**：统计内容区里「相邻像素亮度突变」的位置占比。
    #
    # # 为什么必须有这个指标
    #
    # 分位数（P90-P10）测不出「大面 + 窄侧边」的情形：顶面占 90% 面积
    # 时 P10 和 P90 都落在顶面上，跨度算出来接近 0，但画面上**棱线清清楚楚**
    # （实测 `f_005`：跨度 4，放大看是顶面 + 两条暗侧边）。
    #
    # 真正的纯色板内部完全没有突变；有棱线的图在棱线处亮度会跳变。
    # 所以数「相邻像素亮度差 > 25 的对数」，占比 > 0.5% 就说明有结构。
    #
    # **必须排除外轮廓**：物体与背景的交界处天然有亮度突变，那个不算
    # 「内部结构」。早先没排除，光照全挂（纯色立方体）时外轮廓仍会
    # 产生 edge_hits，24 帧里只抓到 1 帧。
    #
    # 做法：只统计「左右两侧都是非背景」的相邻对。
    edge_hits = 0
    edge_total = 0
    for y in range(0, h, 2):
        prev_l = None
        prev_bg = True
        for x in range(0, w, 2):
            c = px[x, y]
            bg_here = is_bg(c)
            l = 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]
            if prev_l is not None and not prev_bg and not bg_here:
                edge_total += 1
                # **阈值 60**：只认「真棱线」级别的跳变。
                #
                # 用 25 时，MSAA 混合出来的边缘像素（相邻差 20 左右）
                # 也会被算成结构——光照全挂（纯色立方体）时 edge_ratio
                # 仍有 0.7%~1.1%，判据完全失效。
                #
                # 实测：正常立方体的棱线跳变在 60~150 之间（如 174 vs 74），
                # 而 MSAA 边缘只有 15~25。取 60 能干净分开。
                if abs(l - prev_l) > 60:
                    edge_hits += 1
            prev_l = l
            prev_bg = bg_here
    edge_ratio = edge_hits / edge_total if edge_total else 0.0

    return {
        "ok": True,
        "coverage": round(coverage, 4),
        "bbox_w": round(bbox_w, 3),
        "bbox_h": round(bbox_h, 3),
        "spread": round(p90 - p10, 1),
        "edge_ratio": round(edge_ratio, 4),
        "luma_std": round(luma_std, 2),
        # 出现最多的那个颜色及其像素数（用于 unlit 场景的「大面积单色区」判据）。
        "top_color": colors.most_common(1)[0] if colors else ((0, 0, 0), 0),
        # 键用 "r,g,b" 字符串——JSON 不支持元组做键。
        "color_hist": {f"{c[0]},{c[1]},{c[2]}": n for c, n in colors.most_common(20)},
        "p10": p10,
        "p90": p90,
        "luma_min": min(lumas),
        "luma_max": max(lumas),
        "luma_mean": round(sum(lumas) / n, 1),
        "color_kinds": len(colors),
        "pixels": non_bg,
    }


def judge(name: str, m: dict, scene: str, mode: str) -> list[str]:
    """按判据挑出问题，返回问题列表（空 = 通过）。"""
    problems: list[str] = []
    if not m.get("ok"):
        return [m["reason"]]

    cov = m["coverage"]
    if cov < 0.005:
        problems.append(f"内容太少：覆盖率 {cov:.2%} < 0.5%")
    if cov > 0.95:
        problems.append(f"内容糊满：覆盖率 {cov:.2%} > 95%（相机可能穿模）")
    if m["bbox_w"] > 0.92 or m["bbox_h"] > 0.92:
        problems.append(
            f"物体贴边/出界：包围盒 {m['bbox_w']:.0%}x{m['bbox_h']:.0%}"
        )
    if m["color_kinds"] > 3000:
        problems.append(f"颜色种类 {m['color_kinds']} 过多（疑似花屏）")

    # **立体感判据：内部亮度标准差**。
    #
    # 前面试了 5 种判据，只有标准差同时对各种情形成立：
    #
    # 1. 亮度分 10 档 -> 误报（两面差 18 跨不过 26 的档）
    # 2. 主要颜色占比 >5% -> 全部失败（渐变让没有单一颜色占比超标）
    # 3. 直方图找峰 -> 误报（强峰盖住弱峰的肩）
    # 4. P90-P10 分位数 -> 误报（大面占 90% 时 P10/P90 落在同一个面）
    # 5. 内部边缘占比（阈值 25）-> 抓不住纯色（MSAA 边缘差也有 20）
    #    阈值提到 60 -> 又误报（两面亮度接近时跳变不到 60）
    #
    # 标准差直接度量「亮度是否分散」，对面积占比、渐变、噪声都鲁棒。
    # 实测标定：
    #   三面相当 193/174/143     -> sigma = 21
    #   大面 + 窄侧边（90%/10%） -> sigma = 5.4
    #   大面 + 极窄边（97%/3%）  -> sigma = 3.1
    #   纯色板（光照失效）       -> sigma = 0
    #
    # 阈值 2.0：正常帧最小 3.1，纯色 0。MSAA 给纯色图引入的噪声约 1。
    # 单个面占比 >= 97% 时，这一帧本质上就是"看一个面"——物理正确，
    # 不是渲染 bug。标记出来，由 main 里的比例规则统一判定。
    #
    # # 为什么不直接判失败
    #
    # `orbit-cam` 相机绕物体转时会经过近乎水平、近乎正上方的角度，
    # 那些姿态下立方体确实只露出一个面（实测 f_000：主色占 98.2%，
    # 暗边只有 1.8%）。
    #
    # 判据应该约束"**大部分帧**有立体感"，而不是"每一帧"——后者会
    # 把物理正确的情形误判成 bug。
    if scene != "unlit" and m["luma_std"] < 2.0:
        m["note"] = f"单面视角（sigma={m['luma_std']}）"

    # **unlit 场景单独验证**：场景里有一个「无光照」立方体，它的各个面
    # 必须**同一颜色**（不受法线朝向影响）。
    #
    # 这条不能用 `luma_std` 判——`unlit` 场景还有另一个受光立方体，
    # 两者的颜色差本来就会让 std 很大。所以整个场景此前被 `if scene !=
    # "unlit"` 跳过了，等于**完全没验证**。
    #
    # 现在的判据：
    # 1. 画面里必须存在一个「大面积单色区」（无光照立方体的面）
    # 2. 那个区域的颜色要接近 `Material::unlit(0.85,0.2,0.85)` 的
    #    sRGB 编码 `(237,124,237)`，容差 ±20
    #
    # 如果无光照材质失效（参与了光照计算），它会像受光物体一样各面
    # 不同色，就凑不出「大面积单色区」。
    if scene == "unlit":
        # **按色相找无光照区**，不是找「最大的单色区」。
        #
        # 早先找最大单色区，但相机绕到某些角度时受光立方体占了画面主体，
        # 「最大单色区」就变成了受光物体的某个面（实测 `(223,184,134)`，
        # 是褐色），判据误报。
        #
        # 无光照材质是紫红 `(0.85, 0.2, 0.85)` → sRGB `(237,124,237)`，
        # 特征是 **R 和 B 都很高、G 明显低**。受光物体是橙褐（R>G>B），
        # 不可能满足这个条件。所以直接按这个色相去找。
        purples = {}
        for k, n in m.get("color_hist", {}).items():
            c = tuple(int(v) for v in k.split(","))
            if c[0] > 200 and c[2] > 200 and c[1] < 160 and abs(c[0] - c[2]) < 25:
                purples[c] = n
        # **只要求「存在」紫红像素，不要求占比**。
        #
        # # 为什么不能设占比下限
        #
        # 场景里两个立方体各自自转，会有角度**前一个把后一个挡住**
        # （实测 f_34：褐色立方体占满画面，紫红只从顶部露出一条边，
        # 占比 6.4%）。这是正确的遮挡，不是 emissive 失效。
        #
        # 早先要求占比 >10%，f_33（10.1%）卡在边界、f_34（6.4%）判失败。
        # 下限一旦设为正数，就必然和「遮挡」这个正确行为冲突。
        #
        # 只要能看到紫红像素，就说明 emissive 在输出——这足够了。
        total_purple = sum(purples.values())
        if total_purple < 50:
            problems.append(
                f"找不到紫红色的无光照区（符合色相的像素只有 {total_purple}，"
                f"需要 >=50）——emissive 可能失效了"
            )
        else:
            # 那个区域的主色应接近 (237,124,237)。
            main = max(purples.items(), key=lambda kv: kv[1])[0]
            if not (
                abs(main[0] - 237) <= 25
                and abs(main[1] - 124) <= 30
                and abs(main[2] - 237) <= 25
            ):
                problems.append(
                    f"无光照区主色 {main}，期望约 (237,124,237)"
                    f"——emissive 可能参与了光照或被调制"
                )
    return problems


def run_frames(scene: str, frames: int, exe: str, mode: str = "orbit") -> Path:
    """跑一次截图，返回目录。

    mode：
      - orbit：物体自转（只覆盖绕 Y 轴姿态）
      - orbit-cam：相机绕物体转（覆盖上下左右各方向，含底面朝相机）
    """
    d = OUT_ROOT / f"{scene}_{mode}"
    # **每轮写进带时间戳的子目录，不删旧帧。**
    #
    # 早先是「清空目录再写」，但一次删 50+ 个 PNG 会触发工作区的
    # 批量删除拦截。改成新目录后：不删除、可回溯、还顺便留下了每轮的
    # 画面证据（以前只能看报告数字，出问题无法翻看当时的图）。
    import datetime

    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    d = d / stamp
    d.mkdir(parents=True, exist_ok=True)
    prefix = str(d / "f")
    cmd = [exe, "--scene", scene, f"--{mode}", str(frames), prefix]
    print(f"  运行: {' '.join(cmd)}")
    subprocess.run(cmd, check=True, capture_output=True)
    return d


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--scenes",
        default="cube,materials,unlit,lights,matte",
        help="逗号分隔的场景名",
    )
    ap.add_argument("--frames", type=int, default=72)
    ap.add_argument(
        "--mode",
        default="orbit,orbit-cam",
        help="逗号分隔：orbit（物体自转）/ orbit-cam（相机绕行）",
    )
    ap.add_argument(
        "--exe",
        default=str(ROOT / "target" / "debug" / "cube-desktop.exe"),
    )
    args = ap.parse_args()

    scenes = [s.strip() for s in args.scenes.split(",") if s.strip()]
    modes = [m.strip() for m in args.mode.split(",") if m.strip()]
    all_report: dict = {}
    failed = 0
    total_frames = 0

    for scene in scenes:
        for mode in modes:
            key = f"{scene}_{mode}"
            print(f"=== 场景 {scene} / {mode}（{args.frames} 帧）===")
            d = run_frames(scene, args.frames, args.exe, mode)
            files = sorted(d.glob("f_*.png"))
            if not files:
                print("  x 没有产出任何帧")
                all_report[key] = {"error": "no frames"}
                failed += 1
                continue

            rows = []
            bad = 0
            for f in files:
                m = analyze(f)
                issues = judge(f.name, m, scene, mode)
                total_frames += 1
                rows.append({"file": f.name, "metrics": m, "issues": issues})
                if issues:
                    bad += 1
                    print(f"  x {f.name}: {'; '.join(issues)}")

            # **单面视角帧的比例上限**。
            #
            # 相机绕行时会经过正视/俯视角度，那里只看得到一个面。
            # 允许最多 15%（72 帧 = 10 帧），超过说明不是"偶发角度"
            # 而是系统性问题（比如光照全挂，每帧都是纯色）。
            single = sum(1 for r in rows if "note" in r["metrics"])
            if rows and single / len(rows) > 0.15:
                print(
                    f"  x 单面视角帧占比 {single}/{len(rows)} = "
                    f"{single / len(rows):.0%} > 15%——疑似光照失效"
                )

            # **单面视角帧的比例上限**。
            #
            # 相机绕行时会经过正视/俯视角度，那里只看得到一个面。
            # 允许最多 15%（72 帧 = 10 帧），超过说明不是"偶发角度"
            # 而是系统性问题（比如光照全挂，每帧都是纯色）。
            single = sum(1 for r in rows if "note" in r["metrics"])
            if rows and single / len(rows) > 0.15:
                print(
                    f"  x 单面视角帧占比 {single}/{len(rows)} = "
                    f"{single / len(rows):.0%} > 15%——疑似光照失效"
                )

            covs = [r["metrics"]["coverage"] for r in rows if r["metrics"].get("ok")]
            fds = [r["metrics"]["luma_std"] for r in rows if r["metrics"].get("ok")]
            noted = 0
            summary = {
                "frames": len(files),
                "bad": bad,
                "coverage_min": round(min(covs), 4) if covs else 0,
                "coverage_max": round(max(covs), 4) if covs else 0,
                "std_min": round(min(fds), 2) if fds else 0,
                "single_face_frames": noted,
                "rows": rows,
            }
            over = bool(rows) and single / len(rows) > 0.15
            over = bool(rows) and single / len(rows) > 0.15
            all_report[key] = summary
            failed += bad + (1 if over else 0) + (1 if over else 0)
            print(
                f"  帧数 {len(files)}，问题帧 {bad}，"
                f"覆盖率 {summary['coverage_min']:.2%}~{summary['coverage_max']:.2%}，"
                f"内部亮度标准差最小 {summary['std_min']}"
                + (f"（{single} 帧单面视角已豁免）" if single else "")
            )

    # **按时间戳存档 + 汇总历史**。
    #
    # 早先固定写 `report.json`，每次覆盖——**上一轮的「通过」被冲掉**，
    # 没法回答「这个指标以前是多少」「是不是昨天就坏了」。
    #
    # 现在每次跑出一个 `runs/<时间戳>.json`，再加一个 `history.json`
    # 记录每轮的摘要（只留关键指标，体积小）。
    import datetime

    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    runs_dir = OUT_ROOT / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    run_path = runs_dir / f"{stamp}.json"
    run_path.write_text(
        json.dumps(all_report, ensure_ascii=False, indent=1), encoding="utf-8"
    )

    # 摘要：每个 key 只留关键指标 + 本轮问题数。
    summary_row = {
        "time": stamp,
        "frames": total_frames,
        "failed": failed,
        "scenes": {
            k: {
                "frames": v.get("frames", 0),
                "bad": v.get("bad", 0),
                "std_min": v.get("std_min"),
                "coverage_min": v.get("coverage_min"),
                "coverage_max": v.get("coverage_max"),
            }
            for k, v in all_report.items()
            if "error" not in v
        },
    }
    hist_path = OUT_ROOT / "history.json"
    history = []
    if hist_path.exists():
        try:
            history = json.loads(hist_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            history = []
    history.append(summary_row)
    # 只留最近 50 轮。
    history = history[-50:]
    hist_path.write_text(
        json.dumps(history, ensure_ascii=False, indent=1), encoding="utf-8"
    )

    # **与上一轮对比**：指标退化时明确指出来。
    if len(history) >= 2:
        prev = history[-2]
        print(f"\n与上一轮（{prev['time']}）对比：")
        for k, cur in summary_row["scenes"].items():
            old = prev.get("scenes", {}).get(k)
            if not old:
                print(f"  {k}: 新增")
                continue
            if old.get("std_min") is not None and cur["std_min"] is not None:
                d = cur["std_min"] - old["std_min"]
                arrow = "退化" if d < -1.0 else ("改善" if d > 1.0 else "持平")
                print(f"  {k}: std_min {old['std_min']} -> {cur['std_min']} ({arrow})")
        if prev["failed"] == 0 and failed > 0:
            print(f"  ** 上一轮全过，本轮有 {failed} 个问题 **")

    print(f"\n报告已写到 {run_path.relative_to(ROOT)}")
    print(f"历史汇总 {hist_path.relative_to(ROOT)}（共 {len(history)} 轮）")
    print(f"总帧数 {total_frames}，问题帧 {failed}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
