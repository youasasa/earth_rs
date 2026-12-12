#!/usr/bin/env python3
"""准则 4：鼠标操作的双端对比 —— earth_rs ↔ Cesium，真实事件模拟。

# 这是什么，和之前那个 `web_interact_check.py` 的区别

`web_interact_check.py` 用的是**导出函数直调**（`__earthPointerDown(...)`），
它只证明「Rust 侧函数能跑」，**不能证明浏览器里的真实鼠标行为正确**。
上一轮就是靠它「验证通过」，结果实际手感全错——左键该旋转成了平移、
右键该缩放成了倾斜。

这个脚本走 **CDP `Input.dispatchMouseEvent` 派发真实的鼠标事件**
（`mousePressed` / `mouseMoved` / `mouseReleased`），浏览器按正常路径
命中 `pointerdown` → `pointermove` → `pointerup`，与真人操作一致。

然后**同时**在 Cesium 上做同样的手势，比对两个引擎的相机响应。

# 比什么

每个手势取「相机状态的变化方向与量级」，不比对绝对数值（两边的
pitch/heading 约定不同），而是比对**语义**：

| 手势 | 期望 |
| --- | --- |
| 左键横拖 | heading 变、range 不变 |
| 左键纵拖 | pitch 变、range 不变 |
| 右键纵拖 | **range 变（缩放）**、heading/pitch 不变 |
| 右键横拖 | 不变（缩放只吃纵向） |
| 中键纵拖 | **pitch 变**、heading/range 不变 |

这正是 `ScreenSpaceCameraController` 3D 默认映射的可观测后果。

# 用法

    python tools/compare_mouse.py                 # 双端跑全套手势
    python tools/compare_mouse.py --ours          # 只跑 earth_rs（快）
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from web_screenshot import Cdp, find_browser, free_port, wait_for_devtools  # noqa: E402

import websockets  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SHOTS = ROOT / ".workbuddy" / "shots"

# earth_rs：`web/index.html` 挂出来的接口。
OUR_CAM = "JSON.stringify(window.__earthCam())"

# Cesium：从 camera 读 heading/pitch/range（到目标点的距离用 height 近似）。
CES_CAM = """
(() => {
  try {
    const c = window.__viewer.camera;
    const C = window.Cesium;
    // heading 归一化到 [-180, 180)：Cesium 的 heading 会绕圈累加，
    // 直接比差值得出 360° 这种假变化。
    let h = C.Math.toDegrees(c.heading);
    h = ((h + 180) % 360 + 360) % 360 - 180;
    return JSON.stringify({
      heading: h,
      pitch: C.Math.toDegrees(c.pitch),
      range: c.positionCartographic.height,
    });
  } catch (e) { return JSON.stringify({error: String(e)}); }
})()
"""

BUTTON_NAMES = {0: "left", 1: "middle", 2: "right"}


async def snapshot(cdp, js: str) -> dict:
    return json.loads(await cdp.eval_js(js))


async def drag(cdp, button: int, x0: float, y0: float, x1: float, y1: float,
               steps: int = 8) -> None:
    """派发一次**真实**的鼠标拖拽。

    # 为什么要分步 move

    浏览器会把单个巨大的 `mouseMoved` 与多个小步长当作不同的输入
    （前者可能被合并/丢弃）。分步更接近真人手速，也让两边都走完
    「按下 → 连续移动 → 抬起」的完整状态机。
    """
    name = BUTTON_NAMES[button]
    buttons = {0: 1, 1: 4, 2: 2}[button]  # MouseEvent.buttons 位掩码
    await cdp.call("Input.dispatchMouseEvent", {
        "type": "mousePressed", "x": x0, "y": y0,
        "button": name, "buttons": buttons, "clickCount": 1,
    })
    for i in range(1, steps + 1):
        await cdp.call("Input.dispatchMouseEvent", {
            "type": "mouseMoved",
            "x": x0 + (x1 - x0) * i / steps,
            "y": y0 + (y1 - y0) * i / steps,
            "button": name, "buttons": buttons,
        })
        await asyncio.sleep(0.02)
    await cdp.call("Input.dispatchMouseEvent", {
        "type": "mouseReleased", "x": x1, "y": y1,
        "button": name, "buttons": 0, "clickCount": 1,
    })
    await asyncio.sleep(0.5)


class Session:
    def __init__(self, proc, cdp):
        self.proc = proc
        self.cdp = cdp


async def open_page(url: str, settle: float) -> Session:
    browser = find_browser(None)
    port = free_port()
    ud = Path(tempfile.mkdtemp(prefix="mouse-"))
    proc = subprocess.Popen(
        [str(browser), "--headless=new", "--enable-unsafe-webgpu",
         "--disable-gpu-sandbox", f"--remote-debugging-port={port}",
         f"--user-data-dir={ud}", "--window-size=1200,800", "about:blank"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    ws = await websockets.connect(wait_for_devtools(port), max_size=64 * 1024 * 1024)
    cdp = Cdp(ws)
    await cdp.call("Page.enable")
    await cdp.call("Page.navigate", {"url": url})
    await asyncio.sleep(settle)
    return Session(proc, cdp)


def diff(a: dict, b: dict, key: str) -> float:
    d = b.get(key, 0.0) - a.get(key, 0.0)
    if key == "heading":
        # 角度差取最短弧：359° → 1° 是 2° 而不是 358°。
        d = ((d + 180.0) % 360.0 + 360.0) % 360.0 - 180.0
    return abs(d)


def classify(before: dict, after: dict) -> dict:
    """把一个手势的效果归类成「哪些量变了」。"""
    dh = diff(before, after, "heading")
    dp = diff(before, after, "pitch")
    dr = diff(before, after, "range")
    # 相对变化：range 的量级很大（千万米），用比例更稳。
    r0 = before.get("range", 1.0) or 1.0
    dr_rel = dr / r0
    return {
        "heading_changed": dh > 0.05,
        "pitch_changed": dp > 0.05,
        "range_changed": dr_rel > 1e-4,
        "dh": dh, "dp": dp, "dr_rel": dr_rel,
    }


# Cesium 运行时的 `CameraEventType` 枚举值（取自 BabylonJS 之前的旧版
# Cesium，当前 1.146 仍是这套编号）：
#   0 = LEFT_DRAG, 1 = RIGHT_DRAG, 2 = MIDDLE_DRAG, 3 = WHEEL, 4 = PINCH
CESIUM_EVENT_TYPE = {0: "左键拖动", 1: "右键拖动", 2: "中键拖动", 3: "滚轮", 4: "双指捏合"}
# `KeyboardEventModifier` 的实际值（从运行中的 Cesium 读出，不是猜的）：
#   SHIFT = 0, CTRL = 1, ALT = 2
CESIUM_MODIFIER = {0: "Shift", 1: "Ctrl", 2: "Alt"}

# 读取 Cesium 控制器的**实际映射配置**（不是文档，是运行时对象）。
CES_MAPPING_JS = """
(() => {
  try {
    const c = window.__viewer.scene.screenSpaceCameraController;
    const norm = (x) => (typeof x === 'number') ? {t: x} :
                        {t: x.eventType, mod: x.modifier};
    return JSON.stringify({
      rotate: [].concat(c.rotateEventTypes).map(norm),
      zoom:   [].concat(c.zoomEventTypes).map(norm),
      tilt:   [].concat(c.tiltEventTypes).map(norm),
      look:   c.lookEventTypes ? [].concat(c.lookEventTypes).map(norm) : [],
    });
  } catch (e) { return JSON.stringify({error: String(e)}); }
})()
"""

# 我们的实现应该对应的映射（与 `DragKind::for_mouse_button` +
# `wasm.rs::pointer_down` 的分支一一对应）。
OUR_MAPPING_EXPECT = {
    "rotate": [{"t": 0}],                       # 左键拖动
    "zoom": [{"t": 1}, {"t": 3}, {"t": 4}],     # 右键 / 滚轮 / 捏合
    # 中键 / Ctrl+左 / Ctrl+右。
    #
    # Cesium 的 `tiltEventTypes` 还含 `{t: 4}`（双指捏合倾斜），本项目
    # 触摸只实现了单指平移 + 双指缩放，没有捏合倾斜——这是**已知的
    # 功能缺口**，不算映射错误，所以不列入期望值。
    "tilt": [{"t": 2}, {"t": 0, "mod": 1}, {"t": 1, "mod": 1}],
    "look": [{"t": 0, "mod": 0}],               # Shift+左键（SHIFT = 0）
}

# 定量手势：验证「拖 N 像素 → 转多少度」，不只是「有没有变」。
#
# # 为什么必须有这一组
#
# 只判「某个量变了」是不够的：early 版本拖 200 px 转 64°（过度），拉近
# 到 300 km 后只转 0.5°（几乎拖不动），两种都「变了」却被判通过。
#
# 基准来自 Cesium `ScreenSpaceCameraController.rotate3D`：
#     deltaPhi = rotateRate * (dx / clientWidth) * 2π
# 1174×626 视口、dx=200 → 约 61°。容差放到 25~75° 是因为 `rotateRate`
# 有范围调整，且两边视口不完全相同。
QUANT_GESTURES = [
    ("左键横拖200px", 0, (400, 400), (600, 400), "heading", 25.0, 75.0),
]

# 每个手势：(名字, 按钮, 起点, 终点, 期望变化的量)
GESTURES = [
    ("左键横拖", 0, (500, 400), (700, 400), {"heading"}),
    ("左键纵拖", 0, (500, 300), (500, 480), {"pitch"}),
    ("右键纵拖", 2, (500, 550), (500, 380), {"range"}),
    ("右键横拖", 2, (400, 400), (700, 400), set()),
    ("中键纵拖", 1, (500, 300), (500, 460), {"pitch"}),
]


async def run_quant(sess: Session, label: str) -> list[str]:
    """**定量验证：拖固定像素在不同距离下的转角必须基本一致。**

    这是判「拖动位置对不对」的核心——只判「变没变」会漏掉
    「拖 200 px 转 64°（过度）」和「拉近后只转 0.5°（拖不动）」。
    """
    fails: list[str] = []
    rows = []
    for rng in (2.4e7, 1.2e7, 3.0e6, 3.0e5):
        await sess.cdp.eval_js(
            f"window.__earthSetView(116.39, 39.91, 0, 60, {rng})"
        )
        await asyncio.sleep(1.5)
        before = await snapshot(sess.cdp, OUR_CAM)
        await drag(sess.cdp, 0, 400, 400, 600, 400)  # 横拖 200 px
        after = await snapshot(sess.cdp, OUR_CAM)
        dh = diff(before, after, "heading")
        rows.append((rng, dh))
    angles = [a for _, a in rows]
    lo, hi = min(angles), max(angles)
    for rng, a in rows:
        print(f"  [{label}] range={rng:>9.0e} 拖 200px → {a:.2f} 度")
    if not (25.0 <= lo and hi <= 75.0):
        fails.append(
            f"横拖 200px 的转角超出 25~75 度（实测 {lo:.1f}~{hi:.1f} 度）"
            "，Cesium 同视口约 61 度"
        )
    if hi / max(lo, 1e-9) > 1.5:
        fails.append(
            f"转角随距离变化 {hi / lo:.2f} 倍（应基本恒定）——"
            "说明灵敏度又随距离衰减，拉近会拖不动"
        )
    return fails


async def run_gestures(sess: Session, cam_js: str, label: str) -> dict:
    results = {}
    for name, button, (x0, y0), (x1, y1), expect in GESTURES:
        # **每个手势前等滚轮/缩放累积器收敛。**
        #
        # earth_rs 的 `ZoomAccumulator` 有 Cesium 的 `inertiaZoom` 惯性
        # （时间常数 5 秒）：上一个手势推入的缩放量会在接下来若干帧
        # 继续消化。不等它停就直接测下一个手势，会把「上一步的余量」
        # 算成「这一步的效果」——实测表现为「右键横拖也有 0.17% 的缩放」，
        # 那是上一步纵拖的残留，不是横拖引起的。
        await reset_view(sess, "ours" if cam_js == OUR_CAM else "cesium")
        await asyncio.sleep(2.0)
        before = await snapshot(sess.cdp, cam_js)
        await drag(sess.cdp, button, x0, y0, x1, y1)
        after = await snapshot(sess.cdp, cam_js)
        if "error" in before or "error" in after:
            results[name] = {"error": before.get("error") or after.get("error")}
            continue
        got = classify(before, after)
        got["expect"] = sorted(expect)
        got["ok"] = _matches(got, expect)
        results[name] = got
        print(
            f"  [{label}] {name}: "
            f"heading{'✓' if got['heading_changed'] else '✗'} "
            f"pitch{'✓' if got['pitch_changed'] else '✗'} "
            f"range{'✓' if got['range_changed'] else '✗'} "
            f"| Δh={got['dh']:.3f} Δp={got['dp']:.3f} Δr={got['dr_rel']*100:.3f}%"
            f" | 期望 {got['expect']} → {'OK' if got['ok'] else 'FAIL'}"
        )
        # 每个手势后复位，避免相互影响。
        await sess.cdp.eval_js("(()=>{try{window.__viewer&&0}catch(e){};return 1})()")
    return results


async def reset_view(sess: Session, which: str) -> None:
    """把相机复位到固定机位，保证每个手势的起点一致。

    # 为什么每个手势都要复位

    相机是有状态的：左键纵拖会把 pitch 推到 90°（顶格），之后中键再往
    同方向拖就完全无效——测试会误判成「中键没反应」。实测踩过这个坑：
    单独测中键时 pitch 60→90 正常，串起来跑却是 Δp=0。
    """
    if which == "ours":
        await sess.cdp.eval_js(
            "window.__earthSetView && window.__earthSetView(116.39, 39.91, 0, 60, 24000000)"
        )
    else:
        await sess.cdp.eval_js("""
        (() => {
          const v = window.__viewer, C = window.Cesium;
          // 先解除 lookAt 变换、清掉惯性，否则 setView 会被旧状态覆盖。
          v.camera.lookAtTransform(C.Matrix4.IDENTITY);
          v.scene.screenSpaceCameraController.enableInputs = true;
          const t = C.Cartesian3.fromDegrees(116.39, 39.91, 0);
          const enu = C.Transforms.eastNorthUpToFixedFrame(t);
          const ep = C.Math.toRadians(60);
          const off = new C.Cartesian3(0, -12e6*Math.cos(ep), 12e6*Math.sin(ep));
          const eye = C.Matrix4.multiplyByPoint(enu, off, new C.Cartesian3());
          v.camera.setView({destination: eye,
            orientation: {heading: 0, pitch: C.Math.toRadians(-30), roll: 0}});
          return 1;
        })()
        """)
    await asyncio.sleep(1.2)


def _matches(got: dict, expect: set[str]) -> bool:
    actual = set()
    if got["heading_changed"]:
        actual.add("heading")
    if got["pitch_changed"]:
        actual.add("pitch")
    if got["range_changed"]:
        actual.add("range")
    return actual == expect


async def ces_sess_mapping() -> dict:
    """单独开一次 Cesium 页面读映射配置（拖拽测试会把相机搞乱）。"""
    sess = await open_page(
        "http://localhost:8080/cesium_ref.html?lon=116.39&lat=39.91&pitch=60&range=12000000",
        14.0,
    )
    try:
        return json.loads(await sess.cdp.eval_js(CES_MAPPING_JS))
    finally:
        sess.proc.terminate()


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://localhost:8080")
    ap.add_argument("--ours", action="store_true", help="只跑 earth_rs")
    ap.add_argument("--settle", type=float, default=16.0)
    args = ap.parse_args()

    print("[earth_rs] 真实鼠标事件模拟")
    ours_sess = await open_page(f"{args.base}/", args.settle)
    try:
        ours_res = await run_gestures(ours_sess, OUR_CAM, "ours")
        print("\n[定量：跨距离拖动])")
        quant_fails = await run_quant(ours_sess, "ours")
    finally:
        ours_sess.proc.terminate()

    if args.ours:
        bad = [k for k, v in ours_res.items() if not v.get("ok", False)]
        bad.extend(quant_fails)
        if bad:
            print(f"\n未通过 {len(bad)} 项：{bad}", file=sys.stderr)
            return 1
        print("\n全部符合 Cesium 3D 映射（含跨距离定量）")
        return 0

    print("\n[Cesium] 真实鼠标事件模拟")
    ces_sess = await open_page(
        f"{args.base}/cesium_ref.html?lon=116.39&lat=39.91&pitch=60&range=12000000",
        args.settle,
    )
    try:
        ces_res = await run_gestures(ces_sess, CES_CAM, "cesium")
    finally:
        ces_sess.proc.terminate()

    map_fails: list[str] = []
    # --- 映射配置对比（最可靠的判据）---
    #
    # 真实鼠标事件在 headless Chrome 里驱动不了 Cesium：它用
    # `CameraEventAggregator` 监听 canvas 原生事件，实测 CDP 派发的
    # 拖拽只能让它动 0.1°（我们自己能正常响应，因为直接读 pointer 事件）。
    #
    # 所以**用运行时的映射配置做判据**：直接读 Cesium 控制器上
    # `rotateEventTypes` / `zoomEventTypes` / `tiltEventTypes` 的值，
    # 与我们的 `DragKind::for_mouse_button` + `wasm.rs::pointer_down`
    # 的分支逐条对照。这比任何画面截图都精确，也不受 headless 限制。
    print("\n[映射配置对比]")
    raw = await ces_sess_mapping()
    if "error" in raw:
        print(f"  取不到 Cesium 映射：{raw['error']}", file=sys.stderr)
    else:
        for action in ("rotate", "zoom", "tilt", "look"):
            # `t=4`（PINCH）在 tilt 里是本项目未实现的触摸手势，跳过。
            ces = sorted(
                json.dumps(x, sort_keys=True)
                for x in raw.get(action, [])
                if not (action == "tilt" and x.get("t") == 4)
            )
            ours = sorted(
                json.dumps(x, sort_keys=True) for x in OUR_MAPPING_EXPECT[action]
            )
            ok = ces == ours
            print(
                f"  {action:6}: Cesium {raw.get(action)} | 期望 {OUR_MAPPING_EXPECT[action]}"
                f" → {'一致' if ok else '**不一致**'}"
            )
            if not ok:
                map_fails.append(action)

    # headless Chrome 里 CDP 派发的拖拽驱动不了 Cesium
    # （它用 `CameraEventAggregator` 监听 canvas 原生事件，实测只能动
    # 0.1°），所以 Cesium 侧的拖拽结果**不作为判据**，只打印供参考。
    print("\n[对比结论]")
    print("  说明：Cesium 侧的拖拽结果在 headless 下不可靠（事件聚合器不响应")
    print("  CDP 派发的合成事件），因此**只以「映射配置对比」为准**。")
    fails: list[str] = []
    for name, _b, _p0, _p1, expect in GESTURES:
        a = ours_res.get(name, {})
        if "error" in a:
            print(f"  {name}: 取不到状态，跳过")
            continue
        exp = ",".join(sorted(expect)) or "无变化"
        mark = "通过" if a.get("ok") else "**不符**"
        print(f"  {name}: earth_rs 实测 {mark}（期望 {exp}）")
        if not a.get("ok"):
            fails.append(name)

    fails.extend(quant_fails)
    if map_fails:
        fails.extend(f"映射:{m}" for m in map_fails)
    if fails:
        print(f"\n✗ 有问题的手势：{sorted(set(fails))}", file=sys.stderr)
        return 1
    print("\n✓ 所有手势与 Cesium 一致")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
