#!/usr/bin/env bash
# 构建 Web 版：wasm-pack 生成 JS 胶水 → web/pkg/。
#
# 前置：
#   rustup target add wasm32-unknown-unknown
#   cargo install wasm-pack --locked
#
# 用法：
#   ./tools/build_web.sh            # release（wasm-opt 优化）
#   ./tools/build_web.sh --dev      # 调试构建，快很多，wasm 更大
#
# 产物目录：web/pkg/（已被 .gitignore 忽略）
# 本地预览：
#   python -m http.server -d web 8080
#   打开 http://localhost:8080
set -euo pipefail

cd "$(dirname "$0")/.."

PROFILE=release
PROFILE_FLAGS=()
if [[ "${1:-}" == "--dev" ]]; then
    PROFILE=dev
    PROFILE_FLAGS=(--dev)
fi

# wasm-pack 会自己跑 cargo build；这里只做前置检查，
# 免得用户等了几分钟才发现缺 target。
if ! rustup target list --installed 2>/dev/null | grep -qx wasm32-unknown-unknown; then
    echo "缺少 wasm32 target，正在安装…" >&2
    rustup target add wasm32-unknown-unknown
fi
if ! command -v wasm-pack >/dev/null 2>&1; then
    echo "缺少 wasm-pack：cargo install wasm-pack --locked" >&2
    exit 1
fi

echo "构建 Web 版（$PROFILE）…"
wasm-pack build apps/earth-viewer \
    --target web \
    --out-dir ../../web/pkg \
    --no-pack \
    --no-typescript \
    "${PROFILE_FLAGS[@]}"

# wasm-pack 的 --out-dir 是相对 crate 目录的，所以上面写成 ../../web/pkg。
if [[ ! -f web/pkg/earth_viewer_wasm.js ]]; then
    echo "构建产物缺失：web/pkg/earth_viewer_wasm.js" >&2
    exit 1
fi

# --- Web 端影像 -----------------------------------------------------------
#
# 引擎只认 PPM（原生路径从磁盘读），而浏览器端更希望是压缩过的 PNG：
# 2048×1024 的 PPM 有 6 MB，PNG 约 2 MB。这里做一次转换。
#
# 源文件不存在时**不报错**：影像是可选数据，缺了页面回退程序化底图，
# 依然是可运行的蓝色地球（与原生路径的行为一致）。
WEB_IMG=web/earth_equirect.png
if [[ -f "$WEB_IMG" && "$WEB_IMG" -nt assets/earth_equirect.ppm ]]; then
    echo "Web 影像已是新的，跳过转换。"
elif [[ -f assets/earth_equirect.ppm ]]; then
    echo "转换影像：assets/earth_equirect.ppm → $WEB_IMG"
    if python -c "import PIL" 2>/dev/null; then
        python - "$WEB_IMG" <<'PY'
import sys
src = "assets/earth_equirect.ppm"
data = open(src, "rb").read()
# P6\n<w> <h>\n<max>\n
end = data.index(b"255\n") + 4
head = data[:end].split()
w, h = int(head[1]), int(head[2])
from PIL import Image
Image.frombytes("RGB", (w, h), data[end:]).save(sys.argv[1], optimize=True)
PY
    else
        echo "  缺少 Pillow，跳过 PNG 转换；页面将回退程序化底图。" >&2
        echo "  安装： pip install pillow" >&2
    fi
else
    echo "未找到 assets/earth_equirect.ppm，页面将使用程序化底图。"
    echo "（可运行 python tools/fetch_imagery.py 获取真实卫星影像）"
fi

# --- 校验：每个 `#[wasm_bindgen] pub fn` 都真的导出了 ---
#
# 踩过两次同一个坑：把 `#[wasm_bindgen]` 写在文档注释的同一行，
# 属性成了注释的一部分。**编译不报错**，但函数根本不会导出——
# 页面 import 时才炸，而且是「does not provide an export named X」
# 这种一句话的运行时错误，很难和 Rust 源码联系起来。
#
# 这里对比两边的名字集合，不一致就让构建失败。
python - <<'PY'
import re, sys
from pathlib import Path

src = Path("apps/earth-viewer/src/wasm.rs").read_text(encoding="utf-8")
js = Path("web/pkg/earth_viewer_wasm.js").read_text(encoding="utf-8")

want = set(re.findall(r"#\[wasm_bindgen\]\s*pub\s+(?:async\s+)?fn\s+(\w+)", src))
have = set(re.findall(r"^export function (\w+)\(", js, flags=re.M))

missing = sorted(want - have)
if missing:
    print(
        "错误：这些函数标记了 #[wasm_bindgen] 但没有出现在 JS 导出里：\n  "
        + "\n  ".join(missing)
        + "\n常见原因：属性被写进了文档注释行（`/// xx.#[wasm_bindgen]`）。",
        file=sys.stderr,
    )
    sys.exit(1)
print(f"导出校验通过：{len(want)} 个函数")
PY

# --- 3D Tiles 演示数据 ----------------------------------------------------
#
# 生成一套自包含的 tileset.json + b3dm，供 ?tileset= 参数验证 3D Tiles
# 链路。纯确定性生成（无外部依赖），所以每次都重建也无所谓。
if [[ -f tools/make_tiles3d_demo.py ]]; then
    echo "生成 3D Tiles 演示数据…"
    python tools/make_tiles3d_demo.py web/tiles3d | tail -n 1
fi

echo
echo "完成。wasm 产物："
ls -lh web/pkg/ | sed 's/^/  /'
if [[ -f "$WEB_IMG" ]]; then
    echo "Web 影像："
    ls -lh "$WEB_IMG" | sed 's/^/  /'
fi
echo
# 不要提示 `python -m http.server`：在 Content-Type 注册表被改坏的系统上，
# 它会把 .js 发成 text/plain，浏览器严格 MIME 检查直接拒绝加载 ES module，
# 报错是 "Expected a JavaScript-or-Wasm module script…"。serve_web.py
# 在进程内覆盖了扩展名映射，不依赖系统注册表。
echo "本地预览（MIME 正确，必须用这个而不是 python -m http.server）："
echo "  python tools/serve_web.py 8080        # http://localhost:8080"
echo "需要支持 WebGPU 的浏览器（Chrome/Edge 113+）。"
