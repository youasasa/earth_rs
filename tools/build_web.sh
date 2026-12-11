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

echo
echo "完成。产物："
ls -lh web/pkg/ | sed 's/^/  /'
echo
# 不要提示 `python -m http.server`：在 Content-Type 注册表被改坏的系统上，
# 它会把 .js 发成 text/plain，浏览器严格 MIME 检查直接拒绝加载 ES module，
# 报错是 "Expected a JavaScript-or-Wasm module script…"。serve_web.py
# 在进程内覆盖了扩展名映射，不依赖系统注册表。
echo "本地预览（MIME 正确，必须用这个而不是 python -m http.server）："
echo "  python tools/serve_web.py 8080        # http://localhost:8080"
echo "需要支持 WebGPU 的浏览器（Chrome/Edge 113+）。"
