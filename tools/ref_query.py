#!/usr/bin/env python3
"""查询 CesiumJS / cesium-rust 的文件树，辅助「按需拉取单文件」的工作流。

背景：本机 `github.com` 与 `raw.githubusercontent.com` 不通，
只有 `api.github.com` 与 `codeload.github.com` 可达，且后者下载 256MB
的源码包会超时截断。因此实际可行的方案是：

  1. 本脚本查本地已缓存的文件树（秒级，无需网络）
  2. 用 `fetch` 子命令按路径精确拉取单个文件

用法：

    # 统计某目录下有多少文件
    python tools/ref_query.py ls packages/engine/Source/Scene

    # 模糊搜索文件名
    python tools/ref_query.py find Model

    # 看某 crate 的模块清单
    python tools/ref_query.py crate cesium-renderer

    # 拉取单个文件到本地
    python tools/ref_query.py fetch cesium-rust crates/cesium-renderer/src/pipeline_cache.rs
    python tools/ref_query.py fetch cesium packages/engine/Source/Scene/Tileset.js
"""

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REF = ROOT / ".workbuddy" / "reference"

REPOS = {
    "cesium": {
        "tree": REF / "cesium-1.146-tree.json",
        "repo": "CesiumGS/cesium",
        "ref": "1.146",
    },
    "cesium-rust": {
        "tree": REF / "cesium-rust-tree.json",
        "repo": "jinjun1994/cesium-rust",
        "ref": "main",
    },
}


def load_tree(alias: str) -> list[dict]:
    info = REPOS.get(alias)
    if not info:
        sys.exit(f"未知仓库 {alias}，可选：{', '.join(REPOS)}")
    path = info["tree"]
    if not path.exists():
        sys.exit(f"文件树未缓存：{path}\n请先运行 tools/fetch_tree.py")
    return json.loads(path.read_text(encoding="utf-8"))["tree"]


def blobs(alias: str) -> list[dict]:
    return [x for x in load_tree(alias) if x["type"] == "blob"]


def cmd_ls(alias: str, prefix: str) -> None:
    prefix = prefix.rstrip("/") + "/"
    items = []
    for x in blobs(alias):
        p = x["path"]
        if not p.startswith(prefix):
            continue
        rest = p[len(prefix) :]
        if "/" in rest:
            items.append(rest.split("/")[0] + "/")
        else:
            items.append(f"{rest}  ({x.get('size', 0)} B)")

    dirs = sorted({i for i in items if i.endswith("/")})
    files = sorted({i for i in items if not i.endswith("/")})
    for d in dirs:
        count = sum(1 for x in blobs(alias) if x["path"].startswith(prefix + d))
        print(f"  {d:<40} {count:5d} files")
    for f in files:
        print(f"    {f}")
    print(f"\n{len(dirs)} 个目录，{len(files)} 个文件")


def cmd_find(alias: str, keyword: str) -> None:
    kw = keyword.lower()
    hits = [x for x in blobs(alias) if kw in x["path"].lower()]
    for x in hits[:80]:
        print(f"{x.get('size', 0):>9}  {x['path']}")
    print(f"\n共 {len(hits)} 个匹配" + ("（仅显示前 80）" if len(hits) > 80 else ""))


def cmd_crate(alias: str, crate: str) -> None:
    prefix = f"crates/{crate}/src/"
    files = [x for x in blobs(alias) if x["path"].startswith(prefix)]
    if not files:
        sys.exit(f"未找到 crate {crate}")
    total = sum(x.get("size", 0) for x in files)
    print(f"{crate}: {len(files)} 个文件，共 {total / 1024:.0f} KB\n")
    for x in sorted(files, key=lambda v: -v.get("size", 0))[:40]:
        rel = x["path"][len(prefix) :]
        print(f"{x.get('size', 0):>9}  {rel}")
    if len(files) > 40:
        print(f"... 另有 {len(files) - 40} 个")


def cmd_fetch(alias: str, path: str) -> None:
    info = REPOS[alias]
    url = f"https://api.github.com/repos/{info['repo']}/contents/{path}"
    out = REF / "fetched" / alias / path
    out.parent.mkdir(parents=True, exist_ok=True)
    # 网络不稳，用分段续传循环，避免单次超时截断
    for attempt in range(1, 9):
        proc = subprocess.run(
            [
                "curl", "-sS", "-C", "-", "-m", "24",
                "-H", "Accept: application/vnd.github.raw",
                url, "-o", str(out),
            ],
            capture_output=True,
        )
        size = out.stat().st_size if out.exists() else 0
        print(f"[{attempt}] {size} B")
        # 400 B 以下多半是 API 错误 JSON
        if size > 400:
            head = out.read_bytes()[:1]
            if head not in (b"{",):
                print(f"已保存：{out}")
                return
        if proc.returncode != 0 and size == 0:
            continue
    sys.exit("拉取失败，请检查代理或路径")


def main() -> None:
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(0)

    cmd = sys.argv[1]
    alias = sys.argv[2]
    arg = sys.argv[3] if len(sys.argv) > 3 else ""

    if cmd == "ls":
        cmd_ls(alias, arg)
    elif cmd == "find":
        cmd_find(alias, arg)
    elif cmd == "crate":
        cmd_crate(alias, arg)
    elif cmd == "fetch":
        if not arg:
            sys.exit("需要给出文件路径")
        cmd_fetch(alias, arg)
    else:
        sys.exit(f"未知子命令 {cmd}\n{__doc__}")


if __name__ == "__main__":
    main()
