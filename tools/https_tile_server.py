#!/usr/bin/env python3
"""给 HTTPS 瓦片链路做端到端验证用的本地 TLS 服务器。

# 为什么需要它

Web 端（`serve_web.py`）走浏览器 `fetch`，HTTPS 由浏览器托管。
但**原生**路径是自己实现的 HTTP 客户端，加了 TLS 之后必须验证
「引擎 → 传输层 → TLS 握手 → 解密 → 瓦片解码」整条链路真的通，
而不只是传输层单测通过。

# 做法

用自签证书在本地起一个 https 服务，返回确定性的彩色 PPM 瓦片
（与 `tile_http_server.py` 完全相同的算法，保证两者产出可比）。
证书用 Python 的 `ssl` 模块现场生成——依赖 `cryptography` 包。

    pip install cryptography

# 用法

    python tools/https_tile_server.py              # 8097 端口
    python tools/https_tile_server.py 8443

然后在 viewer 侧：

    EARTH_HTTP_FETCH=1 \
    EARTH_TILES_URL="https://127.0.0.1:8097/tiles/{z}/{x}/{y}.ppm" \
    cargo run --release -p earth-viewer -- render 800 600

**注意**：自签证书不在 `webpki-roots` 里，`HttpsTransport` 会拒绝。
所以这个脚本的用途是「验证握手会失败得干净」，而不是「能取到瓦片」；
真正的取瓦片验证请用 `https://` 公共源（见 `tests/https_live.rs`）
或把自签 CA 加进信任链的调试构建。

脚本会打印证书的 DER 路径，供需要时手工注入。
"""

from __future__ import annotations

import argparse
import hashlib
import ssl
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

TILE = 128


def tile_bytes(z: int, x: int, y: int) -> bytes:
    """按 z/x/y 生成确定性的彩色 PPM 瓦片（与 tile_http_server.py 一致）。"""
    digest = hashlib.sha256(f"{z}/{x}/{y}".encode()).digest()
    r, g, b = digest[0], digest[1], digest[2]
    header = f"P6\n{TILE} {TILE}\n255\n".encode()
    body = bytearray()
    for py in range(TILE):
        for px in range(TILE):
            check = 18 if ((px // 16 + py // 16) % 2 == 0) else 0
            body += bytes(
                (
                    min(255, r + check),
                    min(255, g + check),
                    min(255, b + check),
                )
            )
    return header + bytes(body)


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if not path.startswith("/tiles/"):
            self.send_error(404, "not found")
            return
        rel = path[len("/tiles/") :]
        parts = rel.split("/")
        if len(parts) != 3 or not parts[2].endswith(".ppm"):
            self.send_error(400, "bad tile path")
            return
        try:
            z, x = int(parts[0]), int(parts[1])
            y = int(parts[2][: -len(".ppm")])
        except ValueError:
            self.send_error(400, "bad tile numbers")
            return
        data = tile_bytes(z, x, y)
        self.send_response(200)
        self.send_header("Content-Type", "image/x-portable-pixmap")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, fmt: str, *args: object) -> None:
        sys.stderr.write("[https-tile] " + fmt % args + "\n")


def make_self_signed(out_dir: Path) -> tuple[Path, Path]:
    """生成自签证书与私钥。"""
    try:
        from cryptography import x509
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import rsa
        from cryptography.x509.oid import NameOID
        import datetime
        import ipaddress
    except ImportError:
        raise SystemExit(
            "需要 cryptography：pip install cryptography\n"
            "（仅生成自签证书用，不影响项目本身）"
        ) from None

    out_dir.mkdir(parents=True, exist_ok=True)
    key_path = out_dir / "tile_selfsigned.key"
    cert_path = out_dir / "tile_selfsigned.crt"
    if cert_path.is_file() and key_path.is_file():
        return cert_path, key_path

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    subject = issuer = x509.Name(
        [x509.NameAttribute(NameOID.COMMON_NAME, "localhost")]
    )
    now = datetime.datetime.now(datetime.UTC)
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(days=1))
        .not_valid_after(now + datetime.timedelta(days=365))
        .add_extension(
            x509.SubjectAlternativeName(
                [
                    x509.DNSName("localhost"),
                    x509.IPAddress(ipaddress.IPv4Address("127.0.0.1")),
                ]
            ),
            critical=False,
        )
        .sign(key, hashes.SHA256())
    )
    key_path.write_bytes(
        key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        )
    )
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    # 顺便存一份 DER，方便手工加进信任链。
    (out_dir / "tile_selfsigned.der").write_bytes(
        cert.public_bytes(serialization.Encoding.DER)
    )
    return cert_path, key_path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("port", nargs="?", type=int, default=8097)
    ap.add_argument(
        "--cert-dir",
        type=Path,
        default=Path("target/tls"),
        help="证书输出目录",
    )
    args = ap.parse_args()

    cert, key = make_self_signed(args.cert_dir)
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(certfile=str(cert), keyfile=str(key))

    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    srv.socket = ctx.wrap_socket(srv.socket, server_side=True)
    print(f"serving HTTPS tiles on https://127.0.0.1:{args.port}/tiles/{{z}}/{{x}}/{{y}}.ppm")
    print(f"  certificate: {cert}")
    print(f"  DER (for manual trust): {args.cert_dir / 'tile_selfsigned.der'}")
    print("  注意：自签证书不在 webpki-roots 里，HttpsTransport 会拒绝——")
    print("        本脚本用于验证「握手失败得干净」，取真实瓦片请用公共 https 源。")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
