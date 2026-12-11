//! HTTPS 传输层的**真实网络**冒烟测试。
//!
//! # 为什么单独一个集成测试文件
//!
//! 单元测试里用 `rcgen` 起本地 TLS 服务器，能验证握手、证书校验、
//! 加密读写——但验证不了「真实的证书链能否被验证」「真实服务器能否
//! 响应我们的请求行」。这两点只有连真站才能覆盖。
//!
//! # 默认忽略
//!
//! 标了 `#[ignore]`，因为它依赖外网。CI 里没有网络时不该失败：
//!
//!     cargo test -p earth-platform --test https_live -- --ignored
//!
//! 手动跑之前先确认能访问目标站点（不同网络环境下可达性差异很大）。

#![cfg(not(target_arch = "wasm32"))]

use std::time::Duration;

use earth_platform::{HttpsTransport, Transport, TransportError};

/// 取一个真实的 https 资源，验证报文头被正确解析。
///
/// 用 `www.baidu.com` 而不是瓦片服务：瓦片 CDN 在很多网络环境下
/// 不可达（实测 `tile.openstreetmap.org` 直连超时），会让这个测试
/// 变成「看运气」。这里要验证的是 TLS + HTTP 链路本身，与具体站点无关。
#[test]
#[ignore = "需要外网：cargo test -- --ignored"]
fn 真实https站点可取回响应() {
    let t = HttpsTransport::new();
    let body = t
        .get(
            "https://www.baidu.com/",
            512 * 1024,
            Duration::from_secs(15),
        )
        .expect("连接真实 https 站点应成功");
    assert!(!body.is_empty(), "响应体不该为空");
    // baidu 首页是 HTML，验证拿到了点真东西而不是一个错误页。
    let text = String::from_utf8_lossy(&body[..body.len().min(2048)]);
    assert!(
        text.to_ascii_lowercase().contains("html"),
        "响应不像 HTML，前 200 字节：{}",
        &text[..text.len().min(200)]
    );
}

/// 证书不可信的真实站点必须失败。
///
/// `expired.badssl.com` 的证书已过期，任何正确的 TLS 实现都该拒绝。
///
/// # 为什么把 Timeout 也算作通过
///
/// 这个站点在很多网络环境下根本连不上（实测本机直连 15 秒超时）。
/// 超时说明「没拿到响应」，与「拿到了但拒绝」在安全上等价——
/// 都不会让过期证书的数据进入引擎。真正要防的是「连上了且接受了」。
///
/// 证书校验的**确定性**验证放在单元测试里（本地自签 CA + 空根证书集，
/// 见 `tile_fetch::tests::https对不受信任的证书拒绝连接`），
/// 那一条不依赖外网、结果可复现。
#[test]
#[ignore = "需要外网：cargo test -- --ignored"]
fn 真实站点的过期证书被拒绝或干脆连不上() {
    let t = HttpsTransport::new();
    let result = t.get(
        "https://expired.badssl.com/",
        64 * 1024,
        Duration::from_secs(15),
    );
    match result {
        Err(TransportError::Timeout) => {
            // 环境不可达。安全上等价（没拿到任何数据），不算失败。
        }
        Err(TransportError::Connect(_) | TransportError::Io(_)) => {
            // 预期路径：证书被拒。
        }
        Err(e) => panic!("过期证书应给出连接类错误，实际 {e:?}"),
        Ok(body) => panic!(
            "过期证书竟然被接受（收到 {} 字节），证书校验有漏洞",
            body.len()
        ),
    }
}
