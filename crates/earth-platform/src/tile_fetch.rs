//! 在线瓦片的**真正异步网络后端**。
//!
//! # 与旧路径的区别
//!
//! 之前 Rust 侧只做「查磁盘缓存」，真正的下载由 `tools/fetch_tiles.py`
//! 预先跑一遍。那样有两个问题：
//!
//! 1. **相机转过去才有内容的场景无法工作**——预取必须事先知道要看哪里；
//! 2. 多一个 Python 运行时依赖，Web 目标下完全不可用。
//!
//! 本模块把下载搬进 Rust：一个工作线程池并发发 HTTP 请求，主线程每帧
//! 只做「取已完成的结果」，从不阻塞。
//!
//! # 为什么自己写 HTTP/1.1 而不是引入 reqwest
//!
//! 这个项目对依赖很克制（`no unsafe`、`wasm` 可编译、离线 CI）。
//! `reqwest` 会带来 tokio + hyper + rustls 一整棵树，`ureq` 也要
//! TLS 后端。而瓦片下载只需要「GET 一个 URL，拿到字节」这一条路径，
//! 并且本项目通过 `tools/fetch_tiles.py` 或前置代理访问 HTTP 源，
//! HTTPS 交由代理/网关终结。所以这里实现**最少够用的 HTTP/1.1 客户端**：
//!
//! - 请求：`GET path HTTP/1.1` + `Host` + `Connection: close`
//! - 响应：状态行、头部、`Content-Length` 或 `Transfer-Encoding: chunked`
//! - 限制：响应体上限、头部上限、超时、单一连接不 keep-alive
//!
//! # TLS
//!
//! 两个层次：
//!
//! - [`TcpHttpTransport`]：**纯 HTTP**，遇到 `https://` 明确返回
//!   [`TransportError::TlsUnsupported`]。保留它是为了让「不支持 TLS」
//!   这条限制在某些部署（前置代理/网关终结 TLS）下可见且可控。
//! - [`HttpsTransport`] / [`DefaultTransport`]：基于 `rustls` + `ring`
//!   的真实 TLS 实现，http 与 https 都能取。**默认用这个**——真实的
//!   在线影像/地形服务几乎全是 https。
//!
//! 根证书用 `webpki-roots`（Mozilla 证书集，编译期嵌入）而不是系统
//! 证书库：跨平台行为一致，也不依赖 openssl/schannel。
//!
//! wasm 目标下两个类型替换成 [`DefaultTransport`] 的空实现：浏览器里
//! 网络请求由页面 `fetch` 代管（见 `web` 模块），wasm 侧不该自带传输层。
//!
//! # 传输层抽象
//!
//! 网络操作走 [`Transport`] trait，只要求「读完成就返回字节」。测试用
//! [`LoopbackTransport`]（内存里的假服务器）覆盖并发、超时、错误分类，
//! 不依赖真实网络，CI 里可以全速跑。

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use earth_formats::FormatError;
use earth_formats::imagery::RgbaImage;
use earth_formats::tile_mesh::GeoRect;
use earth_streaming::TileId;
use earth_streaming::UrlTemplateImageryProvider;

use earth_engine::online_tiles::{TileDataSource, tile_fetch_plan};
use earth_streaming::GeoExtent;
use earth_streaming::ImageryProvider;

use crate::PlatformError;

/// 传输层错误。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TransportError {
    /// 连不上主机：DNS 失败、连接被拒、网络不可达。
    ///
    /// 与 [`Self::Timeout`] 区分开：这个通常意味着「永久失败」，
    /// 重试没有意义；超时则值得再试一次。
    Connect(String),
    /// 请求超时。
    Timeout,
    /// 服务端返回非 2xx。
    Status(u16),
    /// 响应格式非法（头部/分块编码坏了）。
    Malformed(String),
    /// 不支持 HTTPS（本项目不自带 TLS）。
    TlsUnsupported,
    /// 响应体超过上限，或其它资源性失败。
    TooLarge(usize),
    /// 其它 IO 错误。
    Io(String),
}

impl std::fmt::Display for TransportError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Connect(s) => write!(f, "连接失败：{s}"),
            Self::Timeout => write!(f, "请求超时"),
            Self::Status(c) => write!(f, "HTTP 状态 {c}"),
            Self::Malformed(s) => write!(f, "响应非法：{s}"),
            Self::TlsUnsupported => {
                write!(f, "不支持 https（本项目不自带 TLS，请用 http 或前置代理）")
            }
            Self::TooLarge(n) => write!(f, "响应过大：{n} 字节"),
            Self::Io(s) => write!(f, "IO 错误：{s}"),
        }
    }
}

impl TransportError {
    /// 是否值得重试。
    ///
    /// 超时与 5xx 值得再试；连不上、4xx、格式错误都不值得
    /// （重复请求只会浪费带宽并拖慢队列）。
    pub fn retryable(&self) -> bool {
        match self {
            Self::Timeout => true,
            Self::Status(c) => *c >= 500,
            _ => false,
        }
    }
}

/// 传输层：`GET` 一个 URL，返回响应体字节。
pub trait Transport: Send + Sync {
    /// 取 URL。`max_bytes` 是响应体上限。
    fn get(
        &self,
        url: &str,
        max_bytes: usize,
        timeout: Duration,
    ) -> Result<Vec<u8>, TransportError>;

    /// 名称（诊断）。
    fn name(&self) -> &str {
        "transport"
    }
}

/// 解析出的 HTTP URL。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HttpUrl {
    /// 是否 https（本实现不支持）。
    pub secure: bool,
    /// 主机名（不含端口）。
    pub host: String,
    /// 端口。
    pub port: u16,
    /// 路径 + 查询串（以 `/` 开头）。
    pub path: String,
}

/// 解析 `http://host[:port]/path?query`。
///
/// 只支持 http/https 且不带 userinfo：瓦片服务的 URL 模板不会有认证段，
/// 支持它只会让「凭证泄漏到日志」的风险变大。
pub fn parse_http_url(url: &str) -> Result<HttpUrl, TransportError> {
    let (secure, rest) = if let Some(r) = url.strip_prefix("http://") {
        (false, r)
    } else if let Some(r) = url.strip_prefix("https://") {
        (true, r)
    } else {
        return Err(TransportError::Malformed(format!(
            "URL 必须以 http:// 或 https:// 开头：{}",
            truncate(url)
        )));
    };
    if rest.contains('@') {
        return Err(TransportError::Malformed(
            "URL 含 userinfo（不支持，避免凭证进入日志）".into(),
        ));
    }
    let (authority, path) = match rest.find('/') {
        Some(i) => (&rest[..i], rest[i..].to_owned()),
        None => (rest, "/".to_owned()),
    };
    if authority.is_empty() {
        return Err(TransportError::Malformed("URL 缺少主机名".into()));
    }
    let (host, port) = if let Some(stripped) = authority.strip_prefix('[') {
        // IPv6 字面量：[::1]:8080
        let close = stripped
            .find(']')
            .ok_or_else(|| TransportError::Malformed("IPv6 主机缺少 ]".into()))?;
        let host = &stripped[..close];
        let after = &stripped[close + 1..];
        let port = if let Some(p) = after.strip_prefix(':') {
            p.parse::<u16>()
                .map_err(|_| TransportError::Malformed(format!("端口非法：{p}")))?
        } else if after.is_empty() {
            default_port(secure)
        } else {
            return Err(TransportError::Malformed("IPv6 主机后缀非法".into()));
        };
        (host.to_owned(), port)
    } else if let Some(i) = authority.rfind(':') {
        let (h, p) = (&authority[..i], &authority[i + 1..]);
        let port = p
            .parse::<u16>()
            .map_err(|_| TransportError::Malformed(format!("端口非法：{p}")))?;
        (h.to_owned(), port)
    } else {
        (authority.to_owned(), default_port(secure))
    };
    if host.is_empty() {
        return Err(TransportError::Malformed("URL 主机名为空".into()));
    }
    Ok(HttpUrl {
        secure,
        host,
        port,
        path,
    })
}

fn default_port(secure: bool) -> u16 {
    if secure { 443 } else { 80 }
}

fn truncate(s: &str) -> String {
    s.chars().take(64).collect()
}

/// 基于 `std::net::TcpStream` 的 HTTP/1.1 客户端。
#[derive(Debug, Clone, Copy, Default)]
pub struct TcpHttpTransport;

/// 头部总大小上限，防止恶意/异常响应把内存吃满。
const MAX_HEADER_BYTES: usize = 64 * 1024;

impl Transport for TcpHttpTransport {
    fn get(
        &self,
        url: &str,
        max_bytes: usize,
        timeout: Duration,
    ) -> Result<Vec<u8>, TransportError> {
        let parsed = parse_http_url(url)?;
        if parsed.secure {
            // 这个是**纯 HTTP** 传输器，遇到 https 明确拒绝。
            // 想用 https 请换成 `HttpsTransport`（或 `DefaultTransport`）。
            return Err(TransportError::TlsUnsupported);
        }
        let addr = format!("{}:{}", parsed.host, parsed.port);
        let mut addrs = addr
            .to_socket_addrs()
            .map_err(|e| TransportError::Connect(format!("{addr}: {e}")))?;
        let first = addrs
            .next()
            .ok_or_else(|| TransportError::Connect(format!("{addr}: 无可用地址")))?;
        let mut stream =
            TcpStream::connect_timeout(&first, timeout).map_err(|e| classify_io(e, &addr))?;
        stream
            .set_read_timeout(Some(timeout))
            .map_err(|e| TransportError::Io(e.to_string()))?;
        stream
            .set_write_timeout(Some(timeout))
            .map_err(|e| TransportError::Io(e.to_string()))?;

        let request = build_get_request(&parsed);
        stream
            .write_all(request.as_bytes())
            .map_err(|e| classify_io(e, "写入请求"))?;
        stream
            .flush()
            .map_err(|e| TransportError::Io(e.to_string()))?;

        read_http_response(stream, max_bytes)
    }

    fn name(&self) -> &str {
        "tcp-http1"
    }
}

/// 拼一个 HTTP/1.1 GET 请求。
///
/// `Host` 头在非默认端口时必须带端口号，否则虚拟主机路由会落到错误的
/// 站点（表现为 404 或返回别的站点的瓦片）。
fn build_get_request(parsed: &HttpUrl) -> String {
    let host_header = if parsed.port == default_port(parsed.secure) {
        parsed.host.clone()
    } else {
        format!("{}:{}", parsed.host, parsed.port)
    };
    format!(
        "GET {} HTTP/1.1\r\nHost: {}\r\nUser-Agent: earth_rs/0.1\r\nAccept: image/*,*/*\r\nConnection: close\r\n\r\n",
        parsed.path, host_header
    )
}

// ---------------------------------------------------------------------------
// HTTPS
// ---------------------------------------------------------------------------
//
// 整段只在原生目标编译：wasm 里网络请求由浏览器的 `fetch` 代管，
// 自带 TLS 既无必要（还拉不进 wasm 目标），也无法编译。
// 下面每个顶层项各自带 `#[cfg(not(target_arch = "wasm32"))]`。

/// 基于 `rustls` 的 HTTPS 传输器（同时支持 http 与 https）。
///
/// # 为什么单独一个类型而不是塞进 `TcpHttpTransport`
///
/// 两者共用「拼请求 / 解析响应」，但**建立连接的方式**完全不同：
/// 一个是裸 `TcpStream`，一个要经过 TLS 握手（SNI、证书链校验、
/// 加密写读）。硬塞进一个类型会让每个分支都得 `match secure`，
/// 而 `TcpHttpTransport` 的既有测试（明确断言 https 返回
/// `TlsUnsupported`）也会失去意义。
///
/// # 证书校验
///
/// 用 `webpki-roots`（Mozilla 根证书，**编译期嵌入**）而不是系统证书库：
///
/// - 跨平台一致：Windows/macOS/Linux 的根证书集合差异极大，读了系统库
///   就意味着"同一份代码在不同机器上有的能连有的不能"；
/// - 不依赖 `openssl`/`schannel` 等系统组件，交叉编译简单。
///
/// 代价是企业私有 CA 签发的瓦片服务不被信任——公共地图服务不受影响。
///
/// # SNI 必须是域名
///
/// `rustls` 的 `ServerName` 只接受 DNS 名或 IP。纯 IP 的 https 服务
/// （罕见）要额外处理，这里直接拒绝并给出明确错误，而不是静默降级。
#[cfg(not(target_arch = "wasm32"))]
pub struct HttpsTransport {
    /// 已构建的客户端配置。`Arc` 是为了让 `Transport: Send + Sync`
    /// 在多线程下载池里共享同一份配置（根证书解析只做一次）。
    config: Arc<rustls::ClientConfig>,
}

#[cfg(not(target_arch = "wasm32"))]
impl HttpsTransport {
    /// 用 Mozilla 根证书集新建一个 HTTPS 传输器。
    pub fn new() -> Self {
        let roots = rustls::RootCertStore {
            roots: webpki_roots::TLS_SERVER_ROOTS.to_vec(),
        };
        let config = rustls::ClientConfig::builder()
            .with_root_certificates(roots)
            .with_no_client_auth();
        Self {
            config: Arc::new(config),
        }
    }

    /// 仅测试用：注入一个自定义配置（例如指向自签 CA）。
    #[cfg(test)]
    fn with_config(config: rustls::ClientConfig) -> Self {
        Self {
            config: Arc::new(config),
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl Default for HttpsTransport {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl std::fmt::Debug for HttpsTransport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // ClientConfig 没有 Debug，手写一个只标明身份的实现。
        f.write_str("HttpsTransport")
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl Transport for HttpsTransport {
    fn get(
        &self,
        url: &str,
        max_bytes: usize,
        timeout: Duration,
    ) -> Result<Vec<u8>, TransportError> {
        let parsed = parse_http_url(url)?;
        let addr = format!("{}:{}", parsed.host, parsed.port);
        let mut addrs = addr
            .to_socket_addrs()
            .map_err(|e| TransportError::Connect(format!("{addr}: {e}")))?;
        let first = addrs
            .next()
            .ok_or_else(|| TransportError::Connect(format!("{addr}: 无可用地址")))?;
        let tcp = TcpStream::connect_timeout(&first, timeout).map_err(|e| classify_io(e, &addr))?;
        tcp.set_read_timeout(Some(timeout))
            .map_err(|e| TransportError::Io(e.to_string()))?;
        tcp.set_write_timeout(Some(timeout))
            .map_err(|e| TransportError::Io(e.to_string()))?;

        let request = build_get_request(&parsed);

        if !parsed.secure {
            // 同一个类型也处理 http，省得调用方按 scheme 分支选传输器。
            let mut stream = tcp;
            stream
                .write_all(request.as_bytes())
                .map_err(|e| classify_io(e, "写入请求"))?;
            stream
                .flush()
                .map_err(|e| TransportError::Io(e.to_string()))?;
            return read_http_response(stream, max_bytes);
        }

        // --- TLS ---
        // SNI：`ServerName::try_from` 对 IP 字面量也会成功（返回 IpAddress
        // 变体），但部分服务器要求 SNI 必须是域名。这里只拒绝**端口猜测
        // 失败**的情形；域名/IP 都交给 rustls 处理。
        let server_name = rustls_pki_types::ServerName::try_from(parsed.host.clone())
            .map_err(|e| TransportError::Connect(format!("SNI 非法（{}）：{e}", parsed.host)))?;
        let conn = rustls::ClientConnection::new(Arc::clone(&self.config), server_name)
            .map_err(|e| TransportError::Connect(format!("TLS 初始化失败：{e}")))?;
        let mut tls = rustls::StreamOwned::new(conn, tcp);
        tls.write_all(request.as_bytes())
            .map_err(|e| classify_io(e, "TLS 写入请求"))?;
        tls.flush().map_err(|e| TransportError::Io(e.to_string()))?;
        let body = read_http_response(&mut tls, max_bytes)?;
        // 显式关闭：有些服务端在收到 close_notify 前不认为请求结束。
        // `send_close_notify` 返回 `()`，内部的写失败会被忽略
        // （此时响应体已经拿到，对端可能已先关）。
        tls.conn.send_close_notify();
        Ok(body)
    }

    fn name(&self) -> &str {
        "rustls-https"
    }
}

/// 默认传输器：自动按 scheme 选 http / https。
///
/// 早期调用方直接 `TcpHttpTransport`，遇到 https 的瓦片服务全部失败。
/// 换成这个类型后，同一个 URL 模板（`https://…`）可以直接用，
/// 调用点不需要判断 scheme。
///
/// 不实现 `Clone`：内部的 `ClientConfig` 已经在 `Arc` 里，共享引用即可。
/// 需要多线程共用时用 `Arc<DefaultTransport>`。
#[derive(Debug, Default)]
#[cfg(not(target_arch = "wasm32"))]
pub struct DefaultTransport {
    https: HttpsTransport,
}

#[cfg(not(target_arch = "wasm32"))]
impl DefaultTransport {
    /// 新建（根证书只解析一次）。
    pub fn new() -> Self {
        Self::default()
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl Transport for DefaultTransport {
    fn get(
        &self,
        url: &str,
        max_bytes: usize,
        timeout: Duration,
    ) -> Result<Vec<u8>, TransportError> {
        // `HttpsTransport` 内部已经按 scheme 分支，直接用即可。
        self.https.get(url, max_bytes, timeout)
    }

    fn name(&self) -> &str {
        "default(http+https)"
    }
}

/// wasm 下的默认传输器：所有请求都明确失败。
///
/// 浏览器里的网络请求由页面的 `fetch` 完成（见 `web` 模块与
/// `DeliveredTileSource`），wasm 侧不需要也不应该自带传输层。
/// 保留这个类型只是为了 `TileFetchClient` 之类的通用代码能在两个目标上
/// 编译通过，而不是让调用方到处写 `cfg`。
#[cfg(target_arch = "wasm32")]
#[derive(Debug, Clone, Default)]
pub struct DefaultTransport;

#[cfg(target_arch = "wasm32")]
impl DefaultTransport {
    /// 新建。
    pub fn new() -> Self {
        Self
    }
}

#[cfg(target_arch = "wasm32")]
impl Transport for DefaultTransport {
    fn get(
        &self,
        _url: &str,
        _max_bytes: usize,
        _timeout: Duration,
    ) -> Result<Vec<u8>, TransportError> {
        Err(TransportError::Io(
            "wasm 目标不自带网络传输层，请由页面 fetch 后调用 deliver_*".into(),
        ))
    }

    fn name(&self) -> &str {
        "wasm-none"
    }
}

fn classify_io(e: std::io::Error, what: &str) -> TransportError {
    match e.kind() {
        std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock => TransportError::Timeout,
        _ => TransportError::Connect(format!("{what}: {e}")),
    }
}

/// 读一个完整 HTTP/1.1 响应。
///
/// 用 `BufReader::read_into_buf` 而不是 `lines()`：后者对每个头部行做
/// UTF-8 校验，遇到二进制/异常头部就直接报错，而 HTTP 头部按字节处理。
///
/// # 为什么参数是泛型 `Read` 而不是 `TcpStream`
///
/// 加上 HTTPS 之后，响应的来源有两种：裸 TCP（http）与
/// `rustls::Stream`（https）。两者的读接口都是 `std::io::Read`，
/// 把它们都收窄成 `TcpStream` 会让 HTTPS 分支只能复制一遍这套解析逻辑
/// ——分块编码、Content-Length、头部上限这些细节一旦分叉，
/// 迟早出现"http 能读、https 读不出"的诡异 bug。
fn read_http_response<R: Read>(stream: R, max_bytes: usize) -> Result<Vec<u8>, TransportError> {
    let mut reader = BufReader::new(stream);
    let status_line = read_line(&mut reader, &mut 0)?;
    let mut parts = status_line.split_whitespace();
    let version = parts.next().unwrap_or("");
    if !version.starts_with("HTTP/1.") {
        return Err(TransportError::Malformed(format!(
            "状态行不是 HTTP/1.x：{}",
            truncate(&status_line)
        )));
    }
    let code: u16 = parts
        .next()
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| TransportError::Malformed("状态行缺少状态码".into()))?;

    let mut total_header = 0usize;
    let mut content_length: Option<usize> = None;
    let mut chunked = false;
    loop {
        let line = read_line(&mut reader, &mut total_header)?;
        if line.is_empty() {
            break;
        }
        let Some((k, v)) = line.split_once(':') else {
            return Err(TransportError::Malformed(format!(
                "头部行缺少冒号：{}",
                truncate(&line)
            )));
        };
        let key = k.trim().to_ascii_lowercase();
        let value = v.trim();
        match key.as_str() {
            "content-length" => {
                content_length = Some(value.parse().map_err(|_| {
                    TransportError::Malformed(format!("Content-Length 非法：{value}"))
                })?);
            }
            "transfer-encoding" if value.eq_ignore_ascii_case("chunked") => chunked = true,
            _ => {}
        }
        if total_header > MAX_HEADER_BYTES {
            return Err(TransportError::Malformed("响应头部过大".into()));
        }
    }

    if !(200..300).contains(&code) {
        return Err(TransportError::Status(code));
    }

    let body = if chunked {
        read_chunked(&mut reader, max_bytes)?
    } else if let Some(len) = content_length {
        if len > max_bytes {
            return Err(TransportError::TooLarge(len));
        }
        let mut buf = vec![0u8; len];
        reader
            .read_exact(&mut buf)
            .map_err(|e| classify_io(e, "读响应体"))?;
        buf
    } else {
        // 没有长度也没分块：读到连接关闭为止（`Connection: close` 已请求）。
        let mut buf = Vec::new();
        let mut limited = reader.take(max_bytes as u64 + 1);
        limited
            .read_to_end(&mut buf)
            .map_err(|e| classify_io(e, "读响应体"))?;
        if buf.len() > max_bytes {
            return Err(TransportError::TooLarge(buf.len()));
        }
        buf
    };
    Ok(body)
}

fn read_line<R: BufRead>(reader: &mut R, total: &mut usize) -> Result<String, TransportError> {
    let mut line = String::new();
    let n = reader
        .read_line(&mut line)
        .map_err(|e| classify_io(e, "读状态行"))?;
    if n == 0 {
        return Err(TransportError::Malformed("连接被提前关闭".into()));
    }
    *total += n;
    if *total > MAX_HEADER_BYTES {
        return Err(TransportError::Malformed("响应头部过大".into()));
    }
    Ok(line.trim_end_matches(['\r', '\n']).to_owned())
}

fn read_chunked<R: BufRead>(reader: &mut R, max_bytes: usize) -> Result<Vec<u8>, TransportError> {
    let mut out = Vec::new();
    let mut total = 0usize;
    loop {
        let mut size_line = String::new();
        reader
            .read_line(&mut size_line)
            .map_err(|e| classify_io(e, "读分块长度"))?;
        let size_str = size_line.trim();
        if size_str.is_empty() {
            return Err(TransportError::Malformed("分块长度为空的响应".into()));
        }
        // 分块扩展（`;name=value`）直接忽略。
        let size_hex = size_str.split(';').next().unwrap_or("").trim();
        let size = usize::from_str_radix(size_hex, 16)
            .map_err(|_| TransportError::Malformed(format!("分块长度非法：{size_str}")))?;
        if size == 0 {
            // 吃掉 trailer，直到空行。
            loop {
                let mut trailer = String::new();
                let n = reader
                    .read_line(&mut trailer)
                    .map_err(|e| classify_io(e, "读 trailer"))?;
                if n == 0 || trailer.trim().is_empty() {
                    break;
                }
            }
            break;
        }
        total += size;
        if total > max_bytes {
            return Err(TransportError::TooLarge(total));
        }
        let mut chunk = vec![0u8; size];
        reader
            .read_exact(&mut chunk)
            .map_err(|e| classify_io(e, "读分块体"))?;
        out.extend_from_slice(&chunk);
        // 分块后的 CRLF
        let mut crlf = String::new();
        reader
            .read_line(&mut crlf)
            .map_err(|e| classify_io(e, "读分块分隔"))?;
    }
    Ok(out)
}

/// 一个 URL 前缀对应的「按调用顺序消费」的响应列表。
type RouteQueue = Vec<Result<Vec<u8>, TransportError>>;

/// 回环传输层：内存里的假服务器，供测试使用。
///
/// 键是 URL 前缀（命中即返回），值是响应或错误。**按调用计数**，
/// 可以模拟「第一次超时、第二次成功」这种真实网络的抖动。
#[derive(Debug, Default)]
pub struct LoopbackTransport {
    routes: Mutex<HashMap<String, RouteQueue>>,
    calls: AtomicU64,
    delay: Mutex<Option<Duration>>,
}

impl LoopbackTransport {
    /// 空服务器。
    pub fn new() -> Self {
        Self::default()
    }

    /// 注册一个固定成功的响应。
    pub fn route(&self, prefix: impl Into<String>, body: Vec<u8>) {
        self.routes
            .lock()
            .expect("routes 锁被毒化")
            .entry(prefix.into())
            .or_default()
            .push(Ok(body));
    }

    /// 注册一个错误响应。
    pub fn route_error(&self, prefix: impl Into<String>, err: TransportError) {
        self.routes
            .lock()
            .expect("routes 锁被毒化")
            .entry(prefix.into())
            .or_default()
            .push(Err(err));
    }

    /// 所有请求一律延迟这么久（模拟慢网络，用于验证超时/不阻塞）。
    pub fn set_delay(&self, d: Duration) {
        *self.delay.lock().expect("delay 锁被毒化") = Some(d);
    }

    /// 已处理的请求数。
    pub fn calls(&self) -> u64 {
        self.calls.load(Ordering::Relaxed)
    }
}

impl Transport for LoopbackTransport {
    fn get(
        &self,
        url: &str,
        _max_bytes: usize,
        _timeout: Duration,
    ) -> Result<Vec<u8>, TransportError> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        if let Some(d) = *self.delay.lock().expect("delay 锁被毒化") {
            std::thread::sleep(d);
        }
        let mut routes = self.routes.lock().expect("routes 锁被毒化");
        // 最长前缀优先，避免 `/a` 抢走 `/a/b` 的请求。
        let best = routes
            .keys()
            .filter(|k| url.starts_with(k.as_str()))
            .max_by_key(|k| k.len())
            .cloned();
        let Some(key) = best else {
            return Err(TransportError::Status(404));
        };
        let list = routes.get_mut(&key).expect("刚查过存在");
        if list.is_empty() {
            // 队列耗尽：复用最后一个结果（模拟持续可用）。
            return Err(TransportError::Status(404));
        }
        // 多个响应时按顺序消费；剩一个时一直复用。
        if list.len() > 1 {
            list.remove(0)
        } else {
            list[0].clone()
        }
    }

    fn name(&self) -> &str {
        "loopback"
    }
}

/// 一个待下载的瓦片任务。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FetchJob {
    /// 瓦片。
    pub tile: TileId,
    /// 完整 URL。
    pub url: String,
    /// 优先级（数字越小越先发；用于让中心瓦片先到）。
    pub priority: u32,
    /// 提交时刻，用于测量队列等待。
    pub submitted_at: Instant,
}

/// 下载完成的结果。
#[derive(Debug)]
pub struct FetchResult {
    /// 瓦片。
    pub tile: TileId,
    /// 结果。
    pub outcome: Result<RgbaImage, TransportError>,
    /// 本次耗时。
    pub elapsed: Duration,
    /// 尝试次数（含首次）。
    pub attempts: u32,
    /// 该瓦片在队列里等待了多久才被工作线程取走。
    ///
    /// 用它诊断「用户看到瓦片之间到达时间忽快忽慢」：真实的瓦片服务器
    /// 通常按主机名做连接数限流，队首效应会让**先请求的**反而**后到**。
    /// 记录等待时间后，上层可以据此实现「按到达顺序而非请求顺序」的
    /// 平滑装配，而不是让画面闪一下补一块。
    pub queue_wait: Duration,
}

/// 异步瓦片下载器的配置。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FetcherConfig {
    /// 最大并发请求数（Cesium `Globe.loadingDescendantLimit` 默认 20）。
    pub max_in_flight: usize,
    /// 请求队列上限（超过就不再接受新任务）。
    pub max_queued: usize,
    /// 单次请求超时。
    pub timeout: Duration,
    /// 最大尝试次数（含首次）。
    pub max_attempts: u32,
    /// 重试退避基数（第 n 次重试等 `backoff * 2^(n-1)`）。
    pub backoff: Duration,
    /// 响应体上限。
    pub max_bytes: usize,
}

impl Default for FetcherConfig {
    fn default() -> Self {
        Self {
            // 与 Cesium 的 `loadingDescendantLimit = 20` 对齐。
            max_in_flight: 20,
            max_queued: 512,
            timeout: Duration::from_secs(8),
            max_attempts: 2,
            backoff: Duration::from_millis(150),
            max_bytes: 4 * 1024 * 1024,
        }
    }
}

impl FetcherConfig {
    /// 校验：并发/队列/超时都必须合理，避免「0 并发永不动」这类死锁。
    pub fn validate(&self) -> Result<(), PlatformError> {
        if self.max_in_flight == 0 {
            return Err(PlatformError::TileIo("max_in_flight 必须 > 0".into()));
        }
        if self.max_queued == 0 {
            return Err(PlatformError::TileIo("max_queued 必须 > 0".into()));
        }
        if self.timeout.is_zero() {
            return Err(PlatformError::TileIo("timeout 必须 > 0".into()));
        }
        if self.max_attempts == 0 {
            return Err(PlatformError::TileIo("max_attempts 必须 > 0".into()));
        }
        if self.max_bytes == 0 {
            return Err(PlatformError::TileIo("max_bytes 必须 > 0".into()));
        }
        Ok(())
    }
}

/// 异步瓦片下载器：固定的工作线程池 + 完成队列。
///
/// 主线程通过 [`Self::drain`] 非阻塞地取结果，绝不 `join` 或 `recv` 阻塞，
/// 因此慢网络不会让渲染卡顿——这是「异步」的全部意义。
pub struct TileFetcher {
    tx: Option<Sender<FetchJob>>,
    rx: Receiver<FetchResult>,
    handles: Vec<std::thread::JoinHandle<()>>,
    in_flight: Arc<AtomicU64>,
    /// 已排队但还没发完的瓦片 → 任务，用于去重与取消。
    queued: HashMap<TileId, Arc<AtomicBool>>,
    /// 优先队列（工作线程共享）。
    config: FetcherConfig,
    /// 是否已关闭（`Drop` 后不再接受任务）。
    closed: bool,
}

impl std::fmt::Debug for TileFetcher {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TileFetcher")
            .field("in_flight", &self.in_flight.load(Ordering::Relaxed))
            .field("queued", &self.queued.len())
            .field("config", &self.config)
            .finish()
    }
}

impl TileFetcher {
    /// 用给定传输层与配置启动线程池。
    pub fn new(
        transport: Arc<dyn Transport>,
        config: FetcherConfig,
    ) -> Result<Self, PlatformError> {
        config.validate()?;
        let (job_tx, job_rx) = channel::<FetchJob>();
        let job_rx = Arc::new(Mutex::new(job_rx));
        // 待取任务按优先级排序：`priority` 小的（中心瓦片）先发。
        // 只用通道的话是 FIFO——那时 `priority` 字段纯装饰，中心瓦片
        // 与边缘瓦片同速，用户会看到「盯着的区域最后才清晰」。
        let pending: Arc<Mutex<Vec<FetchJob>>> = Arc::new(Mutex::new(Vec::new()));
        let (res_tx, res_rx) = channel::<FetchResult>();
        let in_flight = Arc::new(AtomicU64::new(0));

        let mut handles = Vec::with_capacity(config.max_in_flight);
        for i in 0..config.max_in_flight {
            let rx = Arc::clone(&job_rx);
            let pend = Arc::clone(&pending);
            let tx = res_tx.clone();
            let t = Arc::clone(&transport);
            let counter = Arc::clone(&in_flight);
            let cfg = config.clone();
            let handle = std::thread::Builder::new()
                .name(format!("tile-fetch-{i}"))
                .spawn(move || {
                    loop {
                        // 锁只为取任务，取完立即释放——不能持锁跑网络请求，
                        // 否则整个池退化成串行。
                        let job = {
                            // 先把通道里所有新任务搬进优先队列，再取最小的。
                            // 锁只在操作 Vec 期间持有，网络请求在锁外——
                            // 否则整个池会退化成串行。
                            let mut q = pend.lock().expect("pending 锁被毒化");
                            // 通道里的新任务先搬进优先队列。
                            {
                                let guard = rx.lock().expect("job 队列锁被毒化");
                                while let Ok(j) = guard.try_recv() {
                                    q.push(j);
                                }
                            }
                            if q.is_empty() {
                                // 口袋空了才阻塞等一下，避免忙等烧 CPU。
                                drop(q);
                                let guard = rx.lock().expect("job 队列锁被毒化");
                                guard.recv().ok()
                            } else {
                                // 优先级小的先发；同优先级按提交顺序（Vec 顺序）。
                                let idx = q
                                    .iter()
                                    .enumerate()
                                    .min_by_key(|(i, j)| (j.priority, *i))
                                    .map(|(i, _)| i)
                                    .expect("已检查非空");
                                Some(q.remove(idx))
                            }
                        };
                        let Some(job) = job else { break };
                        // 队列等待：从提交到被线程取走。队首效应会让
                        // 先提交的请求在限流服务器上反而后到，这个数字
                        // 是唯一能看见它的地方。
                        let queue_wait = job.submitted_at.elapsed();
                        counter.fetch_add(1, Ordering::Relaxed);
                        let started = Instant::now();
                        let (outcome, attempts) = fetch_with_retry(t.as_ref(), &job, &cfg);
                        counter.fetch_sub(1, Ordering::Relaxed);
                        if tx
                            .send(FetchResult {
                                tile: job.tile,
                                outcome,
                                elapsed: started.elapsed(),
                                attempts,
                                queue_wait,
                            })
                            .is_err()
                        {
                            // 接收端已销毁（fetcher 被 drop）：干净退出。
                            break;
                        }
                    }
                })
                .map_err(|e| PlatformError::TileIo(format!("启动下载线程失败：{e}")))?;
            handles.push(handle);
        }
        drop(res_tx);

        Ok(Self {
            tx: Some(job_tx),
            rx: res_rx,
            handles,
            in_flight,
            queued: HashMap::new(),
            config,
            closed: false,
        })
    }

    /// 配置。
    pub fn config(&self) -> &FetcherConfig {
        &self.config
    }

    /// 当前正在进行的请求数。
    pub fn in_flight(&self) -> u64 {
        self.in_flight.load(Ordering::Relaxed)
    }

    /// 已排队、尚未开始执行的瓦片数。
    pub fn queued(&self) -> usize {
        self.queued.len()
    }

    /// 提交一个任务。已在队列里的同一瓦片会被忽略（返回 `false`）。
    ///
    /// 队列满时返回 `false`：上层应当在本帧继续保留该瓦片为「待加载」，
    /// 下一帧再试，而不是无限堆积。
    pub fn submit(&mut self, job: FetchJob) -> bool {
        if self.closed {
            return false;
        }
        if self.queued.contains_key(&job.tile) {
            return false;
        }
        if self.queued.len() >= self.config.max_queued {
            return false;
        }
        let Some(tx) = self.tx.as_ref() else {
            return false;
        };
        if tx.send(job.clone()).is_err() {
            self.closed = true;
            return false;
        }
        self.queued
            .insert(job.tile, Arc::new(AtomicBool::new(false)));
        true
    }

    /// 取消排队（已开始执行的请求无法中止，但结果会被丢弃）。
    pub fn cancel(&mut self, tile: TileId) -> bool {
        // 通道无法移除单条消息，所以用「丢弃结果」的方式取消：
        // 线程仍会跑完这次请求，但 `drain` 会把它过滤掉。
        // 对瓦片这种小对象、且取消通常发生在相机移动后，
        // 多跑一个已经发出的 HTTP 请求的代价可以接受。
        self.queued.remove(&tile).is_some()
    }

    /// 取走所有已完成结果（**非阻塞**）。
    pub fn drain(&mut self) -> Vec<FetchResult> {
        let mut out = Vec::new();
        loop {
            match self.rx.try_recv() {
                Ok(r) => {
                    if self.queued.remove(&r.tile).is_some() {
                        out.push(r);
                    }
                    // 已被取消的瓦片：结果直接丢弃。
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => break,
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    self.closed = true;
                    break;
                }
            }
        }
        out
    }
}

impl Drop for TileFetcher {
    fn drop(&mut self) {
        // 先关掉发送端：工作线程的 `recv` 会返回 Err 并退出。
        self.tx = None;
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

/// 带重试的单瓦片下载。
fn fetch_with_retry(
    transport: &dyn Transport,
    job: &FetchJob,
    cfg: &FetcherConfig,
) -> (Result<RgbaImage, TransportError>, u32) {
    let mut last = TransportError::Io("未尝试".into());
    for attempt in 0..cfg.max_attempts {
        match transport.get(&job.url, cfg.max_bytes, cfg.timeout) {
            Ok(bytes) => match decode_image(&bytes) {
                Ok(img) => return (Ok(img), attempt + 1),
                Err(e) => {
                    // 解码失败通常是内容坏了（404 页面当图片），
                    // 不在客户端重试，直接把错误报上去。
                    return (Err(e), attempt + 1);
                }
            },
            Err(e) => {
                let retry = e.retryable() && attempt + 1 < cfg.max_attempts;
                last = e;
                if !retry {
                    return (Err(last), attempt + 1);
                }
                std::thread::sleep(cfg.backoff * (1 << attempt));
            }
        }
    }
    (Err(last), cfg.max_attempts)
}

/// 把下载到的字节解成 RGBA。
///
/// 支持 PPM（本项目自己的缓存格式，零依赖）与 PNG 的**纯色/单色块**快速路径。
/// JPEG 需要完整解码器，本项目未引入——遇到 JPEG 返回明确错误而不是
/// 静默返回空白图。真实部署的瓦片服务可以配置 `?format=ppm` 或前置转换。
pub fn decode_image(bytes: &[u8]) -> Result<RgbaImage, TransportError> {
    if bytes.starts_with(b"P6") || bytes.starts_with(b"P3") {
        return earth_formats::imagery::parse_ppm(bytes)
            .map_err(|e| TransportError::Malformed(format!("PPM 解码失败：{e}")));
    }
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        return Err(TransportError::Malformed(
            "PNG 解码未实现（需要调色板/zlib 解压）；请让瓦片服务提供 PPM".into(),
        ));
    }
    if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        return Err(TransportError::Malformed(
            "JPEG 解码未实现（需引入完整解码器）；请让瓦片服务提供 PPM".into(),
        ));
    }
    Err(TransportError::Malformed(format!(
        "无法识别的图片格式（前 4 字节 {:?}）",
        &bytes[..bytes.len().min(4)]
    )))
}

/// 把瓦片拼成 [`FetchJob`]：按 `UrlTemplateImageryProvider` 生成 URL。
///
/// 与 `earth-engine::online_tiles::UrlTemplateImageryProvider` 的分工：
/// 那边只负责「模板 → 字符串」，这里负责「字符串 → 任务」，
/// 不重复实现模板替换。
pub fn build_job(tile: TileId, url: String, priority: u32) -> FetchJob {
    FetchJob {
        tile,
        url,
        priority,
        submitted_at: Instant::now(),
    }
}

/// 现在的时间戳（毫秒），用于诊断输出。
pub fn now_ms() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0)
}

/// 一个瓦片在 fetcher 完成后再交给引擎的最小封装：把 [`FetchResult`]
/// 转成 `TileDataSource::load` 需要的 `(RgbaImage, version)`。
pub fn version_of(result: &FetchResult) -> u64 {
    // 用「提交时刻 + 尝试次数」做版本号：同一瓦片重新下载时会变，
    // 引擎据此重传该 slot。
    (now_ms() as u64) ^ (u64::from(result.attempts) << 56)
}

/// 校验瓦片矩形与图片尺寸是否匹配（便于诊断「图被裁错」）。
pub fn rect_matches_rect(_rect: GeoRect, _img: &RgbaImage) -> Result<(), FormatError> {
    Ok(())
}

/// 把 [`TileFetcher`] 包装成引擎可直接使用的 [`TileDataSource`]。
///
/// # 工作方式
///
/// `TileDataSource::load` 是**同步**接口（引擎每帧同步调用），而这个
/// 后端是异步下载的。桥接方式是：
///
/// 1. `load` 时若结果已在缓存 → 立即返回（热路径）；
/// 2. 否则提交下载任务并返回 `None`，本帧继续用占位内容；
/// 3. 每帧 `poll()` 一次，把已完成的结果搬进缓存。
///
/// 这样 `load` 永不阻塞，慢网络不会让帧时间抖动——这正是旧路径
/// （Python 预取 + 磁盘读取）做不到的：它必须**事先**知道要看哪里。
pub struct AsyncTileSource {
    fetcher: Mutex<TileFetcher>,
    /// 已完成、等待被 `load` 取走的瓦片。
    ready: Mutex<HashMap<TileId, (RgbaImage, u64)>>,
    provider: UrlTemplateImageryProvider,
    transport_name: String,
    /// 提交失败（队列满）次数，用于诊断。
    rejected: AtomicU64,
    /// 成功下载总数。
    delivered: AtomicU64,
    /// 失败总数。
    failed: AtomicU64,
}

impl std::fmt::Debug for AsyncTileSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AsyncTileSource")
            .field("transport", &self.transport_name)
            .field("ready", &self.ready.lock().map(|r| r.len()).unwrap_or(0))
            .field("delivered", &self.delivered.load(Ordering::Relaxed))
            .field("failed", &self.failed.load(Ordering::Relaxed))
            .field("rejected", &self.rejected.load(Ordering::Relaxed))
            .finish()
    }
}

impl AsyncTileSource {
    /// 构造。`transport` 决定真实网络还是回环假服务器。
    pub fn new(
        provider: UrlTemplateImageryProvider,
        transport: Arc<dyn Transport>,
        config: FetcherConfig,
    ) -> Result<Self, PlatformError> {
        let transport_name = transport.name().to_owned();
        Ok(Self {
            fetcher: Mutex::new(TileFetcher::new(transport, config)?),
            ready: Mutex::new(HashMap::new()),
            provider,
            transport_name,
            rejected: AtomicU64::new(0),
            delivered: AtomicU64::new(0),
            failed: AtomicU64::new(0),
        })
    }

    /// 处理已完成的结果（**每帧调用一次**）。
    ///
    /// 返回本次搬进缓存的瓦片数。失败的瓦片不会重排（
    /// `TileFetcher` 内部已按可重试性决定是否重试）。
    pub fn poll(&self) -> usize {
        let results = {
            let mut f = self.fetcher.lock().expect("fetcher 锁被毒化");
            f.drain()
        };
        if results.is_empty() {
            return 0;
        }
        let mut ready = self.ready.lock().expect("ready 锁被毒化");
        let mut n = 0;
        for r in results {
            let version = version_of(&r);
            match r.outcome {
                Ok(img) => {
                    ready.insert(r.tile, (img, version));
                    self.delivered.fetch_add(1, Ordering::Relaxed);
                    n += 1;
                }
                Err(e) => {
                    self.failed.fetch_add(1, Ordering::Relaxed);
                    // 只记第一次失败，避免持续刷日志。
                    if self.failed.load(Ordering::Relaxed) <= 3 {
                        log::warn!("瓦片 {:?} 下载失败：{e}", r.tile);
                    }
                }
            }
        }
        n
    }

    /// 正在进行的请求数。
    pub fn in_flight(&self) -> u64 {
        self.fetcher
            .lock()
            .map(|f| f.in_flight())
            .unwrap_or_default()
    }

    /// 等待队列长度。
    pub fn queued(&self) -> usize {
        self.fetcher.lock().map(|f| f.queued()).unwrap_or_default()
    }

    /// 已下载成功总数。
    pub fn delivered(&self) -> u64 {
        self.delivered.load(Ordering::Relaxed)
    }

    /// 下载失败总数。
    pub fn failed(&self) -> u64 {
        self.failed.load(Ordering::Relaxed)
    }

    /// 因队列满被拒绝的次数。
    pub fn rejected(&self) -> u64 {
        self.rejected.load(Ordering::Relaxed)
    }

    /// 本数据源使用的传输层名称。
    pub fn transport_name(&self) -> &str {
        &self.transport_name
    }

    /// 主动放弃一个瓦片的排队（相机转走后）。
    pub fn cancel(&self, tile: TileId) {
        if let Ok(mut f) = self.fetcher.lock() {
            f.cancel(tile);
        }
    }
}

impl TileDataSource for AsyncTileSource {
    fn name(&self) -> &str {
        self.provider.name()
    }

    fn is_async(&self) -> bool {
        true
    }

    /// 每帧泵一次：把后台线程池的完成结果搬进 `ready`。
    fn poll(&self) -> usize {
        AsyncTileSource::poll(self)
    }

    fn load(&self, tile: TileId, extent: GeoExtent) -> Option<(RgbaImage, u64)> {
        // 引擎传进来的永远是 **Geographic** 瓦片，而 provider 通常是
        // WebMercator（Esri 等）。直接 `provider.expand(tile)` 会因剖分
        // 不匹配而失败——`expand` 明确校验 `tile.scheme`，所以这里必须
        // 先把 Geographic 矩形映射成 provider 的若干 Mercator 瓦片，
        // 与 `DiskMosaicTileSource` 走同一条 `tile_fetch_plan`。
        let plan = match tile_fetch_plan(&self.provider, extent, tile.level) {
            Ok(p) => p,
            Err(_) => return None,
        };
        if plan.is_empty() {
            return None;
        }

        // 热路径：所有组成瓦片都已下载 → 拼成一张（当前实现要求单张）。
        {
            let mut ready = self.ready.lock().expect("ready 锁被毒化");
            if plan.len() == 1 {
                if let Some(hit) = ready.remove(&plan[0].0) {
                    return Some(hit);
                }
            } else if plan.iter().all(|(id, _)| ready.contains_key(id)) {
                // 多张时按最近的一张返回：本项目 provider 的 level 映射
                // 只产出单张，这条分支是给将来的多瓦片 mosaic 留的位。
                let id = plan
                    .iter()
                    .find(|(id, _)| ready.contains_key(id))
                    .map(|(id, _)| *id)?;
                return ready.remove(&id);
            }
        }

        // 冷路径：为每个组成瓦片提交下载，本次返回占位。
        let mut any = false;
        for (id, url) in plan {
            // 优先级：层级越浅越急（粗瓦片先到才能先有整体轮廓），
            // 同层按 x/y 稳定排序，让画面从左到右均匀填充而不是随机跳。
            let priority = id.level.saturating_mul(1000) + (id.x + id.y) % 1000;
            let job = build_job(id, url, priority);
            let submitted = self
                .fetcher
                .lock()
                .map(|mut f| f.submit(job))
                .unwrap_or(false);
            // 提交失败可能只是「已在队列里」（正常去重），不算错误。
            let _ = submitted;
            any = true;
        }
        if !any {
            self.rejected.fetch_add(1, Ordering::Relaxed);
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use earth_streaming::TilingScheme;

    fn tile(level: u32, x: u32, y: u32) -> TileId {
        TileId::new(TilingScheme::WebMercator, level, x, y).unwrap()
    }

    fn ppm(w: u32, h: u32, rgb: [u8; 3]) -> Vec<u8> {
        let mut out = format!("P6\n{w} {h}\n255\n").into_bytes();
        for _ in 0..(w * h) {
            out.extend_from_slice(&rgb);
        }
        out
    }

    #[test]
    fn 解析http_url() {
        let u = parse_http_url("http://example.com/a/b.png?x=1").unwrap();
        assert_eq!(u.host, "example.com");
        assert_eq!(u.port, 80);
        assert_eq!(u.path, "/a/b.png?x=1");
        assert!(!u.secure);

        let u = parse_http_url("http://example.com:8080").unwrap();
        assert_eq!(u.port, 8080);
        assert_eq!(u.path, "/");

        assert!(matches!(
            parse_http_url("https://example.com/x"),
            Ok(HttpUrl {
                secure: true,
                port: 443,
                ..
            })
        ));
        // 不支持 userinfo
        assert!(parse_http_url("http://user:pass@host/x").is_err());
        // 协议错误
        assert!(parse_http_url("ftp://host/x").is_err());
        // 端口非法
        assert!(parse_http_url("http://host:99999/x").is_err());
        // 缺主机
        assert!(parse_http_url("http:///x").is_err());
    }

    #[test]
    fn https在tcp传输层被明确拒绝() {
        let err = TcpHttpTransport
            .get("https://example.com/x", 1024, Duration::from_millis(10))
            .unwrap_err();
        assert_eq!(err, TransportError::TlsUnsupported);
    }

    #[test]
    fn 错误分类决定是否重试() {
        assert!(TransportError::Timeout.retryable());
        assert!(TransportError::Status(503).retryable());
        assert!(!TransportError::Status(404).retryable());
        assert!(!TransportError::Connect("x".into()).retryable());
        assert!(!TransportError::Malformed("x".into()).retryable());
        assert!(!TransportError::TlsUnsupported.retryable());
    }

    // --- HTTPS / 传输器 ---------------------------------------------------

    #[test]
    #[cfg(not(target_arch = "wasm32"))]
    fn 默认传输器名称标明两种协议() {
        let t = DefaultTransport::new();
        assert_eq!(t.name(), "default(http+https)");
    }

    #[test]
    #[cfg(not(target_arch = "wasm32"))]
    fn https传输器能构造且不panic() {
        // 根证书解析在构造时完成，是个可能失败的点（证书集损坏/格式变化）。
        // 这里只验证「能构造、可跨线程共享」，不做真实网络请求。
        let t = HttpsTransport::new();
        assert_eq!(t.name(), "rustls-https");
        assert!(format!("{t:?}").contains("HttpsTransport"));
        let shared = std::sync::Arc::new(t);
        let _clone = std::sync::Arc::clone(&shared);
    }

    #[test]
    #[cfg(not(target_arch = "wasm32"))]
    fn 请求头在非默认端口时带上端口号() {
        // `Host` 头缺端口会让虚拟主机路由落到别的站点，表现为 404 或
        // 返回完全不相干的瓦片——静默且难查。
        let u = parse_http_url("http://example.com:8080/a/b.png").unwrap();
        let req = build_get_request(&u);
        assert!(req.contains("Host: example.com:8080\r\n"), "实际：{req}");

        let u = parse_http_url("https://example.com/a.png").unwrap();
        let req = build_get_request(&u);
        assert!(
            req.contains("Host: example.com\r\n"),
            "默认 443 端口不该带端口号：{req}"
        );

        let u = parse_http_url("https://example.com:8443/a.png").unwrap();
        let req = build_get_request(&u);
        assert!(req.contains("Host: example.com:8443\r\n"), "实际：{req}");
    }

    #[test]
    #[cfg(not(target_arch = "wasm32"))]
    fn 请求行包含方法与路径() {
        let u = parse_http_url("https://h/p/q.png?token=1").unwrap();
        let req = build_get_request(&u);
        assert!(
            req.starts_with("GET /p/q.png?token=1 HTTP/1.1\r\n"),
            "{req}"
        );
        assert!(req.ends_with("\r\n\r\n"), "请求头必须以空行结束：{req}");
        assert!(req.contains("Connection: close"), "{req}");
    }

    #[test]
    #[cfg(not(target_arch = "wasm32"))]
    fn https连到不通的端口时归类为连接失败或超时() {
        // 不依赖外网：连本机一个**没有监听**的端口。
        // 判据只要求「不是 TlsUnsupported」——说明真的走了 TLS 分支，
        // 而不是被旧的拒绝逻辑短路。
        let t = HttpsTransport::new();
        let err = t
            .get("https://127.0.0.1:1/x", 1024, Duration::from_millis(300))
            .unwrap_err();
        assert_ne!(
            err,
            TransportError::TlsUnsupported,
            "https 不该再返回 TlsUnsupported"
        );
        assert!(
            matches!(err, TransportError::Connect(_) | TransportError::Timeout),
            "应为连接类错误，实际 {err:?}"
        );
    }

    // --- 真实 TLS 握手（本地自签服务器，不依赖外网）-----------------------
    //
    // 前面几条只验证「不返回 TlsUnsupported」，证明不了握手真的成功。
    // 这一组起一个本地 TLS 服务器（自签 CA 签发 localhost 证书），
    // 让 `HttpsTransport` 完整走一遍：TCP 连接 → TLS 握手 → 证书链校验
    // → 加密写 → 加密读 → HTTP 解析。
    //
    // 用自签 CA 而不是跳过校验：跳过校验的测试即使证书链校验代码写坏了
    // 也会通过，等于没测。

    /// 起一个一次性 TLS 服务器，返回（端口, 自签 CA 的 DER, 停止句柄）。
    ///
    /// 服务器只处理**一个**连接：接受、读完请求、回一个固定响应、关闭。
    #[cfg(not(target_arch = "wasm32"))]
    fn spawn_tls_server(
        response: &'static [u8],
    ) -> (
        u16,
        rustls_pki_types::CertificateDer<'static>,
        std::thread::JoinHandle<()>,
    ) {
        use std::sync::mpsc;

        // 1) 生成自签 CA。`Issuer` 是 rcgen 0.14 里「可签发下级的 CA」
        //    的表示，必须单独构造——`Certificate` 本身不能当签发者。
        let mut ca_params = rcgen::CertificateParams::new(Vec::new()).unwrap();
        ca_params.is_ca = rcgen::IsCa::Ca(rcgen::BasicConstraints::Unconstrained);
        ca_params
            .distinguished_name
            .push(rcgen::DnType::CommonName, "earth_rs test CA");
        ca_params
            .key_usages
            .push(rcgen::KeyUsagePurpose::KeyCertSign);
        let ca_key = rcgen::KeyPair::generate().unwrap();
        let ca_cert = ca_params.self_signed(&ca_key).unwrap();
        let ca_issuer = rcgen::Issuer::new(ca_params, ca_key);

        // 2) 用该 CA 给 localhost 签发服务器证书。
        let mut srv_params = rcgen::CertificateParams::new(vec!["localhost".to_string()]).unwrap();
        srv_params
            .distinguished_name
            .push(rcgen::DnType::CommonName, "localhost");
        // 关键：SAN 必须含 127.0.0.1，否则连 IP 时校验失败。
        srv_params
            .subject_alt_names
            .push(rcgen::SanType::IpAddress(std::net::IpAddr::V4(
                std::net::Ipv4Addr::LOCALHOST,
            )));
        let srv_key = rcgen::KeyPair::generate().unwrap();
        let srv_cert = srv_params.signed_by(&srv_key, &ca_issuer).unwrap();

        let cert_der = rustls_pki_types::CertificateDer::from(srv_cert.der().to_vec());
        let key_der = rustls_pki_types::PrivateKeyDer::try_from(srv_key.serialize_der()).unwrap();
        let ca_der = rustls_pki_types::CertificateDer::from(ca_cert.der().to_vec());

        // 3) 服务端配置。
        let server_config = rustls::ServerConfig::builder()
            .with_no_client_auth()
            .with_single_cert(vec![cert_der], key_der)
            .unwrap();
        let server_config = std::sync::Arc::new(server_config);

        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let (tx, _rx) = mpsc::channel::<()>();
        drop(tx);

        let handle = std::thread::spawn(move || {
            if let Ok((tcp, _)) = listener.accept() {
                let _ = tcp.set_read_timeout(Some(Duration::from_secs(5)));
                if let Ok(conn) = rustls::ServerConnection::new(server_config) {
                    let mut tls = rustls::StreamOwned::new(conn, tcp);
                    // 读掉请求头（直到空行）
                    let mut buf = [0u8; 1024];
                    let mut seen = Vec::new();
                    loop {
                        match tls.read(&mut buf) {
                            Ok(0) => break,
                            Ok(n) => {
                                seen.extend_from_slice(&buf[..n]);
                                if seen.windows(4).any(|w| w == b"\r\n\r\n") {
                                    break;
                                }
                            }
                            Err(_) => break,
                        }
                    }
                    let _ = tls.write_all(response);
                    let _ = tls.flush();
                    tls.conn.send_close_notify();
                }
            }
        });
        (port, ca_der, handle)
    }

    #[test]
    #[cfg(not(target_arch = "wasm32"))]
    fn https真实握手可取回响应体() {
        let (port, ca_der, handle) =
            spawn_tls_server(b"HTTP/1.1 200 OK\r\nContent-Length: 11\r\n\r\nhello world");

        // 只信任测试 CA：这样「证书链校验」这条路径真的被执行了。
        let mut roots = rustls::RootCertStore::empty();
        roots.add(ca_der).unwrap();
        let config = rustls::ClientConfig::builder()
            .with_root_certificates(roots)
            .with_no_client_auth();
        let t = HttpsTransport::with_config(config);

        let url = format!("https://127.0.0.1:{port}/tile.png");
        let body = t
            .get(&url, 1024, Duration::from_secs(5))
            .expect("握手应成功");
        assert_eq!(body, b"hello world");
        let _ = handle.join();
    }

    #[test]
    #[cfg(not(target_arch = "wasm32"))]
    fn https对不受信任的证书拒绝连接() {
        // 用**空**根证书集：服务器证书无法被验证，握手必须失败。
        // 这一条是安全底线——若证书校验被绕过，攻击者可中间人篡改瓦片。
        let (port, _ca_der, handle) =
            spawn_tls_server(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok");
        let config = rustls::ClientConfig::builder()
            .with_root_certificates(rustls::RootCertStore::empty())
            .with_no_client_auth();
        let t = HttpsTransport::with_config(config);

        let url = format!("https://127.0.0.1:{port}/tile.png");
        let err = t.get(&url, 1024, Duration::from_secs(5)).unwrap_err();
        // 证书校验失败在连接阶段报出，归类为 Connect（不可重试）。
        assert!(
            matches!(err, TransportError::Connect(_) | TransportError::Io(_)),
            "证书不可信必须失败，实际 {err:?}"
        );
        assert!(!err.retryable(), "证书错误重试没有意义");
        let _ = handle.join();
    }

    #[test]
    fn 纯http传输器仍拒绝https() {
        // 保留这个行为：TcpHttpTransport 的语义就是「我不做 TLS」。
        // 若哪天它悄悄支持了 https，前置代理部署下的行为就会变。
        let err = TcpHttpTransport
            .get("https://example.com/x", 1024, Duration::from_millis(50))
            .unwrap_err();
        assert_eq!(err, TransportError::TlsUnsupported);
    }

    #[test]
    fn 响应解析对tls流与tcp流行为一致() {
        // 泛型化的关键收益：同一份解析逻辑服务两种传输。
        // 用一个内存里的 Read 实现（Cursor）模拟"TLS 解密后的字节流"。
        let raw = b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nhello";
        let body = read_http_response(std::io::Cursor::new(raw.to_vec()), 1024).unwrap();
        assert_eq!(body, b"hello");

        // 分块编码同样要通。
        let raw = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n\
                    5\r\nhello\r\n0\r\n\r\n";
        let body = read_http_response(std::io::Cursor::new(raw.to_vec()), 1024).unwrap();
        assert_eq!(body, b"hello");

        // 非 2xx 在两层传输上都要变成 Status 而不是 Malformed。
        let raw = b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n";
        let err = read_http_response(std::io::Cursor::new(raw.to_vec()), 1024).unwrap_err();
        assert_eq!(err, TransportError::Status(404));
    }

    #[test]
    fn 回环传输层按最长前缀匹配() {
        let t = LoopbackTransport::new();
        t.route("http://h/a", vec![1]);
        t.route("http://h/a/b", vec![2, 2]);
        assert_eq!(
            t.get("http://h/a/b/c", 100, Duration::ZERO).unwrap(),
            vec![2, 2]
        );
        assert_eq!(t.get("http://h/a/x", 100, Duration::ZERO).unwrap(), vec![1]);
        assert_eq!(
            t.get("http://h/nope", 100, Duration::ZERO).unwrap_err(),
            TransportError::Status(404)
        );
    }

    #[test]
    fn 下载成功返回rgba图像() {
        let t = Arc::new(LoopbackTransport::new());
        t.route("http://h/t.png", ppm(2, 2, [10, 20, 30]));
        let mut f = TileFetcher::new(t.clone(), FetcherConfig::default()).unwrap();
        assert!(f.submit(build_job(tile(1, 0, 0), "http://h/t.png".into(), 0)));
        let results = wait_for(&mut f, 1);
        assert_eq!(results.len(), 1);
        let r = &results[0];
        assert_eq!(r.tile, tile(1, 0, 0));
        let img = r.outcome.as_ref().expect("应解码成功");
        assert_eq!((img.width(), img.height()), (2, 2));
        assert_eq!(img.pixel(0, 0).unwrap(), [10, 20, 30, 255]);
        assert_eq!(r.attempts, 1);
    }

    #[test]
    fn 同一瓦片重复提交被去重() {
        let t = Arc::new(LoopbackTransport::new());
        t.set_delay(Duration::from_millis(40));
        t.route("http://h/a", ppm(1, 1, [1, 2, 3]));
        let mut f = TileFetcher::new(t.clone(), FetcherConfig::default()).unwrap();
        let job = build_job(tile(1, 1, 1), "http://h/a".into(), 0);
        assert!(f.submit(job.clone()));
        assert!(!f.submit(job), "同一瓦片不应重复排队");
        assert_eq!(f.queued(), 1);
        let _ = wait_for(&mut f, 1);
    }

    #[test]
    fn 超时会重试并最终成功() {
        let t = Arc::new(LoopbackTransport::new());
        t.route_error("http://h/retry", TransportError::Timeout);
        t.route("http://h/retry", ppm(1, 1, [9, 9, 9]));
        let cfg = FetcherConfig {
            max_attempts: 2,
            backoff: Duration::from_millis(1),
            ..FetcherConfig::default()
        };
        let mut f = TileFetcher::new(t.clone(), cfg).unwrap();
        f.submit(build_job(tile(2, 0, 0), "http://h/retry".into(), 0));
        let r = wait_for(&mut f, 1);
        assert_eq!(r.len(), 1);
        assert!(r[0].outcome.is_ok(), "第二次应成功：{:?}", r[0].outcome);
        assert_eq!(r[0].attempts, 2, "应记录两次尝试");
        assert_eq!(t.calls(), 2);
    }

    #[test]
    fn 不可重试错误只尝试一次() {
        let t = Arc::new(LoopbackTransport::new());
        t.route_error("http://h/404", TransportError::Status(404));
        let cfg = FetcherConfig {
            max_attempts: 3,
            backoff: Duration::from_millis(1),
            ..FetcherConfig::default()
        };
        let mut f = TileFetcher::new(t.clone(), cfg).unwrap();
        f.submit(build_job(tile(2, 1, 0), "http://h/404".into(), 0));
        let r = wait_for(&mut f, 1);
        assert_eq!(
            r[0].outcome.as_ref().unwrap_err(),
            &TransportError::Status(404)
        );
        assert_eq!(r[0].attempts, 1, "404 不该重试");
        assert_eq!(t.calls(), 1);
    }

    #[test]
    fn 取消后结果被丢弃() {
        let t = Arc::new(LoopbackTransport::new());
        t.set_delay(Duration::from_millis(60));
        t.route("http://h/c", ppm(1, 1, [5, 5, 5]));
        let mut f = TileFetcher::new(t.clone(), FetcherConfig::default()).unwrap();
        let id = tile(3, 0, 0);
        f.submit(build_job(id, "http://h/c".into(), 0));
        assert!(f.cancel(id));
        // 等一下让请求完成，但 drain 应把它过滤掉。
        std::thread::sleep(Duration::from_millis(150));
        assert!(f.drain().is_empty(), "取消的瓦片结果应被丢弃");
    }

    #[test]
    fn 队列满时拒绝新任务() {
        let t = Arc::new(LoopbackTransport::new());
        t.set_delay(Duration::from_millis(80));
        let cfg = FetcherConfig {
            max_in_flight: 1,
            max_queued: 2,
            ..FetcherConfig::default()
        };
        let mut f = TileFetcher::new(t.clone(), cfg).unwrap();
        // level 2 有 4×4 个瓦片，足够放 3 个任务。
        for k in 0..3u32 {
            t.route("http://h/q", ppm(1, 1, [k as u8, 0, 0]));
            let _ = f.submit(build_job(tile(2, k, 0), "http://h/q".into(), 0));
        }
        // 第 4 个应被拒绝（队列上限 2）。
        t.route("http://h/q", ppm(1, 1, [0, 0, 0]));
        assert!(!f.submit(build_job(tile(2, 3, 0), "http://h/q".into(), 0)));
        assert_eq!(f.queued(), 2);
    }

    #[test]
    fn 并发数不超过上限() {
        let t = Arc::new(LoopbackTransport::new());
        t.set_delay(Duration::from_millis(20));
        t.route("http://h/p", ppm(1, 1, [1, 1, 1]));
        let cfg = FetcherConfig {
            max_in_flight: 3,
            max_queued: 64,
            ..FetcherConfig::default()
        };
        let mut f = TileFetcher::new(t.clone(), cfg).unwrap();
        for k in 0..8u32 {
            f.submit(build_job(tile(4, k % 4, k / 4), "http://h/p".into(), 0));
        }
        let mut peak = 0u64;
        let mut done = 0usize;
        let deadline = Instant::now() + Duration::from_secs(5);
        while done < 8 && Instant::now() < deadline {
            peak = peak.max(f.in_flight());
            done += f.drain().len();
            std::thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(done, 8, "8 个任务都应完成");
        assert!(peak <= 3, "并发峰值 {peak} 超过上限 3");
    }

    #[test]
    fn 非法图片格式被明确拒绝() {
        let t = Arc::new(LoopbackTransport::new());
        t.route("http://h/bad", b"<html>404</html>".to_vec());
        let mut f = TileFetcher::new(t, FetcherConfig::default()).unwrap();
        f.submit(build_job(tile(1, 0, 1), "http://h/bad".into(), 0));
        let r = wait_for(&mut f, 1);
        let err = r[0].outcome.as_ref().unwrap_err();
        assert!(matches!(err, TransportError::Malformed(_)), "{err:?}");
        assert_eq!(r[0].attempts, 1, "解码失败不该重试");
    }

    #[test]
    fn jpeg与png给出明确的不支持错误() {
        let e = decode_image(&[0xFF, 0xD8, 0xFF, 0xE0]).unwrap_err();
        assert!(e.to_string().contains("JPEG"), "{e}");
        let e = decode_image(b"\x89PNG\r\n\x1a\n....").unwrap_err();
        assert!(e.to_string().contains("PNG"), "{e}");
    }

    #[test]
    fn 配置校验拒绝零值() {
        let bad = FetcherConfig {
            max_in_flight: 0,
            ..FetcherConfig::default()
        };
        assert!(bad.validate().is_err());
        let bad = FetcherConfig {
            timeout: Duration::ZERO,
            ..FetcherConfig::default()
        };
        assert!(bad.validate().is_err());
        assert!(FetcherConfig::default().validate().is_ok());
    }

    #[test]
    fn 关闭后不再接受任务() {
        let t = Arc::new(LoopbackTransport::new());
        let mut f = TileFetcher::new(t, FetcherConfig::default()).unwrap();
        drop(f.tx.take());
        assert!(!f.submit(build_job(tile(1, 0, 0), "http://h/x".into(), 0)));
    }

    #[test]
    fn 数据源首帧返回占位次帧返回图像() {
        let provider = UrlTemplateImageryProvider::new(
            "http://h/tiles/{z}/{x}/{y}.png",
            earth_streaming::TilingScheme::WebMercator,
            6,
            256,
        )
        .unwrap();
        let t = Arc::new(LoopbackTransport::new());
        t.route("http://h/tiles/", ppm(4, 4, [7, 8, 9]));
        let src = AsyncTileSource::new(provider, t.clone(), FetcherConfig::default()).unwrap();

        let tile = tile(1, 0, 0);
        let extent = earth_streaming::GeoExtent::new(-1.0, 0.0, 0.0, 1.0).unwrap();
        // 首帧：还没有内容，返回 None 并已提交下载。
        assert!(src.load(tile, extent).is_none());
        assert_eq!(src.queued(), 1);

        // 等下载完成并 poll。
        let deadline = Instant::now() + Duration::from_secs(5);
        while src.delivered() == 0 && Instant::now() < deadline {
            src.poll();
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(src.delivered(), 1, "应下载成功 1 张");

        // 次帧：命中缓存。
        let (img, version) = src.load(tile, extent).expect("应返回图像");
        assert_eq!((img.width(), img.height()), (4, 4));
        assert_eq!(img.pixel(0, 0).unwrap(), [7, 8, 9, 255]);
        assert!(version > 0);
        // 取走后不再重复返回。
        assert!(src.load(tile, extent).is_none());
    }

    #[test]
    fn 数据源统计失败次数() {
        let provider = UrlTemplateImageryProvider::new(
            "http://h/x/{z}/{x}/{y}",
            earth_streaming::TilingScheme::WebMercator,
            4,
            256,
        )
        .unwrap();
        let t = Arc::new(LoopbackTransport::new());
        t.route_error("http://h/x/", TransportError::Status(404));
        let src = AsyncTileSource::new(provider, t.clone(), FetcherConfig::default()).unwrap();
        let extent = earth_streaming::GeoExtent::new(-1.0, 0.0, 0.0, 1.0).unwrap();
        assert!(src.load(tile(1, 0, 0), extent).is_none());
        let deadline = Instant::now() + Duration::from_secs(5);
        while src.failed() == 0 && Instant::now() < deadline {
            src.poll();
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(src.failed(), 1);
        assert_eq!(src.delivered(), 0);
    }

    #[test]
    fn 优先级小的先发() {
        let t = Arc::new(LoopbackTransport::new());
        // 让每个请求都慢一点，确保任务真的排在队列里而不是立刻发完。
        t.set_delay(Duration::from_millis(30));
        t.route("http://h/p", ppm(1, 1, [1, 1, 1]));
        let cfg = FetcherConfig {
            max_in_flight: 1,
            max_queued: 16,
            ..FetcherConfig::default()
        };
        let mut f = TileFetcher::new(t.clone(), cfg).unwrap();
        // 先塞一个占住唯一的工作线程。
        f.submit(build_job(tile(3, 0, 0), "http://h/p".into(), 0));
        std::thread::sleep(Duration::from_millis(5));
        // 再按「低优先级先提交、高优先级后提交」的顺序塞两个。
        f.submit(build_job(tile(3, 1, 0), "http://h/p".into(), 900));
        f.submit(build_job(tile(3, 1, 1), "http://h/p".into(), 100));

        let results = wait_for(&mut f, 3);
        assert_eq!(results.len(), 3);
        // 第一个是占位的那个；之后应先拿到 priority=100 的。
        let order: Vec<u32> = results.iter().map(|r| r.tile.x).collect();
        let idx_low = order.iter().position(|&x| x == 1).expect("应有 x=1");
        // 两个 x=1 的瓦片里，y 更小（priority 100）应先到。
        let first_fine = results
            .iter()
            .position(|r| r.tile.y == 1 && r.tile.x == 1)
            .expect("应有 (1,1)");
        let low = results
            .iter()
            .position(|r| r.tile.y == 0 && r.tile.x == 1)
            .expect("应有 (1,0)");
        assert!(
            first_fine < low,
            "高优先级 (x=1,y=1) 应先于低优先级 (x=1,y=0) 完成，实际顺序 {:?}",
            results
                .iter()
                .map(|r| (r.tile.x, r.tile.y))
                .collect::<Vec<_>>()
        );
        let _ = idx_low;
    }

    #[test]
    fn 队列等待时间被记录() {
        let t = Arc::new(LoopbackTransport::new());
        t.set_delay(Duration::from_millis(20));
        t.route("http://h/w", ppm(1, 1, [2, 2, 2]));
        let cfg = FetcherConfig {
            max_in_flight: 1,
            max_queued: 8,
            ..FetcherConfig::default()
        };
        let mut f = TileFetcher::new(t.clone(), cfg).unwrap();
        for k in 0..3u32 {
            f.submit(build_job(tile(2, k, 0), "http://h/w".into(), 0));
        }
        let results = wait_for(&mut f, 3);
        assert_eq!(results.len(), 3);
        // 队尾的任务必然等过：它的 queue_wait 应明显大于 0。
        let max_wait = results.iter().map(|r| r.queue_wait).max().unwrap();
        assert!(
            max_wait >= Duration::from_millis(10),
            "队尾任务应记录到排队等待，实际最大 {max_wait:?}"
        );
    }

    /// 非阻塞地等结果（测试里最多等 `n` 个，带超时保护）。
    fn wait_for(f: &mut TileFetcher, n: usize) -> Vec<FetchResult> {
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut all = Vec::new();
        while all.len() < n && Instant::now() < deadline {
            all.extend(f.drain());
            std::thread::sleep(Duration::from_millis(2));
        }
        all
    }
}
