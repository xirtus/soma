// SPDX-License-Identifier: Apache-2.0
//! Read-only HTTP for a hub's `public/` folder, and the matching client.
//!
//! The server only hands out files under `public/`; everything there is
//! either content-addressed (craft files) or signed (index, revocations,
//! receipts), so clients check it rather than trust the transport. Routes:
//!
//! - `GET /v0/<path under public/>` (hub.json, index.json, revoked.json, crafts/<hex>/…)
//! - `GET /v0/search?q=&base=&channel=` filters the index server-side (unsigned convenience)
//!
//! Plain HTTP/1.1, one thread per connection, no TLS: for localhost and a LAN.
//! Put a TLS proxy in front of it, or mirror `public/` to any static host.

use crate::store::matches;
use crate::{read_json, str_at};
use soma_core::value::Value;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};

fn pct_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < b.len() {
        match b[i] {
            b'%' if i + 2 < b.len() => {
                if let Ok(v) = u8::from_str_radix(&s[i + 1..i + 3], 16) {
                    out.push(v);
                    i += 3;
                    continue;
                }
                out.push(b'%');
            }
            b'+' => out.push(b' '),
            c => out.push(c),
        }
        i += 1;
    }
    String::from_utf8_lossy(&out).into()
}

fn pct_encode(s: &str) -> String {
    s.bytes().map(|c| if c.is_ascii_alphanumeric() || b"-_.~:".contains(&c) { (c as char).to_string() } else { format!("%{c:02X}") }).collect()
}

/// A path under public/ that cannot climb out of it.
fn safe_rel(p: &str) -> bool {
    !p.is_empty() && !p.starts_with('/') && p.split('/').all(|seg| !seg.is_empty() && seg != "." && seg != ".." && !seg.starts_with('.')) && !p.contains('\\')
}

fn respond(mut c: &TcpStream, code: u16, ctype: &str, body: &[u8]) {
    let reason = match code {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        405 => "Method Not Allowed",
        _ => "Error",
    };
    let _ = write!(c, "HTTP/1.1 {code} {reason}\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len());
    let _ = c.write_all(body);
}

fn handle(public: &Path, c: TcpStream) {
    let mut line = String::new();
    let mut r = BufReader::new(&c);
    if r.read_line(&mut line).is_err() {
        return;
    }
    // Drain headers.
    loop {
        let mut h = String::new();
        if r.read_line(&mut h).unwrap_or(0) == 0 || h == "\r\n" || h == "\n" {
            break;
        }
    }
    let mut parts = line.split_whitespace();
    let (method, target) = (parts.next().unwrap_or(""), parts.next().unwrap_or(""));
    if method != "GET" {
        return respond(&c, 405, "text/plain", b"read-only hub\n");
    }
    let (path, query) = target.split_once('?').unwrap_or((target, ""));
    let Some(rel) = path.strip_prefix("/v0/") else { return respond(&c, 404, "text/plain", b"try /v0/index.json\n") };
    if rel == "search" {
        let mut q = (String::new(), String::new(), String::new());
        for kv in query.split('&') {
            let (k, v) = kv.split_once('=').unwrap_or((kv, ""));
            match k {
                "q" => q.0 = pct_decode(v),
                "base" => q.1 = pct_decode(v),
                "channel" => q.2 = pct_decode(v),
                _ => {}
            }
        }
        return match read_json(&public.join("index.json")) {
            Ok(idx) => {
                let hits: Vec<Value> = idx.get("crafts").and_then(|c| c.arr()).unwrap_or(&[]).iter().filter(|e| matches(e, &q.0, &q.1, &q.2, false)).cloned().collect();
                let body = Value::Arr(hits).canonical().unwrap_or_default();
                respond(&c, 200, "application/json", body.as_bytes())
            }
            Err(e) => respond(&c, 500, "text/plain", e.as_bytes()),
        };
    }
    let rel = pct_decode(rel);
    if !safe_rel(&rel) {
        return respond(&c, 400, "text/plain", b"bad path\n");
    }
    let file = public.join(&rel);
    match std::fs::symlink_metadata(&file) {
        Ok(m) if m.is_file() => match std::fs::read(&file) {
            Ok(b) => respond(&c, 200, if rel.ends_with(".json") { "application/json" } else { "application/octet-stream" }, &b),
            Err(_) => respond(&c, 500, "text/plain", b"read error\n"),
        },
        _ => respond(&c, 404, "text/plain", b"not found\n"),
    }
}

/// Serves `root/public` on `addr` until the process ends.
pub fn serve(root: &Path, addr: &str) -> Result<(), String> {
    let public = root.join("public");
    let l = TcpListener::bind(addr).map_err(|e| format!("{addr}: {e}"))?;
    eprintln!("soma-hub: serving {} on http://{}/v0/", public.display(), l.local_addr().map_err(|e| e.to_string())?);
    for c in l.incoming().flatten() {
        let p = public.clone();
        std::thread::spawn(move || handle(&p, c));
    }
    Ok(())
}

/// Where a client reads a hub from: a hub folder, its `public/` folder, or
/// an `http://host:port` URL.
#[derive(Clone, Debug)]
pub enum Source {
    Dir(PathBuf),
    Http { host: String, port: u16, prefix: String },
}

impl Source {
    pub fn parse(s: &str) -> Result<Source, String> {
        if let Some(rest) = s.strip_prefix("http://") {
            let (hostport, path) = rest.split_once('/').unwrap_or((rest, ""));
            let (host, port) = match hostport.rsplit_once(':') {
                Some((h, p)) => (h.to_string(), p.parse().map_err(|_| format!("{s}: bad port"))?),
                None => (hostport.to_string(), 80),
            };
            let path = path.trim_end_matches('/');
            let prefix = if path.is_empty() { "/v0".to_string() } else { format!("/{path}") };
            Ok(Source::Http { host, port, prefix })
        } else if s.starts_with("https://") {
            Err("https is not built in yet: mirror public/ locally or use a local TLS proxy".into())
        } else {
            let p = PathBuf::from(s);
            let p = if p.join("public/hub.json").exists() { p.join("public") } else { p };
            if !p.join("hub.json").exists() {
                return Err(format!("{s}: no hub.json (not a hub folder or its public/)"));
            }
            Ok(Source::Dir(p))
        }
    }

    /// The bytes of a path under the hub's public/.
    pub fn get(&self, rel: &str) -> Result<Vec<u8>, String> {
        if !safe_rel(rel) {
            return Err(format!("{rel}: bad path"));
        }
        match self {
            Source::Dir(d) => std::fs::read(d.join(rel)).map_err(|e| format!("{rel}: {e}")),
            Source::Http { host, port, prefix } => {
                let enc: Vec<String> = rel.split('/').map(pct_encode).collect();
                http_get(host, *port, &format!("{prefix}/{}", enc.join("/")))
            }
        }
    }

    pub fn get_json(&self, rel: &str) -> Result<Value, String> {
        let b = self.get(rel)?;
        soma_core::value::parse_json(std::str::from_utf8(&b).map_err(|_| format!("{rel}: not UTF-8"))?).map_err(|e| format!("{rel}: {e}"))
    }
}

fn http_get(host: &str, port: u16, path: &str) -> Result<Vec<u8>, String> {
    let mut c = TcpStream::connect((host, port)).map_err(|e| format!("{host}:{port}: {e}"))?;
    write!(c, "GET {path} HTTP/1.1\r\nHost: {host}\r\nConnection: close\r\n\r\n").map_err(|e| e.to_string())?;
    let mut buf = Vec::new();
    c.read_to_end(&mut buf).map_err(|e| e.to_string())?;
    let split = buf.windows(4).position(|w| w == b"\r\n\r\n").ok_or("bad HTTP response")?;
    let head = String::from_utf8_lossy(&buf[..split]).to_string();
    let status = head.lines().next().unwrap_or("");
    if status.split_whitespace().nth(1) != Some("200") {
        return Err(format!("GET {path}: {status}"));
    }
    let body = buf[split + 4..].to_vec();
    let len = head.lines().find_map(|l| l.to_ascii_lowercase().strip_prefix("content-length:").map(|v| v.trim().parse::<usize>().unwrap_or(usize::MAX)));
    if let Some(n) = len {
        if n != body.len() {
            return Err(format!("GET {path}: truncated ({} of {n} bytes)", body.len()));
        }
    }
    Ok(body)
}

/// Index entries matching a query, read from any source (the signature is
/// checked by the caller if it cares).
pub fn search(idx: &Value, q: &str, base: &str, channel: &str) -> Vec<Value> {
    idx.get("crafts").and_then(|c| c.arr()).unwrap_or(&[]).iter().filter(|e| matches(e, q, base, channel, false)).cloned().collect()
}

pub fn summary(e: &Value) -> String {
    format!("{}@{}  {}  [{}]  {}", str_at(e, &["name"]), str_at(e, &["version"]), str_at(e, &["hash"]), str_at(e, &["channel"]), str_at(e, &["description"]))
}
