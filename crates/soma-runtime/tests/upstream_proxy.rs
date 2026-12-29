// SPDX-License-Identifier: Apache-2.0
//! End-to-end TCP loopback tests for `soma_runtime::upstream` + `SomaRuntimeServer`.

#![cfg(feature = "http")]

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use serde_json::{json, Value as JsonValue};
use soma_core::bundle::content_hash;
use soma_runtime::clamp::HandbookClamper;
use soma_runtime::critic::{BestOfAutoRouter, LiveResidualTap};
use soma_runtime::pager::CraftPager;
use soma_runtime::plasticity::RelationalGraph;
use soma_runtime::server::{GenerateFn, GenerateResultFn, ProxyChatRequest, SomaRuntimeServer};
use soma_runtime::upstream::{
    CraftForwardMode, OpenAiUpstreamClient, UpstreamChatRequest, UpstreamConfig,
};
use tempfile::TempDir;

fn write_minimal_bundle(root: &Path) {
    let epochs_dir = root.join("epochs");
    fs::create_dir_all(&epochs_dir).expect("create epochs");
    let epoch_toml = "\
schema = \"soma.epoch/0.1\"
id = \"epoch_0000\"
created = \"2026-12-27T00:00:00Z\"
parent = \"\"
reason = \"init\"

[base]
id = \"local/test\"
hash = \"blake3:0000000000000000000000000000000000000000000000000000000000000000\"
";
    let epoch_doc = soma_core::toml::parse(epoch_toml).expect("parse epoch");
    let epoch_hash = content_hash(&epoch_doc).expect("hash epoch");
    fs::write(epochs_dir.join("epoch_0000.toml"), epoch_toml).expect("write epoch");
    let manifest = format!(
        "schema = \"soma.manifest/0.1\"\nactive_epoch = \"epoch_0000\"\nactive_epoch_hash = \"{epoch_hash}\"\n"
    );
    fs::write(root.join("manifest.toml"), manifest).expect("write manifest");
}

fn spawn_mock_upstream(
    response_bytes: Vec<u8>,
    captured_req: Arc<Mutex<Option<(String, JsonValue)>>>,
) -> (String, thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock upstream");
    let addr = listener.local_addr().expect("mock addr");
    let handle = thread::spawn(move || {
        let (stream, _) = listener.accept().expect("accept upstream conn");
        let mut reader = BufReader::new(stream.try_clone().expect("clone"));
        let mut auth_header = String::new();
        let mut content_len = 0usize;
        let mut line = String::new();
        loop {
            line.clear();
            let n = reader.read_line(&mut line).expect("read header");
            if n == 0 || line == "\r\n" || line == "\n" {
                break;
            }
            let lc = line.to_ascii_lowercase();
            if let Some(rest) = lc.strip_prefix("content-length:") {
                content_len = rest.trim().parse().expect("parse content-length");
            } else if lc.starts_with("authorization:") {
                auth_header = line.trim().to_string();
            }
        }
        let mut body = vec![0u8; content_len];
        reader.read_exact(&mut body).expect("read body");
        let parsed: JsonValue = serde_json::from_slice(&body).expect("json body");
        *captured_req.lock().unwrap() = Some((auth_header, parsed));

        let mut writer = stream;
        writer.write_all(&response_bytes).expect("write response");
        writer.flush().expect("flush");
    });
    (format!("http://{addr}/v1"), handle)
}

fn post_soma_chat(bind_addr: &str, body: &JsonValue) -> (u16, JsonValue) {
    let raw_body = serde_json::to_vec(body).expect("serialize");
    let mut stream = TcpStream::connect(bind_addr).expect("connect soma server");
    stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .expect("timeout");
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\n\
         Host: {bind_addr}\r\n\
         Content-Type: application/json\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\r\n",
        raw_body.len()
    );
    stream.write_all(req.as_bytes()).expect("write req");
    stream.write_all(&raw_body).expect("write body");
    stream.flush().expect("flush");

    let mut resp = String::new();
    stream.read_to_string(&mut resp).expect("read resp");
    let (head, body_str) = resp.split_once("\r\n\r\n").expect("split http");
    let status: u16 = head
        .lines()
        .next()
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();
    let json_val: JsonValue = serde_json::from_str(body_str).expect("parse soma json");
    (status, json_val)
}

#[test]
fn proxies_chunked_upstream_and_forwards_bearer_header() {
    let tmp = TempDir::new().expect("tmpdir");
    write_minimal_bundle(tmp.path());

    let payload = json!({
        "choices": [{
            "message": {"role": "assistant", "content": "real-upstream-answer"}
        }]
    })
    .to_string();
    let mid = payload.len() / 2;
    let raw_resp = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n\
         {:x}\r\n{}\r\n{:x}\r\n{}\r\n0\r\n\r\n",
        mid,
        &payload[..mid],
        payload.len() - mid,
        &payload[mid..]
    );
    let captured = Arc::new(Mutex::new(None));
    let (upstream_url, up_handle) = spawn_mock_upstream(raw_resp.into_bytes(), Arc::clone(&captured));

    let env_key = "SOMA_TEST_UPSTREAM_KEY_LOOPBACK";
    std::env::set_var(env_key, "secret-token-123");
    let cfg = UpstreamConfig::new(
        &upstream_url,
        "qwen3-test",
        Some(env_key),
        Duration::from_secs(5),
        CraftForwardMode::OpenAi,
    )
    .expect("upstream cfg");
    std::env::remove_var(env_key);

    let client = Arc::new(OpenAiUpstreamClient::new(cfg));
    let gen_res: GenerateResultFn = Arc::new(move |req: &ProxyChatRequest| {
        client.complete_request(&UpstreamChatRequest {
            messages: &req.messages,
            craft_hashes: &req.craft_hashes,
            candidate_idx: req.candidate_idx,
            temperature: req.temperature,
            max_tokens: req.max_tokens,
        })
    });
    let fallback: GenerateFn = Arc::new(|_, _| panic!("fallback must not be called"));

    let pager = Arc::new(CraftPager::open(tmp.path(), 4).expect("open pager"));
    let server = Arc::new(
        SomaRuntimeServer::new(
            pager,
            Arc::new(Mutex::new(HandbookClamper::from_rules(
                vec![],
                vec![],
                b"test",
            ))),
            Arc::new(Mutex::new(LiveResidualTap::with_dim(0, 16))),
            Arc::new(Mutex::new(RelationalGraph::new())),
            BestOfAutoRouter::new(),
            fallback,
        )
        .with_fallible_generator(gen_res),
    );
    let handle = Arc::clone(&server).start("127.0.0.1:0").expect("start server");

    let (status, resp) = post_soma_chat(
        &handle.addr.to_string(),
        &json!({
            "model": "qwen3-test",
            "temperature": 0.25,
            "max_tokens": 99,
            "messages": [
                {"role": "system", "content": "be terse"},
                {"role": "user", "content": "ping"}
            ]
        }),
    );

    up_handle.join().expect("upstream thread");
    handle.stop();

    assert_eq!(status, 200);
    assert_eq!(
        resp["choices"][0]["message"]["content"].as_str(),
        Some("real-upstream-answer")
    );
    assert_eq!(resp["soma_telemetry"]["budget_used"].as_u64(), Some(1));

    let (auth, sent_json) = captured.lock().unwrap().clone().expect("captured request");
    assert_eq!(auth, "Authorization: Bearer secret-token-123");
    assert_eq!(sent_json["model"].as_str(), Some("qwen3-test"));
    assert_eq!(sent_json["temperature"].as_f64(), Some(0.25));
    assert_eq!(sent_json["max_tokens"].as_u64(), Some(99));
    assert_eq!(sent_json["messages"].as_array().unwrap().len(), 2);
    assert_eq!(sent_json["messages"][0]["role"].as_str(), Some("system"));
    assert!(sent_json.get("crafts").is_none());
}

#[test]
fn stream_true_is_rejected_with_http_400_on_upstream_proxy() {
    let tmp = TempDir::new().expect("tmpdir");
    write_minimal_bundle(tmp.path());

    let cfg = UpstreamConfig::new(
        "http://127.0.0.1:9/v1",
        "unused",
        None,
        Duration::from_secs(1),
        CraftForwardMode::OpenAi,
    )
    .expect("upstream cfg");
    let client = Arc::new(OpenAiUpstreamClient::new(cfg));
    let gen_res: GenerateResultFn = Arc::new(move |req: &ProxyChatRequest| {
        client.complete_request(&UpstreamChatRequest {
            messages: &req.messages,
            craft_hashes: &req.craft_hashes,
            candidate_idx: req.candidate_idx,
            temperature: req.temperature,
            max_tokens: req.max_tokens,
        })
    });
    let fallback: GenerateFn = Arc::new(|_, _| panic!("fallback must not be called"));
    let pager = Arc::new(CraftPager::open(tmp.path(), 4).expect("open pager"));
    let server = Arc::new(
        SomaRuntimeServer::new(
            pager,
            Arc::new(Mutex::new(HandbookClamper::from_rules(
                vec![],
                vec![],
                b"test",
            ))),
            Arc::new(Mutex::new(LiveResidualTap::with_dim(0, 16))),
            Arc::new(Mutex::new(RelationalGraph::new())),
            BestOfAutoRouter::new(),
            fallback,
        )
        .with_fallible_generator(gen_res),
    );
    let handle = Arc::clone(&server).start("127.0.0.1:0").expect("start server");
    let (status, resp) = post_soma_chat(
        &handle.addr.to_string(),
        &json!({
            "stream": true,
            "messages": [{"role": "user", "content": "hi"}]
        }),
    );
    handle.stop();
    assert_eq!(status, 400);
    assert!(resp["error"]["message"]
        .as_str()
        .unwrap()
        .contains("stream: true"));
}

#[test]
fn ipv6_loopback_upstream_and_zebra_crafts_work() {
    let Ok(listener) = TcpListener::bind("[::1]:0") else {
        // Skip cleanly on hosts without IPv6 loopback enabled.
        return;
    };
    let addr = listener.local_addr().expect("ipv6 addr");
    let captured = Arc::new(Mutex::new(None));
    let cap_clone = Arc::clone(&captured);
    let up_handle = thread::spawn(move || {
        let (mut stream, _) = listener.accept().expect("accept v6");
        let mut reader = BufReader::new(stream.try_clone().expect("clone"));
        let mut content_len = 0usize;
        let mut line = String::new();
        loop {
            line.clear();
            let n = reader.read_line(&mut line).expect("read");
            if n == 0 || line == "\r\n" || line == "\n" {
                break;
            }
            if let Some(rest) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                content_len = rest.trim().parse().expect("len");
            }
        }
        let mut body = vec![0u8; content_len];
        reader.read_exact(&mut body).expect("body");
        *cap_clone.lock().unwrap() = Some(serde_json::from_slice::<JsonValue>(&body).unwrap());

        let resp_body = r#"{"choices":[{"message":{"role":"assistant","content":"v6-ok"}}]}"#;
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n{resp_body}",
            resp_body.len()
        );
        stream.write_all(resp.as_bytes()).expect("write");
    });

    let cfg = UpstreamConfig::new(
        &format!("http://[::1]:{}/v1", addr.port()),
        "zebra-test",
        None,
        Duration::from_secs(5),
        CraftForwardMode::Zebra,
    )
    .expect("v6 cfg");
    let client = OpenAiUpstreamClient::new(cfg);
    let out = client
        .complete("hello v6", 0, &["blake3:deadbeef".to_string()])
        .expect("v6 complete");
    up_handle.join().expect("join v6");
    assert_eq!(out, "v6-ok");
    let sent = captured.lock().unwrap().clone().unwrap();
    assert_eq!(sent["crafts"][0]["id"].as_str(), Some("blake3:deadbeef"));
    assert_eq!(sent["crafts"][0]["scale"].as_f64(), Some(1.0));
}

#[test]
fn upstream_500_maps_to_http_502_bad_gateway() {
    let tmp = TempDir::new().expect("tmpdir");
    write_minimal_bundle(tmp.path());

    let err_body = r#"{"error":"backend boom"}"#;
    let raw_resp = format!(
        "HTTP/1.1 500 Internal Server Error\r\nContent-Length: {}\r\n\r\n{err_body}",
        err_body.len()
    );
    let captured = Arc::new(Mutex::new(None));
    let (upstream_url, up_handle) = spawn_mock_upstream(raw_resp.into_bytes(), captured);

    let cfg = UpstreamConfig::new(
        &upstream_url,
        "qwen3-test",
        None,
        Duration::from_secs(5),
        CraftForwardMode::Zebra,
    )
    .expect("upstream cfg");
    let client = Arc::new(OpenAiUpstreamClient::new(cfg));
    let gen_res: GenerateResultFn = Arc::new(move |req: &ProxyChatRequest| {
        client.complete_request(&UpstreamChatRequest {
            messages: &req.messages,
            craft_hashes: &req.craft_hashes,
            candidate_idx: req.candidate_idx,
            temperature: req.temperature,
            max_tokens: req.max_tokens,
        })
    });
    let fallback: GenerateFn = Arc::new(|_, _| panic!("fallback must not be called"));

    let pager = Arc::new(CraftPager::open(tmp.path(), 4).expect("open pager"));
    let server = Arc::new(
        SomaRuntimeServer::new(
            pager,
            Arc::new(Mutex::new(HandbookClamper::from_rules(
                vec![],
                vec![],
                b"test",
            ))),
            Arc::new(Mutex::new(LiveResidualTap::with_dim(0, 16))),
            Arc::new(Mutex::new(RelationalGraph::new())),
            BestOfAutoRouter::new(),
            fallback,
        )
        .with_fallible_generator(gen_res),
    );
    let handle = Arc::clone(&server).start("127.0.0.1:0").expect("start server");

    let (status, resp) = post_soma_chat(
        &handle.addr.to_string(),
        &json!({
            "best_of": 1,
            "messages": [{"role": "user", "content": "ping"}]
        }),
    );

    up_handle.join().expect("upstream thread");
    handle.stop();

    assert_eq!(status, 502);
    assert_eq!(resp["error"]["type"].as_str(), Some("bad_gateway"));
    assert!(resp["error"]["message"]
        .as_str()
        .unwrap()
        .contains("500"));
}
