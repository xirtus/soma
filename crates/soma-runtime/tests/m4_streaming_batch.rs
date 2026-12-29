// SPDX-License-Identifier: Apache-2.0
//! Integration tests and micro-benchmark for M4:
//! - `n=K` single-prefill batching + fallback when upstream ignores `n`
//! - HTTP/1.1 keep-alive connection pool reuse & stale-EOF single retry
//! - Raw byte-level SSE `stream: true` passthrough & `best_of > 1 + stream: true -> 400`

#![cfg(feature = "http")]

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use serde_json::{json, Value as JsonValue};
use soma_core::bundle::content_hash;
use soma_runtime::clamp::HandbookClamper;
use soma_runtime::critic::{BestOfAutoRouter, LiveResidualTap};
use soma_runtime::pager::CraftPager;
use soma_runtime::plasticity::RelationalGraph;
use soma_runtime::server::{
    BatchGenerationResult, GenerateBatchFn, GenerateFn, GenerateResultFn, ProxyChatRequest,
    SomaRuntimeServer, StreamResultFn,
};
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

fn wire_server(root: &Path, client: Arc<OpenAiUpstreamClient>) -> Arc<SomaRuntimeServer> {
    let c_single = Arc::clone(&client);
    let gen_res: GenerateResultFn = Arc::new(move |req: &ProxyChatRequest| {
        c_single.complete_request(&UpstreamChatRequest {
            messages: &req.messages,
            craft_hashes: &req.craft_hashes,
            candidate_idx: req.candidate_idx,
            temperature: req.temperature,
            max_tokens: req.max_tokens,
        })
    });
    let c_batch = Arc::clone(&client);
    let gen_batch: GenerateBatchFn = Arc::new(move |req: &ProxyChatRequest, n: usize| {
        let res = c_batch.complete_batch_n(
            &UpstreamChatRequest {
                messages: &req.messages,
                craft_hashes: &req.craft_hashes,
                candidate_idx: req.candidate_idx,
                temperature: req.temperature,
                max_tokens: req.max_tokens,
            },
            n,
        )?;
        Ok(BatchGenerationResult {
            candidates: res.candidates,
            prefix_shared: res.prefix_shared,
            upstream_requests: res.upstream_requests,
        })
    });
    let c_stream = Arc::clone(&client);
    let gen_stream: StreamResultFn = Arc::new(move |req: &ProxyChatRequest, on_start, on_chunk| {
        c_stream.stream_request(
            &UpstreamChatRequest {
                messages: &req.messages,
                craft_hashes: &req.craft_hashes,
                candidate_idx: req.candidate_idx,
                temperature: req.temperature,
                max_tokens: req.max_tokens,
            },
            on_start,
            on_chunk,
        )
    });

    let fallback: GenerateFn = Arc::new(|_, _| panic!("fallback must not be called"));
    let pager = Arc::new(CraftPager::open(root, 4).expect("open pager"));
    Arc::new(
        SomaRuntimeServer::new(
            pager,
            Arc::new(Mutex::new(HandbookClamper::from_rules(
                vec![],
                vec![],
                b"m4-test",
            ))),
            Arc::new(Mutex::new(LiveResidualTap::with_dim(0, 16))),
            Arc::new(Mutex::new(RelationalGraph::new())),
            BestOfAutoRouter::new(),
            fallback,
        )
        .with_fallible_generator(gen_res)
        .with_batch_generator(gen_batch)
        .with_streaming_generator(gen_stream),
    )
}

fn post_raw(bind_addr: &str, body: &JsonValue) -> TcpStream {
    let raw_body = serde_json::to_vec(body).expect("serialize");
    let mut stream = TcpStream::connect(bind_addr).expect("connect soma server");
    stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .expect("read timeout");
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
    stream
}

fn post_json(bind_addr: &str, body: &JsonValue) -> (u16, JsonValue) {
    let mut stream = post_raw(bind_addr, body);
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
    (status, serde_json::from_str(body_str).expect("parse json"))
}

struct MockStats {
    accepted_conns: AtomicUsize,
    total_requests: AtomicUsize,
    captured_n: Mutex<Vec<Option<u64>>>,
    captured_stream: Mutex<Vec<bool>>,
}

impl MockStats {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            accepted_conns: AtomicUsize::new(0),
            total_requests: AtomicUsize::new(0),
            captured_n: Mutex::new(Vec::new()),
            captured_stream: Mutex::new(Vec::new()),
        })
    }
}

fn read_one_http_req(
    reader: &mut BufReader<TcpStream>,
    stop: &AtomicBool,
) -> Option<(JsonValue, bool)> {
    let mut line = String::new();
    loop {
        if stop.load(Ordering::SeqCst) {
            return None;
        }
        line.clear();
        match reader.read_line(&mut line) {
            Ok(0) => return None,
            Ok(_) => break,
            Err(err)
                if err.kind() == std::io::ErrorKind::WouldBlock
                    || err.kind() == std::io::ErrorKind::TimedOut =>
            {
                continue;
            }
            Err(_) => return None,
        }
    }
    let mut content_len = 0usize;
    let mut wants_close = false;
    loop {
        line.clear();
        let read = reader.read_line(&mut line).ok()?;
        if read == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        let lc = line.to_ascii_lowercase();
        if let Some(rest) = lc.strip_prefix("content-length:") {
            content_len = rest.trim().parse().ok()?;
        } else if let Some(rest) = lc.strip_prefix("connection:") {
            if rest.trim().eq_ignore_ascii_case("close") {
                wants_close = true;
            }
        }
    }
    let mut body = vec![0u8; content_len];
    reader.read_exact(&mut body).ok()?;
    let json_val: JsonValue = serde_json::from_slice(&body).ok()?;
    Some((json_val, wants_close))
}

struct MockServerHandle {
    url: String,
    stop: Arc<AtomicBool>,
    thread: Option<thread::JoinHandle<()>>,
    stats: Arc<MockStats>,
}

impl MockServerHandle {
    fn stop(mut self) {
        self.stop.store(true, Ordering::SeqCst);
        let host_port = self
            .url
            .trim_start_matches("http://")
            .trim_end_matches("/v1");
        let _ = TcpStream::connect_timeout(&host_port.parse().unwrap(), Duration::from_millis(200));
        if let Some(h) = self.thread.take() {
            let _ = h.join();
        }
    }
}

impl Drop for MockServerHandle {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        let host_port = self
            .url
            .trim_start_matches("http://")
            .trim_end_matches("/v1");
        let _ = TcpStream::connect_timeout(&host_port.parse().unwrap(), Duration::from_millis(200));
        if let Some(h) = self.thread.take() {
            let _ = h.join();
        }
    }
}

fn spawn_keepalive_mock<F>(handler: F) -> MockServerHandle
where
    F: Fn(&mut TcpStream, &JsonValue, usize, bool) -> bool + Send + Sync + 'static,
{
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock");
    let addr = listener.local_addr().expect("addr");
    let stop = Arc::new(AtomicBool::new(false));
    let stats = MockStats::new();
    let handler = Arc::new(handler);

    let stop_c = Arc::clone(&stop);
    let stats_c = Arc::clone(&stats);
    let thread = thread::spawn(move || {
        let mut workers = Vec::new();
        while !stop_c.load(Ordering::SeqCst) {
            let Ok((stream, _)) = listener.accept() else {
                break;
            };
            if stop_c.load(Ordering::SeqCst) {
                break;
            }
            let _ = stream.set_nodelay(true);
            let _ = stream.set_read_timeout(Some(Duration::from_millis(50)));
            stats_c.accepted_conns.fetch_add(1, Ordering::SeqCst);
            let stats_w = Arc::clone(&stats_c);
            let handler_w = Arc::clone(&handler);
            let stop_w = Arc::clone(&stop_c);
            workers.push(thread::spawn(move || {
                let mut writer = stream.try_clone().expect("clone");
                let mut reader = BufReader::new(stream);
                let mut req_on_conn = 0usize;
                loop {
                    let Some((req_json, client_close)) = read_one_http_req(&mut reader, &stop_w)
                    else {
                        break;
                    };
                    req_on_conn += 1;
                    stats_w.total_requests.fetch_add(1, Ordering::SeqCst);
                    stats_w
                        .captured_n
                        .lock()
                        .unwrap()
                        .push(req_json.get("n").and_then(|v| v.as_u64()));
                    stats_w
                        .captured_stream
                        .lock()
                        .unwrap()
                        .push(req_json.get("stream").and_then(|v| v.as_bool()).unwrap_or(false));
                    let keep_open = handler_w(&mut writer, &req_json, req_on_conn, client_close);
                    if !keep_open || client_close {
                        break;
                    }
                }
            }));
        }
        for w in workers {
            let _ = w.join();
        }
    });

    MockServerHandle {
        url: format!("http://{addr}/v1"),
        stop,
        thread: Some(thread),
        stats,
    }
}

fn write_json_resp(writer: &mut TcpStream, body: &str, close: bool) {
    let conn = if close { "close" } else { "keep-alive" };
    let resp = format!(
        "HTTP/1.1 200 OK\r\n\
         Content-Type: application/json\r\n\
         Content-Length: {}\r\n\
         Connection: {conn}\r\n\r\n{body}",
        body.len()
    );
    let _ = writer.write_all(resp.as_bytes());
    let _ = writer.flush();
}

#[test]
fn batch_n4_shares_prefill_in_single_upstream_request() {
    let tmp = TempDir::new().expect("tmpdir");
    write_minimal_bundle(tmp.path());

    let mock = spawn_keepalive_mock(|writer, req, _idx, client_close| {
        let n = req.get("n").and_then(|v| v.as_u64()).unwrap_or(1);
        assert_eq!(n, 4, "expected n=4 in upstream payload");
        // Intentionally return choices out of order to verify sorting by `index`.
        let choices = json!([
            {"index": 3, "message": {"role": "assistant", "content": "cand-3"}},
            {"index": 1, "message": {"role": "assistant", "content": "cand-1"}},
            {"index": 0, "message": {"role": "assistant", "content": "cand-0"}},
            {"index": 2, "message": {"role": "assistant", "content": "cand-2"}},
        ]);
        let body = json!({ "choices": choices }).to_string();
        write_json_resp(writer, &body, client_close);
        !client_close
    });

    let cfg = UpstreamConfig::new(
        &mock.url,
        "zebra-test",
        None,
        Duration::from_secs(5),
        CraftForwardMode::OpenAi,
    )
    .expect("cfg");
    let client = Arc::new(OpenAiUpstreamClient::new(cfg));

    // Direct client check for index ordering.
    let direct = client
        .complete_batch_n(
            &UpstreamChatRequest {
                messages: &[json!({"role": "user", "content": "solve"})],
                craft_hashes: &[],
                candidate_idx: 0,
                temperature: Some(0.6),
                max_tokens: Some(64),
            },
            4,
        )
        .expect("batch direct");
    assert!(direct.prefix_shared);
    assert_eq!(direct.upstream_requests, 1);
    assert_eq!(
        direct.candidates,
        vec!["cand-0", "cand-1", "cand-2", "cand-3"]
    );

    // End-to-end through SomaRuntimeServer.
    let server = wire_server(tmp.path(), Arc::clone(&client));
    let handle = Arc::clone(&server).start("127.0.0.1:0").expect("start");
    let (status, resp) = post_json(
        &handle.addr.to_string(),
        &json!({
            "best_of": 4,
            "messages": [{"role": "user", "content": "solve via server"}]
        }),
    );
    handle.stop();

    assert_eq!(status, 200);
    assert_eq!(resp["soma_telemetry"]["budget_used"].as_u64(), Some(4));
    assert_eq!(resp["soma_telemetry"]["prefix_shared"].as_bool(), Some(true));
    assert_eq!(
        resp["soma_telemetry"]["upstream_requests"].as_u64(),
        Some(1)
    );
    let content = resp["choices"][0]["message"]["content"].as_str().unwrap();
    assert!(content.starts_with("cand-"));

    // Both direct and server calls reused the SAME single TCP connection!
    assert_eq!(mock.stats.accepted_conns.load(Ordering::SeqCst), 1);
    assert_eq!(mock.stats.total_requests.load(Ordering::SeqCst), 2);
    mock.stop();
}

#[test]
fn batch_n4_falls_back_when_upstream_ignores_n() {
    let tmp = TempDir::new().expect("tmpdir");
    write_minimal_bundle(tmp.path());

    let seq = Arc::new(AtomicUsize::new(0));
    let seq_c = Arc::clone(&seq);
    let mock = spawn_keepalive_mock(move |writer, _req, _idx, client_close| {
        let i = seq_c.fetch_add(1, Ordering::SeqCst);
        let body = json!({
            "choices": [{"index": 0, "message": {"role": "assistant", "content": format!("single-{i}")}}]
        })
        .to_string();
        write_json_resp(writer, &body, client_close);
        !client_close
    });

    let cfg = UpstreamConfig::new(
        &mock.url,
        "fallback-model",
        None,
        Duration::from_secs(5),
        CraftForwardMode::OpenAi,
    )
    .expect("cfg");
    let client = Arc::new(OpenAiUpstreamClient::new(cfg));
    let server = wire_server(tmp.path(), client);
    let handle = Arc::clone(&server).start("127.0.0.1:0").expect("start");

    let (status, resp) = post_json(
        &handle.addr.to_string(),
        &json!({
            "best_of": 4,
            "messages": [{"role": "user", "content": "need 4"}]
        }),
    );
    handle.stop();

    assert_eq!(status, 200);
    assert_eq!(resp["soma_telemetry"]["budget_used"].as_u64(), Some(4));
    assert_eq!(
        resp["soma_telemetry"]["prefix_shared"].as_bool(),
        Some(false)
    );
    assert_eq!(
        resp["soma_telemetry"]["upstream_requests"].as_u64(),
        Some(4)
    );
    assert_eq!(mock.stats.total_requests.load(Ordering::SeqCst), 4);
    assert_eq!(mock.stats.accepted_conns.load(Ordering::SeqCst), 1);
    mock.stop();
}

#[test]
fn keepalive_reuses_single_tcp_connection_across_8_requests() {
    let mock = spawn_keepalive_mock(|writer, _req, idx, client_close| {
        let body = json!({
            "choices": [{"index": 0, "message": {"role": "assistant", "content": format!("ok-{idx}")}}]
        })
        .to_string();
        write_json_resp(writer, &body, client_close);
        !client_close
    });

    let cfg = UpstreamConfig::new(
        &mock.url,
        "ka-model",
        None,
        Duration::from_secs(5),
        CraftForwardMode::OpenAi,
    )
    .expect("cfg");
    let client = OpenAiUpstreamClient::new(cfg);

    for i in 0..8 {
        let out = client.complete(&format!("ping {i}"), 0, &[]).expect("ok");
        assert_eq!(out, format!("ok-{}", i + 1));
    }

    assert_eq!(
        mock.stats.accepted_conns.load(Ordering::SeqCst),
        1,
        "expected exactly 1 accepted TCP connection across 8 keep-alive requests"
    );
    assert_eq!(mock.stats.total_requests.load(Ordering::SeqCst), 8);
    assert_eq!(client.pool_idle_count(), 1);
    mock.stop();
}

#[test]
fn keepalive_recovers_transparently_from_stale_idle_close() {
    let mock = spawn_keepalive_mock(|writer, _req, idx, client_close| {
        // First response asks to keep alive, then immediately closes the socket (simulating
        // an upstream idle reaper racing right before our next request lands).
        let body = json!({
            "choices": [{"index": 0, "message": {"role": "assistant", "content": format!("resp-{idx}")}}]
        })
        .to_string();
        write_json_resp(writer, &body, false);
        let _ = client_close;
        // Close TCP socket right after sending the response (even though we advertised keep-alive).
        false
    });

    let cfg = UpstreamConfig::new(
        &mock.url,
        "stale-model",
        None,
        Duration::from_secs(5),
        CraftForwardMode::OpenAi,
    )
    .expect("cfg");
    let client = OpenAiUpstreamClient::new(cfg);

    let first = client.complete("first", 0, &[]).expect("first ok");
    assert_eq!(first, "resp-1");
    assert_eq!(client.pool_idle_count(), 1);

    // Give kernel a brief moment to deliver the FIN onto the idle pooled socket.
    thread::sleep(Duration::from_millis(25));

    // Second request picks up the stale pooled socket, sees EOF before status line,
    // drops it, opens a fresh TCP connection, and succeeds transparently in ONE retry.
    let second = client
        .complete("second", 0, &[])
        .expect("stale retry must succeed");
    assert_eq!(second, "resp-1");
    assert_eq!(mock.stats.accepted_conns.load(Ordering::SeqCst), 2);
    assert_eq!(mock.stats.total_requests.load(Ordering::SeqCst), 2);
    mock.stop();
}

#[test]
fn sse_stream_passthrough_delivers_incrementally_and_rejects_best_of_gt_1() {
    let tmp = TempDir::new().expect("tmpdir");
    write_minimal_bundle(tmp.path());

    let mock = spawn_keepalive_mock(|writer, req, _idx, client_close| {
        assert_eq!(req.get("stream").and_then(|v| v.as_bool()), Some(true));
        let head = "HTTP/1.1 200 OK\r\n\
                    Content-Type: text/event-stream\r\n\
                    Cache-Control: no-cache\r\n\
                    Transfer-Encoding: chunked\r\n\
                    Connection: keep-alive\r\n\r\n";
        writer.write_all(head.as_bytes()).expect("write sse head");
        writer.flush().expect("flush head");

        let events = [
            "data: {\"choices\":[{\"delta\":{\"content\":\"Hello\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\" world\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"!\"}}]}\n\n",
            "data: [DONE]\n\n",
        ];
        for (i, ev) in events.iter().enumerate() {
            let chunk = format!("{:x}\r\n{ev}\r\n", ev.len());
            writer.write_all(chunk.as_bytes()).expect("write chunk");
            writer.flush().expect("flush chunk");
            if i < events.len() - 1 {
                thread::sleep(Duration::from_millis(60));
            }
        }
        writer.write_all(b"0\r\n\r\n").expect("end chunk");
        writer.flush().expect("flush end");
        !client_close
    });

    let cfg = UpstreamConfig::new(
        &mock.url,
        "sse-model",
        None,
        Duration::from_secs(5),
        CraftForwardMode::OpenAi,
    )
    .expect("cfg");
    let client = Arc::new(OpenAiUpstreamClient::new(cfg));
    let server = wire_server(tmp.path(), client);
    let handle = Arc::clone(&server).start("127.0.0.1:0").expect("start");

    // 1. best_of: 2 + stream: true -> HTTP 400
    let (status_400, err_json) = post_json(
        &handle.addr.to_string(),
        &json!({
            "stream": true,
            "best_of": 2,
            "messages": [{"role": "user", "content": "hi"}]
        }),
    );
    assert_eq!(status_400, 400);
    assert!(err_json["error"]["message"]
        .as_str()
        .unwrap()
        .contains("best_of"));

    // 2. stream: true -> incremental raw SSE passthrough
    let start = Instant::now();
    let stream = post_raw(
        &handle.addr.to_string(),
        &json!({
            "stream": true,
            "messages": [{"role": "user", "content": "say hello"}]
        }),
    );
    let mut reader = BufReader::new(stream);
    let mut status_line = String::new();
    reader.read_line(&mut status_line).expect("status line");
    assert!(status_line.contains("200 OK"), "got {status_line}");

    let mut content_type = String::new();
    let mut cache_control = String::new();
    loop {
        let mut h = String::new();
        reader.read_line(&mut h).expect("header");
        if h == "\r\n" || h == "\n" || h.is_empty() {
            break;
        }
        let lc = h.to_ascii_lowercase();
        if lc.starts_with("content-type:") {
            content_type = h.trim().to_string();
        } else if lc.starts_with("cache-control:") {
            cache_control = h.trim().to_string();
        }
    }
    assert!(
        content_type.to_ascii_lowercase().contains("text/event-stream"),
        "bad content-type: {content_type}"
    );
    assert!(
        cache_control.to_ascii_lowercase().contains("no-cache"),
        "bad cache-control: {cache_control}"
    );

    let mut data_lines = Vec::new();
    let mut arrival_ms = Vec::new();
    loop {
        let mut l = String::new();
        let n = reader.read_line(&mut l).expect("sse line");
        if n == 0 {
            break;
        }
        if let Some(rest) = l.strip_prefix("data: ") {
            data_lines.push(rest.trim().to_string());
            arrival_ms.push(start.elapsed().as_secs_f64() * 1000.0);
        }
    }
    handle.stop();

    assert_eq!(data_lines.len(), 4);
    assert!(data_lines[0].contains("Hello"));
    assert!(data_lines[1].contains("world"));
    assert_eq!(data_lines[3], "[DONE]");
    let span_ms = arrival_ms[3] - arrival_ms[0];
    assert!(
        span_ms >= 100.0,
        "expected incremental streaming (first-to-last delta {span_ms:.1} ms), got buffered delivery"
    );
    mock.stop();
}

#[test]
fn m4_microbench_batch_prefill_and_keepalive() {
    // Simulated 2K-prompt prefill cost: 8 ms prefill + 2 ms per generated candidate.
    const PREFILL_MS: u64 = 8;
    const CAND_MS: u64 = 2;
    const K: usize = 4;
    const ITERS: usize = 10;

    let mock_prefill = spawn_keepalive_mock(|writer, req, _idx, client_close| {
        let n = req.get("n").and_then(|v| v.as_u64()).unwrap_or(1) as usize;
        thread::sleep(Duration::from_millis(PREFILL_MS + CAND_MS * (n as u64)));
        let choices: Vec<JsonValue> = (0..n)
            .map(|i| {
                json!({
                    "index": i,
                    "message": {"role": "assistant", "content": format!("c-{i}")}
                })
            })
            .collect();
        let body = json!({ "choices": choices }).to_string();
        write_json_resp(writer, &body, client_close);
        !client_close
    });

    let cfg_batch = UpstreamConfig::new(
        &mock_prefill.url,
        "bench-model",
        None,
        Duration::from_secs(5),
        CraftForwardMode::OpenAi,
    )
    .expect("cfg");
    let client_batch = OpenAiUpstreamClient::new(cfg_batch);
    let msgs = [json!({"role": "user", "content": "2K prompt placeholder"})];
    let req = UpstreamChatRequest {
        messages: &msgs,
        craft_hashes: &[],
        candidate_idx: 0,
        temperature: Some(0.7),
        max_tokens: Some(64),
    };

    // Warm up TCP pool.
    let _ = client_batch.complete_batch_n(&req, 1).expect("warmup");

    let t_batched = Instant::now();
    for _ in 0..ITERS {
        let res = client_batch.complete_batch_n(&req, K).expect("batched");
        assert!(res.prefix_shared);
        assert_eq!(res.upstream_requests, 1);
    }
    let batched_ms = t_batched.elapsed().as_secs_f64() * 1000.0;

    let t_seq = Instant::now();
    for _ in 0..ITERS {
        for idx in 0..K {
            let sreq = UpstreamChatRequest {
                messages: &msgs,
                craft_hashes: &[],
                candidate_idx: idx,
                temperature: Some(0.7),
                max_tokens: Some(64),
            };
            let _ = client_batch.complete_request(&sreq).expect("seq");
        }
    }
    let seq_ms = t_seq.elapsed().as_secs_f64() * 1000.0;
    let batch_speedup = seq_ms / batched_ms.max(0.001);
    mock_prefill.stop();

    // Keep-alive vs Connection: close benchmark (zero artificial sleep — pure HTTP/TCP overhead).
    const KA_REQS: usize = 64;
    let mock_ka = spawn_keepalive_mock(|writer, _req, _idx, client_close| {
        let body = r#"{"choices":[{"index":0,"message":{"role":"assistant","content":"ok"}}]}"#;
        write_json_resp(writer, body, client_close);
        !client_close
    });

    let cfg_ka = UpstreamConfig::new(
        &mock_ka.url,
        "ka-bench",
        None,
        Duration::from_secs(5),
        CraftForwardMode::OpenAi,
    )
    .expect("cfg ka");
    let client_ka = OpenAiUpstreamClient::new(cfg_ka.clone()).with_keep_alive(true);
    let client_close = OpenAiUpstreamClient::new(cfg_ka).with_keep_alive(false);

    // Warm up keep-alive pool.
    let _ = client_ka.complete_request(&req).expect("warm ka");
    let conns_before_ka = mock_ka.stats.accepted_conns.load(Ordering::SeqCst);
    let t_ka = Instant::now();
    for _ in 0..KA_REQS {
        let _ = client_ka.complete_request(&req).expect("ka req");
    }
    let ka_ms = t_ka.elapsed().as_secs_f64() * 1000.0;
    let ka_new_conns = mock_ka.stats.accepted_conns.load(Ordering::SeqCst) - conns_before_ka;

    let conns_before_close = mock_ka.stats.accepted_conns.load(Ordering::SeqCst);
    let t_close = Instant::now();
    for _ in 0..KA_REQS {
        let _ = client_close.complete_request(&req).expect("close req");
    }
    let close_ms = t_close.elapsed().as_secs_f64() * 1000.0;
    let close_new_conns = mock_ka.stats.accepted_conns.load(Ordering::SeqCst) - conns_before_close;
    let ka_speedup = close_ms / ka_ms.max(0.001);
    mock_ka.stop();

    assert_eq!(ka_new_conns, 0, "keep-alive must reuse existing pooled socket");
    assert_eq!(close_new_conns, KA_REQS);

    let result = json!({
        "bet": "M4",
        "note": "loopback + simulated 2K-prompt prefill (8 ms prefill + 2 ms/cand); real Zebra GPU validation is host-vs-target",
        "batch_k": K,
        "batch_iters": ITERS,
        "batched_n4_total_ms": batched_ms,
        "sequential_4x_n1_total_ms": seq_ms,
        "batched_n4_per_iter_ms": batched_ms / (ITERS as f64),
        "sequential_4x_n1_per_iter_ms": seq_ms / (ITERS as f64),
        "batch_speedup_x": batch_speedup,
        "keepalive_reqs": KA_REQS,
        "keepalive_total_ms": ka_ms,
        "connection_close_total_ms": close_ms,
        "keepalive_speedup_x": ka_speedup,
        "keepalive_new_conns": ka_new_conns,
        "close_new_conns": close_new_conns,
        "kill_criterion": "batch_speedup_x < 2.0 at K=4",
        "verdict": if batch_speedup >= 2.0 { "KEEP" } else { "KILL" }
    });

    if let Some(out_dir) = std::env::var_os("SOMA_BENCH_OUT").filter(|v| !v.is_empty()) {
        let out_dir = Path::new(&out_dir);
        fs::create_dir_all(out_dir).expect("create artifacts dir");
        fs::write(
            out_dir.join("m4_result.json"),
            serde_json::to_string_pretty(&result).expect("pretty json"),
        )
        .expect("write m4_result.json");
    }

    assert!(
        batch_speedup >= 2.0,
        "M4 kill criterion triggered: batch_speedup_x={batch_speedup:.2} < 2.0"
    );
}
