// SPDX-License-Identifier: Apache-2.0
//! Phase 4 Integration Verification Gates for `soma-runtime`.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Instant;

use safetensors::tensor::TensorView;
use safetensors::Dtype;
use soma_core::bundle::hash_bytes;
use soma_core::lineage::{compute_merkle_root, content_hash_v1, validate_lineage};
use soma_core::value::{parse_json, Value as CoreValue};
use soma_runtime::clamp::{EgmOrganDispatcher, HandbookClamper};
use soma_runtime::critic::{
    BestOfAutoRouter, FailureMode, LiveResidualTap, ResidualStreamTap, WorldModelCritic,
};
use soma_runtime::pager::CraftPager;
use soma_runtime::plasticity::{
    append_surprise_replay, RelationalGraph, SurpriseEvent, TitansFastWeightCortex,
};
use tempfile::TempDir;

#[cfg(feature = "http")]
use std::collections::HashMap;
#[cfg(feature = "http")]
use std::io::{BufRead, BufReader, Read, Write};
#[cfg(feature = "http")]
use std::net::TcpStream;
#[cfg(feature = "http")]
use std::sync::Mutex;
#[cfg(feature = "http")]
use std::time::Duration;

#[cfg(feature = "http")]
use serde_json::{json, Value as JsonValue};
#[cfg(feature = "http")]
use soma_runtime::server::{GenerateFn, MessageBlock, SomaRuntimeServer, TraceRecord};

fn write_atomic(path: &Path, content: &str) {
    let tmp = path.with_extension("toml.tmp");
    fs::write(&tmp, content).expect("write temp file");
    fs::rename(&tmp, path).expect("atomic rename");
}

fn write_epoch_toml(root: &Path, epoch_num: usize, craft_name: &str, spine_hash: &str) {
    let epochs_dir = root.join("epochs");
    fs::create_dir_all(&epochs_dir).expect("create epochs dir");
    let craft_dir = root.join("crafts").join(format!("{craft_name}.craft"));
    fs::create_dir_all(&craft_dir).expect("create craft dir");

    let body = format!(
        "schema = \"soma.epoch/0.1\"\nepoch = {epoch_num}\n\n[spine]\nmodel_id = \"soma/test-spine\"\nhash = \"{spine_hash}\"\n\n[[crafts]]\nname = \"{craft_name}\"\nversion = \"0.1.{epoch_num}\"\nhash = \"blake3:{epoch_num:064x}\"\n"
    );
    let path = epochs_dir.join(format!("epoch_{epoch_num:04}.toml"));
    fs::write(path, body).expect("write epoch toml");
}

fn write_manifest(root: &Path, epoch_num: usize) {
    let body = format!(
        "schema = \"soma.manifest/0.1\"\nbundle = \"gate-test\"\nactive_epoch = {epoch_num}\n"
    );
    write_atomic(&root.join("manifest.toml"), &body);
}

#[test]
fn gate_v1_golden_lineage_parity() {
    let golden_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../packages/soma-contract/vectors/v1_golden.json");
    let raw = fs::read_to_string(&golden_path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", golden_path.display()));
    let golden = parse_json(&raw)
        .unwrap_or_else(|e| panic!("failed to parse {}: {e}", golden_path.display()));

    let valid = golden
        .get("valid")
        .expect("v1_golden.json missing 'valid' object");

    for kind in ["world_model", "epigenetics", "rsi_ledger", "lineage"] {
        let entry = valid
            .get(kind)
            .unwrap_or_else(|| panic!("missing valid.{kind}"));
        let doc = entry.get("doc").expect("missing doc");
        let expected_canonical = entry
            .get("canonical_json")
            .and_then(CoreValue::str)
            .expect("missing canonical_json");
        let expected_hash = entry
            .get("content_hash")
            .and_then(CoreValue::str)
            .expect("missing content_hash");

        let actual_canonical = doc.canonical().expect("canonical RFC 8785 serialization");
        assert_eq!(
            actual_canonical, expected_canonical,
            "RFC 8785 canonical JSON mismatch for {kind}"
        );

        let actual_hash = content_hash_v1(doc).expect("content_hash_v1");
        assert_eq!(
            actual_hash, expected_hash,
            "BLAKE3 content_hash mismatch for {kind}"
        );
    }

    let lineage_entry = valid.get("lineage").expect("missing valid.lineage");
    let lineage_doc = lineage_entry.get("doc").expect("missing lineage doc");
    let expected_merkle = lineage_entry
        .get("merkle_root")
        .and_then(CoreValue::str)
        .expect("missing expected merkle_root");

    validate_lineage(lineage_doc).expect("valid lineage vector must validate");
    let actual_merkle = compute_merkle_root(lineage_doc).expect("compute_merkle_root");
    assert_eq!(actual_merkle, expected_merkle);

    let epochs = lineage_doc
        .get("epochs")
        .and_then(CoreValue::arr)
        .expect("epochs array");
    assert_eq!(epochs.len(), 3);
    assert_eq!(epochs[1].get("parent").and_then(CoreValue::int), Some(0));
    assert_eq!(
        epochs[1].get("parent_hash").and_then(CoreValue::str),
        epochs[0].get("hash").and_then(CoreValue::str)
    );
    assert_eq!(epochs[2].get("parent").and_then(CoreValue::int), Some(1));
    assert_eq!(
        epochs[2].get("parent_hash").and_then(CoreValue::str),
        epochs[1].get("hash").and_then(CoreValue::str)
    );

    let invalid = golden
        .get("invalid")
        .and_then(CoreValue::arr)
        .expect("missing invalid array");
    let mut rejected = Vec::new();
    for item in invalid {
        if item.get("kind").and_then(CoreValue::str) != Some("lineage") {
            continue;
        }
        let name = item.get("name").and_then(CoreValue::str).unwrap_or("");
        let doc = item.get("doc").expect("invalid entry missing doc");
        assert!(
            validate_lineage(doc).is_err(),
            "expected invalid lineage vector '{name}' to be rejected"
        );
        rejected.push(name);
    }

    for expected in [
        "lineage_broken_parent_hash",
        "lineage_cycle",
        "lineage_craft_cycle",
        "lineage_merkle_root_mismatch",
    ] {
        assert!(
            rejected.contains(&expected),
            "expected invalid vector '{expected}' missing from v1_golden.json"
        );
    }
}

#[test]
fn gate_concurrent_sub_ms_epoch_flip() {
    let dir = TempDir::new().expect("tempdir");
    let root = dir.path();

    for i in 0..=10 {
        let spine = format!("blake3:{i:064x}");
        write_epoch_toml(root, i, &format!("craft_{i}"), &spine);
    }
    write_manifest(root, 0);

    let pager = Arc::new(CraftPager::open(root, 8).expect("open pager"));
    let stop = Arc::new(AtomicBool::new(false));
    let total_reads = Arc::new(AtomicU64::new(0));
    let torn_reads = Arc::new(AtomicU64::new(0));

    let mut readers = Vec::with_capacity(4);
    for _ in 0..4 {
        let p = Arc::clone(&pager);
        let s = Arc::clone(&stop);
        let reads = Arc::clone(&total_reads);
        let torn = Arc::clone(&torn_reads);
        readers.push(thread::spawn(move || {
            while !s.load(Ordering::Relaxed) {
                let state = p.active_epoch();
                reads.fetch_add(1, Ordering::Relaxed);

                let valid_consistency = state
                    .epoch_id
                    .strip_prefix("epoch_")
                    .and_then(|num| num.parse::<usize>().ok())
                    .is_some_and(|idx| {
                        let expected_craft = format!("craft_{idx}");
                        let expected_spine = format!("blake3:{idx:064x}");
                        state.crafts.len() == 1
                            && state.crafts[0].name == expected_craft
                            && state.spine_hash == expected_spine
                    });

                if !valid_consistency {
                    torn.fetch_add(1, Ordering::Relaxed);
                }
            }
        }));
    }

    // Give reader threads a brief head start before flipping epochs.
    thread::sleep(std::time::Duration::from_millis(5));

    let mut flip_latencies_us = Vec::with_capacity(10);
    for i in 1..=10 {
        write_manifest(root, i);
        let t0 = Instant::now();
        let changed = pager.reload_if_changed().expect("reload_if_changed");
        let elapsed_us = t0.elapsed().as_micros();
        assert!(changed, "epoch {i} manifest change must trigger flip");
        assert_eq!(pager.active_epoch().epoch_id, format!("epoch_{i:04}"));
        flip_latencies_us.push(elapsed_us);
    }

    stop.store(true, Ordering::Release);
    for handle in readers {
        handle.join().expect("reader thread joined cleanly");
    }

    assert_eq!(torn_reads.load(Ordering::Acquire), 0, "zero torn reads");
    assert!(
        total_reads.load(Ordering::Acquire) > 100,
        "expected concurrent readers to execute many active_epoch() reads"
    );
    assert_eq!(pager.flip_count(), 10);

    flip_latencies_us.sort_unstable();
    let median_flip_us = flip_latencies_us[flip_latencies_us.len() / 2];
    assert!(
        median_flip_us < 1_000,
        "expected median epoch flip latency < 1000 us (< 1 ms), got {median_flip_us} us (all={flip_latencies_us:?})"
    );

    let t_rb = Instant::now();
    let rolled = pager.rollback_epoch().expect("rollback_epoch");
    let rollback_us = t_rb.elapsed().as_micros();
    assert_eq!(rolled.epoch_id, "epoch_0009");
    assert_eq!(pager.active_epoch().epoch_id, "epoch_0009");
    assert!(
        rollback_us < 100_000,
        "expected persisted rollback latency < 100 ms, got {rollback_us} us"
    );
    // Persisted rollback must survive reload checks and a fresh CraftPager open.
    assert!(!pager.reload_if_changed().expect("post-rollback reload"));
    let reopened = CraftPager::open(root, 8).expect("reopen after rollback");
    assert_eq!(reopened.active_epoch().epoch_id, "epoch_0009");
}

#[cfg(feature = "http")]
struct HttpTestResponse {
    status: u16,
    headers: HashMap<String, String>,
    body: Vec<u8>,
}

#[cfg(feature = "http")]
fn send_http_on_stream(
    reader: &mut BufReader<TcpStream>,
    writer: &mut TcpStream,
    method: &str,
    path: &str,
    body: Option<&str>,
) -> HttpTestResponse {
    send_http_on_stream_with_headers(reader, writer, method, path, &[], body)
}

#[cfg(feature = "http")]
fn send_http_on_stream_with_headers(
    reader: &mut BufReader<TcpStream>,
    writer: &mut TcpStream,
    method: &str,
    path: &str,
    extra_headers: &[(&str, &str)],
    body: Option<&str>,
) -> HttpTestResponse {
    let payload = body.unwrap_or("");
    let mut extra = String::new();
    for (k, v) in extra_headers {
        extra.push_str(&format!("{k}: {v}\r\n"));
    }
    let req = if body.is_some() {
        format!(
            "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: keep-alive\r\n{extra}Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{payload}",
            payload.len()
        )
    } else {
        format!(
            "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: keep-alive\r\n{extra}\r\n"
        )
    };
    writer
        .write_all(req.as_bytes())
        .expect("write HTTP request on persistent stream");
    writer.flush().expect("flush HTTP request");

    let mut status_line = String::new();
    let n = reader
        .read_line(&mut status_line)
        .expect("read HTTP status line");
    assert!(n > 0, "connection dropped unexpectedly before response");

    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or_else(|| panic!("malformed HTTP status line: {status_line:?}"));

    let mut headers = HashMap::new();
    loop {
        let mut line = String::new();
        let read = reader.read_line(&mut line).expect("read header line");
        assert!(read > 0, "unexpected EOF while reading headers");
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }

    let len: usize = headers
        .get("content-length")
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let mut resp_body = vec![0u8; len];
    if len > 0 {
        reader
            .read_exact(&mut resp_body)
            .expect("read response body");
    }

    HttpTestResponse {
        status,
        headers,
        body: resp_body,
    }
}

#[cfg(feature = "http")]
#[test]
fn gate_live_http_hot_reload_without_dropping_connections() {
    let dir = TempDir::new().expect("tempdir");
    let root = dir.path();

    write_epoch_toml(root, 0, "craft_0", &format!("blake3:{:064x}", 0));
    fs::write(
        root.join("crafts/craft_0.craft/router_trigger.vec"),
        "[1.0, 0.0, 0.0, 0.0]",
    )
    .expect("write trigger vec");
    write_manifest(root, 0);

    let pager = Arc::new(CraftPager::open(root, 4).expect("open pager"));
    let clamper = Arc::new(Mutex::new(HandbookClamper::from_rules(
        vec![99],
        vec![(1, 1.5)],
        b"gate-handbook",
    )));
    let tap = Arc::new(Mutex::new(LiveResidualTap::with_dim(12, 32)));
    let graph = Arc::new(Mutex::new(RelationalGraph::new()));
    let router = BestOfAutoRouter::new();
    let gen_fn: GenerateFn = Arc::new(|prompt, idx| {
        format!("deterministic-rust-candidate-{idx} for: {prompt}")
    });

    let server = Arc::new(SomaRuntimeServer::new(
        Arc::clone(&pager),
        clamper,
        tap,
        graph,
        router,
        gen_fn,
    ));
    let handle = server.start("127.0.0.1:0").expect("start HTTP server");

    // Open a single persistent HTTP/1.1 keep-alive connection for the full lifecycle + hot-reload.
    let stream = TcpStream::connect(handle.addr).expect("connect keep-alive stream");
    stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .expect("set read timeout");
    let mut writer = stream.try_clone().expect("clone stream");
    let mut reader = BufReader::new(stream);

    // 1. GET /health
    let health = send_http_on_stream(&mut reader, &mut writer, "GET", "/health", None);
    assert_eq!(health.status, 200);
    let health_json: JsonValue = serde_json::from_slice(&health.body).expect("parse health JSON");
    assert_eq!(health_json["status"], "ok");
    assert_eq!(health_json["epoch"], "epoch_0000");
    assert_eq!(health_json["runtime"], "soma-runtime-rs");

    // 2. GET /v1/models
    let models = send_http_on_stream(&mut reader, &mut writer, "GET", "/v1/models", None);
    assert_eq!(models.status, 200);
    let models_json: JsonValue = serde_json::from_slice(&models.body).expect("parse models JSON");
    assert_eq!(models_json["object"], "list");
    assert_eq!(models_json["data"][0]["epoch_id"], "epoch_0000");
    assert_eq!(models_json["data"][0]["crafts"][0]["name"], "craft_0");

    // 3. GET /v1/soma/state
    let state0 = send_http_on_stream(&mut reader, &mut writer, "GET", "/v1/soma/state", None);
    assert_eq!(state0.status, 200);
    let state0_json: JsonValue = serde_json::from_slice(&state0.body).expect("parse state0 JSON");
    assert_eq!(state0_json["epoch_id"], "epoch_0000");
    assert_eq!(state0_json["flip_count"], 0);

    // 4. POST /v1/chat/completions
    let chat_req = json!({
        "model": "soma-runtime-rs",
        "messages": [{"role": "user", "content": "check rust no_std kernel invariant"}],
        "best_of": "auto"
    })
    .to_string();
    let chat0 = send_http_on_stream(
        &mut reader,
        &mut writer,
        "POST",
        "/v1/chat/completions",
        Some(&chat_req),
    );
    assert_eq!(chat0.status, 200);
    let chat0_json: JsonValue = serde_json::from_slice(&chat0.body).expect("parse chat0 JSON");
    assert!(chat0_json["choices"][0]["message"]["content"]
        .as_str()
        .is_some_and(|s| s.contains("deterministic-rust-candidate-0")));
    assert_eq!(chat0_json["soma_telemetry"]["epoch_id"], "epoch_0000");
    assert!(chat0_json["soma_telemetry"]["budget_used"]
        .as_u64()
        .is_some_and(|b| b >= 1));
    assert!(chat0_json["soma_telemetry"]["pass_prob"].is_number());
    assert!(chat0_json["soma_telemetry"]["epistemic_surprise"].is_number());

    // 5. POST /v1/soma/verdict
    let verdict_req = json!({
        "prompt": "check rust no_std kernel invariant",
        "passed": false,
        "failure_mode": "compile_error",
        "surprise": 0.85
    })
    .to_string();
    let verdict = send_http_on_stream(
        &mut reader,
        &mut writer,
        "POST",
        "/v1/soma/verdict",
        Some(&verdict_req),
    );
    assert_eq!(verdict.status, 200);
    let verdict_json: JsonValue =
        serde_json::from_slice(&verdict.body).expect("parse verdict JSON");
    assert_eq!(verdict_json["recorded"], true);
    assert_eq!(verdict_json["titans_updated"], true);

    let replay_file = root.join("plasticity").join("surprise_replay.jsonl");
    assert!(replay_file.is_file(), "surprise_replay.jsonl must exist");
    let replay_contents = fs::read_to_string(&replay_file).expect("read surprise_replay.jsonl");
    assert!(replay_contents.contains("compile_error") || replay_contents.contains("CompileError"));

    // 6. GET /v1/soma/events (SSE)
    let mut sse_stream = TcpStream::connect(handle.addr).expect("connect SSE stream");
    sse_stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .expect("set SSE timeout");
    sse_stream
        .write_all(b"GET /v1/soma/events?max_events=2 HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
        .expect("write SSE request");
    sse_stream.flush().expect("flush SSE request");
    let mut sse_raw = String::new();
    sse_stream
        .read_to_string(&mut sse_raw)
        .expect("read SSE frames");
    assert!(sse_raw.contains("HTTP/1.1 200 OK"));
    assert!(sse_raw.to_ascii_lowercase().contains("content-type: text/event-stream"));
    assert!(sse_raw.contains("event: chat_completion"));
    assert!(sse_raw.contains("event: verdict"));
    assert!(sse_raw.contains("id: "));
    assert!(sse_raw.contains("data: "));

    // 7. Simulate offline `soma sleep` writing epoch_0001.toml + atomic manifest.toml rename.
    write_epoch_toml(root, 1, "craft_1", &format!("blake3:{:064x}", 1));
    write_manifest(root, 1);

    // 8. On the EXACT SAME persistent keep-alive TcpStream (zero dropped connections!),
    //    assert GET /v1/soma/state and POST /v1/chat/completions immediately reflect epoch_0001.
    let state1 = send_http_on_stream(&mut reader, &mut writer, "GET", "/v1/soma/state", None);
    assert_eq!(state1.status, 200);
    assert_eq!(
        state1
            .headers
            .get("connection")
            .map(String::as_str)
            .unwrap_or(""),
        "keep-alive"
    );
    let state1_json: JsonValue = serde_json::from_slice(&state1.body).expect("parse state1 JSON");
    assert_eq!(state1_json["epoch_id"], "epoch_0001");
    assert!(state1_json["flip_count"].as_u64().unwrap_or(0) >= 1);
    assert!(state1_json["titans_updates"].as_u64().unwrap_or(0) >= 1);
    assert!(state1_json["critic_seen"].as_u64().unwrap_or(0) >= 1);
    assert!(state1_json["tension_energy"].as_f64().unwrap_or(0.0) > 0.0);

    let chat1 = send_http_on_stream(
        &mut reader,
        &mut writer,
        "POST",
        "/v1/chat/completions",
        Some(&chat_req),
    );
    assert_eq!(chat1.status, 200);
    let chat1_json: JsonValue = serde_json::from_slice(&chat1.body).expect("parse chat1 JSON");
    assert_eq!(chat1_json["soma_telemetry"]["epoch_id"], "epoch_0001");

    handle.stop();
}

#[cfg(feature = "http")]
#[test]
fn gate_mmsp_interleaved_thinking_and_trace_id() {
    let dir = TempDir::new().expect("tempdir");
    let root = dir.path();

    write_epoch_toml(root, 0, "craft_mmsp", &format!("blake3:{:064x}", 7));
    write_manifest(root, 0);

    let pager = Arc::new(CraftPager::open(root, 4).expect("open pager"));
    let clamper = Arc::new(Mutex::new(HandbookClamper::from_rules(
        vec![],
        vec![],
        b"mmsp-handbook",
    )));
    let tap = Arc::new(Mutex::new(LiveResidualTap::with_dim(8, 32)));
    let graph = Arc::new(Mutex::new(RelationalGraph::new()));
    let router = BestOfAutoRouter::new();
    let gen_fn: GenerateFn =
        Arc::new(|_prompt, _idx| "<|think|>checking invariants</|think|>final answer".to_string());

    let server = Arc::new(SomaRuntimeServer::new(
        pager, clamper, tap, graph, router, gen_fn,
    ));
    let handle = server.start("127.0.0.1:0").expect("start HTTP server");

    let stream = TcpStream::connect(handle.addr).expect("connect stream");
    stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .expect("set read timeout");
    let mut writer = stream.try_clone().expect("clone stream");
    let mut reader = BufReader::new(stream);

    let chat_req = json!({
        "model": "soma-runtime-rs",
        "messages": [{"role": "user", "content": "prove invariance"}],
        "best_of": 1
    })
    .to_string();

    let resp = send_http_on_stream_with_headers(
        &mut reader,
        &mut writer,
        "POST",
        "/v1/chat/completions",
        &[("X-Trace-Id", "trace-mmsp-42")],
        Some(&chat_req),
    );
    assert_eq!(resp.status, 200);
    assert_eq!(
        resp.headers.get("x-trace-id").map(String::as_str),
        Some("trace-mmsp-42")
    );

    let resp_json: JsonValue = serde_json::from_slice(&resp.body).expect("parse chat JSON");
    let msg = &resp_json["choices"][0]["message"];
    assert_eq!(msg["content"], "final answer");
    assert_eq!(msg["trace_id"], "trace-mmsp-42");

    let blocks: Vec<MessageBlock> =
        serde_json::from_value(msg["content_blocks"].clone()).expect("parse content_blocks");
    assert_eq!(
        blocks,
        vec![
            MessageBlock::Thinking {
                thinking: "checking invariants".to_string(),
                signature: None,
            },
            MessageBlock::Text {
                text: "final answer".to_string(),
            },
        ]
    );

    // Verify /v1/soma/events includes trace-mmsp-42 in the emitted RuntimeEvent payload.
    let mut sse_stream = TcpStream::connect(handle.addr).expect("connect SSE stream");
    sse_stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .expect("set SSE timeout");
    sse_stream
        .write_all(b"GET /v1/soma/events?max_events=1 HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
        .expect("write SSE request");
    sse_stream.flush().expect("flush SSE request");
    let mut sse_raw = String::new();
    sse_stream
        .read_to_string(&mut sse_raw)
        .expect("read SSE response");
    assert!(sse_raw.contains("event: chat_completion"));
    assert!(sse_raw.contains("trace-mmsp-42"));

    // Verify <bundle_root>/experience/traces.jsonl recorded the compact MMSP trace.
    let traces_path = root.join("experience").join("traces.jsonl");
    assert!(traces_path.is_file(), "experience/traces.jsonl must exist");
    let traces_raw = fs::read_to_string(&traces_path).expect("read traces.jsonl");
    let lines: Vec<&str> = traces_raw.lines().collect();
    assert_eq!(lines.len(), 1);
    let recorded: TraceRecord = serde_json::from_str(lines[0]).expect("parse TraceRecord");
    assert_eq!(recorded.trace_id, "trace-mmsp-42");
    assert_eq!(recorded.epoch_id, "epoch_0000");
    assert_eq!(recorded.prompt_hash, hash_bytes(b"prove invariance"));
    assert_eq!(recorded.blocks, blocks);
    assert!(recorded.budget_used >= 1);

    // Verify POST /v1/soma/verdict propagates trace_id from JSON body and auto-generation on absence.
    let verdict_req = json!({
        "prompt": "prove invariance",
        "passed": true,
        "trace_id": "trace-verdict-99"
    })
    .to_string();
    let verdict_resp = send_http_on_stream(
        &mut reader,
        &mut writer,
        "POST",
        "/v1/soma/verdict",
        Some(&verdict_req),
    );
    assert_eq!(verdict_resp.status, 200);
    assert_eq!(
        verdict_resp.headers.get("x-trace-id").map(String::as_str),
        Some("trace-verdict-99")
    );
    let verdict_json: JsonValue =
        serde_json::from_slice(&verdict_resp.body).expect("parse verdict JSON");
    assert_eq!(verdict_json["trace_id"], "trace-verdict-99");

    let auto_resp = send_http_on_stream(
        &mut reader,
        &mut writer,
        "POST",
        "/v1/chat/completions",
        Some(&chat_req),
    );
    assert_eq!(auto_resp.status, 200);
    let auto_tid = auto_resp
        .headers
        .get("x-trace-id")
        .expect("auto-generated X-Trace-Id header");
    assert!(
        auto_tid.starts_with("trace_epoch_0000_"),
        "expected generated trace_<epoch>_<seq>, got {auto_tid}"
    );

    handle.stop();
}

#[test]
fn gate_four_tier_clamp_plasticity_critic_loop() {
    let dir = TempDir::new().expect("tempdir");
    let root = dir.path();

    write_epoch_toml(root, 0, "rust_craft", &format!("blake3:{:064x}", 10));
    fs::write(
        root.join("crafts/rust_craft.craft/router_trigger.vec"),
        "[1.0, 0.0, 0.0, 0.0]",
    )
    .expect("write trigger vec");
    let adapter_path = root.join("crafts/rust_craft.craft/adapters/lora.safetensors");
    fs::create_dir_all(adapter_path.parent().expect("adapter parent")).expect("mkdir adapters");
    let weights = [0.25_f32, -0.5, 0.75, 1.0];
    let mut raw_bytes = Vec::with_capacity(weights.len() * 4);
    for w in weights {
        raw_bytes.extend_from_slice(&w.to_le_bytes());
    }
    let view = TensorView::new(Dtype::F32, vec![weights.len()], &raw_bytes).expect("tensor view");
    let st_bytes = safetensors::serialize([("lora_up", view)], &None).expect("serialize");
    fs::write(&adapter_path, st_bytes).expect("write safetensors");
    write_manifest(root, 0);

    // Tier 4: Pager cosine routing + zero-copy mmap adapter load
    let pager = CraftPager::open(root, 4).expect("open pager");
    let picks = pager.route_prompt(&[0.9, 0.1, 0.0, 0.0], 1);
    assert_eq!(picks.len(), 1);
    assert_eq!(picks[0].0.name, "rust_craft");
    let mapped = pager
        .load_adapter(&picks[0].0.craft_hash, &adapter_path)
        .expect("mmap adapter");
    assert_eq!(mapped.tensor_names, vec!["lora_up".to_string()]);

    // Tier 2: Hard -inf clamp barrier + 16 KB EGM organ boost
    let mut organ = EgmOrganDispatcher::default();
    let mut key_vec = vec![0.0_f32; 4096];
    key_vec[0] = 1.0;
    organ.bind_fact("nostd_panic_handler", &key_vec, vec![2, 5]);
    let mut clamper = HandbookClamper::from_rules(vec![5], vec![(5, 100.0)], b"handbook");
    let mut logits = vec![1.0_f32; 8];
    clamper.apply_logits(&mut logits);
    let applied = clamper.apply_organ_boosts(&mut logits, &organ, &key_vec, 0.9, 4.0);
    assert_eq!(applied, 1);
    assert_eq!(logits[5], f32::NEG_INFINITY);
    assert!((logits[2] - 5.0).abs() < 1e-4);

    // Tier 3 & Tier 1: Titans fast weights + RelationalGraph + WorldModelCritic + BestOfAutoRouter
    let dim = 4;
    let cortex = TitansFastWeightCortex::new(dim);
    let mut critic = WorldModelCritic::new(dim);
    let h_good = [1.0, 0.0, 0.0, 0.0];
    let h_bad = [0.0, 1.0, 0.0, 0.0];
    for _ in 0..30 {
        critic.observe_outcome(&h_good, true, FailureMode::Clean, 0.3);
        critic.observe_outcome(&h_bad, false, FailureMode::CompileError, 0.3);
    }

    let mut tap = LiveResidualTap::new(8, cortex, critic);
    let router = BestOfAutoRouter::new();
    let sig_good = tap.on_hidden_state(&h_good);
    let sig_bad = tap.on_hidden_state(&h_bad);
    assert_eq!(router.decide_budget(&sig_good.prediction), 1);
    assert_eq!(router.decide_budget(&sig_bad.prediction), 4);

    assert!(tap
        .cortex
        .update_from_surprise(&h_bad, &[1.0, -1.0, 0.0, 0.0], 0.9));
    let mut graph = RelationalGraph::new();
    let ph = hash_bytes(b"gate_prompt");
    graph.add_node(ph.clone(), "hypothesis", "missing_panic_handler");
    graph.add_edge(ph.clone(), "inv_nostd", "violates", 0.9);
    assert!(graph.tension_energy() > 1.0);
    graph.resolve_node(&ph);

    let replay_path = root.join("plasticity").join("surprise_replay.jsonl");
    append_surprise_replay(
        &replay_path,
        &SurpriseEvent {
            timestamp_ms: 1_700_000_000_000,
            prompt_hash: ph,
            surprise: 0.9,
            tension: graph.tension_energy(),
            summary: "resolved hypothesis".to_string(),
        },
    )
    .expect("append surprise replay");
    assert!(replay_path.is_file());
}
