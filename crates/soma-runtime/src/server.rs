// SPDX-License-Identifier: Apache-2.0
//! Zero-dependency multithreaded HTTP/1.1 + SSE server for the Soma online runtime.
//!
//! Powered purely by `std::net::{TcpListener, TcpStream}` and `std::thread` so the
//! live inference loop runs in deterministic Rust with zero Python GIL overhead.

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{anyhow, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value as JsonValue};
use soma_core::blake3;
use soma_core::bundle::hash_bytes;

use crate::clamp::HandbookClamper;
use crate::critic::{BestOfAutoRouter, FailureMode, LiveResidualTap, ResidualStreamTap};
use crate::organism_engine::{OrganismEngine, OrganismRequest};
use crate::pager::CraftPager;
use crate::plasticity::{append_surprise_replay, RelationalGraph, SurpriseEvent};

const MAX_BODY_BYTES: usize = 16 * 1024 * 1024;
const MAX_EVENT_HISTORY: usize = 512;
const DEFAULT_EMBED_DIM: usize = 64;
const KEEP_ALIVE_IDLE_TIMEOUT: Duration = Duration::from_secs(60);
const SOCKET_POLL_TIMEOUT: Duration = Duration::from_millis(200);
const SSE_HEARTBEAT_INTERVAL: Duration = Duration::from_secs(15);
const MAX_REQUEST_LINE_BYTES: usize = 8 * 1024;
const MAX_HEADER_LINE_BYTES: usize = 8 * 1024;
const MAX_HEADER_BYTES: usize = 64 * 1024;
const MAX_HEADER_COUNT: usize = 128;
const HTTP_REQUEST_READ_TIMEOUT: Duration = Duration::from_secs(5);
const REQUEST_READ_POLL_TIMEOUT: Duration = Duration::from_millis(250);
const MAX_CONCURRENT_CONNECTIONS: usize = 64;
const MAX_TRACE_ID_BYTES: usize = 128;
const MAX_BATCH_REQUESTS: usize = 64;
const MAX_PREFIX_TOKENS: usize = 4096;
const MAX_LOBE_IDS_PER_REQUEST: usize = 16;
const MAX_QUERY_KEYS_PER_REQUEST: usize = 64;
const MAX_PROMPT_BYTES: usize = 256 * 1024;
const MAX_IDENTIFIER_BYTES: usize = 256;
const MAX_VERDICT_LR: f32 = 1.0;

/// Pluggable local inference callback invoked during candidate generation.
pub type GenerateFn = Arc<dyn Fn(&str, usize) -> String + Send + Sync>;

/// Full request passed to a fallible upstream backend (preserves multi-turn
/// `messages`, caller `temperature`/`max_tokens`, and routed craft hashes).
#[derive(Debug, Clone)]
pub struct ProxyChatRequest {
    pub messages: Vec<JsonValue>,
    pub craft_hashes: Vec<String>,
    pub candidate_idx: usize,
    pub temperature: Option<f64>,
    pub max_tokens: Option<u32>,
}

/// Fallible inference callback returning `Err(msg)` when an upstream backend fails
/// (mapped to HTTP `502 Bad Gateway` instead of returning fake HTTP `200` text).
pub type GenerateResultFn = Arc<dyn Fn(&ProxyChatRequest) -> Result<String> + Send + Sync>;

/// Result of a batched `n=K` upstream generation call.
#[derive(Debug, Clone)]
pub struct BatchGenerationResult {
    pub candidates: Vec<String>,
    pub prefix_shared: bool,
    pub upstream_requests: usize,
}

/// Fallible batched generation callback enabling single-prefill `n=K` upstream calls.
pub type GenerateBatchFn =
    Arc<dyn Fn(&ProxyChatRequest, usize) -> Result<BatchGenerationResult> + Send + Sync>;

/// Fallible raw byte-level SSE streaming callback invoked when `stream: true` is requested.
/// Calls `on_start` strictly once upstream commits HTTP 2xx, then `on_chunk` for each raw slice.
pub type StreamResultFn = Arc<
    dyn Fn(
            &ProxyChatRequest,
            &mut dyn FnMut() -> std::io::Result<()>,
            &mut dyn FnMut(&[u8]) -> std::io::Result<()>,
        ) -> Result<()>
        + Send
        + Sync,
>;

/// Structured MMSP-compatible content block for interleaved reasoning and tool use.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum MessageBlock {
    Thinking {
        thinking: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        signature: Option<String>,
    },
    Text {
        text: String,
    },
    ToolCall {
        id: String,
        name: String,
        input: serde_json::Value,
    },
    ToolResult {
        tool_call_id: String,
        content: String,
        is_error: bool,
    },
}

/// Compact JSONL trace record appended to `<bundle_root>/experience/traces.jsonl`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TraceRecord {
    pub trace_id: String,
    pub epoch_id: String,
    pub prompt_hash: String,
    pub blocks: Vec<MessageBlock>,
    pub budget_used: usize,
    pub pass_prob: f32,
    pub epistemic_surprise: f32,
}

/// Parse `<|think|>...</|think|>` and `<think>...</think>` spans into interleaved
/// [`MessageBlock::Thinking`] and [`MessageBlock::Text`] blocks without dropping text
/// when tags are absent or unclosed.
pub fn parse_interleaved_blocks(raw: &str) -> Vec<MessageBlock> {
    const OPEN_TAGS: [(&str, &str); 2] = [("<|think|>", "</|think|>"), ("<think>", "</think>")];

    let mut blocks: Vec<MessageBlock> = Vec::new();
    let mut cursor = 0usize;

    while cursor < raw.len() {
        let rest = &raw[cursor..];
        let next_open = OPEN_TAGS
            .iter()
            .filter_map(|&(open, close)| rest.find(open).map(|pos| (pos, open, close)))
            .min_by_key(|&(pos, _, _)| pos);

        match next_open {
            None => {
                push_text_block(&mut blocks, rest);
                break;
            }
            Some((rel_pos, open_tag, close_tag)) => {
                let open_start = cursor + rel_pos;
                let open_end = open_start + open_tag.len();
                if let Some(close_rel) = raw[open_end..].find(close_tag) {
                    if open_start > cursor {
                        push_text_block(&mut blocks, &raw[cursor..open_start]);
                    }
                    let thinking = &raw[open_end..open_end + close_rel];
                    blocks.push(MessageBlock::Thinking {
                        thinking: thinking.to_string(),
                        signature: None,
                    });
                    cursor = open_end + close_rel + close_tag.len();
                } else {
                    // Unclosed opening tag: preserve literal text and continue scanning.
                    push_text_block(&mut blocks, &raw[cursor..open_end]);
                    cursor = open_end;
                }
            }
        }
    }

    blocks
}

fn push_text_block(blocks: &mut Vec<MessageBlock>, segment: &str) {
    if segment.is_empty() {
        return;
    }
    if let Some(MessageBlock::Text { text }) = blocks.last_mut() {
        text.push_str(segment);
    } else {
        blocks.push(MessageBlock::Text {
            text: segment.to_string(),
        });
    }
}

fn visible_text_from_blocks(blocks: &[MessageBlock]) -> String {
    let mut out = String::new();
    for block in blocks {
        if let MessageBlock::Text { text } = block {
            out.push_str(text);
        }
    }
    out
}

/// Structured telemetry frame emitted onto the `/v1/soma/events` SSE stream.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RuntimeEvent {
    pub seq: u64,
    pub event_type: String,
    pub payload: JsonValue,
}

/// Handle returned by [`SomaRuntimeServer::start`] for address discovery and graceful shutdown.
pub struct ServerHandle {
    pub addr: SocketAddr,
    shutdown: Arc<AtomicBool>,
    accept_thread: Mutex<Option<thread::JoinHandle<()>>>,
    server: Arc<SomaRuntimeServer>,
}

impl ServerHandle {
    /// Signal the server loop to stop, wake the listener, wait for the accept thread,
    /// and join every tracked connection/SSE worker so shutdown is bounded.
    pub fn stop(&self) {
        self.shutdown.store(true, Ordering::SeqCst);
        let wake_addr = if self.addr.ip().is_unspecified() {
            if self.addr.is_ipv4() {
                SocketAddr::from(([127, 0, 0, 1], self.addr.port()))
            } else {
                SocketAddr::from(([0, 0, 0, 0, 0, 0, 0, 1], self.addr.port()))
            }
        } else {
            self.addr
        };
        let _ = TcpStream::connect_timeout(&wake_addr, Duration::from_millis(200));
        if let Some(handle) = self
            .accept_thread
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .take()
        {
            let _ = handle.join();
        }
        let handles: Vec<thread::JoinHandle<()>> = {
            let mut guard = self
                .server
                .connection_handles
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            guard.drain(..).collect()
        };
        for handle in handles {
            let _ = handle.join();
        }
    }
}

impl Drop for ServerHandle {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Zero-dependency multithreaded HTTP/1.1 + SSE server hosting all 4 Soma runtime tiers
/// plus the unified Megawave XXIX [`OrganismEngine`].
pub struct SomaRuntimeServer {
    pub pager: Arc<CraftPager>,
    pub clamper: Arc<Mutex<HandbookClamper>>,
    pub tap: Arc<Mutex<LiveResidualTap>>,
    pub graph: Arc<Mutex<RelationalGraph>>,
    pub router: BestOfAutoRouter,
    pub organism: Arc<Mutex<OrganismEngine>>,
    pub events: Arc<Mutex<Vec<RuntimeEvent>>>,
    pub generate_fn: GenerateFn,
    pub generate_result_fn: Option<GenerateResultFn>,
    pub generate_batch_fn: Option<GenerateBatchFn>,
    pub stream_result_fn: Option<StreamResultFn>,
    pub shutdown: Arc<AtomicBool>,
    auth_token: Option<String>,
    cors_allow_origin: Option<String>,
    active_connections: Arc<AtomicUsize>,
    connection_handles: Mutex<Vec<thread::JoinHandle<()>>>,
    next_seq: AtomicU64,
    trace_write_lock: Mutex<()>,
}

struct ActiveConnectionGuard(Arc<AtomicUsize>);

impl Drop for ActiveConnectionGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

impl SomaRuntimeServer {
    /// Construct a new [`SomaRuntimeServer`] wiring all four runtime tiers
    /// and a default [`OrganismEngine`].
    pub fn new(
        pager: Arc<CraftPager>,
        clamper: Arc<Mutex<HandbookClamper>>,
        tap: Arc<Mutex<LiveResidualTap>>,
        graph: Arc<Mutex<RelationalGraph>>,
        router: BestOfAutoRouter,
        generate_fn: GenerateFn,
    ) -> Self {
        let env_auth_token = env_token(&[
            "SOMA_RUNTIME_AUTH_TOKEN",
            "SOMA_AUTH_TOKEN",
            "SOMA_BEARER_TOKEN",
            "SOMA_SERVER_TOKEN",
        ]);
        let env_cors_origin = env_token(&["SOMA_RUNTIME_CORS_ORIGIN", "SOMA_CORS_ORIGIN"])
            .filter(|origin| origin.as_str() != "*");
        Self {
            pager,
            clamper,
            tap,
            graph,
            router,
            organism: Arc::new(Mutex::new(OrganismEngine::default())),
            events: Arc::new(Mutex::new(Vec::new())),
            generate_fn,
            generate_result_fn: None,
            generate_batch_fn: None,
            stream_result_fn: None,
            shutdown: Arc::new(AtomicBool::new(false)),
            auth_token: env_auth_token,
            cors_allow_origin: env_cors_origin,
            active_connections: Arc::new(AtomicUsize::new(0)),
            connection_handles: Mutex::new(Vec::new()),
            next_seq: AtomicU64::new(1),
            trace_write_lock: Mutex::new(()),
        }
    }

    /// Replace the server's [`OrganismEngine`] instance before starting.
    pub fn with_organism_engine(mut self, organism: Arc<Mutex<OrganismEngine>>) -> Self {
        self.organism = organism;
        self
    }

    /// Alias for [`SomaRuntimeServer::with_auth_token`].
    pub fn with_bearer_token(self, token: impl Into<String>) -> Self {
        self.with_auth_token(token)
    }

    /// Require `Authorization: Bearer <token>` on every non-health HTTP/SSE route.
    pub fn with_auth_token(mut self, token: impl Into<String>) -> Self {
        let token = token.into();
        self.auth_token = if token.is_empty() { None } else { Some(token) };
        self
    }

    /// Alias for [`SomaRuntimeServer::with_cors_allow_origin`].
    pub fn with_cors_origin(self, origin: impl Into<String>) -> Self {
        self.with_cors_allow_origin(origin)
    }

    /// Restrict browser CORS to a single allowlisted origin instead of wildcard `*`.
    pub fn with_cors_allow_origin(mut self, origin: impl Into<String>) -> Self {
        let origin = origin.into();
        let trimmed = origin.trim().to_string();
        self.cors_allow_origin = if trimmed.is_empty() || trimmed == "*" {
            None
        } else {
            Some(trimmed)
        };
        self
    }

    /// Attach a fallible upstream generation callback (errors return HTTP `502`).
    pub fn with_fallible_generator(mut self, gen: GenerateResultFn) -> Self {
        self.generate_result_fn = Some(gen);
        self
    }

    /// Attach a batched `n=K` upstream generation callback for single-prefill sharing.
    pub fn with_batch_generator(mut self, gen: GenerateBatchFn) -> Self {
        self.generate_batch_fn = Some(gen);
        self
    }

    /// Attach a raw byte-level SSE streaming callback for `stream: true` passthrough.
    pub fn with_streaming_generator(mut self, gen: StreamResultFn) -> Self {
        self.stream_result_fn = Some(gen);
        self
    }

    /// Bind `bind_addr`, spawn the background accept loop, and return a [`ServerHandle`].
    pub fn start(self: Arc<Self>, bind_addr: &str) -> Result<ServerHandle> {
        self.shutdown.store(false, Ordering::SeqCst);
        let listener = TcpListener::bind(bind_addr)
            .with_context(|| format!("failed to bind SomaRuntimeServer on {bind_addr}"))?;
        let addr = listener
            .local_addr()
            .context("failed to inspect bound local address")?;

        let server_for_handle = Arc::clone(&self);
        let srv = Arc::clone(&self);
        let shutdown = Arc::clone(&self.shutdown);
        let accept_thread = thread::Builder::new()
            .name("soma-runtime-http-accept".to_string())
            .spawn(move || srv.accept_loop(listener))
            .context("failed to spawn HTTP accept thread")?;

        Ok(ServerHandle {
            addr,
            shutdown,
            accept_thread: Mutex::new(Some(accept_thread)),
            server: server_for_handle,
        })
    }

    fn try_acquire_connection_slot(&self) -> bool {
        let mut current = self.active_connections.load(Ordering::Relaxed);
        loop {
            if current >= MAX_CONCURRENT_CONNECTIONS {
                return false;
            }
            match self.active_connections.compare_exchange_weak(
                current,
                current + 1,
                Ordering::SeqCst,
                Ordering::Relaxed,
            ) {
                Ok(_) => return true,
                Err(actual) => current = actual,
            }
        }
    }

    fn accept_loop(self: Arc<Self>, listener: TcpListener) {
        while !self.shutdown.load(Ordering::SeqCst) {
            match listener.accept() {
                Ok((mut stream, _peer)) => {
                    if self.shutdown.load(Ordering::SeqCst) {
                        break;
                    }
                    if !self.try_acquire_connection_slot() {
                        let payload = json!({
                            "error": {
                                "message": "too many concurrent connections",
                                "type": "overloaded_error"
                            }
                        });
                        let cors = self.cors_headers();
                        let _ = write_json_response(
                            &mut stream,
                            503,
                            "Service Unavailable",
                            &payload,
                            &[],
                            true,
                            &cors,
                        );
                        continue;
                    }
                    let srv = Arc::clone(&self);
                    let slot_counter = Arc::clone(&self.active_connections);
                    let spawn_result = thread::Builder::new()
                        .name("soma-runtime-http-conn".to_string())
                        .spawn(move || {
                            let _slot = ActiveConnectionGuard(slot_counter);
                            srv.handle_connection(stream);
                        });
                    match spawn_result {
                        Ok(handle) => {
                            let mut handles = self
                                .connection_handles
                                .lock()
                                .unwrap_or_else(|p| p.into_inner());
                            handles.retain(|h| !h.is_finished());
                            handles.push(handle);
                        }
                        Err(_) => {
                            self.active_connections.fetch_sub(1, Ordering::SeqCst);
                        }
                    }
                }
                Err(err) => {
                    if self.shutdown.load(Ordering::SeqCst) {
                        break;
                    }
                    if err.kind() == std::io::ErrorKind::Interrupted {
                        continue;
                    }
                    thread::sleep(Duration::from_millis(5));
                }
            }
        }
    }

    fn cors_headers(&self) -> String {
        match self.cors_allow_origin.as_deref() {
            Some(origin) => {
                let clean: String = origin
                    .chars()
                    .filter(|&c| c != '\r' && c != '\n')
                    .collect();
                let clean = clean.trim();
                if clean.is_empty() || clean == "*" {
                    String::new()
                } else {
                    format!(
                        "Access-Control-Allow-Origin: {clean}\r\nVary: Origin\r\nAccess-Control-Allow-Headers: Content-Type, Authorization, X-Trace-Id\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                    )
                }
            }
            None => String::new(),
        }
    }

    fn is_authorized(&self, headers: &HashMap<String, String>) -> bool {
        let Some(expected) = self.auth_token.as_deref() else {
            return true;
        };
        let Some(raw) = headers.get("authorization") else {
            return false;
        };
        let trimmed = raw.trim();
        let token = trimmed
            .split_once(' ')
            .filter(|(scheme, _)| scheme.eq_ignore_ascii_case("bearer"))
            .map(|(_, token)| token.trim())
            .unwrap_or("");
        !token.is_empty() && constant_time_eq(token.as_bytes(), expected.as_bytes())
    }

    fn handle_connection(self: Arc<Self>, stream: TcpStream) {
        let _ = stream.set_nodelay(true);
        let _ = stream.set_read_timeout(Some(SOCKET_POLL_TIMEOUT));
        let _ = stream.set_write_timeout(Some(Duration::from_secs(10)));
        let mut writer = match stream.try_clone() {
            Ok(s) => s,
            Err(_) => return,
        };
        let mut reader = BufReader::new(stream);
        let mut idle_since = Instant::now();
        let cors = self.cors_headers();

        loop {
            if self.shutdown.load(Ordering::Acquire) {
                break;
            }

            // Peek for the first byte of the next HTTP request without losing buffered bytes on timeout.
            match reader.fill_buf() {
                Ok([]) => break, // Clean EOF from client.
                Ok(_) => {
                    idle_since = Instant::now();
                }
                Err(err)
                    if err.kind() == std::io::ErrorKind::WouldBlock
                        || err.kind() == std::io::ErrorKind::TimedOut =>
                {
                    if idle_since.elapsed() >= KEEP_ALIVE_IDLE_TIMEOUT {
                        break;
                    }
                    continue;
                }
                Err(_) => break,
            }

            // Use a shorter poll timeout during active request reads so shutdown
            // stays responsive while total request time remains bounded.
            let _ = reader
                .get_ref()
                .set_read_timeout(Some(REQUEST_READ_POLL_TIMEOUT));
            let req_result = read_http_request(&mut reader, &self.shutdown);
            let _ = reader.get_ref().set_read_timeout(Some(SOCKET_POLL_TIMEOUT));
            let req = match req_result {
                Ok(Some(req)) => req,
                Ok(None) => break,
                Err(err) => {
                    let body = json!({
                        "error": {
                            "message": err.to_string(),
                            "type": "invalid_request_error"
                        }
                    });
                    let _ = write_json_response(
                        &mut writer,
                        400,
                        "Bad Request",
                        &body,
                        &[],
                        true,
                        &cors,
                    );
                    break;
                }
            };

            let client_wants_close = req
                .headers
                .get("connection")
                .is_some_and(|v| v.eq_ignore_ascii_case("close"))
                || (req.version == "HTTP/1.0"
                    && !req
                        .headers
                        .get("connection")
                        .is_some_and(|v| v.eq_ignore_ascii_case("keep-alive")));

            if req.method == "OPTIONS" {
                let _ = write_bytes_response(
                    &mut writer,
                    204,
                    "No Content",
                    "text/plain; charset=utf-8",
                    b"",
                    &[],
                    client_wants_close,
                    &cors,
                );
                if client_wants_close {
                    break;
                }
                continue;
            }

            let (path, query_str) = split_target(&req.target);

            // `/health` stays public for load-balancer probes; every stateful,
            // mutating, telemetry, streaming, and SSE route requires bearer auth when configured.
            let is_public_route = req.method == "GET" && path == "/health";
            if !is_public_route && !self.is_authorized(&req.headers) {
                let payload = json!({
                    "error": {
                        "message": "unauthorized: missing or invalid bearer token",
                        "type": "authentication_error"
                    }
                });
                let extra = [("WWW-Authenticate", "Bearer".to_string())];
                let _ = write_json_response(
                    &mut writer,
                    401,
                    "Unauthorized",
                    &payload,
                    &extra,
                    true,
                    &cors,
                );
                break;
            }

            if req.method == "GET" && path == "/v1/soma/events" {
                let query = parse_query(query_str);
                self.handle_sse_events(&mut writer, &query, &req.headers);
                break;
            }

            let close = client_wants_close;
            if req.method == "POST" && path == "/v1/chat/completions" {
                if let Some(stream_fn) = self.stream_result_fn.as_ref() {
                    if request_wants_stream(&req.body) {
                        let should_close = self.handle_chat_completions_stream(
                            &mut writer,
                            &req.headers,
                            &req.body,
                            stream_fn,
                            close,
                            &cors,
                        );
                        if should_close {
                            break;
                        }
                        continue;
                    }
                }
            }

            let outcome = self.dispatch_json_route(&req.method, path, &req.headers, &req.body);
            match outcome {
                Ok(resp) => {
                    if write_json_response(
                        &mut writer,
                        resp.status,
                        resp.reason,
                        &resp.payload,
                        &resp.extra_headers,
                        close,
                        &cors,
                    )
                    .is_err()
                    {
                        break;
                    }
                }
                Err(HttpError::BadRequest(msg)) => {
                    let payload = json!({
                        "error": { "message": msg, "type": "invalid_request_error" }
                    });
                    if write_json_response(
                        &mut writer,
                        400,
                        "Bad Request",
                        &payload,
                        &[],
                        close,
                        &cors,
                    )
                    .is_err()
                    {
                        break;
                    }
                }
                Err(HttpError::NotFound(msg)) => {
                    let payload = json!({
                        "error": { "message": msg, "type": "not_found" }
                    });
                    if write_json_response(
                        &mut writer,
                        404,
                        "Not Found",
                        &payload,
                        &[],
                        close,
                        &cors,
                    )
                    .is_err()
                    {
                        break;
                    }
                }
                Err(HttpError::BadGateway(msg)) => {
                    let payload = json!({
                        "error": { "message": msg, "type": "bad_gateway" }
                    });
                    if write_json_response(
                        &mut writer,
                        502,
                        "Bad Gateway",
                        &payload,
                        &[],
                        close,
                        &cors,
                    )
                    .is_err()
                    {
                        break;
                    }
                }
                Err(HttpError::Internal(msg)) => {
                    let payload = json!({
                        "error": { "message": msg, "type": "server_error" }
                    });
                    if write_json_response(
                        &mut writer,
                        500,
                        "Internal Server Error",
                        &payload,
                        &[],
                        close,
                        &cors,
                    )
                    .is_err()
                    {
                        break;
                    }
                }
            }

            if close {
                break;
            }
        }
    }

    fn dispatch_json_route(
        &self,
        method: &str,
        path: &str,
        headers: &HashMap<String, String>,
        body: &[u8],
    ) -> std::result::Result<JsonRouteResponse, HttpError> {
        match (method, path) {
            ("GET", "/health") => self.handle_health(),
            ("GET", "/v1/models") => self.handle_models(),
            ("GET", "/v1/soma/state") => self.handle_state(),
            ("GET", "/v1/soma/telemetry") => self.handle_organism_telemetry(),
            ("POST", "/v1/chat/completions") => self.handle_chat_completions(headers, body),
            ("POST", "/v1/soma/batch") => self.handle_organism_batch(body),
            ("POST", "/v1/soma/verdict") => self.handle_verdict(headers, body),
            _ => Err(HttpError::NotFound(format!("unknown route: {method} {path}"))),
        }
    }

    fn resolve_trace_id(
        &self,
        obj: &serde_json::Map<String, JsonValue>,
        headers: &HashMap<String, String>,
        epoch_id: &str,
    ) -> std::result::Result<String, HttpError> {
        let body_trace_id = match obj.get("trace_id") {
            None | Some(JsonValue::Null) => None,
            Some(JsonValue::String(s)) => {
                let trimmed = s.trim();
                if trimmed.is_empty() {
                    None
                } else {
                    Some(validate_trace_id(trimmed)?)
                }
            }
            Some(_) => {
                return Err(HttpError::BadRequest(
                    "`trace_id` must be a string if provided".into(),
                ));
            }
        };

        if let Some(tid) = body_trace_id {
            return Ok(tid);
        }

        if let Some(tid) = headers
            .get("x-trace-id")
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
        {
            return validate_trace_id(tid);
        }

        let seq = self.next_seq.fetch_add(1, Ordering::SeqCst);
        Ok(format!("trace_{epoch_id}_{seq}"))
    }

    fn reload_if_changed_with_event(&self) -> Result<bool> {
        let changed = self.pager.reload_if_changed()?;
        if changed {
            let epoch = self.pager.active_epoch();
            self.emit_event(
                "epoch_flip",
                json!({
                    "epoch_id": epoch.epoch_id,
                    "manifest_hash": epoch.manifest_hash,
                    "spine_hash": epoch.spine_hash,
                    "flip_count": self.pager.flip_count(),
                    "last_flip_us": self.pager.last_flip_us(),
                }),
            );
        }
        Ok(changed)
    }

    fn emit_event(&self, event_type: &str, payload: JsonValue) -> RuntimeEvent {
        // Allocate sequence ids while holding the events mutex so concurrent
        // emitters always append in strictly increasing seq order (no SSE gaps).
        let mut events = self.events.lock().unwrap_or_else(|p| p.into_inner());
        let seq = self.next_seq.fetch_add(1, Ordering::SeqCst);
        let event = RuntimeEvent {
            seq,
            event_type: event_type.to_string(),
            payload,
        };
        if events.len() >= MAX_EVENT_HISTORY {
            let excess = events.len() + 1 - MAX_EVENT_HISTORY;
            events.drain(0..excess);
        }
        events.push(event.clone());
        event
    }

    fn handle_health(&self) -> std::result::Result<JsonRouteResponse, HttpError> {
        self.reload_if_changed_with_event()
            .map_err(|e| HttpError::Internal(e.to_string()))?;
        let epoch = self.pager.active_epoch();
        Ok(JsonRouteResponse::ok(json!({
            "status": "ok",
            "epoch": epoch.epoch_id,
            "runtime": "soma-runtime-rs",
        })))
    }

    fn handle_models(&self) -> std::result::Result<JsonRouteResponse, HttpError> {
        self.reload_if_changed_with_event()
            .map_err(|e| HttpError::Internal(e.to_string()))?;
        let epoch = self.pager.active_epoch();
        let crafts: Vec<JsonValue> = epoch
            .crafts
            .iter()
            .map(|c| {
                json!({
                    "name": c.name,
                    "version": c.version,
                    "hash": c.craft_hash,
                })
            })
            .collect();

        Ok(JsonRouteResponse::ok(json!({
            "object": "list",
            "data": [
                {
                    "id": "soma-runtime-rs",
                    "object": "model",
                    "owned_by": "soma",
                    "epoch_id": epoch.epoch_id,
                    "spine_hash": epoch.spine_hash,
                    "crafts": crafts,
                }
            ]
        })))
    }

    fn handle_state(&self) -> std::result::Result<JsonRouteResponse, HttpError> {
        self.reload_if_changed_with_event()
            .map_err(|e| HttpError::Internal(e.to_string()))?;
        let epoch = self.pager.active_epoch();
        let flip_count = self.pager.flip_count();
        let last_flip_us = self.pager.last_flip_us();

        let (clamp_tel, handbook_hash) = {
            let clamper = self.clamper.lock().unwrap_or_else(|p| p.into_inner());
            (clamper.telemetry, clamper.handbook_hash.clone())
        };

        let (titans_updates, critic_seen) = {
            let tap = self.tap.lock().unwrap_or_else(|p| p.into_inner());
            (tap.cortex.updates_applied, tap.critic.seen_count)
        };

        let (tension_energy, graph_nodes, graph_edges) = {
            let graph = self.graph.lock().unwrap_or_else(|p| p.into_inner());
            (graph.tension_energy(), graph.node_count(), graph.edge_count())
        };

        let crafts: Vec<JsonValue> = epoch
            .crafts
            .iter()
            .map(|c| {
                json!({
                    "name": c.name,
                    "version": c.version,
                    "hash": c.craft_hash,
                })
            })
            .collect();

        Ok(JsonRouteResponse::ok(json!({
            "epoch_id": epoch.epoch_id,
            "manifest_hash": epoch.manifest_hash,
            "spine_hash": epoch.spine_hash,
            "crafts": crafts,
            "flip_count": flip_count,
            "last_flip_us": last_flip_us,
            "clamp_telemetry": {
                "steps_processed": clamp_tel.steps_processed,
                "hard_clamps_applied": clamp_tel.hard_clamps_applied,
                "soft_boosts_applied": clamp_tel.soft_boosts_applied,
                "organ_queries": clamp_tel.organ_queries,
                "handbook_hash": handbook_hash,
            },
            "titans_updates": titans_updates,
            "tension_energy": tension_energy,
            "critic_seen": critic_seen,
            "graph_nodes": graph_nodes,
            "graph_edges": graph_edges,
        })))
    }

    fn handle_organism_batch(
        &self,
        body: &[u8],
    ) -> std::result::Result<JsonRouteResponse, HttpError> {
        #[derive(Deserialize)]
        struct BatchPayload {
            requests: Vec<OrganismRequest>,
        }

        let payload: BatchPayload = serde_json::from_slice(body)
            .map_err(|e| HttpError::BadRequest(format!("malformed batch JSON body: {e}")))?;

        if payload.requests.len() > MAX_BATCH_REQUESTS {
            return Err(HttpError::BadRequest(format!(
                "batch requests exceed maximum of {MAX_BATCH_REQUESTS}"
            )));
        }
        for (idx, req) in payload.requests.iter().enumerate() {
            if req.prefix_tokens.len() > MAX_PREFIX_TOKENS {
                return Err(HttpError::BadRequest(format!(
                    "requests[{idx}].prefix_tokens exceeds maximum of {MAX_PREFIX_TOKENS}"
                )));
            }
            if req.identity.lobe_ids.len() > MAX_LOBE_IDS_PER_REQUEST {
                return Err(HttpError::BadRequest(format!(
                    "requests[{idx}].lobe_ids exceeds maximum of {MAX_LOBE_IDS_PER_REQUEST}"
                )));
            }
            if req.query_keys.len() > MAX_QUERY_KEYS_PER_REQUEST {
                return Err(HttpError::BadRequest(format!(
                    "requests[{idx}].query_keys exceeds maximum of {MAX_QUERY_KEYS_PER_REQUEST}"
                )));
            }
            if req.identity.agent_id.len() > MAX_IDENTIFIER_BYTES
                || req.identity.soul_tag.len() > MAX_IDENTIFIER_BYTES
                || req.prompt.len() > MAX_PROMPT_BYTES
            {
                return Err(HttpError::BadRequest(format!(
                    "requests[{idx}] exceeds identifier/prompt size limits"
                )));
            }
        }

        let gen_ref = self.generate_fn.as_ref();
        let batch_resp = {
            let mut engine = self.organism.lock().unwrap_or_else(|p| p.into_inner());
            engine.infer_batch(&payload.requests, gen_ref)
        };

        self.emit_event(
            "organism_batch",
            json!({
                "batch_size": batch_resp.batch_telemetry.batch_size,
                "spine_weight_reads": batch_resp.batch_telemetry.spine_weight_reads,
                "queue_stall_pct": batch_resp.batch_telemetry.queue_stall_pct,
                "radix_reuse_ratio": batch_resp.batch_telemetry.radix_reuse_ratio,
                "hallucinations_prevented": batch_resp.batch_telemetry.hallucinations_prevented,
                "active_lobes": batch_resp.batch_telemetry.active_lobes,
            }),
        );

        let value = serde_json::to_value(&batch_resp)
            .map_err(|e| HttpError::Internal(format!("failed to serialize batch response: {e}")))?;
        Ok(JsonRouteResponse::ok(value))
    }

    fn handle_organism_telemetry(&self) -> std::result::Result<JsonRouteResponse, HttpError> {
        let telemetry = {
            let engine = self.organism.lock().unwrap_or_else(|p| p.into_inner());
            engine.telemetry()
        };
        let value = serde_json::to_value(&telemetry).map_err(|e| {
            HttpError::Internal(format!("failed to serialize organism telemetry: {e}"))
        })?;
        Ok(JsonRouteResponse::ok(value))
    }

    fn handle_chat_completions_stream(
        &self,
        writer: &mut TcpStream,
        headers: &HashMap<String, String>,
        body: &[u8],
        stream_fn: &StreamResultFn,
        close_on_error: bool,
        cors_headers: &str,
    ) -> bool {
        let write_err = |writer: &mut TcpStream, err: HttpError| -> bool {
            let (status, reason, err_type, msg) = match err {
                HttpError::BadRequest(m) => (400, "Bad Request", "invalid_request_error", m),
                HttpError::NotFound(m) => (404, "Not Found", "not_found", m),
                HttpError::BadGateway(m) => (502, "Bad Gateway", "bad_gateway", m),
                HttpError::Internal(m) => (500, "Internal Server Error", "server_error", m),
            };
            let payload = json!({ "error": { "message": msg, "type": err_type } });
            write_json_response(
                writer,
                status,
                reason,
                &payload,
                &[],
                close_on_error,
                cors_headers,
            )
            .is_err()
                || close_on_error
        };

        let req: JsonValue = match serde_json::from_slice(body) {
            Ok(v) => v,
            Err(e) => {
                return write_err(
                    writer,
                    HttpError::BadRequest(format!("malformed JSON body: {e}")),
                );
            }
        };
        let Some(obj) = req.as_object() else {
            return write_err(
                writer,
                HttpError::BadRequest("JSON body must be an object".to_string()),
            );
        };

        // Cannot rerank a live token stream mid-flight.
        match obj.get("best_of") {
            Some(JsonValue::Number(num)) => match num.as_u64() {
                Some(0) | None => {
                    return write_err(
                        writer,
                        HttpError::BadRequest(
                            "`best_of` must be `'auto'` or a positive integer".into(),
                        ),
                    );
                }
                Some(n) if n > 1 => {
                    return write_err(
                        writer,
                        HttpError::BadRequest(format!(
                            "cannot combine `best_of: {n}` with `stream: true` (cannot rerank a live token stream mid-flight)"
                        )),
                    );
                }
                Some(_) => {}
            },
            Some(JsonValue::String(s)) if s.trim().eq_ignore_ascii_case("auto") => {}
            Some(_) => {
                return write_err(
                    writer,
                    HttpError::BadRequest(
                        "`best_of` must be `'auto'` or a positive integer".into(),
                    ),
                );
            }
            None => {}
        }

        let prompt = match extract_prompt_from_chat_request(obj) {
            Ok(p) => p,
            Err(e) => return write_err(writer, e),
        };
        let raw_messages: Vec<JsonValue> = obj
            .get("messages")
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_else(|| vec![json!({"role": "user", "content": prompt})]);
        let caller_temperature = obj.get("temperature").and_then(|v| v.as_f64());
        let caller_max_tokens = obj
            .get("max_tokens")
            .and_then(|v| v.as_u64())
            .and_then(|n| u32::try_from(n).ok());

        if let Err(e) = self.reload_if_changed_with_event() {
            return write_err(writer, HttpError::Internal(e.to_string()));
        }
        let epoch = self.pager.active_epoch();
        let trace_id = match self.resolve_trace_id(obj, headers, &epoch.epoch_id) {
            Ok(t) => t,
            Err(e) => return write_err(writer, e),
        };

        let dim = {
            let tap = self.tap.lock().unwrap_or_else(|p| p.into_inner());
            if tap.critic.dim > 0 {
                tap.critic.dim
            } else {
                DEFAULT_EMBED_DIM
            }
        };
        let prompt_vec = deterministic_embed(&prompt, dim);
        let routed = self.pager.route_prompt(&prompt_vec, 4);
        let routed_hashes: Vec<String> = routed.iter().map(|(c, _)| c.craft_hash.clone()).collect();
        let routed_crafts: Vec<String> = routed.iter().map(|(c, _)| c.name.clone()).collect();
        // Load every routed adapter fail-closed before starting upstream stream.
        for (craft, _sim) in &routed {
            for adapter_path in &craft.adapter_files {
                if let Err(e) = self.pager.load_adapter(&craft.craft_hash, adapter_path) {
                    return write_err(
                        writer,
                        HttpError::Internal(format!(
                            "failed to load routed adapter {}: {e}",
                            adapter_path.display()
                        )),
                    );
                }
            }
        }

        let proxy_req = ProxyChatRequest {
            messages: raw_messages,
            craft_hashes: routed_hashes,
            candidate_idx: 0,
            temperature: caller_temperature,
            max_tokens: caller_max_tokens,
        };

        let clean_trace: String = trace_id
            .chars()
            .filter(|&c| c != '\r' && c != '\n')
            .collect();
        let mut headers_sent = false;
        let writer_cell = std::cell::RefCell::new(&mut *writer);
        let result = stream_fn(
            &proxy_req,
            &mut || {
                let head = format!(
                    "HTTP/1.1 200 OK\r\n\
                     Content-Type: text/event-stream\r\n\
                     Cache-Control: no-cache\r\n\
                     Connection: close\r\n\
                     {cors_headers}\
                     X-Trace-Id: {clean_trace}\r\n\r\n"
                );
                let mut w = writer_cell.borrow_mut();
                w.write_all(head.as_bytes())?;
                w.flush()?;
                headers_sent = true;
                Ok(())
            },
            &mut |chunk| {
                let mut w = writer_cell.borrow_mut();
                w.write_all(chunk)?;
                w.flush()
            },
        );

        match result {
            Ok(()) => {
                self.emit_event(
                    "chat_completion",
                    json!({
                        "trace_id": trace_id,
                        "epoch_id": epoch.epoch_id,
                        "budget_used": 1,
                        "stream": true,
                        "routed_crafts": routed_crafts,
                    }),
                );
                true
            }
            Err(e) if !headers_sent => write_err(
                writer,
                HttpError::BadGateway(format!("upstream stream failed: {e}")),
            ),
            Err(_) => true,
        }
    }

    fn handle_chat_completions(
        &self,
        headers: &HashMap<String, String>,
        body: &[u8],
    ) -> std::result::Result<JsonRouteResponse, HttpError> {
        let req: JsonValue = serde_json::from_slice(body)
            .map_err(|e| HttpError::BadRequest(format!("malformed JSON body: {e}")))?;
        let obj = req
            .as_object()
            .ok_or_else(|| HttpError::BadRequest("JSON body must be an object".to_string()))?;

        let prompt = extract_prompt_from_chat_request(obj)?;
        let raw_messages: Vec<JsonValue> = obj
            .get("messages")
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_else(|| vec![json!({"role": "user", "content": prompt})]);
        if self.generate_result_fn.is_some()
            && self.stream_result_fn.is_none()
            && obj.get("stream").and_then(|v| v.as_bool()) == Some(true)
        {
            return Err(HttpError::BadRequest(
                "`stream: true` is not supported yet by the upstream proxy; send `stream: false`".into(),
            ));
        }
        let caller_temperature = obj.get("temperature").and_then(|v| v.as_f64());
        let caller_max_tokens = obj
            .get("max_tokens")
            .and_then(|v| v.as_u64())
            .and_then(|n| u32::try_from(n).ok());
        let requested_model = obj
            .get("model")
            .and_then(|v| v.as_str())
            .unwrap_or("soma-runtime-rs")
            .to_string();

        // Automatically detect atomic manifest.toml swaps before running inference.
        self.reload_if_changed_with_event()
            .map_err(|e| HttpError::Internal(e.to_string()))?;
        let epoch = self.pager.active_epoch();
        let trace_id = self.resolve_trace_id(obj, headers, &epoch.epoch_id)?;

        let dim = {
            let tap = self.tap.lock().unwrap_or_else(|p| p.into_inner());
            if tap.critic.dim > 0 {
                tap.critic.dim
            } else {
                DEFAULT_EMBED_DIM
            }
        };
        let prompt_vec = deterministic_embed(&prompt, dim);
        let routed = self.pager.route_prompt(&prompt_vec, 4);
        let routed_hashes: Vec<String> = routed.iter().map(|(c, _)| c.craft_hash.clone()).collect();
        let routed_crafts: Vec<String> = routed.iter().map(|(c, _)| c.name.clone()).collect();
        // Load every routed adapter fail-closed so corrupt/missing payloads are
        // caught before candidate generation rather than silently skipped.
        for (craft, _sim) in &routed {
            for adapter_path in &craft.adapter_files {
                self.pager
                    .load_adapter(&craft.craft_hash, adapter_path)
                    .map_err(|e| {
                        HttpError::Internal(format!(
                            "failed to load routed adapter {}: {e}",
                            adapter_path.display()
                        ))
                    })?;
            }
        }

        let tap_signal = {
            let mut tap = self.tap.lock().unwrap_or_else(|p| p.into_inner());
            tap.on_hidden_state(&prompt_vec)
        };

        let budget = match obj.get("best_of") {
            Some(JsonValue::Number(num)) => {
                let n = num.as_u64().ok_or_else(|| {
                    HttpError::BadRequest("`best_of` must be `'auto'` or a positive integer".into())
                })?;
                if n == 0 {
                    return Err(HttpError::BadRequest(
                        "`best_of` must be `'auto'` or a positive integer".into(),
                    ));
                }
                (n as usize).min(self.router.max_candidates.max(1))
            }
            Some(JsonValue::String(s)) if s.trim().eq_ignore_ascii_case("auto") => {
                self.router.decide_budget(&tap_signal.prediction)
            }
            Some(_) => {
                return Err(HttpError::BadRequest(
                    "`best_of` must be `'auto'` or a positive integer".into(),
                ));
            }
            None if self.generate_result_fn.is_some() => 1,
            None => self.router.decide_budget(&tap_signal.prediction),
        }
        .max(1);

        // Execute candidate generation callbacks outside any locks.
        let (raw_candidates, prefix_shared, upstream_requests) =
            if let Some(ref bgen) = self.generate_batch_fn {
                let proxy_req = ProxyChatRequest {
                    messages: raw_messages,
                    craft_hashes: routed_hashes,
                    candidate_idx: 0,
                    temperature: caller_temperature,
                    max_tokens: caller_max_tokens,
                };
                let res = bgen(&proxy_req, budget).map_err(|e| {
                    HttpError::BadGateway(format!("upstream generation failed: {e}"))
                })?;
                (res.candidates, res.prefix_shared, res.upstream_requests)
            } else if let Some(ref fgen) = self.generate_result_fn {
                let mut cands = Vec::with_capacity(budget);
                for idx in 0..budget {
                    let proxy_req = ProxyChatRequest {
                        messages: raw_messages.clone(),
                        craft_hashes: routed_hashes.clone(),
                        candidate_idx: idx,
                        temperature: caller_temperature,
                        max_tokens: caller_max_tokens,
                    };
                    let text = fgen(&proxy_req).map_err(|e| {
                        HttpError::BadGateway(format!("upstream generation failed: {e}"))
                    })?;
                    cands.push(text);
                }
                (cands, false, budget)
            } else {
                let mut cands = Vec::with_capacity(budget);
                for idx in 0..budget {
                    cands.push((self.generate_fn)(&prompt, idx));
                }
                (cands, false, 0)
            };

        // Compute candidate embeddings before acquiring the `tap` mutex (G12).
        let cand_vecs: Vec<(String, Vec<f32>)> = raw_candidates
            .into_iter()
            .map(|cand_text| {
                let cand_vec = deterministic_embed(&format!("{prompt}\n{cand_text}"), dim);
                (cand_text, cand_vec)
            })
            .collect();

        let scored: Vec<(String, crate::critic::CriticPrediction)> = {
            let mut tap = self.tap.lock().unwrap_or_else(|p| p.into_inner());
            cand_vecs
                .into_iter()
                .map(|(cand_text, cand_vec)| {
                    let sig = tap.on_hidden_state(&cand_vec);
                    (cand_text, sig.prediction)
                })
                .collect()
        };

        let (best_text, best_pred) = self
            .router
            .select_best(&scored)
            .cloned()
            .ok_or_else(|| HttpError::Internal("candidate selection produced no output".into()))?;

        let content_blocks = parse_interleaved_blocks(&best_text);
        let visible_content = visible_text_from_blocks(&content_blocks);
        let prompt_hash = hash_bytes(prompt.as_bytes());
        let prompt_tokens = estimate_tokens(&prompt);
        let completion_tokens = estimate_tokens(&best_text);

        let traces_path = self
            .pager
            .bundle_root()
            .join("experience")
            .join("traces.jsonl");
        let trace_record = TraceRecord {
            trace_id: trace_id.clone(),
            epoch_id: epoch.epoch_id.clone(),
            prompt_hash,
            blocks: content_blocks.clone(),
            budget_used: budget,
            pass_prob: best_pred.pass_prob,
            epistemic_surprise: best_pred.epistemic_surprise,
        };
        append_trace_record(&traces_path, &trace_record, &self.trace_write_lock)
            .map_err(|e| HttpError::Internal(e.to_string()))?;

        let event = self.emit_event(
            "chat_completion",
            json!({
                "trace_id": trace_id,
                "epoch_id": epoch.epoch_id,
                "budget_used": budget,
                "pass_prob": best_pred.pass_prob,
                "epistemic_surprise": best_pred.epistemic_surprise,
                "failure_mode": best_pred.failure_mode,
                "routed_crafts": routed_crafts,
            }),
        );

        Ok(JsonRouteResponse::with_trace(
            json!({
                "id": format!("chatcmpl-{}", event.seq),
                "object": "chat.completion",
                "created": now_secs(),
                "model": requested_model,
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": visible_content,
                            "content_blocks": content_blocks,
                            "trace_id": trace_id,
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                },
                "soma_telemetry": {
                    "trace_id": trace_id,
                    "epoch_id": epoch.epoch_id,
                    "manifest_hash": epoch.manifest_hash,
                    "budget_used": budget,
                    "prefix_shared": prefix_shared,
                    "upstream_requests": upstream_requests,
                    "pass_prob": best_pred.pass_prob,
                    "epistemic_surprise": best_pred.epistemic_surprise,
                    "failure_mode": best_pred.failure_mode,
                    "routed_crafts": routed_crafts,
                }
            }),
            trace_id,
        ))
    }

    fn handle_verdict(
        &self,
        headers: &HashMap<String, String>,
        body: &[u8],
    ) -> std::result::Result<JsonRouteResponse, HttpError> {
        let req: JsonValue = serde_json::from_slice(body)
            .map_err(|e| HttpError::BadRequest(format!("malformed JSON body: {e}")))?;
        let obj = req
            .as_object()
            .ok_or_else(|| HttpError::BadRequest("JSON body must be an object".to_string()))?;

        let epoch = self.pager.active_epoch();
        let trace_id = self.resolve_trace_id(obj, headers, &epoch.epoch_id)?;

        let passed = obj
            .get("passed")
            .and_then(|v| v.as_bool())
            .ok_or_else(|| HttpError::BadRequest("`passed` (bool) is required".to_string()))?;

        let prompt = obj
            .get("prompt")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();

        let failure_mode = match obj.get("failure_mode") {
            None | Some(JsonValue::Null) => {
                if passed {
                    FailureMode::Clean
                } else {
                    FailureMode::TestFailed
                }
            }
            Some(JsonValue::String(s)) if s.trim().is_empty() => {
                if passed {
                    FailureMode::Clean
                } else {
                    FailureMode::TestFailed
                }
            }
            Some(val) => serde_json::from_value::<FailureMode>(val.clone()).map_err(|_| {
                HttpError::BadRequest(
                    "`failure_mode` must be one of clean, compile_error, test_failed, timeout, invariant_violation".into(),
                )
            })?,
        };

        let surprise = match obj.get("surprise") {
            Some(v) => {
                let s = v.as_f64().ok_or_else(|| {
                    HttpError::BadRequest("`surprise` must be a finite number".into())
                })? as f32;
                if !s.is_finite() {
                    return Err(HttpError::BadRequest(
                        "`surprise` must be a finite number".into(),
                    ));
                }
                s.max(0.0)
            }
            None => {
                if passed {
                    0.1
                } else {
                    0.85
                }
            }
        };

        let lr = obj
            .get("lr")
            .and_then(|v| v.as_f64())
            .map(|v| v as f32)
            .filter(|v| v.is_finite() && *v > 0.0)
            .map(|v| v.min(MAX_VERDICT_LR))
            .unwrap_or(0.2);

        let prompt_hash = hash_bytes(prompt.as_bytes());

        let (titans_updated, titans_updates, critic_seen) = {
            let mut tap = self.tap.lock().unwrap_or_else(|p| p.into_inner());
            let dim = if tap.critic.dim > 0 {
                tap.critic.dim
            } else {
                DEFAULT_EMBED_DIM
            };
            let h_mid = deterministic_embed(&prompt, dim);
            tap.critic.observe_outcome(&h_mid, passed, failure_mode, lr);

            let target: Vec<f32> = if passed {
                h_mid.clone()
            } else if h_mid.len() > 1 {
                // Bounded corrective target: damped cyclic rotation preserves
                // representation norm and never drives h_mid + M @ h_mid to zero.
                let half = 0.5_f32;
                let mut corrected = vec![0.0_f32; h_mid.len()];
                for i in 0..h_mid.len() {
                    corrected[i] = half * h_mid[(i + 1) % h_mid.len()];
                }
                corrected
            } else {
                h_mid.iter().map(|&x| 0.5 * x).collect()
            };
            let updated = tap.cortex.update_from_surprise(&h_mid, &target, surprise);
            (
                updated,
                tap.cortex.updates_applied,
                tap.critic.seen_count,
            )
        };

        let tension_energy = {
            let mut graph = self.graph.lock().unwrap_or_else(|p| p.into_inner());
            if passed {
                graph.resolve_node(&prompt_hash);
            } else {
                let mode_label = serde_json::to_string(&failure_mode)
                    .unwrap_or_else(|_| "\"test_failed\"".to_string());
                let mode_clean = mode_label.trim_matches('"');
                graph.add_node(prompt_hash.clone(), "hypothesis", mode_clean);
                graph.add_edge(
                    prompt_hash.clone(),
                    format!("invariant:{mode_clean}"),
                    "violates",
                    surprise,
                );
            }
            graph.tension_energy()
        };

        let replay_path = self
            .pager
            .bundle_root()
            .join("plasticity")
            .join("surprise_replay.jsonl");
        let replay_event = SurpriseEvent {
            timestamp_ms: now_ms(),
            prompt_hash: prompt_hash.clone(),
            surprise,
            tension: tension_energy,
            summary: format!("passed={passed} mode={failure_mode:?}"),
        };
        append_surprise_replay(&replay_path, &replay_event)
            .map_err(|e| HttpError::Internal(e.to_string()))?;

        let event = self.emit_event(
            "verdict",
            json!({
                "trace_id": trace_id,
                "prompt_hash": prompt_hash,
                "passed": passed,
                "failure_mode": failure_mode,
                "surprise": surprise,
                "titans_updated": titans_updated,
                "titans_updates": titans_updates,
                "critic_seen": critic_seen,
                "tension_energy": tension_energy,
            }),
        );

        Ok(JsonRouteResponse::with_trace(
            json!({
                "recorded": true,
                "ok": true,
                "trace_id": trace_id,
                "event_seq": event.seq,
                "prompt_hash": prompt_hash,
                "passed": passed,
                "failure_mode": failure_mode,
                "surprise": surprise,
                "titans_updated": titans_updated,
                "titans_updates": titans_updates,
                "critic_seen": critic_seen,
                "tension_energy": tension_energy,
            }),
            trace_id,
        ))
    }

    fn handle_sse_events(
        &self,
        writer: &mut TcpStream,
        query: &HashMap<String, String>,
        req_headers: &HashMap<String, String>,
    ) {
        let replay_limit = query
            .get("replay")
            .and_then(|v| v.parse::<usize>().ok());
        let max_events = query
            .get("max_events")
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n > 0);
        let last_event_id = req_headers
            .get("last-event-id")
            .and_then(|v| v.trim().parse::<u64>().ok());

        let mut headers = String::from(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n",
        );
        headers.push_str(&self.cors_headers());
        headers.push_str("\r\n");
        if writer.write_all(headers.as_bytes()).is_err() || writer.flush().is_err() {
            return;
        }

        // Capture the replay window and its sequence watermark atomically so an
        // event emitted between two locks can never be skipped permanently.
        let (initial_events, mut last_seq_sent) = {
            let guard = self.events.lock().unwrap_or_else(|p| p.into_inner());
            let mut events = match replay_limit {
                Some(0) => Vec::new(),
                Some(n) => {
                    let start = guard.len().saturating_sub(n);
                    guard[start..].to_vec()
                }
                None => guard.clone(),
            };
            if let Some(lid) = last_event_id {
                events.retain(|ev| ev.seq > lid);
            }
            let mut last_seq = match replay_limit {
                Some(0) => guard.last().map(|e| e.seq).unwrap_or(0),
                Some(_) | None => events.last().map(|e| e.seq).unwrap_or(0),
            };
            if let Some(lid) = last_event_id {
                last_seq = last_seq.max(lid);
            }
            (events, last_seq)
        };

        let mut sent = 0usize;
        let mut last_write = Instant::now();

        for ev in initial_events {
            if write_sse_frame(writer, &ev).is_err() {
                return;
            }
            last_seq_sent = last_seq_sent.max(ev.seq);
            sent += 1;
            last_write = Instant::now();
            if max_events.is_some_and(|limit| sent >= limit) {
                return;
            }
        }

        while !self.shutdown.load(Ordering::Acquire) {
            if max_events.is_some_and(|limit| sent >= limit) {
                break;
            }

            let pending: Vec<RuntimeEvent> = {
                let guard = self.events.lock().unwrap_or_else(|p| p.into_inner());
                guard
                    .iter()
                    .filter(|ev| ev.seq > last_seq_sent)
                    .cloned()
                    .collect()
            };

            if pending.is_empty() {
                if last_write.elapsed() >= SSE_HEARTBEAT_INTERVAL {
                    if writer.write_all(b": keepalive\n\n").is_err() || writer.flush().is_err() {
                        break;
                    }
                    last_write = Instant::now();
                }
                thread::sleep(Duration::from_millis(25));
                continue;
            }

            for ev in pending {
                if write_sse_frame(writer, &ev).is_err() {
                    return;
                }
                last_seq_sent = ev.seq;
                sent += 1;
                last_write = Instant::now();
                if max_events.is_some_and(|limit| sent >= limit) {
                    return;
                }
            }
        }
    }
}

enum HttpError {
    BadRequest(String),
    NotFound(String),
    BadGateway(String),
    Internal(String),
}

struct JsonRouteResponse {
    status: u16,
    reason: &'static str,
    payload: JsonValue,
    extra_headers: Vec<(&'static str, String)>,
}

impl JsonRouteResponse {
    fn ok(payload: JsonValue) -> Self {
        Self {
            status: 200,
            reason: "OK",
            payload,
            extra_headers: Vec::new(),
        }
    }

    fn with_trace(payload: JsonValue, trace_id: String) -> Self {
        Self {
            status: 200,
            reason: "OK",
            payload,
            extra_headers: vec![("X-Trace-Id", trace_id)],
        }
    }
}

struct HttpRequest {
    method: String,
    target: String,
    version: String,
    headers: HashMap<String, String>,
    body: Vec<u8>,
}

fn trim_http_line(mut line: &[u8]) -> &[u8] {
    while line
        .last()
        .is_some_and(|&b| b == b'\r' || b == b'\n')
    {
        line = &line[..line.len() - 1];
    }
    line
}

fn read_http_line(
    reader: &mut BufReader<TcpStream>,
    max_bytes: usize,
    deadline: Instant,
    shutdown: &AtomicBool,
) -> Result<Option<Vec<u8>>> {
    let mut out = Vec::new();
    loop {
        let consume_n;
        let line_done;
        match reader.fill_buf() {
            Ok([]) => {
                if out.is_empty() {
                    return Ok(None);
                }
                return Err(anyhow!("unexpected EOF inside HTTP request line/header"));
            }
            Ok(buf) => {
                if let Some(pos) = buf.iter().position(|&b| b == b'\n') {
                    let take = pos + 1;
                    if out.len().saturating_add(take) > max_bytes {
                        return Err(anyhow!(
                            "HTTP request line/header exceeds {max_bytes} bytes"
                        ));
                    }
                    out.extend_from_slice(&buf[..take]);
                    consume_n = take;
                    line_done = true;
                } else {
                    let take = buf.len();
                    if out.len().saturating_add(take) > max_bytes {
                        return Err(anyhow!(
                            "HTTP request line/header exceeds {max_bytes} bytes"
                        ));
                    }
                    out.extend_from_slice(buf);
                    consume_n = take;
                    line_done = false;
                }
            }
            Err(err)
                if err.kind() == std::io::ErrorKind::WouldBlock
                    || err.kind() == std::io::ErrorKind::TimedOut =>
            {
                if shutdown.load(Ordering::Acquire) {
                    return Err(anyhow!("server shutting down"));
                }
                if Instant::now() >= deadline {
                    return Err(anyhow!("HTTP request read timed out"));
                }
                continue;
            }
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(err.into()),
        }
        if consume_n > 0 {
            reader.consume(consume_n);
        }
        if line_done {
            return Ok(Some(out));
        }
    }
}

fn read_exact_with_deadline(
    reader: &mut BufReader<TcpStream>,
    buf: &mut [u8],
    deadline: Instant,
    shutdown: &AtomicBool,
) -> Result<()> {
    let mut filled = 0usize;
    while filled < buf.len() {
        match reader.read(&mut buf[filled..]) {
            Ok(0) => return Err(anyhow!("unexpected EOF while reading request body")),
            Ok(n) => filled += n,
            Err(err)
                if err.kind() == std::io::ErrorKind::WouldBlock
                    || err.kind() == std::io::ErrorKind::TimedOut =>
            {
                if shutdown.load(Ordering::Acquire) {
                    return Err(anyhow!("server shutting down"));
                }
                if Instant::now() >= deadline {
                    return Err(anyhow!("HTTP request body read timed out"));
                }
            }
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(err.into()),
        }
    }
    Ok(())
}

fn read_http_request(
    reader: &mut BufReader<TcpStream>,
    shutdown: &AtomicBool,
) -> Result<Option<HttpRequest>> {
    let deadline = Instant::now() + HTTP_REQUEST_READ_TIMEOUT;
    let Some(request_line) =
        read_http_line(reader, MAX_REQUEST_LINE_BYTES, deadline, shutdown)?
    else {
        return Ok(None);
    };
    let trimmed = trim_http_line(&request_line);
    if trimmed.is_empty() {
        return Err(anyhow!("empty HTTP request line"));
    }
    let line_str =
        std::str::from_utf8(trimmed).map_err(|_| anyhow!("HTTP request line is not UTF-8"))?;
    let parts: Vec<&str> = line_str.split_whitespace().collect();
    if parts.len() != 3 {
        return Err(anyhow!("malformed HTTP request line"));
    }
    let method = parts[0].to_ascii_uppercase();
    let target = parts[1].to_string();
    let version = parts[2].to_string();
    if !version.starts_with("HTTP/1.") {
        return Err(anyhow!("unsupported HTTP version {version:?}"));
    }

    let mut headers: HashMap<String, String> = HashMap::new();
    let mut content_len: Option<usize> = None;
    let mut total_header_bytes = 0usize;
    let mut header_count = 0usize;
    loop {
        let line = read_http_line(reader, MAX_HEADER_LINE_BYTES, deadline, shutdown)?
            .ok_or_else(|| anyhow!("unexpected EOF inside HTTP headers"))?;
        total_header_bytes = total_header_bytes.saturating_add(line.len());
        if total_header_bytes > MAX_HEADER_BYTES {
            return Err(anyhow!(
                "HTTP headers exceed maximum of {MAX_HEADER_BYTES} bytes"
            ));
        }
        let trimmed = trim_http_line(&line);
        if trimmed.is_empty() {
            break;
        }
        header_count += 1;
        if header_count > MAX_HEADER_COUNT {
            return Err(anyhow!(
                "HTTP headers exceed maximum of {MAX_HEADER_COUNT} lines"
            ));
        }
        let line_str = std::str::from_utf8(trimmed)
            .map_err(|_| anyhow!("HTTP header line is not UTF-8"))?;
        let (raw_name, raw_val) = line_str
            .split_once(':')
            .ok_or_else(|| anyhow!("malformed HTTP header line"))?;
        let name = raw_name.trim().to_ascii_lowercase();
        if name.is_empty()
            || name
                .bytes()
                .any(|b| b <= 0x20 || b == b':' || b == 0x7f)
        {
            return Err(anyhow!("malformed HTTP header name"));
        }
        let val = raw_val.trim().to_string();
        if name == "transfer-encoding" {
            return Err(anyhow!(
                "unsupported Transfer-Encoding header (chunked framing is rejected)"
            ));
        }
        if name == "content-length" {
            if content_len.is_some() || headers.contains_key("content-length") {
                return Err(anyhow!("duplicate Content-Length header"));
            }
            let parsed = val
                .parse::<usize>()
                .map_err(|_| anyhow!("invalid Content-Length header"))?;
            content_len = Some(parsed);
            headers.insert(name, val);
        } else if headers.insert(name.clone(), val).is_some() {
            return Err(anyhow!("duplicate HTTP header {name:?}"));
        }
    }

    if headers.contains_key("transfer-encoding") {
        return Err(anyhow!("unsupported Transfer-Encoding header"));
    }
    let content_len = content_len.unwrap_or(0);
    if content_len > MAX_BODY_BYTES {
        return Err(anyhow!("request body exceeds maximum allowed size"));
    }

    let mut body = vec![0u8; content_len];
    if content_len > 0 {
        read_exact_with_deadline(reader, &mut body, deadline, shutdown)?;
    }

    Ok(Some(HttpRequest {
        method,
        target,
        version,
        headers,
        body,
    }))
}

fn env_token(names: &[&str]) -> Option<String> {
    for name in names {
        if let Ok(raw) = std::env::var(name) {
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
    }
    None
}

fn validate_trace_id(raw: &str) -> std::result::Result<String, HttpError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(HttpError::BadRequest(
            "`trace_id` must be non-empty if provided".into(),
        ));
    }
    if trimmed.len() > MAX_TRACE_ID_BYTES {
        return Err(HttpError::BadRequest(format!(
            "`trace_id` exceeds maximum of {MAX_TRACE_ID_BYTES} bytes"
        )));
    }
    if trimmed.bytes().any(|b| b < 0x20 || b == 0x7f) {
        return Err(HttpError::BadRequest(
            "`trace_id` must not contain control characters".into(),
        ));
    }
    Ok(trimmed.to_string())
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn request_wants_stream(body: &[u8]) -> bool {
    serde_json::from_slice::<JsonValue>(body)
        .ok()
        .and_then(|v| v.get("stream").and_then(|s| s.as_bool()))
        == Some(true)
}

fn split_target(target: &str) -> (&str, &str) {
    match target.split_once('?') {
        Some((path, query)) => (path, query),
        None => (target, ""),
    }
}

fn parse_query(query: &str) -> HashMap<String, String> {
    let mut map = HashMap::new();
    if query.is_empty() {
        return map;
    }
    for pair in query.split('&') {
        if pair.is_empty() {
            continue;
        }
        if let Some((k, v)) = pair.split_once('=') {
            map.insert(k.to_string(), v.to_string());
        } else {
            map.insert(pair.to_string(), String::new());
        }
    }
    map
}

fn write_json_response(
    writer: &mut TcpStream,
    status: u16,
    reason: &str,
    payload: &JsonValue,
    extra_headers: &[(&str, String)],
    close: bool,
    cors_headers: &str,
) -> std::io::Result<()> {
    let body = serde_json::to_vec(payload).unwrap_or_else(|_| b"{}".to_vec());
    write_bytes_response(
        writer,
        status,
        reason,
        "application/json; charset=utf-8",
        &body,
        extra_headers,
        close,
        cors_headers,
    )
}

fn write_bytes_response(
    writer: &mut TcpStream,
    status: u16,
    reason: &str,
    content_type: &str,
    body: &[u8],
    extra_headers: &[(&str, String)],
    close: bool,
    cors_headers: &str,
) -> std::io::Result<()> {
    let conn = if close { "close" } else { "keep-alive" };
    let mut head = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: {conn}\r\n",
        body.len()
    );
    head.push_str(cors_headers);
    for (name, value) in extra_headers {
        // Strip CR/LF to keep HTTP header framing bounded and valid.
        let clean_val: String = value.chars().filter(|&c| c != '\r' && c != '\n').collect();
        head.push_str(&format!("{name}: {clean_val}\r\n"));
    }
    head.push_str("\r\n");
    writer.write_all(head.as_bytes())?;
    if !body.is_empty() {
        writer.write_all(body)?;
    }
    writer.flush()
}

fn append_trace_record(
    path: &std::path::Path,
    record: &TraceRecord,
    lock: &Mutex<()>,
) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).with_context(|| {
                format!("failed to create trace directory {}", parent.display())
            })?;
        }
    }

    let mut line = serde_json::to_string(record).context("failed to serialize TraceRecord")?;
    line.push('\n');

    let _guard = lock.lock().unwrap_or_else(|p| p.into_inner());
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .with_context(|| format!("failed to open trace file {}", path.display()))?;
    file.write_all(line.as_bytes())
        .with_context(|| format!("failed to append trace record to {}", path.display()))?;
    file.flush()
        .with_context(|| format!("failed to flush trace file {}", path.display()))?;
    Ok(())
}

fn write_sse_frame(writer: &mut TcpStream, ev: &RuntimeEvent) -> std::io::Result<()> {
    let data = serde_json::to_string(ev).unwrap_or_else(|_| "{}".to_string());
    let frame = format!("id: {}\nevent: {}\ndata: {}\n\n", ev.seq, ev.event_type, data);
    writer.write_all(frame.as_bytes())?;
    writer.flush()
}

fn extract_prompt_from_chat_request(
    obj: &serde_json::Map<String, JsonValue>,
) -> std::result::Result<String, HttpError> {
    if let Some(messages) = obj.get("messages").and_then(|v| v.as_array()) {
        if messages.is_empty() {
            return Err(HttpError::BadRequest(
                "`messages` must be a non-empty list".into(),
            ));
        }
        let mut last_user = None;
        let mut last_any = None;
        for msg in messages {
            let Some(m) = msg.as_object() else {
                continue;
            };
            let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("user");
            let content = match m.get("content") {
                Some(JsonValue::String(s)) => s.clone(),
                Some(JsonValue::Array(parts)) => parts
                    .iter()
                    .filter_map(|p| {
                        p.as_object()
                            .filter(|po| po.get("type").and_then(|t| t.as_str()) == Some("text"))
                            .and_then(|po| po.get("text").and_then(|t| t.as_str()))
                    })
                    .collect::<Vec<_>>()
                    .join("\n"),
                _ => String::new(),
            };
            if !content.trim().is_empty() {
                if role == "user" {
                    last_user = Some(content.clone());
                }
                last_any = Some(content);
            }
        }
        if let Some(p) = last_user.or(last_any) {
            return Ok(p);
        }
        return Err(HttpError::BadRequest(
            "`messages` must contain at least one non-empty message".into(),
        ));
    }

    if let Some(prompt) = obj.get("prompt").and_then(|v| v.as_str()) {
        if !prompt.trim().is_empty() {
            return Ok(prompt.to_string());
        }
    }

    Err(HttpError::BadRequest(
        "`messages` must be a non-empty list of message objects".into(),
    ))
}

/// Deterministically project `text` into a unit-normalized `f32` embedding vector of length `dim`.
pub fn deterministic_embed(text: &str, dim: usize) -> Vec<f32> {
    if dim == 0 {
        return Vec::new();
    }
    let mut vec = vec![0.0_f32; dim];
    let mut block_idx: u32 = 0;
    let mut offset = 0usize;
    while offset < dim {
        let mut input = Vec::with_capacity(4 + text.len());
        input.extend_from_slice(&block_idx.to_le_bytes());
        input.extend_from_slice(text.as_bytes());
        let digest = blake3::hash(&input);
        for chunk in digest.chunks_exact(2) {
            if offset >= dim {
                break;
            }
            let raw = i16::from_le_bytes([chunk[0], chunk[1]]);
            vec[offset] = (raw as f32) / 32768.0;
            offset += 1;
        }
        block_idx = block_idx.wrapping_add(1);
    }

    let norm_sq: f64 = vec.iter().map(|&x| (x as f64) * (x as f64)).sum();
    let norm = norm_sq.sqrt();
    if norm > 0.0 && norm.is_finite() {
        let inv = (1.0 / norm) as f32;
        for v in &mut vec {
            *v *= inv;
        }
    } else {
        vec[0] = 1.0;
    }
    vec
}

#[inline]
fn estimate_tokens(text: &str) -> usize {
    if text.is_empty() {
        0
    } else {
        ((text.len() + 3) / 4).max(1)
    }
}

#[inline]
fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[inline]
fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_interleaved_blocks_handles_both_tag_styles_and_unclosed() {
        assert!(parse_interleaved_blocks("").is_empty());

        assert_eq!(
            parse_interleaved_blocks("plain visible text"),
            vec![MessageBlock::Text {
                text: "plain visible text".to_string()
            }]
        );

        let interleaved = parse_interleaved_blocks(
            "<|think|>checking invariants</|think|>step 1 <think>verify bounds</think>done",
        );
        assert_eq!(
            interleaved,
            vec![
                MessageBlock::Thinking {
                    thinking: "checking invariants".to_string(),
                    signature: None,
                },
                MessageBlock::Text {
                    text: "step 1 ".to_string(),
                },
                MessageBlock::Thinking {
                    thinking: "verify bounds".to_string(),
                    signature: None,
                },
                MessageBlock::Text {
                    text: "done".to_string(),
                },
            ]
        );
        assert_eq!(visible_text_from_blocks(&interleaved), "step 1 done");

        let unclosed = parse_interleaved_blocks("prefix <|think|>still reasoning");
        assert_eq!(
            unclosed,
            vec![MessageBlock::Text {
                text: "prefix <|think|>still reasoning".to_string(),
            }]
        );
        assert_eq!(
            visible_text_from_blocks(&unclosed),
            "prefix <|think|>still reasoning"
        );
    }

    #[test]
    fn message_block_serde_tags_match_mmsp_schema() {
        let blocks = vec![
            MessageBlock::Thinking {
                thinking: "check".to_string(),
                signature: None,
            },
            MessageBlock::Text {
                text: "ok".to_string(),
            },
            MessageBlock::ToolCall {
                id: "tc_1".to_string(),
                name: "cargo_test".to_string(),
                input: json!({"pkg": "soma-runtime"}),
            },
            MessageBlock::ToolResult {
                tool_call_id: "tc_1".to_string(),
                content: "passed".to_string(),
                is_error: false,
            },
        ];

        let serialized = serde_json::to_value(&blocks).expect("serialize blocks");
        assert_eq!(serialized[0]["type"], "thinking");
        assert!(serialized[0].get("signature").is_none());
        assert_eq!(serialized[1]["type"], "text");
        assert_eq!(serialized[2]["type"], "tool_call");
        assert_eq!(serialized[3]["type"], "tool_result");

        let roundtrip: Vec<MessageBlock> =
            serde_json::from_value(serialized).expect("deserialize blocks");
        assert_eq!(roundtrip, blocks);
    }

    fn send_http_json(
        addr: SocketAddr,
        method: &str,
        path: &str,
        body: Option<&str>,
    ) -> (u16, JsonValue) {
        use std::io::Read;

        let mut stream = TcpStream::connect(addr).expect("connect to server");
        stream
            .set_read_timeout(Some(Duration::from_secs(5)))
            .expect("set timeout");
        let payload = body.unwrap_or("");
        let req = format!(
            "{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
            payload.len()
        );
        stream.write_all(req.as_bytes()).expect("write request");
        stream.flush().expect("flush request");

        let mut raw = String::new();
        stream.read_to_string(&mut raw).expect("read response");
        let (head, body_str) = raw.split_once("\r\n\r\n").expect("http header/body split");
        let status = head
            .lines()
            .next()
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|s| s.parse::<u16>().ok())
            .expect("parse http status");
        let json: JsonValue = serde_json::from_str(body_str).expect("parse response json");
        (status, json)
    }

    fn send_http_raw(addr: SocketAddr, request: &str) -> String {
        let mut stream = TcpStream::connect(addr).expect("connect to server");
        stream
            .set_read_timeout(Some(Duration::from_secs(5)))
            .expect("set timeout");
        stream
            .write_all(request.as_bytes())
            .expect("write request bytes");
        stream.flush().expect("flush request");
        let mut raw = String::new();
        stream.read_to_string(&mut raw).expect("read raw response");
        raw
    }

    #[test]
    fn auth_cors_and_input_bounds_are_enforced() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let root = tmp.path();
        std::fs::create_dir_all(root.join("epochs")).expect("epochs dir");
        std::fs::create_dir_all(root.join("crafts/core.craft")).expect("craft dir");
        std::fs::write(
            root.join("epochs/epoch_0001.toml"),
            "schema = \"soma.epoch/0.1\"\nepoch = 1\n\n[spine]\nmodel_id = \"soma/test-spine\"\nhash = \"blake3:0000000000000000000000000000000000000000000000000000000000000001\"\n\n[[crafts]]\nname = \"core\"\nversion = \"0.1.1\"\nhash = \"blake3:0000000000000000000000000000000000000000000000000000000000000002\"\n",
        )
        .expect("write epoch");
        std::fs::write(
            root.join("manifest.toml"),
            "schema = \"soma.manifest/0.1\"\nbundle = \"server-test\"\nactive_epoch = 1\n",
        )
        .expect("write manifest");

        let pager = Arc::new(CraftPager::open(root, 4).expect("open pager"));
        let clamper = Arc::new(Mutex::new(HandbookClamper::from_rules(
            vec![99],
            vec![(1, 1.5)],
            b"server.test",
        )));
        let tap = Arc::new(Mutex::new(LiveResidualTap::new(
            8,
            crate::plasticity::TitansFastWeightCortex::new(DEFAULT_EMBED_DIM),
            crate::critic::WorldModelCritic::new(DEFAULT_EMBED_DIM),
        )));
        let graph = Arc::new(Mutex::new(RelationalGraph::new()));
        let router = BestOfAutoRouter::default();
        let gen: GenerateFn = Arc::new(|prompt, idx| format!("resp:{prompt}:{idx}"));
        let stream_fn: StreamResultFn = Arc::new(|_req, on_start, on_chunk| {
            on_start()?;
            on_chunk(b"data: [DONE]\n\n")?;
            Ok(())
        });
        let server = Arc::new(
            SomaRuntimeServer::new(pager, clamper, tap, graph, router, gen)
                .with_streaming_generator(stream_fn)
                .with_auth_token("test-token")
                .with_cors_allow_origin("https://app.example"),
        );
        let handle = server.start("127.0.0.1:0").expect("start server");

        // Unauthenticated mutating route -> 401, no wildcard CORS.
        let chat_body = json!({
            "messages": [{"role": "user", "content": "hi"}],
            "best_of": 1
        })
        .to_string();
        let unauth_req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            chat_body.len(),
            chat_body
        );
        let raw_unauth = send_http_raw(handle.addr, &unauth_req);
        assert!(raw_unauth.starts_with("HTTP/1.1 401"), "raw={raw_unauth}");
        assert!(
            !raw_unauth
                .to_ascii_lowercase()
                .contains("access-control-allow-origin: *"),
            "wildcard CORS must not be emitted: {raw_unauth}"
        );

        // Streaming route requires bearer auth and emits only configured CORS origin.
        let stream_body = json!({
            "messages": [{"role": "user", "content": "hi"}],
            "stream": true
        })
        .to_string();
        let unauth_stream_req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            stream_body.len(),
            stream_body
        );
        let raw_unauth_stream = send_http_raw(handle.addr, &unauth_stream_req);
        assert!(
            raw_unauth_stream.starts_with("HTTP/1.1 401"),
            "unauthenticated stream must be rejected: {raw_unauth_stream}"
        );
        let auth_stream_req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer test-token\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            stream_body.len(),
            stream_body
        );
        let raw_auth_stream = send_http_raw(handle.addr, &auth_stream_req);
        assert!(
            raw_auth_stream.starts_with("HTTP/1.1 200"),
            "authorized stream failed: {raw_auth_stream}"
        );
        assert!(
            raw_auth_stream.contains("Access-Control-Allow-Origin: https://app.example"),
            "configured CORS origin missing from stream: {raw_auth_stream}"
        );
        assert!(
            !raw_auth_stream
                .to_ascii_lowercase()
                .contains("access-control-allow-origin: *"),
            "wildcard CORS leaked on stream: {raw_auth_stream}"
        );

        // Health remains public.
        let health_req =
            "GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n";
        let raw_health = send_http_raw(handle.addr, health_req);
        assert!(raw_health.starts_with("HTTP/1.1 200"), "raw={raw_health}");

        // Oversized trace_id rejected with 400.
        let long_trace = "x".repeat(MAX_TRACE_ID_BYTES + 8);
        let long_body = json!({
            "messages": [{"role": "user", "content": "hi"}],
            "best_of": 1,
            "trace_id": long_trace
        })
        .to_string();
        let long_req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer test-token\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            long_body.len(),
            long_body
        );
        let raw_long = send_http_raw(handle.addr, &long_req);
        assert!(
            raw_long.starts_with("HTTP/1.1 400"),
            "oversized trace_id must be rejected: {raw_long}"
        );

        // Over-large batch rejected with 400 before touching engine state.
        let one_req = json!({
            "agent_id": "a",
            "soul_tag": "s",
            "lobe_ids": ["l"],
            "prefix_tokens": [1, 2, 3],
            "prompt": "p",
            "max_steps": 1,
            "seed": 0
        });
        let oversized_requests = vec![one_req; MAX_BATCH_REQUESTS + 1];
        let big_body = json!({ "requests": oversized_requests }).to_string();
        let big_req = format!(
            "POST /v1/soma/batch HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer test-token\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            big_body.len(),
            big_body
        );
        let raw_big = send_http_raw(handle.addr, &big_req);
        assert!(
            raw_big.starts_with("HTTP/1.1 400"),
            "oversized batch must be rejected: {raw_big}"
        );

        // Chunked Transfer-Encoding is rejected (no request-smuggling desync).
        let chunked_req = "POST /v1/soma/verdict HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer test-token\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n0\r\n\r\n";
        let raw_chunked = send_http_raw(handle.addr, chunked_req);
        assert!(
            raw_chunked.starts_with("HTTP/1.1 400"),
            "Transfer-Encoding must be rejected: {raw_chunked}"
        );

        handle.stop();
    }

    #[test]
    fn organism_batch_and_telemetry_endpoints_work_end_to_end() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let root = tmp.path();
        std::fs::create_dir_all(root.join("epochs")).expect("epochs dir");
        std::fs::create_dir_all(root.join("crafts/core.craft")).expect("craft dir");
        std::fs::write(
            root.join("epochs/epoch_0001.toml"),
            "schema = \"soma.epoch/0.1\"\nepoch = 1\n\n[spine]\nmodel_id = \"soma/test-spine\"\nhash = \"blake3:0000000000000000000000000000000000000000000000000000000000000001\"\n\n[[crafts]]\nname = \"core\"\nversion = \"0.1.1\"\nhash = \"blake3:0000000000000000000000000000000000000000000000000000000000000002\"\n",
        )
        .expect("write epoch");
        std::fs::write(
            root.join("manifest.toml"),
            "schema = \"soma.manifest/0.1\"\nbundle = \"server-test\"\nactive_epoch = 1\n",
        )
        .expect("write manifest");

        let pager = Arc::new(CraftPager::open(root, 4).expect("open pager"));
        let clamper = Arc::new(Mutex::new(HandbookClamper::from_rules(
            Vec::new(),
            Vec::new(),
            b"server.test",
        )));
        let tap = Arc::new(Mutex::new(LiveResidualTap::new(
            8,
            crate::plasticity::TitansFastWeightCortex::new(DEFAULT_EMBED_DIM),
            crate::critic::WorldModelCritic::new(DEFAULT_EMBED_DIM),
        )));
        let graph = Arc::new(Mutex::new(RelationalGraph::new()));
        let router = BestOfAutoRouter::default();
        let gen: GenerateFn = Arc::new(|prompt, idx| {
            if prompt.contains("port") {
                "8080".to_string() // Hallucinated trap port
            } else {
                format!("resp:{prompt}:{idx}")
            }
        });

        let mut organism = OrganismEngine::default();
        organism.register_handbook_fact("api.port", "8443", vec!["8080".to_string()]);
        let server = Arc::new(
            SomaRuntimeServer::new(pager, clamper, tap, graph, router, gen)
                .with_organism_engine(Arc::new(Mutex::new(organism))),
        );
        let handle = server.start("127.0.0.1:0").expect("start server");

        let shared_prefix: Vec<u32> = (1..=32u32).collect();
        let batch_body = json!({
            "requests": [
                {
                    "agent_id": "agent_a",
                    "soul_tag": "sre",
                    "lobe_ids": ["sre.lobe"],
                    "prefix_tokens": shared_prefix,
                    "prompt": "What is the api port?",
                    "query_keys": ["api.port"],
                    "max_steps": 2,
                    "seed": 1
                },
                {
                    "agent_id": "agent_b",
                    "soul_tag": "coder",
                    "lobe_ids": ["rust.lobe"],
                    "prefix_tokens": shared_prefix,
                    "prompt": "Optimize memory layout",
                    "query_keys": [],
                    "max_steps": 2,
                    "seed": 2
                }
            ]
        })
        .to_string();

        let (status, batch_json) =
            send_http_json(handle.addr, "POST", "/v1/soma/batch", Some(&batch_body));
        assert_eq!(status, 200, "unexpected batch response: {batch_json}");
        assert_eq!(batch_json["responses"].as_array().unwrap().len(), 2);
        assert_eq!(batch_json["responses"][0]["output"], "8443");
        assert_eq!(batch_json["responses"][0]["hallucinations_prevented"], 1);
        assert_eq!(batch_json["batch_telemetry"]["spine_weight_reads"], 1);
        assert_eq!(batch_json["batch_telemetry"]["queue_stall_pct"], 0.0);
        assert_eq!(batch_json["batch_telemetry"]["reused_radix_tokens"], 32);

        let (tel_status, tel_json) =
            send_http_json(handle.addr, "GET", "/v1/soma/telemetry", None);
        assert_eq!(tel_status, 200);
        assert_eq!(tel_json["total_requests"], 2);
        assert_eq!(tel_json["total_batches"], 1);
        assert_eq!(tel_json["grounded_metrics"]["hallucinations_prevented"], 1);
        assert_eq!(tel_json["sgmv_queue_stall_pct"], 0.0);
        assert_eq!(tel_json["active_lobe_count"], 2);
        assert!(tel_json["radix_kv_hit_rate"].as_f64().unwrap() >= 0.49);

        handle.stop();
    }
}
