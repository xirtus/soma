// SPDX-License-Identifier: Apache-2.0
//! Child-process manager (zebra, soma-daemon, fnords), binary discovery,
//! ring-buffered logs, rolling telemetry history, and non-blocking OpenAI-compatible HTTP client.

use crate::config::normalize_base_url;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::VecDeque;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{mpsc, Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

pub const LOG_CAP: usize = 400;
pub const TELEMETRY_CAP: usize = 48;

/// Fixed-capacity ring buffer for live stdout/stderr lines.
#[derive(Debug, Clone)]
pub struct LogRing {
    lines: VecDeque<String>,
    cap: usize,
}

impl LogRing {
    pub fn new(cap: usize) -> Self {
        Self {
            lines: VecDeque::with_capacity(cap.min(LOG_CAP)),
            cap: cap.max(1),
        }
    }

    pub fn push(&mut self, source: &str, line: impl Into<String>) {
        if self.lines.len() >= self.cap {
            self.lines.pop_front();
        }
        self.lines.push_back(format!("[{source}] {}", line.into()));
    }

    pub fn clear(&mut self) {
        self.lines.clear();
    }

    pub fn snapshot(&self) -> Vec<String> {
        self.lines.iter().cloned().collect()
    }

    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.lines.len()
    }
}

/// Fixed-capacity ring buffer of real numeric telemetry samples for scope sparklines.
/// Never synthesizes fake values: empty channels report `None` and draw a flat dim baseline.
#[derive(Debug, Clone)]
pub struct SeriesRing {
    values: VecDeque<f32>,
    cap: usize,
}

impl SeriesRing {
    pub fn new(cap: usize) -> Self {
        let cap = cap.max(2);
        Self {
            values: VecDeque::with_capacity(cap),
            cap,
        }
    }

    pub fn push(&mut self, value: f32) {
        if !value.is_finite() {
            return;
        }
        if self.values.len() >= self.cap {
            self.values.pop_front();
        }
        self.values.push_back(value);
    }

    pub fn last(&self) -> Option<f32> {
        self.values.back().copied()
    }

    pub fn as_vec(&self) -> Vec<f32> {
        self.values.iter().copied().collect()
    }

    #[cfg(test)]
    pub fn clear(&mut self) {
        self.values.clear();
    }

    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.values.len()
    }
}

/// Rolling telemetry channels populated strictly from real HTTP responses & `/soma/state`.
#[derive(Debug, Clone)]
pub struct TelemetryHistory {
    pub tok_s: SeriesRing,
    pub critic: SeriesRing,
    pub surprise: SeriesRing,
    pub egm_recall: SeriesRing,
    pub drift: SeriesRing,
    pub vram_used_gb: Option<f32>,
    pub vram_budget_gb: Option<f32>,
    pub last_latency_ms: Option<u64>,
}

impl Default for TelemetryHistory {
    fn default() -> Self {
        Self::new(TELEMETRY_CAP)
    }
}

impl TelemetryHistory {
    pub fn new(cap: usize) -> Self {
        Self {
            tok_s: SeriesRing::new(cap),
            critic: SeriesRing::new(cap),
            surprise: SeriesRing::new(cap),
            egm_recall: SeriesRing::new(cap),
            drift: SeriesRing::new(cap),
            vram_used_gb: None,
            vram_budget_gb: None,
            last_latency_ms: None,
        }
    }

    /// Record real metrics from a completed `/v1/chat/completions` turn.
    pub fn record_chat(&mut self, resp: &ChatResponse) {
        self.last_latency_ms = Some(resp.elapsed_ms);

        // Prefer server-reported throughput (`timings.predicted_per_second`), then
        // `usage.completion_tokens / elapsed_secs`, then honest wall-clock approximation
        // only when non-empty assistant content arrived over real HTTP.
        if let Some(tps) = resp.predicted_tok_s {
            self.tok_s.push(tps as f32);
        } else if let Some(tokens) = resp.completion_tokens {
            let secs = (resp.elapsed_ms as f64 / 1000.0).max(0.001);
            self.tok_s.push((tokens as f64 / secs) as f32);
        } else if !resp.content.is_empty() && resp.elapsed_ms > 0 {
            let est_tokens = (resp.content.chars().count() as f64 / 4.0).max(1.0);
            let secs = resp.elapsed_ms as f64 / 1000.0;
            self.tok_s.push((est_tokens / secs) as f32);
        }

        if let Some(ref tel) = resp.telemetry {
            self.record_soma_telemetry(tel);
        }
    }

    pub fn record_soma_telemetry(&mut self, tel: &SomaTelemetry) {
        if let Some(pp) = tel.pass_prob {
            self.critic.push((pp as f32).clamp(0.0, 1.0));
        }
        if let Some(su) = tel.epistemic_surprise {
            self.surprise.push((su as f32).max(0.0));
        }
        if let Some(er) = tel.egm_recall {
            self.egm_recall.push((er as f32).clamp(0.0, 1.0));
        }
        if let Some(dr) = tel.drift {
            self.drift.push((dr as f32).max(0.0));
        }
        if let Some(used) = tel.vram_gb {
            self.vram_used_gb = Some((used as f32).max(0.0));
        }
        if let Some(budget) = tel.vram_budget_gb {
            self.vram_budget_gb = Some((budget as f32).max(0.1));
        }
    }

    pub fn record_state_json(&mut self, v: &Value) {
        if let Some(pp) = v.get("pass_prob").and_then(Value::as_f64) {
            self.critic.push((pp as f32).clamp(0.0, 1.0));
        }
        if let Some(su) = v.get("epistemic_surprise").and_then(Value::as_f64) {
            self.surprise.push((su as f32).max(0.0));
        }
        if let Some(er) = v.get("egm_recall").and_then(Value::as_f64) {
            self.egm_recall.push((er as f32).clamp(0.0, 1.0));
        }
        if let Some(dr) = v.get("drift").and_then(Value::as_f64) {
            self.drift.push((dr as f32).max(0.0));
        }
        if let Some(used) = v.get("vram_gb").and_then(Value::as_f64) {
            self.vram_used_gb = Some((used as f32).max(0.0));
        }
        if let Some(budget) = v.get("vram_budget_gb").and_then(Value::as_f64) {
            self.vram_budget_gb = Some((budget as f32).max(0.1));
        }
        if let Some(tps) = v.get("tok_s").and_then(Value::as_f64) {
            self.tok_s.push(tps as f32);
        }
    }

    pub fn vram_fraction(&self) -> Option<f32> {
        let used = self.vram_used_gb?;
        let budget = self.vram_budget_gb.unwrap_or(8.0).max(0.1);
        Some((used / budget).clamp(0.0, 1.0))
    }

    #[cfg(test)]
    pub fn clear(&mut self) {
        self.tok_s.clear();
        self.critic.clear();
        self.surprise.clear();
        self.egm_recall.clear();
        self.drift.clear();
        self.vram_used_gb = None;
        self.vram_budget_gb = None;
        self.last_latency_ms = None;
    }
}

#[derive(Debug, Clone, Default)]
pub struct SomaTelemetry {
    pub epoch_id: Option<String>,
    pub budget_used: Option<u64>,
    pub pass_prob: Option<f64>,
    pub epistemic_surprise: Option<f64>,
    pub egm_recall: Option<f64>,
    pub drift: Option<f64>,
    pub vram_gb: Option<f64>,
    pub vram_budget_gb: Option<f64>,
    pub failure_mode: Option<String>,
    pub routed_crafts: Vec<String>,
}

impl SomaTelemetry {
    pub fn from_json(v: &Value) -> Self {
        let s = |k: &str| v.get(k).and_then(Value::as_str).map(String::from);
        let failure_mode = v.get("failure_mode").and_then(|fm| {
            fm.as_str()
                .map(String::from)
                .or_else(|| Some(fm.to_string()).filter(|t| t != "null"))
        });
        let routed_crafts = v
            .get("routed_crafts")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(|item| item.as_str().map(String::from))
                    .collect()
            })
            .unwrap_or_default();
        Self {
            epoch_id: s("epoch_id"),
            budget_used: v.get("budget_used").and_then(Value::as_u64),
            pass_prob: v.get("pass_prob").and_then(Value::as_f64),
            epistemic_surprise: v.get("epistemic_surprise").and_then(Value::as_f64),
            egm_recall: v.get("egm_recall").and_then(Value::as_f64),
            drift: v.get("drift").and_then(Value::as_f64),
            vram_gb: v.get("vram_gb").and_then(Value::as_f64),
            vram_budget_gb: v.get("vram_budget_gb").and_then(Value::as_f64),
            failure_mode,
            routed_crafts,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessageWire {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Clone, Copy)]
pub struct ChatParams {
    pub temperature: f32,
    pub search_depth: u32,
    pub context_tokens: u32,
}

#[derive(Debug, Clone)]
pub struct ChatResponse {
    pub content: String,
    pub elapsed_ms: u64,
    pub completion_tokens: Option<u64>,
    pub predicted_tok_s: Option<f64>,
    pub telemetry: Option<SomaTelemetry>,
}

#[derive(Debug, Clone)]
pub struct HealthResult {
    pub ok: bool,
    pub epoch: Option<String>,
}

#[derive(Debug)]
pub enum AsyncEvent {
    Health(HealthResult),
    Models(Result<Vec<String>, String>),
    Chat(Result<ChatResponse, String>),
    SomaState(Result<Value, String>),
    FnordsOutput {
        label: String,
        result: Result<String, String>,
    },
}

/// Auto-discover an executable by explicit override, `PATH`, `~/.local/bin`,
/// `../../dist`, or `../../target/release`.
pub fn discover_binary(name: &str, override_path: &str) -> Option<PathBuf> {
    let trimmed = override_path.trim();
    if !trimmed.is_empty() {
        let p = PathBuf::from(trimmed);
        if p.is_file() {
            return Some(p);
        }
    }

    let exe_names: Vec<String> = if cfg!(target_os = "windows") && !name.ends_with(".exe") {
        vec![format!("{name}.exe"), name.to_string()]
    } else {
        vec![name.to_string()]
    };

    if let Some(path_var) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_var) {
            for exe in &exe_names {
                let candidate = dir.join(exe);
                if candidate.is_file() {
                    return Some(candidate);
                }
            }
        }
    }

    if let Some(home) = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")) {
        let local_bin = PathBuf::from(home).join(".local").join("bin");
        for exe in &exe_names {
            let candidate = local_bin.join(exe);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }

    let search_dirs: &[&str] = &[
        "../../target/release",
        "../../dist",
        "target/release",
        "dist",
    ];
    for base in search_dirs {
        for exe in &exe_names {
            let candidate = Path::new(base).join(exe);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }

    if let Ok(cur) = std::env::current_exe() {
        if let Some(parent) = cur.parent() {
            for exe in &exe_names {
                let sibling = parent.join(exe);
                if sibling.is_file() {
                    return Some(sibling);
                }
            }
            for ancestor in parent.ancestors().take(5) {
                for sub in ["target/release", "dist"] {
                    for exe in &exe_names {
                        let candidate = ancestor.join(sub).join(exe);
                        if candidate.is_file() {
                            return Some(candidate);
                        }
                    }
                }
            }
        }
    }

    None
}

/// Construct the argument vector for `zebra serve`.
pub fn build_zebra_args(model_path: &str, port: u16, bundle_path: &str) -> Vec<String> {
    let mut args = vec!["serve".to_string()];
    let model = model_path.trim();
    if !model.is_empty() {
        args.push(model.to_string());
    }
    args.push("--port".to_string());
    args.push(port.to_string());
    let bundle = bundle_path.trim();
    if !bundle.is_empty() {
        let crafts_dir = Path::new(bundle).join("crafts");
        if crafts_dir.is_dir() {
            args.push("--crafts".to_string());
            args.push(crafts_dir.to_string_lossy().into_owned());
        }
    }
    args
}

/// Construct the argument vector for `soma-daemon`.
pub fn build_soma_daemon_args(bundle_path: &str, port: u16, dim: usize) -> Vec<String> {
    let bundle = if bundle_path.trim().is_empty() {
        ".".to_string()
    } else {
        bundle_path.trim().to_string()
    };
    vec![
        "--bundle".to_string(),
        bundle,
        "--bind".to_string(),
        format!("127.0.0.1:{port}"),
        "--dim".to_string(),
        dim.max(1).to_string(),
    ]
}

fn pipe_reader_to_logs<R: std::io::Read + Send + 'static>(
    stream: R,
    source: &'static str,
    logs: Arc<Mutex<LogRing>>,
) {
    thread::spawn(move || {
        let reader = BufReader::new(stream);
        for line in reader.lines().map_while(Result::ok) {
            if let Ok(mut guard) = logs.lock() {
                guard.push(source, line);
            }
        }
    });
}

/// Manages local `zebra` and `soma-daemon` child processes with Drop cleanup.
pub struct ProcessManager {
    zebra: Option<Child>,
    soma_daemon: Option<Child>,
    pub logs: Arc<Mutex<LogRing>>,
}

impl Default for ProcessManager {
    fn default() -> Self {
        Self::new()
    }
}

impl ProcessManager {
    pub fn new() -> Self {
        Self {
            zebra: None,
            soma_daemon: None,
            logs: Arc::new(Mutex::new(LogRing::new(LOG_CAP))),
        }
    }

    pub fn push_log(&self, source: &str, msg: impl Into<String>) {
        if let Ok(mut guard) = self.logs.lock() {
            guard.push(source, msg);
        }
    }

    pub fn log_snapshot(&self) -> Vec<String> {
        self.logs.lock().map(|g| g.snapshot()).unwrap_or_default()
    }

    pub fn clear_logs(&self) {
        if let Ok(mut guard) = self.logs.lock() {
            guard.clear();
        }
    }

    fn refresh_child(slot: &mut Option<Child>, source: &str, logs: &Arc<Mutex<LogRing>>) -> bool {
        let Some(child) = slot.as_mut() else {
            return false;
        };
        match child.try_wait() {
            Ok(None) => true,
            Ok(Some(status)) => {
                if let Ok(mut g) = logs.lock() {
                    g.push(source, format!("exited with {status}"));
                }
                *slot = None;
                false
            }
            Err(e) => {
                if let Ok(mut g) = logs.lock() {
                    g.push(source, format!("process status error: {e}"));
                }
                *slot = None;
                false
            }
        }
    }

    pub fn zebra_running(&mut self) -> bool {
        Self::refresh_child(&mut self.zebra, "zebra", &self.logs)
    }

    pub fn soma_daemon_running(&mut self) -> bool {
        Self::refresh_child(&mut self.soma_daemon, "soma-daemon", &self.logs)
    }

    pub fn any_running(&mut self) -> bool {
        let z = self.zebra_running();
        let s = self.soma_daemon_running();
        z || s
    }

    pub fn start_zebra(
        &mut self,
        bin_override: &str,
        model_path: &str,
        port: u16,
        bundle_path: &str,
    ) -> Result<(), String> {
        if self.zebra_running() {
            return Ok(());
        }
        let Some(bin) = discover_binary("zebra", bin_override) else {
            let msg = "zebra binary not found (set path in Settings or add to PATH)".to_string();
            self.push_log("zebra", &msg);
            return Err(msg);
        };
        let args = build_zebra_args(model_path, port, bundle_path);
        self.push_log(
            "zebra",
            format!("starting {} {}", bin.display(), args.join(" ")),
        );
        let mut child = Command::new(&bin)
            .args(&args)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("failed to launch zebra: {e}"))?;
        if let Some(out) = child.stdout.take() {
            pipe_reader_to_logs(out, "zebra", Arc::clone(&self.logs));
        }
        if let Some(err) = child.stderr.take() {
            pipe_reader_to_logs(err, "zebra:err", Arc::clone(&self.logs));
        }
        self.zebra = Some(child);
        Ok(())
    }

    pub fn stop_zebra(&mut self) {
        if let Some(mut child) = self.zebra.take() {
            let _ = child.kill();
            let _ = child.wait();
            self.push_log("zebra", "stopped");
        }
    }

    pub fn start_soma_daemon(
        &mut self,
        bin_override: &str,
        bundle_path: &str,
        port: u16,
    ) -> Result<(), String> {
        if self.soma_daemon_running() {
            return Ok(());
        }
        let Some(bin) = discover_binary("soma-daemon", bin_override) else {
            let msg =
                "soma-daemon binary not found (build crates/soma-runtime or set path in Settings)"
                    .to_string();
            self.push_log("soma-daemon", &msg);
            return Err(msg);
        };
        let args = build_soma_daemon_args(bundle_path, port, 64);
        self.push_log(
            "soma-daemon",
            format!("starting {} {}", bin.display(), args.join(" ")),
        );
        let mut child = Command::new(&bin)
            .args(&args)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("failed to launch soma-daemon: {e}"))?;
        if let Some(out) = child.stdout.take() {
            pipe_reader_to_logs(out, "soma-daemon", Arc::clone(&self.logs));
        }
        if let Some(err) = child.stderr.take() {
            pipe_reader_to_logs(err, "soma-daemon:err", Arc::clone(&self.logs));
        }
        self.soma_daemon = Some(child);
        Ok(())
    }

    pub fn stop_soma_daemon(&mut self) {
        if let Some(mut child) = self.soma_daemon.take() {
            let _ = child.kill();
            let _ = child.wait();
            self.push_log("soma-daemon", "stopped");
        }
    }

    pub fn stop_all(&mut self) {
        self.stop_zebra();
        self.stop_soma_daemon();
    }
}

impl Drop for ProcessManager {
    fn drop(&mut self) {
        self.stop_all();
    }
}

fn http_agent(timeout_secs: u64) -> ureq::Agent {
    ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(4))
        .timeout(Duration::from_secs(timeout_secs))
        .build()
}

fn api_key_from_env(env_name: &str) -> Option<String> {
    let key = env_name.trim();
    if key.is_empty() {
        return None;
    }
    std::env::var(key).ok().filter(|v| !v.trim().is_empty())
}

fn with_auth(req: ureq::Request, api_key: Option<&str>) -> ureq::Request {
    match api_key {
        Some(k) => req.set("Authorization", &format!("Bearer {k}")),
        None => req,
    }
}

pub fn health_check_sync(base_url: &str, api_key_env: &str) -> HealthResult {
    let norm = normalize_base_url(base_url);
    if norm.is_empty() {
        return HealthResult {
            ok: false,
            epoch: None,
        };
    }
    let origin = norm.strip_suffix("/v1").unwrap_or(&norm);
    let key = api_key_from_env(api_key_env);
    let agent = http_agent(4);

    let health_url = format!("{origin}/health");
    if let Ok(resp) = with_auth(agent.get(&health_url), key.as_deref()).call() {
        let epoch = resp
            .into_json::<Value>()
            .ok()
            .and_then(|v| v.get("epoch_id").or_else(|| v.get("epoch")).cloned())
            .and_then(|v| {
                v.as_str()
                    .map(String::from)
                    .or_else(|| v.as_u64().map(|n| n.to_string()))
            });
        return HealthResult { ok: true, epoch };
    }

    let models_url = format!("{norm}/models");
    match with_auth(agent.get(&models_url), key.as_deref()).call() {
        Ok(_) => HealthResult {
            ok: true,
            epoch: None,
        },
        Err(_) => HealthResult {
            ok: false,
            epoch: None,
        },
    }
}

pub fn list_models_sync(base_url: &str, api_key_env: &str) -> Result<Vec<String>, String> {
    let norm = normalize_base_url(base_url);
    if norm.is_empty() {
        return Err("Base URL is empty".to_string());
    }
    let key = api_key_from_env(api_key_env);
    let agent = http_agent(10);
    let url = format!("{norm}/models");
    let resp = with_auth(agent.get(&url), key.as_deref())
        .call()
        .map_err(|e| format!("{url}: {e}"))?;
    let json: Value = resp.into_json().map_err(|e| format!("invalid JSON: {e}"))?;
    let models = json
        .get("data")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|m| m.get("id").and_then(Value::as_str).map(String::from))
                .collect()
        })
        .unwrap_or_default();
    Ok(models)
}

pub fn soma_state_sync(base_url: &str, api_key_env: &str) -> Result<Value, String> {
    let norm = normalize_base_url(base_url);
    if norm.is_empty() {
        return Err("Base URL is empty".to_string());
    }
    let key = api_key_from_env(api_key_env);
    let agent = http_agent(5);
    let url = format!("{norm}/soma/state");
    let resp = with_auth(agent.get(&url), key.as_deref())
        .call()
        .map_err(|e| format!("{url}: {e}"))?;
    resp.into_json::<Value>()
        .map_err(|e| format!("invalid JSON: {e}"))
}

/// Build the real `/v1/chat/completions` JSON request body carrying Studio fader parameters.
pub fn build_chat_payload(
    model: &str,
    messages: &[ChatMessageWire],
    params: ChatParams,
) -> Value {
    let model_name = if model.trim().is_empty() {
        "default"
    } else {
        model.trim()
    };
    serde_json::json!({
        "model": model_name,
        "messages": messages,
        "temperature": params.temperature,
        "best_of": params.search_depth,
        "max_tokens": params.context_tokens,
        "stream": false,
    })
}

pub fn chat_completion_sync(
    base_url: &str,
    model: &str,
    api_key_env: &str,
    messages: &[ChatMessageWire],
    params: ChatParams,
) -> Result<ChatResponse, String> {
    let norm = normalize_base_url(base_url);
    if norm.is_empty() {
        return Err("Base URL is empty".to_string());
    }
    let key = api_key_from_env(api_key_env);
    let agent = http_agent(120);
    let url = format!("{norm}/chat/completions");
    let payload = build_chat_payload(model, messages, params);

    let t0 = Instant::now();
    let resp = with_auth(
        agent.post(&url).set("Content-Type", "application/json"),
        key.as_deref(),
    )
    .send_json(payload)
    .map_err(|e| format!("{url}: {e}"))?;
    let elapsed_ms = t0.elapsed().as_millis() as u64;

    let body: Value = resp.into_json().map_err(|e| format!("invalid JSON: {e}"))?;
    let content = extract_assistant_content(&body)?;
    let completion_tokens = body
        .get("usage")
        .and_then(|u| u.get("completion_tokens"))
        .and_then(Value::as_u64);
    let predicted_tok_s = body
        .get("timings")
        .and_then(|t| t.get("predicted_per_second"))
        .and_then(Value::as_f64);
    let telemetry = body.get("soma_telemetry").map(SomaTelemetry::from_json);
    Ok(ChatResponse {
        content,
        elapsed_ms,
        completion_tokens,
        predicted_tok_s,
        telemetry,
    })
}

fn extract_assistant_content(body: &Value) -> Result<String, String> {
    if let Some(msg) = body
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|c| c.first())
        .and_then(|c| c.get("message"))
    {
        if let Some(text) = msg.get("content").and_then(Value::as_str) {
            return Ok(text.to_string());
        }
        if let Some(blocks) = msg.get("content").and_then(Value::as_array) {
            let mut joined = String::new();
            for b in blocks {
                if let Some(t) = b.get("text").and_then(Value::as_str) {
                    if !joined.is_empty() {
                        joined.push('\n');
                    }
                    joined.push_str(t);
                } else if let Some(t) = b.get("thinking").and_then(Value::as_str) {
                    if !joined.is_empty() {
                        joined.push('\n');
                    }
                    joined.push_str("<think>\n");
                    joined.push_str(t);
                    joined.push_str("\n</think>");
                }
            }
            if !joined.is_empty() {
                return Ok(joined);
            }
        }
    }
    if let Some(err) = body
        .get("error")
        .and_then(|e| e.get("message").or(Some(e)))
        .and_then(Value::as_str)
    {
        return Err(err.to_string());
    }
    Err("response contained no assistant message content".to_string())
}

pub fn spawn_health_check(
    base_url: String,
    api_key_env: String,
    tx: mpsc::Sender<AsyncEvent>,
    ctx: eframe::egui::Context,
) {
    thread::spawn(move || {
        let res = health_check_sync(&base_url, &api_key_env);
        let _ = tx.send(AsyncEvent::Health(res));
        ctx.request_repaint();
    });
}

pub fn spawn_list_models(
    base_url: String,
    api_key_env: String,
    tx: mpsc::Sender<AsyncEvent>,
    ctx: eframe::egui::Context,
) {
    thread::spawn(move || {
        let res = list_models_sync(&base_url, &api_key_env);
        let _ = tx.send(AsyncEvent::Models(res));
        ctx.request_repaint();
    });
}

pub fn spawn_soma_state(
    base_url: String,
    api_key_env: String,
    tx: mpsc::Sender<AsyncEvent>,
    ctx: eframe::egui::Context,
) {
    thread::spawn(move || {
        let res = soma_state_sync(&base_url, &api_key_env);
        let _ = tx.send(AsyncEvent::SomaState(res));
        ctx.request_repaint();
    });
}

pub fn spawn_chat_completion(
    base_url: String,
    model: String,
    api_key_env: String,
    messages: Vec<ChatMessageWire>,
    params: ChatParams,
    tx: mpsc::Sender<AsyncEvent>,
    ctx: eframe::egui::Context,
) {
    thread::spawn(move || {
        let res = chat_completion_sync(&base_url, &model, &api_key_env, &messages, params);
        let _ = tx.send(AsyncEvent::Chat(res));
        ctx.request_repaint();
    });
}

/// Run a `fnords` CLI subcommand on a background thread and return stdout/stderr.
pub fn spawn_fnords_command(
    label: String,
    bin_override: String,
    args: Vec<String>,
    tx: mpsc::Sender<AsyncEvent>,
    ctx: eframe::egui::Context,
) {
    thread::spawn(move || {
        let result = (|| -> Result<String, String> {
            let Some(bin) = discover_binary("fnords", &bin_override) else {
                return Err("fnords binary not found".to_string());
            };
            let output = Command::new(&bin)
                .args(&args)
                .output()
                .map_err(|e| format!("failed to run {}: {e}", bin.display()))?;
            let mut text = String::new();
            let out = String::from_utf8_lossy(&output.stdout);
            let err = String::from_utf8_lossy(&output.stderr);
            if !out.trim().is_empty() {
                text.push_str(out.trim_end());
            }
            if !err.trim().is_empty() {
                if !text.is_empty() {
                    text.push('\n');
                }
                text.push_str(err.trim_end());
            }
            if output.status.success() {
                Ok(if text.is_empty() {
                    format!("{} succeeded (exit 0)", bin.display())
                } else {
                    text
                })
            } else {
                Err(format!(
                    "exit {}: {}",
                    output.status,
                    if text.is_empty() { "no output" } else { &text }
                ))
            }
        })();
        let _ = tx.send(AsyncEvent::FnordsOutput { label, result });
        ctx.request_repaint();
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn log_ring_respects_capacity() {
        let mut ring = LogRing::new(3);
        ring.push("zebra", "one");
        ring.push("zebra", "two");
        ring.push("zebra", "three");
        ring.push("zebra", "four");
        assert_eq!(ring.len(), 3);
        let snap = ring.snapshot();
        assert_eq!(snap[0], "[zebra] two");
        assert_eq!(snap[2], "[zebra] four");
    }

    #[test]
    fn telemetry_history_ring_and_empty_honesty() {
        let mut h = TelemetryHistory::new(3);
        assert!(h.tok_s.last().is_none());
        assert!(h.critic.last().is_none());
        assert!(h.surprise.last().is_none());
        assert!(h.egm_recall.last().is_none());
        assert!(h.drift.last().is_none());
        assert!(h.vram_fraction().is_none());

        h.tok_s.push(10.0);
        h.tok_s.push(20.0);
        h.tok_s.push(30.0);
        h.tok_s.push(f32::NAN); // ignored
        h.tok_s.push(40.0);
        assert_eq!(h.tok_s.len(), 3);
        assert_eq!(h.tok_s.as_vec(), vec![20.0, 30.0, 40.0]);
        assert_eq!(h.tok_s.last(), Some(40.0));

        let resp = ChatResponse {
            content: "hello".to_string(),
            elapsed_ms: 500,
            completion_tokens: Some(30),
            predicted_tok_s: None,
            telemetry: Some(SomaTelemetry {
                epoch_id: Some("epoch_0002".to_string()),
                pass_prob: Some(0.94),
                epistemic_surprise: Some(0.12),
                egm_recall: Some(0.992),
                drift: Some(0.02),
                vram_gb: Some(3.1),
                vram_budget_gb: Some(8.0),
                ..Default::default()
            }),
        };
        h.record_chat(&resp);
        assert!((h.tok_s.last().unwrap() - 60.0).abs() < 0.01);
        assert!((h.critic.last().unwrap() - 0.94).abs() < 1e-4);
        assert!((h.surprise.last().unwrap() - 0.12).abs() < 1e-4);
        assert!((h.egm_recall.last().unwrap() - 0.992).abs() < 1e-4);
        assert!((h.drift.last().unwrap() - 0.02).abs() < 1e-4);
        assert!((h.vram_fraction().unwrap() - (3.1 / 8.0)).abs() < 1e-4);

        h.clear();
        assert!(h.tok_s.last().is_none());
        assert!(h.vram_fraction().is_none());
    }

    #[test]
    fn chat_payload_includes_fader_params() {
        let msgs = vec![ChatMessageWire {
            role: "user".to_string(),
            content: "hi".to_string(),
        }];
        let body = build_chat_payload(
            "Qwen3-1.7B",
            &msgs,
            ChatParams {
                temperature: 0.4,
                search_depth: 6,
                context_tokens: 8192,
            },
        );
        assert_eq!(body["model"], "Qwen3-1.7B");
        assert!((body["temperature"].as_f64().unwrap() - 0.4).abs() < 1e-5);
        assert_eq!(body["best_of"], 6);
        assert_eq!(body["max_tokens"], 8192);
        assert_eq!(body["stream"], false);
    }

    #[test]
    fn zebra_and_soma_daemon_command_builders() {
        let z = build_zebra_args("/models/qwen.gguf", 8081, "");
        assert_eq!(z, vec!["serve", "/models/qwen.gguf", "--port", "8081"]);

        let s = build_soma_daemon_args("/tmp/my.soma", 8090, 64);
        assert_eq!(
            s,
            vec![
                "--bundle",
                "/tmp/my.soma",
                "--bind",
                "127.0.0.1:8090",
                "--dim",
                "64"
            ]
        );

        let s_default = build_soma_daemon_args("  ", 8088, 0);
        assert_eq!(
            s_default,
            vec!["--bundle", ".", "--bind", "127.0.0.1:8088", "--dim", "1"]
        );
    }

    #[test]
    fn parse_soma_telemetry_json() {
        let val = serde_json::json!({
            "choices": [{
                "message": { "role": "assistant", "content": "ok" }
            }],
            "model": "soma-online",
            "soma_telemetry": {
                "trace_id": "abc123",
                "epoch_id": "epoch_0003",
                "budget_used": 2,
                "pass_prob": 0.91,
                "epistemic_surprise": 0.14,
                "egm_recall": 0.985,
                "drift": 0.03,
                "vram_gb": 3.2,
                "vram_budget_gb": 8.0,
                "failure_mode": "none",
                "routed_crafts": ["rust-fix", "syntax"]
            }
        });
        let content = extract_assistant_content(&val).expect("content");
        assert_eq!(content, "ok");
        let tel = SomaTelemetry::from_json(val.get("soma_telemetry").unwrap());
        assert_eq!(tel.epoch_id.as_deref(), Some("epoch_0003"));
        assert_eq!(tel.budget_used, Some(2));
        assert_eq!(tel.egm_recall, Some(0.985));
        assert_eq!(tel.drift, Some(0.03));
        assert_eq!(tel.vram_gb, Some(3.2));
        assert_eq!(tel.routed_crafts, vec!["rust-fix", "syntax"]);
    }
}
