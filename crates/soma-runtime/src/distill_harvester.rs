// SPDX-License-Identifier: Apache-2.0
//! Pure-Rust MCP & Git Trace Harvester and Skeletonizer.
//!
//! Collects verified counterfactual repair pairs from live MCP tool sessions
//! (`McpFlightRecorder`) and read-only git commit history (`GitDiffInvariantMiner`),
//! compresses traces into minimal deterministic repair skeletons (`skeletonize_trace`),
//! and persists BLAKE3-addressed JSONL datasets for offline distillation.

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;
use std::process::Command;

use anyhow::Context;
use serde::{Deserialize, Serialize};
use soma_core::blake3;
use soma_core::bundle::hash_string;

/// Canonical output filename inside `out_raw_dir` for harvested counterfactual traces.
pub const HARVESTED_TRACES_FILENAME: &str = "harvested_traces.jsonl";

/// Verified counterfactual repair pair extracted from an MCP session or git fix commit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CounterfactualRepairPair {
    pub pair_id: String,
    pub source_kind: String,
    pub domain: String,
    pub broken_state: String,
    pub error_trace: String,
    pub verified_fix: String,
    pub skeleton_fix: String,
    pub compression_ratio: f32,
    pub digest: String,
}

/// Recorded single MCP tool invocation captured by [`McpFlightRecorder`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct McpToolCall {
    pub seq: usize,
    pub tool_name: String,
    pub args: serde_json::Value,
    pub result: serde_json::Value,
    pub ok: bool,
}

/// Session-scoped flight recorder that captures MCP tool calls and atomically
/// persists verified sessions as JSONL [`CounterfactualRepairPair`] records.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct McpFlightRecorder {
    pub calls: Vec<McpToolCall>,
}

impl McpFlightRecorder {
    /// Construct an empty [`McpFlightRecorder`].
    pub fn new() -> Self {
        Self { calls: Vec::new() }
    }

    /// Record a single MCP tool invocation into the current session buffer.
    pub fn record_call(
        &mut self,
        tool_name: &str,
        args: serde_json::Value,
        result: serde_json::Value,
        ok: bool,
    ) {
        let seq = self.calls.len();
        self.calls.push(McpToolCall {
            seq,
            tool_name: tool_name.to_string(),
            args,
            result,
            ok,
        });
    }

    /// Return a read-only slice of all recorded calls in the current session.
    pub fn calls(&self) -> &[McpToolCall] {
        &self.calls
    }

    /// Clear all buffered tool calls without writing to disk.
    pub fn clear(&mut self) {
        self.calls.clear();
    }

    /// Finalize the current session under fail-closed verifier gating.
    ///
    /// - When `verifier_passed == false`, clears the buffer, writes NOTHING, and
    ///   returns `Ok(None)`.
    /// - When `verifier_passed == true`, serializes and skeletonizes the trace,
    ///   computes its BLAKE3 digest, atomically appends a JSONL line to
    ///   `<out_raw_dir>/harvested_traces.jsonl`, and returns `Ok(Some(pair))`.
    pub fn finalize_session(
        &mut self,
        initial_state: &str,
        verifier_passed: bool,
        error_trace: &str,
        out_raw_dir: &Path,
        domain: &str,
    ) -> anyhow::Result<Option<CounterfactualRepairPair>> {
        if !verifier_passed {
            self.calls.clear();
            return Ok(None);
        }

        let mut raw_lines = Vec::with_capacity(self.calls.len());
        for call in &self.calls {
            let record = serde_json::json!({
                "seq": call.seq,
                "tool": call.tool_name,
                "args": call.args,
                "result": call.result,
                "ok": call.ok,
            });
            raw_lines.push(
                serde_json::to_string(&record)
                    .context("failed to serialize MCP tool call record")?,
            );
        }

        let verified_fix = raw_lines.join("\n");
        let (skeleton_fix, compression_ratio) = skeletonize_trace(&verified_fix);
        let source_kind = "mcp_session";
        let digest = compute_pair_digest(
            source_kind,
            domain,
            initial_state,
            error_trace,
            &verified_fix,
            &skeleton_fix,
        );
        let short_hex = digest.strip_prefix("blake3:").unwrap_or(&digest);
        let prefix_len = short_hex.len().min(16);
        let pair_id = format!("mcp:{}", &short_hex[..prefix_len]);

        let pair = CounterfactualRepairPair {
            pair_id,
            source_kind: source_kind.to_string(),
            domain: domain.to_string(),
            broken_state: initial_state.to_string(),
            error_trace: error_trace.to_string(),
            verified_fix,
            skeleton_fix,
            compression_ratio,
            digest,
        };

        append_pair_jsonl(out_raw_dir, &pair)?;
        self.calls.clear();

        Ok(Some(pair))
    }
}

/// Read-only git history miner that extracts `fix:` / `fix(` / `bugfix` commits
/// into [`CounterfactualRepairPair`] records.
pub struct GitDiffInvariantMiner;

impl GitDiffInvariantMiner {
    /// Parse unified diff text for a fix commit into a [`CounterfactualRepairPair`].
    ///
    /// Extracts `-` lines (excluding `---` headers) as `broken_state` and `+` lines
    /// (excluding `+++` headers) as `verified_fix`, compresses `verified_fix` with
    /// [`skeletonize_trace`], and computes a BLAKE3 `digest`.
    pub fn parse_diff_text_to_pair(
        commit_sha: &str,
        subject: &str,
        diff_text: &str,
    ) -> CounterfactualRepairPair {
        let mut broken_lines = Vec::new();
        let mut fixed_lines = Vec::new();

        for line in diff_text.lines() {
            if line.starts_with('-') && !line.starts_with("---") {
                broken_lines.push(&line[1..]);
            } else if line.starts_with('+') && !line.starts_with("+++") {
                fixed_lines.push(&line[1..]);
            }
        }

        let broken_state = broken_lines.join("\n");
        let verified_fix = fixed_lines.join("\n");
        let (skeleton_fix, compression_ratio) = skeletonize_trace(&verified_fix);
        let source_kind = "git_commit";
        let domain = infer_domain_from_diff(diff_text);
        let error_trace = subject.trim().to_string();
        let digest = compute_pair_digest(
            source_kind,
            &domain,
            &broken_state,
            &error_trace,
            &verified_fix,
            &skeleton_fix,
        );
        let clean_sha = commit_sha.trim();
        let pair_id = format!("git:{clean_sha}");

        CounterfactualRepairPair {
            pair_id,
            source_kind: source_kind.to_string(),
            domain,
            broken_state,
            error_trace,
            verified_fix,
            skeleton_fix,
            compression_ratio,
            digest,
        }
    }

    /// Execute read-only `git -C <repo> log` and `git -C <repo> show` to mine up to
    /// `max_commits` commits matching `fix:`, `fix(`, or `bugfix`.
    ///
    /// Returns an empty `Vec` gracefully if `repo_path` is missing, not a git
    /// repository, or contains no reachable commits.
    pub fn mine_fix_commits(
        repo_path: &Path,
        max_commits: usize,
    ) -> anyhow::Result<Vec<CounterfactualRepairPair>> {
        if max_commits == 0 || !repo_path.exists() {
            return Ok(Vec::new());
        }

        let scan_limit = max_commits.saturating_mul(50).clamp(200, 5000).to_string();
        let log_out = Command::new("git")
            .arg("-C")
            .arg(repo_path)
            .args(["log", "-n", &scan_limit, "--format=%H\t%s"])
            .output()
            .with_context(|| format!("failed to invoke git log on {}", repo_path.display()))?;

        if !log_out.status.success() {
            return Ok(Vec::new());
        }

        let stdout = String::from_utf8_lossy(&log_out.stdout);
        let mut pairs = Vec::new();

        for entry in stdout.lines() {
            if pairs.len() >= max_commits {
                break;
            }
            let Some((sha, subject)) = entry.split_once('\t') else {
                continue;
            };
            if !is_fix_commit_subject(subject) {
                continue;
            }

            let show_out = Command::new("git")
                .arg("-C")
                .arg(repo_path)
                .args(["show", "--format=", "--patch", "--unified=3", sha.trim()])
                .output()
                .with_context(|| {
                    format!("failed to invoke git show {sha} on {}", repo_path.display())
                })?;

            if !show_out.status.success() {
                continue;
            }

            let diff_text = String::from_utf8_lossy(&show_out.stdout);
            let pair = Self::parse_diff_text_to_pair(sha.trim(), subject.trim(), &diff_text);
            if pair.broken_state.is_empty() && pair.verified_fix.is_empty() {
                continue;
            }
            pairs.push(pair);
        }

        Ok(pairs)
    }
}

/// Structured System-2 reasoning ledger block emitted under `<trace>...</trace>`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TraceBlock {
    pub goal: String,
    pub constraints: String,
    pub hypotheses: Vec<String>,
    pub plan: String,
    pub verify_cmd: String,
}

/// Structured counterfactual repair block emitted under `<repair>...</repair>`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RepairBlock {
    pub error_signature: String,
    pub root_cause: String,
    pub delta: String,
}

/// Parsed `<trace>` and `<repair>` decision ledger extracted from a transcript.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DecisionLedger {
    pub traces: Vec<TraceBlock>,
    pub repairs: Vec<RepairBlock>,
}

#[derive(Debug, Clone)]
enum LedgerEvent {
    Trace(TraceBlock),
    Repair(RepairBlock),
}

/// Extract all `<trace>...</trace>` and `<repair>...</repair>` blocks and their
/// inner XML-like fields from a raw session transcript in pure Rust.
pub fn parse_decision_ledger(transcript: &str) -> DecisionLedger {
    let events = parse_decision_events(transcript);
    let mut ledger = DecisionLedger::default();
    for event in events {
        match event {
            LedgerEvent::Trace(trace) => ledger.traces.push(trace),
            LedgerEvent::Repair(repair) => ledger.repairs.push(repair),
        }
    }
    ledger
}

/// Convert `<repair>` blocks (paired with their preceding `<trace>` constraints/goal
/// when present) and standalone `<trace>` blocks (with `<constraints>` and `<plan>`)
/// into BLAKE3-addressed [`CounterfactualRepairPair`] records.
pub fn decision_ledger_to_pairs(transcript: &str, domain: &str) -> Vec<CounterfactualRepairPair> {
    let events = parse_decision_events(transcript);
    let resolved_domain = domain.trim().to_string();
    let mut pairs = Vec::new();
    let mut last_trace: Option<&TraceBlock> = None;

    for (idx, event) in events.iter().enumerate() {
        match event {
            LedgerEvent::Trace(trace) => {
                last_trace = Some(trace);
                let followed_by_repair = matches!(events.get(idx + 1), Some(LedgerEvent::Repair(_)));
                if !followed_by_repair
                    && !trace.constraints.trim().is_empty()
                    && !trace.plan.trim().is_empty()
                {
                    let mut ctx_parts = Vec::new();
                    if !trace.goal.is_empty() {
                        ctx_parts.push(format!("goal: {}", trace.goal));
                    }
                    ctx_parts.push(format!("constraints: {}", trace.constraints));
                    if !trace.verify_cmd.is_empty() {
                        ctx_parts.push(format!("verify_cmd: {}", trace.verify_cmd));
                    }
                    let error_trace = ctx_parts.join("\n");
                    let broken_state = String::new();
                    let verified_fix = trace.plan.clone();
                    let (skeleton_fix, compression_ratio) = skeletonize_trace(&verified_fix);
                    let source_kind = "decision_trace";
                    let digest = compute_pair_digest(
                        source_kind,
                        &resolved_domain,
                        &broken_state,
                        &error_trace,
                        &verified_fix,
                        &skeleton_fix,
                    );
                    let short_hex = digest.strip_prefix("blake3:").unwrap_or(&digest);
                    let prefix_len = short_hex.len().min(16);
                    let pair_id = format!("trace:{}", &short_hex[..prefix_len]);

                    pairs.push(CounterfactualRepairPair {
                        pair_id,
                        source_kind: source_kind.to_string(),
                        domain: resolved_domain.clone(),
                        broken_state,
                        error_trace,
                        verified_fix,
                        skeleton_fix,
                        compression_ratio,
                        digest,
                    });
                }
            }
            LedgerEvent::Repair(repair) => {
                if repair.error_signature.trim().is_empty()
                    && repair.root_cause.trim().is_empty()
                    && repair.delta.trim().is_empty()
                {
                    continue;
                }
                let broken_state = repair.root_cause.clone();
                let mut err_parts = Vec::new();
                if !repair.error_signature.is_empty() {
                    err_parts.push(repair.error_signature.clone());
                }
                if let Some(trace) = last_trace {
                    if !trace.goal.is_empty() {
                        err_parts.push(format!("goal: {}", trace.goal));
                    }
                    if !trace.constraints.is_empty() {
                        err_parts.push(format!("constraints: {}", trace.constraints));
                    }
                }
                let error_trace = err_parts.join("\n");
                let verified_fix = repair.delta.clone();
                let (skeleton_fix, compression_ratio) = skeletonize_trace(&verified_fix);
                let source_kind = "decision_repair";
                let digest = compute_pair_digest(
                    source_kind,
                    &resolved_domain,
                    &broken_state,
                    &error_trace,
                    &verified_fix,
                    &skeleton_fix,
                );
                let short_hex = digest.strip_prefix("blake3:").unwrap_or(&digest);
                let prefix_len = short_hex.len().min(16);
                let pair_id = format!("repair:{}", &short_hex[..prefix_len]);

                pairs.push(CounterfactualRepairPair {
                    pair_id,
                    source_kind: source_kind.to_string(),
                    domain: resolved_domain.clone(),
                    broken_state,
                    error_trace,
                    verified_fix,
                    skeleton_fix,
                    compression_ratio,
                    digest,
                });
            }
        }
    }

    pairs
}

fn parse_decision_events(transcript: &str) -> Vec<LedgerEvent> {
    const TRACE_OPEN: &str = "<trace>";
    const TRACE_CLOSE: &str = "</trace>";
    const REPAIR_OPEN: &str = "<repair>";
    const REPAIR_CLOSE: &str = "</repair>";

    let mut events = Vec::new();
    let mut cursor = 0usize;

    while cursor < transcript.len() {
        let rest = &transcript[cursor..];
        let next_trace = rest.find(TRACE_OPEN).map(|off| cursor + off);
        let next_repair = rest.find(REPAIR_OPEN).map(|off| cursor + off);

        let next_is_trace = match (next_trace, next_repair) {
            (None, None) => break,
            (Some(_), None) => true,
            (None, Some(_)) => false,
            (Some(t_pos), Some(r_pos)) => t_pos < r_pos,
        };

        if next_is_trace {
            let t_pos = next_trace.expect("trace position must exist");
            let body_start = t_pos + TRACE_OPEN.len();
            if let Some(close_rel) = transcript[body_start..].find(TRACE_CLOSE) {
                let body = &transcript[body_start..body_start + close_rel];
                events.push(LedgerEvent::Trace(parse_trace_block(body)));
                cursor = body_start + close_rel + TRACE_CLOSE.len();
            } else {
                cursor = body_start;
            }
        } else {
            let r_pos = next_repair.expect("repair position must exist");
            let body_start = r_pos + REPAIR_OPEN.len();
            if let Some(close_rel) = transcript[body_start..].find(REPAIR_CLOSE) {
                let body = &transcript[body_start..body_start + close_rel];
                events.push(LedgerEvent::Repair(parse_repair_block(body)));
                cursor = body_start + close_rel + REPAIR_CLOSE.len();
            } else {
                cursor = body_start;
            }
        }
    }

    events
}

fn parse_trace_block(body: &str) -> TraceBlock {
    TraceBlock {
        goal: extract_inner_tag(body, "goal"),
        constraints: extract_inner_tag(body, "constraints"),
        hypotheses: extract_hypotheses(body),
        plan: extract_inner_tag(body, "plan"),
        verify_cmd: extract_inner_tag(body, "verify_cmd"),
    }
}

fn parse_repair_block(body: &str) -> RepairBlock {
    RepairBlock {
        error_signature: extract_inner_tag(body, "error_signature"),
        root_cause: extract_inner_tag(body, "root_cause"),
        delta: extract_inner_tag(body, "delta"),
    }
}

fn extract_inner_tag(block: &str, tag: &str) -> String {
    let open = format!("<{tag}>");
    let close = format!("</{tag}>");
    let Some(start_rel) = block.find(&open) else {
        return String::new();
    };
    let content_start = start_rel + open.len();
    let Some(end_rel) = block[content_start..].find(&close) else {
        return String::new();
    };
    block[content_start..content_start + end_rel]
        .trim()
        .to_string()
}

fn extract_repeated_inner_tag(text: &str, tag: &str) -> Vec<String> {
    let open = format!("<{tag}>");
    let close = format!("</{tag}>");
    let mut out = Vec::new();
    let mut cursor = 0usize;
    while let Some(start_rel) = text[cursor..].find(&open) {
        let content_start = cursor + start_rel + open.len();
        let Some(end_rel) = text[content_start..].find(&close) else {
            break;
        };
        let val = text[content_start..content_start + end_rel].trim();
        if !val.is_empty() {
            out.push(val.to_string());
        }
        cursor = content_start + end_rel + close.len();
    }
    out
}

fn extract_hypotheses(body: &str) -> Vec<String> {
    let raw = extract_inner_tag(body, "hypotheses");
    let sub_tags = extract_repeated_inner_tag(if raw.is_empty() { body } else { &raw }, "hypothesis");
    if !sub_tags.is_empty() {
        return sub_tags;
    }
    if raw.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    for line in raw.lines() {
        let stripped = strip_list_marker(line.trim());
        if !stripped.is_empty() {
            out.push(stripped.to_string());
        }
    }
    out
}

fn strip_list_marker(line: &str) -> &str {
    let trimmed = line.trim();
    for prefix in ["- [ ] ", "- [x] ", "- [X] ", "- ", "* ", "• "] {
        if let Some(rest) = trimmed.strip_prefix(prefix) {
            return rest.trim();
        }
    }
    let bytes = trimmed.as_bytes();
    let mut digits = 0usize;
    while digits < bytes.len() && bytes[digits].is_ascii_digit() {
        digits += 1;
    }
    if digits > 0 && digits < bytes.len() && matches!(bytes[digits], b'.' | b')') {
        return trimmed[digits + 1..].trim();
    }
    trimmed
}

/// Compress a raw trace or patch into its minimal deterministic skeleton.
///
/// Strips:
/// - Conversational chatter (`"Sure!"`, `"Let me"`, `"I think"`, `"Here is"`),
/// - Blank and comment-only filler lines,
/// - No-op calls (`ping`, `noop`, `redraw_timer`),
/// - Failed tool lines (`ok=false` / `"ok": false`),
/// - Redundant exploratory reads (`get_*`, `list_*`, `inspect_*`) whenever at least
///   one mutating action exists in the remaining trace,
/// - Consecutive overwritten assignments to the same target symbol or key.
///
/// Returns `(skeleton, compression_ratio)` where
/// `compression_ratio = raw_trace.len() as f32 / skeleton.len().max(1) as f32`.
pub fn skeletonize_trace(raw_trace: &str) -> (String, f32) {
    #[derive(Debug)]
    struct CandidateLine<'a> {
        text: &'a str,
        tool_name: Option<String>,
        is_exploratory_read: bool,
    }

    let mut stage1 = Vec::new();
    let mut has_mutating_action = false;

    for raw_line in raw_trace.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() || is_comment_only(trimmed) || is_conversational_chatter(trimmed) {
            continue;
        }
        if is_failed_tool_line(trimmed) {
            continue;
        }

        let tool_name = extract_tool_name(trimmed);
        if let Some(ref name) = tool_name {
            if is_noop_tool(name) {
                continue;
            }
        }

        let is_exploratory_read = tool_name
            .as_deref()
            .is_some_and(is_exploratory_read_tool);

        if !is_exploratory_read {
            has_mutating_action = true;
        }

        stage1.push(CandidateLine {
            text: trimmed,
            tool_name,
            is_exploratory_read,
        });
    }

    let mut kept: Vec<&str> = Vec::with_capacity(stage1.len());
    let mut last_assignment_target: Option<String> = None;

    for candidate in stage1 {
        if has_mutating_action && candidate.is_exploratory_read {
            continue;
        }
        if candidate.tool_name.as_deref().is_some_and(is_noop_tool) {
            continue;
        }

        let current_target = extract_assignment_target(candidate.text);
        if let (Some(prev), Some(curr)) = (&last_assignment_target, &current_target) {
            if prev == curr {
                kept.pop();
            }
        }
        last_assignment_target = current_target;
        kept.push(candidate.text);
    }

    let skeleton = kept.join("\n");
    let compression_ratio = raw_trace.len() as f32 / skeleton.len().max(1) as f32;
    (skeleton, compression_ratio)
}

fn compute_pair_digest(
    source_kind: &str,
    domain: &str,
    broken_state: &str,
    error_trace: &str,
    verified_fix: &str,
    skeleton_fix: &str,
) -> String {
    let parts = [
        source_kind,
        domain,
        broken_state,
        error_trace,
        verified_fix,
        skeleton_fix,
    ];
    let total_len: usize = parts.iter().map(|p| 8 + p.len()).sum();
    let mut payload = Vec::with_capacity(total_len);
    for part in parts {
        payload.extend_from_slice(&(part.len() as u64).to_le_bytes());
        payload.extend_from_slice(part.as_bytes());
    }
    let raw_digest = blake3::hash(&payload);
    hash_string(&raw_digest)
}

fn append_pair_jsonl(out_raw_dir: &Path, pair: &CounterfactualRepairPair) -> anyhow::Result<()> {
    fs::create_dir_all(out_raw_dir).with_context(|| {
        format!(
            "failed to create harvested traces directory {}",
            out_raw_dir.display()
        )
    })?;

    let target = out_raw_dir.join(HARVESTED_TRACES_FILENAME);
    let mut line = serde_json::to_string(pair)
        .context("failed to serialize CounterfactualRepairPair")?;
    line.push('\n');

    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&target)
        .with_context(|| format!("failed to open harvested traces file {}", target.display()))?;
    file.write_all(line.as_bytes())
        .with_context(|| format!("failed to append pair to {}", target.display()))?;
    file.flush()
        .with_context(|| format!("failed to flush harvested traces file {}", target.display()))?;
    file.sync_data()
        .with_context(|| format!("failed to sync harvested traces file {}", target.display()))?;

    Ok(())
}

fn is_comment_only(trimmed: &str) -> bool {
    trimmed.starts_with("//")
        || (trimmed.starts_with('#')
            && !trimmed.starts_with("#[")
            && !trimmed.starts_with("#!["))
        || trimmed.starts_with("/*")
        || trimmed.starts_with("*/")
        || (trimmed.starts_with('*')
            && !trimmed.starts_with("*mut ")
            && !trimmed.starts_with("*const "))
        || trimmed.starts_with("-- ")
        || trimmed == "--"
}

fn is_conversational_chatter(trimmed: &str) -> bool {
    let lower = trimmed.to_ascii_lowercase();
    let body = strip_speaker_tag(&lower);

    let chatter_prefixes = [
        "sure!",
        "sure,",
        "let me",
        "i think",
        "here is",
        "here's",
        "certainly!",
        "of course!",
    ];

    if chatter_prefixes.iter().any(|p| body.starts_with(p)) {
        return true;
    }

    let looks_structured = trimmed.starts_with('{')
        || trimmed.starts_with('[')
        || trimmed.contains('=')
        || trimmed.contains(';')
        || trimmed.contains("->")
        || trimmed.contains("=>");

    if !looks_structured {
        let prose_markers = ["sure!", "let me ", "i think ", "here is "];
        if prose_markers.iter().any(|m| body.contains(m)) {
            return true;
        }
    }

    false
}

fn strip_speaker_tag(lower: &str) -> &str {
    for prefix in ["assistant:", "agent:", "model:", "thought:", "user:"] {
        if let Some(rest) = lower.strip_prefix(prefix) {
            return rest.trim_start();
        }
    }
    lower
}

fn is_failed_tool_line(trimmed: &str) -> bool {
    let lower = trimmed.to_ascii_lowercase();
    let compact: String = lower.chars().filter(|c| !c.is_whitespace()).collect();
    compact.contains("\"ok\":false")
        || compact.contains("'ok':false")
        || has_kv_token(&compact, "ok=false")
        || has_kv_token(&compact, "ok:false")
}

fn has_kv_token(compact: &str, needle: &str) -> bool {
    let bytes = compact.as_bytes();
    let mut start = 0;
    while let Some(rel_idx) = compact[start..].find(needle) {
        let idx = start + rel_idx;
        let left_ok = idx == 0 || !is_ident_byte(bytes[idx - 1]);
        let end = idx + needle.len();
        let right_ok = end == bytes.len() || !is_ident_byte(bytes[end]);
        if left_ok && right_ok {
            return true;
        }
        start = end;
    }
    false
}

fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn extract_tool_name(trimmed: &str) -> Option<String> {
    if let Some(name) = extract_json_string_field(trimmed, &["\"tool\"", "\"tool_name\"", "\"name\""])
    {
        return Some(name);
    }

    if let Some(name) = extract_kv_tool_name(trimmed) {
        return Some(name);
    }

    let after_call = trimmed
        .strip_prefix("call ")
        .or_else(|| trimmed.strip_prefix("CALL "))
        .unwrap_or(trimmed)
        .trim_start();

    if let Some(paren_idx) = after_call.find('(') {
        let head = after_call[..paren_idx].trim();
        if !head.is_empty()
            && head.bytes().all(is_ident_byte)
            && !matches!(
                head,
                "fn" | "if" | "while" | "for" | "match" | "return" | "def" | "sizeof"
            )
        {
            return Some(head.to_string());
        }
    }

    let first_word = after_call
        .split(|c: char| c.is_whitespace() || c == ':' || c == ';')
        .next()
        .unwrap_or("");
    if is_noop_tool(first_word) {
        return Some(first_word.to_string());
    }

    None
}

fn extract_json_string_field(trimmed: &str, keys: &[&str]) -> Option<String> {
    if !trimmed.starts_with('{') {
        return None;
    }
    let lower = trimmed.to_ascii_lowercase();
    for key in keys {
        if let Some(key_pos) = lower.find(key) {
            let after_key = trimmed[key_pos + key.len()..].trim_start();
            let Some(after_colon) = after_key.strip_prefix(':') else {
                continue;
            };
            let after_colon = after_colon.trim_start();
            if let Some(rest) = after_colon.strip_prefix('"') {
                if let Some(end_quote) = rest.find('"') {
                    let val = &rest[..end_quote];
                    if !val.is_empty() {
                        return Some(val.to_string());
                    }
                }
            }
        }
    }
    None
}

fn extract_kv_tool_name(trimmed: &str) -> Option<String> {
    let lower = trimmed.to_ascii_lowercase();
    for prefix in ["tool_name=", "tool="] {
        let mut offset = 0;
        while let Some(rel) = lower[offset..].find(prefix) {
            let idx = offset + rel;
            let boundary_ok = idx == 0 || !is_ident_byte(lower.as_bytes()[idx - 1]);
            if boundary_ok {
                let raw_val = trimmed[idx + prefix.len()..].trim_start();
                let val = raw_val
                    .trim_start_matches(['"', '\''])
                    .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                    .next()
                    .unwrap_or("");
                if !val.is_empty() {
                    return Some(val.to_string());
                }
            }
            offset = idx + prefix.len();
        }
    }
    None
}

fn is_noop_tool(name: &str) -> bool {
    matches!(
        name.to_ascii_lowercase().as_str(),
        "ping" | "noop" | "redraw_timer"
    )
}

fn is_exploratory_read_tool(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.starts_with("get_") || lower.starts_with("list_") || lower.starts_with("inspect_")
}

fn extract_assignment_target(trimmed: &str) -> Option<String> {
    if trimmed.starts_with('{') || trimmed.starts_with('[') {
        return None;
    }

    let bytes = trimmed.as_bytes();
    let mut eq_idx = None;
    for (i, &b) in bytes.iter().enumerate() {
        if b != b'=' {
            continue;
        }
        let prev = if i > 0 { bytes[i - 1] } else { 0 };
        let next = if i + 1 < bytes.len() { bytes[i + 1] } else { 0 };
        if matches!(
            prev,
            b'=' | b'!' | b'<' | b'>' | b'+' | b'-' | b'*' | b'/' | b'%' | b'&' | b'|' | b'^'
        ) || matches!(next, b'=' | b'>')
        {
            continue;
        }
        eq_idx = Some(i);
        break;
    }

    let eq_pos = eq_idx?;
    let mut lhs = trimmed[..eq_pos].trim();
    for decl_kw in ["let mut ", "let ", "const ", "var ", "mut "] {
        if let Some(rest) = lhs.strip_prefix(decl_kw) {
            lhs = rest.trim_start();
        }
    }

    if lhs.is_empty()
        || lhs.contains('(')
        || lhs.contains(';')
        || lhs.split_whitespace().count() != 1
    {
        return None;
    }

    // Ignore typed patterns like `x: usize` -> normalize to symbol name before `:`
    let target = lhs.split(':').next().unwrap_or(lhs).trim();
    if target.is_empty() {
        None
    } else {
        Some(target.to_string())
    }
}

fn is_fix_commit_subject(subject: &str) -> bool {
    let lower = subject.trim().to_ascii_lowercase();
    if lower.starts_with("fix:") || lower.starts_with("fix(") || lower.contains("bugfix") {
        return true;
    }
    lower
        .split_whitespace()
        .any(|tok| tok.starts_with("fix:") || tok.starts_with("fix("))
}

fn infer_domain_from_diff(diff_text: &str) -> String {
    for line in diff_text.lines() {
        if let Some(path) = line.strip_prefix("+++ b/").or_else(|| line.strip_prefix("diff --git a/")) {
            let candidate = path.split_whitespace().next().unwrap_or(path);
            if let Some((_, ext)) = candidate.rsplit_once('.') {
                return match ext.to_ascii_lowercase().as_str() {
                    "rs" => "rust",
                    "py" => "python",
                    "ts" | "tsx" => "typescript",
                    "js" | "jsx" => "javascript",
                    "toml" | "json" | "yaml" | "yml" => "config",
                    "c" | "cpp" | "cc" | "h" | "hpp" => "c_cpp",
                    other => return other.to_string(),
                }
                .to_string();
            }
        }
    }
    "code".to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader};
    use tempfile::TempDir;

    #[test]
    fn skeletonize_trace_strips_chatter_noops_failures_reads_and_overwrites() {
        let raw_trace = "\
Sure! Let me inspect the workspace first.
# exploratory diagnostics
// checking current config
ping()
noop()
redraw_timer()
list_files(path=\"src\")
get_config(key=\"timeout\") ok=true
{\"tool\": \"inspect_state\", \"ok\": true}
{\"tool\": \"patch_config\", \"args\": {\"timeout\": 5}, \"ok\": false}
I think we found the root cause! Here is the repair:
timeout = 10
timeout = 30
{\"tool\": \"apply_patch\", \"args\": {\"timeout\": 30}, \"ok\": true}
";

        let (skeleton, ratio) = skeletonize_trace(raw_trace);

        assert!(
            ratio > 1.5,
            "expected compression_ratio > 1.5, got {ratio} (skeleton: {skeleton:?})"
        );
        assert!(!skeleton.contains("Sure!"));
        assert!(!skeleton.contains("Let me"));
        assert!(!skeleton.contains("I think"));
        assert!(!skeleton.contains("Here is"));
        assert!(!skeleton.contains("exploratory diagnostics"));
        assert!(!skeleton.contains("checking current config"));
        assert!(!skeleton.contains("ping"));
        assert!(!skeleton.contains("noop"));
        assert!(!skeleton.contains("redraw_timer"));
        assert!(!skeleton.contains("list_files"));
        assert!(!skeleton.contains("get_config"));
        assert!(!skeleton.contains("inspect_state"));
        assert!(!skeleton.contains("patch_config"));
        assert!(!skeleton.contains("timeout = 10"));
        assert!(skeleton.contains("timeout = 30"));
        assert!(skeleton.contains("apply_patch"));
    }

    #[test]
    fn mcp_flight_recorder_gates_failed_sessions_and_appends_blake3_jsonl() {
        let tmp = TempDir::new().expect("create tempdir");
        let raw_dir = tmp.path().join("raw_harvest");

        let mut recorder = McpFlightRecorder::new();
        recorder.record_call(
            "get_file",
            serde_json::json!({"path": "src/lib.rs"}),
            serde_json::json!({"lines": 42}),
            true,
        );
        recorder.record_call(
            "edit_file",
            serde_json::json!({"path": "src/lib.rs"}),
            serde_json::json!({"applied": false}),
            false,
        );

        let failed = recorder
            .finalize_session(
                "fn add(a: i32, b: i32) -> i32 { a - b }",
                false,
                "assertion failed: add(2, 3) == 5",
                &raw_dir,
                "rust",
            )
            .expect("failed session finalize should return Ok(None)");

        assert!(failed.is_none());
        assert!(!raw_dir.join(HARVESTED_TRACES_FILENAME).exists());
        assert!(recorder.calls().is_empty());

        // Now record a passing session with exploratory reads, no-op, failed attempt, and fix.
        recorder.record_call(
            "list_dir",
            serde_json::json!({"path": "src"}),
            serde_json::json!(["lib.rs"]),
            true,
        );
        recorder.record_call(
            "ping",
            serde_json::json!({}),
            serde_json::json!("pong"),
            true,
        );
        recorder.record_call(
            "edit_file",
            serde_json::json!({"path": "src/lib.rs", "body": "a - b"}),
            serde_json::json!({"error": "still failing"}),
            false,
        );
        recorder.record_call(
            "edit_file",
            serde_json::json!({"path": "src/lib.rs", "body": "a + b"}),
            serde_json::json!({"status": "patched"}),
            true,
        );

        let passed = recorder
            .finalize_session(
                "fn add(a: i32, b: i32) -> i32 { a - b }",
                true,
                "assertion failed: add(2, 3) == 5",
                &raw_dir,
                "rust",
            )
            .expect("passing session finalize should succeed")
            .expect("passing session must yield CounterfactualRepairPair");

        assert_eq!(passed.source_kind, "mcp_session");
        assert_eq!(passed.domain, "rust");
        assert!(passed.digest.starts_with("blake3:"));
        assert_eq!(passed.digest.len(), "blake3:".len() + 64);
        assert!(passed.compression_ratio > 1.5);
        assert!(!passed.skeleton_fix.contains("list_dir"));
        assert!(!passed.skeleton_fix.contains("ping"));
        assert!(passed.skeleton_fix.contains("a + b"));

        let jsonl_path = raw_dir.join(HARVESTED_TRACES_FILENAME);
        assert!(jsonl_path.exists());
        let file = fs::File::open(&jsonl_path).expect("open harvested_traces.jsonl");
        let lines: Vec<String> = BufReader::new(file)
            .lines()
            .map(|l| l.expect("read line"))
            .collect();
        assert_eq!(lines.len(), 1);
        let decoded: CounterfactualRepairPair =
            serde_json::from_str(&lines[0]).expect("deserialize JSONL record");
        assert_eq!(decoded, passed);
    }

    #[test]
    fn git_diff_invariant_miner_extracts_fix_commit_from_temp_repo() {
        let tmp = TempDir::new().expect("create tempdir");
        let non_repo = tmp.path().join("not_a_repo");
        fs::create_dir_all(&non_repo).expect("create non-repo dir");
        let empty = GitDiffInvariantMiner::mine_fix_commits(&non_repo, 10)
            .expect("non-git directory should return empty gracefully");
        assert!(empty.is_empty());

        let repo_dir = tmp.path().join("sample_repo");
        fs::create_dir_all(&repo_dir).expect("create repo dir");

        let run_git = |args: &[&str]| {
            let out = Command::new("git")
                .arg("-C")
                .arg(&repo_dir)
                .args(args)
                .output()
                .expect("run git");
            assert!(
                out.status.success(),
                "git {:?} failed: {}",
                args,
                String::from_utf8_lossy(&out.stderr)
            );
        };

        run_git(&["init"]);
        run_git(&["config", "user.name", "Soma Test"]);
        run_git(&["config", "user.email", "soma-test@example.com"]);

        let file_path = repo_dir.join("calc.rs");
        fs::write(
            &file_path,
            "pub fn clamped_ratio(num: f32, den: f32) -> f32 {\n    num / den\n}\n",
        )
        .expect("write initial buggy file");
        run_git(&["add", "calc.rs"]);
        run_git(&["commit", "-m", "feat: initial ratio helper"]);

        fs::write(
            &file_path,
            "pub fn clamped_ratio(num: f32, den: f32) -> f32 {\n    num / den.max(1.0)\n}\n",
        )
        .expect("write fixed file");
        run_git(&["add", "calc.rs"]);
        run_git(&["commit", "-m", "fix: guard zero denominator in clamped_ratio"]);

        let mined = GitDiffInvariantMiner::mine_fix_commits(&repo_dir, 10)
            .expect("mine_fix_commits should succeed");
        assert_eq!(mined.len(), 1);

        let pair = &mined[0];
        assert_eq!(pair.source_kind, "git_commit");
        assert_eq!(pair.domain, "rust");
        assert_eq!(
            pair.error_trace,
            "fix: guard zero denominator in clamped_ratio"
        );
        assert!(pair.broken_state.contains("num / den"));
        assert!(pair.verified_fix.contains("num / den.max(1.0)"));
        assert!(pair.skeleton_fix.contains("num / den.max(1.0)"));
        assert!(pair.digest.starts_with("blake3:"));
        assert_eq!(pair.digest.len(), "blake3:".len() + 64);
    }

    #[test]
    fn parse_decision_ledger_extracts_trace_repair_and_multi_hypotheses() {
        let transcript = "\
assistant: Starting bounded repair session.
<trace>
  <goal>Guard zero denominator and enforce #[repr(C)] layout</goal>
  <constraints>
    den > 0.0
    #[repr(C)] ABI layout required
  </constraints>
  <hypotheses>
    1. Division by zero returns Inf/NaN when den == 0.0
    - Missing #[repr(C)] causes non-deterministic struct padding
    * Unchecked pointer cast breaks alignment
  </hypotheses>
  <plan>Clamp denominator with den.max(1.0)</plan>
  <verify_cmd>cargo test -p soma-runtime</verify_cmd>
</trace>
<repair>
  <error_signature>error[E0308]: mismatched types in Result<u32, ()></error_signature>
  <root_cause>Direct division without denominator floor and missing #[repr(C)]</root_cause>
  <delta>
// Sure! Let me apply the fix:
#[repr(C)]
pub struct RatioPair { pub num: f32, pub den: f32 }
pub fn bounded_ratio(pair: RatioPair) -> f32 {
    pair.num / pair.den.max(1.0)
}
  </delta>
</repair>
<trace>
  <goal>Verify subtag hypothesis parsing</goal>
  <constraints>bounded_index < len</constraints>
  <hypotheses>
    <hypothesis>Index may equal slice length</hypothesis>
    <hypothesis>Use get(idx) instead of unchecked indexing</hypothesis>
  </hypotheses>
  <plan>pub fn at_or_zero(xs: &[u32], idx: usize) -> u32 { xs.get(idx).copied().unwrap_or(0) }</plan>
  <verify_cmd>cargo test</verify_cmd>
</trace>
";

        let ledger = parse_decision_ledger(transcript);
        assert_eq!(ledger.traces.len(), 2);
        assert_eq!(ledger.repairs.len(), 1);

        let t0 = &ledger.traces[0];
        assert_eq!(t0.goal, "Guard zero denominator and enforce #[repr(C)] layout");
        assert!(t0.constraints.contains("den > 0.0"));
        assert!(t0.constraints.contains("#[repr(C)] ABI layout required"));
        assert_eq!(
            t0.hypotheses,
            vec![
                "Division by zero returns Inf/NaN when den == 0.0",
                "Missing #[repr(C)] causes non-deterministic struct padding",
                "Unchecked pointer cast breaks alignment",
            ]
        );
        assert_eq!(t0.plan, "Clamp denominator with den.max(1.0)");
        assert_eq!(t0.verify_cmd, "cargo test -p soma-runtime");

        let r0 = &ledger.repairs[0];
        assert_eq!(
            r0.error_signature,
            "error[E0308]: mismatched types in Result<u32, ()>"
        );
        assert_eq!(
            r0.root_cause,
            "Direct division without denominator floor and missing #[repr(C)]"
        );
        assert!(r0.delta.contains("pub struct RatioPair"));
        assert!(r0.delta.contains("-> f32"));

        let t1 = &ledger.traces[1];
        assert_eq!(
            t1.hypotheses,
            vec![
                "Index may equal slice length",
                "Use get(idx) instead of unchecked indexing",
            ]
        );
    }

    #[test]
    fn decision_ledger_to_pairs_converts_repairs_and_standalone_traces_with_blake3() {
        let transcript = "\
<trace>
  <goal>Fix volatile MMIO register read</goal>
  <constraints>
    #[repr(C)] struct required
    use core::ptr::read_volatile
  </constraints>
  <hypotheses>
    1. Non-volatile read can be optimized out by LLVM
  </hypotheses>
  <plan>Initial draft without #[repr(C)]</plan>
  <verify_cmd>cargo check</verify_cmd>
</trace>
<repair>
  <error_signature>ABI invariant violation: missing #[repr(C)]</error_signature>
  <root_cause>Register struct lacked #[repr(C)] and used plain deref</root_cause>
  <delta>
// Sure! Applying repair:
#[repr(C)]
pub struct RegBlock { pub val: u32 }
pub unsafe fn read_reg(ptr: *const RegBlock) -> u32 {
    core::ptr::read_volatile(&(*ptr).val)
}
  </delta>
</repair>
<trace>
  <goal>Provide bounded index helper</goal>
  <constraints>no panic on out-of-bounds index</constraints>
  <hypotheses>
    - slice::get returns Option<&T>
    - unwrap_or(0) avoids panic
  </hypotheses>
  <plan>pub fn get_u32(buf: &[u32], idx: usize) -> u32 { buf.get(idx).copied().unwrap_or(0) }</plan>
  <verify_cmd>cargo test</verify_cmd>
</trace>
<trace>
  <goal>Incomplete trace missing constraints</goal>
  <plan>pub fn noop() {}</plan>
</trace>
";

        let pairs = decision_ledger_to_pairs(transcript, "rust");
        assert_eq!(pairs.len(), 2);

        let repair_pair = &pairs[0];
        assert_eq!(repair_pair.source_kind, "decision_repair");
        assert_eq!(repair_pair.domain, "rust");
        assert!(repair_pair.pair_id.starts_with("repair:"));
        assert_eq!(
            repair_pair.broken_state,
            "Register struct lacked #[repr(C)] and used plain deref"
        );
        assert!(repair_pair
            .error_trace
            .contains("ABI invariant violation: missing #[repr(C)]"));
        assert!(repair_pair.error_trace.contains("Fix volatile MMIO register read"));
        assert!(repair_pair.error_trace.contains("#[repr(C)] struct required"));
        assert!(repair_pair.verified_fix.contains("read_volatile"));
        assert!(!repair_pair.skeleton_fix.contains("Sure!"));
        assert!(repair_pair.skeleton_fix.contains("read_volatile"));
        assert!(repair_pair.digest.starts_with("blake3:"));
        assert_eq!(repair_pair.digest.len(), "blake3:".len() + 64);

        let trace_pair = &pairs[1];
        assert_eq!(trace_pair.source_kind, "decision_trace");
        assert_eq!(trace_pair.domain, "rust");
        assert!(trace_pair.pair_id.starts_with("trace:"));
        assert!(trace_pair.broken_state.is_empty());
        assert!(trace_pair
            .error_trace
            .contains("no panic on out-of-bounds index"));
        assert!(trace_pair.verified_fix.contains("pub fn get_u32"));
        assert!(trace_pair.digest.starts_with("blake3:"));
        assert_eq!(trace_pair.digest.len(), "blake3:".len() + 64);
    }
}
