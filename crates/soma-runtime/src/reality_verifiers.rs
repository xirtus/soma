// SPDX-License-Identifier: Apache-2.0
//! Domain-pluggable [`RealityVerifier`] registry and native Rust ground-truth adapters.
//!
//! Eliminates Python runtime overhead from deterministic verification gates across
//! systems, 3D geometry, and game-design domains:
//!
//! - [`RustCargoVerifier`] (`"cargo"`, `"rust_systems"`): balanced-delimiter and
//!   literal lexer, optional `#[repr(C)]` ABI and pattern invariants, plus isolated
//!   `rustc --crate-type lib --emit=metadata` compilation capturing `stderr` on failure.
//! - [`BlenderBmeshVerifier`] (`"blender-bmesh"`, `"blender_3d"`): pure-Rust static
//!   execution-boundary screener rejecting `subprocess`, `os.system`, `socket`, `eval(`,
//!   `exec(`, `__import__`, and `shutil.rmtree`, plus `bpy`/`bmesh` topology, watertight,
//!   UV `[0.0, 1.0]` bounds, and `max_polys` budget audits.
//! - [`GameLoopVerifier`] (`"game-tick"`, `"game_design"`): deterministic headless
//!   `< 16.6 ms` 60-FPS frame budget audit, native Rust BFS navmesh reachability
//!   (`spawn -> goal`) and reverse reachability (zero soft-lock traps), bounded
//!   economy `sink_rate / faucet_rate` ratio (`[0.5, 1.5]`), and state-machine deadlock
//!   detection.

use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::env;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

static TEMP_DIR_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Outcome emitted by a [`RealityVerifier`] execution.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VerifyResult {
    pub passed: bool,
    pub score: f32,
    pub error_trace: String,
    pub metrics: Value,
    pub verifier_name: String,
    pub duration_us: u64,
}

impl VerifyResult {
    /// Construct a normalized [`VerifyResult`] with `score` bounded to `[0.0, 1.0]`.
    pub fn new(
        passed: bool,
        score: f32,
        error_trace: impl Into<String>,
        metrics: Value,
        verifier_name: impl Into<String>,
        duration_us: u64,
    ) -> Self {
        let mut clamped = if score.is_finite() {
            score.clamp(0.0, 1.0)
        } else {
            0.0
        };
        if !passed && clamped >= 1.0 {
            clamped = 0.0;
        }
        Self {
            passed,
            score: clamped,
            error_trace: error_trace.into(),
            metrics,
            verifier_name: verifier_name.into(),
            duration_us,
        }
    }
}

/// Domain-pluggable ground-truth verifier trait.
pub trait RealityVerifier: Send + Sync {
    /// Unique registry identifier for this verifier (e.g. `"cargo"`).
    fn name(&self) -> &str;
    /// Domain tag for this verifier (e.g. `"rust_systems"`).
    fn domain(&self) -> &str;
    /// Verify `artifact` against an optional JSON `spec`.
    fn verify(&self, artifact: &str, spec: Option<&Value>) -> VerifyResult;
}

#[inline]
fn elapsed_us(start: Instant) -> u64 {
    u64::try_from(start.elapsed().as_micros()).unwrap_or(u64::MAX)
}

fn json_bool(val: Option<&Value>, default: bool) -> bool {
    val.and_then(Value::as_bool).unwrap_or(default)
}

fn json_usize(val: Option<&Value>, default: usize) -> usize {
    val.and_then(|v| {
        v.as_u64()
            .and_then(|u| usize::try_from(u).ok())
            .or_else(|| v.as_i64().filter(|&i| i >= 0).and_then(|i| usize::try_from(i).ok()))
            .or_else(|| v.as_f64().filter(|f| f.is_finite() && *f >= 0.0).map(|f| f as usize))
    })
    .unwrap_or(default)
}

fn json_f64(val: Option<&Value>) -> Option<f64> {
    val.and_then(|v| {
        v.as_f64()
            .or_else(|| v.as_i64().map(|i| i as f64))
            .or_else(|| v.as_u64().map(|u| u as f64))
    })
}

fn json_i64(val: Option<&Value>) -> Option<i64> {
    val.and_then(|v| {
        v.as_i64()
            .or_else(|| v.as_u64().and_then(|u| i64::try_from(u).ok()))
            .or_else(|| v.as_f64().filter(|f| f.is_finite()).map(|f| f as i64))
    })
}

fn collect_string_array(val: Option<&Value>) -> Vec<String> {
    let mut out = Vec::new();
    if let Some(Value::Array(items)) = val {
        for item in items {
            match item {
                Value::String(s) if !s.is_empty() => out.push(s.clone()),
                Value::Number(n) => out.push(n.to_string()),
                Value::Bool(b) => out.push(b.to_string()),
                _ => {}
            }
        }
    }
    out
}

fn score_from_checks(checks_passed: usize, total_checks: usize, passed: bool) -> f32 {
    if total_checks == 0 {
        return if passed { 1.0 } else { 0.0 };
    }
    let s = (checks_passed as f32) / (total_checks as f32);
    if !passed && s >= 1.0 {
        0.0
    } else {
        s.clamp(0.0, 1.0)
    }
}

// ---------------------------------------------------------------------------
// Rust / Cargo Verifier
// ---------------------------------------------------------------------------

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(prefix: &str) -> Result<Self> {
        let pid = std::process::id();
        let base = env::temp_dir();
        for _ in 0..32 {
            let seq = TEMP_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
            let candidate = base.join(format!("{prefix}_{pid}_{seq}"));
            match fs::create_dir(&candidate) {
                Ok(()) => return Ok(Self { path: candidate }),
                Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(err) => return Err(err.into()),
            }
        }
        bail!("Failed to allocate isolated temporary directory")
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn find_executable(bin_name: &str) -> Option<PathBuf> {
    let p = Path::new(bin_name);
    if p.components().count() > 1 {
        return p.is_file().then(|| p.to_path_buf());
    }
    let path_var = env::var_os("PATH")?;
    for dir in env::split_paths(&path_var) {
        let candidate = dir.join(bin_name);
        if candidate.is_file() {
            return Some(candidate);
        }
        #[cfg(windows)]
        {
            let exe = dir.join(format!("{bin_name}.exe"));
            if exe.is_file() {
                return Some(exe);
            }
        }
    }
    None
}

/// Strip Rust comments/literals for structural checks and verify balanced delimiters.
fn scan_rust_tokens(source: &str) -> (String, Vec<String>) {
    let bytes = source.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;
    let mut line = 1usize;
    let mut stack: Vec<(u8, usize)> = Vec::new();
    let mut errors: Vec<String> = Vec::new();
    let mut stripped = String::with_capacity(n);

    while i < n {
        let b = bytes[i];

        // Line comment: // ...
        if b == b'/' && i + 1 < n && bytes[i + 1] == b'/' {
            while i < n && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }

        // Nested block comment: /* ... */
        if b == b'/' && i + 1 < n && bytes[i + 1] == b'*' {
            let mut depth = 1usize;
            let start_line = line;
            i += 2;
            while i < n && depth > 0 {
                if bytes[i] == b'\n' {
                    line += 1;
                    stripped.push('\n');
                } else if bytes[i] == b'/' && i + 1 < n && bytes[i + 1] == b'*' {
                    depth += 1;
                    i += 1;
                } else if bytes[i] == b'*' && i + 1 < n && bytes[i + 1] == b'/' {
                    depth -= 1;
                    i += 1;
                }
                i += 1;
            }
            if depth > 0 {
                errors.push(format!("Unclosed block comment starting at line {start_line}"));
            }
            continue;
        }

        // Raw string literal: r"..." or r#"..."# (not preceded by identifier char)
        let prev_is_ident = !stripped.is_empty()
            && stripped
                .as_bytes()
                .last()
                .is_some_and(|c| c.is_ascii_alphanumeric() || *c == b'_');
        if !prev_is_ident && b == b'r' && i + 1 < n && (bytes[i + 1] == b'"' || bytes[i + 1] == b'#')
        {
            let mut j = i + 1;
            let mut hashes = 0usize;
            while j < n && bytes[j] == b'#' {
                hashes += 1;
                j += 1;
            }
            if j < n && bytes[j] == b'"' {
                let start_line = line;
                j += 1;
                let mut end_marker = String::with_capacity(1 + hashes);
                end_marker.push('"');
                for _ in 0..hashes {
                    end_marker.push('#');
                }
                if let Some(rel_end) = source[j..].find(&end_marker) {
                    let end_idx = j + rel_end;
                    line += source[j..end_idx].bytes().filter(|&c| c == b'\n').count();
                    stripped.push(' ');
                    i = end_idx + end_marker.len();
                } else {
                    errors.push(format!(
                        "Unterminated raw string literal at line {start_line}"
                    ));
                    break;
                }
                continue;
            }
        }

        // Standard string literal: "..."
        if b == b'"' {
            let start_line = line;
            i += 1;
            let mut closed = false;
            while i < n {
                let c = bytes[i];
                if c == b'\\' {
                    if i + 1 < n && bytes[i + 1] == b'\n' {
                        line += 1;
                    }
                    i += 2;
                    continue;
                }
                if c == b'\n' {
                    line += 1;
                }
                if c == b'"' {
                    closed = true;
                    i += 1;
                    break;
                }
                i += 1;
            }
            if !closed {
                errors.push(format!("Unterminated string literal at line {start_line}"));
            }
            stripped.push(' ');
            continue;
        }

        // Char literal vs lifetime ('a / 'static)
        if b == b'\'' {
            if i + 1 < n && bytes[i + 1] == b'\\' {
                let mut j = i + 2;
                while j < n && bytes[j] != b'\'' && bytes[j] != b'\n' {
                    j += 1;
                }
                if j < n && bytes[j] == b'\'' {
                    i = j + 1;
                    stripped.push(' ');
                    continue;
                }
            } else if i + 1 < n && bytes[i + 1] != b'\'' {
                // Decode one UTF-8 scalar after `'` to see if followed immediately by `'`.
                if let Some(ch) = source[i + 1..].chars().next() {
                    let next_idx = i + 1 + ch.len_utf8();
                    if next_idx < n && bytes[next_idx] == b'\'' {
                        i = next_idx + 1;
                        stripped.push(' ');
                        continue;
                    }
                }
            }
        }

        if b == b'\n' {
            line += 1;
        } else if matches!(b, b'(' | b'{' | b'[') {
            stack.push((b, line));
        } else if matches!(b, b')' | b'}' | b']') {
            let expected_open = match b {
                b')' => b'(',
                b'}' => b'{',
                b']' => b'[',
                _ => unreachable!(),
            };
            if let Some((opener, open_line)) = stack.pop() {
                if opener != expected_open {
                    let expected_close = match opener {
                        b'(' => ')',
                        b'{' => '}',
                        b'[' => ']',
                        _ => '?',
                    };
                    errors.push(format!(
                        "Mismatched delimiter '{}' at line {line} (expected '{expected_close}' for '{}' from line {open_line})",
                        b as char, opener as char
                    ));
                }
            } else {
                errors.push(format!(
                    "Unexpected closing '{}' at line {line}",
                    b as char
                ));
            }
        }

        // Advance by one full UTF-8 character.
        let ch = source[i..].chars().next().unwrap_or('\0');
        stripped.push(ch);
        i += ch.len_utf8();
    }

    while let Some((opener, open_line)) = stack.pop() {
        errors.push(format!(
            "Unclosed delimiter '{}' opened at line {open_line}",
            opener as char
        ));
    }

    (stripped, errors)
}

fn has_rust_type_decl(stripped_code: &str) -> bool {
    let mut tokens = Vec::new();
    let mut current = String::new();
    for ch in stripped_code.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            current.push(ch);
        } else {
            if !current.is_empty() {
                tokens.push(std::mem::take(&mut current));
            }
        }
    }
    if !current.is_empty() {
        tokens.push(current);
    }

    for pair in tokens.windows(2) {
        if matches!(pair[0].as_str(), "struct" | "enum" | "union") {
            if let Some(first) = pair[1].chars().next() {
                if first.is_ascii_alphabetic() || first == '_' {
                    return true;
                }
            }
        }
    }
    false
}

fn has_repr_c_attr(stripped_code: &str) -> bool {
    let bytes = stripped_code.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;
    while i + 1 < n {
        if bytes[i] == b'#' && bytes[i + 1] == b'[' {
            let start = i + 2;
            let mut depth = 1usize;
            let mut j = start;
            while j < n && depth > 0 {
                if bytes[j] == b'[' {
                    depth += 1;
                } else if bytes[j] == b']' {
                    depth -= 1;
                }
                j += 1;
            }
            if depth == 0 {
                let inner: String = stripped_code[start..j - 1]
                    .chars()
                    .filter(|c| !c.is_whitespace())
                    .collect();
                if inner.starts_with("repr(") && inner.ends_with(')') {
                    let args = &inner["repr(".len()..inner.len() - 1];
                    if args.split(',').any(|part| part == "C") {
                        return true;
                    }
                }
            }
            i = j;
            continue;
        }
        i += 1;
    }
    false
}

/// Verifies Rust code via delimiter/ABI checks and isolated `rustc --emit=metadata` compilation.
#[derive(Debug, Clone)]
pub struct RustCargoVerifier {
    pub use_compiler: bool,
    pub rustc_path: Option<String>,
    pub edition: String,
}

impl Default for RustCargoVerifier {
    fn default() -> Self {
        Self {
            use_compiler: true,
            rustc_path: None,
            edition: "2021".to_string(),
        }
    }
}

impl RustCargoVerifier {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_compiler(use_compiler: bool) -> Self {
        Self {
            use_compiler,
            ..Self::default()
        }
    }
}

const RUSTC_COMPILE_TIMEOUT: Duration = Duration::from_secs(10);
const VERIFIER_OUTPUT_CAP: usize = 64 * 1024;

struct CommandOutcome {
    code: Option<i32>,
    success: bool,
    timed_out: bool,
    stdout: Vec<u8>,
    stderr: Vec<u8>,
}

fn read_capped(mut reader: impl Read, cap: usize) -> Vec<u8> {
    let mut out = Vec::new();
    let mut buf = [0u8; 8 * 1024];
    loop {
        match reader.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                if out.len() < cap {
                    let take = (cap - out.len()).min(n);
                    out.extend_from_slice(&buf[..take]);
                }
            }
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => break,
        }
    }
    out
}

/// Run a bounded compilation command with piped, capped output and a hard timeout.
fn run_command_with_timeout(
    cmd: &mut Command,
    timeout: Duration,
) -> std::io::Result<CommandOutcome> {
    let mut child = cmd
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    let stdout_handle = child.stdout.take().map(|s| {
        std::thread::spawn(move || read_capped(s, VERIFIER_OUTPUT_CAP))
    });
    let stderr_handle = child.stderr.take().map(|s| {
        std::thread::spawn(move || read_capped(s, VERIFIER_OUTPUT_CAP))
    });

    let start = Instant::now();
    let mut timed_out = false;
    let status = loop {
        match child.try_wait()? {
            Some(status) => break Some(status),
            None => {
                if start.elapsed() >= timeout {
                    timed_out = true;
                    let _ = child.kill();
                    break child.wait().ok();
                }
                std::thread::sleep(Duration::from_millis(5));
            }
        }
    };
    let stdout = stdout_handle
        .and_then(|h| h.join().ok())
        .unwrap_or_default();
    let stderr = stderr_handle
        .and_then(|h| h.join().ok())
        .unwrap_or_default();
    Ok(CommandOutcome {
        code: status.and_then(|s| s.code()),
        success: status.is_some_and(|s| s.success()) && !timed_out,
        timed_out,
        stdout,
        stderr,
    })
}

/// Fail-closed compile-time sandbox: reject directives that make `rustc` read
/// host files outside the temporary compile directory or load proc-macro code.
fn forbidden_rust_sandbox_directive(code: &str) -> Option<&'static str> {
    let lower = code.to_ascii_lowercase();
    for (needle, label) in [
        ("include_str!", "include_str!"),
        ("include_bytes!", "include_bytes!"),
        ("include!", "include!"),
        ("#[path", "#[path] attribute"),
        ("proc_macro", "proc_macro crate/attribute"),
        ("__attribute__", "compiler attribute"),
    ] {
        if lower.contains(needle) {
            return Some(label);
        }
    }
    None
}

impl RealityVerifier for RustCargoVerifier {
    fn name(&self) -> &str {
        "cargo"
    }

    fn domain(&self) -> &str {
        "rust_systems"
    }

    fn verify(&self, artifact: &str, spec: Option<&Value>) -> VerifyResult {
        let start = Instant::now();
        let empty_obj = Value::Object(Map::new());
        let spec_val = spec.unwrap_or(&empty_obj);
        let handbook = spec_val
            .get("handbook")
            .filter(|v| v.is_object())
            .unwrap_or(&empty_obj);

        if artifact.trim().is_empty() {
            return VerifyResult::new(
                false,
                0.0,
                "Rust artifact is empty.",
                json!({
                    "line_count": 0,
                    "compiler_invoked": false,
                }),
                self.name(),
                elapsed_us(start),
            );
        }

        let mut errors: Vec<String> = Vec::new();
        let mut checks_passed = 0usize;
        let mut total_checks = 0usize;

        // 1. Balanced delimiters and literal sanity
        let (stripped_code, delim_errors) = scan_rust_tokens(artifact);
        total_checks += 1;
        let braces_balanced = delim_errors.is_empty();
        if braces_balanced {
            checks_passed += 1;
        } else {
            errors.extend(delim_errors);
        }

        // 2. Optional / .handbook ABI invariant: #[repr(C)]
        let has_type_decl = has_rust_type_decl(&stripped_code);
        let explicit_repr_c = spec_val
            .get("require_repr_c")
            .or_else(|| handbook.get("require_repr_c"))
            .and_then(Value::as_bool);
        let repr_c_required = match explicit_repr_c {
            Some(flag) => flag,
            None => {
                let abi_mode = spec_val
                    .get("abi")
                    .or_else(|| handbook.get("abi"))
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .trim()
                    .to_ascii_lowercase();
                if matches!(abi_mode.as_str(), "c" | "repr(c)" | "sysv" | "ffi") {
                    true
                } else {
                    has_type_decl
                }
            }
        };

        let has_repr_c = has_repr_c_attr(&stripped_code);
        if repr_c_required {
            total_checks += 1;
            if has_repr_c {
                checks_passed += 1;
            } else {
                errors.push(
                    "ABI invariant violation: missing #[repr(C)] attribute on Rust type declaration."
                        .to_string(),
                );
            }
        }

        // 3. Forbidden / required patterns from spec and spec.handbook
        let mut forbidden_patterns = collect_string_array(spec_val.get("forbidden_patterns"));
        forbidden_patterns.extend(collect_string_array(handbook.get("forbidden_patterns")));
        let mut forbidden_hits: Vec<String> = Vec::new();
        if !forbidden_patterns.is_empty() {
            total_checks += 1;
            for pat in &forbidden_patterns {
                if !pat.is_empty() && stripped_code.contains(pat.as_str()) {
                    forbidden_hits.push(pat.clone());
                }
            }
            if forbidden_hits.is_empty() {
                checks_passed += 1;
            } else {
                errors.push(format!(
                    "Forbidden pattern(s) detected in Rust artifact: {}",
                    forbidden_hits.join(", ")
                ));
            }
        }

        let mut required_patterns = collect_string_array(spec_val.get("required_patterns"));
        required_patterns.extend(collect_string_array(handbook.get("required_patterns")));
        let mut missing_required: Vec<String> = Vec::new();
        if !required_patterns.is_empty() {
            total_checks += 1;
            for pat in &required_patterns {
                if !pat.is_empty() && !stripped_code.contains(pat.as_str()) {
                    missing_required.push(pat.clone());
                }
            }
            if missing_required.is_empty() {
                checks_passed += 1;
            } else {
                errors.push(format!(
                    "Required pattern(s) missing from Rust artifact: {}",
                    missing_required.join(", ")
                ));
            }
        }

        // 4. Isolated rustc --crate-type lib --emit=metadata compilation
        let use_compiler = json_bool(spec_val.get("use_compiler"), self.use_compiler);
        let require_compiler = json_bool(spec_val.get("require_compiler"), false);
        let edition = spec_val
            .get("edition")
            .and_then(Value::as_str)
            .unwrap_or(&self.edition)
            .to_string();
        let rustc_bin = self
            .rustc_path
            .as_deref()
            .and_then(find_executable)
            .or_else(|| find_executable("rustc"));

        let mut compiler_invoked = false;
        let mut compiler_passed: Option<bool> = None;
        let mut compiler_returncode: Option<i32> = None;

        if use_compiler {
            if let Some(rustc_exe) = rustc_bin.as_deref() {
                total_checks += 1;
                match TempDirGuard::new("soma_cargo_verify") {
                    Ok(tmp_dir) => {
                        if let Some(directive) = forbidden_rust_sandbox_directive(&stripped_code) {
                            compiler_passed = Some(false);
                            errors.push(format!(
                                "rustc sandbox rejected forbidden compile-time directive `{directive}` (host file/proc-macro access is not permitted)"
                            ));
                        } else {
                            let src_path = tmp_dir.path().join("lib.rs");
                            let meta_path = tmp_dir.path().join("libverify.rmeta");
                            if let Err(err) = fs::write(&src_path, artifact) {
                                compiler_passed = Some(false);
                                errors.push(format!("Failed to stage isolated Rust snippet: {err}"));
                            } else {
                                let mut cmd = Command::new(rustc_exe);
                                cmd.arg("--crate-type")
                                    .arg("lib")
                                    .arg("--emit=metadata")
                                    .arg("--edition")
                                    .arg(&edition)
                                    .arg(&src_path)
                                    .arg("-o")
                                    .arg(&meta_path)
                                    .current_dir(tmp_dir.path())
                                    // Strip host environment variables that could leak secrets/paths,
                                    // preserving only the minimal toolchain/platform allowlist.
                                    .env_clear();
                                for key in [
                                    "PATH",
                                    "HOME",
                                    "TMPDIR",
                                    "TEMP",
                                    "TMP",
                                    "RUSTUP_HOME",
                                    "RUSTUP_TOOLCHAIN",
                                    "CARGO_HOME",
                                    "SDKROOT",
                                    "DEVELOPER_DIR",
                                    "SYSTEMROOT",
                                    "WINDIR",
                                    "USER",
                                ] {
                                    if let Some(value) = env::var_os(key) {
                                        cmd.env(key, value);
                                    }
                                }
                                compiler_invoked = true;
                                match run_command_with_timeout(&mut cmd, RUSTC_COMPILE_TIMEOUT) {
                                    Ok(out) => {
                                        compiler_returncode = out.code;
                                        if out.timed_out {
                                            compiler_passed = Some(false);
                                            errors.push(format!(
                                                "rustc compilation timed out after {}s",
                                                RUSTC_COMPILE_TIMEOUT.as_secs()
                                            ));
                                        } else if out.success {
                                            compiler_passed = Some(true);
                                            checks_passed += 1;
                                        } else {
                                            compiler_passed = Some(false);
                                            let stderr =
                                                String::from_utf8_lossy(&out.stderr).trim().to_string();
                                            let fallback =
                                                String::from_utf8_lossy(&out.stdout).trim().to_string();
                                            let diag =
                                                if stderr.is_empty() { fallback } else { stderr };
                                            let code_str = compiler_returncode
                                                .map(|c| c.to_string())
                                                .unwrap_or_else(|| "signal".to_string());
                                            errors.push(format!(
                                                "rustc exited with code {code_str}:\n{diag}"
                                            ));
                                        }
                                    }
                                    Err(err) => {
                                        compiler_passed = Some(false);
                                        errors.push(format!("Failed to invoke rustc: {err}"));
                                    }
                                }
                            }
                        }
                    }
                    Err(err) => {
                        compiler_passed = Some(false);
                        errors.push(format!("Failed to create isolated compile directory: {err}"));
                    }
                }
            } else if require_compiler {
                total_checks += 1;
                compiler_passed = Some(false);
                errors.push("rustc compiler required by spec but not found on PATH.".to_string());
            }
        }

        let passed = errors.is_empty();
        let score = score_from_checks(checks_passed, total_checks, passed);

        VerifyResult::new(
            passed,
            score,
            errors.join("\n"),
            json!({
                "crate_type": "lib",
                "edition": edition,
                "line_count": artifact.lines().count(),
                "braces_balanced": braces_balanced,
                "has_type_decl": has_type_decl,
                "repr_c_required": repr_c_required,
                "has_repr_c": has_repr_c,
                "forbidden_hits": forbidden_hits,
                "missing_required": missing_required,
                "rustc_available": rustc_bin.is_some(),
                "compiler_invoked": compiler_invoked,
                "compiler_passed": compiler_passed,
                "compiler_returncode": compiler_returncode,
            }),
            self.name(),
            elapsed_us(start),
        )
    }
}

// ---------------------------------------------------------------------------
// Blender / BMesh Verifier (Pure Rust Static Screener & Topology Auditor)
// ---------------------------------------------------------------------------

const BLOCKED_BLENDER_MODULES: &[&str] = &[
    "os",
    "subprocess",
    "socket",
    "ctypes",
    "pty",
    "http",
    "urllib",
    "multiprocessing",
    "importlib",
    "shutil",
    "ftplib",
    "telnetlib",
];

const BLOCKED_OS_ATTRS: &[&str] = &[
    "system", "popen", "spawnl", "spawnle", "spawnlp", "spawnlpe", "spawnv", "spawnve", "spawnvp",
    "spawnvpe", "execl", "execle", "execlp", "execlpe", "execv", "execve", "execvp", "execvpe",
    "fork", "forkpty", "remove", "unlink", "rmdir",
];

const BLOCKED_BUILTINS: &[&str] = &[
    "eval",
    "exec",
    "compile",
    "__import__",
    "getattr",
    "setattr",
    "delattr",
    "globals",
    "locals",
    "vars",
    "open",
    "breakpoint",
];

#[derive(Debug, Clone, PartialEq)]
enum PyTokKind {
    Ident(String),
    Number(f64),
    Str(String),
    Punct(char),
    Newline,
}

#[derive(Debug, Clone)]
struct PyTok {
    kind: PyTokKind,
    line: usize,
}

/// Tokenize Python source into structural tokens while stripping `#` comments and tracking lines.
fn tokenize_python(source: &str) -> Result<Vec<PyTok>, String> {
    let bytes = source.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;
    let mut line = 1usize;
    let mut toks = Vec::new();
    let mut delim_stack: Vec<(char, usize)> = Vec::new();

    while i < n {
        let b = bytes[i];

        if b == b' ' || b == b'\t' || b == b'\r' {
            i += 1;
            continue;
        }
        if b == b'\\' && i + 1 < n && bytes[i + 1] == b'\n' {
            line += 1;
            i += 2;
            continue;
        }
        if b == b'\n' {
            if !matches!(toks.last(), Some(PyTok { kind: PyTokKind::Newline, .. })) {
                toks.push(PyTok {
                    kind: PyTokKind::Newline,
                    line,
                });
            }
            line += 1;
            i += 1;
            continue;
        }
        if b == b'#' {
            while i < n && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }

        // String literal (including f/r/b/u prefix)
        let is_str_prefix = matches!(b, b'f' | b'F' | b'r' | b'R' | b'b' | b'B' | b'u' | b'U')
            && i + 1 < n
            && (bytes[i + 1] == b'"' || bytes[i + 1] == b'\'');
        if b == b'"' || b == b'\'' || is_str_prefix {
            let start_line = line;
            let quote_idx = if is_str_prefix { i + 1 } else { i };
            let quote = bytes[quote_idx];
            let triple = quote_idx + 2 < n
                && bytes[quote_idx + 1] == quote
                && bytes[quote_idx + 2] == quote;
            let mut j = quote_idx + if triple { 3 } else { 1 };
            let mut text = String::new();
            let mut closed = false;
            while j < n {
                if bytes[j] == b'\\' {
                    if j + 1 < n {
                        if bytes[j + 1] == b'\n' {
                            line += 1;
                        } else {
                            text.push(bytes[j + 1] as char);
                        }
                        j += 2;
                        continue;
                    }
                    j += 1;
                    break;
                }
                if triple {
                    if j + 2 < n
                        && bytes[j] == quote
                        && bytes[j + 1] == quote
                        && bytes[j + 2] == quote
                    {
                        j += 3;
                        closed = true;
                        break;
                    }
                    if bytes[j] == b'\n' {
                        line += 1;
                    }
                    let ch = source[j..].chars().next().unwrap_or('\0');
                    text.push(ch);
                    j += ch.len_utf8();
                } else {
                    if bytes[j] == b'\n' {
                        break;
                    }
                    if bytes[j] == quote {
                        j += 1;
                        closed = true;
                        break;
                    }
                    let ch = source[j..].chars().next().unwrap_or('\0');
                    text.push(ch);
                    j += ch.len_utf8();
                }
            }
            if !closed {
                return Err(format!("Python SyntaxError at line {start_line}: unterminated string literal"));
            }
            toks.push(PyTok {
                kind: PyTokKind::Str(text),
                line: start_line,
            });
            i = j;
            continue;
        }

        // Identifier / keyword
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            i += 1;
            while i < n && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            toks.push(PyTok {
                kind: PyTokKind::Ident(source[start..i].to_string()),
                line,
            });
            continue;
        }

        // Number literal
        if b.is_ascii_digit() || (b == b'.' && i + 1 < n && bytes[i + 1].is_ascii_digit()) {
            let start = i;
            i += 1;
            while i < n
                && (bytes[i].is_ascii_alphanumeric()
                    || bytes[i] == b'.'
                    || bytes[i] == b'_'
                    || ((bytes[i] == b'+' || bytes[i] == b'-')
                        && (bytes[i - 1] == b'e' || bytes[i - 1] == b'E')))
            {
                i += 1;
            }
            let raw: String = source[start..i].chars().filter(|&c| c != '_').collect();
            if let Ok(num) = raw.parse::<f64>() {
                if num.is_finite() {
                    toks.push(PyTok {
                        kind: PyTokKind::Number(num),
                        line,
                    });
                    continue;
                }
            }
            toks.push(PyTok {
                kind: PyTokKind::Punct('.'),
                line,
            });
            continue;
        }

        // Delimiter balance tracking
        let ch = source[i..].chars().next().unwrap_or('\0');
        if matches!(ch, '(' | '[' | '{') {
            delim_stack.push((ch, line));
        } else if matches!(ch, ')' | ']' | '}') {
            let expected = match ch {
                ')' => '(',
                ']' => '[',
                '}' => '{',
                _ => unreachable!(),
            };
            match delim_stack.pop() {
                Some((open, open_line)) if open != expected => {
                    return Err(format!(
                        "Python SyntaxError at line {line}: mismatched '{ch}' for '{open}' from line {open_line}"
                    ));
                }
                None => {
                    return Err(format!(
                        "Python SyntaxError at line {line}: unexpected closing '{ch}'"
                    ));
                }
                _ => {}
            }
        }

        toks.push(PyTok {
            kind: PyTokKind::Punct(ch),
            line,
        });
        i += ch.len_utf8();
    }

    if let Some((open, open_line)) = delim_stack.pop() {
        return Err(format!(
            "Python SyntaxError at line {open_line}: unclosed '{open}'"
        ));
    }

    Ok(toks)
}

#[derive(Debug, Clone)]
enum PyLit {
    Num(f64),
    List(Vec<PyLit>),
}

fn parse_py_lit(toks: &[PyTok], idx: &mut usize) -> Option<PyLit> {
    if *idx >= toks.len() {
        return None;
    }
    match &toks[*idx].kind {
        PyTokKind::Number(v) => {
            *idx += 1;
            Some(PyLit::Num(*v))
        }
        PyTokKind::Punct('-') => {
            *idx += 1;
            if let Some(PyTok {
                kind: PyTokKind::Number(v),
                ..
            }) = toks.get(*idx)
            {
                *idx += 1;
                Some(PyLit::Num(-*v))
            } else {
                None
            }
        }
        PyTokKind::Punct('+') => {
            *idx += 1;
            if let Some(PyTok {
                kind: PyTokKind::Number(v),
                ..
            }) = toks.get(*idx)
            {
                *idx += 1;
                Some(PyLit::Num(*v))
            } else {
                None
            }
        }
        PyTokKind::Punct('[') | PyTokKind::Punct('(') => {
            let close = if matches!(toks[*idx].kind, PyTokKind::Punct('[')) {
                ']'
            } else {
                ')'
            };
            *idx += 1;
            let mut items = Vec::new();
            while *idx < toks.len() {
                if matches!(toks[*idx].kind, PyTokKind::Newline) {
                    *idx += 1;
                    continue;
                }
                if matches!(toks[*idx].kind, PyTokKind::Punct(c) if c == close) {
                    *idx += 1;
                    return Some(PyLit::List(items));
                }
                let item = parse_py_lit(toks, idx)?;
                items.push(item);
                while *idx < toks.len() && matches!(toks[*idx].kind, PyTokKind::Newline) {
                    *idx += 1;
                }
                if *idx < toks.len() && matches!(toks[*idx].kind, PyTokKind::Punct(',')) {
                    *idx += 1;
                }
            }
            None
        }
        _ => None,
    }
}

fn skip_balanced_parens(toks: &[PyTok], open_paren_idx: usize) -> Option<usize> {
    if !matches!(
        toks.get(open_paren_idx).map(|t| &t.kind),
        Some(PyTokKind::Punct('('))
    ) {
        return None;
    }
    let mut depth = 0usize;
    let mut i = open_paren_idx;
    while i < toks.len() {
        match toks[i].kind {
            PyTokKind::Punct('(') => depth += 1,
            PyTokKind::Punct(')') => {
                depth -= 1;
                if depth == 0 {
                    return Some(i);
                }
            }
            _ => {}
        }
        i += 1;
    }
    None
}

fn split_call_args(toks: &[PyTok]) -> Vec<&[PyTok]> {
    let mut args = Vec::new();
    let mut start = 0usize;
    let mut depth = 0usize;
    for (i, tok) in toks.iter().enumerate() {
        match tok.kind {
            PyTokKind::Punct('(' | '[' | '{') => depth += 1,
            PyTokKind::Punct(')' | ']' | '}') => depth = depth.saturating_sub(1),
            PyTokKind::Punct(',') if depth == 0 => {
                args.push(&toks[start..i]);
                start = i + 1;
            }
            _ => {}
        }
    }
    if start < toks.len() {
        let tail = &toks[start..];
        if tail.iter().any(|t| !matches!(t.kind, PyTokKind::Newline)) {
            args.push(tail);
        }
    }
    args
}

fn kwarg_int(arg_slices: &[&[PyTok]], key: &str, default: usize) -> usize {
    for slice in arg_slices {
        let cleaned: Vec<&PyTok> = slice
            .iter()
            .filter(|t| !matches!(t.kind, PyTokKind::Newline))
            .collect();
        if cleaned.len() >= 3 {
            if let (PyTokKind::Ident(name), PyTokKind::Punct('=')) =
                (&cleaned[0].kind, &cleaned[1].kind)
            {
                if name == key {
                    if let PyTokKind::Number(v) = cleaned[2].kind {
                        if v.is_finite() && v >= 0.0 {
                            return v as usize;
                        }
                    }
                }
            }
        }
    }
    default
}

fn kwarg_str<'a>(arg_slices: &[&'a [PyTok]], key: &str) -> Option<&'a str> {
    for slice in arg_slices {
        let cleaned: Vec<&PyTok> = slice
            .iter()
            .filter(|t| !matches!(t.kind, PyTokKind::Newline))
            .collect();
        if cleaned.len() >= 3 {
            if let (PyTokKind::Ident(name), PyTokKind::Punct('='), PyTokKind::Str(val)) =
                (&cleaned[0].kind, &cleaned[1].kind, &cleaned[2].kind)
            {
                if name == key {
                    return Some(val.as_str());
                }
            }
        }
    }
    None
}

fn estimate_call_polys(leaf: &str, arg_slices: &[&[PyTok]]) -> (usize, bool) {
    match leaf {
        "primitive_cube_add" | "create_cube" => (6, false),
        "primitive_plane_add" | "primitive_grid_add" => (1, true),
        "create_grid" => {
            let x_seg = kwarg_int(arg_slices, "x_segments", 1);
            let y_seg = kwarg_int(arg_slices, "y_segments", 1);
            (x_seg.saturating_mul(y_seg).max(1), true)
        }
        "primitive_uv_sphere_add" | "create_uvsphere" => {
            let segs = kwarg_int(
                arg_slices,
                if leaf.contains("primitive") {
                    "segments"
                } else {
                    "u_segments"
                },
                32,
            );
            let rings = kwarg_int(
                arg_slices,
                if leaf.contains("primitive") {
                    "ring_count"
                } else {
                    "v_segments"
                },
                16,
            );
            (segs.saturating_mul(rings).max(1), false)
        }
        "primitive_ico_sphere_add" | "create_icosphere" => {
            let subdiv = kwarg_int(arg_slices, "subdivisions", 2).min(8);
            let exp = subdiv.saturating_sub(1) as u32;
            (20usize.saturating_mul(4usize.saturating_pow(exp)), false)
        }
        "primitive_cylinder_add" | "primitive_cone_add" | "create_cone" => {
            let verts = kwarg_int(
                arg_slices,
                if leaf.contains("primitive") {
                    "vertices"
                } else {
                    "segments"
                },
                32,
            );
            let caps = if leaf.contains("cylinder") || leaf == "create_cone" {
                2
            } else {
                1
            };
            (verts.saturating_add(caps).max(3), false)
        }
        "primitive_torus_add" => {
            let maj = kwarg_int(arg_slices, "major_segments", 48);
            let min_s = kwarg_int(arg_slices, "minor_segments", 12);
            (maj.saturating_mul(min_s).max(1), false)
        }
        "primitive_circle_add" => {
            if kwarg_str(arg_slices, "fill_type") == Some("NOTHING") {
                (0, true)
            } else {
                (1, true)
            }
        }
        _ => (0, false),
    }
}

struct FaceTopologySummary {
    face_count: usize,
    non_manifold_edges: usize,
    boundary_edges: usize,
    degenerate_faces: usize,
    invalid_indices: usize,
}

fn audit_face_topology(faces: &[PyLit], num_verts: Option<usize>) -> FaceTopologySummary {
    let mut edge_counts: HashMap<(i64, i64), usize> = HashMap::new();
    let mut degenerate_faces = 0usize;
    let mut invalid_indices = 0usize;

    for face in faces {
        let PyLit::List(items) = face else {
            degenerate_faces += 1;
            continue;
        };
        if items.len() < 3 {
            degenerate_faces += 1;
            continue;
        }
        let mut indices = Vec::with_capacity(items.len());
        let mut valid_nums = true;
        for item in items {
            if let PyLit::Num(v) = item {
                indices.push(*v as i64);
            } else {
                valid_nums = false;
                break;
            }
        }
        if !valid_nums {
            degenerate_faces += 1;
            continue;
        }
        let unique: HashSet<i64> = indices.iter().copied().collect();
        if unique.len() < 3 {
            degenerate_faces += 1;
            continue;
        }
        if let Some(nv) = num_verts {
            if indices.iter().any(|&idx| idx < 0 || (idx as usize) >= nv) {
                invalid_indices += 1;
                continue;
            }
        }

        let k = indices.len();
        for idx in 0..k {
            let a = indices[idx];
            let b = indices[(idx + 1) % k];
            let edge = if a < b { (a, b) } else { (b, a) };
            *edge_counts.entry(edge).or_insert(0) += 1;
        }
    }

    let non_manifold_edges = edge_counts.values().filter(|&&c| c > 2).count();
    let boundary_edges = edge_counts.values().filter(|&&c| c == 1).count();
    FaceTopologySummary {
        face_count: faces.len(),
        non_manifold_edges,
        boundary_edges,
        degenerate_faces,
        invalid_indices,
    }
}

fn collect_uv_pairs_from_lit(lit: &PyLit, out: &mut Vec<(f64, f64)>) {
    if let PyLit::List(items) = lit {
        if items.len() == 2 {
            if let (PyLit::Num(u), PyLit::Num(v)) = (&items[0], &items[1]) {
                out.push((*u, *v));
                return;
            }
        }
        for item in items {
            collect_uv_pairs_from_lit(item, out);
        }
    }
}

fn extract_uv_pairs_from_rhs(rhs: &[PyTok]) -> Vec<(f64, f64)> {
    let mut slice = rhs;
    // Handle Vector((u, v)) or mathutils.Vector((u, v))
    for i in 0..rhs.len() {
        if let PyTokKind::Ident(id) = &rhs[i].kind {
            if id == "Vector"
                && i + 1 < rhs.len()
                && matches!(rhs[i + 1].kind, PyTokKind::Punct('('))
            {
                if let Some(close_idx) = skip_balanced_parens(rhs, i + 1) {
                    slice = &rhs[i + 2..close_idx];
                    break;
                }
            }
        }
    }
    let mut idx = 0usize;
    let mut pairs = Vec::new();
    if let Some(lit) = parse_py_lit(slice, &mut idx) {
        collect_uv_pairs_from_lit(&lit, &mut pairs);
    }
    pairs
}

fn dotted_prefix_before(toks: &[PyTok], ident_or_end: usize) -> Vec<(String, usize)> {
    // Walk backwards across `ident . ident . ...`
    let mut parts: Vec<(String, usize)> = Vec::new();
    let mut pos = ident_or_end;
    loop {
        if let PyTokKind::Ident(ref s) = toks[pos].kind {
            parts.push((s.clone(), toks[pos].line));
        } else {
            break;
        }
        if pos >= 2 && matches!(toks[pos - 1].kind, PyTokKind::Punct('.')) {
            if matches!(toks[pos - 2].kind, PyTokKind::Ident(_)) {
                pos -= 2;
                continue;
            }
        }
        break;
    }
    parts.reverse();
    parts
}

/// Static execution-boundary screener and geometry/UV/budget auditor for `bpy`/`bmesh` scripts.
#[derive(Debug, Clone)]
pub struct BlenderBmeshVerifier {
    pub default_max_polys: usize,
    pub require_watertight: bool,
}

impl Default for BlenderBmeshVerifier {
    fn default() -> Self {
        Self {
            default_max_polys: 50_000,
            require_watertight: true,
        }
    }
}

impl BlenderBmeshVerifier {
    pub fn new() -> Self {
        Self::default()
    }
}

impl RealityVerifier for BlenderBmeshVerifier {
    fn name(&self) -> &str {
        "blender-bmesh"
    }

    fn domain(&self) -> &str {
        "blender_3d"
    }

    fn verify(&self, artifact: &str, spec: Option<&Value>) -> VerifyResult {
        let start = Instant::now();
        let empty_obj = Value::Object(Map::new());
        let spec_val = spec.unwrap_or(&empty_obj);

        if artifact.trim().is_empty() {
            return VerifyResult::new(
                false,
                0.0,
                "Blender script artifact is empty.",
                json!({"ast_valid": false}),
                self.name(),
                elapsed_us(start),
            );
        }

        let toks = match tokenize_python(artifact) {
            Ok(t) => t,
            Err(err) => {
                return VerifyResult::new(
                    false,
                    0.0,
                    err,
                    json!({"ast_valid": false}),
                    self.name(),
                    elapsed_us(start),
                );
            }
        };

        let mut blocked_modules: HashSet<String> =
            BLOCKED_BLENDER_MODULES.iter().map(|s| s.to_string()).collect();
        for extra in collect_string_array(spec_val.get("blocked_modules")) {
            blocked_modules.insert(extra);
        }
        let blocked_os: HashSet<&str> = BLOCKED_OS_ATTRS.iter().copied().collect();
        let blocked_builtins: HashSet<&str> = BLOCKED_BUILTINS.iter().copied().collect();

        let mut errors: Vec<String> = Vec::new();
        let mut screen_violations: Vec<String> = Vec::new();
        let mut uses_bpy = false;
        let mut uses_bmesh = false;

        let mut env_literals: HashMap<String, PyLit> = HashMap::new();
        let mut ast_polys = 0usize;
        let mut subsurf_factor = 1usize;
        let mut ast_non_manifold = 0usize;
        let mut ast_boundary_edges = 0usize;
        let mut ast_degenerate_faces = 0usize;
        let mut ast_invalid_indices = 0usize;
        let mut has_open_primitive = false;
        let mut has_closing_op = false;
        let mut has_uv_unwrap = false;
        let mut ast_uv_pairs: Vec<(f64, f64)> = Vec::new();
        let mut ast_out_of_bounds_uvs: Vec<(usize, f64, f64)> = Vec::new();

        // Statement-level scan for imports and top-level assignments
        let mut stmt_start = 0usize;
        while stmt_start < toks.len() {
            let mut stmt_end = stmt_start;
            let mut paren_depth = 0usize;
            while stmt_end < toks.len() {
                match toks[stmt_end].kind {
                    PyTokKind::Punct('(' | '[' | '{') => paren_depth += 1,
                    PyTokKind::Punct(')' | ']' | '}') => {
                        paren_depth = paren_depth.saturating_sub(1);
                    }
                    PyTokKind::Newline | PyTokKind::Punct(';') if paren_depth == 0 => break,
                    _ => {}
                }
                stmt_end += 1;
            }
            let stmt = &toks[stmt_start..stmt_end];
            if !stmt.is_empty() {
                // `import a, b.c as d`
                if matches!(&stmt[0].kind, PyTokKind::Ident(k) if k == "import") {
                    let mut p = 1usize;
                    while p < stmt.len() {
                        if let PyTokKind::Ident(ref mod_part) = stmt[p].kind {
                            let root_mod = mod_part.as_str();
                            let line = stmt[p].line;
                            if root_mod == "bpy" {
                                uses_bpy = true;
                            } else if root_mod == "bmesh" {
                                uses_bmesh = true;
                            }
                            if blocked_modules.contains(root_mod) {
                                screen_violations.push(format!(
                                    "Blocked import '{root_mod}' at line {line}"
                                ));
                            }
                            while p < stmt.len()
                                && !matches!(stmt[p].kind, PyTokKind::Punct(','))
                            {
                                p += 1;
                            }
                        }
                        p += 1;
                    }
                }
                // `from mod import name, ...`
                else if matches!(&stmt[0].kind, PyTokKind::Ident(k) if k == "from") {
                    if let Some(PyTok {
                        kind: PyTokKind::Ident(root_mod),
                        line,
                    }) = stmt.get(1)
                    {
                        if root_mod == "bpy" {
                            uses_bpy = true;
                        } else if root_mod == "bmesh" {
                            uses_bmesh = true;
                        }
                        if blocked_modules.contains(root_mod.as_str()) {
                            screen_violations.push(format!(
                                "Blocked import from '{root_mod}' at line {line}"
                            ));
                        }
                        if root_mod == "os" {
                            if let Some(imp_pos) = stmt.iter().position(|t| {
                                matches!(&t.kind, PyTokKind::Ident(k) if k == "import")
                            }) {
                                for tok in &stmt[imp_pos + 1..] {
                                    match &tok.kind {
                                        PyTokKind::Ident(attr)
                                            if blocked_os.contains(attr.as_str()) =>
                                        {
                                            screen_violations.push(format!(
                                                "Blocked import 'os.{attr}' at line {}",
                                                tok.line
                                            ));
                                        }
                                        PyTokKind::Punct('*') => {
                                            screen_violations.push(format!(
                                                "Blocked import 'os.*' at line {}",
                                                tok.line
                                            ));
                                        }
                                        _ => {}
                                    }
                                }
                            }
                        }
                    }
                }

                // Assignments: `var = literal` and `*.uv = ...` / `uvs = ...`
                if let Some(eq_pos) = stmt.iter().position(|t| {
                    matches!(t.kind, PyTokKind::Punct('='))
                }) {
                    // Ensure it's `=` and not `==`
                    let is_eq_eq = eq_pos + 1 < stmt.len()
                        && matches!(stmt[eq_pos + 1].kind, PyTokKind::Punct('='));
                    let is_cmp_before = eq_pos > 0
                        && matches!(
                            stmt[eq_pos - 1].kind,
                            PyTokKind::Punct('=' | '!' | '<' | '>')
                        );
                    if !is_eq_eq && !is_cmp_before && eq_pos > 0 {
                        let lhs = &stmt[..eq_pos];
                        let rhs = &stmt[eq_pos + 1..];
                        if lhs.len() == 1 {
                            if let PyTokKind::Ident(ref var_name) = lhs[0].kind {
                                let mut idx = 0usize;
                                if let Some(lit) = parse_py_lit(rhs, &mut idx) {
                                    env_literals.insert(var_name.clone(), lit);
                                }
                            }
                        }
                        let is_uv_target = match lhs.last().map(|t| &t.kind) {
                            Some(PyTokKind::Ident(id)) => {
                                (lhs.len() >= 2
                                    && matches!(lhs[lhs.len() - 2].kind, PyTokKind::Punct('.'))
                                    && id == "uv")
                                    || (lhs.len() == 1
                                        && matches!(
                                            id.as_str(),
                                            "uvs" | "uv_coords" | "uv_points"
                                        ))
                            }
                            _ => false,
                        };
                        if is_uv_target {
                            let pairs = extract_uv_pairs_from_rhs(rhs);
                            let line = stmt[eq_pos].line;
                            for (u, v) in &pairs {
                                if *u < 0.0 || *u > 1.0 || *v < 0.0 || *v > 1.0 {
                                    ast_out_of_bounds_uvs.push((line, *u, *v));
                                }
                            }
                            ast_uv_pairs.extend(pairs);
                        }
                    }
                }
            }
            stmt_start = stmt_end + 1;
        }

        // Token-level scan for calls & dotted attribute access (`os.system`, `subprocess.run`, `eval(`, `from_pydata`, primitives)
        let mut i = 0usize;
        while i < toks.len() {
            if let PyTokKind::Ident(ident) = &toks[i].kind {
                if ident == "__builtins__" || ident == "__loader__" || ident == "__spec__" {
                    screen_violations.push(format!(
                        "Blocked reflective builtin '{ident}' at line {}",
                        toks[i].line
                    ));
                }
            }
            if matches!(toks[i].kind, PyTokKind::Ident(_)) {
                // Check dotted attribute access `os.<blocked>` even without call parens
                if i + 2 < toks.len()
                    && matches!(toks[i + 1].kind, PyTokKind::Punct('.'))
                {
                    if let (PyTokKind::Ident(ref base), PyTokKind::Ident(ref attr)) =
                        (&toks[i].kind, &toks[i + 2].kind)
                    {
                        if base == "os" && blocked_os.contains(attr.as_str()) {
                            screen_violations.push(format!(
                                "Blocked OS call 'os.{attr}' at line {}",
                                toks[i].line
                            ));
                        }
                    }
                }

                // Check call `...ident(...)`
                if i + 1 < toks.len() && matches!(toks[i + 1].kind, PyTokKind::Punct('(')) {
                    let chain = dotted_prefix_before(&toks, i);
                    let cname: String = chain
                        .iter()
                        .map(|(s, _)| s.as_str())
                        .collect::<Vec<_>>()
                        .join(".");
                    let call_line = toks[i].line;
                    let leaf = chain.last().map(|(s, _)| s.as_str()).unwrap_or("");
                    let root = chain.first().map(|(s, _)| s.as_str()).unwrap_or("");

                    if chain.len() == 1 && blocked_builtins.contains(leaf) {
                        screen_violations.push(format!(
                            "Blocked builtin '{leaf}()' at line {call_line}"
                        ));
                    } else if chain.len() >= 2
                        && root == "os"
                        && blocked_os.contains(chain[1].0.as_str())
                    {
                        screen_violations.push(format!(
                            "Blocked call '{cname}()' at line {call_line}"
                        ));
                    } else if blocked_modules.contains(root) && chain.len() >= 2 {
                        screen_violations.push(format!(
                            "Blocked call '{cname}()' at line {call_line}"
                        ));
                    }

                    if matches!(
                        leaf,
                        "solidify"
                            | "extrude"
                            | "extrude_region_move"
                            | "holes_fill"
                            | "bridge_edge_loops"
                    ) {
                        has_closing_op = true;
                    }
                    if matches!(
                        leaf,
                        "unwrap"
                            | "smart_project"
                            | "cube_project"
                            | "cylinder_project"
                            | "sphere_project"
                    ) {
                        has_uv_unwrap = true;
                    }

                    if let Some(close_idx) = skip_balanced_parens(&toks, i + 1) {
                        let inner_toks = &toks[i + 2..close_idx];
                        let arg_slices = split_call_args(inner_toks);

                        // Subsurf modifier estimation: modifiers.new(..., "SUBSURF")
                        if leaf == "new" && cname.contains("modifiers") && arg_slices.len() >= 2 {
                            let has_subsurf = arg_slices[1].iter().any(|t| {
                                matches!(&t.kind, PyTokKind::Str(s) if s == "SUBSURF")
                            });
                            if has_subsurf {
                                subsurf_factor = subsurf_factor.saturating_mul(4);
                            }
                        }

                        let (poly_est, is_open) = estimate_call_polys(leaf, &arg_slices);
                        if poly_est > 0 {
                            ast_polys = ast_polys.saturating_add(poly_est);
                            if is_open {
                                has_open_primitive = true;
                            }
                        }

                        // Static topology audit for from_pydata(verts, edges, faces)
                        if leaf == "from_pydata" && arg_slices.len() >= 3 {
                            let resolve_lit = |slice: &[PyTok]| -> Option<PyLit> {
                                let clean: Vec<PyTok> = slice
                                    .iter()
                                    .filter(|t| !matches!(t.kind, PyTokKind::Newline))
                                    .cloned()
                                    .collect();
                                if clean.len() == 1 {
                                    if let PyTokKind::Ident(ref name) = clean[0].kind {
                                        return env_literals.get(name).cloned();
                                    }
                                }
                                let mut idx = 0usize;
                                parse_py_lit(&clean, &mut idx)
                            };

                            let verts_lit = resolve_lit(arg_slices[0]);
                            let faces_lit = resolve_lit(arg_slices[2]);
                            if let Some(PyLit::List(faces)) = faces_lit {
                                let num_verts = match verts_lit {
                                    Some(PyLit::List(ref v)) => Some(v.len()),
                                    _ => None,
                                };
                                let topo = audit_face_topology(&faces, num_verts);
                                ast_polys = ast_polys.saturating_add(topo.face_count);
                                ast_non_manifold += topo.non_manifold_edges;
                                ast_boundary_edges += topo.boundary_edges;
                                ast_degenerate_faces += topo.degenerate_faces;
                                ast_invalid_indices += topo.invalid_indices;
                            }
                        }
                    }
                }
            }
            i += 1;
        }

        if has_open_primitive && !has_closing_op {
            ast_boundary_edges = ast_boundary_edges.max(4);
        }
        ast_polys = ast_polys.saturating_mul(subsurf_factor);

        // Deduplicate identical screen violation lines while preserving order.
        let mut seen_viol = HashSet::new();
        screen_violations.retain(|v| seen_viol.insert(v.clone()));

        let mut checks_passed = 0usize;
        let mut total_checks = 0usize;

        // 1. Execution boundary screen
        total_checks += 1;
        if screen_violations.is_empty() {
            checks_passed += 1;
        } else {
            errors.extend(screen_violations.iter().cloned());
        }

        // Optional bpy/bmesh import check
        if json_bool(spec_val.get("require_blender_imports"), false) {
            total_checks += 1;
            if uses_bpy || uses_bmesh {
                checks_passed += 1;
            } else {
                errors.push("Script does not import 'bpy' or 'bmesh'.".to_string());
            }
        }

        // Merge spec["scene_metrics"] with static script metrics
        let scene_metrics = spec_val
            .get("scene_metrics")
            .filter(|v| v.is_object())
            .unwrap_or(&empty_obj);
        let max_polys = json_usize(spec_val.get("max_polys"), self.default_max_polys);
        let require_watertight =
            json_bool(spec_val.get("require_watertight"), self.require_watertight);

        let poly_count = json_usize(
            scene_metrics
                .get("poly_count")
                .or_else(|| scene_metrics.get("polys"))
                .or_else(|| scene_metrics.get("face_count")),
            ast_polys,
        );
        let non_manifold_edges = json_usize(
            scene_metrics.get("non_manifold_edges"),
            ast_non_manifold,
        );
        let non_manifold_verts = json_usize(
            scene_metrics
                .get("non_manifold_verts")
                .or_else(|| scene_metrics.get("non_manifold_vertices")),
            0,
        );
        let boundary_edges = json_usize(
            scene_metrics
                .get("boundary_edges")
                .or_else(|| scene_metrics.get("open_edges")),
            ast_boundary_edges,
        );
        let degenerate_faces = json_usize(
            scene_metrics.get("degenerate_faces"),
            ast_degenerate_faces,
        );

        // 2. Poly budget audit
        total_checks += 1;
        if poly_count <= max_polys {
            checks_passed += 1;
        } else {
            errors.push(format!(
                "Poly count {poly_count} exceeds max_polys budget {max_polys}."
            ));
        }

        // 3. Manifold / watertight topology audit
        total_checks += 1;
        let mut manifold_ok = true;
        let explicit_manifold = scene_metrics
            .get("is_manifold")
            .or_else(|| scene_metrics.get("manifold"))
            .and_then(Value::as_bool);
        if explicit_manifold == Some(false) {
            manifold_ok = false;
            errors.push("Geometry reported is_manifold=false.".to_string());
        }
        if non_manifold_edges > 0 || non_manifold_verts > 0 {
            manifold_ok = false;
            errors.push(format!(
                "Non-manifold geometry detected: non_manifold_edges={non_manifold_edges}, non_manifold_verts={non_manifold_verts}."
            ));
        }
        let explicit_watertight = scene_metrics
            .get("is_watertight")
            .or_else(|| scene_metrics.get("watertight"))
            .and_then(Value::as_bool);
        if require_watertight {
            if explicit_watertight == Some(false) {
                manifold_ok = false;
                errors.push("Geometry reported watertight=false.".to_string());
            }
            if boundary_edges > 0 {
                manifold_ok = false;
                errors.push(format!(
                    "Non-watertight mesh: boundary_edges={boundary_edges}."
                ));
            }
        }
        if degenerate_faces > 0 || ast_invalid_indices > 0 {
            manifold_ok = false;
            errors.push(format!(
                "Invalid mesh topology: degenerate_faces={degenerate_faces}, invalid_indices={ast_invalid_indices}."
            ));
        }
        if manifold_ok {
            checks_passed += 1;
        }

        // 4. UV [0.0, 1.0] bounds audit
        total_checks += 1;
        let mut uv_ok = true;
        for (ln, u, v) in &ast_out_of_bounds_uvs {
            uv_ok = false;
            errors.push(format!(
                "UV coordinate ({u}, {v}) at line {ln} out of [0.0, 1.0] bounds."
            ));
        }

        if json_i64(scene_metrics.get("out_of_bounds_uv_count")).unwrap_or(0) > 0 {
            uv_ok = false;
            errors.push(format!(
                "scene_metrics reported out_of_bounds_uv_count={}.",
                scene_metrics
                    .get("out_of_bounds_uv_count")
                    .unwrap_or(&Value::Null)
            ));
        }

        if let Some(uv_min_val) = scene_metrics.get("uv_min") {
            let violates = match uv_min_val {
                Value::Array(arr) => arr
                    .iter()
                    .filter_map(|x| json_f64(Some(x)))
                    .any(|x| !x.is_finite() || x < 0.0),
                _ => json_f64(Some(uv_min_val)).is_some_and(|x| !x.is_finite() || x < 0.0),
            };
            if violates {
                uv_ok = false;
                errors.push(format!(
                    "scene_metrics uv_min={uv_min_val} violates >= 0.0 bound."
                ));
            }
        }

        if let Some(uv_max_val) = scene_metrics.get("uv_max") {
            let violates = match uv_max_val {
                Value::Array(arr) => arr
                    .iter()
                    .filter_map(|x| json_f64(Some(x)))
                    .any(|x| !x.is_finite() || x > 1.0),
                _ => json_f64(Some(uv_max_val)).is_some_and(|x| !x.is_finite() || x > 1.0),
            };
            if violates {
                uv_ok = false;
                errors.push(format!(
                    "scene_metrics uv_max={uv_max_val} violates <= 1.0 bound."
                ));
            }
        }

        if let Some(uv_bounds) = scene_metrics.get("uv_bounds") {
            match uv_bounds {
                Value::Array(arr) if arr.len() == 4 => {
                    let coords: Vec<f64> = arr.iter().filter_map(|x| json_f64(Some(x))).collect();
                    if coords.len() == 4
                        && (coords[0] < 0.0
                            || coords[1] < 0.0
                            || coords[2] > 1.0
                            || coords[3] > 1.0)
                    {
                        uv_ok = false;
                        errors.push(format!(
                            "scene_metrics uv_bounds={uv_bounds} violates [0.0, 1.0]."
                        ));
                    }
                }
                Value::Object(map) => {
                    for k in ["u_min", "v_min"] {
                        if let Some(v) = json_f64(map.get(k)) {
                            if v < 0.0 {
                                uv_ok = false;
                                errors.push(format!("scene_metrics uv_bounds.{k}={v} < 0.0."));
                            }
                        }
                    }
                    for k in ["u_max", "v_max"] {
                        if let Some(v) = json_f64(map.get(k)) {
                            if v > 1.0 {
                                uv_ok = false;
                                errors.push(format!("scene_metrics uv_bounds.{k}={v} > 1.0."));
                            }
                        }
                    }
                }
                _ => {}
            }
        }

        if let Some(Value::Array(coords)) = scene_metrics.get("uv_coords") {
            for (idx, pair) in coords.iter().enumerate() {
                if let Value::Array(arr) = pair {
                    if arr.len() >= 2 {
                        if let (Some(u), Some(v)) =
                            (json_f64(arr.first()), json_f64(arr.get(1)))
                        {
                            if u < 0.0 || u > 1.0 || v < 0.0 || v > 1.0 {
                                uv_ok = false;
                                errors.push(format!(
                                    "scene_metrics uv_coords[{idx}]=({u}, {v}) out of [0.0, 1.0]."
                                ));
                            }
                        }
                    }
                }
            }
        }

        if json_bool(spec_val.get("require_uvs"), false) {
            let has_any_uv = !ast_uv_pairs.is_empty()
                || has_uv_unwrap
                || ["uv_min", "uv_max", "uv_bounds", "uv_coords"]
                    .iter()
                    .any(|k| scene_metrics.get(*k).is_some());
            if !has_any_uv {
                uv_ok = false;
                errors.push("UV coordinates or unwrap required by spec but none found.".to_string());
            }
        }

        if uv_ok {
            checks_passed += 1;
        }

        let passed = errors.is_empty();
        let score = score_from_checks(checks_passed, total_checks, passed);
        let watertight_ok =
            (!require_watertight || (explicit_watertight != Some(false) && boundary_edges == 0))
                && non_manifold_edges == 0
                && non_manifold_verts == 0;

        VerifyResult::new(
            passed,
            score,
            errors.join("\n"),
            json!({
                "ast_valid": true,
                "uses_bpy": uses_bpy,
                "uses_bmesh": uses_bmesh,
                "screen_violations": screen_violations.len(),
                "poly_count": poly_count,
                "max_polys": max_polys,
                "non_manifold_edges": non_manifold_edges,
                "non_manifold_verts": non_manifold_verts,
                "boundary_edges": boundary_edges,
                "degenerate_faces": degenerate_faces,
                "watertight": watertight_ok,
                "ast_uv_pair_count": ast_uv_pairs.len(),
                "has_uv_unwrap": has_uv_unwrap,
                "uv_bounds_ok": uv_ok,
            }),
            self.name(),
            elapsed_us(start),
        )
    }
}

// ---------------------------------------------------------------------------
// Game Loop / ECS Verifier
// ---------------------------------------------------------------------------

fn value_to_node_label(v: &Value) -> Option<String> {
    match v {
        Value::String(s) => Some(s.clone()),
        Value::Number(n) => Some(n.to_string()),
        Value::Bool(b) => Some(b.to_string()),
        _ => None,
    }
}

fn bfs_reachable(
    adj: &HashMap<String, Vec<String>>,
    start: &str,
) -> (HashSet<String>, HashMap<String, usize>) {
    let mut visited = HashSet::new();
    let mut dist = HashMap::new();
    let mut queue = VecDeque::new();

    visited.insert(start.to_string());
    dist.insert(start.to_string(), 0usize);
    queue.push_back(start.to_string());

    while let Some(cur) = queue.pop_front() {
        let cur_dist = dist[&cur];
        if let Some(neighbors) = adj.get(&cur) {
            for nxt in neighbors {
                if visited.insert(nxt.clone()) {
                    dist.insert(nxt.clone(), cur_dist + 1);
                    queue.push_back(nxt.clone());
                }
            }
        }
    }

    (visited, dist)
}

fn push_graph_edge(
    nodes: &mut BTreeSet<String>,
    fwd: &mut HashMap<String, Vec<String>>,
    rev: &mut HashMap<String, Vec<String>>,
    u: String,
    v: String,
) {
    nodes.insert(u.clone());
    nodes.insert(v.clone());
    fwd.entry(u.clone()).or_default().push(v.clone());
    fwd.entry(v.clone()).or_default();
    rev.entry(v).or_default().push(u.clone());
    rev.entry(u).or_default();
}

fn build_graph(
    nodes_raw: Option<&Value>,
    edges_raw: Option<&Value>,
    default_directed_for_list: bool,
    explicit_directed: Option<bool>,
) -> (
    BTreeSet<String>,
    HashMap<String, Vec<String>>,
    HashMap<String, Vec<String>>,
) {
    let mut nodes: BTreeSet<String> = BTreeSet::new();
    let mut fwd: HashMap<String, Vec<String>> = HashMap::new();
    let mut rev: HashMap<String, Vec<String>> = HashMap::new();

    if let Some(Value::Array(arr)) = nodes_raw {
        for item in arr {
            if let Some(lbl) = value_to_node_label(item) {
                fwd.entry(lbl.clone()).or_default();
                rev.entry(lbl.clone()).or_default();
                nodes.insert(lbl);
            }
        }
    }

    match edges_raw {
        Some(Value::Object(map)) => {
            let directed = explicit_directed.unwrap_or(true);
            for (src, targets) in map {
                let u = src.clone();
                nodes.insert(u.clone());
                fwd.entry(u.clone()).or_default();
                rev.entry(u.clone()).or_default();
                if let Value::Array(arr) = targets {
                    for dst in arr {
                        if let Some(v) = value_to_node_label(dst) {
                            push_graph_edge(&mut nodes, &mut fwd, &mut rev, u.clone(), v.clone());
                            if !directed && u != v {
                                push_graph_edge(&mut nodes, &mut fwd, &mut rev, v, u.clone());
                            }
                        }
                    }
                }
            }
        }
        Some(Value::Array(arr)) => {
            let directed = explicit_directed.unwrap_or(default_directed_for_list);
            for edge in arr {
                if let Value::Array(pair) = edge {
                    if pair.len() >= 2 {
                        if let (Some(u), Some(v)) = (
                            value_to_node_label(&pair[0]),
                            value_to_node_label(&pair[1]),
                        ) {
                            push_graph_edge(&mut nodes, &mut fwd, &mut rev, u.clone(), v.clone());
                            if !directed && u != v {
                                push_graph_edge(&mut nodes, &mut fwd, &mut rev, v, u);
                            }
                        }
                    }
                }
            }
        }
        _ => {}
    }

    (nodes, fwd, rev)
}

/// Deterministic headless ECS/frame-budget, navmesh BFS, economy, and FSM deadlock verifier.
#[derive(Debug, Clone)]
pub struct GameLoopVerifier {
    pub max_frame_time_ms: f64,
    pub min_economy_ratio: f64,
    pub max_economy_ratio: f64,
}

impl Default for GameLoopVerifier {
    fn default() -> Self {
        Self {
            max_frame_time_ms: 16.6,
            min_economy_ratio: 0.5,
            max_economy_ratio: 1.5,
        }
    }
}

impl GameLoopVerifier {
    pub fn new() -> Self {
        Self::default()
    }
}

impl RealityVerifier for GameLoopVerifier {
    fn name(&self) -> &str {
        "game-tick"
    }

    fn domain(&self) -> &str {
        "game_design"
    }

    fn verify(&self, artifact: &str, spec: Option<&Value>) -> VerifyResult {
        let start = Instant::now();
        let empty_obj = Value::Object(Map::new());
        let spec_val = spec.unwrap_or(&empty_obj);

        if artifact.trim().is_empty() {
            return VerifyResult::new(
                false,
                0.0,
                "Game spec artifact is empty.",
                json!({}),
                self.name(),
                elapsed_us(start),
            );
        }

        let game: Value = match serde_json::from_str(artifact) {
            Ok(v) => v,
            Err(err) => {
                return VerifyResult::new(
                    false,
                    0.0,
                    format!("Invalid game spec JSON: {err}"),
                    json!({}),
                    self.name(),
                    elapsed_us(start),
                );
            }
        };

        let Some(game_obj) = game.as_object() else {
            return VerifyResult::new(
                false,
                0.0,
                "Game spec must be a non-empty JSON object.",
                json!({}),
                self.name(),
                elapsed_us(start),
            );
        };
        if game_obj.is_empty() {
            return VerifyResult::new(
                false,
                0.0,
                "Game spec must be a non-empty JSON object.",
                json!({}),
                self.name(),
                elapsed_us(start),
            );
        }

        let mut errors: Vec<String> = Vec::new();
        let mut checks_passed = 0usize;
        let mut total_checks = 0usize;

        let max_frame_ms =
            json_f64(spec_val.get("max_frame_time_ms")).unwrap_or(self.max_frame_time_ms);
        let min_eco_ratio =
            json_f64(spec_val.get("min_economy_ratio")).unwrap_or(self.min_economy_ratio);
        let max_eco_ratio =
            json_f64(spec_val.get("max_economy_ratio")).unwrap_or(self.max_economy_ratio);

        // 1. Frame-time budget (< 16.6 ms for 60 FPS)
        let has_frame_section = ["frame_time_ms", "frame_times_ms", "systems", "ecs"]
            .iter()
            .any(|k| game_obj.contains_key(*k));
        let mut observed_peak_ms: Option<f64> = None;
        let mut simulated_ticks = 0usize;

        if has_frame_section || json_bool(spec_val.get("require_frame_time"), false) {
            total_checks += 1;
            let ecs_cfg = game_obj.get("ecs").and_then(Value::as_object);
            let systems = game_obj
                .get("systems")
                .or_else(|| ecs_cfg.and_then(|c| c.get("systems")));

            let mut frame_candidates: Vec<f64> = Vec::new();
            let mut invalid_frame_val = false;

            if let Some(ft) = game_obj.get("frame_time_ms").filter(|v| !v.is_null()) {
                match json_f64(Some(ft)) {
                    Some(v) => frame_candidates.push(v),
                    None => invalid_frame_val = true,
                }
            }
            if let Some(Value::Array(arr)) = game_obj.get("frame_times_ms") {
                for v in arr {
                    match json_f64(Some(v)) {
                        Some(f) => frame_candidates.push(f),
                        None => invalid_frame_val = true,
                    }
                }
            }

            if let Some(Value::Array(sys_list)) = systems {
                if !sys_list.is_empty() {
                    const MAX_GAME_SIMULATED_TICKS: usize = 10_000;
                    let raw_ticks = json_usize(
                        game_obj
                            .get("ticks")
                            .or_else(|| ecs_cfg.and_then(|c| c.get("ticks"))),
                        60,
                    );
                    let ticks = if raw_ticks > MAX_GAME_SIMULATED_TICKS {
                        errors.push(format!(
                            "Game ticks {raw_ticks} exceeds maximum of {MAX_GAME_SIMULATED_TICKS}."
                        ));
                        MAX_GAME_SIMULATED_TICKS
                    } else {
                        raw_ticks.max(1)
                    };
                    let default_entities = game_obj
                        .get("entities")
                        .or_else(|| ecs_cfg.and_then(|c| c.get("entities")))
                        .and_then(Value::as_array)
                        .map_or(0, Vec::len);
                    let entity_count = json_usize(
                        game_obj
                            .get("entity_count")
                            .or_else(|| ecs_cfg.and_then(|c| c.get("entity_count"))),
                        default_entities,
                    ) as i64;
                    let spawn_per_tick =
                        json_i64(ecs_cfg.and_then(|c| c.get("spawn_per_tick"))).unwrap_or(0);
                    let despawn_per_tick =
                        json_i64(ecs_cfg.and_then(|c| c.get("despawn_per_tick"))).unwrap_or(0);

                    let mut active_entities = entity_count.max(0);
                    for _ in 0..ticks {
                        simulated_ticks += 1;
                        let mut tick_ms = 0.0f64;
                        for sys_item in sys_list {
                            if let Some(sys_obj) = sys_item.as_object() {
                                let base_ms = json_f64(
                                    sys_obj.get("base_ms").or_else(|| sys_obj.get("cost_ms")),
                                )
                                .unwrap_or(0.0);
                                let per_ent =
                                    json_f64(sys_obj.get("cost_ms_per_entity")).unwrap_or(0.0);
                                tick_ms += base_ms + per_ent * (active_entities as f64);
                            }
                        }
                        frame_candidates.push(tick_ms);
                        active_entities = (active_entities + spawn_per_tick - despawn_per_tick).max(0);
                    }
                }
            }

            if invalid_frame_val {
                errors.push("Frame-time values must be finite numbers.".to_string());
            } else if frame_candidates.is_empty() {
                errors.push(
                    "Frame-time section present/required but no frame_time_ms or systems provided."
                        .to_string(),
                );
            } else if frame_candidates.iter().any(|&v| !v.is_finite() || v < 0.0) {
                errors.push("Frame-time values must be finite and non-negative.".to_string());
            } else {
                let peak = frame_candidates
                    .iter()
                    .copied()
                    .fold(0.0f64, f64::max);
                observed_peak_ms = Some(peak);
                if peak < max_frame_ms {
                    checks_passed += 1;
                } else {
                    errors.push(format!(
                        "Frame-time spike: peak {peak:.3} ms >= {max_frame_ms:.3} ms budget."
                    ));
                }
            }
        }

        // 2. Navmesh BFS reachability & zero soft-lock traps
        let top_level_nav = if !game_obj.contains_key("navmesh")
            && ["spawn", "goal", "edges"]
                .iter()
                .any(|k| game_obj.contains_key(*k))
        {
            Some(json!({
                "nodes": game_obj.get("nodes").cloned().unwrap_or(json!([])),
                "edges": game_obj.get("edges").cloned().unwrap_or(json!({})),
                "spawn": game_obj.get("spawn").cloned().unwrap_or(Value::Null),
                "goal": game_obj.get("goal").cloned().unwrap_or(Value::Null),
                "directed": game_obj.get("directed").cloned().unwrap_or(Value::Null),
            }))
        } else {
            None
        };
        let navmesh = game_obj
            .get("navmesh")
            .filter(|v| v.is_object())
            .or(top_level_nav.as_ref());

        let mut nav_reachable: Option<bool> = None;
        let mut shortest_path_len: Option<usize> = None;
        let mut soft_lock_nodes: Vec<String> = Vec::new();

        if navmesh.is_some() || json_bool(spec_val.get("require_navmesh"), false) {
            total_checks += 1;
            match navmesh.and_then(Value::as_object) {
                None => {
                    errors.push("Navmesh required by spec but missing.".to_string());
                }
                Some(nav_obj) => {
                    let spawn = nav_obj.get("spawn").and_then(value_to_node_label);
                    let goal = nav_obj.get("goal").and_then(value_to_node_label);
                    match (spawn, goal) {
                        (Some(spawn_s), Some(goal_s)) => {
                            let explicit_dir =
                                nav_obj.get("directed").and_then(Value::as_bool);
                            let (nodes, fwd, rev) = build_graph(
                                nav_obj.get("nodes"),
                                nav_obj.get("edges"),
                                false,
                                explicit_dir,
                            );
                            if !nodes.contains(&spawn_s) || !nodes.contains(&goal_s) {
                                errors.push(format!(
                                    "Navmesh spawn='{spawn_s}' or goal='{goal_s}' not present in graph nodes."
                                ));
                            } else {
                                let (from_spawn, dist) = bfs_reachable(&fwd, &spawn_s);
                                let reachable = from_spawn.contains(&goal_s);
                                nav_reachable = Some(reachable);
                                if !reachable {
                                    errors.push(format!(
                                        "Navmesh soft-lock: goal '{goal_s}' is unreachable from spawn '{spawn_s}'."
                                    ));
                                } else {
                                    shortest_path_len = dist.get(&goal_s).copied();
                                    let (can_reach_goal, _) = bfs_reachable(&rev, &goal_s);
                                    let mut traps: Vec<String> = from_spawn
                                        .difference(&can_reach_goal)
                                        .cloned()
                                        .collect();
                                    traps.sort();
                                    soft_lock_nodes = traps;
                                    if !soft_lock_nodes.is_empty() {
                                        errors.push(format!(
                                            "Navmesh soft-lock detected: reachable node(s) cannot reach goal '{goal_s}': {:?}",
                                            soft_lock_nodes
                                        ));
                                    } else {
                                        checks_passed += 1;
                                    }
                                }
                            }
                        }
                        _ => {
                            errors.push(
                                "Navmesh missing required 'spawn' or 'goal' node.".to_string(),
                            );
                        }
                    }
                }
            }
        }

        // 3. Economy sink_rate / faucet_rate bounded ratio
        let top_level_eco = if !game_obj.contains_key("economy")
            && (game_obj.contains_key("sink_rate") || game_obj.contains_key("faucet_rate"))
        {
            Some(json!({
                "sink_rate": game_obj.get("sink_rate").cloned().unwrap_or(Value::Null),
                "faucet_rate": game_obj.get("faucet_rate").cloned().unwrap_or(Value::Null),
            }))
        } else {
            None
        };
        let economy = game_obj
            .get("economy")
            .filter(|v| v.is_object())
            .or(top_level_eco.as_ref());

        let mut eco_ratio: Option<f64> = None;
        if economy.is_some() || json_bool(spec_val.get("require_economy"), false) {
            total_checks += 1;
            match economy.and_then(Value::as_object) {
                Some(eco_obj)
                    if eco_obj.contains_key("sink_rate") && eco_obj.contains_key("faucet_rate") =>
                {
                    let sink_opt = json_f64(eco_obj.get("sink_rate"));
                    let faucet_opt = json_f64(eco_obj.get("faucet_rate"));
                    let local_min = json_f64(eco_obj.get("min_ratio")).unwrap_or(min_eco_ratio);
                    let local_max = json_f64(eco_obj.get("max_ratio")).unwrap_or(max_eco_ratio);
                    match (sink_opt, faucet_opt) {
                        (Some(sink_rate), Some(faucet_rate))
                            if sink_rate.is_finite() && faucet_rate.is_finite() =>
                        {
                            if sink_rate < 0.0 || faucet_rate <= 0.0 {
                                errors.push(format!(
                                    "Invalid economy rates: sink_rate={sink_rate}, faucet_rate={faucet_rate} (faucet_rate must be > 0 and sink_rate >= 0)."
                                ));
                            } else {
                                let ratio = sink_rate / faucet_rate;
                                eco_ratio = Some(ratio);
                                if (local_min..=local_max).contains(&ratio) {
                                    checks_passed += 1;
                                } else {
                                    errors.push(format!(
                                        "Unbounded economy ratio sink_rate/faucet_rate={ratio:.4} outside [{local_min:.3}, {local_max:.3}]."
                                    ));
                                }
                            }
                        }
                        _ => {
                            errors.push("Economy rates must be finite numbers.".to_string());
                        }
                    }
                }
                _ => {
                    errors.push(
                        "Economy section missing 'sink_rate' or 'faucet_rate'.".to_string(),
                    );
                }
            }
        }

        // 4. State-machine deadlock audit (supports `state_machine` or `states` object)
        let fsm = game_obj
            .get("state_machine")
            .filter(|v| v.is_object())
            .or_else(|| game_obj.get("states").filter(|v| v.is_object()));
        let mut deadlock_states: Vec<String> = Vec::new();

        if fsm.is_some() || json_bool(spec_val.get("require_state_machine"), false) {
            total_checks += 1;
            match fsm.and_then(Value::as_object) {
                None => {
                    errors.push("State-machine required by spec but missing.".to_string());
                }
                Some(fsm_obj) => {
                    let states_raw = fsm_obj.get("states");
                    let terminal: HashSet<String> = fsm_obj
                        .get("terminal_states")
                        .and_then(Value::as_array)
                        .map(|arr| {
                            arr.iter()
                                .filter_map(value_to_node_label)
                                .collect()
                        })
                        .unwrap_or_default();

                    let (nodes, fwd, _) = build_graph(
                        states_raw,
                        fsm_obj.get("transitions"),
                        true,
                        Some(true),
                    );

                    let explicit_initial = fsm_obj
                        .get("initial")
                        .and_then(value_to_node_label)
                        .or_else(|| {
                            states_raw
                                .and_then(Value::as_array)
                                .and_then(|arr| arr.first())
                                .and_then(value_to_node_label)
                        });

                    if nodes.is_empty() {
                        errors.push("State-machine defines no states or transitions.".to_string());
                    } else if let Some(initial_s) = explicit_initial {
                        if !nodes.contains(&initial_s) {
                            errors.push(format!(
                                "State-machine initial state '{initial_s}' not in states."
                            ));
                        } else {
                            let (reachable, _) = bfs_reachable(&fwd, &initial_s);
                            let mut reachable_sorted: Vec<String> = reachable.into_iter().collect();
                            reachable_sorted.sort();
                            for st in reachable_sorted {
                                if terminal.contains(&st) {
                                    continue;
                                }
                                let outs = fwd.get(&st).map(Vec::as_slice).unwrap_or(&[]);
                                if outs.is_empty() || outs.iter().all(|nxt| nxt == &st) {
                                    deadlock_states.push(st);
                                }
                            }
                            if !deadlock_states.is_empty() {
                                errors.push(format!(
                                    "State-machine deadlock detected in non-terminal state(s): {:?}",
                                    deadlock_states
                                ));
                            } else {
                                checks_passed += 1;
                            }
                        }
                    } else {
                        // When `states: {transitions: ...}` omits `initial`, inspect every non-terminal state.
                        for st in &nodes {
                            if terminal.contains(st) {
                                continue;
                            }
                            let outs = fwd.get(st).map(Vec::as_slice).unwrap_or(&[]);
                            if outs.is_empty() || outs.iter().all(|nxt| nxt == st) {
                                deadlock_states.push(st.clone());
                            }
                        }
                        if !deadlock_states.is_empty() {
                            errors.push(format!(
                                "State-machine deadlock detected in non-terminal state(s): {:?}",
                                deadlock_states
                            ));
                        } else {
                            checks_passed += 1;
                        }
                    }
                }
            }
        }

        if total_checks == 0 {
            errors.push(
                "Game spec contains no auditable sections (frame_time_ms/systems, navmesh, economy, state_machine/states)."
                    .to_string(),
            );
        }

        let passed = errors.is_empty();
        let score = score_from_checks(checks_passed, total_checks, passed);

        VerifyResult::new(
            passed,
            score,
            errors.join("\n"),
            json!({
                "checks_passed": checks_passed,
                "total_checks": total_checks,
                "peak_frame_time_ms": observed_peak_ms,
                "max_frame_time_ms": max_frame_ms,
                "simulated_ticks": simulated_ticks,
                "navmesh_reachable": nav_reachable,
                "shortest_path_length": shortest_path_len,
                "soft_lock_nodes": soft_lock_nodes,
                "economy_ratio": eco_ratio,
                "deadlock_states": deadlock_states,
            }),
            self.name(),
            elapsed_us(start),
        )
    }
}

// ---------------------------------------------------------------------------
// Registry
// ---------------------------------------------------------------------------

/// Registry of domain-pluggable [`RealityVerifier`] implementations.
#[derive(Clone)]
pub struct RealityVerifierRegistry {
    verifiers: Vec<Arc<dyn RealityVerifier>>,
    index_by_name: HashMap<String, usize>,
}

impl Default for RealityVerifierRegistry {
    fn default() -> Self {
        Self::with_defaults()
    }
}

impl RealityVerifierRegistry {
    /// Create an empty registry with no built-in verifiers.
    pub fn new() -> Self {
        Self {
            verifiers: Vec::new(),
            index_by_name: HashMap::new(),
        }
    }

    /// Create a registry pre-populated with `cargo`, `blender-bmesh`, and `game-tick`.
    pub fn with_defaults() -> Self {
        let mut registry = Self::new();
        let _ = registry.register(RustCargoVerifier::default());
        let _ = registry.register(BlenderBmeshVerifier::default());
        let _ = registry.register(GameLoopVerifier::default());
        registry
    }

    /// Register a [`RealityVerifier`] implementation (overwriting any prior entry with the same name).
    pub fn register<V: RealityVerifier + 'static>(&mut self, verifier: V) -> Result<()> {
        self.register_shared(Arc::new(verifier))
    }

    /// Register a shared [`RealityVerifier`] trait object.
    pub fn register_shared(&mut self, verifier: Arc<dyn RealityVerifier>) -> Result<()> {
        let name = verifier.name().trim();
        let domain = verifier.domain().trim();
        if name.is_empty() {
            bail!("RealityVerifier must define a non-empty name");
        }
        if domain.is_empty() {
            bail!("RealityVerifier '{name}' must define a non-empty domain");
        }
        let key = name.to_string();
        if let Some(&idx) = self.index_by_name.get(&key) {
            self.verifiers[idx] = verifier;
        } else {
            let idx = self.verifiers.len();
            self.verifiers.push(verifier);
            self.index_by_name.insert(key, idx);
        }
        Ok(())
    }

    /// Look up a registered verifier by name.
    pub fn get(&self, name: &str) -> Option<&dyn RealityVerifier> {
        self.index_by_name
            .get(name)
            .and_then(|&idx| self.verifiers.get(idx))
            .map(|v| v.as_ref())
    }

    /// List registered verifier names in registration order.
    pub fn list_verifiers(&self) -> Vec<&str> {
        self.verifiers.iter().map(|v| v.name()).collect()
    }

    /// Execute the named verifier on `artifact` with optional JSON `spec`.
    pub fn verify(
        &self,
        name: &str,
        artifact: &str,
        spec: Option<&Value>,
    ) -> Result<VerifyResult> {
        let verifier = self
            .get(name)
            .ok_or_else(|| anyhow!("Unknown reality verifier: '{name}'"))?;
        let start = Instant::now();
        let mut res = verifier.verify(artifact, spec);
        if res.verifier_name.is_empty() {
            res.verifier_name = verifier.name().to_string();
        }
        if res.duration_us == 0 {
            res.duration_us = elapsed_us(start);
        }
        Ok(res)
    }
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registry_defaults_and_custom_registration() {
        let mut registry = RealityVerifierRegistry::with_defaults();
        assert_eq!(
            registry.list_verifiers(),
            vec!["cargo", "blender-bmesh", "game-tick"]
        );
        assert_eq!(registry.get("cargo").unwrap().domain(), "rust_systems");
        assert_eq!(
            registry.get("blender-bmesh").unwrap().domain(),
            "blender_3d"
        );
        assert_eq!(registry.get("game-tick").unwrap().domain(), "game_design");
        assert!(registry.get("missing").is_none());

        struct EchoVerifier;
        impl RealityVerifier for EchoVerifier {
            fn name(&self) -> &str {
                "echo"
            }
            fn domain(&self) -> &str {
                "custom"
            }
            fn verify(&self, artifact: &str, _spec: Option<&Value>) -> VerifyResult {
                let ok = artifact.contains("PASS");
                VerifyResult::new(
                    ok,
                    if ok { 1.0 } else { 0.0 },
                    if ok { "" } else { "missing PASS" },
                    json!({"len": artifact.len()}),
                    self.name(),
                    1,
                )
            }
        }

        registry.register(EchoVerifier).unwrap();
        assert_eq!(
            registry.list_verifiers(),
            vec!["cargo", "blender-bmesh", "game-tick", "echo"]
        );
        let res = registry.verify("echo", "PASS ok", None).unwrap();
        assert!(res.passed);
        assert_eq!(res.score, 1.0);
        assert!(registry.verify("unknown", "x", None).is_err());
    }

    #[test]
    fn rust_cargo_verifier_passes_valid_repr_c_via_rustc() {
        let code = r#"
#[repr(C)]
pub struct PacketHeader {
    pub magic: u32,
    pub length: u16,
    pub flags: u16,
}

pub fn checksum<'a>(bytes: &'a [u8]) -> u32 {
    let mut acc: u32 = 0;
    for &b in bytes {
        acc = acc.wrapping_add(b as u32);
    }
    acc
}
"#;
        let registry = RealityVerifierRegistry::with_defaults();
        let spec = json!({
            "require_repr_c": true,
            "required_patterns": ["PacketHeader", "checksum"],
            "forbidden_patterns": [".unwrap()"],
            "use_compiler": true
        });
        let res = registry.verify("cargo", code, Some(&spec)).unwrap();
        assert!(res.passed, "expected pass, got error: {}", res.error_trace);
        assert_eq!(res.score, 1.0);
        assert!(res.error_trace.is_empty());
        assert_eq!(res.verifier_name, "cargo");
        assert_eq!(res.metrics["braces_balanced"], json!(true));
        assert_eq!(res.metrics["has_repr_c"], json!(true));
        if find_executable("rustc").is_some() {
            assert_eq!(res.metrics["compiler_invoked"], json!(true));
            assert_eq!(res.metrics["compiler_passed"], json!(true));
        }
    }

    #[test]
    fn rust_cargo_verifier_rejects_broken_syntax_and_compiler_errors() {
        let broken_syntax = r#"
#[repr(C)]
pub struct BrokenPacket {
    pub id: u32,
    pub payload: [u8; 4
"#;
        let verifier = RustCargoVerifier::default();
        let res_syntax = verifier.verify(broken_syntax, None);
        assert!(!res_syntax.passed);
        assert!(res_syntax.score < 1.0);
        assert!(!res_syntax.error_trace.is_empty());
        assert_eq!(res_syntax.metrics["braces_balanced"], json!(false));

        if find_executable("rustc").is_some() {
            let type_error = r#"
#[repr(C)]
pub struct Node {
    pub count: u32,
}

pub fn bad_return() -> u32 {
    "not_a_u32"
}
"#;
            let res_type = verifier.verify(type_error, None);
            assert!(!res_type.passed);
            assert_eq!(res_type.metrics["compiler_invoked"], json!(true));
            assert_eq!(res_type.metrics["compiler_passed"], json!(false));
            assert!(res_type.error_trace.contains("rustc exited with code"));
        }
    }

    #[test]
    fn blender_bmesh_verifier_passes_clean_manifold_uv_bounded_script() {
        let clean_script = r#"
import bpy
import bmesh

bm = bmesh.new()
bmesh.ops.create_cube(bm, size=2.0)
uv_layer = bm.loops.layers.uv.verify()
for face in bm.faces:
    for loop in face.loops:
        loop[uv_layer].uv = (0.25, 0.75)
bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
"#;
        let registry = RealityVerifierRegistry::with_defaults();
        let spec = json!({
            "max_polys": 64,
            "require_uvs": true,
            "scene_metrics": {
                "poly_count": 6,
                "non_manifold_edges": 0,
                "watertight": true,
                "uv_min": [0.0, 0.0],
                "uv_max": [1.0, 1.0]
            }
        });
        let res = registry
            .verify("blender-bmesh", clean_script, Some(&spec))
            .unwrap();
        assert!(res.passed, "expected pass, got error: {}", res.error_trace);
        assert_eq!(res.score, 1.0);
        assert!(res.error_trace.is_empty());
        assert_eq!(res.metrics["poly_count"], json!(6));
        assert_eq!(res.metrics["non_manifold_edges"], json!(0));
        assert_eq!(res.metrics["watertight"], json!(true));
        assert_eq!(res.metrics["uv_bounds_ok"], json!(true));
    }

    #[test]
    fn blender_bmesh_verifier_rejects_escapes_non_manifold_and_over_budget() {
        let verifier = BlenderBmeshVerifier::default();

        // 1. subprocess escape
        let subproc_script = r#"
import subprocess
import bpy
subprocess.run(["echo", "hi"])
"#;
        let res_sub = verifier.verify(subproc_script, None);
        assert!(!res_sub.passed);
        assert!(res_sub.error_trace.contains("subprocess"));
        assert!(res_sub.metrics["screen_violations"].as_u64().unwrap_or(0) >= 1);

        // 2. os.system / eval / __import__ / shutil.rmtree escapes
        let escape_script = r#"
import os
import shutil
os.system("id")
eval("1+1")
__import__("socket")
shutil.rmtree("/tmp/x")
"#;
        let res_esc = verifier.verify(escape_script, None);
        assert!(!res_esc.passed);
        assert!(res_esc.error_trace.contains("os.system"));
        assert!(res_esc.error_trace.contains("eval"));
        assert!(res_esc.error_trace.contains("__import__"));
        assert!(res_esc.error_trace.contains("shutil.rmtree"));

        // 3. Static from_pydata non-manifold detection (3 faces sharing edge (0, 1))
        let non_manifold_script = r#"
import bpy

verts = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1)]
faces = [(0, 1, 2), (0, 1, 3), (0, 1, 4)]
mesh = bpy.data.meshes.new("Fin")
mesh.from_pydata(verts, [], faces)
"#;
        let res_nm = verifier.verify(non_manifold_script, None);
        assert!(!res_nm.passed);
        assert!(res_nm.metrics["non_manifold_edges"].as_u64().unwrap_or(0) >= 1);
        assert!(res_nm.error_trace.contains("Non-manifold"));

        // 4. Over-budget poly count + scene_metrics violations
        let sphere_script = r#"
import bpy
bpy.ops.mesh.primitive_uv_sphere_add(segments=64, ring_count=32)
"#;
        let res_poly = verifier.verify(sphere_script, Some(&json!({"max_polys": 500})));
        assert!(!res_poly.passed);
        assert_eq!(res_poly.metrics["poly_count"], json!(2048));
        assert!(res_poly.error_trace.contains("exceeds max_polys"));

        let res_metrics = verifier.verify(
            "import bpy\nbpy.ops.mesh.primitive_cube_add()\n",
            Some(&json!({
                "max_polys": 100,
                "scene_metrics": {
                    "poly_count": 250,
                    "non_manifold_edges": 3,
                    "watertight": false,
                    "uv_min": [-0.2, 0.0],
                    "uv_max": [0.9, 1.1]
                }
            })),
        );
        assert!(!res_metrics.passed);
        assert!(res_metrics.error_trace.contains("exceeds max_polys"));
        assert!(res_metrics.error_trace.contains("Non-manifold"));
        assert!(res_metrics.error_trace.contains("watertight=false"));
        assert!(res_metrics.error_trace.contains("uv_min"));
        assert!(res_metrics.error_trace.contains("uv_max"));
    }

    fn balanced_game_spec() -> Value {
        json!({
            "frame_time_ms": 10.0,
            "navmesh": {
                "spawn": "courtyard",
                "goal": "sanctum",
                "nodes": ["courtyard", "hall", "bridge", "sanctum"],
                "edges": {
                    "courtyard": ["hall"],
                    "hall": ["courtyard", "bridge"],
                    "bridge": ["hall", "sanctum"],
                    "sanctum": ["bridge"]
                }
            },
            "economy": {
                "faucet_rate": 120.0,
                "sink_rate": 108.0
            },
            "states": {
                "initial": "boot",
                "states": ["boot", "playing", "paused", "victory", "defeat"],
                "terminal_states": ["victory", "defeat"],
                "transitions": {
                    "boot": ["playing"],
                    "playing": ["paused", "victory", "defeat"],
                    "paused": ["playing"],
                    "victory": [],
                    "defeat": []
                }
            }
        })
    }

    #[test]
    fn game_loop_verifier_passes_balanced_60fps_spec() {
        let registry = RealityVerifierRegistry::with_defaults();
        let spec_str = serde_json::to_string(&balanced_game_spec()).unwrap();
        let res = registry.verify("game-tick", &spec_str, None).unwrap();
        assert!(res.passed, "expected pass, got error: {}", res.error_trace);
        assert_eq!(res.score, 1.0);
        assert!(res.error_trace.is_empty());
        assert_eq!(res.metrics["navmesh_reachable"], json!(true));
        assert_eq!(res.metrics["shortest_path_length"], json!(3));
        assert_eq!(res.metrics["soft_lock_nodes"], json!([]));
        assert_eq!(res.metrics["deadlock_states"], json!([]));
        let eco = res.metrics["economy_ratio"].as_f64().unwrap();
        assert!((eco - 0.9).abs() < 1e-6);
    }

    #[test]
    fn game_loop_verifier_rejects_softlock_and_frame_spike() {
        let verifier = GameLoopVerifier::default();

        // 1. Unreachable goal
        let mut unreachable = balanced_game_spec();
        unreachable["navmesh"]["edges"] = json!({
            "courtyard": ["hall"],
            "hall": ["courtyard"],
            "bridge": ["sanctum"],
            "sanctum": []
        });
        let res_unreach = verifier.verify(&serde_json::to_string(&unreachable).unwrap(), None);
        assert!(!res_unreach.passed);
        assert_eq!(res_unreach.metrics["navmesh_reachable"], json!(false));
        assert!(res_unreach
            .error_trace
            .to_lowercase()
            .contains("unreachable"));

        // 2. Soft-lock trap (goal reachable, but one-way pit_trap cannot return to goal)
        let mut trap = balanced_game_spec();
        trap["navmesh"]["nodes"]
            .as_array_mut()
            .unwrap()
            .push(json!("pit_trap"));
        trap["navmesh"]["edges"]["hall"] = json!(["courtyard", "bridge", "pit_trap"]);
        trap["navmesh"]["edges"]["pit_trap"] = json!([]);
        let res_trap = verifier.verify(&serde_json::to_string(&trap).unwrap(), None);
        assert!(!res_trap.passed);
        assert_eq!(res_trap.metrics["navmesh_reachable"], json!(true));
        assert_eq!(res_trap.metrics["soft_lock_nodes"], json!(["pit_trap"]));
        assert!(res_trap.error_trace.to_lowercase().contains("soft-lock"));

        // 3. > 16.6 ms frame-time spike + economy imbalance + FSM deadlock
        let mut spike = balanced_game_spec();
        spike["frame_time_ms"] = json!(19.4);
        spike["economy"] = json!({"faucet_rate": 500.0, "sink_rate": 25.0});
        spike["states"]["states"]
            .as_array_mut()
            .unwrap()
            .push(json!("stuck_cutscene"));
        spike["states"]["transitions"]["playing"]
            .as_array_mut()
            .unwrap()
            .push(json!("stuck_cutscene"));
        spike["states"]["transitions"]["stuck_cutscene"] = json!([]);
        let res_spike = verifier.verify(&serde_json::to_string(&spike).unwrap(), None);
        assert!(!res_spike.passed);
        assert!(res_spike.error_trace.contains("Frame-time spike"));
        assert!(res_spike.error_trace.to_lowercase().contains("economy ratio"));
        assert_eq!(res_spike.metrics["deadlock_states"], json!(["stuck_cutscene"]));
    }

    #[test]
    fn cargo_verifier_rejects_host_file_include_directives() {
        let verifier = RustCargoVerifier::new();
        let res = verifier.verify(
            "pub fn leak() -> &'static str { include_str!(\"/etc/hosts\") }",
            None,
        );
        assert!(!res.passed);
        assert!(
            res.error_trace.contains("sandbox rejected"),
            "unexpected error: {}",
            res.error_trace
        );
        assert_eq!(res.metrics["compiler_invoked"], json!(false));
    }

    #[test]
    fn blender_screener_blocks_semicolon_import_os_and_reflection_escapes() {
        let verifier = BlenderBmeshVerifier::new();
        let script = "\
import bpy
import bmesh
import bpy; import os
x = globals()
y = getattr(bpy, \"data\")
";
        let res = verifier.verify(script, Some(&json!({"require_blender_imports": true})));
        assert!(!res.passed);
        assert!(res.error_trace.contains("Blocked import 'os'"), "{}", res.error_trace);
        assert!(res.error_trace.contains("Blocked builtin 'globals()'"), "{}", res.error_trace);
        assert!(res.error_trace.contains("Blocked builtin 'getattr()'"), "{}", res.error_trace);
    }

    #[test]
    fn game_loop_verifier_caps_simulated_ticks() {
        let verifier = GameLoopVerifier::default();
        let mut spec = balanced_game_spec();
        spec["ecs"] = json!({
            "systems": [{"base_ms": 1.0}],
            "ticks": 1_000_000u64
        });
        let res = verifier.verify(&serde_json::to_string(&spec).unwrap(), None);
        assert!(!res.passed);
        assert!(
            res.error_trace.contains("exceeds maximum"),
            "expected tick cap error, got: {}",
            res.error_trace
        );
    }
}
