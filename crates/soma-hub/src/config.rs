// SPDX-License-Identifier: Apache-2.0
//! `hub.toml`: what the hub hosts and how it measures.

use crate::str_at;
use soma_core::value::Value;
use std::path::{Path, PathBuf};

#[derive(Clone, Debug)]
pub struct Base {
    pub model_id: String,
    pub hash: String,
    pub quantization: String,
    /// The weights folder or file, as the serve command loads it.
    pub path: PathBuf,
    /// The folder `hash` is the tree hash of, when `path` is a converted copy of it
    /// (a Zebra import of an MLX folder, say). The hub checks it before measuring.
    pub source: Option<PathBuf>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Role {
    /// The author can see these tasks; the hub reproduces the author's claim.
    Public,
    /// Held-out tasks the author never sees; reports are published without task rows.
    Hidden,
    /// Other domains: the craft must not hurt them (min_delta is usually negative).
    Regression,
}

#[derive(Clone, Debug)]
pub struct Suite {
    pub id: String,
    pub role: Role,
    /// Verifier command template: `{endpoint} {model} {out} {seed}` (and `{rotation}`).
    pub command: String,
    pub cwd: Option<PathBuf>,
    pub primary_metric: String,
    pub min_delta: f64,
    pub max_regression: f64,
    pub seed: i64,
    pub rotation: String,
    pub timeout_s: u64,
}

#[derive(Clone, Debug)]
pub struct Serve {
    /// `{base_path} {port} {crafts}`; `{crafts}` must be a word of its own and
    /// expands to `craft_arg` once per mounted craft (zero times for the baseline).
    pub command: String,
    /// `{craft_hash} {craft_dir}`.
    pub craft_arg: String,
    pub cwd: Option<PathBuf>,
    pub ready_path: String,
    pub startup_timeout_s: u64,
    pub model: String,
}

#[derive(Clone, Debug)]
pub struct Config {
    pub root: PathBuf,
    pub id: String,
    /// `auto`, `unshare`, `sandbox-exec` or `none`.
    pub sandbox: String,
    /// Run without isolation if no sandbox is available (receipts then say so).
    pub allow_unsandboxed: bool,
    pub require_author_signature: bool,
    /// Author keys accepted; empty means any key, recorded with the submission.
    pub authors: Vec<String>,
    pub serve: Serve,
    pub bases: Vec<Base>,
    pub suites: Vec<Suite>,
    /// Hours a craft must spend in a channel before promotion to the next.
    pub canary_hours: f64,
    pub beta_hours: f64,
    /// Max claimed-vs-measured gap is max(k * standard error, 1/tasks).
    pub reproduce_k: f64,
    pub listen: String,
}

fn get_f(v: &Value, k: &str, d: f64) -> f64 {
    v.get(k).and_then(|x| x.num()).unwrap_or(d)
}

fn rel(root: &Path, p: &str) -> PathBuf {
    let p = Path::new(p);
    if p.is_absolute() { p.to_path_buf() } else { root.join(p) }
}

impl Config {
    pub fn load(root: &Path) -> Result<Config, String> {
        let path = root.join("hub.toml");
        let text = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let doc = soma_core::toml::parse(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        let hub = doc.get("hub").ok_or("hub.toml: [hub] is missing")?;
        let sv = doc.get("serve").ok_or("hub.toml: [serve] is missing")?;
        let opt_path = |v: &Value, k: &str| v.get(k).and_then(|x| x.str()).map(|p| rel(root, p));
        let serve = Serve {
            command: str_at(sv, &["command"]).to_string(),
            craft_arg: str_at(sv, &["craft_arg"]).to_string(),
            cwd: opt_path(sv, "cwd"),
            ready_path: sv.get("ready_path").and_then(|x| x.str()).unwrap_or("/v1/models").to_string(),
            startup_timeout_s: get_f(sv, "startup_timeout_s", 600.0) as u64,
            model: sv.get("model").and_then(|x| x.str()).unwrap_or("default").to_string(),
        };
        if !serve.command.split_whitespace().any(|w| w == "{crafts}") {
            return Err("hub.toml: serve.command needs {crafts} as a word of its own".into());
        }
        if !serve.command.contains("{port}") {
            return Err("hub.toml: serve.command needs {port}".into());
        }
        let mut bases = Vec::new();
        for b in doc.get("bases").and_then(|x| x.arr()).unwrap_or(&[]) {
            let hash = crate::norm_hash(str_at(b, &["hash"])).map_err(|e| format!("hub.toml bases: {e}"))?;
            bases.push(Base {
                model_id: str_at(b, &["model_id"]).to_string(),
                hash,
                quantization: str_at(b, &["quantization"]).to_string(),
                path: rel(root, str_at(b, &["path"])),
                source: opt_path(b, "source"),
            });
        }
        let mut suites = Vec::new();
        for x in doc.get("suites").and_then(|x| x.arr()).unwrap_or(&[]) {
            let role = match str_at(x, &["role"]) {
                "" | "public" => Role::Public,
                "hidden" => Role::Hidden,
                "regression" => Role::Regression,
                r => return Err(format!("hub.toml: suite role {r:?} is not public, hidden or regression")),
            };
            let command = str_at(x, &["command"]).to_string();
            if !command.contains("{endpoint}") || !command.contains("{out}") {
                return Err(format!("hub.toml: suite {}: command needs {{endpoint}} and {{out}}", str_at(x, &["id"])));
            }
            suites.push(Suite {
                id: str_at(x, &["id"]).to_string(),
                min_delta: get_f(x, "min_delta", if role == Role::Regression { -0.02 } else { 0.0 }),
                role,
                command,
                cwd: opt_path(x, "cwd"),
                primary_metric: x.get("primary_metric").and_then(|v| v.str()).unwrap_or("pass_rate").to_string(),
                max_regression: get_f(x, "max_regression", 0.02),
                seed: x.get("seed").and_then(|v| v.int()).unwrap_or(0),
                rotation: str_at(x, &["rotation"]).to_string(),
                timeout_s: get_f(x, "timeout_s", 6.0 * 3600.0) as u64,
            });
        }
        if suites.is_empty() {
            return Err("hub.toml: no [[suites]]".into());
        }
        let ch = doc.get("channels");
        Ok(Config {
            root: root.to_path_buf(),
            id: str_at(hub, &["id"]).to_string(),
            sandbox: hub.get("sandbox").and_then(|v| v.str()).unwrap_or("auto").to_string(),
            allow_unsandboxed: hub.get("allow_unsandboxed").and_then(|v| v.bool()).unwrap_or(false),
            require_author_signature: hub.get("require_author_signature").and_then(|v| v.bool()).unwrap_or(true),
            authors: hub.get("authors").and_then(|v| v.arr()).map(|a| a.iter().filter_map(|x| x.str()).map(String::from).collect()).unwrap_or_default(),
            listen: hub.get("listen").and_then(|v| v.str()).unwrap_or("127.0.0.1:7878").to_string(),
            reproduce_k: hub.get("reproduce_k").and_then(|v| v.num()).unwrap_or(2.0),
            serve,
            bases,
            suites,
            canary_hours: ch.map(|c| get_f(c, "canary_hours", 24.0)).unwrap_or(24.0),
            beta_hours: ch.map(|c| get_f(c, "beta_hours", 72.0)).unwrap_or(72.0),
        })
    }

    pub fn base(&self, hash: &str) -> Option<&Base> {
        self.bases.iter().find(|b| b.hash == hash)
    }
}

/// The hub.toml `soma-hub init` writes: Zebra serving, the eval suite in
/// xirtus/soma `evals/`, a 3B spine. Edit paths before use.
pub const TEMPLATE: &str = r#"# soma-hub configuration. Paths are relative to this folder unless absolute.

[hub]
id = "local-hub"
listen = "127.0.0.1:7878"
sandbox = "auto"              # auto | unshare (Linux) | sandbox-exec (macOS) | none
allow_unsandboxed = false     # true only for trying the hub out; receipts record the sandbox
require_author_signature = true
authors = []                  # pinned author keys ("ed25519:<hex>"); empty = any key, recorded
reproduce_k = 2.0             # claimed score must be within k standard errors of the hub's

# How to serve a base, bare or with crafts mounted. {crafts} expands to craft_arg once
# per craft (not at all for the baseline). The hub waits for ready_path to answer 200.
[serve]
command = "zebra serve {base_path} --port {port} --timeout 1800 {crafts}"
craft_arg = "--craft {craft_hash}={craft_dir} --mount {craft_hash}"   # load it, and mount it for every request
ready_path = "/v1/models"
startup_timeout_s = 600
model = "default"

[[bases]]
model_id = "meta-llama/Llama-3.2-3B-Instruct-mlx-4bit"
hash = "blake3:0000000000000000000000000000000000000000000000000000000000000000"   # soma-contract hash <dir>
quantization = "mlx-4bit"
path = "/path/to/llama32-3b-mlx4.gguf"    # what the serve command loads (here: `zebra import` of the MLX folder)
source = "/path/to/llama32-3b-mlx4"       # the folder `hash` names; checked before every measurement

# The verifier command contract: {endpoint} {model} {out} {seed}; exit 0 = report written.
[[suites]]
id = "soma-coding"
role = "public"
command = "evals/soma-eval run --smoke --jobs 1 --endpoint {endpoint} --model {model} --seed {seed} --out {out}"
cwd = "/path/to/soma"
primary_metric = "pass_rate"
min_delta = 0.02
max_regression = 0.02

# [[suites]]
# id = "soma-coding-hidden"
# role = "hidden"
# rotation = "2026-W49"
# command = "evals/soma-eval run --split hidden --rotation {rotation} --endpoint {endpoint} --model {model} --seed {seed} --out {out}"
# cwd = "/path/to/soma"   # with SOMA_EVALS_HIDDEN_DIR set in the hub's environment
# min_delta = 0.0
# max_regression = 0.02

[channels]
canary_hours = 24
beta_hours = 72
"#;
