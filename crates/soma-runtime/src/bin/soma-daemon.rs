// SPDX-License-Identifier: Apache-2.0
//! Zero-Python native Rust daemon for the Soma online runtime.
//!
//! Proxies `/v1/chat/completions` to any OpenAI-compatible HTTP server
//! (Zebra, `llama.cpp`, vLLM, Ollama, `mlx_lm.server`, etc.) while managing
//! `.soma` bundle epoch verification, craft routing, telemetry, and SSE events.

use std::env;
use std::process;
use std::time::Duration;

const DEFAULT_BIND_ADDR: &str = "127.0.0.1:8088";
const DEFAULT_BUNDLE_PATH: &str = ".";
const DEFAULT_DIM: usize = 64;
const DEFAULT_MODEL: &str = "default";
const DEFAULT_TIMEOUT_SECS: u64 = 60;
const DEFAULT_CRAFT_MODE: &str = "openai";

#[derive(Debug, Clone)]
struct CliConfig {
    bundle: String,
    bind: String,
    dim: usize,
    upstream: Option<String>,
    model: String,
    api_key_env: Option<String>,
    timeout_secs: u64,
    craft_mode: String,
    demo_echo: bool,
    help: bool,
}

impl Default for CliConfig {
    fn default() -> Self {
        Self {
            bundle: DEFAULT_BUNDLE_PATH.to_string(),
            bind: DEFAULT_BIND_ADDR.to_string(),
            dim: DEFAULT_DIM,
            upstream: None,
            model: DEFAULT_MODEL.to_string(),
            api_key_env: None,
            timeout_secs: DEFAULT_TIMEOUT_SECS,
            craft_mode: DEFAULT_CRAFT_MODE.to_string(),
            demo_echo: false,
            help: false,
        }
    }
}

fn print_usage() {
    println!(
        "soma-daemon — native Rust runtime server for .soma bundles\n\n\
         USAGE:\n\
         \tsoma-daemon --upstream <http://host:port/v1> [OPTIONS]\n\
         \tsoma-daemon --demo-echo [OPTIONS]\n\n\
         OPTIONS:\n\
         \t--bundle <path>         Path to Soma bundle root (default: .)\n\
         \t--bind <host:port>      HTTP/SSE bind address (default: {DEFAULT_BIND_ADDR})\n\
         \t--upstream <url>        OpenAI-compatible HTTP base URL (e.g. http://127.0.0.1:8080/v1)\n\
         \t--model <name>          Model name forwarded to --upstream (default: {DEFAULT_MODEL})\n\
         \t--api-key-env <VAR>     Env var holding optional Bearer API key for --upstream\n\
         \t--timeout-secs <N>      Upstream connect/read timeout in seconds (default: {DEFAULT_TIMEOUT_SECS})\n\
         \t--craft-mode <mode>     Craft forwarding mode: openai|zebra (default: {DEFAULT_CRAFT_MODE})\n\
         \t--dim <usize>           Residual stream hidden dimension (default: {DEFAULT_DIM})\n\
         \t--demo-echo             Explicitly run with an offline echo generator for smoke tests\n\
         \t-h, --help              Print this help message and exit"
    );
}

fn next_value<'a>(
    args: &mut impl Iterator<Item = String>,
    flag: &str,
) -> Result<String, String> {
    args.next()
        .ok_or_else(|| format!("{flag} requires a value"))
}

fn parse_args() -> Result<CliConfig, String> {
    let mut cfg = CliConfig::default();
    let mut args = env::args().skip(1);

    while let Some(arg) = args.next() {
        if arg == "-h" || arg == "--help" {
            cfg.help = true;
            return Ok(cfg);
        } else if let Some(val) = arg.strip_prefix("--bundle=") {
            cfg.bundle = val.to_string();
        } else if arg == "--bundle" {
            cfg.bundle = next_value(&mut args, "--bundle")?;
        } else if let Some(val) = arg.strip_prefix("--bind=") {
            cfg.bind = val.to_string();
        } else if arg == "--bind" {
            cfg.bind = next_value(&mut args, "--bind")?;
        } else if let Some(val) = arg.strip_prefix("--upstream=") {
            cfg.upstream = Some(val.to_string());
        } else if arg == "--upstream" {
            cfg.upstream = Some(next_value(&mut args, "--upstream")?);
        } else if let Some(val) = arg.strip_prefix("--model=") {
            cfg.model = val.to_string();
        } else if arg == "--model" {
            cfg.model = next_value(&mut args, "--model")?;
        } else if let Some(val) = arg.strip_prefix("--api-key-env=") {
            cfg.api_key_env = Some(val.to_string());
        } else if arg == "--api-key-env" {
            cfg.api_key_env = Some(next_value(&mut args, "--api-key-env")?);
        } else if let Some(val) = arg.strip_prefix("--timeout-secs=") {
            cfg.timeout_secs = parse_positive_u64("--timeout-secs", val)?;
        } else if arg == "--timeout-secs" {
            let raw = next_value(&mut args, "--timeout-secs")?;
            cfg.timeout_secs = parse_positive_u64("--timeout-secs", &raw)?;
        } else if let Some(val) = arg.strip_prefix("--craft-mode=") {
            cfg.craft_mode = val.to_string();
        } else if arg == "--craft-mode" {
            cfg.craft_mode = next_value(&mut args, "--craft-mode")?;
        } else if let Some(val) = arg.strip_prefix("--dim=") {
            cfg.dim = parse_dim(val)?;
        } else if arg == "--dim" {
            let raw = next_value(&mut args, "--dim")?;
            cfg.dim = parse_dim(&raw)?;
        } else if arg == "--demo-echo" {
            cfg.demo_echo = true;
        } else {
            return Err(format!("unknown argument: {arg}"));
        }
    }

    if !cfg.help && cfg.upstream.is_none() && !cfg.demo_echo {
        return Err(
            "no generation backend configured: pass --upstream <http://host:port/v1> \
             (or --demo-echo explicitly for offline smoke testing)"
                .to_string(),
        );
    }

    if !cfg.help && cfg.upstream.is_some() && cfg.demo_echo {
        return Err("pass either --upstream or --demo-echo, not both".to_string());
    }

    Ok(cfg)
}

fn parse_dim(raw: &str) -> Result<usize, String> {
    let dim = raw
        .parse::<usize>()
        .map_err(|e| format!("invalid --dim value '{raw}': {e}"))?;
    if dim == 0 {
        return Err("--dim must be greater than 0".to_string());
    }
    Ok(dim)
}

/// Load `.handbook` / `.toml` / `.json` rule files from `<bundle>/handbooks/`,
/// `<bundle>/handbook/`, or top-level `<bundle>/*.handbook` and build a
/// fail-closed [`HandbookClamper`]. Rejects oversized, unreadable, non-UTF-8, or
/// malformed rule files instead of silently dropping them, and hashes raw rule
/// bytes so `/v1/soma/state` reports the active handbook digest.
#[cfg(feature = "http")]
fn load_handbook_clamper(
    bundle_root: &std::path::Path,
) -> anyhow::Result<soma_runtime::clamp::HandbookClamper> {
    use anyhow::Context as _;
    use std::fs::{self, File};
    use std::io::{ErrorKind, Read};
    use std::path::PathBuf;

    const MAX_HANDBOOK_FILES: usize = 64;
    const MAX_HANDBOOK_BYTES: u64 = 4 * 1024 * 1024;

    let mut handbook_paths: Vec<PathBuf> = Vec::new();
    for dir in [
        bundle_root.join("handbooks"),
        bundle_root.join("handbook"),
        bundle_root.to_path_buf(),
    ] {
        let entries = match fs::read_dir(&dir) {
            Ok(entries) => entries,
            Err(err) if err.kind() == ErrorKind::NotFound => continue,
            Err(err) => {
                return Err(err).with_context(|| {
                    format!("failed to read handbook directory {}", dir.display())
                });
            }
        };
        for entry in entries {
            let entry = entry.map_err(|e| {
                anyhow::anyhow!(
                    "failed to enumerate handbook directory {}: {e}",
                    dir.display()
                )
            })?;
            let path = entry.path();
            if !path.is_file() {
                continue;
            }
            let ext = path
                .extension()
                .and_then(|e| e.to_str())
                .map(|e| e.to_ascii_lowercase());
            let is_handbook = if dir.as_path() == bundle_root {
                ext.as_deref() == Some("handbook")
            } else {
                matches!(ext.as_deref(), Some("handbook" | "toml" | "json"))
            };
            if !is_handbook {
                continue;
            }
            if !handbook_paths.contains(&path) {
                if handbook_paths.len() >= MAX_HANDBOOK_FILES {
                    anyhow::bail!(
                        "bundle exceeds maximum of {MAX_HANDBOOK_FILES} handbook files"
                    );
                }
                handbook_paths.push(path);
            }
        }
    }
    handbook_paths.sort();

    let mut forbidden: Vec<u32> = Vec::new();
    let mut boosts: Vec<(u32, f32)> = Vec::new();
    let mut raw_bytes = Vec::new();

    for path in handbook_paths {
        let meta = fs::metadata(&path)
            .map_err(|e| anyhow::anyhow!("failed to stat handbook {}: {e}", path.display()))?;
        if meta.len() > MAX_HANDBOOK_BYTES {
            anyhow::bail!("handbook {} exceeds 4 MiB", path.display());
        }
        let mut bytes = Vec::new();
        File::open(&path)
            .map_err(|e| anyhow::anyhow!("failed to open handbook {}: {e}", path.display()))?
            .take(MAX_HANDBOOK_BYTES + 1)
            .read_to_end(&mut bytes)
            .map_err(|e| anyhow::anyhow!("failed to read handbook {}: {e}", path.display()))?;
        if bytes.len() as u64 > MAX_HANDBOOK_BYTES {
            anyhow::bail!("handbook {} exceeds 4 MiB", path.display());
        }
        let text = std::str::from_utf8(&bytes).map_err(|e| {
            anyhow::anyhow!("handbook {} is not valid UTF-8: {e}", path.display())
        })?;
        raw_bytes.extend_from_slice(&bytes);

        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase());
        let mut parsed = false;

        if ext.as_deref() != Some("json") {
            match toml::from_str::<toml::Value>(text) {
                Ok(doc) => {
                    parsed = true;
                    for key in ["forbidden_token_ids", "forbidden"] {
                        if let Some(arr) = doc.get(key).and_then(|v| v.as_array()) {
                            for v in arr {
                                if let Some(n) = v.as_integer().and_then(|n| u32::try_from(n).ok()) {
                                    forbidden.push(n);
                                }
                            }
                        }
                    }
                    for key in ["boosted_token_ids", "boosts", "boosted"] {
                        if let Some(arr) = doc.get(key).and_then(|v| v.as_array()) {
                            for v in arr {
                                if let Some(n) = v.as_integer().and_then(|n| u32::try_from(n).ok()) {
                                    boosts.push((n, 1.0));
                                } else if let Some(tbl) = v.as_table() {
                                    let tok = tbl
                                        .get("token_id")
                                        .or_else(|| tbl.get("token"))
                                        .or_else(|| tbl.get("id"))
                                        .and_then(|x| x.as_integer())
                                        .and_then(|n| u32::try_from(n).ok());
                                    let boost = tbl
                                        .get("boost")
                                        .or_else(|| tbl.get("weight"))
                                        .and_then(|x| x.as_float())
                                        .unwrap_or(1.0) as f32;
                                    if let Some(tok) = tok {
                                        if boost.is_finite() {
                                            boosts.push((tok, boost));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                Err(err) if ext.as_deref() == Some("toml") => {
                    anyhow::bail!("failed to parse TOML handbook {}: {err}", path.display());
                }
                Err(_) => {}
            }
        }

        if !parsed && matches!(ext.as_deref(), Some("json" | "handbook")) {
            let doc: serde_json::Value = serde_json::from_str(text).map_err(|err| {
                anyhow::anyhow!("failed to parse handbook {}: {err}", path.display())
            })?;
            for key in ["forbidden_token_ids", "forbidden"] {
                if let Some(arr) = doc.get(key).and_then(|v| v.as_array()) {
                    for v in arr {
                        if let Some(n) = v.as_u64().and_then(|n| u32::try_from(n).ok()) {
                            forbidden.push(n);
                        }
                    }
                }
            }
            for key in ["boosted_token_ids", "boosts", "boosted"] {
                if let Some(arr) = doc.get(key).and_then(|v| v.as_array()) {
                    for v in arr {
                        if let Some(n) = v.as_u64().and_then(|n| u32::try_from(n).ok()) {
                            boosts.push((n, 1.0));
                        } else if let Some(obj) = v.as_object() {
                            let tok = obj
                                .get("token_id")
                                .or_else(|| obj.get("token"))
                                .or_else(|| obj.get("id"))
                                .and_then(|x| x.as_u64())
                                .and_then(|n| u32::try_from(n).ok());
                            let boost = obj
                                .get("boost")
                                .or_else(|| obj.get("weight"))
                                .and_then(|x| x.as_f64())
                                .unwrap_or(1.0) as f32;
                            if let Some(tok) = tok {
                                if boost.is_finite() {
                                    boosts.push((tok, boost));
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if raw_bytes.is_empty() {
        raw_bytes.extend_from_slice(b"soma-daemon");
    }
    Ok(soma_runtime::clamp::HandbookClamper::from_rules(
        forbidden, boosts, &raw_bytes,
    ))
}

fn parse_positive_u64(flag: &str, raw: &str) -> Result<u64, String> {
    let val = raw
        .parse::<u64>()
        .map_err(|e| format!("invalid {flag} value '{raw}': {e}"))?;
    if val == 0 {
        return Err(format!("{flag} must be greater than 0"));
    }
    Ok(val)
}

#[cfg(feature = "http")]
fn run_daemon(cfg: CliConfig) -> anyhow::Result<()> {
    use std::sync::atomic::Ordering;
    use std::sync::{Arc, Mutex};
    use std::thread;

    use soma_runtime::critic::{BestOfAutoRouter, LiveResidualTap};
    use soma_runtime::pager::CraftPager;
    use soma_runtime::plasticity::RelationalGraph;
    use soma_runtime::server::{
        BatchGenerationResult, GenerateBatchFn, GenerateFn, GenerateResultFn, SomaRuntimeServer,
        StreamResultFn,
    };
    use soma_runtime::upstream::{
        CraftForwardMode, OpenAiUpstreamClient, UpstreamChatRequest, UpstreamConfig,
    };

    let pager = Arc::new(CraftPager::open(&cfg.bundle, 8)?);
    let epoch = pager.active_epoch();

    let clamper = Arc::new(Mutex::new(load_handbook_clamper(std::path::Path::new(
        &cfg.bundle,
    ))?));
    let tap = Arc::new(Mutex::new(LiveResidualTap::with_dim(0, cfg.dim)));
    let graph = Arc::new(Mutex::new(RelationalGraph::new()));
    let router = BestOfAutoRouter::new();

    let fallback_gen: GenerateFn =
        Arc::new(|prompt, idx| format!("soma-daemon demo-echo candidate-{idx}: {prompt}"));

    // `SomaRuntimeServer::new` picks up auth token and CORS origin from env vars.
    let mut srv = SomaRuntimeServer::new(
        Arc::clone(&pager),
        clamper,
        tap,
        graph,
        router,
        fallback_gen,
    );

    let backend_label = if let Some(ref upstream_url) = cfg.upstream {
        let craft_mode = CraftForwardMode::parse(&cfg.craft_mode)?;
        let ucfg = UpstreamConfig::new(
            upstream_url,
            cfg.model.clone(),
            cfg.api_key_env.as_deref(),
            Duration::from_secs(cfg.timeout_secs),
            craft_mode,
        )?;
        let client = Arc::new(OpenAiUpstreamClient::new(ucfg));
        let label = format!("upstream={} model={} craft_mode={:?}", client.endpoint_display(), client.model(), craft_mode);
        let c_single = Arc::clone(&client);
        let gen_res: GenerateResultFn = Arc::new(move |req| {
            c_single.complete_request(&UpstreamChatRequest {
                messages: &req.messages,
                craft_hashes: &req.craft_hashes,
                candidate_idx: req.candidate_idx,
                temperature: req.temperature,
                max_tokens: req.max_tokens,
            })
        });
        let c_batch = Arc::clone(&client);
        let gen_batch: GenerateBatchFn = Arc::new(move |req, n| {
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
        let gen_stream: StreamResultFn = Arc::new(move |req, on_start, on_chunk| {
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
        srv = srv
            .with_fallible_generator(gen_res)
            .with_batch_generator(gen_batch)
            .with_streaming_generator(gen_stream);
        label
    } else {
        eprintln!(
            "WARNING: soma-daemon running with --demo-echo (responses are echoed locally, not generated by a model)"
        );
        "demo-echo".to_string()
    };

    let server = Arc::new(srv);
    let handle = Arc::clone(&server).start(&cfg.bind)?;

    println!(
        "soma-daemon listening on {} | epoch_id={} | manifest_hash={} | dim={} | {}",
        handle.addr, epoch.epoch_id, epoch.manifest_hash, cfg.dim, backend_label
    );

    while !server.shutdown.load(Ordering::Acquire) {
        thread::sleep(Duration::from_millis(250));
    }

    handle.stop();
    Ok(())
}

#[cfg(not(feature = "http"))]
fn run_daemon(_cfg: CliConfig) -> anyhow::Result<()> {
    anyhow::bail!(
        "soma-daemon was compiled without the `http` feature; rebuild with `--features http`"
    );
}

fn main() {
    let cfg = match parse_args() {
        Ok(cfg) => cfg,
        Err(err) => {
            eprintln!("error: {err}");
            eprintln!("run with --help for usage");
            process::exit(2);
        }
    };

    if cfg.help {
        print_usage();
        return;
    }

    if let Err(err) = run_daemon(cfg) {
        eprintln!("soma-daemon failed: {err:#}");
        process::exit(1);
    }
}
