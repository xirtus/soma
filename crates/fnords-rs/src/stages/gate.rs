//! `validate_gate`: measure the current model (plus adapter) and stop the run if it misses a threshold.
//!
//! Built-in metrics (ppl, kl, top1_agreement) come from a [`Measure`] backend. Without one,
//! the gate still runs `eval_cmd` and `suite`, and any threshold that needs a missing metric fails.

use crate::backend::Measure;
use crate::recipe::{SuiteConfig, ValidateGate};
use crate::stage::{Context, GateFailed, Plan, Stage};
use anyhow::{anyhow, bail, Result};
use serde_json::{json, Map, Value};
use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

type Metrics = Map<String, Value>;

fn num(m: &Metrics, k: &str) -> Option<f64> {
    m.get(k).and_then(|v| v.as_f64())
}

/// Reasons the gate fails (empty means pass). Adds `ppl_ratio` when a baseline has `ppl`.
pub fn check(cfg: &ValidateGate, metrics: &mut Metrics, baseline: Option<&Metrics>) -> Vec<String> {
    let mut fails = Vec::new();
    if let (Some(b), Some(p)) = (baseline.and_then(|b| num(b, "ppl")), num(metrics, "ppl")) {
        metrics.insert("ppl_ratio".into(), json!(p / b));
    }
    let need = |name: &str, fails: &mut Vec<String>| {
        let v = num(metrics, name);
        if v.is_none() {
            fails.push(format!("{name} is required by a threshold but was not measured"));
        }
        v
    };
    if let Some(t) = cfg.max_kl {
        if let Some(v) = need("kl", &mut fails) {
            if v > t {
                fails.push(format!("kl {v:.4} > max_kl {t}"));
            }
        }
    }
    if let Some(t) = cfg.min_top1_agreement {
        if let Some(v) = need("top1_agreement", &mut fails) {
            if v < t {
                fails.push(format!("top1_agreement {v:.4} < min {t}"));
            }
        }
    }
    if let Some(t) = cfg.max_ppl {
        if let Some(v) = need("ppl", &mut fails) {
            if v > t {
                fails.push(format!("ppl {v:.3} > max_ppl {t}"));
            }
        }
    }
    if let Some(t) = cfg.max_ppl_ratio {
        match baseline {
            None => fails.push("max_ppl_ratio needs `baseline: <earlier gate id>`".into()),
            Some(b) => {
                if let Some(v) = need("ppl", &mut fails) {
                    match num(b, "ppl") {
                        Some(bp) if v / bp > t => fails.push(format!("ppl_ratio {:.4} > max {t}", v / bp)),
                        None => fails.push("baseline gate has no ppl".into()),
                        _ => {}
                    }
                }
            }
        }
    }
    if let Some(code) = metrics.get("eval_cmd_exit").and_then(|v| v.as_i64()) {
        if code != 0 {
            fails.push(format!("eval_cmd exited {code}"));
        }
    }
    fails
}

fn suite_metrics(m: &Metrics) -> Vec<(String, f64)> {
    m.iter().filter_map(|(k, v)| Some((k.strip_prefix("suite/")?.to_string(), v.as_f64()?))).collect()
}

/// The contract's gate rule on `suite/...` metrics (higher is better).
pub fn check_suite(suite: &SuiteConfig, metrics: &Metrics, baseline: Option<&Metrics>) -> Vec<String> {
    let cand = suite_metrics(metrics);
    let get = |v: &[(String, f64)], k: &str| v.iter().find(|(n, _)| n == k).map(|x| x.1);
    let pm = &suite.primary_metric;
    let Some(c) = get(&cand, pm) else { return vec![format!("suite did not report {pm:?}")] };
    let mut fails = Vec::new();
    if let Some(min) = suite.min_score {
        if c < min {
            fails.push(format!("suite {pm} {c:.3} < min_score {min}"));
        }
    }
    let base = baseline.map(suite_metrics).unwrap_or_default();
    if !base.is_empty() {
        let delta = c - get(&base, pm).unwrap_or(0.0);
        if delta < suite.min_delta {
            fails.push(format!("suite {pm} changed by {delta:+.3}, needs at least {:+.3}", suite.min_delta));
        }
        for (name, b) in &base {
            if name == pm {
                continue;
            }
            match get(&cand, name) {
                None => fails.push(format!("suite metric {name:?} is missing from the candidate")),
                Some(v) if b - v > suite.max_regression => {
                    fails.push(format!("suite {name} dropped by {:.3} (max {})", b - v, suite.max_regression))
                }
                _ => {}
            }
        }
    } else if suite.min_score.is_none() {
        fails.push("suite needs `min_score`, or a `baseline` gate that also ran the suite".into());
    }
    fails
}

/// Run an external verifier. Exit 0 passes; a JSON last stdout line is kept.
pub fn run_eval_cmd(cmd: &[String], model: &str, adapter: Option<&str>) -> Result<Metrics> {
    let argv: Vec<String> = cmd.iter().map(|a| a.replace("{model}", model).replace("{adapter}", adapter.unwrap_or(""))).collect();
    let (prog, args) = argv.split_first().ok_or_else(|| anyhow!("eval_cmd is empty"))?;
    let out = Command::new(prog).args(args).stdin(Stdio::null()).output()?;
    let mut m = Metrics::new();
    m.insert("eval_cmd_exit".into(), json!(out.status.code().unwrap_or(-1)));
    let stdout = String::from_utf8_lossy(&out.stdout);
    if let Some(last) = stdout.trim().lines().last() {
        if let Ok(v) = serde_json::from_str::<Value>(last) {
            m.insert("eval_cmd_result".into(), v);
        }
    }
    Ok(m)
}

/// The command that serves a model over an OpenAI-compatible API.
/// `FNORDS_SERVER` overrides it (whitespace-split, with `{model}`, `{port}`, `{adapter}`).
fn server_argv(model: &str, adapter: Option<&str>, port: u32) -> Vec<String> {
    if let Ok(t) = std::env::var("FNORDS_SERVER") {
        return t
            .split_whitespace()
            .map(|a| a.replace("{model}", model).replace("{port}", &port.to_string()).replace("{adapter}", adapter.unwrap_or("")))
            .collect();
    }
    let py = std::env::var("FNORDS_PYTHON").unwrap_or_else(|_| "python3".into());
    let mut v: Vec<String> = [py.as_str(), "-m", "mlx_lm", "server", "--model", model, "--port", &port.to_string()].map(String::from).to_vec();
    if let Some(a) = adapter {
        v.extend(["--adapter-path".to_string(), a.to_string()]);
    }
    v
}

/// True once `GET /v1/models` answers with a 2xx status.
fn ready(port: u32) -> bool {
    let Ok(mut s) = TcpStream::connect_timeout(&([127, 0, 0, 1], port as u16).into(), Duration::from_secs(2)) else { return false };
    let _ = s.set_read_timeout(Some(Duration::from_secs(5)));
    if s.write_all(b"GET /v1/models HTTP/1.0\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n").is_err() {
        return false;
    }
    // The status line can arrive in pieces: read until it is complete or the server closes.
    let (mut head, mut buf) = (Vec::new(), [0u8; 256]);
    while !head.contains(&b'\n') {
        match s.read(&mut buf) {
            Ok(0) | Err(_) => break,
            Ok(n) => head.extend_from_slice(&buf[..n]),
        }
    }
    let line = String::from_utf8_lossy(&head);
    line.lines().next().and_then(|l| l.split_whitespace().nth(1)).is_some_and(|code| code.starts_with('2'))
}

struct Server(Child);

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn serve(model: &str, adapter: Option<&str>, port: u32, startup: u32, log: &Path) -> Result<(Server, String)> {
    let argv = server_argv(model, adapter, port);
    let err = std::fs::File::create(log)?;
    let child = Command::new(&argv[0]).args(&argv[1..]).stdout(Stdio::null()).stderr(err).spawn()?;
    let mut srv = Server(child);
    let tail = || {
        let t = std::fs::read_to_string(log).unwrap_or_default();
        t[t.len().saturating_sub(400)..].to_string()
    };
    let deadline = Instant::now() + Duration::from_secs(startup as u64);
    loop {
        if let Some(st) = srv.0.try_wait()? {
            bail!("model server {:?} exited with {st} before it was ready: {}", argv, tail());
        }
        if ready(port) {
            return Ok((srv, format!("http://127.0.0.1:{port}/v1")));
        }
        if Instant::now() > deadline {
            bail!("model server {:?} was not ready after {startup}s: {}", argv, tail());
        }
        std::thread::sleep(Duration::from_millis(500));
    }
}

/// Run the suite against the served model. A non-zero exit or a missing report is an error, never a score.
pub fn run_suite(suite: &SuiteConfig, model: &str, adapter: Option<&str>, out: &Path, seed: i64) -> Result<Metrics> {
    let _ = std::fs::remove_file(out);
    let (srv, endpoint) = serve(model, adapter, suite.port, suite.startup_seconds, &out.with_extension("server.log"))?;
    let outs = out.to_string_lossy();
    let argv: Vec<String> = suite
        .cmd
        .iter()
        .map(|a| a.replace("{endpoint}", &endpoint).replace("{model}", model).replace("{out}", &outs).replace("{seed}", &seed.to_string()))
        .collect();
    let res = Command::new(&argv[0]).args(&argv[1..]).stdin(Stdio::null()).output();
    drop(srv);
    let res = res?;
    if !res.status.success() || !out.exists() {
        let err = String::from_utf8_lossy(if res.stderr.is_empty() { &res.stdout } else { &res.stderr }).into_owned();
        bail!("suite command failed ({}): {}", res.status, &err[err.len().saturating_sub(400)..]);
    }
    let report: Value = serde_json::from_str(&std::fs::read_to_string(out)?)?;
    let mut m = Metrics::new();
    for (k, v) in report["metrics"].as_object().ok_or_else(|| anyhow!("report has no metrics"))? {
        m.insert(format!("suite/{k}"), v.clone());
    }
    m.insert("suite_id".into(), report.pointer("/suite/id").cloned().unwrap_or(json!("")));
    m.insert("suite_hash".into(), report.pointer("/suite/hash").cloned().unwrap_or(json!("")));
    Ok(m)
}

/// Bytes of `*.safetensors` directly in `dir`.
pub fn safetensors_bytes(dir: &Path) -> u64 {
    std::fs::read_dir(dir)
        .map(|it| {
            it.flatten()
                .filter(|e| e.path().extension().is_some_and(|x| x == "safetensors"))
                .filter_map(|e| e.metadata().ok())
                .map(|m| m.len())
                .sum()
        })
        .unwrap_or(0)
}

/// The `validate_gate` stage.
#[derive(Default)]
pub struct Gate {
    pub measure: Option<Box<dyn Measure>>,
}

impl Stage for Gate {
    fn run(&self, ctx: &mut Context, plan: &Plan) -> Result<Value> {
        let crate::StageConfig::ValidateGate(cfg) = &plan.stage else { bail!("not a validate_gate") };
        let model = ctx.model_path(&plan.model);
        let adapter: Option<PathBuf> = plan.adapter.as_ref().and_then(|a| ctx.result(a)["adapter"].as_str().map(PathBuf::from));
        let teacher = plan.teacher.as_ref().map(|t| ctx.result(t).clone());
        let mut metrics = match &self.measure {
            Some(m) => m.measure(ctx, plan, &model, adapter.as_deref(), teacher.as_ref())?,
            None => {
                ctx.log(&format!("[warn] {}: no ML backend in this build; built-in metrics skipped", plan.id));
                Metrics::new()
            }
        };
        let mb = (safetensors_bytes(&model) + adapter.as_deref().map(safetensors_bytes).unwrap_or(0)) as f64 / 1e6;
        metrics.insert("weights_mb".into(), json!((mb * 10.0).round() / 10.0));
        let model_s = model.to_string_lossy().into_owned();
        let adapter_s = adapter.as_ref().map(|a| a.to_string_lossy().into_owned());
        if let Some(cmd) = &cfg.eval_cmd {
            metrics.extend(run_eval_cmd(cmd, &model_s, adapter_s.as_deref())?);
        }
        if let Some(suite) = &cfg.suite {
            let out = ctx.stage_dir(&plan.id)?.join("eval_report.json");
            metrics.extend(run_suite(suite, &model_s, adapter_s.as_deref(), &out, ctx.recipe.seed)?);
        }
        let baseline: Option<Metrics> = plan.baseline.as_ref().and_then(|b| ctx.result(b)["metrics"].as_object().cloned());
        let mut fails = check(cfg, &mut metrics, baseline.as_ref());
        if let Some(suite) = &cfg.suite {
            if let Some(b) = &baseline {
                if b.get("suite_hash").is_some_and(|h| !h.is_null() && Some(h) != metrics.get("suite_hash")) {
                    fails.push("baseline gate ran a different suite".into());
                }
            }
            fails.extend(check_suite(suite, &metrics, baseline.as_ref()));
        }
        let result = json!({"metrics": metrics, "passed": fails.is_empty(), "failures": fails, "adapter": adapter_s});
        ctx.log(&format!("[gate] {}: {} {}", plan.id, if fails.is_empty() { "PASS" } else { "FAIL" }, serde_json::to_string(&metrics)?));
        if !fails.is_empty() && cfg.on_fail == "stop" {
            ctx.set_result(&plan.id, result);
            return Err(GateFailed(format!("{}: {}", plan.id, fails.join("; "))).into());
        }
        Ok(result)
    }
}
