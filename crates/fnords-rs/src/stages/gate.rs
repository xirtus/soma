//! `validate_gate`: measure the current model (plus adapter) and stop the run if it misses a threshold.
//!
//! Built-in metrics (ppl, kl, top1_agreement) come from a [`Measure`] backend. Without one,
//! the gate still runs `eval_cmd` and `suite`, and any threshold that needs a missing metric fails.
//! `suite` serves the model (mlx_lm or Zebra) and runs the shared coding eval suite (`evals: smoke`)
//! or any command that writes a soma.eval_report; the report's content hash goes into the metrics as
//! `eval_report_hash`, and from there into the craft and its receipt.

use crate::backend::Measure;
use crate::contract::content_hash;
use crate::recipe::{Server, SuiteConfig, ValidateGate};
use crate::stage::{Context, GateFailed, Plan, Stage};
use anyhow::{anyhow, bail, Context as _, Result};
use serde_json::{json, Map, Value};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

type Metrics = Map<String, Value>;
const EPS: f64 = 1e-12;

fn num(m: &Metrics, k: &str) -> Option<f64> {
    m.get(k).and_then(|v| v.as_f64())
}

fn ratio(c: Option<f64>, b: Option<f64>) -> Option<f64> {
    let (c, b) = (c?, b?);
    if c.is_finite() && b.is_finite() && b > 0.0 {
        let r = c / b;
        r.is_finite().then_some(r)
    } else {
        None
    }
}

/// Reasons the gate fails (empty means pass). Adds `ppl_ratio` when a baseline has `ppl`.
pub fn check(cfg: &ValidateGate, metrics: &mut Metrics, baseline: Option<&Metrics>) -> Vec<String> {
    let mut fails = Vec::new();
    if let Some(r) = ratio(num(metrics, "ppl"), baseline.and_then(|b| num(b, "ppl"))) {
        metrics.insert("ppl_ratio".into(), json!(r));
    }
    for (k, r) in [("heldout_ppl", "heldout_ppl_ratio"), ("code_nll", "code_nll_ratio")] {
        if let Some(v) = ratio(num(metrics, k), baseline.and_then(|b| num(b, k))) {
            metrics.insert(r.into(), json!(v));
        }
    }
    let need = |name: &str, fails: &mut Vec<String>| -> Option<f64> {
        match metrics.get(name) {
            None => fails.push(format!("{name} is required by a threshold but was not measured")),
            Some(v) => match v.as_f64() {
                Some(x) if x.is_finite() => return Some(x),
                Some(_) => fails.push(format!("{name} is not finite")),
                None => fails.push(format!("{name} is required by a threshold but was not measured")),
            },
        }
        None
    };
    if let Some(t) = cfg.max_kl {
        if !t.is_finite() {
            fails.push("max_kl is not finite".into());
        } else if let Some(v) = need("kl", &mut fails) {
            if v > t {
                fails.push(format!("kl {v:.4} > max_kl {t}"));
            }
        }
    }
    if let Some(t) = cfg.min_top1_agreement {
        if !t.is_finite() {
            fails.push("min_top1_agreement is not finite".into());
        } else if let Some(v) = need("top1_agreement", &mut fails) {
            if v < t {
                fails.push(format!("top1_agreement {v:.4} < min {t}"));
            }
        }
    }
    if let Some(t) = cfg.max_ppl {
        if !t.is_finite() {
            fails.push("max_ppl is not finite".into());
        } else if let Some(v) = need("ppl", &mut fails) {
            if v > t {
                fails.push(format!("ppl {v:.3} > max_ppl {t}"));
            }
        }
    }
    if let Some(t) = cfg.max_ppl_ratio {
        if !t.is_finite() {
            fails.push("max_ppl_ratio is not finite".into());
        } else {
            match baseline {
                None => fails.push("max_ppl_ratio needs `baseline: <earlier gate id>`".into()),
                Some(b) => {
                    if let Some(v) = need("ppl", &mut fails) {
                        match num(b, "ppl") {
                            Some(bp) if !bp.is_finite() => fails.push("baseline ppl is not finite".into()),
                            Some(bp) if bp <= 0.0 => fails.push(format!("baseline ppl must be positive (got {bp})")),
                            Some(bp) => match ratio(Some(v), Some(bp)) {
                                Some(r) if r > t => fails.push(format!("ppl_ratio {r:.4} > max {t}")),
                                Some(_) => {}
                                None => fails.push("ppl_ratio is not finite".into()),
                            },
                            None => fails.push("baseline gate has no ppl".into()),
                        }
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

/// False when every suite metric is 0 for the candidate and the baseline: the suite cannot tell
/// them apart, so a pass on it means nothing (and no receipt is written from it).
pub fn has_signal(metrics: &Metrics, baseline: Option<&Metrics>) -> bool {
    suite_metrics(metrics).iter().chain(baseline.map(suite_metrics).unwrap_or_default().iter()).any(|(_, v)| v.is_finite() && *v > 0.0)
}

/// The contract's gate rule on `suite/...` metrics (higher is better).
pub fn check_suite(suite: &SuiteConfig, metrics: &Metrics, baseline: Option<&Metrics>) -> Vec<String> {
    if !suite.run {
        return check_code_nll(suite, metrics, baseline);
    }
    let cand = suite_metrics(metrics);
    let get = |v: &[(String, f64)], k: &str| v.iter().find(|(n, _)| n == k).map(|x| x.1);
    let pm = &suite.primary_metric;
    let Some(c) = get(&cand, pm) else { return vec![format!("suite did not report {pm:?}")] };
    if !c.is_finite() {
        return vec![format!("suite {pm} is not finite")];
    }
    let mut fails = Vec::new();
    if !suite.min_delta.is_finite() {
        fails.push("suite min_delta is not finite".into());
    }
    if !suite.max_regression.is_finite() || suite.max_regression < 0.0 {
        fails.push("suite max_regression must be finite and >= 0".into());
    }
    if let Some(min) = suite.min_score {
        if !min.is_finite() {
            fails.push("suite min_score is not finite".into());
        } else if c < min {
            fails.push(format!("suite {pm} {c:.3} < min_score {min}"));
        }
    }
    if let Some(baseline) = baseline {
        let base = suite_metrics(baseline);
        if base.is_empty() {
            fails.push(format!("baseline gate did not report {pm:?}"));
        } else {
            match get(&base, pm) {
                None => fails.push(format!("baseline gate did not report {pm:?}")),
                Some(b) if !b.is_finite() => fails.push(format!("baseline suite {pm} is not finite")),
                Some(b) => {
                    let delta = c - b;
                    if !delta.is_finite() {
                        fails.push("suite delta is not finite".into());
                    } else if suite.min_delta.is_finite() && delta + EPS < suite.min_delta {
                        fails.push(format!("suite {pm} changed by {delta:+.3}, needs at least {:+.3}", suite.min_delta));
                    }
                }
            }
            for (name, b) in &base {
                if name == pm {
                    continue;
                }
                if !b.is_finite() {
                    fails.push(format!("baseline suite metric {name:?} is not finite"));
                    continue;
                }
                match get(&cand, name) {
                    None => fails.push(format!("suite metric {name:?} is missing from the candidate")),
                    Some(v) if !v.is_finite() => fails.push(format!("suite metric {name:?} is not finite")),
                    Some(v) if suite.max_regression.is_finite() && b - v > suite.max_regression + EPS => {
                        fails.push(format!("suite {name} dropped by {:.3} (max {})", b - v, suite.max_regression))
                    }
                    _ => {}
                }
            }
        }
    } else if suite.min_score.is_none() {
        fails.push("suite needs `min_score`, or a `baseline` gate that also ran the suite".into());
    }
    fails.extend(check_code_nll(suite, metrics, baseline));
    fails
}

/// `max_code_nll_ratio` (`check` adds the `code_nll_ratio` metric itself).
pub fn check_code_nll(suite: &SuiteConfig, metrics: &Metrics, baseline: Option<&Metrics>) -> Vec<String> {
    let mut fails = Vec::new();
    if let Some(max) = suite.max_code_nll_ratio {
        if !max.is_finite() {
            fails.push("max_code_nll_ratio is not finite".into());
        } else {
            let nll = |m: &Metrics| m.get("code_nll").and_then(Value::as_f64);
            match (nll(metrics), baseline.and_then(nll)) {
                (None, _) => fails.push("code_nll was not measured".into()),
                (_, None) => fails.push("max_code_nll_ratio needs a `baseline` gate that also measured code_nll".into()),
                (Some(c), _) if !c.is_finite() => fails.push("code_nll is not finite".into()),
                (_, Some(b)) if !b.is_finite() => fails.push("baseline code_nll is not finite".into()),
                (Some(_), Some(b)) if b <= 0.0 => fails.push("baseline code_nll must be positive".into()),
                (Some(c), Some(b)) => match ratio(Some(c), Some(b)) {
                    Some(r) if r > max => fails.push(format!("code_nll_ratio {r:.4} > max {max}")),
                    Some(_) => {}
                    None => fails.push("code_nll_ratio is not finite".into()),
                },
            }
        }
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

/// The command that serves a model over an OpenAI-compatible API (see [`SuiteConfig::server`]).
/// `FNORDS_SERVER` overrides it (whitespace-split, with `{model}`, `{port}`, `{adapter}`).
pub fn server_argv(server: &Server, model: &str, adapter: Option<&str>, port: u32, think: Option<bool>) -> Result<Vec<String>> {
    let sub = |a: &str| a.replace("{model}", model).replace("{port}", &port.to_string()).replace("{adapter}", adapter.unwrap_or(""));
    if let Ok(t) = std::env::var("FNORDS_SERVER") {
        return Ok(t.split_whitespace().map(sub).collect());
    }
    match server {
        Server::Argv(a) => Ok(a.iter().map(|x| sub(x)).collect()),
        Server::Name(n) if n == "zebra" => {
            let bin = std::env::var("ZEBRA_BIN").unwrap_or_else(|_| "zebra".into());
            let mut v = vec![bin, "serve".into(), model.into()];
            if think == Some(false) {
                v.push("--no-think".into());
            }
            if let Some(a) = adapter {
                // The eval runner names no crafts, so mount the adapter for every request.
                v.extend(["--craft".into(), format!("recovery={a}"), "--mount".into(), "recovery".into()]);
            }
            v.extend(["--port".into(), port.to_string()]);
            Ok(v)
        }
        Server::Name(_) => {
            let py = std::env::var("FNORDS_PYTHON").unwrap_or_else(|_| "python3".into());
            let mut v: Vec<String> = [py.as_str(), "-m", "mlx_lm", "server", "--model", model].map(String::from).to_vec();
            if let Some(t) = think {
                v.extend(["--chat-template-args".into(), format!("{{\"enable_thinking\": {t}}}")]);
            }
            v.extend(["--port".into(), port.to_string()]);
            if let Some(a) = adapter {
                v.extend(["--adapter-path".to_string(), a.to_string()]);
            }
            Ok(v)
        }
    }
}

/// The eval runner: `SOMA_EVALS` (the evals/ dir or its soma-eval script), else evals/soma-eval in
/// the working directory or a parent, else in the source tree this binary was built from.
pub fn find_soma_eval() -> Result<PathBuf> {
    if let Ok(e) = std::env::var("SOMA_EVALS") {
        let p = PathBuf::from(&e);
        let p = if p.is_dir() { p.join("soma-eval") } else { p };
        if !p.is_file() {
            bail!("SOMA_EVALS={e} does not point at evals/ or evals/soma-eval");
        }
        return Ok(p);
    }
    let cwd = std::env::current_dir()?;
    let built = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    cwd.ancestors()
        .chain(built.ancestors().take(1))
        .map(|d| d.join("evals/soma-eval"))
        .find(|p| p.is_file())
        .ok_or_else(|| anyhow!("suite: evals/soma-eval not found; set SOMA_EVALS to the evals/ directory of xirtus/soma"))
}

/// `suite.cmd`, or the soma eval runner's command for `evals: smoke|full`.
pub fn suite_cmd(suite: &SuiteConfig) -> Result<Vec<String>> {
    if let Some(c) = &suite.cmd {
        return Ok(c.clone());
    }
    let py = std::env::var("FNORDS_PYTHON").unwrap_or_else(|_| "python3".into());
    let mut v = vec![py, find_soma_eval()?.to_string_lossy().into_owned(), "run".into()];
    if suite.evals.as_deref() == Some("smoke") {
        v.push("--smoke".into());
    }
    let (j, t) = (suite.jobs.to_string(), suite.max_tokens.to_string());
    let rest = ["--jobs", &j, "--max-tokens", &t, "--endpoint", "{endpoint}", "--model", "{model}", "--out", "{out}", "--seed", "{seed}"];
    v.extend(rest.map(String::from));
    Ok(v)
}

/// True once `GET /v1/models` answers with a 2xx status.
fn ready(port: u32) -> bool {
    let Ok(port) = u16::try_from(port) else { return false };
    if port == 0 {
        return false;
    }
    let Ok(mut s) = TcpStream::connect_timeout(&([127, 0, 0, 1], port).into(), Duration::from_secs(2)) else { return false };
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

struct Running(Child);

impl Drop for Running {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn serve(argv: &[String], port: u32, startup: u32, log: &Path) -> Result<(Running, String)> {
    let err = std::fs::File::create(log)?;
    let child = Command::new(&argv[0]).args(&argv[1..]).stdin(Stdio::null()).stdout(Stdio::null()).stderr(err).spawn()
        .with_context(|| format!("starting model server {argv:?}"))?;
    let mut srv = Running(child);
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

fn pick_port(requested: u32) -> Result<u32> {
    let bind_port = if requested == 0 {
        0
    } else {
        let p = u16::try_from(requested).ok().filter(|p| *p > 0).ok_or_else(|| anyhow!("suite.port {requested} is outside 1..=65535"))?;
        p
    };
    let listener = TcpListener::bind(("127.0.0.1", bind_port)).map_err(|e| {
        if requested == 0 {
            anyhow!("could not allocate a local port: {e}")
        } else {
            anyhow!("suite.port {requested} is already in use: {e}")
        }
    })?;
    Ok(listener.local_addr().map_err(|e| anyhow!("bound port: {e}"))?.port() as u32)
}

fn validate_report(report: &Value) -> Result<()> {
    let doc = crate::contract::to_soma(report)?;
    soma_core::contract::validate(&doc, false).map_err(|e| anyhow!("eval_report: {e}"))?;
    let metrics = report.get("metrics").and_then(Value::as_object).ok_or_else(|| anyhow!("eval_report: metrics is missing"))?;
    for (k, v) in metrics {
        if !v.as_f64().is_some_and(|x| x.is_finite()) {
            bail!("eval_report: metric {k:?} is not a finite number");
        }
    }
    Ok(())
}

/// Run the suite against the served model. Returns `suite/<metric>` values, the suite's id and
/// hash, and `eval_report_hash`: the report's content hash, the one a receipt names.
/// A non-zero exit or a missing report is an error, never a score.
pub fn run_suite(suite: &SuiteConfig, model: &str, adapter: Option<&str>, out: &Path, seed: i64) -> Result<Metrics> {
    let _ = std::fs::remove_file(out);
    let cmd = suite_cmd(suite)?;
    if suite.code_nll {
        bail!("suite: code_nll is measured by the Python runner only for now (`fnords run`)");
    }
    let port = pick_port(suite.port)?;
    let server = server_argv(&suite.server, model, adapter, port, Some(suite.think))?;
    // mlx_lm.server loads whatever model a request names, and applies --adapter-path only to the
    // name "default_model": the model path would be scored without its adapter.
    let preset = suite.server == Server::default() && std::env::var("FNORDS_SERVER").is_err();
    let name = if preset { "default_model" } else { model };
    let (srv, endpoint) = serve(&server, port, suite.startup_seconds, &out.with_extension("server.log"))?;
    let outs = out.to_string_lossy();
    let argv: Vec<String> = cmd
        .iter()
        .map(|a| a.replace("{endpoint}", &endpoint).replace("{model}", name).replace("{out}", &outs).replace("{seed}", &seed.to_string()))
        .collect();
    let res = Command::new(&argv[0]).args(&argv[1..]).stdin(Stdio::null()).output();
    drop(srv);
    let res = res?;
    if !res.status.success() || !out.exists() {
        let err = String::from_utf8_lossy(if res.stderr.is_empty() { &res.stdout } else { &res.stderr }).into_owned();
        bail!("suite command failed ({}): {}", res.status, &err[err.len().saturating_sub(400)..]);
    }
    let report: Value = serde_json::from_str(&std::fs::read_to_string(out)?)?;
    validate_report(&report)?;
    let mut m = Metrics::new();
    for (k, v) in report["metrics"].as_object().ok_or_else(|| anyhow!("report has no metrics"))? {
        m.insert(format!("suite/{k}"), v.clone());
    }
    m.insert("suite_id".into(), report.pointer("/suite/id").cloned().unwrap_or(json!("")));
    m.insert("suite_hash".into(), report.pointer("/suite/hash").cloned().unwrap_or(json!("")));
    m.insert("eval_report_hash".into(), json!(content_hash(&report)?));
    if let Some(b) = build_rate(&report) {
        m.insert("suite/build_rate".into(), json!(b));
    }
    Ok(m)
}

/// Share of tasks whose patch compiled (passed, or failed only on tests), from the soma eval
/// runner's report: a finer signal than pass_rate for models that pass nothing.
pub fn build_rate(report: &Value) -> Option<f64> {
    let ext = report.pointer("/ext/soma_evals")?;
    let total = ext.get("total").and_then(Value::as_f64).or_else(|| report.pointer("/suite/tasks").and_then(Value::as_f64))?;
    let f = ext.get("failures")?;
    if !total.is_finite() || total <= 0.0 {
        return None;
    }
    let built = ext.get("passed").and_then(Value::as_f64).unwrap_or(0.0) + f.get("test_failed").and_then(Value::as_f64).unwrap_or(0.0);
    if !built.is_finite() {
        return None;
    }
    Some(built / total)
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
            if suite.code_nll {
                bail!("suite: code_nll is measured by the Python runner only for now (`fnords run`)");
            }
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
            let signal = has_signal(&metrics, baseline.as_ref());
            metrics.insert("suite_signal".into(), json!(signal));
            if !signal && suite.run {
                ctx.log(&format!("[warn] {}: every suite metric is 0 here and in the baseline; this gate says nothing about the suite", plan.id));
            }
        }
        let mut result = json!({"metrics": metrics, "passed": fails.is_empty(), "failures": fails, "adapter": adapter_s});
        if cfg.suite.as_ref().is_some_and(|s| s.run) {
            result["eval_report"] = json!(ctx.stage_dir(&plan.id)?.join("eval_report.json").to_string_lossy());
        }
        ctx.log(&format!("[gate] {}: {} {}", plan.id, if fails.is_empty() { "PASS" } else { "FAIL" }, serde_json::to_string(&metrics)?));
        if !fails.is_empty() && cfg.on_fail == "stop" {
            ctx.set_result(&plan.id, result);
            return Err(GateFailed(format!("{}: {}", plan.id, fails.join("; "))).into());
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn suite(y: &str) -> Result<()> {
        let yaml = format!("name: t\nbase: b\ndata: {{path: c.jsonl}}\nstages:\n  - {{stage: validate_gate, suite: {y}}}\n");
        crate::Recipe::from_yaml(&yaml).map(|_| ())
    }

    #[test]
    fn code_nll_only_gate() {
        assert!(suite("{evals: smoke, run: false}").is_err());
        suite("{evals: smoke, run: false, code_nll: true}").unwrap();
        let yaml = "name: t\nbase: b\ndata: {path: c.jsonl}\nstages:\n  - {stage: validate_gate, suite: {evals: smoke, run: false, code_nll: true, max_code_nll_ratio: 1.1}}\n";
        let r = crate::Recipe::from_yaml(yaml).unwrap();
        let crate::StageConfig::ValidateGate(g) = &r.stages[0] else { panic!() };
        let s = g.suite.as_ref().unwrap();
        let m = |v: f64| -> Metrics { [("code_nll".to_string(), json!(v))].into_iter().collect() };
        assert!(check_suite(s, &m(0.21), Some(&m(0.2))).is_empty());
        assert_eq!(check_suite(s, &m(0.3), Some(&m(0.2))), vec!["code_nll_ratio 1.5000 > max 1.1".to_string()]);
        let mut cand = m(0.3);
        check(g, &mut cand, Some(&m(0.2)));
        assert!((cand["code_nll_ratio"].as_f64().unwrap() - 1.5).abs() < 1e-12);
    }

    #[test]
    fn suite_config_and_commands() {
        assert!(suite("{}").is_err());
        assert!(suite("{cmd: [x], evals: smoke}").is_err());
        assert!(suite("{evals: tiny}").is_err());
        assert!(suite("{evals: smoke, server: ollama}").is_err());
        suite("{evals: smoke, server: zebra}").unwrap();
        suite("{cmd: [x], server: [srv, '{port}']}").unwrap();

        let s: SuiteConfig = serde_yaml::from_str("{evals: smoke, max_tokens: 1024}").unwrap();
        let cmd = suite_cmd(&s).unwrap();
        assert!(cmd[1].ends_with("evals/soma-eval"), "{cmd:?}");
        assert_eq!(&cmd[2..4], ["run", "--smoke"]);
        assert_eq!(cmd[cmd.iter().position(|a| a == "--max-tokens").unwrap() + 1], "1024");

        std::env::remove_var("FNORDS_SERVER");
        let z = Server::Name("zebra".into());
        assert_eq!(server_argv(&z, "m.gguf", None, 9, None).unwrap()[1..], ["serve", "m.gguf", "--port", "9"]);
        assert_eq!(
            server_argv(&z, "m.gguf", Some("a"), 9, Some(false)).unwrap()[1..],
            ["serve", "m.gguf", "--no-think", "--craft", "recovery=a", "--mount", "recovery", "--port", "9"]
        );
        let a = Server::Argv(vec!["srv".into(), "{model}".into(), "{port}".into()]);
        assert_eq!(server_argv(&a, "m", None, 9, None).unwrap(), ["srv", "m", "9"]);
        let zero: Metrics = serde_json::from_value(json!({"suite/pass_rate": 0.0, "ppl": 10.0})).unwrap();
        let some: Metrics = serde_json::from_value(json!({"suite/pass_rate": 0.0, "suite/build_rate": 0.4})).unwrap();
        assert!(!has_signal(&zero, Some(&zero)) && !has_signal(&zero, None));
        assert!(has_signal(&zero, Some(&some)) && has_signal(&some, None));
        let m = server_argv(&Server::default(), "m", Some("ad"), 9, Some(false)).unwrap();
        assert_eq!(m[m.len() - 2..], ["--adapter-path", "ad"]);
        assert!(m.windows(2).any(|w| w == ["--chat-template-args", r#"{"enable_thinking": false}"#]));
    }

    fn metrics(v: Value) -> Metrics {
        serde_json::from_value(v).unwrap()
    }

    #[test]
    fn gate_fails_closed_on_bad_baselines_and_ratios() {
        let cfg: ValidateGate = serde_json::from_value(json!({"max_ppl_ratio": 1.1})).unwrap();
        let mut cand = metrics(json!({"ppl": 0.0}));
        let base = metrics(json!({"ppl": 0.0}));
        let fails = check(&cfg, &mut cand, Some(&base));
        assert!(fails.iter().any(|f| f.contains("baseline ppl must be positive")), "{fails:?}");

        let suite: SuiteConfig = serde_json::from_value(json!({"evals": "smoke", "min_delta": 0.1})).unwrap();
        let fails = check_suite(&suite, &metrics(json!({"suite/pass_rate": 1.0})), Some(&metrics(json!({"suite/other": 1.0}))));
        assert!(fails.iter().any(|f| f.contains("baseline gate did not report")), "{fails:?}");

        let suite: SuiteConfig = serde_json::from_value(json!({"evals": "smoke", "code_nll": true, "max_code_nll_ratio": 1.1})).unwrap();
        let fails = check_code_nll(&suite, &metrics(json!({"code_nll": 0.0})), Some(&metrics(json!({"code_nll": 0.0}))));
        assert!(fails.iter().any(|f| f.contains("baseline code_nll must be positive")), "{fails:?}");
    }

    #[test]
    fn malformed_eval_reports_and_busy_ports_are_rejected() {
        assert!(validate_report(&json!({"schema": "soma.eval_report/0.1"})).is_err());
        assert!(validate_report(&json!({
            "schema": "soma.eval_report/0.1",
            "suite": {"id": "t", "version": "0.1", "hash": format!("blake3:{}", "ab".repeat(32)), "visibility": "public"},
            "target": {"model": "m"},
            "environment": {"runner": "t", "sandbox": {"kind": "none", "network": false}},
            "metrics": {"pass_rate": 0.5},
            "started_at": "2026-12-05T00:00:00Z",
            "finished_at": "2026-12-05T00:00:01Z"
        })).is_ok());

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let busy = listener.local_addr().unwrap().port() as u32;
        assert!(pick_port(busy).is_err());
        let ephemeral = pick_port(0).unwrap();
        assert!((1..=65535).contains(&ephemeral));
    }
}
