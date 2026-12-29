// SPDX-License-Identifier: Apache-2.0
//! The receipt gate: the v0.1 rule that compares a candidate with its baseline,
//! the receipt composed from two eval reports, and the run that produces them.
//! The same decisions, reasons and receipt hashes as the Python `soma-contract`
//! and harness (tests/data/gate_cases.json holds the shared cases).
//!
//! A receipt this module writes is level `self` unless the caller says
//! otherwise: this machine's own claim, not proof.

use crate::bundle::content_hash;
use crate::value::Value;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

fn is_hash(v: Option<&Value>) -> bool {
    v.and_then(|v| v.str()).and_then(|s| s.strip_prefix("blake3:")).is_some_and(|h| h.len() == 64 && h.bytes().all(|c| matches!(c, b'0'..=b'9' | b'a'..=b'f')))
}

fn is_str(v: Option<&Value>) -> bool {
    matches!(v, Some(Value::Str(_)))
}

fn one_of(v: Option<&Value>, allowed: &[&str]) -> bool {
    v.and_then(|v| v.str()).is_some_and(|s| allowed.contains(&s))
}

/// A flat map of metric name to number.
fn is_metrics(v: Option<&Value>) -> bool {
    v.and_then(|v| v.obj()).is_some_and(|o| o.iter().all(|(_, x)| x.num().is_some_and(|n| n.is_finite())))
}

fn need(ok: bool, what: &str, field: &str) -> Result<(), String> {
    if ok { Ok(()) } else { Err(format!("invalid {what}: {field}")) }
}

fn check_suite(doc: &Value, what: &str) -> Result<(), String> {
    need(is_str(doc.at(&["suite", "id"])), what, "suite.id")?;
    need(is_str(doc.at(&["suite", "version"])), what, "suite.version")?;
    need(is_hash(doc.at(&["suite", "hash"])), what, "suite.hash")?;
    need(one_of(doc.at(&["suite", "visibility"]), &["public", "hidden"]), what, "suite.visibility")
}

fn check_sandbox(v: Option<&Value>, what: &str, field: &str) -> Result<(), String> {
    need(v.is_some_and(|s| is_str(s.get("kind")) && matches!(s.get("network"), Some(Value::Bool(_)))), what, field)
}

/// Checks a `soma.eval_report/0.1` or `/0.2` in full against the contract schema.
pub fn check_report(doc: &Value) -> Result<(), String> {
    crate::contract::validate(doc, false).map(|_| ())
}

/// Checks the fields of a `soma.receipt/0.1` this crate reads; a 0.2 receipt
/// is validated in full first. Hub receipts must carry a valid signature.
pub fn check_receipt(doc: &Value) -> Result<(), String> {
    check_receipt_fields(doc)?;
    verify_receipt_signature(doc, None)
}

fn check_receipt_fields(doc: &Value) -> Result<(), String> {
    let what = "receipt";
    if doc.get("schema").and_then(|s| s.str()) == Some("soma.receipt/0.2") {
        crate::contract::validate(doc, false)?;
    } else {
        need(doc.get("schema").and_then(|s| s.str()) == Some("soma.receipt/0.1"), what, "schema")?;
    }
    if doc.get("signature").is_some() {
        crate::sig::verify_doc(doc, None).map_err(|e| format!("invalid {what}: {e}"))?;
    }
    need(one_of(doc.at(&["subject", "kind"]), &["craft", "epoch", "base"]), what, "subject.kind")?;
    need(is_str(doc.at(&["subject", "name"])), what, "subject.name")?;
    need(is_hash(doc.at(&["subject", "hash"])), what, "subject.hash")?;
    need(is_str(doc.at(&["base", "model_id"])), what, "base.model_id")?;
    need(is_hash(doc.at(&["base", "hash"])), what, "base.hash")?;
    check_suite(doc, what)?;
    need(one_of(doc.at(&["attestation", "level"]), &["self", "hub", "third_party"]), what, "attestation.level")?;
    need(is_str(doc.at(&["attestation", "verifier_id"])), what, "attestation.verifier_id")?;
    if let Some(s) = doc.at(&["attestation", "sandbox"]) {
        check_sandbox(Some(s), what, "attestation.sandbox")?;
    }
    need(is_str(doc.at(&["results", "primary_metric"])), what, "results.primary_metric")?;
    need(is_metrics(doc.at(&["results", "baseline"])), what, "results.baseline")?;
    need(is_metrics(doc.at(&["results", "candidate"])), what, "results.candidate")?;
    need(matches!(doc.at(&["gate", "passed"]), Some(Value::Bool(_))), what, "gate.passed")?;
    need(
        doc.at(&["gate", "policy", "min_delta"]).and_then(|v| v.num()).is_some_and(|x| x.is_finite() && x >= 0.0),
        what,
        "gate.policy.min_delta",
    )?;
    need(
        doc.at(&["gate", "policy", "max_regression"]).and_then(|v| v.num()).is_some_and(|x| x.is_finite() && x >= 0.0),
        what,
        "gate.policy.max_regression",
    )?;
    need(is_str(doc.get("issued_at")), what, "issued_at")
}

/// Verifies a receipt's signature when present, and requires one for hub receipts.
/// With `trusted`, the signer must be one of those pinned keys.
pub(crate) fn verify_receipt_signature(doc: &Value, trusted: Option<&[&str]>) -> Result<(), String> {
    let hub = doc.at(&["attestation", "level"]).and_then(|l| l.str()) == Some("hub");
    if doc.get("signature").is_some() {
        crate::sig::verify_doc(doc, trusted).map(|_| ()).map_err(|e| format!("invalid receipt: {e}"))
    } else if hub {
        Err("invalid receipt: hub receipt is not signed".into())
    } else {
        Ok(())
    }
}

/// A string as Python's `repr` shows it, for messages that match the harness's.
fn py_repr(s: &str) -> String {
    let q = if s.contains('\'') && !s.contains('"') { '"' } else { '\'' };
    let mut out = String::new();
    out.push(q);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == q => {
                out.push('\\');
                out.push(c);
            }
            c => out.push(c),
        }
    }
    out.push(q);
    out
}

/// The v0.1 gate rule on two flat metric maps (higher is better): the primary
/// metric must gain at least `min_delta`, and no other metric of the baseline
/// may drop by more than `max_regression` or be missing from the candidate.
/// Returns whether it passed and, when not, why.
pub fn evaluate_gate(baseline: &Value, candidate: &Value, primary_metric: &str, min_delta: f64, max_regression: f64) -> (bool, Vec<String>) {
    if !min_delta.is_finite() || !max_regression.is_finite() {
        return (false, alloc::vec!["gate policy must be finite numbers".into()]);
    }
    let num = |m: &Value, k: &str| m.get(k).and_then(|v| v.num());
    let (Some(b), Some(c)) = (num(baseline, primary_metric), num(candidate, primary_metric)) else {
        return (false, alloc::vec![format!("primary metric {} missing from results", py_repr(primary_metric))]);
    };
    if !b.is_finite() || !c.is_finite() {
        return (false, alloc::vec![format!("primary metric {} is not a finite number", py_repr(primary_metric))]);
    }
    let eps = 1e-12;
    let mut reasons = Vec::new();
    let delta = c - b;
    if !delta.is_finite() {
        return (false, alloc::vec![format!("primary metric {} gained a non-finite amount", py_repr(primary_metric))]);
    }
    if delta + eps < min_delta {
        reasons.push(format!("{primary_metric}: gained {delta:+.4}, needs {min_delta:+.4}"));
    }
    let mut others: Vec<(&str, Option<f64>)> = baseline.obj().unwrap_or(&[]).iter().filter(|(k, _)| k != primary_metric).map(|(k, v)| (k.as_str(), v.num())).collect();
    others.sort_by(|a, b| a.0.cmp(b.0));
    for (m, b) in others {
        match (b, num(candidate, m)) {
            (Some(b), Some(c)) if !b.is_finite() || !c.is_finite() => reasons.push(format!("{m}: not a finite number")),
            (Some(b), Some(c)) if b - c > max_regression + eps => reasons.push(format!("{m}: dropped {:.4}, limit {max_regression:.4}", b - c)),
            (Some(_), Some(_)) => {}
            _ => reasons.push(format!("{m}: missing from candidate")),
        }
    }
    (reasons.is_empty(), reasons)
}

/// What a receipt is composed from, besides the two reports.
#[derive(Clone, Debug)]
pub struct Terms<'a> {
    /// `{kind, name, version, hash}` of what was measured.
    pub subject: &'a Value,
    /// The epoch's `[spine]`: `{model_id, hash, ...}`.
    pub base: &'a Value,
    pub primary_metric: &'a str,
    pub min_delta: f64,
    pub max_regression: f64,
    pub verifier_id: &'a str,
    /// `self`, `hub` or `third_party`.
    pub level: &'a str,
    /// RFC 3339 UTC; the caller supplies it because `no_std` has no clock.
    pub issued_at: &'a str,
    /// `{command, eval_repo, eval_commit}`, when known.
    pub reproduce: Option<&'a Value>,
}

fn same(a: Option<&Value>, b: Option<&Value>) -> bool {
    match (a.map(|v| v.canonical()), b.map(|v| v.canonical())) {
        (Some(Ok(a)), Some(Ok(b))) => a == b,
        _ => false,
    }
}

fn opt_same(a: Option<&Value>, b: Option<&Value>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(a), Some(b)) => same(Some(a), Some(b)),
        _ => false,
    }
}

fn obj(pairs: Vec<(&str, Value)>) -> Value {
    Value::Obj(pairs.into_iter().map(|(k, v)| (k.to_string(), v)).collect())
}

/// Composes a receipt from a baseline and a candidate eval report of the same suite.
pub fn build_receipt(t: &Terms<'_>, baseline_report: &Value, candidate_report: &Value) -> Result<Value, String> {
    check_report(baseline_report)?;
    check_report(candidate_report)?;
    if !same(baseline_report.get("suite"), candidate_report.get("suite")) {
        return Err("baseline and candidate reports are from different suites".into());
    }
    if !opt_same(baseline_report.at(&["target", "sampling"]), candidate_report.at(&["target", "sampling"])) {
        return Err("baseline and candidate reports used different sampling settings".into());
    }
    let base_hash = t.base.get("hash").and_then(|h| h.str());
    for (tag, r) in [("baseline", baseline_report), ("candidate", candidate_report)] {
        if let Some(bh) = r.at(&["target", "base_hash"]).and_then(|h| h.str()) {
            if Some(bh) != base_hash {
                return Err(format!("{tag} report was measured on a different base"));
            }
        }
    }
    if !t.min_delta.is_finite() || !t.max_regression.is_finite() || t.min_delta < 0.0 || t.max_regression < 0.0 {
        return Err("gate policy must be finite and non-negative".into());
    }
    let (b, c) = (baseline_report.get("metrics").ok_or("metrics")?, candidate_report.get("metrics").ok_or("metrics")?);
    let (passed, reasons) = evaluate_gate(b, c, t.primary_metric, t.min_delta, t.max_regression);
    let mut gate = alloc::vec![("passed", Value::Bool(passed)), ("policy", obj(alloc::vec![("min_delta", Value::Float(t.min_delta)), ("max_regression", Value::Float(t.max_regression))]))];
    if !reasons.is_empty() {
        gate.push(("reasons", Value::Arr(reasons.into_iter().map(Value::Str).collect())));
    }
    let v02 = baseline_report.get("schema").and_then(|s| s.str()) == Some("soma.eval_report/0.2")
        || candidate_report.get("schema").and_then(|s| s.str()) == Some("soma.eval_report/0.2")
        || t.base.get("family").is_some()
        || ["tier", "shard", "budget"].iter().any(|k| candidate_report.at(&["suite", k]).is_some());
    let schema = if v02 { "soma.receipt/0.2" } else { "soma.receipt/0.1" };
    let mut receipt = alloc::vec![
        ("schema", Value::Str(schema.into())),
        ("subject", t.subject.clone()),
        ("base", t.base.clone()),
        ("suite", candidate_report.get("suite").cloned().ok_or("suite")?),
        (
            "attestation",
            obj(alloc::vec![("level", Value::Str(t.level.into())), ("verifier_id", Value::Str(t.verifier_id.into())), ("sandbox", candidate_report.at(&["environment", "sandbox"]).cloned().ok_or("sandbox")?)]),
        ),
        (
            "results",
            obj(alloc::vec![
                ("primary_metric", Value::Str(t.primary_metric.into())),
                ("baseline", b.clone()),
                ("candidate", c.clone()),
                ("baseline_report", Value::Str(content_hash(baseline_report)?)),
                ("candidate_report", Value::Str(content_hash(candidate_report)?)),
            ]),
        ),
        ("gate", obj(gate)),
        ("issued_at", Value::Str(t.issued_at.into())),
    ];
    if let Some(r) = t.reproduce.filter(|r| r.obj().is_some_and(|o| !o.is_empty())) {
        receipt.push(("reproduce", r.clone()));
    }
    let receipt = obj(receipt);
    check_receipt_fields(&receipt)?;
    Ok(receipt)
}

/// A receipt only counts for the exact subject and base it names, and a gate
/// it says passed must pass on its own numbers.
pub fn check_receipt_matches(receipt: &Value, subject_hash: &str, base_hash: &str) -> Result<(), String> {
    check_receipt_matches_trusted(receipt, subject_hash, base_hash, &[])
}

/// Like [`check_receipt_matches`], also requiring the signer (if any) to be in
/// `trusted` when that list is non-empty. Hub receipts must carry a signature.
pub fn check_receipt_matches_trusted(receipt: &Value, subject_hash: &str, base_hash: &str, trusted: &[&str]) -> Result<(), String> {
    check_receipt(receipt)?;
    let tr = if trusted.is_empty() { None } else { Some(trusted) };
    verify_receipt_signature(receipt, tr)?;
    if receipt.at(&["subject", "hash"]).and_then(|v| v.str()) != Some(subject_hash) {
        return Err("receipt is for a different subject".into());
    }
    if receipt.at(&["base", "hash"]).and_then(|v| v.str()) != Some(base_hash) {
        return Err("receipt was measured on a different base".into());
    }
    let min_delta = receipt.at(&["gate", "policy", "min_delta"]).and_then(|v| v.num()).unwrap_or(f64::NAN);
    let max_regression = receipt.at(&["gate", "policy", "max_regression"]).and_then(|v| v.num()).unwrap_or(f64::NAN);
    if !min_delta.is_finite() || min_delta < 0.0 {
        return Err("receipt gate policy min_delta must be finite and non-negative".into());
    }
    if !max_regression.is_finite() || max_regression < 0.0 {
        return Err("receipt gate policy max_regression must be finite and non-negative".into());
    }
    if receipt.at(&["gate", "passed"]).and_then(|v| v.bool()) == Some(true) && !holds(receipt.get("results"), receipt.at(&["gate", "policy"])) {
        return Err("receipt says the gate passed but its own numbers do not satisfy its policy".into());
    }
    Ok(())
}

/// Whether a receipt's own numbers satisfy its own policy.
pub(crate) fn holds(results: Option<&Value>, policy: Option<&Value>) -> bool {
    let (Some(r), Some(p)) = (results, policy) else { return false };
    let (Some(b), Some(c), Some(primary)) = (r.get("baseline"), r.get("candidate"), r.get("primary_metric").and_then(|v| v.str())) else { return false };
    let (Some(min_delta), Some(max_regression)) = (p.get("min_delta").and_then(|v| v.num()), p.get("max_regression").and_then(|v| v.num())) else { return false };
    if !min_delta.is_finite() || !max_regression.is_finite() || min_delta < 0.0 || max_regression < 0.0 {
        return false;
    }
    evaluate_gate(b, c, primary, min_delta, max_regression).0
}

/// Anything that can run a suite against an OpenAI-compatible endpoint and
/// return a `soma.eval_report/0.1`. An `Err` means it could not produce a
/// decision (an infrastructure failure, not a failed gate).
pub trait Verifier {
    fn run(&self, endpoint: &str, model: &str, seed: i64) -> Result<Value, String>;
}

/// One gate run: where to measure, and the receipt's terms (its `level` is
/// ignored: a receipt from [`run_gate`] is always `self`).
#[derive(Clone, Debug)]
pub struct Run<'a> {
    pub terms: Terms<'a>,
    pub baseline_endpoint: &'a str,
    pub candidate_endpoint: &'a str,
    pub model: &'a str,
    pub seed: i64,
    /// A saved baseline for the same base and suite, to skip measuring it again.
    pub baseline_report: Option<&'a Value>,
    /// The hashes of the crafts mounted for the candidate run; empty means
    /// just the subject, when it is a craft.
    pub mounted: &'a [&'a str],
}

/// Baseline run, candidate run, receipt. Returns `(receipt, baseline report,
/// candidate report)` with the reports' targets filled in. Whether the gate
/// passed is in the receipt; an `Err` means no decision could be made.
pub fn run_gate(verifier: &dyn Verifier, run: &Run<'_>) -> Result<(Value, Value, Value), String> {
    let t = &run.terms;
    let base_hash = t.base.get("hash").and_then(|h| h.str()).ok_or("the base has no hash")?;
    let mut b = match run.baseline_report {
        Some(r) => r.clone(),
        None => verifier.run(run.baseline_endpoint, run.model, run.seed)?,
    };
    let mut c = verifier.run(run.candidate_endpoint, run.model, run.seed)?;
    if !opt_same(b.at(&["target", "sampling"]), c.at(&["target", "sampling"])) {
        return Err("baseline and candidate reports used different sampling settings".into());
    }
    let hash = Value::Str(base_hash.into());
    let b_target = b.get_mut("target").ok_or("baseline report has no target")?;
    if b_target.get("base_hash").is_none() {
        b_target.set("base_hash", hash.clone());
    }
    let crafts: Vec<Value> = if !run.mounted.is_empty() {
        run.mounted.iter().map(|h| Value::Str((*h).into())).collect()
    } else if t.subject.get("kind").and_then(|k| k.str()) == Some("craft") {
        alloc::vec![t.subject.get("hash").cloned().ok_or("the subject has no hash")?]
    } else {
        Vec::new()
    };
    let c_target = c.get_mut("target").ok_or("candidate report has no target")?;
    let crafts = Value::Arr(crafts);
    if c_target.get("base_hash").is_some_and(|v| !same(Some(v), Some(&hash))) {
        return Err("candidate report was measured on a different base".into());
    }
    if c_target.get("crafts").is_some_and(|v| !same(Some(v), Some(&crafts))) {
        return Err("candidate report had different crafts mounted".into());
    }
    c_target.set("base_hash", hash);
    c_target.set("crafts", crafts);
    if b.at(&["target", "base_hash"]).and_then(|h| h.str()) != Some(base_hash) {
        return Err("baseline report was measured on a different base".into());
    }
    if b.at(&["target", "crafts"]).is_some_and(|c| c.arr().is_none_or(|a| !a.is_empty())) {
        return Err("baseline report had crafts mounted".into());
    }
    if !same(b.at(&["suite", "hash"]), c.at(&["suite", "hash"])) {
        return Err("baseline and candidate ran different suites".into());
    }
    let receipt = build_receipt(&Terms { level: "self", ..t.clone() }, &b, &c)?;
    Ok((receipt, b, c))
}
