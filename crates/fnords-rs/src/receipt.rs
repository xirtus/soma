//! Receipts (`soma.receipt/0.1`): a gate decision comparing a candidate eval report with its baseline.
//! Port of `soma_contract.build_receipt` / `evaluate_gate`.

use crate::contract::content_hash;
use anyhow::{bail, Result};
use serde_json::{json, Map, Value};

/// The v0.1 gate rule. Returns (passed, reasons for failure).
pub fn evaluate_gate(baseline: &Map<String, Value>, candidate: &Map<String, Value>, primary: &str, min_delta: f64, max_regression: f64) -> (bool, Vec<String>) {
    let f = |m: &Map<String, Value>, k: &str| m.get(k).and_then(|v| v.as_f64());
    let (Some(b), Some(c)) = (f(baseline, primary), f(candidate, primary)) else {
        return (false, vec![format!("primary metric {primary:?} missing from results")]);
    };
    let eps = 1e-12;
    let mut reasons = Vec::new();
    let delta = c - b;
    if delta + eps < min_delta {
        reasons.push(format!("{primary}: gained {delta:+.4}, needs {min_delta:+.4}"));
    }
    let mut keys: Vec<&String> = baseline.keys().collect();
    keys.sort();
    for m in keys {
        if m == primary {
            continue;
        }
        match (f(baseline, m), f(candidate, m)) {
            (_, None) => reasons.push(format!("{m}: missing from candidate")),
            (Some(b), Some(c)) if b - c > max_regression + eps => reasons.push(format!("{m}: dropped {:.4}, limit {max_regression:.4}", b - c)),
            _ => {}
        }
    }
    (reasons.is_empty(), reasons)
}

pub struct ReceiptInput<'a> {
    /// `{kind, name, version?, hash}`.
    pub subject: Value,
    /// `{model_id, hash, quantization?}`.
    pub base: Value,
    pub baseline_report: &'a Value,
    pub candidate_report: &'a Value,
    pub primary_metric: &'a str,
    pub min_delta: f64,
    pub max_regression: f64,
    pub verifier_id: &'a str,
    pub level: &'a str,
    pub issued_at: String,
    pub reproduce: Option<Value>,
}

/// Compose a receipt from a baseline and a candidate eval report of the same suite.
pub fn build_receipt(i: ReceiptInput) -> Result<Value> {
    for r in [i.baseline_report, i.candidate_report] {
        if r["schema"] != json!("soma.eval_report/0.1") {
            bail!("not a soma.eval_report/0.1 document");
        }
    }
    if i.baseline_report["suite"] != i.candidate_report["suite"] {
        bail!("baseline and candidate reports are from different suites");
    }
    let empty = Map::new();
    let b = i.baseline_report["metrics"].as_object().unwrap_or(&empty);
    let c = i.candidate_report["metrics"].as_object().unwrap_or(&empty);
    let (passed, reasons) = evaluate_gate(b, c, i.primary_metric, i.min_delta, i.max_regression);
    let mut att = json!({"level": i.level, "verifier_id": i.verifier_id});
    if let Some(sb) = i.candidate_report.pointer("/environment/sandbox") {
        att["sandbox"] = sb.clone();
    }
    let mut r = json!({
        "schema": "soma.receipt/0.1",
        "subject": i.subject,
        "base": i.base,
        "suite": i.candidate_report["suite"],
        "attestation": att,
        "results": {
            "primary_metric": i.primary_metric, "baseline": b, "candidate": c,
            "baseline_report": content_hash(i.baseline_report)?, "candidate_report": content_hash(i.candidate_report)?,
        },
        "gate": {"passed": passed, "policy": {"min_delta": i.min_delta, "max_regression": i.max_regression}},
        "issued_at": i.issued_at,
    });
    if !reasons.is_empty() {
        r["gate"]["reasons"] = json!(reasons);
    }
    if let Some(rep) = i.reproduce {
        r["reproduce"] = rep;
    }
    Ok(r)
}
