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
    if !b.is_finite() || !c.is_finite() {
        return (false, vec![format!("primary metric {primary:?} is not finite")]);
    }
    let eps = 1e-12;
    let mut reasons = Vec::new();
    if !min_delta.is_finite() {
        reasons.push("min_delta is not finite".into());
    }
    if !max_regression.is_finite() {
        reasons.push("max_regression is not finite".into());
    }
    let delta = c - b;
    if !delta.is_finite() {
        reasons.push(format!("{primary}: non-finite change"));
    } else if delta + eps < min_delta {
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
            (Some(b), Some(c)) if !b.is_finite() || !c.is_finite() => reasons.push(format!("{m}: not finite")),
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
        if !matches!(r["schema"].as_str(), Some("soma.eval_report/0.1" | "soma.eval_report/0.2")) {
            bail!("not a soma.eval_report/0.1 or 0.2 document");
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

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn receipts_accept_eval_report_v02() {
        let report = |metric: f64| {
            json!({
                "schema": "soma.eval_report/0.2",
                "suite": {"id": "toy", "version": "0.1", "hash": format!("blake3:{}", "ab".repeat(32)), "visibility": "public", "tasks": 4},
                "metrics": {"pass_rate": metric}
            })
        };
        let (b, c) = (report(0.5), report(0.75));
        let r = build_receipt(ReceiptInput {
            subject: json!({"kind": "craft", "name": "toy", "version": "0.1", "hash": format!("blake3:{}", "cd".repeat(32))}),
            base: json!({"model_id": "toy/base", "hash": format!("blake3:{}", "ef".repeat(32))}),
            baseline_report: &b,
            candidate_report: &c,
            primary_metric: "pass_rate",
            min_delta: 0.1,
            max_regression: 0.05,
            verifier_id: "test",
            level: "self",
            issued_at: "2026-12-05T00:00:00Z".into(),
            reproduce: None,
        })
        .unwrap();
        assert_eq!(r["gate"]["passed"], json!(true));
        assert_eq!(r["schema"], json!("soma.receipt/0.1"));
    }

    #[test]
    fn gate_rejects_missing_and_degenerate_metrics() {
        let m = |v: Value| -> Map<String, Value> { serde_json::from_value(v).unwrap() };
        let (ok, why) = evaluate_gate(&m(json!({"pass_rate": 0.5})), &m(json!({"pass_rate": 0.5})), "pass_rate", 0.0, 0.0);
        assert!(ok, "{why:?}");
        let (ok, why) = evaluate_gate(&m(json!({"other": 1.0})), &m(json!({"pass_rate": 1.0})), "pass_rate", 0.0, 0.0);
        assert!(!ok && why[0].contains("missing"), "{why:?}");
        let (ok, why) = evaluate_gate(&m(json!({"pass_rate": 0.5, "x": 1.0})), &m(json!({"pass_rate": 0.5})), "pass_rate", 0.0, 0.0);
        assert!(!ok && why.iter().any(|x| x.contains("missing from candidate")), "{why:?}");
    }
}
