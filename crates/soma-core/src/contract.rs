// SPDX-License-Identifier: Apache-2.0
//! Full validation of contract documents, as the Python `soma_contract.check`
//! does it: the JSON Schema of the document's version (the very files Python
//! uses, built into this crate) and, for v0.2, the rules a schema cannot say,
//! with the same rule ids (CONTRACT.md, "v0.2"). Both sides are tested on the
//! same vectors (`packages/soma-contract/vectors/`).
//!
//! The schema reader covers the keywords the contract's schemas use and refuses
//! any other, so a schema change that this side cannot follow fails its tests.

use crate::pattern::Pattern;
use crate::value::{parse_json, Value};
use alloc::collections::{BTreeMap, BTreeSet};
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

/// Versions this reader speaks. 0.2 was frozen on 2026-12-06.
pub const VERSIONS: [&str; 3] = ["0.1", "0.2", "0.3"];
/// Versions read only when the caller asks (`allow_draft`): field names may still change.
/// 0.3 (weights inside .soma, docs/soma-weights-v0.3-proposal.md) is a draft.
pub const DRAFT_VERSIONS: [&str; 1] = ["0.3"];

const KINDS_01: [&str; 5] = ["manifest", "epoch", "craft", "receipt", "eval_report"];
const KINDS_02: [&str; 6] = ["manifest", "epoch", "craft", "receipt", "eval_report", "base"];
const KINDS_03: [&str; 8] = ["manifest", "epoch", "craft", "receipt", "eval_report", "base", "egm", "weights"];

macro_rules! schemas {
    ($($v:literal, $k:literal, $f:literal;)*) => {
        fn schema_text(version: &str, kind: &str) -> Option<&'static str> {
            match (version, kind) {
                $(($v, $k) => Some(include_str!(concat!("../../../packages/soma-contract/soma_contract/schemas/", $f))),)*
                _ => None,
            }
        }
        /// Every (version, kind) with a schema.
        pub const SCHEMAS: &[(&str, &str)] = &[$(($v, $k)),*];
    };
}

schemas! {
    "0.1", "manifest", "manifest.schema.json";
    "0.1", "epoch", "epoch.schema.json";
    "0.1", "craft", "craft.schema.json";
    "0.1", "receipt", "receipt.schema.json";
    "0.1", "eval_report", "eval_report.schema.json";
    "0.2", "manifest", "v0.2/manifest.schema.json";
    "0.2", "epoch", "v0.2/epoch.schema.json";
    "0.2", "craft", "v0.2/craft.schema.json";
    "0.2", "receipt", "v0.2/receipt.schema.json";
    "0.2", "eval_report", "v0.2/eval_report.schema.json";
    "0.2", "base", "v0.2/base.schema.json";
    "0.3", "manifest", "v0.3/manifest.schema.json";
    "0.3", "epoch", "v0.3/epoch.schema.json";
    "0.3", "craft", "v0.3/craft.schema.json";
    "0.3", "receipt", "v0.3/receipt.schema.json";
    "0.3", "eval_report", "v0.3/eval_report.schema.json";
    "0.3", "base", "v0.3/base.schema.json";
    "0.3", "egm", "v0.3/egm.schema.json";
    "0.3", "weights", "v0.3/weights.schema.json";
}

/// One way a document breaks the contract. `rule` is `schema` for a schema
/// error, else a v0.2 rule id.
#[derive(Clone, Debug, PartialEq)]
pub struct Issue {
    pub rule: String,
    pub path: String,
    pub message: String,
}

fn issue(rule: &str, path: &str, message: &str) -> Issue {
    Issue { rule: rule.into(), path: path.into(), message: message.into() }
}

/// (kind, version) of a document, if this reader speaks that version.
pub fn version_of(doc: &Value, allow_draft: bool) -> Result<(String, String), String> {
    let s = doc.get("schema").and_then(|s| s.str()).unwrap_or("");
    let rest = s.strip_prefix("soma.").filter(|r| r.contains('/')).ok_or_else(|| format!("missing or malformed schema field: {s:?}"))?;
    let (kind, ver) = rest.split_once('/').unwrap_or((rest, ""));
    if !VERSIONS.contains(&ver) {
        return Err(format!("unsupported contract version {ver} (this reader speaks {})", VERSIONS.join(", ")));
    }
    if DRAFT_VERSIONS.contains(&ver) && !allow_draft {
        return Err(format!("unsupported contract version {ver}: it is a draft, read only with allow_draft"));
    }
    let kinds: &[&str] = match ver {
        "0.1" => &KINDS_01,
        "0.2" => &KINDS_02,
        _ => &KINDS_03,
    };
    if !kinds.contains(&kind) {
        return Err(format!("unknown document kind: {kind}"));
    }
    Ok((kind.to_string(), ver.to_string()))
}

/// The parsed schema of one version and kind.
pub fn schema(version: &str, kind: &str) -> Result<Value, String> {
    parse_json(schema_text(version, kind).ok_or_else(|| format!("no schema for {kind} {version}"))?)
}

/// Every way `doc` breaks the contract. Rules run only once the schema passes.
/// `Err` if the version or kind is not one this reader speaks, or a schema uses
/// a keyword this reader does not know.
pub fn check(doc: &Value, allow_draft: bool) -> Result<(String, Vec<Issue>), String> {
    let (kind, ver) = version_of(doc, allow_draft)?;
    let mut issues = Vec::new();
    validate_schema(&schema(&ver, &kind)?, doc, "", &mut issues)?;
    if issues.is_empty() && ver != "0.1" {
        issues = rules(doc, &kind);
    }
    Ok((kind, issues))
}

/// Validates and returns the kind, or one error naming every issue.
pub fn validate(doc: &Value, allow_draft: bool) -> Result<String, String> {
    let (kind, issues) = check(doc, allow_draft)?;
    if issues.is_empty() {
        return Ok(kind);
    }
    let msg: Vec<String> = issues.iter().take(8).map(|i| if i.rule == "schema" { format!("{}: {}", if i.path.is_empty() { "<root>" } else { &i.path }, i.message) } else { format!("[{}] {}: {}", i.rule, i.path, i.message) }).collect();
    Err(format!("invalid {kind}: {}", msg.join("; ")))
}

// ---------------------------------------------------------------- JSON Schema (2020-12 subset)

const ANNOTATIONS: [&str; 6] = ["$schema", "$id", "title", "description", "default", "format"];

fn json_eq(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Int(_) | Value::Float(_), Value::Int(_) | Value::Float(_)) => a.num() == b.num(),
        (Value::Arr(x), Value::Arr(y)) => x.len() == y.len() && x.iter().zip(y).all(|(p, q)| json_eq(p, q)),
        (Value::Obj(x), Value::Obj(y)) => x.len() == y.len() && x.iter().all(|(k, v)| b.get(k).is_some_and(|w| json_eq(v, w))),
        _ => a == b,
    }
}

fn is_type(v: &Value, t: &str) -> Result<bool, String> {
    Ok(match t {
        "object" => matches!(v, Value::Obj(_)),
        "array" => matches!(v, Value::Arr(_)),
        "string" => matches!(v, Value::Str(_)),
        "boolean" => matches!(v, Value::Bool(_)),
        "null" => matches!(v, Value::Null),
        "number" => matches!(v, Value::Int(_)) || matches!(v, Value::Float(f) if f.is_finite()),
        "integer" => match v {
            Value::Int(_) => true,
            // i64::MAX rounds up to 2^63 in f64; require strict `<` so 2^63 does not saturate.
            Value::Float(f) => f.is_finite() && *f >= i64::MIN as f64 && *f < i64::MAX as f64 && *f == (*f as i64) as f64,
            _ => false,
        },
        t => return Err(format!("schema: unknown type {t}")),
    })
}

fn join(path: &str, key: &str) -> String {
    if path.is_empty() { key.to_string() } else { format!("{path}/{key}") }
}

fn valid(schema: &Value, v: &Value) -> Result<bool, String> {
    let mut e = Vec::new();
    validate_schema(schema, v, "", &mut e)?;
    Ok(e.is_empty())
}

fn validate_schema(schema: &Value, v: &Value, path: &str, out: &mut Vec<Issue>) -> Result<(), String> {
    let Value::Obj(kw) = schema else {
        return match schema {
            Value::Bool(true) => Ok(()),
            Value::Bool(false) => {
                out.push(issue("schema", path, "no value is allowed here"));
                Ok(())
            }
            _ => Err("schema: a schema is an object or a boolean".into()),
        };
    };
    let num = |k: &str| -> Result<Option<f64>, String> { schema.get(k).map(|x| x.num().ok_or_else(|| format!("schema: {k} is not a number"))).transpose() };
    for (k, s) in kw {
        match k.as_str() {
            "type" => {
                let types: Vec<&str> = match s {
                    Value::Str(t) => alloc::vec![t.as_str()],
                    Value::Arr(a) => a.iter().filter_map(|t| t.str()).collect(),
                    _ => return Err("schema: bad type".into()),
                };
                let mut ok = false;
                for t in &types {
                    ok |= is_type(v, t)?;
                }
                if !ok {
                    out.push(issue("schema", path, &format!("is not of type {}", types.join(" or "))));
                }
            }
            "const" => {
                if !json_eq(s, v) {
                    out.push(issue("schema", path, "does not equal the constant"));
                }
            }
            "enum" => {
                if !s.arr().ok_or("schema: enum is not a list")?.iter().any(|x| json_eq(x, v)) {
                    out.push(issue("schema", path, "is not one of the allowed values"));
                }
            }
            "pattern" => {
                if let Value::Str(t) = v {
                    if !Pattern::new(s.str().ok_or("schema: pattern is not a string")?)?.search(t) {
                        out.push(issue("schema", path, &format!("does not match {}", s.str().unwrap_or(""))));
                    }
                }
            }
            "minimum" | "maximum" | "exclusiveMinimum" | "exclusiveMaximum" => {
                if let (Some(x), Some(lim)) = (if matches!(v, Value::Bool(_)) { None } else { v.num() }, num(k)?) {
                    if !x.is_finite() {
                        out.push(issue("schema", path, "is not a finite number"));
                    } else {
                        let bad = match k.as_str() {
                            "minimum" => x < lim,
                            "maximum" => x > lim,
                            "exclusiveMinimum" => x <= lim,
                            _ => x >= lim,
                        };
                        if bad {
                            out.push(issue("schema", path, &format!("breaks {k} {lim}")));
                        }
                    }
                }
            }
            "minItems" | "maxItems" => {
                if let (Value::Arr(a), Some(lim)) = (v, num(k)?) {
                    if (k == "minItems" && (a.len() as f64) < lim) || (k == "maxItems" && (a.len() as f64) > lim) {
                        out.push(issue("schema", path, &format!("breaks {k} {lim}")));
                    }
                }
            }
            "required" => {
                if let Value::Obj(_) = v {
                    for r in s.arr().ok_or("schema: required is not a list")? {
                        let r = r.str().ok_or("schema: required names a non-string")?;
                        if v.get(r).is_none() {
                            out.push(issue("schema", path, &format!("{r:?} is a required property")));
                        }
                    }
                }
            }
            "dependentRequired" => {
                if let Value::Obj(_) = v {
                    for (key, needs) in s.obj().ok_or("schema: dependentRequired is not an object")? {
                        if v.get(key).is_some() {
                            for r in needs.arr().ok_or("schema: dependentRequired entry is not a list")?.iter().filter_map(|r| r.str()) {
                                if v.get(r).is_none() {
                                    out.push(issue("schema", path, &format!("{r:?} is required when {key:?} is present")));
                                }
                            }
                        }
                    }
                }
            }
            "properties" => {
                if let Value::Obj(o) = v {
                    for (key, val) in o {
                        if let Some(sub) = s.get(key) {
                            validate_schema(sub, val, &join(path, key), out)?;
                        }
                    }
                }
            }
            "additionalProperties" => {
                if let Value::Obj(o) = v {
                    let props = schema.get("properties");
                    for (key, val) in o {
                        if props.and_then(|p| p.get(key)).is_none() {
                            match s {
                                Value::Bool(false) => out.push(issue("schema", path, &format!("additional property {key:?} is not allowed"))),
                                sub => validate_schema(sub, val, &join(path, key), out)?,
                            }
                        }
                    }
                }
            }
            "items" => {
                if let Value::Arr(a) = v {
                    for (i, x) in a.iter().enumerate() {
                        validate_schema(s, x, &join(path, &i.to_string()), out)?;
                    }
                }
            }
            "allOf" => {
                for sub in s.arr().ok_or("schema: allOf is not a list")? {
                    validate_schema(sub, v, path, out)?;
                }
            }
            "if" => {
                let branch = if valid(s, v)? { schema.get("then") } else { schema.get("else") };
                if let Some(b) = branch {
                    validate_schema(b, v, path, out)?;
                }
            }
            "not" => {
                if valid(s, v)? {
                    out.push(issue("schema", path, "matches a schema it must not match"));
                }
            }
            "then" | "else" => {}
            k if ANNOTATIONS.contains(&k) => {}
            k => return Err(format!("schema: keyword {k} is not supported by soma-core")),
        }
    }
    Ok(())
}

// ---------------------------------------------------------------- v0.2 rules

/// Substrings that mark a metric as speed, time or memory (B2), on the lowercased name.
pub const SPEED_MARKERS: [&str; 13] = ["tok_s", "tok/s", "tokens_per_s", "per_second", "per_sec", "latency", "wall", "throughput", "duration", "seconds", "memory", "rss", "ttft"];

pub fn speed_metric(name: &str) -> bool {
    let n = name.to_lowercase();
    SPEED_MARKERS.iter().any(|m| n.contains(m))
}

/// P(X >= wins) for X ~ Binomial(wins + losses, 1/2), computed exactly as the
/// Python side does (terms scaled so the middle one is 1, summed in order).
/// Largest paired-task count the exact sign test is evaluated for. Larger
/// inputs yield NaN and the paired-pvalue rule rejects them, bounding work and
/// memory for untrusted receipts.
pub const MAX_SIGN_TEST_N: u64 = 1_000_000;

pub fn sign_test_p(wins: u64, losses: u64) -> f64 {
    let Some(n) = wins.checked_add(losses) else { return f64::NAN };
    if n > MAX_SIGN_TEST_N {
        return f64::NAN;
    }
    let n = n as usize;
    if n == 0 {
        return 1.0;
    }
    let m = n / 2;
    let mut t = alloc::vec![0.0f64; n + 1];
    t[m] = 1.0;
    for k in m..n {
        t[k + 1] = t[k] * (n - k) as f64 / (k + 1) as f64;
    }
    for k in (1..=m).rev() {
        t[k - 1] = t[k] * k as f64 / (n - k + 1) as f64;
    }
    let (mut total, mut tail) = (0.0, 0.0);
    for (k, x) in t.iter().enumerate() {
        total += x;
        if k as u64 >= wins {
            tail += x;
        }
    }
    tail / total
}

/// `tol == max(k * sqrt(p (1 - p) / n), 1 / n)`, compared squared (no square root in `core`).
pub fn tolerance_ok(tol: f64, p: f64, n: u64, k: f64) -> bool {
    if n == 0 || !tol.is_finite() || !p.is_finite() || !k.is_finite() {
        return false;
    }
    if tol < 0.0 || k < 0.0 || !(0.0..=1.0).contains(&p) {
        return false;
    }
    let nf = n as f64;
    let kk = k * k;
    if !kk.is_finite() {
        return false;
    }
    let want = (kk * p * (1.0 - p) / nf).max(1.0 / (nf * nf));
    if !want.is_finite() || want <= 0.0 {
        return false;
    }
    let tol2 = tol * tol;
    if !tol2.is_finite() {
        return false;
    }
    (tol2 - want).abs() <= 1e-9 * want
}

fn s<'v>(v: &'v Value, keys: &[&str]) -> &'v str {
    v.at(keys).and_then(|x| x.str()).unwrap_or("")
}

fn arr<'v>(v: &'v Value, keys: &[&str]) -> &'v [Value] {
    v.at(keys).and_then(|x| x.arr()).unwrap_or(&[])
}

fn n(v: &Value, keys: &[&str]) -> f64 {
    v.at(keys).and_then(|x| x.num()).unwrap_or(0.0)
}

fn int_at(v: &Value, keys: &[&str]) -> Option<i128> {
    match v.at(keys) {
        Some(Value::Int(i)) => Some(*i as i128),
        Some(Value::Float(f)) if f.is_finite() && *f >= i64::MIN as f64 && *f < i64::MAX as f64 && *f == (*f as i64) as f64 => Some(*f as i128),
        _ => None,
    }
}

fn uint_at(v: &Value, keys: &[&str]) -> Option<u64> {
    match v.at(keys) {
        Some(Value::Int(i)) if *i >= 0 => Some(*i as u64),
        Some(Value::Float(f)) if f.is_finite() && *f >= 0.0 && *f < u64::MAX as f64 && *f == (*f as u64) as f64 => Some(*f as u64),
        _ => None,
    }
}

fn rules(d: &Value, kind: &str) -> Vec<Issue> {
    let mut out = Vec::new();
    match kind {
        "craft" => craft_rules(d, &mut out),
        "base" => {
            if d.get("parent").is_some() && s(d, &["parent", "hash"]) == s(d, &["hash"]) {
                out.push(issue("base-parent", "parent/hash", "a base is not its own parent"));
            }
            let mut seen = BTreeSet::new();
            if arr(d, &["absorbed"]).iter().any(|a| !seen.insert(s(a, &["hash"]))) {
                out.push(issue("absorbed-unique", "absorbed", "a craft is absorbed at most once"));
            }
        }
        "epoch" => {
            if let Some(p) = d.at(&["spine", "path"]).and_then(|p| p.str()) {
                if bad_relative_path(p) {
                    out.push(issue("spine-path", "spine/path", "must be a relative path inside the bundle"));
                }
            }
            for key in ["crafts", "handbooks"] {
                for (i, item) in arr(d, &[key]).iter().enumerate() {
                    if let Some(p) = item.get("path").and_then(|p| p.str()) {
                        if bad_relative_path(p) {
                            out.push(issue("spine-path", &format!("{key}/{i}/path"), "must be a relative path inside the bundle"));
                        }
                    }
                }
            }
            for (i, r) in arr(d, &["receipts"]).iter().enumerate() {
                if let Some(p) = r.get("path").and_then(|p| p.str()) {
                    if bad_relative_path(p) {
                        out.push(issue("spine-path", &format!("receipts/{i}/path"), "must be a relative path inside the bundle"));
                    }
                }
            }
            let listed: BTreeSet<&str> = arr(d, &["receipts"]).iter().map(|r| s(r, &["hash"])).collect();
            for (i, c) in arr(d, &["crafts"]).iter().enumerate() {
                if let Some(r) = c.get("receipt").and_then(|r| r.str()) {
                    if !listed.contains(r) {
                        out.push(issue("epoch-receipt-listed", &format!("crafts/{i}/receipt"), "the receipt is not listed under receipts"));
                    }
                }
            }
        }
        "eval_report" => {
            metrics(d.get("metrics"), "metrics", &mut out);
            shard(d, &mut out);
        }
        "receipt" => receipt_rules(d, &mut out),
        "egm" => egm_rules(d, &mut out),
        "weights" => weights_rules(d, &mut out),
        _ => {}
    }
    out
}

/// True unless `p` is a relative path of plain parts (rule spine-path).
pub fn bad_relative_path(p: &str) -> bool {
    p.starts_with('/') || p.contains('\\') || p.split('/').any(|part| part.is_empty() || part == "." || part == "..")
}

/// Rule egm-ports (0.3 draft): the graph is closed over its own node types and names each tensor once.
fn egm_rules(d: &Value, out: &mut Vec<Issue>) {
    let nodes: BTreeSet<&str> = arr(d, &["nodes"]).iter().map(|n| s(n, &["type"])).collect();
    let node_count = arr(d, &["nodes"]).len();
    if nodes.len() != node_count {
        out.push(issue("egm-ports", "nodes", "a node type is declared twice"));
    }
    let factors = arr(d, &["factors"]);
    let types: BTreeSet<&str> = factors.iter().map(|f| s(f, &["type"])).collect();
    if types.len() != factors.len() {
        out.push(issue("egm-ports", "factors", "a factor type is declared twice"));
    }
    let mut tensors: BTreeSet<&str> = BTreeSet::new();
    for (i, f) in factors.iter().enumerate() {
        for (j, port) in arr(f, &["ports"]).iter().enumerate() {
            let at = format!("factors/{i}/ports/{j}");
            if !nodes.contains(s(port, &["node"])) {
                out.push(issue("egm-ports", &at, "the port's node is not a declared node type"));
            }
            let (w, b) = (port.get("weight").and_then(|x| x.str()), port.get("bias").and_then(|x| x.str()));
            if j == 0 && (w.is_some() || b.is_some()) {
                out.push(issue("egm-ports", &at, "the first port is the source and reads no tensor"));
            }
            if j > 0 && w.is_none() {
                out.push(issue("egm-ports", &at, "every port after the first names a weight"));
            }
            for (k, t) in [("weight", w), ("bias", b)] {
                if let Some(t) = t {
                    if !tensors.insert(t) {
                        out.push(issue("egm-ports", &format!("{at}/{k}"), "the tensor is named twice"));
                    }
                }
            }
        }
    }
}

/// Rules weights-unique and weights-ranges (0.3 draft).
fn weights_rules(d: &Value, out: &mut Vec<Issue>) {
    let ts = arr(d, &["tensors"]);
    let mut names = BTreeSet::new();
    if ts.iter().any(|t| !names.insert(s(t, &["name"]))) {
        out.push(issue("weights-unique", "tensors", "a tensor name appears twice"));
    }
    // (shard, start, stop, index), sorted: a tensor overlaps if it starts before the furthest end so far in its shard.
    let mut rows: Vec<(&str, i128, i128, usize)> = ts
        .iter()
        .enumerate()
        .map(|(i, t)| {
            let start = int_at(t, &["offset"]).unwrap_or(0);
            let stop = start.saturating_add(int_at(t, &["size"]).unwrap_or(0));
            (s(t, &["shard"]), start, stop, i)
        })
        .collect();
    rows.sort_by(|a, b| a.0.cmp(b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)).then(a.3.cmp(&b.3)));
    let mut bad: Vec<usize> = Vec::new();
    let (mut shard, mut end) = ("", 0i128);
    for (sh, start, stop, i) in rows {
        if sh != shard {
            (shard, end) = (sh, 0);
        }
        if start < end {
            bad.push(i);
        }
        end = if stop > end { stop } else { end };
    }
    bad.sort();
    for i in bad {
        out.push(issue("weights-ranges", &format!("tensors/{i}"), "overlaps another tensor in the same shard"));
    }
}

fn metrics(m: Option<&Value>, path: &str, out: &mut Vec<Issue>) {
    let mut names: Vec<&str> = m.and_then(|m| m.obj()).unwrap_or(&[]).iter().map(|(k, _)| k.as_str()).collect();
    names.sort_by(|a, b| a.encode_utf16().cmp(b.encode_utf16()));
    for k in names.into_iter().filter(|k| speed_metric(k)) {
        out.push(issue("no-speed-metric", &format!("{path}/{k}"), "speed, time and memory go under ext, not metrics"));
    }
}

fn shard(d: &Value, out: &mut Vec<Issue>) {
    if let Some(sh) = d.at(&["suite", "shard"]) {
        if let (Some(index), Some(count)) = (int_at(sh, &["index"]), int_at(sh, &["count"])) {
            if index >= count {
                out.push(issue("shard-range", "suite/shard", "index must be below count"));
            }
        } else if n(sh, &["index"]) >= n(sh, &["count"]) {
            out.push(issue("shard-range", "suite/shard", "index must be below count"));
        }
    }
}

/// The projections a `lora` craft may target (rule lora-targets), as the last `.` part of a module name.
pub const LORA_TARGETS: [&str; 7] = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"];

fn craft_rules(d: &Value, out: &mut Vec<Issue>) {
    for (i, m) in arr(d, &["adapter", "target_modules"]).iter().enumerate() {
        let m = m.str().unwrap_or("");
        if !LORA_TARGETS.contains(&m.rsplit('.').next().unwrap_or("")) {
            out.push(issue("lora-targets", &format!("adapter/target_modules/{i}"), &format!("{m:?} is not one of the seven projections")));
        }
    }
    let files = arr(d, &["files"]);
    let mut file_map: BTreeMap<&str, &Value> = BTreeMap::new();
    let mut duplicated = false;
    for f in files {
        if file_map.insert(s(f, &["path"]), f).is_some() {
            duplicated = true;
        }
    }
    if duplicated {
        out.push(issue("files-unique", "files", "a file path appears twice"));
    }
    let file = |p: &str| file_map.get(p).copied();
    if let Some(organ) = d.get("organ") {
        if s(d, &["kind"]) != "organ" {
            out.push(issue("organ-kind", "organ", "only kind = 'organ' crafts have an [organ] table"));
        }
        let w = s(organ, &["weights"]);
        // File name ending by [organ].format (0.2 knows only gguf).
        let ext = if s(organ, &["format"]) == "egm-safetensors" { ".egm.safetensors" } else { ".gguf" };
        let ok = file(w).is_some_and(|f| f.get("role").and_then(|r| r.str()).unwrap_or("weights") == "weights") && w.ends_with(ext);
        if !ok {
            out.push(issue("organ-weights", "organ/weights", &format!("{w:?} must be a {ext} file listed in files with role weights")));
        }
    }
    let mut seen: BTreeSet<&str> = BTreeSet::new();
    seen.insert(s(d, &["base", "hash"]));
    for (i, c) in arr(d, &["compatible"]).iter().enumerate() {
        let h = s(c, &["hash"]);
        if !seen.insert(h) {
            out.push(issue("compatible-distinct", &format!("compatible/{i}"), "repeats base.hash or another compatible base"));
        }
    }
    if let Some(tv) = d.at(&["router", "trigger_vec"]).and_then(|x| x.str()) {
        if file(tv).is_none() {
            out.push(issue("trigger-in-files", "router/trigger_vec", &format!("{tv:?} is not listed in files")));
        }
    }
    let method = s(d, &["provenance", "method"]);
    if method == "rebase" {
        match d.at(&["provenance", "rebased_from"]) {
            None => out.push(issue("rebase-source", "provenance", "method rebase needs rebased_from")),
            Some(rf) if s(rf, &["base"]) == s(d, &["base", "hash"]) => out.push(issue("rebase-source", "provenance/rebased_from/base", "a rebase moves to a different base")),
            Some(_) => {}
        }
    }
    if method == "merge" && arr(d, &["provenance", "parents"]).len() < 2 {
        out.push(issue("merge-parents", "provenance/parents", "a merge lists two or more parents"));
    }
}

fn receipt_rules(d: &Value, out: &mut Vec<Issue>) {
    shard(d, out);
    let res = d.get("results").cloned().unwrap_or(Value::Null);
    metrics(res.get("baseline"), "results/baseline", out);
    metrics(res.get("candidate"), "results/candidate", out);
    let passed = d.at(&["gate", "passed"]).and_then(|p| p.bool()).unwrap_or(false);
    let min_delta = n(d, &["gate", "policy", "min_delta"]);
    let max_regression = n(d, &["gate", "policy", "max_regression"]);
    if !min_delta.is_finite() || min_delta < 0.0 {
        out.push(issue("gate-consistent", "gate/policy/min_delta", "min_delta must be a finite non-negative number"));
    }
    if !max_regression.is_finite() || max_regression < 0.0 {
        out.push(issue("gate-consistent", "gate/policy/max_regression", "max_regression must be a finite non-negative number"));
    }
    let ok = crate::gate::evaluate_gate(res.get("baseline").unwrap_or(&Value::Null), res.get("candidate").unwrap_or(&Value::Null), s(&res, &["primary_metric"]), min_delta, max_regression).0;
    if passed && !ok {
        out.push(issue("gate-consistent", "gate/passed", "the gate says passed but its own numbers do not satisfy its policy"));
    }
    if let Some(pt) = d.at(&["gate", "paired"]) {
        let counts = (uint_at(pt, &["wins"]), uint_at(pt, &["losses"]), uint_at(pt, &["ties"]));
        let p = n(pt, &["p_value"]);
        if let (Some(w), Some(l), Some(t)) = counts {
            let wl = w.checked_add(l);
            let supported = wl.is_some_and(|n| n <= MAX_SIGN_TEST_N);
            if !supported || !p.is_finite() {
                out.push(issue("paired-pvalue", "gate/paired/p_value", "paired counts or p_value are outside the supported range"));
            } else {
                let wl = wl.unwrap_or(0);
                let pv = sign_test_p(w, l);
                if !pv.is_finite() || (pv - p).abs() > 1e-9 {
                    out.push(issue("paired-pvalue", "gate/paired/p_value", "does not match the exact sign test on wins and losses"));
                } else if passed && p > n(pt, &["alpha"]) {
                    out.push(issue("paired-gate", "gate/passed", "the gate says passed but the paired test is above alpha"));
                }
                if let Some(tasks) = d.at(&["suite", "tasks"]).and_then(|x| x.num()) {
                    let total = wl.checked_add(t);
                    if total.is_none() || total.is_some_and(|total| total as f64 > tasks) {
                        out.push(issue("paired-count", "gate/paired", "more paired tasks than the suite has"));
                    }
                }
            }
        } else {
            out.push(issue("paired-pvalue", "gate/paired/p_value", "paired counts or p_value are outside the supported range"));
        }
    }
    if let Some(hub) = d.at(&["attestation", "hub"]) {
        if s(d, &["attestation", "level"]) != "hub" {
            out.push(issue("hub-level", "attestation/hub", "only level = 'hub' receipts carry a hub attestation"));
        }
        if s(hub, &["role"]) == "hidden" && s(d, &["suite", "visibility"]) != "hidden" {
            out.push(issue("hub-hidden", "attestation/hub/role", "a hidden-role receipt is for a hidden suite"));
        }
        let k = hub.get("k").and_then(|k| k.num()).unwrap_or(2.0);
        for (i, r) in arr(hub, &["reproduced"]).iter().enumerate() {
            let (tol, measured, claimed) = (n(r, &["tolerance"]), n(r, &["measured"]), n(r, &["claimed"]));
            let agrees = r.get("agrees").and_then(|a| a.bool()).unwrap_or(false);
            let n_count = uint_at(r, &["n"]).unwrap_or(0);
            if !tolerance_ok(tol, measured, n_count, k) {
                out.push(issue("reproduce-tolerance", &format!("attestation/hub/reproduced/{i}/tolerance"), "is not max(k*sqrt(p(1-p)/n), 1/n)"));
            } else if agrees != ((claimed - measured).abs() <= tol + 1e-12) {
                out.push(issue("reproduce-tolerance", &format!("attestation/hub/reproduced/{i}/agrees"), "contradicts claimed, measured and tolerance"));
            }
            if !agrees && passed {
                out.push(issue("reproduce-gate", "gate/passed", "an author claim did not reproduce, so the gate cannot pass"));
            }
        }
    }
}
