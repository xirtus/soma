// SPDX-License-Identifier: Apache-2.0
//! Making a new epoch: stage a craft, propose the epoch that would hold it,
//! and promote, which commits the epoch and flips the manifest to it only when
//! every craft that is new has a passing receipt for its exact hash on the
//! exact base. The same steps, files and epoch hashes as the Python harness's
//! `Bundle.stage_craft`, `propose` and `promote` (tests/data/promote_cases.json
//! holds scenarios the harness ran).
//!
//! Epoch files are written once and never changed. Nothing live changes until
//! the final flip, which replaces manifest.toml atomically under the bundle's
//! writer lock.

use crate::bundle::{content_hash, epoch_path, is_hash, load, safe, tree_hash, verify_craft, Fs};
use crate::epoch::{flip, is_time, number, FsMut};
use crate::gate::{check_receipt, check_receipt_matches, run_gate, Run, Terms, Verifier};
use crate::value::Value;
use alloc::collections::{BTreeMap, BTreeSet};
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

fn text<'v>(v: &'v Value, keys: &[&str]) -> &'v str {
    v.at(keys).and_then(|x| x.str()).unwrap_or("")
}

fn items<'v>(doc: &'v Value, key: &str) -> &'v [Value] {
    doc.get(key).and_then(|v| v.arr()).unwrap_or(&[])
}

fn py_list(names: &[&str]) -> String {
    let mut out = String::from("[");
    for (i, name) in names.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        out.push('\'');
        out.push_str(name);
        out.push('\'');
    }
    out.push(']');
    out
}

/// The live epoch's document, checked against the manifest's hash (its crafts
/// are not hashed: see `bundle::open` for that).
pub fn active(fs: &dyn Fs) -> Result<Value, String> {
    let m = load(fs, "manifest.toml", "manifest")?;
    let n = m.get("active_epoch").and_then(|v| v.int()).filter(|n| *n >= 0).ok_or("manifest.toml: active_epoch is missing")? as u64;
    let doc = crate::bundle::epoch(fs, n)?;
    if content_hash(&doc)? != text(&m, &["active_epoch_hash"]) {
        return Err(format!("epoch {n} does not match the hash in manifest.toml"));
    }
    Ok(doc)
}

fn next_epoch(fs: &dyn Fs) -> Result<u64, String> {
    fs.files("epochs")?
        .iter()
        .filter(|p| !p.contains('/'))
        .filter_map(|p| number(p))
        .max()
        .and_then(|n| n.checked_add(1))
        .ok_or_else(|| "no epochs".into())
}

fn is_name(s: &str) -> bool {
    let b = s.as_bytes();
    !b.is_empty() && b.len() <= 64 && (b[0].is_ascii_lowercase() || b[0].is_ascii_digit()) && b.iter().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || matches!(c, b'.' | b'_' | b'-'))
}

/// `1.2.3` or `1.2.3-rc.1`.
fn is_version(s: &str) -> bool {
    let (core, pre) = match s.split_once('-') {
        Some((c, p)) => (c, Some(p)),
        None => (s, None),
    };
    let parts: Vec<&str> = core.split('.').collect();
    parts.len() == 3 && parts.iter().all(|p| !p.is_empty() && p.bytes().all(|c| c.is_ascii_digit())) && pre.is_none_or(|p| !p.is_empty() && p.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'.' || c == b'-'))
}

fn check_refs(doc: &Value, key: &str) -> Result<(), String> {
    let mut seen: BTreeSet<&str> = BTreeSet::new();
    for r in items(doc, key) {
        let name = text(r, &["name"]);
        if !is_name(name) {
            return Err(format!("invalid epoch: {key}: {name:?} is not a name"));
        }
        if !seen.insert(name) {
            return Err(format!("invalid epoch: {key}: {name:?} is listed twice"));
        }
        if !is_version(text(r, &["version"])) {
            return Err(format!("invalid epoch: {key}: {name}: {:?} is not a version", text(r, &["version"])));
        }
        if !is_hash(text(r, &["hash"])) {
            return Err(format!("invalid epoch: {key}: {name}: hash"));
        }
        if r.get("receipt").is_some_and(|h| !h.str().is_some_and(is_hash)) {
            return Err(format!("invalid epoch: {key}: {name}: receipt"));
        }
        if r.get("mount").is_some_and(|m| !matches!(m.str(), Some("always" | "on_demand"))) {
            return Err(format!("invalid epoch: {key}: {name}: mount"));
        }
        if r.get("path").is_some_and(|p| !p.str().is_some_and(safe)) {
            return Err(format!("invalid epoch: {key}: {name}: path"));
        }
    }
    Ok(())
}

/// Checks the fields of a `soma.epoch/0.1` or `/0.2` this crate writes.
pub fn check_epoch(doc: &Value) -> Result<(), String> {
    let schema = text(doc, &["schema"]);
    if schema != "soma.epoch/0.1" && schema != "soma.epoch/0.2" {
        return Err("invalid epoch: schema".into());
    }
    crate::contract::validate(doc, false).map_err(|e| format!("invalid epoch: {e}"))?;
    if doc.get("epoch").and_then(|v| v.int()).is_none_or(|n| n < 0) {
        return Err("invalid epoch: epoch".into());
    }
    if doc.get("parent").is_some() && (doc.get("parent").and_then(|v| v.int()).is_none_or(|n| n < 0) || !is_hash(text(doc, &["parent_hash"]))) {
        return Err("invalid epoch: parent".into());
    }
    if !is_time(text(doc, &["created_at"])) {
        return Err("invalid epoch: created_at".into());
    }
    if text(doc, &["spine", "model_id"]).is_empty() || !is_hash(text(doc, &["spine", "hash"])) {
        return Err("invalid epoch: spine".into());
    }
    check_refs(doc, "crafts")?;
    check_refs(doc, "handbooks")?;
    if doc.get("scores").is_some_and(|s| !s.obj().is_some_and(|o| o.iter().all(|(_, v)| v.num().is_some_and(|x| x.is_finite())))) {
        return Err("invalid epoch: scores".into());
    }
    Ok(())
}

// ------------------------------------------------------------------ staging

/// Where a craft is staged.
pub fn staged_dir(name: &str, version: &str) -> String {
    format!("staging/{name}@{version}.craft")
}

/// Copies the craft in `src_dir` of `src` (`"."` for a store rooted at the
/// craft) into the bundle's `staging/` and verifies it against the live base.
/// Nothing live changes. Returns its craft.toml and where it was staged.
/// Each file is read whole, so a craft's largest file must fit in memory.
pub fn stage_craft(fs: &dyn FsMut, src: &dyn Fs, src_dir: &str) -> Result<(Value, String), String> {
    let base = active(fs)?;
    let base_hash = text(&base, &["spine", "hash"]);
    let hash = content_hash(&load(src, &format!("{src_dir}/craft.toml"), "craft")?)?;
    let doc = verify_craft(src, src_dir, &hash, base_hash)?;
    let (name, version) = (text(&doc, &["name"]), text(&doc, &["version"]));
    if !is_name(name) || !is_version(version) {
        return Err(format!("{src_dir}/craft.toml: name or version is not valid"));
    }
    let dst = staged_dir(name, version);
    fs.remove_dir(&dst)?;
    let declared: BTreeSet<&str> = doc.get("files").and_then(|f| f.arr()).unwrap_or(&[]).iter().filter_map(|f| f.get("path").and_then(|p| p.str())).collect();
    for p in src.files(src_dir)? {
        let allowed = p == "craft.toml"
            || declared.contains(p.as_str())
            || p.strip_prefix("receipts/")
                .is_some_and(|rest| !rest.is_empty() && !rest.contains('/') && !rest.starts_with('.') && rest.ends_with(".json"));
        if !allowed {
            continue;
        }
        fs.create(&format!("{dst}/{p}"), &src.read(&format!("{src_dir}/{p}"))?)?;
    }
    verify_craft(fs, &dst, &hash, base_hash)?;
    Ok((doc, dst))
}

/// Deletes a staged craft.
pub fn discard_staged(fs: &dyn FsMut, staged: &str) -> Result<(), String> {
    match staged.strip_prefix("staging/") {
        Some(name) if !name.is_empty() && !name.contains('/') && safe(staged) => fs.remove_dir(staged),
        _ => Err("not a staging path".into()),
    }
}

// ----------------------------------------------------------------- proposing

/// What a candidate epoch changes. Adding a craft or handbook replaces any of
/// the same name.
#[derive(Clone, Debug, Default)]
pub struct Change<'a> {
    /// Epoch references: `{name, version, hash, mount}`.
    pub add_crafts: &'a [Value],
    pub remove_crafts: &'a [&'a str],
    /// Epoch references: `{name, version, hash, path}` (see `handbook::handbook_ref`).
    pub add_handbooks: &'a [Value],
    pub remove_handbooks: &'a [&'a str],
    pub reason: &'a str,
}

/// Builds a candidate epoch from the live one. Writes nothing. `now` is an
/// RFC 3339 UTC time.
pub fn propose(fs: &dyn Fs, change: &Change<'_>, now: &str) -> Result<Value, String> {
    let cur = active(fs)?;
    let cur_v02 = cur.get("schema").and_then(|s| s.str()) == Some("soma.epoch/0.2");
    let cur_has_compat = cur.at(&["spine", "family"]).is_some()
        || items(&cur, "crafts").iter().any(|r| r.get("receipt").is_some());
    let has_v02 = cur_v02 || cur_has_compat || change.add_crafts.iter().any(|r| r.get("receipt").is_some());
    let schema = if has_v02 { "soma.epoch/0.2" } else { "soma.epoch/0.1" };
    let mut cand = alloc::vec![
        ("schema".to_string(), Value::Str(schema.into())),
        ("epoch".into(), Value::Int(next_epoch(fs)? as i64)),
        ("parent".into(), cur.get("epoch").cloned().ok_or("epoch")?),
        ("parent_hash".into(), Value::Str(content_hash(&cur)?)),
        ("created_at".into(), Value::Str(now.into())),
        ("spine".into(), cur.get("spine").cloned().ok_or("spine")?),
    ];
    if !change.reason.is_empty() {
        cand.push(("reason".into(), Value::Str(change.reason.into())));
    }
    if let Some(w) = cur.get("world_model") {
        cand.push(("world_model".into(), w.clone()));
    }
    if cur_v02 || cur_has_compat {
        if let Some(r) = cur.get("receipts") {
            cand.push(("receipts".into(), r.clone()));
        }
    }
    let mut added_compat_receipts: Vec<Value> = Vec::new();
    for (key, add, remove) in [("crafts", change.add_crafts, change.remove_crafts), ("handbooks", change.add_handbooks, change.remove_handbooks)] {
        let gone = |name: &str| remove.contains(&name) || add.iter().any(|r| text(r, &["name"]) == name);
        let mut refs: Vec<Value> = items(&cur, key).iter().filter(|r| !gone(text(r, &["name"]))).cloned().collect();
        refs.extend(add.iter().cloned());
        if key == "crafts" {
            let known: BTreeSet<&str> = cand.iter().filter(|(k, _)| k.as_str() == "receipts").flat_map(|(_, v)| v.arr().unwrap_or(&[])).map(|r| text(r, &["hash"])).collect();
            let mut seen = BTreeSet::new();
            for r in &refs {
                if let Some(h) = r.get("receipt").and_then(|h| h.str()) {
                    if !known.contains(h) && seen.insert(h) {
                        added_compat_receipts.push(Value::Obj(alloc::vec![("hash".to_string(), Value::Str(h.into()))]));
                    }
                }
            }
        }
        if !refs.is_empty() {
            refs.sort_by(|a, b| text(a, &["name"]).cmp(text(b, &["name"])));
            cand.push((key.into(), Value::Arr(refs)));
        }
    }
    if !added_compat_receipts.is_empty() {
        if let Some((_, v)) = cand.iter_mut().find(|(k, _)| k.as_str() == "receipts") {
            let mut all = v.arr().unwrap_or(&[]).to_vec();
            all.extend(added_compat_receipts);
            *v = Value::Arr(all);
        } else {
            cand.push(("receipts".into(), Value::Arr(added_compat_receipts)));
        }
    }
    let cand = Value::Obj(cand);
    check_epoch(&cand)?;
    Ok(cand)
}

// ----------------------------------------------------------------- promoting

/// What comes with a candidate epoch.
#[derive(Clone, Debug)]
pub struct Promotion<'a> {
    /// Receipts that justify it; each is written beside the craft it is about.
    pub receipts: &'a [Value],
    /// Staged craft folders (from [`stage_craft`]) to move into `crafts/`.
    pub staged: &'a [&'a str],
    /// Refuse a new craft without a passing receipt. Only a bootstrap or a
    /// test turns this off.
    pub require_receipt: bool,
    /// The candidate's scores, a flat map of metric to number.
    pub scores: Option<&'a Value>,
}

impl Default for Promotion<'_> {
    fn default() -> Self {
        Promotion { receipts: &[], staged: &[], require_receipt: true, scores: None }
    }
}

fn craft_dir(r: &Value) -> String {
    match r.get("path").and_then(|p| p.str()) {
        Some(p) => p.into(),
        None => format!("crafts/{}.craft", text(r, &["name"])),
    }
}

/// Commits a candidate epoch and flips the manifest to it. Every craft that is
/// new relative to the live epoch needs a passing receipt for its exact hash
/// on the exact base hash, unless `require_receipt` is off. Returns the epoch
/// as written.
pub fn promote(fs: &dyn FsMut, candidate: &Value, with: &Promotion<'_>, now: &str) -> Result<Value, String> {
    if !is_time(now) {
        return Err(format!("{now}: not an RFC 3339 UTC time like 2026-12-05T19:00:00Z"));
    }
    let mut out = None;
    fs.locked(&mut || {
        out = Some(promote_locked(fs, candidate, with, now)?);
        Ok(())
    })?;
    out.ok_or_else(|| "nothing was written".into())
}

fn promote_locked(fs: &dyn FsMut, candidate: &Value, with: &Promotion<'_>, now: &str) -> Result<Value, String> {
    let cur = active(fs)?;
    let mut cand = candidate.clone();
    if cand.get("parent") != cur.get("epoch") || cand.get("parent").is_none() || text(&cand, &["parent_hash"]) != content_hash(&cur)? {
        return Err("candidate is stale: the active epoch changed since it was proposed".into());
    }
    let base_hash = text(&cand, &["spine", "hash"]).to_string();
    if base_hash != text(&cur, &["spine", "hash"]) && with.require_receipt {
        return Err("changing the base model needs require_receipt=False (not gated in v0.1)".into());
    }
    let old: Vec<&str> = items(&cur, "crafts").iter().map(|r| text(r, &["hash"])).collect();
    let cur_crafts: BTreeMap<&str, &Value> = items(&cur, "crafts").iter().map(|r| (text(r, &["name"]), r)).collect();
    let cand_crafts: BTreeMap<&str, &Value> = items(&cand, "crafts").iter().map(|r| (text(r, &["name"]), r)).collect();
    let cur_hb: BTreeMap<&str, &Value> = items(&cur, "handbooks").iter().map(|r| (text(r, &["name"]), r)).collect();
    let cand_hb: BTreeMap<&str, &Value> = items(&cand, "handbooks").iter().map(|r| (text(r, &["name"]), r)).collect();
    let removed_crafts: Vec<&str> = cur_crafts.keys().copied().filter(|n| !cand_crafts.contains_key(n)).collect();
    let handbook_removals: Vec<&str> = cur_hb.keys().copied().filter(|n| !cand_hb.contains_key(n)).collect();
    let handbook_replacements: Vec<&str> = cur_hb
        .iter()
        .filter(|(n, r)| cand_hb.get(*n).is_some_and(|c| text(c, &["version"]) != text(r, &["version"]) || text(c, &["hash"]) != text(r, &["hash"])))
        .map(|(n, _)| *n)
        .collect();
    let mount_escalations: Vec<&str> = cand_crafts
        .iter()
        .filter(|(n, c)| {
            cur_crafts.get(*n).is_some_and(|cur_ref| {
                text(cur_ref, &["hash"]) == text(c, &["hash"])
                    && cur_ref.get("mount").and_then(|m| m.str()).unwrap_or("on_demand") == "on_demand"
                    && c.get("mount").and_then(|m| m.str()).unwrap_or("on_demand") == "always"
            })
        })
        .map(|(n, _)| *n)
        .collect();

    // Validate every supplied receipt before any disk mutation. Only passing
    // receipts measured on this base may be written or listed.
    let mut passing: Vec<&str> = Vec::new();
    let mut valid_receipts: Vec<&Value> = Vec::new();
    for r in with.receipts {
        check_receipt(r)?;
        if text(r, &["subject", "kind"]) != "craft" {
            return Err("promotion receipt subject is not a craft".into());
        }
        if text(r, &["attestation", "level"]) == "hub" {
            crate::gate::verify_receipt_signature(r, None).map_err(|e| format!("promote: {e}"))?;
        }
        let passed_here = r.at(&["gate", "passed"]).and_then(|p| p.bool()) == Some(true) && text(r, &["base", "hash"]) == base_hash;
        if passed_here {
            check_receipt_matches(r, text(r, &["subject", "hash"]), &base_hash)?;
            passing.push(text(r, &["subject", "hash"]));
            valid_receipts.push(r);
        }
    }
    let receipt_matches = |r: &Value, c: &Value| {
        text(r, &["subject", "kind"]) == "craft"
            && text(r, &["subject", "hash"]) == text(c, &["hash"])
            && text(r, &["subject", "name"]) == text(c, &["name"])
            && text(r, &["subject", "version"]) == text(c, &["version"])
    };
    let has_passing_gate = valid_receipts.iter().any(|r| items(&cand, "crafts").iter().any(|c| receipt_matches(r, c)));
    if with.require_receipt && !has_passing_gate {
        if !removed_crafts.is_empty() {
            return Err(format!("removing crafts {} is ungated; pass a passing receipt or allow_ungated=True to permit", py_list(&removed_crafts)));
        }
        if !handbook_removals.is_empty() || !handbook_replacements.is_empty() {
            let names = if handbook_removals.is_empty() { &handbook_replacements } else { &handbook_removals };
            return Err(format!("handbook removals/replacements {} is ungated; pass a passing receipt or allow_ungated=True to permit", py_list(names)));
        }
        if !mount_escalations.is_empty() {
            return Err(format!("mount escalation to 'always' for {} is ungated; pass a passing receipt or allow_ungated=True to permit", py_list(&mount_escalations)));
        }
    }
    if with.require_receipt {
        for r in items(&cand, "crafts").iter().filter(|r| !old.contains(&text(r, &["hash"]))) {
            if !passing.contains(&text(r, &["hash"])) {
                return Err(format!("craft {} {} has no passing receipt on this base", text(r, &["name"]), text(r, &["version"])));
            }
            if !valid_receipts.iter().any(|x| receipt_matches(x, r)) {
                return Err(format!("receipt for {} {} has mismatched subject name/version/kind", text(r, &["name"]), text(r, &["version"])));
            }
        }
    }
    check_refs(&cand, "crafts")?;
    check_refs(&cand, "handbooks")?;
    let base_receipts: Vec<Value> = cand.get("receipts").and_then(|r| r.arr()).map(|a| a.to_vec()).unwrap_or_default();

    // Validate staged paths and read their craft hashes.
    let mut staged: Vec<(String, &str)> = Vec::new();
    for p in with.staged {
        let valid_staging = safe(p) && p.strip_prefix("staging/").is_some_and(|name| !name.is_empty() && !name.contains('/'));
        if !valid_staging {
            return Err("not a staging path".into());
        }
        staged.push((content_hash(&load(fs, &format!("{p}/craft.toml"), "craft")?)?, p));
    }

    // Validate every craft, receipt write, and handbook before mutating anything.
    let mut refs = Vec::new();
    let mut moves: Vec<(&str, String)> = Vec::new();
    let mut removes: Vec<&str> = Vec::new();
    let mut receipt_writes: Vec<(String, Vec<u8>)> = Vec::new();
    for r in items(&cand, "crafts") {
        let mut r = r.clone();
        let name = text(&r, &["name"]).to_string();
        let version = text(&r, &["version"]).to_string();
        let hash = text(&r, &["hash"]).to_string();
        let dir = craft_dir(&r);
        if !safe(&dir) {
            return Err(format!("craft {name}: {dir} is not a path inside the bundle"));
        }
        let from_opt = staged.iter().find(|(h, _)| *h == hash).map(|(_, p)| *p);
        let rel = format!("crafts/{name}@{version}.craft");
        let source_dir = if from_opt.is_some() { from_opt.unwrap_or("") } else { dir.as_str() };
        let (doc_d, built_for) = crate::bundle::verify_craft_files(fs, source_dir, &hash, false)?;
        let doc_path = format!("{source_dir}/craft.toml");
        if text(&doc_d, &["name"]) != name.as_str() {
            return Err(format!("{doc_path}: is not the craft {name}"));
        }
        if text(&doc_d, &["version"]) != version.as_str() {
            return Err(format!("{doc_path}: version does not match epoch reference {name} {version}"));
        }
        if built_for != base_hash {
            let receipt_hash = r
                .get("receipt")
                .and_then(|h| h.str())
                .filter(|h| is_hash(h))
                .ok_or_else(|| format!("{doc_path}: built for base {built_for}, not {base_hash}"))?;
            let compatible = doc_d
                .get("compatible")
                .and_then(|c| c.arr())
                .is_some_and(|a| a.iter().any(|c| c.get("hash").and_then(|h| h.str()) == Some(base_hash.as_str())));
            if !compatible {
                return Err(format!("{doc_path}: built for base {built_for}, not {base_hash}"));
            }
            if let Some(rcpt) = valid_receipts.iter().find(|x| content_hash(x).ok().as_deref() == Some(receipt_hash)) {
                if text(rcpt, &["subject", "hash"]) != hash.as_str() {
                    return Err(format!("{doc_path}: compatibility receipt is for a different craft"));
                }
            } else {
                let entry = base_receipts
                    .iter()
                    .find(|r| r.get("hash").and_then(|h| h.str()) == Some(receipt_hash))
                    .ok_or_else(|| format!("{doc_path}: compatibility receipt {receipt_hash} was not supplied"))?;
                let (rpath, rcpt) = if let Some(rpath) = entry.get("path").and_then(|p| p.str()) {
                    if !safe(rpath) {
                        return Err(format!("{doc_path}: compatibility receipt path is not inside the bundle"));
                    }
                    (rpath.to_string(), load(fs, rpath, "receipt")?)
                } else {
                    let folder = format!("{source_dir}/receipts");
                    let mut matched = None;
                    for name in fs.files(&folder).unwrap_or_default() {
                        if name.contains('/') || name.starts_with('.') || !name.ends_with(".json") {
                            continue;
                        }
                        let p = format!("{folder}/{name}");
                        if let Ok(d) = load(fs, &p, "receipt") {
                            if content_hash(&d).ok().as_deref() == Some(receipt_hash) {
                                matched = Some((p, d));
                                break;
                            }
                        }
                    }
                    matched.ok_or_else(|| format!("{doc_path}: compatibility receipt {receipt_hash} is not on disk"))?
                };
                if content_hash(&rcpt)? != receipt_hash {
                    return Err(format!("{rpath}: receipt hash does not match {receipt_hash}"));
                }
                check_receipt(&rcpt)?;
                if rcpt.at(&["subject", "kind"]).and_then(|k| k.str()) != Some("craft") {
                    return Err(format!("{rpath}: compatibility receipt is not for a craft"));
                }
                check_receipt_matches(&rcpt, &hash, &base_hash)?;
                if rcpt.at(&["gate", "passed"]).and_then(|p| p.bool()) != Some(true) {
                    return Err(format!("{rpath}: compatibility receipt did not pass its gate"));
                }
            }
        }
        let mut staged_source: Option<&str> = None;
        let final_dir = if let Some(from) = from_opt {
            if fs.exists(&rel) {
                if content_hash(&load(fs, &format!("{rel}/craft.toml"), "craft")?)? != hash {
                    return Err(format!("{rel} already exists with different contents; bump the version"));
                }
                crate::bundle::verify_craft_files(fs, &rel, &hash, false)?;
                removes.push(from);
            } else {
                moves.push((from, rel.clone()));
                staged_source = Some(from);
            }
            r.set("path", Value::Str(rel.clone()));
            rel
        } else {
            dir
        };
        let write_base = staged_source.unwrap_or(final_dir.as_str());
        for receipt in valid_receipts.iter().filter(|x| text(x, &["subject", "hash"]) == hash.as_str()) {
            let rpath = format!("{write_base}/receipts/{}-{}.json", text(receipt, &["attestation", "level"]), &content_hash(receipt)?[7..19]);
            if !receipt_writes.iter().any(|(p, _)| p == &rpath) {
                receipt_writes.push((rpath, receipt.pretty()?.into_bytes()));
            }
        }
        refs.push(r);
    }
    if !refs.is_empty() {
        cand.set("crafts", Value::Arr(refs));
    }
    for r in items(&cand, "handbooks") {
        let name = text(r, &["name"]);
        let dir = match r.get("path").and_then(|p| p.str()) {
            Some(p) => p.to_string(),
            None => format!("handbooks/{name}.handbook"),
        };
        if !safe(&dir) {
            return Err(format!("handbook {name}: {dir} is not a path inside the bundle"));
        }
        let got = tree_hash(fs, &dir)?;
        if got != text(r, &["hash"]) {
            return Err(format!("handbook {name} does not match its hash"));
        }
    }
    if !valid_receipts.is_empty() {
        let mut merged = base_receipts.clone();
        for r in &valid_receipts {
            let hash = content_hash(r)?;
            if merged.iter().any(|e| e.get("hash").and_then(|h| h.str()) == Some(hash.as_str())) {
                continue;
            }
            merged.push(Value::Obj(alloc::vec![
                ("hash".to_string(), Value::Str(hash)),
                ("suite".into(), Value::Str(format!("{}@{}", text(r, &["suite", "id"]), text(r, &["suite", "version"])))),
                ("level".into(), Value::Str(text(r, &["attestation", "level"]).into())),
            ]));
        }
        cand.set("receipts", Value::Arr(merged));
    }
    if let Some(s) = with.scores.filter(|s| s.obj().is_some_and(|o| !o.is_empty())) {
        cand.set("scores", s.clone());
    }
    let n = next_epoch(fs)?;
    cand.set("epoch", Value::Int(n as i64));
    check_epoch(&cand)?;
    let epoch_toml = crate::toml::write(&cand)?;
    let epoch_hash = content_hash(&cand)?;
    let m = load(fs, "manifest.toml", "manifest")?;
    let previous = cur.get("epoch").and_then(|v| v.int()).unwrap_or(0) as u64;

    // All fallible checks are done; now perform disk mutations, rolling back
    // staged renames if a later step fails.
    for (path, bytes) in &receipt_writes {
        if !fs.exists(path) {
            fs.create(path, bytes)?;
        }
    }
    let mut moved: Vec<(&str, String)> = Vec::new();
    for (from, to) in &moves {
        if let Err(e) = fs.rename(from, to) {
            for (done_from, done_to) in moved.iter().rev() {
                let _ = fs.rename(done_to.as_str(), done_from);
            }
            return Err(e);
        }
        moved.push((*from, to.clone()));
    }
    if let Err(e) = fs.create(&epoch_path(n), epoch_toml.as_bytes()) {
        for (from, to) in moved.iter().rev() {
            let _ = fs.rename(to.as_str(), from);
        }
        return Err(e);
    }
    if let Err(e) = flip(fs, text(&m, &["bundle"]), n, &epoch_hash, previous, now, "promote", text(&cand, &["reason"])) {
        for (from, to) in moved.iter().rev() {
            let _ = fs.rename(to.as_str(), from);
        }
        return Err(e);
    }
    for from in removes {
        fs.remove_dir(from)?;
    }
    Ok(cand)
}

// ------------------------------------------------- stage, gate, then promote

/// How to gate a craft before promoting it.
#[derive(Clone, Debug)]
pub struct Trial<'a> {
    pub baseline_endpoint: &'a str,
    pub model: &'a str,
    pub primary_metric: &'a str,
    pub min_delta: f64,
    pub max_regression: f64,
    pub verifier_id: &'a str,
    pub seed: i64,
    /// A saved baseline for the same base and suite.
    pub baseline_report: Option<&'a Value>,
    /// `on_demand` or `always`.
    pub mount: &'a str,
}

impl Default for Trial<'_> {
    /// The Python harness's defaults: `pass_rate` must gain 0.01, nothing else may drop.
    fn default() -> Self {
        Trial { baseline_endpoint: "", model: "default", primary_metric: "pass_rate", min_delta: 0.01, max_regression: 0.0, verifier_id: "local", seed: 0, baseline_report: None, mount: "on_demand" }
    }
}

/// What a trial came to.
#[derive(Clone, Debug, PartialEq)]
pub struct Outcome {
    pub promoted: bool,
    pub receipt: Value,
    /// The new live epoch, when promoted.
    pub epoch: Option<Value>,
    /// Why the gate refused, when it did.
    pub reasons: Vec<String>,
}

fn put(fs: &dyn FsMut, path: &str, bytes: &[u8]) -> Result<(), String> {
    if fs.exists(path) { fs.replace(path, bytes) } else { fs.create(path, bytes) }
}

/// Stages a craft, gates it against the bare base, and flips to a new epoch
/// only if the gate passes. `serve` is given the staged craft's folder and
/// returns the endpoint that serves the base with it mounted. A failed gate
/// deletes the staged copy; the live epoch is untouched either way until the
/// final flip. Both eval reports are kept in `staging/reports/`.
pub fn try_promote(fs: &dyn FsMut, src: &dyn Fs, src_dir: &str, verifier: &dyn Verifier, serve: &mut dyn FnMut(&str) -> Result<String, String>, trial: &Trial<'_>, now: &str) -> Result<Outcome, String> {
    let (doc, staged) = stage_craft(fs, src, src_dir)?;
    let (name, version, hash) = (text(&doc, &["name"]), text(&doc, &["version"]), content_hash(&doc)?);
    let gated = (|| {
        let endpoint = serve(&staged)?;
        let base = active(fs)?;
        let subject = Value::Obj(alloc::vec![
            ("kind".to_string(), Value::Str("craft".into())),
            ("name".into(), Value::Str(name.into())),
            ("version".into(), Value::Str(version.into())),
            ("hash".into(), Value::Str(hash.clone())),
        ]);
        let terms = Terms { subject: &subject, base: base.get("spine").ok_or("spine")?, primary_metric: trial.primary_metric, min_delta: trial.min_delta, max_regression: trial.max_regression, verifier_id: trial.verifier_id, level: "self", issued_at: now, reproduce: None };
        run_gate(verifier, &Run { terms, baseline_endpoint: trial.baseline_endpoint, candidate_endpoint: &endpoint, model: trial.model, seed: trial.seed, baseline_report: trial.baseline_report, mounted: &[] })
    })();
    let (receipt, b, c) = match gated {
        Ok(x) => x,
        Err(e) => {
            let _ = discard_staged(fs, &staged);
            return Err(e);
        }
    };
    for (tag, report) in [("baseline", &b), ("candidate", &c)] {
        put(fs, &format!("staging/reports/{name}@{version}.{tag}.json"), report.pretty()?.as_bytes())?;
    }
    if receipt.at(&["gate", "passed"]).and_then(|p| p.bool()) != Some(true) {
        discard_staged(fs, &staged)?;
        let reasons = receipt.at(&["gate", "reasons"]).and_then(|r| r.arr()).unwrap_or(&[]).iter().filter_map(|r| r.str()).map(String::from).collect();
        return Ok(Outcome { promoted: false, receipt, epoch: None, reasons });
    }
    let metric = |r: &Value| r.at(&["metrics", trial.primary_metric]).and_then(|v| v.num()).unwrap_or(0.0);
    let reference = Value::Obj(alloc::vec![
        ("name".to_string(), Value::Str(name.into())),
        ("version".into(), Value::Str(version.into())),
        ("hash".into(), Value::Str(hash)),
        ("mount".into(), Value::Str(trial.mount.into())),
    ]);
    let reason = format!("craft {name} {version}: {} {:.4} -> {:.4}", trial.primary_metric, metric(&b), metric(&c));
    let promoted = propose(fs, &Change { add_crafts: core::slice::from_ref(&reference), reason: &reason, ..Change::default() }, now)
        .and_then(|cand| promote(fs, &cand, &Promotion { receipts: core::slice::from_ref(&receipt), staged: &[&staged], require_receipt: true, scores: c.get("metrics") }, now));
    match promoted {
        Ok(epoch) => Ok(Outcome { promoted: true, receipt, epoch: Some(epoch), reasons: Vec::new() }),
        Err(e) => {
            let _ = discard_staged(fs, &staged);
            Err(e)
        }
    }
}
