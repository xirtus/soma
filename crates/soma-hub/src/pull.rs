// SPDX-License-Identifier: Apache-2.0
//! The client: take a craft from a hub into a bundle's `staging/`, where the
//! node's own gate (`soma promote`) still decides. Hub approval lowers risk;
//! it never bypasses the local gate (CONTRACT.md rule 6 and hub step 8).
//!
//! Nothing from the hub is trusted for being there. The client checks:
//! the hub key is one it pinned; the index and revocation list are signed by
//! it; the craft is not revoked; its files hash to the craft hash it asked
//! for; it was built for the bundle's live base; and every hub receipt is
//! signed by a pinned key, is about this craft on this base, and passes on its
//! own numbers.

use crate::net::Source;
use crate::store::channel_rank;
use crate::{norm_hash, read_json, sign, str_at};
use soma_core::bundle::{content_hash, verify_craft};
use soma_core::host::Dir;
use soma_core::value::Value;
use std::path::{Path, PathBuf};

pub struct Pull {
    /// Hub keys this node accepts (`ed25519:<hex>`).
    pub trusted: Vec<String>,
    /// Lowest channel accepted (`canary`, `beta`, `stable`).
    pub channel: String,
    /// Stage into this bundle (checks its live base). Otherwise `into`.
    pub bundle: Option<PathBuf>,
    pub into: PathBuf,
}

fn signed_doc(src: &Source, rel: &str, trusted: &[String], schema: &str) -> Result<Value, String> {
    let doc = src.get_json(rel)?;
    if str_at(&doc, &["schema"]) != schema {
        return Err(format!("{rel}: schema is not {schema}"));
    }
    sign::verify_by(&doc, trusted).map_err(|e| format!("{rel}: {e}"))?;
    Ok(doc)
}

/// The hub's signed index, checked against pinned keys.
pub fn index(src: &Source, trusted: &[String]) -> Result<Value, String> {
    check_pinned(src, trusted)?;
    signed_doc(src, "index.json", trusted, crate::store::INDEX_SCHEMA)
}

/// The hub's signed revocation list as (hash, reason).
pub fn revoked(src: &Source, trusted: &[String]) -> Result<Vec<(String, String)>, String> {
    let d = signed_doc(src, "revoked.json", trusted, crate::store::REVOKED_SCHEMA)?;
    Ok(d.get("revoked").and_then(|r| r.arr()).unwrap_or(&[]).iter().map(|e| (str_at(e, &["hash"]).to_string(), str_at(e, &["reason"]).to_string())).collect())
}

fn check_pinned(src: &Source, trusted: &[String]) -> Result<(), String> {
    let hub = src.get_json("hub.json")?;
    let pk = str_at(&hub, &["public_key"]);
    if trusted.is_empty() {
        return Err(format!("no hub key pinned: pass --trust {pk} if you trust hub {:?}", str_at(&hub, &["hub"])));
    }
    if !trusted.iter().any(|t| t == pk) {
        return Err(format!("hub key {pk} is not one you trust"));
    }
    Ok(())
}

/// Checks a hub receipt for `hash` on `base`, signed by a trusted key.
pub fn check_receipt(r: &Value, hash: &str, base: &str, trusted: &[String]) -> Result<(), String> {
    sign::verify_by(r, trusted)?;
    match str_at(r, &["schema"]) {
        "soma.receipt/0.1" => {}
        "soma.receipt/0.2" => soma_core::contract::validate(r, false).map(|_| ())?,
        other => return Err(format!("not a soma receipt this client reads: {other:?}")),
    }
    if str_at(r, &["attestation", "level"]) != "hub" {
        return Err("not a hub receipt".into());
    }
    if str_at(r, &["subject", "hash"]) != hash {
        return Err("about another craft".into());
    }
    if str_at(r, &["base", "hash"]) != base {
        return Err("measured on another base".into());
    }
    if r.get("gate").and_then(|g| g.get("passed")).and_then(|p| p.bool()) != Some(true) {
        return Err("gate did not pass".into());
    }
    let res = r.get("results").ok_or("no results")?;
    let pol = r.get("gate").and_then(|g| g.get("policy")).ok_or("no policy")?;
    let nums = |k: &str| -> Vec<(String, f64)> { res.get(k).and_then(|m| m.obj()).unwrap_or(&[]).iter().filter_map(|(k, v)| v.num().map(|n| (k.clone(), n))).collect() };
    let (ok, why) = crate::run::gate(str_at(res, &["primary_metric"]), &nums("baseline"), &nums("candidate"), pol.get("min_delta").and_then(|v| v.num()).unwrap_or(f64::INFINITY), pol.get("max_regression").and_then(|v| v.num()).unwrap_or(0.0));
    if !ok {
        return Err(format!("says passed, but its numbers do not: {}", why.join("; ")));
    }
    Ok(())
}

/// Finds a craft by hash, or by `name` / `name@version` (newest version wins
/// on name alone, by publication order in the index).
pub fn resolve(idx: &Value, want: &str) -> Result<Value, String> {
    let crafts = idx.get("crafts").and_then(|c| c.arr()).unwrap_or(&[]);
    if let Ok(h) = norm_hash(want) {
        return crafts.iter().find(|e| str_at(e, &["hash"]) == h).cloned().ok_or_else(|| format!("{h}: not on this hub"));
    }
    let (name, ver) = want.split_once('@').unwrap_or((want, ""));
    let mut hits: Vec<&Value> = crafts.iter().filter(|e| str_at(e, &["name"]) == name && (ver.is_empty() || str_at(e, &["version"]) == ver) && str_at(e, &["status"]) == "verified").collect();
    hits.sort_by(|a, b| str_at(a, &["channel_since"]).cmp(str_at(b, &["channel_since"])));
    hits.last().map(|e| (*e).clone()).ok_or_else(|| format!("{want}: no verified craft by that name"))
}

/// Downloads, checks and stages a craft. Returns where it now is.
pub fn pull(src: &Source, want: &str, opt: &Pull) -> Result<PathBuf, String> {
    let idx = index(src, &opt.trusted)?;
    let entry = resolve(&idx, want)?;
    let hash = str_at(&entry, &["hash"]).to_string();
    if let Some((_, why)) = revoked(src, &opt.trusted)?.into_iter().find(|(h, _)| *h == hash) {
        return Err(format!("{hash} is revoked: {why}"));
    }
    if str_at(&entry, &["status"]) != "verified" {
        return Err(format!("{hash} is {} on the hub", str_at(&entry, &["status"])));
    }
    let want_rank = channel_rank(&opt.channel).ok_or_else(|| format!("{}: not a channel", opt.channel))?;
    match channel_rank(str_at(&entry, &["channel"])) {
        Some(r) if r >= want_rank => {}
        _ => return Err(format!("{hash} is in {:?}; you asked for {} or better (use --channel canary to take it now)", str_at(&entry, &["channel"]), opt.channel)),
    }
    let hex = crate::hex_of(&hash)?.to_string();
    let base = dir_prefix(&hex);
    let toml_bytes = src.get(&format!("{base}/craft.toml"))?;
    let doc = soma_core::toml::parse(std::str::from_utf8(&toml_bytes).map_err(|_| "craft.toml: not UTF-8")?)?;
    if content_hash(&doc)? != hash {
        return Err("craft.toml from the hub does not hash to the craft you asked for".into());
    }
    let base_hash = str_at(&doc, &["base", "hash"]).to_string();
    let folder = format!("{}@{}.craft", str_at(&doc, &["name"]), str_at(&doc, &["version"]));
    if !folder.bytes().all(|c| c.is_ascii_alphanumeric() || b"._-@".contains(&c)) || folder.starts_with('.') {
        return Err(format!("{folder}: unsafe craft name"));
    }
    let dest_parent = match &opt.bundle {
        Some(b) => {
            let live = soma_core::bundle::open(&Dir::new(b))?;
            if live.spine.hash != base_hash {
                return Err(format!("craft is built for base {base_hash}; this bundle runs {}", live.spine.hash));
            }
            b.join("staging/pulled")
        }
        None => opt.into.clone(),
    };
    std::fs::create_dir_all(&dest_parent).map_err(|e| format!("{}: {e}", dest_parent.display()))?;
    let tmp = dest_parent.join(format!(".{folder}.partial"));
    let _ = std::fs::remove_dir_all(&tmp);
    let res = (|| -> Result<(), String> {
        crate::write_atomic(&tmp.join("craft.toml"), &toml_bytes)?;
        for f in doc.get("files").and_then(|f| f.arr()).ok_or("craft.toml: no files")? {
            let p = str_at(f, &["path"]);
            // verify_craft rejects unsafe paths too; refuse before writing anything.
            if p.is_empty() || p.starts_with('/') || p.split('/').any(|s| s == ".." || s.is_empty()) {
                return Err(format!("{p}: unsafe path"));
            }
            crate::write_atomic(&tmp.join(p), &src.get(&format!("{base}/{p}"))?)?;
        }
        verify_craft(&Dir::new(&tmp), ".", &hash, &base_hash)?;
        let names: Vec<String> = entry.get("receipts").and_then(|r| r.arr()).unwrap_or(&[]).iter().filter_map(|x| x.str()).map(String::from).collect();
        if names.is_empty() {
            return Err("the hub lists no receipts for this craft".into());
        }
        for n in &names {
            if n.contains('/') || !n.ends_with(".json") {
                return Err(format!("{n}: bad receipt name"));
            }
            let r = src.get_json(&format!("{base}/receipts/{n}"))?;
            check_receipt(&r, &hash, &base_hash, &opt.trusted).map_err(|e| format!("receipt {n}: {e}"))?;
            crate::write_json(&tmp.join("receipts").join(n), &r)?;
        }
        Ok(())
    })();
    if let Err(e) = res {
        let _ = std::fs::remove_dir_all(&tmp);
        return Err(e);
    }
    let dest = dest_parent.join(&folder);
    if dest.exists() {
        std::fs::remove_dir_all(&dest).map_err(|e| e.to_string())?;
    }
    std::fs::rename(&tmp, &dest).map_err(|e| e.to_string())?;
    Ok(dest)
}

fn dir_prefix(hex: &str) -> String {
    format!("crafts/{hex}/craft")
}

/// Crafts the bundle's live epoch mounts that the hub has since revoked.
pub fn revoked_in_bundle(bundle: &Path, src: &Source, trusted: &[String]) -> Result<Vec<(String, String, String)>, String> {
    check_pinned(src, trusted)?;
    let list = revoked(src, trusted)?;
    let live = soma_core::bundle::open(&Dir::new(bundle))?;
    Ok(live.crafts.iter().filter_map(|c| list.iter().find(|(h, _)| *h == c.hash).map(|(h, why)| (c.name.clone(), h.clone(), why.clone()))).collect())
}

/// A receipt file's verdict for display.
pub fn describe_receipt(path: &Path, trusted: &[String]) -> String {
    match read_json(path) {
        Ok(r) => {
            let who = sign::verify(&r).unwrap_or_else(|e| format!("unsigned/invalid ({e})"));
            let trust = if trusted.contains(&who) { "trusted" } else { "untrusted" };
            format!("{} {} level={} passed={:?} by {who} ({trust})", path.display(), str_at(&r, &["suite", "id"]), str_at(&r, &["attestation", "level"]), r.get("gate").and_then(|g| g.get("passed")).and_then(|p| p.bool()))
        }
        Err(e) => e,
    }
}
