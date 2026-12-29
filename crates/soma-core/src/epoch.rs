// SPDX-License-Identifier: Apache-2.0
//! Epochs over time: the list of them, the journal of flips, and moving the
//! live pointer (rollback, or forward again). Epoch files are never changed or
//! deleted; a flip rewrites manifest.toml only, after the target epoch has been
//! verified in full, and adds a line to `epochs/journal.jsonl`.
//!
//! Making a new epoch (promotion through the receipt gate) is in [`crate::promote`].

use crate::bundle::{content_hash, load, verify_epoch, Bundle, Fs};
use crate::value::{parse_json, Value};
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

/// Writes for a bundle. Paths as in [`Fs`].
pub trait FsMut: Fs {
    /// Replaces a file so that readers see the old bytes or the new ones, never
    /// a mix (write a temporary file, sync, rename).
    fn replace(&self, path: &str, bytes: &[u8]) -> Result<(), String>;
    /// Adds bytes to the end of a file, creating it if needed.
    fn append(&self, path: &str, bytes: &[u8]) -> Result<(), String>;
    /// Runs `f` while holding the bundle's writer lock (`.lock` at its root, the
    /// one the Python harness takes). Readers never take it.
    fn locked(&self, f: &mut dyn FnMut() -> Result<(), String>) -> Result<(), String> {
        f()
    }
    /// Writes a file that must not exist yet, making its folders. Promotion
    /// needs this and the three below; a store that only flips between
    /// existing epochs can leave them out.
    fn create(&self, path: &str, _bytes: &[u8]) -> Result<(), String> {
        Err(format!("{path}: this store cannot create files"))
    }
    /// Moves a folder to a place that does not exist yet.
    fn rename(&self, from: &str, _to: &str) -> Result<(), String> {
        Err(format!("{from}: this store cannot move folders"))
    }
    /// Deletes a folder and everything in it; a missing folder is not an error.
    fn remove_dir(&self, dir: &str) -> Result<(), String> {
        Err(format!("{dir}: this store cannot delete folders"))
    }
    /// Whether a file or folder is there.
    fn exists(&self, path: &str) -> bool {
        self.files(path).is_ok() || self.digest(path).is_ok()
    }
}

/// A craft an epoch holds.
#[derive(Clone, Debug, PartialEq)]
pub struct CraftRef {
    pub name: String,
    pub version: String,
    pub hash: String,
}

/// One epoch file, read but not verified on disk (see [`verify_epoch`] for that).
#[derive(Clone, Debug, PartialEq)]
pub struct EpochSummary {
    pub n: u64,
    /// Its content hash (empty when the file could not be read).
    pub hash: String,
    pub parent: Option<u64>,
    pub created_at: String,
    pub reason: String,
    pub crafts: Vec<CraftRef>,
    pub handbooks: Vec<CraftRef>,
    pub scores: Vec<(String, f64)>,
    /// Its file reads as epoch `n`, and its parent hash matches its parent.
    pub chain_ok: bool,
    /// Why not, when not.
    pub problem: String,
}

/// Every epoch of a bundle and which one is live.
#[derive(Clone, Debug, PartialEq)]
pub struct History {
    pub live: u64,
    /// The manifest's hash for the live epoch matches the file.
    pub live_ok: bool,
    pub previous: Option<u64>,
    /// Oldest first.
    pub epochs: Vec<EpochSummary>,
}

fn refs(v: Option<&Value>) -> Vec<CraftRef> {
    let s = |r: &Value, k: &str| r.get(k).and_then(|v| v.str()).unwrap_or("").to_string();
    v.and_then(|v| v.arr()).unwrap_or(&[]).iter().map(|r| CraftRef { name: s(r, "name"), version: s(r, "version"), hash: s(r, "hash") }).collect()
}

/// `epoch_NNNN.toml` -> N. Zero-padded names are canonical: 4 digits, or more
/// than 4 without a leading zero, so `epoch_00001.toml` cannot alias epoch 1.
pub(crate) fn number(file: &str) -> Option<u64> {
    let d = file.strip_prefix("epoch_")?.strip_suffix(".toml")?;
    if d.len() >= 4 && d.bytes().all(|c| c.is_ascii_digit()) && (d.len() == 4 || !d.starts_with('0')) {
        d.parse().ok()
    } else {
        None
    }
}

/// Reads every `epochs/epoch_NNNN.toml`. Cheap: no craft is hashed.
pub fn history(fs: &dyn Fs) -> Result<History, String> {
    let m = load(fs, "manifest.toml", "manifest")?;
    let live = m.get("active_epoch").and_then(|v| v.int()).filter(|n| *n >= 0).ok_or("manifest.toml: active_epoch is missing")? as u64;
    let want = m.get("active_epoch_hash").and_then(|v| v.str()).unwrap_or("");
    let previous = m.get("previous_epoch").and_then(|v| v.int()).filter(|n| *n >= 0).map(|n| n as u64);
    let mut ns: Vec<u64> = fs.files("epochs")?.iter().filter(|p| !p.contains('/')).filter_map(|p| number(p)).collect();
    ns.sort_unstable();
    let docs: Vec<(u64, Result<Value, String>)> = ns.iter().map(|&n| (n, crate::bundle::epoch(fs, n))).collect();
    let hash_of = |n: u64| docs.iter().find(|d| d.0 == n).and_then(|d| d.1.as_ref().ok()).and_then(|d| content_hash(d).ok());
    let mut epochs = Vec::new();
    for (n, doc) in &docs {
        let mut e = EpochSummary { n: *n, hash: String::new(), parent: None, created_at: String::new(), reason: String::new(), crafts: Vec::new(), handbooks: Vec::new(), scores: Vec::new(), chain_ok: false, problem: String::new() };
        match doc {
            Err(err) => e.problem = err.clone(),
            Ok(doc) => {
                let s = |k: &str| doc.get(k).and_then(|v| v.str()).unwrap_or("").to_string();
                e.hash = content_hash(doc).unwrap_or_default();
                e.parent = doc.get("parent").and_then(|v| v.int()).filter(|p| *p >= 0).map(|p| p as u64);
                e.created_at = s("created_at");
                e.reason = s("reason");
                e.crafts = refs(doc.get("crafts"));
                e.handbooks = refs(doc.get("handbooks"));
                e.scores = doc.get("scores").and_then(|v| v.obj()).map(|o| o.iter().filter_map(|(k, v)| v.num().map(|x| (k.clone(), x))).collect()).unwrap_or_default();
                e.problem = match e.parent {
                    None if doc.get("parent").is_some() => "parent is not a whole number".into(),
                    None => String::new(),
                    Some(p) if p >= *n => "parent is not an earlier epoch".into(),
                    Some(p) => match hash_of(p) {
                        None => format!("parent epoch {p} is missing or unreadable"),
                        Some(h) if Some(h.as_str()) != doc.get("parent_hash").and_then(|v| v.str()) => format!("parent hash does not match epoch {p}"),
                        Some(_) => String::new(),
                    },
                };
                e.chain_ok = e.problem.is_empty();
            }
        }
        epochs.push(e);
    }
    let live_ok = epochs.iter().any(|e| e.n == live && e.hash == want);
    Ok(History { live, live_ok, previous, epochs })
}

/// One line of `epochs/journal.jsonl`.
#[derive(Clone, Debug, PartialEq)]
pub struct JournalEntry {
    pub ts: String,
    /// `init`, `promote` or `rollback`.
    pub action: String,
    pub to: u64,
    pub from: Option<u64>,
    pub reason: String,
}

/// The journal, oldest first. A torn last line (a crash mid-write) is skipped.
pub fn journal(fs: &dyn Fs) -> Result<Vec<JournalEntry>, String> {
    let bytes = match fs.read("epochs/journal.jsonl") {
        Ok(b) => b,
        Err(_) => return Ok(Vec::new()),
    };
    let text = core::str::from_utf8(&bytes).map_err(|_| "epochs/journal.jsonl: not UTF-8")?;
    let n = |v: &Value, k: &str| v.get(k).and_then(|x| x.int()).filter(|x| *x >= 0).map(|x| x as u64);
    let s = |v: &Value, k: &str| v.get(k).and_then(|x| x.str()).unwrap_or("").to_string();
    Ok(text
        .lines()
        .filter_map(|l| parse_json(l.trim()).ok())
        .filter_map(|v| Some(JournalEntry { ts: s(&v, "ts"), action: s(&v, "action"), to: n(&v, "to")?, from: n(&v, "from"), reason: s(&v, "reason") }))
        .collect())
}

/// Makes epoch `n` the live one: verifies it in full (its parent link, every
/// craft, handbook and receipt it lists), then rewrites manifest.toml and adds
/// a journal line. `now` is an RFC 3339 UTC time ("2026-12-05T19:00:00Z"); the
/// caller supplies it because `no_std` has no clock. Refuses the live epoch.
pub fn activate(fs: &dyn FsMut, n: u64, now: &str, reason: &str) -> Result<Bundle, String> {
    if !is_time(now) {
        return Err(format!("{now}: not an RFC 3339 UTC time like 2026-12-05T19:00:00Z"));
    }
    let mut out = None;
    fs.locked(&mut || {
        out = Some(activate_locked(fs, n, now, reason)?);
        Ok(())
    })?;
    out.ok_or_else(|| "nothing was written".into())
}

fn activate_locked(fs: &dyn FsMut, n: u64, now: &str, reason: &str) -> Result<Bundle, String> {
    let m = load(fs, "manifest.toml", "manifest")?;
    let cur = m.get("active_epoch").and_then(|v| v.int()).filter(|n| *n >= 0).ok_or("manifest.toml: active_epoch is missing")? as u64;
    if cur == n {
        return Err(format!("epoch {n} is already live"));
    }
    let b = verify_epoch(fs, n)?;
    // As the harness does: with no reason given, the journal carries the target epoch's own.
    let why = if reason.is_empty() { b.doc.get("reason").and_then(|r| r.str()).unwrap_or("") } else { reason };
    flip(fs, &b.name, n, &b.epoch_hash, cur, now, "rollback", why)?;
    Ok(Bundle { previous_epoch: Some(cur), ..b })
}

/// Points manifest.toml at epoch `n` and adds a journal line. The caller holds
/// the writer lock and has verified the epoch.
#[allow(clippy::too_many_arguments)]
pub(crate) fn flip(fs: &dyn FsMut, bundle: &str, n: u64, hash: &str, previous: u64, now: &str, action: &str, reason: &str) -> Result<(), String> {
    let manifest = Value::Obj(alloc::vec![
        ("schema".into(), Value::Str("soma.manifest/0.1".into())),
        ("bundle".into(), Value::Str(bundle.into())),
        ("active_epoch".into(), Value::Int(n as i64)),
        ("active_epoch_hash".into(), Value::Str(hash.into())),
        ("previous_epoch".into(), Value::Int(previous as i64)),
        ("updated_at".into(), Value::Str(now.into())),
    ]);
    fs.replace("manifest.toml", crate::toml::write(&manifest)?.as_bytes())?;
    let mut rec = alloc::vec![("ts".to_string(), Value::Str(now.into())), ("action".into(), Value::Str(action.into())), ("to".into(), Value::Int(n as i64)), ("from".into(), Value::Int(previous as i64))];
    if !reason.is_empty() {
        rec.push(("reason".into(), Value::Str(reason.into())));
    }
    let mut line = Value::Obj(rec).canonical()?;
    line.push('\n');
    fs.append("epochs/journal.jsonl", line.as_bytes())
}

/// Goes back to the live epoch's parent (or, at genesis where it has none,
/// the epoch that was live before the last flip). Target selection happens
/// under the writer lock.
pub fn rollback(fs: &dyn FsMut, now: &str, reason: &str) -> Result<Bundle, String> {
    if !is_time(now) {
        return Err(format!("{now}: not an RFC 3339 UTC time like 2026-12-05T19:00:00Z"));
    }
    let mut out = None;
    fs.locked(&mut || {
        let h = history(fs)?;
        let to = h.epochs.iter().find(|e| e.n == h.live).and_then(|e| e.parent).or(h.previous).ok_or("nothing to roll back to")?;
        out = Some(activate_locked(fs, to, now, reason)?);
        Ok(())
    })?;
    out.ok_or_else(|| "nothing was written".into())
}

/// `YYYY-MM-DDTHH:MM:SSZ`, optionally with fractional seconds.
pub(crate) fn is_time(s: &str) -> bool {
    let b = s.as_bytes();
    let d = |r: core::ops::Range<usize>| b.get(r).is_some_and(|x| x.iter().all(|c| c.is_ascii_digit()));
    if !(b.len() >= 20
        && d(0..4)
        && b[4] == b'-'
        && d(5..7)
        && b[7] == b'-'
        && d(8..10)
        && b[10] == b'T'
        && d(11..13)
        && b[13] == b':'
        && d(14..16)
        && b[16] == b':'
        && d(17..19))
    {
        return false;
    }
    let num = |r: core::ops::Range<usize>| -> u32 {
        b[r].iter().fold(0u32, |acc, c| acc * 10 + (*c - b'0') as u32)
    };
    let (month, day, hour, minute, second) = (num(5..7), num(8..10), num(11..13), num(14..16), num(17..19));
    if !(1..=12).contains(&month) || !(1..=31).contains(&day) || hour > 23 || minute > 59 || second > 60 {
        return false;
    }
    if b.len() == 20 {
        return b[19] == b'Z';
    }
    b[19] == b'.' && b.len() > 21 && b[b.len() - 1] == b'Z' && d(20..b.len() - 1)
}

