// SPDX-License-Identifier: Apache-2.0
//! A bundle's live state, verified: the manifest's epoch and its hash, the link
//! to the parent epoch, every craft (its hash, its base, exactly its declared
//! files and no unsafe ones), every handbook, and the receipts the epoch lists.

use crate::blake3;
use crate::value::{parse_json, Value};
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

/// The newest version of the contract this reader speaks; it reads every
/// version in [`crate::contract::VERSIONS`].
pub const CONTRACT_VERSION: &str = "0.2";

/// Where a bundle's files come from. Paths use `/` and are relative to the
/// bundle's root.
pub trait Fs {
    /// A file's bytes.
    fn read(&self, path: &str) -> Result<Vec<u8>, String>;
    /// Every regular file under `dir`, at any depth, as paths relative to
    /// `dir`; a missing folder and a symbolic link are errors.
    fn files(&self, dir: &str) -> Result<Vec<String>, String>;
    /// Streams a file's bytes to `sink` in pieces without buffering the whole
    /// file when a host can; returns the file's byte length.
    fn read_chunks(&self, path: &str, sink: &mut dyn FnMut(&[u8])) -> Result<u64, String> {
        let b = self.read(path)?;
        sink(&b);
        Ok(b.len() as u64)
    }
    /// A file's size and BLAKE3 digest. Hosts with large files hash in pieces.
    fn digest(&self, path: &str) -> Result<(u64, [u8; 32]), String> {
        let mut h = blake3::Hasher::new();
        let mut size = 0u64;
        self.read_chunks(path, &mut |chunk| {
            h.update(chunk);
            size = size.saturating_add(chunk.len() as u64);
        })?;
        Ok((size, h.finalize()))
    }
}

/// `blake3:` and 64 hex digits.
pub fn hash_string(digest: &[u8; 32]) -> String {
    let mut s = String::from("blake3:");
    for b in digest {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

pub fn hash_bytes(bytes: &[u8]) -> String {
    hash_string(&blake3::hash(bytes))
}

pub(crate) fn is_hash(s: &str) -> bool {
    s.strip_prefix("blake3:").is_some_and(|h| h.len() == 64 && h.bytes().all(|c| matches!(c, b'0'..=b'9' | b'a'..=b'f')))
}

/// The content hash of a document: its canonical JSON without the top-level
/// `signature`.
pub fn content_hash(doc: &Value) -> Result<String, String> {
    let Value::Obj(o) = doc else { return Err("a document is a table".into()) };
    let unsigned = Value::Obj(o.iter().filter(|(k, _)| k != "signature").cloned().collect());
    Ok(hash_bytes(unsigned.canonical()?.as_bytes()))
}

/// Reads a `.toml` or `.json` document and checks it is of `kind` at the
/// version this reader speaks.
pub fn load(fs: &dyn Fs, path: &str, kind: &str) -> Result<Value, String> {
    load_opts(fs, path, kind, false)
}

/// [`load`], also reading draft versions when `allow_draft` is set. A document
/// newer than 0.1 is validated in full ([`crate::contract::validate`]), schema and rules.
pub fn load_opts(fs: &dyn Fs, path: &str, kind: &str, allow_draft: bool) -> Result<Value, String> {
    let bytes = fs.read(path)?;
    let text = core::str::from_utf8(&bytes).map_err(|_| format!("{path}: not UTF-8"))?;
    let doc = if path.ends_with(".toml") { crate::toml::parse(text) } else { parse_json(text) }.map_err(|e| format!("{path}: {e}"))?;
    let readable: Vec<&str> = crate::contract::VERSIONS.iter().copied().filter(|v| allow_draft || !crate::contract::DRAFT_VERSIONS.contains(v)).collect();
    let want: Vec<String> = readable.iter().map(|v| format!("soma.{kind}/{v}")).collect();
    match doc.get("schema").and_then(|s| s.str()) {
        Some(s) if want.iter().any(|w| w == s) => {
            crate::contract::validate(&doc, allow_draft).map_err(|e| format!("{path}: {e}"))?;
            if doc.get("signature").is_some() {
                crate::sig::verify_doc(&doc, None).map_err(|e| format!("{path}: {e}"))?;
            }
            Ok(doc)
        }
        Some(s) => Err(format!("{path}: schema is {s}, this reader wants {}", want.join(" or "))),
        None => Err(format!("{path}: no schema field")),
    }
}

fn text<'v>(doc: &'v Value, path: &str, keys: &[&str]) -> Result<&'v str, String> {
    let mut v = doc;
    for k in keys {
        v = v.get(k).ok_or_else(|| format!("{path}: {} is missing", keys.join(".")))?;
    }
    v.str().ok_or_else(|| format!("{path}: {} is not a string", keys.join(".")))
}

fn hash_of<'v>(doc: &'v Value, path: &str, keys: &[&str]) -> Result<&'v str, String> {
    let h = text(doc, path, keys)?;
    if is_hash(h) { Ok(h) } else { Err(format!("{path}: {} is not a blake3 hash", keys.join("."))) }
}

fn whole(doc: &Value, path: &str, key: &str) -> Result<u64, String> {
    doc.get(key).and_then(|v| v.int()).filter(|n| *n >= 0).map(|n| n as u64).ok_or_else(|| format!("{path}: {key} is missing or not a whole number"))
}

/// A path inside the bundle taken from a document: relative, non-empty plain
/// segments, with no `.`, `..`, empty segment or trailing slash.
pub(crate) fn safe(path: &str) -> bool {
    !path.is_empty()
        && !path.starts_with('/')
        && !path.contains("..")
        && !path.contains('\\')
        && path.bytes().all(|c| c.is_ascii_alphanumeric() || matches!(c, b'.' | b'_' | b'/' | b'-' | b'@'))
        && path.split('/').all(|part| !part.is_empty() && part != ".")
}

fn strings(v: Option<&Value>) -> Vec<String> {
    v.and_then(|v| v.arr()).map(|a| a.iter().filter_map(|s| s.str()).map(String::from).collect()).unwrap_or_default()
}

const UNSAFE: [&str; 12] = [".pkl", ".pickle", ".pt", ".pth", ".bin", ".ckpt", ".py", ".pyc", ".so", ".dylib", ".sh", ".joblib"];

fn hidden(path: &str) -> bool {
    path.split('/').any(|part| part.starts_with('.'))
}

/// `{path, size, hash}` for every file under `dir`, dotfiles left out, sorted
/// by path bytes; `exclude` names top-level entries to leave out.
fn entries(fs: &dyn Fs, dir: &str, exclude: &[&str]) -> Result<Vec<(String, u64, String)>, String> {
    let mut paths: Vec<String> = fs.files(dir)?.into_iter().filter(|p| !hidden(p) && !exclude.contains(&p.split('/').next().unwrap_or(""))).collect();
    paths.sort_by(|a, b| a.as_bytes().cmp(b.as_bytes()));
    paths.into_iter().map(|p| fs.digest(&format!("{dir}/{p}")).map(|(size, d)| (p, size, hash_string(&d)))).collect()
}

/// Documents that sit beside a base model's weights and describe them (contract A2,
/// and weights.toml in the 0.3 draft). base.toml states the folder's hash, so it
/// cannot be part of that hash.
pub const BASE_SIDE_DOCUMENTS: [&str; 2] = ["base.toml", "weights.toml"];

/// `[base].hash` of a base model folder: its tree hash without the side documents
/// at its top level. Equal to `tree_hash` for a folder that has neither.
pub fn base_hash(fs: &dyn Fs, dir: &str) -> Result<String, String> {
    hash_entries(fs, dir, &BASE_SIDE_DOCUMENTS)
}

/// The tree hash of a folder (handbooks, any folder). For a base model folder use `base_hash`.
pub fn tree_hash(fs: &dyn Fs, dir: &str) -> Result<String, String> {
    hash_entries(fs, dir, &[])
}

fn hash_entries(fs: &dyn Fs, dir: &str, exclude: &[&str]) -> Result<String, String> {
    let list = entries(fs, dir, exclude)?;
    if list.is_empty() {
        return Err(format!("{dir}: no files"));
    }
    let doc = Value::Arr(list.into_iter().map(|(p, size, h)| Value::Obj(alloc::vec![("path".into(), Value::Str(p)), ("size".into(), Value::Int(size as i64)), ("hash".into(), Value::Str(h))])).collect());
    Ok(hash_bytes(doc.canonical()?.as_bytes()))
}

/// The base model a bundle's crafts are pinned to.
#[derive(Clone, Debug, PartialEq)]
pub struct Spine {
    pub model_id: String,
    pub hash: String,
    pub quantization: String,
}

/// A verified craft of the live epoch.
#[derive(Clone, Debug, PartialEq)]
pub struct Craft {
    pub name: String,
    pub version: String,
    pub kind: String,
    /// Its identity: the content hash of craft.toml.
    pub hash: String,
    /// Its folder, relative to the bundle's root.
    pub dir: String,
    /// How the epoch mounts it (`always`, `on_demand`, ...).
    pub mount: String,
    /// Its payload files of role `weights`, relative to `dir`.
    pub weights: Vec<String>,
    pub domains: Vec<String>,
    pub keywords: Vec<String>,
    pub exclusive_group: String,
    /// The receipts in its `receipts/` folder, each checked on its own.
    pub receipts: Vec<Receipt>,
    /// The whole craft.toml.
    pub doc: Value,
}

/// A receipt kept beside a craft: what it says, and whether it holds up.
#[derive(Clone, Debug, PartialEq)]
pub struct Receipt {
    /// Relative to the bundle's root.
    pub path: String,
    /// Its content hash (empty when it could not be read).
    pub hash: String,
    pub subject_hash: String,
    /// `id@version`.
    pub suite: String,
    /// `self`, `peer` or `hub`.
    pub level: String,
    pub gate_passed: bool,
    pub primary_metric: String,
    pub baseline: Vec<(String, f64)>,
    pub candidate: Vec<(String, f64)>,
    /// `Ok` when it is a receipt for this craft on this base and a gate it says
    /// passed does pass on its own numbers. A receipt is a claim: `self` and
    /// `peer` receipts are not proof that the numbers are true.
    pub verified: Result<(), String>,
}

/// A bundle's live epoch, every part of it checked.
#[derive(Clone, Debug, PartialEq)]
pub struct Bundle {
    pub name: String,
    pub epoch: u64,
    pub epoch_hash: String,
    /// The epoch that was live before the last flip, as the manifest says.
    pub previous_epoch: Option<u64>,
    pub spine: Spine,
    pub crafts: Vec<Craft>,
    /// Name and folder of each handbook.
    pub handbooks: Vec<(String, String)>,
    /// The whole epoch document.
    pub doc: Value,
}

pub fn epoch_path(n: u64) -> String {
    format!("epochs/epoch_{n:04}.toml")
}

pub(crate) fn epoch(fs: &dyn Fs, n: u64) -> Result<Value, String> {
    let path = epoch_path(n);
    let doc = load(fs, &path, "epoch")?;
    if whole(&doc, &path, "epoch")? != n {
        return Err(format!("{path}: claims to be another epoch"));
    }
    Ok(doc)
}

/// Checks a craft folder is exactly what its craft.toml says: its hash is
/// `expect`, it was built for `base`, every declared file is there with its
/// size and hash, nothing else is, and no file is of a kind that can carry code.
pub fn verify_craft(fs: &dyn Fs, dir: &str, expect: &str, base: &str) -> Result<Value, String> {
    verify_craft_opts(fs, dir, expect, base, false)
}

/// [`verify_craft`], also for a craft.toml of a draft contract version when
/// `allow_draft` is set.
pub(crate) fn verify_craft_files(fs: &dyn Fs, dir: &str, expect: &str, allow_draft: bool) -> Result<(Value, String), String> {
    let path = format!("{dir}/craft.toml");
    let doc = load_opts(fs, &path, "craft", allow_draft)?;
    let got = content_hash(&doc)?;
    if got != expect {
        return Err(format!("{dir}: craft hash is {got}, the epoch says {expect}"));
    }
    let built_for = hash_of(&doc, &path, &["base", "hash"])?.to_string();
    let mut declared: Vec<(&str, u64, &str)> = Vec::new();
    for f in doc.get("files").and_then(|f| f.arr()).ok_or_else(|| format!("{path}: files is missing"))? {
        let p = text(f, &path, &["path"])?;
        if !safe(p) {
            return Err(format!("{dir}: {p}: not a path inside the craft"));
        }
        if hidden(p) {
            return Err(format!("{dir}: {p}: dotfiles are not allowed in a craft"));
        }
        let lower = p.to_ascii_lowercase();
        if UNSAFE.iter().any(|s| lower.ends_with(s)) {
            return Err(format!("{dir}: {p}: executable or pickle-capable formats are not allowed in a craft"));
        }
        if declared.iter().any(|d| d.0 == p) {
            return Err(format!("{dir}: {p}: listed twice"));
        }
        declared.push((p, whole(f, &path, "size")?, hash_of(f, &path, &["hash"])?));
    }
    // Inspect every file under the craft, dotfiles and receipts included.
    let mut actual: Vec<(String, u64, String)> = Vec::new();
    for p in fs.files(dir)? {
        if p == "craft.toml" {
            continue;
        }
        if p == "receipts" || p.starts_with("receipts/") {
            let Some(rest) = p.strip_prefix("receipts/") else {
                return Err(format!("{dir}: receipts must be a folder of top-level .json receipts"));
            };
            if rest.is_empty() || rest.contains('/') || rest.starts_with('.') || !rest.ends_with(".json") {
                return Err(format!("{dir}: {p}: receipts must be top-level .json files"));
            }
            continue;
        }
        if hidden(&p) {
            return Err(format!("{dir}: {p}: dotfiles are not allowed in a craft"));
        }
        let (size, d) = fs.digest(&format!("{dir}/{p}"))?;
        actual.push((p, size, hash_string(&d)));
    }
    actual.sort_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));
    for (p, size, hash) in &declared {
        match actual.iter().find(|a| a.0 == *p) {
            None => return Err(format!("{dir}: {p}: missing")),
            Some(a) if a.1 != *size || a.2 != *hash => return Err(format!("{dir}: {p}: content does not match craft.toml")),
            Some(_) => {}
        }
    }
    if let Some(extra) = actual.iter().find(|a| !declared.iter().any(|d| d.0 == a.0)) {
        return Err(format!("{dir}: {}: not declared in craft.toml", extra.0));
    }
    Ok((doc, built_for))
}

pub fn verify_craft_opts(fs: &dyn Fs, dir: &str, expect: &str, base: &str, allow_draft: bool) -> Result<Value, String> {
    let (doc, built_for) = verify_craft_files(fs, dir, expect, allow_draft)?;
    if built_for != base {
        return Err(format!("{dir}: built for base {built_for}, not {base}"));
    }
    Ok(doc)
}

/// Verifies a craft as mounted by an epoch: either built for `spine`, or a v0.2
/// compatible-base craft backed by a listed passing receipt measured on `spine`.
pub(crate) fn verify_craft_for_epoch(
    fs: &dyn Fs,
    dir: &str,
    expect: &str,
    spine: &str,
    craft_ref: Option<&Value>,
    listed_receipts: &[Value],
    trusted: &[&str],
) -> Result<Value, String> {
    let (doc, built_for) = verify_craft_files(fs, dir, expect, false)?;
    if built_for == spine {
        return Ok(doc);
    }
    let Some(receipt_hash) = craft_ref.and_then(|r| r.get("receipt")).and_then(|r| r.str()).filter(|h| is_hash(h)) else {
        return Err(format!("{dir}: built for base {built_for}, not {spine}"));
    };
    let compatible = doc
        .get("compatible")
        .and_then(|c| c.arr())
        .is_some_and(|a| a.iter().any(|c| c.get("hash").and_then(|h| h.str()) == Some(spine)));
    if !compatible {
        return Err(format!("{dir}: built for base {built_for}, not {spine}"));
    }
    let Some(entry) = listed_receipts.iter().find(|r| r.get("hash").and_then(|h| h.str()) == Some(receipt_hash)) else {
        return Err(format!("{dir}: compatibility receipt {receipt_hash} is not listed in the epoch"));
    };
    let got = if let Some(rpath) = entry.get("path").and_then(|p| p.str()) {
        if !safe(rpath) {
            return Err(format!("{dir}: compatibility receipt path is not inside the bundle"));
        }
        read_receipt(fs, rpath, spine, &[expect], trusted)
    } else {
        craft_receipts(fs, dir, expect, spine, trusted)
            .into_iter()
            .find(|r| r.hash == receipt_hash)
            .ok_or_else(|| format!("{dir}: compatibility receipt {receipt_hash} is not on disk"))?
    };
    let rdoc = load(fs, &got.path, "receipt")?;
    if rdoc.at(&["subject", "kind"]).and_then(|k| k.str()) != Some("craft") {
        return Err(format!("{}: compatibility receipt is not for a craft", got.path));
    }
    got.verified?;
    if got.hash != receipt_hash {
        return Err(format!("{}: receipt hash is {}, the epoch says {receipt_hash}", got.path, got.hash));
    }
    if got.subject_hash != expect {
        return Err(format!("{}: receipt is for a different subject", got.path));
    }
    if !got.gate_passed {
        return Err(format!("{}: compatibility receipt did not pass its gate", got.path));
    }
    Ok(doc)
}

fn numbers(v: Option<&Value>) -> Vec<(String, f64)> {
    v.and_then(|v| v.obj()).map(|o| o.iter().filter_map(|(k, v)| v.num().map(|n| (k.clone(), n))).collect()).unwrap_or_default()
}

/// Reads a receipt and checks it is about one of `subjects` (craft hashes, or
/// the base's) measured on `spine`, and that a gate it says passed does pass.
fn read_receipt(fs: &dyn Fs, path: &str, spine: &str, subjects: &[&str], trusted: &[&str]) -> Receipt {
    let mut r = Receipt { path: path.into(), hash: String::new(), subject_hash: String::new(), suite: String::new(), level: String::new(), gate_passed: false, primary_metric: String::new(), baseline: Vec::new(), candidate: Vec::new(), verified: Ok(()) };
    let doc = match load(fs, path, "receipt") {
        Ok(d) => d,
        Err(e) => {
            r.verified = Err(e);
            return r;
        }
    };
    let s = |keys: &[&str]| -> String {
        let mut v = Some(&doc);
        for k in keys {
            v = v.and_then(|v| v.get(k));
        }
        v.and_then(|v| v.str()).unwrap_or("").into()
    };
    r.hash = content_hash(&doc).unwrap_or_default();
    r.subject_hash = s(&["subject", "hash"]);
    r.suite = format!("{}@{}", s(&["suite", "id"]), s(&["suite", "version"]));
    r.level = s(&["attestation", "level"]);
    r.primary_metric = s(&["results", "primary_metric"]);
    let results = doc.get("results");
    r.baseline = numbers(results.and_then(|x| x.get("baseline")));
    r.candidate = numbers(results.and_then(|x| x.get("candidate")));
    let gate = doc.get("gate");
    r.verified = (|| {
        crate::gate::check_receipt(&doc).map_err(|e| format!("{path}: {e}"))?;
        let tr = if trusted.is_empty() { None } else { Some(trusted) };
        crate::gate::verify_receipt_signature(&doc, tr).map_err(|e| format!("{path}: {e}"))?;
        if hash_of(&doc, path, &["base", "hash"])? != spine {
            return Err(format!("{path}: measured on another base"));
        }
        let subject = hash_of(&doc, path, &["subject", "hash"])?;
        if !subjects.contains(&subject) {
            return Err(format!("{path}: is about something this epoch does not hold"));
        }
        r.gate_passed = gate.and_then(|g| g.get("passed")).and_then(|p| p.bool()).ok_or_else(|| format!("{path}: gate.passed is missing"))?;
        let holds = crate::gate::holds(results, gate.and_then(|g| g.get("policy")));
        if r.gate_passed && !holds {
            return Err(format!("{path}: says the gate passed, but its own numbers do not satisfy its policy"));
        }
        Ok(())
    })();
    r
}

/// The receipt files in a craft's `receipts/` folder (top level, `.json`).
fn craft_receipts(fs: &dyn Fs, dir: &str, hash: &str, spine: &str, trusted: &[&str]) -> Vec<Receipt> {
    let folder = format!("{dir}/receipts");
    let mut names: Vec<String> = match fs.files(&folder) {
        Ok(f) => f.into_iter().filter(|p| !p.contains('/') && !p.starts_with('.') && p.ends_with(".json")).collect(),
        Err(_) => return Vec::new(),
    };
    names.sort();
    names.into_iter().map(|n| read_receipt(fs, &format!("{folder}/{n}"), spine, &[hash], trusted)).collect()
}

/// Opens the bundle at the root of `fs` and verifies its live epoch.
pub fn open(fs: &dyn Fs) -> Result<Bundle, String> {
    open_trusted(fs, &[])
}

/// Like [`open`], requiring hub receipts to be signed by one of `trusted`.
pub fn open_trusted(fs: &dyn Fs, trusted: &[&str]) -> Result<Bundle, String> {
    let m = load(fs, "manifest.toml", "manifest")?;
    let n = whole(&m, "manifest.toml", "active_epoch")?;
    let want = hash_of(&m, "manifest.toml", &["active_epoch_hash"])?;
    let b = verify_epoch_trusted(fs, n, trusted)?;
    if b.epoch_hash != want {
        return Err(format!("{}: hash is {}, manifest.toml says {want}", epoch_path(n), b.epoch_hash));
    }
    Ok(b)
}

/// Verifies epoch `n` whether it is live or not (before rolling back to it, say):
/// its chain to genesis, every craft, handbook and listed receipt.
pub fn verify_epoch(fs: &dyn Fs, n: u64) -> Result<Bundle, String> {
    verify_epoch_trusted(fs, n, &[])
}

/// Like [`verify_epoch`], requiring hub receipts to be signed by one of `trusted`.
pub fn verify_epoch_trusted(fs: &dyn Fs, n: u64, trusted: &[&str]) -> Result<Bundle, String> {
    let m = load(fs, "manifest.toml", "manifest")?;
    let path = epoch_path(n);
    let doc = epoch(fs, n)?;
    let got = content_hash(&doc)?;
    // Walk the whole ancestor chain back to genesis, checking every link.
    let mut cur_doc = doc.clone();
    let mut cur_path = path.clone();
    while cur_doc.get("parent").is_some() {
        let parent = whole(&cur_doc, &cur_path, "parent")?;
        let cur_n = whole(&cur_doc, &cur_path, "epoch")?;
        if parent >= cur_n {
            return Err(format!("{cur_path}: parent is not an earlier epoch"));
        }
        if content_hash(&epoch(fs, parent)?)? != hash_of(&cur_doc, &cur_path, &["parent_hash"])? {
            return Err(format!("{cur_path}: parent hash does not match epoch {parent}"));
        }
        cur_path = epoch_path(parent);
        cur_doc = epoch(fs, parent)?;
    }
    let spine = Spine {
        model_id: text(&doc, &path, &["spine", "model_id"])?.into(),
        hash: hash_of(&doc, &path, &["spine", "hash"])?.into(),
        quantization: doc.get("spine").and_then(|s| s.get("quantization")).and_then(|q| q.str()).unwrap_or("").into(),
    };
    let listed_receipts: Vec<Value> = doc.get("receipts").and_then(|c| c.arr()).map(|a| a.to_vec()).unwrap_or_default();
    let mut crafts: Vec<Craft> = Vec::new();
    for r in doc.get("crafts").and_then(|c| c.arr()).unwrap_or(&[]) {
        let name = text(r, &path, &["name"])?;
        let dir = match r.get("path").and_then(|p| p.str()) {
            Some(p) => p.to_string(),
            None => format!("crafts/{name}.craft"),
        };
        if !safe(&dir) {
            return Err(format!("{path}: craft {name}: {dir} is not a path inside the bundle"));
        }
        if crafts.iter().any(|c| c.name == name) {
            return Err(format!("{path}: craft {name} is listed twice"));
        }
        let hash = hash_of(r, &path, &["hash"])?;
        let craft = verify_craft_for_epoch(fs, &dir, hash, &spine.hash, Some(r), &listed_receipts, trusted)?;
        let receipts = craft_receipts(fs, &dir, hash, &spine.hash, trusted);
        let cpath = format!("{dir}/craft.toml");
        if text(&craft, &cpath, &["name"])? != name {
            return Err(format!("{cpath}: is not the craft {name}"));
        }
        if text(&craft, &cpath, &["version"])? != text(r, &path, &["version"])? {
            return Err(format!("{cpath}: version does not match {path}"));
        }
        let router = craft.get("router");
        crafts.push(Craft {
            name: name.into(),
            version: text(&craft, &cpath, &["version"])?.into(),
            kind: text(&craft, &cpath, &["kind"])?.into(),
            hash: hash.into(),
            mount: r.get("mount").and_then(|m| m.str()).unwrap_or("on_demand").into(),
            weights: craft.get("files").and_then(|f| f.arr()).unwrap_or(&[]).iter().filter(|f| f.get("role").and_then(|r| r.str()).unwrap_or("weights") == "weights").filter_map(|f| f.get("path").and_then(|p| p.str())).map(String::from).collect(),
            domains: strings(router.and_then(|r| r.get("domains"))),
            keywords: strings(router.and_then(|r| r.get("keywords"))),
            exclusive_group: router.and_then(|r| r.get("exclusive_group")).and_then(|g| g.str()).unwrap_or("").into(),
            receipts,
            dir,
            doc: craft,
        });
    }
    let mut handbooks = Vec::new();
    for r in doc.get("handbooks").and_then(|c| c.arr()).unwrap_or(&[]) {
        let name = text(r, &path, &["name"])?;
        if handbooks.iter().any(|(n, _): &(String, String)| n.as_str() == name) {
            return Err(format!("{path}: handbook {name} is listed twice"));
        }
        let dir = match r.get("path").and_then(|p| p.str()) {
            Some(p) => p.to_string(),
            None => format!("handbooks/{name}.handbook"),
        };
        if !safe(&dir) {
            return Err(format!("{path}: handbook {name}: {dir} is not a path inside the bundle"));
        }
        if tree_hash(fs, &dir)? != hash_of(r, &path, &["hash"])? {
            return Err(format!("{dir}: does not match the hash in {path}"));
        }
        handbooks.push((name.to_string(), dir));
    }
    for r in listed_receipts.iter() {
        // A receipt the epoch names without a path is kept elsewhere (a hub).
        if let Some(p) = r.get("path").and_then(|p| p.str()) {
            if !safe(p) {
                return Err(format!("{path}: receipt {p} is not a path inside the bundle"));
            }
            let want = hash_of(r, &path, &["hash"])?;
            let mut subjects: Vec<&str> = crafts.iter().map(|c| c.hash.as_str()).collect();
            subjects.push(&spine.hash);
            let got = read_receipt(fs, p, &spine.hash, &subjects, trusted);
            got.verified?;
            if got.hash != want {
                return Err(format!("{p}: receipt hash is {}, the epoch says {want}", got.hash));
            }
        }
    }
    let previous_epoch = m.get("previous_epoch").and_then(|v| v.int()).filter(|n| *n >= 0).map(|n| n as u64);
    Ok(Bundle { name: text(&m, "manifest.toml", &["bundle"])?.into(), epoch: n, epoch_hash: got, previous_epoch, spine, crafts, handbooks, doc })
}
