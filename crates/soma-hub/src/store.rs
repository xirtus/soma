// SPDX-License-Identifier: Apache-2.0
//! The hub folder: intake, per-craft state, channels, revocations, the index.
//!
//! ```text
//! hub/
//! ├── hub.toml
//! ├── private/                    # never served
//! │   ├── hub.key                 # Ed25519 seed (0600)
//! │   ├── crafts/<hex>/state.json # authoritative state, every submission
//! │   ├── crafts/<hex>/craft/     # the submitted .craft, plus hub receipts once verified
//! │   ├── reports/<hex>/          # full eval reports, hidden suites included
//! │   ├── baselines/              # cached bare-base reports per (base, suite)
//! │   └── work/                   # sandbox scratch
//! └── public/                     # static, self-verifying; serve or mirror as-is
//!     ├── hub.json                # hub id + public key
//!     ├── index.json              # signed: every published craft and its channel
//!     ├── revoked.json            # signed: revoked craft hashes
//!     └── crafts/<hex>/{state.json, craft/…, reports/…}
//! ```

use crate::config::Config;
use crate::{hex_of, obj, read_json, s, set, sign, str_at, write_json};
use ed25519_dalek::SigningKey;
use soma_core::bundle::{content_hash, verify_craft};
use soma_core::host::{now, Dir};
use soma_core::value::Value;
use std::path::{Path, PathBuf};

pub const INDEX_SCHEMA: &str = "soma.hub_index/0.2-draft";
pub const REVOKED_SCHEMA: &str = "soma.hub_revocations/0.2-draft";
pub const CHANNELS: [&str; 3] = ["canary", "beta", "stable"];

pub fn channel_rank(c: &str) -> Option<usize> {
    CHANNELS.iter().position(|x| *x == c)
}

pub struct Hub {
    pub cfg: Config,
    pub key: SigningKey,
}

/// Creates a hub folder with a template hub.toml and a new key.
pub fn init(root: &Path, id: &str) -> Result<String, String> {
    if root.join("hub.toml").exists() {
        return Err(format!("{}: already a hub", root.display()));
    }
    std::fs::create_dir_all(root.join("public/crafts")).map_err(|e| e.to_string())?;
    std::fs::create_dir_all(root.join("private/crafts")).map_err(|e| e.to_string())?;
    let key = sign::new_key(&root.join("private/hub.key"))?;
    let cfg = crate::config::TEMPLATE.replace("id = \"local-hub\"", &format!("id = \"{id}\""));
    crate::write_atomic(&root.join("hub.toml"), cfg.as_bytes())?;
    let pk = sign::public_key_string(&key);
    write_json(&root.join("public/hub.json"), &obj(vec![("hub", s(id)), ("public_key", s(pk.clone())), ("contract", s("0.2"))]))?;
    let hub = Hub { cfg: Config { id: id.into(), ..placeholder_config(root) }, key };
    hub.write_revoked(&[])?;
    hub.write_index()?;
    Ok(pk)
}

fn placeholder_config(root: &Path) -> Config {
    Config {
        root: root.into(),
        id: String::new(),
        sandbox: "auto".into(),
        allow_unsandboxed: false,
        require_author_signature: true,
        authors: vec![],
        serve: crate::config::Serve { command: String::new(), craft_arg: String::new(), cwd: None, ready_path: String::new(), startup_timeout_s: 0, model: String::new() },
        bases: vec![],
        suites: vec![],
        canary_hours: 24.0,
        beta_hours: 72.0,
        reproduce_k: 2.0,
        listen: String::new(),
    }
}

impl Hub {
    pub fn open(root: &Path) -> Result<Hub, String> {
        let cfg = Config::load(root)?;
        let key = sign::load_key(&root.join("private/hub.key"))?;
        Ok(Hub { cfg, key })
    }

    pub fn root(&self) -> &Path {
        &self.cfg.root
    }
    pub fn public_key(&self) -> String {
        sign::public_key_string(&self.key)
    }
    pub fn private_dir(&self, hash: &str) -> Result<PathBuf, String> {
        Ok(self.root().join("private/crafts").join(hex_of(hash)?))
    }
    pub fn public_dir(&self, hash: &str) -> Result<PathBuf, String> {
        Ok(self.root().join("public/crafts").join(hex_of(hash)?))
    }

    pub fn state(&self, hash: &str) -> Result<Value, String> {
        read_json(&self.private_dir(hash)?.join("state.json"))
    }

    pub fn save_state(&self, st: &Value) -> Result<(), String> {
        let hash = str_at(st, &["hash"]).to_string();
        write_json(&self.private_dir(&hash)?.join("state.json"), st)?;
        if self.public_dir(&hash)?.join("state.json").exists() {
            write_json(&self.public_dir(&hash)?.join("state.json"), &public_state(st))?;
            self.write_index()?;
        }
        Ok(())
    }

    pub fn revoked(&self) -> Result<Vec<(String, String)>, String> {
        let doc = read_json(&self.root().join("public/revoked.json"))?;
        Ok(doc.get("revoked").and_then(|r| r.arr()).unwrap_or(&[]).iter().map(|e| (str_at(e, &["hash"]).to_string(), str_at(e, &["reason"]).to_string())).collect())
    }

    fn write_revoked(&self, list: &[(String, String)]) -> Result<(), String> {
        let entries = list.iter().map(|(h, r)| obj(vec![("hash", s(h.clone())), ("reason", s(r.clone()))])).collect();
        let mut doc = obj(vec![("schema", s(REVOKED_SCHEMA)), ("hub", s(self.cfg.id.clone())), ("issued_at", s(now())), ("revoked", Value::Arr(entries))]);
        sign::sign(&mut doc, &self.key)?;
        write_json(&self.root().join("public/revoked.json"), &doc)
    }

    /// Rebuilds and signs public/index.json from every published craft's state.
    pub fn write_index(&self) -> Result<(), String> {
        let dir = self.root().join("public/crafts");
        let mut names: Vec<String> = std::fs::read_dir(&dir).map_err(|e| format!("{}: {e}", dir.display()))?.filter_map(|e| e.ok()).filter_map(|e| e.file_name().into_string().ok()).collect();
        names.sort();
        let mut crafts = Vec::new();
        for n in names {
            let p = dir.join(&n).join("state.json");
            if p.exists() {
                crafts.push(read_json(&p)?);
            }
        }
        let mut doc = obj(vec![("schema", s(INDEX_SCHEMA)), ("hub", s(self.cfg.id.clone())), ("issued_at", s(now())), ("crafts", Value::Arr(crafts))]);
        sign::sign(&mut doc, &self.key)?;
        write_json(&self.root().join("public/index.json"), &doc)
    }

    /// Intake: author signature, craft hash, every declared file and nothing
    /// else, no code-capable formats, a base this hub hosts. Copies the craft
    /// into private/ and returns its hash. Nothing is published yet.
    pub fn submit(&self, src: &Path) -> Result<String, String> {
        let toml_path = src.join("craft.toml");
        let text = std::fs::read_to_string(&toml_path).map_err(|e| format!("{}: {e}", toml_path.display()))?;
        let doc = soma_core::toml::parse(&text).map_err(|e| format!("{}: {e}", toml_path.display()))?;
        crate::check_craft_doc(&doc).map_err(|e| format!("craft.toml: {e}"))?;
        let hash = content_hash(&doc)?;
        let author = match sign::verify(&doc) {
            Ok(k) => k,
            Err(e) if self.cfg.require_author_signature => return Err(format!("craft.toml: {e} (sign it with `soma-hub sign-craft`)")),
            Err(_) => String::new(),
        };
        if !self.cfg.authors.is_empty() && !self.cfg.authors.contains(&author) {
            return Err(format!("author key {author:?} is not one this hub accepts"));
        }
        if self.revoked()?.iter().any(|(h, _)| *h == hash) {
            return Err(format!("{hash} is revoked on this hub"));
        }
        let base_hash = str_at(&doc, &["base", "hash"]).to_string();
        if self.cfg.base(&base_hash).is_none() {
            // v0.2 A1: a compatible base is a claim, and needs its own receipt measured on
            // that base. This hub measures on base.hash only.
            let also = doc.get("compatible").and_then(|c| c.arr()).unwrap_or(&[]).iter().any(|c| self.cfg.base(str_at(c, &["hash"])).is_some());
            let hint = if also { " (it lists a base this hub hosts under [[compatible]], but this hub only measures on base.hash)" } else { "" };
            return Err(format!("built for base {base_hash}, which this hub does not host{hint}"));
        }
        verify_craft(&Dir::new(src), ".", &hash, &base_hash).map_err(|e| format!("intake: {e}"))?;
        let pdir = self.private_dir(&hash)?;
        if let Ok(st) = self.state(&hash) {
            match str_at(&st, &["status"]) {
                "submitted" | "rejected" => {}
                other => return Err(format!("{hash} is already {other} on this hub")),
            }
        }
        let cdir = pdir.join("craft");
        if cdir.exists() {
            std::fs::remove_dir_all(&cdir).map_err(|e| e.to_string())?;
        }
        crate::copy_tree(src, &cdir)?;
        // The copy is what gets measured: check it again.
        verify_craft(&Dir::new(&cdir), ".", &hash, &base_hash).map_err(|e| format!("intake (copy): {e}"))?;
        // Hub receipts are only ever written by the hub.
        if let Ok(rs) = std::fs::read_dir(cdir.join("receipts")) {
            for r in rs.flatten() {
                if r.file_name().to_string_lossy().starts_with("hub-") {
                    let _ = std::fs::remove_file(r.path());
                }
            }
        }
        let router = doc.get("router");
        let list = |k: &str| Value::Arr(router.and_then(|r| r.get(k)).and_then(|v| v.arr()).unwrap_or(&[]).to_vec());
        let base = doc.get("base").cloned().unwrap_or(Value::Null);
        let t = now();
        let st = obj(vec![
            ("hash", s(hash.clone())),
            ("schema", s(str_at(&doc, &["schema"]))),
            ("name", s(str_at(&doc, &["name"]))),
            ("version", s(str_at(&doc, &["version"]))),
            ("kind", s(str_at(&doc, &["kind"]))),
            ("description", s(str_at(&doc, &["description"]))),
            ("license", s(str_at(&doc, &["license"]))),
            ("base", base),
            ("domains", list("domains")),
            ("keywords", list("keywords")),
            ("author_key", s(author)),
            ("status", s("submitted")),
            ("channel", s("")),
            ("channel_since", s("")),
            ("submitted_at", s(t.clone())),
            ("receipts", Value::Arr(vec![])),
            ("reasons", Value::Arr(vec![])),
            ("events", Value::Arr(vec![event(&t, "submitted", "")])),
        ]);
        write_json(&pdir.join("state.json"), &st)?;
        Ok(hash)
    }

    /// Copies a verified craft (with its hub receipts) to public/ and indexes it.
    pub fn publish(&self, hash: &str) -> Result<(), String> {
        let st = self.state(hash)?;
        let src = self.private_dir(hash)?;
        let dst = self.public_dir(hash)?;
        if dst.exists() {
            std::fs::remove_dir_all(&dst).map_err(|e| e.to_string())?;
        }
        crate::copy_tree(&src.join("craft"), &dst.join("craft"))?;
        if src.join("public-reports").exists() {
            crate::copy_tree(&src.join("public-reports"), &dst.join("reports"))?;
        }
        write_json(&dst.join("state.json"), &public_state(&st))?;
        self.write_index()
    }

    /// Moves a craft one channel up, if it has spent long enough where it is.
    pub fn promote(&self, hash: &str) -> Result<String, String> {
        let mut st = self.state(hash)?;
        if str_at(&st, &["status"]) != "verified" {
            return Err(format!("{hash} is {}, not verified", str_at(&st, &["status"])));
        }
        let ch = str_at(&st, &["channel"]).to_string();
        let r = channel_rank(&ch).ok_or("no channel")?;
        let next = *CHANNELS.get(r + 1).ok_or("already stable")?;
        let need_h = if ch == "canary" { self.cfg.canary_hours } else { self.cfg.beta_hours };
        let since = crate::parse_time(str_at(&st, &["channel_since"])).ok_or("channel_since unreadable")?;
        let t = now();
        let held = (crate::parse_time(&t).unwrap_or(0) - since) as f64 / 3600.0;
        if held + 1e-9 < need_h {
            return Err(format!("{ch} for {held:.1} h; {next} needs {need_h} h in {ch}"));
        }
        set(&mut st, "channel", s(next));
        set(&mut st, "channel_since", s(t.clone()));
        push_event(&mut st, &t, "promoted", next);
        self.save_state(&st)?;
        Ok(next.into())
    }

    /// Adds a craft to the signed revocation list; clients refuse it on sync.
    pub fn revoke(&self, hash: &str, reason: &str) -> Result<(), String> {
        let mut list = self.revoked()?;
        if !list.iter().any(|(h, _)| h == hash) {
            list.push((hash.into(), reason.into()));
        }
        self.write_revoked(&list)?;
        if let Ok(mut st) = self.state(hash) {
            let t = now();
            set(&mut st, "status", s("revoked"));
            push_event(&mut st, &t, "revoked", reason);
            self.save_state(&st)?;
        }
        Ok(())
    }

    /// Every craft this hub knows (private view: rejected and pending too).
    pub fn all(&self) -> Result<Vec<Value>, String> {
        let dir = self.root().join("private/crafts");
        let mut out = Vec::new();
        for e in std::fs::read_dir(&dir).map_err(|e| format!("{}: {e}", dir.display()))?.flatten() {
            let p = e.path().join("state.json");
            if p.exists() {
                out.push(read_json(&p)?);
            }
        }
        out.sort_by(|a, b| str_at(a, &["submitted_at"]).cmp(str_at(b, &["submitted_at"])));
        Ok(out)
    }
}

pub fn event(at: &str, what: &str, detail: &str) -> Value {
    obj(vec![("at", s(at)), ("event", s(what)), ("detail", s(detail))])
}

pub fn push_event(st: &mut Value, at: &str, what: &str, detail: &str) {
    let mut ev = st.get("events").and_then(|e| e.arr()).unwrap_or(&[]).to_vec();
    ev.push(event(at, what, detail));
    set(st, "events", Value::Arr(ev));
}

/// What the public index says about a craft (no private paths).
pub fn public_state(st: &Value) -> Value {
    let keep = ["hash", "schema", "name", "version", "kind", "description", "license", "base", "domains", "keywords", "author_key", "status", "channel", "channel_since", "receipts", "reasons", "events"];
    match st {
        Value::Obj(o) => Value::Obj(o.iter().filter(|(k, _)| keep.contains(&k.as_str())).cloned().collect()),
        v => v.clone(),
    }
}

/// Search over index entries: `q` matches name, description, domains or
/// keywords (case-insensitive); `base` is a base hash; `channel` is the lowest
/// channel accepted.
pub fn matches(e: &Value, q: &str, base: &str, channel: &str, include_revoked: bool) -> bool {
    if !include_revoked && str_at(e, &["status"]) != "verified" {
        return false;
    }
    if !base.is_empty() && str_at(e, &["base", "hash"]) != base {
        return false;
    }
    if !channel.is_empty() {
        match (channel_rank(channel), channel_rank(str_at(e, &["channel"]))) {
            (Some(want), Some(have)) if have >= want => {}
            _ => return false,
        }
    }
    if q.is_empty() {
        return true;
    }
    let q = q.to_lowercase();
    let mut hay = format!("{} {}", str_at(e, &["name"]), str_at(e, &["description"]));
    for k in ["domains", "keywords"] {
        for v in e.get(k).and_then(|v| v.arr()).unwrap_or(&[]) {
            hay.push(' ');
            hay.push_str(v.str().unwrap_or(""));
        }
    }
    let hay = hay.to_lowercase();
    q.split_whitespace().all(|w| hay.contains(w))
}
