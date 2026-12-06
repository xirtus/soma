// SPDX-License-Identifier: Apache-2.0
//! The experience log: what was asked, what was mounted, what happened, what
//! the verifier said. One JSON object a line in `experience/YYYY-MM-DD.jsonl`,
//! the same records the Python harness writes, so either side reads the other's.
//! It stays on the machine that wrote it; it is the raw material for training.

use crate::epoch::FsMut;
use crate::bundle::Fs;
use crate::value::{parse_json, Value};
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

/// The kinds of record.
pub const KINDS: [&str; 6] = ["turn", "tool", "verdict", "feedback", "flip", "note"];

#[derive(Clone, Debug, PartialEq)]
pub struct Record {
    /// Unique (the harness uses 32 hex digits; `host::new_id` makes one).
    pub id: String,
    /// RFC 3339 UTC; its date names the file.
    pub ts: String,
    pub kind: String,
    pub session: String,
    pub data: Value,
    /// The live epoch when it happened.
    pub epoch: Option<u64>,
    /// Hashes of the crafts that were mounted.
    pub crafts: Vec<String>,
    /// An earlier record this one is about (a verdict's turn).
    pub reference: Option<String>,
}

impl Record {
    pub fn to_json(&self) -> Result<String, String> {
        let mut o = alloc::vec![
            ("id".to_string(), Value::Str(self.id.clone())),
            ("ts".into(), Value::Str(self.ts.clone())),
            ("kind".into(), Value::Str(self.kind.clone())),
            ("session".into(), Value::Str(self.session.clone())),
            ("data".into(), self.data.clone()),
        ];
        if let Some(e) = self.epoch {
            o.push(("epoch".into(), Value::Int(e as i64)));
        }
        if !self.crafts.is_empty() {
            o.push(("crafts".into(), Value::Arr(self.crafts.iter().cloned().map(Value::Str).collect())));
        }
        if let Some(r) = &self.reference {
            o.push(("ref".into(), Value::Str(r.clone())));
        }
        Value::Obj(o).canonical()
    }

    pub fn from_json(v: &Value) -> Option<Record> {
        let s = |k: &str| v.get(k).and_then(|x| x.str()).map(String::from);
        Some(Record {
            id: s("id")?,
            ts: s("ts")?,
            kind: s("kind")?,
            session: s("session").unwrap_or_default(),
            data: v.get("data").cloned().unwrap_or(Value::Obj(Vec::new())),
            epoch: v.get("epoch").and_then(|x| x.int()).filter(|x| *x >= 0).map(|x| x as u64),
            crafts: v.get("crafts").and_then(|x| x.arr()).map(|a| a.iter().filter_map(|c| c.str()).map(String::from).collect()).unwrap_or_default(),
            reference: s("ref"),
        })
    }
}

/// Adds a record to the bundle's log (`experience/<date>.jsonl`).
pub fn append(fs: &dyn FsMut, rec: &Record) -> Result<(), String> {
    if !KINDS.contains(&rec.kind.as_str()) {
        return Err(format!("unknown experience kind {:?}", rec.kind));
    }
    let day = rec.ts.get(..10).filter(|d| d.len() == 10 && d.bytes().enumerate().all(|(i, c)| if i == 4 || i == 7 { c == b'-' } else { c.is_ascii_digit() })).ok_or_else(|| format!("{}: not an RFC 3339 time", rec.ts))?;
    if rec.id.is_empty() {
        return Err("a record needs an id".into());
    }
    let mut line = rec.to_json()?;
    line.push('\n');
    fs.append(&format!("experience/{day}.jsonl"), line.as_bytes())
}

/// Which records to read; empty fields match everything.
#[derive(Clone, Debug, Default)]
pub struct Filter<'a> {
    pub kind: &'a str,
    pub session: &'a str,
    /// RFC 3339; records at or after it.
    pub since: &'a str,
}

/// Records oldest file first, in the order written. Lines that do not parse
/// (a torn last line after a crash) are skipped.
pub fn read(fs: &dyn Fs, f: &Filter<'_>) -> Result<Vec<Record>, String> {
    let mut files: Vec<String> = match fs.files("experience") {
        Ok(v) => v.into_iter().filter(|p| !p.contains('/') && p.ends_with(".jsonl")).collect(),
        Err(_) => return Ok(Vec::new()),
    };
    files.sort();
    let mut out = Vec::new();
    for name in files {
        if !f.since.is_empty() && name.trim_end_matches(".jsonl") < f.since.get(..10).unwrap_or(f.since) {
            continue;
        }
        let bytes = fs.read(&format!("experience/{name}"))?;
        let Ok(text) = core::str::from_utf8(&bytes) else { continue };
        for line in text.lines() {
            let Some(r) = parse_json(line.trim()).ok().as_ref().and_then(Record::from_json) else { continue };
            if (!f.kind.is_empty() && r.kind != f.kind) || (!f.session.is_empty() && r.session != f.session) || (!f.since.is_empty() && r.ts.as_str() < f.since) {
                continue;
            }
            out.push(r);
        }
    }
    Ok(out)
}

/// (turn, verdict) pairs: turns a verifier judged, optionally only those that
/// passed (`Some(true)`) or failed. The seed for training data.
pub fn verified_turns(fs: &dyn Fs, passed: Option<bool>, since: &str) -> Result<Vec<(Record, Record)>, String> {
    let turns = read(fs, &Filter { kind: "turn", since, ..Filter::default() })?;
    let mut out = Vec::new();
    for v in read(fs, &Filter { kind: "verdict", since, ..Filter::default() })? {
        let Some(t) = v.reference.as_ref().and_then(|r| turns.iter().find(|t| &t.id == r)) else { continue };
        let ok = v.data.get("passed").map(|p| match p {
            Value::Bool(b) => *b,
            Value::Null => false,
            Value::Int(i) => *i != 0,
            Value::Float(x) => *x != 0.0,
            Value::Str(s) => !s.is_empty(),
            Value::Arr(a) => !a.is_empty(),
            Value::Obj(o) => !o.is_empty(),
        }).unwrap_or(false);
        if passed.is_none_or(|p| p == ok) {
            out.push((t.clone(), v));
        }
    }
    Ok(out)
}
