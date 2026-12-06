// SPDX-License-Identifier: Apache-2.0
//! Handbooks: exact reference data read from the bundle at use time, never
//! trained into weights.
//!
//! v0.1 has no handbook schema. A handbook is a folder of `.json`, `.toml` and
//! `.md`/`.txt` files whose tree hash the epoch pins. Structured files are
//! addressed by dotted key; text is searched. The same keys, lookups and
//! search hits, in the same order, as the Python harness's `Handbook`
//! (tests/data/handbook_cases.json holds the shared cases).

use crate::bundle::{tree_hash, Bundle, Fs};
use crate::value::{parse_json, Value};
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

/// One handbook, loaded.
#[derive(Clone, Debug, PartialEq)]
pub struct Handbook {
    pub name: String,
    /// Its folder, relative to the bundle's root.
    pub dir: String,
    /// Each `.json` and `.toml` file by key: its path without the extension,
    /// `/` written as `.` (`abi/sysv.toml` is `abi.sysv`).
    pub tables: Vec<(String, Value)>,
    /// Each `.md` and `.txt` file by the same kind of key.
    pub texts: Vec<(String, String)>,
}

/// A file's key and extension, as Python's `Path.suffix` splits them.
fn key_of(path: &str) -> (String, &str) {
    let (folder, name) = match path.rfind('/') {
        Some(i) => (&path[..=i], &path[i + 1..]),
        None => ("", path),
    };
    let (stem, ext) = match name.rfind('.') {
        Some(i) if i > 0 && i + 1 < name.len() => (&name[..i], &name[i..]),
        _ => (name, ""),
    };
    (format!("{folder}{stem}").replace('/', "."), ext)
}

fn put<T>(list: &mut Vec<(String, T)>, key: String, value: T) {
    match list.iter_mut().find(|(k, _)| *k == key) {
        Some(slot) => slot.1 = value,
        None => list.push((key, value)),
    }
}

/// A float as Python prints it (`1.0`, `0.25`, `1e-05`, `1.5e+300`).
fn py_float(x: f64) -> String {
    if x.is_nan() {
        return "nan".into();
    }
    if x.is_infinite() {
        return if x > 0.0 { "inf".into() } else { "-inf".into() };
    }
    let sign = if x.is_sign_negative() { "-" } else { "" };
    if x == 0.0 {
        return format!("{sign}0.0");
    }
    let sci = format!("{:e}", x.abs());
    let (mant, exp) = sci.split_once('e').unwrap_or((&sci, "0"));
    let digits: String = mant.chars().filter(|c| *c != '.').collect();
    let e: i32 = exp.parse().unwrap_or(0);
    let k = digits.len() as i32;
    if (-4..16).contains(&e) {
        if e < 0 {
            format!("{sign}0.{}{digits}", "0".repeat((-e - 1) as usize))
        } else if k <= e + 1 {
            format!("{sign}{digits}{}.0", "0".repeat((e + 1 - k) as usize))
        } else {
            format!("{sign}{}.{}", &digits[..(e + 1) as usize], &digits[(e + 1) as usize..])
        }
    } else {
        let m = if k > 1 { format!("{}.{}", &digits[..1], &digits[1..]) } else { digits };
        format!("{sign}{m}e{}{:02}", if e < 0 { "-" } else { "+" }, e.abs())
    }
}

/// A leaf value as text, the way Python's `str` shows it.
fn py_str(v: &Value) -> String {
    match v {
        Value::Null => "None".into(),
        Value::Bool(true) => "True".into(),
        Value::Bool(false) => "False".into(),
        Value::Int(i) => format!("{i}"),
        Value::Float(f) => py_float(*f),
        Value::Str(s) => s.clone(),
        Value::Arr(_) | Value::Obj(_) => String::new(),
    }
}

/// Lines as Python's `str.splitlines` cuts them.
fn lines(text: &str) -> Vec<&str> {
    let (mut out, mut start, mut chars) = (Vec::new(), 0, text.char_indices().peekable());
    while let Some((i, c)) = chars.next() {
        if matches!(c, '\n' | '\r' | '\u{b}' | '\u{c}' | '\u{1c}' | '\u{1d}' | '\u{1e}' | '\u{85}' | '\u{2028}' | '\u{2029}') {
            out.push(&text[start..i]);
            start = i + c.len_utf8();
            if c == '\r' {
                if let Some(&(j, '\n')) = chars.peek() {
                    chars.next();
                    start = j + 1;
                }
            }
        }
    }
    if start < text.len() {
        out.push(&text[start..]);
    }
    out
}

/// Python's `str.strip`.
fn strip(s: &str) -> &str {
    s.trim_matches(|c: char| c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c))
}

impl Handbook {
    /// Reads the handbook in `dir`. With `expect_hash`, its tree hash must be that.
    pub fn load(fs: &dyn Fs, name: &str, dir: &str, expect_hash: Option<&str>) -> Result<Handbook, String> {
        if let Some(want) = expect_hash {
            if tree_hash(fs, dir)? != want {
                return Err(format!("handbook {name} does not match its hash"));
            }
        }
        let mut paths: Vec<String> = fs.files(dir)?.into_iter().filter(|p| !p.split('/').any(|part| part.starts_with('.'))).collect();
        // Folder by folder, as Python sorts paths.
        paths.sort_by(|a, b| a.split('/').cmp(b.split('/')));
        let mut hb = Handbook { name: name.into(), dir: dir.into(), tables: Vec::new(), texts: Vec::new() };
        for p in paths {
            let (key, ext) = key_of(&p);
            if !matches!(ext, ".json" | ".toml" | ".md" | ".txt") {
                continue;
            }
            let full = format!("{dir}/{p}");
            let bytes = fs.read(&full)?;
            let text = core::str::from_utf8(&bytes).map_err(|_| format!("{full}: not UTF-8"))?;
            match ext {
                ".json" => put(&mut hb.tables, key, parse_json(text).map_err(|e| format!("{full}: {e}"))?),
                ".toml" => put(&mut hb.tables, key, crate::toml::parse(text).map_err(|e| format!("{full}: {e}"))?),
                _ => put(&mut hb.texts, key, text.to_string()),
            }
        }
        Ok(hb)
    }

    /// Exact lookup: `<file>.<key>.<key>`, e.g. `sysv.registers.rdi.width`;
    /// a number picks an item of a list. `None` when there is no such value
    /// (or it is null).
    pub fn get(&self, key: &str) -> Option<&Value> {
        let parts: Vec<&str> = key.split('.').collect();
        for i in (1..=parts.len()).rev() {
            let file = parts[..i].join(".");
            let Some(mut cur) = self.tables.iter().find(|(k, _)| *k == file).map(|(_, v)| v).filter(|v| **v != Value::Null) else { continue };
            let mut found = true;
            for part in &parts[i..] {
                let next = match cur {
                    Value::Obj(_) => cur.get(part),
                    Value::Arr(a) if !part.is_empty() && part.bytes().all(|c| c.is_ascii_digit()) => part.parse::<usize>().ok().and_then(|n| a.get(n)),
                    _ => None,
                };
                match next {
                    Some(v) => cur = v,
                    None => {
                        found = false;
                        break;
                    }
                }
            }
            if found && *cur != Value::Null {
                return Some(cur);
            }
        }
        None
    }

    /// Case-insensitive search over leaf keys, leaf values and lines of text.
    /// Returns up to `limit` `(key, value)` pairs: tables first, in file order;
    /// a text hit's key is `<file>:<line number>`.
    pub fn search(&self, term: &str, limit: usize) -> Vec<(String, String)> {
        fn walk(prefix: &str, v: &Value, t: &str, limit: usize, hits: &mut Vec<(String, String)>) {
            if hits.len() >= limit {
                return;
            }
            match v {
                Value::Obj(o) => o.iter().for_each(|(k, x)| walk(&format!("{prefix}.{k}"), x, t, limit, hits)),
                Value::Arr(a) => a.iter().enumerate().for_each(|(i, x)| walk(&format!("{prefix}.{i}"), x, t, limit, hits)),
                leaf => {
                    let text = py_str(leaf);
                    if prefix.to_lowercase().contains(t) || text.to_lowercase().contains(t) {
                        hits.push((prefix.into(), text));
                    }
                }
            }
        }
        let t = term.to_lowercase();
        let mut hits = Vec::new();
        for (k, v) in &self.tables {
            walk(k, v, &t, limit, &mut hits);
        }
        for (k, text) in &self.texts {
            for (n, line) in lines(text).into_iter().enumerate() {
                if hits.len() >= limit {
                    break;
                }
                if line.to_lowercase().contains(&t) {
                    hits.push((format!("{k}:{}", n + 1), strip(line).to_string()));
                }
            }
        }
        hits.truncate(limit);
        hits
    }
}

/// Every handbook of a verified bundle's live epoch.
pub fn load_handbooks(fs: &dyn Fs, bundle: &Bundle) -> Result<Vec<Handbook>, String> {
    let refs = bundle.doc.get("handbooks").and_then(|h| h.arr()).unwrap_or(&[]);
    bundle
        .handbooks
        .iter()
        .map(|(name, dir)| {
            let hash = refs.iter().find(|r| r.get("name").and_then(|n| n.str()) == Some(name)).and_then(|r| r.get("hash")).and_then(|h| h.str());
            Handbook::load(fs, name, dir, hash)
        })
        .collect()
}

/// The epoch reference for a handbook folder that already sits inside the
/// bundle: `{name, version, hash, path}`, ready for `promote::Change::add_handbooks`.
pub fn handbook_ref(fs: &dyn Fs, name: &str, version: &str, dir: &str) -> Result<Value, String> {
    Ok(Value::Obj(alloc::vec![
        ("name".to_string(), Value::Str(name.into())),
        ("version".into(), Value::Str(version.into())),
        ("hash".into(), Value::Str(tree_hash(fs, dir)?)),
        ("path".into(), Value::Str(dir.into())),
    ]))
}
