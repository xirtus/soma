// SPDX-License-Identifier: Apache-2.0
//! Community craft hub v0 (CONTRACT.md, "Community sharing").
//!
//! A hub is a folder. It runs on one machine with no hosted service:
//!
//! - [`store`] takes submissions (intake: author signature, craft hash, every
//!   file, data-only formats, a base the hub hosts), keeps per-craft state,
//!   channels (`canary`, `beta`, `stable`) and a signed revocation list.
//! - [`run`] re-runs eval suites against the pinned base, bare and with the
//!   craft mounted, inside a sandbox with no network, checks the author's own
//!   claims reproduce, and issues signed receipts with `attestation.level = "hub"`.
//! - [`sign`] is the contract's Ed25519 scheme.
//! - [`net`] serves the hub's `public/` folder over HTTP, read-only.
//! - [`pull`] is the client side: fetch a craft from a hub folder or URL, check
//!   it against pinned hub keys and the revocation list, and stage it in a
//!   bundle, where the node's own gate still decides (rule 6).
//!
//! `public/` is static and self-verifying (craft hashes, signed receipts, a
//! signed revocation list), so it can be mirrored by any file server.

pub mod config;
pub mod net;
pub mod pull;
pub mod replay_proof;
pub mod run;
pub mod sign;
pub mod store;

use soma_core::value::Value;

/// Builds a table from key/value pairs.
pub fn obj(pairs: Vec<(&str, Value)>) -> Value {
    Value::Obj(pairs.into_iter().map(|(k, v)| (k.to_string(), v)).collect())
}

pub fn s(v: impl Into<String>) -> Value {
    Value::Str(v.into())
}

/// Follows `keys` and returns the string there, or "".
pub fn str_at<'a>(v: &'a Value, keys: &[&str]) -> &'a str {
    let mut cur = Some(v);
    for k in keys {
        cur = cur.and_then(|c| c.get(k));
    }
    cur.and_then(|c| c.str()).unwrap_or("")
}

/// Sets `key` in a table, replacing an existing entry.
pub fn set(v: &mut Value, key: &str, val: Value) {
    if let Value::Obj(o) = v {
        if let Some(e) = o.iter_mut().find(|(k, _)| k == key) {
            e.1 = val;
        } else {
            o.push((key.to_string(), val));
        }
    }
}

pub fn remove(v: &mut Value, key: &str) {
    if let Value::Obj(o) = v {
        o.retain(|(k, _)| k != key);
    }
}

/// The hex digits of a `blake3:` hash (used as folder names).
/// A craft.toml this hub reads: `soma.craft/0.1`, or `soma.craft/0.2` that passes
/// the frozen contract's schema and rules (`lora-targets` and the rest).
pub fn check_craft_doc(doc: &Value) -> Result<(), String> {
    match str_at(doc, &["schema"]) {
        "soma.craft/0.1" => Ok(()),
        "soma.craft/0.2" => soma_core::contract::validate(doc, false).map(|_| ()),
        "" => Err("no schema field".into()),
        other => Err(format!("schema is {other}; this hub reads soma.craft/0.1 and soma.craft/0.2")),
    }
}

pub fn hex_of(hash: &str) -> Result<&str, String> {
    match hash.strip_prefix("blake3:") {
        Some(h) if h.len() == 64 && h.bytes().all(|c| matches!(c, b'0'..=b'9' | b'a'..=b'f')) => Ok(h),
        _ => Err(format!("{hash}: not a blake3 hash")),
    }
}

/// Accepts `blake3:<hex>` or bare hex.
pub fn norm_hash(h: &str) -> Result<String, String> {
    let full = if h.starts_with("blake3:") { h.to_string() } else { format!("blake3:{h}") };
    hex_of(&full)?;
    Ok(full)
}

pub fn read_json(path: &std::path::Path) -> Result<Value, String> {
    let t = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    soma_core::value::parse_json(&t).map_err(|e| format!("{}: {e}", path.display()))
}

/// Writes canonical JSON (what gets hashed) atomically.
pub fn write_json(path: &std::path::Path, v: &Value) -> Result<(), String> {
    let mut text = v.canonical()?;
    text.push('\n');
    write_atomic(path, text.as_bytes())
}

pub fn write_atomic(path: &std::path::Path, bytes: &[u8]) -> Result<(), String> {
    use std::io::Write;
    let dir = path.parent().ok_or_else(|| format!("{}: no folder", path.display()))?;
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("file");
    let tmp = dir.join(format!(".{name}.{}.tmp", std::process::id()));
    let r = (|| {
        let mut f = std::fs::File::create(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
        std::fs::rename(&tmp, path)
    })();
    if let Err(e) = r {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!("{}: {e}", path.display()));
    }
    Ok(())
}

/// Copies a folder tree (regular files and folders only; links are refused).
pub fn copy_tree(from: &std::path::Path, to: &std::path::Path) -> Result<(), String> {
    std::fs::create_dir_all(to).map_err(|e| format!("{}: {e}", to.display()))?;
    for e in std::fs::read_dir(from).map_err(|e| format!("{}: {e}", from.display()))? {
        let e = e.map_err(|e| e.to_string())?;
        let t = e.file_type().map_err(|e| e.to_string())?;
        let dst = to.join(e.file_name());
        if t.is_symlink() {
            return Err(format!("{}: symbolic links are not allowed", e.path().display()));
        } else if t.is_dir() {
            copy_tree(&e.path(), &dst)?;
        } else if t.is_file() {
            std::fs::copy(e.path(), &dst).map_err(|err| format!("{}: {err}", e.path().display()))?;
        }
    }
    Ok(())
}

/// Splits a command template into words: whitespace separates, single and
/// double quotes group, backslash escapes outside single quotes.
pub fn split_words(t: &str) -> Result<Vec<String>, String> {
    let (mut out, mut cur, mut any) = (Vec::new(), String::new(), false);
    let mut it = t.chars();
    while let Some(c) = it.next() {
        match c {
            '\'' => {
                any = true;
                loop {
                    match it.next() {
                        Some('\'') => break,
                        Some(c) => cur.push(c),
                        None => return Err(format!("unclosed quote in: {t}")),
                    }
                }
            }
            '"' => {
                any = true;
                loop {
                    match it.next() {
                        Some('"') => break,
                        Some('\\') => cur.push(it.next().ok_or("trailing backslash")?),
                        Some(c) => cur.push(c),
                        None => return Err(format!("unclosed quote in: {t}")),
                    }
                }
            }
            '\\' => {
                any = true;
                cur.push(it.next().ok_or("trailing backslash")?);
            }
            c if c.is_whitespace() => {
                if any {
                    out.push(std::mem::take(&mut cur));
                    any = false;
                }
            }
            c => {
                any = true;
                cur.push(c);
            }
        }
    }
    if any {
        out.push(cur);
    }
    Ok(out)
}

/// Replaces `{name}` placeholders in one word.
pub fn fill(word: &str, vars: &[(&str, &str)]) -> String {
    let mut w = word.to_string();
    for (k, v) in vars {
        w = w.replace(&format!("{{{k}}}"), v);
    }
    w
}

/// Seconds since the Unix epoch for an RFC 3339 UTC time as `host::now` writes it.
pub fn parse_time(t: &str) -> Option<i64> {
    let b = t.as_bytes();
    if b.len() < 20 || b[4] != b'-' || b[10] != b'T' {
        return None;
    }
    let n = |r: std::ops::Range<usize>| t.get(r).and_then(|x| x.parse::<i64>().ok());
    let (y, m, d, hh, mm, ss) = (n(0..4)?, n(5..7)?, n(8..10)?, n(11..13)?, n(14..16)?, n(17..19)?);
    let y2 = if m <= 2 { y - 1 } else { y };
    let era = y2.div_euclid(400);
    let yoe = y2 - era * 400;
    let mp = if m > 2 { m - 3 } else { m + 9 };
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + doe - 719_468;
    Some(days * 86400 + hh * 3600 + mm * 60 + ss)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn words() {
        assert_eq!(split_words(r#"a 'b c' "d\"e" f\ g"#).unwrap(), vec!["a", "b c", "d\"e", "f g"]);
        assert_eq!(split_words("x ''").unwrap(), vec!["x", ""]);
    }
    #[test]
    fn time_roundtrip() {
        let now = soma_core::host::now();
        let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs() as i64;
        assert!((parse_time(&now).unwrap() - secs).abs() <= 2);
        assert_eq!(parse_time("1970-01-01T00:00:00Z"), Some(0));
        assert_eq!(parse_time("2000-03-01T00:00:00Z"), Some(951868800));
    }
}
