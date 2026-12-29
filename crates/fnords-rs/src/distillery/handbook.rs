// SPDX-License-Identifier: Apache-2.0
//! Stream A: build a `.handbook` of exact facts, each carrying the evidence that let it in.
//!
//! Two origins for a candidate fact:
//! - `source`: the teacher structures text we hand it (repo files, datasheets, tool output)
//! - `teacher_proposed`: the teacher answers from its own weights
//!
//! Neither is trusted. A fact is sealed only at the level its checks earned:
//! - `verified`: its quote is verbatim in a hashed source file and contains the value, or a
//!   per-entry command (compile, probe) exited 0
//! - `consistent`: the teacher gave the same answer across independent samples. Models can be
//!   consistently wrong, so this is excluded unless the caller opts in.
//! - `unverified`: everything else. Never sealed; written beside the handbook for a human.

use super::py::{self, Dumps, Py};
use super::teacher::{Ask, Teacher};
use anyhow::{bail, Context as _, Result};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Level {
    Unverified,
    Consistent,
    Verified,
}

impl Level {
    pub fn as_str(self) -> &'static str {
        match self {
            Level::Unverified => "unverified",
            Level::Consistent => "consistent",
            Level::Verified => "verified",
        }
    }
    pub fn parse(s: &str) -> Result<Level> {
        Ok(match s {
            "unverified" => Level::Unverified,
            "consistent" => Level::Consistent,
            "verified" => Level::Verified,
            _ => bail!("unknown level {s:?}"),
        })
    }
}

pub const EXTRACT_SYSTEM: &str = "You extract exact reference facts from the text you are given. Use only that text. \
Reply with a JSON array of objects {\"key\": dotted.lower_snake.path, \"value\": string|number|bool, \
\"quote\": the exact contiguous span of the text that states the value}. \
Skip anything the text does not state outright. No prose.";
pub const PROPOSE_SYSTEM: &str = "Answer with one JSON object {\"value\": string|number|bool}. Give only the exact value asked for. \
If you are not certain, reply {\"value\": null}.";

#[derive(Clone, Debug, PartialEq)]
pub struct Check {
    pub kind: String,
    pub passed: bool,
    pub detail: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Entry {
    pub key: String,
    pub value: Py,
    /// "source" | "teacher_proposed"
    pub origin: String,
    pub quote: String,
    /// path of the source file, as it was passed in
    pub source: String,
    pub checks: Vec<Check>,
    pub level: Level,
}

impl Entry {
    pub fn new(key: &str, value: Py, origin: &str) -> Entry {
        Entry { key: key.into(), value, origin: origin.into(), quote: String::new(), source: String::new(), checks: Vec::new(), level: Level::Unverified }
    }
    pub fn quoted(mut self, quote: &str, source: &str) -> Entry {
        self.quote = quote.into();
        self.source = source.into();
        self
    }
    pub fn at(mut self, level: Level) -> Entry {
        self.level = level;
        self
    }
    pub fn add_check(&mut self, kind: &str, passed: bool, detail: &str) {
        self.checks.push(Check { kind: kind.into(), passed, detail: detail.into() });
    }

    /// `dataclasses.asdict(entry)`, optionally without `key` and `value` (the evidence record).
    pub fn to_py(&self, evidence_only: bool) -> Py {
        let checks = self.checks.iter().map(|c| Py::dict([("kind", Py::str(&c.kind)), ("passed", Py::Bool(c.passed)), ("detail", Py::str(&c.detail))]));
        let mut items = Vec::new();
        if !evidence_only {
            items.push(("key", Py::str(&self.key)));
            items.push(("value", self.value.clone()));
        }
        items.extend([
            ("origin", Py::str(&self.origin)),
            ("quote", Py::str(&self.quote)),
            ("source", Py::str(&self.source)),
            ("checks", Py::List(checks.collect())),
            ("level", Py::str(self.level.as_str())),
        ]);
        Py::dict(items)
    }
}

/// Case, whitespace and markdown emphasis marks do not count as differences.
pub fn norm(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut in_space = false;
    for c in s.chars().filter(|c| *c != '`' && *c != '*') {
        if py::is_space(c) {
            in_space = true;
        } else {
            if in_space {
                out.push(' ');
            }
            in_space = false;
            out.push(c);
        }
    }
    if in_space {
        out.push(' ');
    }
    py::strip(&out).to_lowercase()
}

pub fn norm_quote(s: &str) -> String {
    py::strip(norm(s).trim_end_matches(['.', ' ', '…'])).to_string()
}

/// Every complete JSON object in the text, in order. Survives a reply cut off mid-array.
pub fn parse_objects(text: &str) -> Vec<Py> {
    let mut out = Vec::new();
    let mut i = text.find('{');
    while let Some(at) = i {
        let next_from = match py::raw_decode(text, at) {
            Some((obj, end)) => {
                out.push(obj);
                end
            }
            None => at + 1,
        };
        i = text[next_from..].find('{').map(|j| next_from + j);
    }
    out
}

/// 'Hash format' -> 'hash_format'. Small teachers write prose keys; dots still separate levels.
pub fn slug_key(key: &str) -> String {
    let parts: Vec<String> = key
        .split('.')
        .map(|p| {
            let mut s = String::new();
            let mut gap = false;
            for c in p.to_lowercase().chars() {
                if c.is_ascii_lowercase() || c.is_ascii_digit() {
                    if gap {
                        s.push('_');
                    }
                    gap = false;
                    s.push(c);
                } else {
                    gap = true;
                }
            }
            if gap {
                s.push('_');
            }
            s.trim_matches('_').to_string()
        })
        .filter(|p| !p.is_empty())
        .collect();
    parts.join(".")
}

/// `^[a-z0-9_]+(\.[a-z0-9_]+)*$`
pub fn valid_key(key: &str) -> bool {
    !key.is_empty() && key.split('.').all(|p| !p.is_empty() && p.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_'))
}

/// A proposed value: the JSON object asked for, or failing that a short bare answer like `%rdi`.
pub fn parse_value(text: &str) -> Py {
    for obj in parse_objects(text) {
        if let Some(v) = obj.get("value") {
            return v.clone();
        }
    }
    let quotes = ['`', '"', '\''];
    let bare = py::strip(py::strip(text).trim_matches(quotes));
    if !bare.is_empty() && !bare.contains('\n') && bare.chars().count() <= 64 && !matches!(bare.to_lowercase().as_str(), "null" | "none") {
        return Py::str(bare);
    }
    Py::Null
}

/// The quote must be in the source verbatim (whitespace and case aside) and must contain the value.
///
/// This is what stops a teacher from citing a real file for a number it made up. It proves where
/// the value came from, not that the key describes it: a careless teacher can still attach a real
/// quote to a misleading key. Use `--check-entry` where a wrong label would matter.
fn is_blank_value(v: &Py) -> bool {
    matches!(v, Py::Str(s) if py::strip(s).is_empty())
}

pub fn check_source_match(entry: &mut Entry, source_text: &str) -> bool {
    let (quote, value) = (norm_quote(&entry.quote), norm(&entry.value.py_str()));
    let ok = !quote.is_empty() && !value.is_empty() && norm(source_text).contains(&quote) && quote.contains(&value);
    entry.add_check("source_match", ok, if ok { "" } else { "quote not found in source, or value not in quote" });
    ok
}

struct Finished {
    code: Option<i32>,
    stdout: String,
    stderr: String,
}

/// Run `argv`, capturing output. `Ok(None)` when it ran past `timeout`.
fn run_command(argv: &[String], timeout: Option<Duration>) -> std::io::Result<Option<Finished>> {
    let mut child = Command::new(&argv[0]).args(&argv[1..]).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn()?;
    let drain = |mut r: Box<dyn Read + Send>| {
        std::thread::spawn(move || {
            let mut buf = Vec::new();
            let _ = r.read_to_end(&mut buf);
            String::from_utf8_lossy(&buf).into_owned()
        })
    };
    let out = drain(Box::new(child.stdout.take().unwrap()));
    let err = drain(Box::new(child.stderr.take().unwrap()));
    let started = Instant::now();
    let status = loop {
        if let Some(s) = child.try_wait()? {
            break s;
        }
        if timeout.is_some_and(|t| started.elapsed() >= t) {
            let _ = child.kill();
            let _ = child.wait();
            return Ok(None);
        }
        std::thread::sleep(Duration::from_millis(5));
    };
    Ok(Some(Finished { code: status.code(), stdout: out.join().unwrap_or_default(), stderr: err.join().unwrap_or_default() }))
}

fn os_error_repr(e: &std::io::Error) -> String {
    let (name, msg) = match e.kind() {
        std::io::ErrorKind::NotFound => ("FileNotFoundError", "No such file or directory"),
        std::io::ErrorKind::PermissionDenied => ("PermissionError", "Permission denied"),
        _ => return format!("OSError({}, '{e}')", e.raw_os_error().unwrap_or(0)),
    };
    format!("{name}({}, '{msg}')", e.raw_os_error().unwrap_or(0))
}

/// Run a per-entry verifier. `{entry}` is the path of a JSON file holding the entry; exit 0 passes.
pub fn check_command(entry: &mut Entry, command: &str, timeout: Duration) -> Result<bool> {
    let mut f = tempfile::Builder::new().suffix(".json").tempfile()?;
    let doc = Py::dict([("key", Py::str(&entry.key)), ("value", entry.value.clone())]);
    f.write_all(py::dumps(&doc, Dumps::default()).as_bytes())?;
    f.flush()?;
    let path = f.path().to_string_lossy().into_owned();
    let argv: Vec<String> = py::shlex_split(command)?.iter().map(|a| a.replace("{entry}", &path)).collect();
    if argv.is_empty() {
        bail!("--check-entry command is empty");
    }
    let (ok, detail) = match run_command(&argv, Some(timeout)) {
        Ok(Some(p)) => {
            let text = if p.stderr.is_empty() { &p.stdout } else { &p.stderr };
            (p.code == Some(0), py::tail_chars(py::strip(text), 300).to_string())
        }
        Ok(None) => (false, format!("TimeoutExpired({}, {})", Py::List(argv.iter().map(Py::str).collect()).py_str(), py::Py::Float(timeout.as_secs_f64()).py_str())),
        Err(e) => (false, os_error_repr(&e)),
    };
    entry.add_check("command", ok, &detail);
    Ok(ok)
}

/// Ask the teacher to structure a source file. Every candidate is then checked against that file.
pub fn extract_from_source(teacher: &mut dyn Teacher, path: &str, text: &str, chunk_chars: usize) -> Result<Vec<Entry>> {
    if chunk_chars == 0 {
        bail!("chunk_chars must be > 0");
    }
    let mut entries = Vec::new();
    let bounds: Vec<usize> = text.char_indices().map(|(i, _)| i).step_by(chunk_chars).chain([text.len()]).collect();
    for w in bounds.windows(2) {
        let reply = teacher.ask(&text[w[0]..w[1]], Ask { system: EXTRACT_SYSTEM, ..Default::default() })?;
        for row in parse_objects(&reply) {
            let key = slug_key(&row.get("key").map(Py::py_str).unwrap_or_default());
            if !valid_key(&key) {
                continue;
            }
            let value = match row.get("value") {
                None | Some(Py::Null | Py::List(_) | Py::Dict(_)) => continue,
                Some(v) if is_blank_value(v) => continue,
                Some(v) => v.clone(),
            };
            let quote = row.get("quote").map(Py::py_str).unwrap_or_default();
            let mut e = Entry::new(&key, value, "source").quoted(&quote, path);
            if check_source_match(&mut e, text) {
                e.level = Level::Verified;
            }
            entries.push(e);
        }
    }
    Ok(entries)
}

/// Mine the teacher's own knowledge: ask the same question several times and keep a stable answer.
pub fn propose_from_teacher(teacher: &mut dyn Teacher, key: &str, question: &str, samples: usize, min_agree: f64) -> Result<Entry> {
    if samples == 0 {
        bail!("samples must be > 0");
    }
    let mut answers = Vec::new();
    for i in 0..samples {
        let value = parse_value(&teacher.ask(question, Ask { system: PROPOSE_SYSTEM, temperature: 0.8, seed: Some(i as u64) })?);
        if value != Py::Null && !value.is_container() && !is_blank_value(&value) {
            answers.push(value);
        }
    }
    let mut e = Entry::new(key, Py::Null, "teacher_proposed").quoted(question, "");
    if answers.is_empty() {
        e.add_check("consistency", false, "teacher declined or gave no parseable answer");
        return Ok(e);
    }
    // Counter(...).most_common(1): the highest count, the earliest seen on a tie.
    let mut counts: Vec<(String, usize, &Py)> = Vec::new();
    for a in &answers {
        let n = norm(&a.py_str());
        match counts.iter_mut().find(|c| c.0 == n) {
            Some(c) => c.1 += 1,
            None => counts.push((n, 1, a)),
        }
    }
    let mut best = &counts[0];
    for c in &counts[1..] {
        if c.1 > best.1 {
            best = c;
        }
    }
    let count = best.1;
    e.value = best.2.clone();
    let ok = count as f64 / samples as f64 >= min_agree;
    e.add_check("consistency", ok, &format!("{count}/{samples} samples agree"));
    if ok {
        e.level = Level::Consistent;
    }
    Ok(e)
}

/// Why a handbook was not sealed (Python's `ValueError`): the CLI reports it and exits 2.
#[derive(Debug)]
pub struct SealRefused(pub String);

impl std::fmt::Display for SealRefused {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for SealRefused {}

fn nest(flat: &[(&str, &Py)]) -> Result<Py, SealRefused> {
    fn put(cur: &mut Py, parents: &[&str], leaf: &str, key: &str, value: &Py) -> Result<(), SealRefused> {
        let Some((p, rest)) = parents.split_first() else {
            if matches!(cur.get(leaf), Some(Py::Dict(_))) {
                return Err(SealRefused(format!("key '{key}' holds a value but other keys nest under it")));
            }
            cur.set(leaf, value.clone());
            return Ok(());
        };
        if cur.get(p).is_none() {
            cur.set(p, Py::Dict(Vec::new()));
        }
        let Py::Dict(d) = cur else { unreachable!() };
        let child = &mut d.iter_mut().find(|(k, _)| k == p).unwrap().1;
        if !matches!(child, Py::Dict(_)) {
            return Err(SealRefused(format!("key '{key}' nests under a key that already holds a value")));
        }
        put(child, rest, leaf, key, value)
    }
    let mut sorted: Vec<&(&str, &Py)> = flat.iter().collect();
    sorted.sort_by(|a, b| a.0.cmp(b.0));
    let mut out = Py::Dict(Vec::new());
    for (key, value) in sorted {
        let mut parts: Vec<&str> = key.split('.').collect();
        let leaf = parts.pop().unwrap();
        put(&mut out, &parts, leaf, key, value)?;
    }
    Ok(out)
}

/// (sealed, rejected). One entry per key: the best-supported wins; equally supported disagreement rejects both.
pub fn resolve(entries: Vec<Entry>, min_level: Level) -> (Vec<Entry>, Vec<Entry>) {
    let (entries, mut rejected): (Vec<Entry>, Vec<Entry>) = entries.into_iter().partition(|e| !is_blank_value(&e.value));
    let mut by_key: Vec<(String, Vec<Entry>)> = Vec::new();
    for e in entries {
        match by_key.iter_mut().find(|(k, _)| *k == e.key) {
            Some((_, g)) => g.push(e),
            None => by_key.push((e.key.clone(), vec![e])),
        }
    }
    let mut sealed = Vec::new();
    for (_, mut group) in by_key {
        group.sort_by(|a, b| b.level.cmp(&a.level)); // stable
        let top = group[0].level;
        let n_best = group.iter().filter(|e| e.level == top).count();
        let mut values: Vec<String> = Vec::new();
        for e in &group[..n_best] {
            let v = norm(&e.value.py_str());
            if !values.contains(&v) {
                values.push(v);
            }
        }
        if top < min_level {
            rejected.extend(group);
        } else if values.len() > 1 {
            for e in &mut group[..n_best] {
                e.add_check("conflict", false, &format!("{} different values at level {}", values.len(), top.as_str()));
                e.level = Level::Unverified;
            }
            rejected.extend(group);
        } else {
            let mut it = group.into_iter();
            sealed.push(it.next().unwrap());
            rejected.extend(it.filter(|e| !values.contains(&norm(&e.value.py_str()))));
        }
    }
    (sealed, rejected)
}

/// Inputs of [`seal`].
pub struct Seal<'a> {
    pub out: &'a Path,
    pub name: &'a str,
    pub version: &'a str,
    pub license: &'a str,
    pub entries: Vec<Entry>,
    /// source path -> content hash
    pub sources: Vec<(String, String)>,
    /// [`TeacherSpec::record`](super::TeacherSpec::record), if a teacher was used
    pub teacher: Option<Py>,
    pub min_level: Level,
    /// Whole-handbook command (`{handbook}` is the directory); a non-zero exit leaves nothing on disk
    pub verify: Option<&'a str>,
    /// Timestamp for `handbook.toml` (default: now, UTC)
    pub created_at: Option<String>,
}

impl<'a> Seal<'a> {
    pub fn new(out: &'a Path, name: &'a str, version: &'a str, license: &'a str, entries: Vec<Entry>) -> Self {
        Seal { out, name, version, license, entries, sources: Vec::new(), teacher: None, min_level: Level::Verified, verify: None, created_at: None }
    }
}

/// `<out>.rejected.json`, beside the handbook directory.
pub fn rejected_path(out: &Path) -> PathBuf {
    let name = format!("{}.rejected.json", out.file_name().map(|n| n.to_string_lossy()).unwrap_or_default());
    out.with_file_name(name)
}

/// Write `out` as a handbook directory the Soma harness can mount, and return its summary.
///
/// Fails with [`SealRefused`] when nothing reached `min_level`, keys collide, or `verify` fails.
pub fn seal(s: Seal) -> Result<Py> {
    let out = s.out;
    let (sealed, rejected) = resolve(s.entries, s.min_level);
    if sealed.is_empty() {
        return Err(SealRefused(format!("no entries reached level '{}'; nothing to seal", s.min_level.as_str())).into());
    }
    let sorted = Dumps { indent: Some(1), sort_keys: true, unicode: false };
    let flat: Vec<(&str, &Py)> = sealed.iter().map(|e| (e.key.as_str(), &e.value)).collect();
    let nested = nest(&flat)?;
    let mut levels: Vec<(String, Py)> = Vec::new();
    for e in &sealed {
        match levels.iter_mut().find(|(k, _)| k == e.level.as_str()) {
            Some((_, Py::Int(n))) => *n += 1,
            _ => levels.push((e.level.as_str().to_string(), Py::Int(1))),
        }
    }
    let levels = Py::Dict(levels);
    let mut sources = s.sources.clone();
    sources.sort();
    let parent = out.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let name = out.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| "handbook".into());
    let tmp = parent.join(format!(".{name}.seal-{}", soma_core::host::new_id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).with_context(|| format!("creating staging handbook {}", tmp.display()))?;

    let staged = (|| -> Result<()> {
        std::fs::write(tmp.join("facts.json"), py::dumps(&nested, sorted))?;
        let evidence = Py::dict(sealed.iter().map(|e| (e.key.clone(), e.to_py(true))));
        std::fs::write(tmp.join("evidence.json"), py::dumps(&evidence, sorted))?;
        let meta = Py::dict([
            ("schema", Py::str("fnords.handbook/0.1")),
            ("name", Py::str(s.name)),
            ("version", Py::str(s.version)),
            ("license", Py::str(s.license)),
            ("created_at", Py::str(s.created_at.clone().unwrap_or_else(crate::contract::now_utc))),
            ("min_level", Py::str(s.min_level.as_str())),
            ("entries", Py::int(sealed.len())),
            ("levels", levels.clone()),
            ("teacher", s.teacher.clone().unwrap_or(Py::Dict(Vec::new()))),
            ("tool", Py::str("fnords distillery")),
            ("sources", Py::List(sources.clone().into_iter().map(|(p, h)| Py::dict([("path", Py::str(p)), ("hash", Py::str(h))])).collect())),
        ]);
        std::fs::write(tmp.join("handbook.toml"), py::toml_dumps(&meta)?)?;
        if let Some(verify) = s.verify {
            let argv: Vec<String> = py::shlex_split(verify)?.iter().map(|a| a.replace("{handbook}", &py::path_str(&tmp))).collect();
            let refused = match argv.is_empty() {
                true => Some("handbook verify command is empty".to_string()),
                false => match run_command(&argv, None) {
                    Ok(Some(p)) if p.code == Some(0) => None,
                    Ok(Some(p)) => {
                        let text = if p.stderr.is_empty() { &p.stdout } else { &p.stderr };
                        let code = p.code.map_or("signal".to_string(), |c| c.to_string());
                        Some(format!("handbook verify command failed ({code}): {}", py::tail_chars(text, 400)))
                    }
                    Ok(None) => unreachable!("no timeout was set"),
                    Err(e) => Some(format!("handbook verify command failed (could not run {:?}): {e}", argv[0])),
                },
            };
            if let Some(why) = refused {
                return Err(SealRefused(why).into());
            }
        }
        Ok(())
    })();
    if let Err(e) = staged {
        let _ = std::fs::remove_dir_all(&tmp);
        return Err(e);
    }

    // Swap the verified staging directory into place, keeping any previous handbook if the swap fails.
    let backup = parent.join(format!(".{name}.old-{}", soma_core::host::new_id()));
    let had_old = out.exists();
    if had_old {
        if let Err(e) = std::fs::rename(&out, &backup) {
            let _ = std::fs::remove_dir_all(&tmp);
            return Err(anyhow::anyhow!("{}: keeping old handbook: {e}", out.display()));
        }
    }
    if let Err(e) = std::fs::rename(&tmp, &out) {
        if had_old {
            let _ = std::fs::rename(&backup, &out);
        }
        let _ = std::fs::remove_dir_all(&tmp);
        return Err(anyhow::anyhow!("{}: {e}", out.display()));
    }
    if had_old {
        let _ = std::fs::remove_dir_all(&backup);
    }

    // Rejected candidates live outside the handbook directory, so they are never hashed or mounted.
    let side = rejected_path(&out);
    std::fs::write(&side, py::dumps_indent(&Py::List(rejected.iter().map(|e| e.to_py(false)).collect())))?;
    Ok(Py::dict([
        ("handbook", Py::str(py::path_str(&out))),
        ("hash", Py::str(crate::contract::tree_hash(&out)?)),
        ("sealed", Py::int(sealed.len())),
        ("levels", levels),
        ("rejected", Py::int(rejected.len())),
        ("rejected_file", Py::str(py::path_str(&side))),
    ]))
}

/// Look a fact up the way the Soma harness does: `"facts.hda.gctl.offset"` is
/// `facts.json` -> `hda` -> `gctl` -> `offset`. A bare file stem returns the whole file.
pub fn read_fact(handbook: &Path, dotted: &str) -> Result<Py> {
    let mut parts = dotted.split('.');
    let stem = parts.next().unwrap_or_default();
    let file = handbook.join(format!("{stem}.json"));
    let mut cur = py::loads(&std::fs::read_to_string(&file).with_context(|| format!("reading {}", file.display()))?)?;
    let mut rest: Vec<&str> = parts.collect();
    // Keys of evidence.json are themselves dotted, so try the longest joined key first.
    while !rest.is_empty() {
        let hit = (1..=rest.len()).rev().find_map(|n| cur.get(&rest[..n].join(".")).map(|v| (n, v.clone())));
        match hit {
            Some((n, v)) => {
                cur = v;
                rest.drain(..n);
            }
            None => bail!("{dotted}: no such key in {}", file.display()),
        }
    }
    Ok(cur)
}
