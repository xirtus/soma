// SPDX-License-Identifier: Apache-2.0
//! Calibration text, byte for byte what Python's `mlx_recover.calib` writes.
//!
//! Two sources, picked by a recipe's `data.calib` (or `fnords calib --kind`):
//! - `repos`: chunks of the source files under some directories, round-robin across files.
//! - `code`: Rust documents shaped like the eval runner's prompts, from the data/ harvester
//!   (`data/calib_docs.py`: generated tasks with their answers = `synth`, starting files of the
//!   public tasks the gate does not score = `task`), optionally mixed with `repo` text.
//!
//! The harvester is the one place that decides which eval material may be used, so both
//! implementations run it (or read a saved copy of its output) rather than re-implementing it.
//! Shuffles use CPython's `random.Random` and rows are written as `json.dumps(ensure_ascii=False)`,
//! so the same sources and seed give the same file in both languages
//! (tests/calib.rs replays fixtures written by scripts/calib_fixtures.py).

use crate::distillery::py::{self, Dumps, Py, PyRandom};
use crate::recipe::{fnmatch_regex, CalibConfig};
use anyhow::{anyhow, bail, Context as _, Result};
use regex::Regex;
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};

const CODE: &[&str] = &[".rs", ".c", ".h", ".cpp", ".hpp", ".py", ".go", ".ts", ".js", ".zig", ".s", ".asm", ".sh", ".swift", ".java"];
const PROSE: &[&str] = &[".md", ".txt", ".rst"];
const CONFIG: &[&str] = &[".toml", ".yaml", ".yml", ".ld", ".cmake", ".mk"];
const SKIP_DIRS: &[&str] = &["node_modules", "target", "build", "dist", "venv", "__pycache__", "runs", "vendor", "third_party", "site-packages"];
const SKIP_NAMES: &[&str] = &["Cargo.lock", "package-lock.json", "yarn.lock", "pnpm-lock.yaml", "uv.lock", "poetry.lock"];
pub const MAX_FILE_BYTES: u64 = 400_000;
const GROUPS: [&str; 3] = ["synth", "task", "repo"];

/// `Path.suffix.lower()`.
fn suffix(name: &str) -> String {
    match name.rfind('.') {
        Some(i) if i > 0 && i + 1 < name.len() => name[i..].to_lowercase(),
        _ => String::new(),
    }
}

/// Every regular file under `root`, as path components relative to it, in the order
/// `sorted(root.rglob("*"))` gives (component lists compared as strings).
fn walk(root: &Path) -> Result<Vec<Vec<String>>> {
    fn go(dir: &Path, rel: &mut Vec<String>, out: &mut Vec<Vec<String>>) -> Result<()> {
        for e in std::fs::read_dir(dir).with_context(|| format!("reading {}", dir.display()))? {
            let e = e?;
            let name = e.file_name().to_string_lossy().into_owned();
            let ft = e.file_type()?;
            rel.push(name);
            if ft.is_dir() {
                go(&e.path(), rel, out)?;
            } else if e.path().is_file() {
                out.push(rel.clone());
            }
            rel.pop();
        }
        Ok(())
    }
    let mut out = Vec::new();
    go(root, &mut Vec::new(), &mut out)?;
    out.sort();
    Ok(out)
}

fn usable(parts: &[String], size: u64, max_bytes: u64) -> Option<&'static str> {
    let (name, dirs) = parts.split_last()?;
    if dirs.iter().any(|p| p.starts_with('.') || SKIP_DIRS.contains(&p.as_str()) || p.ends_with(".egg-info")) {
        return None;
    }
    if name.starts_with('.') || SKIP_NAMES.contains(&name.as_str()) {
        return None;
    }
    let ext = suffix(name);
    let kind = if CODE.contains(&ext.as_str()) {
        "code"
    } else if PROSE.contains(&ext.as_str()) {
        "prose"
    } else if CONFIG.contains(&ext.as_str()) {
        "config"
    } else {
        return None;
    };
    (size > 0 && size <= max_bytes).then_some(kind)
}

/// `str.splitlines(keepends=True)`.
fn splitlines_keepends(s: &str) -> Vec<&str> {
    let is_break = |c: char| matches!(c, '\n' | '\r' | '\u{0b}' | '\u{0c}' | '\u{1c}' | '\u{1d}' | '\u{1e}' | '\u{85}' | '\u{2028}' | '\u{2029}');
    let (mut out, mut start) = (Vec::new(), 0);
    let mut it = s.char_indices().peekable();
    while let Some((i, c)) = it.next() {
        if is_break(c) {
            let mut end = i + c.len_utf8();
            if c == '\r' && matches!(it.peek(), Some((_, '\n'))) {
                it.next();
                end += 1;
            }
            out.push(&s[start..end]);
            start = end;
        }
    }
    if start < s.len() {
        out.push(&s[start..]);
    }
    out
}

/// Python `_chunks`: cut on line boundaries; files with a line over 1000 characters give nothing.
fn chunks(text: &str, chunk_chars: usize) -> Vec<String> {
    let lines = splitlines_keepends(text);
    let lens: Vec<usize> = lines.iter().map(|l| l.chars().count()).collect();
    if lines.is_empty() || lens.iter().copied().max().unwrap_or(0) > 1000 {
        return vec![];
    }
    let (mut out, mut buf, mut size) = (Vec::new(), String::new(), 0usize);
    for (line, n) in lines.iter().zip(lens) {
        buf.push_str(line);
        size += n;
        if size >= chunk_chars {
            out.push(std::mem::take(&mut buf));
            size = 0;
        }
    }
    if size >= chunk_chars / 4 {
        out.push(buf);
    }
    out
}

/// `(kind, text)` for each usable file under `sources`, in Python's order.
fn repo_docs(sources: &[String], max_file_bytes: u64, skip: &[String]) -> Result<Vec<(String, String)>> {
    let skip: Vec<Regex> = skip.iter().map(|g| Regex::new(&fnmatch_regex(g))).collect::<Result<_, _>>()?;
    let mut docs = Vec::new();
    for src in sources {
        let root = Path::new(src);
        if !root.is_dir() {
            bail!("calib: {src} is not a directory");
        }
        for parts in walk(root)? {
            let f: PathBuf = parts.iter().fold(root.to_path_buf(), |p, c| p.join(c));
            let size = std::fs::metadata(&f)?.len();
            let Some(kind) = usable(&parts, size, max_file_bytes) else { continue };
            let rel = parts.join("/");
            if skip.iter().any(|r| r.is_match(&rel)) {
                continue;
            }
            let bytes = std::fs::read(&f)?;
            docs.push((kind.to_string(), py::universal_newlines(&String::from_utf8_lossy(&bytes))));
        }
    }
    Ok(docs)
}

/// Chunk each document, dropping chunks already in `seen`; counts chunks per kind.
fn chunk_docs(docs: &[(String, String)], chunk_chars: usize, seen: &mut HashSet<[u8; 32]>, kinds: &mut BTreeMap<String, usize>) -> Vec<Vec<String>> {
    let mut out = Vec::new();
    for (kind, text) in docs {
        let mut keep = Vec::new();
        for c in chunks(text, chunk_chars) {
            if seen.insert(Sha256::digest(c.as_bytes()).into()) {
                keep.push(c);
            }
        }
        if !keep.is_empty() {
            *kinds.entry(kind.clone()).or_default() += keep.len();
            out.push(keep);
        }
    }
    out
}

fn round_robin(per_doc: &[Vec<String>], want: usize) -> Vec<String> {
    let (mut rows, mut depth) = (Vec::new(), 0);
    while rows.len() < want && per_doc.iter().any(|c| depth < c.len()) {
        for c in per_doc {
            if depth < c.len() && rows.len() < want {
                rows.push(c[depth].clone());
            }
        }
        depth += 1;
    }
    rows
}

fn text_row(c: &str) -> Py {
    Py::dict([("text", Py::str(c))])
}

fn write(rows: &[Py], out: &Path) -> Result<String> {
    if let Some(d) = out.parent() {
        std::fs::create_dir_all(d)?;
    }
    let mut s = String::new();
    for r in rows {
        s.push_str(&py::dumps(r, Dumps { unicode: true, ..Default::default() }));
        s.push('\n');
    }
    std::fs::write(out, &s).with_context(|| format!("writing {}", out.display()))?;
    Ok(format!("{:x}", Sha256::digest(s.as_bytes())))
}

/// Python `build`: repo text, plus `{"messages": ...}` rows from `chat` if given.
#[allow(clippy::too_many_arguments)]
pub fn build(sources: &[String], out: &Path, max_rows: usize, chunk_chars: usize, seed: u64, chat: Option<&Path>, chat_share: f64, skip: &[String]) -> Result<Value> {
    if max_rows == 0 {
        bail!("calib: max_rows must be > 0");
    }
    if chunk_chars == 0 {
        bail!("calib: chunk_chars must be > 0");
    }
    if !chat_share.is_finite() || !(0.0..=1.0).contains(&chat_share) {
        bail!("calib: chat_share must be a finite number in [0, 1]");
    }
    let mut kinds = BTreeMap::new();
    let mut per_file = chunk_docs(&repo_docs(sources, MAX_FILE_BYTES, skip)?, chunk_chars, &mut HashSet::new(), &mut kinds);
    let mut rng = PyRandom::new(seed);
    rng.shuffle(&mut per_file);
    for c in per_file.iter_mut() {
        rng.shuffle(c);
    }
    let mut chat_rows = Vec::new();
    if let Some(p) = chat {
        let text = std::fs::read_to_string(p)?;
        for l in py::splitlines(&text) {
            if !py::strip(l).is_empty() {
                chat_rows.push(py::loads(l)?);
            }
        }
        rng.shuffle(&mut chat_rows);
        chat_rows.truncate((max_rows as f64 * chat_share) as usize);
    }
    let n_chat = chat_rows.len();
    let mut rows: Vec<Py> = round_robin(&per_file, max_rows - n_chat).iter().map(|c| text_row(c)).collect();
    if rows.is_empty() && chat_rows.is_empty() {
        bail!("calib: no usable text found under {sources:?}");
    }
    rows.extend(chat_rows);
    rng.shuffle(&mut rows);
    let sha = write(&rows, out)?;
    Ok(json!({"out": out.to_string_lossy(), "rows": rows.len(), "files": per_file.len(), "chat_rows": n_chat,
              "available_chunks": kinds, "sha256": sha}))
}

/// One document from data/calib_docs.py.
#[derive(Clone, Debug)]
pub struct Doc {
    pub source: String,
    pub text: String,
}

pub fn read_docs(path: &Path) -> Result<Vec<Doc>> {
    let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let mut docs = Vec::new();
    for l in py::splitlines(&text) {
        if py::strip(l).is_empty() {
            continue;
        }
        let v: Value = serde_json::from_str(l)?;
        docs.push(Doc {
            source: v["source"].as_str().unwrap_or_default().to_string(),
            text: v["text"].as_str().ok_or_else(|| anyhow!("calib docs: a line has no text"))?.to_string(),
        });
    }
    Ok(docs)
}

/// Python `build_code`. Groups that run short leave their rows to the others (synth, task, repo).
#[allow(clippy::too_many_arguments)]
pub fn build_code(out: &Path, docs: &[Doc], repos: &[String], mix: &BTreeMap<String, f64>, max_rows: usize, chunk_chars: usize, seed: u64, skip: &[String]) -> Result<Value> {
    if max_rows == 0 {
        bail!("calib: max_rows must be > 0");
    }
    if chunk_chars == 0 {
        bail!("calib: chunk_chars must be > 0");
    }
    if mix.keys().any(|k| !GROUPS.contains(&k.as_str())) || mix.values().any(|v| !v.is_finite() || *v < 0.0) {
        bail!("calib: mix takes finite non-negative shares for synth, task, repo");
    }
    let total_share: f64 = mix.values().sum();
    if !total_share.is_finite() || total_share <= 0.0 {
        bail!("calib: mix shares must sum to a positive number");
    }
    let share = |g: &str| mix.get(g).copied().unwrap_or(0.0);
    let mut seen = HashSet::new();
    let mut kinds = BTreeMap::new();
    let mut groups: Vec<Vec<Vec<String>>> = Vec::new();
    for g in ["synth", "task"] {
        let d: Vec<(String, String)> = docs.iter().filter(|d| d.source == g).map(|d| (g.to_string(), d.text.clone())).collect();
        groups.push(chunk_docs(&d, chunk_chars, &mut seen, &mut kinds));
    }
    groups.push(if !repos.is_empty() && share("repo") != 0.0 {
        chunk_docs(&repo_docs(repos, MAX_FILE_BYTES, skip)?, chunk_chars, &mut seen, &mut kinds)
    } else {
        vec![]
    });
    let mut rng = PyRandom::new(seed);
    let mut ordered = Vec::new();
    for g in groups.iter_mut() {
        rng.shuffle(g);
        for c in g.iter_mut() {
            rng.shuffle(c);
        }
        let n = g.iter().map(Vec::len).sum();
        ordered.push(round_robin(g, n));
    }
    let total: f64 = GROUPS.iter().map(|g| share(g)).sum();
    let mut taken: Vec<usize> = GROUPS.iter().zip(&ordered).map(|(g, o)| ((max_rows as f64 * share(g) / total) as usize).min(o.len())).collect();
    for (i, g) in GROUPS.iter().enumerate() {
        let used: usize = taken.iter().sum();
        if used >= max_rows {
            break;
        }
        if share(g) > 0.0 {
            taken[i] = ordered[i].len().min(taken[i] + (max_rows - used));
        }
    }
    let mut rows: Vec<Py> = ordered.iter().zip(&taken).flat_map(|(o, n)| o[..*n].iter().map(|c| text_row(c))).collect();
    if rows.is_empty() {
        bail!("calib: the code source produced no rows");
    }
    rng.shuffle(&mut rows);
    let sha = write(&rows, out)?;
    let by = |v: &dyn Fn(usize) -> usize| -> Map<String, Value> { GROUPS.iter().enumerate().map(|(i, g)| (g.to_string(), json!(v(i)))).collect() };
    Ok(json!({"out": out.to_string_lossy(), "rows": rows.len(), "rows_by_source": by(&|i| taken[i]),
              "documents": by(&|i| groups[i].len()), "available_chunks": kinds, "sha256": sha}))
}

/// The soma data/ directory (holds calib_docs.py): `hint`, else `SOMA_DATA`, else data/ in the
/// working directory or a parent, else the one in this source checkout.
pub fn find_data_dir(hint: Option<&str>) -> Result<PathBuf> {
    if let Some(c) = hint.map(str::to_string).or_else(|| std::env::var("SOMA_DATA").ok()) {
        let p = PathBuf::from(&c);
        if p.join("calib_docs.py").is_file() {
            return Ok(p);
        }
        bail!("calib: {c} has no calib_docs.py (it should be the data/ directory of xirtus/soma)");
    }
    let cwd = std::env::current_dir()?;
    let built = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    for d in cwd.ancestors().chain(built.ancestors().take(1)) {
        if d.join("data/calib_docs.py").is_file() {
            return Ok(d.join("data"));
        }
    }
    bail!("calib: data/calib_docs.py not found; set SOMA_DATA to the data/ directory of xirtus/soma")
}

/// Run data/calib_docs.py (Python, stdlib plus the eval runner) and read its documents.
pub fn code_docs(exclude_suite: &str, synth_per_family: u32, data_dir: Option<&str>) -> Result<(Vec<Doc>, Value)> {
    let script = find_data_dir(data_dir)?.join("calib_docs.py");
    let tmp = tempfile::tempdir()?;
    let dst = tmp.path().join("docs.jsonl");
    let python = std::env::var("FNORDS_PYTHON").unwrap_or_else(|_| "python3".into());
    let out = std::process::Command::new(&python)
        .arg(&script)
        .args(["--out", &dst.to_string_lossy(), "--exclude-suite", exclude_suite, "--synth-per-family", &synth_per_family.to_string()])
        .output()
        .with_context(|| format!("running {python} {}", script.display()))?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        bail!("calib: {} failed: {}", script.display(), py::tail_chars(&err, 600));
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    let summary: Value = serde_json::from_str(stdout.trim().lines().last().unwrap_or("{}"))?;
    Ok((read_docs(&dst)?, summary))
}

const DEFAULT_SKIP_GLOBS: &[&str] = &["evals/tasks/*", "data/candidates/*"];

fn effective_skip(skip: &[String], include_eval_sources: bool) -> Vec<String> {
    let mut out = skip.to_vec();
    if !include_eval_sources {
        for glob in DEFAULT_SKIP_GLOBS {
            for pat in [(*glob).to_string(), format!("*/{glob}")] {
                if !out.contains(&pat) {
                    out.push(pat);
                }
            }
        }
    }
    out
}

/// Build `out` from a recipe's `data.calib`.
pub fn build_from_config(cfg: &CalibConfig, out: &Path) -> Result<Value> {
    let seed = u64::try_from(cfg.seed).map_err(|_| anyhow!("data.calib: seed must be >= 0"))?;
    let (rows, chunk) = (cfg.max_rows as usize, cfg.chunk_chars as usize);
    let skip = effective_skip(&cfg.skip, cfg.include_eval_sources);
    if cfg.kind == "repos" {
        return build(&cfg.repos, out, rows, chunk, seed, None, 0.25, &skip);
    }
    let (docs, summary) = match &cfg.docs {
        Some(d) => (read_docs(Path::new(d))?, json!({"docs": d})),
        None => code_docs(&cfg.exclude_suite, cfg.synth_per_family, cfg.data_dir.as_deref())?,
    };
    let mut res = build_code(out, &docs, &cfg.repos, &cfg.mix, rows, chunk, seed, &skip)?;
    res["harvester"] = summary;
    Ok(res)
}
