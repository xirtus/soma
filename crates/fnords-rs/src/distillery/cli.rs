// SPDX-License-Identifier: Apache-2.0
//! `fnords distillery handbook|craft`.

use super::handbook::{self as hb, Level, SealRefused};
use super::py::{self, Py};
use super::teacher::{connect, load_teachers, PolicyError, TeacherSpec};
use super::craft;
use anyhow::{anyhow, bail, Context as _, Result};
use clap::{Args, Subcommand};
use std::path::{Path, PathBuf};
use std::time::Duration;

const TEXT_SUFFIXES: [&str; 13] = ["md", "txt", "rs", "c", "h", "toml", "json", "py", "s", "asm", "ld", "yaml", "yml"];

#[derive(Subcommand)]
pub enum Cmd {
    /// Extract, check and seal exact facts
    Handbook(HandbookArgs),
    /// Build distillation data for a .craft adapter
    Craft(CraftArgs),
}

#[derive(Args)]
pub struct HandbookArgs {
    #[arg(long)]
    pub teacher: String,
    #[arg(long, default_value = "teachers.toml")]
    pub teachers: PathBuf,
    /// Files or directories of ground truth
    #[arg(long, num_args = 0..)]
    pub source: Vec<PathBuf>,
    /// TSV of `key<TAB>question` to mine from the teacher's own knowledge
    #[arg(long)]
    pub ask: Option<PathBuf>,
    #[arg(long, default_value_t = 5)]
    pub samples: usize,
    /// Per-entry verifier; {entry} is a JSON file; exit 0 verifies
    #[arg(long)]
    pub check_entry: Option<String>,
    /// Whole-handbook verifier; {handbook} is the directory
    #[arg(long)]
    pub verify: Option<String>,
    #[arg(long, default_value = "verified", value_parser = ["consistent", "verified"])]
    pub min_level: String,
    #[arg(long)]
    pub name: Option<String>,
    #[arg(long, default_value = "0.1.0")]
    pub version: String,
    #[arg(long)]
    pub license: String,
    #[arg(long)]
    pub out: PathBuf,
}

#[derive(Args)]
pub struct CraftArgs {
    #[arg(long)]
    pub teacher: String,
    #[arg(long, default_value = "teachers.toml")]
    pub teachers: PathBuf,
    /// Local student model dir, for --mode auto
    #[arg(long)]
    pub student_tokenizer: Option<String>,
    #[arg(long, default_value = "auto", value_parser = ["auto", "on_policy", "off_policy_replay", "self_privileged"])]
    pub mode: String,
    /// .jsonl of {"prompt": ...}
    #[arg(long)]
    pub prompts: PathBuf,
    /// .jsonl of chat examples of neighbouring skills
    #[arg(long)]
    pub replay: Option<PathBuf>,
    #[arg(long, default_value_t = 0.25)]
    pub replay_ratio: f64,
    #[arg(long)]
    pub i_have_permission: bool,
    #[arg(long)]
    pub out: PathBuf,
}

/// A message for stderr and exit code 1 (Python's `SystemExit(str)`).
#[derive(Debug)]
struct Exit(String);

impl std::fmt::Display for Exit {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for Exit {}

fn walk(dir: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    for e in std::fs::read_dir(dir)? {
        let e = e?;
        if e.file_type()?.is_dir() {
            walk(&e.path(), out)?;
        } else if e.path().is_file() {
            out.push(e.path());
        }
    }
    Ok(())
}

/// The files `--source` names: a file given outright is always read; under a directory, text
/// files only, skipping hidden files and folders below it (never because of how it was spelled).
pub fn source_files(paths: &[PathBuf]) -> Result<Vec<PathBuf>> {
    let mut out = Vec::new();
    for p in paths {
        if !p.exists() {
            return Err(Exit(format!("--source {} does not exist", py::path_str(p))).into());
        }
        if p.is_file() {
            out.push(p.clone());
            continue;
        }
        let mut found = Vec::new();
        walk(p, &mut found)?;
        let mut keyed: Vec<(Vec<String>, PathBuf)> = found
            .into_iter()
            .filter_map(|f| {
                let rel: Vec<String> = f.strip_prefix(p).ok()?.components().map(|c| c.as_os_str().to_string_lossy().into_owned()).collect();
                let name = rel.last()?;
                // pathlib's suffix: from the last dot, unless the name starts or ends with it.
                let suffix = match name.rfind('.') {
                    Some(i) if i > 0 && i + 1 < name.len() => name[i + 1..].to_lowercase(),
                    _ => return None,
                };
                (TEXT_SUFFIXES.contains(&suffix.as_str()) && !rel.iter().any(|part| part.starts_with('.'))).then_some((rel, f))
            })
            .collect();
        keyed.sort();
        out.extend(keyed.into_iter().map(|(_, f)| f));
    }
    Ok(out)
}

fn teacher_spec(teachers: &Path, name: &str) -> Result<TeacherSpec> {
    let mut specs = match load_teachers(teachers) {
        Ok(s) => s,
        Err(e) if e.is::<PolicyError>() => return Err(Exit(format!("[policy] {e}")).into()),
        Err(e) => return Err(e),
    };
    specs.remove(name).ok_or_else(|| {
        let have: Vec<String> = specs.keys().map(|k| format!("'{k}'")).collect();
        Exit(format!("teacher '{name}' is not in {} (have: [{}])", teachers.display(), have.join(", "))).into()
    })
}

fn cmd_handbook(a: HandbookArgs) -> Result<u8> {
    let spec = teacher_spec(&a.teachers, &a.teacher)?;
    let ask_rows: Vec<(String, String)> = match &a.ask {
        Some(ask) => {
            let text = std::fs::read_to_string(ask).with_context(|| format!("reading {}", ask.display()))?;
            let mut rows = Vec::new();
            let normalized = py::universal_newlines(&text);
            for (i, line) in py::splitlines(&normalized).into_iter().enumerate() {
                if py::strip(line).is_empty() || line.starts_with('#') {
                    continue;
                }
                let (key, question) = line.split_once('\t').ok_or_else(|| anyhow!("{}:{}: expected `key<TAB>question`, got {line:?}", ask.display(), i + 1))?;
                let key = py::strip(key);
                if !hb::valid_key(key) {
                    bail!("{}:{}: invalid key {key:?}; keys must match ^[a-z0-9_]+(\\.[a-z0-9_]+)*$", ask.display(), i + 1);
                }
                rows.push((key.to_string(), py::strip(question).to_string()));
            }
            rows
        }
        None => Vec::new(),
    };
    if !ask_rows.is_empty() && a.samples == 0 {
        bail!("--samples must be > 0");
    }
    let mut teacher = connect(&spec)?;
    let (mut entries, mut sources) = (Vec::new(), Vec::new());
    for f in source_files(&a.source)? {
        let bytes = std::fs::read(&f).with_context(|| format!("reading {}", f.display()))?;
        let text = py::universal_newlines(&String::from_utf8_lossy(&bytes));
        let path = py::path_str(&f);
        if !sources.iter().any(|(p, _)| *p == path) {
            sources.push((path.clone(), crate::contract::hash_bytes(&bytes)));
        }
        entries.extend(hb::extract_from_source(teacher.as_mut(), &path, &text, 2000)?);
    }
    for (key, question) in ask_rows {
        entries.push(hb::propose_from_teacher(teacher.as_mut(), &key, &question, a.samples, 0.8)?);
    }
    if let Some(cmd) = &a.check_entry {
        for e in &mut entries {
            if e.level != Level::Verified && e.value != Py::Null && hb::check_command(e, cmd, Duration::from_secs(120))? {
                e.level = Level::Verified;
            }
        }
    }
    let out_name = a.out.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let name = a.name.clone().unwrap_or_else(|| out_name.strip_suffix(".handbook").unwrap_or(&out_name).to_string());
    let mut seal = hb::Seal::new(&a.out, &name, &a.version, &a.license, entries);
    seal.sources = sources;
    seal.teacher = Some(spec.record());
    seal.min_level = Level::parse(&a.min_level)?;
    seal.verify = a.verify.as_deref();
    match hb::seal(seal) {
        Ok(summary) => {
            println!("{}", py::dumps_indent(&summary));
            Ok(0)
        }
        Err(e) if e.is::<SealRefused>() => {
            eprintln!("[handbook] {e}");
            Ok(2)
        }
        Err(e) => Err(e),
    }
}

fn jsonl(path: &Path) -> Result<Vec<Py>> {
    let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    py::splitlines(&py::universal_newlines(&text))
        .into_iter()
        .filter(|l| !py::strip(l).is_empty())
        .enumerate()
        .map(|(i, l)| py::loads(l).with_context(|| format!("{}: row {} is not JSON", path.display(), i + 1)))
        .collect()
}

fn cmd_craft(a: CraftArgs) -> Result<u8> {
    let spec = teacher_spec(&a.teachers, &a.teacher)?;
    if let Err(e) = spec.require_trainable(a.i_have_permission) {
        eprintln!("[policy] {e}");
        return Ok(3);
    }
    let (mode, reason) = if a.mode != "auto" {
        (a.mode.as_str(), "chosen on the command line")
    } else {
        craft::choose_mode(Some(spec.tokenizer()), a.student_tokenizer.as_deref(), spec.scores_tokens, true)
    };
    println!("[craft] mode={mode}: {reason}");
    if mode != "off_policy_replay" {
        eprintln!("[craft] {mode} is specified in docs/distillery.md but not built in v0.1");
        return Ok(4);
    }
    let mut prompts = Vec::new();
    for row in jsonl(&a.prompts)? {
        match row.get("prompt") {
            Some(Py::Str(p)) => prompts.push(p.clone()),
            _ => bail!("{}: every row needs a \"prompt\" string", a.prompts.display()),
        }
    }
    let replay = match &a.replay {
        Some(p) => jsonl(p)?,
        None => Vec::new(),
    };
    let mut teacher = connect(&spec)?;
    let opts = craft::OffPolicy { replay, replay_ratio: a.replay_ratio, ..Default::default() };
    let mut summary = craft::build_offpolicy_dataset(&prompts, teacher.as_mut(), &a.out.join("train.jsonl"), opts)?;
    summary.set("teacher", spec.record());
    std::fs::write(a.out.join("distill.json"), py::dumps_indent(&summary))?;
    let out = a.out.to_string_lossy(); // as typed, like Python's args.out
    summary.set("next", Py::str(format!("mlx_lm.lora --model <student> --train --data {out} ; then gate and package with a fnords recipe")));
    println!("{}", py::dumps_indent(&summary));
    Ok(0)
}

/// Run a `fnords distillery` subcommand; the value is the process exit code.
pub fn run(cmd: Cmd) -> Result<u8> {
    let r = match cmd {
        Cmd::Handbook(a) => cmd_handbook(a),
        Cmd::Craft(a) => cmd_craft(a),
    };
    match r {
        Err(e) if e.is::<Exit>() => {
            eprintln!("{e}");
            Ok(1)
        }
        r => r,
    }
}
