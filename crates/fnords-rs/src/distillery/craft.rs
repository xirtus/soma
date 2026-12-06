// SPDX-License-Identifier: Apache-2.0
//! Stream B: turn a teacher into training data for a `.craft` adapter.
//!
//! v0.1 implements mode selection and the off-policy dataset (teacher text, filtered, mixed
//! with replay). Training itself is `recover_lora` / `mlx_lm.lora`; gating and packaging are
//! the `validate_gate` and `package` stages. On-policy scoring is specified but not built.

use super::py::{self, Dumps, Py, PyRandom};
use super::teacher::{Ask, Teacher};
use anyhow::{bail, Result};
use sha2::{Digest, Sha256};
use std::io::Write;
use std::path::Path;

pub const MODES: [&str; 3] = ["on_policy", "off_policy_replay", "self_privileged"];

/// Hash of a local tokenizer (`tokenizer.json`), or None if it is not on disk.
pub fn tokenizer_digest(path: &Path) -> Option<String> {
    let f = if path.is_dir() { path.join("tokenizer.json") } else { path.to_path_buf() };
    if !f.is_file() {
        return None;
    }
    let bytes = std::fs::read(f).ok()?;
    Some(Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect())
}

/// (mode, reason). On-policy needs the same tokenizer AND a teacher that can score supplied tokens.
pub fn choose_mode(teacher_tokenizer: Option<&str>, student_tokenizer: Option<&str>, teacher_scores_tokens: bool, has_teacher: bool) -> (&'static str, &'static str) {
    if !has_teacher {
        return ("self_privileged", "no external teacher: the student rescored with handbook or verifier hints");
    }
    let digest = |p: Option<&str>| p.filter(|p| !p.is_empty()).and_then(|p| tokenizer_digest(Path::new(p)));
    let (a, b) = (digest(teacher_tokenizer), digest(student_tokenizer));
    if a.is_none() || b.is_none() {
        return ("off_policy_replay", "tokenizers could not be compared (need both tokenizer.json files locally)");
    }
    if a != b {
        return ("off_policy_replay", "teacher and student tokenizers differ, so token-level scoring is impossible");
    }
    if !teacher_scores_tokens {
        return ("off_policy_replay", "same tokenizer, but this teacher endpoint cannot score supplied tokens");
    }
    ("on_policy", "same tokenizer and the teacher can score student rollouts")
}

/// Inputs of [`build_offpolicy_dataset`] besides the prompts, teacher and output path.
pub struct OffPolicy<'a> {
    /// Existing `{"messages": [...]}` examples of neighbouring skills, mixed in so the adapter
    /// does not trade old competence for the new one.
    pub replay: Vec<Py>,
    /// Replay's share of the output, in [0, 1).
    pub replay_ratio: f64,
    /// `keep(prompt, answer)` filters teacher answers (a verifier, a script check, a length bound).
    pub keep: Option<&'a dyn Fn(&str, &str) -> bool>,
    pub system: &'a str,
    pub seed: u64,
}

impl Default for OffPolicy<'_> {
    fn default() -> Self {
        OffPolicy { replay: Vec::new(), replay_ratio: 0.25, keep: None, system: "", seed: 0 }
    }
}

/// Write a chat-format `.jsonl` that `mlx_lm.lora` reads directly, and return the counts.
pub fn build_offpolicy_dataset(prompts: &[String], teacher: &mut dyn Teacher, out: &Path, o: OffPolicy) -> Result<Py> {
    if !(0.0..1.0).contains(&o.replay_ratio) {
        bail!("replay_ratio must be in [0, 1)");
    }
    let (mut rows, mut dropped) = (Vec::new(), 0usize);
    for prompt in prompts {
        let answer = teacher.ask(prompt, Ask { system: o.system, ..Default::default() })?;
        if py::strip(&answer).is_empty() || o.keep.is_some_and(|keep| !keep(prompt, &answer)) {
            dropped += 1;
            continue;
        }
        let msg = |role: &str, content: &str| Py::dict([("role", Py::str(role)), ("content", Py::str(content))]);
        rows.push(Py::dict([("messages", Py::List(vec![msg("user", prompt), msg("assistant", &answer)]))]));
    }
    let teacher_rows = rows.len();
    let want = (teacher_rows as f64 * o.replay_ratio / (1.0 - o.replay_ratio)).round_ties_even() as usize;
    let mut rng = PyRandom::new(o.seed);
    let picked = rng.sample(o.replay.len(), want.min(o.replay.len()));
    let replay_rows = picked.len();
    let mut mixed = rows;
    mixed.extend(picked.into_iter().map(|i| o.replay[i].clone()));
    rng.shuffle(&mut mixed);
    if let Some(parent) = out.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    let mut f = std::io::BufWriter::new(std::fs::File::create(out)?);
    for row in &mixed {
        writeln!(f, "{}", py::dumps(row, Dumps { unicode: true, ..Default::default() }))?;
    }
    f.flush()?;
    Ok(Py::dict([
        ("dataset", Py::str(py::path_str(out))),
        ("teacher_rows", Py::int(teacher_rows)),
        ("dropped", Py::int(dropped)),
        ("replay_rows", Py::int(replay_rows)),
        ("replay_short", Py::int(want - replay_rows)),
    ]))
}
