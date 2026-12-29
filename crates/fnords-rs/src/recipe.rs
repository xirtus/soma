//! Recipe schema, field for field the same as the Python `mlx_recover.recipe`.
//!
//! Serializing a recipe gives what pydantic's `model_dump(mode="json")` gives, so
//! digests (and therefore `state.json` resume decisions) agree across languages.

use anyhow::{bail, Context as _, Result};
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;
use std::path::Path;
use std::sync::{LazyLock, Mutex};

fn d_hf_split() -> String { "train".into() }
fn d_1024() -> u32 { 1024 }
fn d_32() -> u32 { 32 }
fn d_1025() -> u32 { 1025 }
fn d_4() -> u32 { 4 }
fn d_64() -> u32 { 64 }
fn d_3() -> u32 { 3 }
fn d_5() -> u32 { 5 }
fn d_8() -> u32 { 8 }
fn d_16() -> u32 { 16 }
fn d_1() -> u32 { 1 }
fn d_123() -> i64 { 123 }
fn d_base() -> Option<String> { Some("base".into()) }
fn d_f16() -> String { "float16".into() }
fn d_stop() -> String { "stop".into() }
fn d_auto() -> String { "auto".into() }
fn d_version() -> String { "0.1.0".into() }
fn d_pass_rate() -> String { "pass_rate".into() }
fn d_star() -> Vec<String> { vec!["*".into()] }
fn d_port() -> u32 { 8089 }
fn d_180() -> u32 { 180 }
fn d_2048() -> u32 { 2048 }
fn f(x: f64) -> f64 { x }
fn d_4_5() -> f64 { f(4.5) }
fn d_0_25() -> f64 { 0.25 }
fn d_1e6() -> f64 { 1e-6 }
fn d_1e4() -> f64 { 1e-4 }
fn d_2() -> f64 { 2.0 }
fn d_0_05() -> f64 { 0.05 }

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DataConfig {
    #[serde(default)]
    pub path: Option<String>,
    #[serde(default)]
    pub hf: Option<String>,
    #[serde(default = "d_hf_split")]
    pub hf_split: String,
    #[serde(default = "d_1024")]
    pub num_samples: u32,
    #[serde(default = "d_32")]
    pub num_valid: u32,
    #[serde(default = "d_32")]
    pub num_test: u32,
    #[serde(default = "d_1025")]
    pub max_seq_length: u32,
    #[serde(default = "d_4")]
    pub batch_size: u32,
    /// Build `path` before the first stage if it is missing (see `crate::calib`).
    #[serde(default)]
    pub calib: Option<CalibConfig>,
    /// A .jsonl the calibration never sees; the teacher dump covers its first `num_test` rows and
    /// gates report `heldout_kl`, `heldout_ppl`, `heldout_top1_agreement`.
    #[serde(default)]
    pub heldout: Option<String>,
}

fn d_kind_mix() -> std::collections::BTreeMap<String, f64> {
    [("synth".to_string(), 0.5), ("task".to_string(), 0.5), ("repo".to_string(), 0.0)].into_iter().collect()
}
fn d_smoke() -> String { "smoke".into() }
fn d_100() -> u32 { 100 }
fn d_1500() -> u32 { 1500 }

/// How `data.path` is built when it does not exist yet; the same fields as Python's `CalibConfig`.
/// `repos`: text chunks of the files under `repos`. `code`: Rust documents shaped like the eval
/// runner's prompts from the data/ harvester (`synth`, `task`), optionally mixed with `repo` text.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CalibConfig {
    pub kind: String,
    #[serde(default)]
    pub repos: Vec<String>,
    #[serde(default)]
    pub skip: Vec<String>,
    #[serde(default = "d_smoke")]
    pub exclude_suite: String,
    #[serde(default = "d_100")]
    pub synth_per_family: u32,
    #[serde(default = "d_kind_mix")]
    pub mix: std::collections::BTreeMap<String, f64>,
    #[serde(default)]
    pub docs: Option<String>,
    #[serde(default)]
    pub data_dir: Option<String>,
    #[serde(default = "d_1500")]
    pub max_rows: u32,
    #[serde(default = "d_1500")]
    pub chunk_chars: u32,
    #[serde(default)]
    pub seed: i64,
    #[serde(default)]
    pub include_eval_sources: bool,
}

impl CalibConfig {
    pub fn check(&self) -> Result<()> {
        if !["repos", "code"].contains(&self.kind.as_str()) {
            bail!("data.calib: kind must be repos or code");
        }
        if !["smoke", "full"].contains(&self.exclude_suite.as_str()) {
            bail!("data.calib: exclude_suite must be smoke or full");
        }
        if self.kind == "repos" && self.repos.is_empty() {
            bail!("data.calib: kind repos needs `repos`");
        }
        let known = ["synth", "task", "repo"];
        if self.mix.keys().any(|k| !known.contains(&k.as_str())) || self.mix.values().any(|v| *v < 0.0) || self.mix.values().sum::<f64>() == 0.0 {
            bail!("data.calib: mix takes non-negative shares for synth, task, repo");
        }
        if self.kind == "code" && self.mix.get("repo").is_some_and(|v| *v != 0.0) && self.repos.is_empty() {
            bail!("data.calib: a repo share needs `repos`");
        }
        if self.max_rows == 0 {
            bail!("data.calib: max_rows must be > 0");
        }
        if self.chunk_chars == 0 {
            bail!("data.calib: chunk_chars must be > 0");
        }
        if self.mix.values().any(|v| !v.is_finite() || *v < 0.0) {
            bail!("data.calib: mix takes finite non-negative shares for synth, task, repo");
        }
        let sum: f64 = self.mix.values().sum();
        if !sum.is_finite() || sum <= 0.0 {
            bail!("data.calib: mix shares must sum to a positive number");
        }
        Ok(())
    }
}

/// First matching rule wins. `match` is a glob on the module path, or `re:<regex>`.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BitRule {
    #[serde(rename = "match")]
    pub pattern: String,
    #[serde(default)]
    pub bits: Option<u32>,
    #[serde(default)]
    pub group_size: Option<u32>,
    #[serde(default)]
    pub skip: bool,
}

/// Python's `fnmatch.translate`: `*` and `?` match any character, `.` and `/` included.
pub fn fnmatch_regex(pat: &str) -> String {
    let mut re = String::from("^(?s:");
    let cs: Vec<char> = pat.chars().collect();
    let mut i = 0;
    while i < cs.len() {
        match cs[i] {
            '*' => re.push_str(".*"),
            '?' => re.push('.'),
            '[' => {
                let mut j = i + 1;
                if j < cs.len() && cs[j] == '!' { j += 1; }
                if j < cs.len() && cs[j] == ']' { j += 1; }
                while j < cs.len() && cs[j] != ']' { j += 1; }
                if j >= cs.len() {
                    re.push_str("\\[");
                } else {
                    let mut body_chars: Vec<char> = cs[i + 1..j].to_vec();
                    let negated = body_chars.first() == Some(&'!');
                    if negated {
                        body_chars.remove(0);
                    }
                    re.push('[');
                    if negated {
                        re.push('^');
                    }
                    for (k, ch) in body_chars.iter().enumerate() {
                        match ch {
                            '\\' => re.push_str("\\\\"),
                            ']' => re.push_str("\\]"),
                            '[' => re.push_str("\\["),
                            '^' if k == 0 && !negated => re.push_str("\\^"),
                            '-' if k == 0 || k + 1 == body_chars.len() => re.push_str("\\-"),
                            c => re.push(*c),
                        }
                    }
                    re.push(']');
                    i = j;
                }
            }
            c => re.push_str(&regex::escape(&c.to_string())),
        }
        i += 1;
    }
    re.push_str(")$");
    re
}

fn compiled_regex(pattern: &str) -> Option<Regex> {
    static CACHE: LazyLock<Mutex<HashMap<String, Option<Regex>>>> = LazyLock::new(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = CACHE.lock() {
        if let Some(hit) = guard.get(pattern) {
            return hit.clone();
        }
    }
    let compiled = Regex::new(pattern).ok();
    if let Ok(mut guard) = CACHE.lock() {
        if guard.len() < 1024 {
            guard.insert(pattern.to_string(), compiled.clone());
        }
    }
    compiled
}

impl BitRule {
    pub fn matches(&self, path: &str) -> bool {
        let re = match self.pattern.strip_prefix("re:") {
            Some(r) => r.to_string(),
            None => fnmatch_regex(&self.pattern),
        };
        compiled_regex(&re).is_some_and(|r| r.is_match(path))
    }

    pub fn check(&self) -> Result<()> {
        if !self.skip && self.bits.is_none() {
            bail!("rule {:?}: set `bits` or `skip: true`", self.pattern);
        }
        if let Some(b) = self.bits {
            if ![2, 3, 4, 5, 6, 8].contains(&b) {
                bail!("rule {:?}: unsupported bits {b}", self.pattern);
            }
        }
        if let Some(g) = self.group_size {
            if g == 0 {
                bail!("rule {:?}: group_size must be > 0", self.pattern);
            }
        }
        if let Some(r) = self.pattern.strip_prefix("re:") {
            Regex::new(r).with_context(|| format!("rule {:?}: bad regex", self.pattern))?;
        }
        Ok(())
    }
}

/// Quantization params for a module path.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct QuantParams {
    pub bits: u32,
    pub group_size: u32,
    pub mode: &'static str,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QuantizeMixed {
    #[serde(default)]
    pub id: Option<String>,
    #[serde(default)]
    pub input: Option<String>,
    #[serde(default = "d_4")]
    pub default_bits: u32,
    #[serde(default = "d_64")]
    pub group_size: u32,
    #[serde(default)]
    pub rules: Vec<BitRule>,
    #[serde(default)]
    pub requantize: bool,
    #[serde(default)]
    pub bit_plan: Option<String>,
}

impl QuantizeMixed {
    pub fn check(&self) -> Result<()> {
        if !crate::mlxq::affine::BITS.contains(&self.default_bits) {
            bail!("quantize_mixed: default_bits {} is not one of {:?}", self.default_bits, crate::mlxq::affine::BITS);
        }
        if self.group_size == 0 {
            bail!("quantize_mixed: group_size must be > 0");
        }
        self.rules.iter().try_for_each(|r| r.check())?;
        Ok(())
    }

    /// Quantization params for a module path, or None to leave it in float.
    pub fn resolve(&self, path: &str) -> Option<QuantParams> {
        for r in &self.rules {
            if r.matches(path) {
                if r.skip {
                    return None;
                }
                let Some(bits) = r.bits else { continue };
                return Some(QuantParams { bits, group_size: r.group_size.unwrap_or(self.group_size), mode: "affine" });
            }
        }
        Some(QuantParams { bits: self.default_bits, group_size: self.group_size, mode: "affine" })
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlanBits {
    #[serde(default)]
    pub id: Option<String>,
    #[serde(default)]
    pub input: Option<String>,
    #[serde(default)]
    pub teacher: Option<String>,
    #[serde(default = "d_3")]
    pub low_bits: u32,
    #[serde(default = "d_5")]
    pub high_bits: u32,
    #[serde(default = "d_64")]
    pub low_group_size: u32,
    #[serde(default = "d_64")]
    pub high_group_size: u32,
    #[serde(default = "d_4_5")]
    pub target_bpw: f64,
    #[serde(default = "d_8")]
    pub num_batches: u32,
    #[serde(default)]
    pub pinned: Vec<BitRule>,
}

impl PlanBits {
    pub fn check(&self) -> Result<()> {
        if self.num_batches == 0 {
            bail!("plan_bits: num_batches must be > 0");
        }
        for (name, b) in [("low_bits", self.low_bits), ("high_bits", self.high_bits)] {
            if !crate::mlxq::affine::BITS.contains(&b) {
                bail!("plan_bits: {name} {b} is not one of {:?}", crate::mlxq::affine::BITS);
            }
        }
        if self.low_bits > self.high_bits {
            bail!("plan_bits: low_bits must be <= high_bits");
        }
        if self.low_group_size == 0 || self.high_group_size == 0 {
            bail!("plan_bits: group sizes must be > 0");
        }
        if !self.target_bpw.is_finite() || self.target_bpw <= 0.0 {
            bail!("plan_bits: target_bpw must be a finite positive number");
        }
        self.pinned.iter().try_for_each(|r| r.check())?;
        Ok(())
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReapPrune {
    #[serde(default)]
    pub id: Option<String>,
    #[serde(default)]
    pub input: Option<String>,
    /// Fraction of experts removed from every MoE layer (same count per layer).
    #[serde(default = "d_0_25")]
    pub prune_ratio: f64,
    #[serde(default)]
    pub num_batches: Option<u32>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TeacherDump {
    #[serde(default)]
    pub id: Option<String>,
    #[serde(default = "d_base")]
    pub input: Option<String>,
    #[serde(default = "d_1024")]
    pub top_k: u32,
    #[serde(default = "d_f16")]
    pub dtype: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RecoverDwq {
    #[serde(default)]
    pub id: Option<String>,
    #[serde(default)]
    pub input: Option<String>,
    #[serde(default)]
    pub teacher: Option<String>,
    #[serde(default = "d_1e6")]
    pub learning_rate: f64,
    #[serde(default = "d_2")]
    pub temperature: f64,
    #[serde(default)]
    pub grad_checkpoint: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RecoverLora {
    #[serde(default)]
    pub id: Option<String>,
    #[serde(default)]
    pub input: Option<String>,
    #[serde(default)]
    pub teacher: Option<String>,
    #[serde(default = "d_3")]
    pub max_bits: u32,
    #[serde(default = "d_star", rename = "match")]
    pub match_: Vec<String>,
    #[serde(default = "d_16")]
    pub rank: u32,
    #[serde(default = "d_2")]
    pub scale: f64,
    #[serde(default)]
    pub dropout: f64,
    #[serde(default = "d_1")]
    pub epochs: u32,
    #[serde(default = "d_1e4")]
    pub learning_rate: f64,
    #[serde(default = "d_2")]
    pub temperature: f64,
    #[serde(default)]
    pub ce_weight: f64,
    #[serde(default)]
    pub keep_if_worse: bool,
}

/// The shared verifier command contract: the model is served locally and a command writes a report.
///
/// Either `evals: smoke|full` (the soma coding eval suite in `evals/`, found through `SOMA_EVALS`
/// or by walking up from the working directory) or your own `cmd`, with placeholders
/// {endpoint} {model} {out} {seed}. `server` is `mlx_lm` (default), `zebra`, or an argv with
/// {model} {port} {adapter}; the `FNORDS_SERVER` environment variable overrides it.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SuiteConfig {
    #[serde(default)]
    pub cmd: Option<Vec<String>>,
    #[serde(default)]
    pub evals: Option<String>,
    #[serde(default = "d_2048")]
    pub max_tokens: u32,
    #[serde(default = "d_1")]
    pub jobs: u32,
    #[serde(default)]
    pub server: Server,
    #[serde(default = "d_pass_rate")]
    pub primary_metric: String,
    #[serde(default)]
    pub min_score: Option<f64>,
    #[serde(default)]
    pub min_delta: f64,
    #[serde(default = "d_0_05")]
    pub max_regression: f64,
    #[serde(default = "d_port")]
    pub port: u32,
    #[serde(default = "d_180")]
    pub startup_seconds: u32,
    /// Let Qwen3-style models think before answering (off: mlx_lm enable_thinking=false, zebra --no-think).
    #[serde(default)]
    pub think: bool,
    /// Also score the loss on the suite's reference fixes (`code_nll`). Python runner only for now.
    #[serde(default)]
    pub code_nll: bool,
    #[serde(default)]
    pub max_code_nll_ratio: Option<f64>,
    /// false: serve nothing and run no tasks; only measure code_nll (needs `code_nll: true`).
    #[serde(default = "d_true")]
    pub run: bool,
}

fn d_true() -> bool { true }

/// What serves the model for a suite: a preset name (`mlx_lm`, `zebra`) or an argv.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Server {
    Name(String),
    Argv(Vec<String>),
}

impl Default for Server {
    fn default() -> Self {
        Server::Name("mlx_lm".into())
    }
}

impl SuiteConfig {
    pub fn check(&self, id: &str) -> Result<()> {
        if self.cmd.is_some() == self.evals.is_some() {
            bail!("stage {id:?}: suite: set exactly one of `cmd` or `evals`");
        }
        if self.cmd.as_ref().is_some_and(|c| c.is_empty()) {
            bail!("stage {id:?}: suite: `cmd` is empty");
        }
        if self.cmd.as_ref().is_some_and(|c| c.iter().any(|a| a.is_empty())) {
            bail!("stage {id:?}: suite: `cmd` has an empty argument");
        }
        if self.port == 0 || self.port > 65535 {
            bail!("stage {id:?}: suite.port must be in 1..=65535");
        }
        if self.max_tokens == 0 {
            bail!("stage {id:?}: suite.max_tokens must be > 0");
        }
        if self.jobs == 0 {
            bail!("stage {id:?}: suite.jobs must be > 0");
        }
        if self.startup_seconds == 0 {
            bail!("stage {id:?}: suite.startup_seconds must be > 0");
        }
        for (name, v) in [
            ("min_score", self.min_score),
            ("min_delta", Some(self.min_delta)),
            ("max_regression", Some(self.max_regression)),
            ("max_code_nll_ratio", self.max_code_nll_ratio),
        ] {
            if let Some(x) = v {
                if !x.is_finite() {
                    bail!("stage {id:?}: suite.{name} must be a finite number");
                }
            }
        }
        if self.max_regression < 0.0 {
            bail!("stage {id:?}: suite.max_regression must be >= 0");
        }
        if let Some(x) = self.max_code_nll_ratio {
            if x <= 0.0 {
                bail!("stage {id:?}: suite.max_code_nll_ratio must be > 0");
            }
        }
        if let Some(e) = &self.evals {
            if !["smoke", "full"].contains(&e.as_str()) {
                bail!("stage {id:?}: suite: evals must be smoke or full");
            }
        }
        if self.max_code_nll_ratio.is_some() && !self.code_nll {
            bail!("stage {id:?}: suite: max_code_nll_ratio needs `code_nll: true`");
        }
        if self.code_nll && self.evals.is_none() {
            bail!("stage {id:?}: suite: code_nll needs `evals: smoke|full`");
        }
        if !self.run && !self.code_nll {
            bail!("stage {id:?}: suite: `run: false` measures only code_nll; set `code_nll: true`");
        }
        match &self.server {
            Server::Name(n) if !["mlx_lm", "zebra"].contains(&n.as_str()) => bail!("stage {id:?}: suite: server must be mlx_lm, zebra or an argv"),
            Server::Argv(a) if a.is_empty() => bail!("stage {id:?}: suite: `server` argv is empty"),
            _ => Ok(()),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ValidateGate {
    #[serde(default)]
    pub id: Option<String>,
    #[serde(default)]
    pub input: Option<String>,
    #[serde(default)]
    pub teacher: Option<String>,
    #[serde(default = "d_auto")]
    pub adapter: String,
    #[serde(default)]
    pub baseline: Option<String>,
    #[serde(default)]
    pub max_kl: Option<f64>,
    #[serde(default)]
    pub min_top1_agreement: Option<f64>,
    #[serde(default)]
    pub max_ppl: Option<f64>,
    #[serde(default)]
    pub max_ppl_ratio: Option<f64>,
    #[serde(default)]
    pub eval_cmd: Option<Vec<String>>,
    #[serde(default)]
    pub suite: Option<SuiteConfig>,
    #[serde(default = "d_stop")]
    pub on_fail: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Package {
    #[serde(default)]
    pub id: Option<String>,
    #[serde(default)]
    pub input: Option<String>,
    pub name: String,
    #[serde(default = "d_version")]
    pub version: String,
    pub license: String,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub author: Option<String>,
    #[serde(default)]
    pub base_id: Option<String>,
    #[serde(default)]
    pub domains: Vec<String>,
    #[serde(default)]
    pub out: Option<String>,
    #[serde(default)]
    pub allow_failed_gates: bool,
}

/// One stage of a recipe. The YAML `stage:` field picks the variant.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "stage", rename_all = "snake_case")]
pub enum StageConfig {
    QuantizeMixed(QuantizeMixed),
    PlanBits(PlanBits),
    ReapPrune(ReapPrune),
    TeacherDump(TeacherDump),
    RecoverDwq(RecoverDwq),
    RecoverLora(RecoverLora),
    ValidateGate(ValidateGate),
    Package(Package),
}

macro_rules! each {
    ($self:expr, $s:ident => $e:expr) => {
        match $self {
            StageConfig::QuantizeMixed($s) => $e,
            StageConfig::PlanBits($s) => $e,
            StageConfig::ReapPrune($s) => $e,
            StageConfig::TeacherDump($s) => $e,
            StageConfig::RecoverDwq($s) => $e,
            StageConfig::RecoverLora($s) => $e,
            StageConfig::ValidateGate($s) => $e,
            StageConfig::Package($s) => $e,
        }
    };
}

impl StageConfig {
    /// The stage type as written in recipes, e.g. `"recover_dwq"`.
    pub fn kind(&self) -> &'static str {
        match self {
            StageConfig::QuantizeMixed(_) => "quantize_mixed",
            StageConfig::PlanBits(_) => "plan_bits",
            StageConfig::ReapPrune(_) => "reap_prune",
            StageConfig::TeacherDump(_) => "teacher_dump",
            StageConfig::RecoverDwq(_) => "recover_dwq",
            StageConfig::RecoverLora(_) => "recover_lora",
            StageConfig::ValidateGate(_) => "validate_gate",
            StageConfig::Package(_) => "package",
        }
    }

    pub fn id(&self) -> &str {
        each!(self, s => s.id.as_deref().unwrap_or(self.kind()))
    }

    pub fn input(&self) -> Option<&str> {
        each!(self, s => s.input.as_deref())
    }

    pub fn teacher(&self) -> Option<Option<&str>> {
        match self {
            StageConfig::PlanBits(s) => Some(s.teacher.as_deref()),
            StageConfig::RecoverDwq(s) => Some(s.teacher.as_deref()),
            StageConfig::RecoverLora(s) => Some(s.teacher.as_deref()),
            StageConfig::ValidateGate(s) => Some(s.teacher.as_deref()),
            _ => None,
        }
    }

    pub fn baseline(&self) -> Option<&str> {
        match self { StageConfig::ValidateGate(s) => s.baseline.as_deref(), _ => None }
    }

    pub fn bit_plan(&self) -> Option<&str> {
        match self { StageConfig::QuantizeMixed(s) => s.bit_plan.as_deref(), _ => None }
    }

    fn set_id(&mut self, id: String) {
        each!(self, s => s.id = Some(id))
    }

    /// What pydantic's `model_dump(mode="json")` gives for this stage.
    pub fn dump(&self) -> Value {
        serde_json::to_value(self).expect("stage serializes")
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Recipe {
    pub name: String,
    pub base: String,
    #[serde(default)]
    pub workdir: Option<String>,
    #[serde(default = "d_123")]
    pub seed: i64,
    pub data: DataConfig,
    pub stages: Vec<StageConfig>,
}

impl Recipe {
    pub fn from_yaml(text: &str) -> Result<Recipe> {
        let mut r: Recipe = serde_yaml::from_str(text)?;
        r.validate()?;
        Ok(r)
    }

    pub fn load(path: impl AsRef<Path>) -> Result<Recipe> {
        let p = path.as_ref();
        let text = std::fs::read_to_string(p).with_context(|| format!("reading {}", p.display()))?;
        Recipe::from_yaml(&text).with_context(|| format!("recipe {}", p.display()))
    }

    /// Fills stage ids and checks every reference points at an earlier stage.
    pub fn validate(&mut self) -> Result<()> {
        if self.data.path.is_some() == self.data.hf.is_some() {
            bail!("data: set exactly one of `path` or `hf`");
        }
        if let Some(c) = &self.data.calib {
            if self.data.path.is_none() {
                bail!("data: `calib` builds `path`; set `path`");
            }
            c.check()?;
        }
        if self.data.batch_size == 0 {
            bail!("data: batch_size must be > 0");
        }
        if self.data.max_seq_length < 2 {
            bail!("data: max_seq_length must be >= 2");
        }
        let mut seen: Vec<String> = Vec::new();
        let name_re = Regex::new(r"^[a-z0-9][a-z0-9._-]{0,63}$").unwrap();
        for s in &mut self.stages {
            let id = s.id().to_string();
            s.set_id(id.clone());
            if seen.contains(&id) || id == "base" {
                bail!("duplicate or reserved stage id {id:?}; set a unique `id`");
            }
            let refs = [("input", s.input()), ("teacher", s.teacher().flatten()), ("baseline", s.baseline()), ("bit_plan", s.bit_plan())];
            for (name, r) in refs {
                if let Some(r) = r {
                    if r != "base" && !seen.iter().any(|x| x == r) {
                        bail!("stage {id:?}: {name}={r:?} is not an earlier stage");
                    }
                }
            }
            match s {
                StageConfig::ValidateGate(g) => {
                    if g.adapter != "auto" && g.adapter != "none" && !seen.contains(&g.adapter) {
                        bail!("stage {id:?}: adapter={:?} is not an earlier stage", g.adapter);
                    }
                    if !["stop", "warn"].contains(&g.on_fail.as_str()) {
                        bail!("stage {id:?}: on_fail must be stop or warn");
                    }
                    for (name, v) in [
                        ("max_kl", g.max_kl),
                        ("min_top1_agreement", g.min_top1_agreement),
                        ("max_ppl", g.max_ppl),
                        ("max_ppl_ratio", g.max_ppl_ratio),
                    ] {
                        if let Some(x) = v {
                            if !x.is_finite() {
                                bail!("stage {id:?}: {name} must be a finite number");
                            }
                        }
                    }
                    if let Some(suite) = &g.suite {
                        suite.check(&id)?;
                    }
                }
                StageConfig::QuantizeMixed(q) => q.check()?,
                StageConfig::PlanBits(p) => p.check()?,
                StageConfig::ReapPrune(r) => {
                    if !(r.prune_ratio.is_finite() && r.prune_ratio > 0.0 && r.prune_ratio < 1.0) {
                        bail!("stage {id:?}: prune_ratio must be in (0, 1)");
                    }
                    if r.num_batches == Some(0) {
                        bail!("stage {id:?}: num_batches must be > 0");
                    }
                }
                StageConfig::TeacherDump(t) => {
                    if !["float16", "float32"].contains(&t.dtype.as_str()) {
                        bail!("stage {id:?}: dtype must be float16 or float32");
                    }
                    if t.top_k == 0 {
                        bail!("stage {id:?}: top_k must be > 0");
                    }
                }
                StageConfig::RecoverDwq(r) => {
                    if !r.learning_rate.is_finite() || r.learning_rate <= 0.0 {
                        bail!("stage {id:?}: learning_rate must be a finite positive number");
                    }
                    if !r.temperature.is_finite() || r.temperature <= 0.0 {
                        bail!("stage {id:?}: temperature must be a finite positive number");
                    }
                }
                StageConfig::RecoverLora(r) => {
                    if r.rank == 0 {
                        bail!("stage {id:?}: rank must be > 0");
                    }
                    if r.max_bits == 0 || r.max_bits > 32 {
                        bail!("stage {id:?}: max_bits must be in 1..=32");
                    }
                    if !r.temperature.is_finite() || r.temperature <= 0.0 {
                        bail!("stage {id:?}: temperature must be a finite positive number");
                    }
                    if !r.learning_rate.is_finite() || r.learning_rate <= 0.0 {
                        bail!("stage {id:?}: learning_rate must be a finite positive number");
                    }
                    if r.epochs == 0 {
                        bail!("stage {id:?}: epochs must be > 0");
                    }
                    if !r.dropout.is_finite() || r.dropout < 0.0 || r.dropout >= 1.0 {
                        bail!("stage {id:?}: dropout must be in [0, 1)");
                    }
                    if !r.scale.is_finite() || r.scale <= 0.0 {
                        bail!("stage {id:?}: scale must be a finite positive number");
                    }
                    if !r.ce_weight.is_finite() || r.ce_weight < 0.0 {
                        bail!("stage {id:?}: ce_weight must be finite and >= 0");
                    }
                }
                StageConfig::Package(p) => {
                    if !name_re.is_match(&p.name) {
                        bail!("stage {id:?}: package name {:?} must match ^[a-z0-9][a-z0-9._-]{{0,63}}$", p.name);
                    }
                }
            }
            seen.push(id);
        }
        Ok(())
    }

    pub fn dump(&self) -> Value {
        serde_json::to_value(self).expect("recipe serializes")
    }

    /// Same as Python's `Recipe.digest()`.
    pub fn digest(&self) -> String {
        crate::pyjson::digest(&self.dump())
    }

    pub fn stage(&self, id: &str) -> Option<&StageConfig> {
        self.stages.iter().find(|s| s.id() == id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn yaml(stage: &str) -> String {
        format!("name: t\nbase: org/model\ndata: {{path: calib.jsonl}}\nstages:\n  - {stage}\n")
    }

    fn ok(stage: &str) -> bool {
        Recipe::from_yaml(&yaml(stage)).is_ok()
    }

    #[test]
    fn rejects_invalid_numeric_recipe_parameters() {
        assert!(!ok("{stage: plan_bits, num_batches: 0}"));
        assert!(!ok("{stage: quantize_mixed, group_size: 0}"));
        assert!(!ok("{stage: quantize_mixed, default_bits: 7}"));
        assert!(!ok("{stage: quantize_mixed, rules: [{match: '*', bits: 4, group_size: 0}]}"));
        assert!(!ok("{stage: recover_lora, rank: 0}"));
        assert!(!ok("{stage: recover_lora, temperature: 0}"));
        assert!(!ok("{stage: recover_dwq, temperature: 0}"));
        assert!(!ok("{stage: teacher_dump, top_k: 0}"));
        assert!(!ok("{stage: reap_prune, prune_ratio: 0.5, num_batches: 0}"));
        assert!(!ok("{stage: validate_gate, suite: {evals: smoke, min_score: .nan}}"));
        assert!(!ok("{stage: validate_gate, suite: {cmd: [x], port: 0}}"));
        assert!(!ok("{stage: validate_gate, suite: {cmd: [x], port: 70000}}"));
        assert!(ok("{stage: plan_bits, num_batches: 2}"));
        assert!(ok("{stage: quantize_mixed, default_bits: 4, group_size: 32}"));
    }

    #[test]
    fn rejects_invalid_data_and_calib_bounds() {
        let base = "name: t\nbase: b\ndata: {path: c.jsonl}\nstages: []\n";
        assert!(Recipe::from_yaml(base).is_ok());
        assert!(Recipe::from_yaml(&base.replace("path: c.jsonl", "path: c.jsonl, batch_size: 0")).is_err());
        assert!(Recipe::from_yaml(&base.replace("path: c.jsonl", "path: c.jsonl, max_seq_length: 1")).is_err());
        assert!(Recipe::from_yaml("name: t\nbase: b\ndata: {path: c.jsonl, calib: {kind: repos, repos: [src], chunk_chars: 0}}\nstages: []\n").is_err());
        assert!(Recipe::from_yaml("name: t\nbase: b\ndata: {path: c.jsonl, calib: {kind: code, mix: {synth: .nan, task: 1.0}}}\nstages: []\n").is_err());
    }

    #[test]
    fn fnmatch_leading_closing_bracket_and_regex_cache() {
        let rule = BitRule { pattern: "[]a]".into(), bits: Some(4), group_size: None, skip: false };
        assert!(rule.matches("]"));
        assert!(rule.matches("a"));
        assert!(!rule.matches("b"));
        assert!(BitRule { pattern: "[!a]".into(), bits: Some(4), group_size: None, skip: false }.matches("b"));
        assert!(fnmatch_regex("[]a]").contains("\\]"));
    }
}
