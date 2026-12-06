//! Recipe schema, field for field the same as the Python `mlx_recover.recipe`.
//!
//! Serializing a recipe gives what pydantic's `model_dump(mode="json")` gives, so
//! digests (and therefore `state.json` resume decisions) agree across languages.

use anyhow::{bail, Context as _, Result};
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::path::Path;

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
fn d_10() -> f64 { 10.0 }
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
                    let mut body: String = cs[i + 1..j].iter().collect();
                    if let Some(rest) = body.strip_prefix('!') { body = format!("^{rest}"); }
                    re.push('[');
                    re.push_str(&body.replace('\\', "\\\\"));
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

impl BitRule {
    pub fn matches(&self, path: &str) -> bool {
        let re = match self.pattern.strip_prefix("re:") {
            Some(r) => r.to_string(),
            None => fnmatch_regex(&self.pattern),
        };
        Regex::new(&re).map(|r| r.is_match(path)).unwrap_or(false)
    }

    fn check(&self) -> Result<()> {
        if !self.skip && self.bits.is_none() {
            bail!("rule {:?}: set `bits` or `skip: true`", self.pattern);
        }
        if let Some(b) = self.bits {
            if ![2, 3, 4, 5, 6, 8].contains(&b) {
                bail!("rule {:?}: unsupported bits {b}", self.pattern);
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
    /// Quantization params for a module path, or None to leave it in float.
    pub fn resolve(&self, path: &str) -> Option<QuantParams> {
        for r in &self.rules {
            if r.matches(path) {
                if r.skip {
                    return None;
                }
                return Some(QuantParams { bits: r.bits.unwrap(), group_size: r.group_size.unwrap_or(self.group_size), mode: "affine" });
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
    #[serde(default = "d_10")]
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
    fn check(&self, id: &str) -> Result<()> {
        if self.cmd.is_some() == self.evals.is_some() {
            bail!("stage {id:?}: suite: set exactly one of `cmd` or `evals`");
        }
        if self.cmd.as_ref().is_some_and(|c| c.is_empty()) {
            bail!("stage {id:?}: suite: `cmd` is empty");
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
                    if let Some(suite) = &g.suite {
                        suite.check(&id)?;
                    }
                }
                StageConfig::QuantizeMixed(q) => q.rules.iter().try_for_each(|r| r.check())?,
                StageConfig::PlanBits(p) => p.pinned.iter().try_for_each(|r| r.check())?,
                StageConfig::ReapPrune(r) if !(r.prune_ratio > 0.0 && r.prune_ratio < 1.0) => {
                    bail!("stage {id:?}: prune_ratio must be in (0, 1)")
                }
                StageConfig::TeacherDump(t) if !["float16", "float32"].contains(&t.dtype.as_str()) => {
                    bail!("stage {id:?}: dtype must be float16 or float32")
                }
                StageConfig::Package(p) => {
                    if !name_re.is_match(&p.name) {
                        bail!("stage {id:?}: package name {:?} must match ^[a-z0-9][a-z0-9._-]{{0,63}}$", p.name);
                    }
                }
                _ => {}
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
