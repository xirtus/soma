// SPDX-License-Identifier: Apache-2.0
//! Teachers: anything that answers a prompt, plus the policy check on whether its outputs
//! may be trained on. A teacher is an open-weight model named by its Hugging Face repo.

use super::py::{self, Dumps, Py};
use anyhow::{anyhow, bail, Context as _, Result};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::path::Path;

/// Per-call options of [`Teacher::ask`].
#[derive(Clone, Copy, Debug, Default)]
pub struct Ask<'a> {
    pub system: &'a str,
    pub temperature: f64,
    pub seed: Option<u64>,
}

pub trait Teacher {
    fn name(&self) -> &str;
    fn ask(&mut self, prompt: &str, opts: Ask) -> Result<String>;
}

/// The teacher is not acceptable, or may not be used this way.
#[derive(Debug)]
pub struct PolicyError(pub String);

impl std::fmt::Display for PolicyError {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for PolicyError {}

/// Licences with no restriction on what you do with a model's outputs.
pub const PERMISSIVE: [&str; 7] = ["apache-2.0", "mit", "bsd-3-clause", "bsd-2-clause", "cc-by-4.0", "cc0-1.0", "unlicense"];

/// One entry of `teachers.toml`.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct TeacherSpec {
    #[serde(skip)]
    pub name: String,
    /// e.g. `deepseek-ai/DeepSeek-V4`; closed API-only models have none and are not accepted
    pub hf_repo: String,
    /// SPDX id or licence name, copied from the model card
    pub license: String,
    /// commit hash of the weights, if pinned
    pub revision: String,
    /// An OpenAI-compatible endpoint serving this same model. Empty: run locally.
    pub base_url: String,
    /// The endpoint's name for the model; defaults to `hf_repo`
    pub model: String,
    pub api_key_env: String,
    /// Local MLX weights (a path, or empty to load `hf_repo` itself)
    pub local_path: String,
    /// Only needed when the licence is not plainly permissive: "yes" after you have read it, or "no"
    pub outputs_trainable: String,
    /// Where you read that, for the record
    pub terms: String,
    /// Can it return log-probabilities for text we supply (needed for on-policy scoring)? Local: yes.
    pub scores_tokens: bool,
    /// Cached local snapshot resolved from `hf_repo` during validation, when it has a tokenizer.
    #[serde(skip)]
    pub resolved_tokenizer: String,
}

impl TeacherSpec {
    /// Check the open-weight rules (Python's `__post_init__`).
    pub fn validated(mut self) -> Result<Self, PolicyError> {
        if self.hf_repo.is_empty() || !self.hf_repo.contains('/') {
            return Err(PolicyError(format!("teacher '{}': hf_repo must name an open-weight model (org/name)", self.name)));
        }
        if self.license.is_empty() {
            return Err(PolicyError(format!("teacher '{}': record the licence from the model card", self.name)));
        }
        if self.base_url.is_empty() {
            self.scores_tokens = true;
        }
        if self.local_path.is_empty() {
            if let Ok(dir) = crate::stage::resolve_model_path(&self.hf_repo) {
                if dir.join("tokenizer.json").is_file() {
                    self.resolved_tokenizer = dir.to_string_lossy().into_owned();
                }
            }
        }
        Ok(self)
    }

    pub fn new(name: &str, hf_repo: &str, license: &str) -> Result<Self, PolicyError> {
        TeacherSpec { name: name.into(), hf_repo: hf_repo.into(), license: license.into(), ..Default::default() }.validated()
    }

    /// Where the teacher's tokenizer is on disk, if anywhere.
    pub fn tokenizer(&self) -> &str {
        if self.local_path.is_empty() {
            &self.resolved_tokenizer
        } else {
            &self.local_path
        }
    }

    /// May this teacher's outputs become training data?
    pub fn require_trainable(&self, override_: bool) -> Result<(), PolicyError> {
        if override_ || self.outputs_trainable == "yes" {
            return Ok(());
        }
        if self.outputs_trainable != "no" && PERMISSIVE.contains(&self.license.to_lowercase().as_str()) {
            return Ok(());
        }
        let why = if self.outputs_trainable == "no" {
            "it is marked outputs_trainable = \"no\"".to_string()
        } else {
            format!("its licence ({}) is not one of the plainly permissive ones", self.license)
        };
        Err(PolicyError(format!(
            "teacher '{}' cannot be used to build training data: {why}. Read the model card and the endpoint host's \
             terms, then set outputs_trainable = \"yes\" and `terms` in teachers.toml (or pass --i-have-permission).",
            self.name
        )))
    }

    /// What goes into `handbook.toml` and `distill.json`, so a receipt can name the teacher exactly.
    pub fn record(&self) -> Py {
        let served_by = if self.base_url.is_empty() { "local-mlx".to_string() } else { py::url_hostname(&self.base_url) };
        Py::dict([
            ("name", Py::str(&self.name)),
            ("hf_repo", Py::str(&self.hf_repo)),
            ("revision", Py::str(&self.revision)),
            ("license", Py::str(&self.license)),
            ("served_by", Py::str(served_by)),
        ])
    }
}

#[derive(Deserialize)]
struct TeachersDoc {
    #[serde(default)]
    teacher: BTreeMap<String, TeacherSpec>,
}

/// Parse a `teachers.toml`.
pub fn parse_teachers(text: &str) -> Result<BTreeMap<String, TeacherSpec>> {
    let doc: TeachersDoc = toml::from_str(text)?;
    let mut out = BTreeMap::new();
    for (name, mut spec) in doc.teacher {
        spec.name = name.clone();
        out.insert(name, spec.validated()?);
    }
    Ok(out)
}

pub fn load_teachers(path: &Path) -> Result<BTreeMap<String, TeacherSpec>> {
    parse_teachers(&std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?)
}

/// The chat-completions request body, byte for byte what the Python client sends.
pub fn chat_body(spec: &TeacherSpec, prompt: &str, opts: Ask) -> String {
    let msg = |role: &str, content: &str| Py::dict([("role", Py::str(role)), ("content", Py::str(content))]);
    let mut messages = Vec::new();
    if !opts.system.is_empty() {
        messages.push(msg("system", opts.system));
    }
    messages.push(msg("user", prompt));
    let mut body = Py::dict([
        ("model", Py::str(if spec.model.is_empty() { &spec.hf_repo } else { &spec.model })),
        ("messages", Py::List(messages)),
        ("temperature", Py::Float(opts.temperature)),
    ]);
    if let Some(seed) = opts.seed {
        body.set("seed", Py::int(seed));
    }
    py::dumps(&body, Dumps::default())
}

/// Chat-completions client for any OpenAI-compatible endpoint (hosted open weights, or a local server).
pub struct OpenAICompatTeacher {
    pub spec: TeacherSpec,
    agent: ureq::Agent,
}

impl OpenAICompatTeacher {
    pub fn new(spec: TeacherSpec) -> Self {
        Self::with_timeout(spec, std::time::Duration::from_secs(120))
    }

    pub fn with_timeout(spec: TeacherSpec, timeout: std::time::Duration) -> Self {
        let agent = ureq::AgentBuilder::new()
            .timeout_connect(timeout)
            .timeout_read(timeout)
            .timeout_write(timeout)
            .try_proxy_from_env(true)
            .build();
        OpenAICompatTeacher { spec, agent }
    }
}

impl Teacher for OpenAICompatTeacher {
    fn name(&self) -> &str {
        &self.spec.name
    }

    fn ask(&mut self, prompt: &str, opts: Ask) -> Result<String> {
        let url = format!("{}/chat/completions", self.spec.base_url.trim_end_matches('/'));
        let mut req = self.agent.post(&url).set("Content-Type", "application/json").set("User-Agent", "fnords-distillery");
        if !self.spec.api_key_env.is_empty() {
            let key = std::env::var(&self.spec.api_key_env)
                .map_err(|_| anyhow!("teacher '{}': environment variable {} is not set", self.spec.name, self.spec.api_key_env))?;
            req = req.set("Authorization", &format!("Bearer {key}"));
        }
        let text = match req.send_string(&chat_body(&self.spec, prompt, opts)) {
            Ok(resp) => resp.into_string()?,
            Err(ureq::Error::Status(code, resp)) => {
                let body = resp.into_string().unwrap_or_default();
                bail!("teacher '{}': HTTP {code} from {url}: {}", self.spec.name, py::tail_chars(body.trim(), 300))
            }
            Err(e) => bail!("teacher '{}': {e}", self.spec.name),
        };
        let doc = py::loads(&text).with_context(|| format!("teacher '{}': reply is not JSON", self.spec.name))?;
        let content = match doc.get("choices") {
            Some(Py::List(c)) => c.first().and_then(|c| c.get("message")).and_then(|m| m.get("content")),
            _ => None,
        };
        match content {
            Some(Py::Str(s)) => Ok(s.clone()),
            _ => bail!("teacher '{}': reply has no choices[0].message.content string", self.spec.name),
        }
    }
}

/// The client for a teacher: its endpoint if it has one, else local MLX weights.
pub fn connect(spec: &TeacherSpec) -> Result<Box<dyn Teacher>> {
    if !spec.base_url.is_empty() {
        return Ok(Box::new(OpenAICompatTeacher::new(spec.clone())));
    }
    #[cfg(feature = "mlx")]
    {
        Ok(Box::new(crate::mlx::generate::MlxTeacher::load(spec.clone())?))
    }
    #[cfg(not(feature = "mlx"))]
    {
        bail!(
            "teacher '{}' has no base_url, so it runs locally: build fnords with `--features mlx`, or serve the \
             model on an OpenAI-compatible endpoint (for example `mlx_lm.server`) and set base_url",
            spec.name
        )
    }
}
