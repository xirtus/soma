//! The interface every stage implements, and what the runner hands it.
//!
//! A stage is a value implementing [`Stage`], registered under the recipe's
//! stage type (`"recover_dwq"`, ...) in a [`Registry`]. The runner resolves
//! which model, teacher, adapter and baseline each stage reads ([`Plan`]),
//! skips stages whose digest is unchanged, and records results in
//! `<workdir>/state.json`, exactly as the Python runner does.
//!
//! Stage contract (same as Python):
//! - Read the input model from `ctx.model_path(&plan.model)` (`"base"` is the
//!   recipe's base, else `<workdir>/stages/<id>/model`).
//! - A stage that produces a model writes it to `ctx.stage_dir(&plan.id)?.join("model")`
//!   (MLX layout: `config.json`, `*.safetensors`, tokenizer files).
//! - Results of earlier stages: `ctx.result(id)` (the JSON your stage returned).
//! - Return a JSON object. Numbers in it end up in the craft's provenance.
//!   Conventions the packager reads: `quantize_mixed` returns `bits_per_weight`;
//!   `recover_lora` returns `adapter` (a folder with `adapters.safetensors` and
//!   `adapter_config.json`, mlx-lm layout) or `null` if it was discarded;
//!   `teacher_dump` returns `targets` (folder of the dump).
//! - A failed quality check returns `Err(GateFailed(..).into())`.

use crate::recipe::{Recipe, StageConfig};
use anyhow::Result;
use serde_json::{Map, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// A gate (or any stage) decided the run must stop.
#[derive(Debug)]
pub struct GateFailed(pub String);

impl std::fmt::Display for GateFailed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for GateFailed {}

/// One resolved stage: what it reads and the digest that decides whether it can be skipped.
#[derive(Clone, Debug)]
pub struct Plan {
    pub id: String,
    pub stage: StageConfig,
    /// `"base"` or the id of the stage whose model this stage reads.
    pub model: String,
    pub teacher: Option<String>,
    pub adapter: Option<String>,
    pub baseline: Option<String>,
    pub digest: String,
}

impl Plan {
    pub fn kind(&self) -> &'static str {
        self.stage.kind()
    }
}

/// Everything a stage can see.
pub struct Context {
    pub recipe: Recipe,
    pub workdir: PathBuf,
    pub plans: Vec<Plan>,
    /// The contents of `state.json`: `{"stages": {id: {stage, digest, model, status, result, ...}}, ...}`.
    pub state: Value,
    pub log: Box<dyn Fn(&str)>,
}

impl Context {
    pub fn model_path(&self, r: &str) -> PathBuf {
        if r == "base" {
            PathBuf::from(&self.recipe.base)
        } else {
            self.workdir.join("stages").join(r).join("model")
        }
    }

    /// `model_path`, with a Hugging Face repo id (`"base"` may be one) resolved to its cached
    /// snapshot folder. Use this to read weights; keep `model_path` for what results record.
    pub fn local_model_path(&self, r: &str) -> Result<PathBuf> {
        resolve_model_path(&self.model_path(r).to_string_lossy())
    }

    /// `<workdir>/stages/<id>`, created.
    pub fn stage_dir(&self, r: &str) -> Result<PathBuf> {
        let d = self.workdir.join("stages").join(r);
        std::fs::create_dir_all(&d)?;
        Ok(d)
    }

    pub fn entry(&self, id: &str) -> Option<&Value> {
        self.state.get("stages").and_then(|s| s.get(id))
    }

    /// What an earlier stage returned (an empty object if it has no result).
    pub fn result(&self, id: &str) -> &Value {
        static EMPTY: std::sync::OnceLock<Value> = std::sync::OnceLock::new();
        self.entry(id).and_then(|e| e.get("result")).unwrap_or_else(|| EMPTY.get_or_init(|| Value::Object(Map::new())))
    }

    pub fn log(&self, msg: &str) {
        (self.log)(msg)
    }

    /// Store a result for `id` before failing, so `state.json` keeps the measurements.
    pub fn set_result(&mut self, id: &str, result: Value) {
        if let Some(e) = self.state.pointer_mut(&format!("/stages/{id}")) {
            e["result"] = result;
        }
    }

    pub fn path_of(&self, p: &Path) -> String {
        p.to_string_lossy().into_owned()
    }
}

/// A stage implementation.
pub trait Stage {
    /// Run the stage. `plan.stage` holds this stage's config; match on its variant.
    fn run(&self, ctx: &mut Context, plan: &Plan) -> Result<Value>;
}

/// Any closure with the right shape is a stage (handy in tests).
impl<F: Fn(&mut Context, &Plan) -> Result<Value>> Stage for F {
    fn run(&self, ctx: &mut Context, plan: &Plan) -> Result<Value> {
        self(ctx, plan)
    }
}

/// Stage implementations by stage type.
#[derive(Default)]
pub struct Registry {
    map: BTreeMap<String, Box<dyn Stage>>,
}

impl Registry {
    pub fn new() -> Registry {
        Registry::default()
    }

    pub fn insert(&mut self, kind: &str, stage: impl Stage + 'static) -> &mut Self {
        self.map.insert(kind.to_string(), Box::new(stage));
        self
    }

    pub fn get(&self, kind: &str) -> Option<&dyn Stage> {
        self.map.get(kind).map(|b| b.as_ref())
    }

    pub fn kinds(&self) -> Vec<&str> {
        self.map.keys().map(|s| s.as_str()).collect()
    }
}

/// A folder as is, else a Hugging Face repo id resolved through the local hub cache
/// (`HF_HUB_CACHE`, else `$HF_HOME/hub`, else `~/.cache/huggingface/hub`); never downloads.
pub fn resolve_model_path(p: &str) -> Result<PathBuf> {
    use anyhow::Context as _;
    let path = PathBuf::from(p);
    if path.exists() {
        return Ok(path);
    }
    let hub = std::env::var("HF_HUB_CACHE").map(PathBuf::from).unwrap_or_else(|_| {
        let home = std::env::var("HF_HOME").map(PathBuf::from).unwrap_or_else(|_| {
            PathBuf::from(std::env::var("HOME").unwrap_or_default()).join(".cache/huggingface")
        });
        home.join("hub")
    });
    let repo = hub.join(format!("models--{}", p.replace('/', "--")));
    let rev = std::fs::read_to_string(repo.join("refs/main"))
        .with_context(|| format!("{p} is neither a folder nor in the Hugging Face cache ({})", repo.display()))?;
    Ok(repo.join("snapshots").join(rev.trim()))
}
