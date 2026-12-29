// SPDX-License-Identifier: Apache-2.0
//! An open-weight teacher running locally on MLX, for the distillery (Python's `MlxTeacher`,
//! which wraps `mlx_lm.generate`): chat template, then token-by-token sampling.
//!
//! Sampling follows `mlx_lm.generate_step`: `argmax` at temperature 0, otherwise
//! `categorical(logprobs / temperature)` from MLX's seeded key, with a KV cache so each new
//! token runs once. `FNORDS_TEACHER_MAX_TOKENS` overrides the 1024-token answer limit.

use super::data::{load_tokenizer, resolve_model_path};
use super::model::{KvCache, Model};
use crate::distillery::teacher::{Ask, Teacher, TeacherSpec};
use anyhow::{anyhow, Context as _, Result};
use mlx_rs::ops::indexing::argmax_axis;
use mlx_rs::Array;
use serde_json::Value;
use std::collections::HashSet;
use std::path::Path;

pub struct MlxTeacher {
    pub spec: TeacherSpec,
    pub max_tokens: usize,
    model: Model,
    tok: tokenizers::Tokenizer,
    chat_template: Option<String>,
    bos_token: Option<String>,
    eos_token: Option<String>,
    eos_ids: HashSet<u32>,
}

fn read_json(p: &Path) -> Option<Value> {
    serde_json::from_str(&std::fs::read_to_string(p).ok()?).ok()
}

/// A special token in `tokenizer_config.json`: a string, or `{"content": ...}`.
fn token(cfg: &Value, key: &str) -> Option<String> {
    let v = cfg.get(key)?;
    v.as_str().or_else(|| v.get("content")?.as_str()).map(String::from)
}

fn ids(v: Option<&Value>, out: &mut HashSet<u32>) {
    match v {
        Some(Value::Number(n)) => out.extend(n.as_u64().map(|x| x as u32)),
        Some(Value::Array(a)) => out.extend(a.iter().filter_map(|x| x.as_u64()).map(|x| x as u32)),
        _ => {}
    }
}

/// Render a Hugging Face chat template the way `apply_chat_template(..., add_generation_prompt=True)` does.
pub fn render_chat(template: &str, messages: &[(&str, &str)], bos_token: Option<&str>, eos_token: Option<&str>) -> Result<String> {
    let mut env = minijinja::Environment::new();
    env.set_trim_blocks(true);
    env.set_lstrip_blocks(true);
    env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
    env.add_function("raise_exception", |msg: String| -> Result<String, minijinja::Error> {
        Err(minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, msg))
    });
    let messages: Vec<Value> = messages.iter().map(|(role, content)| serde_json::json!({"role": role, "content": content})).collect();
    let ctx = minijinja::context! {
        messages => messages,
        add_generation_prompt => true,
        bos_token => bos_token.unwrap_or(""),
        eos_token => eos_token.unwrap_or(""),
    };
    env.render_str(template, ctx).map_err(|e| anyhow!("chat template: {e:#}"))
}

impl MlxTeacher {
    pub fn load(spec: TeacherSpec) -> Result<Self> {
        let source = if spec.local_path.is_empty() { &spec.hf_repo } else { &spec.local_path };
        let dir = resolve_model_path(source)?;
        super::limit_cache();
        let model = Model::load(&dir).with_context(|| format!("teacher '{}': loading {}", spec.name, dir.display()))?;
        let tok = load_tokenizer(&dir)?;
        let tcfg = read_json(&dir.join("tokenizer_config.json")).unwrap_or(Value::Null);
        let chat_template = std::fs::read_to_string(dir.join("chat_template.jinja")).ok().or_else(|| match tcfg.get("chat_template")? {
            Value::String(s) => Some(s.clone()),
            Value::Array(named) => named.iter().find(|t| t["name"] == "default").or(named.first())?.get("template")?.as_str().map(String::from),
            _ => None,
        });
        let (bos_token, eos_token) = (token(&tcfg, "bos_token"), token(&tcfg, "eos_token"));
        let mut eos_ids = HashSet::new();
        ids(model.cfg.raw.get("eos_token_id"), &mut eos_ids);
        ids(read_json(&dir.join("generation_config.json")).as_ref().and_then(|g| g.get("eos_token_id")), &mut eos_ids);
        eos_ids.extend(eos_token.as_deref().and_then(|t| tok.token_to_id(t)));
        let max_tokens = std::env::var("FNORDS_TEACHER_MAX_TOKENS").ok().and_then(|s| s.parse().ok()).unwrap_or(1024);
        Ok(MlxTeacher { spec, max_tokens, model, tok, chat_template, bos_token, eos_token, eos_ids })
    }

    /// The text the model continues, and whether the tokenizer should add its special tokens.
    fn prompt(&self, prompt: &str, system: &str) -> Result<(String, bool)> {
        let text = match &self.chat_template {
            Some(t) => {
                let mut messages = Vec::new();
                if !system.is_empty() {
                    messages.push(("system", system));
                }
                messages.push(("user", prompt));
                render_chat(t, &messages, self.bos_token.as_deref(), self.eos_token.as_deref())?
            }
            None => prompt.to_string(),
        };
        let special = self.bos_token.as_deref().map_or(true, |bos| !text.starts_with(bos));
        Ok((text, special))
    }

    /// Token ids generated for `prompt` (without the end-of-sequence token).
    pub fn generate_ids(&self, prompt: &str, opts: Ask) -> Result<Vec<u32>> {
        if !opts.temperature.is_finite() || opts.temperature < 0.0 {
            return Err(anyhow!("teacher temperature must be finite and >= 0"));
        }
        if let Some(seed) = opts.seed {
            mlx_rs::random::seed(seed)?;
        }
        let (text, special) = self.prompt(prompt, opts.system)?;
        let enc = self.tok.encode(text, special).map_err(|e| anyhow!("tokenizer: {e}"))?;
        let mut seq: Vec<i32> = enc.get_ids().iter().map(|x| *x as i32).collect();
        if seq.is_empty() {
            if let Some(id) = self.bos_token.as_deref().and_then(|t| self.tok.token_to_id(t)) {
                seq.push(id as i32);
            } else {
                return Err(anyhow!("teacher prompt tokenized to zero tokens and no BOS token is configured"));
            }
        }
        let start = seq.len();
        let mut cache = KvCache::default();
        let mut feed = seq.clone();
        while seq.len() - start < self.max_tokens {
            let n = feed.len() as i32;
            let logits = self.model.forward_cached(&Array::from_slice(&feed, &[1, n]), &mut cache)?;
            let last = logits.take_axis(Array::from_int(n - 1), 1)?.reshape(&[1, -1])?;
            let logprobs = last.subtract(last.logsumexp_axis(-1, true)?)?;
            let next = if opts.temperature == 0.0 {
                argmax_axis(&logprobs, -1, false)?
            } else {
                mlx_rs::random::categorical(logprobs.multiply(Array::from_f32((1.0 / opts.temperature) as f32))?, None, None, None)?
            };
            let id = next.item_cast::<u32>();
            if self.eos_ids.contains(&id) {
                break;
            }
            seq.push(id as i32);
            feed = vec![id as i32];
        }
        Ok(seq[start..].iter().map(|x| *x as u32).collect())
    }
}

impl Teacher for MlxTeacher {
    fn name(&self) -> &str {
        &self.spec.name
    }

    fn ask(&mut self, prompt: &str, opts: Ask) -> Result<String> {
        let ids = self.generate_ids(prompt, opts)?;
        self.tok.decode(&ids, false).map_err(|e| anyhow!("tokenizer: {e}"))
    }
}
