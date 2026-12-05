// SPDX-License-Identifier: Apache-2.0
//! A dense decoder (Qwen3, Qwen2, Llama) as plain functions over an MLX weight
//! map, reading the mlx-lm on-disk layout (affine-quantized or float).
//!
//! Any tensor can be overridden per call (`Overrides`), which is how DWQ feeds
//! its trainable scales and biases through `value_and_grad` without a module system.

use anyhow::{anyhow, bail, Context as _, Result};
use mlx_rs::fast::{self, ScaledDotProductAttentionMask};
use mlx_rs::ops::{self, QuantizedMatmulOptions};
use mlx_rs::{Array, Dtype};
use serde_json::Value;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

pub type Overrides<'a> = HashMap<&'a str, &'a Array>;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Quant {
    pub bits: i32,
    pub group_size: i32,
}

pub struct Config {
    pub model_type: String,
    pub raw: Value,
    pub hidden: i32,
    pub heads: i32,
    pub kv_heads: i32,
    pub head_dim: i32,
    pub layers: usize,
    pub eps: f32,
    pub rope_theta: f32,
    pub rope_freqs: Option<Array>,
    pub tie: bool,
    pub qk_norm: bool,
}

pub struct Model {
    pub dir: PathBuf,
    pub cfg: Config,
    pub weights: HashMap<String, Array>,
    /// Which safetensors file each tensor came from, so a save keeps the shard layout.
    pub files: HashMap<String, String>,
    pub metadata: HashMap<String, String>,
    /// LoRA scale: `y += scale * (x @ lora_a) @ lora_b` wherever `<path>.lora_a/b` exist
    /// (in the weights, from `load_adapter`, or in the per-call overrides while training).
    pub lora_scale: f32,
}

fn f(v: &Value, k: &str) -> Option<f64> {
    v.get(k).and_then(|x| x.as_f64())
}

fn llama3_freqs(raw: &Value, dims: i32, base: f32) -> Option<Array> {
    let rs = raw.get("rope_scaling")?;
    let kind = rs.get("rope_type").or_else(|| rs.get("type"))?.as_str()?;
    if kind != "llama3" {
        return None;
    }
    let factor = f(rs, "factor")? as f32;
    let low = f(rs, "low_freq_factor").unwrap_or(1.0) as f32;
    let high = f(rs, "high_freq_factor").unwrap_or(4.0) as f32;
    let old = f(rs, "original_max_position_embeddings").unwrap_or(8192.0) as f32;
    let low_wl = old / low;
    let high_wl = old / high;
    let v: Vec<f32> = (0..dims / 2)
        .map(|i| {
            let fr = base.powf(2.0 * i as f32 / dims as f32);
            let wl = 2.0 * std::f32::consts::PI * fr;
            let fr = if wl > low_wl { fr * factor } else { fr };
            if wl > high_wl && wl < low_wl {
                let s = (old / wl - low) / (high - low);
                fr / ((1.0 - s) / factor + s)
            } else {
                fr
            }
        })
        .collect();
    Some(Array::from_slice(&v, &[dims / 2]))
}

impl Config {
    pub fn load(dir: &Path) -> Result<Config> {
        let raw: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).context("config.json")?)?;
        let model_type = raw["model_type"].as_str().unwrap_or("").to_string();
        if !matches!(model_type.as_str(), "qwen3" | "qwen2" | "llama") {
            bail!("model_type {model_type:?} is not supported by the Rust backend yet (qwen3, qwen2, llama)");
        }
        let i = |k: &str| raw.get(k).and_then(|x| x.as_i64()).ok_or_else(|| anyhow!("config.json: missing {k}"));
        let hidden = i("hidden_size")? as i32;
        let heads = i("num_attention_heads")? as i32;
        let kv_heads = raw.get("num_key_value_heads").and_then(|x| x.as_i64()).unwrap_or(heads as i64) as i32;
        let head_dim = raw.get("head_dim").and_then(|x| x.as_i64()).map(|x| x as i32).unwrap_or(hidden / heads);
        let rope_theta = f(&raw, "rope_theta").unwrap_or(10000.0) as f32;
        Ok(Config {
            hidden,
            heads,
            kv_heads,
            head_dim,
            layers: i("num_hidden_layers")? as usize,
            eps: f(&raw, "rms_norm_eps").unwrap_or(1e-6) as f32,
            rope_theta,
            rope_freqs: llama3_freqs(&raw, head_dim, rope_theta),
            tie: raw.get("tie_word_embeddings").and_then(|x| x.as_bool()).unwrap_or(false),
            qk_norm: model_type == "qwen3",
            model_type,
            raw,
        })
    }

    fn qcfg(&self) -> Option<&Value> {
        self.raw.get("quantization").or_else(|| self.raw.get("quantization_config"))
    }

    /// Quantization of the module at `path`, if it is quantized.
    pub fn quant(&self, path: &str) -> Option<Quant> {
        let q = self.qcfg()?;
        let mode = q.get("mode").and_then(|m| m.as_str()).unwrap_or("affine");
        let base = Quant {
            bits: q.get("bits").and_then(|x| x.as_i64()).unwrap_or(4) as i32,
            group_size: q.get("group_size").and_then(|x| x.as_i64()).unwrap_or(64) as i32,
        };
        if mode != "affine" {
            return None;
        }
        match q.get(path) {
            Some(Value::Bool(false)) => None,
            Some(Value::Object(o)) => {
                if o.get("mode").and_then(|m| m.as_str()).is_some_and(|m| m != "affine") {
                    return None;
                }
                Some(Quant {
                    bits: o.get("bits").and_then(|x| x.as_i64()).map(|x| x as i32).unwrap_or(base.bits),
                    group_size: o.get("group_size").and_then(|x| x.as_i64()).map(|x| x as i32).unwrap_or(base.group_size),
                })
            }
            _ => Some(base),
        }
    }
}

impl Model {
    pub fn load(dir: &Path) -> Result<Model> {
        let cfg = Config::load(dir)?;
        let mut weights = HashMap::new();
        let mut files = HashMap::new();
        let mut metadata = HashMap::new();
        let mut shards: Vec<PathBuf> = std::fs::read_dir(dir)?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|x| x == "safetensors"))
            .collect();
        shards.sort();
        if shards.is_empty() {
            bail!("no *.safetensors in {}", dir.display());
        }
        for s in shards {
            let (w, meta) = Array::load_safetensors_with_metadata(&s).map_err(|e| anyhow!("{}: {e}", s.display()))?;
            let name = s.file_name().unwrap().to_string_lossy().into_owned();
            for (k, v) in w {
                files.insert(k.clone(), name.clone());
                weights.insert(k, v);
            }
            metadata.extend(meta);
        }
        Ok(Model { dir: dir.to_path_buf(), cfg, weights, files, metadata, lora_scale: 0.0 })
    }

    pub fn is_quantized(&self) -> bool {
        self.cfg.qcfg().is_some()
    }

    /// Module paths of quantized affine layers below 8 bits: what DWQ tunes.
    pub fn dwq_modules(&self) -> Vec<(String, Quant)> {
        let mut out: Vec<(String, Quant)> = self
            .weights
            .keys()
            .filter_map(|k| k.strip_suffix(".scales"))
            .filter(|p| self.weights.contains_key(&format!("{p}.biases")))
            .filter_map(|p| self.cfg.quant(p).map(|q| (p.to_string(), q)))
            .filter(|(_, q)| q.bits < 8)
            .collect();
        out.sort_by(|a, b| a.0.cmp(&b.0));
        out
    }

    /// Every tensor `mlx_lm.quant.dwq.dwq_quantize` trains: the scales and biases of affine
    /// layers below 8 bits, plus every float tensor outside quantized modules (norm weights,
    /// unquantized layers). The latter is a side effect of mlx-lm loading models unfrozen;
    /// kept for parity with the Python stage.
    pub fn dwq_trainable(&self) -> Vec<String> {
        let tuned: std::collections::HashSet<String> = self.dwq_modules().into_iter().map(|(p, _)| p).collect();
        let mut out: Vec<String> = self
            .weights
            .iter()
            .filter(|(k, a)| {
                let (p, leaf) = k.rsplit_once('.').unwrap_or(("", k));
                if self.has(&format!("{p}.scales")) {
                    tuned.contains(p) && (leaf == "scales" || leaf == "biases")
                } else {
                    matches!(a.dtype(), Dtype::Float32 | Dtype::Float16 | Dtype::Bfloat16)
                }
            })
            .map(|(k, _)| k.clone())
            .collect();
        out.sort();
        out
    }

    fn get<'a>(&'a self, o: &'a Overrides, k: &str) -> Result<&'a Array> {
        if let Some(a) = o.get(k) {
            return Ok(a);
        }
        self.weights.get(k).ok_or_else(|| anyhow!("missing tensor {k}"))
    }

    fn has(&self, k: &str) -> bool {
        self.weights.contains_key(k)
    }

    /// `x @ W.T (+ b)` for a float or affine-quantized `path`.
    pub fn linear(&self, o: &Overrides, path: &str, x: &Array) -> Result<Array> {
        let w = self.get(o, &format!("{path}.weight"))?;
        let y = if self.has(&format!("{path}.scales")) {
            let q = self.cfg.quant(path).ok_or_else(|| anyhow!("{path} has scales but no quantization config"))?;
            let opts = QuantizedMatmulOptions { group_size: Some(q.group_size), bits: Some(q.bits), transpose: true, ..Default::default() };
            let s = self.get(o, &format!("{path}.scales"))?;
            let b = self.get(o, &format!("{path}.biases"))?;
            ops::quantized_matmul(x, w, s, Some(b), opts)?
        } else {
            x.matmul(w.t())?
        };
        let bk = format!("{path}.bias");
        let y = if self.has(&bk) { y.add(self.get(o, &bk)?)? } else { y };
        let (ak, bk) = (format!("{path}.lora_a"), format!("{path}.lora_b"));
        if let (Ok(a), Ok(b)) = (self.get(o, &ak), self.get(o, &bk)) {
            // mlx_lm LoRALinear: y + (scale * (x @ a) @ b).astype(x.dtype)
            let z = x.matmul(a)?.matmul(b)?.multiply(Array::from_f32(self.lora_scale))?;
            return Ok(y.add(z.as_dtype(x.dtype())?)?);
        }
        Ok(y)
    }

    fn embed(&self, o: &Overrides, ids: &Array) -> Result<Array> {
        let p = "model.embed_tokens";
        let w = self.get(o, &format!("{p}.weight"))?;
        if self.has(&format!("{p}.scales")) {
            let q = self.cfg.quant(p).ok_or_else(|| anyhow!("embed has scales but no quantization config"))?;
            let s = self.get(o, &format!("{p}.scales"))?;
            let b = self.get(o, &format!("{p}.biases"))?;
            let opts = ops::DequantizeOptions { group_size: Some(q.group_size), bits: Some(q.bits), ..Default::default() };
            Ok(ops::dequantize(w.take_axis(ids, 0)?, s.take_axis(ids, 0)?, Some(&b.take_axis(ids, 0)?), opts)?)
        } else {
            Ok(w.take_axis(ids, 0)?)
        }
    }

    fn norm(&self, o: &Overrides, path: &str, x: &Array) -> Result<Array> {
        Ok(fast::rms_norm(x, Some(self.get(o, &format!("{path}.weight"))?), self.cfg.eps)?)
    }

    fn rope(&self, x: &Array) -> Result<Array> {
        let c = &self.cfg;
        Ok(match &c.rope_freqs {
            Some(fr) => fast::rope(x, c.head_dim, false, None, 1.0, 0, Some(fr))?,
            None => fast::rope(x, c.head_dim, false, c.rope_theta, 1.0, 0, None)?,
        })
    }

    fn attention(&self, o: &Overrides, p: &str, x: &Array) -> Result<Array> {
        let c = &self.cfg;
        let (b, t) = (x.shape()[0], x.shape()[1]);
        let heads = |y: Array, n: i32, norm: &str| -> Result<Array> {
            let y = y.reshape(&[b, t, n, c.head_dim])?;
            let y = if c.qk_norm { self.norm(o, &format!("{p}.{norm}"), &y)? } else { y };
            Ok(y.transpose_axes(&[0, 2, 1, 3])?)
        };
        let q = self.rope(&heads(self.linear(o, &format!("{p}.q_proj"), x)?, c.heads, "q_norm")?)?;
        let k = self.rope(&heads(self.linear(o, &format!("{p}.k_proj"), x)?, c.kv_heads, "k_norm")?)?;
        let v = self.linear(o, &format!("{p}.v_proj"), x)?.reshape(&[b, t, c.kv_heads, c.head_dim])?.transpose_axes(&[0, 2, 1, 3])?;
        let scale = (c.head_dim as f32).powf(-0.5);
        let y = fast::scaled_dot_product_attention(q, k, v, scale, ScaledDotProductAttentionMask::Causal, None)?;
        let y = y.transpose_axes(&[0, 2, 1, 3])?.reshape(&[b, t, c.heads * c.head_dim])?;
        self.linear(o, &format!("{p}.o_proj"), &y)
    }

    fn mlp(&self, o: &Overrides, p: &str, x: &Array) -> Result<Array> {
        let g = mlx_rs::nn::silu(self.linear(o, &format!("{p}.gate_proj"), x)?)?;
        let u = self.linear(o, &format!("{p}.up_proj"), x)?;
        self.linear(o, &format!("{p}.down_proj"), &g.multiply(u)?)
    }

    /// Logits `[B, T, V]` for int token ids `[B, T]`.
    pub fn forward(&self, o: &Overrides, ids: &Array) -> Result<Array> {
        let mut h = self.embed(o, ids)?;
        for l in 0..self.cfg.layers {
            let p = format!("model.layers.{l}");
            let a = self.attention(o, &format!("{p}.self_attn"), &self.norm(o, &format!("{p}.input_layernorm"), &h)?)?;
            h = h.add(a)?;
            let m = self.mlp(o, &format!("{p}.mlp"), &self.norm(o, &format!("{p}.post_attention_layernorm"), &h)?)?;
            h = h.add(m)?;
        }
        let h = self.norm(o, "model.norm", &h)?;
        let head = if self.cfg.tie || !self.has("lm_head.weight") { "model.embed_tokens" } else { "lm_head" };
        self.linear(o, head, &h)
    }

    /// Load an mlx-lm adapter folder (`adapters.safetensors` + `adapter_config.json`, LoRA only).
    pub fn load_adapter(&mut self, dir: &Path) -> Result<()> {
        let cfg: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("adapter_config.json"))?)?;
        let ft = cfg["fine_tune_type"].as_str().unwrap_or("lora");
        if ft != "lora" {
            bail!("adapter type {ft:?} is not supported (lora only)");
        }
        let lp = &cfg["lora_parameters"];
        self.lora_scale = lp["scale"].as_f64().unwrap_or(20.0) as f32;
        let w = Array::load_safetensors(dir.join("adapters.safetensors")).map_err(|e| anyhow!("adapter: {e}"))?;
        for (k, v) in w {
            if !(k.ends_with(".lora_a") || k.ends_with(".lora_b")) {
                bail!("adapter tensor {k} is not a LoRA matrix");
            }
            self.weights.insert(k, v);
        }
        Ok(())
    }

    /// Bits per weight as mlx-lm's `compute_bits_per_weight` counts it (all tensors' bytes over weight count).
    pub fn bits_per_weight(&self) -> f64 {
        let mut bytes = 0f64;
        let mut params = 0f64;
        for (k, a) in &self.weights {
            let n = a.size() as f64;
            bytes += a.nbytes() as f64;
            let Some(path) = k.strip_suffix(".weight") else { continue };
            params += match (self.has(&format!("{path}.scales")), self.cfg.quant(path)) {
                (true, Some(q)) => n * 32.0 / q.bits as f64,
                _ => n,
            };
        }
        bytes * 8.0 / params
    }

    /// Write the model to `dst` in the same layout, with `updated` tensors replaced (cast to `dtype`).
    pub fn save(&self, dst: &Path, updated: &HashMap<String, Array>, dtype: Dtype) -> Result<()> {
        std::fs::create_dir_all(dst)?;
        for e in std::fs::read_dir(&self.dir)? {
            let p = e?.path();
            if p.is_file() && p.extension().is_none_or(|x| x != "safetensors") {
                std::fs::copy(&p, dst.join(p.file_name().unwrap()))?;
            }
        }
        let mut by_file: HashMap<&str, Vec<(&str, Array)>> = HashMap::new();
        for (k, a) in self.weights.iter().filter(|(k, _)| self.files.contains_key(*k)) {
            let a = match updated.get(k) {
                Some(u) => u.as_dtype(dtype)?,
                None => a.clone(),
            };
            by_file.entry(self.files[k].as_str()).or_default().push((k.as_str(), a));
        }
        let mut meta = self.metadata.clone();
        meta.entry("format".into()).or_insert_with(|| "mlx".into());
        for (file, arrays) in by_file {
            Array::save_safetensors(arrays, &meta, dst.join(file)).map_err(|e| anyhow!("save {file}: {e}"))?;
        }
        Ok(())
    }
}

/// Attention keys and values of the tokens seen so far, one pair per layer
/// (`[B, kv_heads, T, head_dim]`), so generation runs each new token once.
#[derive(Default)]
pub struct KvCache {
    layers: Vec<(Array, Array)>,
    /// Tokens seen so far.
    pub len: i32,
}

impl Model {
    fn attention_cached(&self, l: usize, x: &Array, cache: &mut KvCache) -> Result<Array> {
        let (c, o) = (&self.cfg, Overrides::new());
        let p = format!("model.layers.{l}.self_attn");
        let (b, t) = (x.shape()[0], x.shape()[1]);
        let heads = |y: Array, n: i32, norm: &str| -> Result<Array> {
            let y = y.reshape(&[b, t, n, c.head_dim])?;
            let y = if c.qk_norm { self.norm(&o, &format!("{p}.{norm}"), &y)? } else { y };
            let y = y.transpose_axes(&[0, 2, 1, 3])?;
            Ok(match &c.rope_freqs {
                Some(fr) => fast::rope(&y, c.head_dim, false, None, 1.0, cache.len, Some(fr))?,
                None => fast::rope(&y, c.head_dim, false, c.rope_theta, 1.0, cache.len, None)?,
            })
        };
        let q = heads(self.linear(&o, &format!("{p}.q_proj"), x)?, c.heads, "q_norm")?;
        let mut k = heads(self.linear(&o, &format!("{p}.k_proj"), x)?, c.kv_heads, "k_norm")?;
        let mut v = self.linear(&o, &format!("{p}.v_proj"), x)?.reshape(&[b, t, c.kv_heads, c.head_dim])?.transpose_axes(&[0, 2, 1, 3])?;
        if let Some((pk, pv)) = cache.layers.get(l) {
            k = ops::concatenate(&[pk, &k], 2)?;
            v = ops::concatenate(&[pv, &v], 2)?;
        }
        let scale = (c.head_dim as f32).powf(-0.5);
        // New tokens may not see each other's future: a first call masks causally, later calls feed one token.
        let y = if t > 1 {
            if cache.len > 0 {
                bail!("forward_cached takes one token at a time once the cache holds tokens");
            }
            fast::scaled_dot_product_attention(q, &k, &v, scale, ScaledDotProductAttentionMask::Causal, None)?
        } else {
            fast::scaled_dot_product_attention(q, &k, &v, scale, None::<ScaledDotProductAttentionMask>, None)?
        };
        if l < cache.layers.len() {
            cache.layers[l] = (k, v);
        } else {
            cache.layers.push((k, v));
        }
        let y = y.transpose_axes(&[0, 2, 1, 3])?.reshape(&[b, t, c.heads * c.head_dim])?;
        self.linear(&o, &format!("{p}.o_proj"), &y)
    }

    /// [`Model::forward`] for the tokens after those already in `cache`: logits `[B, T_new, V]`.
    /// Start with the whole prompt and an empty cache, then feed one token per call.
    pub fn forward_cached(&self, ids: &Array, cache: &mut KvCache) -> Result<Array> {
        let o = Overrides::new();
        let mut h = self.embed(&o, ids)?;
        for l in 0..self.cfg.layers {
            let p = format!("model.layers.{l}");
            let a = self.attention_cached(l, &self.norm(&o, &format!("{p}.input_layernorm"), &h)?, cache)?;
            h = h.add(a)?;
            let m = self.mlp(&o, &format!("{p}.mlp"), &self.norm(&o, &format!("{p}.post_attention_layernorm"), &h)?)?;
            h = h.add(m)?;
        }
        cache.len += ids.shape()[1];
        let h = self.norm(&o, "model.norm", &h)?;
        let head = if self.cfg.tie || !self.has("lm_head.weight") { "model.embed_tokens" } else { "lm_head" };
        self.linear(&o, head, &h)
    }
}
