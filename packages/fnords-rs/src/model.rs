//! Llama / Qwen3 forward pass over an MLX (mixed-bit) quantized checkpoint, with optional LoRA.
//!
//! Mirrors `mlx_lm.models.{llama,qwen3}` + `nn.QuantizedLinear` / `nn.QuantizedEmbedding` and
//! `mlx_lm.tuner.lora.LoRALinear`. Base weights are plain `Array`s that are never differentiated;
//! the only trainable state is the LoRA `(a, b)` list passed in through [`Lora`].

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use anyhow::{anyhow, bail, Context};
use mlx_rs::error::Result;
use mlx_rs::fast::{self, ScaledDotProductAttentionMask};
use mlx_rs::ops::{self, DequantizeOptions, QuantizedMatmulOptions};
use mlx_rs::{random, Array};
use serde_json::Value;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QuantSpec {
    pub bits: i32,
    pub group_size: i32,
}

/// LoRA state threaded through a forward pass. `params[2*i]` / `params[2*i+1]` are `lora_a` /
/// `lora_b` of the linear whose `lora` index is `i`.
#[derive(Clone, Copy)]
pub struct Lora<'a> {
    pub params: &'a [Array],
    pub scale: f32,
    pub dropout: f32,
    pub train: bool,
}

impl Lora<'_> {
    pub const NONE: Lora<'static> = Lora {
        params: &[],
        scale: 0.0,
        dropout: 0.0,
        train: false,
    };
}

pub struct Linear {
    pub path: String,
    w: Array,
    scales: Option<Array>,
    biases: Option<Array>,
    bias: Option<Array>,
    pub quant: Option<QuantSpec>,
    pub lora: Option<usize>,
}

impl Linear {
    pub fn new(path: &str, w: Array, quant: Option<(QuantSpec, Array, Array)>, bias: Option<Array>) -> Self {
        let (quant, scales, biases) = match quant {
            Some((q, s, b)) => (Some(q), Some(s), Some(b)),
            None => (None, None, None),
        };
        Linear {
            path: path.to_string(),
            w,
            scales,
            biases,
            bias,
            quant,
            lora: None,
        }
    }

    fn load(path: &str, ws: &mut HashMap<String, Array>, qc: &QuantConfig) -> anyhow::Result<Self> {
        let w = take(ws, &format!("{path}.weight"))?;
        let quant = match ws.remove(&format!("{path}.scales")) {
            Some(scales) => {
                let biases = ws
                    .remove(&format!("{path}.biases"))
                    .ok_or_else(|| anyhow!("{path}: scales without biases (only affine quantization is supported)"))?;
                Some((qc.spec(path)?, scales, biases))
            }
            None => None,
        };
        let bias = ws.remove(&format!("{path}.bias"));
        Ok(Linear::new(path, w, quant, bias))
    }

    pub fn in_dims(&self) -> i32 {
        match self.quant {
            Some(q) => self.w.shape()[1] * 32 / q.bits,
            None => self.w.shape()[1],
        }
    }

    pub fn out_dims(&self) -> i32 {
        self.w.shape()[0]
    }

    fn base(&self, x: &Array) -> Result<Array> {
        let y = match self.quant {
            Some(q) => ops::quantized_matmul(
                x,
                &self.w,
                self.scales.as_ref().unwrap(),
                self.biases.as_ref(),
                QuantizedMatmulOptions {
                    transpose: true,
                    group_size: Some(q.group_size),
                    bits: Some(q.bits),
                    ..Default::default()
                },
            )?,
            None => x.matmul(self.w.t())?,
        };
        match &self.bias {
            Some(b) => y.add(b),
            None => Ok(y),
        }
    }

    /// `base(x) + (scale * (dropout(x) @ a) @ b).astype(x.dtype)`, exactly as `LoRALinear.__call__`.
    pub fn forward(&self, x: &Array, lora: &Lora) -> Result<Array> {
        let y = self.base(x)?;
        let Some(i) = self.lora else { return Ok(y) };
        if lora.params.is_empty() {
            return Ok(y);
        }
        let (a, b) = (&lora.params[2 * i], &lora.params[2 * i + 1]);
        let xd = if lora.train && lora.dropout > 0.0 {
            let keep = 1.0 - lora.dropout;
            let mask = random::bernoulli(&Array::from_f32(keep), x.shape(), None)?;
            x.multiply(&mask)?.multiply(Array::from_f32(1.0 / keep))?
        } else {
            x.clone()
        };
        let z = xd.matmul(a)?.matmul(b)?;
        let z = z.multiply(Array::from_f32(lora.scale))?.as_dtype(x.dtype())?;
        y.add(&z)
    }
}

pub struct Embedding {
    pub path: String,
    w: Array,
    scales: Option<Array>,
    biases: Option<Array>,
    pub quant: Option<QuantSpec>,
}

impl Embedding {
    fn load(path: &str, ws: &mut HashMap<String, Array>, qc: &QuantConfig) -> anyhow::Result<Self> {
        let w = take(ws, &format!("{path}.weight"))?;
        let scales = ws.remove(&format!("{path}.scales"));
        let biases = ws.remove(&format!("{path}.biases"));
        let quant = match &scales {
            Some(_) if biases.is_none() => bail!("{path}: scales without biases (only affine is supported)"),
            Some(_) => Some(qc.spec(path)?),
            None => None,
        };
        Ok(Embedding {
            path: path.to_string(),
            w,
            scales,
            biases,
            quant,
        })
    }

    /// `QuantizedEmbedding.__call__`: dequantize the gathered rows.
    fn lookup(&self, ids: &Array) -> Result<Array> {
        match self.quant {
            Some(q) => Ok(ops::dequantize(
                self.w.take_axis(ids, 0)?,
                self.scales.as_ref().unwrap().take_axis(ids, 0)?,
                Some(&self.biases.as_ref().unwrap().take_axis(ids, 0)?),
                DequantizeOptions {
                    group_size: Some(q.group_size),
                    bits: Some(q.bits),
                    ..Default::default()
                },
            )?),
            None => self.w.take_axis(ids, 0),
        }
    }

    /// `as_linear`: tied LM head.
    fn as_linear(&self, x: &Array) -> Result<Array> {
        match self.quant {
            Some(q) => Ok(ops::quantized_matmul(
                x,
                &self.w,
                self.scales.as_ref().unwrap(),
                self.biases.as_ref(),
                QuantizedMatmulOptions {
                    transpose: true,
                    group_size: Some(q.group_size),
                    bits: Some(q.bits),
                    ..Default::default()
                },
            )?),
            None => x.matmul(self.w.t()),
        }
    }
}

/// `config["quantization"]`: global `{group_size, bits}` plus per-path overrides (what Fnords'
/// mixed-bit stages write, and what `mlx_lm.utils.load_model`'s class_predicate reads).
pub struct QuantConfig {
    global: Option<QuantSpec>,
    per_path: HashMap<String, QuantSpec>,
}

impl QuantConfig {
    fn parse(cfg: &Value) -> anyhow::Result<Self> {
        let Some(q) = cfg.get("quantization").filter(|v| v.is_object()) else {
            return Ok(QuantConfig {
                global: None,
                per_path: HashMap::new(),
            });
        };
        let spec = |v: &Value| -> Option<QuantSpec> {
            Some(QuantSpec {
                bits: v.get("bits")?.as_i64()? as i32,
                group_size: v.get("group_size")?.as_i64()? as i32,
            })
        };
        let check_mode = |v: &Value, what: &str| -> anyhow::Result<()> {
            match v.get("mode").and_then(Value::as_str) {
                None | Some("affine") => Ok(()),
                Some(m) => bail!("{what}: quantization mode {m:?} is not supported (affine only)"),
            }
        };
        check_mode(q, "quantization")?;
        let mut per_path = HashMap::new();
        for (k, v) in q.as_object().unwrap() {
            if v.is_object() {
                check_mode(v, k)?;
                if let Some(s) = spec(v) {
                    per_path.insert(k.clone(), s);
                }
            }
        }
        Ok(QuantConfig {
            global: spec(q),
            per_path,
        })
    }

    fn spec(&self, path: &str) -> anyhow::Result<QuantSpec> {
        self.per_path
            .get(path)
            .copied()
            .or(self.global)
            .ok_or_else(|| anyhow!("{path} is quantized but config.json has no bits/group_size for it"))
    }
}

/// Rotary embedding as `mlx_lm.models.rope_utils.initialize_rope` builds it (default/linear/llama3).
pub struct Rope {
    dims: i32,
    traditional: bool,
    base: Option<f32>,
    scale: f32,
    freqs: Option<Array>,
}

impl Rope {
    pub fn new(dims: i32, base: f32, traditional: bool, scaling: Option<&Value>) -> anyhow::Result<Self> {
        let rope_type = scaling
            .and_then(|s| s.get("type").or_else(|| s.get("rope_type")))
            .and_then(Value::as_str)
            .unwrap_or("default");
        let f = |key: &str, default: Option<f64>| -> anyhow::Result<f64> {
            scaling
                .and_then(|s| s.get(key))
                .and_then(Value::as_f64)
                .or(default)
                .ok_or_else(|| anyhow!("rope_scaling.{key} missing"))
        };
        match rope_type {
            "default" => Ok(Rope {
                dims,
                traditional,
                base: Some(base),
                scale: 1.0,
                freqs: None,
            }),
            "linear" => Ok(Rope {
                dims,
                traditional,
                base: Some(base),
                scale: (1.0 / f("factor", None)?) as f32,
                freqs: None,
            }),
            "llama3" => {
                let freqs = llama3_freqs(
                    dims,
                    base as f64,
                    f("factor", None)?,
                    f("low_freq_factor", Some(1.0))?,
                    f("high_freq_factor", Some(4.0))?,
                    f("original_max_position_embeddings", Some(8192.0))?,
                );
                let freqs = Array::from_slice(&freqs, &[freqs.len() as i32]);
                Ok(Rope {
                    dims,
                    traditional,
                    base: None,
                    scale: 1.0,
                    freqs: Some(freqs),
                })
            }
            other => bail!("rope type {other:?} is not supported (default, linear, llama3)"),
        }
    }

    pub fn apply(&self, x: &Array) -> Result<Array> {
        fast::rope(
            x,
            self.dims,
            self.traditional,
            self.base,
            self.scale,
            0,
            self.freqs.as_ref(),
        )
    }
}

/// `Llama3RoPE._freqs` (computed in f64 here, f32 in mlx-lm; the difference is below f32 epsilon).
pub fn llama3_freqs(dims: i32, base: f64, factor: f64, low: f64, high: f64, old_ctx: f64) -> Vec<f32> {
    let low_wl = old_ctx / low;
    let high_wl = old_ctx / high;
    (0..dims)
        .step_by(2)
        .map(|i| {
            let freq = base.powf(i as f64 / dims as f64);
            let wl = 2.0 * std::f64::consts::PI * freq;
            let f = if wl > low_wl { freq * factor } else { freq };
            let medium = wl > high_wl && wl < low_wl;
            let smooth = (old_ctx / wl - low) / (high - low);
            let out = if medium {
                f / ((1.0 - smooth) / factor + smooth)
            } else {
                f
            };
            out as f32
        })
        .collect()
}

pub struct Attention {
    pub q_proj: Linear,
    pub k_proj: Linear,
    pub v_proj: Linear,
    pub o_proj: Linear,
    q_norm: Option<Array>,
    k_norm: Option<Array>,
    n_heads: i32,
    n_kv_heads: i32,
    scale: f32,
    eps: f32,
}

impl Attention {
    fn forward(&self, x: &Array, rope: &Rope, lora: &Lora) -> Result<Array> {
        let (b, l) = (x.shape()[0], x.shape()[1]);
        let heads = |y: Array, n: i32, norm: &Option<Array>| -> Result<Array> {
            let y = y.reshape(&[b, l, n, -1])?;
            let y = match norm {
                Some(w) => fast::rms_norm(&y, Some(w), self.eps)?,
                None => y,
            };
            y.transpose_axes(&[0, 2, 1, 3])
        };
        let q = heads(self.q_proj.forward(x, lora)?, self.n_heads, &self.q_norm)?;
        let k = heads(self.k_proj.forward(x, lora)?, self.n_kv_heads, &self.k_norm)?;
        let v = heads(self.v_proj.forward(x, lora)?, self.n_kv_heads, &None)?;
        let q = rope.apply(&q)?;
        let k = rope.apply(&k)?;
        let o =
            fast::scaled_dot_product_attention(&q, &k, &v, self.scale, ScaledDotProductAttentionMask::Causal, None)?;
        let o = o.transpose_axes(&[0, 2, 1, 3])?.reshape(&[b, l, -1])?;
        self.o_proj.forward(&o, lora)
    }
}

pub struct Mlp {
    pub gate_proj: Linear,
    pub up_proj: Linear,
    pub down_proj: Linear,
}

impl Mlp {
    fn forward(&self, x: &Array, lora: &Lora) -> Result<Array> {
        let g = self.gate_proj.forward(x, lora)?;
        let u = self.up_proj.forward(x, lora)?;
        // swiglu: silu(gate) * up
        let h = g.multiply(ops::sigmoid(&g)?)?.multiply(&u)?;
        self.down_proj.forward(&h, lora)
    }
}

pub struct Block {
    pub self_attn: Attention,
    pub mlp: Mlp,
    input_layernorm: Array,
    post_attention_layernorm: Array,
    eps: f32,
}

impl Block {
    fn forward(&self, x: &Array, rope: &Rope, lora: &Lora) -> Result<Array> {
        let r = self
            .self_attn
            .forward(&fast::rms_norm(x, Some(&self.input_layernorm), self.eps)?, rope, lora)?;
        let h = x.add(&r)?;
        let r = self.mlp.forward(
            &fast::rms_norm(&h, Some(&self.post_attention_layernorm), self.eps)?,
            lora,
        )?;
        h.add(&r)
    }
}

pub struct Model {
    pub model_type: String,
    pub embed_tokens: Embedding,
    pub layers: Vec<Block>,
    norm: Array,
    pub lm_head: Option<Linear>,
    rope: Rope,
    eps: f32,
}

fn take(ws: &mut HashMap<String, Array>, key: &str) -> anyhow::Result<Array> {
    ws.remove(key).ok_or_else(|| anyhow!("missing weight {key}"))
}

fn cfg_i(cfg: &Value, key: &str) -> anyhow::Result<i32> {
    cfg.get(key)
        .and_then(Value::as_i64)
        .map(|v| v as i32)
        .ok_or_else(|| anyhow!("config.json: missing {key}"))
}

impl Model {
    pub fn load(dir: &Path) -> anyhow::Result<Self> {
        let cfg: Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).context("reading config.json")?)?;
        let model_type = cfg.get("model_type").and_then(Value::as_str).unwrap_or("").to_string();
        let qwen3 = match model_type.as_str() {
            "llama" => false,
            "qwen3" => true,
            other => bail!("model_type {other:?} is not supported (llama, qwen3)"),
        };
        if let Some(lt) = cfg.get("layer_types").and_then(Value::as_array) {
            if lt.iter().any(|t| t.as_str() != Some("full_attention")) {
                bail!("sliding-window layers are not supported");
            }
        }
        let hidden = cfg_i(&cfg, "hidden_size")?;
        let n_layers = cfg_i(&cfg, "num_hidden_layers")?;
        let n_heads = cfg_i(&cfg, "num_attention_heads")?;
        let n_kv_heads = cfg_i(&cfg, "num_key_value_heads").unwrap_or(n_heads);
        let head_dim = cfg
            .get("head_dim")
            .and_then(Value::as_i64)
            .map(|v| v as i32)
            .unwrap_or(hidden / n_heads);
        let eps = cfg
            .get("rms_norm_eps")
            .and_then(Value::as_f64)
            .ok_or_else(|| anyhow!("missing rms_norm_eps"))? as f32;
        // transformers >= 5 nests these under rope_parameters (qwen3.py handles that; do the same).
        let rope_params = cfg.get("rope_parameters").filter(|v| v.is_object());
        let rope_theta = cfg
            .get("rope_theta")
            .and_then(Value::as_f64)
            .or_else(|| rope_params.and_then(|p| p.get("rope_theta")).and_then(Value::as_f64))
            .unwrap_or(10000.0);
        let rope_scaling = cfg.get("rope_scaling").filter(|v| v.is_object()).or(rope_params);
        let traditional = cfg.get("rope_traditional").and_then(Value::as_bool).unwrap_or(false);
        let tie = cfg
            .get("tie_word_embeddings")
            .and_then(Value::as_bool)
            .unwrap_or(!qwen3);
        let rope = Rope::new(head_dim, rope_theta as f32, traditional, rope_scaling)?;
        let qc = QuantConfig::parse(&cfg)?;

        let mut ws: HashMap<String, Array> = HashMap::new();
        let mut files: Vec<_> = std::fs::read_dir(dir)?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                let n = p.file_name().unwrap().to_string_lossy();
                n.starts_with("model") && n.ends_with(".safetensors")
            })
            .collect();
        files.sort();
        if files.is_empty() {
            bail!("no model*.safetensors in {}", dir.display());
        }
        for f in files {
            ws.extend(Array::load_safetensors(&f).with_context(|| format!("loading {}", f.display()))?);
        }

        let embed_tokens = Embedding::load("model.embed_tokens", &mut ws, &qc)?;
        let mut layers = Vec::with_capacity(n_layers as usize);
        for i in 0..n_layers {
            let p = format!("model.layers.{i}");
            let lin = |name: &str, ws: &mut HashMap<String, Array>| Linear::load(&format!("{p}.{name}"), ws, &qc);
            let self_attn = Attention {
                q_proj: lin("self_attn.q_proj", &mut ws)?,
                k_proj: lin("self_attn.k_proj", &mut ws)?,
                v_proj: lin("self_attn.v_proj", &mut ws)?,
                o_proj: lin("self_attn.o_proj", &mut ws)?,
                q_norm: if qwen3 {
                    Some(take(&mut ws, &format!("{p}.self_attn.q_norm.weight"))?)
                } else {
                    None
                },
                k_norm: if qwen3 {
                    Some(take(&mut ws, &format!("{p}.self_attn.k_norm.weight"))?)
                } else {
                    None
                },
                n_heads,
                n_kv_heads,
                scale: (head_dim as f32).powf(-0.5),
                eps,
            };
            let mlp = Mlp {
                gate_proj: lin("mlp.gate_proj", &mut ws)?,
                up_proj: lin("mlp.up_proj", &mut ws)?,
                down_proj: lin("mlp.down_proj", &mut ws)?,
            };
            layers.push(Block {
                self_attn,
                mlp,
                input_layernorm: take(&mut ws, &format!("{p}.input_layernorm.weight"))?,
                post_attention_layernorm: take(&mut ws, &format!("{p}.post_attention_layernorm.weight"))?,
                eps,
            });
        }
        let norm = take(&mut ws, "model.norm.weight")?;
        let lm_head = if tie {
            ws.remove("lm_head.weight");
            None
        } else {
            Some(Linear::load("lm_head", &mut ws, &qc)?)
        };
        Ok(Model {
            model_type,
            embed_tokens,
            layers,
            norm,
            lm_head,
            rope,
            eps,
        })
    }

    pub fn linears(&self) -> impl Iterator<Item = &Linear> {
        self.layers
            .iter()
            .flat_map(|b| {
                [
                    &b.self_attn.q_proj,
                    &b.self_attn.k_proj,
                    &b.self_attn.v_proj,
                    &b.self_attn.o_proj,
                    &b.mlp.gate_proj,
                    &b.mlp.up_proj,
                    &b.mlp.down_proj,
                ]
            })
            .chain(self.lm_head.iter())
    }

    pub fn linears_mut(&mut self) -> impl Iterator<Item = &mut Linear> {
        self.layers
            .iter_mut()
            .flat_map(|b| {
                [
                    &mut b.self_attn.q_proj,
                    &mut b.self_attn.k_proj,
                    &mut b.self_attn.v_proj,
                    &mut b.self_attn.o_proj,
                    &mut b.mlp.gate_proj,
                    &mut b.mlp.up_proj,
                    &mut b.mlp.down_proj,
                ]
            })
            .chain(self.lm_head.iter_mut())
    }

    /// `ops.quant_map`: path -> spec for every quantized module (embedding included).
    pub fn quant_map(&self) -> BTreeMap<String, QuantSpec> {
        let mut m: BTreeMap<String, QuantSpec> = self
            .linears()
            .filter_map(|l| l.quant.map(|q| (l.path.clone(), q)))
            .collect();
        if let Some(q) = self.embed_tokens.quant {
            m.insert(self.embed_tokens.path.clone(), q);
        }
        m
    }

    /// Attach LoRA to `targets` (in order; `targets[i]` gets params `2i`, `2i+1`) and return
    /// freshly initialised `[a0, b0, a1, b1, ...]` (mlx-lm init: a ~ U(-1/sqrt(in), 1/sqrt(in)), b = 0).
    pub fn attach_lora(&mut self, targets: &[String], rank: i32) -> anyhow::Result<Vec<Array>> {
        let index: HashMap<&str, usize> = targets.iter().enumerate().map(|(i, t)| (t.as_str(), i)).collect();
        let mut params: Vec<Option<(Array, Array)>> = (0..targets.len()).map(|_| None).collect();
        for l in self.linears_mut() {
            if let Some(&i) = index.get(l.path.as_str()) {
                let (din, dout) = (l.in_dims(), l.out_dims());
                let s = 1.0 / (din as f32).sqrt();
                let a = random::uniform::<_, f32>(-s, s, &[din, rank], None)?;
                let b = ops::zeros::<f32>(&[rank, dout])?;
                l.lora = Some(i);
                params[i] = Some((a, b));
            }
        }
        let mut out = Vec::with_capacity(2 * targets.len());
        for (t, p) in targets.iter().zip(params) {
            let (a, b) = p.ok_or_else(|| anyhow!("LoRA target {t} is not a linear layer of this model"))?;
            out.push(a);
            out.push(b);
        }
        Ok(out)
    }

    /// Logits `[B, L, vocab]` for token ids `[B, L]`.
    pub fn forward(&self, ids: &Array, lora: &Lora) -> Result<Array> {
        let mut h = self.embed_tokens.lookup(ids)?;
        for layer in &self.layers {
            h = layer.forward(&h, &self.rope, lora)?;
        }
        let h = fast::rms_norm(&h, Some(&self.norm), self.eps)?;
        match &self.lm_head {
            Some(head) => head.forward(&h, lora),
            None => self.embed_tokens.as_linear(&h),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn quantized_linear(path: &str, out_d: i32, in_d: i32, bits: i32) -> Linear {
        let w = random::normal::<f32>(&[out_d, in_d], None, None, None).unwrap();
        let opts = ops::QuantizeOptions {
            group_size: Some(64),
            bits: Some(bits),
            ..Default::default()
        };
        let (wq, s, b) = ops::quantize(&w, opts).unwrap();
        Linear::new(
            path,
            wq,
            Some((QuantSpec { bits, group_size: 64 }, s, b.unwrap())),
            None,
        )
    }

    #[test]
    fn lora_zero_init_is_identity_and_b_matters() {
        random::seed(0).unwrap();
        let mut l = quantized_linear("model.layers.0.mlp.down_proj", 32, 128, 3);
        assert_eq!(l.in_dims(), 128);
        assert_eq!(l.out_dims(), 32);
        let x = random::normal::<f32>(&[2, 5, 128], None, None, None).unwrap();
        let base = l.forward(&x, &Lora::NONE).unwrap();

        l.lora = Some(0);
        let a = random::uniform::<_, f32>(-0.1, 0.1, &[128, 4], None).unwrap();
        let b = ops::zeros::<f32>(&[4, 32]).unwrap();
        let params = [a.clone(), b];
        let lora = Lora {
            params: &params,
            scale: 2.0,
            dropout: 0.0,
            train: true,
        };
        let y = l.forward(&x, &lora).unwrap();
        assert!(y.all_close(&base, 0.0, 0.0, None).unwrap());

        let b1 = ops::ones::<f32>(&[4, 32]).unwrap();
        let params = [a.clone(), b1.clone()];
        let lora = Lora {
            params: &params,
            scale: 2.0,
            dropout: 0.0,
            train: false,
        };
        let y = l.forward(&x, &lora).unwrap();
        let want = base
            .add(
                x.matmul(&a)
                    .unwrap()
                    .matmul(&b1)
                    .unwrap()
                    .multiply(Array::from_f32(2.0))
                    .unwrap(),
            )
            .unwrap();
        assert!(y.all_close(&want, 1e-4, 1e-4, None).unwrap());
    }

    #[test]
    fn llama3_freqs_match_reference() {
        // Llama 3.2: theta 500000, factor 32, low 1, high 4, original 8192, head_dim 64.
        let f = llama3_freqs(64, 500000.0, 32.0, 1.0, 4.0, 8192.0);
        assert_eq!(f.len(), 32);
        assert!((f[0] - 1.0).abs() < 1e-6); // highest frequency untouched
                                            // lowest frequencies are scaled by `factor`
        let raw_last = 500000f64.powf(62.0 / 64.0);
        assert!(((f[31] as f64) / (raw_last * 32.0) - 1.0).abs() < 1e-5);
    }
}
