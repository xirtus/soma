// SPDX-License-Identifier: Apache-2.0
//! Selective LoRA recovery (`mlx_recover.stages.recover_lora`): adapters only on the
//! low-bit layers, trained against the teacher dump, saved unfused in mlx-lm adapter format.

use super::data::{batches, Row};
use super::chunk;
use super::dwq::Adam;
use super::model::{Model, Overrides};
use super::teacher::Teacher;
use anyhow::{anyhow, bail, Result};
use mlx_rs::error::Exception;
use mlx_rs::{Array, Dtype};
use std::path::Path;
use std::rc::Rc;

/// `select_targets`: quantized modules at or below `max_bits` whose path matches a glob.
pub fn select_targets(model: &Model, max_bits: i32, globs: &[String]) -> Result<Vec<String>> {
    let res: Vec<regex::Regex> = globs.iter().map(|g| regex::Regex::new(&crate::recipe::fnmatch_regex(g))).collect::<Result<_, _>>()?;
    let mut out: Vec<String> = Vec::new();
    for p in model
        .weights
        .keys()
        .filter_map(|k| k.strip_suffix(".scales"))
        .filter(|p| model.cfg.quant(p).is_some_and(|q| q.bits <= max_bits))
        .filter(|p| res.iter().any(|r| r.is_match(p)))
    {
        let w = model.weights.get(&format!("{p}.weight")).ok_or_else(|| anyhow!("missing {p}.weight"))?;
        if w.shape().len() != 2 {
            bail!("recover_lora: MoE/3D target {p} (shape {:?}) is not supported by fnords-rs LoRA; exclude switch_mlp with `match` or use the Python backend", w.shape());
        }
        out.push(p.to_string());
    }
    out.sort();
    Ok(out)
}

pub struct LoraConfig {
    pub epochs: u32,
    pub learning_rate: f32,
    pub temperature: f32,
    pub ce_weight: f32,
    pub batch_size: usize,
    pub max_seq_length: usize,
    pub seed: i64,
}

pub struct LoraResult {
    /// `<path>.lora_a` / `<path>.lora_b`, float32.
    pub params: Vec<(String, Array)>,
    /// Loss of every step, in order (compared step by step against Python in `scripts/lora_parity.sh`).
    pub losses: Vec<f32>,
    pub step_seconds: Vec<f64>,
    /// Real (unpadded) prediction positions seen in training.
    pub train_tokens: u64,
    pub seconds: f64,
    /// Peak MLX memory during training alone (reset just before the first step).
    pub peak_memory_bytes: u64,
}

/// Shapes of a quantized or float linear: (input dims, output dims).
fn dims(model: &Model, path: &str) -> Result<(i32, i32)> {
    let w = model.weights.get(&format!("{path}.weight")).ok_or_else(|| anyhow!("missing {path}.weight"))?;
    if w.shape().len() != 2 {
        bail!("{path}: LoRA expects a 2D linear weight, got shape {:?} (MoE switch_mlp is not supported)", w.shape());
    }
    let out = w.shape()[0];
    let inp = match model.cfg.quant(path) {
        Some(q) if model.weights.contains_key(&format!("{path}.scales")) => w.shape()[1] * 32 / q.bits,
        _ => w.shape()[1],
    };
    Ok((inp, out))
}

/// Initial adapters as mlx-lm makes them: `a ~ U(-1/sqrt(in), 1/sqrt(in))` of shape (in, r), `b = 0`.
pub fn init_params(model: &Model, targets: &[String], rank: i32, seed: u64) -> Result<Vec<(String, Array)>> {
    if rank <= 0 {
        bail!("LoRA rank must be > 0");
    }
    mlx_rs::random::seed(seed)?;
    let mut out = Vec::new();
    for t in targets {
        let (i, o) = dims(model, t)?;
        let s = 1.0 / (i as f32).sqrt();
        out.push((format!("{t}.lora_a"), mlx_rs::random::uniform::<f32, f32>(-s, s, &[i, rank], None)?));
        out.push((format!("{t}.lora_b"), mlx_rs::ops::zeros::<f32>(&[rank, o])?));
    }
    Ok(out)
}

/// Check a saved start (`adapters.safetensors` layout) against the fresh init: same keys, same shapes.
/// This is how Python and Rust start from the same point (`FNORDS_LORA_INIT`).
pub fn load_init(path: &Path, fresh: &[(String, Array)]) -> Result<Vec<(String, Array)>> {
    let mut w = Array::load_safetensors(path).map_err(|e| anyhow!("{}: {e}", path.display()))?;
    let mut out = Vec::with_capacity(fresh.len());
    for (k, a) in fresh {
        let v = w.remove(k).ok_or_else(|| anyhow!("{} has no {k}", path.display()))?;
        if v.shape() != a.shape() {
            bail!("{k}: shape {:?} in {} but this model needs {:?}", v.shape(), path.display(), a.shape());
        }
        out.push((k.clone(), v.as_dtype(Dtype::Float32)?));
    }
    if let Some(k) = w.keys().next() {
        bail!("{} has {k}, which is not a LoRA target here (different max_bits, match or rank?)", path.display());
    }
    Ok(out)
}

/// Write LoRA matrices as mlx-lm's `adapters.safetensors`.
pub fn save(params: &[(String, Array)], path: &Path) -> Result<()> {
    Array::save_safetensors(params.iter().map(|(k, a)| (k.as_str(), a)), None, path).map_err(|e| anyhow!("{}: {e}", path.display()))
}

/// Train `init` against the teacher dump. LoRA scale and dropout are read from `model`
/// (`lora_scale`, `lora_dropout`).
pub fn train(model: &Model, init: Vec<(String, Array)>, train: &[Row], teacher: &Teacher, cfg: &LoraConfig, log: &dyn Fn(&str)) -> Result<LoraResult> {
    let keys: Vec<String> = init.iter().map(|(k, _)| k.clone()).collect();
    let mut params: Vec<Array> = init.into_iter().map(|(_, a)| a).collect();
    let n = keys.len();
    let (temp, ce_w) = (cfg.temperature, cfg.ce_weight);
    // args = params ++ [x, y, teacher logits, teacher ids, mask]
    let shared = Rc::new(model.shallow());
    let loss_fn = |args: &[Array]| -> std::result::Result<Vec<Array>, Exception> {
        let o: Overrides = keys.iter().map(|k| k.as_str()).zip(args[..n].iter()).collect();
        // Head chunked and checkpointed, blocks recomputed in the backward pass (chunk.rs).
        Ok(vec![chunk::loss(&shared, &o, &args[n], &args[n + 2], &args[n + 3], &args[n + 4], temp, Some(&args[n + 1]), ce_w)?])
    };
    let argnums: Vec<i32> = (0..n as i32).collect();
    let mut vg = mlx_rs::transforms::value_and_grad_with_argnums(loss_fn, &argnums[..]);
    let mut opt = Adam::new(cfg.learning_rate, false, &params)?;
    let t0 = std::time::Instant::now();
    let mut losses = Vec::new();
    let mut step_seconds = Vec::new();
    let mut train_tokens = 0u64;
    let _ = mlx_rs::memory::reset_peak_memory();
    for ep in 0..cfg.epochs {
        for (i, b) in batches(train, cfg.batch_size, cfg.max_seq_length, cfg.seed)?.iter().enumerate() {
            let ts = std::time::Instant::now();
            let (tl, ids) = teacher.get("train", i)?;
            let mut args = params.clone();
            args.extend([b.inputs(), b.targets(), tl, ids, b.mask()]);
            let (vals, grads) = vg(&args)?;
            opt.update(&mut params, &grads)?;
            let mut ev: Vec<&Array> = params.iter().chain(opt.m.iter()).chain(opt.v.iter()).collect();
            ev.push(&vals[0]);
            mlx_rs::transforms::eval(ev)?;
            let l = vals[0].try_item_cast::<f32>()?;
            losses.push(l);
            step_seconds.push(ts.elapsed().as_secs_f64());
            train_tokens += b.lengths.iter().map(|&l| l.min(b.width).saturating_sub(1) as u64).sum::<u64>();
            if (i + 1) % 20 == 0 {
                let k = losses.len().min(20);
                let avg: f32 = losses[losses.len() - k..].iter().sum::<f32>() / k as f32;
                let peak = mlx_rs::memory::peak_memory().unwrap_or(0) as f64 / 1e9;
                log(&format!("lora: epoch={ep} it={i} avg_loss={avg:.4} peak_memory_gb={peak:.3}"));
            }
        }
    }
    let seconds = t0.elapsed().as_secs_f64();
    let peak_memory_bytes = mlx_rs::memory::peak_memory().unwrap_or(0) as u64;
    Ok(LoraResult { params: keys.iter().cloned().zip(params).collect(), losses, step_seconds, train_tokens, seconds, peak_memory_bytes })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mlx::model::Config;
    use mlx_rs::ops;
    use std::collections::HashMap;

    fn one_linear(bits: i32) -> Model {
        let raw = serde_json::json!({"quantization": {"group_size": 64, "bits": bits}});
        let cfg = Config {
            model_type: "llama".into(),
            raw,
            hidden: 128,
            heads: 1,
            kv_heads: 1,
            head_dim: 128,
            layers: 0,
            eps: 1e-6,
            rope_theta: 1e4,
            rope_scale: 1.0,
            rope_traditional: false,
            rope_freqs: None,
            tie: false,
            qk_norm: false,
            attn_scale: 128f32.powf(-0.5),
            embed_mult: 1.0,
            residual_mult: 1.0,
            logits_scaling: 1.0,
            moe: None,
        };
        let w = mlx_rs::random::normal::<f32>(&[32, 128], None, None, None).unwrap();
        let (wq, s, b) = ops::quantize(&w, ops::QuantizeOptions { group_size: Some(64), bits: Some(bits), ..Default::default() }).unwrap();
        let weights = HashMap::from([("l.weight".to_string(), wq), ("l.scales".to_string(), s), ("l.biases".to_string(), b.unwrap())]);
        Model { dir: "".into(), cfg, weights, files: HashMap::new(), metadata: HashMap::new(), lora_scale: 2.0, lora_dropout: 0.0 }
    }

    #[test]
    fn zero_init_is_identity_and_b_matters() {
        mlx_rs::random::seed(0).unwrap();
        let m = one_linear(3);
        assert_eq!(dims(&m, "l").unwrap(), (128, 32));
        let x = mlx_rs::random::normal::<f32>(&[2, 5, 128], None, None, None).unwrap();
        let base = m.linear(&Overrides::new(), "l", &x).unwrap();

        let init = init_params(&m, &["l".to_string()], 4, 0).unwrap();
        assert_eq!((init[0].0.as_str(), init[0].1.shape()), ("l.lora_a", &[128, 4][..]));
        assert_eq!((init[1].0.as_str(), init[1].1.shape()), ("l.lora_b", &[4, 32][..]));
        let o: Overrides = init.iter().map(|(k, a)| (k.as_str(), a)).collect();
        assert!(m.linear(&o, "l", &x).unwrap().all_close(&base, 0.0, 0.0, None).unwrap(), "b = 0 must leave the layer unchanged");

        let b1 = ops::ones::<f32>(&[4, 32]).unwrap();
        let o: Overrides = HashMap::from([("l.lora_a", &init[0].1), ("l.lora_b", &b1)]);
        let want = base.add(x.matmul(&init[0].1).unwrap().matmul(&b1).unwrap().multiply(Array::from_f32(2.0)).unwrap()).unwrap();
        assert!(m.linear(&o, "l", &x).unwrap().all_close(&want, 1e-4, 1e-4, None).unwrap());
    }

    #[test]
    fn targets_follow_bits_and_globs() {
        let m = one_linear(3);
        assert_eq!(select_targets(&m, 3, &["*".into()]).unwrap(), vec!["l"]);
        assert!(select_targets(&m, 2, &["*".into()]).unwrap().is_empty());
        assert!(select_targets(&m, 3, &["model.*".into()]).unwrap().is_empty());
    }

    #[test]
    fn init_round_trips_and_rejects_other_shapes() {
        let m = one_linear(3);
        let t = ["l".to_string()];
        let init = init_params(&m, &t, 4, 7).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let f = dir.path().join("adapter_init.safetensors");
        save(&init, &f).unwrap();
        let back = load_init(&f, &init_params(&m, &t, 4, 8).unwrap()).unwrap();
        assert!(back[0].1.all_close(&init[0].1, 0.0, 0.0, None).unwrap());
        assert!(load_init(&f, &init_params(&m, &t, 8, 7).unwrap()).is_err(), "rank 8 must not accept a rank 4 start");
    }
}
