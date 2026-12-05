// SPDX-License-Identifier: Apache-2.0
//! Selective LoRA recovery (`mlx_recover.stages.recover_lora`): adapters only on the
//! low-bit layers, trained against the teacher dump, saved unfused in mlx-lm adapter format.

use super::data::{batches, Row};
use super::dwq::{distill_loss, Adam};
use super::model::{Model, Overrides};
use super::teacher::Teacher;
use anyhow::{anyhow, Result};
use mlx_rs::error::Exception;
use mlx_rs::ops::indexing::take_along_axis;
use mlx_rs::{Array, Dtype};

/// `select_targets`: quantized modules at or below `max_bits` whose path matches a glob.
pub fn select_targets(model: &Model, max_bits: i32, globs: &[String]) -> Result<Vec<String>> {
    let res: Vec<regex::Regex> = globs.iter().map(|g| regex::Regex::new(&crate::recipe::fnmatch_regex(g))).collect::<Result<_, _>>()?;
    let mut out: Vec<String> = model
        .weights
        .keys()
        .filter_map(|k| k.strip_suffix(".scales"))
        .filter(|p| model.cfg.quant(p).is_some_and(|q| q.bits <= max_bits))
        .filter(|p| res.iter().any(|r| r.is_match(p)))
        .map(String::from)
        .collect();
    out.sort();
    Ok(out)
}

pub struct LoraConfig {
    pub rank: i32,
    pub scale: f32,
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
    pub losses: Vec<f32>,
    pub seconds: f64,
}

/// Shapes of a quantized or float linear: (input dims, output dims).
fn dims(model: &Model, path: &str) -> Result<(i32, i32)> {
    let w = model.weights.get(&format!("{path}.weight")).ok_or_else(|| anyhow!("missing {path}.weight"))?;
    let out = w.shape()[0];
    let inp = match model.cfg.quant(path) {
        Some(q) if model.weights.contains_key(&format!("{path}.scales")) => w.shape()[1] * 32 / q.bits,
        _ => w.shape()[1],
    };
    Ok((inp, out))
}

/// Initial adapters as mlx-lm makes them: `a ~ U(-1/sqrt(in), 1/sqrt(in))` of shape (in, r), `b = 0`.
pub fn init_params(model: &Model, targets: &[String], rank: i32, seed: u64) -> Result<Vec<(String, Array)>> {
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

pub fn train(model: &Model, init: Vec<(String, Array)>, train: &[Row], teacher: &Teacher, cfg: &LoraConfig, log: &dyn Fn(&str)) -> Result<LoraResult> {
    let keys: Vec<String> = init.iter().map(|(k, _)| k.clone()).collect();
    let mut params: Vec<Array> = init.into_iter().map(|(_, a)| a).collect();
    let n = keys.len();
    let (temp, ce_w) = (cfg.temperature, cfg.ce_weight);
    // args = params ++ [x, y, teacher logits, teacher ids, mask]
    let loss_fn = |args: &[Array]| -> std::result::Result<Vec<Array>, Exception> {
        let o: Overrides = keys.iter().map(|k| k.as_str()).zip(args[..n].iter()).collect();
        let logits = model.forward(&o, &args[n]).map_err(|e| Exception::custom(e.to_string()))?;
        let mask = &args[n + 4];
        let mut l = distill_loss(&logits, &args[n + 2], &args[n + 3], mask, temp)?;
        if ce_w != 0.0 {
            let lf = logits.as_dtype(Dtype::Float32)?;
            let y = args[n + 1].expand_dims(-1)?;
            let ce = lf.logsumexp_axis(-1, false)?.subtract(take_along_axis(&lf, &y, -1)?.squeeze_axes(&[-1])?)?;
            let ce = ce.multiply(mask)?.sum(false)?.divide(mask.sum(false)?)?;
            l = l.add(ce.multiply(Array::from_f32(ce_w))?)?;
        }
        Ok(vec![l])
    };
    let argnums: Vec<i32> = (0..n as i32).collect();
    let mut vg = mlx_rs::transforms::value_and_grad_with_argnums(loss_fn, &argnums[..]);
    let mut opt = Adam::new(cfg.learning_rate, false, &params)?;
    let t0 = std::time::Instant::now();
    let mut losses = Vec::new();
    for ep in 0..cfg.epochs {
        for (i, b) in batches(train, cfg.batch_size, cfg.max_seq_length, cfg.seed)?.iter().enumerate() {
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
            if (i + 1) % 20 == 0 {
                let k = losses.len().min(20);
                let avg: f32 = losses[losses.len() - k..].iter().sum::<f32>() / k as f32;
                let peak = mlx_rs::memory::peak_memory().unwrap_or(0) as f64 / 1e9;
                log(&format!("lora: epoch={ep} it={i} avg_loss={avg:.4} peak_memory_gb={peak:.3}"));
            }
        }
    }
    Ok(LoraResult { params: keys.iter().cloned().zip(params).collect(), losses, seconds: t0.elapsed().as_secs_f64() })
}
