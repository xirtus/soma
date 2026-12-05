// SPDX-License-Identifier: Apache-2.0
//! Distilled Weight Quantization: learn the affine scales and biases of a
//! quantized student against a teacher's top-k logits. A port of
//! `mlx_lm.quant.dwq.dwq_quantize` (single machine), plus the KL / perplexity /
//! top-1 measurements of `mlx_recover.ops.evaluate`.

use super::chunk;
use super::data::{batches, Row};
use super::model::{Model, Overrides};
use super::teacher::Teacher;
use anyhow::{anyhow, Result};
use mlx_rs::error::Exception;
use mlx_rs::ops::indexing::{argmax_axis, take_along_axis};
use mlx_rs::{Array, Dtype};
use std::collections::HashMap;
use std::rc::Rc;

/// KL(teacher || student) over the teacher's top-k ids, averaged over real tokens.
/// `ops.distill_loss` / the loss inside `dwq_quantize`.
pub fn distill_loss(logits: &Array, t_logits: &Array, ids: &Array, mask: &Array, temperature: f32) -> std::result::Result<Array, Exception> {
    chunk::distill_sum(logits, t_logits, ids, mask, temperature)?.divide(mask.sum(false)?)
}

#[derive(Debug, Clone, Default)]
pub struct Eval {
    pub ppl: f64,
    pub kl: f64,
    pub top1_agreement: f64,
    pub tokens: u64,
}

/// `ops.evaluate` on `data` (perplexity, and KL / top-1 agreement against `split` of the dump).
pub fn evaluate(model: &Model, o: &Overrides, data: &[Row], bs: usize, max_len: usize, seed: i64, teacher: Option<&Teacher>, split: &str) -> Result<Eval> {
    let (mut nll, mut ntok, mut kl, mut agree) = (0f64, 0f64, 0f64, 0f64);
    for (i, b) in batches(data, bs, max_len, seed)?.iter().enumerate() {
        // Logits a chunk of tokens at a time (chunk::logit_chunk), never [B, T, V] at once.
        let h = chunk::flat(&model.hidden(o, &b.inputs())?)?;
        h.eval()?;
        let (mask, y) = (chunk::flat(&b.mask())?, chunk::flat(&b.targets())?);
        let t = match teacher {
            Some(t) => {
                let (tl, ids) = t.get(split, i)?;
                Some((chunk::flat(&tl)?, chunk::flat(&ids)?))
            }
            None => None,
        };
        for (a, e) in chunk::spans(h.shape()[0]) {
            let logits = model.head(o, &chunk::rows(&h, a, e))?;
            let m = chunk::rows(&mask, a, e);
            let ce = chunk::ce_sum(&logits, &chunk::rows(&y, a, e), &m)?;
            let n = m.sum(false)?;
            let Some((tl, ids)) = &t else {
                mlx_rs::transforms::eval([&ce, &n])?;
                nll += ce.try_item_cast::<f32>()? as f64;
                ntok += n.try_item_cast::<f32>()? as f64;
                continue;
            };
            let (tl, ids) = (chunk::rows(tl, a, e), chunk::rows(ids, a, e));
            let d = chunk::distill_sum(&logits, &tl, &ids, &m, 1.0)?;
            let t_top = take_along_axis(&ids, &argmax_axis(&tl, -1, true)?, -1)?;
            let s_top = argmax_axis(&logits, -1, true)?;
            let ag = s_top.eq(&t_top)?.squeeze_axes(&[-1])?.as_dtype(Dtype::Float32)?.multiply(&m)?.sum(false)?;
            mlx_rs::transforms::eval([&ce, &n, &d, &ag])?;
            nll += ce.try_item_cast::<f32>()? as f64;
            ntok += n.try_item_cast::<f32>()? as f64;
            kl += d.try_item_cast::<f32>()? as f64;
            agree += ag.try_item_cast::<f32>()? as f64;
        }
    }
    Ok(Eval { ppl: (nll / ntok).exp(), kl: kl / ntok, top1_agreement: agree / ntok, tokens: ntok as u64 })
}

pub struct DwqConfig {
    pub learning_rate: f32,
    pub temperature: f32,
    pub batch_size: usize,
    pub max_seq_length: usize,
    pub seed: i64,
    /// Precision the scales/biases are used and stored in (mlx-lm: bfloat16).
    pub dtype: Dtype,
}

pub struct DwqResult {
    /// Trained tensors (see `Model::dwq_trainable`), in float32.
    pub params: HashMap<String, Array>,
    pub initial_valid_loss: f64,
    pub final_valid_loss: f64,
    pub train_tokens: u64,
    pub seconds: f64,
}

/// mlx `optimizers.Adam`, betas (0.9, 0.999), eps 1e-8.
pub(crate) struct Adam {
    pub lr: f32,
    pub bias_correction: bool,
    pub m: Vec<Array>,
    pub v: Vec<Array>,
    pub step: i32,
}

impl Adam {
    pub fn new(lr: f32, bias_correction: bool, params: &[Array]) -> Result<Adam> {
        let z = || params.iter().map(mlx_rs::ops::zeros_like).collect::<std::result::Result<Vec<_>, _>>();
        Ok(Adam { lr, bias_correction, m: z()?, v: z()?, step: 0 })
    }

    pub fn update(&mut self, params: &mut [Array], grads: &[Array]) -> Result<()> {
        let (b1, b2, eps) = (0.9f32, 0.999f32, 1e-8f32);
        self.step += 1;
        if !self.bias_correction {
            for (j, g) in grads.iter().enumerate() {
                let g = g.as_dtype(Dtype::Float32)?;
                let m = self.m[j].multiply(Array::from_f32(b1))?.add(g.multiply(Array::from_f32(1.0 - b1))?)?;
                let v = self.v[j].multiply(Array::from_f32(b2))?.add(g.square()?.multiply(Array::from_f32(1.0 - b2))?)?;
                let upd = Array::from_f32(self.lr).multiply(&m)?.divide(v.sqrt()?.add(Array::from_f32(eps))?)?;
                params[j] = params[j].subtract(upd)?;
                self.m[j] = m;
                self.v[j] = v;
            }
            return Ok(());
        }
        let c1 = Array::from_f32(self.lr / (1.0 - b1.powi(self.step)));
        let c2 = Array::from_f32(1.0 / (1.0 - b2.powi(self.step)).sqrt());
        for (j, g) in grads.iter().enumerate() {
            let g = g.as_dtype(Dtype::Float32)?;
            let m = self.m[j].multiply(Array::from_f32(b1))?.add(g.multiply(Array::from_f32(1.0 - b1))?)?;
            let v = self.v[j].multiply(Array::from_f32(b2))?.add(g.square()?.multiply(Array::from_f32(1.0 - b2))?)?;
            let den = v.sqrt()?.multiply(&c2)?.add(Array::from_f32(eps))?;
            params[j] = params[j].subtract(c1.multiply(&m)?.divide(&den)?)?;
            self.m[j] = m;
            self.v[j] = v;
        }
        Ok(())
    }
}

/// Tune every affine layer below 8 bits. `log` gets progress lines like mlx-lm prints.
pub fn dwq_quantize(model: &Model, train: &[Row], valid: &[Row], teacher: &Teacher, cfg: &DwqConfig, log: &dyn Fn(&str)) -> Result<DwqResult> {
    let mods = model.dwq_modules();
    if mods.is_empty() {
        return Err(anyhow!("recover_dwq: no affine layers below 8 bits to tune"));
    }
    let keys = model.dwq_trainable();
    let mut params: Vec<Array> = keys.iter().map(|k| model.weights[k].as_dtype(Dtype::Float32)).collect::<std::result::Result<_, _>>()?;
    let n_train: usize = params.iter().map(|p| p.size()).sum();
    log(&format!("dwq: {} quantized layers to tune, {} trainable tensors, {:.3}M parameters", mods.len(), keys.len(), n_train as f64 / 1e6));
    let n = keys.len();
    let dtype = cfg.dtype;
    let temp = cfg.temperature;

    // Loss over args = params ++ [inputs, teacher logits, teacher ids, mask]; head chunked and
    // checkpointed, blocks recomputed in the backward pass (see chunk.rs).
    let shared = Rc::new(model.shallow());
    let loss_fn = |args: &[Array]| -> std::result::Result<Vec<Array>, Exception> {
        let cast: Vec<Array> = args[..n].iter().map(|a| a.as_dtype(dtype)).collect::<std::result::Result<_, _>>()?;
        let o: Overrides = keys.iter().map(|k| k.as_str()).zip(cast.iter()).collect();
        Ok(vec![chunk::loss(&shared, &o, &args[n], &args[n + 1], &args[n + 2], &args[n + 3], temp, None, 0.0)?])
    };

    let validate = |params: &[Array]| -> Result<f64> {
        let (mut tot, mut toks) = (0f64, 0f64);
        for (i, b) in batches(valid, cfg.batch_size, cfg.max_seq_length, cfg.seed)?.iter().enumerate() {
            let (tl, ids) = teacher.get("valid", i)?;
            let mask = b.mask();
            let mut args: Vec<Array> = params.to_vec();
            args.extend([b.inputs(), tl, ids, mask.clone()]);
            let l = loss_fn(&args).map_err(|e| anyhow!("{e}"))?.remove(0);
            let nt = mask.sum(false)?;
            mlx_rs::transforms::eval([&l, &nt])?;
            tot += l.try_item_cast::<f32>()? as f64 * nt.try_item_cast::<f32>()? as f64;
            toks += nt.try_item_cast::<f32>()? as f64;
        }
        Ok(tot / toks)
    };

    let argnums: Vec<i32> = (0..n as i32).collect();
    let mut vg = mlx_rs::transforms::value_and_grad_with_argnums(loss_fn, &argnums[..]);
    let mut opt = Adam::new(cfg.learning_rate, true, &params)?;

    let t_start = std::time::Instant::now();
    let initial = validate(&params)?;
    log(&format!("Validation: it=0, loss={initial:.3}"));
    let (mut win_loss, mut win_tok, mut total_tok) = (0f64, 0f64, 0u64);
    let mut tic = std::time::Instant::now();
    let train_batches = batches(train, cfg.batch_size, cfg.max_seq_length, cfg.seed)?;
    let mut last_it = 0;
    for (it, b) in train_batches.iter().enumerate() {
        last_it = it;
        let (tl, ids) = teacher.get("train", it)?;
        let mask = b.mask();
        let mut args: Vec<Array> = params.clone();
        args.extend([b.inputs(), tl, ids, mask.clone()]);
        let (vals, grads) = vg(&args)?;
        opt.update(&mut params, &grads)?;
        let nt = mask.sum(false)?;
        let mut to_eval: Vec<&Array> = params.iter().collect();
        to_eval.extend(opt.m.iter().chain(opt.v.iter()));
        to_eval.push(&vals[0]);
        to_eval.push(&nt);
        mlx_rs::transforms::eval(to_eval)?;
        let (l, t) = (vals[0].try_item_cast::<f32>()? as f64, nt.try_item_cast::<f32>()? as f64);
        if std::env::var_os("FNORDS_DEBUG").is_some() {
            log(&format!("step {it}: loss={l:.6}"));
        }
        win_loss += l * t;
        win_tok += t;
        if (it + 1) % 20 == 0 {
            total_tok += win_tok as u64;
            let peak = mlx_rs::memory::peak_memory().unwrap_or(0) as f64 / 1e9;
            log(&format!(
                "it={it}, avg_loss={:.4}, total_tokens={total_tok}, toks_per_sec={:.3}, peak_memory_gb={peak:.3}",
                win_loss / win_tok,
                win_tok / tic.elapsed().as_secs_f64()
            ));
            tic = std::time::Instant::now();
            win_loss = 0.0;
            win_tok = 0.0;
        }
        if (it + 1) % 200 == 0 {
            let v = validate(&params)?;
            log(&format!("Validation: it={it}, loss={v:.3}"));
        }
    }
    total_tok += win_tok as u64;
    let fin = validate(&params)?;
    log(&format!("Validation: it={last_it}, loss={fin:.3}"));
    if initial < fin {
        log(&format!("[warn] final validation loss {fin:.3} is worse than initial {initial:.3}; model quality will likely be degraded"));
    }
    Ok(DwqResult {
        params: keys.iter().cloned().zip(params).collect(),
        initial_valid_loss: initial,
        final_valid_loss: fin,
        train_tokens: total_tok,
        seconds: t_start.elapsed().as_secs_f64(),
    })
}
