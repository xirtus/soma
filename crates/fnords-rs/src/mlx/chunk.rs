// SPDX-License-Identifier: Apache-2.0
//! Memory: never hold the whole `[batch, seq, vocab]` logits tensor, and do not keep every
//! block's activations for the backward pass. Same scheme as `mlx_recover.ops`:
//!
//! - the output head runs `logit_chunk()` tokens at a time (`FNORDS_LOGIT_CHUNK`, default 256,
//!   0 = off); under a gradient each chunk is checkpointed, so the backward pass recomputes one
//!   chunk's logits instead of keeping all of them;
//! - each transformer block is checkpointed (`FNORDS_GRAD_CHECKPOINT=0` turns it off).
//!
//! Results are the same as the plain path up to float summation order.

use super::model::{Model, Overrides};
use mlx_rs::error::Exception;
use mlx_rs::ops::indexing::{take_along_axis, IndexOp};
use mlx_rs::transforms::checkpoint;
use mlx_rs::{Array, Dtype};
use std::rc::Rc;

type R<T> = std::result::Result<T, Exception>;

fn ex(e: anyhow::Error) -> Exception {
    Exception::custom(e.to_string())
}

/// Tokens per logits chunk; 0 turns chunking off.
pub fn logit_chunk() -> i32 {
    std::env::var("FNORDS_LOGIT_CHUNK").ok().and_then(|s| s.parse().ok()).unwrap_or(256)
}

/// Whether training recomputes each block in the backward pass (default on).
pub fn grad_checkpoint_on() -> bool {
    std::env::var("FNORDS_GRAD_CHECKPOINT").map(|v| v != "0").unwrap_or(true)
}

fn log_softmax(x: &Array) -> R<Array> {
    x.subtract(x.logsumexp_axis(-1, true)?)
}

/// Sum over real tokens of KL(teacher || student) over the teacher's top-k ids.
pub fn distill_sum(logits: &Array, t_logits: &Array, ids: &Array, mask: &Array, temperature: f32) -> R<Array> {
    let s = Array::from_f32(1.0 / temperature);
    let sel = take_along_axis(logits, ids, -1)?.as_dtype(Dtype::Float32)?.multiply(&s)?;
    let tgt = t_logits.as_dtype(Dtype::Float32)?.multiply(&s)?;
    let lq = log_softmax(&sel)?;
    let lp = log_softmax(&tgt)?;
    let kl = lp.exp()?.multiply(lp.subtract(lq)?)?.sum_axis(-1, false)?;
    kl.multiply(mask)?.sum(false)
}

/// Sum over real tokens of next-token cross-entropy.
pub fn ce_sum(logits: &Array, y: &Array, mask: &Array) -> R<Array> {
    let lf = logits.as_dtype(Dtype::Float32)?;
    let y = y.expand_dims(-1)?;
    let ce = lf.logsumexp_axis(-1, false)?.subtract(take_along_axis(&lf, &y, -1)?.squeeze_axes(&[-1])?)?;
    ce.multiply(mask)?.sum(false)
}

/// Flatten `[B, T, ...]` to `[B*T, ...]`.
pub fn flat(a: &Array) -> R<Array> {
    let s = a.shape();
    let mut shape = vec![s[0] * s[1]];
    shape.extend_from_slice(&s[2..]);
    a.reshape(&shape)
}

/// Rows `a..b` of a flattened tensor.
pub fn rows(x: &Array, a: i32, b: i32) -> Array {
    x.index(a..b)
}

/// Chunk boundaries over `n` rows.
pub fn spans(n: i32) -> Vec<(i32, i32)> {
    let c = logit_chunk();
    if c <= 0 {
        return vec![(0, n)];
    }
    (0..n).step_by(c as usize).map(|a| (a, (a + c).min(n))).collect()
}

/// The overridden (trainable) tensors under `prefix.`, sorted. Only these become checkpoint
/// inputs: MLX differentiates a checkpoint with respect to every input, and quantized weights
/// have no gradient. Everything else the closure reads from the model as a constant.
fn trainable_under(o: &Overrides, prefix: &str) -> (Vec<String>, Vec<Array>) {
    let pre = format!("{prefix}.");
    let mut keys: Vec<&str> = o.keys().copied().filter(|k| k.starts_with(&pre)).collect();
    keys.sort();
    let arrays = keys.iter().map(|k| o[k].clone()).collect();
    (keys.into_iter().map(String::from).collect(), arrays)
}

/// Final-norm hidden states with every block checkpointed (or plain, if checkpointing is off).
pub fn hidden(model: &Rc<Model>, o: &Overrides, ids: &Array) -> R<Array> {
    // A checkpointed block runs again in the backward pass and would draw a new dropout mask
    // there, so LoRA dropout turns block checkpointing off.
    if !grad_checkpoint_on() || model.lora_dropout > 0.0 {
        return model.hidden(o, ids).map_err(ex);
    }
    let mut h = model.embed_tokens(o, ids).map_err(ex)?;
    for l in 0..model.cfg.layers {
        let (keys, tensors) = trainable_under(o, &format!("model.layers.{l}"));
        let mut inputs = vec![h];
        inputs.extend(tensors);
        let m = Rc::clone(model);
        let f = checkpoint(move |a: &[Array]| -> R<Vec<Array>> {
            let o: Overrides = keys.iter().map(|k| k.as_str()).zip(a[1..].iter()).collect();
            Ok(vec![m.block(&o, l, &a[0]).map_err(ex)?])
        })?;
        h = f.apply(&inputs)?.remove(0);
    }
    model.final_norm(o, &h).map_err(ex)
}

/// `(distill_sum + ce_weight * ce_sum) / mask.sum()` for `model(ids)`, differentiable, with the
/// head applied and checkpointed per chunk. `y` is only read when `ce_weight != 0`.
#[allow(clippy::too_many_arguments)]
pub fn loss(model: &Rc<Model>, o: &Overrides, ids: &Array, t_logits: &Array, t_ids: &Array, mask: &Array, temperature: f32, y: Option<&Array>, ce_weight: f32) -> R<Array> {
    let h = flat(&hidden(model, o, ids)?)?;
    let (t, ti, m) = (flat(t_logits)?, flat(t_ids)?, flat(mask)?);
    let yf = match y {
        Some(y) => flat(y)?,
        None => mlx_rs::ops::zeros::<i32>(m.shape())?,
    };
    let (keys, head_tensors) = trainable_under(o, model.head_path());
    let mm = Rc::clone(model);
    let piece = checkpoint(move |a: &[Array]| -> R<Vec<Array>> {
        let o: Overrides = keys.iter().map(|k| k.as_str()).zip(a[5..].iter()).collect();
        let logits = mm.head(&o, &a[0]).map_err(ex)?;
        // Integer and target inputs carry no gradient; the checkpoint would try.
        let (tc, ic, mc) = (mlx_rs::stop_gradient(&a[1])?, mlx_rs::stop_gradient(&a[2])?, mlx_rs::stop_gradient(&a[3])?);
        let mut out = distill_sum(&logits, &tc, &ic, &mc, temperature)?;
        if ce_weight != 0.0 {
            let yc = mlx_rs::stop_gradient(&a[4])?;
            out = out.add(ce_sum(&logits, &yc, &mc)?.multiply(Array::from_f32(ce_weight))?)?;
        }
        Ok(vec![out])
    })?;
    let mut total = Array::from_f32(0.0);
    for (a, b) in spans(h.shape()[0]) {
        let mut inputs = vec![rows(&h, a, b), rows(&t, a, b), rows(&ti, a, b), rows(&m, a, b), rows(&yf, a, b)];
        inputs.extend(head_tensors.iter().cloned());
        total = total.add(piece.apply(&inputs)?.remove(0))?;
    }
    total.divide(mask.sum(false)?)
}
