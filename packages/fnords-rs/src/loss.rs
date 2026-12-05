//! Loss and metric formulas, matching `mlx_recover.ops` and `mlx_lm.tuner.losses.kl_div_loss`.

use mlx_rs::error::Result;
use mlx_rs::ops::indexing::IndexOp;
use mlx_rs::{Array, Dtype};

/// `ops.token_mask`: position t of an input of width n is a real prediction iff `t + 1 < length`.
/// `lengths` is iterate_batches' `[B, 2]` (offset, length) array. Returns float32 `[B, n]`.
pub fn token_mask(n: i32, lengths: &Array) -> Result<Array> {
    let ar = Array::arange::<_, i32>(1, 1 + n, None)?;
    let len = lengths.index((.., 1..)).as_dtype(Dtype::Int32)?;
    ar.lt(&len)?.as_dtype(Dtype::Float32)
}

fn log_softmax(x: &Array) -> Result<Array> {
    x.subtract(x.logsumexp_axis(-1, true)?)
}

/// Per-token KL(teacher || student) over the last axis: `sum(exp(lp) * (lp - lq))`, both sides
/// log-softmaxed over the k gathered entries (mlx_lm's `kl_div_loss`).
pub fn kl_div(student: &Array, teacher: &Array) -> Result<Array> {
    let lq = log_softmax(student)?;
    let lp = log_softmax(teacher)?;
    lp.exp()?.multiply(lp.subtract(&lq)?)?.sum_axis(-1, false)
}

/// `ops.distill_loss`: mean over real tokens of KL on the teacher's top-k ids. `mask` is float32.
pub fn distill_loss(logits: &Array, t_logits: &Array, ids: &Array, mask: &Array, temperature: f32) -> Result<Array> {
    let g = logits.take_along_axis(ids, -1)?;
    let s = Array::from_f32(1.0 / temperature);
    let kl = kl_div(
        &g.as_dtype(Dtype::Float32)?.multiply(&s)?,
        &t_logits.as_dtype(Dtype::Float32)?.multiply(&s)?,
    )?;
    kl.multiply(mask)?.sum(None)?.divide(mask.sum(None)?)
}

/// Masked *sum* of next-token cross-entropy (`nn.losses.cross_entropy(logits.astype(f32), y) * mask`).
pub fn ce_sum(logits: &Array, y: &Array, mask: &Array) -> Result<Array> {
    let logits = logits.as_dtype(Dtype::Float32)?;
    let score = logits.take_along_axis(y.expand_dims(-1)?, -1)?.squeeze_axes(&[-1])?;
    let ce = logits.logsumexp_axis(-1, false)?.subtract(&score)?;
    ce.multiply(mask)?.sum(None)
}

/// Masked count of positions where the student's argmax equals the teacher's top-1 id.
pub fn top1_agree(logits: &Array, t_logits: &Array, ids: &Array, mask: &Array) -> Result<Array> {
    let t_top = ids.take_along_axis(mlx_rs::ops::indexing::argmax_axis(t_logits, -1, true)?, -1)?;
    let s_top = mlx_rs::ops::indexing::argmax_axis(logits, -1, true)?;
    let eq = s_top
        .as_dtype(Dtype::Int64)?
        .eq(t_top.as_dtype(Dtype::Int64)?)?
        .squeeze_axes(&[-1])?;
    eq.as_dtype(Dtype::Float32)?.multiply(mask)?.sum(None)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ln_softmax(v: &[f64]) -> Vec<f64> {
        let m = v.iter().cloned().fold(f64::MIN, f64::max);
        let lse = m + v.iter().map(|x| (x - m).exp()).sum::<f64>().ln();
        v.iter().map(|x| x - lse).collect()
    }

    #[test]
    fn kl_matches_hand_computation() {
        let s = [1.0f32, 2.0, 0.5, -1.0];
        let t = [0.5f32, 2.5, 0.0, -2.0];
        let got = kl_div(&Array::from_slice(&s, &[1, 4]), &Array::from_slice(&t, &[1, 4])).unwrap();
        let lq = ln_softmax(&s.map(|x| x as f64));
        let lp = ln_softmax(&t.map(|x| x as f64));
        let want: f64 = lp.iter().zip(&lq).map(|(p, q)| p.exp() * (p - q)).sum();
        assert!(
            (got.item_cast::<f32>() as f64 - want).abs() < 1e-5,
            "{} vs {want}",
            got.item_cast::<f32>()
        );
        let zero = kl_div(&Array::from_slice(&s, &[1, 4]), &Array::from_slice(&s, &[1, 4])).unwrap();
        assert!(zero.item_cast::<f32>().abs() < 1e-6);
    }

    #[test]
    fn token_mask_and_distill_loss_ignore_padding() {
        // two rows, width 3; row 0 has length 4 (3 real predictions), row 1 length 2 (1 real).
        let lengths = Array::from_slice(&[0i32, 4, 0, 2], &[2, 2]);
        let mask = token_mask(3, &lengths).unwrap();
        assert_eq!(mask.as_slice::<f32>(), &[1.0, 1.0, 1.0, 1.0, 0.0, 0.0]);

        // vocab 5, k = 2. Student logits; teacher logits on ids [0, 1] for every position.
        let logits = Array::from_slice(&(0..30).map(|i| (i % 7) as f32 * 0.3).collect::<Vec<_>>(), &[2, 3, 5]);
        let ids = Array::from_slice(&[0u32, 1].repeat(6), &[2, 3, 2]);
        let t = Array::from_slice(&[1.0f32, 0.0].repeat(6), &[2, 3, 2]);
        let loss = distill_loss(&logits, &t, &ids, &mask, 1.0).unwrap().item_cast::<f32>();
        // manual mean over the 4 real positions
        let lv = logits.as_slice::<f32>().to_vec();
        let lp = ln_softmax(&[1.0, 0.0]);
        let mut sum = 0.0;
        for (b, t_) in [(0, 0), (0, 1), (0, 2), (1, 0)] {
            let base = (b * 3 + t_) * 5;
            let lq = ln_softmax(&[lv[base] as f64, lv[base + 1] as f64]);
            sum += lp.iter().zip(&lq).map(|(p, q)| p.exp() * (p - q)).sum::<f64>();
        }
        assert!((loss as f64 - sum / 4.0).abs() < 1e-5, "{loss} vs {}", sum / 4.0);
    }
}
