//! `plan_bits`: per-layer sensitivity from accumulated distillation gradients, and the greedy
//! size-budget allocation. The gradients themselves need a forward/backward pass, which lives in
//! the training stack; this reads them from a safetensors file keyed by `<path>.weight`.

use super::affine::cost;
use super::io::{round_to, Weights};
use super::mixed::{qdq, quantizable};
use super::Params;
use crate::recipe::BitRule;
use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Row {
    pub path: String,
    pub size: u64,
    pub sensitivity: f64,
}

pub struct PlanCfg {
    pub low: Params,
    pub high: Params,
    pub target_bpw: f64,
    pub pinned: Vec<BitRule>,
}

/// Greedy: everything low, then upgrade the most sensitive layers while the budget allows.
pub fn allocate(rows: &[Row], cfg: &PlanCfg) -> (BTreeMap<String, Params>, f64) {
    let (low, high) = (cost(cfg.low.bits, cfg.low.group_size), cost(cfg.high.bits, cfg.high.group_size));
    let total: f64 = rows.iter().map(|r| r.size as f64).sum();
    let mut plan: BTreeMap<String, Params> = rows.iter().map(|r| (r.path.clone(), cfg.low)).collect();
    if !low.is_finite() || !high.is_finite() || !cfg.target_bpw.is_finite() || total <= 0.0 {
        return (plan, if total > 0.0 && low.is_finite() { low } else { 0.0 });
    }
    let mut budget = cfg.target_bpw * total - low * total;
    let mut order: Vec<&Row> = rows.iter().collect();
    order.sort_by(|a, b| b.sensitivity.total_cmp(&a.sensitivity)); // stable, like sorted()
    for r in order {
        let extra = (high - low) * r.size as f64;
        if r.sensitivity.is_finite() && r.sensitivity > 0.0 && extra <= budget {
            plan.insert(r.path.clone(), cfg.high);
            budget -= extra;
        }
    }
    let spent = cfg.target_bpw * total - budget;
    let bpw = if spent.is_finite() { spent / total } else { low };
    (plan, bpw)
}

/// sum((g / n) * (W_low - W_high)) / (size / 1e6), with the elementwise steps rounded to the
/// weight dtype as MLX does them, and the sum in f32.
pub fn sensitivity(w: &Weights, grads: &Weights, n: usize, cfg: &PlanCfg) -> Result<Vec<Row>> {
    if n == 0 {
        bail!("sensitivity needs at least one batch");
    }
    if cfg.low.group_size == 0 || cfg.high.group_size == 0 {
        bail!("bit plan group sizes must be > 0");
    }
    if !crate::mlxq::affine::BITS.contains(&cfg.low.bits) || !crate::mlxq::affine::BITS.contains(&cfg.high.bits) {
        bail!("bit plan bits must be one of {:?}", crate::mlxq::affine::BITS);
    }
    let gmax = cfg.low.group_size.max(cfg.high.group_size);
    let mut rows = vec![];
    for p in quantizable(w) {
        let t = &w[&format!("{p}.weight")];
        if cfg.pinned.iter().any(|r| r.matches(&p)) || t.shape.last().unwrap() % gmax != 0 {
            continue;
        }
        let g = grads.get(&format!("{p}.weight")).with_context(|| format!("no gradient for {p}"))?;
        #[cfg(feature = "mlx")]
        if super::mlxk::enabled() {
            let s = super::mlxk::sensitivity(t, g, n, cfg.low, cfg.high)?;
            if !s.is_finite() {
                bail!("{p}: non-finite sensitivity");
            }
            rows.push(Row { path: p, size: t.numel() as u64, sensitivity: s });
            continue;
        }
        let mut g = g.to_f32()?;
        g.iter_mut().for_each(|x| *x /= n as f32);
        round_to(&mut g, grads[&format!("{p}.weight")].dtype);
        let lo = qdq(t, cfg.low)?;
        let hi = qdq(t, cfg.high)?;
        let mut d: Vec<f32> = lo.iter().zip(&hi).map(|(a, b)| a - b).collect();
        round_to(&mut d, t.dtype);
        let mut prod: Vec<f32> = g.iter().zip(&d).map(|(a, b)| a * b).collect();
        round_to(&mut prod, t.dtype);
        let s: f32 = prod.iter().sum::<f32>() / (t.numel() as f32 / 1e6);
        if !s.is_finite() {
            bail!("{p}: non-finite sensitivity");
        }
        rows.push(Row { path: p, size: t.numel() as u64, sensitivity: s as f64 });
    }
    Ok(rows)
}
