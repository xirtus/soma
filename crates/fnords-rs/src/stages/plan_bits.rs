//! `plan_bits`, ported from `mlx_recover/stages/plan_bits.py`: per-layer sensitivity from
//! distillation gradients taken at the low-bit weights, then greedy allocation under a bpw budget.
//!
//! The quantization, sensitivity and allocation are here; the gradients need a forward/backward
//! pass, which a backend supplies through [`DistillGrads`].

use crate::mlxq::{io, mixed, plan as alloc, Params};
use crate::recipe::{PlanBits, StageConfig};
use crate::stage::{Context, Plan, Stage};
use anyhow::{bail, Result};
use serde_json::{json, Value};
use std::path::Path;

/// Gradients of the distillation loss against the teacher dump.
pub trait DistillGrads {
    /// Load `model`, replace each tensor named in `low` by its value there (the plannable layers
    /// at low precision), and return the gradients w.r.t. those tensors summed over the first
    /// `num_batches` training batches (keys `<path>.weight`), plus how many batches were used.
    fn grads(&self, ctx: &Context, model: &Path, low: &io::Weights, teacher: &Value, num_batches: u32) -> Result<(io::Weights, usize)>;
}

pub fn plan_cfg(cfg: &PlanBits) -> alloc::PlanCfg {
    alloc::PlanCfg {
        low: Params { bits: cfg.low_bits, group_size: cfg.low_group_size as usize },
        high: Params { bits: cfg.high_bits, group_size: cfg.high_group_size as usize },
        target_bpw: cfg.target_bpw,
        pinned: cfg.pinned.clone(),
    }
}

/// Write `bit_plan.json` and return the stage result.
pub fn write_plan(out: &Path, rows: &[alloc::Row], cfg: &alloc::PlanCfg, batches: usize) -> Result<Value> {
    let (bits, bpw) = alloc::allocate(rows, cfg);
    std::fs::write(out, serde_json::to_string_pretty(&json!({"layers": bits, "sensitivity": rows, "planned_bpw": bpw}))?)?;
    let high = bits.values().filter(|p| **p == cfg.high).count();
    Ok(json!({
        "plan": out.to_string_lossy(),
        "layers": rows.len(),
        "high_bit_layers": high,
        "low_bit_layers": rows.len() - high,
        "planned_bpw": (bpw * 1000.0).round() / 1000.0,
        "batches": batches,
    }))
}

pub struct PlanBitsStage<G: DistillGrads>(pub G);

impl<G: DistillGrads> Stage for PlanBitsStage<G> {
    fn run(&self, ctx: &mut Context, plan: &Plan) -> Result<Value> {
        let StageConfig::PlanBits(cfg) = &plan.stage else { bail!("not a plan_bits stage") };
        cfg.check()?;
        let src = ctx.local_model_path(&plan.model)?;
        let (w, config) = io::load_model(&src)?;
        if config.contains_key("quantization") || config.contains_key("quantization_config") {
            bail!("plan_bits needs a float model (run it before quantize_mixed)");
        }
        let pc = plan_cfg(cfg);
        let gmax = pc.low.group_size.max(pc.high.group_size);
        let mut low = io::Weights::new();
        for p in mixed::quantizable(&w) {
            let t = &w[&format!("{p}.weight")];
            if pc.pinned.iter().any(|r| r.matches(&p)) || t.shape.last().unwrap() % gmax != 0 {
                continue;
            }
            let v = mixed::qdq(t, pc.low)?;
            low.insert(format!("{p}.weight"), io::Tensor::from_f32(&v, t.dtype, t.shape.clone())?);
        }
        let teacher = plan.teacher.as_deref().map(|t| ctx.result(t).clone()).unwrap_or(Value::Null);
        let (grads, n) = self.0.grads(ctx, &src, &low, &teacher, cfg.num_batches)?;
        let rows = alloc::sensitivity(&w, &grads, n, &pc)?;
        let out = ctx.stage_dir(&plan.id)?.join("bit_plan.json");
        write_plan(&out, &rows, &pc, n)
    }
}
