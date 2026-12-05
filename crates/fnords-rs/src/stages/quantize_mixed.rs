//! `quantize_mixed`, ported from `mlx_recover/stages/quantize_mixed.py`. Output is bit-identical
//! to the Python stage (tensors, quantization table, bits_per_weight); see scripts/compare_quantize.py.

use crate::mlxq::{io, mixed, Params};
use crate::recipe::{QuantizeMixed, StageConfig};
use crate::stage::{Context, Plan, Stage};
use anyhow::{bail, Context as _, Result};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::Path;

pub struct QuantizeMixedStage;

/// Read `bit_plan.json`'s `layers` table.
pub fn read_bit_plan(path: &Path) -> Result<BTreeMap<String, Params>> {
    let v: Value = serde_json::from_str(&std::fs::read_to_string(path)?)?;
    Ok(serde_json::from_value(v["layers"].clone())?)
}

/// Quantize `src` into `dst` (an MLX model dir). Returns the stage result.
pub fn quantize_dir(cfg: &QuantizeMixed, src: &Path, dst: &Path, bit_plan: Option<BTreeMap<String, Params>>) -> Result<Value> {
    // `with_bit_plan`: explicit rules win, then the measured plan, then the default.
    let resolve = |p: &str| -> Option<Params> {
        if let Some(bp) = &bit_plan {
            if !cfg.rules.iter().any(|r| r.matches(p)) {
                if let Some(x) = bp.get(p) {
                    return Some(*x);
                }
            }
        }
        cfg.resolve(p).map(Into::into)
    };
    let settings = mixed::Settings {
        default_bits: cfg.default_bits,
        group_size: cfg.group_size as usize,
        requantize: cfg.requantize,
        resolve: &resolve,
    };
    let mut w = io::load_dir(src)?;
    let mut config = io::read_config(src)?;
    let rep = mixed::run(&mut w, &mut config, &settings).map_err(|e| anyhow::anyhow!("quantize_mixed: {e}"))?;
    let model = dst.join("model");
    io::save_dir(&model, &w, &config, rep.total_parameters)?;
    io::copy_aux(src, &model)?;
    std::fs::write(dst.join("layer_bits.json"), serde_json::to_string_pretty(&rep.quant_map)?)?;
    let mut hist = BTreeMap::new();
    for p in rep.quant_map.values() {
        *hist.entry(p.bits.to_string()).or_insert(0) += 1;
    }
    Ok(json!({
        "bits_per_weight": (rep.bits_per_weight * 1e4).round() / 1e4,
        "layers_by_bits": hist,
        "requantized_layers": rep.requantized.len(),
        "model": model.to_string_lossy(),
    }))
}

impl Stage for QuantizeMixedStage {
    fn run(&self, ctx: &mut Context, plan: &Plan) -> Result<Value> {
        let StageConfig::QuantizeMixed(cfg) = &plan.stage else { bail!("not a quantize_mixed stage") };
        let bit_plan = match &cfg.bit_plan {
            Some(id) => {
                let p = ctx.result(id)["plan"].as_str().with_context(|| format!("stage {id:?} has no plan"))?.to_string();
                Some(read_bit_plan(Path::new(&p))?)
            }
            None => None,
        };
        let src = ctx.model_path(&plan.model);
        let dst = ctx.stage_dir(&plan.id)?;
        quantize_dir(cfg, &src, &dst, bit_plan)
    }
}
