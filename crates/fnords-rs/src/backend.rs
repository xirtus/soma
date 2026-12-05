//! What the pipeline needs from an ML backend (forward passes), as traits.
//! The backend thread implements these; the gate and REAP stages call them.

use crate::stage::{Context, Plan};
use anyhow::Result;
use serde_json::{Map, Value};
use std::path::Path;

/// Built-in gate metrics on the calibration split, as the Python `ops.evaluate` returns them:
/// `ppl` always; `kl` and `top1_agreement` when `teacher` (a teacher_dump result) is given;
/// `eval_split` = `"test"` or `"valid"`; optionally `bits_per_weight`.
pub trait Measure {
    fn measure(&self, ctx: &Context, plan: &Plan, model: &Path, adapter: Option<&Path>, teacher: Option<&Value>) -> Result<Map<String, Value>>;
}

/// REAP statistics for one MoE layer.
#[derive(Clone, Debug)]
pub struct MoeLayer {
    /// Tensor-name prefix of the layer's router, e.g. `model.layers.3.block_sparse_moe.router.layer`.
    pub router: String,
    /// Tensor-name prefixes of the expert weights (each tensor has the expert axis first).
    pub experts: Vec<String>,
    /// Mean of `gate_value * ||expert_output||` over the tokens routed to each expert.
    pub saliency: Vec<f64>,
    /// Tokens routed to each expert.
    pub counts: Vec<u64>,
}

/// Runs calibration batches through an MoE model and records per-expert saliency.
pub trait ExpertProbe {
    fn probe(&self, ctx: &Context, model: &Path, num_batches: Option<u32>) -> Result<Vec<MoeLayer>>;
}
