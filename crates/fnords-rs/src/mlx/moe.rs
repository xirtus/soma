// SPDX-License-Identifier: Apache-2.0
//! Mixture-of-experts blocks for the shared model (`model.rs`), in mlx-lm's layouts:
//!
//! * Qwen3-MoE: `<layer>.mlp.gate` routes by a softmax over all experts, keeps the top-k
//!   (renormalized when `norm_topk_prob`).
//! * Granite-MoE: `<layer>.block_sparse_moe.router.layer` routes by a softmax over the
//!   top-k logits only.
//!
//! Experts are `<block>.switch_mlp.{gate,up,down}_proj` with the expert axis first, float
//! or affine-quantized (`gather_mm` / `gather_qmm`, like mlx-lm's `SwitchGLU`). All tensors
//! are read through the per-call overrides, so DWQ can train expert scales and biases.
//!
//! Also here: the REAP calibration probe (`backend::ExpertProbe`), a port of
//! `mlx_recover.stages.reap_prune.measure`.

use super::data;
use super::model::{Model, Overrides};
use crate::backend::{ExpertProbe, MoeLayer};
use crate::stage::Context;
use anyhow::{anyhow, bail, Result};
use mlx_rs::linalg::{norm_l2, NormOptions};
use mlx_rs::ops::indexing::{take_along_axis, Ellipsis, IndexOp};
use mlx_rs::ops::{self, GatherQmmOptions};
use mlx_rs::{Array, Dtype};
use serde_json::Value;
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Router {
    /// Softmax over all experts, then top-k (Qwen3-MoE).
    Qwen,
    /// Top-k logits, then softmax over those (Granite-MoE).
    Granite,
}

#[derive(Clone, Debug)]
pub struct MoeConfig {
    pub router: Router,
    pub top_k: i32,
    pub norm_topk_prob: bool,
}

impl MoeConfig {
    pub fn load(model_type: &str, raw: &Value) -> Result<Option<MoeConfig>> {
        let router = match model_type {
            "qwen3_moe" => Router::Qwen,
            "granitemoe" => Router::Granite,
            _ => return Ok(None),
        };
        let top_k = raw.get("num_experts_per_tok").and_then(|x| x.as_i64()).ok_or_else(|| anyhow!("config.json: missing num_experts_per_tok"))? as i32;
        let norm_topk_prob = raw.get("norm_topk_prob").and_then(|x| x.as_bool()).unwrap_or(false);
        Ok(Some(MoeConfig { router, top_k, norm_topk_prob }))
    }
}

/// One MoE block of the model.
#[derive(Clone, Debug)]
pub struct Block {
    /// Module path of the block, e.g. `model.layers.3.mlp`.
    pub path: String,
    /// Module path of the router's linear layer.
    pub router: String,
}

/// Sees every MoE block's routing during `Model::forward_probed`.
pub trait MoeProbe {
    /// `inds` `[B, T, k]`: experts picked per token; `gates` `[B, T, k]`: the gate values REAP
    /// weights by; `y` `[B, T, k, D]`: each picked expert's output.
    fn record(&mut self, block: &Block, inds: &Array, gates: &Array, y: &Array) -> Result<()>;
}

impl Model {
    /// The MoE block of layer `layer` (`model.layers.N`), if that layer has one.
    pub fn moe_block(&self, layer: &str) -> Option<Block> {
        let router = self.cfg.moe.as_ref()?.router;
        let (path, router) = match router {
            Router::Qwen => (format!("{layer}.mlp"), format!("{layer}.mlp.gate")),
            Router::Granite => (format!("{layer}.block_sparse_moe"), format!("{layer}.block_sparse_moe.router.layer")),
        };
        self.has(&format!("{path}.switch_mlp.gate_proj.weight")).then_some(Block { path, router })
    }

    /// Every MoE block, in layer order.
    pub fn moe_blocks(&self) -> Vec<Block> {
        (0..self.cfg.layers).filter_map(|l| self.moe_block(&format!("model.layers.{l}"))).collect()
    }

    /// Experts in a block (the first axis of its expert tensors).
    pub fn num_experts(&self, block: &Block) -> Result<usize> {
        let w = self.weights.get(&format!("{}.switch_mlp.gate_proj.weight", block.path)).ok_or_else(|| anyhow!("{}: no expert weights", block.path))?;
        Ok(w.shape()[0] as usize)
    }

    /// mlx-lm `SwitchLinear` / `QuantizedSwitchLinear`: row `i` of `x` times expert `idx[i]`.
    fn switch_linear(&self, o: &Overrides, path: &str, x: &Array, idx: &Array, sorted: bool) -> Result<Array> {
        let w = self.get(o, &format!("{path}.weight"))?;
        let y = if self.has(&format!("{path}.scales")) {
            let q = self.cfg.quant(path).ok_or_else(|| anyhow!("{path} has scales but no quantization config"))?;
            let s = self.get(o, &format!("{path}.scales"))?;
            let b = self.get(o, &format!("{path}.biases"))?;
            let opts = GatherQmmOptions { group_size: Some(q.group_size), bits: Some(q.bits), transpose: true, rhs_indices: Some(idx), sorted_indices: sorted, ..Default::default() };
            ops::gather_qmm(x, w, s, Some(b), opts)?
        } else {
            ops::gather_mm(x, w.swap_axes(-1, -2)?, None, Some(idx), sorted)?
        };
        let bk = format!("{path}.bias");
        if self.has(&bk) {
            return Ok(y.add(self.get(o, &bk)?.take_axis(idx, 0)?.expand_dims(-2)?)?);
        }
        Ok(y)
    }

    /// mlx-lm `SwitchGLU`: `[B, T, D]` and expert ids `[B, T, k]` to `[B, T, k, D]`.
    fn switch_glu(&self, o: &Overrides, path: &str, x: &Array, inds: &Array) -> Result<Array> {
        let x = x.expand_dims_axes(&[-2, -3])?;
        let inds = mlx_rs::stop_gradient(inds)?;
        // Like mlx-lm: with many tokens, sort by expert so the weights are read in order.
        let sort = inds.size() >= 64;
        let (x, idx, inv) = if sort {
            let m = *inds.shape().last().unwrap();
            let flat = inds.flatten(None, None)?;
            let order = ops::argsort_axis(&flat, -1)?;
            let inv = ops::argsort_axis(&order, -1)?;
            let rows = order.floor_divide(Array::from_int(m).as_dtype(order.dtype())?)?;
            (x.flatten(0, -3)?.take_axis(&rows, 0)?, flat.take_axis(&order, 0)?, Some(inv))
        } else {
            (x, inds.clone(), None)
        };
        let up = self.switch_linear(o, &format!("{path}.up_proj"), &x, &idx, sort)?;
        let gate = self.switch_linear(o, &format!("{path}.gate_proj"), &x, &idx, sort)?;
        let y = self.switch_linear(o, &format!("{path}.down_proj"), &mlx_rs::nn::silu(gate)?.multiply(up)?, &idx, sort)?;
        let y = match inv {
            Some(inv) => {
                let y = y.take_axis(&inv, 0)?;
                let mut shape = inds.shape().to_vec();
                shape.extend_from_slice(&y.shape()[1..]);
                y.reshape(&shape)?
            }
            None => y,
        };
        Ok(y.squeeze_axes(&[-2])?)
    }

    /// (expert ids, gate values REAP weights by, weights the block mixes outputs with).
    fn route(&self, o: &Overrides, block: &Block, x: &Array) -> Result<(Array, Array, Array)> {
        let cfg = self.cfg.moe.as_ref().ok_or_else(|| anyhow!("not an MoE model"))?;
        let logits = self.linear(o, &block.router, x)?;
        let n = *logits.shape().last().unwrap();
        let k = cfg.top_k;
        if k > n {
            bail!("{}: the router picks top-{k} of {n} experts", block.path);
        }
        let top = |a: &Array| -> Result<Array> { Ok(mlx_rs::stop_gradient(ops::argpartition_axis(a, n - k, -1)?.index((Ellipsis, (n - k)..)))?) };
        match cfg.router {
            Router::Granite => {
                let inds = top(&logits)?;
                let gates = ops::softmax_axis(take_along_axis(&logits, &inds, -1)?.as_dtype(Dtype::Float32)?, -1, None)?;
                Ok((inds, gates.clone(), gates))
            }
            Router::Qwen => {
                let gates = ops::softmax_axis(&logits, -1, true)?;
                let inds = top(&gates)?;
                let scores = take_along_axis(&gates, &inds, -1)?;
                let mix = if cfg.norm_topk_prob { scores.divide(scores.sum_axis(-1, true)?)? } else { scores.clone() };
                Ok((inds, scores, mix))
            }
        }
    }

    /// One MoE block: route each token to its top-k experts and mix their outputs.
    pub(super) fn moe(&self, o: &Overrides, block: &Block, x: &Array, probe: Option<&mut (dyn MoeProbe + '_)>) -> Result<Array> {
        let (inds, gates, mix) = self.route(o, block, x)?;
        let y = self.switch_glu(o, &format!("{}.switch_mlp", block.path), x, &inds)?;
        if let Some(p) = probe {
            p.record(block, &inds, &gates, &y)?;
        }
        Ok(y.multiply(mix.expand_dims(-1)?)?.sum_axis(-2, false)?.as_dtype(y.dtype())?)
    }
}

/// Accumulates REAP statistics per block: for every real token routed to an expert,
/// `gate_value * ||expert_output||`.
pub struct Recorder {
    /// (block, per-expert saliency sum, per-expert token count), in the order blocks ran.
    pub stats: Vec<(Block, Vec<f64>, Vec<u64>)>,
    /// Real (non-padding) positions of the current batch, row-major `[B * T]`.
    pub mask: Vec<bool>,
}

impl Recorder {
    pub fn new(model: &Model) -> Result<Recorder> {
        let stats = model.moe_blocks().into_iter().map(|b| model.num_experts(&b).map(|n| (b, vec![0.0; n], vec![0; n]))).collect::<Result<_>>()?;
        Ok(Recorder { stats, mask: Vec::new() })
    }

    pub fn layers(&self) -> Vec<MoeLayer> {
        self.stats
            .iter()
            .map(|(b, sum, count)| MoeLayer {
                router: b.router.clone(),
                experts: ["down", "gate", "up"].iter().map(|p| format!("{}.switch_mlp.{p}_proj", b.path)).collect(),
                saliency: sum.iter().zip(count).map(|(s, c)| s / (*c).max(1) as f64).collect(),
                counts: count.clone(),
            })
            .collect()
    }
}

impl MoeProbe for Recorder {
    fn record(&mut self, block: &Block, inds: &Array, gates: &Array, y: &Array) -> Result<()> {
        let sal = gates.multiply(norm_l2(y.as_dtype(Dtype::Float32)?, NormOptions { axes: mlx_rs::Axes::Axis(-1), keep_dims: false })?)?.as_dtype(Dtype::Float32)?;
        let inds = inds.as_dtype(Dtype::Int32)?;
        mlx_rs::transforms::eval([&sal, &inds])?;
        let k = *inds.shape().last().unwrap() as usize;
        let (sal, inds): (&[f32], &[i32]) = (sal.as_slice(), inds.as_slice());
        if !self.mask.is_empty() && self.mask.len() * k != inds.len() {
            bail!("{}: mask covers {} tokens, the block saw {}", block.path, self.mask.len(), inds.len() / k);
        }
        let (_, sum, count) = self.stats.iter_mut().find(|(b, _, _)| b.path == block.path).ok_or_else(|| anyhow!("unexpected MoE block {}", block.path))?;
        for (i, (&e, &s)) in inds.iter().zip(sal).enumerate() {
            if self.mask.is_empty() || self.mask[i / k] {
                sum[e as usize] += s as f64;
                count[e as usize] += 1;
            }
        }
        Ok(())
    }
}

/// Per-block REAP saliency over the first `max_batches` calibration batches of `rows`
/// (all of them if `None`), padding ignored. Same batches, order and masking as Python.
pub fn measure(model: &Model, rows: &[data::Row], batch_size: usize, max_seq_length: usize, seed: i64, max_batches: Option<usize>) -> Result<Vec<MoeLayer>> {
    let mut rec = Recorder::new(model)?;
    if rec.stats.is_empty() {
        bail!("no supported MoE blocks found (Qwen3-MoE or Granite-MoE MLX layouts)");
    }
    let none = Overrides::new();
    for (i, b) in data::batches(rows, batch_size, max_seq_length, seed)?.iter().enumerate() {
        if max_batches.is_some_and(|m| i >= m) {
            break;
        }
        let n = b.width - 1;
        rec.mask = b.lengths.iter().flat_map(|&l| (0..n).map(move |j| j < l)).collect();
        let logits = model.forward_probed(&none, &b.inputs(), Some(&mut rec))?;
        mlx_rs::transforms::eval([&logits])?;
    }
    Ok(rec.layers())
}

/// `backend::ExpertProbe` on the MLX backend, for the `reap_prune` stage.
pub struct MlxExpertProbe;

impl ExpertProbe for MlxExpertProbe {
    fn probe(&self, ctx: &Context, model: &Path, num_batches: Option<u32>) -> Result<Vec<MoeLayer>> {
        super::limit_cache();
        let dir = data::resolve_model_path(&model.to_string_lossy())?;
        let t0 = std::time::Instant::now();
        let m = Model::load(&dir)?;
        let t_load = t0.elapsed().as_secs_f64();
        let s = super::calibration(ctx, &dir)?;
        let t_data = t0.elapsed().as_secs_f64() - t_load;
        let d = &ctx.recipe.data;
        let out = measure(&m, &s.train, d.batch_size as usize, d.max_seq_length as usize, ctx.recipe.seed, num_batches.map(|n| n as usize))?;
        ctx.log(&format!("reap_prune: model load {t_load:.1}s, calibration data {t_data:.1}s, forward passes {:.1}s", t0.elapsed().as_secs_f64() - t_load - t_data));
        Ok(out)
    }
}
