// SPDX-License-Identifier: Apache-2.0
//! MLX backend (via mlx-rs), behind the `mlx` cargo feature: calibration data and
//! batching, a dense decoder forward, the teacher top-k dump, and DWQ.

pub mod chunk;
pub mod data;
pub mod dwq;
pub mod generate;
pub mod grads;
pub mod lora;
pub mod measure;
pub mod model;
pub mod moe;
pub mod rng;
pub mod teacher;

use crate::stage::Context;
use anyhow::Result;
use std::path::PathBuf;

/// Cap MLX's buffer cache (`ops.limit_cache`): left alone it keeps every freed buffer.
/// Override with FNORDS_CACHE_GB.
pub fn limit_cache() {
    let gb: f64 = std::env::var("FNORDS_CACHE_GB").ok().and_then(|s| s.parse().ok()).unwrap_or(1.0);
    let _ = mlx_rs::memory::set_cache_limit((gb * (1u64 << 30) as f64) as usize);
}

/// The model folder for a stage's input (`"base"` may be a Hub repo id).
pub fn model_dir(ctx: &Context, r: &str) -> Result<PathBuf> {
    data::resolve_model_path(&ctx.model_path(r).to_string_lossy())
}

/// Calibration splits for this run, tokenized with the tokenizer in `model`.
pub fn calibration(ctx: &Context, model: &std::path::Path) -> Result<data::Splits> {
    let tok = data::load_tokenizer(model)?;
    data::load_calibration(&ctx.recipe.data, &tok, ctx.recipe.seed)
}

/// Rows of `data.heldout` (text the calibration never sees), or none when it is not set.
pub fn heldout(ctx: &Context, model: &std::path::Path) -> Result<Vec<data::Row>> {
    if ctx.recipe.data.heldout.is_none() {
        return Ok(vec![]);
    }
    data::load_heldout(&ctx.recipe.data, &data::load_tokenizer(model)?)
}
