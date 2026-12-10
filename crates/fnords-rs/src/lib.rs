// SPDX-License-Identifier: Apache-2.0
//! Fnords in Rust: the recipe runner, gates, `.craft` packaging, receipts and
//! REAP expert pruning. Model math (quantization, DWQ, LoRA, forward passes)
//! plugs in through [`stage::Stage`] and the backend traits in [`backend`].
//!
//! Recipes, digests and `state.json` match the Python `mlx_recover` package,
//! so either implementation can resume or inspect the other's runs.

pub mod calib;
pub mod pyjson;
pub mod recipe;
pub mod runner;
pub mod stage;

pub use recipe::{Recipe, StageConfig};
pub use stage::{Context, GateFailed, Plan, Registry, Stage};
pub mod backend;
pub mod mlxq;
pub mod stages;
pub mod contract;
pub mod decentralize;
pub mod distillery;
pub mod svd_split;
pub mod receipt;
#[cfg(feature = "mlx")]
pub mod mlx;
