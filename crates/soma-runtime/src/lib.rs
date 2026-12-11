// SPDX-License-Identifier: Apache-2.0
//! Soma Online ("Awake") Runtime in Pure Rust.
//!
//! Eliminates Python GIL and FFI overhead from the live token generation loop:
//! - [`pager`]: Lock-free `CraftPager` (LRU `.craft` memmap cache, cosine `router_trigger.vec`
//!   routing, and `< 1 ms` atomic `manifest.toml` epoch flips/rollbacks).
//! - [`clamp`]: `.handbook` hard-clamp logit masking (`-inf` forbidden barrier) + soft energy
//!   boosts + `16 KB` EGM / Holographic organ query dispatch.
//! - [`plasticity`]: Tier 3 `TitansFastWeightCortex` (surprise + momentum + decay) and
//!   `RelationalGraph` tension tracking + append-only `surprise_replay.jsonl`.
//! - [`critic`]: `ResidualStreamTap` (`h_mid` hook), Tier 1 `WorldModelCritic` (`< 0.3 ms`),
//!   and `BestOfAutoRouter` adaptive compute early-exit.
//! - [`curvature`]: Pageable frozen-`Q` curvature eigenbasis (`PageableCurvatureState`),
//!   rank-1 FOAM hot-path rotated-Adam, and curvature-prioritized VRAM slice ranking.
//! - [`server`]: Optional (`feature = "http"`) OpenAI-compatible HTTP/SSE server with live
//!   epistemic telemetry and zero-downtime epoch hot-reload.

pub mod bicameral;
pub mod clamp;
pub mod continuum_memory;
pub mod corral_herdr;
pub mod critic;
pub mod cuda_backend;
pub mod curvature;
pub mod distill_factory;
pub mod distill_harvester;
pub mod egm_rnn;
pub mod engram;
pub mod fsm_clamp;
pub mod grounded_decode;
pub mod hierarchical_egm;
pub mod homeostasis;
pub mod kernel_ir;
pub mod loop_breaker;
pub mod organism_engine;
pub mod pager;
pub mod plasticity;
pub mod reality_verifiers;
pub mod review_queue;
pub mod sgmv_batcher;
pub mod span_archive;
pub mod steering;
pub mod stigmergy;
pub mod swarm_batcher;
pub mod symbolic_reflex;
pub mod system2_search;
pub mod temporal_forecaster;
pub mod tiered_store;
pub mod tree_pruner;

#[cfg(feature = "http")]
pub mod server;
