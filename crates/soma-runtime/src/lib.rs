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

pub mod alpha_evolve;
pub mod bicameral;
pub mod clamp;
pub mod continuum_memory;
pub mod corral_herdr;
pub mod critic;
pub mod cuda_backend;
pub mod curvature;
pub mod distill_factory;
pub mod distill_harvester;
pub mod e8_lattice;
pub mod egm_rnn;
pub mod engram;
pub mod fsm_clamp;
pub mod grounded_decode;
pub mod hierarchical_egm;
pub mod homeostasis;
pub mod hyperbolic_router;
pub mod kernel_ir;
pub mod kolmogorov_ir;
pub mod loop_breaker;
pub mod o1_hybrid_kv;
pub mod organism_engine;
pub mod pager;
pub mod plasticity;
pub mod procrustes_transfer;
pub mod proof_certificate;
pub mod reality_verifiers;
pub mod review_queue;
pub mod sexos_microkernel;
pub mod sgmv_batcher;
pub mod span_archive;
pub mod spectral_craft;
pub mod steering;
pub mod stigmergy;
pub mod suffix_spec;
pub mod swarm_batcher;
pub mod swiglu_sketch;
pub mod symbolic_reflex;
pub mod system2_search;
pub mod tcq8_trellis;
pub mod telepathy_bus;
pub mod temporal_forecaster;
pub mod tiered_store;
pub mod tree_pruner;
pub mod tropical_organ;
pub mod zero_copy_weights;

#[cfg(feature = "http")]
pub mod server;
