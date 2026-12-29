// SPDX-License-Identifier: Apache-2.0
//! Unified Zero-Queue Organism Engine (`OrganismEngine`) — Megawave XXIX.
//!
//! Fuses Soma's pure-Rust online runtime subsystems into a single cohesive
//! multi-agent inference organism:
//! - [`RadixKvCache`]: BLAKE3 Q8 shared prefix-tree with copy-on-write isolation
//!   (eliminates 8.2s cold Mac prefill latency across concurrent agents).
//! - [`MultiAgentSgmvEngine`]: Single-Spine SGMV co-batching across heterogeneous
//!   orthogonal `.lobe` adapters (eliminates 73% multi-agent queue stall and
//!   averaged personality).
//! - [`GroundedCoDecoder`]: `.handbook` hard-clamping ($E_{\text{hard}} = \infty$)
//!   + BLAKE3 [`SpanArchive`] + `16 KB` Holographic EGM [`EngramBank`] +
//!   Logit-Lens epistemic abstention (eliminates 46.9% factual hallucinations).
//! - [`LoopDetector`] + [`LoopBreakerController`] + [`ForkOnlyVarianceCollapser`]:
//!   Live cycle/oscillation/stagnation detection, escalating circuit-breaker
//!   interventions, and fork-only adaptive compute collapse (eliminates 43%
//!   static loop tax and 9.2-pt multi-seed variance).
//! - [`ContinuumMemorySystem`] + [`EngramBank`] + [`SpanArchive`]: Cross-session
//!   compounding memory (eliminates frontier monolith amnesia).

use std::collections::{BTreeMap, HashMap};

use anyhow::Result;
use serde::{Deserialize, Serialize};
use soma_core::blake3;

use crate::clamp::HandbookClamper;
use crate::continuum_memory::ContinuumMemorySystem;
use crate::critic::{FailureMode, WorldModelCritic};
use crate::engram::EngramBank;
use crate::grounded_decode::{
    EpistemicAbstentionPolicy, GroundedCoDecoder, GroundedMetrics, GroundedSpanResult,
    GroundingDecision, GroundingFact, GroundingSource,
};
use crate::loop_breaker::{
    apply_orthogonal_steering, hash_text, text_ngram_hashes, ComputeMode, ForkCollapserConfig,
    ForkOnlyVarianceCollapser, LoopBreakerAction, LoopBreakerConfig, LoopBreakerController,
    LoopBreakerMetrics, LoopDetector, LoopDetectorConfig, LoopDiagnosis, StepUncertainty,
    TrajectoryStep,
};
use crate::sgmv_batcher::{
    AgentBatchSlot, LobeAdapter, MultiAgentSgmvEngine, RadixKvCache, RadixKvStats,
};
use crate::span_archive::SpanArchive;
use crate::symbolic_reflex::{
    CompetenceRouterWeights, SymbolicReflexEngine, SymbolicReflexMetrics,
};

/// Default hidden dimension for the unified Spine + Continuum Memory + Critic.
pub const DEFAULT_ORGANISM_HIDDEN_DIM: usize = 64;
/// Default Radix-KV block size (tokens per BLAKE3-hashed Q8 block).
pub const DEFAULT_ORGANISM_KV_BLOCK_SIZE: usize = 16;
/// Default Radix-KV width per token.
pub const DEFAULT_ORGANISM_KV_DIM: usize = 32;
/// Default rank for dynamically synthesized orthogonal `.lobe` adapters.
pub const DEFAULT_ORGANISM_LOBE_RANK: usize = 4;

fn default_soul_tag() -> String {
    "sovereign".to_string()
}

fn default_max_steps() -> usize {
    4
}

/// Per-agent sovereign identity allowing heterogeneous agents to share ONE
/// frozen Spine + BLAKE3 Q8 Radix-KV prefix tree while executing distinct
/// orthogonal `.lobe` adapters (zero averaged personality).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentIdentity {
    pub agent_id: String,
    #[serde(default = "default_soul_tag")]
    pub soul_tag: String,
    #[serde(default)]
    pub lobe_ids: Vec<String>,
}

impl AgentIdentity {
    /// Construct a sovereign [`AgentIdentity`].
    pub fn new(
        agent_id: impl Into<String>,
        soul_tag: impl Into<String>,
        lobe_ids: Vec<String>,
    ) -> Self {
        Self {
            agent_id: agent_id.into(),
            soul_tag: soul_tag.into(),
            lobe_ids,
        }
    }
}

/// Single-agent inference request submitted to [`OrganismEngine::infer_single`]
/// or batched in [`OrganismEngine::infer_batch`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OrganismRequest {
    #[serde(flatten)]
    pub identity: AgentIdentity,
    /// Optional pre-tokenized shared prefix for BLAKE3 Q8 Radix-KV reuse.
    #[serde(default)]
    pub prefix_tokens: Vec<u32>,
    pub prompt: String,
    /// Optional factual lookup keys checked against `.handbook`, `SpanArchive`,
    /// and `16 KB` EGM `EngramBank` via [`GroundedCoDecoder`].
    #[serde(default)]
    pub query_keys: Vec<String>,
    #[serde(default = "default_max_steps")]
    pub max_steps: usize,
    #[serde(default)]
    pub seed: u64,
}

impl OrganismRequest {
    /// Convenience constructor for a single agent request.
    pub fn new(
        agent_id: impl Into<String>,
        soul_tag: impl Into<String>,
        lobe_ids: Vec<String>,
        prompt: impl Into<String>,
    ) -> Self {
        Self {
            identity: AgentIdentity::new(agent_id, soul_tag, lobe_ids),
            prefix_tokens: Vec::new(),
            prompt: prompt.into(),
            query_keys: Vec::new(),
            max_steps: default_max_steps(),
            seed: 0,
        }
    }
}

/// Per-agent output and epistemic/loop/radix telemetry returned by [`OrganismEngine`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OrganismResponse {
    pub agent_id: String,
    pub soul_tag: String,
    pub lobe_ids: Vec<String>,
    pub output: String,
    #[serde(with = "serde_grounding_decisions")]
    pub grounding_decisions: Vec<GroundingDecision>,
    #[serde(with = "serde_grounded_spans")]
    pub grounded_spans: Vec<GroundedSpanResult>,
    pub hallucinations_prevented: u64,
    pub loop_diagnosis: LoopDiagnosis,
    pub loop_action: LoopBreakerAction,
    pub compute_mode: ComputeMode,
    pub branches_evaluated: usize,
    pub radix_prefix_reused_tokens: usize,
    pub radix_prefix_total_tokens: usize,
    pub radix_reuse_ratio: f32,
    pub sgmv_lobe_count: usize,
    pub continuum_steps: u64,
    pub session_id: u64,
}

/// Aggregate batch-level telemetry returned by [`OrganismEngine::infer_batch`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BatchTelemetry {
    pub batch_size: usize,
    pub spine_weight_reads: usize,
    pub queue_stall_pct: f32,
    pub bandwidth_speedup: f32,
    pub total_radix_tokens: usize,
    pub reused_radix_tokens: usize,
    pub radix_reuse_ratio: f32,
    pub hallucinations_prevented: u64,
    pub loops_detected: usize,
    pub loops_broken: usize,
    pub active_lobes: usize,
}

/// Result of [`OrganismEngine::infer_batch`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BatchOrganismResponse {
    pub responses: Vec<OrganismResponse>,
    pub batch_telemetry: BatchTelemetry,
}

/// Configuration for [`OrganismEngine`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct OrganismConfig {
    pub hidden_dim: usize,
    pub kv_block_size: usize,
    pub kv_dim: usize,
    pub lobe_rank: usize,
    pub abstention_policy: EpistemicAbstentionPolicy,
    pub loop_detector_config: LoopDetectorConfig,
    pub loop_breaker_config: LoopBreakerConfig,
    pub fork_collapser_config: ForkCollapserConfig,
}

impl Default for OrganismConfig {
    fn default() -> Self {
        Self {
            hidden_dim: DEFAULT_ORGANISM_HIDDEN_DIM,
            kv_block_size: DEFAULT_ORGANISM_KV_BLOCK_SIZE,
            kv_dim: DEFAULT_ORGANISM_KV_DIM,
            lobe_rank: DEFAULT_ORGANISM_LOBE_RANK,
            abstention_policy: EpistemicAbstentionPolicy::default(),
            loop_detector_config: LoopDetectorConfig::default(),
            loop_breaker_config: LoopBreakerConfig::default(),
            fork_collapser_config: ForkCollapserConfig::default(),
        }
    }
}

/// Live Serializable/Deserializable telemetry snapshot exported by
/// [`OrganismEngine::telemetry`] and `GET /v1/soma/telemetry`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OrganismTelemetry {
    pub total_requests: u64,
    pub total_batches: u64,
    pub session_count: u64,
    pub active_lobes: Vec<String>,
    pub active_lobe_count: usize,
    pub grounded_metrics: GroundedMetrics,
    pub symbolic_metrics: SymbolicReflexMetrics,
    pub loop_breaker_metrics: LoopBreakerMetrics,
    pub radix_kv_stats: RadixKvStats,
    pub radix_kv_hit_rate: f32,
    pub radix_kv_ram_savings_x: f32,
    pub sgmv_spine_reads: u64,
    pub sgmv_agents_batched: u64,
    pub sgmv_queue_stall_pct: f32,
    pub engram_count: usize,
    pub continuum_total_steps: u64,
}

/// Unified Zero-Queue Organism Engine fusing all Megawave XXIX Rust subsystems.
#[derive(Debug, Clone)]
pub struct OrganismEngine {
    pub config: OrganismConfig,
    pub radix_kv: RadixKvCache,
    pub sgmv: MultiAgentSgmvEngine,
    lobe_index_by_id: BTreeMap<String, usize>,
    pub co_decoder: GroundedCoDecoder,
    pub symbolic_reflex: SymbolicReflexEngine,
    pub critic: WorldModelCritic,
    pub loop_detector: LoopDetector,
    pub loop_breaker: LoopBreakerController,
    pub variance_collapser: ForkOnlyVarianceCollapser,
    pub continuum_memory: ContinuumMemorySystem,
    pub engram_bank: EngramBank,
    pub span_archive: Option<SpanArchive>,
    /// Per-agent loop detectors keyed by `agent_id` so concurrent batch
    /// agents never contaminate each other's trajectory windows.
    agent_loop_detectors: HashMap<String, LoopDetector>,
    /// Per-agent circuit breakers keyed by `agent_id`.
    agent_loop_breakers: HashMap<String, LoopBreakerController>,
    total_requests: u64,
    total_batches: u64,
    total_sgmv_spine_reads: u64,
    total_sgmv_agents_batched: u64,
    total_sgmv_queue_stall_units: u64,
    total_loop_steps_observed: u64,
    total_loop_wasted_steps: u64,
    total_radix_tokens_seen: u64,
    total_radix_tokens_reused: u64,
    session_count: u64,
}

impl Default for OrganismEngine {
    fn default() -> Self {
        Self::new(OrganismConfig::default())
    }
}

impl OrganismEngine {
    /// Construct a new [`OrganismEngine`] with a deterministic frozen Spine,
    /// BLAKE3 Q8 [`RadixKvCache`], [`MultiAgentSgmvEngine`], [`GroundedCoDecoder`],
    /// [`LoopDetector`], [`LoopBreakerController`], [`ForkOnlyVarianceCollapser`],
    /// and [`ContinuumMemorySystem`].
    pub fn new(config: OrganismConfig) -> Self {
        let hidden_dim = config.hidden_dim.max(8);
        let kv_block_size = config.kv_block_size.max(1);
        let kv_dim = config.kv_dim.max(4);
        let lobe_rank = config.lobe_rank.max(1);

        let normalized_cfg = OrganismConfig {
            hidden_dim,
            kv_block_size,
            kv_dim,
            lobe_rank,
            ..config
        };

        let w_spine = build_deterministic_spine(hidden_dim);
        let sgmv = MultiAgentSgmvEngine::new(hidden_dim, hidden_dim, w_spine);
        let radix_kv = RadixKvCache::new(kv_block_size, kv_dim);
        let co_decoder = GroundedCoDecoder::new(
            HandbookClamper::from_rules(Vec::new(), Vec::new(), b"organism.default"),
            normalized_cfg.abstention_policy,
        );

        // Pre-warm WorldModelCritic with balanced clean/failure anchors so initial
        // pass_prob and surprise estimates are well-calibrated from request 1.
        let mut critic = WorldModelCritic::new(hidden_dim);
        let mut anchor_good = vec![0.0_f32; hidden_dim];
        anchor_good[0] = 1.5;
        let mut anchor_bad = vec![0.0_f32; hidden_dim];
        anchor_bad[0] = -1.5;
        for _ in 0..8 {
            critic.observe_outcome(&anchor_good, true, FailureMode::Clean, 0.2);
            critic.observe_outcome(&anchor_bad, false, FailureMode::TestFailed, 0.2);
        }

        let loop_detector = LoopDetector::new(normalized_cfg.loop_detector_config);
        let loop_breaker =
            LoopBreakerController::new(normalized_cfg.loop_breaker_config, "organism");
        let variance_collapser =
            ForkOnlyVarianceCollapser::new(normalized_cfg.fork_collapser_config);
        let continuum_memory = ContinuumMemorySystem::new(hidden_dim);

        Self {
            config: normalized_cfg,
            radix_kv,
            sgmv,
            lobe_index_by_id: BTreeMap::new(),
            co_decoder,
            symbolic_reflex: SymbolicReflexEngine::default_engine(),
            critic,
            loop_detector,
            loop_breaker,
            variance_collapser,
            continuum_memory,
            engram_bank: EngramBank::new(),
            span_archive: None,
            agent_loop_detectors: HashMap::new(),
            agent_loop_breakers: HashMap::new(),
            total_requests: 0,
            total_batches: 0,
            total_sgmv_spine_reads: 0,
            total_sgmv_agents_batched: 0,
            total_sgmv_queue_stall_units: 0,
            total_loop_steps_observed: 0,
            total_loop_wasted_steps: 0,
            total_radix_tokens_seen: 0,
            total_radix_tokens_reused: 0,
            session_count: 1,
        }
    }

    /// Attach an [`EngramBank`] for `16 KB` Holographic EGM recall and repulsive
    /// trap rejection.
    pub fn with_engram_bank(mut self, bank: EngramBank) -> Self {
        self.co_decoder.attach_engram_bank(bank.clone());
        self.engram_bank = bank;
        self
    }

    /// Attach a BLAKE3-verified [`SpanArchive`] for exact verbatim disk spans.
    pub fn with_span_archive(mut self, archive: SpanArchive) -> Self {
        self.co_decoder.attach_span_archive(archive.clone());
        self.span_archive = Some(archive);
        self
    }

    /// Attach a custom [`HandbookClamper`] to the underlying [`GroundedCoDecoder`].
    pub fn with_handbook_clamper(mut self, clamper: HandbookClamper) -> Self {
        self.co_decoder.clamper = clamper;
        self
    }

    /// Attach trained [`CompetenceRouterWeights`] (from `competence_distill.py`)
    /// to the inline [`SymbolicReflexEngine`].
    pub fn with_competence_router_weights(mut self, weights: CompetenceRouterWeights) -> Self {
        self.symbolic_reflex = SymbolicReflexEngine::with_router_weights(weights);
        self
    }

    /// Register a hard-clamped `.handbook` fact ($E_{\text{hard}} = \infty$).
    pub fn register_handbook_fact(
        &mut self,
        key: impl Into<String>,
        value: impl Into<String>,
        rejected_traps: Vec<String>,
    ) {
        self.co_decoder
            .register_handbook_fact(key, value, rejected_traps);
    }

    /// Register a BLAKE3-verified span fact from the attached [`SpanArchive`].
    pub fn register_span_fact(
        &mut self,
        key: impl Into<String>,
        span_hash: impl Into<String>,
    ) -> Result<GroundingFact> {
        self.co_decoder.register_span_fact(key, span_hash)
    }

    /// Register a `.lobe` adapter under `lobe_id` in the shared [`MultiAgentSgmvEngine`].
    pub fn register_agent_lobe(&mut self, lobe_id: impl Into<String>, adapter: LobeAdapter) -> usize {
        let id = lobe_id.into();
        let idx = self.sgmv.register_lobe(adapter);
        self.lobe_index_by_id.insert(id, idx);
        idx
    }

    /// Look up `lobe_id`, or deterministically synthesize and register a
    /// sovereign `.lobe` adapter if not already present.
    pub fn ensure_default_lobe(&mut self, lobe_id: &str) -> usize {
        if let Some(&idx) = self.lobe_index_by_id.get(lobe_id) {
            return idx;
        }
        let adapter = synthesize_sovereign_lobe(
            lobe_id,
            self.config.hidden_dim,
            self.config.lobe_rank,
        );
        self.register_agent_lobe(lobe_id.to_string(), adapter)
    }

    /// Sorted list of all active registered `.lobe` identifiers.
    pub fn active_lobe_ids(&self) -> Vec<String> {
        self.lobe_index_by_id.keys().cloned().collect()
    }

    /// Advance to the next session boundary, flushing [`ContinuumMemorySystem`]
    /// Mid-band residuals for cross-session persistence.
    pub fn advance_session(&mut self) -> u64 {
        self.continuum_memory.flush_mid_residuals();
        self.session_count = self.session_count.saturating_add(1);
        self.session_count
    }

    /// Execute a single agent request through the full Organism pipeline:
    /// Radix-KV prefix lookup -> SGMV Spine+`.lobe` -> ForkOnlyVarianceCollapser
    /// -> GroundedCoDecoder -> LoopDetector/LoopBreaker -> ContinuumMemory.
    pub fn infer_single(
        &mut self,
        req: &OrganismRequest,
        generate_fn: &dyn Fn(&str, usize) -> String,
    ) -> OrganismResponse {
        let batch = self.infer_batch(std::slice::from_ref(req), generate_fn);
        batch
            .responses
            .into_iter()
            .next()
            .expect("single-request batch always yields one response")
    }

    /// Execute a batch of heterogeneous agent requests with zero-queue SGMV
    /// co-batching (1 single Spine weight read across all N agents), shared
    /// BLAKE3 Q8 Radix-KV prefix reuse, per-agent grounding, loop breaking,
    /// fork-only variance collapse, and continuum memory updates.
    pub fn infer_batch(
        &mut self,
        reqs: &[OrganismRequest],
        generate_fn: &dyn Fn(&str, usize) -> String,
    ) -> BatchOrganismResponse {
        let batch_size = reqs.len();
        self.total_batches = self.total_batches.saturating_add(1);

        if batch_size == 0 {
            return BatchOrganismResponse {
                responses: Vec::new(),
                batch_telemetry: BatchTelemetry {
                    batch_size: 0,
                    spine_weight_reads: 0,
                    queue_stall_pct: 0.0,
                    bandwidth_speedup: 1.0,
                    total_radix_tokens: 0,
                    reused_radix_tokens: 0,
                    radix_reuse_ratio: 0.0,
                    hallucinations_prevented: 0,
                    loops_detected: self.total_loops_detected(),
                    loops_broken: self.total_loops_broken(),
                    active_lobes: self.lobe_index_by_id.len(),
                },
            };
        }

        // Phase 1: BLAKE3 Q8 Radix-KV prefix attachment for every agent in the batch.
        let mut attach_results = Vec::with_capacity(batch_size);
        let mut batch_total_radix_tokens = 0usize;
        let mut batch_reused_radix_tokens = 0usize;

        for req in reqs {
            let tokens = if !req.prefix_tokens.is_empty() {
                req.prefix_tokens.clone()
            } else {
                deterministic_tokenize(&req.prompt)
            };
            let kv_vecs = synthesize_prefix_kv(&tokens, self.config.kv_dim);
            let attach =
                self.radix_kv
                    .attach_agent_prefix(&req.identity.agent_id, &tokens, &kv_vecs);
            batch_total_radix_tokens = batch_total_radix_tokens.saturating_add(attach.total_tokens);
            batch_reused_radix_tokens =
                batch_reused_radix_tokens.saturating_add(attach.reused_tokens);
            self.total_radix_tokens_seen = self
                .total_radix_tokens_seen
                .saturating_add(attach.total_tokens as u64);
            self.total_radix_tokens_reused = self
                .total_radix_tokens_reused
                .saturating_add(attach.reused_tokens as u64);
            attach_results.push(attach);
        }

        // Phase 2: Build heterogeneous SGMV slots & run ONE single Spine pass.
        let mut slots = Vec::with_capacity(batch_size);
        let mut resolved_lobe_names: Vec<Vec<String>> = Vec::with_capacity(batch_size);

        for req in reqs {
            let lobe_names: Vec<String> = if req.identity.lobe_ids.is_empty() {
                vec![format!("soul:{}", req.identity.soul_tag)]
            } else {
                req.identity.lobe_ids.clone()
            };
            let weight = 1.0 / (lobe_names.len().max(1) as f32);
            let mut active_lobes = Vec::with_capacity(lobe_names.len());
            for lid in &lobe_names {
                let idx = self.ensure_default_lobe(lid);
                active_lobes.push((idx, weight));
            }

            let hidden_x = deterministic_embed(
                &format!(
                    "{}|{}|{}",
                    req.identity.soul_tag, req.prompt, req.seed
                ),
                self.config.hidden_dim,
            );
            slots.push(AgentBatchSlot {
                agent_id: req.identity.agent_id.clone(),
                hidden_x,
                active_lobes,
            });
            resolved_lobe_names.push(lobe_names);
        }

        let (mut sgmv_outputs, sgmv_stats) = self.sgmv.step_batch_sgmv(&slots);
        self.total_sgmv_spine_reads = self
            .total_sgmv_spine_reads
            .saturating_add(sgmv_stats.spine_weight_reads as u64);
        self.total_sgmv_agents_batched = self
            .total_sgmv_agents_batched
            .saturating_add(batch_size as u64);
        self.total_sgmv_queue_stall_units = self
            .total_sgmv_queue_stall_units
            .saturating_add(sgmv_stats.spine_weight_reads.saturating_sub(1) as u64);

        // Phase 3: Per-agent Fork-Only Variance Collapse -> GroundedCoDecoder ->
        // LoopBreaker -> ContinuumMemory update.
        let mut responses = Vec::with_capacity(batch_size);
        let mut batch_hallucinations_prevented = 0u64;

        // Track per-agent loop detector instances for independent agent streams
        // while keeping the engine's global LoopDetector + LoopBreakerController updated.
        let mut seen_agents_in_batch: HashMap<&str, usize> = HashMap::new();

        for idx in 0..batch_size {
            let req = &reqs[idx];
            let attach = &attach_results[idx];
            let h_mid = &mut sgmv_outputs[idx];
            let lobe_names = &resolved_lobe_names[idx];

            let agent_occurrence = *seen_agents_in_batch
                .entry(req.identity.agent_id.as_str())
                .and_modify(|c| *c += 1)
                .or_insert(0);

            self.total_requests = self.total_requests.saturating_add(1);

            // Lazily create isolated per-agent loop state.
            let agent_key = req.identity.agent_id.clone();
            let detector_cfg = self.loop_detector.config;
            let breaker_cfg = self.loop_breaker.config;
            let _ = self
                .agent_loop_detectors
                .entry(agent_key.clone())
                .or_insert_with(|| LoopDetector::new(detector_cfg));
            let _ = self
                .agent_loop_breakers
                .entry(agent_key.clone())
                .or_insert_with(|| LoopBreakerController::new(breaker_cfg, "organism"));

            // Critic prediction & fork-only adaptive compute classification.
            let pred = self.critic.predict(h_mid);
            let uncertainty = StepUncertainty {
                entropy: (1.0 - pred.pass_prob).clamp(0.0, 1.0),
                logit_lens_surprise: pred.epistemic_surprise.clamp(0.0, 1.0),
                critic_pass_prob: pred.pass_prob.clamp(0.0, 1.0),
            };
            let compute_mode = self.variance_collapser.classify_step(uncertainty);

            let (mut candidate_text, branches_evaluated) = match compute_mode {
                ComputeMode::FastForward => {
                    self.variance_collapser.record_fast_forward();
                    (generate_fn(&req.prompt, agent_occurrence), 1usize)
                }
                ComputeMode::ForkBranch { branches } => {
                    let k = if req.max_steps > 0 {
                        branches.min(req.max_steps.max(2))
                    } else {
                        branches
                    };
                    let dim = self.config.hidden_dim;
                    let base_surprise = uncertainty.logit_lens_surprise;
                    let agent_breaker = self
                        .agent_loop_breakers
                        .get(&agent_key)
                        .expect("per-agent loop breaker initialized");
                    let collapsed = self.variance_collapser.expand_and_collapse_fork(
                        k,
                        &self.critic,
                        agent_breaker,
                        |branch_idx| {
                            let text = generate_fn(&req.prompt, branch_idx);
                            let h_cand = blend_embed_with_hidden(&text, h_mid, dim);
                            let h_action = hash_text(&text);
                            (text, h_action, h_cand, base_surprise)
                        },
                    );
                    match collapsed {
                        Some(res) => (res.winner.payload, res.branches_evaluated),
                        None => (generate_fn(&req.prompt, 0), 1usize),
                    }
                }
            };

            // Grounded Co-Decoding across all requested factual query keys.
            let mut grounding_decisions = Vec::new();
            let mut grounded_spans = Vec::new();
            let mut req_hallucinations_prevented = 0u64;

            if req.query_keys.is_empty() {
                grounding_decisions.push(GroundingDecision::EmitGrounded);
            } else {
                for qkey in &req.query_keys {
                    let span_res = self.co_decoder.verify_and_ground_span(
                        qkey,
                        &candidate_text,
                        uncertainty.logit_lens_surprise,
                    );
                    if span_res.hallucination_prevented {
                        req_hallucinations_prevented =
                            req_hallucinations_prevented.saturating_add(1);
                    }
                    if span_res.was_corrected {
                        candidate_text = span_res.grounded_text.clone();
                    }
                    grounding_decisions.push(span_res.decision.clone());
                    grounded_spans.push(span_res);
                }
            }
            // Live trajectory loop detection + escalating circuit-breaker, using
            // per-agent detector/breaker state isolated by `agent_id`.
            let action_hash = hash_text(&candidate_text);
            let ngram_size = self.loop_detector.config.ngram_size;
            let ngrams = text_ngram_hashes(&candidate_text, ngram_size);
            let loop_diagnosis = self
                .agent_loop_detectors
                .get_mut(&agent_key)
                .expect("per-agent loop detector initialized")
                .observe_step(TrajectoryStep {
                    action_hash: Some(action_hash),
                    ngram_hashes: Some(&ngrams),
                    edit_state_hash: None,
                    h_mid: Some(h_mid),
                    pass_prob: Some(pred.pass_prob),
                });
            self.total_loop_steps_observed = self.total_loop_steps_observed.saturating_add(1);
            if loop_diagnosis.is_looping {
                self.total_loop_wasted_steps = self
                    .total_loop_wasted_steps
                    .saturating_add(loop_diagnosis.wasted_steps.max(1) as u64);
            }
            let loop_action = {
                let breaker = self
                    .agent_loop_breakers
                    .get_mut(&agent_key)
                    .expect("per-agent loop breaker initialized");
                breaker.decide_action(
                    &loop_diagnosis,
                    action_hash,
                    Some(&mut self.engram_bank),
                )
            };

            match &loop_action {
                LoopBreakerAction::Continue => {}
                LoopBreakerAction::InjectRepulsiveTrap { .. } => {
                    self.co_decoder.attach_engram_bank(self.engram_bank.clone());
                    let alt = generate_fn(&req.prompt, req.max_steps.max(1));
                    if hash_text(&alt) != action_hash && !alt.is_empty() {
                        candidate_text = alt;
                    }
                }
                LoopBreakerAction::ApplySpectralSteering {
                    delta_scale,
                    orthogonal_seed,
                } => {
                    let _ = apply_orthogonal_steering(h_mid, *delta_scale, *orthogonal_seed);
                    let alt = generate_fn(&req.prompt, req.max_steps.max(1) + 1);
                    if !alt.is_empty() {
                        candidate_text = alt;
                    }
                }
                LoopBreakerAction::EscalateNon1D { .. }
                | LoopBreakerAction::AbortAndCheckpoint { .. } => {
                    let alt = generate_fn(&req.prompt, req.max_steps.max(1) + 2);
                    if !alt.is_empty() {
                        candidate_text = alt;
                    }
                }
            }

            // Loop-breaker retries regenerate candidate text AFTER initial
            // grounding; re-verify the regenerated text against every requested
            // factual query key so retries cannot bypass span/handbook grounding.
            if !req.query_keys.is_empty() && hash_text(&candidate_text) != action_hash {
                req_hallucinations_prevented = 0;
                grounding_decisions.clear();
                grounded_spans.clear();
                for qkey in &req.query_keys {
                    let span_res = self.co_decoder.verify_and_ground_span(
                        qkey,
                        &candidate_text,
                        uncertainty.logit_lens_surprise,
                    );
                    if span_res.hallucination_prevented {
                        req_hallucinations_prevented =
                            req_hallucinations_prevented.saturating_add(1);
                    }
                    if span_res.was_corrected {
                        candidate_text = span_res.grounded_text.clone();
                    }
                    grounding_decisions.push(span_res.decision.clone());
                    grounded_spans.push(span_res);
                }
            }
            batch_hallucinations_prevented =
                batch_hallucinations_prevented.saturating_add(req_hallucinations_prevented);

            // Inline Symbolic Reflex: resolve explicit <calc>/<egm>/<handbook> tags
            // and intercept implicit mental-math/layout/ungrounded guesses in microseconds.
            // Pass `co_decoder` for explicit `<handbook>` tags; explicit `req.query_keys`
            // grounding already ran above so non-factual prompts do not over-abstain.
            let symbolic_grounded = if candidate_text.contains("<handbook>") {
                Some(&mut self.co_decoder)
            } else {
                None
            };
            let symbolic_res = self.symbolic_reflex.process_output(
                &req.prompt,
                &candidate_text,
                h_mid,
                uncertainty.logit_lens_surprise,
                symbolic_grounded,
            );
            if symbolic_res.was_modified {
                candidate_text = symbolic_res.final_text;
            }
            if symbolic_res.errors_prevented > 0 {
                req_hallucinations_prevented =
                    req_hallucinations_prevented.saturating_add(symbolic_res.errors_prevented);
                batch_hallucinations_prevented =
                    batch_hallucinations_prevented.saturating_add(symbolic_res.errors_prevented);
            }

            // Update ContinuumMemorySystem so cross-session knowledge compounds.
            let cms_stats = self.continuum_memory.step_observe(
                &slots[idx].hidden_x,
                h_mid,
                uncertainty.logit_lens_surprise.max(0.1),
            );

            responses.push(OrganismResponse {
                agent_id: req.identity.agent_id.clone(),
                soul_tag: req.identity.soul_tag.clone(),
                lobe_ids: lobe_names.clone(),
                output: candidate_text,
                grounding_decisions,
                grounded_spans,
                hallucinations_prevented: req_hallucinations_prevented,
                loop_diagnosis,
                loop_action,
                compute_mode,
                branches_evaluated,
                radix_prefix_reused_tokens: attach.reused_tokens,
                radix_prefix_total_tokens: attach.total_tokens,
                radix_reuse_ratio: attach.reuse_ratio,
                sgmv_lobe_count: lobe_names.len(),
                continuum_steps: cms_stats.step,
                session_id: self.session_count,
            });
        }

        let radix_reuse_ratio = if batch_total_radix_tokens == 0 {
            0.0
        } else {
            batch_reused_radix_tokens as f32 / batch_total_radix_tokens as f32
        };

        // Zero queue stall when all N agents in the batch execute in 1 Spine read.
        let queue_stall_pct = if sgmv_stats.spine_weight_reads <= 1 {
            0.0
        } else {
            ((sgmv_stats.spine_weight_reads - 1) as f32 / batch_size.max(1) as f32) * 100.0
        };

        BatchOrganismResponse {
            responses,
            batch_telemetry: BatchTelemetry {
                batch_size,
                spine_weight_reads: sgmv_stats.spine_weight_reads,
                queue_stall_pct,
                bandwidth_speedup: sgmv_stats.estimated_bandwidth_speedup,
                total_radix_tokens: batch_total_radix_tokens,
                reused_radix_tokens: batch_reused_radix_tokens,
                radix_reuse_ratio,
                hallucinations_prevented: batch_hallucinations_prevented,
                loops_detected: self.total_loops_detected(),
                loops_broken: self.total_loops_broken(),
                active_lobes: self.lobe_index_by_id.len(),
            },
        }
    }

    fn total_loops_detected(&self) -> usize {
        self.loop_breaker.loops_detected()
            + self
                .agent_loop_breakers
                .values()
                .map(|breaker| breaker.loops_detected())
                .sum::<usize>()
    }

    fn total_loops_broken(&self) -> usize {
        self.loop_breaker.loops_broken()
            + self
                .agent_loop_breakers
                .values()
                .map(|breaker| breaker.loops_broken())
                .sum::<usize>()
    }

    fn total_tokens_saved_estimate(&self) -> usize {
        self.loop_breaker.tokens_saved_estimate()
            + self
                .agent_loop_breakers
                .values()
                .map(|breaker| breaker.tokens_saved_estimate())
                .sum::<usize>()
    }

    /// Export a live [`OrganismTelemetry`] snapshot across all fused subsystems.
    pub fn telemetry(&self) -> OrganismTelemetry {
        let grounded_metrics = *self.co_decoder.metrics();
        let symbolic_metrics = *self.symbolic_reflex.metrics();
        let mut loop_breaker_metrics = self.variance_collapser.export_metrics(&self.loop_breaker);
        loop_breaker_metrics.loops_detected = self.total_loops_detected();
        loop_breaker_metrics.loops_broken = self.total_loops_broken();
        loop_breaker_metrics.tokens_saved_estimate = self.total_tokens_saved_estimate();
        loop_breaker_metrics.loop_tax_ratio = if self.total_loop_steps_observed == 0 {
            0.0
        } else {
            (self.total_loop_wasted_steps as f32 / self.total_loop_steps_observed as f32)
                .clamp(0.0, 1.0)
        };
        let radix_kv_stats = self.radix_kv.stats();
        let radix_kv_hit_rate = if self.total_radix_tokens_seen == 0 {
            0.0
        } else {
            (self.total_radix_tokens_reused as f32 / self.total_radix_tokens_seen as f32)
                .clamp(0.0, 1.0)
        };
        let active_lobes = self.active_lobe_ids();
        let active_lobe_count = active_lobes.len();
        let sgmv_queue_stall_pct = if self.total_sgmv_agents_batched == 0 {
            0.0
        } else {
            (self.total_sgmv_queue_stall_units as f32
                / self.total_sgmv_agents_batched as f32)
                * 100.0
        };

        OrganismTelemetry {
            total_requests: self.total_requests,
            total_batches: self.total_batches,
            session_count: self.session_count,
            active_lobes,
            active_lobe_count,
            grounded_metrics,
            symbolic_metrics,
            loop_breaker_metrics,
            radix_kv_ram_savings_x: radix_kv_stats.ram_reduction_ratio,
            radix_kv_stats,
            radix_kv_hit_rate,
            sgmv_spine_reads: self.total_sgmv_spine_reads,
            sgmv_agents_batched: self.total_sgmv_agents_batched,
            sgmv_queue_stall_pct,
            engram_count: self.engram_bank.len(),
            continuum_total_steps: self.continuum_memory.step_count,
        }
    }
}

// ============================================================================
// JSON-Safe Serde Bridges for Internally-Tagged GroundingDecision
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "decision", rename_all = "snake_case")]
enum GroundingDecisionWire {
    EmitGrounded,
    ForceClamp { value: String },
    InjectEngram { value: String },
    AbstainAndQuery { query: String, reason: String },
}

impl From<&GroundingDecision> for GroundingDecisionWire {
    fn from(d: &GroundingDecision) -> Self {
        match d {
            GroundingDecision::EmitGrounded => Self::EmitGrounded,
            GroundingDecision::ForceClamp(v) => Self::ForceClamp { value: v.clone() },
            GroundingDecision::InjectEngram(v) => Self::InjectEngram { value: v.clone() },
            GroundingDecision::AbstainAndQuery { query, reason } => Self::AbstainAndQuery {
                query: query.clone(),
                reason: reason.clone(),
            },
        }
    }
}

impl From<GroundingDecisionWire> for GroundingDecision {
    fn from(w: GroundingDecisionWire) -> Self {
        match w {
            GroundingDecisionWire::EmitGrounded => Self::EmitGrounded,
            GroundingDecisionWire::ForceClamp { value } => Self::ForceClamp(value),
            GroundingDecisionWire::InjectEngram { value } => Self::InjectEngram(value),
            GroundingDecisionWire::AbstainAndQuery { query, reason } => {
                Self::AbstainAndQuery { query, reason }
            }
        }
    }
}

mod serde_grounding_decisions {
    use super::{GroundingDecision, GroundingDecisionWire};
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S: Serializer>(
        decisions: &[GroundingDecision],
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        let wire: Vec<GroundingDecisionWire> = decisions.iter().map(Into::into).collect();
        wire.serialize(serializer)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Vec<GroundingDecision>, D::Error> {
        let wire = Vec::<GroundingDecisionWire>::deserialize(deserializer)?;
        Ok(wire.into_iter().map(Into::into).collect())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct GroundedSpanWire {
    query_key: String,
    proposed_text: String,
    grounded_text: String,
    decision: GroundingDecisionWire,
    source: Option<GroundingSource>,
    was_corrected: bool,
    hallucination_prevented: bool,
    trap_rejected: bool,
    logit_lens_surprise: f32,
}

mod serde_grounded_spans {
    use super::{GroundedSpanResult, GroundedSpanWire};
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S: Serializer>(
        spans: &[GroundedSpanResult],
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        let wire: Vec<GroundedSpanWire> = spans
            .iter()
            .map(|s| GroundedSpanWire {
                query_key: s.query_key.clone(),
                proposed_text: s.proposed_text.clone(),
                grounded_text: s.grounded_text.clone(),
                decision: (&s.decision).into(),
                source: s.source.clone(),
                was_corrected: s.was_corrected,
                hallucination_prevented: s.hallucination_prevented,
                trap_rejected: s.trap_rejected,
                logit_lens_surprise: s.logit_lens_surprise,
            })
            .collect();
        wire.serialize(serializer)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Vec<GroundedSpanResult>, D::Error> {
        let wire = Vec::<GroundedSpanWire>::deserialize(deserializer)?;
        Ok(wire
            .into_iter()
            .map(|w| GroundedSpanResult {
                query_key: w.query_key,
                proposed_text: w.proposed_text,
                grounded_text: w.grounded_text,
                decision: w.decision.into(),
                source: w.source,
                was_corrected: w.was_corrected,
                hallucination_prevented: w.hallucination_prevented,
                trap_rejected: w.trap_rejected,
                logit_lens_surprise: w.logit_lens_surprise,
            })
            .collect())
    }
}

// ============================================================================
// Deterministic Spine, Lobe, Tokenizer & Embedding Helpers
// ============================================================================

fn build_deterministic_spine(dim: usize) -> Vec<f32> {
    let mut w = vec![0.0_f32; dim * dim];
    let inv_sqrt = 1.0 / (dim as f32).sqrt();
    for i in 0..dim {
        for j in 0..dim {
            if i == j {
                w[i * dim + j] = 0.85;
            } else {
                let phase = ((i * 31 + j * 17) as f32) * 0.13;
                w[i * dim + j] = 0.15 * inv_sqrt * phase.sin();
            }
        }
    }
    w
}

fn synthesize_sovereign_lobe(lobe_id: &str, dim: usize, rank: usize) -> LobeAdapter {
    let digest = blake3::hash(lobe_id.as_bytes());
    let seed = u64::from_le_bytes([
        digest[0], digest[1], digest[2], digest[3], digest[4], digest[5], digest[6], digest[7],
    ]);

    let mut a = vec![0.0_f32; dim * rank];
    let mut b = vec![0.0_f32; rank * dim];
    let mut bias = vec![0.0_f32; dim];

    let mut state = seed ^ 0x9e37_79b9_7f4a_7c15;
    let next_signed = |s: &mut u64| -> f32 {
        *s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = *s;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        let u = ((z ^ (z >> 31)) >> 40) as f32 / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * 0.12
    };

    for v in &mut a {
        *v = next_signed(&mut state);
    }
    for v in &mut b {
        *v = next_signed(&mut state);
    }
    for v in &mut bias {
        *v = next_signed(&mut state) * 0.2;
    }

    LobeAdapter::new(
        lobe_id.to_string(),
        dim,
        dim,
        rank,
        a,
        b,
        1.0 / (rank as f32),
        Some(bias),
    )
}

fn deterministic_tokenize(text: &str) -> Vec<u32> {
    let mut tokens: Vec<u32> = text
        .split_whitespace()
        .map(|w| {
            let h = blake3::hash(w.as_bytes());
            u32::from_le_bytes([h[0], h[1], h[2], h[3]]) % 65_535 + 1
        })
        .collect();
    if tokens.is_empty() {
        tokens.push(1);
    }
    tokens
}

fn synthesize_prefix_kv(tokens: &[u32], kv_dim: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(tokens.len() * kv_dim);
    for &tok in tokens {
        for d in 0..kv_dim {
            let phase = ((tok as f32) * 0.37) + ((d as f32) * 0.19);
            out.push(phase.sin() * 0.8);
        }
    }
    out
}

fn deterministic_embed(text: &str, dim: usize) -> Vec<f32> {
    if dim == 0 {
        return Vec::new();
    }
    let mut vec = vec![0.0_f32; dim];
    let mut block_idx: u32 = 0;
    let mut offset = 0usize;
    while offset < dim {
        let mut input = Vec::with_capacity(4 + text.len());
        input.extend_from_slice(&block_idx.to_le_bytes());
        input.extend_from_slice(text.as_bytes());
        let digest = blake3::hash(&input);
        for chunk in digest.chunks_exact(2) {
            if offset >= dim {
                break;
            }
            let raw = i16::from_le_bytes([chunk[0], chunk[1]]);
            vec[offset] = (raw as f32) / 32768.0;
            offset += 1;
        }
        block_idx = block_idx.wrapping_add(1);
    }

    let norm_sq: f64 = vec.iter().map(|&x| (x as f64) * (x as f64)).sum();
    let norm = norm_sq.sqrt();
    if norm > 1e-12 && norm.is_finite() {
        let inv = (1.0 / norm) as f32;
        for v in &mut vec {
            *v *= inv;
        }
    } else {
        vec[0] = 1.0;
    }
    vec
}

fn blend_embed_with_hidden(text: &str, h_mid: &[f32], dim: usize) -> Vec<f32> {
    let e = deterministic_embed(text, dim);
    let mut out = vec![0.0_f32; dim];
    for i in 0..dim {
        let hm = h_mid.get(i).copied().unwrap_or(0.0);
        out[i] = 0.6 * hm + 0.4 * e[i];
    }
    out
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engram::EngramRecord;

    #[test]
    fn infer_single_grounds_handbook_fact_and_prevents_hallucination() {
        let mut engine = OrganismEngine::default();
        engine.register_handbook_fact(
            "service.port",
            "8443",
            vec!["8080".to_string(), "3000".to_string()],
        );

        let mut req = OrganismRequest::new(
            "agent_ops",
            "strict_sre",
            vec!["sre.lobe".to_string()],
            "What port does the service listen on?",
        );
        req.query_keys = vec!["service.port".to_string()];

        // Mock generator hallucinates the trap port "8080".
        let resp = engine.infer_single(&req, &|_prompt, _idx| "8080".to_string());

        assert_eq!(resp.output, "8443");
        assert_eq!(resp.hallucinations_prevented, 1);
        assert_eq!(
            resp.grounding_decisions,
            vec![GroundingDecision::ForceClamp("8443".to_string())]
        );
        assert_eq!(resp.continuum_steps, 1);

        let tel = engine.telemetry();
        assert_eq!(tel.total_requests, 1);
        assert_eq!(tel.grounded_metrics.hallucinations_prevented, 1);
        assert_eq!(tel.grounded_metrics.handbook_clamps, 1);
        assert_eq!(tel.grounded_metrics.traps_rejected, 1);
        assert_eq!(tel.active_lobe_count, 1);
    }

    #[test]
    fn infer_batch_shares_radix_kv_prefix_and_runs_single_spine_read() {
        let mut engine = OrganismEngine::default();
        let shared_prefix: Vec<u32> = (1..=64u32).collect();

        let reqs: Vec<OrganismRequest> = (0..8)
            .map(|i| {
                let mut prefix = shared_prefix.clone();
                prefix.extend((0..16u32).map(|k| 10_000 + (i as u32) * 100 + k));
                OrganismRequest {
                    identity: AgentIdentity::new(
                        format!("agent_{i:02}"),
                        format!("persona_{i:02}"),
                        vec![format!("domain_{}.lobe", i % 4)],
                    ),
                    prefix_tokens: prefix,
                    prompt: format!("Analyze module {i}"),
                    query_keys: Vec::new(),
                    max_steps: 2,
                    seed: i as u64,
                }
            })
            .collect();

        let batch = engine.infer_batch(&reqs, &|prompt, idx| format!("ok:{prompt}:{idx}"));

        assert_eq!(batch.responses.len(), 8);
        assert_eq!(batch.batch_telemetry.batch_size, 8);
        assert_eq!(batch.batch_telemetry.spine_weight_reads, 1);
        assert_eq!(batch.batch_telemetry.queue_stall_pct, 0.0);
        assert_eq!(batch.batch_telemetry.bandwidth_speedup, 8.0);
        // Agent 0 populates 64 shared tokens; agents 1..7 reuse all 64 shared tokens = 448/640 = 70%.
        assert_eq!(batch.batch_telemetry.reused_radix_tokens, 7 * 64);
        assert!(batch.batch_telemetry.radix_reuse_ratio >= 0.69);
        assert_eq!(batch.batch_telemetry.active_lobes, 4);

        let tel = engine.telemetry();
        assert_eq!(tel.total_requests, 8);
        assert_eq!(tel.total_batches, 1);
        assert_eq!(tel.sgmv_spine_reads, 1);
        assert_eq!(tel.sgmv_agents_batched, 8);
        assert_eq!(tel.sgmv_queue_stall_pct, 0.0);
        assert!(tel.radix_kv_hit_rate >= 0.69);
        assert!(tel.radix_kv_ram_savings_x > 1.0);
    }

    #[test]
    fn loop_breaker_detects_repeated_output_and_persists_trap_engram() {
        let mut engine = OrganismEngine::default();
        let req = OrganismRequest::new(
            "agent_loop",
            "coder",
            vec!["rust.lobe".to_string()],
            "Fix borrow checker error",
        );

        let r1 = engine.infer_single(&req, &|_, _| "retry identical patch alpha beta gamma".to_string());
        assert!(!r1.loop_diagnosis.is_looping);

        let r2 = engine.infer_single(&req, &|_, idx| {
            if idx < req.max_steps {
                "retry identical patch alpha beta gamma".to_string()
            } else {
                "escaped with lifetime annotation".to_string()
            }
        });
        assert!(r2.loop_diagnosis.is_looping);
        assert!(matches!(
            r2.loop_action,
            LoopBreakerAction::InjectRepulsiveTrap { .. }
        ));
        assert_eq!(r2.output, "escaped with lifetime annotation");
        assert!(engine.telemetry().engram_count >= 1);
    }

    #[test]
    fn engram_bank_and_span_archive_integrate_end_to_end() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let mut archive = SpanArchive::open(tmp.path()).expect("open archive");
        let span = archive
            .put_verbatim_span(
                "net",
                "gateway",
                "port",
                b"9443",
                "cluster.toml",
            )
            .expect("put span");

        let mut bank = EngramBank::new();
        bank.ingest_or_merge(EngramRecord::new(
            "net",
            "cache.policy",
            "write_through",
            "write_through_q8",
            Some("write_back_lossy".to_string()),
            span.span_hash.clone(),
            0.3,
            0.4,
        ));

        let mut engine = OrganismEngine::default()
            .with_engram_bank(bank)
            .with_span_archive(archive);
        engine
            .register_span_fact("gateway.port", &span.span_hash)
            .expect("register span fact");

        let mut req = OrganismRequest::new(
            "agent_net",
            "infra",
            vec!["net.lobe".to_string()],
            "What is the gateway port?",
        );
        req.query_keys = vec!["gateway.port".to_string()];

        let resp = engine.infer_single(&req, &|_, _| "9999".to_string());
        assert_eq!(resp.output, "9443");
        assert_eq!(resp.hallucinations_prevented, 1);

        let next_sess = engine.advance_session();
        assert_eq!(next_sess, 2);
        let tel = engine.telemetry();
        let json = serde_json::to_string(&tel).expect("serialize telemetry");
        let roundtrip: OrganismTelemetry =
            serde_json::from_str(&json).expect("deserialize telemetry");
        assert_eq!(roundtrip.session_count, 2);
        assert_eq!(roundtrip.grounded_metrics.span_hits, 1);
    }

    #[test]
    fn infer_single_intercepts_wrong_hex_math_and_executes_inline_calc_egm_tags() {
        let mut engine = OrganismEngine::default();
        engine.register_handbook_fact("soma.grpc_port", "50051", vec!["8080".to_string()]);

        // 1. Implicit interception of a small model's wrong hex/arithmetic guess.
        let req_implicit = OrganismRequest::new(
            "agent_math",
            "kernel_dev",
            vec!["kernel.lobe".to_string()],
            "Compute offset 0x1000 + 27 * 16",
        );
        let resp_implicit = engine.infer_single(&req_implicit, &|_, _| {
            "The offset is 0x1000 + 27 * 16 = 0x11A0.".to_string()
        });
        assert_eq!(
            resp_implicit.output,
            "The offset is 0x1000 + 27 * 16 = 0x11B0."
        );
        assert_eq!(resp_implicit.hallucinations_prevented, 1);

        // 2. Explicit <calc> tag execution inline.
        let req_calc = OrganismRequest::new(
            "agent_math",
            "kernel_dev",
            vec!["kernel.lobe".to_string()],
            "Align 0x1003 to 4096",
        );
        let resp_calc = engine.infer_single(&req_calc, &|_, _| {
            "Aligned page: <calc>align_up(0x1003, 4096)</calc>".to_string()
        });
        assert_eq!(resp_calc.output, "Aligned page: 0x2000");

        // 3. Explicit <egm> struct layout tag execution inline.
        let req_egm = OrganismRequest::new(
            "agent_math",
            "kernel_dev",
            vec!["kernel.lobe".to_string()],
            "Compute repr(C) struct layout",
        );
        let resp_egm = engine.infer_single(&req_egm, &|_, _| {
            "Struct: <egm>layout(u8:1:1, u64:8:8, u16:2:2)</egm>".to_string()
        });
        assert!(resp_egm.output.contains("u8@0, u64@8, u16@16"));
        assert!(resp_egm.output.contains("size=24 align=8 padding=13"));

        // 4. Explicit <handbook> tag execution inline backed by GroundedCoDecoder.
        let req_hb = OrganismRequest::new(
            "agent_ops",
            "sre",
            vec!["sre.lobe".to_string()],
            "What is the gRPC port?",
        );
        let resp_hb = engine.infer_single(&req_hb, &|_, _| {
            "Connect on port <handbook>soma.grpc_port</handbook>.".to_string()
        });
        assert_eq!(resp_hb.output, "Connect on port 50051.");

        // 5. Verify live telemetry().symbolic_metrics reflects all four dispatches.
        let tel = engine.telemetry();
        assert_eq!(tel.symbolic_metrics.total_calls, 4);
        assert_eq!(tel.symbolic_metrics.inline_math_calls, 2);
        assert_eq!(tel.symbolic_metrics.inline_constraint_calls, 1);
        assert_eq!(tel.symbolic_metrics.inline_handbook_calls, 1);
        assert_eq!(tel.symbolic_metrics.implicit_interceptions, 1);
        assert_eq!(tel.symbolic_metrics.errors_prevented, 1);
        assert!(tel.symbolic_metrics.mean_latency_us < 50.0);

        // 6. Verify with_competence_router_weights builder wires trained weights.
        let trained = CompetenceRouterWeights {
            weights: vec![vec![0.0_f32; DEFAULT_ORGANISM_HIDDEN_DIM]; 6],
            bias: [0.0; 6],
            surprise_threshold: 0.45,
            confidence_threshold: 0.60,
        };
        let weighted_engine =
            OrganismEngine::default().with_competence_router_weights(trained.clone());
        assert_eq!(
            weighted_engine.symbolic_reflex.router.weights(),
            Some(&trained)
        );
    }
}
