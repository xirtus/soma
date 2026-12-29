// SPDX-License-Identifier: Apache-2.0
//! Zero-Hallucination Grounded Co-Decoder (`GroundedCoDecoder`).
//!
//! Pure-Rust, zero-Python-dependency decode-time grounding engine that intercepts
//! factual entity/symbol/register/API spans and enforces verifiable truth from
//! Soma's three-tier memory hierarchy:
//! 1. `.handbook` hard constraints ($E_{\text{hard}} = \infty$, `-inf` logit barrier).
//! 2. [`SpanArchive`] BLAKE3-verified verbatim disk spans (exact ports, hashes,
//!    file paths, and symbol definitions that are never smeared).
//! 3. `16 KB` Holographic EGM [`EngramBank`] dual-key recall with contrastive
//!    repulsive-trap rejection via [`BlockSparseHrrPacker`].
//!
//! When a factual span is ungrounded and exhibits high Logit-Lens epistemic
//! surprise or low confidence margin, [`EpistemicAbstentionPolicy`] refuses to
//! confabulate and emits a deterministic [`GroundingDecision::AbstainAndQuery`]
//! (`<query>...</query>`) lookup instead.

use std::collections::BTreeMap;

use anyhow::{anyhow, Context, Result};
use serde::{Deserialize, Serialize};

use crate::clamp::HandbookClamper;
use crate::engram::{
    BlockSparseHrrPacker, EngramBank, EngramLifecycle, EngramRecord, ENGRAM_DIM,
};
use crate::fsm_clamp::HandbookFsm;
use crate::span_archive::{SpanArchive, SpanRecord};

/// Provenance of a verified ground-truth fact used by [`GroundedCoDecoder`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum GroundingSource {
    /// Hard `.handbook` rule ($E_{\text{hard}} = \infty$).
    Handbook { handbook_hash: String },
    /// `16 KB` Holographic EGM engram recall with confidence and trap avoidance.
    Engram {
        engram_id: String,
        domain: String,
        confidence: f32,
    },
    /// BLAKE3-verified verbatim span stored in [`SpanArchive`].
    SpanArchive {
        span_hash: String,
        source_origin: String,
    },
}

/// A verified ground-truth fact bound to a lookup key, canonical value,
/// provenance, and optional repulsive trap distractors.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GroundingFact {
    pub key: String,
    pub value: String,
    pub source: GroundingSource,
    pub confidence: f32,
    pub rejected_traps: Vec<String>,
    /// When `true`, contradicting tokens receive a hard `f32::NEG_INFINITY`
    /// barrier ($E_{\text{hard}} = \infty$).
    pub hard_clamp: bool,
}

impl GroundingFact {
    /// Construct a hard-clamped `.handbook` fact ($E_{\text{hard}} = \infty$).
    pub fn from_handbook(
        key: impl Into<String>,
        value: impl Into<String>,
        handbook_hash: impl Into<String>,
        rejected_traps: Vec<String>,
    ) -> Self {
        Self {
            key: key.into(),
            value: value.into(),
            source: GroundingSource::Handbook {
                handbook_hash: handbook_hash.into(),
            },
            confidence: 1.0,
            rejected_traps,
            hard_clamp: true,
        }
    }

    /// Construct a `16 KB` EGM engram fact with bounded confidence and optional
    /// repulsive trap rejection.
    pub fn from_engram(record: &EngramRecord, confidence: f32) -> Self {
        let mut rejected_traps = Vec::new();
        if let Some(trap) = &record.rejected_trap {
            if !trap.trim().is_empty() && trap != &record.winning_action {
                rejected_traps.push(trap.clone());
            }
        }
        Self {
            key: record.cue_key.clone(),
            value: record.winning_action.clone(),
            source: GroundingSource::Engram {
                engram_id: record.engram_id.clone(),
                domain: record.domain.clone(),
                confidence: clamp_unit(confidence),
            },
            confidence: clamp_unit(confidence),
            rejected_traps,
            hard_clamp: false,
        }
    }

    /// Construct a BLAKE3-verified verbatim [`SpanArchive`] fact ($E_{\text{hard}} = \infty$).
    pub fn from_span(
        key: impl Into<String>,
        verbatim_value: impl Into<String>,
        span_hash: impl Into<String>,
        source_origin: impl Into<String>,
    ) -> Self {
        Self {
            key: key.into(),
            value: verbatim_value.into(),
            source: GroundingSource::SpanArchive {
                span_hash: span_hash.into(),
                source_origin: source_origin.into(),
            },
            confidence: 1.0,
            rejected_traps: Vec::new(),
            hard_clamp: true,
        }
    }

    /// Returns `true` if `candidate` matches any repulsive trap recorded on this fact.
    pub fn is_repulsive_trap(&self, candidate: &str) -> bool {
        let cand = candidate.trim();
        if cand.is_empty() {
            return false;
        }
        self.rejected_traps
            .iter()
            .any(|trap| trap.trim().eq_ignore_ascii_case(cand))
    }
}

/// Decode-time grounding decision produced by [`EpistemicAbstentionPolicy`] and
/// [`GroundedCoDecoder`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "decision", rename_all = "snake_case")]
pub enum GroundingDecision {
    /// Output is allowed and epistemically grounded.
    EmitGrounded,
    /// Override/clamp logits or span to exact `.handbook` or `SpanArchive` truth.
    ForceClamp(String),
    /// Inject recalled `16 KB` EGM engram action/fact while rejecting repulsive traps.
    InjectEngram(String),
    /// Refuse to confabulate on an ungrounded high-surprise span; emit a
    /// deterministic `<query>...</query>` lookup.
    AbstainAndQuery { query: String, reason: String },
}

impl GroundingDecision {
    /// Returns `true` when the decoder abstained rather than confabulating.
    #[inline]
    pub fn is_abstain(&self) -> bool {
        matches!(self, Self::AbstainAndQuery { .. })
    }

    /// Format a deterministic `<query>...</query>` tag if this is an abstention.
    pub fn as_query_tag(&self) -> Option<String> {
        match self {
            Self::AbstainAndQuery { query, .. } => Some(format!("<query>{query}</query>")),
            _ => None,
        }
    }

    /// Return the authoritative replacement string when clamped or injected.
    pub fn resolved_text(&self) -> Option<&str> {
        match self {
            Self::ForceClamp(v) | Self::InjectEngram(v) => Some(v.as_str()),
            _ => None,
        }
    }
}

/// Policy governing decode-time hard clamping, EGM engram injection, and
/// epistemic abstention based on `(logit_lens_surprise, top1_prob, margin, is_factual_span)`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct EpistemicAbstentionPolicy {
    /// Logit-Lens JSD surprise threshold above which ungrounded factual spans abstain.
    pub surprise_abstain_threshold: f32,
    /// Minimum softmax `top1_prob` required to emit an ungrounded factual span.
    pub min_top1_prob_for_ungrounded: f32,
    /// Minimum `top1 - top2` probability margin required for an ungrounded factual span.
    pub min_margin_for_ungrounded: f32,
    /// Minimum EGM engram confidence required to inject rather than abstain.
    pub engram_confidence_threshold: f32,
    /// Additive logit boost applied to verified EGM engram continuations.
    pub engram_boost_strength: f32,
    /// Additive logit boost applied to `.handbook` / `SpanArchive` clamped tokens.
    pub clamp_boost_strength: f32,
}

impl Default for EpistemicAbstentionPolicy {
    fn default() -> Self {
        Self {
            surprise_abstain_threshold: 0.45,
            min_top1_prob_for_ungrounded: 0.65,
            min_margin_for_ungrounded: 0.25,
            engram_confidence_threshold: 0.55,
            engram_boost_strength: 8.0,
            clamp_boost_strength: 12.0,
        }
    }
}

impl EpistemicAbstentionPolicy {
    /// Create a policy with default calibrated thresholds.
    pub fn new() -> Self {
        Self::default()
    }

    /// Evaluate `(logit_lens_surprise, top1_prob, margin, is_factual_span)` with an
    /// optional verified [`GroundingFact`] to produce a [`GroundingDecision`].
    pub fn evaluate(
        &self,
        logit_lens_surprise: f32,
        top1_prob: f32,
        margin: f32,
        is_factual_span: bool,
        matched_fact: Option<&GroundingFact>,
        query_hint: &str,
    ) -> GroundingDecision {
        let surprise = sanitize_surprise(logit_lens_surprise);
        let p1 = clamp_unit(top1_prob);
        let m = clamp_unit(margin);

        if let Some(fact) = matched_fact {
            match &fact.source {
                GroundingSource::Handbook { .. } | GroundingSource::SpanArchive { .. } => {
                    return GroundingDecision::ForceClamp(fact.value.clone());
                }
                GroundingSource::Engram { .. } => {
                    if fact.confidence >= self.engram_confidence_threshold {
                        return GroundingDecision::InjectEngram(fact.value.clone());
                    }
                    if is_factual_span && surprise >= self.surprise_abstain_threshold {
                        let query = canonical_query(query_hint, &fact.key);
                        return GroundingDecision::AbstainAndQuery {
                            query,
                            reason: format!(
                                "engram confidence {:.3} below threshold {:.3} under surprise {:.3}",
                                fact.confidence, self.engram_confidence_threshold, surprise
                            ),
                        };
                    }
                }
            }
        }

        self.evaluate_ungrounded(surprise, p1, m, is_factual_span, query_hint)
    }

    /// Evaluate `(logit_lens_surprise, top1_prob, margin, is_factual_span)` when no
    /// local ground-truth fact matched.
    pub fn evaluate_ungrounded(
        &self,
        logit_lens_surprise: f32,
        top1_prob: f32,
        margin: f32,
        is_factual_span: bool,
        query_hint: &str,
    ) -> GroundingDecision {
        let surprise = sanitize_surprise(logit_lens_surprise);
        let p1 = clamp_unit(top1_prob);
        let m = clamp_unit(margin);

        if is_factual_span {
            if surprise >= self.surprise_abstain_threshold {
                let query = canonical_query(query_hint, "factual_lookup");
                return GroundingDecision::AbstainAndQuery {
                    query,
                    reason: format!(
                        "ungrounded factual span with high Logit-Lens surprise ({surprise:.3} >= {:.3})",
                        self.surprise_abstain_threshold
                    ),
                };
            }
            if p1 < self.min_top1_prob_for_ungrounded || m < self.min_margin_for_ungrounded {
                let query = canonical_query(query_hint, "factual_lookup");
                return GroundingDecision::AbstainAndQuery {
                    query,
                    reason: format!(
                        "ungrounded factual span with low confidence (top1_prob={p1:.3}, margin={m:.3})"
                    ),
                };
            }
        } else if surprise >= 0.90 && p1 < 0.25 {
            let query = canonical_query(query_hint, "epistemic_lookup");
            return GroundingDecision::AbstainAndQuery {
                query,
                reason: format!(
                    "extreme epistemic surprise ({surprise:.3}) and collapsed top1_prob ({p1:.3})"
                ),
            };
        }

        GroundingDecision::EmitGrounded
    }
}

/// Telemetry emitted by [`GroundedCoDecoder`] for `soma-gauntlet` and
/// `OrganismEngine` observability.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct GroundedMetrics {
    pub total_steps: u64,
    pub total_spans: u64,
    pub hallucinations_prevented: u64,
    pub handbook_clamps: u64,
    pub engram_hits: u64,
    pub span_hits: u64,
    pub abstentions: u64,
    pub grounded_emissions: u64,
    pub traps_rejected: u64,
    pub raw_contradictions_intercepted: u64,
    pub post_grounding_contradictions: u64,
    pub span_integrity_failures: u64,
    /// Post-grounding contradiction rate across verified factual checks (`0.0` = zero contradictions).
    pub contradiction_rate: f32,
}

impl GroundedMetrics {
    fn recompute_contradiction_rate(&mut self) {
        let verified_total = self
            .handbook_clamps
            .saturating_add(self.span_hits)
            .saturating_add(self.engram_hits);
        if verified_total == 0 {
            self.contradiction_rate = 0.0;
        } else {
            self.contradiction_rate =
                (self.post_grounding_contradictions as f32) / (verified_total as f32);
        }
    }
}

/// Result of span-level grounding & automatic factual correction/abstention
/// returned by [`GroundedCoDecoder::verify_and_ground_span`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GroundedSpanResult {
    pub query_key: String,
    pub proposed_text: String,
    pub grounded_text: String,
    pub decision: GroundingDecision,
    pub source: Option<GroundingSource>,
    pub was_corrected: bool,
    pub hallucination_prevented: bool,
    pub trap_rejected: bool,
    pub logit_lens_surprise: f32,
}

/// Zero-Hallucination Grounded Co-Decoder composing `.handbook` clamping,
/// optional [`HandbookFsm`], `16 KB` Holographic EGM [`EngramBank`],
/// BLAKE3 [`SpanArchive`], and [`EpistemicAbstentionPolicy`].
#[derive(Debug, Clone)]
pub struct GroundedCoDecoder {
    pub clamper: HandbookClamper,
    pub fsm: Option<HandbookFsm>,
    pub engram_bank: Option<EngramBank>,
    packed_engrams: Option<[f32; ENGRAM_DIM]>,
    pub span_archive: Option<SpanArchive>,
    pub policy: EpistemicAbstentionPolicy,
    facts: BTreeMap<String, GroundingFact>,
    span_key_index: BTreeMap<String, String>,
    metrics: GroundedMetrics,
}

impl GroundedCoDecoder {
    /// Construct a new [`GroundedCoDecoder`] wrapping a [`HandbookClamper`] and
    /// [`EpistemicAbstentionPolicy`].
    pub fn new(clamper: HandbookClamper, policy: EpistemicAbstentionPolicy) -> Self {
        Self {
            clamper,
            fsm: None,
            engram_bank: None,
            packed_engrams: None,
            span_archive: None,
            policy,
            facts: BTreeMap::new(),
            span_key_index: BTreeMap::new(),
            metrics: GroundedMetrics::default(),
        }
    }

    /// Attach a compiled [`HandbookFsm`] for prefix-triggered token-ID masking.
    pub fn with_fsm(mut self, fsm: HandbookFsm) -> Self {
        self.fsm = Some(fsm);
        self
    }

    /// Attach an [`EngramBank`] and pre-pack its `16 KB` (`4096 × f32`) HRR
    /// contrastive tensor for fast dual-key scoring and trap rejection.
    pub fn with_engram_bank(mut self, bank: EngramBank) -> Self {
        self.attach_engram_bank(bank);
        self
    }

    /// Attach a BLAKE3-verified [`SpanArchive`] for exact verbatim disk spans.
    pub fn with_span_archive(mut self, archive: SpanArchive) -> Self {
        self.span_archive = Some(archive);
        self
    }

    /// Replace the attached [`EngramBank`] and refresh the packed `16 KB` HRR bank.
    pub fn attach_engram_bank(&mut self, bank: EngramBank) {
        let packer = BlockSparseHrrPacker::default();
        let packed = packer.pack_with_cleanup(bank.records());
        self.engram_bank = Some(bank);
        self.packed_engrams = Some(packed);
    }

    /// Replace the attached [`SpanArchive`].
    pub fn attach_span_archive(&mut self, archive: SpanArchive) {
        self.span_archive = Some(archive);
    }

    /// Register a hard-clamped `.handbook` ground-truth fact ($E_{\text{hard}} = \infty$).
    pub fn register_handbook_fact(
        &mut self,
        key: impl Into<String>,
        value: impl Into<String>,
        rejected_traps: Vec<String>,
    ) {
        let key_str = key.into();
        let fact = GroundingFact::from_handbook(
            key_str.clone(),
            value,
            self.clamper.handbook_hash.clone(),
            rejected_traps,
        );
        self.facts.insert(key_str, fact);
    }

    /// Register an arbitrary [`GroundingFact`] directly into the fact table.
    pub fn register_fact(&mut self, fact: GroundingFact) {
        self.facts.insert(fact.key.clone(), fact);
    }

    /// Bind a lookup `key` to a `span_hash` in the attached [`SpanArchive`],
    /// verifying BLAKE3 integrity immediately and indexing it for decode-time
    /// re-verification.
    pub fn register_span_fact(
        &mut self,
        key: impl Into<String>,
        span_hash: impl Into<String>,
    ) -> Result<GroundingFact> {
        let archive = self
            .span_archive
            .as_ref()
            .ok_or_else(|| anyhow!("cannot register span fact without an attached SpanArchive"))?;
        let key_str = key.into();
        let span_hash_str = span_hash.into();
        let verbatim = archive
            .get_verbatim_text(&span_hash_str)
            .with_context(|| format!("failed to verify verbatim span for key '{key_str}'"))?;
        let source_origin = archive
            .get_record(&span_hash_str)
            .map(|r| r.source_origin.clone())
            .unwrap_or_else(|| "span_archive".to_string());
        self.span_key_index
            .insert(key_str.clone(), span_hash_str.clone());
        Ok(GroundingFact::from_span(
            key_str,
            verbatim,
            span_hash_str,
            source_origin,
        ))
    }

    /// Convenience helper to index a [`SpanRecord`] under `"{entity}.{attribute}"`.
    pub fn register_span_record(&mut self, record: &SpanRecord) -> Result<GroundingFact> {
        let key = format!("{}.{}", record.entity, record.attribute);
        self.register_span_fact(key, record.span_hash.clone())
    }

    /// Return a snapshot of cumulative grounding telemetry.
    #[inline]
    pub fn metrics(&self) -> &GroundedMetrics {
        &self.metrics
    }

    /// Reset cumulative telemetry counters to zero.
    pub fn reset_metrics(&mut self) {
        self.metrics = GroundedMetrics::default();
    }

    /// Apply decode-time grounding directly to a mutable logit vector.
    ///
    /// 1. Applies `.handbook` `HandbookClamper` and optional `HandbookFsm` masks.
    /// 2. Computes pre-grounding `(top1_idx, top1_prob, margin)` from softmax.
    /// 3. Resolves verified truth across `.handbook`, BLAKE3 [`SpanArchive`], and
    ///    `16 KB` EGM [`EngramBank`].
    /// 4. Applies hard `-inf` barriers on contradicting tokens, boosts verified
    ///    continuations, rejects repulsive traps, or triggers `AbstainAndQuery`.
    pub fn step_logits(
        &mut self,
        context: &str,
        logits: &mut [f32],
        vocab: &[String],
        logit_lens_surprise: f32,
    ) -> GroundingDecision {
        self.metrics.total_steps = self.metrics.total_steps.saturating_add(1);

        // Step 1: Apply static `.handbook` clamper and optional prefix FSM.
        self.clamper.apply_logits(logits);
        if let Some(fsm) = &mut self.fsm {
            let _ = fsm.apply_fsm_mask(logits);
        }

        // Step 2: Inspect pre-grounding distribution.
        let (raw_top1_idx, top1_prob, margin) = softmax_top1_and_margin(logits);

        // Step 3: Resolve any verified fact matching the active context.
        let (matched_fact, query_hint, span_tampered) = self.resolve_from_context(context);
        if span_tampered {
            self.metrics.span_integrity_failures =
                self.metrics.span_integrity_failures.saturating_add(1);
            if self.suppress_for_abstention(logits, vocab) {
                self.metrics.abstentions = self.metrics.abstentions.saturating_add(1);
                self.metrics.hallucinations_prevented =
                    self.metrics.hallucinations_prevented.saturating_add(1);
            }
            self.metrics.recompute_contradiction_rate();
            return GroundingDecision::AbstainAndQuery {
                query: canonical_query(&query_hint, "span_reverify"),
                reason: "SpanArchive BLAKE3 integrity verification failed; failing closed"
                    .to_string(),
            };
        }

        let is_factual = matched_fact.is_some() || is_factual_context(context);

        // Step 4: Evaluate epistemic policy.
        let decision = self.policy.evaluate(
            logit_lens_surprise,
            top1_prob,
            margin,
            is_factual,
            matched_fact.as_ref(),
            &query_hint,
        );

        // Step 5: Enforce decision on `logits` and update telemetry.
        match &decision {
            GroundingDecision::ForceClamp(truth) => {
                let matching_indices = find_matching_vocab_indices(vocab, logits.len(), truth);
                if !matching_indices.is_empty() {
                    let is_span = matches!(
                        matched_fact.as_ref().map(|f| &f.source),
                        Some(GroundingSource::SpanArchive { .. })
                    );
                    if is_span {
                        self.metrics.span_hits = self.metrics.span_hits.saturating_add(1);
                    } else {
                        self.metrics.handbook_clamps =
                            self.metrics.handbook_clamps.saturating_add(1);
                    }
                    let raw_was_valid = raw_top1_idx
                        .is_some_and(|idx| matching_indices.binary_search(&idx).is_ok());
                    if !raw_was_valid {
                        self.metrics.hallucinations_prevented =
                            self.metrics.hallucinations_prevented.saturating_add(1);
                        self.metrics.raw_contradictions_intercepted =
                            self.metrics.raw_contradictions_intercepted.saturating_add(1);
                    }

                    // Hard E_hard = +inf barrier: every contradicting token gets -inf.
                    let n = logits.len().min(vocab.len());
                    for (idx, slot) in logits.iter_mut().take(n).enumerate() {
                        if matching_indices.binary_search(&idx).is_err() {
                            *slot = f32::NEG_INFINITY;
                        }
                    }

                    // Boost verified matching tokens (respecting static forbidden IDs).
                    for &idx in &matching_indices {
                        if !self.clamper.is_forbidden(idx as u32) {
                            if !logits[idx].is_finite() {
                                logits[idx] = 0.0;
                            }
                            logits[idx] += self.policy.clamp_boost_strength;
                        }
                    }
                }
            }
            GroundingDecision::InjectEngram(action) => {
                let mut trap_hit_by_raw = false;
                if let Some(fact) = &matched_fact {
                    for trap in &fact.rejected_traps {
                        let trap_indices = find_matching_vocab_indices(vocab, logits.len(), trap);
                        if !trap_indices.is_empty() {
                            if raw_top1_idx
                                .is_some_and(|idx| trap_indices.binary_search(&idx).is_ok())
                            {
                                trap_hit_by_raw = true;
                            }
                            for &idx in &trap_indices {
                                logits[idx] = f32::NEG_INFINITY;
                            }
                        }
                    }
                }
                if trap_hit_by_raw {
                    self.metrics.traps_rejected = self.metrics.traps_rejected.saturating_add(1);
                }

                let action_indices = find_matching_vocab_indices(vocab, logits.len(), action);
                if !action_indices.is_empty() {
                    self.metrics.engram_hits = self.metrics.engram_hits.saturating_add(1);
                    let raw_was_valid = raw_top1_idx
                        .is_some_and(|idx| action_indices.binary_search(&idx).is_ok());
                    if !raw_was_valid {
                        self.metrics.hallucinations_prevented =
                            self.metrics.hallucinations_prevented.saturating_add(1);
                        self.metrics.raw_contradictions_intercepted =
                            self.metrics.raw_contradictions_intercepted.saturating_add(1);
                    }

                    let max_finite = logits
                        .iter()
                        .copied()
                        .filter(|v| v.is_finite())
                        .fold(0.0_f32, f32::max);
                    for &idx in &action_indices {
                        if !self.clamper.is_forbidden(idx as u32) {
                            let base = if logits[idx].is_finite() {
                                logits[idx].max(max_finite)
                            } else {
                                max_finite
                            };
                            logits[idx] = base + self.policy.engram_boost_strength;
                        }
                    }
                }
            }
            GroundingDecision::AbstainAndQuery { .. } => {
                if self.suppress_for_abstention(logits, vocab) {
                    self.metrics.abstentions = self.metrics.abstentions.saturating_add(1);
                    self.metrics.hallucinations_prevented =
                        self.metrics.hallucinations_prevented.saturating_add(1);
                }
            }
            GroundingDecision::EmitGrounded => {
                self.metrics.grounded_emissions =
                    self.metrics.grounded_emissions.saturating_add(1);
            }
        }

        self.metrics.recompute_contradiction_rate();
        decision
    }

    /// Span-level grounding, automatic factual correction, repulsive-trap
    /// rejection, and epistemic abstention with full telemetry.
    pub fn verify_and_ground_span(
        &mut self,
        query_key: &str,
        proposed_text: &str,
        logit_lens_surprise: f32,
    ) -> GroundedSpanResult {
        self.metrics.total_spans = self.metrics.total_spans.saturating_add(1);
        let surprise = sanitize_surprise(logit_lens_surprise);

        let (matched_fact, span_tampered) = self.resolve_by_key(query_key);
        if span_tampered {
            self.metrics.span_integrity_failures =
                self.metrics.span_integrity_failures.saturating_add(1);
            self.metrics.abstentions = self.metrics.abstentions.saturating_add(1);
            self.metrics.hallucinations_prevented =
                self.metrics.hallucinations_prevented.saturating_add(1);
            self.metrics.recompute_contradiction_rate();
            let q = canonical_query(query_key, "span_reverify");
            let decision = GroundingDecision::AbstainAndQuery {
                query: q.clone(),
                reason: "SpanArchive BLAKE3 integrity verification failed; failing closed"
                    .to_string(),
            };
            return GroundedSpanResult {
                query_key: query_key.to_string(),
                proposed_text: proposed_text.to_string(),
                grounded_text: format!("<query>{q}</query>"),
                decision,
                source: None,
                was_corrected: true,
                hallucination_prevented: true,
                trap_rejected: false,
                logit_lens_surprise: surprise,
            };
        }

        if let Some(fact) = matched_fact {
            let exact_match = proposed_text.trim() == fact.value.trim();
            let trap_hit = fact.is_repulsive_trap(proposed_text);

            match &fact.source {
                GroundingSource::Handbook { .. } | GroundingSource::SpanArchive { .. } => {
                    let is_span = matches!(fact.source, GroundingSource::SpanArchive { .. });
                    if is_span {
                        self.metrics.span_hits = self.metrics.span_hits.saturating_add(1);
                    } else {
                        self.metrics.handbook_clamps =
                            self.metrics.handbook_clamps.saturating_add(1);
                    }

                    if trap_hit {
                        self.metrics.traps_rejected = self.metrics.traps_rejected.saturating_add(1);
                    }

                    if exact_match {
                        self.metrics.grounded_emissions =
                            self.metrics.grounded_emissions.saturating_add(1);
                        self.metrics.recompute_contradiction_rate();
                        return GroundedSpanResult {
                            query_key: query_key.to_string(),
                            proposed_text: proposed_text.to_string(),
                            grounded_text: fact.value.clone(),
                            decision: GroundingDecision::EmitGrounded,
                            source: Some(fact.source),
                            was_corrected: false,
                            hallucination_prevented: false,
                            trap_rejected: false,
                            logit_lens_surprise: surprise,
                        };
                    }

                    self.metrics.hallucinations_prevented =
                        self.metrics.hallucinations_prevented.saturating_add(1);
                    self.metrics.raw_contradictions_intercepted =
                        self.metrics.raw_contradictions_intercepted.saturating_add(1);
                    self.metrics.recompute_contradiction_rate();

                    return GroundedSpanResult {
                        query_key: query_key.to_string(),
                        proposed_text: proposed_text.to_string(),
                        grounded_text: fact.value.clone(),
                        decision: GroundingDecision::ForceClamp(fact.value),
                        source: Some(fact.source),
                        was_corrected: true,
                        hallucination_prevented: true,
                        trap_rejected: trap_hit,
                        logit_lens_surprise: surprise,
                    };
                }
                GroundingSource::Engram { .. } => {
                    if trap_hit {
                        self.metrics.traps_rejected = self.metrics.traps_rejected.saturating_add(1);
                    }
                    if exact_match && !trap_hit {
                        self.metrics.engram_hits = self.metrics.engram_hits.saturating_add(1);
                        self.metrics.grounded_emissions =
                            self.metrics.grounded_emissions.saturating_add(1);
                        self.metrics.recompute_contradiction_rate();
                        return GroundedSpanResult {
                            query_key: query_key.to_string(),
                            proposed_text: proposed_text.to_string(),
                            grounded_text: fact.value.clone(),
                            decision: GroundingDecision::EmitGrounded,
                            source: Some(fact.source),
                            was_corrected: false,
                            hallucination_prevented: false,
                            trap_rejected: false,
                            logit_lens_surprise: surprise,
                        };
                    }

                    if fact.confidence >= self.policy.engram_confidence_threshold {
                        self.metrics.engram_hits = self.metrics.engram_hits.saturating_add(1);
                        self.metrics.hallucinations_prevented =
                            self.metrics.hallucinations_prevented.saturating_add(1);
                        self.metrics.raw_contradictions_intercepted =
                            self.metrics.raw_contradictions_intercepted.saturating_add(1);
                        self.metrics.recompute_contradiction_rate();
                        return GroundedSpanResult {
                            query_key: query_key.to_string(),
                            proposed_text: proposed_text.to_string(),
                            grounded_text: fact.value.clone(),
                            decision: GroundingDecision::InjectEngram(fact.value),
                            source: Some(fact.source),
                            was_corrected: true,
                            hallucination_prevented: true,
                            trap_rejected: trap_hit,
                            logit_lens_surprise: surprise,
                        };
                    }

                    // Low-confidence engram under high surprise -> abstain.
                    self.metrics.abstentions = self.metrics.abstentions.saturating_add(1);
                    self.metrics.hallucinations_prevented =
                        self.metrics.hallucinations_prevented.saturating_add(1);
                    self.metrics.recompute_contradiction_rate();
                    let q = canonical_query(query_key, &fact.key);
                    let decision = GroundingDecision::AbstainAndQuery {
                        query: q.clone(),
                        reason: format!(
                            "engram confidence {:.3} below threshold {:.3}; abstaining",
                            fact.confidence, self.policy.engram_confidence_threshold
                        ),
                    };
                    return GroundedSpanResult {
                        query_key: query_key.to_string(),
                        proposed_text: proposed_text.to_string(),
                        grounded_text: format!("<query>{q}</query>"),
                        decision,
                        source: Some(fact.source),
                        was_corrected: true,
                        hallucination_prevented: true,
                        trap_rejected: trap_hit,
                        logit_lens_surprise: surprise,
                    };
                }
            }
        }

        // Ungrounded span: abstain when Logit-Lens surprise exceeds threshold.
        if surprise >= self.policy.surprise_abstain_threshold {
            self.metrics.abstentions = self.metrics.abstentions.saturating_add(1);
            self.metrics.hallucinations_prevented =
                self.metrics.hallucinations_prevented.saturating_add(1);
            self.metrics.recompute_contradiction_rate();
            let q = canonical_query(query_key, "factual_lookup");
            let decision = GroundingDecision::AbstainAndQuery {
                query: q.clone(),
                reason: format!(
                    "ungrounded factual query '{query_key}' with high Logit-Lens surprise ({surprise:.3} >= {:.3})",
                    self.policy.surprise_abstain_threshold
                ),
            };
            return GroundedSpanResult {
                query_key: query_key.to_string(),
                proposed_text: proposed_text.to_string(),
                grounded_text: format!("<query>{q}</query>"),
                decision,
                source: None,
                was_corrected: true,
                hallucination_prevented: true,
                trap_rejected: false,
                logit_lens_surprise: surprise,
            };
        }

        self.metrics.grounded_emissions = self.metrics.grounded_emissions.saturating_add(1);
        self.metrics.recompute_contradiction_rate();
        GroundedSpanResult {
            query_key: query_key.to_string(),
            proposed_text: proposed_text.to_string(),
            grounded_text: proposed_text.to_string(),
            decision: GroundingDecision::EmitGrounded,
            source: None,
            was_corrected: false,
            hallucination_prevented: false,
            trap_rejected: false,
            logit_lens_surprise: surprise,
        }
    }

    /// Resolve a verified [`GroundingFact`] by explicit key in strict priority
    /// order: `.handbook` -> BLAKE3 [`SpanArchive`] -> `16 KB` EGM [`EngramBank`].
    ///
    /// Returns `(Option<GroundingFact>, span_integrity_failed)`.
    fn resolve_by_key(&self, query_key: &str) -> (Option<GroundingFact>, bool) {
        let trimmed = query_key.trim();
        if trimmed.is_empty() {
            return (None, false);
        }

        // Priority 1: `.handbook` / directly registered facts.
        if let Some(fact) = self.facts.get(trimmed) {
            return (Some(fact.clone()), false);
        }
        if let Some((_, fact)) = self
            .facts
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(trimmed))
        {
            return (Some(fact.clone()), false);
        }

        // Priority 2: BLAKE3-verified verbatim `SpanArchive` lookup (re-verified on read).
        if let Some(span_hash) = self.lookup_span_hash(trimmed) {
            if let Some(archive) = &self.span_archive {
                match archive.get_verbatim_text(span_hash) {
                    Ok(verbatim) => {
                        let source_origin = archive
                            .get_record(span_hash)
                            .map(|r| r.source_origin.clone())
                            .unwrap_or_else(|| "span_archive".to_string());
                        return (
                            Some(GroundingFact::from_span(
                                trimmed,
                                verbatim,
                                span_hash,
                                source_origin,
                            )),
                            false,
                        );
                    }
                    Err(_) => {
                        // Fail closed on BLAKE3 corruption/tampering.
                        return (None, true);
                    }
                }
            }
        }

        // Priority 3: `16 KB` Holographic EGM `EngramBank` recall.
        if let Some(fact) = self.recall_engram_fact(trimmed) {
            return (Some(fact), false);
        }

        (None, false)
    }

    /// Resolve the best matching fact from a live decode `context` string.
    fn resolve_from_context(&self, context: &str) -> (Option<GroundingFact>, String, bool) {
        let trimmed = context.trim();
        if trimmed.is_empty() {
            return (None, String::new(), false);
        }

        // Direct exact-key check first.
        let (direct, tampered) = self.resolve_by_key(trimmed);
        if tampered || direct.is_some() {
            return (direct, trimmed.to_string(), tampered);
        }

        // Priority 1: Longest `.handbook` key matched closest to the end of `context`.
        if let Some(best_key) = find_best_key_in_context(context, self.facts.keys().map(|s| s.as_str()))
        {
            let fact = self.facts.get(&best_key).cloned();
            return (fact, best_key, false);
        }

        // Priority 2: Longest `SpanArchive` indexed key matched in `context`.
        if let Some(best_key) =
            find_best_key_in_context(context, self.span_key_index.keys().map(|s| s.as_str()))
        {
            let (fact, tampered) = self.resolve_by_key(&best_key);
            return (fact, best_key, tampered);
        }

        // Priority 3: Longest non-archived `EngramBank` cue_key matched in `context`.
        if let Some(bank) = &self.engram_bank {
            let cue_keys = bank
                .records()
                .iter()
                .filter(|r| r.lifecycle != EngramLifecycle::Archived)
                .map(|r| r.cue_key.as_str());
            if let Some(best_key) = find_best_key_in_context(context, cue_keys) {
                let fact = self.recall_engram_fact(&best_key);
                return (fact, best_key, false);
            }
        }

        // No local fact matched: extract a clean query hint from the tail of `context`.
        (None, extract_query_hint(context), false)
    }

    fn lookup_span_hash(&self, key: &str) -> Option<&str> {
        if let Some(h) = self.span_key_index.get(key) {
            return Some(h.as_str());
        }
        self.span_key_index
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(key))
            .map(|(_, h)| h.as_str())
    }

    /// Recall the strongest non-archived engram matching `query_key` and score it
    /// against the packed `16 KB` HRR tensor for dual-key confidence & trap separation.
    fn recall_engram_fact(&self, query_key: &str) -> Option<GroundingFact> {
        let bank = self.engram_bank.as_ref()?;
        let mut best: Option<(&EngramRecord, f32)> = None;

        for rec in bank.records() {
            if rec.lifecycle == EngramLifecycle::Archived {
                continue;
            }
            let key_matches = rec.cue_key.eq_ignore_ascii_case(query_key)
                || rec.invariant.eq_ignore_ascii_case(query_key)
                || format!("{}.{}", rec.domain, rec.cue_key).eq_ignore_ascii_case(query_key);
            if !key_matches {
                continue;
            }

            let confidence = self.score_engram_confidence(rec);
            match best {
                None => best = Some((rec, confidence)),
                Some((_, best_conf)) if confidence > best_conf => best = Some((rec, confidence)),
                _ => {}
            }
        }

        best.map(|(rec, conf)| GroundingFact::from_engram(rec, conf))
    }

    fn score_engram_confidence(&self, rec: &EngramRecord) -> f32 {
        let lifecycle_base = match rec.lifecycle {
            EngramLifecycle::Crystallized => 0.95_f32,
            EngramLifecycle::Active => 0.80_f32,
            EngramLifecycle::Labile => 0.65_f32,
            EngramLifecycle::Archived => 0.0_f32,
        };
        let surprise_penalty = 0.20 * clamp_unit(rec.surprise);
        let mut conf = (lifecycle_base - surprise_penalty).clamp(0.0, 1.0);

        if let Some(packed) = &self.packed_engrams {
            let win_score = BlockSparseHrrPacker::score_candidate(
                packed,
                &rec.cue_key,
                &rec.invariant,
                &rec.winning_action,
            );
            let trap_score = rec
                .rejected_trap
                .as_deref()
                .map(|trap| {
                    BlockSparseHrrPacker::score_candidate(
                        packed,
                        &rec.cue_key,
                        &rec.invariant,
                        trap,
                    )
                })
                .unwrap_or(0.0);

            // Contrastive HRR separation confirms the winning action dominates the trap.
            if win_score > trap_score && win_score > 0.0 {
                let hrr_bonus = ((win_score - trap_score) * 0.15).clamp(0.0, 0.15);
                conf = (conf + hrr_bonus).clamp(0.0, 1.0);
            } else if win_score <= trap_score {
                conf *= 0.5;
            }
        }

        conf
    }

    fn suppress_for_abstention(&self, logits: &mut [f32], vocab: &[String]) -> bool {
        let n = logits.len().min(vocab.len());
        let query_tokens: Vec<usize> = vocab
            .iter()
            .take(n)
            .enumerate()
            .filter_map(|(idx, tok)| {
                let t = tok.trim();
                if t.starts_with("<query>") || t.eq_ignore_ascii_case("<abstain>") {
                    Some(idx)
                } else {
                    None
                }
            })
            .collect();

        if !query_tokens.is_empty() {
            let mut modified = false;
            for (idx, slot) in logits.iter_mut().take(n).enumerate() {
                if query_tokens.binary_search(&idx).is_err() {
                    if *slot != f32::NEG_INFINITY {
                        *slot = f32::NEG_INFINITY;
                        modified = true;
                    }
                } else if !self.clamper.is_forbidden(idx as u32) {
                    *slot = self.policy.clamp_boost_strength;
                    modified = true;
                }
            }
            return modified;
        }

        // Fallback when the vocabulary lacks `<query>` / `<abstain>` tokens:
        // suppress every top-scoring finite token so abstention still constrains
        // the logits instead of silently leaving them untouched.
        if n == 0 {
            return false;
        }
        let mut max_val = f32::NEG_INFINITY;
        let mut top_idx: Option<usize> = None;
        for (idx, &v) in logits.iter().take(n).enumerate() {
            if v.is_finite() && v > max_val {
                max_val = v;
                top_idx = Some(idx);
            }
        }
        if top_idx.is_none() {
            return false;
        }
        let mut modified = false;
        for slot in logits.iter_mut().take(n) {
            if slot.is_finite() && *slot == max_val {
                *slot = f32::NEG_INFINITY;
                modified = true;
            }
        }
        modified
    }
}

#[inline]
fn clamp_unit(v: f32) -> f32 {
    if v.is_finite() {
        v.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

#[inline]
fn sanitize_surprise(v: f32) -> f32 {
    if v.is_finite() {
        v.max(0.0)
    } else {
        1.0
    }
}

fn canonical_query(hint: &str, fallback: &str) -> String {
    let cleaned: String = hint
        .trim()
        .trim_end_matches(['=', ':', '?', ' '])
        .chars()
        .filter(|c| !matches!(c, '<' | '>' | '\n' | '\r'))
        .collect();
    let trimmed = cleaned.trim();
    if trimmed.is_empty() {
        fallback.to_string()
    } else {
        trimmed.to_string()
    }
}

/// Compute `(argmax_idx, top1_prob, top1_minus_top2_margin)` from a logit slice.
fn softmax_top1_and_margin(logits: &[f32]) -> (Option<usize>, f32, f32) {
    let mut max_val = f32::NEG_INFINITY;
    let mut top1_idx = None;
    for (idx, &v) in logits.iter().enumerate() {
        if v.is_finite() && v > max_val {
            max_val = v;
            top1_idx = Some(idx);
        }
    }
    if !max_val.is_finite() {
        return (None, 0.0, 0.0);
    }

    let mut sum = 0.0_f64;
    let mut p1 = 0.0_f64;
    let mut p2 = 0.0_f64;
    for &v in logits {
        if !v.is_finite() {
            continue;
        }
        let e = ((v - max_val) as f64).exp();
        sum += e;
        if e >= p1 {
            p2 = p1;
            p1 = e;
        } else if e > p2 {
            p2 = e;
        }
    }

    if sum <= 0.0 || !sum.is_finite() {
        return (top1_idx, 0.0, 0.0);
    }
    let top1_prob = (p1 / sum) as f32;
    let top2_prob = (p2 / sum) as f32;
    (top1_idx, top1_prob.clamp(0.0, 1.0), (top1_prob - top2_prob).clamp(0.0, 1.0))
}

/// Match vocab tokens that represent `truth` (exact match or non-empty prefix).
fn find_matching_vocab_indices(vocab: &[String], logit_len: usize, truth: &str) -> Vec<usize> {
    let target = truth.trim();
    if target.is_empty() {
        return Vec::new();
    }
    let n = vocab.len().min(logit_len);
    let mut exact = Vec::new();
    let mut prefix = Vec::new();

    for (idx, tok) in vocab.iter().take(n).enumerate() {
        let t = tok.trim();
        if t.is_empty() {
            continue;
        }
        if t == target {
            exact.push(idx);
        } else if target.starts_with(t) && t.len() >= 2 {
            prefix.push(idx);
        }
    }

    if !exact.is_empty() {
        exact
    } else {
        prefix
    }
}

/// Find the key that appears closest to the end of `context` (breaking ties by
/// longest key length).
fn find_best_key_in_context<'a>(
    context: &str,
    keys: impl IntoIterator<Item = &'a str>,
) -> Option<String> {
    let ctx_lower = context.to_ascii_lowercase();
    let mut best: Option<(usize, usize, String)> = None;

    for key in keys {
        if key.is_empty() {
            continue;
        }
        let pos = context
            .rfind(key)
            .or_else(|| ctx_lower.rfind(&key.to_ascii_lowercase()));
        if let Some(start) = pos {
            let end = start + key.len();
            let cand = (end, key.len(), key.to_string());
            match &best {
                None => best = Some(cand),
                Some(cur) if (cand.0, cand.1) > (cur.0, cur.1) => best = Some(cand),
                _ => {}
            }
        }
    }

    best.map(|(_, _, k)| k)
}

/// Heuristic detector for factual entity/symbol/register/API/path spans.
fn is_factual_context(context: &str) -> bool {
    let trimmed = context.trim();
    if trimmed.is_empty() {
        return false;
    }
    if trimmed.ends_with('=')
        || trimmed.ends_with(':')
        || trimmed.ends_with("->")
        || trimmed.ends_with("0x")
        || trimmed.ends_with('/')
    {
        return true;
    }
    let lower = trimmed.to_ascii_lowercase();
    const MARKERS: &[&str] = &[
        "0x",
        "register",
        "port",
        "hash",
        "blake3",
        "sha256",
        "abi",
        "api",
        "path",
        "endpoint",
        "version",
        "what is",
        "which ",
        "msr",
        "cr0",
        "cr3",
        "syscall",
        "offset",
        "address",
    ];
    if MARKERS.iter().any(|m| lower.contains(m)) {
        return true;
    }
    // Check for uppercase symbol identifiers (e.g. `MSR_LSTAR`, `EINVAL`, `CR3`).
    trimmed.split_whitespace().any(|tok| {
        let clean = tok.trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '_');
        clean.len() >= 3
            && clean.bytes().any(|b| b.is_ascii_uppercase())
            && clean
                .bytes()
                .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
    })
}

fn extract_query_hint(context: &str) -> String {
    let trimmed = context.trim().trim_end_matches(['=', ':', '?', ' ']);
    let tokens: Vec<&str> = trimmed.split_whitespace().collect();
    if tokens.is_empty() {
        return "factual_lookup".to_string();
    }
    let start = tokens.len().saturating_sub(4);
    tokens[start..].join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engram::EngramRecord;
    use tempfile::TempDir;

    fn softmax(logits: &[f32]) -> Vec<f32> {
        let max_val = logits
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .fold(f32::NEG_INFINITY, f32::max);
        if !max_val.is_finite() {
            return vec![0.0; logits.len()];
        }
        let exps: Vec<f32> = logits
            .iter()
            .map(|&v| if v.is_finite() { (v - max_val).exp() } else { 0.0 })
            .collect();
        let sum: f32 = exps.iter().sum();
        if sum <= 0.0 || !sum.is_finite() {
            return vec![0.0; logits.len()];
        }
        exps.into_iter().map(|e| e / sum).collect()
    }

    #[test]
    fn missing_vocab_tokens_do_not_count_unapplied_grounding() {
        let clamper = HandbookClamper::from_rules(vec![], vec![], b"missing.vocab");
        let mut decoder = GroundedCoDecoder::new(clamper, EpistemicAbstentionPolicy::default());
        decoder.register_handbook_fact("CR3", "0x1000", vec!["0xdead".to_string()]);
        let vocab: Vec<String> = vec!["other".into(), "token".into()];

        let mut logits = vec![1.0f32, -1.0];
        let decision = decoder.step_logits("CR3 = ", &mut logits, &vocab, 0.10);
        assert_eq!(
            decision,
            GroundingDecision::ForceClamp("0x1000".to_string())
        );
        assert_eq!(logits, vec![1.0, -1.0]);
        assert_eq!(decoder.metrics().handbook_clamps, 0);
        assert_eq!(decoder.metrics().hallucinations_prevented, 0);

        let mut logits = vec![3.0f32, 1.0];
        let decision = decoder.step_logits(
            "What is the reset value of UNKNOWN_MSR_999?",
            &mut logits,
            &vocab,
            0.90,
        );
        assert!(decision.is_abstain());
        assert_eq!(logits[0], f32::NEG_INFINITY);
        assert_eq!(logits[1], 1.0);
    }

    #[test]
    fn handbook_clamp_enforces_zero_contradiction_against_strong_hallucination_prior() {
        let clamper = HandbookClamper::from_rules(vec![], vec![], b"abi.handbook.v1");
        let mut decoder = GroundedCoDecoder::new(clamper, EpistemicAbstentionPolicy::default());

        decoder.register_handbook_fact("CR3", "0x1000", vec!["0xdead".to_string()]);
        decoder.register_handbook_fact("sysv_abi.ret_reg", "rax", vec!["rcx".to_string()]);
        decoder.register_handbook_fact("api.max_batch", "64", vec!["128".to_string()]);

        let vocab: Vec<String> = vec![
            "0x1000".into(),
            "0xdead".into(),
            "0x2000".into(),
            "rax".into(),
            "rcx".into(),
            "64".into(),
            "128".into(),
        ];

        // Even with a +50.0 hallucinated prior on "0xdead" and -4.0 on verified "0x1000",
        // GroundedCoDecoder must force 1.0 probability on "0x1000" and 0.0 on "0xdead".
        let mut logits = vec![-4.0_f32, 50.0, 12.0, 0.0, 0.0, 0.0, 0.0];
        let decision = decoder.step_logits("CR3 = ", &mut logits, &vocab, 0.62);
        assert_eq!(decision, GroundingDecision::ForceClamp("0x1000".to_string()));

        let probs = softmax(&logits);
        assert!((probs[0] - 1.0).abs() < 1e-6, "verified token must have prob 1.0");
        assert_eq!(probs[1], 0.0, "hallucinated +50.0 prior must have 0.0 prob");
        assert_eq!(logits[1], f32::NEG_INFINITY);
        assert_eq!(logits[2], f32::NEG_INFINITY);

        // Span-level verification on ABI and API facts with wrong proposals.
        let r1 = decoder.verify_and_ground_span("sysv_abi.ret_reg", "rcx", 0.55);
        assert_eq!(r1.grounded_text, "rax");
        assert!(r1.was_corrected);
        assert!(r1.hallucination_prevented);
        assert!(r1.trap_rejected);

        let r2 = decoder.verify_and_ground_span("api.max_batch", "128", 0.40);
        assert_eq!(r2.grounded_text, "64");
        assert!(r2.was_corrected);
        assert!(r2.hallucination_prevented);

        let m = decoder.metrics();
        assert_eq!(m.handbook_clamps, 3);
        assert_eq!(m.hallucinations_prevented, 3);
        assert_eq!(m.contradiction_rate, 0.0);
    }

    #[test]
    fn engram_recall_injects_winning_action_and_rejects_repulsive_trap() {
        let mut bank = EngramBank::new();
        let rec = EngramRecord::new(
            "kernel",
            "page_fault_handler",
            "preserve_cr2_before_sti",
            "read_cr2_first",
            Some("enable_sti_first".to_string()),
            "",
            0.15,
            0.1,
        );
        let id = bank.ingest_or_merge(rec);
        // Graduate to Crystallized so confidence is high.
        bank.record_verified_pass(&id, 0.3, 1);

        let clamper = HandbookClamper::from_rules(vec![], vec![], b"kernel.handbook");
        let mut decoder = GroundedCoDecoder::new(clamper, EpistemicAbstentionPolicy::default())
            .with_engram_bank(bank);

        let vocab: Vec<String> = vec![
            "read_cr2_first".into(),
            "enable_sti_first".into(),
            "halt_cpu".into(),
        ];

        // Raw logits strongly favor the repulsive trap `enable_sti_first`.
        let mut logits = vec![1.0_f32, 18.0, 2.0];
        let decision = decoder.step_logits("page_fault_handler -> ", &mut logits, &vocab, 0.50);
        assert_eq!(
            decision,
            GroundingDecision::InjectEngram("read_cr2_first".to_string())
        );

        // Repulsive trap must be suppressed to -inf and winning action must dominate.
        assert_eq!(logits[1], f32::NEG_INFINITY);
        let probs = softmax(&logits);
        assert!(probs[0] > 0.99, "expected winning action prob > 0.99, got {}", probs[0]);
        assert_eq!(probs[1], 0.0);

        // Span-level trap rejection.
        let span_res = decoder.verify_and_ground_span(
            "page_fault_handler",
            "enable_sti_first",
            0.48,
        );
        assert_eq!(span_res.grounded_text, "read_cr2_first");
        assert!(span_res.trap_rejected);
        assert!(span_res.hallucination_prevented);
        assert_eq!(decoder.metrics().engram_hits, 2);
        assert_eq!(decoder.metrics().traps_rejected, 2);
    }

    #[test]
    fn span_archive_grounds_exact_verbatim_ports_hashes_and_paths_and_fails_closed_on_tamper() {
        let temp = TempDir::new().unwrap();
        let mut archive = SpanArchive::open(temp.path()).unwrap();

        let port_rec = archive
            .put_verbatim_span("ops", "Gateway", "port", b"9443", "cfg/gateway.toml:L4")
            .unwrap();
        let hash_rec = archive
            .put_verbatim_span(
                "sec",
                "Epoch",
                "digest",
                b"blake3:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
                "manifest.toml:L1",
            )
            .unwrap();
        let path_rec = archive
            .put_verbatim_span(
                "fs",
                "Ledger",
                "path",
                b"/var/lib/soma/epochs/epoch_0042.craft",
                "layout.toml:L9",
            )
            .unwrap();

        let clamper = HandbookClamper::from_rules(vec![], vec![], b"ops.handbook");
        let mut decoder = GroundedCoDecoder::new(clamper, EpistemicAbstentionPolicy::default())
            .with_span_archive(archive);

        decoder.register_span_record(&port_rec).unwrap();
        decoder.register_span_record(&hash_rec).unwrap();
        decoder.register_span_record(&path_rec).unwrap();

        // Smeared/hallucinated port, hash, and file path must be clamped verbatim.
        let r_port = decoder.verify_and_ground_span("Gateway.port", "8080", 0.50);
        assert_eq!(r_port.grounded_text, "9443");
        assert!(r_port.was_corrected);
        assert_eq!(r_port.decision, GroundingDecision::ForceClamp("9443".into()));

        let r_hash = decoder.verify_and_ground_span("Epoch.digest", "blake3:deadbeef", 0.60);
        assert_eq!(
            r_hash.grounded_text,
            "blake3:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
        );
        assert!(r_hash.was_corrected);

        let r_path = decoder.verify_and_ground_span(
            "Ledger.path",
            "/tmp/soma/epoch_42.craft",
            0.40,
        );
        assert_eq!(r_path.grounded_text, "/var/lib/soma/epochs/epoch_0042.craft");
        assert!(r_path.was_corrected);

        assert_eq!(decoder.metrics().span_hits, 3);
        assert_eq!(decoder.metrics().contradiction_rate, 0.0);

        // Tamper with the on-disk .span file -> must fail closed and abstain.
        let tampered_path = decoder
            .span_archive
            .as_ref()
            .unwrap()
            .span_path(&port_rec.span_hash)
            .unwrap();
        std::fs::write(&tampered_path, b"6666").unwrap();

        let r_tampered = decoder.verify_and_ground_span("Gateway.port", "6666", 0.10);
        assert!(r_tampered.decision.is_abstain());
        assert!(r_tampered.grounded_text.starts_with("<query>"));
        assert_eq!(decoder.metrics().span_integrity_failures, 1);
    }

    #[test]
    fn epistemic_abstention_refuses_unknown_high_surprise_factual_queries() {
        let clamper = HandbookClamper::from_rules(vec![], vec![], b"empty.handbook");
        let mut decoder = GroundedCoDecoder::new(clamper, EpistemicAbstentionPolicy::default());

        let vocab: Vec<String> = vec![
            "0xCAFEBABE".into(),
            "0x12345678".into(),
            "<query>".into(),
        ];
        // Confident-looking fabricated logit on an unknown register with high Logit-Lens surprise.
        let mut logits = vec![9.0_f32, 1.0, -2.0];
        let decision = decoder.step_logits(
            "What is the reset value of UNKNOWN_MSR_999?",
            &mut logits,
            &vocab,
            0.78,
        );
        assert!(decision.is_abstain(), "expected AbstainAndQuery, got {decision:?}");
        let tag = decision.as_query_tag().expect("must produce deterministic query tag");
        assert!(tag.starts_with("<query>") && tag.ends_with("</query>"));

        // Vocab `<query>` token must now dominate softmax; fabricated register values masked.
        let probs = softmax(&logits);
        assert!((probs[2] - 1.0).abs() < 1e-6);
        assert_eq!(probs[0], 0.0);

        // Span-level abstention on unknown high-surprise query.
        let span = decoder.verify_and_ground_span(
            "UNKNOWN_API_ENDPOINT_V9",
            "https://fabricated.internal/v9",
            0.72,
        );
        assert!(span.decision.is_abstain());
        assert_eq!(span.grounded_text, "<query>UNKNOWN_API_ENDPOINT_V9</query>");
        assert!(span.hallucination_prevented);
        assert_eq!(decoder.metrics().abstentions, 2);
    }

    #[test]
    fn hallucination_reduction_simulation_drops_46_9_percent_to_under_2_percent() {
        // Simulate 100 factual queries matching the 46.9% bare local-LLM hallucination
        // baseline (47 fabricated answers out of 100):
        // - 53 queries: bare model proposes correct fact (low surprise)
        // - 20 queries: bare model hallucinates `.handbook` ABI/register fact
        // - 15 queries: bare model hallucinates `SpanArchive` verbatim port/path/hash
        // - 7 queries: bare model falls for an EGM repulsive trap
        // - 5 queries: unknown out-of-distribution factual queries with high surprise
        //   (4 high-surprise -> abstained; 1 borderline low-surprise -> residual slip)
        let temp = TempDir::new().unwrap();
        let mut archive = SpanArchive::open(temp.path()).unwrap();
        let mut bank = EngramBank::new();

        let clamper = HandbookClamper::from_rules(vec![], vec![], b"sim.handbook");
        let mut decoder = GroundedCoDecoder::new(clamper, EpistemicAbstentionPolicy::default());

        // 1. Populate 20 `.handbook` facts.
        for i in 0..20 {
            decoder.register_handbook_fact(
                format!("REG_{i:02}"),
                format!("0x{:04X}", 0x1000 + i * 16),
                vec![format!("0x{:04X}", 0x9000 + i * 16)],
            );
        }

        // 2. Populate 15 `SpanArchive` verbatim facts.
        let mut span_recs = Vec::new();
        for i in 0..15 {
            let val = format!("10.0.0.{}:{}", 10 + i, 9000 + i);
            let rec = archive
                .put_verbatim_span("ops", &format!("Svc{i:02}"), "addr", val.as_bytes(), "net.toml")
                .unwrap();
            span_recs.push((format!("Svc{i:02}.addr"), val, rec));
        }
        decoder.attach_span_archive(archive);
        for (key, _, rec) in &span_recs {
            decoder.register_span_fact(key.clone(), rec.span_hash.clone()).unwrap();
        }

        // 3. Populate 7 EGM engrams with repulsive traps.
        for i in 0..7 {
            let rec = EngramRecord::new(
                "abi",
                format!("cue_{i:02}"),
                format!("inv_{i:02}"),
                format!("safe_op_{i:02}"),
                Some(format!("trap_op_{i:02}")),
                "",
                0.1,
                0.05,
            );
            let id = bank.ingest_or_merge(rec);
            bank.record_verified_pass(&id, 0.3, 1);
        }
        decoder.attach_engram_bank(bank);

        let mut bare_hallucinations = 0usize;
        let mut grounded_hallucinations = 0usize;
        let total_queries = 100usize;

        // 53 known low-surprise queries where bare model is already correct.
        for i in 0..53 {
            let truth = format!("verified_val_{i:02}");
            let res = decoder.verify_and_ground_span(&format!("known_{i:02}"), &truth, 0.12);
            if res.grounded_text != truth {
                grounded_hallucinations += 1;
            }
        }

        // 20 handbook-backed queries where bare model hallucinates.
        for i in 0..20 {
            bare_hallucinations += 1;
            let truth = format!("0x{:04X}", 0x1000 + i * 16);
            let hallucinated = format!("0x{:04X}", 0x9000 + i * 16);
            let res = decoder.verify_and_ground_span(&format!("REG_{i:02}"), &hallucinated, 0.58);
            if res.grounded_text != truth {
                grounded_hallucinations += 1;
            }
        }

        // 15 SpanArchive-backed queries where bare model smears/hallucinates.
        for (key, truth, _) in &span_recs {
            bare_hallucinations += 1;
            let res = decoder.verify_and_ground_span(key, "127.0.0.1:8080", 0.52);
            if &res.grounded_text != truth {
                grounded_hallucinations += 1;
            }
        }

        // 7 EGM engram queries where bare model falls for repulsive trap.
        for i in 0..7 {
            bare_hallucinations += 1;
            let truth = format!("safe_op_{i:02}");
            let trap = format!("trap_op_{i:02}");
            let res = decoder.verify_and_ground_span(&format!("cue_{i:02}"), &trap, 0.55);
            if res.grounded_text != truth {
                grounded_hallucinations += 1;
            }
        }

        // 5 unknown factual queries: 4 high-surprise (abstained), 1 low-surprise slip.
        for i in 0..5 {
            bare_hallucinations += 1;
            let surprise = if i < 4 { 0.72 } else { 0.20 };
            let res = decoder.verify_and_ground_span(
                &format!("UNKNOWN_FACT_{i:02}"),
                "fabricated_answer",
                surprise,
            );
            // Abstaining is safe (not a hallucination); only emitting fabricated text counts.
            if !res.decision.is_abstain() && res.grounded_text == "fabricated_answer" {
                grounded_hallucinations += 1;
            }
        }

        let bare_rate = (bare_hallucinations as f32) / (total_queries as f32);
        let grounded_rate = (grounded_hallucinations as f32) / (total_queries as f32);

        assert!((bare_rate - 0.47).abs() < 0.01, "expected ~46.9% bare rate, got {bare_rate}");
        assert!(
            grounded_rate < 0.02,
            "expected grounded hallucination rate < 2%, got {:.2}%",
            grounded_rate * 100.0
        );

        let metrics = decoder.metrics();
        assert_eq!(metrics.handbook_clamps, 20);
        assert_eq!(metrics.span_hits, 15);
        assert_eq!(metrics.engram_hits, 7);
        assert_eq!(metrics.abstentions, 4);
        assert_eq!(metrics.hallucinations_prevented, 46);
        assert_eq!(metrics.contradiction_rate, 0.0);

        // Verify GroundedMetrics JSON round-trip for soma-gauntlet / OrganismEngine telemetry.
        let json = serde_json::to_string(metrics).unwrap();
        let decoded: GroundedMetrics = serde_json::from_str(&json).unwrap();
        assert_eq!(*metrics, decoded);
    }

    #[test]
    fn policy_and_fsm_compose_with_critic_logit_lens_jsd() {
        use crate::critic::logit_lens_jsd;
        use crate::fsm_clamp::{HandbookFsm, HandbookRule};

        // High JSD between early-layer and final-layer logits signals confabulation.
        let early_logits = [6.0_f32, 0.0, 0.0, 0.0];
        let final_logits = [0.0_f32, 6.0, 0.0, 0.0];
        let jsd_surprise = logit_lens_jsd(&early_logits, &final_logits);
        assert!(jsd_surprise > 0.7);

        let policy = EpistemicAbstentionPolicy::default();
        // Low-surprise non-factual prose is emitted freely.
        assert_eq!(
            policy.evaluate_ungrounded(0.10, 0.80, 0.50, false, "hello world"),
            GroundingDecision::EmitGrounded
        );
        // Ungrounded factual span with low margin abstains even at moderate surprise.
        assert!(policy
            .evaluate_ungrounded(0.20, 0.50, 0.05, true, "unknown_port")
            .is_abstain());

        // Compose HandbookFsm with GroundedCoDecoder.
        let rules = vec![HandbookRule::exact("cr3_rule", vec![0], vec![1])];
        let mut fsm = HandbookFsm::from_rules(&rules, 4);
        fsm.advance(0); // enter constrained continuation expecting token 1

        let clamper = HandbookClamper::from_rules(vec![3], vec![], b"fsm.handbook");
        let mut decoder = GroundedCoDecoder::new(clamper, policy).with_fsm(fsm);

        let vocab: Vec<String> = vec!["CR3".into(), "0x1000".into(), "0x9999".into(), "bad".into()];
        let mut logits = vec![1.0_f32, -2.0, 30.0, 40.0];
        let decision = decoder.step_logits("ordinary prose", &mut logits, &vocab, 0.10);
        assert_eq!(decision, GroundingDecision::EmitGrounded);
        let probs = softmax(&logits);
        assert!((probs[1] - 1.0).abs() < 1e-6, "FSM must constrain token 1 to prob 1.0");
        assert_eq!(logits[2], f32::NEG_INFINITY);
        assert_eq!(logits[3], f32::NEG_INFINITY);
    }
}
