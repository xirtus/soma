// SPDX-License-Identifier: Apache-2.0
//! Bicameral Right-Brain/Left-Brain Governor & FSM-Clamped Masked Denoiser.
//!
//! Pure Rust implementation with zero external crate dependencies:
//! - [`BicameralGovernor`]: Routes low-tension linear completions to
//!   [`HemisphereMode::CausalFastPath`] and AST-block / ABI-constrained or
//!   high-EGM-tension spans to bounded [`HemisphereMode::BicameralDiffusionToCausal`]
//!   (`T <= 6` parallel masked denoising followed by causal Left-Brain serialization).
//! - [`run_fsm_clamped_denoising`]: Executes deterministic `.handbook` `u64`
//!   bitmask clamping (`f32::NEG_INFINITY` for disallowed tokens) at every
//!   intermediate denoising step, guaranteeing `0` illegal tokens emitted,
//!   bit-identical preservation of `locked_boundary` anchors, confidence-minus-tension
//!   slot unmasking, and tension-triggered remasking before the final step.

use crate::critic::FailureMode;

/// Canonical mask token identifier placed in un-denoised canvas slots.
pub const MASK_TOKEN_ID: u32 = 256;

/// Default EGM tension threshold above which the bicameral denoiser engages.
pub const DEFAULT_TENSION_THRESHOLD: f32 = 0.35;

/// Default bounded maximum number of parallel denoising iterations (`T <= 6`).
pub const DEFAULT_MAX_DENOISE_STEPS: usize = 6;

/// Minimum number of denoising steps when bicameral diffusion is active.
const MIN_BICAMERAL_DENOISE_STEPS: usize = 4;

/// Weight applied to per-slot EGM tension when ranking masked slots for unmasking.
const TENSION_SCORE_WEIGHT: f32 = 0.5;

/// Execution route selected by [`BicameralGovernor`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HemisphereMode {
    /// Bypass parallel denoising for simple single-line completions, Q&A, or
    /// low-tension linear code.
    CausalFastPath,
    /// Engage AST-block scoped bounded parallel denoising (`T <= 6`) prior to
    /// causal Left-Brain serialization.
    BicameralDiffusionToCausal {
        denoise_steps: usize,
        ast_skeleton_only: bool,
    },
}

/// Task telemetry consumed by [`BicameralGovernor::decide_mode`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BicameralTaskSignal {
    pub is_multiline_infill: bool,
    pub has_abi_or_struct_constraints: bool,
    pub egm_tension: f32,
    pub span_tokens: usize,
}

impl Default for BicameralTaskSignal {
    fn default() -> Self {
        Self {
            is_multiline_infill: false,
            has_abi_or_struct_constraints: false,
            egm_tension: 0.0,
            span_tokens: 0,
        }
    }
}

/// Deterministic governor deciding between causal fast-path generation and
/// bounded bicameral denoising-to-causal serialization.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BicameralGovernor {
    pub tension_threshold: f32,
    pub max_denoise_steps: usize,
    pub ast_skeleton_only: bool,
}

impl Default for BicameralGovernor {
    fn default() -> Self {
        Self {
            tension_threshold: DEFAULT_TENSION_THRESHOLD,
            max_denoise_steps: DEFAULT_MAX_DENOISE_STEPS,
            ast_skeleton_only: true,
        }
    }
}

impl BicameralGovernor {
    /// Construct a governor with explicit routing parameters.
    pub const fn new(
        tension_threshold: f32,
        max_denoise_steps: usize,
        ast_skeleton_only: bool,
    ) -> Self {
        Self {
            tension_threshold,
            max_denoise_steps,
            ast_skeleton_only,
        }
    }

    /// Select the hemisphere execution mode for the given task signal.
    ///
    /// Triggers [`HemisphereMode::BicameralDiffusionToCausal`] with `steps`
    /// bounded in `4..=max_denoise_steps` when `is_multiline_infill`,
    /// `has_abi_or_struct_constraints`, or `egm_tension >= tension_threshold`;
    /// otherwise returns [`HemisphereMode::CausalFastPath`].
    pub fn decide_mode(&self, signal: &BicameralTaskSignal) -> HemisphereMode {
        let should_diffuse = signal.is_multiline_infill
            || signal.has_abi_or_struct_constraints
            || signal.egm_tension >= self.tension_threshold;

        if !should_diffuse {
            return HemisphereMode::CausalFastPath;
        }

        let mut steps = MIN_BICAMERAL_DENOISE_STEPS;
        if signal.is_multiline_infill && signal.has_abi_or_struct_constraints {
            steps += 1;
        }
        if signal.egm_tension >= self.tension_threshold * 1.5 || signal.span_tokens >= 32 {
            steps += 1;
        }

        let lower_bound = MIN_BICAMERAL_DENOISE_STEPS.min(self.max_denoise_steps);
        let denoise_steps = steps.clamp(lower_bound, self.max_denoise_steps);

        HemisphereMode::BicameralDiffusionToCausal {
            denoise_steps,
            ast_skeleton_only: self.ast_skeleton_only,
        }
    }

    /// Compose cleanly with [`crate::critic::WorldModelCritic`] predictions:
    /// any non-`Clean` [`FailureMode`] elevates structural constraint routing
    /// into bounded bicameral AST denoising.
    pub fn decide_mode_with_critic(
        &self,
        signal: &BicameralTaskSignal,
        predicted_mode: FailureMode,
    ) -> HemisphereMode {
        if predicted_mode == FailureMode::Clean {
            return self.decide_mode(signal);
        }
        let mut elevated = *signal;
        elevated.has_abi_or_struct_constraints = true;
        self.decide_mode(&elevated)
    }
}

/// Mutable discrete diffusion canvas holding boundary anchors, masked slots,
/// and per-slot EGM tension values.
#[derive(Debug, Clone, PartialEq)]
pub struct BicameralCanvas {
    pub tokens: Vec<u32>,
    pub locked_boundary: Vec<bool>,
    pub masked: Vec<bool>,
    pub slot_tension: Vec<f32>,
}

impl BicameralCanvas {
    /// Create a canvas from initial `tokens` and `locked_boundary` flags.
    ///
    /// Non-boundary slots equal to [`MASK_TOKEN_ID`] start masked; boundary
    /// anchors are never marked masked.
    pub fn new(tokens: Vec<u32>, locked_boundary: Vec<bool>) -> Self {
        assert_eq!(
            tokens.len(),
            locked_boundary.len(),
            "tokens and locked_boundary lengths must match"
        );
        let masked = tokens
            .iter()
            .zip(locked_boundary.iter())
            .map(|(&tok, &locked)| !locked && tok == MASK_TOKEN_ID)
            .collect();
        let slot_tension = vec![0.0; tokens.len()];
        Self {
            tokens,
            locked_boundary,
            masked,
            slot_tension,
        }
    }

    /// Create a canvas with an explicit `masked` vector.
    ///
    /// Any slot flagged in `locked_boundary` is forced unmasked so boundary
    /// anchors remain immutable.
    pub fn with_masked(
        tokens: Vec<u32>,
        locked_boundary: Vec<bool>,
        mut masked: Vec<bool>,
    ) -> Self {
        assert_eq!(
            tokens.len(),
            locked_boundary.len(),
            "tokens and locked_boundary lengths must match"
        );
        assert_eq!(
            tokens.len(),
            masked.len(),
            "tokens and masked lengths must match"
        );
        for (m, &locked) in masked.iter_mut().zip(locked_boundary.iter()) {
            if locked {
                *m = false;
            }
        }
        let slot_tension = vec![0.0; tokens.len()];
        Self {
            tokens,
            locked_boundary,
            masked,
            slot_tension,
        }
    }

    /// Count currently masked non-boundary slots.
    #[inline]
    pub fn masked_count(&self) -> usize {
        self.masked
            .iter()
            .zip(self.locked_boundary.iter())
            .filter(|(&is_masked, &locked)| is_masked && !locked)
            .count()
    }
}

/// Per-step telemetry recorded during [`run_fsm_clamped_denoising`].
#[derive(Debug, Clone, PartialEq)]
pub struct DenoiseStepMetrics {
    pub step: usize,
    pub unmasked_this_step: usize,
    pub remasked_this_step: usize,
    pub fsm_clamps_applied: usize,
    pub fsm_violations_prevented: usize,
    pub intermediate_fsm_violations: usize,
    pub remaining_masked: usize,
    pub mean_slot_tension: f32,
}

/// Summary produced after bounded FSM-clamped masked denoising completes.
#[derive(Debug, Clone, PartialEq)]
pub struct BicameralResult {
    pub final_tokens: Vec<u32>,
    pub steps_executed: usize,
    pub total_remasks: usize,
    pub intermediate_fsm_violations: usize,
    pub fsm_clamps_applied: usize,
    pub fsm_violations_prevented: usize,
    pub remaining_masked: usize,
    pub step_metrics: Vec<DenoiseStepMetrics>,
}

/// Check whether `token_id` is permitted by a `.handbook` `u64` bitmask.
///
/// An empty bitmask indicates no active constraint at that slot.
#[inline]
fn is_token_allowed(bitmask: &[u64], token_id: usize) -> bool {
    if bitmask.is_empty() {
        return true;
    }
    let word_idx = token_id / 64;
    let bit_idx = token_id % 64;
    word_idx < bitmask.len() && ((bitmask[word_idx] >> bit_idx) & 1) == 1
}

/// Return the unconstrained argmax token index if `logits` is non-empty.
fn raw_argmax(logits: &[f32]) -> Option<usize> {
    let mut best_idx = None;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &val) in logits.iter().enumerate() {
        if val.is_nan() {
            continue;
        }
        if best_idx.is_none() || val > best_val {
            best_val = val;
            best_idx = Some(idx);
        }
    }
    best_idx
}

/// Apply `.handbook` `u64` bitmask clamping (`f32::NEG_INFINITY` for disallowed
/// tokens) to `logits`, returning `(clamps_applied, violation_prevented)`.
fn clamp_slot_logits(logits: &mut [f32], bitmask: &[u64]) -> (usize, bool) {
    if bitmask.is_empty() || logits.is_empty() {
        return (0, false);
    }

    let violation_prevented = raw_argmax(logits)
        .map(|raw_best| !is_token_allowed(bitmask, raw_best))
        .unwrap_or(false);

    let mut clamps_applied = 0usize;
    for (tok_id, logit) in logits.iter_mut().enumerate() {
        if !is_token_allowed(bitmask, tok_id) {
            if *logit != f32::NEG_INFINITY {
                clamps_applied += 1;
            }
            *logit = f32::NEG_INFINITY;
        }
    }

    (clamps_applied, violation_prevented)
}

/// Select the highest-logit legal token and its softmax confidence in `[0.0, 1.0]`.
fn select_best_clamped_token(logits: &[f32], bitmask: &[u64]) -> Option<(u32, f32)> {
    if logits.is_empty() {
        return None;
    }

    let mut max_logit = f32::NEG_INFINITY;
    let mut best_tok: Option<usize> = None;

    for (tok_id, &val) in logits.iter().enumerate() {
        if !is_token_allowed(bitmask, tok_id) || !val.is_finite() {
            continue;
        }
        if best_tok.is_none() || val > max_logit {
            max_logit = val;
            best_tok = Some(tok_id);
        }
    }

    if let Some(best) = best_tok {
        let mut sum_exp = 0.0f32;
        for (tok_id, &val) in logits.iter().enumerate() {
            if is_token_allowed(bitmask, tok_id) && val.is_finite() {
                sum_exp += (val - max_logit).exp();
            }
        }
        let confidence = if sum_exp > 0.0 && sum_exp.is_finite() {
            (1.0 / sum_exp).clamp(0.0, 1.0)
        } else {
            0.0
        };
        return Some((best as u32, confidence));
    }

    // Deterministic fallback: pick the lowest allowed token ID if all legal logits
    // were non-finite, ensuring zero illegal tokens can ever be emitted.
    (0..logits.len())
        .find(|&tok_id| is_token_allowed(bitmask, tok_id))
        .map(|tok_id| (tok_id as u32, 0.0))
}

/// Normalize canvas vector lengths and ensure locked anchors are never masked.
fn normalize_canvas(canvas: &mut BicameralCanvas) {
    let n = canvas.tokens.len();
    canvas.locked_boundary.resize(n, false);
    canvas.masked.resize(n, false);
    canvas.slot_tension.resize(n, 0.0);
    for pos in 0..n {
        if canvas.locked_boundary[pos] {
            canvas.masked[pos] = false;
        }
    }
}

/// Compute slot unmasking schedule size `k` for the current countdown step `t`.
#[inline]
fn unmask_quota(candidate_count: usize, step_t: usize) -> usize {
    if candidate_count == 0 {
        return 0;
    }
    if step_t <= 1 {
        candidate_count
    } else {
        candidate_count.div_ceil(step_t)
    }
}

/// Execute bounded FSM-clamped parallel masked denoising across `denoise_steps..=1`.
///
/// At every intermediate step `t`:
/// 1. Clamps every non-boundary slot's logits using `.handbook` `u64`
///    `allowed_bitmasks[pos]` (`f32::NEG_INFINITY` for disallowed tokens).
/// 2. Ranks masked non-boundary slots by `confidence - 0.5 * tension` and
///    unmasks the scheduled top-`k` slots.
/// 3. Remasks any previously unmasked non-boundary slot whose EGM tension spikes
///    strictly above `remask_tension_threshold` before the final step (`t > 1`),
///    deferring re-denoising to step `t - 1`.
/// 4. Leaves all `locked_boundary` slots untouched bit-identically.
pub fn run_fsm_clamped_denoising<F>(
    canvas: &mut BicameralCanvas,
    allowed_bitmasks: &[Vec<u64>],
    denoise_steps: usize,
    remask_tension_threshold: f32,
    mut step_logit_fn: F,
) -> BicameralResult
where
    F: FnMut(&[u32], usize, usize) -> (Vec<Vec<f32>>, Vec<f32>),
{
    normalize_canvas(canvas);
    let n = canvas.tokens.len();

    if denoise_steps == 0 || n == 0 {
        return BicameralResult {
            final_tokens: canvas.tokens.clone(),
            steps_executed: 0,
            total_remasks: 0,
            intermediate_fsm_violations: 0,
            fsm_clamps_applied: 0,
            fsm_violations_prevented: 0,
            remaining_masked: canvas.masked_count(),
            step_metrics: Vec::new(),
        };
    }

    let mut total_remasks = 0usize;
    let mut total_intermediate_violations = 0usize;
    let mut total_clamps_applied = 0usize;
    let mut total_violations_prevented = 0usize;
    let mut step_metrics = Vec::with_capacity(denoise_steps);

    for step_t in (1..=denoise_steps).rev() {
        let (mut per_slot_logits, per_slot_tension) =
            step_logit_fn(&canvas.tokens, step_t, denoise_steps);

        let was_masked = canvas.masked.clone();
        let mut step_clamps = 0usize;
        let mut step_violations_prevented = 0usize;

        // 1. Update slot tension and apply `.handbook` u64 bitmask clamping to
        //    every non-locked position.
        for pos in 0..n {
            if canvas.locked_boundary[pos] {
                continue;
            }
            if let Some(&tension) = per_slot_tension.get(pos) {
                if tension.is_finite() {
                    canvas.slot_tension[pos] = tension;
                }
            }
            let bitmask = allowed_bitmasks.get(pos).map(Vec::as_slice).unwrap_or(&[]);
            if let Some(logits) = per_slot_logits.get_mut(pos) {
                let (clamps, prevented) = clamp_slot_logits(logits, bitmask);
                step_clamps += clamps;
                if prevented {
                    step_violations_prevented += 1;
                }
            }
        }

        // 2. Score currently masked non-boundary slots by `confidence - 0.5 * tension`.
        let mut candidates: Vec<(usize, u32, f32)> = Vec::new();
        for pos in 0..n {
            if canvas.locked_boundary[pos] || !was_masked[pos] {
                continue;
            }
            let bitmask = allowed_bitmasks.get(pos).map(Vec::as_slice).unwrap_or(&[]);
            let Some(logits) = per_slot_logits.get(pos) else {
                continue;
            };
            if let Some((best_tok, confidence)) = select_best_clamped_token(logits, bitmask) {
                let score = confidence - TENSION_SCORE_WEIGHT * canvas.slot_tension[pos];
                candidates.push((pos, best_tok, score));
            }
        }

        candidates.sort_by(|a, b| {
            b.2.total_cmp(&a.2).then_with(|| a.0.cmp(&b.0))
        });

        let k = unmask_quota(candidates.len(), step_t);
        let mut unmasked_this_step = 0usize;
        for &(pos, best_tok, _) in candidates.iter().take(k) {
            if canvas.locked_boundary[pos] {
                continue;
            }
            canvas.tokens[pos] = best_tok;
            canvas.masked[pos] = false;
            unmasked_this_step += 1;
        }

        // 3. Remasking: if any previously unmasked non-boundary slot spikes above
        //    `remask_tension_threshold` before the final step, remask it for step `t - 1`.
        let mut remasked_this_step = 0usize;
        if step_t > 1 {
            for pos in 0..n {
                if canvas.locked_boundary[pos] || was_masked[pos] {
                    continue;
                }
                if canvas.slot_tension[pos] > remask_tension_threshold {
                    canvas.tokens[pos] = MASK_TOKEN_ID;
                    canvas.masked[pos] = true;
                    remasked_this_step += 1;
                    total_remasks += 1;
                }
            }
        }

        // 4. Verify zero illegal tokens emitted at this intermediate step across all
        //    unmasked non-boundary positions.
        let mut step_violations = 0usize;
        let mut tension_sum = 0.0f32;
        let mut non_boundary_count = 0usize;
        for pos in 0..n {
            if canvas.locked_boundary[pos] {
                continue;
            }
            non_boundary_count += 1;
            tension_sum += canvas.slot_tension[pos];
            if !canvas.masked[pos] {
                let bitmask = allowed_bitmasks.get(pos).map(Vec::as_slice).unwrap_or(&[]);
                if !is_token_allowed(bitmask, canvas.tokens[pos] as usize) {
                    step_violations += 1;
                }
            }
        }

        total_intermediate_violations += step_violations;
        total_clamps_applied += step_clamps;
        total_violations_prevented += step_violations_prevented;

        let mean_slot_tension = if non_boundary_count > 0 {
            tension_sum / (non_boundary_count as f32)
        } else {
            0.0
        };

        step_metrics.push(DenoiseStepMetrics {
            step: step_t,
            unmasked_this_step,
            remasked_this_step,
            fsm_clamps_applied: step_clamps,
            fsm_violations_prevented: step_violations_prevented,
            intermediate_fsm_violations: step_violations,
            remaining_masked: canvas.masked_count(),
            mean_slot_tension,
        });
    }

    BicameralResult {
        final_tokens: canvas.tokens.clone(),
        steps_executed: step_metrics.len(),
        total_remasks,
        intermediate_fsm_violations: total_intermediate_violations,
        fsm_clamps_applied: total_clamps_applied,
        fsm_violations_prevented: total_violations_prevented,
        remaining_masked: canvas.masked_count(),
        step_metrics,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bitmask_from_allowed(allowed_ids: &[u32], vocab_size: usize) -> Vec<u64> {
        let words = vocab_size.div_ceil(64);
        let mut mask = vec![0u64; words];
        for &tok in allowed_ids {
            let idx = tok as usize;
            if idx < vocab_size {
                mask[idx / 64] |= 1u64 << (idx % 64);
            }
        }
        mask
    }

    #[test]
    fn governor_routes_simple_prompts_to_causal_fast_path() {
        let gov = BicameralGovernor::default();
        assert!((gov.tension_threshold - 0.35).abs() < 1e-6);
        assert_eq!(gov.max_denoise_steps, 6);
        assert!(gov.ast_skeleton_only);

        let simple_signal = BicameralTaskSignal {
            is_multiline_infill: false,
            has_abi_or_struct_constraints: false,
            egm_tension: 0.12,
            span_tokens: 8,
        };
        assert_eq!(gov.decide_mode(&simple_signal), HemisphereMode::CausalFastPath);

        let boundary_below_threshold = BicameralTaskSignal {
            is_multiline_infill: false,
            has_abi_or_struct_constraints: false,
            egm_tension: 0.349,
            span_tokens: 4,
        };
        assert_eq!(
            gov.decide_mode(&boundary_below_threshold),
            HemisphereMode::CausalFastPath
        );
    }

    #[test]
    fn governor_routes_abi_and_multiline_infill_to_bounded_bicameral() {
        let gov = BicameralGovernor::default();

        let multiline = BicameralTaskSignal {
            is_multiline_infill: true,
            has_abi_or_struct_constraints: false,
            egm_tension: 0.10,
            span_tokens: 16,
        };
        match gov.decide_mode(&multiline) {
            HemisphereMode::BicameralDiffusionToCausal {
                denoise_steps,
                ast_skeleton_only,
            } => {
                assert!((4..=6).contains(&denoise_steps));
                assert!(ast_skeleton_only);
            }
            HemisphereMode::CausalFastPath => panic!("expected bicameral diffusion"),
        }

        let abi_complex = BicameralTaskSignal {
            is_multiline_infill: true,
            has_abi_or_struct_constraints: true,
            egm_tension: 0.72,
            span_tokens: 64,
        };
        assert_eq!(
            gov.decide_mode(&abi_complex),
            HemisphereMode::BicameralDiffusionToCausal {
                denoise_steps: 6,
                ast_skeleton_only: true,
            }
        );

        let tension_trigger = BicameralTaskSignal {
            is_multiline_infill: false,
            has_abi_or_struct_constraints: false,
            egm_tension: 0.35,
            span_tokens: 10,
        };
        match gov.decide_mode(&tension_trigger) {
            HemisphereMode::BicameralDiffusionToCausal { denoise_steps, .. } => {
                assert!((4..=6).contains(&denoise_steps));
            }
            HemisphereMode::CausalFastPath => panic!("expected tension threshold trigger"),
        }

        // Compose cleanly with WorldModelCritic FailureMode.
        let low_signal = BicameralTaskSignal::default();
        assert_eq!(
            gov.decide_mode_with_critic(&low_signal, FailureMode::Clean),
            HemisphereMode::CausalFastPath
        );
        match gov.decide_mode_with_critic(&low_signal, FailureMode::CompileError) {
            HemisphereMode::BicameralDiffusionToCausal { denoise_steps, .. } => {
                assert!((4..=6).contains(&denoise_steps));
            }
            HemisphereMode::CausalFastPath => panic!("expected critic failure mode escalation"),
        }
    }

    #[test]
    fn fsm_clamped_denoising_repairs_struct_span_against_adversarial_logits() {
        let vocab_size = 128;
        // Boundary anchors: [10, 11] prefix and [90, 91] suffix.
        let initial_tokens = vec![
            10,
            11,
            MASK_TOKEN_ID,
            MASK_TOKEN_ID,
            MASK_TOKEN_ID,
            MASK_TOKEN_ID,
            90,
            91,
        ];
        let locked_boundary = vec![true, true, false, false, false, false, true, true];
        let mut canvas = BicameralCanvas::new(initial_tokens, locked_boundary);

        // Legal ABI/struct field tokens for inner positions 2..6.
        let expected = [20u32, 31u32, 42u32, 53u32];
        let allowed_bitmasks = vec![
            Vec::new(),
            Vec::new(),
            bitmask_from_allowed(&[20, 21], vocab_size),
            bitmask_from_allowed(&[30, 31], vocab_size),
            bitmask_from_allowed(&[42], vocab_size),
            bitmask_from_allowed(&[53, 54], vocab_size),
            Vec::new(),
            Vec::new(),
        ];

        let result = run_fsm_clamped_denoising(
            &mut canvas,
            &allowed_bitmasks,
            5,
            0.75,
            |tokens, _step_t, _total_steps| {
                // Verify locked boundaries remain bit-identical at every step.
                assert_eq!(tokens[0], 10);
                assert_eq!(tokens[1], 11);
                assert_eq!(tokens[6], 90);
                assert_eq!(tokens[7], 91);

                let mut all_logits = Vec::with_capacity(tokens.len());
                let mut tensions = vec![0.10; tokens.len()];
                tensions[0] = 0.99;
                tensions[7] = 0.99;

                for pos in 0..tokens.len() {
                    let mut logits = vec![-5.0f32; vocab_size];
                    // Adversarial +50.0 logit on illegal tokens (e.g. token 5, 7, 99).
                    logits[5] = 50.0;
                    logits[7] = 50.0;
                    logits[99] = 50.0;
                    if (2..6).contains(&pos) {
                        logits[expected[pos - 2] as usize] = 3.5;
                    }
                    all_logits.push(logits);
                }

                (all_logits, tensions)
            },
        );

        assert!(result.steps_executed <= 6);
        assert_eq!(result.steps_executed, 5);
        assert_eq!(result.intermediate_fsm_violations, 0);
        assert_eq!(result.remaining_masked, 0);
        assert!(result.fsm_violations_prevented > 0);
        assert!(result.fsm_clamps_applied > 0);
        assert_eq!(
            result.final_tokens,
            vec![10, 11, 20, 31, 42, 53, 90, 91]
        );
    }

    #[test]
    fn fsm_clamped_denoising_remasks_on_tension_spike_and_preserves_boundaries() {
        let vocab_size = 128;
        let initial_tokens = vec![
            1,
            MASK_TOKEN_ID,
            MASK_TOKEN_ID,
            MASK_TOKEN_ID,
            9,
        ];
        let locked_boundary = vec![true, false, false, false, true];
        let mut canvas = BicameralCanvas::new(initial_tokens, locked_boundary);

        let allowed_bitmasks = vec![
            Vec::new(),
            bitmask_from_allowed(&[12, 14], vocab_size),
            bitmask_from_allowed(&[22, 23], vocab_size),
            bitmask_from_allowed(&[32, 33], vocab_size),
            Vec::new(),
        ];

        let mut observed_remasked_at_step2 = false;

        let result = run_fsm_clamped_denoising(
            &mut canvas,
            &allowed_bitmasks,
            4,
            0.50,
            |tokens, step_t, _total_steps| {
                // Locked anchors must never change.
                assert_eq!(tokens[0], 1);
                assert_eq!(tokens[4], 9);

                if step_t == 2 && tokens[1] == MASK_TOKEN_ID {
                    observed_remasked_at_step2 = true;
                }

                let mut all_logits = vec![vec![-4.0f32; vocab_size]; tokens.len()];
                let mut tensions = vec![0.10f32; tokens.len()];

                // Illegal token gets +50.0 everywhere.
                for logits in &mut all_logits {
                    logits[110] = 50.0;
                }

                if step_t == 4 {
                    // Highest confidence at slot 1 picks provisional token 12 first.
                    all_logits[1][12] = 6.0;
                    all_logits[1][14] = 1.0;
                    all_logits[2][22] = 2.0;
                    all_logits[2][23] = 1.8;
                    all_logits[3][32] = 1.5;
                    all_logits[3][33] = 1.4;
                } else if step_t == 3 {
                    // Slot 1 (now unmasked with 12) spikes in EGM tension > 0.50!
                    if tokens[1] == 12 {
                        tensions[1] = 0.92;
                    }
                    all_logits[1][14] = 5.0;
                    all_logits[2][22] = 4.0;
                    all_logits[2][23] = 0.5;
                    all_logits[3][32] = 3.0;
                    all_logits[3][33] = 0.5;
                } else {
                    // After remasking, slot 1 settles onto 14 with low tension.
                    all_logits[1][14] = 7.0;
                    all_logits[1][12] = 0.5;
                    all_logits[2][22] = 5.0;
                    all_logits[2][23] = 0.5;
                    all_logits[3][32] = 5.0;
                    all_logits[3][33] = 0.5;
                    tensions[1] = 0.08;
                }

                (all_logits, tensions)
            },
        );

        assert!(observed_remasked_at_step2, "slot 1 should be remasked for step t-1");
        assert!(result.total_remasks >= 1);
        assert_eq!(result.intermediate_fsm_violations, 0);
        assert_eq!(result.remaining_masked, 0);
        assert_eq!(result.final_tokens, vec![1, 14, 22, 32, 9]);
        assert!(result.steps_executed <= 6);
    }
}
