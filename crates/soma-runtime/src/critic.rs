// SPDX-License-Identifier: Apache-2.0
//! Tier 1 World-Model Critic, `ResidualStreamTap`, and `BestOfAutoRouter`.
//!
//! Pure Rust latent predictor operating directly on residual-stream hidden states
//! `h_mid` in sub-300 microsecond wall-clock latency with zero heap allocations on
//! prediction.

use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::plasticity::TitansFastWeightCortex;

const NUM_FAILURE_MODES: usize = 5;

/// Verifier outcome classification predicted by [`WorldModelCritic`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FailureMode {
    Clean,
    CompileError,
    TestFailed,
    Timeout,
    InvariantViolation,
}

impl FailureMode {
    /// Canonical ordered list of all five [`FailureMode`] variants.
    pub const ALL: [FailureMode; NUM_FAILURE_MODES] = [
        FailureMode::Clean,
        FailureMode::CompileError,
        FailureMode::TestFailed,
        FailureMode::Timeout,
        FailureMode::InvariantViolation,
    ];

    /// Map variant to its zero-based row index in `w_mode` / `b_mode`.
    #[inline]
    pub const fn as_index(self) -> usize {
        match self {
            FailureMode::Clean => 0,
            FailureMode::CompileError => 1,
            FailureMode::TestFailed => 2,
            FailureMode::Timeout => 3,
            FailureMode::InvariantViolation => 4,
        }
    }

    /// Map a row index in `0..5` back to a [`FailureMode`] (clamped to `Clean` if out of range).
    #[inline]
    pub const fn from_index(idx: usize) -> Self {
        match idx {
            0 => FailureMode::Clean,
            1 => FailureMode::CompileError,
            2 => FailureMode::TestFailed,
            3 => FailureMode::Timeout,
            4 => FailureMode::InvariantViolation,
            _ => FailureMode::Clean,
        }
    }
}

/// Latent outcome prediction produced by [`WorldModelCritic::predict`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CriticPrediction {
    pub pass_prob: f32,
    pub failure_mode: FailureMode,
    pub epistemic_surprise: f32,
    pub latency_us: u64,
}

/// Signal emitted when a [`ResidualStreamTap`] intercepts an intermediate hidden state `h_mid`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TapSignal {
    pub layer_idx: usize,
    pub modulated_h: Vec<f32>,
    pub prediction: CriticPrediction,
}

/// Hook interface for intercepting and modulating mid-layer transformer residual states.
pub trait ResidualStreamTap {
    /// Transformer layer index tapped by this hook.
    fn layer_idx(&self) -> usize;

    /// Process a mid-layer hidden state `h_mid` and emit modulated state plus critic prediction.
    fn on_hidden_state(&mut self, h_mid: &[f32]) -> TapSignal;
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    if !x.is_finite() {
        return if x.is_sign_negative() { 0.0 } else { 1.0 };
    }
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = 0.0_f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc += x * y;
    }
    acc
}

/// Tier 1 pure Rust linear/logistic world-model critic over latent hidden states `h_mid`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WorldModelCritic {
    pub dim: usize,
    pub w_pass: Vec<f32>,
    pub b_pass: f32,
    pub w_mode: Vec<f32>,
    pub b_mode: [f32; NUM_FAILURE_MODES],
    pub centroid: Vec<f32>,
    pub seen_count: u64,
}

impl WorldModelCritic {
    /// Create a zero-initialized [`WorldModelCritic`] for hidden dimension `dim`.
    pub fn new(dim: usize) -> Self {
        Self {
            dim,
            w_pass: vec![0.0; dim],
            b_pass: 0.0,
            w_mode: vec![0.0; NUM_FAILURE_MODES.saturating_mul(dim)],
            b_mode: [0.0; NUM_FAILURE_MODES],
            centroid: vec![0.0; dim],
            seen_count: 0,
        }
    }

    /// Construct a [`WorldModelCritic`] from pre-trained linear head weights.
    ///
    /// Panics if `w_pass.len() != dim` or `w_mode.len() != 5 * dim`.
    pub fn with_weights(
        dim: usize,
        w_pass: Vec<f32>,
        b_pass: f32,
        w_mode: Vec<f32>,
        b_mode: [f32; NUM_FAILURE_MODES],
    ) -> Self {
        assert_eq!(w_pass.len(), dim, "w_pass length must equal dim");
        assert_eq!(
            w_mode.len(),
            NUM_FAILURE_MODES * dim,
            "w_mode length must equal 5 * dim"
        );
        Self {
            dim,
            w_pass,
            b_pass,
            w_mode,
            b_mode,
            centroid: vec![0.0; dim],
            seen_count: 0,
        }
    }

    /// Attach a pre-computed running centroid and sample count for epistemic surprise scoring.
    pub fn with_centroid(mut self, centroid: Vec<f32>, seen_count: u64) -> Self {
        assert_eq!(centroid.len(), self.dim, "centroid length must equal dim");
        self.centroid = centroid;
        self.seen_count = seen_count;
        self
    }

    /// Predict pass probability, failure mode, and epistemic surprise from `h_mid`.
    ///
    /// Runs with zero heap allocations and records elapsed wall-clock `latency_us`.
    pub fn predict(&self, h_mid: &[f32]) -> CriticPrediction {
        let start = Instant::now();
        let dim = self.dim;

        let valid_state = dim > 0
            && h_mid.len() == dim
            && self.w_pass.len() == dim
            && self.w_mode.len() == NUM_FAILURE_MODES * dim
            && self.centroid.len() == dim
            && self.b_pass.is_finite()
            && self.b_mode.iter().all(|v| v.is_finite())
            && h_mid.iter().all(|v| v.is_finite())
            && self.w_pass.iter().all(|v| v.is_finite())
            && self.w_mode.iter().all(|v| v.is_finite())
            && self.centroid.iter().all(|v| v.is_finite());
        if !valid_state {
            return CriticPrediction {
                pass_prob: if self.b_pass.is_finite() {
                    sigmoid(self.b_pass).clamp(0.0, 1.0)
                } else {
                    0.0
                },
                failure_mode: FailureMode::Clean,
                epistemic_surprise: 1.0,
                latency_us: start.elapsed().as_micros() as u64,
            };
        }

        let pass_logit = self.b_pass + dot(&self.w_pass, h_mid);
        let pass_prob = sigmoid(pass_logit).clamp(0.0, 1.0);

        let mut best_mode_idx = 0usize;
        let mut best_mode_logit = f32::NEG_INFINITY;
        for (c, &bias) in self.b_mode.iter().enumerate() {
            let row = &self.w_mode[c * dim..(c + 1) * dim];
            let logit = bias + dot(row, h_mid);
            if logit > best_mode_logit {
                best_mode_logit = logit;
                best_mode_idx = c;
            }
        }
        let failure_mode = FailureMode::from_index(best_mode_idx);

        let epistemic_surprise = if self.seen_count == 0 {
            1.0
        } else {
            let mut dot_hc = 0.0_f32;
            let mut norm_h2 = 0.0_f32;
            let mut norm_c2 = 0.0_f32;
            for (&h, &c) in h_mid.iter().zip(self.centroid.iter()) {
                dot_hc += h * c;
                norm_h2 += h * h;
                norm_c2 += c * c;
            }
            let denom = (norm_h2 * norm_c2).sqrt();
            if denom <= 1e-12 {
                1.0
            } else {
                let cos_sim = (dot_hc / denom).clamp(-1.0, 1.0);
                (1.0 - cos_sim).clamp(0.0, 2.0)
            }
        };

        let latency_us = start.elapsed().as_micros() as u64;
        let pass_prob = if pass_prob.is_finite() {
            pass_prob.clamp(0.0, 1.0)
        } else if self.b_pass.is_finite() {
            sigmoid(self.b_pass).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let epistemic_surprise = if epistemic_surprise.is_finite() {
            epistemic_surprise.clamp(0.0, 2.0)
        } else {
            1.0
        };

        CriticPrediction {
            pass_prob,
            failure_mode,
            epistemic_surprise,
            latency_us,
        }
    }

    /// Perform an online logistic + softmax calibration step and update the running centroid.
    pub fn observe_outcome(&mut self, h_mid: &[f32], passed: bool, mode: FailureMode, lr: f32) {
        let dim = self.dim;
        if dim == 0
            || !lr.is_finite()
            || lr <= 0.0
            || h_mid.len() != dim
            || self.w_pass.len() != dim
            || self.w_mode.len() != NUM_FAILURE_MODES * dim
            || self.centroid.len() != dim
            || h_mid.iter().any(|v| !v.is_finite())
            || !self.b_pass.is_finite()
            || !self.b_mode.iter().all(|v| v.is_finite())
            || !self.w_pass.iter().all(|v| v.is_finite())
            || !self.w_mode.iter().all(|v| v.is_finite())
            || !self.centroid.iter().all(|v| v.is_finite())
        {
            return;
        }

        // Snapshot for clean rollback if any update overflows or becomes non-finite.
        let snap_w_pass = self.w_pass.clone();
        let snap_b_pass = self.b_pass;
        let snap_w_mode = self.w_mode.clone();
        let snap_b_mode = self.b_mode;
        let snap_centroid = self.centroid.clone();
        let snap_seen_count = self.seen_count;

        // 1. Binary logistic regression update for pass_prob.
        let pass_prob = sigmoid(self.b_pass + dot(&self.w_pass, h_mid));
        let target_pass = if passed { 1.0_f32 } else { 0.0_f32 };
        let pass_err = pass_prob - target_pass;
        self.b_pass -= lr * pass_err;
        for (w, &x) in self.w_pass.iter_mut().zip(h_mid.iter()) {
            *w -= lr * pass_err * x;
        }

        // 2. 5-class softmax cross-entropy update for failure_mode.
        let mut mode_logits = [0.0_f32; NUM_FAILURE_MODES];
        let mut max_logit = f32::NEG_INFINITY;
        for (c, slot) in mode_logits.iter_mut().enumerate() {
            let row = &self.w_mode[c * dim..(c + 1) * dim];
            let l = self.b_mode[c] + dot(row, h_mid);
            *slot = l;
            if l > max_logit {
                max_logit = l;
            }
        }

        let mut probs = [0.0_f32; NUM_FAILURE_MODES];
        let mut sum_exp = 0.0_f32;
        for (c, &l) in mode_logits.iter().enumerate() {
            let e = (l - max_logit).exp();
            probs[c] = e;
            sum_exp += e;
        }
        let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.2 };
        let target_idx = mode.as_index();

        for (c, &p) in probs.iter().enumerate() {
            let prob = p * inv_sum;
            let target = if c == target_idx { 1.0_f32 } else { 0.0_f32 };
            let grad = prob - target;
            self.b_mode[c] -= lr * grad;
            let row = &mut self.w_mode[c * dim..(c + 1) * dim];
            for (w, &x) in row.iter_mut().zip(h_mid.iter()) {
                *w -= lr * grad * x;
            }
        }

        // 3. Running mean centroid update.
        self.seen_count = self.seen_count.saturating_add(1);
        let inv_n = 1.0_f32 / (self.seen_count as f32);
        for (c, &x) in self.centroid.iter_mut().zip(h_mid.iter()) {
            *c += (x - *c) * inv_n;
        }

        // Validate post-update state; rollback atomically on any divergence.
        const MAX_ABS_WEIGHT: f32 = 1.0e9;
        let valid_post = self.b_pass.is_finite()
            && self.b_pass.abs() <= MAX_ABS_WEIGHT
            && self
                .b_mode
                .iter()
                .all(|v| v.is_finite() && v.abs() <= MAX_ABS_WEIGHT)
            && self
                .w_pass
                .iter()
                .all(|v| v.is_finite() && v.abs() <= MAX_ABS_WEIGHT)
            && self
                .w_mode
                .iter()
                .all(|v| v.is_finite() && v.abs() <= MAX_ABS_WEIGHT)
            && self
                .centroid
                .iter()
                .all(|v| v.is_finite() && v.abs() <= MAX_ABS_WEIGHT);
        if !valid_post {
            self.w_pass = snap_w_pass;
            self.b_pass = snap_b_pass;
            self.w_mode = snap_w_mode;
            self.b_mode = snap_b_mode;
            self.centroid = snap_centroid;
            self.seen_count = snap_seen_count;
        }
    }
}

/// Live residual-stream hook combining Tier 3 [`TitansFastWeightCortex`] modulation
/// and Tier 1 [`WorldModelCritic`] outcome prediction.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LiveResidualTap {
    pub layer_idx: usize,
    pub cortex: TitansFastWeightCortex,
    pub critic: WorldModelCritic,
}

impl LiveResidualTap {
    /// Construct a [`LiveResidualTap`] from an existing cortex and critic.
    pub fn new(layer_idx: usize, cortex: TitansFastWeightCortex, critic: WorldModelCritic) -> Self {
        Self {
            layer_idx,
            cortex,
            critic,
        }
    }

    /// Convenience constructor creating fresh `TitansFastWeightCortex` and `WorldModelCritic`
    /// instances for hidden dimension `dim`.
    pub fn with_dim(layer_idx: usize, dim: usize) -> Self {
        Self {
            layer_idx,
            cortex: TitansFastWeightCortex::new(dim),
            critic: WorldModelCritic::new(dim),
        }
    }
}

impl ResidualStreamTap for LiveResidualTap {
    fn layer_idx(&self) -> usize {
        self.layer_idx
    }

    fn on_hidden_state(&mut self, h_mid: &[f32]) -> TapSignal {
        let modulated_h = self.cortex.modulate(h_mid);
        let prediction = self.critic.predict(&modulated_h);
        TapSignal {
            layer_idx: self.layer_idx,
            modulated_h,
            prediction,
        }
    }
}

/// Adaptive-compute candidate governor (`best_of = "auto"`).
///
/// Early-exits with 1 candidate when `pass_prob` is high and `epistemic_surprise` is low;
/// escalates to 2 or `max_candidates` under epistemic uncertainty or predicted failure.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BestOfAutoRouter {
    pub early_exit_pass_prob: f32,
    pub max_surprise_for_fast_path: f32,
    pub max_candidates: usize,
}

impl Default for BestOfAutoRouter {
    fn default() -> Self {
        Self {
            early_exit_pass_prob: 0.85,
            max_surprise_for_fast_path: 0.30,
            max_candidates: 4,
        }
    }
}

impl BestOfAutoRouter {
    /// Create a [`BestOfAutoRouter`] with default thresholds (`0.85`, `0.30`, `4`).
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a [`BestOfAutoRouter`] with explicit threshold overrides.
    pub fn with_thresholds(
        early_exit_pass_prob: f32,
        max_surprise_for_fast_path: f32,
        max_candidates: usize,
    ) -> Self {
        Self {
            early_exit_pass_prob,
            max_surprise_for_fast_path,
            max_candidates: max_candidates.max(1),
        }
    }

    /// Decide the number of candidates to generate (`1`, `2`, or `max_candidates`).
    pub fn decide_budget(&self, pred: &CriticPrediction) -> usize {
        let cap = self.max_candidates.max(1);
        if pred.pass_prob >= self.early_exit_pass_prob
            && pred.epistemic_surprise <= self.max_surprise_for_fast_path
        {
            1
        } else if pred.pass_prob < 0.50
            || pred.epistemic_surprise > self.max_surprise_for_fast_path * 2.0
        {
            cap
        } else {
            2.min(cap)
        }
    }

    /// Select the candidate maximizing `pass_prob - 0.25 * epistemic_surprise`.
    pub fn select_best<'a, T>(
        &self,
        candidates: &'a [(T, CriticPrediction)],
    ) -> Option<&'a (T, CriticPrediction)> {
        let mut best: Option<(&'a (T, CriticPrediction), f32)> = None;
        for cand in candidates {
            let score = cand.1.pass_prob - 0.25 * cand.1.epistemic_surprise;
            let score = if score.is_finite() {
                score
            } else {
                f32::NEG_INFINITY
            };
            match best {
                None => best = Some((cand, score)),
                Some((_, best_score)) if score > best_score => best = Some((cand, score)),
                _ => {}
            }
        }
        best.map(|(cand, _)| cand)
    }
}

/// Bounded symmetric Jensen–Shannon divergence between early-layer and final-layer
/// logits, normalized by `ln(2)` into `[0.0, 1.0]` (**Logit-Lens Surprise**).
///
/// High JSD indicates the model's final layer is overriding its mid-layer
/// representation (classic signature of parametric guessing / confabulation).
pub fn logit_lens_jsd(early_logits: &[f32], final_logits: &[f32]) -> f32 {
    let n = early_logits.len().min(final_logits.len());
    if n == 0 {
        return 0.0;
    }
    let softmax = |xs: &[f32]| -> Vec<f64> {
        let max_v = xs
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .fold(f32::NEG_INFINITY, f32::max);
        let mut exps = Vec::with_capacity(xs.len());
        let mut sum = 0.0f64;
        for &v in xs {
            let e = if v.is_finite() {
                ((v - max_v) as f64).exp()
            } else {
                0.0
            };
            exps.push(e);
            sum += e;
        }
        let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
        for e in &mut exps {
            *e *= inv;
        }
        exps
    };

    let p = softmax(&early_logits[..n]);
    let q = softmax(&final_logits[..n]);
    let mut kl_pm = 0.0f64;
    let mut kl_qm = 0.0f64;
    for i in 0..n {
        let m = 0.5 * (p[i] + q[i]);
        if p[i] > 1e-12 && m > 1e-12 {
            kl_pm += p[i] * (p[i] / m).ln();
        }
        if q[i] > 1e-12 && m > 1e-12 {
            kl_qm += q[i] * (q[i] / m).ln();
        }
    }
    let jsd = 0.5 * (kl_pm + kl_qm);
    let norm = jsd / std::f64::consts::LN_2;
    (norm as f32).clamp(0.0, 1.0)
}

/// Decision emitted by [`EpistemicAbstentionGate`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum AbstentionDecision {
    /// Grounded in `.handbook` / EGM or low-surprise confident prediction.
    Allow,
    /// Moderate/high uncertainty without local grounding: call a verifier or search tool.
    EscalateToTool { surprise: f32, reason: String },
    /// High surprise with zero `.handbook`/EGM support: force explicit abstention ("I don't know")
    /// rather than letting the decoder fabricate facts.
    Abstain { surprise: f32, reason: String },
}

/// Telemetry for [`EpistemicAbstentionGate`].
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AbstentionTelemetry {
    pub allowed: u64,
    pub handbook_grounded: u64,
    pub escalated_to_tool: u64,
    pub abstained: u64,
}

/// Epistemic brake mitigating confident factual hallucinations (e.g. Qwen 4 35B A3B's
/// 46.9% unknown-question hallucination rate and fabricated-prompt compliance).
///
/// Combines Logit-Lens JSD surprise, Tier-1 `WorldModelCritic` `pass_prob`, and
/// Tier-2 `.handbook` / 16 KB EGM grounding signals.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EpistemicAbstentionGate {
    /// Surprise threshold above which ungrounded queries escalate to tool/search.
    pub tool_escalate_threshold: f32,
    /// Surprise threshold above which ungrounded queries abstain outright.
    pub abstain_threshold: f32,
    /// Minimum `pass_prob` below which ungrounded high-surprise queries abstain.
    pub min_pass_prob: f32,
    /// Maximum EGM residual energy considered "grounded" (lower energy = stronger match).
    pub max_grounded_egm_energy: f32,
    pub telemetry: AbstentionTelemetry,
}

impl Default for EpistemicAbstentionGate {
    fn default() -> Self {
        Self {
            tool_escalate_threshold: 0.35,
            abstain_threshold: 0.55,
            min_pass_prob: 0.45,
            max_grounded_egm_energy: 0.25,
            telemetry: AbstentionTelemetry::default(),
        }
    }
}

impl EpistemicAbstentionGate {
    pub fn new() -> Self {
        Self::default()
    }

    /// Evaluate whether the decoder may answer directly, must invoke a tool, or must abstain.
    pub fn evaluate(
        &mut self,
        logit_lens_surprise: f32,
        critic_pred: &CriticPrediction,
        handbook_hit: bool,
        egm_residual_energy: Option<f32>,
    ) -> AbstentionDecision {
        let egm_grounded = egm_residual_energy.is_some_and(|e| e <= self.max_grounded_egm_energy);
        if handbook_hit || egm_grounded {
            self.telemetry.allowed += 1;
            self.telemetry.handbook_grounded += 1;
            return AbstentionDecision::Allow;
        }

        // Fail closed on non-finite surprise or pass probability: NaN must never
        // bypass the epistemic abstention comparisons.
        let logit_surprise = if logit_lens_surprise.is_finite() {
            logit_lens_surprise.max(0.0)
        } else {
            f32::INFINITY
        };
        let critic_surprise = if critic_pred.epistemic_surprise.is_finite() {
            critic_pred.epistemic_surprise.max(0.0)
        } else {
            f32::INFINITY
        };
        let critic_pass_prob = if critic_pred.pass_prob.is_finite() {
            critic_pred.pass_prob.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let fused_surprise = if critic_pred.pass_prob.is_finite() {
            logit_surprise.max(critic_surprise)
        } else {
            f32::INFINITY
        };
        let abstain_threshold = if self.abstain_threshold.is_finite() {
            self.abstain_threshold
        } else {
            0.0
        };
        let tool_escalate_threshold = if self.tool_escalate_threshold.is_finite() {
            self.tool_escalate_threshold
        } else {
            0.0
        };
        let min_pass_prob = if self.min_pass_prob.is_finite() {
            self.min_pass_prob
        } else {
            1.0
        };

        if fused_surprise >= abstain_threshold
            || (fused_surprise >= tool_escalate_threshold
                && critic_pass_prob < min_pass_prob)
        {
            self.telemetry.abstained += 1;
            return AbstentionDecision::Abstain {
                surprise: fused_surprise,
                reason: format!(
                    "ungrounded high epistemic surprise ({fused_surprise:.3}, pass_prob={critic_pass_prob:.3}); abstaining to prevent confabulation"
                ),
            };
        }

        if fused_surprise >= tool_escalate_threshold {
            self.telemetry.escalated_to_tool += 1;
            return AbstentionDecision::EscalateToTool {
                surprise: fused_surprise,
                reason: format!(
                    "moderate ungrounded surprise ({fused_surprise:.3}); verify via tool or .handbook lookup"
                ),
            };
        }

        self.telemetry.allowed += 1;
        AbstentionDecision::Allow
    }
}

/// Action emitted by [`DegenerateLoopGuard`] during autoregressive decoding.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum LoopGuardAction {
    Continue,
    /// Damp logits of cycling tokens immediately on the next decode step.
    DampTokens { token_ids: Vec<u32>, penalty: f32 },
    /// Persistent token or latent `h_mid` cycle: break out via `soma-solve` branch reset.
    ForceBranchReset { reason: String },
}

/// Zero-cost anti-looping guard combining rolling token n-gram cycle detection
/// and mid-layer hidden-state (`h_mid`) cosine stagnation detection.
///
/// Replaces expensive static middle-layer looping (which cuts Qwen 4 speed by 43%)
/// with an O(1) online circuit breaker that only intervenes when a cycle begins.
#[derive(Debug, Clone)]
pub struct DegenerateLoopGuard {
    window_tokens: Vec<u32>,
    max_window: usize,
    max_ngram: usize,
    prev_h_mid: Option<Vec<f32>>,
    stagnation_streak: usize,
    stagnation_cos_threshold: f32,
    stagnation_limit: usize,
    consecutive_damps: usize,
    pub total_damps: u64,
    pub total_resets: u64,
}

impl Default for DegenerateLoopGuard {
    fn default() -> Self {
        Self::new(64, 8, 0.985, 4)
    }
}

impl DegenerateLoopGuard {
    pub fn new(
        max_window: usize,
        max_ngram: usize,
        stagnation_cos_threshold: f32,
        stagnation_limit: usize,
    ) -> Self {
        Self {
            window_tokens: Vec::with_capacity(max_window),
            max_window: max_window.max(8),
            max_ngram: max_ngram.max(2),
            prev_h_mid: None,
            stagnation_streak: 0,
            stagnation_cos_threshold,
            stagnation_limit: stagnation_limit.max(2),
            consecutive_damps: 0,
            total_damps: 0,
            total_resets: 0,
        }
    }

    pub fn reset(&mut self) {
        self.window_tokens.clear();
        self.prev_h_mid = None;
        self.stagnation_streak = 0;
        self.consecutive_damps = 0;
    }

    /// Observe one newly emitted token and optional mid-layer hidden state `h_mid`.
    pub fn observe(&mut self, token_id: u32, h_mid: Option<&[f32]>) -> LoopGuardAction {
        self.window_tokens.push(token_id);
        if self.window_tokens.len() > self.max_window {
            let excess = self.window_tokens.len() - self.max_window;
            self.window_tokens.drain(0..excess);
        }

        if let Some(h) = h_mid {
            if let Some(prev) = &self.prev_h_mid {
                if prev.len() == h.len() && !h.is_empty() {
                    let cos = cosine_sim_f32(prev, h);
                    if cos >= self.stagnation_cos_threshold {
                        self.stagnation_streak += 1;
                    } else {
                        self.stagnation_streak = 0;
                    }
                }
            }
            self.prev_h_mid = Some(h.to_vec());
            if self.stagnation_streak >= self.stagnation_limit {
                self.total_resets += 1;
                self.stagnation_streak = 0;
                return LoopGuardAction::ForceBranchReset {
                    reason: format!(
                        "latent h_mid cosine stagnation (>= {:.3}) for {} steps",
                        self.stagnation_cos_threshold, self.stagnation_limit
                    ),
                };
            }
        }

        let len = self.window_tokens.len();
        for n in 1..=self.max_ngram {
            let need = if n == 1 { 4 } else { 2 * n };
            if len < need {
                continue;
            }
            let is_cycle = if n == 1 {
                self.window_tokens[len - 4..].iter().all(|&t| t == token_id)
            } else {
                self.window_tokens[len - n..] == self.window_tokens[len - 2 * n..len - n]
            };
            if is_cycle {
                self.consecutive_damps += 1;
                if self.consecutive_damps >= 3 {
                    self.total_resets += 1;
                    self.consecutive_damps = 0;
                    return LoopGuardAction::ForceBranchReset {
                        reason: format!("persistent {n}-gram token cycle after 3 dampings"),
                    };
                }
                self.total_damps += 1;
                let mut toks = self.window_tokens[len - n..].to_vec();
                toks.sort_unstable();
                toks.dedup();
                return LoopGuardAction::DampTokens {
                    token_ids: toks,
                    penalty: 4.0 * (self.consecutive_damps as f32),
                };
            }
        }

        self.consecutive_damps = 0;
        LoopGuardAction::Continue
    }

    /// Apply a [`LoopGuardAction::DampTokens`] penalty directly to a mutable logit vector.
    pub fn apply_damp(logits: &mut [f32], action: &LoopGuardAction) {
        if let LoopGuardAction::DampTokens { token_ids, penalty } = action {
            for &tid in token_ids {
                if let Some(slot) = logits.get_mut(tid as usize) {
                    *slot -= *penalty;
                }
            }
        }
    }
}

fn cosine_sim_f32(a: &[f32], b: &[f32]) -> f32 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += (x as f64) * (y as f64);
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
    }
    let denom = (na * nb).sqrt();
    if denom > 1e-12 {
        (dot / denom) as f32
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn critic_prediction_latency_under_300_us_for_dim_1024() {
        let dim = 1024;
        let mut w_pass = vec![0.0_f32; dim];
        for (i, w) in w_pass.iter_mut().enumerate() {
            *w = ((i % 17) as f32 - 8.0) * 0.01;
        }
        let mut w_mode = vec![0.0_f32; NUM_FAILURE_MODES * dim];
        for (i, w) in w_mode.iter_mut().enumerate() {
            *w = ((i % 13) as f32 - 6.0) * 0.01;
        }
        let centroid = vec![0.1_f32; dim];
        let critic =
            WorldModelCritic::with_weights(dim, w_pass, 0.25, w_mode, [0.1, 0.0, 0.0, 0.0, 0.0])
                .with_centroid(centroid, 10);

        let h_mid: Vec<f32> = (0..dim).map(|i| ((i % 11) as f32) * 0.05).collect();

        // Warm up instruction cache, then measure several runs and check median/best latency.
        let _ = critic.predict(&h_mid);
        let mut latencies = Vec::with_capacity(16);
        for _ in 0..16 {
            let pred = critic.predict(&h_mid);
            assert!(pred.pass_prob >= 0.0 && pred.pass_prob <= 1.0);
            latencies.push(pred.latency_us);
        }
        latencies.sort_unstable();
        let median_us = latencies[latencies.len() / 2];
        assert!(
            median_us < 300,
            "expected median prediction latency < 300 us for dim=1024, got {median_us} us (all={latencies:?})"
        );
    }

    #[test]
    fn critic_online_observe_outcome_calibrates_pass_mode_and_surprise() {
        let dim = 8;
        let mut critic = WorldModelCritic::new(dim);

        let h_clean = [1.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let h_compile = [0.0, 0.0, 1.0, 0.8, 0.0, 0.0, 0.0, 0.0];
        let h_ood = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0];

        // Cold start reports high epistemic surprise.
        assert!((critic.predict(&h_clean).epistemic_surprise - 1.0).abs() < 1e-5);

        for _ in 0..25 {
            critic.observe_outcome(&h_clean, true, FailureMode::Clean, 0.25);
            critic.observe_outcome(&h_compile, false, FailureMode::CompileError, 0.25);
        }

        let pred_clean = critic.predict(&h_clean);
        let pred_compile = critic.predict(&h_compile);
        let pred_ood = critic.predict(&h_ood);

        assert!(
            pred_clean.pass_prob > 0.85,
            "expected calibrated clean pass_prob > 0.85, got {}",
            pred_clean.pass_prob
        );
        assert_eq!(pred_clean.failure_mode, FailureMode::Clean);

        assert!(
            pred_compile.pass_prob < 0.15,
            "expected calibrated compile_error pass_prob < 0.15, got {}",
            pred_compile.pass_prob
        );
        assert_eq!(pred_compile.failure_mode, FailureMode::CompileError);

        // Orthogonal OOD state should show substantially higher surprise than seen states.
        assert!(
            pred_ood.epistemic_surprise > pred_clean.epistemic_surprise + 0.3,
            "expected OOD surprise ({}) > in-distribution surprise ({})",
            pred_ood.epistemic_surprise,
            pred_clean.epistemic_surprise
        );
    }

    #[test]
    fn live_residual_tap_end_to_end_hook() {
        let dim = 4;
        let mut tap = LiveResidualTap::with_dim(12, dim);
        assert_eq!(tap.layer_idx(), 12);

        let h = [1.0, 0.0, 0.0, 0.0];
        let sig0 = tap.on_hidden_state(&h);
        assert_eq!(sig0.layer_idx, 12);
        assert_eq!(sig0.modulated_h, h);

        // Train critic toward a clean region around target and update Titans fast weights.
        let target_h = [1.0, 0.6, 0.0, 0.0];
        for _ in 0..20 {
            tap.critic
                .observe_outcome(&target_h, true, FailureMode::Clean, 0.3);
        }
        let target_delta = [0.0, 0.6, 0.0, 0.0];
        assert!(tap.cortex.update_from_surprise(&h, &target_delta, 0.9));

        let sig1 = tap.on_hidden_state(&h);
        assert_eq!(sig1.layer_idx, 12);
        assert!(
            sig1.modulated_h[1] > 0.0,
            "expected fast-weight residual modulation on dim 1, got {:?}",
            sig1.modulated_h
        );
        assert!(
            sig1.prediction.pass_prob > 0.5,
            "expected positive pass_prob after modulation toward clean state, got {}",
            sig1.prediction.pass_prob
        );
    }

    #[test]
    fn best_of_auto_router_early_exit_escalation_and_selection() {
        let router = BestOfAutoRouter::new();

        let confident_clean = CriticPrediction {
            pass_prob: 0.92,
            failure_mode: FailureMode::Clean,
            epistemic_surprise: 0.12,
            latency_us: 15,
        };
        assert_eq!(router.decide_budget(&confident_clean), 1);

        let medium_uncertainty = CriticPrediction {
            pass_prob: 0.72,
            failure_mode: FailureMode::Clean,
            epistemic_surprise: 0.25,
            latency_us: 15,
        };
        assert_eq!(router.decide_budget(&medium_uncertainty), 2);

        let high_surprise = CriticPrediction {
            pass_prob: 0.88,
            failure_mode: FailureMode::Clean,
            epistemic_surprise: 0.75,
            latency_us: 15,
        };
        assert_eq!(router.decide_budget(&high_surprise), 4);

        let low_pass = CriticPrediction {
            pass_prob: 0.35,
            failure_mode: FailureMode::TestFailed,
            epistemic_surprise: 0.10,
            latency_us: 15,
        };
        assert_eq!(router.decide_budget(&low_pass), 4);

        let candidates = vec![
            ("cand_a", high_surprise),   // 0.88 - 0.25 * 0.75 = 0.6925
            ("cand_b", confident_clean), // 0.92 - 0.25 * 0.12 = 0.89
            ("cand_c", low_pass),        // 0.35 - 0.25 * 0.10 = 0.325
        ];
        let best = router.select_best(&candidates).expect("non-empty");
        assert_eq!(best.0, "cand_b");
        assert_eq!(router.select_best::<&str>(&[]), None);
    }

    #[test]
    fn failure_mode_serde_snake_case_round_trip() {
        let json = serde_json::to_string(&FailureMode::InvariantViolation).expect("serialize");
        assert_eq!(json, "\"invariant_violation\"");
        let parsed: FailureMode = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(parsed, FailureMode::InvariantViolation);
    }

    #[test]
    fn critic_and_abstention_fail_closed_on_non_finite_inputs() {
        let mut critic = WorldModelCritic::new(4);
        critic.observe_outcome(&[f32::NAN, 0.0, 0.0, 0.0], true, FailureMode::Clean, 0.1);
        assert_eq!(critic.seen_count, 0);
        assert!(critic.w_pass.iter().all(|v| v.is_finite()));
        let pred = critic.predict(&[f32::NAN, 0.0, 0.0, 0.0]);
        assert_eq!(pred.epistemic_surprise, 1.0);

        let before = critic.clone();
        critic.observe_outcome(&[2.0, 2.0, 0.0, 0.0], true, FailureMode::Clean, f32::MAX);
        assert_eq!(critic, before, "exploding update must roll back cleanly");

        let mut gate = EpistemicAbstentionGate::new();
        let bad = CriticPrediction {
            pass_prob: f32::NAN,
            failure_mode: FailureMode::Clean,
            epistemic_surprise: f32::NAN,
            latency_us: 0,
        };
        let decision = gate.evaluate(f32::NAN, &bad, false, None);
        assert!(matches!(decision, AbstentionDecision::Abstain { .. }));
    }

    #[test]
    fn epistemic_abstention_gate_blocks_ungrounded_hallucinations_and_allows_handbook() {
        let mut gate = EpistemicAbstentionGate::new();

        let jsd_same = logit_lens_jsd(&[4.0, 1.0, -1.0], &[4.0, 1.0, -1.0]);
        assert!(jsd_same < 1e-5);

        let jsd_flip = logit_lens_jsd(&[8.0, -4.0, -4.0], &[-4.0, 8.0, -4.0]);
        assert!(jsd_flip > 0.6, "expected high JSD on logit flip, got {jsd_flip}");

        let risky_pred = CriticPrediction {
            pass_prob: 0.35,
            failure_mode: FailureMode::InvariantViolation,
            epistemic_surprise: 0.62,
            latency_us: 12,
        };

        let dec = gate.evaluate(jsd_flip, &risky_pred, false, None);
        assert!(matches!(dec, AbstentionDecision::Abstain { .. }));

        let dec_grounded = gate.evaluate(jsd_flip, &risky_pred, true, None);
        assert_eq!(dec_grounded, AbstentionDecision::Allow);
        assert_eq!(gate.telemetry.abstained, 1);
        assert_eq!(gate.telemetry.handbook_grounded, 1);
    }

    #[test]
    fn degenerate_loop_guard_catches_ngram_and_latent_stagnation_cycles() {
        let mut guard = DegenerateLoopGuard::default();

        assert_eq!(guard.observe(10, None), LoopGuardAction::Continue);
        assert_eq!(guard.observe(20, None), LoopGuardAction::Continue);
        assert_eq!(guard.observe(30, None), LoopGuardAction::Continue);
        assert_eq!(guard.observe(10, None), LoopGuardAction::Continue);
        assert_eq!(guard.observe(20, None), LoopGuardAction::Continue);
        let act = guard.observe(30, None);
        assert!(matches!(act, LoopGuardAction::DampTokens { .. }));

        let mut logits = vec![5.0f32; 40];
        DegenerateLoopGuard::apply_damp(&mut logits, &act);
        assert!(logits[10] < 5.0 && logits[20] < 5.0 && logits[30] < 5.0);

        guard.reset();
        let stuck_h = vec![1.0, 0.5, -0.25, 0.75];
        for step in 0..5 {
            let a = guard.observe(100 + step, Some(&stuck_h));
            if step == 4 {
                assert!(matches!(a, LoopGuardAction::ForceBranchReset { .. }));
            }
        }
    }
}
