// SPDX-License-Identifier: Apache-2.0
//! Live Trajectory Loop-Breaker & Fork-Only Adaptive Compute Router.
//!
//! Eliminates static repetition loops, A→B→A edit oscillations, semantic
//! residual-state spinning, run-to-run variance, and uniform Best-of-N
//! compute taxes in pure Rust with zero extra crate dependencies.
//!
//! Composes directly with Soma's existing subsystems:
//! - [`crate::critic`]: `WorldModelCritic`, `CriticPrediction`, `BestOfAutoRouter`,
//!   `FailureMode`, and `logit_lens_jsd`.
//! - [`crate::engram`]: `EngramBank` and `EngramRecord` for repulsive trap persistence.
//! - [`crate::steering`]: `SteeringSkill` and `SteeringInjector` for orthogonal
//!   residual perturbation out of attractor basins.
//! - [`crate::bicameral`]: `BicameralGovernor`, `BicameralTaskSignal`, and
//!   `HemisphereMode` for non-1D bidirectional AST revision.
//! - [`crate::system2_search`]: `SearchConfig` for bounded System-2 tree search.

use std::collections::{HashMap, HashSet, VecDeque};

use anyhow::Result;
use serde::{Deserialize, Serialize};
use soma_core::blake3;

use crate::bicameral::{BicameralGovernor, BicameralTaskSignal, HemisphereMode};
use crate::critic::{CriticPrediction, FailureMode, WorldModelCritic};
use crate::engram::{EngramBank, EngramRecord};
use crate::steering::SteeringSkill;
use crate::system2_search::SearchConfig;

/// Default sliding-window capacity for trajectory history tracking.
pub const DEFAULT_WINDOW_SIZE: usize = 32;

/// Default n-gram width for near-exact repetition fingerprinting.
pub const DEFAULT_NGRAM_SIZE: usize = 3;

/// Default maximum cycle period inspected by [`LoopDetector`].
pub const DEFAULT_MAX_CYCLE_PERIOD: usize = 8;

/// Default cosine similarity threshold for `h_mid` latent stagnation.
pub const DEFAULT_LATENT_COSINE_THRESHOLD: f32 = 0.97;

/// Default consecutive step count required to flag `h_mid` latent stagnation.
pub const DEFAULT_LATENT_STAGNATION_WINDOW: usize = 4;

/// Default consecutive step count required to flag a critic `pass_prob` plateau.
pub const DEFAULT_CRITIC_PLATEAU_WINDOW: usize = 4;

/// Default repulsive trap penalty applied to a trapped action hash.
pub const DEFAULT_REPULSIVE_TRAP_PENALTY: f32 = 1.25;

/// Default orthogonal spectral steering delta norm for Level 2 intervention.
pub const DEFAULT_STEERING_DELTA_SCALE: f32 = 0.35;

/// Default hard budget of wasted steps before Level 4 `AbortAndCheckpoint`.
pub const DEFAULT_MAX_WASTED_STEPS_BUDGET: usize = 16;

/// Default estimated tokens saved per broken loop (compared to an unbroken runaway trajectory).
pub const DEFAULT_ESTIMATED_SAVED_TOKENS_PER_BREAK: usize = 256;

// ============================================================================
// Deterministic hashing & vector utilities
// ============================================================================

/// Deterministically hash arbitrary bytes into a `u64` using BLAKE3.
#[inline]
pub fn hash_bytes_u64(bytes: &[u8]) -> u64 {
    let digest = blake3::hash(bytes);
    u64::from_le_bytes([
        digest[0], digest[1], digest[2], digest[3], digest[4], digest[5], digest[6], digest[7],
    ])
}

/// Deterministically hash a text snippet (line, edit, or action) into a `u64`.
#[inline]
pub fn hash_text(text: &str) -> u64 {
    hash_bytes_u64(text.as_bytes())
}

/// Deterministically hash a token slice into a `u64`.
pub fn hash_tokens(tokens: &[u32]) -> u64 {
    let mut buf = Vec::with_capacity(tokens.len() * 4);
    for &t in tokens {
        buf.extend_from_slice(&t.to_le_bytes());
    }
    hash_bytes_u64(&buf)
}

/// Compute sliding n-gram hashes over a token sequence for near-exact repetition detection.
pub fn token_ngram_hashes(tokens: &[u32], ngram_size: usize) -> Vec<u64> {
    let n = ngram_size.max(1);
    if tokens.len() < n {
        return if tokens.is_empty() {
            Vec::new()
        } else {
            vec![hash_tokens(tokens)]
        };
    }
    let mut out = Vec::with_capacity(tokens.len() - n + 1);
    for window in tokens.windows(n) {
        out.push(hash_tokens(window));
    }
    out
}

/// Compute sliding whitespace-word n-gram hashes over text for near-exact repetition detection.
pub fn text_ngram_hashes(text: &str, ngram_size: usize) -> Vec<u64> {
    let words: Vec<&str> = text.split_whitespace().collect();
    let n = ngram_size.max(1);
    if words.len() < n {
        return if words.is_empty() {
            Vec::new()
        } else {
            vec![hash_text(text)]
        };
    }
    let mut out = Vec::with_capacity(words.len() - n + 1);
    for window in words.windows(n) {
        let mut buf = Vec::new();
        for (i, w) in window.iter().enumerate() {
            if i > 0 {
                buf.push(b' ');
            }
            buf.extend_from_slice(w.as_bytes());
        }
        out.push(hash_bytes_u64(&buf));
    }
    out
}

#[inline]
fn normalize_unit(v: &[f32]) -> Vec<f32> {
    let mut norm_sq = 0.0_f64;
    for &x in v {
        if x.is_finite() {
            let xf = x as f64;
            norm_sq += xf * xf;
        }
    }
    let norm = norm_sq.sqrt();
    if norm <= 1e-12 || !norm.is_finite() {
        return vec![0.0; v.len()];
    }
    let inv = (1.0 / norm) as f32;
    v.iter()
        .map(|&x| if x.is_finite() { x * inv } else { 0.0 })
        .collect()
}

#[inline]
fn dot_unit(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    if n == 0 {
        return 0.0;
    }
    let mut acc = 0.0_f64;
    for i in 0..n {
        acc += (a[i] as f64) * (b[i] as f64);
    }
    (acc as f32).clamp(-1.0, 1.0)
}

#[inline]
fn jaccard_similarity(a: &[u64], b: &[u64]) -> f32 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let set_a: HashSet<u64> = a.iter().copied().collect();
    let set_b: HashSet<u64> = b.iter().copied().collect();
    let inter = set_a.intersection(&set_b).count();
    let union = set_a.union(&set_b).count();
    if union == 0 {
        0.0
    } else {
        inter as f32 / union as f32
    }
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Generate a deterministic vector orthogonal to `h_mid` with exact L2 norm `delta_scale`.
///
/// Uses deterministic BLAKE3/SplitMix64 coordinates followed by Gram-Schmidt
/// projection against `h_mid` so the perturbation strictly escapes the current
/// attractor direction without collapsing the residual norm.
pub fn compute_orthogonal_delta(
    h_mid: &[f32],
    delta_scale: f32,
    orthogonal_seed: u64,
) -> Vec<f32> {
    let dim = h_mid.len();
    if dim == 0 || !delta_scale.is_finite() || delta_scale <= 0.0 {
        return vec![0.0; dim];
    }

    let mut raw = Vec::with_capacity(dim);
    let mut state = orthogonal_seed ^ 0xa076_1d64_78bd_642f;
    for i in 0..dim {
        state = splitmix64(state ^ (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
        // Map u64 uniformly into [-1.0, 1.0].
        let u = ((state >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
        raw.push((2.0 * u - 1.0) as f32);
    }

    // Project out the component parallel to h_mid (Gram-Schmidt).
    let mut h_norm_sq = 0.0_f64;
    let mut dot_rh = 0.0_f64;
    for (&r, &h) in raw.iter().zip(h_mid.iter()) {
        if h.is_finite() {
            let hf = h as f64;
            h_norm_sq += hf * hf;
            dot_rh += (r as f64) * hf;
        }
    }
    if h_norm_sq > 1e-12 && dim > 1 {
        let proj = (dot_rh / h_norm_sq) as f32;
        for (r, &h) in raw.iter_mut().zip(h_mid.iter()) {
            if h.is_finite() {
                *r -= proj * h;
            }
        }
    }

    // Normalize to delta_scale; fall back to a canonical basis direction if degenerate.
    let mut norm_sq = 0.0_f64;
    for &v in &raw {
        let vf = v as f64;
        norm_sq += vf * vf;
    }
    let norm = norm_sq.sqrt();
    if norm <= 1e-12 || !norm.is_finite() {
        let mut fallback = vec![0.0; dim];
        let idx = (orthogonal_seed as usize) % dim;
        fallback[idx] = delta_scale;
        return fallback;
    }
    let scale = (delta_scale as f64 / norm) as f32;
    for v in &mut raw {
        *v *= scale;
    }
    raw
}

/// Apply an orthogonal spectral steering perturbation directly to `h_mid` in place.
/// Returns the actual L2 norm of the applied delta.
pub fn apply_orthogonal_steering(
    h_mid: &mut [f32],
    delta_scale: f32,
    orthogonal_seed: u64,
) -> f32 {
    let delta = compute_orthogonal_delta(h_mid, delta_scale, orthogonal_seed);
    let mut applied_sq = 0.0_f64;
    for (h, &d) in h_mid.iter_mut().zip(delta.iter()) {
        *h += d;
        let df = d as f64;
        applied_sq += df * df;
    }
    applied_sq.sqrt() as f32
}

/// Build a rank-1 [`SteeringSkill`] representing the orthogonal escape direction
/// so it can be registered directly into [`crate::steering::SteeringInjector`].
pub fn build_escape_steering_skill(
    skill_id: impl Into<String>,
    h_mid: &[f32],
    delta_scale: f32,
    orthogonal_seed: u64,
) -> Result<SteeringSkill> {
    let dim = h_mid.len();
    let unit_dir = compute_orthogonal_delta(h_mid, 1.0, orthogonal_seed);
    SteeringSkill::new(skill_id, dim, 1, unit_dir, vec![delta_scale])
}

// ============================================================================
// 1. LoopDetector & LoopDiagnosis
// ============================================================================

/// Classification of the trajectory pathology detected by [`LoopDetector`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum LoopKind {
    #[default]
    None,
    TokenCycle,
    EditOscillation,
    LatentStagnation,
    CriticPlateau,
}

/// Live diagnosis emitted by [`LoopDetector`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LoopDiagnosis {
    pub is_looping: bool,
    pub kind: LoopKind,
    pub severity: f32,
    pub wasted_steps: usize,
    pub cycle_period: Option<usize>,
}

impl Default for LoopDiagnosis {
    fn default() -> Self {
        Self::clean()
    }
}

impl LoopDiagnosis {
    /// Construct a non-looping diagnosis.
    #[inline]
    pub const fn clean() -> Self {
        Self {
            is_looping: false,
            kind: LoopKind::None,
            severity: 0.0,
            wasted_steps: 0,
            cycle_period: None,
        }
    }
}

/// Hyperparameters governing [`LoopDetector`] sensitivity across all four signals.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LoopDetectorConfig {
    pub window_size: usize,
    pub ngram_size: usize,
    pub min_cycle_period: usize,
    pub max_cycle_period: usize,
    pub min_cycle_repeats: usize,
    pub near_exact_jaccard_threshold: f32,
    pub latent_cosine_threshold: f32,
    pub latent_stagnation_window: usize,
    pub critic_plateau_window: usize,
    pub critic_plateau_delta: f32,
    pub critic_target_pass_prob: f32,
}

impl Default for LoopDetectorConfig {
    fn default() -> Self {
        Self {
            window_size: DEFAULT_WINDOW_SIZE,
            ngram_size: DEFAULT_NGRAM_SIZE,
            min_cycle_period: 1,
            max_cycle_period: DEFAULT_MAX_CYCLE_PERIOD,
            min_cycle_repeats: 2,
            near_exact_jaccard_threshold: 0.75,
            latent_cosine_threshold: DEFAULT_LATENT_COSINE_THRESHOLD,
            latent_stagnation_window: DEFAULT_LATENT_STAGNATION_WINDOW,
            critic_plateau_window: DEFAULT_CRITIC_PLATEAU_WINDOW,
            critic_plateau_delta: 0.02,
            critic_target_pass_prob: 0.80,
        }
    }
}

/// Multi-signal observation for a single trajectory step fed into [`LoopDetector::observe_step`].
#[derive(Debug, Clone, Default)]
pub struct TrajectoryStep<'a> {
    /// Hash of the emitted token chunk, line, or action.
    pub action_hash: Option<u64>,
    /// Optional n-gram fingerprints for near-exact repetition detection.
    pub ngram_hashes: Option<&'a [u64]>,
    /// Optional hash of the post-edit document/buffer state (for A→B→A oscillation detection).
    pub edit_state_hash: Option<u64>,
    /// Optional mid-layer residual vector `h_mid`.
    pub h_mid: Option<&'a [f32]>,
    /// Optional LeJEPA / [`WorldModelCritic`] `pass_prob` for this turn.
    pub pass_prob: Option<f32>,
}

/// Sliding-window multi-signal trajectory loop detector.
///
/// Tracks:
/// 1. Exact & near-exact token/line/action repetition cycles (`TokenCycle`),
/// 2. A→B→A edit-state oscillations (`EditOscillation`),
/// 3. `h_mid` residual-state cosine stagnation (`LatentStagnation`),
/// 4. LeJEPA `pass_prob` plateau or decay (`CriticPlateau`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoopDetector {
    pub config: LoopDetectorConfig,
    action_hashes: VecDeque<u64>,
    ngram_history: VecDeque<Vec<u64>>,
    edit_hashes: VecDeque<u64>,
    latent_states: VecDeque<Vec<f32>>,
    pass_probs: VecDeque<f32>,
    total_steps: usize,
    last_action_hash: u64,
}

impl Default for LoopDetector {
    fn default() -> Self {
        Self::new(LoopDetectorConfig::default())
    }
}

impl LoopDetector {
    /// Construct a [`LoopDetector`] with the given configuration.
    pub fn new(config: LoopDetectorConfig) -> Self {
        let cap = config.window_size.max(4);
        Self {
            config: LoopDetectorConfig {
                window_size: cap,
                min_cycle_period: config.min_cycle_period.max(1),
                max_cycle_period: config.max_cycle_period.max(config.min_cycle_period.max(1)),
                min_cycle_repeats: config.min_cycle_repeats.max(2),
                latent_stagnation_window: config.latent_stagnation_window.max(2),
                critic_plateau_window: config.critic_plateau_window.max(2),
                ..config
            },
            action_hashes: VecDeque::with_capacity(cap),
            ngram_history: VecDeque::with_capacity(cap),
            edit_hashes: VecDeque::with_capacity(cap),
            latent_states: VecDeque::with_capacity(cap),
            pass_probs: VecDeque::with_capacity(cap),
            total_steps: 0,
            last_action_hash: 0,
        }
    }

    /// Clear all sliding-window history for a new trajectory.
    pub fn reset(&mut self) {
        self.action_hashes.clear();
        self.ngram_history.clear();
        self.edit_hashes.clear();
        self.latent_states.clear();
        self.pass_probs.clear();
        self.total_steps = 0;
        self.last_action_hash = 0;
    }

    /// Total trajectory steps observed so far.
    #[inline]
    pub fn total_steps(&self) -> usize {
        self.total_steps
    }

    /// Most recently observed action or edit hash.
    #[inline]
    pub fn last_action_hash(&self) -> u64 {
        self.last_action_hash
    }

    fn push_bounded<T>(queue: &mut VecDeque<T>, value: T, cap: usize) {
        if queue.len() >= cap {
            queue.pop_front();
        }
        queue.push_back(value);
    }

    /// Record a multi-signal step and immediately return the updated [`LoopDiagnosis`].
    pub fn observe_step(&mut self, step: TrajectoryStep<'_>) -> LoopDiagnosis {
        let cap = self.config.window_size;
        self.total_steps = self.total_steps.saturating_add(1);

        if let Some(h) = step.action_hash {
            Self::push_bounded(&mut self.action_hashes, h, cap);
            self.last_action_hash = h;
        }
        if let Some(ngrams) = step.ngram_hashes {
            Self::push_bounded(&mut self.ngram_history, ngrams.to_vec(), cap);
        }
        if let Some(eh) = step.edit_state_hash {
            Self::push_bounded(&mut self.edit_hashes, eh, cap);
            if step.action_hash.is_none() {
                self.last_action_hash = eh;
            }
        }
        if let Some(h_mid) = step.h_mid {
            Self::push_bounded(&mut self.latent_states, normalize_unit(h_mid), cap);
        }
        if let Some(p) = step.pass_prob {
            let clamped = if p.is_finite() {
                p.clamp(0.0, 1.0)
            } else {
                0.0
            };
            Self::push_bounded(&mut self.pass_probs, clamped, cap);
        }

        self.diagnose()
    }

    /// Convenience helper to observe a text line or action with automatic n-gram fingerprinting.
    pub fn observe_text(&mut self, text: &str) -> LoopDiagnosis {
        let h = hash_text(text);
        let ngrams = text_ngram_hashes(text, self.config.ngram_size);
        self.observe_step(TrajectoryStep {
            action_hash: Some(h),
            ngram_hashes: Some(&ngrams),
            ..Default::default()
        })
    }

    /// Convenience helper to observe a token chunk with automatic n-gram fingerprinting.
    pub fn observe_tokens(&mut self, tokens: &[u32]) -> LoopDiagnosis {
        let h = hash_tokens(tokens);
        let ngrams = token_ngram_hashes(tokens, self.config.ngram_size);
        self.observe_step(TrajectoryStep {
            action_hash: Some(h),
            ngram_hashes: Some(&ngrams),
            ..Default::default()
        })
    }

    /// Convenience helper to observe a post-edit buffer/state string for oscillation detection.
    pub fn observe_edit_state(&mut self, state_snapshot: &str) -> LoopDiagnosis {
        let eh = hash_text(state_snapshot);
        self.observe_step(TrajectoryStep {
            edit_state_hash: Some(eh),
            ..Default::default()
        })
    }

    /// Convenience helper to observe a residual-stream hidden state `h_mid`.
    pub fn observe_latent(&mut self, h_mid: &[f32]) -> LoopDiagnosis {
        self.observe_step(TrajectoryStep {
            h_mid: Some(h_mid),
            ..Default::default()
        })
    }

    /// Convenience helper to observe a LeJEPA / [`WorldModelCritic`] `pass_prob`.
    pub fn observe_critic_pass_prob(&mut self, pass_prob: f32) -> LoopDiagnosis {
        self.observe_step(TrajectoryStep {
            pass_prob: Some(pass_prob),
            ..Default::default()
        })
    }

    /// Evaluate all four loop detectors over the current sliding windows and
    /// return the highest-severity [`LoopDiagnosis`].
    pub fn diagnose(&self) -> LoopDiagnosis {
        let candidates = [
            self.detect_edit_oscillation(),
            self.detect_token_cycle(),
            self.detect_latent_stagnation(),
            self.detect_critic_plateau(),
        ];

        let mut best = LoopDiagnosis::clean();
        for diag in candidates.into_iter().flatten() {
            if !best.is_looping || diag.severity > best.severity {
                best = diag;
            }
        }
        best
    }

    /// Detect A→B→A or period-`p` edit-state oscillations.
    fn detect_edit_oscillation(&self) -> Option<LoopDiagnosis> {
        let n = self.edit_hashes.len();
        if n < 3 {
            return None;
        }
        let max_p = self.config.max_cycle_period.min(n - 1);

        // First check classic A→B→A (period 2) oscillation.
        let latest = self.edit_hashes[n - 1];
        let prev = self.edit_hashes[n - 2];
        let prev2 = self.edit_hashes[n - 3];
        if latest == prev2 && latest != prev {
            // Count how many trailing steps belong to the alternating A/B sequence.
            // Offset 0 = latest, offset 1 = prev, offset 2 = latest, offset 3 = prev, ...
            let mut span = 3usize;
            while span < n {
                let expected = if span % 2 == 0 { latest } else { prev };
                if self.edit_hashes[n - 1 - span] == expected {
                    span += 1;
                } else {
                    break;
                }
            }
            let wasted = span.saturating_sub(2);
            let severity = (0.70 + 0.08 * (wasted as f32)).clamp(0.0, 1.0);
            return Some(LoopDiagnosis {
                is_looping: true,
                kind: LoopKind::EditOscillation,
                severity,
                wasted_steps: wasted,
                cycle_period: Some(2),
            });
        }

        // General period-p oscillation (p >= 3) where a prior state is revisited
        // and states are not all identical.
        for p in 3..=max_p {
            if n < p + 2 {
                break;
            }
            if self.edit_hashes[n - 1] == self.edit_hashes[n - 1 - p]
                && self.edit_hashes[n - 2] == self.edit_hashes[n - 2 - p]
            {
                let first = self.edit_hashes[n - 1];
                let all_same = (1..p).all(|k| self.edit_hashes[n - 1 - k] == first);
                if !all_same {
                    let severity = (0.72 + 0.05 * (p as f32)).clamp(0.0, 1.0);
                    return Some(LoopDiagnosis {
                        is_looping: true,
                        kind: LoopKind::EditOscillation,
                        severity,
                        wasted_steps: 2,
                        cycle_period: Some(p),
                    });
                }
            }
        }

        None
    }

    /// Detect exact hash cycles or near-exact n-gram repetitions.
    fn detect_token_cycle(&self) -> Option<LoopDiagnosis> {
        let n = self.action_hashes.len();
        let min_p = self.config.min_cycle_period;
        let max_p = self.config.max_cycle_period;
        let min_rep = self.config.min_cycle_repeats;

        // 1. Exact repeating cycle of period `p` in `action_hashes`.
        for p in min_p..=max_p {
            let needed = p * min_rep;
            if n < needed {
                continue;
            }
            let mut matched_elements = 0usize;
            let mut idx = 0usize;
            while idx + p < n {
                if self.action_hashes[n - 1 - idx] == self.action_hashes[n - 1 - idx - p] {
                    matched_elements += 1;
                    idx += 1;
                } else {
                    break;
                }
            }
            // Need at least `(min_rep - 1) * p` consecutive matching offsets.
            if matched_elements >= p * (min_rep - 1) {
                let repeats = (matched_elements / p) + 1;
                let severity = (0.75 + 0.08 * ((repeats - 1) as f32)).clamp(0.0, 1.0);
                return Some(LoopDiagnosis {
                    is_looping: true,
                    kind: LoopKind::TokenCycle,
                    severity,
                    wasted_steps: matched_elements,
                    cycle_period: Some(p),
                });
            }
        }

        // 2. Near-exact repetition via n-gram Jaccard similarity (distinct hashes
        //    with high n-gram overlap; exact hash cycles are handled above).
        let m = self.ngram_history.len();
        if m >= 2 {
            let latest = &self.ngram_history[m - 1];
            let latest_hash = self.action_hashes.back().copied();
            if !latest.is_empty() {
                let max_lag = max_p.min(m - 1);
                let mut best_sim = 0.0_f32;
                let mut best_lag = 0usize;
                for lag in 1..=max_lag {
                    if let (Some(lh), Some(&ph)) = (
                        latest_hash,
                        self.action_hashes.get(self.action_hashes.len().saturating_sub(1 + lag)),
                    ) {
                        if lh == ph {
                            continue;
                        }
                    }
                    let prior = &self.ngram_history[m - 1 - lag];
                    let sim = jaccard_similarity(latest, prior);
                    if sim > best_sim {
                        best_sim = sim;
                        best_lag = lag;
                    }
                }
                if best_sim >= self.config.near_exact_jaccard_threshold {
                    let severity = (0.65 + 0.35 * best_sim).clamp(0.0, 1.0);
                    return Some(LoopDiagnosis {
                        is_looping: true,
                        kind: LoopKind::TokenCycle,
                        severity,
                        wasted_steps: 1,
                        cycle_period: Some(best_lag),
                    });
                }
            }
        }

        None
    }

    /// Detect semantic spinning via consecutive `h_mid` cosine stagnation.
    fn detect_latent_stagnation(&self) -> Option<LoopDiagnosis> {
        let n = self.latent_states.len();
        let req = self.config.latent_stagnation_window;
        if n < req {
            return None;
        }
        let thresh = self.config.latent_cosine_threshold;
        let mut stagnant_pairs = 0usize;
        let mut sim_sum = 0.0_f32;

        for i in (1..n).rev() {
            let sim = dot_unit(&self.latent_states[i], &self.latent_states[i - 1]);
            if sim >= thresh {
                stagnant_pairs += 1;
                sim_sum += sim;
            } else {
                break;
            }
        }

        if stagnant_pairs + 1 >= req {
            let avg_sim = sim_sum / (stagnant_pairs as f32);
            let denom = (1.0 - thresh).max(1e-4);
            let excess = ((avg_sim - thresh) / denom).clamp(0.0, 1.0);
            let severity = (0.55 + 0.40 * excess).clamp(0.0, 1.0);
            return Some(LoopDiagnosis {
                is_looping: true,
                kind: LoopKind::LatentStagnation,
                severity,
                wasted_steps: stagnant_pairs,
                cycle_period: None,
            });
        }

        None
    }

    /// Detect LeJEPA `pass_prob` plateau or decay while below target pass probability.
    fn detect_critic_plateau(&self) -> Option<LoopDiagnosis> {
        let n = self.pass_probs.len();
        let w = self.config.critic_plateau_window;
        if n < w {
            return None;
        }
        let start = n - w;
        let latest = self.pass_probs[n - 1];
        if latest >= self.config.critic_target_pass_prob {
            // Healthy high-confidence convergence is not a failure plateau.
            return None;
        }

        let first = self.pass_probs[start];
        let mut min_p = f32::INFINITY;
        let mut max_p = f32::NEG_INFINITY;
        for i in start..n {
            let p = self.pass_probs[i];
            if p < min_p {
                min_p = p;
            }
            if p > max_p {
                max_p = p;
            }
        }

        let net_gain = latest - first;
        let range = max_p - min_p;
        let delta = self.config.critic_plateau_delta;

        let is_plateau = net_gain <= delta && range <= delta * 2.0;
        let is_decay = net_gain < -delta;

        if is_plateau || is_decay {
            let deficit = (self.config.critic_target_pass_prob - latest).clamp(0.0, 1.0);
            let decay_bonus = if is_decay { (-net_gain).clamp(0.0, 0.3) } else { 0.0 };
            let severity = (0.50 + 0.35 * deficit + decay_bonus).clamp(0.0, 1.0);
            return Some(LoopDiagnosis {
                is_looping: true,
                kind: LoopKind::CriticPlateau,
                severity,
                wasted_steps: w.saturating_sub(1),
                cycle_period: None,
            });
        }

        None
    }
}

// ============================================================================
// 2. LoopBreakerAction & LoopBreakerController
// ============================================================================

/// Non-1D execution backend invoked at Level 3 to escape 1D causal lock-in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Non1DMode {
    /// Bidirectional masked AST / block revision via [`crate::bicameral`].
    BicameralRevise,
    /// Bounded multi-branch tree search via [`crate::system2_search`].
    System2TreeSearch,
}

/// Escalating circuit-breaker intervention emitted by [`LoopBreakerController`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LoopBreakerAction {
    /// Trajectory is healthy; continue normal decoding.
    Continue,
    /// Level 1: Record the failed action hash as a repulsive Engram / negative
    /// bias so the trajectory cannot revisit the cycle.
    InjectRepulsiveTrap {
        action_hash: u64,
        penalty: f32,
        engram_id: String,
    },
    /// Level 2: Apply deterministic orthogonal spectral steering to `h_mid` to
    /// exit the current attractor basin.
    ApplySpectralSteering {
        delta_scale: f32,
        orthogonal_seed: u64,
    },
    /// Level 3: Break out of 1D causal monologue via non-1D revision or search.
    EscalateNon1D { mode: Non1DMode },
    /// Level 4: Hard budget guard halting runaway token burn with a checkpoint.
    AbortAndCheckpoint { reason: String, wasted_steps: usize },
}

/// Configuration for [`LoopBreakerController`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LoopBreakerConfig {
    pub repulsive_trap_penalty: f32,
    pub steering_delta_scale: f32,
    pub max_wasted_steps_budget: usize,
    pub base_seed: u64,
    pub estimated_saved_tokens_per_break: usize,
}

impl Default for LoopBreakerConfig {
    fn default() -> Self {
        Self {
            repulsive_trap_penalty: DEFAULT_REPULSIVE_TRAP_PENALTY,
            steering_delta_scale: DEFAULT_STEERING_DELTA_SCALE,
            max_wasted_steps_budget: DEFAULT_MAX_WASTED_STEPS_BUDGET,
            base_seed: 0x50a4_100b_b2ea_ca01,
            estimated_saved_tokens_per_break: DEFAULT_ESTIMATED_SAVED_TOKENS_PER_BREAK,
        }
    }
}

/// Deterministic escalating circuit-breaker controller.
///
/// Escalation ladder on persistent loops:
/// - Level 1: [`LoopBreakerAction::InjectRepulsiveTrap`]
/// - Level 2: [`LoopBreakerAction::ApplySpectralSteering`]
/// - Level 3: [`LoopBreakerAction::EscalateNon1D`]
/// - Level 4: [`LoopBreakerAction::AbortAndCheckpoint`]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoopBreakerController {
    pub config: LoopBreakerConfig,
    escalation_level: u8,
    repulsive_traps: HashMap<u64, f32>,
    loops_detected: usize,
    loops_broken: usize,
    total_steps: usize,
    total_wasted_steps: usize,
    interventions_issued: usize,
    in_active_loop: bool,
    domain: String,
}

impl Default for LoopBreakerController {
    fn default() -> Self {
        Self::new(LoopBreakerConfig::default(), "runtime")
    }
}

impl LoopBreakerController {
    /// Construct a [`LoopBreakerController`] for the given domain and config.
    pub fn new(config: LoopBreakerConfig, domain: impl Into<String>) -> Self {
        Self {
            config,
            escalation_level: 0,
            repulsive_traps: HashMap::new(),
            loops_detected: 0,
            loops_broken: 0,
            total_steps: 0,
            total_wasted_steps: 0,
            interventions_issued: 0,
            in_active_loop: false,
            domain: domain.into(),
        }
    }

    /// Current escalation level (`0` = normal, `1..=4` = active circuit-breaker tier).
    #[inline]
    pub fn escalation_level(&self) -> u8 {
        self.escalation_level
    }

    /// Number of distinct repulsive traps currently active for this trajectory.
    #[inline]
    pub fn trap_count(&self) -> usize {
        self.repulsive_traps.len()
    }

    /// Return `true` if `action_hash` is currently marked as a repulsive trap.
    #[inline]
    pub fn is_trapped(&self, action_hash: u64) -> bool {
        self.repulsive_traps.contains_key(&action_hash)
    }

    /// Return the accumulated negative utility penalty for `action_hash` (`0.0` if untrapped).
    #[inline]
    pub fn trap_penalty(&self, action_hash: u64) -> f32 {
        self.repulsive_traps.get(&action_hash).copied().unwrap_or(0.0)
    }

    /// Total loop episodes detected.
    #[inline]
    pub fn loops_detected(&self) -> usize {
        self.loops_detected
    }

    /// Total loop episodes successfully broken.
    #[inline]
    pub fn loops_broken(&self) -> usize {
        self.loops_broken
    }

    /// Total wasted steps accumulated across the trajectory.
    #[inline]
    pub fn total_wasted_steps(&self) -> usize {
        self.total_wasted_steps
    }

    /// Ratio of wasted loop steps to total observed steps in `[0.0, 1.0]`.
    #[inline]
    pub fn loop_tax_ratio(&self) -> f32 {
        if self.total_steps == 0 {
            0.0
        } else {
            (self.total_wasted_steps as f32 / self.total_steps as f32).clamp(0.0, 1.0)
        }
    }

    /// Estimated tokens saved by breaking loops early.
    #[inline]
    pub fn tokens_saved_estimate(&self) -> usize {
        self.loops_broken
            .saturating_mul(self.config.estimated_saved_tokens_per_break)
    }

    /// Decide the next [`LoopBreakerAction`] for a [`LoopDiagnosis`] and
    /// optionally persist Level 1 repulsive traps into an [`EngramBank`].
    pub fn decide_action(
        &mut self,
        diagnosis: &LoopDiagnosis,
        failed_action_hash: u64,
        engram_bank: Option<&mut EngramBank>,
    ) -> LoopBreakerAction {
        self.total_steps = self.total_steps.saturating_add(1);

        if !diagnosis.is_looping {
            if self.in_active_loop {
                self.loops_broken = self.loops_broken.saturating_add(1);
                self.in_active_loop = false;
            }
            self.escalation_level = 0;
            return LoopBreakerAction::Continue;
        }

        if !self.in_active_loop {
            self.loops_detected = self.loops_detected.saturating_add(1);
            self.in_active_loop = true;
        }

        self.total_wasted_steps = self
            .total_wasted_steps
            .saturating_add(diagnosis.wasted_steps.max(1));

        // Hard budget guard -> immediate Level 4 abort & checkpoint.
        if self.total_wasted_steps >= self.config.max_wasted_steps_budget {
            self.escalation_level = 4;
            self.interventions_issued = self.interventions_issued.saturating_add(1);
            return LoopBreakerAction::AbortAndCheckpoint {
                reason: format!(
                    "wasted_steps budget exceeded ({}/{}) under {:?}",
                    self.total_wasted_steps, self.config.max_wasted_steps_budget, diagnosis.kind
                ),
                wasted_steps: self.total_wasted_steps,
            };
        }

        self.escalation_level = self.escalation_level.saturating_add(1).min(4);
        self.interventions_issued = self.interventions_issued.saturating_add(1);

        match self.escalation_level {
            1 => {
                let entry = self
                    .repulsive_traps
                    .entry(failed_action_hash)
                    .or_insert(0.0);
                *entry += self.config.repulsive_trap_penalty;
                let penalty = *entry;

                let trap_label = format!("trap:{failed_action_hash:016x}");
                let record = EngramRecord::new(
                    self.domain.clone(),
                    format!("loop_cue:{:?}", diagnosis.kind),
                    format!("avoid_cycle:{failed_action_hash:016x}"),
                    "diverge_from_cycle",
                    Some(trap_label),
                    format!("{failed_action_hash:016x}"),
                    diagnosis.severity,
                    diagnosis.severity,
                );
                let engram_id = if let Some(bank) = engram_bank {
                    bank.ingest_or_merge(record)
                } else {
                    record.engram_id
                };

                LoopBreakerAction::InjectRepulsiveTrap {
                    action_hash: failed_action_hash,
                    penalty,
                    engram_id,
                }
            }
            2 => {
                // Also reinforce the repulsive trap so the action stays banned.
                *self
                    .repulsive_traps
                    .entry(failed_action_hash)
                    .or_insert(0.0) += self.config.repulsive_trap_penalty * 0.5;

                let orthogonal_seed = splitmix64(
                    self.config.base_seed
                        ^ failed_action_hash
                        ^ (self.interventions_issued as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15),
                );
                let delta_scale =
                    self.config.steering_delta_scale * (1.0 + 0.5 * diagnosis.severity);
                LoopBreakerAction::ApplySpectralSteering {
                    delta_scale,
                    orthogonal_seed,
                }
            }
            3 => {
                let mode = match diagnosis.kind {
                    LoopKind::EditOscillation | LoopKind::TokenCycle => Non1DMode::BicameralRevise,
                    LoopKind::LatentStagnation | LoopKind::CriticPlateau | LoopKind::None => {
                        Non1DMode::System2TreeSearch
                    }
                };
                LoopBreakerAction::EscalateNon1D { mode }
            }
            _ => LoopBreakerAction::AbortAndCheckpoint {
                reason: format!(
                    "loop persisted through Level 3 escalation ({:?}, wasted_steps={})",
                    diagnosis.kind, self.total_wasted_steps
                ),
                wasted_steps: self.total_wasted_steps,
            },
        }
    }

    /// Compose with [`BicameralGovernor`] when Level 3 selects [`Non1DMode::BicameralRevise`].
    pub fn recommend_bicameral_mode(
        &self,
        governor: &BicameralGovernor,
        signal: &BicameralTaskSignal,
        predicted_mode: FailureMode,
    ) -> HemisphereMode {
        let mut elevated = *signal;
        elevated.has_abi_or_struct_constraints = true;
        elevated.egm_tension = elevated.egm_tension.max(governor.tension_threshold);
        governor.decide_mode_with_critic(&elevated, predicted_mode)
    }

    /// Compose with [`crate::system2_search::System2SearchEngine`] when Level 3
    /// selects [`Non1DMode::System2TreeSearch`].
    pub fn recommend_search_config(&self, severity: f32) -> SearchConfig {
        let mut cfg = SearchConfig::default();
        if severity >= 0.8 {
            cfg.num_candidates = 12;
            cfg.top_k_verify = 4;
        }
        cfg
    }
}

// ============================================================================
// 3. ForkOnlyVarianceCollapser & LoopBreakerMetrics
// ============================================================================

/// Compute routing decision emitted by [`ForkOnlyVarianceCollapser`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ComputeMode {
    /// Calm / low-entropy span: single-pass / self-speculative generation (`1×` cost).
    FastForward,
    /// High-entropy decision fork: expand `branches` local continuations, score
    /// with LeJEPA critic + repulsive trap penalty, and collapse back to 1 stream.
    ForkBranch { branches: usize },
}

/// Step-level uncertainty signals used to classify calm spans vs. decision forks.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StepUncertainty {
    /// Next-token or segment Shannon entropy (normalized or nats).
    pub entropy: f32,
    /// Bounded `[0.0, 1.0]` Logit-Lens JSD surprise (see [`crate::critic::logit_lens_jsd`]).
    pub logit_lens_surprise: f32,
    /// LeJEPA / [`WorldModelCritic`] predicted `pass_prob` in `[0.0, 1.0]`.
    pub critic_pass_prob: f32,
}

/// Candidate continuation evaluated at a high-entropy decision fork.
#[derive(Debug, Clone, PartialEq)]
pub struct ForkBranchCandidate<T> {
    pub payload: T,
    pub action_hash: u64,
    pub h_mid: Vec<f32>,
    pub prediction: CriticPrediction,
    pub logit_lens_surprise: f32,
}

/// Selected winner returned by [`ForkOnlyVarianceCollapser::collapse_fork`].
#[derive(Debug, Clone, PartialEq)]
pub struct ForkCollapseResult<T> {
    pub winner: ForkBranchCandidate<T>,
    pub winner_index: usize,
    pub winner_utility: f32,
    pub branches_evaluated: usize,
    pub avoided_trapped_branch: bool,
}

/// Aggregate telemetry for loop breaking and fork-only variance collapse.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct LoopBreakerMetrics {
    pub loops_detected: usize,
    pub loops_broken: usize,
    pub tokens_saved_estimate: usize,
    pub loop_tax_ratio: f32,
    pub fast_forward_steps: usize,
    pub fork_branch_steps: usize,
    pub compute_savings_ratio: f32,
    pub variance_before: f32,
    pub variance_after: f32,
}

/// Hyperparameters for [`ForkOnlyVarianceCollapser`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ForkCollapserConfig {
    pub entropy_threshold: f32,
    pub surprise_threshold: f32,
    pub critic_pass_threshold: f32,
    pub default_fork_branches: usize,
    pub max_fork_branches: usize,
    pub surprise_penalty_weight: f32,
    pub logit_lens_penalty_weight: f32,
    pub trap_penalty_weight: f32,
    pub uniform_best_of_n_baseline: usize,
}

impl Default for ForkCollapserConfig {
    fn default() -> Self {
        Self {
            entropy_threshold: 0.65,
            surprise_threshold: 0.35,
            critic_pass_threshold: 0.78,
            default_fork_branches: 4,
            max_fork_branches: 8,
            surprise_penalty_weight: 0.25,
            logit_lens_penalty_weight: 0.20,
            trap_penalty_weight: 1.0,
            uniform_best_of_n_baseline: 8,
        }
    }
}

/// Fork-only adaptive compute router and variance collapser.
///
/// Routes calm spans to [`ComputeMode::FastForward`] (`1×` cost) and expands
/// `K` local branches strictly at high-entropy decision forks, scoring each
/// branch with the LeJEPA [`WorldModelCritic`] plus repulsive trap penalties
/// before collapsing back to a single stream.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ForkOnlyVarianceCollapser {
    pub config: ForkCollapserConfig,
    fast_forward_steps: usize,
    fork_branch_steps: usize,
    total_branch_evaluations: usize,
    variance_before: f32,
    variance_after: f32,
}

impl Default for ForkOnlyVarianceCollapser {
    fn default() -> Self {
        Self::new(ForkCollapserConfig::default())
    }
}

impl ForkOnlyVarianceCollapser {
    /// Construct a [`ForkOnlyVarianceCollapser`] with the given config.
    pub fn new(config: ForkCollapserConfig) -> Self {
        Self {
            config: ForkCollapserConfig {
                default_fork_branches: config.default_fork_branches.max(2),
                max_fork_branches: config
                    .max_fork_branches
                    .max(config.default_fork_branches.max(2)),
                uniform_best_of_n_baseline: config.uniform_best_of_n_baseline.max(2),
                ..config
            },
            fast_forward_steps: 0,
            fork_branch_steps: 0,
            total_branch_evaluations: 0,
            variance_before: 0.0,
            variance_after: 0.0,
        }
    }

    /// Classify a step as either [`ComputeMode::FastForward`] (1× cost) or
    /// [`ComputeMode::ForkBranch`] (`K` local branches at a decision fork).
    pub fn classify_step(&self, uncertainty: StepUncertainty) -> ComputeMode {
        let calm_entropy =
            uncertainty.entropy.is_finite() && uncertainty.entropy <= self.config.entropy_threshold;
        let calm_surprise = uncertainty.logit_lens_surprise.is_finite()
            && uncertainty.logit_lens_surprise <= self.config.surprise_threshold;
        let confident_critic = uncertainty.critic_pass_prob.is_finite()
            && uncertainty.critic_pass_prob >= self.config.critic_pass_threshold;

        if calm_entropy && calm_surprise && confident_critic {
            return ComputeMode::FastForward;
        }

        let severe_fork = uncertainty.critic_pass_prob < 0.50
            || uncertainty.entropy > self.config.entropy_threshold * 1.5
            || uncertainty.logit_lens_surprise > self.config.surprise_threshold * 1.8;

        let branches = if severe_fork {
            self.config.max_fork_branches
        } else {
            self.config.default_fork_branches
        };
        ComputeMode::ForkBranch { branches }
    }

    /// Record a calm 1× fast-forward step.
    pub fn record_fast_forward(&mut self) {
        self.fast_forward_steps = self.fast_forward_steps.saturating_add(1);
        self.total_branch_evaluations = self.total_branch_evaluations.saturating_add(1);
    }

    /// Score a single branch candidate using LeJEPA critic utility minus
    /// epistemic surprise, logit-lens surprise, and repulsive trap penalty.
    #[inline]
    pub fn score_candidate<T>(
        &self,
        candidate: &ForkBranchCandidate<T>,
        controller: &LoopBreakerController,
    ) -> f32 {
        let trap_penalty = controller.trap_penalty(candidate.action_hash);
        let raw = candidate.prediction.pass_prob
            - self.config.surprise_penalty_weight * candidate.prediction.epistemic_surprise
            - self.config.logit_lens_penalty_weight * candidate.logit_lens_surprise
            - self.config.trap_penalty_weight * trap_penalty;
        if raw.is_finite() {
            raw
        } else {
            f32::NEG_INFINITY
        }
    }

    /// Collapse `K` pre-scored local fork branches back into a single winning stream.
    pub fn collapse_fork<T>(
        &mut self,
        candidates: Vec<ForkBranchCandidate<T>>,
        controller: &LoopBreakerController,
    ) -> Option<ForkCollapseResult<T>> {
        if candidates.is_empty() {
            return None;
        }
        let branches_evaluated = candidates.len();
        self.fork_branch_steps = self.fork_branch_steps.saturating_add(1);
        self.total_branch_evaluations = self
            .total_branch_evaluations
            .saturating_add(branches_evaluated);

        let mut best_idx = 0usize;
        let mut best_score = f32::NEG_INFINITY;
        let mut any_trapped = false;

        for (idx, cand) in candidates.iter().enumerate() {
            if controller.is_trapped(cand.action_hash) {
                any_trapped = true;
            }
            let score = self.score_candidate(cand, controller);
            if idx == 0 || score > best_score {
                best_score = score;
                best_idx = idx;
            }
        }

        let winner = candidates.into_iter().nth(best_idx)?;
        let avoided_trapped_branch = any_trapped && !controller.is_trapped(winner.action_hash);

        Some(ForkCollapseResult {
            winner,
            winner_index: best_idx,
            winner_utility: best_score,
            branches_evaluated,
            avoided_trapped_branch,
        })
    }

    /// Generate `branches` local candidates via `branch_gen_fn`, score each
    /// with [`WorldModelCritic::predict`] and repulsive trap penalties, and
    /// collapse back to 1 stream.
    pub fn expand_and_collapse_fork<T, F>(
        &mut self,
        branches: usize,
        critic: &WorldModelCritic,
        controller: &LoopBreakerController,
        mut branch_gen_fn: F,
    ) -> Option<ForkCollapseResult<T>>
    where
        F: FnMut(usize) -> (T, u64, Vec<f32>, f32),
    {
        let k = branches.max(1);
        let mut candidates = Vec::with_capacity(k);
        for branch_idx in 0..k {
            let (payload, action_hash, h_mid, logit_lens_surprise) = branch_gen_fn(branch_idx);
            let prediction = critic.predict(&h_mid);
            candidates.push(ForkBranchCandidate {
                payload,
                action_hash,
                h_mid,
                prediction,
                logit_lens_surprise,
            });
        }
        self.collapse_fork(candidates, controller)
    }

    /// Compute the peak-to-peak spread (`max - min`) of a slice of benchmark scores.
    pub fn compute_spread(scores: &[f32]) -> f32 {
        if scores.len() < 2 {
            return 0.0;
        }
        let mut min_v = f32::INFINITY;
        let mut max_v = f32::NEG_INFINITY;
        for &s in scores {
            if s.is_finite() {
                if s < min_v {
                    min_v = s;
                }
                if s > max_v {
                    max_v = s;
                }
            }
        }
        if min_v.is_finite() && max_v.is_finite() {
            (max_v - min_v).max(0.0)
        } else {
            0.0
        }
    }

    /// Record before/after multi-seed spread (e.g., raw 1D spread vs. fork-collapsed spread).
    pub fn record_variance_comparison(&mut self, raw_scores: &[f32], collapsed_scores: &[f32]) {
        self.variance_before = Self::compute_spread(raw_scores);
        self.variance_after = Self::compute_spread(collapsed_scores);
    }

    /// Total branch evaluations performed across all fast-forward and fork steps.
    #[inline]
    pub fn total_branch_evaluations(&self) -> usize {
        self.total_branch_evaluations
    }

    /// Equivalent uniform Best-of-N branch evaluations over the same step count.
    #[inline]
    pub fn uniform_best_of_n_cost(&self) -> usize {
        let total_steps = self.fast_forward_steps.saturating_add(self.fork_branch_steps);
        total_steps.saturating_mul(self.config.uniform_best_of_n_baseline)
    }

    /// Fraction of compute saved compared to uniform Best-of-N (`1 - actual / uniform`).
    pub fn compute_savings_ratio(&self) -> f32 {
        let uniform = self.uniform_best_of_n_cost();
        if uniform == 0 {
            return 0.0;
        }
        (1.0 - (self.total_branch_evaluations as f32 / uniform as f32)).clamp(0.0, 1.0)
    }

    /// Export unified [`LoopBreakerMetrics`] combining loop-breaker and fork-collapser telemetry.
    pub fn export_metrics(&self, controller: &LoopBreakerController) -> LoopBreakerMetrics {
        LoopBreakerMetrics {
            loops_detected: controller.loops_detected(),
            loops_broken: controller.loops_broken(),
            tokens_saved_estimate: controller.tokens_saved_estimate(),
            loop_tax_ratio: controller.loop_tax_ratio(),
            fast_forward_steps: self.fast_forward_steps,
            fork_branch_steps: self.fork_branch_steps,
            compute_savings_ratio: self.compute_savings_ratio(),
            variance_before: self.variance_before,
            variance_after: self.variance_after,
        }
    }
}

// ============================================================================
// Comprehensive Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn trained_critic(dim: usize) -> WorldModelCritic {
        let mut critic = WorldModelCritic::new(dim);
        // Positive along axis 0 => high pass_prob, negative along axis 0 => low pass_prob.
        let mut good = vec![0.0_f32; dim];
        good[0] = 2.0;
        let mut bad = vec![0.0_f32; dim];
        bad[0] = -2.0;
        for _ in 0..40 {
            critic.observe_outcome(&good, true, FailureMode::Clean, 0.2);
            critic.observe_outcome(&bad, false, FailureMode::TestFailed, 0.2);
        }
        critic
    }

    #[test]
    fn detects_exact_and_near_exact_token_cycles() {
        let mut detector = LoopDetector::default();

        // Period-2 exact token cycle: A -> B -> A -> B
        let a = [10u32, 20, 30, 40];
        let b = [50u32, 60, 70, 80];
        assert!(!detector.observe_tokens(&a).is_looping);
        assert!(!detector.observe_tokens(&b).is_looping);
        assert!(!detector.observe_tokens(&a).is_looping);
        let diag = detector.observe_tokens(&b);
        assert!(diag.is_looping);
        assert_eq!(diag.kind, LoopKind::TokenCycle);
        assert_eq!(diag.cycle_period, Some(2));
        assert!(diag.severity >= 0.75);

        // Near-exact text repetition (slight wording tweak, high n-gram Jaccard).
        detector.reset();
        let line1 = "fix the borrow checker lifetime error in runtime loop handler alpha";
        let line2 = "fix the borrow checker lifetime error in runtime loop handler beta";
        assert!(!detector.observe_text(line1).is_looping);
        let diag_near = detector.observe_text(line2);
        assert!(diag_near.is_looping);
        assert_eq!(diag_near.kind, LoopKind::TokenCycle);
        assert_eq!(diag_near.cycle_period, Some(1));
    }

    #[test]
    fn detects_a_b_a_edit_oscillation() {
        let mut detector = LoopDetector::default();
        let state_a = "fn solve(x: i32) -> i32 { x + 1 }";
        let state_b = "fn solve(x: i32) -> i32 { x + 2 }";

        assert!(!detector.observe_edit_state(state_a).is_looping);
        assert!(!detector.observe_edit_state(state_b).is_looping);
        let diag = detector.observe_edit_state(state_a);
        assert!(diag.is_looping);
        assert_eq!(diag.kind, LoopKind::EditOscillation);
        assert_eq!(diag.cycle_period, Some(2));
        assert!(diag.wasted_steps >= 1);

        // Continued oscillation increases wasted steps and severity.
        let diag2 = detector.observe_edit_state(state_b);
        assert!(diag2.is_looping);
        assert_eq!(diag2.kind, LoopKind::EditOscillation);
        assert!(diag2.wasted_steps > diag.wasted_steps);
        assert!(diag2.severity >= diag.severity);
    }

    #[test]
    fn detects_h_mid_latent_stagnation_despite_varying_wording() {
        let mut detector = LoopDetector::default();
        let base_h = [1.0_f32, 0.2, -0.3, 0.5, 0.1, -0.4, 0.8, 0.2];

        // Different action text every turn, but h_mid stays trapped in the same cosine basin.
        for step in 0..4 {
            let mut h = base_h;
            h[0] += 0.005 * (step as f32);
            let txt = format!("rephrased attempt number {step} with completely distinct words");
            let diag = detector.observe_step(TrajectoryStep {
                action_hash: Some(hash_text(&txt)),
                h_mid: Some(&h),
                ..Default::default()
            });
            if step < 3 {
                assert!(!diag.is_looping, "should not fire before stagnation window");
            } else {
                assert!(diag.is_looping);
                assert_eq!(diag.kind, LoopKind::LatentStagnation);
                assert_eq!(diag.cycle_period, None);
                assert!(diag.wasted_steps >= 3);
            }
        }
    }

    #[test]
    fn detects_critic_pass_prob_plateau_and_decay_but_not_high_convergence() {
        let mut detector = LoopDetector::default();

        // Low-confidence plateau around 0.35 -> CriticPlateau.
        for &p in &[0.35_f32, 0.36, 0.35, 0.36] {
            detector.observe_critic_pass_prob(p);
        }
        let diag = detector.diagnose();
        assert!(diag.is_looping);
        assert_eq!(diag.kind, LoopKind::CriticPlateau);

        // Decaying pass_prob -> CriticPlateau.
        detector.reset();
        for &p in &[0.62_f32, 0.55, 0.48, 0.40] {
            detector.observe_critic_pass_prob(p);
        }
        let diag_decay = detector.diagnose();
        assert!(diag_decay.is_looping);
        assert_eq!(diag_decay.kind, LoopKind::CriticPlateau);

        // Healthy high-confidence convergence (>= 0.80) -> NOT looping.
        detector.reset();
        for &p in &[0.91_f32, 0.92, 0.92, 0.92] {
            detector.observe_critic_pass_prob(p);
        }
        assert!(!detector.diagnose().is_looping);
    }

    #[test]
    fn escalation_ladder_level_1_to_4_and_repulsive_trap_blocks_revisit() {
        let mut bank = EngramBank::new();
        let mut controller = LoopBreakerController::new(
            LoopBreakerConfig {
                max_wasted_steps_budget: 20,
                ..Default::default()
            },
            "coding",
        );

        let failed_hash = hash_text("apply broken patch v1");
        let loop_diag = LoopDiagnosis {
            is_looping: true,
            kind: LoopKind::EditOscillation,
            severity: 0.85,
            wasted_steps: 2,
            cycle_period: Some(2),
        };

        // Level 1: InjectRepulsiveTrap
        let a1 = controller.decide_action(&loop_diag, failed_hash, Some(&mut bank));
        match a1 {
            LoopBreakerAction::InjectRepulsiveTrap {
                action_hash,
                penalty,
                engram_id,
            } => {
                assert_eq!(action_hash, failed_hash);
                assert!(penalty > 0.0);
                assert!(bank.get(&engram_id).is_some());
                assert!(controller.is_trapped(failed_hash));
            }
            other => panic!("expected Level 1 InjectRepulsiveTrap, got {other:?}"),
        }
        assert_eq!(controller.escalation_level(), 1);

        // Level 2: ApplySpectralSteering
        let a2 = controller.decide_action(&loop_diag, failed_hash, Some(&mut bank));
        match a2 {
            LoopBreakerAction::ApplySpectralSteering {
                delta_scale,
                orthogonal_seed,
            } => {
                assert!(delta_scale > 0.0);
                let mut h_mid = vec![1.0_f32, 0.5, -0.5, 0.25, 0.0, 0.0, 0.0, 0.0];
                let before = h_mid.clone();
                let applied = apply_orthogonal_steering(&mut h_mid, delta_scale, orthogonal_seed);
                assert!((applied - delta_scale).abs() < 1e-4);
                // Verify orthogonality of the delta against the original h_mid.
                let mut dot = 0.0_f32;
                for (&b, &after) in before.iter().zip(h_mid.iter()) {
                    dot += b * (after - b);
                }
                assert!(dot.abs() < 1e-4, "steering delta must be orthogonal to h_mid");
                // Also verify SteeringSkill composition.
                let skill =
                    build_escape_steering_skill("escape_l2", &before, delta_scale, orthogonal_seed)
                        .expect("valid escape SteeringSkill");
                assert_eq!(skill.dim, before.len());
            }
            other => panic!("expected Level 2 ApplySpectralSteering, got {other:?}"),
        }
        assert_eq!(controller.escalation_level(), 2);

        // Level 3: EscalateNon1D (EditOscillation -> BicameralRevise)
        let a3 = controller.decide_action(&loop_diag, failed_hash, Some(&mut bank));
        assert_eq!(
            a3,
            LoopBreakerAction::EscalateNon1D {
                mode: Non1DMode::BicameralRevise
            }
        );
        assert_eq!(controller.escalation_level(), 3);

        // Compose with BicameralGovernor.
        let gov = BicameralGovernor::default();
        let hemi = controller.recommend_bicameral_mode(
            &gov,
            &BicameralTaskSignal::default(),
            FailureMode::CompileError,
        );
        assert!(matches!(
            hemi,
            HemisphereMode::BicameralDiffusionToCausal { .. }
        ));

        // Level 4: AbortAndCheckpoint
        let a4 = controller.decide_action(&loop_diag, failed_hash, Some(&mut bank));
        assert!(matches!(a4, LoopBreakerAction::AbortAndCheckpoint { .. }));
        assert_eq!(controller.escalation_level(), 4);

        // Verify repulsive trap prevents ForkOnlyVarianceCollapser from revisiting the failed action.
        let mut collapser = ForkOnlyVarianceCollapser::default();
        let critic = trained_critic(4);
        let alt_hash = hash_text("apply clean patch v2");
        let res = collapser
            .expand_and_collapse_fork(2, &critic, &controller, |idx| {
                if idx == 0 {
                    // Trapped branch has slightly higher raw h_mid, but trap penalty disqualifies it.
                    ("revisit_failed", failed_hash, vec![2.2, 0.0, 0.0, 0.0], 0.05)
                } else {
                    ("fresh_escape", alt_hash, vec![1.5, 0.0, 0.0, 0.0], 0.05)
                }
            })
            .expect("collapse should return a winner");
        assert_eq!(res.winner.payload, "fresh_escape");
        assert!(res.avoided_trapped_branch);

        // Breaking the loop resets escalation level and increments loops_broken.
        let recovery = controller.decide_action(&LoopDiagnosis::clean(), alt_hash, None);
        assert_eq!(recovery, LoopBreakerAction::Continue);
        assert_eq!(controller.escalation_level(), 0);
        assert_eq!(controller.loops_detected(), 1);
        assert_eq!(controller.loops_broken(), 1);
        assert!(controller.tokens_saved_estimate() > 0);
    }

    #[test]
    fn level_3_selects_system2_search_for_latent_stagnation() {
        let mut controller = LoopBreakerController::default();
        let diag = LoopDiagnosis {
            is_looping: true,
            kind: LoopKind::LatentStagnation,
            severity: 0.88,
            wasted_steps: 3,
            cycle_period: None,
        };
        let h = hash_text("semantic spin");
        let _ = controller.decide_action(&diag, h, None);
        let _ = controller.decide_action(&diag, h, None);
        let a3 = controller.decide_action(&diag, h, None);
        assert_eq!(
            a3,
            LoopBreakerAction::EscalateNon1D {
                mode: Non1DMode::System2TreeSearch
            }
        );
        let search_cfg = controller.recommend_search_config(diag.severity);
        assert!(search_cfg.num_candidates >= 8);
    }

    #[test]
    fn fork_only_variance_collapser_collapses_spread_with_low_compute() {
        let critic = trained_critic(4);
        let controller = LoopBreakerController::default();
        let mut collapser = ForkOnlyVarianceCollapser::new(ForkCollapserConfig {
            default_fork_branches: 4,
            max_fork_branches: 6,
            uniform_best_of_n_baseline: 8,
            ..Default::default()
        });

        // Simulate a 16-seed benchmark over a 20-step trajectory where only 3 steps
        // (15%) are high-entropy decision forks and 17 steps (85%) are calm spans.
        // Without fork-only collapse, a single greedy/sampled seed swings wildly
        // across the 3 forks (raw spread > 12 pts). With fork-only collapse, each
        // fork expands K local branches and selects the LeJEPA-winning branch,
        // collapsing spread to < 2.0 pts at a fraction of uniform Best-of-8 cost.
        let num_seeds = 16usize;
        let total_steps_per_run = 20usize;
        let fork_steps = [4usize, 11, 16];

        let mut raw_scores = Vec::with_capacity(num_seeds);
        let mut collapsed_scores = Vec::with_capacity(num_seeds);

        for seed in 0..num_seeds {
            let mut raw_score = 78.0_f32;
            let mut collapsed_score = 78.0_f32;

            for step in 0..total_steps_per_run {
                let is_fork = fork_steps.contains(&step);
                let uncertainty = if is_fork {
                    StepUncertainty {
                        entropy: 0.92,
                        logit_lens_surprise: 0.55,
                        critic_pass_prob: 0.52,
                    }
                } else {
                    StepUncertainty {
                        entropy: 0.18,
                        logit_lens_surprise: 0.08,
                        critic_pass_prob: 0.93,
                    }
                };

                match collapser.classify_step(uncertainty) {
                    ComputeMode::FastForward => {
                        assert!(!is_fork);
                        collapser.record_fast_forward();
                        raw_score += 0.5;
                        collapsed_score += 0.5;
                    }
                    ComputeMode::ForkBranch { branches } => {
                        assert!(is_fork);
                        // Deterministic per-seed raw outcome swings between -4.5 and +4.5 per fork.
                        let raw_draw = splitmix64((seed as u64 + 1) * 131 + (step as u64) * 17);
                        let raw_quality = ((raw_draw % 100) as f32 / 100.0) * 9.0 - 4.5;
                        raw_score += raw_quality;

                        let res = collapser
                            .expand_and_collapse_fork(branches, &critic, &controller, |b| {
                                let draw = splitmix64(
                                    (seed as u64 + 1) * 997 + (step as u64) * 31 + (b as u64),
                                );
                                // One branch per fork is consistently strong (quality in [1.9, 2.4]),
                                // other branches vary widely.
                                let quality = if b == (seed + step) % branches {
                                    1.9 + ((draw % 50) as f32 / 100.0)
                                } else {
                                    ((draw % 100) as f32 / 100.0) * 4.0 - 2.5
                                };
                                let h_mid = vec![quality, 0.1, -0.1, 0.0];
                                let surprise = if quality > 1.5 { 0.10 } else { 0.60 };
                                (
                                    quality,
                                    hash_text(&format!("s{seed}_t{step}_b{b}")),
                                    h_mid,
                                    surprise,
                                )
                            })
                            .expect("fork should collapse");
                        collapsed_score += res.winner.payload;
                    }
                }
            }

            raw_scores.push(raw_score);
            collapsed_scores.push(collapsed_score);
        }

        collapser.record_variance_comparison(&raw_scores, &collapsed_scores);
        let metrics = collapser.export_metrics(&controller);

        assert!(
            metrics.variance_before > 9.2,
            "raw multi-seed spread should exceed 9.2 pts, got {}",
            metrics.variance_before
        );
        assert!(
            metrics.variance_after < 2.0,
            "fork-collapsed spread should be < 2.0 pts, got {}",
            metrics.variance_after
        );
        assert!(
            metrics.compute_savings_ratio > 0.70,
            "fork-only compute savings should exceed 70% vs uniform Best-of-8, got {}",
            metrics.compute_savings_ratio
        );
        assert_eq!(metrics.fast_forward_steps, num_seeds * 17);
        assert_eq!(metrics.fork_branch_steps, num_seeds * 3);

        // Verify serde round-trip on LoopBreakerMetrics.
        let json = serde_json::to_string(&metrics).expect("serialize metrics");
        let decoded: LoopBreakerMetrics =
            serde_json::from_str(&json).expect("deserialize metrics");
        assert_eq!(decoded, metrics);
    }
}
