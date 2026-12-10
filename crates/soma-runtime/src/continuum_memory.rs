// SPDX-License-Identifier: Apache-2.0
//! Pure-Rust HOPE Multi-Frequency Continuum Memory, SleepGate Conflict-Aware
//! Forgetting, RRR Selectionist Sleep Renormalizer, and Eviction-Boundary Micro-Sleep.
//!
//! Implements deterministic, bounded-latency memory consolidation primitives:
//! - [`ContinuumMemorySystem`] (`arXiv:2512.24695`): 4 nested clock bands
//!   (`Fast = 1`, `Mid = 16`, `Slow = 256`, `Sleep = 4096`) with self-modifying
//!   `(w_write, w_erase)` gates and hierarchical residual cascading.
//! - [`SleepGate`] (`arXiv:2603.14517`): temporal fact store with proactive-interference
//!   detection and pre-consolidation eviction logging ([`ConflictEviction`]).
//! - [`RrrRenormalizer`] (`arXiv:2611.02216`): Ringing, Resonance, Renormalization
//!   selectionist sleep pruning, verified trace reinforcement, and global energy
//!   renormalization to prevent runaway semantic drift.
//! - [`EvictionBoundaryMicroSleep`] (`arXiv:2605.26099`): monitors active KV occupancy
//!   against `kv_eviction_limit`, runs `N` offline recurrent passes to bake the KV span
//!   into [`ContinuumMemorySystem`] fast/mid weights, and emits full eviction counts
//!   so wake latency remains `O(1)`.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// Nested clock periods (in step counts) for the 4 HOPE continuum bands.
pub const PERIOD_FAST: u64 = 1;
pub const PERIOD_MID: u64 = 16;
pub const PERIOD_SLOW: u64 = 256;
pub const PERIOD_SLEEP: u64 = 4096;

/// Maximum L2 norm allowed for learned self-modifying gate vectors `(w_write, w_erase)`.
const MAX_GATE_VECTOR_NORM: f32 = 4.0;
/// Maximum Frobenius norm per band fast-weight matrix for bounded stability.
const MAX_BAND_WEIGHT_NORM: f32 = 64.0;
/// Default meta-learning rate for self-modifying `(w_write, w_erase)` gates.
const DEFAULT_GATE_LR: f32 = 0.04;
/// Small floor to prevent division by zero.
const EPS: f32 = 1.0e-8;

/// Identifier for one of the four nested HOPE continuum clock bands.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u64)]
pub enum ClockBandKind {
    Fast = PERIOD_FAST,
    Mid = PERIOD_MID,
    Slow = PERIOD_SLOW,
    Sleep = PERIOD_SLEEP,
}

impl ClockBandKind {
    /// Return the exact update period (in steps) for this clock band.
    #[inline]
    pub const fn period(self) -> u64 {
        self as u64
    }
}

/// Single nested frequency band in [`ContinuumMemorySystem`].
///
/// Holds a `dim x dim` associative fast-weight matrix, learned self-modifying
/// gate weights `(w_write, w_erase)` modulated by surprise and key geometry, and
/// bounded `O(dim^2)` accumulators for multi-step residual cascading.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MemoryClockBand {
    pub kind: ClockBandKind,
    pub period: u64,
    pub dim: usize,
    pub fast_weights: Vec<f32>,
    pub w_write: Vec<f32>,
    pub w_erase: Vec<f32>,
    pub b_write: f32,
    pub b_erase: f32,
    pub surprise_gain_write: f32,
    pub surprise_gain_erase: f32,
    pub gate_lr: f32,
    pub residual_vk: Vec<f32>,
    pub residual_kk: Vec<f32>,
    pub residual_key_acc: Vec<f32>,
    pub residual_surprise_acc: f32,
    pub residual_steps: u64,
    pub last_write_rate: f32,
    pub last_erase_rate: f32,
    pub updates_applied: u64,
}

impl MemoryClockBand {
    /// Construct a zero-initialized clock band for `kind` and hidden dimension `dim`.
    pub fn new(kind: ClockBandKind, dim: usize) -> Self {
        let mat_len = dim.saturating_mul(dim);
        let (b_write, b_erase, surprise_gain_write, surprise_gain_erase) = match kind {
            ClockBandKind::Fast => (-0.2, -0.4, 1.5, 1.3),
            ClockBandKind::Mid => (-0.4, -0.6, 1.3, 1.1),
            ClockBandKind::Slow => (-0.6, -0.8, 1.1, 0.9),
            ClockBandKind::Sleep => (-0.8, -1.0, 0.9, 0.7),
        };
        Self {
            kind,
            period: kind.period(),
            dim,
            fast_weights: vec![0.0; mat_len],
            w_write: vec![0.0; dim],
            w_erase: vec![0.0; dim],
            b_write,
            b_erase,
            surprise_gain_write,
            surprise_gain_erase,
            gate_lr: DEFAULT_GATE_LR,
            residual_vk: vec![0.0; mat_len],
            residual_kk: vec![0.0; mat_len],
            residual_key_acc: vec![0.0; dim],
            residual_surprise_acc: 0.0,
            residual_steps: 0,
            last_write_rate: 0.0,
            last_erase_rate: 0.0,
            updates_applied: 0,
        }
    }

    /// Project a normalized key through this band's associative fast-weight matrix.
    #[inline]
    pub fn predict_normalized(&self, k_hat: &[f32]) -> Vec<f32> {
        let dim = self.dim;
        if dim == 0
            || k_hat.len() != dim
            || self.fast_weights.len() != dim.saturating_mul(dim)
        {
            return vec![0.0; k_hat.len()];
        }
        let mut out = Vec::with_capacity(dim);
        for i in 0..dim {
            let row = &self.fast_weights[i * dim..(i + 1) * dim];
            out.push(dot(row, k_hat));
        }
        out
    }

    /// Compute `(write_rate, erase_rate)` from learned `(w_write, w_erase)` and `surprise`.
    #[inline]
    pub fn compute_gates(&self, k_hat: &[f32], surprise: f32) -> (f32, f32) {
        let s = if surprise.is_finite() {
            surprise.clamp(0.0, 10.0)
        } else {
            0.0
        };
        let w_logit = dot(&self.w_write, k_hat) + self.surprise_gain_write * s + self.b_write;
        let e_logit = dot(&self.w_erase, k_hat) + self.surprise_gain_erase * s + self.b_erase;
        (sigmoid(w_logit), sigmoid(e_logit))
    }

    /// Accumulate a step residual `(target ⊗ k_hat)` and `(k_hat ⊗ k_hat)` for delayed ticks.
    fn accumulate_residual(&mut self, k_hat: &[f32], target: &[f32], surprise: f32) {
        let dim = self.dim;
        if dim == 0 || k_hat.len() != dim || target.len() != dim {
            return;
        }
        for i in 0..dim {
            let t_i = target[i];
            let k_i = k_hat[i];
            let row_vk = &mut self.residual_vk[i * dim..(i + 1) * dim];
            let row_kk = &mut self.residual_kk[i * dim..(i + 1) * dim];
            for j in 0..dim {
                let k_j = k_hat[j];
                row_vk[j] += t_i * k_j;
                row_kk[j] += k_i * k_j;
            }
            self.residual_key_acc[i] += k_i;
        }
        if surprise.is_finite() {
            self.residual_surprise_acc += surprise.clamp(0.0, 10.0);
        }
        self.residual_steps += 1;
    }

    /// Apply an immediate single-step self-modifying write/erase update on `(k_hat, target)`.
    ///
    /// Returns the applied `write_rate`.
    fn apply_direct_update(&mut self, k_hat: &[f32], target: &[f32], surprise: f32) -> f32 {
        let dim = self.dim;
        if dim == 0 || k_hat.len() != dim || target.len() != dim {
            return 0.0;
        }
        let pred = self.predict_normalized(k_hat);
        let err_norm = l2_diff(target, &pred);
        let (write_rate, erase_rate) = self.compute_gates(k_hat, surprise);

        for i in 0..dim {
            let erase_proj = erase_rate * pred[i];
            let write_val = write_rate * target[i];
            let row = &mut self.fast_weights[i * dim..(i + 1) * dim];
            for (w_ij, &k_j) in row.iter_mut().zip(k_hat.iter()) {
                *w_ij += (write_val - erase_proj) * k_j;
            }
        }

        self.self_modify_gates(k_hat, surprise, err_norm, write_rate, erase_rate);
        clamp_frobenius(&mut self.fast_weights, MAX_BAND_WEIGHT_NORM);

        self.last_write_rate = write_rate;
        self.last_erase_rate = erase_rate;
        self.updates_applied += 1;
        write_rate
    }

    /// Flush accumulated residual outer-product buffers into `fast_weights`.
    ///
    /// Normalizes the batch covariance `K_outer` by its L-infinity norm bound
    /// `max_i sum_j |K_outer[i,j]|` so every orthogonal direction receives full-strength
    /// updates while guaranteeing spectral stability.
    fn flush_accumulated_residuals(&mut self) -> Option<f32> {
        if self.residual_steps == 0 || self.dim == 0 {
            return None;
        }
        let dim = self.dim;
        let (k_avg, k_norm) = normalize_vec(&self.residual_key_acc);
        let avg_surprise = self.residual_surprise_acc / (self.residual_steps as f32);
        let (write_rate, erase_rate) = if k_norm > EPS {
            self.compute_gates(&k_avg, avg_surprise)
        } else {
            self.compute_gates(&vec![0.0; dim], avg_surprise)
        };

        // Gershgorin / L-inf bound on max eigenvalue of K_outer.
        let mut max_row_l1 = 1.0_f32;
        for i in 0..dim {
            let row = &self.residual_kk[i * dim..(i + 1) * dim];
            let l1: f32 = row.iter().map(|x| x.abs()).sum();
            if l1 > max_row_l1 {
                max_row_l1 = l1;
            }
        }
        let inv_scale = 1.0 / max_row_l1;

        // Compute W_old @ K_outer and residual Frobenius magnitude.
        let mut wk = vec![0.0_f32; dim * dim];
        let mut err_sq = 0.0_f32;
        for i in 0..dim {
            let w_row = &self.fast_weights[i * dim..(i + 1) * dim];
            let vk_row = &self.residual_vk[i * dim..(i + 1) * dim];
            let wk_row = &mut wk[i * dim..(i + 1) * dim];
            for j in 0..dim {
                let mut acc = 0.0_f32;
                for m in 0..dim {
                    acc += w_row[m] * self.residual_kk[m * dim + j];
                }
                wk_row[j] = acc;
                let diff = (vk_row[j] - acc) * inv_scale;
                err_sq += diff * diff;
            }
        }

        for i in 0..dim {
            let w_row = &mut self.fast_weights[i * dim..(i + 1) * dim];
            let vk_row = &self.residual_vk[i * dim..(i + 1) * dim];
            let wk_row = &wk[i * dim..(i + 1) * dim];
            for j in 0..dim {
                w_row[j] += (write_rate * vk_row[j] - erase_rate * wk_row[j]) * inv_scale;
            }
        }

        if k_norm > EPS {
            self.self_modify_gates(&k_avg, avg_surprise, err_sq.sqrt(), write_rate, erase_rate);
        }
        clamp_frobenius(&mut self.fast_weights, MAX_BAND_WEIGHT_NORM);

        // Reset residual accumulators.
        self.residual_vk.fill(0.0);
        self.residual_kk.fill(0.0);
        self.residual_key_acc.fill(0.0);
        self.residual_surprise_acc = 0.0;
        self.residual_steps = 0;

        self.last_write_rate = write_rate;
        self.last_erase_rate = erase_rate;
        self.updates_applied += 1;
        Some(write_rate)
    }

    /// Self-modifying meta-update for `(w_write, w_erase)` based on surprise and residual error.
    fn self_modify_gates(
        &mut self,
        k_hat: &[f32],
        surprise: f32,
        err_norm: f32,
        write_rate: f32,
        erase_rate: f32,
    ) {
        let s = if surprise.is_finite() {
            surprise.clamp(0.0, 10.0)
        } else {
            0.0
        };
        let err_signal = (err_norm / (err_norm + 1.0)).clamp(0.0, 1.0);
        let surprise_signal = sigmoid(s - 0.35);
        let target_write = (0.5 * err_signal + 0.5 * surprise_signal).clamp(0.05, 0.98);
        let target_erase = (0.65 * err_signal + 0.35 * surprise_signal).clamp(0.05, 0.98);

        let grad_w = self.gate_lr * (target_write - write_rate) * write_rate * (1.0 - write_rate);
        let grad_e = self.gate_lr * (target_erase - erase_rate) * erase_rate * (1.0 - erase_rate);

        for (w, &k_i) in self.w_write.iter_mut().zip(k_hat.iter()) {
            *w += grad_w * k_i;
        }
        for (e, &k_i) in self.w_erase.iter_mut().zip(k_hat.iter()) {
            *e += grad_e * k_i;
        }
        self.b_write = (self.b_write + 0.25 * grad_w).clamp(-3.0, 3.0);
        self.b_erase = (self.b_erase + 0.25 * grad_e).clamp(-3.0, 3.0);

        clamp_l2(&mut self.w_write, MAX_GATE_VECTOR_NORM);
        clamp_l2(&mut self.w_erase, MAX_GATE_VECTOR_NORM);
    }

    /// Scale this band's fast-weight matrix after migrating absorbed residuals upward.
    fn scale_weights(&mut self, factor: f32) {
        let f = factor.clamp(0.0, 1.0);
        for w in &mut self.fast_weights {
            *w *= f;
        }
    }
}

/// Telemetry emitted for each [`ContinuumMemorySystem::step_observe`] call.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct ContinuumStepStats {
    pub step: u64,
    pub fast_updated: bool,
    pub mid_updated: bool,
    pub slow_updated: bool,
    pub sleep_updated: bool,
    pub fast_write_rate: f32,
    pub fast_erase_rate: f32,
    pub mid_write_rate: f32,
    pub slow_write_rate: f32,
    pub sleep_write_rate: f32,
    pub pre_recall_error: f32,
    pub post_recall_error: f32,
}

/// HOPE Multi-Frequency Continuum Memory System (`arXiv:2512.24695`).
///
/// Nests four associative fast-weight memory bands operating at periods
/// `1` (Fast), `16` (Mid), `256` (Slow), and `4096` (Sleep), cascading
/// unresolved residuals upward across clock boundaries.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContinuumMemorySystem {
    pub dim: usize,
    pub step_count: u64,
    pub fast: MemoryClockBand,
    pub mid: MemoryClockBand,
    pub slow: MemoryClockBand,
    pub sleep: MemoryClockBand,
}

impl ContinuumMemorySystem {
    /// Construct a fresh 4-band [`ContinuumMemorySystem`] for hidden dimension `dim`.
    pub fn new(dim: usize) -> Self {
        Self {
            dim,
            step_count: 0,
            fast: MemoryClockBand::new(ClockBandKind::Fast, dim),
            mid: MemoryClockBand::new(ClockBandKind::Mid, dim),
            slow: MemoryClockBand::new(ClockBandKind::Slow, dim),
            sleep: MemoryClockBand::new(ClockBandKind::Sleep, dim),
        }
    }

    /// Access a band by [`ClockBandKind`].
    pub fn band(&self, kind: ClockBandKind) -> &MemoryClockBand {
        match kind {
            ClockBandKind::Fast => &self.fast,
            ClockBandKind::Mid => &self.mid,
            ClockBandKind::Slow => &self.slow,
            ClockBandKind::Sleep => &self.sleep,
        }
    }

    /// Mutably access a band by [`ClockBandKind`].
    pub fn band_mut(&mut self, kind: ClockBandKind) -> &mut MemoryClockBand {
        match kind {
            ClockBandKind::Fast => &mut self.fast,
            ClockBandKind::Mid => &mut self.mid,
            ClockBandKind::Slow => &mut self.slow,
            ClockBandKind::Sleep => &mut self.sleep,
        }
    }

    /// Query the combined associative recall across all four nested clock bands.
    pub fn query(&self, key: &[f32]) -> Vec<f32> {
        if self.dim == 0 || key.len() != self.dim {
            return vec![0.0; key.len()];
        }
        let (k_hat, k_norm) = normalize_vec(key);
        if k_norm <= EPS {
            return vec![0.0; self.dim];
        }
        let p_fast = self.fast.predict_normalized(&k_hat);
        let p_mid = self.mid.predict_normalized(&k_hat);
        let p_slow = self.slow.predict_normalized(&k_hat);
        let p_sleep = self.sleep.predict_normalized(&k_hat);

        let mut out = vec![0.0_f32; self.dim];
        for i in 0..self.dim {
            out[i] = p_fast[i] + p_mid[i] + p_slow[i] + p_sleep[i];
        }
        out
    }

    /// Observe one `(key, value, surprise)` transition, updating `Fast` every step
    /// and cascading accumulated residuals into `Mid` (`% 16`), `Slow` (`% 256`),
    /// and `Sleep` (`% 4096`) at exact clock boundaries.
    pub fn step_observe(
        &mut self,
        key: &[f32],
        value: &[f32],
        surprise: f32,
    ) -> ContinuumStepStats {
        if self.dim == 0
            || key.len() != self.dim
            || value.len() != self.dim
            || !key.iter().all(|x| x.is_finite())
            || !value.iter().all(|x| x.is_finite())
        {
            return ContinuumStepStats::default();
        }

        let (k_hat, k_norm) = normalize_vec(key);
        if k_norm <= EPS {
            return ContinuumStepStats::default();
        }

        self.step_count += 1;
        let step = self.step_count;

        let pre_pred = self.query(key);
        let pre_recall_error = l2_diff(value, &pre_pred);

        // Compute residuals relative to higher bands so each band learns what slower bands miss.
        let p_mid = self.mid.predict_normalized(&k_hat);
        let p_slow = self.slow.predict_normalized(&k_hat);
        let p_sleep = self.sleep.predict_normalized(&k_hat);

        let mut r_fast = vec![0.0_f32; self.dim];
        let mut r_mid = vec![0.0_f32; self.dim];
        let mut r_slow = vec![0.0_f32; self.dim];
        for i in 0..self.dim {
            let slow_up = p_slow[i] + p_sleep[i];
            r_fast[i] = value[i] - (p_mid[i] + slow_up);
            r_mid[i] = value[i] - slow_up;
            r_slow[i] = value[i] - p_sleep[i];
        }

        // Fast band updates every single step (period = 1).
        self.fast.apply_direct_update(&k_hat, &r_fast, surprise);

        // Accumulate residuals into Mid, Slow, and Sleep bands.
        self.mid.accumulate_residual(&k_hat, &r_mid, surprise);
        self.slow.accumulate_residual(&k_hat, &r_slow, surprise);
        self.sleep.accumulate_residual(&k_hat, value, surprise);

        let mut mid_updated = false;
        let mut slow_updated = false;
        let mut sleep_updated = false;
        let mut mid_write_rate = 0.0_f32;
        let mut slow_write_rate = 0.0_f32;
        let mut sleep_write_rate = 0.0_f32;

        // Cascade Fast -> Mid every 16 steps.
        if step % PERIOD_MID == 0 {
            if let Some(wr) = self.mid.flush_accumulated_residuals() {
                mid_updated = true;
                mid_write_rate = wr;
                self.fast.scale_weights((1.0 - wr).clamp(0.1, 0.95));
            }
        }

        // Cascade Mid -> Slow every 256 steps.
        if step % PERIOD_SLOW == 0 {
            if let Some(wr) = self.slow.flush_accumulated_residuals() {
                slow_updated = true;
                slow_write_rate = wr;
                self.mid.scale_weights((1.0 - wr).clamp(0.1, 0.95));
            }
        }

        // Cascade Slow -> Sleep every 4096 steps.
        if step % PERIOD_SLEEP == 0 {
            if let Some(wr) = self.sleep.flush_accumulated_residuals() {
                sleep_updated = true;
                sleep_write_rate = wr;
                self.slow.scale_weights((1.0 - wr).clamp(0.1, 0.95));
            }
        }

        let post_pred = self.query(key);
        let post_recall_error = l2_diff(value, &post_pred);

        ContinuumStepStats {
            step,
            fast_updated: true,
            mid_updated,
            slow_updated,
            sleep_updated,
            fast_write_rate: self.fast.last_write_rate,
            fast_erase_rate: self.fast.last_erase_rate,
            mid_write_rate,
            slow_write_rate,
            sleep_write_rate,
            pre_recall_error,
            post_recall_error,
        }
    }

    /// Explicitly flush pending `Mid` residuals (used at eviction-boundary micro-sleep
    /// when a short KV span has fewer than `PERIOD_MID` tokens).
    pub fn flush_mid_residuals(&mut self) -> bool {
        if let Some(wr) = self.mid.flush_accumulated_residuals() {
            self.fast.scale_weights((1.0 - wr).clamp(0.1, 0.95));
            true
        } else {
            false
        }
    }
}

/// A temporal fact tracked by [`SleepGate`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TemporalFact {
    pub entity: String,
    pub attribute: String,
    pub value: String,
    pub timestamp: u64,
    pub confidence: f32,
    pub verified: bool,
}

impl TemporalFact {
    /// Convenience constructor for a [`TemporalFact`].
    pub fn new(
        entity: impl Into<String>,
        attribute: impl Into<String>,
        value: impl Into<String>,
        timestamp: u64,
        confidence: f32,
        verified: bool,
    ) -> Self {
        Self {
            entity: entity.into(),
            attribute: attribute.into(),
            value: value.into(),
            timestamp,
            confidence,
            verified,
        }
    }
}

/// Audit record emitted when [`SleepGate`] detects proactive interference and
/// actively evicts a superseded or lower-priority contradictory fact.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConflictEviction {
    pub entity: String,
    pub attribute: String,
    pub evicted_value: String,
    pub evicted_timestamp: u64,
    pub evicted_confidence: f32,
    pub evicted_verified: bool,
    pub retained_value: String,
    pub retained_timestamp: u64,
    pub retained_confidence: f32,
    pub retained_verified: bool,
    pub reason: String,
}

/// SleepGate Conflict-Aware Forgetting (`arXiv:2603.14517`).
///
/// Maintains at most one active canonical [`TemporalFact`] per `(entity, attribute)`.
/// When a contradicting fact arrives, proactive interference is resolved immediately
/// prior to sleep consolidation by evicting the stale/lower-priority fact and logging
/// a [`ConflictEviction`] record.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SleepGate {
    facts: BTreeMap<(String, String), TemporalFact>,
    eviction_log: Vec<ConflictEviction>,
}

impl SleepGate {
    /// Construct an empty [`SleepGate`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of active conflict-free facts currently retained.
    pub fn len(&self) -> usize {
        self.facts.len()
    }

    /// Whether the active fact store is empty.
    pub fn is_empty(&self) -> bool {
        self.facts.is_empty()
    }

    /// Look up the active retained fact for `(entity, attribute)`.
    pub fn get_fact(&self, entity: &str, attribute: &str) -> Option<&TemporalFact> {
        self.facts
            .get(&(entity.to_string(), attribute.to_string()))
    }

    /// Return all active facts in deterministic `(entity, attribute)` order.
    pub fn active_facts(&self) -> Vec<&TemporalFact> {
        self.facts.values().collect()
    }

    /// Return the chronological log of all [`ConflictEviction`] events.
    pub fn eviction_history(&self) -> &[ConflictEviction] {
        &self.eviction_log
    }

    /// Ingest a [`TemporalFact`], detecting proactive interference if an existing
    /// fact for `(entity, attribute)` holds a contradictory `value`.
    ///
    /// If a contradiction is detected, the lower-priority/stale fact is actively
    /// evicted before consolidation and `Some(ConflictEviction)` is returned.
    pub fn ingest_fact(&mut self, fact: TemporalFact) -> Option<ConflictEviction> {
        let key = (fact.entity.clone(), fact.attribute.clone());
        match self.facts.get(&key) {
            None => {
                self.facts.insert(key, fact);
                None
            }
            Some(existing) if existing.value == fact.value => {
                if fact_has_higher_priority(&fact, existing) {
                    self.facts.insert(key, fact);
                }
                None
            }
            Some(existing) => {
                let existing_cloned = existing.clone();
                let (retained, evicted, reason) = if fact_has_higher_priority(&fact, &existing_cloned)
                {
                    let r = format!(
                        "superseded stale value '{}' (t={}) with '{}' (t={})",
                        existing_cloned.value,
                        existing_cloned.timestamp,
                        fact.value,
                        fact.timestamp
                    );
                    (fact, existing_cloned, r)
                } else {
                    let r = format!(
                        "rejected lower-priority value '{}' (t={}) in favor of '{}' (t={})",
                        fact.value,
                        fact.timestamp,
                        existing_cloned.value,
                        existing_cloned.timestamp
                    );
                    (existing_cloned, fact, r)
                };

                let eviction = ConflictEviction {
                    entity: retained.entity.clone(),
                    attribute: retained.attribute.clone(),
                    evicted_value: evicted.value,
                    evicted_timestamp: evicted.timestamp,
                    evicted_confidence: evicted.confidence,
                    evicted_verified: evicted.verified,
                    retained_value: retained.value.clone(),
                    retained_timestamp: retained.timestamp,
                    retained_confidence: retained.confidence,
                    retained_verified: retained.verified,
                    reason,
                };

                self.facts.insert(key, retained);
                self.eviction_log.push(eviction.clone());
                Some(eviction)
            }
        }
    }

    /// Export all conflict-free active facts ready for sleep consolidation.
    pub fn export_consolidated_facts(&self) -> Vec<TemporalFact> {
        self.facts.values().cloned().collect()
    }
}

/// Deterministic priority comparator for proactive-interference resolution.
fn fact_has_higher_priority(candidate: &TemporalFact, incumbent: &TemporalFact) -> bool {
    if candidate.verified != incumbent.verified {
        return candidate.verified;
    }
    if candidate.timestamp != incumbent.timestamp {
        return candidate.timestamp > incumbent.timestamp;
    }
    let c_conf = if candidate.confidence.is_finite() {
        candidate.confidence
    } else {
        f32::NEG_INFINITY
    };
    let i_conf = if incumbent.confidence.is_finite() {
        incumbent.confidence
    } else {
        f32::NEG_INFINITY
    };
    c_conf > i_conf
}

/// Candidate memory trace processed by [`RrrRenormalizer`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MemoryTrace {
    pub id: String,
    pub energy: f32,
    pub resonance_hits: u32,
    pub verified_coactivations: u32,
    pub weight_vec: Vec<f32>,
}

/// Summary report returned by [`RrrRenormalizer::consolidate`].
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct RrrSleepReport {
    pub input_traces: usize,
    pub pruned_count: usize,
    pub pruned_ids: Vec<String>,
    pub surviving_count: usize,
    pub reinforced_count: usize,
    pub pre_total_energy: f32,
    pub post_reinforce_energy: f32,
    pub post_renormalized_energy: f32,
    pub renormalization_scale: f32,
}

/// RRR Selectionist Sleep Renormalizer (`arXiv:2611.02216`: Ringing, Resonance,
/// Renormalization).
///
/// Prunes unresonant noisy traces, reinforces resonant verified traces, and
/// renormalizes total surviving synaptic energy to `target_total_energy` so
/// persistent memory remains bounded without runaway semantic drift.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RrrRenormalizer {
    pub min_resonance: u32,
    pub target_total_energy: f32,
    pub reinforce_gain: f32,
}

impl Default for RrrRenormalizer {
    fn default() -> Self {
        Self {
            min_resonance: 2,
            target_total_energy: 1.0,
            reinforce_gain: 0.35,
        }
    }
}

impl RrrRenormalizer {
    /// Construct a new [`RrrRenormalizer`].
    pub fn new(min_resonance: u32, target_total_energy: f32, reinforce_gain: f32) -> Self {
        Self {
            min_resonance,
            target_total_energy: target_total_energy.max(0.0),
            reinforce_gain: reinforce_gain.max(0.0),
        }
    }

    /// Execute selectionist pruning, verified-trace reinforcement, and global
    /// synaptic energy renormalization in place on `traces`.
    pub fn consolidate(&self, traces: &mut Vec<MemoryTrace>) -> RrrSleepReport {
        let input_traces = traces.len();
        let pre_total_energy: f32 = traces
            .iter()
            .map(|t| if t.energy.is_finite() { t.energy.max(0.0) } else { 0.0 })
            .sum();

        let mut pruned_ids = Vec::new();
        let mut surviving = Vec::with_capacity(traces.len());

        // Phase 1 (Ringing / Selectionist Pruning): drop noisy unresonant traces.
        for trace in traces.drain(..) {
            let energy_valid = trace.energy.is_finite() && trace.energy > 0.0;
            let unresonant_unverified =
                trace.resonance_hits < self.min_resonance && trace.verified_coactivations == 0;
            if unresonant_unverified || !energy_valid {
                pruned_ids.push(trace.id);
            } else {
                surviving.push(trace);
            }
        }

        // Phase 2 (Resonance / Reinforcement): amplify resonant verified traces.
        let mut reinforced_count = 0usize;
        for trace in &mut surviving {
            if trace.verified_coactivations > 0 && trace.resonance_hits >= self.min_resonance {
                reinforced_count += 1;
                let boost = 1.0
                    + self.reinforce_gain
                        * (trace.verified_coactivations as f32).ln_1p()
                        * (1.0 + 0.25 * (trace.resonance_hits as f32).ln_1p());
                let bounded_boost = boost.clamp(1.0, 8.0);
                trace.energy *= bounded_boost;
                for w in &mut trace.weight_vec {
                    *w *= bounded_boost;
                }
            }
        }

        let post_reinforce_energy: f32 = surviving.iter().map(|t| t.energy).sum();

        // Phase 3 (Renormalization): rescale surviving energy to `target_total_energy`.
        let renormalization_scale =
            if !surviving.is_empty() && post_reinforce_energy > EPS && self.target_total_energy > 0.0
            {
                self.target_total_energy / post_reinforce_energy
            } else {
                0.0
            };

        if renormalization_scale > 0.0 {
            for trace in &mut surviving {
                trace.energy *= renormalization_scale;
                for w in &mut trace.weight_vec {
                    *w *= renormalization_scale;
                }
            }
        } else if self.target_total_energy == 0.0 {
            for trace in &mut surviving {
                trace.energy = 0.0;
                trace.weight_vec.fill(0.0);
            }
        }

        let post_renormalized_energy: f32 = surviving.iter().map(|t| t.energy).sum();
        let pruned_count = pruned_ids.len();
        let surviving_count = surviving.len();
        *traces = surviving;

        RrrSleepReport {
            input_traces,
            pruned_count,
            pruned_ids,
            surviving_count,
            reinforced_count,
            pre_total_energy,
            post_reinforce_energy,
            post_renormalized_energy,
            renormalization_scale,
        }
    }
}

/// One KV token entry buffered before an eviction boundary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KvSpanToken {
    pub key: Vec<f32>,
    pub value: Vec<f32>,
    pub surprise: f32,
}

impl KvSpanToken {
    /// Construct a [`KvSpanToken`] from key, value, and surprise.
    pub fn new(key: Vec<f32>, value: Vec<f32>, surprise: f32) -> Self {
        Self {
            key,
            value,
            surprise,
        }
    }
}

/// Telemetry returned by [`EvictionBoundaryMicroSleep`] checks and triggers.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct MicroSleepReport {
    pub triggered: bool,
    pub pre_kv_len: usize,
    pub post_kv_len: usize,
    pub evict_kv_tokens: usize,
    pub passes_executed: usize,
    pub tokens_baked: usize,
    pub final_recall_mse: f32,
    pub total_evictions: u64,
}

/// Eviction-Boundary Micro-Sleep (`arXiv:2605.26099`).
///
/// Monitors active `kv_len` against `kv_eviction_limit`. At the eviction boundary
/// (`kv_len >= kv_eviction_limit`), executes `micro_sleep_passes` offline recurrent
/// passes baking the buffered KV span into [`ContinuumMemorySystem`] fast/mid
/// weights and returns `evict_kv_tokens = kv_len` so the KV cache can be reset
/// to zero while maintaining `O(1)` wake latency.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvictionBoundaryMicroSleep {
    pub kv_eviction_limit: usize,
    pub micro_sleep_passes: usize,
    pub kv_len: usize,
    pub kv_span: Vec<KvSpanToken>,
    pub total_evictions: u64,
    pub total_tokens_evicted: usize,
}

impl EvictionBoundaryMicroSleep {
    /// Construct an [`EvictionBoundaryMicroSleep`] controller.
    pub fn new(kv_eviction_limit: usize, micro_sleep_passes: usize) -> Self {
        Self {
            kv_eviction_limit,
            micro_sleep_passes: micro_sleep_passes.max(1),
            kv_len: 0,
            kv_span: Vec::new(),
            total_evictions: 0,
            total_tokens_evicted: 0,
        }
    }

    /// Record a new KV token into the active span and trigger micro-sleep if
    /// `kv_len >= kv_eviction_limit`.
    pub fn observe_kv_token(
        &mut self,
        key: Vec<f32>,
        value: Vec<f32>,
        surprise: f32,
        cms: &mut ContinuumMemorySystem,
    ) -> MicroSleepReport {
        self.kv_span.push(KvSpanToken::new(key, value, surprise));
        self.kv_len += 1;
        self.check_and_sleep(cms)
    }

    /// Check active `kv_len` against `kv_eviction_limit`; if at or above the
    /// boundary, run `micro_sleep_passes` recurrent baking passes into `cms`,
    /// wipe `kv_span`/`kv_len`, and return `evict_kv_tokens = pre_kv_len`.
    pub fn check_and_sleep(&mut self, cms: &mut ContinuumMemorySystem) -> MicroSleepReport {
        if self.kv_eviction_limit == 0 || self.kv_len < self.kv_eviction_limit {
            return MicroSleepReport {
                triggered: false,
                pre_kv_len: self.kv_len,
                post_kv_len: self.kv_len,
                evict_kv_tokens: 0,
                passes_executed: 0,
                tokens_baked: 0,
                final_recall_mse: 0.0,
                total_evictions: self.total_evictions,
            };
        }

        let pre_kv_len = self.kv_len;
        let span = std::mem::take(&mut self.kv_span);
        let report = Self::bake_span_into_cms(
            pre_kv_len,
            &span,
            self.micro_sleep_passes,
            cms,
            &mut self.total_evictions,
            &mut self.total_tokens_evicted,
        );
        self.kv_len = 0;
        report
    }

    /// Stateless/external-span variant: inspect an externally tracked `kv_len`
    /// and `kv_span`; when `kv_len >= kv_eviction_limit`, bake `kv_span` into `cms`
    /// and return `evict_kv_tokens = kv_len`.
    pub fn maybe_sleep_for_span(
        &mut self,
        kv_len: usize,
        kv_span: &[KvSpanToken],
        cms: &mut ContinuumMemorySystem,
    ) -> MicroSleepReport {
        self.kv_len = kv_len;
        if self.kv_eviction_limit == 0 || kv_len < self.kv_eviction_limit {
            return MicroSleepReport {
                triggered: false,
                pre_kv_len: kv_len,
                post_kv_len: kv_len,
                evict_kv_tokens: 0,
                passes_executed: 0,
                tokens_baked: 0,
                final_recall_mse: 0.0,
                total_evictions: self.total_evictions,
            };
        }

        let report = Self::bake_span_into_cms(
            kv_len,
            kv_span,
            self.micro_sleep_passes,
            cms,
            &mut self.total_evictions,
            &mut self.total_tokens_evicted,
        );
        self.kv_len = 0;
        self.kv_span.clear();
        report
    }

    fn bake_span_into_cms(
        pre_kv_len: usize,
        span: &[KvSpanToken],
        passes: usize,
        cms: &mut ContinuumMemorySystem,
        total_evictions: &mut u64,
        total_tokens_evicted: &mut usize,
    ) -> MicroSleepReport {
        let mut tokens_baked = 0usize;
        for _ in 0..passes {
            for tok in span {
                // Ensure offline sleep consolidation has sufficient surprise signal.
                let effective_surprise = if tok.surprise.is_finite() {
                    tok.surprise.max(0.6)
                } else {
                    0.6
                };
                cms.step_observe(&tok.key, &tok.value, effective_surprise);
                tokens_baked += 1;
            }
        }
        // Consolidate span residuals into Mid fast weights at the eviction boundary.
        cms.flush_mid_residuals();

        let final_recall_mse = if span.is_empty() || cms.dim == 0 {
            0.0
        } else {
            let mut total_sq = 0.0_f32;
            let mut valid = 0usize;
            for tok in span {
                if tok.key.len() == cms.dim && tok.value.len() == cms.dim {
                    let pred = cms.query(&tok.key);
                    let d = l2_diff(&tok.value, &pred);
                    total_sq += (d * d) / (cms.dim as f32);
                    valid += 1;
                }
            }
            if valid > 0 {
                total_sq / (valid as f32)
            } else {
                0.0
            }
        };

        *total_evictions += 1;
        *total_tokens_evicted += pre_kv_len;

        MicroSleepReport {
            triggered: true,
            pre_kv_len,
            post_kv_len: 0,
            evict_kv_tokens: pre_kv_len,
            passes_executed: passes,
            tokens_baked,
            final_recall_mse,
            total_evictions: *total_evictions,
        }
    }
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    if !x.is_finite() {
        return 0.5;
    }
    1.0 / (1.0 + (-x.clamp(-20.0, 20.0)).exp())
}

#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

#[inline]
fn normalize_vec(v: &[f32]) -> (Vec<f32>, f32) {
    let norm = dot(v, v).sqrt();
    if !norm.is_finite() || norm <= EPS {
        return (vec![0.0; v.len()], 0.0);
    }
    let inv = 1.0 / norm;
    (v.iter().map(|&x| x * inv).collect(), norm)
}

#[inline]
fn l2_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            let d = x - y;
            d * d
        })
        .sum::<f32>()
        .sqrt()
}

fn clamp_l2(v: &mut [f32], max_norm: f32) {
    let norm = dot(v, v).sqrt();
    if norm.is_finite() && norm > max_norm && max_norm > 0.0 {
        let scale = max_norm / norm;
        for x in v.iter_mut() {
            *x *= scale;
        }
    }
}

fn clamp_frobenius(mat: &mut [f32], max_norm: f32) {
    clamp_l2(mat, max_norm);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
        let na = dot(a, a).sqrt();
        let nb = dot(b, b).sqrt();
        if na <= EPS || nb <= EPS {
            return 0.0;
        }
        dot(a, b) / (na * nb)
    }

    #[test]
    fn test_continuum_clock_boundaries_and_associative_recall() {
        let dim = 4;
        let mut cms = ContinuumMemorySystem::new(dim);
        let key_a = [1.0, 0.0, 0.0, 0.0];
        let val_a = [0.2, 0.9, -0.3, 0.5];
        let key_b = [0.0, 1.0, 0.0, 0.0];
        let val_b = [-0.6, 0.4, 0.8, 0.1];

        let baseline_cos = cosine_sim(&cms.query(&key_a), &val_a);
        assert!(baseline_cos.abs() < 1e-6);

        let mut mid_ticks = Vec::new();
        let mut slow_ticks = Vec::new();
        let mut sleep_ticks = Vec::new();

        for step in 1..=260 {
            let (k, v) = if step % 2 == 1 {
                (&key_a, &val_a)
            } else {
                (&key_b, &val_b)
            };
            let stats = cms.step_observe(k, v, 0.9);
            assert!(stats.fast_updated, "Fast must update on step {step}");
            assert_eq!(stats.mid_updated, step % 16 == 0, "Mid mismatch at step {step}");
            assert_eq!(stats.slow_updated, step % 256 == 0, "Slow mismatch at step {step}");
            assert!(!stats.sleep_updated, "Sleep must not trigger before 4096");
            if stats.mid_updated {
                mid_ticks.push(stats.step);
            }
            if stats.slow_updated {
                slow_ticks.push(stats.step);
            }
            if stats.sleep_updated {
                sleep_ticks.push(stats.step);
            }
        }

        assert_eq!(mid_ticks.first().copied(), Some(16));
        assert_eq!(mid_ticks.len(), 260 / 16);
        assert_eq!(slow_ticks, vec![256]);
        assert!(sleep_ticks.is_empty());

        let recalled_a = cms.query(&key_a);
        let recalled_b = cms.query(&key_b);
        assert!(
            cosine_sim(&recalled_a, &val_a) > 0.98,
            "Expected strong recall for key_a, got {:?}",
            recalled_a
        );
        assert!(
            cosine_sim(&recalled_b, &val_b) > 0.98,
            "Expected strong recall for key_b, got {:?}",
            recalled_b
        );
        assert!(
            cms.fast.w_write.iter().any(|&x| x.abs() > 0.0),
            "Self-modifying w_write gate should adapt"
        );
    }

    #[test]
    fn test_continuum_sleep_boundary_at_4096() {
        let mut cms = ContinuumMemorySystem::new(2);
        let k = [1.0, 0.0];
        let v = [0.5, -0.5];
        for step in 1..=4096 {
            let stats = cms.step_observe(&k, &v, 0.8);
            assert_eq!(stats.sleep_updated, step == 4096);
        }
        assert_eq!(cms.sleep.updates_applied, 1);
    }

    #[test]
    fn test_sleep_gate_proactive_interference_eviction() {
        let mut gate = SleepGate::new();

        let first = TemporalFact::new("Task", "offset", "16", 1, 0.85, false);
        assert!(gate.ingest_fact(first).is_none());
        assert_eq!(gate.len(), 1);

        let second = TemporalFact::new("Task", "offset", "24", 2, 0.90, false);
        let eviction = gate
            .ingest_fact(second)
            .expect("Proactive interference should evict stale fact");

        assert_eq!(eviction.entity, "Task");
        assert_eq!(eviction.attribute, "offset");
        assert_eq!(eviction.evicted_value, "16");
        assert_eq!(eviction.evicted_timestamp, 1);
        assert_eq!(eviction.retained_value, "24");
        assert_eq!(eviction.retained_timestamp, 2);

        assert_eq!(gate.len(), 1);
        let retained = gate.get_fact("Task", "offset").unwrap();
        assert_eq!(retained.value, "24");
        assert_eq!(gate.eviction_history().len(), 1);
        assert_eq!(gate.export_consolidated_facts().len(), 1);
    }

    #[test]
    fn test_rrr_renormalizer_prunes_reinforces_and_renormalizes() {
        let target_energy = 2.5_f32;
        let renormalizer = RrrRenormalizer::new(2, target_energy, 0.5);

        let mut traces = vec![
            MemoryTrace {
                id: "noisy_1".to_string(),
                energy: 0.4,
                resonance_hits: 0,
                verified_coactivations: 0,
                weight_vec: vec![0.4, 0.0],
            },
            MemoryTrace {
                id: "noisy_2".to_string(),
                energy: 0.3,
                resonance_hits: 1,
                verified_coactivations: 0,
                weight_vec: vec![0.0, 0.3],
            },
            MemoryTrace {
                id: "resonant_unverified".to_string(),
                energy: 0.6,
                resonance_hits: 3,
                verified_coactivations: 0,
                weight_vec: vec![0.6, 0.0],
            },
            MemoryTrace {
                id: "resonant_verified".to_string(),
                energy: 0.6,
                resonance_hits: 4,
                verified_coactivations: 3,
                weight_vec: vec![0.0, 0.6],
            },
        ];

        let report = renormalizer.consolidate(&mut traces);

        assert_eq!(report.input_traces, 4);
        assert_eq!(report.pruned_count, 2);
        assert_eq!(report.pruned_ids, vec!["noisy_1", "noisy_2"]);
        assert_eq!(report.surviving_count, 2);
        assert_eq!(report.reinforced_count, 1);

        let total_energy: f32 = traces.iter().map(|t| t.energy).sum();
        assert!(
            (total_energy - target_energy).abs() < 1e-4,
            "Total energy {total_energy} did not renormalize to {target_energy}"
        );
        assert!((report.post_renormalized_energy - target_energy).abs() < 1e-4);

        let unverified = traces.iter().find(|t| t.id == "resonant_unverified").unwrap();
        let verified = traces.iter().find(|t| t.id == "resonant_verified").unwrap();
        assert!(
            verified.energy > unverified.energy,
            "Verified resonant trace ({}) must exceed unverified ({})",
            verified.energy,
            unverified.energy
        );
    }

    #[test]
    fn test_eviction_boundary_micro_sleep_bakes_and_resets_kv() {
        let dim = 4;
        let mut cms = ContinuumMemorySystem::new(dim);
        let mut micro_sleep = EvictionBoundaryMicroSleep::new(4, 3);

        let tokens = [
            (vec![1.0, 0.0, 0.0, 0.0], vec![0.8, 0.1, 0.0, 0.2], 0.9),
            (vec![0.0, 1.0, 0.0, 0.0], vec![0.1, 0.9, -0.2, 0.0], 0.8),
            (vec![0.0, 0.0, 1.0, 0.0], vec![-0.3, 0.2, 0.7, 0.4], 0.85),
            (vec![0.0, 0.0, 0.0, 1.0], vec![0.5, -0.4, 0.1, 0.9], 0.95),
        ];

        for (i, (k, v, s)) in tokens.iter().enumerate() {
            let report = micro_sleep.observe_kv_token(k.clone(), v.clone(), *s, &mut cms);
            if i < 3 {
                assert!(!report.triggered);
                assert_eq!(report.evict_kv_tokens, 0);
                assert_eq!(micro_sleep.kv_len, i + 1);
            } else {
                assert!(report.triggered);
                assert_eq!(report.pre_kv_len, 4);
                assert_eq!(report.post_kv_len, 0);
                assert_eq!(report.evict_kv_tokens, 4);
                assert_eq!(report.passes_executed, 3);
                assert_eq!(report.tokens_baked, 12);
                assert!(report.final_recall_mse < 0.05, "MSE too high: {}", report.final_recall_mse);
            }
        }

        assert_eq!(micro_sleep.kv_len, 0);
        assert!(micro_sleep.kv_span.is_empty());
        assert_eq!(micro_sleep.total_evictions, 1);
        assert_eq!(micro_sleep.total_tokens_evicted, 4);

        // Verify KV context remains recalled from ContinuumMemorySystem fast/mid weights after wipe.
        assert!(cms.mid.updates_applied >= 1);
        for (k, v, _) in &tokens {
            let sim = cosine_sim(&cms.query(k), v);
            assert!(sim > 0.95, "Expected baked recall > 0.95, got {sim}");
        }
    }
}
