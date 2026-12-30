// SPDX-License-Identifier: Apache-2.0
//! Tier 3 Homeostatic Trust-Region Governor for [`TitansFastWeightCortex`].
//!
//! Enforces deterministic, bounded per-turn L2 step limits, activation-space
//! KL-proxy trust regions, total Frobenius drift balls around the Epoch
//! baseline, verification-success decay, and atomic `< 1 ms` baseline reset.

use serde::{Deserialize, Serialize};

use crate::plasticity::{CowF32Buffer, TitansFastWeightCortex};

/// Default maximum per-turn L2 norm of the weight delta (`||W_new - W_prev||_2`).
pub const DEFAULT_MAX_TURN_L2_DELTA: f32 = 0.5;
/// Default maximum total Frobenius distance from the Epoch baseline (`||W - W_base||_F`).
pub const DEFAULT_MAX_TOTAL_FROB_NORM: f32 = 4.0;
/// Default maximum per-turn activation KL proxy (`0.5 * ||(W_new - W_prev) @ key||_2^2`).
pub const DEFAULT_MAX_APPROX_KL: f32 = 0.15;
/// Default decay factor applied toward Epoch baseline on verification success.
pub const DEFAULT_SUCCESS_DECAY_FACTOR: f32 = 0.5;

/// Small interior guard so f32 rounding after rescaling stays strictly within bounds.
const BOUND_EPS_SCALE: f32 = 1.0 - 1.0e-5;

/// Trust-region bounds and verification-success decay configuration.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TrustRegionConfig {
    pub max_turn_l2_delta: f32,
    pub max_total_frob_norm: f32,
    pub max_approx_kl: f32,
    pub success_decay_factor: f32,
}

impl Default for TrustRegionConfig {
    fn default() -> Self {
        Self {
            max_turn_l2_delta: DEFAULT_MAX_TURN_L2_DELTA,
            max_total_frob_norm: DEFAULT_MAX_TOTAL_FROB_NORM,
            max_approx_kl: DEFAULT_MAX_APPROX_KL,
            success_decay_factor: DEFAULT_SUCCESS_DECAY_FACTOR,
        }
    }
}

/// Telemetry returned by [`HomeostaticTrustRegion::bounded_update`].
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct HomeostaticStepReport {
    pub applied: bool,
    pub clipped_by_l2: bool,
    pub clipped_by_kl: bool,
    pub delta_l2: f32,
    pub approx_kl: f32,
    pub post_frob_norm: f32,
}

/// Deterministic homeostatic wrapper around [`TitansFastWeightCortex`].
///
/// Tracks an immutable Epoch `baseline_weights` snapshot and guarantees every
/// mid-session fast-weight update remains inside both the per-turn trust region
/// and the cumulative Frobenius ball around the Epoch baseline.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HomeostaticTrustRegion {
    pub cortex: TitansFastWeightCortex,
    pub baseline_weights: Vec<f32>,
    pub config: TrustRegionConfig,
}

impl HomeostaticTrustRegion {
    /// Wrap an existing [`TitansFastWeightCortex`], capturing its current
    /// `fast_weights` as the Epoch baseline.
    pub fn new(cortex: TitansFastWeightCortex, config: TrustRegionConfig) -> Self {
        let baseline_weights = cortex.fast_weights.to_vec();
        Self {
            cortex,
            baseline_weights,
            config,
        }
    }

    /// Construct a fresh zero-baseline [`HomeostaticTrustRegion`] for hidden dimension `dim`.
    pub fn with_dim(dim: usize, config: TrustRegionConfig) -> Self {
        Self::new(TitansFastWeightCortex::new(dim), config)
    }

    /// Construct a [`HomeostaticTrustRegion`] with an explicit Epoch `baseline_weights` vector.
    pub fn with_baseline(
        cortex: TitansFastWeightCortex,
        baseline_weights: Vec<f32>,
        config: TrustRegionConfig,
    ) -> Self {
        Self {
            cortex,
            baseline_weights,
            config,
        }
    }

    /// Return the current Frobenius distance `||fast_weights - baseline_weights||_F`.
    pub fn frob_norm_from_baseline(&self) -> f32 {
        l2_diff(&self.cortex.fast_weights, &self.baseline_weights)
    }

    /// Execute a surprise-gated Titans update bounded by per-turn L2, KL-proxy,
    /// and total Frobenius trust-region constraints.
    pub fn bounded_update(
        &mut self,
        key: &[f32],
        value: &[f32],
        surprise: f32,
    ) -> HomeostaticStepReport {
        if self.cortex.fast_weights.len() != self.baseline_weights.len() {
            return HomeostaticStepReport {
                applied: false,
                clipped_by_l2: false,
                clipped_by_kl: false,
                delta_l2: 0.0,
                approx_kl: 0.0,
                post_frob_norm: self.frob_norm_from_baseline(),
            };
        }

        let prev_weights = self.cortex.fast_weights.clone();
        if !self.cortex.update_from_surprise(key, value, surprise) {
            return HomeostaticStepReport {
                applied: false,
                clipped_by_l2: false,
                clipped_by_kl: false,
                delta_l2: 0.0,
                approx_kl: 0.0,
                post_frob_norm: self.frob_norm_from_baseline(),
            };
        }

        let dim = self.cortex.dim;
        let len = self.cortex.fast_weights.len();
        let mut delta = Vec::with_capacity(len);
        let mut raw_delta_sq = 0.0_f32;
        for i in 0..len {
            let d = self.cortex.fast_weights[i] - prev_weights[i];
            if !d.is_finite() {
                self.cortex.fast_weights = prev_weights;
                return HomeostaticStepReport {
                    applied: false,
                    clipped_by_l2: false,
                    clipped_by_kl: false,
                    delta_l2: 0.0,
                    approx_kl: 0.0,
                    post_frob_norm: self.frob_norm_from_baseline(),
                };
            }
            raw_delta_sq += d * d;
            delta.push(d);
        }

        let raw_delta_l2 = raw_delta_sq.sqrt();
        let raw_approx_kl = compute_approx_kl(&delta, key, dim);

        let mut scale = 1.0_f32;
        let mut clipped_by_l2 = false;
        let mut clipped_by_kl = false;

        let max_l2 = self.config.max_turn_l2_delta.max(0.0);
        if raw_delta_l2 > max_l2 && raw_delta_l2 > 0.0 {
            clipped_by_l2 = true;
            let l2_scale = if max_l2 == 0.0 {
                0.0
            } else {
                (max_l2 / raw_delta_l2) * BOUND_EPS_SCALE
            };
            scale = scale.min(l2_scale);
        }

        let max_kl = self.config.max_approx_kl.max(0.0);
        if raw_approx_kl > max_kl && raw_approx_kl > 0.0 {
            clipped_by_kl = true;
            let kl_scale = if max_kl == 0.0 {
                0.0
            } else {
                (max_kl / raw_approx_kl).sqrt() * BOUND_EPS_SCALE
            };
            scale = scale.min(kl_scale);
        }

        if scale < 1.0 {
            for i in 0..len {
                self.cortex.fast_weights[i] = prev_weights[i] + scale * delta[i];
            }
        }

        // Project back onto the cumulative Frobenius ball around `baseline_weights`.
        let max_frob = self.config.max_total_frob_norm.max(0.0);
        let diff_frob = l2_diff(&self.cortex.fast_weights, &self.baseline_weights);
        if diff_frob > max_frob && diff_frob > 0.0 {
            let proj = if max_frob == 0.0 {
                0.0
            } else {
                (max_frob / diff_frob) * BOUND_EPS_SCALE
            };
            for i in 0..len {
                let base = self.baseline_weights[i];
                let dev = self.cortex.fast_weights[i] - base;
                self.cortex.fast_weights[i] = base + proj * dev;
            }
        }

        let final_delta: Vec<f32> = self
            .cortex
            .fast_weights
            .iter()
            .zip(prev_weights.iter())
            .map(|(&w_new, &w_old)| w_new - w_old)
            .collect();
        let delta_l2 = final_delta.iter().map(|&d| d * d).sum::<f32>().sqrt();
        let approx_kl = compute_approx_kl(&final_delta, key, dim);
        let post_frob_norm = self.frob_norm_from_baseline();

        HomeostaticStepReport {
            applied: true,
            clipped_by_l2,
            clipped_by_kl,
            delta_l2,
            approx_kl,
            post_frob_norm,
        }
    }

    /// Decay fast weights back toward `baseline_weights` and damp momentum after
    /// verified task completion so transient session adaptations do not linger.
    pub fn on_verification_success(&mut self) {
        let factor = if self.config.success_decay_factor.is_finite() {
            self.config.success_decay_factor.clamp(0.0, 1.0)
        } else {
            DEFAULT_SUCCESS_DECAY_FACTOR
        };

        for (w, &base) in self
            .cortex
            .fast_weights
            .iter_mut()
            .zip(self.baseline_weights.iter())
        {
            *w = base + factor * (*w - base);
        }

        for s in &mut self.cortex.momentum {
            *s *= factor;
        }
    }

    /// Atomic `< 1 ms` reset of fast weights, momentum, and update counter
    /// back to the Epoch baseline.
    pub fn reset_to_epoch_baseline(&mut self) {
        let len = self.baseline_weights.len();
        if self.cortex.fast_weights.len() == len {
            self.cortex
                .fast_weights
                .copy_from_slice(&self.baseline_weights);
        } else {
            self.cortex.fast_weights = self.baseline_weights.clone().into();
        }
        self.cortex.momentum = CowF32Buffer::zeroed_shared(len);
        self.cortex.updates_applied = 0;
    }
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

#[inline]
fn compute_approx_kl(delta: &[f32], key: &[f32], dim: usize) -> f32 {
    if dim == 0 || key.len() != dim || delta.len() != dim.saturating_mul(dim) {
        return 0.0;
    }
    let mut sq_norm = 0.0_f32;
    for i in 0..dim {
        let row = &delta[i * dim..(i + 1) * dim];
        let mut dot = 0.0_f32;
        for (&w, &k) in row.iter().zip(key.iter()) {
            dot += w * k;
        }
        sq_norm += dot * dot;
    }
    0.5 * sq_norm
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use super::*;

    #[test]
    fn huge_noisy_surprise_is_clipped_within_l2_and_kl_bounds() {
        let dim = 8;
        let config = TrustRegionConfig {
            max_turn_l2_delta: 0.5,
            max_total_frob_norm: 4.0,
            max_approx_kl: 0.15,
            success_decay_factor: 0.5,
        };
        let mut governor = HomeostaticTrustRegion::with_dim(dim, config);
        governor.cortex.theta = 2.5;

        // Large key & value vectors induce a massive raw outer-product delta and KL proxy.
        let key = vec![1.5_f32; dim];
        let value = vec![4.0_f32; dim];

        let report = governor.bounded_update(&key, &value, 0.99);
        assert!(report.applied);
        assert!(report.clipped_by_l2, "expected L2 trust-region clip");
        assert!(report.clipped_by_kl, "expected KL-proxy trust-region clip");
        assert!(
            report.delta_l2 <= config.max_turn_l2_delta,
            "delta_l2 {} exceeded max_turn_l2_delta {}",
            report.delta_l2,
            config.max_turn_l2_delta
        );
        assert!(
            report.approx_kl <= config.max_approx_kl,
            "approx_kl {} exceeded max_approx_kl {}",
            report.approx_kl,
            config.max_approx_kl
        );
        assert!(report.post_frob_norm <= config.max_total_frob_norm);
    }

    #[test]
    fn repeated_updates_never_exceed_max_total_frob_norm() {
        let dim = 16;
        let config = TrustRegionConfig {
            max_turn_l2_delta: 0.5,
            max_total_frob_norm: 2.0,
            max_approx_kl: 0.15,
            success_decay_factor: 0.5,
        };
        let mut cortex = TitansFastWeightCortex::new(dim);
        cortex.alpha_decay = 0.0;
        cortex.theta = 0.8;

        // Start from a non-zero Epoch baseline to verify projection around baseline.
        let baseline: Vec<f32> = (0..dim * dim)
            .map(|i| ((i % 7) as f32 - 3.0) * 0.02)
            .collect();
        cortex.fast_weights = baseline.clone().into();

        let mut governor = HomeostaticTrustRegion::with_baseline(cortex, baseline, config);

        for step in 0..64 {
            let key: Vec<f32> = (0..dim)
                .map(|j| (((step * 3 + j) % 5) as f32 + 0.5) * 0.4)
                .collect();
            let value: Vec<f32> = (0..dim)
                .map(|j| (((step + j * 2) % 7) as f32 + 1.0) * 1.5)
                .collect();
            let report = governor.bounded_update(&key, &value, 0.95);
            assert!(report.applied);
            assert!(
                report.post_frob_norm <= config.max_total_frob_norm,
                "step {step}: post_frob_norm {} exceeded max_total_frob_norm {}",
                report.post_frob_norm,
                config.max_total_frob_norm
            );
            assert!(
                governor.frob_norm_from_baseline() <= config.max_total_frob_norm,
                "step {step}: direct frob norm exceeded bound"
            );
        }
    }

    #[test]
    fn verification_success_monotonically_decays_toward_baseline_and_resets_fast() {
        let dim = 8;
        let config = TrustRegionConfig::default();
        let baseline = vec![0.1_f32; dim * dim];
        let mut cortex = TitansFastWeightCortex::new(dim);
        cortex.fast_weights = baseline.clone().into();

        let mut governor = HomeostaticTrustRegion::with_baseline(cortex, baseline.clone(), config);
        let key = vec![0.8_f32; dim];
        let value = vec![2.0_f32; dim];
        let report = governor.bounded_update(&key, &value, 0.9);
        assert!(report.applied);

        let mut prev_dist = governor.frob_norm_from_baseline();
        assert!(prev_dist > 0.0);

        for _ in 0..6 {
            governor.on_verification_success();
            let next_dist = governor.frob_norm_from_baseline();
            assert!(
                next_dist < prev_dist,
                "expected monotonic decay toward baseline: {next_dist} < {prev_dist}"
            );
            let ratio = next_dist / prev_dist;
            assert!(
                (ratio - config.success_decay_factor).abs() < 1e-4,
                "expected decay ratio ~{}, got {ratio}",
                config.success_decay_factor
            );
            prev_dist = next_dist;
        }

        let start = Instant::now();
        governor.reset_to_epoch_baseline();
        let elapsed = start.elapsed();
        assert!(
            elapsed.as_millis() < 1,
            "baseline reset took {:?}, expected < 1 ms",
            elapsed
        );
        assert_eq!(governor.frob_norm_from_baseline(), 0.0);
        assert_eq!(governor.cortex.fast_weights, baseline);
        assert!(governor.cortex.momentum.iter().all(|&m| m == 0.0));
        assert_eq!(governor.cortex.updates_applied, 0);
    }

    #[test]
    fn gated_out_surprise_leaves_weights_unchanged() {
        let mut governor = HomeostaticTrustRegion::with_dim(4, TrustRegionConfig::default());
        let report = governor.bounded_update(&[1.0; 4], &[2.0; 4], 0.1);
        assert!(!report.applied);
        assert!(!report.clipped_by_l2);
        assert!(!report.clipped_by_kl);
        assert_eq!(report.delta_l2, 0.0);
        assert_eq!(report.approx_kl, 0.0);
        assert_eq!(report.post_frob_norm, 0.0);
    }
}
