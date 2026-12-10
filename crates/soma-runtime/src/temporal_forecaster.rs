// SPDX-License-Identifier: Apache-2.0
//! Pure-Rust Micro Patch-to-Quantile Forecaster and `.lobe` Cartridge Engine.
//!
//! Provides a compact (`~16–128 KB`), allocation-light patched MLP + linear-skip
//! quantile forecaster for online runtime telemetry and numeric streams:
//! - [`TelemetrySample`] and [`FutureCovariate`]: structured runtime pressure
//!   and planned compute covariates.
//! - [`QuantileForecast`]: strictly monotonic `[p10, p50, p90]` multi-step
//!   horizon forecasts enforced by construction via `p10 = p50 - softplus(d_lo)`
//!   and `p90 = p50 + softplus(d_hi)`.
//! - [`SleepGateAction`]: proactive sleep-gate decisions (`Continue`,
//!   `ScheduleEvictionMicroSleep`, `TriggerSynapticReset`) ahead of KV/synaptic
//!   saturation.
//! - [`PatchQuantileForecaster`]: deterministic weight initialization,
//!   sub-millisecond forward inference, clipped pinball-loss SGD training
//!   (`fit_pinball_sgd`), numeric stream drift detection, and atomic
//!   BLAKE3-verified `.lobe` cartridge export/reload (`forecaster.safetensors` +
//!   `lobe.json` with `format = "soma.lobe/1.0"`).

use safetensors::tensor::TensorView;
use safetensors::{Dtype, SafeTensors};
use serde::{Deserialize, Serialize};
use soma_core::blake3;
use std::collections::HashMap;
use std::fmt::Write as _;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// Format identifier written into `lobe.json`.
pub const LOBE_FORMAT_VERSION: &str = "soma.lobe/1.0";

/// Lobe cartridge kind written into `lobe.json`.
pub const FORECASTER_LOBE_KIND: &str = "temporal_forecaster";

/// Canonical weights filename inside `<name>.lobe/`.
pub const FORECASTER_WEIGHTS_FILENAME: &str = "forecaster.safetensors";

/// Default gradient L2 clip norm for [`PatchQuantileForecaster::fit_pinball_sgd`].
pub const DEFAULT_MAX_GRAD_NORM: f32 = 1.0;

static ATOMIC_SEQ: AtomicU64 = AtomicU64::new(0);

/// Observed runtime epistemic and resource telemetry sample.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct TelemetrySample {
    pub surprise: f32,
    pub kv_pressure: f32,
    pub conflict_density: f32,
    pub verifier_fail_rate: f32,
}

impl TelemetrySample {
    /// Construct a new [`TelemetrySample`].
    pub fn new(
        surprise: f32,
        kv_pressure: f32,
        conflict_density: f32,
        verifier_fail_rate: f32,
    ) -> Self {
        Self {
            surprise,
            kv_pressure,
            conflict_density,
            verifier_fail_rate,
        }
    }

    /// Compute the scalar combined pressure signal:
    /// `0.5 * surprise + 0.35 * kv_pressure + 0.15 * conflict_density`.
    #[inline]
    pub fn combined_pressure(&self) -> f32 {
        0.5 * sanitize_f32(self.surprise)
            + 0.35 * sanitize_f32(self.kv_pressure)
            + 0.15 * sanitize_f32(self.conflict_density)
    }
}

/// Known future compute and workload covariates supplied to the forecaster.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct FutureCovariate {
    pub escalate_best_of_n: f32,
    pub heavy_lobe_load: f32,
    pub pending_verify_cost: f32,
}

impl FutureCovariate {
    /// Construct a new [`FutureCovariate`].
    pub fn new(
        escalate_best_of_n: f32,
        heavy_lobe_load: f32,
        pending_verify_cost: f32,
    ) -> Self {
        Self {
            escalate_best_of_n,
            heavy_lobe_load,
            pending_verify_cost,
        }
    }

    /// Convert to the canonical 3-element covariate slice array.
    #[inline]
    pub fn to_array(&self) -> [f32; 3] {
        [
            sanitize_f32(self.escalate_best_of_n),
            sanitize_f32(self.heavy_lobe_load),
            sanitize_f32(self.pending_verify_cost),
        ]
    }
}

/// Multi-horizon quantile forecast with monotonic ordering
/// (`p10[h] <= p50[h] <= p90[h]`) guaranteed by construction.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QuantileForecast {
    pub horizon: usize,
    pub p10: Vec<f32>,
    pub p50: Vec<f32>,
    pub p90: Vec<f32>,
}

/// Proactive sleep-gate decision derived from future `p90` pressure bounds.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum SleepGateAction {
    Continue,
    ScheduleEvictionMicroSleep {
        horizon_step: usize,
        predicted_p90: f32,
    },
    TriggerSynapticReset {
        horizon_step: usize,
        predicted_p90: f32,
    },
}

/// Supervised sliding-window training sample for pinball quantile SGD.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ForecastWindow {
    pub history: Vec<f32>,
    pub covariates: Vec<f32>,
    pub targets: Vec<f32>,
}

impl ForecastWindow {
    /// Construct a new [`ForecastWindow`].
    pub fn new(history: Vec<f32>, covariates: Vec<f32>, targets: Vec<f32>) -> Self {
        Self {
            history,
            covariates,
            targets,
        }
    }
}

/// JSON manifest written to `<name>.lobe/lobe.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ForecasterLobeManifest {
    pub format: String,
    pub kind: String,
    pub name: String,
    pub weights_file: String,
    pub weights_blake3: String,
    pub patch_len: usize,
    pub num_patches: usize,
    pub horizon: usize,
    pub covariate_dim: usize,
    pub hidden_dim: usize,
    pub parameter_count: usize,
    pub footprint_bytes: usize,
}

/// Summary returned by [`PatchQuantileForecaster::export_lobe`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ForecasterLobeSummary {
    pub name: String,
    pub lobe_dir: PathBuf,
    pub weights_path: PathBuf,
    pub manifest_path: PathBuf,
    pub weights_blake3: String,
    pub parameter_count: usize,
    pub footprint_bytes: usize,
}

/// Compact pure-Rust patched MLP + linear-skip quantile forecaster operating
/// on flat `Vec<f32>` weight buffers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PatchQuantileForecaster {
    pub patch_len: usize,
    pub num_patches: usize,
    pub horizon: usize,
    pub covariate_dim: usize,
    pub hidden_dim: usize,
    w_patch: Vec<f32>,
    b_patch: Vec<f32>,
    w_mix: Vec<f32>,
    b_mix: Vec<f32>,
    w_head: Vec<f32>,
    b_head: Vec<f32>,
    w_skip: Vec<f32>,
}

impl Default for PatchQuantileForecaster {
    fn default() -> Self {
        Self::new(4, 8, 8, 3, 32)
    }
}

impl PatchQuantileForecaster {
    /// Construct a deterministically initialized [`PatchQuantileForecaster`].
    ///
    /// Zero dimensions are clamped to `1` (`covariate_dim` may be `0` or `>= 1`).
    pub fn new(
        patch_len: usize,
        num_patches: usize,
        horizon: usize,
        covariate_dim: usize,
        hidden_dim: usize,
    ) -> Self {
        let patch_len = patch_len.max(1);
        let num_patches = num_patches.max(1);
        let horizon = horizon.max(1);
        let hidden_dim = hidden_dim.max(1);

        let mix_in_dim = num_patches * hidden_dim + covariate_dim;
        let skip_in_dim = patch_len * num_patches + covariate_dim;
        let out_dim = 3 * horizon;

        let mut rng = DeterministicRng::new(0x5A17_F0EC_A570_0027);

        let w_patch = rng.uniform_vec(hidden_dim * patch_len, 0.5 / (patch_len as f32).sqrt());
        let b_patch = vec![0.0_f32; hidden_dim];

        let w_mix = rng.uniform_vec(hidden_dim * mix_in_dim, 0.5 / (mix_in_dim as f32).sqrt());
        let b_mix = vec![0.0_f32; hidden_dim];

        let w_head = rng.uniform_vec(out_dim * hidden_dim, 0.35 / (hidden_dim as f32).sqrt());
        let mut b_head = vec![0.0_f32; out_dim];
        // Initialize lower/upper softplus offsets slightly negative so initial
        // quantile bands start compact and strictly separated (`softplus(-1.5) ≈ 0.20`).
        for b in &mut b_head[horizon..out_dim] {
            *b = -1.5;
        }

        let w_skip = rng.uniform_vec(out_dim * skip_in_dim, 0.15 / (skip_in_dim as f32).sqrt());

        Self {
            patch_len,
            num_patches,
            horizon,
            covariate_dim,
            hidden_dim,
            w_patch,
            b_patch,
            w_mix,
            b_mix,
            w_head,
            b_head,
            w_skip,
        }
    }

    /// Total scalar `f32` parameter count across all weight and bias buffers.
    pub fn parameter_count(&self) -> usize {
        self.w_patch.len()
            + self.b_patch.len()
            + self.w_mix.len()
            + self.b_mix.len()
            + self.w_head.len()
            + self.b_head.len()
            + self.w_skip.len()
    }

    /// Approximate in-memory parameter footprint in bytes.
    pub fn memory_footprint_bytes(&self) -> usize {
        self.parameter_count() * std::mem::size_of::<f32>()
    }

    /// Expected history length (`patch_len * num_patches`).
    #[inline]
    pub fn history_len(&self) -> usize {
        self.patch_len * self.num_patches
    }

    /// Produce a monotonic `[p10, p50, p90]` quantile forecast for `horizon` steps.
    pub fn forecast(&self, history: &[f32], covariates: &[f32]) -> QuantileForecast {
        let mut scratch = ForwardScratch::new(self);
        self.forward_into(history, covariates, &mut scratch);
        scratch.to_quantile_forecast(self.horizon)
    }

    /// Fit weights using mini/full-batch gradient-clipped pinball quantile loss
    /// over `q in {0.1, 0.5, 0.9}`, returning `(initial_loss, final_loss)`.
    pub fn fit_pinball_sgd(
        &mut self,
        windows: &[ForecastWindow],
        epochs: usize,
        lr: f32,
    ) -> (f32, f32) {
        let initial_loss = self.evaluate_pinball_loss(windows);
        if windows.is_empty() || epochs == 0 || !lr.is_finite() || lr <= 0.0 {
            return (initial_loss, initial_loss);
        }

        let mut scratch = ForwardScratch::new(self);
        let mut grads = GradBuffers::new(self);
        let mix_in_dim = self.num_patches * self.hidden_dim + self.covariate_dim;
        let skip_in_dim = self.history_len() + self.covariate_dim;
        let out_dim = 3 * self.horizon;

        for _ in 0..epochs {
            grads.zero();
            let mut active_terms = 0usize;

            for w in windows {
                let target_steps = self.horizon.min(w.targets.len());
                if target_steps == 0 {
                    continue;
                }

                self.forward_into(&w.history, &w.covariates, &mut scratch);

                let mut d_raw = vec![0.0_f32; out_dim];
                for h in 0..target_steps {
                    let y = sanitize_f32(w.targets[h]);
                    let p50 = scratch.p50[h];
                    let p10 = scratch.p10[h];
                    let p90 = scratch.p90[h];

                    // Pinball derivative wrt quantile prediction, averaged over 3 quantiles.
                    let g10 = pinball_grad(0.1, y, p10) / 3.0;
                    let g50 = pinball_grad(0.5, y, p50) / 3.0;
                    let g90 = pinball_grad(0.9, y, p90) / 3.0;

                    d_raw[h] = g10 + g50 + g90;
                    d_raw[self.horizon + h] = -g10 * sigmoid(scratch.raw_out[self.horizon + h]);
                    d_raw[2 * self.horizon + h] =
                        g90 * sigmoid(scratch.raw_out[2 * self.horizon + h]);
                    active_terms += 1;
                }

                // Backprop through head & skip.
                let mut d_mix_act = vec![0.0_f32; self.hidden_dim];
                for o in 0..out_dim {
                    let g_o = d_raw[o];
                    if g_o == 0.0 {
                        continue;
                    }
                    grads.b_head[o] += g_o;
                    let head_row = o * self.hidden_dim;
                    for j in 0..self.hidden_dim {
                        grads.w_head[head_row + j] += g_o * scratch.a_mix[j];
                        d_mix_act[j] += g_o * self.w_head[head_row + j];
                    }
                    let skip_row = o * skip_in_dim;
                    for s in 0..skip_in_dim {
                        grads.w_skip[skip_row + s] += g_o * scratch.skip_in[s];
                    }
                }

                // Backprop through mix tanh and linear layer.
                let mut d_mix_in = vec![0.0_f32; mix_in_dim];
                for j in 0..self.hidden_dim {
                    let a = scratch.a_mix[j];
                    let dz = d_mix_act[j] * (1.0 - a * a);
                    if dz == 0.0 {
                        continue;
                    }
                    grads.b_mix[j] += dz;
                    let mix_row = j * mix_in_dim;
                    for m in 0..mix_in_dim {
                        grads.w_mix[mix_row + m] += dz * scratch.mix_in[m];
                        d_mix_in[m] += dz * self.w_mix[mix_row + m];
                    }
                }

                // Backprop through shared patch encoder.
                for k in 0..self.num_patches {
                    let patch_offset = k * self.patch_len;
                    let emb_offset = k * self.hidden_dim;
                    for j in 0..self.hidden_dim {
                        let a = scratch.mix_in[emb_offset + j];
                        let dz = d_mix_in[emb_offset + j] * (1.0 - a * a);
                        if dz == 0.0 {
                            continue;
                        }
                        grads.b_patch[j] += dz;
                        let patch_row = j * self.patch_len;
                        for i in 0..self.patch_len {
                            grads.w_patch[patch_row + i] +=
                                dz * scratch.skip_in[patch_offset + i];
                        }
                    }
                }
            }

            if active_terms == 0 {
                break;
            }

            let inv_terms = 1.0 / (active_terms as f32);
            grads.scale(inv_terms);
            grads.clip_l2_norm(DEFAULT_MAX_GRAD_NORM);
            grads.apply_sgd(self, lr);
        }

        let final_loss = self.evaluate_pinball_loss(windows);
        (initial_loss, final_loss)
    }

    /// Compute the mean pinball loss across `windows` for `q in {0.1, 0.5, 0.9}`.
    pub fn evaluate_pinball_loss(&self, windows: &[ForecastWindow]) -> f32 {
        let mut scratch = ForwardScratch::new(self);
        let mut sum = 0.0_f64;
        let mut count = 0usize;

        for w in windows {
            let target_steps = self.horizon.min(w.targets.len());
            if target_steps == 0 {
                continue;
            }
            self.forward_into(&w.history, &w.covariates, &mut scratch);
            for h in 0..target_steps {
                let y = sanitize_f32(w.targets[h]);
                let l10 = pinball_loss(0.1, y, scratch.p10[h]);
                let l50 = pinball_loss(0.5, y, scratch.p50[h]);
                let l90 = pinball_loss(0.9, y, scratch.p90[h]);
                sum += ((l10 + l50 + l90) / 3.0) as f64;
                count += 1;
            }
        }

        if count == 0 {
            0.0
        } else {
            (sum / (count as f64)) as f32
        }
    }

    /// Forecast combined telemetry pressure (`0.5 * surprise + 0.35 * kv_pressure + 0.15 * conflict_density`)
    /// conditioned on `planned` future covariates and choose a proactive sleep-gate action.
    ///
    /// Returns [`SleepGateAction::TriggerSynapticReset`] if any horizon step has
    /// `p90 >= reset_thresh`, [`SleepGateAction::ScheduleEvictionMicroSleep`] if any
    /// horizon step has `p90 >= micro_sleep_thresh`, or [`SleepGateAction::Continue`].
    pub fn evaluate_proactive_sleep_gate(
        &self,
        history: &[TelemetrySample],
        planned: &FutureCovariate,
        micro_sleep_thresh: f32,
        reset_thresh: f32,
    ) -> SleepGateAction {
        let scalar_history: Vec<f32> = history.iter().map(TelemetrySample::combined_pressure).collect();
        let cov = planned.to_array();
        let forecast = self.forecast(&scalar_history, &cov);

        if let Some((horizon_step, &predicted_p90)) = forecast
            .p90
            .iter()
            .enumerate()
            .find(|(_, &v)| v >= reset_thresh)
        {
            return SleepGateAction::TriggerSynapticReset {
                horizon_step,
                predicted_p90,
            };
        }

        if let Some((horizon_step, &predicted_p90)) = forecast
            .p90
            .iter()
            .enumerate()
            .find(|(_, &v)| v >= micro_sleep_thresh)
        {
            return SleepGateAction::ScheduleEvictionMicroSleep {
                horizon_step,
                predicted_p90,
            };
        }

        SleepGateAction::Continue
    }

    /// Detect out-of-band numeric stream drift against the first-step `[p10, p90]`
    /// prediction interval.
    ///
    /// Flags `true` when `observed_next < forecast.p10[0]` or `observed_next > forecast.p90[0]`.
    pub fn detect_numeric_stream_drift(
        &self,
        history: &[f32],
        covariates: &[f32],
        observed_next: f32,
    ) -> (bool, QuantileForecast) {
        let forecast = self.forecast(history, covariates);
        if !observed_next.is_finite() {
            return (true, forecast);
        }
        let drift = match (forecast.p10.first(), forecast.p90.first()) {
            (Some(&lo), Some(&hi)) => observed_next < lo || observed_next > hi,
            _ => false,
        };
        (drift, forecast)
    }

    /// Export this forecaster as a `.lobe` cartridge under `<out_root>/<name>.lobe/`,
    /// writing `forecaster.safetensors` and `lobe.json` (`format = "soma.lobe/1.0"`,
    /// `kind = "temporal_forecaster"`, `weights_blake3`, architecture dimensions).
    pub fn export_lobe(
        &self,
        name: &str,
        out_root: &Path,
    ) -> Result<ForecasterLobeSummary, String> {
        let clean_name = validate_lobe_name(name)?;
        let lobe_dir = out_root.join(format!("{clean_name}.lobe"));
        fs::create_dir_all(&lobe_dir).map_err(|e| {
            format!(
                "failed to create lobe directory {}: {e}",
                lobe_dir.display()
            )
        })?;

        let serialized_weights = self.serialize_safetensors()?;
        let weights_blake3 = blake3_hex(&serialized_weights);
        let weights_path = lobe_dir.join(FORECASTER_WEIGHTS_FILENAME);
        atomic_write_bytes(&weights_path, &serialized_weights)?;

        let parameter_count = self.parameter_count();
        let footprint_bytes = self.memory_footprint_bytes();

        let manifest = ForecasterLobeManifest {
            format: LOBE_FORMAT_VERSION.to_string(),
            kind: FORECASTER_LOBE_KIND.to_string(),
            name: clean_name.to_string(),
            weights_file: FORECASTER_WEIGHTS_FILENAME.to_string(),
            weights_blake3: weights_blake3.clone(),
            patch_len: self.patch_len,
            num_patches: self.num_patches,
            horizon: self.horizon,
            covariate_dim: self.covariate_dim,
            hidden_dim: self.hidden_dim,
            parameter_count,
            footprint_bytes,
        };

        let manifest_json = serde_json::to_vec_pretty(&manifest)
            .map_err(|e| format!("failed to serialize lobe.json: {e}"))?;
        let manifest_path = lobe_dir.join("lobe.json");
        atomic_write_bytes(&manifest_path, &manifest_json)?;

        Ok(ForecasterLobeSummary {
            name: clean_name.to_string(),
            lobe_dir,
            weights_path,
            manifest_path,
            weights_blake3,
            parameter_count,
            footprint_bytes,
        })
    }

    /// Load a [`PatchQuantileForecaster`] from `<lobe_dir>/lobe.json` and
    /// `<lobe_dir>/forecaster.safetensors`, verifying the BLAKE3 digest before
    /// reconstructing tensor weights.
    pub fn load_lobe(lobe_dir: &Path) -> Result<Self, String> {
        let manifest_path = lobe_dir.join("lobe.json");
        let manifest_bytes = fs::read(&manifest_path).map_err(|e| {
            format!("failed to read lobe manifest {}: {e}", manifest_path.display())
        })?;
        let manifest: ForecasterLobeManifest = serde_json::from_slice(&manifest_bytes).map_err(|e| {
            format!(
                "failed to parse lobe manifest {}: {e}",
                manifest_path.display()
            )
        })?;

        if manifest.format != LOBE_FORMAT_VERSION {
            return Err(format!(
                "unsupported lobe format {:?}, expected {:?}",
                manifest.format, LOBE_FORMAT_VERSION
            ));
        }
        if manifest.kind != FORECASTER_LOBE_KIND {
            return Err(format!(
                "unsupported lobe kind {:?}, expected {:?}",
                manifest.kind, FORECASTER_LOBE_KIND
            ));
        }
        if manifest.patch_len == 0
            || manifest.num_patches == 0
            || manifest.horizon == 0
            || manifest.hidden_dim == 0
        {
            return Err("invalid zero architecture dimension in lobe.json".to_string());
        }

        let weights_rel = validate_lobe_name(&manifest.weights_file)?;
        let weights_path = lobe_dir.join(weights_rel);
        let raw_weights = fs::read(&weights_path).map_err(|e| {
            format!("failed to read weights {}: {e}", weights_path.display())
        })?;

        let actual_blake3 = blake3_hex(&raw_weights);
        let expected_blake3 = manifest
            .weights_blake3
            .strip_prefix("blake3:")
            .unwrap_or(&manifest.weights_blake3);
        if actual_blake3 != expected_blake3 {
            return Err(format!(
                "BLAKE3 integrity mismatch for {}: expected {}, got {}",
                weights_path.display(),
                manifest.weights_blake3,
                actual_blake3
            ));
        }

        let tensors = SafeTensors::deserialize(&raw_weights).map_err(|e| {
            format!(
                "failed to deserialize safetensors {}: {e}",
                weights_path.display()
            )
        })?;

        let mix_in_dim = manifest.num_patches * manifest.hidden_dim + manifest.covariate_dim;
        let skip_in_dim = manifest.patch_len * manifest.num_patches + manifest.covariate_dim;
        let out_dim = 3 * manifest.horizon;

        let w_patch = read_f32_tensor(&tensors, "w_patch", &[manifest.hidden_dim, manifest.patch_len])?;
        let b_patch = read_f32_tensor(&tensors, "b_patch", &[manifest.hidden_dim])?;
        let w_mix = read_f32_tensor(&tensors, "w_mix", &[manifest.hidden_dim, mix_in_dim])?;
        let b_mix = read_f32_tensor(&tensors, "b_mix", &[manifest.hidden_dim])?;
        let w_head = read_f32_tensor(&tensors, "w_head", &[out_dim, manifest.hidden_dim])?;
        let b_head = read_f32_tensor(&tensors, "b_head", &[out_dim])?;
        let w_skip = read_f32_tensor(&tensors, "w_skip", &[out_dim, skip_in_dim])?;

        Ok(Self {
            patch_len: manifest.patch_len,
            num_patches: manifest.num_patches,
            horizon: manifest.horizon,
            covariate_dim: manifest.covariate_dim,
            hidden_dim: manifest.hidden_dim,
            w_patch,
            b_patch,
            w_mix,
            b_mix,
            w_head,
            b_head,
            w_skip,
        })
    }

    fn serialize_safetensors(&self) -> Result<Vec<u8>, String> {
        let mix_in_dim = self.num_patches * self.hidden_dim + self.covariate_dim;
        let skip_in_dim = self.history_len() + self.covariate_dim;
        let out_dim = 3 * self.horizon;

        let b_w_patch = f32_slice_to_le_bytes(&self.w_patch);
        let b_b_patch = f32_slice_to_le_bytes(&self.b_patch);
        let b_w_mix = f32_slice_to_le_bytes(&self.w_mix);
        let b_b_mix = f32_slice_to_le_bytes(&self.b_mix);
        let b_w_head = f32_slice_to_le_bytes(&self.w_head);
        let b_b_head = f32_slice_to_le_bytes(&self.b_head);
        let b_w_skip = f32_slice_to_le_bytes(&self.w_skip);

        let views = [
            (
                "w_patch",
                TensorView::new(Dtype::F32, vec![self.hidden_dim, self.patch_len], &b_w_patch)
                    .map_err(|e| format!("TensorView w_patch error: {e}"))?,
            ),
            (
                "b_patch",
                TensorView::new(Dtype::F32, vec![self.hidden_dim], &b_b_patch)
                    .map_err(|e| format!("TensorView b_patch error: {e}"))?,
            ),
            (
                "w_mix",
                TensorView::new(Dtype::F32, vec![self.hidden_dim, mix_in_dim], &b_w_mix)
                    .map_err(|e| format!("TensorView w_mix error: {e}"))?,
            ),
            (
                "b_mix",
                TensorView::new(Dtype::F32, vec![self.hidden_dim], &b_b_mix)
                    .map_err(|e| format!("TensorView b_mix error: {e}"))?,
            ),
            (
                "w_head",
                TensorView::new(Dtype::F32, vec![out_dim, self.hidden_dim], &b_w_head)
                    .map_err(|e| format!("TensorView w_head error: {e}"))?,
            ),
            (
                "b_head",
                TensorView::new(Dtype::F32, vec![out_dim], &b_b_head)
                    .map_err(|e| format!("TensorView b_head error: {e}"))?,
            ),
            (
                "w_skip",
                TensorView::new(Dtype::F32, vec![out_dim, skip_in_dim], &b_w_skip)
                    .map_err(|e| format!("TensorView w_skip error: {e}"))?,
            ),
        ];

        let mut metadata = HashMap::new();
        metadata.insert("format".to_string(), LOBE_FORMAT_VERSION.to_string());
        metadata.insert("kind".to_string(), FORECASTER_LOBE_KIND.to_string());
        metadata.insert("patch_len".to_string(), self.patch_len.to_string());
        metadata.insert("num_patches".to_string(), self.num_patches.to_string());
        metadata.insert("horizon".to_string(), self.horizon.to_string());
        metadata.insert("covariate_dim".to_string(), self.covariate_dim.to_string());
        metadata.insert("hidden_dim".to_string(), self.hidden_dim.to_string());

        safetensors::serialize(views, &Some(metadata))
            .map_err(|e| format!("failed to serialize forecaster.safetensors: {e}"))
    }

    fn forward_into(&self, history: &[f32], covariates: &[f32], scratch: &mut ForwardScratch) {
        let total_hist = self.history_len();
        let skip_in_dim = total_hist + self.covariate_dim;
        let mix_in_dim = self.num_patches * self.hidden_dim + self.covariate_dim;
        let out_dim = 3 * self.horizon;

        // 1. Fill left-padded history + covariates into `skip_in`.
        if history.is_empty() {
            scratch.skip_in[..total_hist].fill(0.0);
        } else if history.len() >= total_hist {
            let start = history.len() - total_hist;
            for (dst, &src) in scratch.skip_in[..total_hist]
                .iter_mut()
                .zip(&history[start..])
            {
                *dst = sanitize_f32(src);
            }
        } else {
            let pad = total_hist - history.len();
            let pad_val = sanitize_f32(history[0]);
            scratch.skip_in[..pad].fill(pad_val);
            for (dst, &src) in scratch.skip_in[pad..total_hist]
                .iter_mut()
                .zip(history.iter())
            {
                *dst = sanitize_f32(src);
            }
        }

        for c in 0..self.covariate_dim {
            let v = covariates.get(c).copied().map(sanitize_f32).unwrap_or(0.0);
            scratch.skip_in[total_hist + c] = v;
            scratch.mix_in[self.num_patches * self.hidden_dim + c] = v;
        }

        // 2. Patch encoder (`tanh`).
        for k in 0..self.num_patches {
            let patch = &scratch.skip_in[k * self.patch_len..(k + 1) * self.patch_len];
            let emb_offset = k * self.hidden_dim;
            for j in 0..self.hidden_dim {
                let row = &self.w_patch[j * self.patch_len..(j + 1) * self.patch_len];
                let z = self.b_patch[j] + dot(row, patch);
                scratch.mix_in[emb_offset + j] = z.tanh();
            }
        }

        // 3. Mixing hidden layer (`tanh`).
        for j in 0..self.hidden_dim {
            let row = &self.w_mix[j * mix_in_dim..(j + 1) * mix_in_dim];
            let z = self.b_mix[j] + dot(row, &scratch.mix_in[..mix_in_dim]);
            scratch.a_mix[j] = z.tanh();
        }

        // 4. Output head + direct linear skip.
        for o in 0..out_dim {
            let head_row = &self.w_head[o * self.hidden_dim..(o + 1) * self.hidden_dim];
            let skip_row = &self.w_skip[o * skip_in_dim..(o + 1) * skip_in_dim];
            let val = self.b_head[o]
                + dot(head_row, &scratch.a_mix)
                + dot(skip_row, &scratch.skip_in[..skip_in_dim]);
            scratch.raw_out[o] = clamp_finite(val, 1.0e12);
        }

        // 5. Monotonic quantile projection by construction.
        for h in 0..self.horizon {
            let p50 = scratch.raw_out[h];
            let sp_lo = softplus(scratch.raw_out[self.horizon + h]);
            let sp_hi = softplus(scratch.raw_out[2 * self.horizon + h]);
            scratch.p50[h] = p50;
            scratch.p10[h] = p50 - sp_lo;
            scratch.p90[h] = p50 + sp_hi;
        }
    }
}

struct ForwardScratch {
    skip_in: Vec<f32>,
    mix_in: Vec<f32>,
    a_mix: Vec<f32>,
    raw_out: Vec<f32>,
    p10: Vec<f32>,
    p50: Vec<f32>,
    p90: Vec<f32>,
}

impl ForwardScratch {
    fn new(model: &PatchQuantileForecaster) -> Self {
        let skip_in_dim = model.history_len() + model.covariate_dim;
        let mix_in_dim = model.num_patches * model.hidden_dim + model.covariate_dim;
        let out_dim = 3 * model.horizon;
        Self {
            skip_in: vec![0.0; skip_in_dim],
            mix_in: vec![0.0; mix_in_dim],
            a_mix: vec![0.0; model.hidden_dim],
            raw_out: vec![0.0; out_dim],
            p10: vec![0.0; model.horizon],
            p50: vec![0.0; model.horizon],
            p90: vec![0.0; model.horizon],
        }
    }

    fn to_quantile_forecast(&self, horizon: usize) -> QuantileForecast {
        QuantileForecast {
            horizon,
            p10: self.p10.clone(),
            p50: self.p50.clone(),
            p90: self.p90.clone(),
        }
    }
}

struct GradBuffers {
    w_patch: Vec<f32>,
    b_patch: Vec<f32>,
    w_mix: Vec<f32>,
    b_mix: Vec<f32>,
    w_head: Vec<f32>,
    b_head: Vec<f32>,
    w_skip: Vec<f32>,
}

impl GradBuffers {
    fn new(model: &PatchQuantileForecaster) -> Self {
        Self {
            w_patch: vec![0.0; model.w_patch.len()],
            b_patch: vec![0.0; model.b_patch.len()],
            w_mix: vec![0.0; model.w_mix.len()],
            b_mix: vec![0.0; model.b_mix.len()],
            w_head: vec![0.0; model.w_head.len()],
            b_head: vec![0.0; model.b_head.len()],
            w_skip: vec![0.0; model.w_skip.len()],
        }
    }

    fn zero(&mut self) {
        self.w_patch.fill(0.0);
        self.b_patch.fill(0.0);
        self.w_mix.fill(0.0);
        self.b_mix.fill(0.0);
        self.w_head.fill(0.0);
        self.b_head.fill(0.0);
        self.w_skip.fill(0.0);
    }

    fn scale(&mut self, factor: f32) {
        for buf in [
            &mut self.w_patch,
            &mut self.b_patch,
            &mut self.w_mix,
            &mut self.b_mix,
            &mut self.w_head,
            &mut self.b_head,
            &mut self.w_skip,
        ] {
            for v in buf.iter_mut() {
                *v *= factor;
            }
        }
    }

    fn clip_l2_norm(&mut self, max_norm: f32) {
        let mut norm_sq = 0.0_f64;
        for buf in [
            &self.w_patch,
            &self.b_patch,
            &self.w_mix,
            &self.b_mix,
            &self.w_head,
            &self.b_head,
            &self.w_skip,
        ] {
            for &v in buf.iter() {
                let d = v as f64;
                norm_sq += d * d;
            }
        }
        let norm = norm_sq.sqrt() as f32;
        if norm > max_norm && norm.is_finite() {
            self.scale(max_norm / norm);
        }
    }

    fn apply_sgd(&self, model: &mut PatchQuantileForecaster, lr: f32) {
        apply_sgd_slice(&mut model.w_patch, &self.w_patch, lr);
        apply_sgd_slice(&mut model.b_patch, &self.b_patch, lr);
        apply_sgd_slice(&mut model.w_mix, &self.w_mix, lr);
        apply_sgd_slice(&mut model.b_mix, &self.b_mix, lr);
        apply_sgd_slice(&mut model.w_head, &self.w_head, lr);
        apply_sgd_slice(&mut model.b_head, &self.b_head, lr);
        apply_sgd_slice(&mut model.w_skip, &self.w_skip, lr);
    }
}

#[inline]
fn apply_sgd_slice(params: &mut [f32], grads: &[f32], lr: f32) {
    for (p, &g) in params.iter_mut().zip(grads.iter()) {
        if g.is_finite() {
            *p -= lr * g;
        }
    }
}

#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut sum = 0.0_f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        sum += x * y;
    }
    sum
}

#[inline]
fn sanitize_f32(v: f32) -> f32 {
    if v.is_finite() {
        v
    } else {
        0.0
    }
}

#[inline]
fn clamp_finite(v: f32, bound: f32) -> f32 {
    if !v.is_finite() {
        0.0
    } else {
        v.clamp(-bound, bound)
    }
}

/// Numerically bounded `softplus(x) = ln(1 + exp(x)) >= 0.0`.
#[inline]
fn softplus(x: f32) -> f32 {
    if !x.is_finite() {
        return 0.0;
    }
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp().max(0.0)
    } else {
        (1.0_f32 + x.exp()).ln().max(0.0)
    }
}

/// Logistic sigmoid `1 / (1 + exp(-x))`, the derivative of `softplus(x)`.
#[inline]
fn sigmoid(x: f32) -> f32 {
    if !x.is_finite() {
        return 0.5;
    }
    if x >= 0.0 {
        let z = (-x).exp();
        1.0 / (1.0 + z)
    } else {
        let z = x.exp();
        z / (1.0 + z)
    }
}

#[inline]
fn pinball_loss(q: f32, target: f32, pred: f32) -> f32 {
    let err = target - pred;
    if err >= 0.0 {
        q * err
    } else {
        (q - 1.0) * err
    }
}

#[inline]
fn pinball_grad(q: f32, target: f32, pred: f32) -> f32 {
    if target > pred {
        -q
    } else if target < pred {
        1.0 - q
    } else {
        0.0
    }
}

struct DeterministicRng {
    state: u64,
}

impl DeterministicRng {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_signed_unit(&mut self) -> f32 {
        let bits = (self.next_u64() >> 40) as u32;
        let u = (bits as f32) / ((1u32 << 24) as f32);
        (u * 2.0) - 1.0
    }

    fn uniform_vec(&mut self, len: usize, scale: f32) -> Vec<f32> {
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            out.push(self.next_signed_unit() * scale);
        }
        out
    }
}

fn validate_lobe_name(name: &str) -> Result<&str, String> {
    let clean = name.trim();
    if clean.is_empty() || clean.contains('/') || clean.contains('\\') || clean.contains("..") {
        return Err(format!("invalid lobe path segment: {name:?}"));
    }
    Ok(clean)
}

fn f32_slice_to_le_bytes(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * std::mem::size_of::<f32>());
    for &v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn read_f32_tensor(
    tensors: &SafeTensors<'_>,
    name: &str,
    expected_shape: &[usize],
) -> Result<Vec<f32>, String> {
    let view = tensors
        .tensor(name)
        .map_err(|e| format!("missing tensor {name:?}: {e}"))?;
    if view.dtype() != Dtype::F32 {
        return Err(format!(
            "tensor {name:?} dtype mismatch: expected F32, got {:?}",
            view.dtype()
        ));
    }
    if view.shape() != expected_shape {
        return Err(format!(
            "tensor {name:?} shape mismatch: expected {:?}, got {:?}",
            expected_shape,
            view.shape()
        ));
    }
    let data = view.data();
    let expected_len: usize = expected_shape.iter().product::<usize>() * 4;
    if data.len() != expected_len {
        return Err(format!(
            "tensor {name:?} byte length mismatch: expected {expected_len}, got {}",
            data.len()
        ));
    }
    let mut out = Vec::with_capacity(expected_len / 4);
    for chunk in data.chunks_exact(4) {
        out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(out)
}

/// Compute lowercase 64-character BLAKE3 hex digest for arbitrary bytes.
pub fn blake3_hex(bytes: &[u8]) -> String {
    let digest = blake3::hash(bytes);
    let mut out = String::with_capacity(64);
    for b in digest {
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

fn atomic_write_bytes(dest: &Path, bytes: &[u8]) -> Result<(), String> {
    if let Some(parent) = dest.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| {
                format!("failed to create parent directory {}: {e}", parent.display())
            })?;
        }
    }

    let file_name = dest
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("artifact");
    let seq = ATOMIC_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = dest.with_file_name(format!(".{file_name}.tmp.{}.{seq}", std::process::id()));

    let write_res = (|| -> Result<(), String> {
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)
            .map_err(|e| format!("failed to create temp file {}: {e}", tmp_path.display()))?;
        file.write_all(bytes)
            .map_err(|e| format!("failed to write temp file {}: {e}", tmp_path.display()))?;
        file.sync_all()
            .map_err(|e| format!("failed to sync temp file {}: {e}", tmp_path.display()))?;
        fs::rename(&tmp_path, dest).map_err(|e| {
            format!(
                "failed to rename {} -> {}: {e}",
                tmp_path.display(),
                dest.display()
            )
        })?;
        Ok(())
    })();

    if write_res.is_err() {
        let _ = fs::remove_file(&tmp_path);
    }
    write_res
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;
    use tempfile::TempDir;

    #[test]
    fn quantile_monotonicity_holds_across_random_and_extreme_inputs() {
        let model = PatchQuantileForecaster::default();
        let mut rng = DeterministicRng::new(0xDEADBEEF_1234_5678);

        for case in 0..128 {
            let len = if case == 0 { 0 } else { (case % 40) + 1 };
            let mut history = Vec::with_capacity(len);
            for _ in 0..len {
                let scale = match case % 4 {
                    0 => 1.0,
                    1 => 100.0,
                    2 => 10_000.0,
                    _ => 0.001,
                };
                history.push(rng.next_signed_unit() * scale);
            }
            let covariates = [
                rng.next_signed_unit() * 10.0,
                rng.next_signed_unit() * 10.0,
                rng.next_signed_unit() * 10.0,
            ];

            let forecast = model.forecast(&history, &covariates);
            assert_eq!(forecast.horizon, model.horizon);
            assert_eq!(forecast.p10.len(), model.horizon);
            assert_eq!(forecast.p50.len(), model.horizon);
            assert_eq!(forecast.p90.len(), model.horizon);

            for h in 0..model.horizon {
                assert!(
                    forecast.p10[h].is_finite()
                        && forecast.p50[h].is_finite()
                        && forecast.p90[h].is_finite(),
                    "non-finite forecast at case={case}, h={h}"
                );
                assert!(
                    forecast.p10[h] <= forecast.p50[h] && forecast.p50[h] <= forecast.p90[h],
                    "monotonicity violated at case={case}, h={h}: p10={}, p50={}, p90={}",
                    forecast.p10[h],
                    forecast.p50[h],
                    forecast.p90[h]
                );
            }
        }
    }

    #[test]
    fn pinball_sgd_converges_on_synthetic_rising_surprise_and_covariate_spikes() {
        let mut model = PatchQuantileForecaster::new(4, 6, 6, 3, 24);
        assert!(
            model.memory_footprint_bytes() >= 16 * 1024
                && model.memory_footprint_bytes() <= 128 * 1024,
            "unexpected footprint: {} bytes",
            model.memory_footprint_bytes()
        );

        let mut windows = Vec::new();
        for i in 0..48 {
            let base = 0.08 + 0.006 * (i as f32);
            let spike_active = if i % 3 == 0 { 1.0_f32 } else { 0.0_f32 };
            let heavy_load = if i % 3 == 0 { 0.85_f32 } else { 0.15_f32 };
            let verify_cost = if i % 4 == 0 { 0.6_f32 } else { 0.1_f32 };

            let mut history = Vec::with_capacity(24);
            for t in 0..24 {
                history.push(base + 0.012 * (t as f32));
            }
            let last_hist = *history.last().unwrap();
            let mut targets = Vec::with_capacity(6);
            for h in 0..6 {
                let ramp = 0.015 * ((h + 1) as f32);
                let cov_bump = 0.28 * spike_active + 0.22 * heavy_load + 0.08 * verify_cost;
                targets.push(last_hist + ramp + cov_bump);
            }

            windows.push(ForecastWindow::new(
                history,
                vec![spike_active, heavy_load, verify_cost],
                targets,
            ));
        }

        let (initial_loss, final_loss) = model.fit_pinball_sgd(&windows, 180, 0.06);
        assert!(
            final_loss < initial_loss * 0.5,
            "pinball loss did not converge strongly: initial={initial_loss}, final={final_loss}"
        );
    }

    #[test]
    fn proactive_sleep_gate_distinguishes_calm_and_saturation_regimes() {
        let mut model = PatchQuantileForecaster::new(4, 4, 4, 3, 24);

        let mut windows = Vec::new();
        // Calm trajectories: low pressure, low planned covariates -> calm future pressure (~0.12).
        for i in 0..16 {
            let level = 0.08 + 0.004 * (i as f32);
            let history = (0..16).map(|t| level + 0.001 * (t as f32)).collect();
            let targets = vec![level + 0.01; 4];
            windows.push(ForecastWindow::new(history, vec![0.0, 0.1, 0.05], targets));
        }
        // Rising surprise + heavy lobe load -> saturation pressure (> 0.85).
        for i in 0..16 {
            let level = 0.35 + 0.01 * (i as f32);
            let history: Vec<f32> = (0..16).map(|t| level + 0.018 * (t as f32)).collect();
            let last = *history.last().unwrap();
            let targets = (0..4).map(|h| last + 0.18 + 0.04 * (h as f32)).collect();
            windows.push(ForecastWindow::new(history, vec![1.0, 0.95, 0.7], targets));
        }

        let (init_loss, final_loss) = model.fit_pinball_sgd(&windows, 220, 0.06);
        assert!(final_loss < init_loss);

        let calm_history: Vec<TelemetrySample> = (0..16)
            .map(|_| TelemetrySample::new(0.10, 0.10, 0.05, 0.0))
            .collect();
        let calm_cov = FutureCovariate::new(0.0, 0.1, 0.05);
        let calm_action = model.evaluate_proactive_sleep_gate(&calm_history, &calm_cov, 0.65, 0.85);
        assert_eq!(calm_action, SleepGateAction::Continue);

        let hot_history: Vec<TelemetrySample> = (0..16)
            .map(|t| {
                let s = 0.40 + 0.025 * (t as f32);
                TelemetrySample::new(s, 0.55, 0.30, 0.25)
            })
            .collect();
        let hot_cov = FutureCovariate::new(1.0, 0.95, 0.7);
        let hot_action = model.evaluate_proactive_sleep_gate(&hot_history, &hot_cov, 0.65, 0.85);
        match hot_action {
            SleepGateAction::ScheduleEvictionMicroSleep { predicted_p90, .. } => {
                assert!(predicted_p90 >= 0.65);
            }
            SleepGateAction::TriggerSynapticReset { predicted_p90, .. } => {
                assert!(predicted_p90 >= 0.85);
            }
            SleepGateAction::Continue => {
                panic!("expected proactive sleep-gate escalation on rising pressure + heavy load");
            }
        }
    }

    #[test]
    fn numeric_stream_drift_detects_anomalies_outside_quantile_band() {
        let mut model = PatchQuantileForecaster::new(4, 4, 4, 3, 24);
        let mut windows = Vec::new();
        for i in 0..32 {
            let phase = (i as f32) * 0.2;
            let history: Vec<f32> = (0..16)
                .map(|t| 1.0 + 0.05 * ((phase + (t as f32) * 0.15).sin()))
                .collect();
            let targets: Vec<f32> = (0..4)
                .map(|h| 1.0 + 0.05 * ((phase + ((16 + h) as f32) * 0.15).sin()))
                .collect();
            windows.push(ForecastWindow::new(history, vec![0.0, 0.0, 0.0], targets));
        }

        let (init_loss, final_loss) = model.fit_pinball_sgd(&windows, 200, 0.05);
        assert!(final_loss < init_loss);

        let calm_history: Vec<f32> = (0..16)
            .map(|t| 1.0 + 0.05 * (((t as f32) * 0.15).sin()))
            .collect();
        let calm_next = 1.0 + 0.05 * ((16.0_f32 * 0.15).sin());
        let (calm_drift, calm_fc) =
            model.detect_numeric_stream_drift(&calm_history, &[0.0, 0.0, 0.0], calm_next);
        assert!(
            !calm_drift,
            "calm tick {calm_next} flagged as drift against [{}, {}]",
            calm_fc.p10[0], calm_fc.p90[0]
        );

        let (spike_drift, spike_fc) =
            model.detect_numeric_stream_drift(&calm_history, &[0.0, 0.0, 0.0], 5.5);
        assert!(
            spike_drift,
            "anomalous spike 5.5 missed against [{}, {}]",
            spike_fc.p10[0], spike_fc.p90[0]
        );
    }

    #[test]
    fn lobe_export_and_blake3_verified_reload_produce_bit_identical_forecasts() {
        let mut model = PatchQuantileForecaster::default();
        let windows = vec![ForecastWindow::new(
            (0..32).map(|t| 0.1 + 0.02 * (t as f32)).collect(),
            vec![0.5, 0.8, 0.2],
            vec![0.8, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.15],
        )];
        model.fit_pinball_sgd(&windows, 40, 0.05);

        let dir = TempDir::new().unwrap();
        let summary = model.export_lobe("telemetry_sleep_gate", dir.path()).unwrap();

        assert!(summary.lobe_dir.ends_with("telemetry_sleep_gate.lobe"));
        assert!(summary.weights_path.ends_with("forecaster.safetensors"));
        assert!(summary.manifest_path.ends_with("lobe.json"));

        let manifest_raw = fs::read_to_string(&summary.manifest_path).unwrap();
        let manifest: ForecasterLobeManifest = serde_json::from_str(&manifest_raw).unwrap();
        assert_eq!(manifest.format, "soma.lobe/1.0");
        assert_eq!(manifest.kind, "temporal_forecaster");
        assert_eq!(manifest.weights_blake3, summary.weights_blake3);
        assert_eq!(manifest.patch_len, model.patch_len);
        assert_eq!(manifest.num_patches, model.num_patches);
        assert_eq!(manifest.horizon, model.horizon);
        assert_eq!(manifest.covariate_dim, model.covariate_dim);
        assert_eq!(manifest.hidden_dim, model.hidden_dim);

        let reloaded = PatchQuantileForecaster::load_lobe(&summary.lobe_dir).unwrap();
        assert_eq!(reloaded, model);

        let probe_hist: Vec<f32> = (0..32).map(|t| 0.15 + 0.01 * (t as f32)).collect();
        let probe_cov = [0.7, 0.6, 0.3];
        let f_orig = model.forecast(&probe_hist, &probe_cov);
        let f_reloaded = reloaded.forecast(&probe_hist, &probe_cov);
        assert_eq!(f_orig.p10, f_reloaded.p10);
        assert_eq!(f_orig.p50, f_reloaded.p50);
        assert_eq!(f_orig.p90, f_reloaded.p90);

        // Tampering with safetensors bytes must trigger BLAKE3 verification failure.
        let mut tampered = fs::read(&summary.weights_path).unwrap();
        let last_idx = tampered.len() - 1;
        tampered[last_idx] ^= 0xFF;
        fs::write(&summary.weights_path, tampered).unwrap();
        let err = PatchQuantileForecaster::load_lobe(&summary.lobe_dir).unwrap_err();
        assert!(err.contains("BLAKE3"), "unexpected tamper error: {err}");
    }

    #[test]
    fn forecast_latency_stays_within_budget() {
        let model = PatchQuantileForecaster::default();
        let history: Vec<f32> = (0..32).map(|t| 0.2 + 0.01 * (t as f32)).collect();
        let covariates = [0.5, 0.4, 0.2];

        // Warmup
        let _ = std::hint::black_box(model.forecast(&history, &covariates));

        let iters = 200u32;
        let start = Instant::now();
        for _ in 0..iters {
            let _ = std::hint::black_box(model.forecast(&history, &covariates));
        }
        let elapsed_us = start.elapsed().as_secs_f64() * 1_000_000.0 / (iters as f64);

        let budget_us = if cfg!(debug_assertions) {
            5000.0
        } else {
            50.0
        };
        assert!(
            elapsed_us < budget_us,
            "forecast latency {elapsed_us:.2} us exceeded budget {budget_us:.2} us"
        );
    }
}
