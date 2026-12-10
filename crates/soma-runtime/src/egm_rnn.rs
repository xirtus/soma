// SPDX-License-Identifier: Apache-2.0
//! Coupled Symplectic EGM-RNN Solver and 4-Port Heterogeneous Multimodal Swarm.
//!
//! Composes directly with [`soma_core::egm_port`] to co-settle four heterogeneous
//! [`EgmPort`] organs over a shared continuous Energy-Guided Manifold (`EgmTensor`)
//! using damped symplectic Hamiltonian dynamics with per-substep hard projection:
//! - [`DeltaNetTemporalPort`] (Port A — SSM / Temporal Momentum): anchors $S_t$
//!   smoothly toward $S_{t-1}$ via `E = 0.5 * inertia * ||S - S_prev||^2`.
//! - [`JepaCriticPort`] (Port B — Predictive World Model): pulls toward
//!   `pass_attractor` and repels from `failure_attractor` with dynamic
//!   surprise-weighted precision gain.
//! - [`HandbookEbmPort`] (Port C — Hard $E_{\text{hard}} = \infty$ Invariants):
//!   enforces box bounds `(min_val, max_val)` and exact `clamped_entries`
//!   with `0.0` error after every relaxation step.
//! - [`VlaSpatialPort`] (Port D — Multimodal Vision-Language-Action Grounding):
//!   grounds `VisionVla` spatial sensor potentials into the shared manifold
//!   via shift-invariant 4D [`RelativityCoords`].

use soma_core::egm_port::{EgmError, EgmPort, EgmTensor, ModalityId, RelativityCoords};
use std::time::Instant;

/// Default number of damped symplectic relaxation steps per recurrent tick.
pub const DEFAULT_RELAX_STEPS: usize = 12;
/// Default symplectic integration step size `dt`.
pub const DEFAULT_SYMPLECTIC_DT: f32 = 0.15;
/// Default momentum damping factor in `[0.0, 1.0]`.
pub const DEFAULT_SYMPLECTIC_DAMPING: f32 = 0.80;
/// Default L2 gradient norm threshold for early exit.
pub const DEFAULT_CONVERGE_GRAD_NORM: f32 = 1.0e-4;

fn ensure_finite(slice: &[f32], context: &'static str) -> Result<(), EgmError> {
    if slice.iter().any(|v| !v.is_finite()) {
        return Err(EgmError::InvalidState(context));
    }
    Ok(())
}

fn ensure_nonneg_finite(val: f32, context: &'static str) -> Result<(), EgmError> {
    if !val.is_finite() || val < 0.0 {
        return Err(EgmError::InvalidState(context));
    }
    Ok(())
}

fn ensure_pos_finite(val: f32, context: &'static str) -> Result<(), EgmError> {
    if !val.is_finite() || val <= 0.0 {
        return Err(EgmError::InvalidState(context));
    }
    Ok(())
}

fn validate_tensor_match(egm_state: &EgmTensor, reference: &EgmTensor) -> Result<(), EgmError> {
    if egm_state.rows != reference.rows || egm_state.cols != reference.cols {
        return Err(EgmError::ShapeMismatch {
            expected: reference.len(),
            got: egm_state.len(),
        });
    }
    Ok(())
}

fn validate_port_io(
    egm_state: &EgmTensor,
    coords: &[RelativityCoords],
    grad_out: &EgmTensor,
) -> Result<(), EgmError> {
    if grad_out.rows != egm_state.rows || grad_out.cols != egm_state.cols {
        return Err(EgmError::ShapeMismatch {
            expected: egm_state.len(),
            got: grad_out.len(),
        });
    }
    if coords.len() != egm_state.rows {
        return Err(EgmError::ShapeMismatch {
            expected: egm_state.rows,
            got: coords.len(),
        });
    }
    ensure_finite(&egm_state.data, "non-finite element in egm_state")
}

fn clamp_box(data: &mut [f32], min_val: f32, max_val: f32) -> Result<(), EgmError> {
    for (idx, val) in data.iter_mut().enumerate() {
        if !val.is_finite() {
            return Err(EgmError::HardConstraintViolation(format!(
                "non-finite element at index {idx}"
            )));
        }
        *val = val.clamp(min_val, max_val);
    }
    Ok(())
}

/// Port A — SSM / Temporal Momentum (`DeltaNetTemporalPort`).
///
/// Pulls `S_t` smoothly toward the recurrent anchor `prev_state` ($S_{t-1}$)
/// with energy `E = 0.5 * inertia * ||S - S_prev||^2` and precision gain
/// `precision_weight`.
#[derive(Debug, Clone, PartialEq)]
pub struct DeltaNetTemporalPort {
    pub name: String,
    pub modality: ModalityId,
    pub prev_state: EgmTensor,
    pub inertia: f32,
    pub precision_weight: f32,
}

impl DeltaNetTemporalPort {
    /// Construct a temporal momentum port anchored at `prev_state`.
    pub fn new(
        prev_state: EgmTensor,
        inertia: f32,
        precision_weight: f32,
    ) -> Result<Self, EgmError> {
        ensure_finite(&prev_state.data, "non-finite element in prev_state")?;
        ensure_nonneg_finite(inertia, "inertia must be finite and non-negative")?;
        ensure_nonneg_finite(
            precision_weight,
            "precision_weight must be finite and non-negative",
        )?;
        Ok(Self {
            name: "deltanet-temporal".to_owned(),
            modality: ModalityId::Text,
            prev_state,
            inertia,
            precision_weight,
        })
    }

    /// Override the human-readable port name.
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    /// Override the port modality identifier.
    pub fn with_modality(mut self, modality: ModalityId) -> Self {
        self.modality = modality;
        self
    }

    /// Atomically update the recurrent temporal anchor $S_{t-1}$ between ticks.
    pub fn update_anchor(&mut self, next_prev_state: EgmTensor) -> Result<(), EgmError> {
        validate_tensor_match(&next_prev_state, &self.prev_state)?;
        ensure_finite(&next_prev_state.data, "non-finite element in next_prev_state")?;
        self.prev_state = next_prev_state;
        Ok(())
    }
}

impl EgmPort for DeltaNetTemporalPort {
    fn port_name(&self) -> &str {
        &self.name
    }

    fn modality(&self) -> ModalityId {
        self.modality
    }

    fn precision_weight(&self) -> f32 {
        self.precision_weight
    }

    fn compute_energy_grad(
        &self,
        egm_state: &EgmTensor,
        coords: &[RelativityCoords],
        grad_out: &mut EgmTensor,
    ) -> Result<f32, EgmError> {
        validate_tensor_match(egm_state, &self.prev_state)?;
        validate_port_io(egm_state, coords, grad_out)?;

        let mut energy = 0.0_f64;
        let inertia_f64 = self.inertia as f64;
        for i in 0..egm_state.len() {
            let diff = egm_state.data[i] - self.prev_state.data[i];
            let diff_f64 = diff as f64;
            energy += 0.5 * inertia_f64 * diff_f64 * diff_f64;
            grad_out.data[i] += self.inertia * diff;
        }
        Ok(energy as f32)
    }
}

/// Port B — Predictive World Model (`JepaCriticPort`).
///
/// Pulls `S` toward `pass_attractor` while repelling from `failure_attractor`
/// via a bounded Gaussian RBF barrier, modulated by dynamic surprise-weighted
/// precision gain `base_precision * (1.0 + surprise)`.
#[derive(Debug, Clone, PartialEq)]
pub struct JepaCriticPort {
    pub name: String,
    pub modality: ModalityId,
    pub pass_attractor: EgmTensor,
    pub failure_attractor: EgmTensor,
    pub pass_stiffness: f32,
    pub failure_repulsion: f32,
    pub repulsion_sigma: f32,
    pub base_precision: f32,
    pub surprise: f32,
}

impl JepaCriticPort {
    /// Construct a JEPA predictive world-model critic port.
    pub fn new(
        pass_attractor: EgmTensor,
        failure_attractor: EgmTensor,
        base_precision: f32,
        surprise: f32,
    ) -> Result<Self, EgmError> {
        validate_tensor_match(&failure_attractor, &pass_attractor)?;
        ensure_finite(&pass_attractor.data, "non-finite element in pass_attractor")?;
        ensure_finite(
            &failure_attractor.data,
            "non-finite element in failure_attractor",
        )?;
        ensure_nonneg_finite(
            base_precision,
            "base_precision must be finite and non-negative",
        )?;
        ensure_nonneg_finite(surprise, "surprise must be finite and non-negative")?;

        Ok(Self {
            name: "jepa-critic".to_owned(),
            modality: ModalityId::CodeAst,
            pass_attractor,
            failure_attractor,
            pass_stiffness: 1.0,
            failure_repulsion: 1.0,
            repulsion_sigma: 1.0,
            base_precision,
            surprise,
        })
    }

    /// Override the human-readable port name.
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    /// Override the port modality identifier.
    pub fn with_modality(mut self, modality: ModalityId) -> Self {
        self.modality = modality;
        self
    }

    /// Configure pass stiffness and bounded failure-attractor repulsion parameters.
    pub fn with_repulsion_params(
        mut self,
        pass_stiffness: f32,
        failure_repulsion: f32,
        repulsion_sigma: f32,
    ) -> Result<Self, EgmError> {
        ensure_nonneg_finite(
            pass_stiffness,
            "pass_stiffness must be finite and non-negative",
        )?;
        ensure_nonneg_finite(
            failure_repulsion,
            "failure_repulsion must be finite and non-negative",
        )?;
        ensure_pos_finite(
            repulsion_sigma,
            "repulsion_sigma must be finite and strictly positive",
        )?;
        self.pass_stiffness = pass_stiffness;
        self.failure_repulsion = failure_repulsion;
        self.repulsion_sigma = repulsion_sigma;
        Ok(self)
    }

    /// Update dynamic epistemic surprise, scaling `precision_weight()`.
    pub fn set_surprise(&mut self, surprise: f32) -> Result<(), EgmError> {
        ensure_nonneg_finite(surprise, "surprise must be finite and non-negative")?;
        self.surprise = surprise;
        Ok(())
    }
}

impl EgmPort for JepaCriticPort {
    fn port_name(&self) -> &str {
        &self.name
    }

    fn modality(&self) -> ModalityId {
        self.modality
    }

    fn precision_weight(&self) -> f32 {
        self.base_precision * (1.0 + self.surprise)
    }

    fn compute_energy_grad(
        &self,
        egm_state: &EgmTensor,
        coords: &[RelativityCoords],
        grad_out: &mut EgmTensor,
    ) -> Result<f32, EgmError> {
        validate_tensor_match(egm_state, &self.pass_attractor)?;
        validate_tensor_match(egm_state, &self.failure_attractor)?;
        validate_port_io(egm_state, coords, grad_out)?;

        let mut pass_energy = 0.0_f64;
        let mut fail_dist_sq = 0.0_f64;
        let pass_k = self.pass_stiffness as f64;

        for i in 0..egm_state.len() {
            let s = egm_state.data[i];
            let pass_diff = (s - self.pass_attractor.data[i]) as f64;
            pass_energy += 0.5 * pass_k * pass_diff * pass_diff;
            grad_out.data[i] += self.pass_stiffness * (s - self.pass_attractor.data[i]);

            let fail_diff = (s - self.failure_attractor.data[i]) as f64;
            fail_dist_sq += fail_diff * fail_diff;
        }

        let sigma_sq = (self.repulsion_sigma as f64) * (self.repulsion_sigma as f64);
        let rbf = (-fail_dist_sq / (2.0 * sigma_sq)).exp();
        let fail_energy = (self.failure_repulsion as f64) * rbf;
        let repel_coeff = ((self.failure_repulsion as f64) * rbf / sigma_sq) as f32;

        if repel_coeff != 0.0 {
            for i in 0..egm_state.len() {
                let fail_diff = egm_state.data[i] - self.failure_attractor.data[i];
                grad_out.data[i] -= repel_coeff * fail_diff;
            }
        }

        Ok((pass_energy + fail_energy) as f32)
    }
}

/// Port C — Hard $E_{\text{hard}} = \infty$ Invariants (`HandbookEbmPort`).
///
/// Holds exact clamped `(index, value)` invariants and bounded box limits
/// `(min_val, max_val)`. [`HandbookEbmPort::hard_project`] enforces every
/// verified index to its exact target value with `0.0` violation after each
/// relaxation sub-step.
#[derive(Debug, Clone, PartialEq)]
pub struct HandbookEbmPort {
    pub name: String,
    pub modality: ModalityId,
    pub clamped_entries: Vec<(usize, f32)>,
    pub min_val: f32,
    pub max_val: f32,
    pub boundary_stiffness: f32,
    pub precision_weight: f32,
}

impl HandbookEbmPort {
    /// Construct a hard-invariant `.handbook` EBM port.
    pub fn new(
        clamped_entries: Vec<(usize, f32)>,
        min_val: f32,
        max_val: f32,
        precision_weight: f32,
    ) -> Result<Self, EgmError> {
        if !min_val.is_finite() || !max_val.is_finite() || min_val > max_val {
            return Err(EgmError::HardConstraintViolation(
                "handbook box bounds must be finite with min_val <= max_val".to_owned(),
            ));
        }
        ensure_nonneg_finite(
            precision_weight,
            "precision_weight must be finite and non-negative",
        )?;

        for &(idx, val) in &clamped_entries {
            if !val.is_finite() || val < min_val || val > max_val {
                return Err(EgmError::HardConstraintViolation(format!(
                    "clamped entry ({idx}, {val}) violates box bounds [{min_val}, {max_val}]"
                )));
            }
        }
        // Reject conflicting duplicate indices atomically.
        for i in 0..clamped_entries.len() {
            let (idx_i, val_i) = clamped_entries[i];
            for &(idx_j, val_j) in &clamped_entries[(i + 1)..] {
                if idx_i == idx_j && val_i != val_j {
                    return Err(EgmError::HardConstraintViolation(format!(
                        "conflicting clamped values for index {idx_i}: {val_i} vs {val_j}"
                    )));
                }
            }
        }

        Ok(Self {
            name: "handbook-ebm".to_owned(),
            modality: ModalityId::CodeAst,
            clamped_entries,
            min_val,
            max_val,
            boundary_stiffness: 1.0,
            precision_weight,
        })
    }

    /// Override the human-readable port name.
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    /// Override the port modality identifier.
    pub fn with_modality(mut self, modality: ModalityId) -> Self {
        self.modality = modality;
        self
    }

    /// Set soft barrier stiffness outside `[min_val, max_val]` and away from `clamped_entries`.
    pub fn with_boundary_stiffness(mut self, boundary_stiffness: f32) -> Result<Self, EgmError> {
        ensure_nonneg_finite(
            boundary_stiffness,
            "boundary_stiffness must be finite and non-negative",
        )?;
        self.boundary_stiffness = boundary_stiffness;
        Ok(self)
    }

    /// Return the maximum absolute error across all `clamped_entries` and box bounds.
    pub fn max_violation(&self, egm_state: &EgmTensor) -> Result<f32, EgmError> {
        ensure_finite(&egm_state.data, "non-finite element in egm_state")?;
        let mut max_err = 0.0_f32;
        for &val in &egm_state.data {
            if val < self.min_val {
                max_err = max_err.max(self.min_val - val);
            } else if val > self.max_val {
                max_err = max_err.max(val - self.max_val);
            }
        }
        for &(idx, target) in &self.clamped_entries {
            let actual = egm_state.data.get(idx).ok_or_else(|| {
                EgmError::HardConstraintViolation(format!(
                    "clamped index {idx} out of bounds for len {}",
                    egm_state.len()
                ))
            })?;
            max_err = max_err.max((*actual - target).abs());
        }
        Ok(max_err)
    }
}

impl EgmPort for HandbookEbmPort {
    fn port_name(&self) -> &str {
        &self.name
    }

    fn modality(&self) -> ModalityId {
        self.modality
    }

    fn precision_weight(&self) -> f32 {
        self.precision_weight
    }

    fn compute_energy_grad(
        &self,
        egm_state: &EgmTensor,
        coords: &[RelativityCoords],
        grad_out: &mut EgmTensor,
    ) -> Result<f32, EgmError> {
        validate_port_io(egm_state, coords, grad_out)?;

        let mut energy = 0.0_f64;
        let k = self.boundary_stiffness;
        let k_f64 = k as f64;

        for (i, &s) in egm_state.data.iter().enumerate() {
            if s < self.min_val {
                let d = s - self.min_val;
                energy += 0.5 * k_f64 * (d as f64) * (d as f64);
                grad_out.data[i] += k * d;
            } else if s > self.max_val {
                let d = s - self.max_val;
                energy += 0.5 * k_f64 * (d as f64) * (d as f64);
                grad_out.data[i] += k * d;
            }
        }

        for &(idx, target) in &self.clamped_entries {
            let actual = egm_state.data.get(idx).ok_or_else(|| {
                EgmError::HardConstraintViolation(format!(
                    "clamped index {idx} out of bounds for len {}",
                    egm_state.len()
                ))
            })?;
            let d = *actual - target;
            energy += 0.5 * k_f64 * (d as f64) * (d as f64);
            grad_out.data[idx] += k * d;
        }

        Ok(energy as f32)
    }

    fn hard_project(&self, egm_state: &mut EgmTensor) -> Result<(), EgmError> {
        clamp_box(&mut egm_state.data, self.min_val, self.max_val)?;
        let len = egm_state.data.len();
        for &(idx, target) in &self.clamped_entries {
            let slot = egm_state.data.get_mut(idx).ok_or_else(|| {
                EgmError::HardConstraintViolation(format!(
                    "clamped index {idx} out of bounds for len {len}"
                ))
            })?;
            *slot = target;
        }
        Ok(())
    }
}

/// Port D — Multimodal Vision-Language-Action Grounding (`VlaSpatialPort`).
///
/// Grounds `VisionVla` spatial sensor potentials `(target_state, anchor_coords)`
/// into the shared EGM field using shift-invariant 4D [`RelativityCoords`].
#[derive(Debug, Clone, PartialEq)]
pub struct VlaSpatialPort {
    pub name: String,
    pub target_state: EgmTensor,
    pub anchor_coords: Vec<RelativityCoords>,
    pub precision_weight: f32,
    pub relational_coupling: f32,
    pub spatial_bounds: Option<(f32, f32)>,
}

impl VlaSpatialPort {
    /// Construct a `VisionVla` spatial grounding port.
    pub fn new(
        target_state: EgmTensor,
        anchor_coords: Vec<RelativityCoords>,
        precision_weight: f32,
    ) -> Result<Self, EgmError> {
        if anchor_coords.len() != target_state.rows {
            return Err(EgmError::ShapeMismatch {
                expected: target_state.rows,
                got: anchor_coords.len(),
            });
        }
        ensure_finite(&target_state.data, "non-finite element in target_state")?;
        ensure_nonneg_finite(
            precision_weight,
            "precision_weight must be finite and non-negative",
        )?;

        Ok(Self {
            name: "vla-spatial".to_owned(),
            target_state,
            anchor_coords,
            precision_weight,
            relational_coupling: 0.25,
            spatial_bounds: None,
        })
    }

    /// Override the human-readable port name.
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    /// Configure shift-invariant pairwise relational coupling stiffness.
    pub fn with_relational_coupling(mut self, relational_coupling: f32) -> Result<Self, EgmError> {
        ensure_nonneg_finite(
            relational_coupling,
            "relational_coupling must be finite and non-negative",
        )?;
        self.relational_coupling = relational_coupling;
        Ok(self)
    }

    /// Attach bounded physical VLA actuator limits `(min_val, max_val)` enforced by `hard_project`.
    pub fn with_spatial_bounds(mut self, min_val: f32, max_val: f32) -> Result<Self, EgmError> {
        if !min_val.is_finite() || !max_val.is_finite() || min_val > max_val {
            return Err(EgmError::HardConstraintViolation(
                "VLA spatial bounds must be finite with min_val <= max_val".to_owned(),
            ));
        }
        self.spatial_bounds = Some((min_val, max_val));
        Ok(self)
    }

    /// Update the live VLA sensory target and coordinate anchors between ticks.
    pub fn update_observation(
        &mut self,
        target_state: EgmTensor,
        anchor_coords: Vec<RelativityCoords>,
    ) -> Result<(), EgmError> {
        validate_tensor_match(&target_state, &self.target_state)?;
        if anchor_coords.len() != target_state.rows {
            return Err(EgmError::ShapeMismatch {
                expected: target_state.rows,
                got: anchor_coords.len(),
            });
        }
        ensure_finite(&target_state.data, "non-finite element in target_state")?;
        self.target_state = target_state;
        self.anchor_coords = anchor_coords;
        Ok(())
    }
}

fn edge_kernel(a0: &RelativityCoords, a1: &RelativityCoords, c0: &RelativityCoords, c1: &RelativityCoords) -> f32 {
    let (ax, ay, ah) = a0.relative_delta(a1);
    let (cx, cy, ch) = c0.relative_delta(c1);
    let dx = (cx - ax) as f64 / 64.0;
    let dy = (cy - ay) as f64 / 64.0;
    let dh = (ch - ah) as f64 / 4.0;
    let dist_sq = dx * dx + dy * dy + dh * dh;
    (-0.5 * dist_sq).exp() as f32
}

impl EgmPort for VlaSpatialPort {
    fn port_name(&self) -> &str {
        &self.name
    }

    fn modality(&self) -> ModalityId {
        ModalityId::VisionVla
    }

    fn precision_weight(&self) -> f32 {
        self.precision_weight
    }

    fn compute_energy_grad(
        &self,
        egm_state: &EgmTensor,
        coords: &[RelativityCoords],
        grad_out: &mut EgmTensor,
    ) -> Result<f32, EgmError> {
        validate_tensor_match(egm_state, &self.target_state)?;
        validate_port_io(egm_state, coords, grad_out)?;

        let rows = egm_state.rows;
        let cols = egm_state.cols;
        let mut energy = 0.0_f64;

        // Unary per-row spatial grounding potential.
        for r in 0..rows {
            let modality_gain = if coords[r].modality_id == ModalityId::VisionVla {
                1.0_f32
            } else {
                0.75_f32
            };
            let gain_f64 = modality_gain as f64;
            let row_offset = r * cols;
            for c in 0..cols {
                let idx = row_offset + c;
                let diff = egm_state.data[idx] - self.target_state.data[idx];
                energy += 0.5 * gain_f64 * (diff as f64) * (diff as f64);
                grad_out.data[idx] += modality_gain * diff;
            }
        }

        // Shift-invariant pairwise relational potential via RelativityCoords::relative_delta.
        if rows >= 2 && self.relational_coupling > 0.0 {
            for r in 0..(rows - 1) {
                let k = self.relational_coupling
                    * edge_kernel(
                        &self.anchor_coords[r],
                        &self.anchor_coords[r + 1],
                        &coords[r],
                        &coords[r + 1],
                    );
                let k_f64 = k as f64;
                let off_a = r * cols;
                let off_b = (r + 1) * cols;
                for c in 0..cols {
                    let s_diff = egm_state.data[off_a + c] - egm_state.data[off_b + c];
                    let t_diff = self.target_state.data[off_a + c] - self.target_state.data[off_b + c];
                    let rel_diff = s_diff - t_diff;
                    energy += 0.5 * k_f64 * (rel_diff as f64) * (rel_diff as f64);
                    let g = k * rel_diff;
                    grad_out.data[off_a + c] += g;
                    grad_out.data[off_b + c] -= g;
                }
            }
        }

        Ok(energy as f32)
    }

    fn hard_project(&self, egm_state: &mut EgmTensor) -> Result<(), EgmError> {
        if let Some((min_val, max_val)) = self.spatial_bounds {
            clamp_box(&mut egm_state.data, min_val, max_val)?;
        } else {
            ensure_finite(&egm_state.data, "non-finite element in egm_state")?;
        }
        Ok(())
    }
}

/// Configuration for [`SymplecticEgmRnn`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SymplecticRnnConfig {
    pub relax_steps: usize,
    pub dt: f32,
    pub damping: f32,
    pub converge_grad_norm: f32,
}

impl Default for SymplecticRnnConfig {
    fn default() -> Self {
        Self {
            relax_steps: DEFAULT_RELAX_STEPS,
            dt: DEFAULT_SYMPLECTIC_DT,
            damping: DEFAULT_SYMPLECTIC_DAMPING,
            converge_grad_norm: DEFAULT_CONVERGE_GRAD_NORM,
        }
    }
}

impl SymplecticRnnConfig {
    /// Validate solver hyperparameters before executing relaxation ticks.
    pub fn validate(&self) -> Result<(), EgmError> {
        if self.relax_steps == 0 {
            return Err(EgmError::InvalidState("relax_steps must be >= 1"));
        }
        ensure_pos_finite(self.dt, "dt must be finite and strictly positive")?;
        if !self.damping.is_finite() || self.damping < 0.0 || self.damping > 1.0 {
            return Err(EgmError::InvalidState(
                "damping must be finite and within [0.0, 1.0]",
            ));
        }
        ensure_nonneg_finite(
            self.converge_grad_norm,
            "converge_grad_norm must be finite and non-negative",
        )?;
        Ok(())
    }
}

/// Telemetry emitted after each coupled symplectic EGM-RNN recurrent tick.
#[derive(Debug, Clone, PartialEq)]
pub struct RnnTickReport {
    pub tick: u64,
    pub steps_executed: usize,
    pub initial_energy: f32,
    pub final_energy: f32,
    pub grad_norm: f32,
    pub state_hash: String,
    pub latency_us: u64,
    pub port_energies: Vec<(String, f32)>,
}

/// Coupled Symplectic EGM-RNN Solver over heterogeneous [`EgmPort`] organs.
#[derive(Debug, Clone, PartialEq)]
pub struct SymplecticEgmRnn {
    pub state: EgmTensor,
    pub momentum: EgmTensor,
    pub tick_count: u64,
    pub config: SymplecticRnnConfig,
}

impl SymplecticEgmRnn {
    /// Initialize a coupled symplectic EGM-RNN solver from `initial_state`.
    pub fn new(initial_state: EgmTensor, config: SymplecticRnnConfig) -> Result<Self, EgmError> {
        config.validate()?;
        if initial_state.is_empty() {
            return Err(EgmError::InvalidState(
                "initial_state must have non-zero elements",
            ));
        }
        ensure_finite(&initial_state.data, "non-finite element in initial_state")?;
        let momentum = EgmTensor::zeros(initial_state.rows, initial_state.cols);
        Ok(Self {
            state: initial_state,
            momentum,
            tick_count: 0,
            config,
        })
    }

    /// Initialize a zero-state coupled symplectic EGM-RNN solver of shape `(rows, cols)`.
    pub fn zeros(
        rows: usize,
        cols: usize,
        config: SymplecticRnnConfig,
    ) -> Result<Self, EgmError> {
        let len = rows
            .checked_mul(cols)
            .ok_or(EgmError::InvalidState("tensor dimensions overflow usize"))?;
        if len == 0 {
            return Err(EgmError::InvalidState(
                "tensor dimensions must be non-zero",
            ));
        }
        Self::new(EgmTensor::zeros(rows, cols), config)
    }

    /// Execute one recurrent tick, settling $S_t$ across all active `ports`.
    ///
    /// Runs up to `config.relax_steps` damped symplectic steps with per-substep
    /// `hard_project` across every port. State and tick counters update atomically
    /// only when all evaluations and projections succeed.
    pub fn tick(
        &mut self,
        ports: &[&dyn EgmPort],
        coords: &[RelativityCoords],
    ) -> Result<RnnTickReport, EgmError> {
        self.config.validate()?;
        if ports.is_empty() {
            return Err(EgmError::InvalidState(
                "at least one EgmPort is required per tick",
            ));
        }
        if coords.len() != self.state.rows {
            return Err(EgmError::ShapeMismatch {
                expected: self.state.rows,
                got: coords.len(),
            });
        }

        let start = Instant::now();
        let rows = self.state.rows;
        let cols = self.state.cols;

        // Initialize S_t^(0) from S_{t-1} and reset damped momentum atomically.
        let mut next_state = self.state.clone();
        let mut momentum = EgmTensor::zeros(rows, cols);
        let mut total_grad = EgmTensor::zeros(rows, cols);
        let mut port_grad = EgmTensor::zeros(rows, cols);
        let mut port_energies = Vec::with_capacity(ports.len());

        let mut initial_energy = 0.0_f32;
        let mut final_energy = 0.0_f32;
        let mut grad_norm = 0.0_f32;
        let mut steps_executed = 0_usize;
        let mut converged_early = false;

        for step in 0..self.config.relax_steps {
            let (step_energy, step_grad_norm) = eval_ports(
                ports,
                &next_state,
                coords,
                &mut total_grad,
                &mut port_grad,
                &mut port_energies,
            )?;
            if step == 0 {
                initial_energy = step_energy;
            }
            final_energy = step_energy;
            grad_norm = step_grad_norm;

            if step > 0 && grad_norm < self.config.converge_grad_norm {
                converged_early = true;
                break;
            }

            let dt = self.config.dt;
            let damping = self.config.damping;
            for i in 0..next_state.len() {
                let p = damping * momentum.data[i] - dt * total_grad.data[i];
                momentum.data[i] = p;
                next_state.data[i] += dt * p;
            }

            for port in ports {
                port.hard_project(&mut next_state)?;
            }
            steps_executed += 1;
        }

        if !converged_early {
            let (end_energy, end_grad_norm) = eval_ports(
                ports,
                &next_state,
                coords,
                &mut total_grad,
                &mut port_grad,
                &mut port_energies,
            )?;
            final_energy = end_energy;
            grad_norm = end_grad_norm;
        }

        self.state = next_state;
        self.momentum = momentum;
        self.tick_count += 1;

        let state_hash = self.state.blake3_hash();
        let latency_us = start.elapsed().as_micros() as u64;

        Ok(RnnTickReport {
            tick: self.tick_count,
            steps_executed,
            initial_energy,
            final_energy,
            grad_norm,
            state_hash,
            latency_us,
            port_energies,
        })
    }
}

fn eval_ports(
    ports: &[&dyn EgmPort],
    state: &EgmTensor,
    coords: &[RelativityCoords],
    total_grad: &mut EgmTensor,
    port_grad: &mut EgmTensor,
    port_energies: &mut Vec<(String, f32)>,
) -> Result<(f32, f32), EgmError> {
    total_grad.clear();
    port_energies.clear();
    let mut total_energy = 0.0_f64;

    for port in ports {
        let w = port.precision_weight();
        ensure_nonneg_finite(w, "port precision_weight must be finite and non-negative")?;
        port_grad.clear();
        let raw_energy = port.compute_energy_grad(state, coords, port_grad)?;
        if !raw_energy.is_finite() {
            return Err(EgmError::InvalidState("port returned non-finite energy"));
        }
        let weighted_energy = (w as f64) * (raw_energy as f64);
        total_energy += weighted_energy;
        for (dst, &g) in total_grad.data.iter_mut().zip(port_grad.data.iter()) {
            *dst += w * g;
        }
        port_energies.push((port.port_name().to_owned(), weighted_energy as f32));
    }

    let grad_norm = total_grad.l2_norm();
    if !grad_norm.is_finite() {
        return Err(EgmError::InvalidState("non-finite total gradient norm"));
    }
    Ok((total_energy as f32, grad_norm))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_coords() -> Vec<RelativityCoords> {
        vec![
            RelativityCoords::new(ModalityId::VisionVla, 120, 200, 0),
            RelativityCoords::new(ModalityId::VisionVla, 152, 232, 1),
            RelativityCoords::new(ModalityId::CodeAst, 16, 48, 2),
            RelativityCoords::new(ModalityId::Text, 4, 12, 3),
        ]
    }

    #[test]
    fn four_port_heterogeneous_swarm_settles_across_three_ticks_under_1ms() {
        let rows = 4;
        let cols = 4;
        let coords = sample_coords();

        let mut rnn = SymplecticEgmRnn::zeros(rows, cols, SymplecticRnnConfig::default()).unwrap();

        // Port A: DeltaNet temporal momentum anchored at S_{t-1}.
        let mut deltanet =
            DeltaNetTemporalPort::new(EgmTensor::zeros(rows, cols), 0.6, 1.0).unwrap();

        // Port B: JEPA world-model critic pulling toward passing trajectory, repelling failure.
        let pass_target = EgmTensor::from_vec(
            rows,
            cols,
            vec![
                0.8, 0.4, -0.3, 0.2, // row 0
                0.6, -0.5, 0.7, 0.1, // row 1
                -0.4, 0.3, 0.5, -0.6, // row 2
                0.2, 0.9, -0.2, 0.4, // row 3
            ],
        )
        .unwrap();
        let fail_target = EgmTensor::from_vec(
            rows,
            cols,
            vec![
                -0.8, -0.8, 0.8, -0.8, // row 0
                -0.7, 0.8, -0.7, -0.5, // row 1
                0.8, -0.8, -0.8, 0.8, // row 2
                -0.6, -0.9, 0.8, -0.7, // row 3
            ],
        )
        .unwrap();
        let jepa = JepaCriticPort::new(pass_target, fail_target, 1.2, 0.5).unwrap();

        // Port C: Handbook hard E_hard = inf invariants (clamped coordinates + box [-1.0, 1.0]).
        let clamped_entries = vec![(0, 0.5), (5, -0.25), (10, 0.75), (15, -0.5)];
        let handbook = HandbookEbmPort::new(clamped_entries.clone(), -1.0, 1.0, 1.0).unwrap();

        // Port D: VisionVla spatial grounding port with shift-invariant 4D RelativityCoords.
        let vla_target = EgmTensor::from_vec(
            rows,
            cols,
            vec![
                0.7, 0.3, -0.2, 0.1, // row 0
                0.5, -0.4, 0.6, 0.2, // row 1
                -0.3, 0.2, 0.4, -0.5, // row 2
                0.1, 0.8, -0.1, 0.3, // row 3
            ],
        )
        .unwrap();
        let vla = VlaSpatialPort::new(vla_target, coords.clone(), 1.1)
            .unwrap()
            .with_spatial_bounds(-1.0, 1.0)
            .unwrap();

        let mut prev_hash = rnn.state.blake3_hash();
        for expected_tick in 1..=3_u64 {
            let ports: [&dyn EgmPort; 4] = [&deltanet, &jepa, &handbook, &vla];
            let report = rnn.tick(&ports, &coords).unwrap();

            assert_eq!(report.tick, expected_tick);
            assert!(report.steps_executed >= 1);
            assert_eq!(report.port_energies.len(), 4);
            assert!(
                report.latency_us < 1000,
                "tick {expected_tick} exceeded 1000 us: {} us",
                report.latency_us
            );
            assert!(
                report.final_energy < report.initial_energy,
                "tick {expected_tick} did not strictly lower energy: initial={} final={}",
                report.initial_energy,
                report.final_energy
            );

            // Exact 0.0 violation on every HandbookEbmPort clamped coordinate and box bound.
            assert_eq!(handbook.max_violation(&rnn.state).unwrap(), 0.0);
            for &(idx, exact_val) in &clamped_entries {
                assert_eq!(rnn.state.data[idx], exact_val);
            }
            assert_ne!(report.state_hash, prev_hash);
            prev_hash = report.state_hash;

            // Advance DeltaNet recurrent anchor S_{t-1} <- S_t for next tick.
            deltanet.update_anchor(rnn.state.clone()).unwrap();
        }
    }

    #[test]
    fn precision_and_surprise_weighting_shifts_equilibrium_toward_dominant_organ() {
        let rows = 2;
        let cols = 2;
        let coords = vec![
            RelativityCoords::new(ModalityId::VisionVla, 10, 20, 0),
            RelativityCoords::new(ModalityId::VisionVla, 24, 36, 1),
        ];

        let target_jepa = EgmTensor::from_vec(rows, cols, vec![1.0, 1.0, 1.0, 1.0]).unwrap();
        let fail_jepa = EgmTensor::from_vec(rows, cols, vec![-3.0, -3.0, -3.0, -3.0]).unwrap();
        let target_vla = EgmTensor::from_vec(rows, cols, vec![-1.0, -1.0, -1.0, -1.0]).unwrap();

        let handbook = HandbookEbmPort::new(vec![(0, 0.0)], -2.0, 2.0, 1.0).unwrap();
        let deltanet = DeltaNetTemporalPort::new(EgmTensor::zeros(rows, cols), 0.1, 0.5).unwrap();

        // Case 1: High JEPA surprise shifts equilibrium closer to target_jepa (+1.0).
        let jepa_dominant = JepaCriticPort::new(target_jepa.clone(), fail_jepa.clone(), 1.0, 4.0)
            .unwrap()
            .with_repulsion_params(1.0, 0.0, 1.0)
            .unwrap();
        let vla_weak = VlaSpatialPort::new(target_vla.clone(), coords.clone(), 0.5).unwrap();

        let mut config = SymplecticRnnConfig::default();
        config.relax_steps = 24;
        let mut rnn_jepa = SymplecticEgmRnn::zeros(rows, cols, config).unwrap();
        let ports_jepa: [&dyn EgmPort; 4] = [&deltanet, &jepa_dominant, &handbook, &vla_weak];
        let rep_jepa = rnn_jepa.tick(&ports_jepa, &coords).unwrap();
        assert!(rep_jepa.final_energy < rep_jepa.initial_energy);
        assert_eq!(handbook.max_violation(&rnn_jepa.state).unwrap(), 0.0);

        // Case 2: High VLA precision shifts equilibrium closer to target_vla (-1.0).
        let jepa_weak = JepaCriticPort::new(target_jepa, fail_jepa, 0.5, 0.0)
            .unwrap()
            .with_repulsion_params(1.0, 0.0, 1.0)
            .unwrap();
        let vla_dominant = VlaSpatialPort::new(target_vla, coords.clone(), 5.0).unwrap();

        let mut rnn_vla = SymplecticEgmRnn::zeros(rows, cols, config).unwrap();
        let ports_vla: [&dyn EgmPort; 4] = [&deltanet, &jepa_weak, &handbook, &vla_dominant];
        let rep_vla = rnn_vla.tick(&ports_vla, &coords).unwrap();
        assert!(rep_vla.final_energy < rep_vla.initial_energy);
        assert_eq!(handbook.max_violation(&rnn_vla.state).unwrap(), 0.0);

        // Unclamped indices (1, 2, 3) must sit closer to +1.0 under JEPA dominance
        // and closer to -1.0 under VLA dominance.
        for idx in 1..4 {
            assert!(
                rnn_jepa.state.data[idx] > 0.3 && rnn_vla.state.data[idx] < -0.3,
                "equilibrium did not shift at idx {idx}: jepa={} vla={}",
                rnn_jepa.state.data[idx],
                rnn_vla.state.data[idx]
            );
        }
    }

    #[test]
    fn vla_spatial_port_preserves_relativity_translation_invariance() {
        let rows = 2;
        let cols = 2;
        let base_coords = vec![
            RelativityCoords::new(ModalityId::VisionVla, 100, 150, 2),
            RelativityCoords::new(ModalityId::VisionVla, 140, 210, 4),
        ];
        let shifted_coords = vec![
            RelativityCoords::new(ModalityId::VisionVla, 100 - 33, 150 + 500, 2 + 9),
            RelativityCoords::new(ModalityId::VisionVla, 140 - 33, 210 + 500, 4 + 9),
        ];

        let target = EgmTensor::from_vec(rows, cols, vec![0.4, -0.2, 0.8, 0.1]).unwrap();
        let state = EgmTensor::from_vec(rows, cols, vec![0.1, 0.2, -0.3, 0.5]).unwrap();

        let vla_base = VlaSpatialPort::new(target.clone(), base_coords.clone(), 1.5).unwrap();
        let vla_shifted = VlaSpatialPort::new(target, shifted_coords.clone(), 1.5).unwrap();

        let mut grad_base = EgmTensor::zeros(rows, cols);
        let mut grad_shifted = EgmTensor::zeros(rows, cols);
        let e_base = vla_base
            .compute_energy_grad(&state, &base_coords, &mut grad_base)
            .unwrap();
        let e_shifted = vla_shifted
            .compute_energy_grad(&state, &shifted_coords, &mut grad_shifted)
            .unwrap();

        assert!((e_base - e_shifted).abs() < 1e-6);
        assert_eq!(grad_base.data, grad_shifted.data);
    }

    #[test]
    fn jepa_critic_repels_from_failure_attractor_when_surprise_rises() {
        let pass = EgmTensor::from_vec(1, 2, vec![1.0, 1.0]).unwrap();
        let fail = EgmTensor::from_vec(1, 2, vec![0.0, 0.0]).unwrap();
        let mut jepa = JepaCriticPort::new(pass, fail, 1.0, 0.0).unwrap();
        assert_eq!(jepa.precision_weight(), 1.0);

        jepa.set_surprise(2.5).unwrap();
        assert_eq!(jepa.precision_weight(), 3.5);

        let coords = vec![RelativityCoords::new(ModalityId::CodeAst, 0, 0, 0)];
        let near_fail = EgmTensor::from_vec(1, 2, vec![0.1, 0.1]).unwrap();
        let mut grad = EgmTensor::zeros(1, 2);
        let e_near = jepa.compute_energy_grad(&near_fail, &coords, &mut grad).unwrap();

        let closer_to_pass = EgmTensor::from_vec(1, 2, vec![0.8, 0.8]).unwrap();
        grad.clear();
        let e_pass = jepa
            .compute_energy_grad(&closer_to_pass, &coords, &mut grad)
            .unwrap();
        assert!(e_pass < e_near);
    }

    #[test]
    fn atomic_tick_rejects_mismatched_coords_without_mutating_state() {
        let mut rnn = SymplecticEgmRnn::zeros(2, 2, SymplecticRnnConfig::default()).unwrap();
        let before_hash = rnn.state.blake3_hash();
        let deltanet = DeltaNetTemporalPort::new(EgmTensor::zeros(2, 2), 0.5, 1.0).unwrap();
        let bad_coords = vec![RelativityCoords::new(ModalityId::Text, 0, 0, 0)];
        let ports: [&dyn EgmPort; 1] = [&deltanet];

        let err = rnn.tick(&ports, &bad_coords).unwrap_err();
        assert_eq!(err, EgmError::ShapeMismatch { expected: 2, got: 1 });
        assert_eq!(rnn.tick_count, 0);
        assert_eq!(rnn.state.blake3_hash(), before_hash);
    }
}
