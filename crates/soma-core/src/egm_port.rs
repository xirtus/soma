// SPDX-License-Identifier: Apache-2.0
//! `#![no_std]` Energy-Guided Manifold (`EgmPort`) interface and 4D `RelativityCoords`.
//!
//! Defines the hardware-agnostic, deterministic trait boundary connecting
//! multimodal perception and structural constraints (`Text`, `CodeAst`, `VisionVla`,
//! `HardwareMmio`, `AudioSensor`) into a shared continuous relaxation manifold.

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

/// Modality identifier for coordinates and [`EgmPort`] implementations.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ModalityId {
    Text = 0,
    CodeAst = 1,
    VisionVla = 2,
    HardwareMmio = 3,
    AudioSensor = 4,
}

/// Unified 4D coordinate tuple anchored across modalities.
///
/// Spatial/source offsets are measured relative to sibling nodes via
/// [`RelativityCoords::relative_delta`], making relational energy terms invariant
/// under global translation or source-file line/column shifts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RelativityCoords {
    pub modality_id: ModalityId,
    pub spatial_x_or_col: i32,
    pub spatial_y_or_line: i32,
    pub causal_hop: i32,
}

impl RelativityCoords {
    /// Construct a 4D coordinate tuple.
    pub const fn new(
        modality_id: ModalityId,
        spatial_x_or_col: i32,
        spatial_y_or_line: i32,
        causal_hop: i32,
    ) -> Self {
        Self {
            modality_id,
            spatial_x_or_col,
            spatial_y_or_line,
            causal_hop,
        }
    }

    /// Return `(dx, dy, dhop)` from `self` to `other`.
    ///
    /// Strictly invariant under global `(spatial_x_or_col, spatial_y_or_line)`
    /// and `causal_hop` shifts applied equally to both coordinates.
    pub const fn relative_delta(&self, other: &Self) -> (i32, i32, i32) {
        (
            other.spatial_x_or_col.wrapping_sub(self.spatial_x_or_col),
            other.spatial_y_or_line.wrapping_sub(self.spatial_y_or_line),
            other.causal_hop.wrapping_sub(self.causal_hop),
        )
    }

    /// Normalize the 4D coordinate tuple into deterministic bounded `f32` values.
    ///
    /// `modality_id` maps into `[0.0, 1.0]`, and the three signed integer axes
    /// map smoothly and monotonically into `(-1.0, 1.0)` via `v / (1 + |v|)`.
    pub fn to_normalized_f32(&self) -> [f32; 4] {
        [
            (self.modality_id as u8 as f32) / 4.0,
            normalize_i32(self.spatial_x_or_col),
            normalize_i32(self.spatial_y_or_line),
            normalize_i32(self.causal_hop),
        ]
    }
}

fn normalize_i32(v: i32) -> f32 {
    let vf = v as f64;
    let abs_vf = if vf < 0.0 { -vf } else { vf };
    (vf / (1.0 + abs_vf)) as f32
}

/// Errors produced by [`EgmTensor`] construction and [`EgmPort`] evaluation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EgmError {
    ShapeMismatch { expected: usize, got: usize },
    InvalidState(&'static str),
    HardConstraintViolation(String),
}

impl fmt::Display for EgmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ShapeMismatch { expected, got } => {
                write!(f, "EGM tensor shape mismatch: expected {expected} elements, got {got}")
            }
            Self::InvalidState(reason) => write!(f, "invalid EGM state: {reason}"),
            Self::HardConstraintViolation(detail) => {
                write!(f, "EGM hard constraint violation: {detail}")
            }
        }
    }
}

impl core::error::Error for EgmError {}

/// Row-major `f32` state or gradient tensor on the Energy-Guided Manifold.
#[derive(Debug, Clone, PartialEq)]
pub struct EgmTensor {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f32>,
}

impl EgmTensor {
    /// Allocate a zero-initialized `rows x cols` tensor.
    pub fn zeros(rows: usize, cols: usize) -> Self {
        let len = rows
            .checked_mul(cols)
            .expect("EgmTensor dimensions overflow usize");
        Self {
            rows,
            cols,
            data: vec![0.0; len],
        }
    }

    /// Construct a tensor from an existing flat buffer, verifying `data.len() == rows * cols`.
    pub fn from_vec(rows: usize, cols: usize, data: Vec<f32>) -> Result<Self, EgmError> {
        let expected = rows
            .checked_mul(cols)
            .ok_or(EgmError::InvalidState("tensor dimensions overflow usize"))?;
        if data.len() != expected {
            return Err(EgmError::ShapeMismatch {
                expected,
                got: data.len(),
            });
        }
        Ok(Self { rows, cols, data })
    }

    /// Total number of scalar elements (`rows * cols`).
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Returns `true` when the tensor contains zero elements.
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Deterministic Euclidean L2 norm computed without `std`.
    pub fn l2_norm(&self) -> f32 {
        let mut sum_sq = 0.0_f64;
        for &v in &self.data {
            let vf = v as f64;
            sum_sq += vf * vf;
        }
        if sum_sq == 0.0 {
            return 0.0;
        }
        if !sum_sq.is_finite() {
            return if sum_sq.is_nan() {
                f32::NAN
            } else {
                f32::INFINITY
            };
        }
        sqrt_f64(sum_sq) as f32
    }

    /// Zero all elements in-place while preserving `(rows, cols)` shape.
    pub fn clear(&mut self) {
        self.data.fill(0.0);
    }

    /// Deterministic `blake3:<hex>` digest over shape `(rows, cols)` and raw `f32` bytes.
    pub fn blake3_hash(&self) -> String {
        let mut bytes = Vec::with_capacity(16 + self.data.len() * 4);
        bytes.extend_from_slice(&(self.rows as u64).to_le_bytes());
        bytes.extend_from_slice(&(self.cols as u64).to_le_bytes());
        for &val in &self.data {
            bytes.extend_from_slice(&val.to_le_bytes());
        }
        crate::bundle::hash_string(&crate::blake3::hash(&bytes))
    }
}

/// Deterministic `#![no_std]` square root for positive finite `f64` values.
fn sqrt_f64(x: f64) -> f64 {
    // Scale up subnormals by 2^54 and rescale output by 2^-27 to keep bit-guess valid.
    let (scaled, rescale) = if x < f64::MIN_POSITIVE {
        (x * 18_014_398_509_481_984.0_f64, 1.0_f64 / 134_217_728.0_f64)
    } else {
        (x, 1.0_f64)
    };
    let mut s = f64::from_bits((scaled.to_bits() >> 1) + (0x3ff0_0000_0000_0000_u64 >> 1));
    for _ in 0..7 {
        s = 0.5 * (s + scaled / s);
    }
    s * rescale
}

/// Multimodal port coupling domain energy and hard constraints into the shared EGM state.
pub trait EgmPort: Send + Sync {
    /// Human-readable port identifier.
    fn port_name(&self) -> &str;

    /// Modality served by this port.
    fn modality(&self) -> ModalityId;

    /// Dynamic precision / surprise weighting gain `w_i`.
    fn precision_weight(&self) -> f32 {
        1.0
    }

    /// Compute scalar energy `E_i` and accumulate its gradient into `grad_out`.
    fn compute_energy_grad(
        &self,
        egm_state: &EgmTensor,
        coords: &[RelativityCoords],
        grad_out: &mut EgmTensor,
    ) -> Result<f32, EgmError>;

    /// Infinite-energy `E_hard = inf` hard projection applied after each relaxation step.
    fn hard_project(&self, _egm_state: &mut EgmTensor) -> Result<(), EgmError> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::format;

    struct QuadraticBoundedPort {
        name: &'static str,
        modality: ModalityId,
        weight: f32,
        target: EgmTensor,
        bound: f32,
    }

    impl EgmPort for QuadraticBoundedPort {
        fn port_name(&self) -> &str {
            self.name
        }

        fn modality(&self) -> ModalityId {
            self.modality
        }

        fn precision_weight(&self) -> f32 {
            self.weight
        }

        fn compute_energy_grad(
            &self,
            egm_state: &EgmTensor,
            coords: &[RelativityCoords],
            grad_out: &mut EgmTensor,
        ) -> Result<f32, EgmError> {
            if egm_state.rows != self.target.rows || egm_state.cols != self.target.cols {
                return Err(EgmError::ShapeMismatch {
                    expected: self.target.len(),
                    got: egm_state.len(),
                });
            }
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

            let w = self.precision_weight();
            let mut energy = 0.0_f32;
            for i in 0..egm_state.len() {
                let s = egm_state.data[i];
                if !s.is_finite() {
                    return Err(EgmError::InvalidState("non-finite element in egm_state"));
                }
                let diff = s - self.target.data[i];
                energy += 0.5 * w * diff * diff;
                grad_out.data[i] += w * diff;
            }
            Ok(energy)
        }

        fn hard_project(&self, egm_state: &mut EgmTensor) -> Result<(), EgmError> {
            for (idx, val) in egm_state.data.iter_mut().enumerate() {
                if !val.is_finite() {
                    return Err(EgmError::HardConstraintViolation(format!(
                        "non-finite value at index {idx}"
                    )));
                }
                if *val > self.bound {
                    *val = self.bound;
                } else if *val < -self.bound {
                    *val = -self.bound;
                }
            }
            Ok(())
        }
    }

    #[test]
    fn relativity_coords_shift_invariance() {
        let ast_a = RelativityCoords::new(ModalityId::CodeAst, 12, 40, 2);
        let ast_b = RelativityCoords::new(ModalityId::CodeAst, 28, 55, 5);
        let ast_delta = ast_a.relative_delta(&ast_b);
        assert_eq!(ast_delta, (16, 15, 3));

        // Global shift across source lines, columns, and causal hops.
        let ast_a_shifted = RelativityCoords::new(
            ModalityId::CodeAst,
            ast_a.spatial_x_or_col + 1000,
            ast_a.spatial_y_or_line - 250,
            ast_a.causal_hop + 7,
        );
        let ast_b_shifted = RelativityCoords::new(
            ModalityId::CodeAst,
            ast_b.spatial_x_or_col + 1000,
            ast_b.spatial_y_or_line - 250,
            ast_b.causal_hop + 7,
        );
        assert_eq!(ast_a_shifted.relative_delta(&ast_b_shifted), ast_delta);

        let vis_a = RelativityCoords::new(ModalityId::VisionVla, 320, 240, 1);
        let vis_b = RelativityCoords::new(ModalityId::VisionVla, 180, 390, 4);
        let vis_delta = vis_a.relative_delta(&vis_b);
        assert_eq!(vis_delta, (-140, 150, 3));

        // Global camera/crop translation shift.
        let vis_a_shifted = RelativityCoords::new(
            ModalityId::VisionVla,
            vis_a.spatial_x_or_col - 64,
            vis_a.spatial_y_or_line + 512,
            vis_a.causal_hop + 11,
        );
        let vis_b_shifted = RelativityCoords::new(
            ModalityId::VisionVla,
            vis_b.spatial_x_or_col - 64,
            vis_b.spatial_y_or_line + 512,
            vis_b.causal_hop + 11,
        );
        assert_eq!(vis_a_shifted.relative_delta(&vis_b_shifted), vis_delta);

        let norm = vis_a.to_normalized_f32();
        assert!((norm[0] - 0.5).abs() < 1e-6);
        for &c in &norm[1..] {
            assert!(c.is_finite() && c > -1.0 && c < 1.0);
        }
    }

    #[test]
    fn egm_tensor_shape_norm_clear_and_blake3() {
        let err = EgmTensor::from_vec(2, 3, vec![1.0, 2.0, 3.0]).unwrap_err();
        assert_eq!(
            err,
            EgmError::ShapeMismatch {
                expected: 6,
                got: 3
            }
        );

        let mut t = EgmTensor::from_vec(1, 2, vec![3.0, -4.0]).unwrap();
        assert_eq!(t.len(), 2);
        assert!((t.l2_norm() - 5.0).abs() < 1e-6);

        let h1 = t.blake3_hash();
        let h2 = t.blake3_hash();
        assert_eq!(h1, h2);
        assert!(h1.starts_with("blake3:"));
        assert_eq!(h1.len(), 7 + 64);

        let transposed = EgmTensor::from_vec(2, 1, vec![3.0, -4.0]).unwrap();
        assert_ne!(t.blake3_hash(), transposed.blake3_hash());

        t.clear();
        assert_eq!(t, EgmTensor::zeros(1, 2));
        assert_eq!(t.l2_norm(), 0.0);
        assert_ne!(t.blake3_hash(), h1);
    }

    #[test]
    fn egm_port_energy_grad_and_hard_projection() {
        let port = QuadraticBoundedPort {
            name: "test-bounded-vision",
            modality: ModalityId::VisionVla,
            weight: 2.0,
            target: EgmTensor::from_vec(2, 2, vec![1.0, -1.0, 0.5, 0.0]).unwrap(),
            bound: 1.5,
        };
        let port_ref: &dyn EgmPort = &port;
        assert_eq!(port_ref.port_name(), "test-bounded-vision");
        assert_eq!(port_ref.modality(), ModalityId::VisionVla);
        assert_eq!(port_ref.precision_weight(), 2.0);

        let mut state = EgmTensor::from_vec(2, 2, vec![3.0, -3.0, 1.5, 1.0]).unwrap();
        let coords = [
            RelativityCoords::new(ModalityId::VisionVla, 10, 20, 0),
            RelativityCoords::new(ModalityId::VisionVla, 14, 24, 1),
        ];
        let mut grad = EgmTensor::zeros(2, 2);

        let e0 = port_ref
            .compute_energy_grad(&state, &coords, &mut grad)
            .unwrap();
        // diff = [2.0, -2.0, 1.0, 1.0], sum_sq = 10.0, energy = 0.5 * 2.0 * 10.0 = 10.0
        assert!((e0 - 10.0).abs() < 1e-6);
        assert_eq!(grad.data, vec![4.0, -4.0, 2.0, 2.0]);

        // Apply one relaxation step and infinite-energy hard projection to [-1.5, 1.5].
        let lr = 0.25;
        for (s, g) in state.data.iter_mut().zip(grad.data.iter()) {
            *s -= lr * *g;
        }
        port_ref.hard_project(&mut state).unwrap();
        for &v in &state.data {
            assert!(v >= -1.5 && v <= 1.5);
        }

        grad.clear();
        let e1 = port_ref
            .compute_energy_grad(&state, &coords, &mut grad)
            .unwrap();
        assert!(e1 < e0);

        // Verify NaN triggers HardConstraintViolation in hard_project.
        state.data[0] = f32::NAN;
        let violation = port_ref.hard_project(&mut state).unwrap_err();
        assert!(matches!(violation, EgmError::HardConstraintViolation(_)));
    }
}
