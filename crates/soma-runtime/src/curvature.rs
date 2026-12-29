// SPDX-License-Identifier: Apache-2.0
//! Pageable frozen-`Q` curvature eigenbasis and rank-1 factored second moments
//! for hot-path rotated-Adam updates and curvature-prioritized VRAM paging.
//!
//! Offline sleep (e.g. `mlx_qr_soap.py`) computes the One-Sided QR-SOAP basis
//! `Q` and exports `{layer}.q_basis`, `{layer}.v_row`, `{layer}.v_col`,
//! `{layer}.eigvals`, and optional `{layer}.m_rot` into `.safetensors`.
//! On the online awake path, [`PageableCurvatureState::hot_rotated_step`]
//! performs zero eigendecompositions and zero QR factorizations.

use std::collections::HashMap;
use std::fs::{self, File};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{anyhow, bail, Context, Result};
use memmap2::Mmap;
use safetensors::tensor::TensorView;
use safetensors::{Dtype, SafeTensors};

/// Default first-moment exponential decay rate (`beta1`).
pub const DEFAULT_BETA1: f32 = 0.9;
/// Default rank-1 second-moment exponential decay rate (`beta2`).
pub const DEFAULT_BETA2: f32 = 0.95;
/// Default numerical stability denominator epsilon (`eps`).
pub const DEFAULT_EPS: f32 = 1e-8;

/// Exported One-Sided QR-SOAP state for a single linear layer `(out_dim, in_dim)`.
///
/// Tensor layout convention (row-major):
/// - `q_basis`: `(in_dim, rank)` (`n * r`), frozen on the hot path; element `(k, j)`
///   is stored at `q_basis[k * rank + j]`.
/// - `m_rot`: `(out_dim, rank)` (`m * r`), rotated first moment.
/// - `v_row`: `(out_dim,)` (`m`), rank-1 row second-moment accumulator.
/// - `v_col`: `(rank,)` (`r`), rank-1 column second-moment accumulator.
/// - `eigvals`: `(rank,)` (`r`), descending curvature energies from offline sleep.
#[derive(Debug, Clone, PartialEq)]
pub struct PageableCurvatureState {
    pub layer_name: String,
    pub out_dim: usize,
    pub in_dim: usize,
    pub rank: usize,
    pub q_basis: Vec<f32>,
    pub m_rot: Vec<f32>,
    pub v_row: Vec<f32>,
    pub v_col: Vec<f32>,
    pub eigvals: Vec<f32>,
    pub step: u64,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
}

impl PageableCurvatureState {
    /// Construct a new [`PageableCurvatureState`] from a frozen `(in_dim, rank)`
    /// row-major curvature eigenbasis and `rank`-length curvature eigenvalues.
    pub fn new(
        layer_name: impl Into<String>,
        out_dim: usize,
        in_dim: usize,
        rank: usize,
        q_basis: Vec<f32>,
        eigvals: Vec<f32>,
    ) -> Result<Self> {
        let layer_name = layer_name.into();
        let state = Self {
            layer_name,
            out_dim,
            in_dim,
            rank,
            q_basis,
            m_rot: vec![0.0; out_dim.saturating_mul(rank)],
            v_row: vec![0.0; out_dim],
            v_col: vec![0.0; rank],
            eigvals,
            step: 0,
            beta1: DEFAULT_BETA1,
            beta2: DEFAULT_BETA2,
            eps: DEFAULT_EPS,
        };
        state.validate()?;
        Ok(state)
    }

    /// Override optimizer hyperparameters (`beta1`, `beta2`, `eps`).
    pub fn with_hyperparams(mut self, beta1: f32, beta2: f32, eps: f32) -> Result<Self> {
        if !beta1.is_finite() || !(0.0..1.0).contains(&beta1) {
            bail!("beta1 must be finite and in [0, 1), got {beta1}");
        }
        if !beta2.is_finite() || !(0.0..1.0).contains(&beta2) {
            bail!("beta2 must be finite and in [0, 1), got {beta2}");
        }
        if !eps.is_finite() || eps <= 0.0 {
            bail!("eps must be finite and positive, got {eps}");
        }
        self.beta1 = beta1;
        self.beta2 = beta2;
        self.eps = eps;
        Ok(self)
    }

    /// Validate that all dimensions and buffer lengths are consistent and non-empty.
    pub fn validate(&self) -> Result<()> {
        if self.layer_name.is_empty() {
            bail!("layer_name must not be empty");
        }
        if self.out_dim == 0 || self.in_dim == 0 || self.rank == 0 {
            bail!(
                "dimensions must be positive: out_dim={}, in_dim={}, rank={}",
                self.out_dim,
                self.in_dim,
                self.rank
            );
        }
        let expected_q = self
            .in_dim
            .checked_mul(self.rank)
            .context("in_dim * rank overflow")?;
        let expected_m = self
            .out_dim
            .checked_mul(self.rank)
            .context("out_dim * rank overflow")?;
        if self.q_basis.len() != expected_q {
            bail!(
                "q_basis length mismatch: expected {expected_q}, got {}",
                self.q_basis.len()
            );
        }
        if self.m_rot.len() != expected_m {
            bail!(
                "m_rot length mismatch: expected {expected_m}, got {}",
                self.m_rot.len()
            );
        }
        if self.v_row.len() != self.out_dim {
            bail!(
                "v_row length mismatch: expected {}, got {}",
                self.out_dim,
                self.v_row.len()
            );
        }
        if self.v_col.len() != self.rank {
            bail!(
                "v_col length mismatch: expected {}, got {}",
                self.rank,
                self.v_col.len()
            );
        }
        if self.eigvals.len() != self.rank {
            bail!(
                "eigvals length mismatch: expected {}, got {}",
                self.rank,
                self.eigvals.len()
            );
        }
        Ok(())
    }

    /// Execute one hot-path rotated-Adam step using the frozen `q_basis` and
    /// rank-1 FOAM second-moment accumulators.
    ///
    /// Performs zero eigendecompositions and zero QR factorizations:
    /// 1. Projects `grad` (`m * n`) into `q_basis` (`n * r`) -> `g_rot` (`m * r`).
    /// 2. Updates `m_rot`, `v_row`, and `v_col` via trace-normalized FOAM factoring.
    /// 3. Computes `u_rot = m_hat / (sqrt(v_hat) + eps)` and maps back
    ///    `delta_w = -lr * (u_rot @ q_basis^T)` (`m * n`).
    ///
    /// Returns a zero-filled vector of length `out_dim * in_dim` if dimensions
    /// mismatch or `lr` is non-finite.
    pub fn hot_rotated_step(&mut self, grad: &[f32], lr: f32) -> Vec<f32> {
        let m = self.out_dim;
        let n = self.in_dim;
        let r = self.rank;
        let Some(mn) = m.checked_mul(n) else {
            return Vec::new();
        };
        let Some(nr) = n.checked_mul(r) else {
            return vec![0.0; mn];
        };
        let Some(mr) = m.checked_mul(r) else {
            return vec![0.0; mn];
        };

        if m == 0
            || n == 0
            || r == 0
            || !lr.is_finite()
            || grad.len() != mn
            || self.q_basis.len() != nr
            || self.m_rot.len() != mr
            || self.v_row.len() != m
            || self.v_col.len() != r
        {
            return vec![0.0; mn];
        }

        // 1. Project grad (m x n) into frozen q_basis (n x r) -> g_rot (m x r).
        // Indexed loops with 4-way inner unrolling avoid iterator-call overhead in debug builds
        // while keeping stride-1 sequential memory access.
        let mut g_rot = vec![0.0_f32; mr];
        for i in 0..m {
            let grad_row = &grad[i * n..(i + 1) * n];
            let g_rot_row = &mut g_rot[i * r..(i + 1) * r];
            for k in 0..n {
                let g_ik = grad_row[k];
                if g_ik == 0.0 {
                    continue;
                }
                let q_row = &self.q_basis[k * r..(k + 1) * r];
                let mut j = 0;
                while j + 4 <= r {
                    g_rot_row[j] += g_ik * q_row[j];
                    g_rot_row[j + 1] += g_ik * q_row[j + 1];
                    g_rot_row[j + 2] += g_ik * q_row[j + 2];
                    g_rot_row[j + 3] += g_ik * q_row[j + 3];
                    j += 4;
                }
                while j < r {
                    g_rot_row[j] += g_ik * q_row[j];
                    j += 1;
                }
            }
        }

        // 2. Update rotated first moment and rank-1 FOAM second moments.
        self.step = self.step.saturating_add(1);
        let step_pow = self.step.min(i32::MAX as u64) as i32;
        let bc1 = (1.0 - self.beta1.powi(step_pow)).max(1e-12);
        let bc2 = (1.0 - self.beta2.powi(step_pow)).max(1e-12);
        let one_minus_b1 = 1.0 - self.beta1;
        let one_minus_b2 = 1.0 - self.beta2;
        let inv_r = 1.0 / (r as f32);
        let inv_m = 1.0 / (m as f32);

        let mut col_sq = vec![0.0_f32; r];
        let mut v_row_sum = 0.0_f32;

        for i in 0..m {
            let g_row = &g_rot[i * r..(i + 1) * r];
            let m_row = &mut self.m_rot[i * r..(i + 1) * r];
            let mut row_acc = 0.0_f32;
            for j in 0..r {
                let g_ij = g_row[j];
                m_row[j] = self.beta1 * m_row[j] + one_minus_b1 * g_ij;
                let sq = g_ij * g_ij;
                row_acc += sq;
                col_sq[j] += sq;
            }
            let row_mean = row_acc * inv_r;
            let v_r = self.beta2 * self.v_row[i] + one_minus_b2 * row_mean;
            self.v_row[i] = v_r;
            v_row_sum += v_r;
        }

        for j in 0..r {
            let col_mean = col_sq[j] * inv_m;
            self.v_col[j] = self.beta2 * self.v_col[j] + one_minus_b2 * col_mean;
        }

        // 3. Reconstruct trace-normalized FOAM second moment and compute u_rot in-place.
        let mean_v_row = v_row_sum * inv_m;
        let inv_bc1 = 1.0 / bc1;
        let eps = self.eps.max(1e-30);
        if mean_v_row > 1e-30 {
            let inv_norm = 1.0 / (bc2 * mean_v_row);
            for i in 0..m {
                let u_row = &mut g_rot[i * r..(i + 1) * r];
                let m_row = &self.m_rot[i * r..(i + 1) * r];
                let v_r_scaled = self.v_row[i] * inv_norm;
                for j in 0..r {
                    let m_hat = m_row[j] * inv_bc1;
                    let v_hat = (v_r_scaled * self.v_col[j]).max(0.0);
                    u_row[j] = m_hat / (v_hat.sqrt() + eps);
                }
            }
        } else {
            let inv_eps = 1.0 / eps;
            for idx in 0..mr {
                g_rot[idx] = (self.m_rot[idx] * inv_bc1) * inv_eps;
            }
        }

        // 4. Map preconditioned rotated update back: delta_w = -lr * (u_rot @ q_basis^T).
        let mut delta_w = vec![0.0_f32; mn];
        for i in 0..m {
            let u_row = &g_rot[i * r..(i + 1) * r];
            let delta_row = &mut delta_w[i * n..(i + 1) * n];
            for k in 0..n {
                let q_row = &self.q_basis[k * r..(k + 1) * r];
                let mut dot0 = 0.0_f32;
                let mut dot1 = 0.0_f32;
                let mut dot2 = 0.0_f32;
                let mut dot3 = 0.0_f32;
                let mut j = 0;
                while j + 4 <= r {
                    dot0 += u_row[j] * q_row[j];
                    dot1 += u_row[j + 1] * q_row[j + 1];
                    dot2 += u_row[j + 2] * q_row[j + 2];
                    dot3 += u_row[j + 3] * q_row[j + 3];
                    j += 4;
                }
                let mut dot = (dot0 + dot1) + (dot2 + dot3);
                while j < r {
                    dot += u_row[j] * q_row[j];
                    j += 1;
                }
                delta_row[k] = -lr * dot;
            }
        }

        delta_w
    }

    /// Return up to `top_k` subspace slice indices sorted strictly by descending
    /// curvature energy (`eigvals`), breaking ties by ascending index.
    ///
    /// Used by `CraftPager` / `strata_pager` to keep high-curvature subspace slices
    /// resident in VRAM while paging out flat directions.
    pub fn priority_slice_indices(&self, top_k: usize) -> Vec<usize> {
        if top_k == 0 || self.eigvals.is_empty() {
            return Vec::new();
        }
        let k = top_k.min(self.eigvals.len());
        let mut indices: Vec<usize> = (0..self.eigvals.len()).collect();
        let sort_key = |v: f32| if v.is_nan() { f32::NEG_INFINITY } else { v };
        indices.sort_by(|&a, &b| {
            sort_key(self.eigvals[b])
                .total_cmp(&sort_key(self.eigvals[a]))
                .then_with(|| a.cmp(&b))
        });
        indices.truncate(k);
        indices
    }

    /// Serialize this curvature state atomically to `.safetensors` using the
    /// `{layer_name}.{q_basis,v_row,v_col,eigvals,m_rot}` tensor layout.
    pub fn save_safetensors(&self, path: &Path) -> Result<()> {
        self.validate()?;
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).with_context(|| {
                    format!("failed to create parent directory {}", parent.display())
                })?;
            }
        }

        let q_bytes = f32_slice_to_le_bytes(&self.q_basis);
        let v_row_bytes = f32_slice_to_le_bytes(&self.v_row);
        let v_col_bytes = f32_slice_to_le_bytes(&self.v_col);
        let eigvals_bytes = f32_slice_to_le_bytes(&self.eigvals);
        let m_rot_bytes = f32_slice_to_le_bytes(&self.m_rot);

        let q_name = format!("{}.q_basis", self.layer_name);
        let v_row_name = format!("{}.v_row", self.layer_name);
        let v_col_name = format!("{}.v_col", self.layer_name);
        let eigvals_name = format!("{}.eigvals", self.layer_name);
        let m_rot_name = format!("{}.m_rot", self.layer_name);

        let views = vec![
            (
                q_name.as_str(),
                TensorView::new(Dtype::F32, vec![self.in_dim, self.rank], &q_bytes)?,
            ),
            (
                v_row_name.as_str(),
                TensorView::new(Dtype::F32, vec![self.out_dim], &v_row_bytes)?,
            ),
            (
                v_col_name.as_str(),
                TensorView::new(Dtype::F32, vec![self.rank], &v_col_bytes)?,
            ),
            (
                eigvals_name.as_str(),
                TensorView::new(Dtype::F32, vec![self.rank], &eigvals_bytes)?,
            ),
            (
                m_rot_name.as_str(),
                TensorView::new(Dtype::F32, vec![self.out_dim, self.rank], &m_rot_bytes)?,
            ),
        ];

        let mut metadata = HashMap::new();
        metadata.insert("format".to_string(), "soma.qr_soap.v1".to_string());
        metadata.insert("layer_name".to_string(), self.layer_name.clone());
        metadata.insert(
            format!("{}.step", self.layer_name),
            self.step.to_string(),
        );
        metadata.insert(
            format!("{}.beta1", self.layer_name),
            self.beta1.to_string(),
        );
        metadata.insert(
            format!("{}.beta2", self.layer_name),
            self.beta2.to_string(),
        );
        metadata.insert(format!("{}.eps", self.layer_name), self.eps.to_string());

        let serialized = safetensors::serialize(views, &Some(metadata))
            .context("failed to serialize curvature state to safetensors")?;

        static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
        let tmp_name = format!(
            ".{}.tmp.{}.{}",
            path.file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("curvature"),
            std::process::id(),
            TMP_SEQ.fetch_add(1, Ordering::Relaxed)
        );
        let tmp_path = path.with_file_name(tmp_name);
        fs::write(&tmp_path, &serialized)
            .with_context(|| format!("failed to write temp file {}", tmp_path.display()))?;
        fs::rename(&tmp_path, path).with_context(|| {
            format!(
                "failed to atomically rename {} -> {}",
                tmp_path.display(),
                path.display()
            )
        })?;
        Ok(())
    }

    /// Zero-copy load a layer's exported QR-SOAP state from `.safetensors` via `memmap2`.
    ///
    /// Expects `{layer_name}.q_basis` (`[in_dim, rank]`), `{layer_name}.v_row`
    /// (`[out_dim]`), `{layer_name}.v_col` (`[rank]`), `{layer_name}.eigvals`
    /// (`[rank]`), and optional `{layer_name}.m_rot` (`[out_dim, rank]`).
    pub fn load_safetensors_mmap(path: &Path, layer_name: &str) -> Result<Self> {
        if layer_name.is_empty() {
            bail!("layer_name must not be empty");
        }
        let file = File::open(path)
            .with_context(|| format!("failed to open curvature file {}", path.display()))?;
        // Memory-map immutable exported state descriptor for zero-copy header/tensor parsing.
        let mmap = unsafe { Mmap::map(&file) }
            .with_context(|| format!("failed to mmap curvature file {}", path.display()))?;

        let (_, header_meta) = SafeTensors::read_metadata(&mmap)
            .with_context(|| format!("invalid safetensors metadata in {}", path.display()))?;
        let st = SafeTensors::deserialize(&mmap)
            .with_context(|| format!("invalid safetensors payload in {}", path.display()))?;

        let q_key = format!("{layer_name}.q_basis");
        let q_alt_key = format!("{layer_name}.Q");
        let v_row_key = format!("{layer_name}.v_row");
        let v_col_key = format!("{layer_name}.v_col");
        let eigvals_key = format!("{layer_name}.eigvals");
        let eigvals_alt_key = format!("{layer_name}.curvature_eigvals");
        let m_rot_key = format!("{layer_name}.m_rot");

        let q_view = st
            .tensor(&q_key)
            .or_else(|_| st.tensor(&q_alt_key))
            .with_context(|| {
                format!(
                    "missing tensor '{q_key}' (or '{q_alt_key}') in {}",
                    path.display()
                )
            })?;
        let v_row_view = st
            .tensor(&v_row_key)
            .with_context(|| format!("missing tensor '{v_row_key}' in {}", path.display()))?;
        let v_col_view = st
            .tensor(&v_col_key)
            .with_context(|| format!("missing tensor '{v_col_key}' in {}", path.display()))?;
        let eigvals_view = st
            .tensor(&eigvals_key)
            .or_else(|_| st.tensor(&eigvals_alt_key))
            .with_context(|| {
                format!(
                    "missing tensor '{eigvals_key}' (or '{eigvals_alt_key}') in {}",
                    path.display()
                )
            })?;

        let q_shape = q_view.shape();
        if q_shape.len() != 2 {
            bail!("'{q_key}' must be 2D [in_dim, rank], got {:?}", q_shape);
        }
        let in_dim = q_shape[0];
        let rank = q_shape[1];

        let v_row_shape = v_row_view.shape();
        if v_row_shape.len() != 1 {
            bail!(
                "'{v_row_key}' must be 1D [out_dim], got {:?}",
                v_row_shape
            );
        }
        let out_dim = v_row_shape[0];

        if v_col_view.shape() != [rank] {
            bail!(
                "'{v_col_key}' shape mismatch: expected [{rank}], got {:?}",
                v_col_view.shape()
            );
        }
        if eigvals_view.shape() != [rank] {
            bail!(
                "'{eigvals_key}' shape mismatch: expected [{rank}], got {:?}",
                eigvals_view.shape()
            );
        }

        let q_basis = tensor_view_to_f32(&q_key, &q_view)?;
        let v_row = tensor_view_to_f32(&v_row_key, &v_row_view)?;
        let v_col = tensor_view_to_f32(&v_col_key, &v_col_view)?;
        let eigvals = tensor_view_to_f32(&eigvals_key, &eigvals_view)?;

        let m_rot = match st.tensor(&m_rot_key) {
            Ok(m_view) => {
                if m_view.shape() != [out_dim, rank] {
                    bail!(
                        "'{m_rot_key}' shape mismatch: expected [{out_dim}, {rank}], got {:?}",
                        m_view.shape()
                    );
                }
                tensor_view_to_f32(&m_rot_key, &m_view)?
            }
            Err(_) => vec![0.0_f32; out_dim.saturating_mul(rank)],
        };

        let meta_map = header_meta.metadata();
        let step = parse_meta_u64(meta_map, layer_name, "step").unwrap_or(0);
        let beta1 = parse_meta_f32(meta_map, layer_name, "beta1").unwrap_or(DEFAULT_BETA1);
        let beta2 = parse_meta_f32(meta_map, layer_name, "beta2").unwrap_or(DEFAULT_BETA2);
        let eps = parse_meta_f32(meta_map, layer_name, "eps").unwrap_or(DEFAULT_EPS);

        let state = Self {
            layer_name: layer_name.to_string(),
            out_dim,
            in_dim,
            rank,
            q_basis,
            m_rot,
            v_row,
            v_col,
            eigvals,
            step,
            beta1,
            beta2,
            eps,
        };
        state.validate()?;
        Ok(state)
    }
}

fn f32_slice_to_le_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len().saturating_mul(4));
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn tensor_view_to_f32(name: &str, view: &TensorView<'_>) -> Result<Vec<f32>> {
    match view.dtype() {
        Dtype::F32 => {
            let bytes = view.data();
            if bytes.len() % 4 != 0 {
                bail!("tensor '{name}' F32 byte length {} not divisible by 4", bytes.len());
            }
            let mut out = Vec::with_capacity(bytes.len() / 4);
            for chunk in bytes.chunks_exact(4) {
                out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
            Ok(out)
        }
        Dtype::BF16 => {
            let bytes = view.data();
            if bytes.len() % 2 != 0 {
                bail!("tensor '{name}' BF16 byte length {} not divisible by 2", bytes.len());
            }
            let mut out = Vec::with_capacity(bytes.len() / 2);
            for chunk in bytes.chunks_exact(2) {
                let bits = (u16::from_le_bytes([chunk[0], chunk[1]]) as u32) << 16;
                out.push(f32::from_bits(bits));
            }
            Ok(out)
        }
        other => Err(anyhow!(
            "tensor '{name}' has unsupported dtype {other:?}; expected F32 or BF16"
        )),
    }
}

fn lookup_meta<'a>(
    meta: &'a Option<HashMap<String, String>>,
    layer_name: &str,
    field: &str,
) -> Option<&'a str> {
    let map = meta.as_ref()?;
    let prefixed = format!("{layer_name}.{field}");
    map.get(&prefixed)
        .or_else(|| map.get(field))
        .map(String::as_str)
}

fn parse_meta_u64(
    meta: &Option<HashMap<String, String>>,
    layer_name: &str,
    field: &str,
) -> Option<u64> {
    lookup_meta(meta, layer_name, field)?.parse::<u64>().ok()
}

fn parse_meta_f32(
    meta: &Option<HashMap<String, String>>,
    layer_name: &str,
    field: &str,
) -> Option<f32> {
    lookup_meta(meta, layer_name, field)?
        .parse::<f32>()
        .ok()
        .filter(|v| v.is_finite())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;
    use tempfile::TempDir;

    /// Build a deterministic orthonormal `(n, r)` basis via columns of the identity
    /// rotated by deterministic Householder / Gram-Schmidt orthogonalization.
    fn make_orthonormal_basis(n: usize, r: usize) -> Vec<f32> {
        let mut cols = vec![vec![0.0_f32; n]; r];
        for j in 0..r {
            for k in 0..n {
                let phase = ((j * 17 + k * 31 + 3) % 97) as f32 / 97.0 - 0.5;
                cols[j][k] = phase + if k == j { 1.5 } else { 0.0 };
            }
            // Classical Gram-Schmidt twice for tight orthonormality in f32.
            for _ in 0..2 {
                for prev in 0..j {
                    let dot: f32 = cols[j]
                        .iter()
                        .zip(cols[prev].iter())
                        .map(|(&a, &b)| a * b)
                        .sum();
                    for k in 0..n {
                        cols[j][k] -= dot * cols[prev][k];
                    }
                }
            }
            let norm: f32 = cols[j].iter().map(|&x| x * x).sum::<f32>().sqrt();
            for k in 0..n {
                cols[j][k] /= norm;
            }
        }

        let mut q_basis = vec![0.0_f32; n * r];
        for k in 0..n {
            for j in 0..r {
                q_basis[k * r + j] = cols[j][k];
            }
        }
        q_basis
    }

    #[test]
    fn hot_rotated_step_latency_and_quadratic_convergence() {
        let m = 64;
        let n = 64;
        let r = 16;
        let q_basis = make_orthonormal_basis(n, r);
        let eigvals: Vec<f32> = (0..r).map(|j| 10.0 / (1.0 + j as f32)).collect();
        let mut state =
            PageableCurvatureState::new("model.layers.0.mlp.down_proj", m, n, r, q_basis.clone(), eigvals)
                .unwrap();

        // Target W* lies in the span of Q: W* = C* @ Q^T, starting from W = 0.
        let mut c_star = vec![0.0_f32; m * r];
        for i in 0..m {
            for j in 0..r {
                c_star[i * r + j] = (((i * 7 + j * 13) % 29) as f32 - 14.0) * 0.05;
            }
        }
        let mut w_star = vec![0.0_f32; m * n];
        for i in 0..m {
            for k in 0..n {
                let mut acc = 0.0_f32;
                for j in 0..r {
                    acc += c_star[i * r + j] * q_basis[k * r + j];
                }
                w_star[i * n + k] = acc;
            }
        }

        let mut w = vec![0.0_f32; m * n];
        let loss_fn = |weights: &[f32]| -> f32 {
            0.5 * weights
                .iter()
                .zip(w_star.iter())
                .map(|(&wi, &ws)| {
                    let d = wi - ws;
                    d * d
                })
                .sum::<f32>()
        };

        let initial_loss = loss_fn(&w);
        assert!(initial_loss > 1.0);

        // Warm up once, then measure median step latency over 50 iterations.
        let mut timings_us = Vec::with_capacity(50);
        for iter in 0..51 {
            let grad: Vec<f32> = w.iter().zip(w_star.iter()).map(|(&wi, &ws)| wi - ws).collect();
            let t0 = Instant::now();
            let delta = state.hot_rotated_step(&grad, 0.05);
            let elapsed_us = t0.elapsed().as_secs_f64() * 1e6;
            if iter > 0 {
                timings_us.push(elapsed_us);
            }
            for (wi, dw) in w.iter_mut().zip(delta.iter()) {
                *wi += dw;
            }
        }

        timings_us.sort_by(|a, b| a.total_cmp(b));
        let median_us = timings_us[timings_us.len() / 2];
        let budget_us = if cfg!(debug_assertions) { 2500.0 } else { 500.0 };
        assert!(
            median_us < budget_us,
            "hot_rotated_step median latency {median_us:.1} us exceeded {budget_us} us budget"
        );

        let final_loss = loss_fn(&w);
        assert!(
            final_loss < initial_loss * 0.05,
            "expected quadratic loss to drop substantially: initial={initial_loss}, final={final_loss}"
        );
        assert_eq!(state.step, 51);
    }

    #[test]
    fn priority_slice_indices_strictly_sorted_descending() {
        let q = vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
        let eigvals = vec![0.42, 19.5, 3.14, 19.5, 0.001, 7.8];
        let mut q_full = vec![0.0_f32; 8 * 6];
        for i in 0..6 {
            q_full[i * 6 + i] = 1.0;
        }
        let _ = q;
        let state = PageableCurvatureState::new("layer.0", 4, 8, 6, q_full, eigvals.clone()).unwrap();

        let top4 = state.priority_slice_indices(4);
        assert_eq!(top4, vec![1, 3, 5, 2]);
        for pair in top4.windows(2) {
            assert!(eigvals[pair[0]] >= eigvals[pair[1]]);
        }

        let all = state.priority_slice_indices(99);
        assert_eq!(all, vec![1, 3, 5, 2, 0, 4]);
        for pair in all.windows(2) {
            assert!(eigvals[pair[0]] >= eigvals[pair[1]]);
        }

        assert!(state.priority_slice_indices(0).is_empty());
    }

    #[test]
    fn safetensors_mmap_roundtrip_preserves_exact_f32_values() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("nested/curvature_state.safetensors");

        let m = 4;
        let n = 6;
        let r = 3;
        let q_basis: Vec<f32> = (0..(n * r)).map(|i| (i as f32) * 0.125 - 1.375).collect();
        let eigvals = vec![12.345_678, 4.567_89, 0.123_456_79];
        let mut state =
            PageableCurvatureState::new("model.layers.2.self_attn.q_proj", m, n, r, q_basis, eigvals)
                .unwrap()
                .with_hyperparams(0.875, 0.9625, 1e-7)
                .unwrap();
        state.m_rot = (0..(m * r)).map(|i| -0.5 + (i as f32) * 0.03125).collect();
        state.v_row = vec![0.1, 0.25, 0.5, 1.25];
        state.v_col = vec![0.3, 0.6, 0.9];
        state.step = 42;

        state.save_safetensors(&path).unwrap();
        let loaded =
            PageableCurvatureState::load_safetensors_mmap(&path, "model.layers.2.self_attn.q_proj")
                .unwrap();

        assert_eq!(loaded, state);
        for (a, b) in loaded.q_basis.iter().zip(state.q_basis.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        for (a, b) in loaded.m_rot.iter().zip(state.m_rot.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        for (a, b) in loaded.v_row.iter().zip(state.v_row.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        for (a, b) in loaded.v_col.iter().zip(state.v_col.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        for (a, b) in loaded.eigvals.iter().zip(state.eigvals.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    #[test]
    fn load_safetensors_mmap_without_optional_m_rot_defaults_to_zeros() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("mlx_export.safetensors");
        let layer = "blk.0.ffn_down";
        let (m, n, r) = (3, 5, 2);

        let q_bytes = f32_slice_to_le_bytes(&[1.0; 10]);
        let vr_bytes = f32_slice_to_le_bytes(&[0.2, 0.4, 0.6]);
        let vc_bytes = f32_slice_to_le_bytes(&[0.5, 0.25]);
        let eig_bytes = f32_slice_to_le_bytes(&[9.0, 3.0]);

        let views = vec![
            (
                format!("{layer}.q_basis"),
                TensorView::new(Dtype::F32, vec![n, r], &q_bytes).unwrap(),
            ),
            (
                format!("{layer}.v_row"),
                TensorView::new(Dtype::F32, vec![m], &vr_bytes).unwrap(),
            ),
            (
                format!("{layer}.v_col"),
                TensorView::new(Dtype::F32, vec![r], &vc_bytes).unwrap(),
            ),
            (
                format!("{layer}.eigvals"),
                TensorView::new(Dtype::F32, vec![r], &eig_bytes).unwrap(),
            ),
        ];
        let bytes = safetensors::serialize(views, &None).unwrap();
        fs::write(&path, bytes).unwrap();

        let loaded = PageableCurvatureState::load_safetensors_mmap(&path, layer).unwrap();
        assert_eq!(loaded.out_dim, m);
        assert_eq!(loaded.in_dim, n);
        assert_eq!(loaded.rank, r);
        assert_eq!(loaded.m_rot, vec![0.0; m * r]);
        assert_eq!(loaded.step, 0);
        assert_eq!(loaded.beta1, DEFAULT_BETA1);
        assert_eq!(loaded.beta2, DEFAULT_BETA2);
        assert_eq!(loaded.eps, DEFAULT_EPS);
    }
}
