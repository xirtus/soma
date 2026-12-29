// SPDX-License-Identifier: Apache-2.0
//! Pure-Rust Randomized SVD, Q8 Residual Quantization, Virtual-MoE Dense MLP
//! Neuron Splitting, and Cross-Model Delta Extraction.
//!
//! Enables decentralizing **dense** models (not just MoE/Qwen4 checkpoints):
//!
//! 1. **Randomized SVD Split (`svd_split_matrix`)**:
//!    Decomposes $W \in \mathbb{R}^{m \times n}$ into a tiny VRAM-resident
//!    low-rank structural core $A \in \mathbb{R}^{m \times r}$,
//!    $B \in \mathbb{R}^{r \times n}$ ($A B \approx W$) plus an offloaded
//!    high-rank factual residual $R = W - A B$ (stored either FP32/F16 or
//!    per-row symmetric INT8 `Q8Residual` for 2×–4× bandwidth reduction).
//!
//! 2. **Virtual-MoE MLP Splitting (`split_swiglu_virtual_experts`)**:
//!    Splits a dense SwiGLU triplet (`gate_proj`, `up_proj`, `down_proj`)
//!    along its `intermediate_size` neuron axis into:
//!    - Hot VRAM core neurons (highest coupled L2 norm), and
//!    - $E$ cold **Virtual Micro-Experts** packed into `.lobe` cartridges,
//!      each with a unit-normalized centroid `router_key` $\in \mathbb{R}^H$
//!      so `soma-runtime` can route hidden states to only the top-$k$ clusters.
//!
//! 3. **Cross-Model Delta Extraction (`extract_model_delta_lobe`)**:
//!    Given a base checkpoint $A$ and a specialized checkpoint $B$, computes
//!    $\Delta W = W_B - W_A$, compresses it via Randomized SVD into a portable,
//!    BLAKE3-verified `.lobe` cartridge (`soma.lobe/1.0`) that hot-mounts onto
//!    Tier 0 without loading Model $B$.

use anyhow::{bail, Result};
use half::{bf16, f16};
use rayon::prelude::*;
use safetensors::tensor::Dtype;
use serde::{Deserialize, Serialize};
use soma_core::blake3;

/// Per-row symmetric INT8 quantized residual $R \approx \text{scale}[i] \cdot q[i, j]$.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Q8Residual {
    pub rows: usize,
    pub cols: usize,
    /// Per-row scale (`max_abs / 127.0`), length `rows`.
    pub scales: Vec<f32>,
    /// Row-major `i8` quantized values, length `rows * cols`.
    pub data: Vec<i8>,
}

impl Q8Residual {
    /// Quantize a row-major `f32` matrix `[rows, cols]` to per-row symmetric INT8.
    pub fn quantize(matrix: &[f32], rows: usize, cols: usize) -> Self {
        let mut scales = vec![0.0f32; rows];
        let mut data = vec![0i8; rows * cols];

        scales
            .par_iter_mut()
            .zip(data.par_chunks_mut(cols))
            .enumerate()
            .for_each(|(r, (scale_out, q_row))| {
                let row = &matrix[r * cols..(r + 1) * cols];
                let mut max_abs = 0.0f32;
                for &v in row {
                    let a = v.abs();
                    if a > max_abs {
                        max_abs = a;
                    }
                }
                let scale = if max_abs > 1e-12 { max_abs / 127.0 } else { 1.0 };
                let inv = 1.0 / scale;
                *scale_out = scale;
                for (dst, &v) in q_row.iter_mut().zip(row.iter()) {
                    *dst = (v * inv).round().clamp(-127.0, 127.0) as i8;
                }
            });

        Self { rows, cols, scales, data }
    }

    /// Dequantize back to row-major `f32` `[rows, cols]`.
    pub fn dequantize(&self) -> Vec<f32> {
        let mut out = vec![0.0f32; self.rows * self.cols];
        out.par_chunks_mut(self.cols)
            .enumerate()
            .for_each(|(r, dst)| {
                let s = self.scales[r];
                let q_row = &self.data[r * self.cols..(r + 1) * self.cols];
                for (d, &q) in dst.iter_mut().zip(q_row.iter()) {
                    *d = (q as f32) * s;
                }
            });
        out
    }

    /// Serialize to a compact raw byte buffer: `[scales_f32_le || data_i8_as_u8]`.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.scales.len() * 4 + self.data.len());
        for &s in &self.scales {
            out.extend_from_slice(&s.to_le_bytes());
        }
        for &q in &self.data {
            out.push(q as u8);
        }
        out
    }

    /// Reconstruct from `to_bytes` given `(rows, cols)`.
    pub fn from_bytes(bytes: &[u8], rows: usize, cols: usize) -> Result<Self> {
        let scales_bytes = rows * 4;
        let expected = scales_bytes + rows * cols;
        if bytes.len() != expected {
            bail!("Q8Residual byte len {} != expected {expected}", bytes.len());
        }
        let mut scales = Vec::with_capacity(rows);
        for i in 0..rows {
            let chunk: [u8; 4] = bytes[i * 4..(i + 1) * 4].try_into().unwrap();
            scales.push(f32::from_le_bytes(chunk));
        }
        let data: Vec<i8> = bytes[scales_bytes..].iter().map(|&b| b as i8).collect();
        Ok(Self { rows, cols, scales, data })
    }
}

/// Group-64 symmetric 4-bit quantized residual (`Q4_GROUP64`), packing 2 signed
/// 4-bit nibbles `[-7, +7]` per byte with one `f16` scale per 64 elements (~4.25 bits/weight).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Q4Residual {
    pub rows: usize,
    pub cols: usize,
    pub group_size: usize,
    /// `f16` scales stored as `f32` in memory (serialized as `f16` little-endian).
    pub scales: Vec<f32>,
    /// Packed nibble bytes: low nibble = even index (`val + 8`), high nibble = odd index (`val + 8`).
    pub packed: Vec<u8>,
}

impl Q4Residual {
    pub const DEFAULT_GROUP_SIZE: usize = 64;

    pub fn quantize(matrix: &[f32], rows: usize, cols: usize) -> Self {
        let group_size = Self::DEFAULT_GROUP_SIZE;
        let total = rows * cols;
        let num_groups = (total + group_size - 1) / group_size;
        let mut scales = vec![0.0f32; num_groups];
        let mut qvals = vec![0i8; total];

        scales
            .par_iter_mut()
            .zip(qvals.par_chunks_mut(group_size))
            .enumerate()
            .for_each(|(g, (scale_out, q_chunk))| {
                let start = g * group_size;
                let end = (start + group_size).min(total);
                let src = &matrix[start..end];
                let mut max_abs = 0.0f32;
                for &v in src {
                    let a = v.abs();
                    if a > max_abs {
                        max_abs = a;
                    }
                }
                let s = if max_abs > 1e-12 { max_abs / 7.0 } else { 1.0 };
                let s_f16 = f16::from_f32(s).to_f32().max(1e-7);
                let inv = 1.0 / s_f16;
                *scale_out = s_f16;
                for (dst, &v) in q_chunk.iter_mut().zip(src.iter()) {
                    *dst = (v * inv).round().clamp(-7.0, 7.0) as i8;
                }
            });

        let packed_len = (total + 1) / 2;
        let mut packed = vec![0u8; packed_len];
        for i in 0..packed_len {
            let lo = (qvals[2 * i] + 8) as u8 & 0x0F;
            let hi = if 2 * i + 1 < total {
                (qvals[2 * i + 1] + 8) as u8 & 0x0F
            } else {
                8u8
            };
            packed[i] = lo | (hi << 4);
        }

        Self { rows, cols, group_size, scales, packed }
    }

    pub fn dequantize(&self) -> Vec<f32> {
        let total = self.rows * self.cols;
        let mut out = vec![0.0f32; total];
        for i in 0..total {
            let byte = self.packed[i / 2];
            let nib = if i % 2 == 0 { byte & 0x0F } else { (byte >> 4) & 0x0F };
            let q = (nib as i8) - 8;
            let s = self.scales[i / self.group_size];
            out[i] = (q as f32) * s;
        }
        out
    }

    /// Wire format: `[scales_f16_le || packed_nibbles]`.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.scales.len() * 2 + self.packed.len());
        for &s in &self.scales {
            out.extend_from_slice(&f16::from_f32(s).to_le_bytes());
        }
        out.extend_from_slice(&self.packed);
        out
    }

    pub fn from_bytes(bytes: &[u8], rows: usize, cols: usize) -> Result<Self> {
        let group_size = Self::DEFAULT_GROUP_SIZE;
        let total = rows * cols;
        let num_groups = (total + group_size - 1) / group_size;
        let scales_bytes = num_groups * 2;
        let packed_len = (total + 1) / 2;
        if bytes.len() != scales_bytes + packed_len {
            bail!(
                "Q4Residual byte len {} != expected {}",
                bytes.len(),
                scales_bytes + packed_len
            );
        }
        let mut scales = Vec::with_capacity(num_groups);
        for g in 0..num_groups {
            scales.push(f16::from_le_bytes([bytes[2 * g], bytes[2 * g + 1]]).to_f32());
        }
        let packed = bytes[scales_bytes..].to_vec();
        Ok(Self { rows, cols, group_size, scales, packed })
    }
}

/// Output of splitting a 2D weight matrix $W \in \mathbb{R}^{m \times n}$ via Randomized SVD.
#[derive(Debug, Clone)]
pub struct SvdSplitResult {
    pub rows: usize,
    pub cols: usize,
    pub rank: usize,
    /// Left factor $A = U_r \sqrt{\Sigma_r}$, row-major `[rows, rank]`.
    pub factor_a: Vec<f32>,
    /// Right factor $B = \sqrt{\Sigma_r} V_r^T$, row-major `[rank, cols]`.
    pub factor_b: Vec<f32>,
    /// Top-`rank` singular values $\sigma_1 \ge \dots \ge \sigma_r$.
    pub singular_values: Vec<f32>,
    /// Residual $R = W - A B$, row-major `[rows, cols]`.
    pub residual: Vec<f32>,
    /// Fraction of Frobenius energy $\|A B\|_F^2 / \|W\|_F^2$ captured by Tier 0.
    pub explained_energy: f64,
    /// Relative Frobenius error $\|R\|_F / \|W\|_F$.
    pub relative_residual_norm: f64,
}

/// Decode `F32`, `F16`, or `BF16` safetensors bytes into row-major `Vec<f32>`.
pub fn decode_to_f32(data: &[u8], dtype: Dtype) -> Result<Vec<f32>> {
    match dtype {
        Dtype::F32 => {
            if data.len() % 4 != 0 {
                bail!("F32 byte len not divisible by 4");
            }
            Ok(data
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect())
        }
        Dtype::F16 => {
            if data.len() % 2 != 0 {
                bail!("F16 byte len not divisible by 2");
            }
            Ok(data
                .chunks_exact(2)
                .map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect())
        }
        Dtype::BF16 => {
            if data.len() % 2 != 0 {
                bail!("BF16 byte len not divisible by 2");
            }
            Ok(data
                .chunks_exact(2)
                .map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect())
        }
        other => bail!("unsupported floating dtype {other:?} for SVD/neuron split"),
    }
}

/// Encode `f32` values back to `F32`, `F16`, or `BF16` raw bytes.
pub fn encode_from_f32(vals: &[f32], dtype: Dtype) -> Result<Vec<u8>> {
    match dtype {
        Dtype::F32 => {
            let mut out = Vec::with_capacity(vals.len() * 4);
            for &v in vals {
                out.extend_from_slice(&v.to_le_bytes());
            }
            Ok(out)
        }
        Dtype::F16 => {
            let mut out = Vec::with_capacity(vals.len() * 2);
            for &v in vals {
                out.extend_from_slice(&f16::from_f32(v).to_le_bytes());
            }
            Ok(out)
        }
        Dtype::BF16 => {
            let mut out = Vec::with_capacity(vals.len() * 2);
            for &v in vals {
                out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
            }
            Ok(out)
        }
        other => bail!("unsupported target dtype {other:?}"),
    }
}

/// Deterministic BLAKE3-seeded Gaussian sketch matrix `[n, k]` using Box-Muller.
fn deterministic_gaussian(n: usize, k: usize, seed: u64) -> Vec<f32> {
    let total = n * k;
    let mut out = Vec::with_capacity(total);
    let mut counter: u64 = 0;
    let mut input = [0u8; 16];
    input[..8].copy_from_slice(&seed.to_le_bytes());
    while out.len() < total {
        input[8..16].copy_from_slice(&counter.to_le_bytes());
        counter += 1;
        let h = blake3::hash(&input);
        for chunk in h.chunks_exact(8) {
            if out.len() >= total {
                break;
            }
            let u1_raw = u32::from_le_bytes(chunk[0..4].try_into().unwrap());
            let u2_raw = u32::from_le_bytes(chunk[4..8].try_into().unwrap());
            let u1 = ((u1_raw as f64) + 1.0) / ((u32::MAX as f64) + 2.0);
            let u2 = ((u2_raw as f64) + 1.0) / ((u32::MAX as f64) + 2.0);
            let r = (-2.0 * u1.ln()).sqrt();
            let theta = 2.0 * std::f64::consts::PI * u2;
            out.push((r * theta.cos()) as f32);
            if out.len() < total {
                out.push((r * theta.sin()) as f32);
            }
        }
    }
    out
}

/// Parallel matrix multiplication $C = A B$: `A` is `[m, k]`, `B` is `[k, n]`, `C` is `[m, n]`.
fn matmul(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut c = vec![0.0f32; m * n];
    c.par_chunks_mut(n).enumerate().for_each(|(i, c_row)| {
        let a_row = &a[i * k..(i + 1) * k];
        for p in 0..k {
            let av = a_row[p];
            if av == 0.0 {
                continue;
            }
            let b_row = &b[p * n..(p + 1) * n];
            for j in 0..n {
                c_row[j] += av * b_row[j];
            }
        }
    });
    c
}

/// Parallel $C = A^T B$: `A` is `[m, k]`, `B` is `[m, n]`, `C` is `[k, n]`.
fn matmul_at_b(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut c = vec![0.0f32; k * n];
    c.par_chunks_mut(n).enumerate().for_each(|(i, c_row)| {
        for p in 0..m {
            let av = a[p * k + i];
            if av == 0.0 {
                continue;
            }
            let b_row = &b[p * n..(p + 1) * n];
            for j in 0..n {
                c_row[j] += av * b_row[j];
            }
        }
    });
    c
}

/// Modified Gram-Schmidt column orthonormalization on row-major `[m, k]` in-place.
/// Returns the effective orthonormal column count `<= k`.
fn orthonormalize_columns(q: &mut [f32], m: usize, k: usize) -> usize {
    let mut kept = 0usize;
    for j in 0..k {
        // Two passes of MGS for numerical stability.
        for _ in 0..2 {
            for i in 0..kept {
                let mut dot = 0.0f64;
                for r in 0..m {
                    dot += (q[r * k + i] as f64) * (q[r * k + j] as f64);
                }
                let d = dot as f32;
                for r in 0..m {
                    q[r * k + j] -= d * q[r * k + i];
                }
            }
        }
        let mut norm_sq = 0.0f64;
        for r in 0..m {
            let v = q[r * k + j] as f64;
            norm_sq += v * v;
        }
        let norm = norm_sq.sqrt();
        if norm > 1e-7 {
            let inv = (1.0 / norm) as f32;
            if kept != j {
                for r in 0..m {
                    q[r * k + kept] = q[r * k + j] * inv;
                }
            } else {
                for r in 0..m {
                    q[r * k + j] *= inv;
                }
            }
            kept += 1;
        }
    }
    kept
}

/// Symmetric Jacobi eigendecomposition on a small `k x k` real symmetric matrix.
/// Returns `(eigenvalues_desc, eigenvectors_cols_row_major_k_by_k)`.
fn symmetric_jacobi_eigen(mat: &[f64], k: usize) -> (Vec<f64>, Vec<f64>) {
    let mut a = mat.to_vec();
    let mut v = vec![0.0f64; k * k];
    for i in 0..k {
        v[i * k + i] = 1.0;
    }

    let max_sweeps = 64 * k.max(1);
    for _ in 0..max_sweeps {
        // Find largest off-diagonal element.
        let mut p = 0;
        let mut q = 1;
        let mut max_off = 0.0f64;
        for i in 0..k {
            for j in (i + 1)..k {
                let val = a[i * k + j].abs();
                if val > max_off {
                    max_off = val;
                    p = i;
                    q = j;
                }
            }
        }
        if max_off < 1e-12 {
            break;
        }
        let app = a[p * k + p];
        let aqq = a[q * k + q];
        let apq = a[p * k + q];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;

        a[p * k + p] = app - t * apq;
        a[q * k + q] = aqq + t * apq;
        a[p * k + q] = 0.0;
        a[q * k + p] = 0.0;

        for r in 0..k {
            if r != p && r != q {
                let arp = a[r * k + p];
                let arq = a[r * k + q];
                let nrp = c * arp - s * arq;
                let nrq = s * arp + c * arq;
                a[r * k + p] = nrp;
                a[p * k + r] = nrp;
                a[r * k + q] = nrq;
                a[q * k + r] = nrq;
            }
        }
        for r in 0..k {
            let vrp = v[r * k + p];
            let vrq = v[r * k + q];
            v[r * k + p] = c * vrp - s * vrq;
            v[r * k + q] = s * vrp + c * vrq;
        }
    }

    let mut order: Vec<usize> = (0..k).collect();
    order.sort_by(|&i, &j| {
        a[j * k + j]
            .partial_cmp(&a[i * k + i])
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let evals: Vec<f64> = order.iter().map(|&i| a[i * k + i].max(0.0)).collect();
    let mut evecs = vec![0.0f64; k * k];
    for (new_col, &old_col) in order.iter().enumerate() {
        for r in 0..k {
            evecs[r * k + new_col] = v[r * k + old_col];
        }
    }
    (evals, evecs)
}

/// Randomized SVD split (Halko–Martinsson–Tropp) with `power_iters` subspace
/// iterations and deterministic BLAKE3 sketching.
///
/// Splits `w` (`[rows, cols]`) into Tier-0 VRAM factors `factor_a` (`[rows, r]`),
/// `factor_b` (`[r, cols]`) and exact residual `residual = w - factor_a * factor_b`.
pub fn svd_split_matrix(
    w: &[f32],
    rows: usize,
    cols: usize,
    target_rank: usize,
    oversample: usize,
    power_iters: usize,
    seed: u64,
) -> Result<SvdSplitResult> {
    if rows == 0 || cols == 0 {
        bail!("cannot SVD-split empty matrix [{rows}, {cols}]");
    }
    if w.len() != rows * cols {
        bail!("matrix length {} != rows*cols ({})", w.len(), rows * cols);
    }
    for (i, &x) in w.iter().enumerate() {
        if !x.is_finite() {
            bail!("SVD-split matrix has a non-finite value at index {i}");
        }
    }
    let min_dim = rows.min(cols);
    let r = target_rank.clamp(1, min_dim);
    if w.iter().all(|&x| x == 0.0) {
        return Ok(SvdSplitResult {
            rows,
            cols,
            rank: r,
            factor_a: vec![0.0; rows * r],
            factor_b: vec![0.0; r * cols],
            singular_values: vec![0.0; r],
            residual: vec![0.0; rows * cols],
            explained_energy: 1.0,
            relative_residual_norm: 0.0,
        });
    }
    let k = (r + oversample).min(min_dim);

    // 1. Sketch Y = W * Omega  ([rows, k])
    let omega = deterministic_gaussian(cols, k, seed);
    let mut y = matmul(w, &omega, rows, cols, k);
    let mut q_cols = orthonormalize_columns(&mut y, rows, k);

    // 2. Power iterations: Y = W * (W^T * Q) to sharpen singular spectrum.
    for _ in 0..power_iters {
        // Compact Q to [rows, q_cols]
        let q_compact = compact_cols(&y, rows, k, q_cols);
        let z = matmul_at_b(w, &q_compact, rows, cols, q_cols); // [cols, q_cols]
        let mut z_mut = z;
        let z_cols = orthonormalize_columns(&mut z_mut, cols, q_cols);
        let z_compact = compact_cols(&z_mut, cols, q_cols, z_cols);
        y = matmul(w, &z_compact, rows, cols, z_cols); // [rows, z_cols]
        q_cols = orthonormalize_columns(&mut y, rows, z_cols);
        if z_cols < k {
            // Re-pack into k-stride? Simpler: update k via a fresh compacted buffer below.
            let mut padded = vec![0.0f32; rows * k];
            for row in 0..rows {
                for c in 0..q_cols {
                    padded[row * k + c] = y[row * z_cols + c];
                }
            }
            y = padded;
        }
    }

    let q = compact_cols(&y, rows, k, q_cols); // [rows, q_cols]
    if q_cols == 0 {
        return Ok(SvdSplitResult {
            rows,
            cols,
            rank: r,
            factor_a: vec![0.0; rows * r],
            factor_b: vec![0.0; r * cols],
            singular_values: vec![0.0; r],
            residual: w.to_vec(),
            explained_energy: 0.0,
            relative_residual_norm: 1.0,
        });
    }
    let eff_r = r.min(q_cols);

    // 3. Project B_small = Q^T * W  ([q_cols, cols])
    let b_small = matmul_at_b(&q, w, rows, q_cols, cols);

    // 4. Form Gram matrix G = B_small * B_small^T  ([q_cols, q_cols]) in f64
    let mut gram = vec![0.0f64; q_cols * q_cols];
    for i in 0..q_cols {
        for j in i..q_cols {
            let mut acc = 0.0f64;
            let row_i = &b_small[i * cols..(i + 1) * cols];
            let row_j = &b_small[j * cols..(j + 1) * cols];
            for c in 0..cols {
                acc += (row_i[c] as f64) * (row_j[c] as f64);
            }
            gram[i * q_cols + j] = acc;
            gram[j * q_cols + i] = acc;
        }
    }

    let (evals, u_hat) = symmetric_jacobi_eigen(&gram, q_cols);
    let singular_values: Vec<f32> = evals[..eff_r].iter().map(|&e| e.sqrt() as f32).collect();

    // 5. U_r = Q * U_hat[:, :eff_r]  ([rows, eff_r])
    //    V_r^T = diag(1/sigma) * U_hat[:, :eff_r]^T * B_small  ([eff_r, cols])
    //    Balanced split: A = U_r * sqrt(sigma), B = sqrt(sigma) * V_r^T
    let mut u_hat_r = vec![0.0f32; q_cols * eff_r];
    for i in 0..q_cols {
        for j in 0..eff_r {
            u_hat_r[i * eff_r + j] = u_hat[i * q_cols + j] as f32;
        }
    }
    let u_r = matmul(&q, &u_hat_r, rows, q_cols, eff_r); // [rows, eff_r]
    let mut factor_a = vec![0.0f32; rows * eff_r];
    for i in 0..rows {
        for j in 0..eff_r {
            factor_a[i * eff_r + j] = u_r[i * eff_r + j] * singular_values[j].sqrt();
        }
    }

    let ut_b = matmul_at_b(&u_hat_r, &b_small, q_cols, eff_r, cols); // [eff_r, cols]
    let mut factor_b = vec![0.0f32; eff_r * cols];
    for i in 0..eff_r {
        let s = singular_values[i];
        let scale = if s > 1e-8 { 1.0 / s.sqrt() } else { 0.0 };
        for j in 0..cols {
            factor_b[i * cols + j] = ut_b[i * cols + j] * scale;
        }
    }

    // 6. Compute exact residual R = W - A * B and energy metrics.
    let approx = matmul(&factor_a, &factor_b, rows, eff_r, cols);
    let mut residual = vec![0.0f32; rows * cols];
    let mut w_norm_sq = 0.0f64;
    let mut r_norm_sq = 0.0f64;
    let mut a_norm_sq = 0.0f64;
    for idx in 0..(rows * cols) {
        let wv = w[idx] as f64;
        let av = approx[idx] as f64;
        let rv = wv - av;
        residual[idx] = rv as f32;
        w_norm_sq += wv * wv;
        a_norm_sq += av * av;
        r_norm_sq += rv * rv;
    }

    let explained_energy = if w_norm_sq > 1e-18 {
        (a_norm_sq / w_norm_sq).clamp(0.0, 1.0)
    } else {
        1.0
    };
    let relative_residual_norm = if w_norm_sq > 1e-18 {
        (r_norm_sq / w_norm_sq).sqrt()
    } else {
        0.0
    };

    Ok(SvdSplitResult {
        rows,
        cols,
        rank: eff_r,
        factor_a,
        factor_b,
        singular_values,
        residual,
        explained_energy,
        relative_residual_norm,
    })
}

fn compact_cols(mat: &[f32], rows: usize, stride: usize, keep_cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * keep_cols];
    for r in 0..rows {
        out[r * keep_cols..(r + 1) * keep_cols]
            .copy_from_slice(&mat[r * stride..r * stride + keep_cols]);
    }
    out
}

/// One cold Virtual Micro-Expert extracted from a dense SwiGLU MLP layer.
#[derive(Debug, Clone)]
pub struct VirtualMlpExpert {
    pub expert_id: usize,
    pub neuron_indices: Vec<usize>,
    /// Unit-normalized centroid of this cluster's `gate_proj` rows (`[hidden_size]`),
    /// used by `soma-runtime` to route active hidden states to top-$k$ virtual experts.
    pub router_key: Vec<f32>,
    /// Sliced `gate_proj` `[cluster_size, hidden_size]`
    pub gate_proj: Vec<f32>,
    /// Sliced `up_proj` `[cluster_size, hidden_size]`
    pub up_proj: Vec<f32>,
    /// Sliced `down_proj` `[hidden_size, cluster_size]`
    pub down_proj: Vec<f32>,
}

/// Result of converting a dense SwiGLU MLP layer (`gate_proj`, `up_proj`, `down_proj`)
/// into a VRAM-resident hot neuron core + $E$ routed Virtual Micro-Experts.
#[derive(Debug, Clone)]
pub struct VirtualMoeSplit {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub hot_neuron_indices: Vec<usize>,
    pub hot_gate_proj: Vec<f32>,
    pub hot_up_proj: Vec<f32>,
    pub hot_down_proj: Vec<f32>,
    pub cold_experts: Vec<VirtualMlpExpert>,
}

/// Split a dense SwiGLU MLP (`gate`: `[I, H]`, `up`: `[I, H]`, `down`: `[H, I]`)
/// into hot VRAM neurons + `num_virtual_experts` cold routed clusters with
/// centroid `router_key`s.
pub fn split_swiglu_virtual_experts(
    gate: &[f32],
    up: &[f32],
    down: &[f32],
    intermediate_size: usize,
    hidden_size: usize,
    hot_neuron_ratio: f64,
    num_virtual_experts: usize,
) -> Result<VirtualMoeSplit> {
    if gate.len() != intermediate_size * hidden_size
        || up.len() != intermediate_size * hidden_size
        || down.len() != hidden_size * intermediate_size
    {
        bail!("SwiGLU tensor dimensions do not match (I={intermediate_size}, H={hidden_size})");
    }

    // Score each neuron i in 0..I by coupled L2 energy across gate, up, and down.
    let mut scores: Vec<(usize, f64)> = (0..intermediate_size)
        .into_par_iter()
        .map(|i| {
            let g_row = &gate[i * hidden_size..(i + 1) * hidden_size];
            let u_row = &up[i * hidden_size..(i + 1) * hidden_size];
            let g_norm: f64 = g_row.iter().map(|&x| (x as f64) * (x as f64)).sum();
            let u_norm: f64 = u_row.iter().map(|&x| (x as f64) * (x as f64)).sum();
            let mut d_norm = 0.0f64;
            for h in 0..hidden_size {
                let v = down[h * intermediate_size + i] as f64;
                d_norm += v * v;
            }
            (i, (g_norm.sqrt() + u_norm.sqrt()) * d_norm.sqrt())
        })
        .collect();

    scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal).then(a.0.cmp(&b.0)));

    let hot_count = ((intermediate_size as f64) * hot_neuron_ratio.clamp(0.0, 1.0))
        .round() as usize;
    let hot_count = hot_count.min(intermediate_size);

    let mut hot_neuron_indices: Vec<usize> = scores[..hot_count].iter().map(|&(i, _)| i).collect();
    hot_neuron_indices.sort_unstable();

    let cold_all: Vec<usize> = scores[hot_count..].iter().map(|&(i, _)| i).collect();

    let (hot_gate_proj, hot_up_proj, hot_down_proj) =
        gather_swiglu_neurons(gate, up, down, intermediate_size, hidden_size, &hot_neuron_indices);

    let n_exp = num_virtual_experts.max(1).min(cold_all.len().max(1));
    let mut cold_experts = Vec::new();
    if !cold_all.is_empty() {
        let chunk_size = (cold_all.len() + n_exp - 1) / n_exp;
        for (eid, chunk) in cold_all.chunks(chunk_size).enumerate() {
            let mut idxs = chunk.to_vec();
            idxs.sort_unstable();
            let (g_sub, u_sub, d_sub) =
                gather_swiglu_neurons(gate, up, down, intermediate_size, hidden_size, &idxs);

            // Compute unit-normalized centroid routing key from gate_proj rows.
            let mut key = vec![0.0f64; hidden_size];
            for r in 0..idxs.len() {
                let row = &g_sub[r * hidden_size..(r + 1) * hidden_size];
                for h in 0..hidden_size {
                    key[h] += row[h] as f64;
                }
            }
            let norm = key.iter().map(|&x| x * x).sum::<f64>().sqrt();
            let router_key: Vec<f32> = if norm > 1e-12 {
                key.iter().map(|&x| (x / norm) as f32).collect()
            } else {
                vec![0.0f32; hidden_size]
            };

            cold_experts.push(VirtualMlpExpert {
                expert_id: eid,
                neuron_indices: idxs,
                router_key,
                gate_proj: g_sub,
                up_proj: u_sub,
                down_proj: d_sub,
            });
        }
    }

    Ok(VirtualMoeSplit {
        hidden_size,
        intermediate_size,
        hot_neuron_indices,
        hot_gate_proj,
        hot_up_proj,
        hot_down_proj,
        cold_experts,
    })
}

fn gather_swiglu_neurons(
    gate: &[f32],
    up: &[f32],
    down: &[f32],
    intermediate_size: usize,
    hidden_size: usize,
    indices: &[usize],
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let k = indices.len();
    let mut g_out = Vec::with_capacity(k * hidden_size);
    let mut u_out = Vec::with_capacity(k * hidden_size);
    for &i in indices {
        g_out.extend_from_slice(&gate[i * hidden_size..(i + 1) * hidden_size]);
        u_out.extend_from_slice(&up[i * hidden_size..(i + 1) * hidden_size]);
    }
    let mut d_out = vec![0.0f32; hidden_size * k];
    for h in 0..hidden_size {
        for (pos, &i) in indices.iter().enumerate() {
            d_out[h * k + pos] = down[h * intermediate_size + i];
        }
    }
    (g_out, u_out, d_out)
}

/// Summary report for cross-model delta extraction (`fnords extract-delta`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeltaExtractReport {
    pub format: String,
    pub kind: String,
    pub base_model: String,
    pub target_model: String,
    pub rank: usize,
    pub tensors_extracted: usize,
    pub mean_explained_energy: f64,
    pub original_delta_bytes: u64,
    pub compressed_lobe_bytes: u64,
    pub compression_ratio: f64,
    pub delta_safetensors_blake3: String,
}

/// Extract $\Delta W = W_{\text{target}} - W_{\text{base}}$ across matching 2D float tensors
/// from two checkpoints and compress them via Randomized SVD into a portable `soma.lobe/1.0`
/// cartridge (`delta.safetensors` + `lobe.json`) that can be hot-mounted onto the base Spine.
pub fn extract_delta_lobe(
    base_dir: &std::path::Path,
    target_dir: &std::path::Path,
    out_lobe_dir: &std::path::Path,
    rank: usize,
    min_delta_norm: f64,
) -> Result<DeltaExtractReport> {
    use memmap2::Mmap;
    if rank == 0 {
        bail!("SVD rank must be > 0");
    }
    if !min_delta_norm.is_finite() || min_delta_norm < 0.0 {
        bail!("min_delta_norm must be finite and >= 0");
    }
    use safetensors::tensor::TensorView;
    use safetensors::SafeTensors;
    use std::collections::HashMap;
    use std::fs::{self, File};

    fn load_dir_shards(dir: &std::path::Path) -> Result<Vec<(String, Mmap)>> {
        let mut files: Vec<String> = fs::read_dir(dir)?
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|n| n.ends_with(".safetensors"))
            .collect();
        files.sort();
        if files.is_empty() {
            bail!("no .safetensors found in {}", dir.display());
        }
        let mut out = Vec::new();
        for f in files {
            let file = File::open(dir.join(&f))?;
            let mmap = unsafe { Mmap::map(&file) }?;
            out.push((f, mmap));
        }
        Ok(out)
    }

    let base_shards = load_dir_shards(base_dir)?;
    let target_shards = load_dir_shards(target_dir)?;

    let mut base_parsed = Vec::new();
    let mut base_map: HashMap<String, usize> = HashMap::new();
    for (i, (_, m)) in base_shards.iter().enumerate() {
        let st = SafeTensors::deserialize(m)?;
        for name in st.names() {
            base_map.insert(name.clone(), i);
        }
        base_parsed.push(st);
    }

    let mut target_parsed = Vec::new();
    let mut target_map: HashMap<String, usize> = HashMap::new();
    for (i, (_, m)) in target_shards.iter().enumerate() {
        let st = SafeTensors::deserialize(m)?;
        for name in st.names() {
            target_map.insert(name.clone(), i);
        }
        target_parsed.push(st);
    }

    let mut common_names: Vec<String> = base_map
        .keys()
        .filter(|k| target_map.contains_key(*k))
        .cloned()
        .collect();
    common_names.sort();

    let mut out_buffers: Vec<(String, Dtype, Vec<usize>, Vec<u8>)> = Vec::new();
    let mut energies = Vec::new();
    let mut orig_bytes: u64 = 0;

    for (idx, name) in common_names.iter().enumerate() {
        let bv = base_parsed[base_map[name]].tensor(name)?;
        let tv = target_parsed[target_map[name]].tensor(name)?;
        if bv.shape().len() != 2 || bv.shape() != tv.shape() {
            continue;
        }
        if !matches!(bv.dtype(), Dtype::F32 | Dtype::F16 | Dtype::BF16)
            || !matches!(tv.dtype(), Dtype::F32 | Dtype::F16 | Dtype::BF16)
        {
            continue;
        }
        let rows = bv.shape()[0];
        let cols = bv.shape()[1];
        let b_f32 = decode_to_f32(bv.data(), bv.dtype())?;
        let t_f32 = decode_to_f32(tv.data(), tv.dtype())?;

        let mut delta = vec![0.0f32; rows * cols];
        let mut norm_sq = 0.0f64;
        for i in 0..delta.len() {
            let d = t_f32[i] - b_f32[i];
            delta[i] = d;
            norm_sq += (d as f64) * (d as f64);
        }
        if norm_sq.sqrt() < min_delta_norm {
            continue;
        }

        let split = svd_split_matrix(&delta, rows, cols, rank, 4, 2, idx as u64 + 1337)?;
        let store_dt = if bv.dtype() == Dtype::F32 { Dtype::F32 } else { Dtype::BF16 };
        let a_bytes = encode_from_f32(&split.factor_a, store_dt)?;
        let b_bytes = encode_from_f32(&split.factor_b, store_dt)?;

        let stem = name.strip_suffix(".weight").unwrap_or(name);
        out_buffers.push((format!("{stem}.lora_a"), store_dt, vec![rows, split.rank], a_bytes));
        out_buffers.push((format!("{stem}.lora_b"), store_dt, vec![split.rank, cols], b_bytes));
        energies.push(split.explained_energy);
        orig_bytes += tv.data().len() as u64;
    }

    fs::create_dir_all(out_lobe_dir)?;
    let delta_path = out_lobe_dir.join("delta.safetensors");
    {
        let views: Vec<(String, TensorView<'_>)> = out_buffers
            .iter()
            .map(|(n, dt, sh, buf)| (n.clone(), TensorView::new(*dt, sh.clone(), buf).unwrap()))
            .collect();
        let meta = HashMap::from([
            ("soma_format".to_string(), "soma.lobe/1.0".to_string()),
            ("soma_kind".to_string(), "svd_delta".to_string()),
        ]);
        safetensors::serialize_to_file(views, &Some(meta), &delta_path)?;
    }

    let delta_raw = fs::read(&delta_path)?;
    let compressed_bytes = delta_raw.len() as u64;
    let digest = blake3::hash(&delta_raw);
    let mut b3 = String::with_capacity(7 + 64);
    b3.push_str("blake3:");
    for byte in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut b3, "{byte:02x}");
    }

    let mean_energy = if energies.is_empty() {
        0.0
    } else {
        energies.iter().sum::<f64>() / energies.len() as f64
    };
    let ratio = if compressed_bytes > 0 {
        orig_bytes as f64 / compressed_bytes as f64
    } else {
        0.0
    };

    let report = DeltaExtractReport {
        format: "soma.lobe/1.0".to_string(),
        kind: "svd_delta".to_string(),
        base_model: base_dir.display().to_string(),
        target_model: target_dir.display().to_string(),
        rank,
        tensors_extracted: energies.len(),
        mean_explained_energy: mean_energy,
        original_delta_bytes: orig_bytes,
        compressed_lobe_bytes: compressed_bytes,
        compression_ratio: ratio,
        delta_safetensors_blake3: b3,
    };

    fs::write(
        out_lobe_dir.join("lobe.json"),
        serde_json::to_vec_pretty(&report)?,
    )?;
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn svd_split_recovers_low_rank_matrix_and_q8_residual_roundtrips() {
        // Construct a 32x24 matrix of exact rank 4 plus small factual noise.
        let m = 32;
        let n = 24;
        let true_a = deterministic_gaussian(m, 4, 11);
        let true_b = deterministic_gaussian(4, n, 22);
        let noise = deterministic_gaussian(m, n, 33);
        let mut w = matmul(&true_a, &true_b, m, 4, n);
        for (dst, &nv) in w.iter_mut().zip(noise.iter()) {
            *dst += 0.05 * nv;
        }

        let split = svd_split_matrix(&w, m, n, 4, 4, 2, 99).unwrap();
        assert_eq!(split.rank, 4);
        assert!(
            split.explained_energy > 0.98,
            "expected >98% energy in rank-4 core, got {}",
            split.explained_energy
        );

        // Verify exact lossless reconstruction W == A*B + R
        let ab = matmul(&split.factor_a, &split.factor_b, m, 4, n);
        let mut max_err = 0.0f32;
        for i in 0..(m * n) {
            max_err = max_err.max((w[i] - (ab[i] + split.residual[i])).abs());
        }
        assert!(max_err < 1e-5, "lossless reconstruction failed: max_err={max_err}");

        // Verify Q8 residual quantization preserves accuracy while cutting bytes 4x vs F32.
        let q8 = Q8Residual::quantize(&split.residual, m, n);
        let bytes = q8.to_bytes();
        let q8_back = Q8Residual::from_bytes(&bytes, m, n).unwrap();
        let r_deq = q8_back.dequantize();
        let mut q8_max_err = 0.0f32;
        for i in 0..(m * n) {
            q8_max_err = q8_max_err.max((split.residual[i] - r_deq[i]).abs());
        }
        assert!(q8_max_err < 5e-3, "Q8 residual error too large: {q8_max_err}");

        // Verify Q4_GROUP64 residual quantization cuts bytes ~7.5x vs F32 with bounded error.
        let q4 = Q4Residual::quantize(&split.residual, m, n);
        let q4_bytes = q4.to_bytes();
        assert!(q4_bytes.len() < bytes.len(), "Q4 must be smaller than Q8");
        let q4_back = Q4Residual::from_bytes(&q4_bytes, m, n).unwrap();
        let r_q4 = q4_back.dequantize();
        let mut q4_max_err = 0.0f32;
        for i in 0..(m * n) {
            q4_max_err = q4_max_err.max((split.residual[i] - r_q4[i]).abs());
        }
        assert!(q4_max_err < 0.04, "Q4 residual error too large: {q4_max_err}");
    }

    #[test]
    fn virtual_moe_mlp_split_preserves_exact_swiglu_sum() {
        // SwiGLU output y = down @ (silu(gate @ x) * (up @ x)) is an exact sum over neurons i in 0..I!
        let h = 8;
        let i_dim = 16;
        let gate = deterministic_gaussian(i_dim, h, 1);
        let up = deterministic_gaussian(i_dim, h, 2);
        let down = deterministic_gaussian(h, i_dim, 3);
        let x = deterministic_gaussian(h, 1, 4);

        let silu = |v: f32| v / (1.0 + (-v).exp());

        // Reference full dense SwiGLU forward
        let mut ref_y = vec![0.0f32; h];
        for n in 0..i_dim {
            let mut g_dot = 0.0f32;
            let mut u_dot = 0.0f32;
            for j in 0..h {
                g_dot += gate[n * h + j] * x[j];
                u_dot += up[n * h + j] * x[j];
            }
            let act = silu(g_dot) * u_dot;
            for j in 0..h {
                ref_y[j] += down[j * i_dim + n] * act;
            }
        }

        // Split into 25% hot VRAM neurons (4) + 3 cold virtual micro-experts (4 each)
        let split = split_swiglu_virtual_experts(&gate, &up, &down, i_dim, h, 0.25, 3).unwrap();
        assert_eq!(split.hot_neuron_indices.len(), 4);
        assert_eq!(split.cold_experts.len(), 3);

        // Sum hot core + all 3 cold virtual experts -> MUST equal full dense SwiGLU!
        let mut sum_y = vec![0.0f32; h];
        let accum = |g: &[f32], u: &[f32], d: &[f32], k: usize, acc: &mut [f32]| {
            for n in 0..k {
                let mut g_dot = 0.0f32;
                let mut u_dot = 0.0f32;
                for j in 0..h {
                    g_dot += g[n * h + j] * x[j];
                    u_dot += u[n * h + j] * x[j];
                }
                let act = silu(g_dot) * u_dot;
                for j in 0..h {
                    acc[j] += d[j * k + n] * act;
                }
            }
        };
        accum(&split.hot_gate_proj, &split.hot_up_proj, &split.hot_down_proj, split.hot_neuron_indices.len(), &mut sum_y);
        for exp in &split.cold_experts {
            accum(&exp.gate_proj, &exp.up_proj, &exp.down_proj, exp.neuron_indices.len(), &mut sum_y);
            // Router key should be unit-normalized
            let key_norm: f32 = exp.router_key.iter().map(|v| v * v).sum::<f32>().sqrt();
            assert!((key_norm - 1.0).abs() < 1e-4);
        }

        for j in 0..h {
            assert!(
                (ref_y[j] - sum_y[j]).abs() < 1e-4,
                "virtual MoE sum diverged at dim {j}: {} vs {}",
                ref_y[j],
                sum_y[j]
            );
        }
    }

    #[test]
    fn zero_and_non_finite_matrices_are_handled_safely() {
        let split = svd_split_matrix(&vec![0.0f32; 12], 3, 4, 2, 4, 1, 7).unwrap();
        assert_eq!(split.rank, 2);
        assert_eq!(split.factor_a.len(), 3 * 2);
        assert_eq!(split.factor_b.len(), 2 * 4);
        assert!(split.factor_a.iter().all(|x| *x == 0.0));
        assert!(split.factor_b.iter().all(|x| *x == 0.0));
        assert!(split.residual.iter().all(|x| *x == 0.0));
        assert_eq!(split.explained_energy, 1.0);
        let mut bad = vec![0.0f32; 12];
        bad[5] = f32::NAN;
        assert!(svd_split_matrix(&bad, 3, 4, 2, 4, 1, 7).is_err());
    }
}
