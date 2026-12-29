// SPDX-License-Identifier: Apache-2.0
//! Megawave XXVIII-1: Pure-Rust Multi-Agent SGMV Batcher, Orthogonal Multi-`.lobe`
//! Superposition, BLAKE3 Radix-KV Cache with Q8 Quantization, and
//! Self-Speculative + `.handbook` Fast-Forward Decoder.
//!
//! Designed to execute N heterogeneous multi-`.lobe` agents over ONE frozen Spine
//! weight matrix with:
//! - [`MultiAgentSgmvEngine`]: Single-pass Spine GEMM (`spine_weight_reads == 1`)
//!   combined with segmented gather-matrix-multiply (SGMV) across each agent's
//!   active `.lobe` subset and optional EGM settling bias.
//! - [`OrthogonalLobeStack`]: Modified Gram-Schmidt orthogonalization across stacked
//!   `.lobe` `A` columns so K simultaneous `.lobe`s run in one packed GEMM with
//!   near-zero cross-lobe interference (`max_cross_cosine() < 1e-4`).
//! - [`RadixKvCache`]: Content-addressed BLAKE3 radix prefix-tree with symmetric
//!   per-block Q8 quantization (`i8` payload + `f32` scale) and copy-on-write
//!   isolation across agents.
//! - [`SpeculativeLobeDecoder`]: Zero-Spine-read `.handbook`/EGM fast-forward
//!   span emission plus tiny rank-4 draft `.lobe` with single-pass lossless
//!   batched Spine verification.

use std::collections::HashMap;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use soma_core::blake3;

// ============================================================================
// 1. LobeAdapter & Orthogonal Multi-Lobe Superposition
// ============================================================================

/// Low-rank `.lobe` adapter with optional EGM settling bias.
///
/// Weight layout:
/// - `a`: row-major `[in_dim, rank]` (`a[i * rank + r]`)
/// - `b`: row-major `[rank, out_dim]` (`b[r * out_dim + j]`)
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LobeAdapter {
    pub name: String,
    pub in_dim: usize,
    pub out_dim: usize,
    pub rank: usize,
    pub a: Vec<f32>,
    pub b: Vec<f32>,
    pub scale: f32,
    pub egm_bias: Option<Vec<f32>>,
}

impl LobeAdapter {
    /// Construct a new [`LobeAdapter`] and validate matrix dimensions.
    pub fn new(
        name: impl Into<String>,
        in_dim: usize,
        out_dim: usize,
        rank: usize,
        a: Vec<f32>,
        b: Vec<f32>,
        scale: f32,
        egm_bias: Option<Vec<f32>>,
    ) -> Self {
        assert_eq!(
            a.len(),
            in_dim * rank,
            "LobeAdapter `a` length {} != in_dim * rank ({})",
            a.len(),
            in_dim * rank
        );
        assert_eq!(
            b.len(),
            rank * out_dim,
            "LobeAdapter `b` length {} != rank * out_dim ({})",
            b.len(),
            rank * out_dim
        );
        if let Some(ref bias) = egm_bias {
            assert_eq!(
                bias.len(),
                out_dim,
                "LobeAdapter `egm_bias` length {} != out_dim ({})",
                bias.len(),
                out_dim
            );
        }
        Self {
            name: name.into(),
            in_dim,
            out_dim,
            rank,
            a,
            b,
            scale,
            egm_bias,
        }
    }

    /// Load a grafted SVD delta tensor pair (`{stem}.lora_a`, `{stem}.lora_b`) from
    /// a `soma.lobe/1.0` cartridge produced by `fnords extract-delta` (`delta.safetensors`),
    /// transposing `[out, r]` / `[r, in]` into SGMV layout `a: [in_dim, rank]`, `b: [rank, out_dim]`.
    pub fn load_from_delta_lobe(
        lobe_dir: &std::path::Path,
        tensor_stem: &str,
        scale: f32,
    ) -> anyhow::Result<Self> {
        use safetensors::tensor::Dtype;
        use safetensors::SafeTensors;

        let path = lobe_dir.join("delta.safetensors");
        let raw = std::fs::read(&path)?;
        let st = SafeTensors::deserialize(&raw)?;

        let va = st.tensor(&format!("{tensor_stem}.lora_a"))?;
        let vb = st.tensor(&format!("{tensor_stem}.lora_b"))?;
        if va.shape().len() != 2 || vb.shape().len() != 2 {
            anyhow::bail!("delta tensors must be 2D");
        }
        let out_dim = va.shape()[0];
        let rank = va.shape()[1];
        let in_dim = vb.shape()[1];
        if vb.shape()[0] != rank {
            anyhow::bail!("rank mismatch between lora_a ({rank}) and lora_b ({})", vb.shape()[0]);
        }

        let decode = |data: &[u8], dt: Dtype| -> anyhow::Result<Vec<f32>> {
            match dt {
                Dtype::F32 => Ok(data
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect()),
                Dtype::BF16 => Ok(data
                    .chunks_exact(2)
                    .map(|c| {
                        let bits = (u16::from_le_bytes([c[0], c[1]]) as u32) << 16;
                        f32::from_bits(bits)
                    })
                    .collect()),
                other => anyhow::bail!("unsupported delta dtype {other:?}"),
            }
        };

        let a_mat = decode(va.data(), va.dtype())?; // [out_dim, rank]
        let b_mat = decode(vb.data(), vb.dtype())?; // [rank, in_dim]

        // Transpose B -> [in_dim, rank] and A -> [rank, out_dim] for row-vector SGMV `x @ a @ b`.
        let mut a_sgmv = vec![0.0f32; in_dim * rank];
        for r in 0..rank {
            for i in 0..in_dim {
                a_sgmv[i * rank + r] = b_mat[r * in_dim + i];
            }
        }
        let mut b_sgmv = vec![0.0f32; rank * out_dim];
        for o in 0..out_dim {
            for r in 0..rank {
                b_sgmv[r * out_dim + o] = a_mat[o * rank + r];
            }
        }

        Ok(Self::new(tensor_stem, in_dim, out_dim, rank, a_sgmv, b_sgmv, scale, None))
    }

    /// Apply this `.lobe` adapter to a single hidden vector `x` (`in_dim` -> `out_dim`).
    pub fn apply_single(&self, x: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0_f32; self.out_dim];
        let mut scratch_z = vec![0.0_f32; self.rank];
        self.apply_single_into(x, &mut scratch_z, &mut out);
        out
    }

    /// Apply this `.lobe` adapter into caller-provided scratch and output buffers.
    pub fn apply_single_into(&self, x: &[f32], scratch_z: &mut [f32], out: &mut [f32]) {
        assert_eq!(x.len(), self.in_dim, "input hidden dim mismatch");
        assert_eq!(out.len(), self.out_dim, "output hidden dim mismatch");
        assert_eq!(scratch_z.len(), self.rank, "scratch rank buffer mismatch");
        assert_eq!(self.a.len(), self.in_dim * self.rank, "invalid `a` shape");
        assert_eq!(self.b.len(), self.rank * self.out_dim, "invalid `b` shape");

        scratch_z.fill(0.0);
        for (i, &xi) in x.iter().enumerate() {
            if xi == 0.0 {
                continue;
            }
            let a_row = &self.a[i * self.rank..(i + 1) * self.rank];
            for (z_r, &a_ir) in scratch_z.iter_mut().zip(a_row.iter()) {
                *z_r += xi * a_ir;
            }
        }

        out.fill(0.0);
        for (r, &zr) in scratch_z.iter().enumerate() {
            let scaled = zr * self.scale;
            if scaled == 0.0 {
                continue;
            }
            let b_row = &self.b[r * self.out_dim..(r + 1) * self.out_dim];
            for (out_j, &b_rj) in out.iter_mut().zip(b_row.iter()) {
                *out_j += scaled * b_rj;
            }
        }

        if let Some(ref bias) = self.egm_bias {
            assert_eq!(bias.len(), self.out_dim, "invalid `egm_bias` shape");
            for (out_j, &b_j) in out.iter_mut().zip(bias.iter()) {
                *out_j += b_j;
            }
        }
    }

    /// Total heap byte footprint of this `.lobe`'s weights and optional EGM bias.
    pub fn ram_bytes(&self) -> usize {
        let ab = (self.a.len() + self.b.len()) * std::mem::size_of::<f32>();
        let bias = self
            .egm_bias
            .as_ref()
            .map_or(0, |b| b.len() * std::mem::size_of::<f32>());
        ab + bias
    }
}

/// Packed orthogonal superposition of K simultaneous `.lobe` adapters.
///
/// Columns of `a_packed` (`[in_dim, total_rank]`) are orthogonalized via
/// two-pass Modified Gram-Schmidt in `f64` precision so all active `.lobe`s
/// execute in a single packed GEMM without cross-lobe interference.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OrthogonalLobeStack {
    pub in_dim: usize,
    pub out_dim: usize,
    pub total_rank: usize,
    pub lobe_names: Vec<String>,
    pub lobe_weights: Vec<f32>,
    /// Row-major `[in_dim, total_rank]` with mutually orthogonal unit (or zero) columns.
    pub a_packed: Vec<f32>,
    /// Row-major `[total_rank, out_dim]` scaled by `weight * lobe.scale * col_norm`.
    pub b_packed: Vec<f32>,
    /// Combined weighted EGM settling bias across stacked `.lobe`s, if any.
    pub egm_bias_sum: Option<Vec<f32>>,
}

impl OrthogonalLobeStack {
    /// Compute the maximum absolute pairwise cosine similarity across all
    /// columns of `a_packed`. Zero columns are treated as having `0.0` cosine.
    pub fn max_cross_cosine(&self) -> f32 {
        if self.total_rank <= 1 || self.in_dim == 0 {
            return 0.0;
        }
        let mut norms = vec![0.0_f64; self.total_rank];
        for c in 0..self.total_rank {
            let mut sum_sq = 0.0_f64;
            for i in 0..self.in_dim {
                let v = self.a_packed[i * self.total_rank + c] as f64;
                sum_sq += v * v;
            }
            norms[c] = sum_sq.sqrt();
        }

        let mut max_cos = 0.0_f64;
        for c1 in 0..self.total_rank {
            if norms[c1] <= 1.0e-12 {
                continue;
            }
            for c2 in (c1 + 1)..self.total_rank {
                if norms[c2] <= 1.0e-12 {
                    continue;
                }
                let mut dot = 0.0_f64;
                for i in 0..self.in_dim {
                    let v1 = self.a_packed[i * self.total_rank + c1] as f64;
                    let v2 = self.a_packed[i * self.total_rank + c2] as f64;
                    dot += v1 * v2;
                }
                let cos = (dot / (norms[c1] * norms[c2])).abs();
                if cos.is_finite() && cos > max_cos {
                    max_cos = cos;
                }
            }
        }
        max_cos as f32
    }

    /// Execute the packed orthogonal `.lobe` stack in one GEMM (`in_dim` -> `out_dim`).
    pub fn apply_packed(&self, x: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0_f32; self.out_dim];
        self.apply_packed_into(x, &mut out);
        out
    }

    /// Execute the packed orthogonal `.lobe` stack into an existing output slice.
    pub fn apply_packed_into(&self, x: &[f32], out: &mut [f32]) {
        assert_eq!(x.len(), self.in_dim, "input hidden dim mismatch");
        assert_eq!(out.len(), self.out_dim, "output hidden dim mismatch");
        out.fill(0.0);
        if self.total_rank == 0 || self.out_dim == 0 {
            return;
        }

        let mut z = vec![0.0_f32; self.total_rank];
        for (i, &xi) in x.iter().enumerate() {
            if xi == 0.0 {
                continue;
            }
            let a_row = &self.a_packed[i * self.total_rank..(i + 1) * self.total_rank];
            for (zr, &a_ir) in z.iter_mut().zip(a_row.iter()) {
                *zr += xi * a_ir;
            }
        }

        for (r, &zr) in z.iter().enumerate() {
            if zr == 0.0 {
                continue;
            }
            let b_row = &self.b_packed[r * self.out_dim..(r + 1) * self.out_dim];
            for (out_j, &b_rj) in out.iter_mut().zip(b_row.iter()) {
                *out_j += zr * b_rj;
            }
        }

        if let Some(ref bias) = self.egm_bias_sum {
            for (out_j, &b_j) in out.iter_mut().zip(bias.iter()) {
                *out_j += b_j;
            }
        }
    }
}

/// Pack multiple `.lobe` adapters and blend weights into a single [`OrthogonalLobeStack`]
/// using two-pass Modified Gram-Schmidt orthogonalization across all stacked `A` columns.
pub fn pack_orthogonal_lobe_stack(lobes: &[(&LobeAdapter, f32)]) -> OrthogonalLobeStack {
    if lobes.is_empty() {
        return OrthogonalLobeStack {
            in_dim: 0,
            out_dim: 0,
            total_rank: 0,
            lobe_names: Vec::new(),
            lobe_weights: Vec::new(),
            a_packed: Vec::new(),
            b_packed: Vec::new(),
            egm_bias_sum: None,
        };
    }

    let in_dim = lobes[0].0.in_dim;
    let out_dim = lobes[0].0.out_dim;
    let mut total_rank = 0_usize;
    let mut lobe_names = Vec::with_capacity(lobes.len());
    let mut lobe_weights = Vec::with_capacity(lobes.len());

    for &(lobe, weight) in lobes {
        assert_eq!(lobe.in_dim, in_dim, "mismatched lobe in_dim");
        assert_eq!(lobe.out_dim, out_dim, "mismatched lobe out_dim");
        total_rank += lobe.rank;
        lobe_names.push(lobe.name.clone());
        lobe_weights.push(weight);
    }

    // Collect columns in f64 for high-accuracy two-pass Modified Gram-Schmidt.
    let mut cols: Vec<Vec<f64>> = Vec::with_capacity(total_rank);
    let mut b_packed = vec![0.0_f32; total_rank * out_dim];
    let mut egm_bias_sum: Option<Vec<f32>> = None;

    let mut col_offset = 0_usize;
    for &(lobe, weight) in lobes {
        for r in 0..lobe.rank {
            let mut col = Vec::with_capacity(in_dim);
            for i in 0..in_dim {
                col.push(lobe.a[i * lobe.rank + r] as f64);
            }
            cols.push(col);

            let factor = weight * lobe.scale;
            let dst_row = &mut b_packed[(col_offset + r) * out_dim..(col_offset + r + 1) * out_dim];
            let src_row = &lobe.b[r * out_dim..(r + 1) * out_dim];
            for (d, &s) in dst_row.iter_mut().zip(src_row.iter()) {
                *d = s * factor;
            }
        }
        col_offset += lobe.rank;

        if let Some(ref bias) = lobe.egm_bias {
            let sum = egm_bias_sum.get_or_insert_with(|| vec![0.0_f32; out_dim]);
            for (s, &b) in sum.iter_mut().zip(bias.iter()) {
                *s += weight * b;
            }
        }
    }

    // Two-pass Modified Gram-Schmidt with normalization and diagonal norm folding into B.
    let mut ortho_cols: Vec<Vec<f64>> = Vec::with_capacity(total_rank);
    for (c_idx, mut v) in cols.into_iter().enumerate() {
        for _pass in 0..2 {
            for q in &ortho_cols {
                let mut dot = 0.0_f64;
                for (vi, &qi) in v.iter().zip(q.iter()) {
                    dot += *vi * qi;
                }
                for (vi, &qi) in v.iter_mut().zip(q.iter()) {
                    *vi -= dot * qi;
                }
            }
        }

        let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm > 1.0e-12 && norm.is_finite() {
            let inv_norm = 1.0 / norm;
            for vi in &mut v {
                *vi *= inv_norm;
            }
            let norm_f32 = norm as f32;
            let b_row = &mut b_packed[c_idx * out_dim..(c_idx + 1) * out_dim];
            for b_val in b_row.iter_mut() {
                *b_val *= norm_f32;
            }
            ortho_cols.push(v);
        } else {
            v.fill(0.0);
            let b_row = &mut b_packed[c_idx * out_dim..(c_idx + 1) * out_dim];
            b_row.fill(0.0);
            ortho_cols.push(v);
        }
    }

    let mut a_packed = vec![0.0_f32; in_dim * total_rank];
    for (c, q) in ortho_cols.iter().enumerate() {
        for i in 0..in_dim {
            a_packed[i * total_rank + c] = q[i] as f32;
        }
    }

    OrthogonalLobeStack {
        in_dim,
        out_dim,
        total_rank,
        lobe_names,
        lobe_weights,
        a_packed,
        b_packed,
        egm_bias_sum,
    }
}

// ============================================================================
// 2. Multi-Agent Single-Spine SGMV Batcher
// ============================================================================

/// Single virtual agent slot submitted to [`MultiAgentSgmvEngine`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AgentBatchSlot {
    pub agent_id: String,
    pub hidden_x: Vec<f32>,
    /// `(lobe_index, blend_weight)` pairs pointing into the engine's `.lobe` registry.
    pub active_lobes: Vec<(usize, f32)>,
}

/// Telemetry returned by [`MultiAgentSgmvEngine::step_batch_sgmv`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SgmvStepStats {
    pub batch_size: usize,
    pub spine_weight_reads: usize,
    pub total_active_lobes: usize,
    pub estimated_bandwidth_speedup: f32,
    pub spine_ram_bytes: usize,
    pub lobe_ram_bytes: usize,
    pub elapsed_us: u64,
}

/// Multi-agent inference engine sharing ONE frozen Spine matrix (`w_spine`)
/// across N heterogeneous `.lobe`-customized agents via SGMV.
#[derive(Debug, Clone)]
pub struct MultiAgentSgmvEngine {
    in_dim: usize,
    out_dim: usize,
    /// Row-major `[in_dim, out_dim]` frozen Spine weight matrix.
    w_spine: Vec<f32>,
    lobes: Vec<LobeAdapter>,
}

impl MultiAgentSgmvEngine {
    /// Construct a new [`MultiAgentSgmvEngine`] with a frozen Spine matrix.
    pub fn new(in_dim: usize, out_dim: usize, w_spine: Vec<f32>) -> Self {
        assert_eq!(
            w_spine.len(),
            in_dim * out_dim,
            "w_spine length {} != in_dim * out_dim ({})",
            w_spine.len(),
            in_dim * out_dim
        );
        Self {
            in_dim,
            out_dim,
            w_spine,
            lobes: Vec::new(),
        }
    }

    /// Input hidden dimension of the shared Spine.
    pub fn in_dim(&self) -> usize {
        self.in_dim
    }

    /// Output hidden dimension of the shared Spine.
    pub fn out_dim(&self) -> usize {
        self.out_dim
    }

    /// Register a `.lobe` adapter and return its registry index.
    pub fn register_lobe(&mut self, lobe: LobeAdapter) -> usize {
        assert_eq!(
            lobe.in_dim, self.in_dim,
            "lobe `{}` in_dim {} != engine in_dim {}",
            lobe.name, lobe.in_dim, self.in_dim
        );
        assert_eq!(
            lobe.out_dim, self.out_dim,
            "lobe `{}` out_dim {} != engine out_dim {}",
            lobe.name, lobe.out_dim, self.out_dim
        );
        let idx = self.lobes.len();
        self.lobes.push(lobe);
        idx
    }

    /// All registered `.lobe` adapters.
    pub fn lobes(&self) -> &[LobeAdapter] {
        &self.lobes
    }

    /// Byte footprint of the shared frozen Spine weight matrix.
    pub fn spine_ram_bytes(&self) -> usize {
        self.w_spine.len() * std::mem::size_of::<f32>()
    }

    /// Execute one batched step for `slots` reading `w_spine` ONCE across all N agents,
    /// followed by segmented gather-matrix-multiply (SGMV) over active `.lobe`s.
    pub fn step_batch_sgmv(&mut self, slots: &[AgentBatchSlot]) -> (Vec<Vec<f32>>, SgmvStepStats) {
        let start = Instant::now();
        let batch_size = slots.len();
        if batch_size == 0 {
            return (
                Vec::new(),
                SgmvStepStats {
                    batch_size: 0,
                    spine_weight_reads: 0,
                    total_active_lobes: 0,
                    estimated_bandwidth_speedup: 1.0,
                    spine_ram_bytes: self.spine_ram_bytes(),
                    lobe_ram_bytes: 0,
                    elapsed_us: start.elapsed().as_micros() as u64,
                },
            );
        }

        for slot in slots {
            assert_eq!(
                slot.hidden_x.len(),
                self.in_dim,
                "agent `{}` hidden_x length {} != in_dim {}",
                slot.agent_id,
                slot.hidden_x.len(),
                self.in_dim
            );
        }

        // Phase 1: Single batched Spine pass — `w_spine` is streamed ONCE across all N slots.
        let mut outputs = vec![vec![0.0_f32; self.out_dim]; batch_size];
        for i in 0..self.in_dim {
            let w_row = &self.w_spine[i * self.out_dim..(i + 1) * self.out_dim];
            for (b, slot) in slots.iter().enumerate() {
                let x_bi = slot.hidden_x[i];
                if x_bi == 0.0 {
                    continue;
                }
                let out_b = &mut outputs[b];
                for (out_j, &w_ij) in out_b.iter_mut().zip(w_row.iter()) {
                    *out_j += x_bi * w_ij;
                }
            }
        }

        // Phase 2: Build SGMV segments grouped by `lobe_idx` so each active `.lobe`
        // is loaded once for all agents that reference it.
        let mut segments: Vec<Vec<(usize, f32)>> = vec![Vec::new(); self.lobes.len()];
        let mut total_active_lobes = 0_usize;
        for (slot_idx, slot) in slots.iter().enumerate() {
            for &(lobe_idx, blend_weight) in &slot.active_lobes {
                assert!(
                    lobe_idx < self.lobes.len(),
                    "agent `{}` references unregistered lobe index {}",
                    slot.agent_id,
                    lobe_idx
                );
                segments[lobe_idx].push((slot_idx, blend_weight));
                total_active_lobes += 1;
            }
        }

        let mut lobe_ram_bytes = 0_usize;
        let mut scratch_delta = vec![0.0_f32; self.out_dim];
        let mut scratch_z = Vec::new();
        for (lobe_idx, seg) in segments.iter().enumerate() {
            if seg.is_empty() {
                continue;
            }
            let lobe = &self.lobes[lobe_idx];
            lobe_ram_bytes += lobe.ram_bytes();
            scratch_z.resize(lobe.rank, 0.0);

            for &(slot_idx, blend_weight) in seg {
                lobe.apply_single_into(
                    &slots[slot_idx].hidden_x,
                    &mut scratch_z,
                    &mut scratch_delta,
                );
                let out_b = &mut outputs[slot_idx];
                for (out_j, &d_j) in out_b.iter_mut().zip(scratch_delta.iter()) {
                    *out_j += blend_weight * d_j;
                }
            }
        }

        let elapsed_us = start.elapsed().as_micros() as u64;
        let stats = SgmvStepStats {
            batch_size,
            spine_weight_reads: 1,
            total_active_lobes,
            estimated_bandwidth_speedup: batch_size as f32,
            spine_ram_bytes: self.spine_ram_bytes(),
            lobe_ram_bytes,
            elapsed_us,
        };
        (outputs, stats)
    }

    /// Naive reference execution computing each agent independently (N Spine reads)
    /// to verify numerical equivalence of [`Self::step_batch_sgmv`].
    pub fn step_naive_reference(&self, slots: &[AgentBatchSlot]) -> Vec<Vec<f32>> {
        let mut outputs = Vec::with_capacity(slots.len());
        for slot in slots {
            assert_eq!(slot.hidden_x.len(), self.in_dim);
            let mut out = vec![0.0_f32; self.out_dim];
            for i in 0..self.in_dim {
                let x_i = slot.hidden_x[i];
                if x_i == 0.0 {
                    continue;
                }
                let w_row = &self.w_spine[i * self.out_dim..(i + 1) * self.out_dim];
                for (out_j, &w_ij) in out.iter_mut().zip(w_row.iter()) {
                    *out_j += x_i * w_ij;
                }
            }
            for &(lobe_idx, blend_weight) in &slot.active_lobes {
                let lobe = &self.lobes[lobe_idx];
                let delta = lobe.apply_single(&slot.hidden_x);
                for (out_j, &d_j) in out.iter_mut().zip(delta.iter()) {
                    *out_j += blend_weight * d_j;
                }
            }
            outputs.push(out);
        }
        outputs
    }
}

// ============================================================================
// 3. BLAKE3 Radix-KV Cache with Symmetric Q8 Quantization & CoW Isolation
// ============================================================================

/// Symmetric per-block Q8 quantization (`i8` payload + `f32` scale).
pub fn quantize_f32_to_q8(values: &[f32]) -> (Vec<i8>, f32) {
    if values.is_empty() {
        return (Vec::new(), 1.0);
    }
    let mut max_abs = 0.0_f32;
    for &v in values {
        if v.is_finite() {
            let av = v.abs();
            if av > max_abs {
                max_abs = av;
            }
        }
    }
    if max_abs == 0.0 {
        return (vec![0_i8; values.len()], 1.0);
    }
    let scale = max_abs / 127.0_f32;
    let inv_scale = 127.0_f32 / max_abs;
    let q = values
        .iter()
        .map(|&v| {
            let scaled = if v.is_finite() { v * inv_scale } else { 0.0 };
            scaled.round().clamp(-127.0, 127.0) as i8
        })
        .collect();
    (q, scale)
}

/// Dequantize symmetric Q8 payload back to `f32`.
pub fn dequantize_q8_to_f32(q: &[i8], scale: f32) -> Vec<f32> {
    q.iter().map(|&qv| (qv as f32) * scale).collect()
}

/// Content-addressed BLAKE3 key for a radix KV block:
/// `blake3(parent_block_hash || token_ids_le_bytes)`.
pub fn compute_radix_block_hash(parent_hash: &[u8; 32], token_ids: &[u32]) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(parent_hash);
    for &tok in token_ids {
        hasher.update(&tok.to_le_bytes());
    }
    hasher.finalize()
}

/// Quantized KV cache block stored inside [`RadixKvCache`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QuantizedKvBlock {
    pub block_hash: [u8; 32],
    pub block_size: usize,
    pub kv_dim: usize,
    pub token_count: usize,
    pub data_q8: Vec<i8>,
    pub scale: f32,
    pub ref_count: usize,
}

impl QuantizedKvBlock {
    /// Quantize a contiguous `[token_count, kv_dim]` `f32` slice into a Q8 block.
    pub fn from_f32(
        block_hash: [u8; 32],
        block_size: usize,
        kv_dim: usize,
        token_count: usize,
        values: &[f32],
    ) -> Self {
        assert_eq!(
            values.len(),
            token_count * kv_dim,
            "KV block values length {} != token_count * kv_dim ({})",
            values.len(),
            token_count * kv_dim
        );
        let (data_q8, scale) = quantize_f32_to_q8(values);
        Self {
            block_hash,
            block_size,
            kv_dim,
            token_count,
            data_q8,
            scale,
            ref_count: 1,
        }
    }

    /// Dequantize this block's payload back to `f32`.
    pub fn to_f32(&self) -> Vec<f32> {
        dequantize_q8_to_f32(&self.data_q8, self.scale)
    }

    /// Physical payload bytes (`i8` values + `f32` block scale).
    pub fn payload_bytes(&self) -> usize {
        self.data_q8.len() * std::mem::size_of::<i8>() + std::mem::size_of::<f32>()
    }
}

/// Summary of an individual agent prefix attachment into [`RadixKvCache`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RadixAttachResult {
    pub agent_id: String,
    pub total_tokens: usize,
    pub reused_tokens: usize,
    pub newly_computed_tokens: usize,
    pub reused_blocks: usize,
    pub allocated_blocks: usize,
    pub reuse_ratio: f32,
    pub block_hashes: Vec<[u8; 32]>,
}

/// Aggregate memory and prefill-reuse statistics for [`RadixKvCache`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RadixKvStats {
    pub unique_blocks: usize,
    pub logical_blocks_across_agents: usize,
    pub prefill_tokens_reused: usize,
    pub physical_kv_bytes: usize,
    pub naive_f16_kv_bytes: usize,
    pub ram_reduction_ratio: f32,
}

/// Content-addressed BLAKE3 Radix-KV Prefix-Tree with Q8 quantization and
/// copy-on-write (CoW) isolation across virtual agents.
#[derive(Debug, Clone)]
pub struct RadixKvCache {
    block_size: usize,
    kv_dim: usize,
    next_block_id: u64,
    blocks: HashMap<u64, QuantizedKvBlock>,
    prefix_index: HashMap<[u8; 32], u64>,
    agent_chains: HashMap<String, Vec<u64>>,
    total_prefill_tokens_reused: usize,
}

impl RadixKvCache {
    /// Construct an empty [`RadixKvCache`] for blocks of `block_size` tokens and `kv_dim` width.
    pub fn new(block_size: usize, kv_dim: usize) -> Self {
        assert!(block_size > 0, "block_size must be > 0");
        assert!(kv_dim > 0, "kv_dim must be > 0");
        Self {
            block_size,
            kv_dim,
            next_block_id: 1,
            blocks: HashMap::new(),
            prefix_index: HashMap::new(),
            agent_chains: HashMap::new(),
            total_prefill_tokens_reused: 0,
        }
    }

    pub fn block_size(&self) -> usize {
        self.block_size
    }

    pub fn kv_dim(&self) -> usize {
        self.kv_dim
    }

    /// Attach an agent's token sequence and corresponding KV vectors, reusing
    /// matching prefix blocks at 0 prefill cost and quantizing only divergent
    /// suffix blocks via copy-on-write.
    pub fn attach_agent_prefix(
        &mut self,
        agent_id: &str,
        tokens: &[u32],
        kv_vectors: &[f32],
    ) -> RadixAttachResult {
        assert_eq!(
            kv_vectors.len(),
            tokens.len() * self.kv_dim,
            "kv_vectors length {} != tokens.len() * kv_dim ({})",
            kv_vectors.len(),
            tokens.len() * self.kv_dim
        );

        if self.agent_chains.contains_key(agent_id) {
            self.detach_agent(agent_id);
        }

        let mut parent_hash = [0_u8; 32];
        let mut agent_block_ids = Vec::new();
        let mut block_hashes = Vec::new();
        let mut reused_tokens = 0_usize;
        let mut newly_computed_tokens = 0_usize;
        let mut reused_blocks = 0_usize;
        let mut allocated_blocks = 0_usize;
        let mut token_offset = 0_usize;

        for token_chunk in tokens.chunks(self.block_size) {
            let block_hash = compute_radix_block_hash(&parent_hash, token_chunk);

            if let Some(&existing_id) = self.prefix_index.get(&block_hash) {
                let matches_len = self
                    .blocks
                    .get(&existing_id)
                    .is_some_and(|b| b.token_count == token_chunk.len());
                if matches_len {
                    if let Some(blk) = self.blocks.get_mut(&existing_id) {
                        blk.ref_count += 1;
                    }
                    agent_block_ids.push(existing_id);
                    block_hashes.push(block_hash);
                    reused_blocks += 1;
                    reused_tokens += token_chunk.len();
                    self.total_prefill_tokens_reused += token_chunk.len();
                    parent_hash = block_hash;
                    token_offset += token_chunk.len();
                    continue;
                }
            }

            let kv_start = token_offset * self.kv_dim;
            let kv_end = (token_offset + token_chunk.len()) * self.kv_dim;
            let blk = QuantizedKvBlock::from_f32(
                block_hash,
                self.block_size,
                self.kv_dim,
                token_chunk.len(),
                &kv_vectors[kv_start..kv_end],
            );
            let block_id = self.next_block_id;
            self.next_block_id += 1;
            self.blocks.insert(block_id, blk);
            self.prefix_index.insert(block_hash, block_id);

            agent_block_ids.push(block_id);
            block_hashes.push(block_hash);
            allocated_blocks += 1;
            newly_computed_tokens += token_chunk.len();

            parent_hash = block_hash;
            token_offset += token_chunk.len();
        }

        self.agent_chains
            .insert(agent_id.to_string(), agent_block_ids);

        let total_tokens = tokens.len();
        let reuse_ratio = if total_tokens == 0 {
            0.0
        } else {
            reused_tokens as f32 / total_tokens as f32
        };

        RadixAttachResult {
            agent_id: agent_id.to_string(),
            total_tokens,
            reused_tokens,
            newly_computed_tokens,
            reused_blocks,
            allocated_blocks,
            reuse_ratio,
            block_hashes,
        }
    }

    /// Copy-on-write update for a specific logical block owned by `agent_id`.
    ///
    /// If the block is shared (`ref_count > 1`), decrements the shared block's
    /// refcount and allocates a private block for `agent_id` so sibling agents
    /// remain completely isolated.
    pub fn cow_update_block(
        &mut self,
        agent_id: &str,
        block_idx: usize,
        new_kv_values: &[f32],
    ) -> bool {
        let Some(old_id) = self
            .agent_chains
            .get(agent_id)
            .and_then(|chain| chain.get(block_idx).copied())
        else {
            return false;
        };

        let Some((old_hash, token_count, ref_count)) = self
            .blocks
            .get(&old_id)
            .map(|b| (b.block_hash, b.token_count, b.ref_count))
        else {
            return false;
        };

        assert_eq!(
            new_kv_values.len(),
            token_count * self.kv_dim,
            "CoW update length {} != token_count * kv_dim ({})",
            new_kv_values.len(),
            token_count * self.kv_dim
        );

        if ref_count <= 1 {
            // Unshared private block: update in place, then evict its stale
            // content-addressed prefix_index entry so a future agent attaching
            // the original token prefix cannot reuse the mutated KV payload.
            let (q, scale) = quantize_f32_to_q8(new_kv_values);
            if let Some(blk) = self.blocks.get_mut(&old_id) {
                blk.data_q8 = q;
                blk.scale = scale;
            }
            if self.prefix_index.get(&old_hash).copied() == Some(old_id) {
                self.prefix_index.remove(&old_hash);
            }
            return true;
        }

        // Shared block: decrement old refcount and allocate an isolated private copy.
        if let Some(old_blk) = self.blocks.get_mut(&old_id) {
            old_blk.ref_count -= 1;
        }
        let new_blk = QuantizedKvBlock::from_f32(
            old_hash,
            self.block_size,
            self.kv_dim,
            token_count,
            new_kv_values,
        );
        let new_id = self.next_block_id;
        self.next_block_id += 1;
        self.blocks.insert(new_id, new_blk);
        if let Some(chain) = self.agent_chains.get_mut(agent_id) {
            chain[block_idx] = new_id;
        }
        true
    }

    /// Reconstruct and dequantize an agent's full KV sequence in `f32`.
    pub fn get_agent_kv(&self, agent_id: &str) -> Option<Vec<f32>> {
        let chain = self.agent_chains.get(agent_id)?;
        let mut out = Vec::new();
        for block_id in chain {
            let blk = self.blocks.get(block_id)?;
            out.extend_from_slice(&blk.to_f32());
        }
        Some(out)
    }

    /// Detach an agent and reclaim any physical blocks whose refcount reaches `0`.
    pub fn detach_agent(&mut self, agent_id: &str) -> bool {
        let Some(chain) = self.agent_chains.remove(agent_id) else {
            return false;
        };
        for block_id in chain {
            let mut should_remove = None;
            if let Some(blk) = self.blocks.get_mut(&block_id) {
                blk.ref_count = blk.ref_count.saturating_sub(1);
                if blk.ref_count == 0 {
                    should_remove = Some(blk.block_hash);
                }
            }
            if let Some(hash) = should_remove {
                self.blocks.remove(&block_id);
                if self.prefix_index.get(&hash).copied() == Some(block_id) {
                    self.prefix_index.remove(&hash);
                }
            }
        }
        true
    }

    /// Current refcount of a radix block hash in the prefix index.
    pub fn block_refcount(&self, block_hash: &[u8; 32]) -> usize {
        self.prefix_index
            .get(block_hash)
            .and_then(|id| self.blocks.get(id))
            .map_or(0, |b| b.ref_count)
    }

    /// Aggregate statistics across all active agents and shared prefix blocks.
    pub fn stats(&self) -> RadixKvStats {
        let unique_blocks = self.blocks.len();
        let logical_blocks_across_agents: usize =
            self.agent_chains.values().map(|c| c.len()).sum();
        let physical_kv_bytes: usize = self.blocks.values().map(|b| b.payload_bytes()).sum();

        let total_logical_tokens: usize = self
            .agent_chains
            .values()
            .flat_map(|c| c.iter())
            .filter_map(|id| self.blocks.get(id))
            .map(|b| b.token_count)
            .sum();
        let naive_f16_kv_bytes = total_logical_tokens * self.kv_dim * 2;
        let ram_reduction_ratio = if physical_kv_bytes == 0 {
            1.0
        } else {
            naive_f16_kv_bytes as f32 / physical_kv_bytes as f32
        };

        RadixKvStats {
            unique_blocks,
            logical_blocks_across_agents,
            prefill_tokens_reused: self.total_prefill_tokens_reused,
            physical_kv_bytes,
            naive_f16_kv_bytes,
            ram_reduction_ratio,
        }
    }
}

// ============================================================================
// 4. Self-Speculative + .handbook/EGM Fast-Forward Decoder
// ============================================================================

/// Outcome of a single [`SpeculativeLobeDecoder::decode_step`] call.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpeculativeStepResult {
    pub tokens: Vec<u32>,
    pub spine_reads_used: usize,
    pub tokens_emitted: usize,
    pub fast_forward_tokens: usize,
    pub speculative_accepted_tokens: usize,
    pub used_fast_forward: bool,
}

/// Deterministic `.handbook`/EGM fast-forward + rank-4 self-speculative decoder.
#[derive(Debug, Clone)]
pub struct SpeculativeLobeDecoder {
    handbook_table: HashMap<Vec<u32>, Vec<u32>>,
    max_trigger_len: usize,
    draft_lobe: LobeAdapter,
    /// Row-major `[out_dim, vocab_size]` readout head for the draft `.lobe`.
    lm_head: Vec<f32>,
    vocab_size: usize,
    total_spine_reads: usize,
    total_tokens_emitted: usize,
    total_fast_forward_tokens: usize,
    total_speculative_accepted_tokens: usize,
}

impl SpeculativeLobeDecoder {
    /// Construct a [`SpeculativeLobeDecoder`] around a tiny rank-4 draft [`LobeAdapter`]
    /// and readout projection `lm_head` (`draft_lobe.out_dim * vocab_size`).
    pub fn new(draft_lobe: LobeAdapter, lm_head: Vec<f32>, vocab_size: usize) -> Self {
        assert_eq!(
            draft_lobe.rank, 4,
            "SpeculativeLobeDecoder requires a rank-4 draft .lobe (got {})",
            draft_lobe.rank
        );
        assert!(vocab_size > 0, "vocab_size must be > 0");
        assert_eq!(
            lm_head.len(),
            draft_lobe.out_dim * vocab_size,
            "lm_head length {} != out_dim * vocab_size ({})",
            lm_head.len(),
            draft_lobe.out_dim * vocab_size
        );
        Self {
            handbook_table: HashMap::new(),
            max_trigger_len: 0,
            draft_lobe,
            lm_head,
            vocab_size,
            total_spine_reads: 0,
            total_tokens_emitted: 0,
            total_fast_forward_tokens: 0,
            total_speculative_accepted_tokens: 0,
        }
    }

    /// Build a deterministically initialized rank-4 draft decoder ready for calibration or `.handbook` spans.
    pub fn with_dims(in_dim: usize, out_dim: usize, vocab_size: usize) -> Self {
        let mut a = vec![0.0_f32; in_dim * 4];
        for i in 0..in_dim {
            let axis = i % 4;
            let sign = if (i / 4) % 2 == 0 { 1.0_f32 } else { -1.0_f32 };
            a[i * 4 + axis] = sign;
            a[i * 4 + ((axis + 1) % 4)] += 0.15 * (((i as f32) * 1.37).sin());
        }
        let mut b = vec![0.0_f32; 4 * out_dim];
        for r in 0..4 {
            for j in 0..out_dim {
                if j % 4 == r {
                    b[r * out_dim + j] = 0.25;
                } else {
                    b[r * out_dim + j] = 0.05 * (((r * 13 + j * 7) as f32).cos());
                }
            }
        }
        let draft_lobe = LobeAdapter::new("draft_rank4", in_dim, out_dim, 4, a, b, 1.0, None);
        let mut lm_head = vec![0.0_f32; out_dim * vocab_size];
        for j in 0..out_dim {
            for v in 0..vocab_size {
                lm_head[j * vocab_size + v] = 0.05 * (((j * 11 + v * 5) as f32).sin());
            }
        }
        Self::new(draft_lobe, lm_head, vocab_size)
    }

    /// Register a deterministic `.handbook`/EGM fast-forward trigger suffix -> exact span.
    pub fn register_handbook_span(&mut self, trigger_suffix: Vec<u32>, span: Vec<u32>) {
        if trigger_suffix.is_empty() || span.is_empty() {
            return;
        }
        if trigger_suffix.len() > self.max_trigger_len {
            self.max_trigger_len = trigger_suffix.len();
        }
        self.handbook_table.insert(trigger_suffix, span);
    }

    /// Encode trailing context tokens into a bounded feature vector of length `in_dim`.
    fn encode_context(&self, context: &[u32]) -> Vec<f32> {
        let mut x = vec![0.0_f32; self.draft_lobe.in_dim];
        if context.is_empty() || self.draft_lobe.in_dim == 0 {
            return x;
        }
        let last = context[context.len() - 1] as usize;
        let idx = last % self.draft_lobe.in_dim;
        x[idx] += 1.0;
        if context.len() >= 2 && self.draft_lobe.in_dim > 1 {
            let prev = context[context.len() - 2] as usize;
            let idx2 = (prev * 7 + 3) % self.draft_lobe.in_dim;
            x[idx2] += 0.25;
        }
        x
    }

    /// Predict the next token using the tiny rank-4 draft `.lobe` + `lm_head`.
    pub fn draft_next_token(&self, context: &[u32]) -> u32 {
        let x = self.encode_context(context);
        let h = self.draft_lobe.apply_single(&x);
        let mut best_tok = 0_u32;
        let mut best_logit = f32::NEG_INFINITY;
        for v in 0..self.vocab_size {
            let mut logit = 0.0_f32;
            for (j, &hj) in h.iter().enumerate() {
                logit += hj * self.lm_head[j * self.vocab_size + v];
            }
            if logit > best_logit {
                best_logit = logit;
                best_tok = v as u32;
            }
        }
        best_tok
    }

    /// Train the tiny rank-4 draft `.lobe` (`b` + `lm_head`) on `(context, target_token)` pairs.
    pub fn calibrate_draft(&mut self, samples: &[(&[u32], u32)], epochs: usize, lr: f32) {
        let out_dim = self.draft_lobe.out_dim;
        for _ in 0..epochs {
            for &(ctx, target) in samples {
                let target_idx = (target as usize) % self.vocab_size;
                let x = self.encode_context(ctx);
                // Compute latent z = x @ A
                let mut z = [0.0_f32; 4];
                for (i, &xi) in x.iter().enumerate() {
                    if xi == 0.0 {
                        continue;
                    }
                    let a_row = &self.draft_lobe.a[i * 4..(i + 1) * 4];
                    for r in 0..4 {
                        z[r] += xi * a_row[r];
                    }
                }
                let h = self.draft_lobe.apply_single(&x);
                let mut logits = vec![0.0_f32; self.vocab_size];
                let mut max_l = f32::NEG_INFINITY;
                for v in 0..self.vocab_size {
                    let mut l = 0.0_f32;
                    for (j, &hj) in h.iter().enumerate() {
                        l += hj * self.lm_head[j * self.vocab_size + v];
                    }
                    logits[v] = l;
                    if l > max_l {
                        max_l = l;
                    }
                }
                let mut sum_exp = 0.0_f32;
                for l in &mut logits {
                    *l = (*l - max_l).exp();
                    sum_exp += *l;
                }
                let inv_sum = 1.0 / sum_exp.max(1.0e-12);
                for l in &mut logits {
                    *l *= inv_sum;
                }
                logits[target_idx] -= 1.0;

                // Backprop gradient into `lm_head` and `draft_lobe.b`.
                let mut grad_h = vec![0.0_f32; out_dim];
                for j in 0..out_dim {
                    let hj = h[j];
                    let mut gh = 0.0_f32;
                    for v in 0..self.vocab_size {
                        let g = logits[v];
                        let w_idx = j * self.vocab_size + v;
                        gh += g * self.lm_head[w_idx];
                        self.lm_head[w_idx] -= lr * hj * g;
                    }
                    grad_h[j] = gh;
                }
                for r in 0..4 {
                    let zr = z[r] * self.draft_lobe.scale;
                    if zr == 0.0 {
                        continue;
                    }
                    for j in 0..out_dim {
                        self.draft_lobe.b[r * out_dim + j] -= lr * zr * grad_h[j];
                    }
                }
            }
        }
    }

    /// Execute one decode step:
    /// 1. Check `.handbook`/EGM fast-forward table (0 Spine reads on match).
    /// 2. Otherwise draft `draft_k` tokens with the rank-4 draft `.lobe`, then verify
    ///    all `draft_k + 1` positions in ONE batched Spine pass (lossless exact match).
    pub fn decode_step(
        &mut self,
        context: &[u32],
        draft_k: usize,
        target_oracle: &dyn Fn(&[u32]) -> u32,
    ) -> SpeculativeStepResult {
        // 1. Deterministic `.handbook`/EGM fast-forward check (longest matching suffix first).
        let max_len = self.max_trigger_len.min(context.len());
        for len in (1..=max_len).rev() {
            let suffix = &context[context.len() - len..];
            if let Some(span) = self.handbook_table.get(suffix) {
                let count = span.len();
                self.total_tokens_emitted += count;
                self.total_fast_forward_tokens += count;
                return SpeculativeStepResult {
                    tokens: span.clone(),
                    spine_reads_used: 0,
                    tokens_emitted: count,
                    fast_forward_tokens: count,
                    speculative_accepted_tokens: 0,
                    used_fast_forward: true,
                };
            }
        }

        // 2. Draft `draft_k` speculative tokens using the tiny rank-4 `.lobe`.
        let mut draft_tokens = Vec::with_capacity(draft_k);
        let mut sim_ctx = context.to_vec();
        for _ in 0..draft_k {
            let tok = self.draft_next_token(&sim_ctx);
            draft_tokens.push(tok);
            sim_ctx.push(tok);
        }

        // 3. Single batched Spine verification pass across all `draft_k + 1` positions.
        let mut oracle_predictions = Vec::with_capacity(draft_k + 1);
        let mut verify_ctx = context.to_vec();
        for i in 0..=draft_k {
            oracle_predictions.push(target_oracle(&verify_ctx));
            if i < draft_k {
                verify_ctx.push(draft_tokens[i]);
            }
        }

        // Lossless exact acceptance: keep matching prefix tokens + 1 corrected/bonus token.
        let mut emitted = Vec::with_capacity(draft_k + 1);
        let mut accepted = 0_usize;
        let mut rejected = false;
        for i in 0..draft_k {
            let expected = oracle_predictions[i];
            if draft_tokens[i] == expected {
                emitted.push(draft_tokens[i]);
                accepted += 1;
            } else {
                emitted.push(expected);
                rejected = true;
                break;
            }
        }
        if !rejected {
            emitted.push(oracle_predictions[draft_k]);
        }

        let count = emitted.len();
        self.total_spine_reads += 1;
        self.total_tokens_emitted += count;
        self.total_speculative_accepted_tokens += accepted;

        SpeculativeStepResult {
            tokens: emitted,
            spine_reads_used: 1,
            tokens_emitted: count,
            fast_forward_tokens: 0,
            speculative_accepted_tokens: accepted,
            used_fast_forward: false,
        }
    }

    pub fn total_spine_reads(&self) -> usize {
        self.total_spine_reads
    }

    pub fn total_tokens_emitted(&self) -> usize {
        self.total_tokens_emitted
    }

    pub fn total_fast_forward_tokens(&self) -> usize {
        self.total_fast_forward_tokens
    }

    pub fn total_speculative_accepted_tokens(&self) -> usize {
        self.total_speculative_accepted_tokens
    }

    /// Average tokens emitted per Spine weight read across the session.
    pub fn tokens_per_spine_read(&self) -> f32 {
        if self.total_spine_reads == 0 {
            self.total_tokens_emitted as f32
        } else {
            self.total_tokens_emitted as f32 / self.total_spine_reads as f32
        }
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn deterministic_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        (0..len)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let unit = ((state >> 33) as f32) / (u32::MAX as f32) * 2.0 - 1.0;
                unit * scale
            })
            .collect()
    }

    #[test]
    fn test_heterogeneous_8_agent_sgmv_matches_naive_with_one_spine_read() {
        let in_dim = 64;
        let out_dim = 64;
        let w_spine = deterministic_vec(in_dim * out_dim, 101, 0.25);
        let mut engine = MultiAgentSgmvEngine::new(in_dim, out_dim, w_spine);

        // Register 6 distinct .lobe adapters (some with 16 KB / out_dim EGM settling biases).
        for k in 0..6_usize {
            let rank = 4 + (k % 3) * 2;
            let a = deterministic_vec(in_dim * rank, 1000 + k as u64, 0.3);
            let b = deterministic_vec(rank * out_dim, 2000 + k as u64, 0.3);
            let egm_bias = if k % 2 == 0 {
                Some(deterministic_vec(out_dim, 3000 + k as u64, 0.05))
            } else {
                None
            };
            engine.register_lobe(LobeAdapter::new(
                format!("lobe_{k}"),
                in_dim,
                out_dim,
                rank,
                a,
                b,
                0.5,
                egm_bias,
            ));
        }

        // Build N=8 heterogeneous agents with different active .lobe subsets and weights.
        let mut slots = Vec::with_capacity(8);
        for n in 0..8_usize {
            let active = vec![(n % 6, 0.7), ((n + 2) % 6, 0.3)];
            slots.push(AgentBatchSlot {
                agent_id: format!("agent_{n}"),
                hidden_x: deterministic_vec(in_dim, 500 + n as u64, 1.0),
                active_lobes: active,
            });
        }

        let (sgmv_outputs, stats) = engine.step_batch_sgmv(&slots);
        let naive_outputs = engine.step_naive_reference(&slots);

        assert_eq!(stats.batch_size, 8);
        assert_eq!(stats.spine_weight_reads, 1);
        assert_eq!(stats.total_active_lobes, 16);
        assert!((stats.estimated_bandwidth_speedup - 8.0).abs() < 1e-6);
        assert_eq!(stats.spine_ram_bytes, in_dim * out_dim * 4);
        assert!(stats.lobe_ram_bytes > 0);

        let mut max_abs_diff = 0.0_f32;
        for (a, b) in sgmv_outputs.iter().zip(naive_outputs.iter()) {
            assert_eq!(a.len(), b.len());
            for (&va, &vb) in a.iter().zip(b.iter()) {
                max_abs_diff = max_abs_diff.max((va - vb).abs());
            }
        }
        assert!(
            max_abs_diff < 1e-4,
            "SGMV diverged from naive reference: max_abs_diff={max_abs_diff}"
        );
    }

    #[test]
    fn test_orthogonal_lobe_stack_k4_enforces_near_zero_cross_cosine() {
        let in_dim = 64;
        let out_dim = 48;
        let rank = 4;

        // Intentionally construct correlated lobes (sharing a strong base direction)
        // to stress-test Modified Gram-Schmidt orthogonalization.
        let shared_dir = deterministic_vec(in_dim, 777, 1.0);
        let mut lobes = Vec::new();
        for k in 0..4_usize {
            let mut a = deterministic_vec(in_dim * rank, 900 + k as u64, 0.4);
            for i in 0..in_dim {
                for r in 0..rank {
                    a[i * rank + r] += 0.8 * shared_dir[i];
                }
            }
            let b = deterministic_vec(rank * out_dim, 1200 + k as u64, 0.3);
            let egm = Some(deterministic_vec(out_dim, 1500 + k as u64, 0.02));
            lobes.push(LobeAdapter::new(
                format!("ortho_lobe_{k}"),
                in_dim,
                out_dim,
                rank,
                a,
                b,
                0.75,
                egm,
            ));
        }

        let refs: Vec<(&LobeAdapter, f32)> = lobes
            .iter()
            .enumerate()
            .map(|(k, l)| (l, 0.25 * (k + 1) as f32))
            .collect();
        let stack = pack_orthogonal_lobe_stack(&refs);

        assert_eq!(stack.total_rank, 16);
        let max_cos = stack.max_cross_cosine();
        assert!(
            max_cos < 1e-4,
            "max_cross_cosine {max_cos} exceeded 1e-4 threshold"
        );

        let x = deterministic_vec(in_dim, 4242, 1.0);
        let y = stack.apply_packed(&x);
        assert_eq!(y.len(), out_dim);
        assert!(y.iter().all(|v| v.is_finite()));
        assert!(y.iter().any(|&v| v.abs() > 1e-4));
    }

    #[test]
    fn test_radix_kv_cache_8_agents_prefix_sharing_cow_and_q8_error() {
        let block_size = 16;
        let kv_dim = 64;
        let mut cache = RadixKvCache::new(block_size, kv_dim);

        let shared_prefix: Vec<u32> = (100..164).collect(); // 64 tokens = 4 blocks
        let shared_kv = deterministic_vec(shared_prefix.len() * kv_dim, 31415, 1.0);

        let mut agent_original_kvs = Vec::with_capacity(8);
        let mut results = Vec::with_capacity(8);

        for n in 0..8_usize {
            let mut tokens = shared_prefix.clone();
            let suffix: Vec<u32> = (0..16).map(|i| 10_000 + (n as u32) * 100 + i).collect();
            tokens.extend_from_slice(&suffix);

            let suffix_kv = deterministic_vec(suffix.len() * kv_dim, 40_000 + n as u64, 1.0);
            let mut full_kv = shared_kv.clone();
            full_kv.extend_from_slice(&suffix_kv);

            let res = cache.attach_agent_prefix(&format!("agent_{n}"), &tokens, &full_kv);
            results.push(res);
            agent_original_kvs.push(full_kv);
        }

        // Agents 1..7 reuse all 64 prefix tokens out of 80 (80% >= 75% prefill reuse).
        assert_eq!(results[0].reused_tokens, 0);
        assert_eq!(results[0].allocated_blocks, 5);
        for res in &results[1..] {
            assert_eq!(res.reused_tokens, 64);
            assert_eq!(res.newly_computed_tokens, 16);
            assert!(
                res.reuse_ratio >= 0.75,
                "expected >= 75% prefill reuse, got {}",
                res.reuse_ratio
            );
        }

        let stats = cache.stats();
        assert_eq!(stats.unique_blocks, 4 + 8); // 4 shared prefix + 8 unique suffixes
        assert_eq!(stats.logical_blocks_across_agents, 8 * 5);
        assert_eq!(stats.prefill_tokens_reused, 7 * 64);
        assert!(
            stats.ram_reduction_ratio > 5.0,
            "expected ram_reduction_ratio > 5.0, got {}",
            stats.ram_reduction_ratio
        );

        // Verify Q8 round-trip error < 0.02 across all 8 agents before mutation.
        for (n, expected_kv) in agent_original_kvs.iter().enumerate() {
            let recovered = cache
                .get_agent_kv(&format!("agent_{n}"))
                .expect("agent should exist");
            assert_eq!(recovered.len(), expected_kv.len());
            let max_err = recovered
                .iter()
                .zip(expected_kv.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(max_err < 0.02, "Q8 round-trip error {max_err} >= 0.02");
        }

        // Verify CoW isolation: mutating agent_1's shared prefix block 0 leaves agent_0 untouched.
        let prefix_hash_0 = results[0].block_hashes[0];
        assert_eq!(cache.block_refcount(&prefix_hash_0), 8);
        let mutated_block_kv = vec![0.42_f32; block_size * kv_dim];
        assert!(cache.cow_update_block("agent_1", 0, &mutated_block_kv));
        assert_eq!(cache.block_refcount(&prefix_hash_0), 7);

        let agent0_kv = cache.get_agent_kv("agent_0").unwrap();
        let agent1_kv = cache.get_agent_kv("agent_1").unwrap();
        let diff_block0: f32 = agent0_kv[..block_size * kv_dim]
            .iter()
            .zip(agent1_kv[..block_size * kv_dim].iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(diff_block0 > 0.5, "CoW mutation did not isolate agent_1");

        let agent0_err_block0: f32 = agent0_kv[..block_size * kv_dim]
            .iter()
            .zip(agent_original_kvs[0][..block_size * kv_dim].iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            agent0_err_block0 < 0.02,
            "agent_0 prefix corrupted after CoW update on agent_1: {agent0_err_block0}"
        );
    }

    #[test]
    fn test_handbook_fast_forward_emits_exact_span_with_zero_spine_reads() {
        let mut decoder = SpeculativeLobeDecoder::with_dims(16, 16, 32);
        let trigger = vec![10, 20, 30];
        let pinned_span = vec![41, 42, 43, 44, 45];
        decoder.register_handbook_span(trigger.clone(), pinned_span.clone());

        let context = vec![1, 2, 10, 20, 30];
        let oracle = |_ctx: &[u32]| -> u32 {
            panic!("target_oracle must not be called when .handbook fast-forward hits");
        };

        let res = decoder.decode_step(&context, 4, &oracle);
        assert!(res.used_fast_forward);
        assert_eq!(res.spine_reads_used, 0);
        assert_eq!(res.tokens, pinned_span);
        assert_eq!(res.tokens_emitted, 5);
        assert_eq!(res.fast_forward_tokens, 5);
        assert_eq!(res.speculative_accepted_tokens, 0);
        assert_eq!(decoder.total_spine_reads(), 0);
        assert_eq!(decoder.total_fast_forward_tokens(), 5);
    }

    #[test]
    fn test_self_speculative_draft_verify_matches_oracle_with_2x_plus_speedup() {
        let vocab_size = 8_usize;
        let mut decoder = SpeculativeLobeDecoder::with_dims(8, 8, vocab_size);

        // Deterministic cyclic target oracle: next_token = (last_token + 1) % vocab_size.
        let target_oracle = |ctx: &[u32]| -> u32 {
            let last = ctx.last().copied().unwrap_or(0);
            (last + 1) % (vocab_size as u32)
        };

        // Calibrate the tiny rank-4 draft .lobe on the transition distribution.
        let training_contexts: Vec<Vec<u32>> = (0..vocab_size as u32)
            .map(|t| vec![(t + vocab_size as u32 - 1) % vocab_size as u32, t])
            .collect();
        let samples: Vec<(&[u32], u32)> = training_contexts
            .iter()
            .map(|ctx| (ctx.as_slice(), target_oracle(ctx)))
            .collect();
        decoder.calibrate_draft(&samples, 120, 0.25);

        let mut context = vec![0_u32];
        let mut oracle_seq = vec![0_u32];
        for _ in 0..8 {
            let res = decoder.decode_step(&context, 4, &target_oracle);
            assert!(!res.used_fast_forward);
            assert_eq!(res.spine_reads_used, 1);
            assert_eq!(res.tokens_emitted, res.tokens.len());

            for &tok in &res.tokens {
                let expected = target_oracle(&oracle_seq);
                assert_eq!(tok, expected, "speculative decode diverged from oracle");
                oracle_seq.push(expected);
                context.push(tok);
            }
        }

        let speedup = decoder.tokens_per_spine_read();
        assert!(
            speedup >= 2.0,
            "expected >= 2.0x tokens-per-Spine-read, got {speedup:.2}x"
        );
    }

    #[test]
    fn test_speculative_rejection_is_still_lossless_against_oracle() {
        // Untrained/mismatched rank-4 draft .lobe must still produce exact oracle tokens.
        let mut decoder = SpeculativeLobeDecoder::with_dims(8, 8, 16);
        let target_oracle = |ctx: &[u32]| -> u32 {
            let sum: u32 = ctx.iter().copied().sum();
            (sum * 5 + 7) % 16
        };

        let mut context = vec![3_u32, 9, 2];
        let mut expected_context = context.clone();
        for _ in 0..6 {
            let res = decoder.decode_step(&context, 4, &target_oracle);
            assert_eq!(res.spine_reads_used, 1);
            assert!(!res.tokens.is_empty());
            for &tok in &res.tokens {
                let exact = target_oracle(&expected_context);
                assert_eq!(tok, exact);
                expected_context.push(exact);
                context.push(tok);
            }
        }
    }

    #[test]
    fn test_radix_kv_detach_garbage_collects_unreferenced_blocks() {
        let mut cache = RadixKvCache::new(4, 8);
        let tokens = vec![1, 2, 3, 4, 5, 6, 7, 8];
        let kv = deterministic_vec(tokens.len() * 8, 99, 0.5);

        let r1 = cache.attach_agent_prefix("a1", &tokens, &kv);
        let r2 = cache.attach_agent_prefix("a2", &tokens, &kv);
        assert_eq!(r2.reused_blocks, 2);
        assert_eq!(cache.block_refcount(&r1.block_hashes[0]), 2);

        assert!(cache.detach_agent("a1"));
        assert_eq!(cache.block_refcount(&r1.block_hashes[0]), 1);
        assert_eq!(cache.stats().unique_blocks, 2);

        assert!(cache.detach_agent("a2"));
        assert_eq!(cache.block_refcount(&r1.block_hashes[0]), 0);
        assert_eq!(cache.stats().unique_blocks, 0);
        assert_eq!(cache.stats().physical_kv_bytes, 0);
    }
}
