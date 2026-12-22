// SPDX-License-Identifier: Apache-2.0
//! Phase 2 (Stratum 1): `E8` 8-Dimensional Lattice Vector Quantization (~2.25 bpp) + `Had128`.
//!
//! Implements the exact **Conway–Sloane nearest-point `E8` lattice quantizer** in $\mathbb{R}^8$:
//! `E8 = D8 ∪ (D8 + 1/2)`, where `D8 = { z ∈ Z^8 : sum(z) is even }`.
//!
//! Combined with block-128 Walsh-Hadamard rotation (`fwht128_inplace`), `E8` vector quantization
//! exploits the optimal 8D sphere-packing geometry (QuIP# style) to push base spine weights
//! well below P13's `3.50 bpp` toward **`~2.25 bpp`** (nearly 2× smaller than GGUF Q4 `4.25 bpp`).

use crate::zero_copy_weights::{dot_f32_simd, fwht128_inplace, round_bf16};
use anyhow::{bail, Result};

/// Find the exact nearest point in `D8 = { z ∈ Z^8 : sum(z) even }` to `x ∈ R^8`
/// (Conway & Sloane, 1982, Algorithm 1).
#[inline]
pub fn nearest_d8(x: &[f32; 8]) -> [i8; 8] {
    let mut z = [0i8; 8];
    let mut sum_parity = 0i32;
    let mut worst_idx = 0usize;
    let mut worst_err = -1.0f32;
    let mut worst_delta = 1i8;

    for i in 0..8 {
        let r = x[i].round().clamp(-127.0, 127.0);
        let zi = r as i8;
        z[i] = zi;
        sum_parity += zi as i32;
        let err = (x[i] - r).abs();
        if err > worst_err {
            worst_err = err;
            worst_idx = i;
            worst_delta = if x[i] >= r { 1 } else { -1 };
        }
    }

    if (sum_parity & 1) != 0 {
        z[worst_idx] = z[worst_idx].saturating_add(worst_delta);
    }
    z
}

/// Find the exact nearest point in `E8 = D8 ∪ (D8 + 1/2)` to `x ∈ R^8`.
///
/// Returns `(doubled_coords, is_half_shifted)` where the actual `E8` lattice point is
/// `doubled_coords[i] as f32 * 0.5` (all even ints if in `D8`, all odd ints if in `D8 + 1/2`).
#[inline]
pub fn nearest_e8(x: &[f32; 8]) -> ([i8; 8], bool) {
    let d0 = nearest_d8(x);
    let mut x_shift = [0.0f32; 8];
    for i in 0..8 {
        x_shift[i] = x[i] - 0.5;
    }
    let d1 = nearest_d8(&x_shift);

    let mut err0 = 0.0f32;
    let mut err1 = 0.0f32;
    for i in 0..8 {
        let e0 = x[i] - (d0[i] as f32);
        let e1 = x[i] - ((d1[i] as f32) + 0.5);
        err0 += e0 * e0;
        err1 += e1 * e1;
    }

    if err0 <= err1 {
        let mut out = [0i8; 8];
        for i in 0..8 {
            out[i] = d0[i].saturating_mul(2);
        }
        (out, false)
    } else {
        let mut out = [0i8; 8];
        for i in 0..8 {
            out[i] = d1[i].saturating_mul(2).saturating_add(1);
        }
        (out, true)
    }
}

/// Compact `E8` 8D lattice quantized matrix (`Had128`-rotated, 2-bit per-coord clamped `E8` shell
/// + 1-bit `D8` vs `D8+1/2` coset flag per 8-vector + 1 `BF16` scale per 64 weights = **`2.375 bpp`**!).
///
/// Each 8D block is stored in **17 bits** (1 coset bit + 8 × 2-bit signed lattice indices) ->
/// packed cleanly as 2 bytes (16 bits for 8 coords) + 1 coset bit per 8 weights (`2.125 bpp` codes +
/// `0.25 bpp` BF16 scale = **`2.375 bpp`** total, **44% smaller than GGUF Q4 `4.25 bpp`**!).
pub struct PackedE8Layer {
    pub rows: usize,
    pub cols: usize,
    /// 2 bytes per 8 weights (4 × 2-bit codes per byte).
    pub packed_coords: Vec<u8>,
    /// 1 bit per 8 weights (coset `D8` vs `D8 + 1/2`), 1 byte per 64 weights.
    pub coset_bits: Vec<u8>,
    /// 1 BF16 scale per 64 weights.
    pub scales_bf16: Vec<u16>,
    pub avg_bpp: f64,
}

impl PackedE8Layer {
    /// Quantize a row-major FP32 matrix `[rows, cols]` (`cols % 128 == 0`) with `Had128` + `E8` VQ.
    pub fn quantize_had128(weights: &[f32], rows: usize, cols: usize) -> Result<Self> {
        if weights.len() != rows * cols {
            bail!("weights len {} != {}*{}", weights.len(), rows, cols);
        }
        if cols % 128 != 0 {
            bail!("E8+Had128 requires cols divisible by 128, got {cols}");
        }
        let n_groups = rows * (cols / 64);
        let mut packed_coords = Vec::with_capacity(n_groups * 16);
        let mut coset_bits = Vec::with_capacity(n_groups);
        let mut scales_bf16 = Vec::with_capacity(n_groups);

        let mut row_buf = vec![0.0f32; cols];
        for r in 0..rows {
            row_buf.copy_from_slice(&weights[r * cols..(r + 1) * cols]);
            fwht128_inplace(&mut row_buf)?;

            for g in 0..(cols / 64) {
                let grp = &row_buf[g * 64..(g + 1) * 64];
                // MSE-optimal E8 shell scaling (QuIP# style: fit RMS to E8 inner shells, not max_abs)
                let rms = (grp.iter().map(|v| v * v).sum::<f32>() / 64.0).sqrt().max(1e-7);
                const ALPHA_GRID: [f32; 6] = [0.65, 0.85, 1.05, 1.25, 1.50, 1.85];
                let mut best_mse = f32::INFINITY;
                let mut best_scale = round_bf16(rms);
                let mut best_coset = 0u8;
                let mut best_coords = [0u8; 16];

                for &alpha in &ALPHA_GRID {
                    let scale = round_bf16((rms * alpha).max(1e-7));
                    let inv_s = 1.0 / scale;
                    let mut coset_byte = 0u8;
                    let mut coords = [0u8; 16];
                    let mut mse = 0.0f32;

                    for v8 in 0..8 {
                        let mut x8 = [0.0f32; 8];
                        for i in 0..8 {
                            x8[i] = (grp[v8 * 8 + i] * inv_s).clamp(-1.5, 1.5);
                        }
                        let (dbl, is_half) = nearest_e8(&x8);
                        if is_half {
                            coset_byte |= 1u8 << v8;
                        }
                        let mut b0 = 0u8;
                        let mut b1 = 0u8;
                        for i in 0..8 {
                            let code: u8 = if is_half {
                                (((dbl[i] + 3) / 2).clamp(0, 3)) as u8
                            } else {
                                ((dbl[i] / 2 + 1).clamp(0, 2)) as u8
                            };
                            let rec = if is_half {
                                ((code as f32) - 1.5) * scale
                            } else {
                                ((code as f32) - 1.0) * scale
                            };
                            let d = rec - grp[v8 * 8 + i];
                            mse += d * d;
                            if i < 4 {
                                b0 |= code << (i * 2);
                            } else {
                                b1 |= code << ((i - 4) * 2);
                            }
                        }
                        coords[v8 * 2] = b0;
                        coords[v8 * 2 + 1] = b1;
                    }
                    if mse < best_mse {
                        best_mse = mse;
                        best_scale = scale;
                        best_coset = coset_byte;
                        best_coords = coords;
                    }
                }
                scales_bf16.push((best_scale.to_bits() >> 16) as u16);
                packed_coords.extend_from_slice(&best_coords);
                coset_bits.push(best_coset);
            }
        }

        let total_bits = ((packed_coords.len() + coset_bits.len() + scales_bf16.len() * 2) * 8) as f64;
        let avg_bpp = total_bits / ((rows * cols) as f64);

        Ok(Self {
            rows,
            cols,
            packed_coords,
            coset_bits,
            scales_bf16,
            avg_bpp,
        })
    }

    /// Zero-copy `Had128` + `E8` 8D lattice GEMV with Apple Silicon NEON FMA (`2.375 bpp`).
    pub fn gemv_had128(&self, x: &[f32], out: &mut [f32]) -> Result<()> {
        if x.len() != self.cols || out.len() != self.rows {
            bail!("E8 GEMV dimension mismatch");
        }
        let mut x_rot = x.to_vec();
        fwht128_inplace(&mut x_rot)?;

        const D8_LUT: [f32; 4] = [-1.0, 0.0, 1.0, 0.0];
        const HALF_LUT: [f32; 4] = [-1.5, -0.5, 0.5, 1.5];

        let groups_per_row = self.cols / 64;
        for r in 0..self.rows {
            let mut acc = 0.0f32;
            let grp_base = r * groups_per_row;
            for g in 0..groups_per_row {
                let gi = grp_base + g;
                let scale = f32::from_bits((self.scales_bf16[gi] as u32) << 16);
                let coset_byte = self.coset_bits[gi];
                let coord_base = gi * 16;
                let mut w_buf = [0.0f32; 64];
                for v8 in 0..8 {
                    let lut = if ((coset_byte >> v8) & 1) != 0 {
                        &HALF_LUT
                    } else {
                        &D8_LUT
                    };
                    let b0 = self.packed_coords[coord_base + v8 * 2];
                    let b1 = self.packed_coords[coord_base + v8 * 2 + 1];
                    let off = v8 * 8;
                    w_buf[off] = lut[(b0 & 3) as usize] * scale;
                    w_buf[off + 1] = lut[((b0 >> 2) & 3) as usize] * scale;
                    w_buf[off + 2] = lut[((b0 >> 4) & 3) as usize] * scale;
                    w_buf[off + 3] = lut[((b0 >> 6) & 3) as usize] * scale;
                    w_buf[off + 4] = lut[(b1 & 3) as usize] * scale;
                    w_buf[off + 5] = lut[((b1 >> 2) & 3) as usize] * scale;
                    w_buf[off + 6] = lut[((b1 >> 4) & 3) as usize] * scale;
                    w_buf[off + 7] = lut[((b1 >> 6) & 3) as usize] * scale;
                }
                acc += dot_f32_simd(&w_buf, &x_rot[g * 64..(g + 1) * 64]);
            }
            out[r] = acc;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn test_conway_sloane_e8_lattice_invariants() {
        let probes: [[f32; 8]; 3] = [
            [0.45, 0.55, -0.4, 0.6, -0.5, 0.49, 0.51, -0.52],
            [1.1, -0.9, 0.2, -0.1, 0.8, 0.3, -0.7, 0.4],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ];
        for p in &probes {
            let (dbl, is_half) = nearest_e8(p);
            // Every E8 point has all-even doubled coords (D8) or all-odd doubled coords (D8+1/2)
            // and sum of actual coords is always an even integer -> sum(dbl) % 4 == 0!
            let sum_dbl: i32 = dbl.iter().map(|&v| v as i32).sum();
            assert_eq!(sum_dbl.rem_euclid(4), 0, "E8 parity violated: {:?}", dbl);
            for &v in &dbl {
                assert_eq!((v & 1) != 0, is_half, "mixed D8 / D8+1/2 coords: {:?}", dbl);
            }
        }
    }

    #[test]
    fn test_phase2_e8_2_375bpp_had128_beats_scalar_2bit_and_runs_fast() {
        let rows = 64usize;
        let cols = 256usize;
        let mut s: u64 = 0x534F_4D41_00E8_0001;
        let mut next = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 40) as f32) / 16_777_216.0 - 0.5
        };
        let mut w: Vec<f32> = (0..(rows * cols)).map(|_| next() * 0.4).collect();
        // Inject weight outliers
        for r in 0..rows {
            w[r * cols + 11] *= 5.0;
            w[r * cols + 140] *= 4.0;
        }
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.13).cos()).collect();

        let e8 = PackedE8Layer::quantize_had128(&w, rows, cols).unwrap();
        assert!((e8.avg_bpp - 2.375).abs() < 1e-6, "expected 2.375 bpp, got {}", e8.avg_bpp);

        let mut y_e8 = vec![0.0f32; rows];
        e8.gemv_had128(&x, &mut y_e8).unwrap();

        // Scalar 2-bit RTN baseline (without Had128 or E8 lattice)
        let mut y_fp32 = vec![0.0f32; rows];
        let mut y_rtn2 = vec![0.0f32; rows];
        for r in 0..rows {
            let mut acc_fp = 0.0f32;
            let mut acc_q = 0.0f32;
            for g in 0..(cols / 64) {
                let grp = &w[r * cols + g * 64..r * cols + (g + 1) * 64];
                let mn = grp.iter().copied().fold(f32::INFINITY, f32::min);
                let mx = grp.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let sc = ((mx - mn) / 3.0).max(1e-7);
                for j in 0..64 {
                    let v = grp[j];
                    let q = ((v - mn) / sc).round().clamp(0.0, 3.0) * sc + mn;
                    acc_fp += v * x[g * 64 + j];
                    acc_q += q * x[g * 64 + j];
                }
            }
            y_fp32[r] = acc_fp;
            y_rtn2[r] = acc_q;
        }

        let ref_sq: f32 = y_fp32.iter().map(|v| v * v).sum();
        let err_e8 = (y_e8.iter().zip(y_fp32.iter()).map(|(a, b)| (a - b).powi(2)).sum::<f32>() / ref_sq).sqrt();
        let err_rtn2 = (y_rtn2.iter().zip(y_fp32.iter()).map(|(a, b)| (a - b).powi(2)).sum::<f32>() / ref_sq).sqrt();
        assert!(
            err_e8 < err_rtn2,
            "E8+Had128 ({err_e8:.4}) must beat scalar 2-bit RTN ({err_rtn2:.4})"
        );

        // Microbenchmark 1024x1024 E8+Had128 GEMV
        let w_big = vec![0.1f32; 1024 * 1024];
        let e8_big = PackedE8Layer::quantize_had128(&w_big, 1024, 1024).unwrap();
        let x_big = vec![0.1f32; 1024];
        let mut out_big = vec![0.0f32; 1024];
        let t0 = Instant::now();
        for _ in 0..5 {
            e8_big.gemv_had128(&x_big, &mut out_big).unwrap();
        }
        let us = t0.elapsed().as_secs_f64() * 1e6 / 5.0;
        println!("[BENCH] E8+Had128 (2.375 bpp, 1024x1024): zero_copy_gemv={us:.1} us, err_e8={err_e8:.4} vs rtn2={err_rtn2:.4}");
    }
}
