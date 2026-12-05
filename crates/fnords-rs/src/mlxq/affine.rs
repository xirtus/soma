//! MLX "affine" quantization, bit-for-bit with `mx.quantize` / `mx.dequantize` on the CPU backend.
//!
//! Per group of `group_size` weights along the last axis:
//! the edge with the larger magnitude is made exactly representable (MLX's choice, so a zero
//! offset stays zero), codes are `round_half_even((w - bias) / scale)` clipped to `[0, 2^bits-1]`,
//! and scales/biases are stored in the weight's dtype. Codes are packed as one little-endian
//! bitstream per row into `u32` words, which is what MLX produces for every bit width
//! (2/4/8 as whole words, 3/5/6 as byte groups that happen to line up the same way).

use rayon::prelude::*;

pub const BITS: [u32; 6] = [2, 3, 4, 5, 6, 8];

#[inline]
fn rne(x: f32) -> f32 {
    x.round_ties_even()
}

/// Group parameters exactly as MLX computes them, in f32 (before the cast to the weight dtype).
#[inline]
pub fn group_params(g: &[f32], bits: u32) -> (f32, f32) {
    let n_bins = ((1u32 << bits) - 1) as f32;
    let (mut mn, mut mx) = (f32::INFINITY, f32::NEG_INFINITY);
    for &v in g {
        mn = mn.min(v);
        mx = mx.max(v);
    }
    let mask = mn.abs() > mx.abs();
    let mut scale = ((mx - mn) / n_bins).max(1e-7);
    if !mask {
        scale = -scale;
    }
    let edge = if mask { mn } else { mx };
    let q0 = rne(edge / scale);
    let scale = if q0 != 0.0 { edge / q0 } else { scale };
    let bias = if q0 == 0.0 { 0.0 } else { edge };
    (scale, bias)
}

/// Quantize a row-major `[rows, cols]` matrix. Returns (packed codes `[rows, cols*bits/32]`,
/// scales `[rows, cols/gs]`, biases `[rows, cols/gs]`) with scales and biases still in f32;
/// the caller rounds them to the storage dtype via `round_param`.
pub fn quantize(w: &[f32], cols: usize, bits: u32, gs: usize) -> (Vec<u32>, Vec<f32>, Vec<f32>) {
    assert!(BITS.contains(&bits), "unsupported bits {bits}");
    assert!(cols % gs == 0 && (cols * bits as usize) % 32 == 0);
    let rows = w.len() / cols;
    let words = cols * bits as usize / 32;
    let groups = cols / gs;
    let n_bins = ((1u32 << bits) - 1) as f32;
    let mut packed = vec![0u32; rows * words];
    let mut scales = vec![0f32; rows * groups];
    let mut biases = vec![0f32; rows * groups];
    packed
        .par_chunks_mut(words)
        .zip(scales.par_chunks_mut(groups))
        .zip(biases.par_chunks_mut(groups))
        .enumerate()
        .for_each(|(r, ((pk, sc), bi))| {
            let row = &w[r * cols..(r + 1) * cols];
            let mut bitpos = 0usize;
            for g in 0..groups {
                let grp = &row[g * gs..(g + 1) * gs];
                let (s, b) = group_params(grp, bits);
                sc[g] = s;
                bi[g] = b;
                for &v in grp {
                    let q = rne((v - b) / s).clamp(0.0, n_bins) as u64;
                    let (wi, off) = (bitpos / 32, bitpos % 32);
                    let x = q << off;
                    pk[wi] |= x as u32;
                    if off + bits as usize > 32 {
                        pk[wi + 1] |= (x >> 32) as u32;
                    }
                    bitpos += bits as usize;
                }
            }
        });
    (packed, scales, biases)
}

/// Unpack the codes of one row.
pub fn unpack_row(pk: &[u32], cols: usize, bits: u32, out: &mut [u32]) {
    let mask = (1u64 << bits) - 1;
    for (i, o) in out.iter_mut().enumerate().take(cols) {
        let bp = i * bits as usize;
        let (wi, off) = (bp / 32, bp % 32);
        let mut x = (pk[wi] as u64) >> off;
        if off + bits as usize > 32 {
            x |= (pk[wi + 1] as u64) << (32 - off);
        }
        *o = (x & mask) as u32;
    }
}

/// `scale * q + bias` per element. `scales`/`biases` are the stored (dtype-rounded) values and
/// `round` rounds to the output dtype: MLX rounds the product before adding the bias.
pub fn dequantize(
    pk: &[u32],
    scales: &[f32],
    biases: &[f32],
    cols: usize,
    bits: u32,
    gs: usize,
    round: fn(f32) -> f32,
) -> Vec<f32> {
    let words = cols * bits as usize / 32;
    let rows = pk.len() / words;
    let groups = cols / gs;
    let mut out = vec![0f32; rows * cols];
    out.par_chunks_mut(cols).enumerate().for_each(|(r, o)| {
        let mut q = vec![0u32; cols];
        unpack_row(&pk[r * words..(r + 1) * words], cols, bits, &mut q);
        for (i, v) in o.iter_mut().enumerate() {
            let g = r * groups + i / gs;
            *v = round(round(scales[g] * q[i] as f32) + biases[g]);
        }
    });
    out
}

/// Stored bits per weight for (bits, group_size): codes plus a 16-bit scale and bias per group.
pub fn cost(bits: u32, gs: usize) -> f64 {
    bits as f64 + 32.0 / gs as f64
}
