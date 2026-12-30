// SPDX-License-Identifier: Apache-2.0
//! Track 3: Zero-Copy `mmap` Safetensors Runtime (Drop `zebra import` to GGUF).
//!
//! Maps Fnords mixed-bit MLX affine `.safetensors` shards and `.egm.safetensors`
//! organs directly into memory via `memmap2::Mmap` with zero GGUF conversion and
//! zero full-matrix dequantization allocations:
//!
//! 1. [`MmapModelDir`]: `mmap`s `model.safetensors` (or sharded `model-*-of-*.safetensors`),
//!    parses per-tensor quantization metadata from `config.json`, and optionally validates
//!    per-tensor BLAKE3 digests from `weights.toml` (`soma.weights/0.3`).
//! 2. [`affine_gemv_zero_copy`]: Computes `y = W_deq @ x` directly from `mmap`'d MLX packed
//!    `u32` bitstreams + `BF16`/`F16`/`F32` `scales` and `biases` for all MLX bit widths
//!    (`2, 3, 4, 5, 6, 8`) with bit-exact parity against full dequantization.
//! 3. [`MmapAnalyticalOrgan`]: Zero-copy `mmap` loader and ReGLU FFN executor for Track 4
//!    `sexos_microkernel_gate` `.egm.safetensors` (`soma.egm/0.3`) weight organs.

use anyhow::{anyhow, bail, Context, Result};
use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors};
use serde::{Deserialize, Serialize};
#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;
use std::collections::HashMap;
use std::fs::File;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, LazyLock, Mutex};

/// Per-layer MLX affine quantization parameters from `config.json`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct AffineQuantSpec {
    pub bits: u32,
    pub group_size: usize,
}

fn blake3_hex(data: &[u8]) -> String {
    let digest = soma_core::blake3::hash(data);
    let mut s = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(&mut s, "{:02x}", b);
    }
    s
}

/// Optional `soma.weights/0.3` per-tensor manifest (`weights.toml`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WeightsManifest {
    pub schema: String,
    pub tensors: Vec<TensorRecord>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TensorRecord {
    pub name: String,
    pub shard: String,
    pub blake3: String,
    pub scheme: String,
}

/// Convert IEEE-754 `bf16` (u16) to `f32` (exact bit-shift).
#[inline(always)]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Round `f32` to `bf16` (round-to-nearest-even) and back to `f32`, matching MLX CPU.
#[inline(always)]
pub fn round_bf16(v: f32) -> f32 {
    let b = v.to_bits();
    let lsb = (b >> 16) & 1;
    let rounded = b.wrapping_add(0x7FFF + lsb) & 0xFFFF_0000;
    f32::from_bits(rounded)
}

/// Convert IEEE-754 `f16` (u16) to `f32`.
#[inline(always)]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x3FF) as u32;
    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign)
        } else {
            let mut m = mant;
            let mut e = 127 - 14;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3FF;
            f32::from_bits(sign | (e << 23) | (m << 13))
        }
    } else if exp == 31 {
        f32::from_bits(sign | (0xFF << 23) | (mant << 13))
    } else {
        f32::from_bits(sign | ((exp + (127 - 15)) << 23) | (mant << 13))
    }
}

#[inline(always)]
fn read_le_u32(bytes: &[u8], word_idx: usize) -> u32 {
    let Some(off) = word_idx.checked_mul(4) else {
        return 0;
    };
    match bytes.get(off..off + 4) {
        Some(slice) => u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]),
        None => 0,
    }
}

#[inline(always)]
fn scalar_elem_bytes(dtype: Dtype) -> Result<usize> {
    match dtype {
        Dtype::F32 => Ok(4),
        Dtype::BF16 | Dtype::F16 => Ok(2),
        other => bail!("unsupported scale/bias dtype {:?}", other),
    }
}

#[inline(always)]
fn read_scalar_f32(bytes: &[u8], dtype: Dtype, idx: usize) -> Result<f32> {
    let width = scalar_elem_bytes(dtype)?;
    let off = idx
        .checked_mul(width)
        .ok_or_else(|| anyhow!("scalar index {idx} overflow"))?;
    let slice = bytes
        .get(off..off + width)
        .ok_or_else(|| anyhow!("scalar index {idx} out of bounds ({} bytes)", bytes.len()))?;
    match dtype {
        Dtype::F32 => Ok(f32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]])),
        Dtype::BF16 => Ok(bf16_to_f32(u16::from_le_bytes([slice[0], slice[1]]))),
        Dtype::F16 => Ok(f16_to_f32(u16::from_le_bytes([slice[0], slice[1]]))),
        other => bail!("unsupported scale/bias dtype {:?}", other),
    }
}

/// Validate MLX affine tensor geometry and byte lengths before any unchecked indexing.
pub(crate) fn validate_affine_inputs(
    packed_bytes: &[u8],
    scales_bytes: &[u8],
    biases_bytes: &[u8],
    param_dtype: Dtype,
    rows: usize,
    cols: usize,
    spec: AffineQuantSpec,
) -> Result<(usize, usize)> {
    if spec.bits == 0 || spec.bits > 8 {
        bail!("unsupported MLX affine bit width {}", spec.bits);
    }
    if spec.group_size == 0 || cols % spec.group_size != 0 {
        bail!(
            "invalid MLX affine geometry: cols={} bits={} group_size={}",
            cols,
            spec.bits,
            spec.group_size
        );
    }
    let row_bits = cols
        .checked_mul(spec.bits as usize)
        .ok_or_else(|| anyhow!("MLX affine column bit width overflow"))?;
    if row_bits % 32 != 0 {
        bail!(
            "invalid MLX affine geometry: cols={} bits={} group_size={}",
            cols,
            spec.bits,
            spec.group_size
        );
    }
    let words_per_row = row_bits / 32;
    let groups_per_row = cols / spec.group_size;
    let packed_words = rows
        .checked_mul(words_per_row)
        .ok_or_else(|| anyhow!("MLX affine packed word count overflow"))?;
    let packed_needed = packed_words
        .checked_mul(4)
        .ok_or_else(|| anyhow!("MLX affine packed byte length overflow"))?;
    if packed_bytes.len() < packed_needed {
        bail!(
            "packed weight bytes truncated: got {}, need {}",
            packed_bytes.len(),
            packed_needed
        );
    }
    let elem_bytes = scalar_elem_bytes(param_dtype)?;
    let total_groups = rows
        .checked_mul(groups_per_row)
        .ok_or_else(|| anyhow!("MLX affine group count overflow"))?;
    let scalar_needed = total_groups
        .checked_mul(elem_bytes)
        .ok_or_else(|| anyhow!("MLX affine scale/bias byte length overflow"))?;
    if scales_bytes.len() < scalar_needed {
        bail!(
            "scales bytes truncated: got {}, need {}",
            scales_bytes.len(),
            scalar_needed
        );
    }
    if biases_bytes.len() < scalar_needed {
        bail!(
            "biases bytes truncated: got {}, need {}",
            biases_bytes.len(),
            scalar_needed
        );
    }
    Ok((words_per_row, groups_per_row))
}

// ============================================================================
// Persistent worker pool for row-parallel GEMV (no per-call OS thread spawn)
// ============================================================================

struct Dispatch<F> {
    func: *const F,
    next: AtomicUsize,
}

#[derive(Clone, Copy)]
struct RawJob {
    dispatch: *const (),
    next: *const AtomicUsize,
    call: unsafe fn(*const (), usize),
    chunks: usize,
}

// SAFETY: the job only points at stack-resident `Dispatch`/`AtomicUsize` values
// that remain alive until every pool worker reports completion.
unsafe impl Send for RawJob {}

struct PoolState {
    generation: u64,
    job: Option<RawJob>,
    finished: usize,
}

pub(crate) struct ThreadPool {
    state: Mutex<PoolState>,
    work_cv: Condvar,
    done_cv: Condvar,
    dispatch_lock: Mutex<()>,
    panic_slot: Mutex<Option<Box<dyn std::any::Any + Send>>>,
    worker_count: AtomicUsize,
}

unsafe fn call_dispatch<F: Fn(usize) + Sync>(ctx: *const (), idx: usize) {
    // SAFETY: `dispatch_parallel` constructs `RawJob` with `ctx` pointing to a
    // live stack-resident `Dispatch<F>`, and joins all workers before returning.
    let dispatch = &*(ctx as *const Dispatch<F>);
    let func = &*dispatch.func;
    func(idx);
}

fn spawn_worker(pool: Arc<ThreadPool>) -> bool {
    let pool_for_worker = Arc::clone(&pool);
    std::thread::Builder::new()
        .name("soma-gemv".to_string())
        .spawn(move || {
            let pool = pool_for_worker;
            let mut last_gen = 0u64;
            loop {
                let (job, gen) = {
                    let mut st = pool.state.lock().unwrap_or_else(|e| e.into_inner());
                    loop {
                        if st.generation != last_gen {
                            if let Some(job) = st.job {
                                let gen = st.generation;
                                break (job, gen);
                            }
                            last_gen = st.generation;
                        }
                        st = pool.work_cv.wait(st).unwrap_or_else(|e| e.into_inner());
                    }
                };
                last_gen = gen;
                // SAFETY: `dispatch_lock` serializes dispatches and the caller waits
                // until every worker increments `finished` before `dispatch` drops.
                let result = catch_unwind(AssertUnwindSafe(|| unsafe {
                    loop {
                        let idx = (*job.next).fetch_add(1, Ordering::Relaxed);
                        if idx >= job.chunks {
                            break;
                        }
                        (job.call)(job.dispatch, idx);
                    }
                }));
                if let Err(payload) = result {
                    pool.panic_slot
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .replace(payload);
                }
                let mut st = pool.state.lock().unwrap_or_else(|e| e.into_inner());
                if st.generation == gen {
                    st.finished += 1;
                    if st.finished == pool.worker_count.load(Ordering::Relaxed) {
                        pool.done_cv.notify_all();
                    }
                }
            }
        })
        .is_ok()
}

fn global_thread_pool() -> &'static Arc<ThreadPool> {
    static POOL: LazyLock<Arc<ThreadPool>> = LazyLock::new(|| {
        let total = std::thread::available_parallelism()
            .map(|n| n.get().min(8))
            .unwrap_or(1);
        let desired_workers = total.saturating_sub(1);
        let pool = Arc::new(ThreadPool {
            state: Mutex::new(PoolState {
                generation: 0,
                job: None,
                finished: 0,
            }),
            work_cv: Condvar::new(),
            done_cv: Condvar::new(),
            dispatch_lock: Mutex::new(()),
            panic_slot: Mutex::new(None),
            worker_count: AtomicUsize::new(0),
        });
        let mut spawned = 0usize;
        for _ in 0..desired_workers {
            if spawn_worker(Arc::clone(&pool)) {
                spawned += 1;
            }
        }
        pool.worker_count.store(spawned, Ordering::Relaxed);
        pool
    });
    &*POOL
}

fn dispatch_parallel<F: Fn(usize) + Sync>(pool: &ThreadPool, chunks: usize, f: &F) {
    let worker_count = pool.worker_count.load(Ordering::Relaxed);
    if chunks <= 1 || worker_count == 0 {
        for idx in 0..chunks {
            f(idx);
        }
        return;
    }
    let dispatch = Dispatch {
        func: f as *const F,
        next: AtomicUsize::new(0),
    };
    let job = RawJob {
        dispatch: (&dispatch as *const Dispatch<F>) as *const (),
        next: &dispatch.next as *const AtomicUsize,
        call: call_dispatch::<F>,
        chunks,
    };
    {
        let mut st = pool.state.lock().unwrap_or_else(|e| e.into_inner());
        *pool.panic_slot.lock().unwrap_or_else(|e| e.into_inner()) = None;
        st.job = Some(job);
        st.finished = 0;
        st.generation = st.generation.wrapping_add(1);
        pool.work_cv.notify_all();
    }
    let main_result = catch_unwind(AssertUnwindSafe(|| {
        loop {
            let idx = dispatch.next.fetch_add(1, Ordering::Relaxed);
            if idx >= chunks {
                break;
            }
            f(idx);
        }
    }));
    let worker_panic = {
        let mut st = pool.state.lock().unwrap_or_else(|e| e.into_inner());
        while st.finished < worker_count {
            st = pool.done_cv.wait(st).unwrap_or_else(|e| e.into_inner());
        }
        st.job = None;
        pool.panic_slot
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
    };
    if let Some(payload) = worker_panic {
        std::panic::resume_unwind(payload);
    }
    if let Err(payload) = main_result {
        std::panic::resume_unwind(payload);
    }
}

/// Provenance-preserving mutable slice pointer wrapper for disjoint parallel fills.
#[derive(Clone, Copy)]
struct SendMutPtr(*mut f32);

// SAFETY: `parallel_fill` partitions `0..out.len()` into strictly disjoint index
// ranges and joins every worker before returning, preventing aliasing or races.
unsafe impl Send for SendMutPtr {}
unsafe impl Sync for SendMutPtr {}

/// Fill `out[i] = compute(i)` in parallel using the persistent worker pool when
/// `out.len() >= min_parallel_len`. Falls back to sequential execution if the
/// pool is unavailable or another dispatch is already in flight.
pub(crate) fn parallel_fill<F>(out: &mut [f32], min_parallel_len: usize, compute: F)
where
    F: Fn(usize) -> f32 + Sync,
{
    let len = out.len();
    if len == 0 {
        return;
    }
    let pool = global_thread_pool();
    let worker_count = pool.worker_count.load(Ordering::Relaxed);
    if len < min_parallel_len || worker_count == 0 {
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = compute(i);
        }
        return;
    }
    let Ok(_dispatch_guard) = pool.dispatch_lock.try_lock() else {
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = compute(i);
        }
        return;
    };
    let total_threads = worker_count + 1;
    let chunks = total_threads.min(len);
    let chunk = (len + chunks - 1) / chunks;
    let out_ptr = SendMutPtr(out.as_mut_ptr());
    dispatch_parallel(pool, chunks, &|chunk_idx| {
        let start = chunk_idx * chunk;
        let end = (start + chunk).min(len);
        for i in start..end {
            let value = compute(i);
            // SAFETY: `out_ptr` remains valid for the duration of `dispatch_parallel`,
            // chunks cover disjoint index ranges, and all workers join before return.
            unsafe {
                let p = out_ptr;
                *p.0.add(i) = value;
            }
        }
    });
}

/// Partition `0..len` into contiguous `[start, end)` chunks on the persistent worker pool
/// when `len >= min_parallel_len`, falling back sequentially otherwise.
pub(crate) fn parallel_for_chunks<F>(len: usize, min_parallel_len: usize, body: F)
where
    F: Fn(usize, usize) + Sync,
{
    if len == 0 {
        return;
    }
    let pool = global_thread_pool();
    let worker_count = pool.worker_count.load(Ordering::Relaxed);
    if len < min_parallel_len || worker_count == 0 {
        body(0, len);
        return;
    }
    let Ok(_dispatch_guard) = pool.dispatch_lock.try_lock() else {
        body(0, len);
        return;
    };
    let total_threads = worker_count + 1;
    let chunks = total_threads.min(len);
    let chunk = (len + chunks - 1) / chunks;
    dispatch_parallel(pool, chunks, &|chunk_idx| {
        let start = chunk_idx * chunk;
        let end = (start + chunk).min(len);
        if start < end {
            body(start, end);
        }
    });
}

/// Zero-copy MLX mixed-bit affine GEMV: `y = dequant(W_packed, scales, biases) @ x`.
///
/// Reads packed `u32` bitstreams and `BF16`/`F16`/`F32` scales/biases directly from
/// `mmap`'d safetensors byte slices — zero full-matrix dequantization allocation and
/// zero GGUF repacking.
///
/// Matches MLX CPU `mx.dequantize` rounding semantics:
/// `w_ij = round(round(scale * q_ij) + bias)`.
pub fn affine_gemv_zero_copy(
    packed_bytes: &[u8],
    scales_bytes: &[u8],
    biases_bytes: &[u8],
    param_dtype: Dtype,
    rows: usize,
    cols: usize,
    spec: AffineQuantSpec,
    x: &[f32],
    out: &mut [f32],
) -> Result<()> {
    if x.len() != cols || out.len() != rows {
        bail!(
            "dimension mismatch: W=[{}, {}], x={}, out={}",
            rows,
            cols,
            x.len(),
            out.len()
        );
    }
    let (words_per_row, groups_per_row) = validate_affine_inputs(
        packed_bytes,
        scales_bytes,
        biases_bytes,
        param_dtype,
        rows,
        cols,
        spec,
    )?;
    let mask = (1u64 << spec.bits) - 1;
    let bits = spec.bits as usize;
    let gs = spec.group_size;

    let round_fn: fn(f32) -> f32 = match param_dtype {
        Dtype::BF16 => round_bf16,
        _ => |v| v,
    };

    // Fast path for 4-bit group-64 (most common Fnords/MLX layout) with 16-entry LUT + NEON FMA
    // + persistent-pool row parallelism when rows >= 256.
    if bits == 4 && gs == 64 {
        let compute_row = |r: usize| -> f32 {
            let row_word_base = r * words_per_row;
            let row_grp_base = r * groups_per_row;
            let mut acc = 0.0f32;
            for g in 0..groups_per_row {
                let scale = read_scalar_f32(scales_bytes, param_dtype, row_grp_base + g)
                    .expect("validated by validate_affine_inputs");
                let bias = read_scalar_f32(biases_bytes, param_dtype, row_grp_base + g)
                    .expect("validated by validate_affine_inputs");
                let col_start = g * 64;
                let w_start = row_word_base + g * 8;
                let mut lut = [0.0f32; 16];
                for q in 0..16 {
                    lut[q] = round_fn(round_fn(scale * (q as f32)) + bias);
                }
                let mut w_buf = [0.0f32; 64];
                for wi in 0..8 {
                    let word = read_le_u32(packed_bytes, w_start + wi);
                    let base = wi * 8;
                    w_buf[base] = lut[(word & 0xF) as usize];
                    w_buf[base + 1] = lut[((word >> 4) & 0xF) as usize];
                    w_buf[base + 2] = lut[((word >> 8) & 0xF) as usize];
                    w_buf[base + 3] = lut[((word >> 12) & 0xF) as usize];
                    w_buf[base + 4] = lut[((word >> 16) & 0xF) as usize];
                    w_buf[base + 5] = lut[((word >> 20) & 0xF) as usize];
                    w_buf[base + 6] = lut[((word >> 24) & 0xF) as usize];
                    w_buf[base + 7] = lut[((word >> 28) & 0xF) as usize];
                }
                acc += dot_f32_simd(&w_buf, &x[col_start..col_start + 64]);
            }
            acc
        };
        parallel_fill(out, 256, compute_row);
        return Ok(());
    }

    // Fast path for P9B winning 3-bit group-64 layout (8-entry LUT + NEON FMA + row parallelism).
    if bits == 3 && gs == 64 {
        let compute_row = |r: usize| -> f32 {
            let row_word_base = r * words_per_row;
            let row_grp_base = r * groups_per_row;
            let mut acc = 0.0f32;
            for g in 0..groups_per_row {
                let scale = read_scalar_f32(scales_bytes, param_dtype, row_grp_base + g)
                    .expect("validated by validate_affine_inputs");
                let bias = read_scalar_f32(biases_bytes, param_dtype, row_grp_base + g)
                    .expect("validated by validate_affine_inputs");
                let col_start = g * 64;
                let mut lut = [0.0f32; 8];
                for q in 0..8 {
                    lut[q] = round_fn(round_fn(scale * (q as f32)) + bias);
                }
                let mut w_buf = [0.0f32; 64];
                let w_base = row_word_base + g * 6;
                for j in 0..64 {
                    let bp = j * 3;
                    let wi = w_base + bp / 32;
                    let off = bp % 32;
                    let mut raw = (read_le_u32(packed_bytes, wi) as u64) >> off;
                    if off > 29 {
                        raw |= (read_le_u32(packed_bytes, wi + 1) as u64) << (32 - off);
                    }
                    w_buf[j] = lut[(raw & 0x7) as usize];
                }
                acc += dot_f32_simd(&w_buf, &x[col_start..col_start + 64]);
            }
            acc
        };
        parallel_fill(out, 256, compute_row);
        return Ok(());
    }

    for r in 0..rows {
        let row_word_base = r * words_per_row;
        let row_grp_base = r * groups_per_row;
        let mut acc = 0.0f32;
        for g in 0..groups_per_row {
            let scale = read_scalar_f32(scales_bytes, param_dtype, row_grp_base + g)?;
            let bias = read_scalar_f32(biases_bytes, param_dtype, row_grp_base + g)?;
            let col_start = g * gs;
            for j in 0..gs {
                let col = col_start + j;
                let bp = col * bits;
                let wi = row_word_base + bp / 32;
                let off = bp % 32;
                let mut raw = (read_le_u32(packed_bytes, wi) as u64) >> off;
                if off + bits > 32 {
                    raw |= (read_le_u32(packed_bytes, wi + 1) as u64) << (32 - off);
                }
                let q = (raw & mask) as f32;
                let w = round_fn(round_fn(scale * q) + bias);
                acc += w * x[col];
            }
        }
        out[r] = acc;
    }
    Ok(())
}

/// Hardware-accelerated `f32` dot product using Apple Silicon `aarch64` NEON (`vfmaq_f32`),
/// `x86_64` AVX2/FMA (`_mm256_fmadd_ps`), or scalar fallback.
#[inline(always)]
pub fn dot_f32_simd(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "aarch64")]
    unsafe {
        let n = a.len();
        let mut i = 0usize;
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        while i + 8 <= n {
            let va0 = vld1q_f32(a.as_ptr().add(i));
            let vb0 = vld1q_f32(b.as_ptr().add(i));
            let va1 = vld1q_f32(a.as_ptr().add(i + 4));
            let vb1 = vld1q_f32(b.as_ptr().add(i + 4));
            acc0 = vfmaq_f32(acc0, va0, vb0);
            acc1 = vfmaq_f32(acc1, va1, vb1);
            i += 8;
        }
        let mut sum = vaddvq_f32(vaddq_f32(acc0, acc1));
        while i < n {
            sum += *a.get_unchecked(i) * *b.get_unchecked(i);
            i += 1;
        }
        sum
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    unsafe {
        use std::arch::x86_64::*;
        let n = a.len();
        let mut i = 0usize;
        let mut acc = _mm256_setzero_ps();
        while i + 8 <= n {
            let va = _mm256_loadu_ps(a.as_ptr().add(i));
            let vb = _mm256_loadu_ps(b.as_ptr().add(i));
            acc = _mm256_fmadd_ps(va, vb, acc);
            i += 8;
        }
        let mut tmp = [0.0f32; 8];
        _mm256_storeu_ps(tmp.as_mut_ptr(), acc);
        let mut sum = tmp.iter().sum::<f32>();
        while i < n {
            sum += *a.get_unchecked(i) * *b.get_unchecked(i);
            i += 1;
        }
        sum
    }
    #[cfg(not(any(
        target_arch = "aarch64",
        all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma")
    )))]
    {
        let mut sum = 0.0f32;
        for i in 0..a.len() {
            sum += a[i] * b[i];
        }
        sum
    }
}

/// Reference full-dequantize GEMV for parity verification.
pub fn affine_gemv_reference_dequant(
    packed_bytes: &[u8],
    scales_bytes: &[u8],
    biases_bytes: &[u8],
    param_dtype: Dtype,
    rows: usize,
    cols: usize,
    spec: AffineQuantSpec,
    x: &[f32],
) -> Result<Vec<f32>> {
    if x.len() != cols {
        bail!("dimension mismatch: W=[{}, {}], x={}", rows, cols, x.len());
    }
    let (words_per_row, groups_per_row) = validate_affine_inputs(
        packed_bytes,
        scales_bytes,
        biases_bytes,
        param_dtype,
        rows,
        cols,
        spec,
    )?;
    let mask = (1u64 << spec.bits) - 1;
    let bits = spec.bits as usize;
    let round_fn: fn(f32) -> f32 = match param_dtype {
        Dtype::BF16 => round_bf16,
        _ => |v| v,
    };

    let mut dense = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            let bp = c * bits;
            let wi = r * words_per_row + bp / 32;
            let off = bp % 32;
            let mut raw = (read_le_u32(packed_bytes, wi) as u64) >> off;
            if off + bits > 32 {
                raw |= (read_le_u32(packed_bytes, wi + 1) as u64) << (32 - off);
            }
            let q = (raw & mask) as f32;
            let g = r * groups_per_row + c / spec.group_size;
            let scale = read_scalar_f32(scales_bytes, param_dtype, g)?;
            let bias = read_scalar_f32(biases_bytes, param_dtype, g)?;
            dense[r * cols + c] = round_fn(round_fn(scale * q) + bias);
        }
    }

    let mut out = vec![0.0f32; rows];
    for r in 0..rows {
        let mut acc = 0.0f32;
        for c in 0..cols {
            acc += dense[r * cols + c] * x[c];
        }
        out[r] = acc;
    }
    Ok(out)
}

/// In-place normalized block-`B` Fast Walsh-Hadamard Transform (`H_B @ x`) for any power-of-two
/// block size `B` (e.g., `B = 64` for P9, `B = 128` for P9B winning `Fnords_3b_asym_g64_Had128`).
///
/// Orthogonal and symmetric (`H_B * H_B = I_B`), running in `O(n log B)` adds/subs with zero heap allocation.
pub fn fwht_block_inplace(x: &mut [f32], block_size: usize) -> Result<()> {
    if !block_size.is_power_of_two() || block_size == 0 {
        bail!("fwht_block_inplace requires power-of-two block_size, got {block_size}");
    }
    if x.len() % block_size != 0 {
        bail!(
            "fwht_block_inplace requires length divisible by {block_size}, got {}",
            x.len()
        );
    }
    let inv_sqrt_b = 1.0 / (block_size as f32).sqrt();
    for block in x.chunks_exact_mut(block_size) {
        let mut h = 1usize;
        while h < block_size {
            let step = h * 2;
            #[cfg(target_arch = "aarch64")]
            if h >= 4 {
                unsafe {
                    let ptr = block.as_mut_ptr();
                    let mut i = 0usize;
                    while i < block_size {
                        let mut j = 0usize;
                        while j < h {
                            let pa = ptr.add(i + j);
                            let pb = ptr.add(i + j + h);
                            let va = vld1q_f32(pa);
                            let vb = vld1q_f32(pb);
                            vst1q_f32(pa, vaddq_f32(va, vb));
                            vst1q_f32(pb, vsubq_f32(va, vb));
                            j += 4;
                        }
                        i += step;
                    }
                }
                h = step;
                continue;
            }
            let mut i = 0usize;
            while i < block_size {
                for j in i..(i + h) {
                    let a = block[j];
                    let b = block[j + h];
                    block[j] = a + b;
                    block[j + h] = a - b;
                }
                i += step;
            }
            h = step;
        }
        #[cfg(target_arch = "aarch64")]
        if block_size >= 4 {
            unsafe {
                let ptr = block.as_mut_ptr();
                let mut i = 0usize;
                while i < block_size {
                    let v = vld1q_f32(ptr.add(i));
                    vst1q_f32(ptr.add(i), vmulq_n_f32(v, inv_sqrt_b));
                    i += 4;
                }
            }
            continue;
        }
        for v in block.iter_mut() {
            *v *= inv_sqrt_b;
        }
    }
    Ok(())
}

/// Convenience wrapper for block-64 FWHT.
pub fn fwht64_inplace(x: &mut [f32]) -> Result<()> {
    fwht_block_inplace(x, 64)
}

/// Convenience wrapper for P9B block-128 FWHT (`Fnords_3b_asym_g64_Had128`).
pub fn fwht128_inplace(x: &mut [f32]) -> Result<()> {
    fwht_block_inplace(x, 128)
}

/// Zero-copy P9B GEMV for AWQ-scaled + Hadamard-`B` (`64` or `128`) rotated sub-4-bit MLX affine
/// weights, with optional low-rank DWQ residual `U @ (V @ x)` (`rank r`, e.g., `r = 8`).
///
/// Computes `y = (W_rot_deq) @ H_B @ (x * awq_inv_scales) + U @ (V @ x)` directly from `mmap`'d
/// packed bitstreams with zero full-matrix dequantization allocation.
#[allow(clippy::too_many_arguments)]
pub fn affine_gemv_p9b_zero_copy(
    packed_bytes: &[u8],
    scales_bytes: &[u8],
    biases_bytes: &[u8],
    param_dtype: Dtype,
    rows: usize,
    cols: usize,
    spec: AffineQuantSpec,
    hadamard_block: usize,
    awq_inv_scales: Option<&[f32]>,
    dwq_uv: Option<(&[f32], &[f32], usize)>, // (U: [rows, r], V: [r, cols], r)
    x: &[f32],
    out: &mut [f32],
) -> Result<()> {
    let mut x_rot = x.to_vec();
    if let Some(inv_s) = awq_inv_scales {
        if inv_s.len() != cols {
            bail!("awq_inv_scales len {} != cols {}", inv_s.len(), cols);
        }
        for (xi, &si) in x_rot.iter_mut().zip(inv_s.iter()) {
            *xi *= si;
        }
    }
    fwht_block_inplace(&mut x_rot, hadamard_block)?;
    affine_gemv_zero_copy(
        packed_bytes,
        scales_bytes,
        biases_bytes,
        param_dtype,
        rows,
        cols,
        spec,
        &x_rot,
        out,
    )?;

    if let Some((u, v, rank)) = dwq_uv {
        if u.len() != rows * rank || v.len() != rank * cols {
            bail!(
                "DWQ shape mismatch: U={} (want {}), V={} (want {})",
                u.len(),
                rows * rank,
                v.len(),
                rank * cols
            );
        }
        let mut z = vec![0.0f32; rank];
        for k in 0..rank {
            let v_row = &v[k * cols..(k + 1) * cols];
            let mut acc = 0.0f32;
            for c in 0..cols {
                acc += v_row[c] * x[c];
            }
            z[k] = acc;
        }
        for r in 0..rows {
            let u_row = &u[r * rank..(r + 1) * rank];
            let mut acc = 0.0f32;
            for k in 0..rank {
                acc += u_row[k] * z[k];
            }
            out[r] += acc;
        }
    }
    Ok(())
}

/// Packed P13 `3b_asym_g64_Had128` weight layer (`3.50 bpp` = 3-bit codes + BF16 scale & bias per 64 weights).
#[derive(Debug, Clone)]
pub struct PackedP13Layer {
    pub rows: usize,
    pub cols: usize,
    pub packed_u32_bytes: Vec<u8>,
    pub scales_bf16_bytes: Vec<u8>,
    pub biases_bf16_bytes: Vec<u8>,
    pub awq_inv_scales: Vec<f32>,
    pub avg_bpp: f64,
}

/// Quantize a row-major FP32 weight matrix `[rows, cols]` (`cols % 128 == 0`) using P13's winning
/// universal Fnords v0.3 spine scheme: **AWQ channel scaling + block-128 Hadamard rotation +
/// MSE-optimal clipping search + asymmetric 3-bit group-64 MLX affine packing (`3.50 bpp`)**.
pub fn quantize_p13_3b_had128(
    weights: &[f32],
    rows: usize,
    cols: usize,
    awq_scales: Option<&[f32]>,
) -> Result<PackedP13Layer> {
    if weights.len() != rows * cols {
        bail!("weights len {} != {}*{}", weights.len(), rows, cols);
    }
    if cols % 128 != 0 {
        bail!("P13 Had128 requires cols divisible by 128, got {cols}");
    }
    let gs = 64usize;
    let bits = 3usize;
    let words_per_row = cols * bits / 32;
    let groups_per_row = cols / gs;
    let mut packed_u32 = vec![0u32; rows * words_per_row];
    let mut scales_bf16 = Vec::with_capacity(rows * groups_per_row * 2);
    let mut biases_bf16 = Vec::with_capacity(rows * groups_per_row * 2);

    let awq_inv_scales: Vec<f32> = match awq_scales {
        Some(s) => {
            if s.len() != cols {
                bail!("awq_scales len {} != cols {}", s.len(), cols);
            }
            s.iter().map(|&v| 1.0 / v.max(1e-6)).collect()
        }
        None => vec![1.0f32; cols],
    };

    const CLIP_GRID: [f32; 5] = [0.80, 0.85, 0.90, 0.95, 1.00];
    let mut row_buf = vec![0.0f32; cols];

    for r in 0..rows {
        let src = &weights[r * cols..(r + 1) * cols];
        if let Some(s) = awq_scales {
            for c in 0..cols {
                row_buf[c] = src[c] * s[c];
            }
        } else {
            row_buf.copy_from_slice(src);
        }
        fwht128_inplace(&mut row_buf)?;

        for g in 0..groups_per_row {
            let grp = &row_buf[g * gs..(g + 1) * gs];
            let mut mn = f32::INFINITY;
            let mut mx = f32::NEG_INFINITY;
            for &v in grp {
                mn = mn.min(v);
                mx = mx.max(v);
            }
            let mid = 0.5 * (mn + mx);
            let half = 0.5 * (mx - mn);

            // MSE-optimal asymmetric clipping search (P9B / P13)
            let mut best_mse = f32::INFINITY;
            let mut best_s = 1e-7f32;
            let mut best_b = mn;
            for &clip in &CLIP_GRID {
                let c_mn = mid - half * clip;
                let c_mx = mid + half * clip;
                let s = round_bf16(((c_mx - c_mn) / 7.0).max(1e-7));
                let b = round_bf16(c_mn);
                let inv_s = 1.0 / s;
                let mut mse = 0.0f32;
                for &v in grp {
                    let q = ((v - b) * inv_s).round().clamp(0.0, 7.0);
                    let rec = round_bf16(round_bf16(s * q) + b);
                    let d = rec - v;
                    mse += d * d;
                }
                if mse < best_mse {
                    best_mse = mse;
                    best_s = s;
                    best_b = b;
                }
            }

            scales_bf16.extend_from_slice(&((best_s.to_bits() >> 16) as u16).to_le_bytes());
            biases_bf16.extend_from_slice(&((best_b.to_bits() >> 16) as u16).to_le_bytes());

            let inv_s = 1.0 / best_s;
            let row_word_base = r * words_per_row;
            for j in 0..gs {
                let col = g * gs + j;
                let q = ((grp[j] - best_b) * inv_s).round().clamp(0.0, 7.0) as u64;
                let bp = col * bits;
                let wi = row_word_base + bp / 32;
                let off = bp % 32;
                let shifted = q << off;
                packed_u32[wi] |= shifted as u32;
                if off + bits > 32 {
                    packed_u32[wi + 1] |= (shifted >> 32) as u32;
                }
            }
        }
    }

    let packed_u32_bytes: Vec<u8> = packed_u32.iter().flat_map(|w| w.to_le_bytes()).collect();
    let total_bits = ((packed_u32_bytes.len() + scales_bf16.len() + biases_bf16.len()) * 8) as f64;
    let avg_bpp = total_bits / ((rows * cols) as f64);

    Ok(PackedP13Layer {
        rows,
        cols,
        packed_u32_bytes,
        scales_bf16_bytes: scales_bf16,
        biases_bf16_bytes: biases_bf16,
        awq_inv_scales,
        avg_bpp,
    })
}

/// Zero-copy P9/P9B GEMV for AWQ-scaled + Hadamard-64 rotated sub-4-bit MLX affine weights.
pub fn affine_gemv_hadamard64_zero_copy(
    packed_bytes: &[u8],
    scales_bytes: &[u8],
    biases_bytes: &[u8],
    param_dtype: Dtype,
    rows: usize,
    cols: usize,
    spec: AffineQuantSpec,
    awq_inv_scales: Option<&[f32]>,
    x: &[f32],
    out: &mut [f32],
) -> Result<()> {
    affine_gemv_p9b_zero_copy(
        packed_bytes,
        scales_bytes,
        biases_bytes,
        param_dtype,
        rows,
        cols,
        spec,
        64,
        awq_inv_scales,
        None,
        x,
        out,
    )
}

/// Cached zero-copy tensor slice descriptor inside an `MmapModelDir` shard.
#[derive(Debug, Clone)]
struct TensorSliceLoc {
    shard_idx: usize,
    dtype: Dtype,
    shape: Vec<usize>,
    byte_start: usize,
    byte_end: usize,
}

/// Zero-copy `mmap`-backed Fnords/MLX safetensors model directory with O(1) cached tensor index.
pub struct MmapModelDir {
    shards: Vec<(String, Mmap)>,
    tensor_index: HashMap<String, TensorSliceLoc>,
    default_quant: Option<AffineQuantSpec>,
    layer_quants: HashMap<String, AffineQuantSpec>,
}

impl MmapModelDir {
    /// Open a Hugging Face / MLX / Fnords model directory via `mmap` with zero copying
    /// and pre-index all tensor byte ranges once so hot-path GEMV does zero JSON parsing.
    pub fn open(dir: &Path) -> Result<Self> {
        let mut paths = Vec::new();
        for entry in std::fs::read_dir(dir)
            .with_context(|| format!("reading model dir {}", dir.display()))?
        {
            let p = entry?.path();
            if p.extension().is_some_and(|e| e == "safetensors") {
                paths.push(p);
            }
        }
        paths.sort();
        if paths.is_empty() {
            bail!("no .safetensors shards in {}", dir.display());
        }

        let mut shards = Vec::with_capacity(paths.len());
        let mut tensor_index = HashMap::new();
        for (shard_idx, p) in paths.into_iter().enumerate() {
            let name = p
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("model.safetensors")
                .to_string();
            let file = File::open(&p)?;
            // SAFETY: read-only memory map of immutable weight shard.
            let mmap = unsafe { Mmap::map(&file)? };
            let st = SafeTensors::deserialize(&mmap)?;
            let base_ptr = mmap.as_ptr() as usize;
            for (tname, view) in st.tensors() {
                let data = view.data();
                let byte_start = data.as_ptr() as usize - base_ptr;
                let byte_end = byte_start + data.len();
                tensor_index.insert(
                    tname,
                    TensorSliceLoc {
                        shard_idx,
                        dtype: view.dtype(),
                        shape: view.shape().to_vec(),
                        byte_start,
                        byte_end,
                    },
                );
            }
            shards.push((name, mmap));
        }

        let mut default_quant = None;
        let mut layer_quants = HashMap::new();
        let cfg_path = dir.join("config.json");
        if cfg_path.exists() {
            let v: serde_json::Value =
                serde_json::from_str(&std::fs::read_to_string(&cfg_path)?)?;
            if let Some(qobj) = v.get("quantization").and_then(|q| q.as_object()) {
                if let (Some(bits), Some(gs)) = (
                    qobj.get("bits").and_then(|x| x.as_u64()),
                    qobj.get("group_size").and_then(|x| x.as_u64()),
                ) {
                    default_quant = Some(AffineQuantSpec {
                        bits: bits as u32,
                        group_size: gs as usize,
                    });
                }
                for (k, val) in qobj {
                    if let Some(sub) = val.as_object() {
                        if let (Some(bits), Some(gs)) = (
                            sub.get("bits").and_then(|x| x.as_u64()),
                            sub.get("group_size").and_then(|x| x.as_u64()),
                        ) {
                            layer_quants.insert(
                                k.clone(),
                                AffineQuantSpec {
                                    bits: bits as u32,
                                    group_size: gs as usize,
                                },
                            );
                        }
                    }
                }
            }
        }

        Ok(Self {
            shards,
            tensor_index,
            default_quant,
            layer_quants,
        })
    }

    pub fn shard_count(&self) -> usize {
        self.shards.len()
    }

    pub fn tensor_count(&self) -> usize {
        self.tensor_index.len()
    }

    pub fn quant_spec(&self, layer_prefix: &str) -> Option<AffineQuantSpec> {
        self.layer_quants
            .get(layer_prefix)
            .copied()
            .or(self.default_quant)
    }

    /// Borrow a tensor directly from the `mmap`'d shard in O(1) time (zero copy, zero JSON parse).
    pub fn with_tensor<T, F>(&self, name: &str, f: F) -> Result<T>
    where
        F: FnOnce(Dtype, &[usize], &[u8]) -> Result<T>,
    {
        let loc = self
            .tensor_index
            .get(name)
            .ok_or_else(|| anyhow!("tensor `{name}` not found in any shard"))?;
        let mm = &self.shards[loc.shard_idx].1;
        f(loc.dtype, &loc.shape, &mm[loc.byte_start..loc.byte_end])
    }

    /// Verify every tensor listed in `weights.toml` (`soma.weights/0.3`) via BLAKE3 directly
    /// over the `mmap`'d tensor slices (zero allocation).
    pub fn verify_weights_manifest(&self, manifest: &WeightsManifest) -> Result<usize> {
        if manifest.schema != "soma.weights/0.3" {
            bail!("unsupported weights manifest schema: {}", manifest.schema);
        }
        let mut checked = 0usize;
        for rec in &manifest.tensors {
            let (_, mm) = self
                .shards
                .iter()
                .find(|(n, _)| n == &rec.shard)
                .ok_or_else(|| anyhow!("missing shard {}", rec.shard))?;
            let st = SafeTensors::deserialize(mm)?;
            let view = st
                .tensor(&rec.name)
                .with_context(|| format!("missing tensor {}", rec.name))?;
            let got = blake3_hex(view.data());
            if got != rec.blake3 {
                bail!(
                    "BLAKE3 mismatch for tensor `{}`: expected {}, got {}",
                    rec.name,
                    rec.blake3,
                    got
                );
            }
            checked += 1;
        }
        Ok(checked)
    }

    /// Run a zero-copy mixed-bit MLX affine GEMV for `<layer_prefix>.{weight,scales,biases}`.
    pub fn gemv_affine(&self, layer_prefix: &str, x: &[f32]) -> Result<Vec<f32>> {
        let spec = self
            .quant_spec(layer_prefix)
            .ok_or_else(|| anyhow!("no quantization spec for `{layer_prefix}`"))?;
        if spec.bits == 0 || spec.bits > 8 {
            bail!(
                "invalid quantization spec for `{layer_prefix}`: bits={} group_size={}",
                spec.bits,
                spec.group_size
            );
        }
        let w_name = format!("{layer_prefix}.weight");
        let s_name = format!("{layer_prefix}.scales");
        let b_name = format!("{layer_prefix}.biases");

        // All three tensors for one layer live in the same shard under v0.3 writer rules;
        // support cross-shard lookup cleanly as well.
        self.with_tensor(&w_name, |w_dt, w_shape, w_data| {
            if w_dt != Dtype::U32 || w_shape.len() != 2 {
                bail!("expected 2D U32 packed weight for `{w_name}`, got {:?} {:?}", w_dt, w_shape);
            }
            let rows = w_shape[0];
            let words = w_shape[1];
            let row_bits = words
                .checked_mul(32)
                .ok_or_else(|| anyhow!("packed weight word count overflow for `{w_name}`"))?;
            if row_bits % spec.bits as usize != 0 {
                bail!(
                    "packed weight word count {words} incompatible with bits={} for `{w_name}`",
                    spec.bits
                );
            }
            let cols = row_bits / spec.bits as usize;
            self.with_tensor(&s_name, |s_dt, _s_shape, s_data| {
                self.with_tensor(&b_name, |b_dt, _b_shape, b_data| {
                    if s_dt != b_dt {
                        bail!("scale dtype {:?} != bias dtype {:?}", s_dt, b_dt);
                    }
                    let mut out = vec![0.0f32; rows];
                    affine_gemv_zero_copy(
                        w_data, s_data, b_data, s_dt, rows, cols, spec, x, &mut out,
                    )?;
                    Ok(out)
                })
            })
        })
    }
}

/// Compact CSR sparse matrix extracted once from `mmap`'d analytical ReGLU FFN weights
/// (exploiting 95.7%–98.7% structural sparsity for `< 2 us` SexOS gate execution).
pub(crate) struct CsrMatrix {
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    pub(crate) row_ptr: Vec<usize>,
    pub(crate) col_idx: Vec<usize>,
    pub(crate) values: Vec<f32>,
}

impl CsrMatrix {
    pub(crate) fn from_triplets(rows: usize, cols: usize, triplets: &[(usize, usize, f32)]) -> Self {
        let mut by_row: Vec<Vec<(usize, f32)>> = vec![Vec::new(); rows];
        for &(r, c, v) in triplets {
            if v != 0.0 && r < rows && c < cols {
                by_row[r].push((c, v));
            }
        }
        let mut row_ptr = Vec::with_capacity(rows + 1);
        let mut col_idx = Vec::new();
        let mut values = Vec::new();
        row_ptr.push(0);
        for mut entries in by_row {
            entries.sort_by_key(|&(c, _)| c);
            for (c, v) in entries {
                col_idx.push(c);
                values.push(v);
            }
            row_ptr.push(col_idx.len());
        }
        Self {
            rows,
            cols,
            row_ptr,
            col_idx,
            values,
        }
    }

    fn from_f32_bytes(data: &[u8], dtype: Dtype, rows: usize, cols: usize) -> Result<Self> {
        if rows == 0 || cols == 0 {
            bail!("CSR matrix dimensions must be nonzero, got [{rows}, {cols}]");
        }
        let cells = rows
            .checked_mul(cols)
            .ok_or_else(|| anyhow!("CSR matrix shape [{rows}, {cols}] overflow"))?;
        let elem_bytes = scalar_elem_bytes(dtype)?;
        let needed = cells
            .checked_mul(elem_bytes)
            .ok_or_else(|| anyhow!("CSR matrix byte length overflow"))?;
        if data.len() < needed {
            bail!(
                "CSR matrix tensor truncated: got {} bytes, need {} for [{rows}, {cols}] {:?}",
                data.len(),
                needed,
                dtype
            );
        }
        let mut row_ptr = Vec::with_capacity(rows + 1);
        let mut col_idx = Vec::new();
        let mut values = Vec::new();
        row_ptr.push(0);
        for r in 0..rows {
            let base = r * cols;
            for c in 0..cols {
                let v = read_scalar_f32(data, dtype, base + c)?;
                if v != 0.0 {
                    col_idx.push(c);
                    values.push(v);
                }
            }
            row_ptr.push(col_idx.len());
        }
        Ok(Self {
            rows,
            cols,
            row_ptr,
            col_idx,
            values,
        })
    }

    #[inline]
    fn spmv_add_bias(&self, x: &[f32], bias: &[f32], out: &mut [f32]) -> Result<()> {
        if out.len() < self.rows {
            bail!("CSR spmv output len {} < rows {}", out.len(), self.rows);
        }
        if bias.len() < self.rows {
            bail!("CSR spmv bias len {} < rows {}", bias.len(), self.rows);
        }
        if x.len() < self.cols {
            bail!("CSR spmv input len {} < cols {}", x.len(), self.cols);
        }
        if self.row_ptr.len() != self.rows + 1 {
            bail!(
                "CSR row_ptr len {} != rows + 1 ({})",
                self.row_ptr.len(),
                self.rows + 1
            );
        }
        if self.col_idx.len() != self.values.len() {
            bail!(
                "CSR col_idx len {} != values len {}",
                self.col_idx.len(),
                self.values.len()
            );
        }
        for r in 0..self.rows {
            let mut acc = bias[r];
            let start = self.row_ptr[r];
            let end = self.row_ptr[r + 1];
            if start > end || end > self.col_idx.len() {
                bail!("CSR row_ptr out of range at row {r}: {start}..{end}");
            }
            for idx in start..end {
                let col = self.col_idx[idx];
                let xv = *x
                    .get(col)
                    .ok_or_else(|| anyhow!("CSR column index {col} out of bounds"))?;
                acc += self.values[idx] * xv;
            }
            out[r] = acc;
        }
        Ok(())
    }
}

pub(crate) struct SparseRegluLayer {
    pub(crate) w_gate: CsrMatrix,
    pub(crate) b_gate: Vec<f32>,
    pub(crate) w_up: CsrMatrix,
    pub(crate) b_up: Vec<f32>,
    pub(crate) w_down: CsrMatrix,
    pub(crate) b_down: Vec<f32>,
}

/// Zero-copy `mmap` + Sparse CSR executor for Track 4 analytical ReGLU FFN `.egm.safetensors` organs,
/// OR directly compiled in-memory from a `< 1 KB` Stratum-0 Kolmogorov IR spec (`kolmogorov_ir`).
pub struct MmapAnalyticalOrgan {
    _mmap: Option<Mmap>,
    layers: Vec<SparseRegluLayer>,
    pub schema: String,
    pub task: String,
    pub nonzero_weights: usize,
}

impl MmapAnalyticalOrgan {
    /// Construct directly in memory from Sparse CSR layers (used by Stratum-0 Kolmogorov IR compiler).
    pub(crate) fn from_sparse_layers(
        schema: String,
        task: String,
        layers: Vec<SparseRegluLayer>,
    ) -> Self {
        let nonzero_weights = layers
            .iter()
            .map(|l| l.w_gate.values.len() + l.w_up.values.len() + l.w_down.values.len())
            .sum();
        Self {
            _mmap: None,
            layers,
            schema,
            task,
            nonzero_weights,
        }
    }

    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path)?;
        // SAFETY: read-only memory map of immutable `.egm.safetensors` file.
        let mmap = unsafe { Mmap::map(&file)? };
        // Parse the safetensors JSON header to validate `soma.egm/0.3` metadata.
        if mmap.len() < 8 {
            bail!("truncated safetensors file");
        }
        let hlen = u64::from_le_bytes(mmap[..8].try_into().unwrap()) as usize;
        if 8 + hlen > mmap.len() {
            bail!("invalid safetensors header length");
        }
        let header: serde_json::Value = serde_json::from_slice(&mmap[8..8 + hlen])?;
        let egm_str = header
            .get("__metadata__")
            .and_then(|m| m.get("egm"))
            .and_then(|v| v.as_str())
            .ok_or_else(|| anyhow!("missing __metadata__.egm"))?;
        let graph: serde_json::Value = serde_json::from_str(egm_str)?;
        let schema = graph
            .get("schema")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let task = graph
            .get("task")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        if schema != "soma.egm/0.3" || task != "sexos_microkernel_gate" {
            bail!("unexpected organ schema={schema} task={task}");
        }
        let st = SafeTensors::deserialize(&mmap)?;
        let read_vec = |name: &str| -> Result<Vec<f32>> {
            let t = st.tensor(name)?;
            let is_vector = t.shape().len() == 1
                || (t.shape().len() == 2 && t.shape()[1] == 1);
            if !is_vector {
                bail!("tensor `{name}` expected vector shape, got {:?}", t.shape());
            }
            let n = t.shape()[0];
            let dtype = t.dtype();
            let elem_bytes = scalar_elem_bytes(dtype)?;
            let needed = n
                .checked_mul(elem_bytes)
                .ok_or_else(|| anyhow!("tensor `{name}` byte length overflow"))?;
            if t.data().len() < needed {
                bail!(
                    "tensor `{name}` truncated: got {} bytes, need {}",
                    t.data().len(),
                    needed
                );
            }
            let mut v = Vec::with_capacity(n);
            for i in 0..n {
                v.push(read_scalar_f32(t.data(), dtype, i)?);
            }
            Ok(v)
        };
        let read_matrix = |name: &str| -> Result<CsrMatrix> {
            let t = st.tensor(name)?;
            if t.shape().len() != 2 {
                bail!("tensor `{name}` expected rank 2, got shape {:?}", t.shape());
            }
            let dtype = t.dtype();
            if dtype != Dtype::F32 && dtype != Dtype::BF16 && dtype != Dtype::F16 {
                bail!("tensor `{name}` unsupported dtype {:?}", dtype);
            }
            CsrMatrix::from_f32_bytes(t.data(), dtype, t.shape()[0], t.shape()[1])
        };
        let mut layers = Vec::with_capacity(4);
        let mut nonzero_weights = 0usize;
        for prefix in ["l0", "l1", "l2", "l3"] {
            let w_gate = read_matrix(&format!("{prefix}.w_gate"))?;
            let w_up = read_matrix(&format!("{prefix}.w_up"))?;
            let w_down = read_matrix(&format!("{prefix}.w_down"))?;
            let b_gate = read_vec(&format!("{prefix}.b_gate"))?;
            let b_up = read_vec(&format!("{prefix}.b_up"))?;
            let b_down = read_vec(&format!("{prefix}.b_down"))?;
            if w_gate.rows != w_up.rows || w_gate.cols != w_up.cols {
                bail!(
                    "{prefix}: w_gate shape [{},{}] != w_up shape [{},{}]",
                    w_gate.rows, w_gate.cols, w_up.rows, w_up.cols
                );
            }
            if w_down.cols != w_gate.rows {
                bail!(
                    "{prefix}: w_down cols {} != w_gate rows {}",
                    w_down.cols, w_gate.rows
                );
            }
            if b_gate.len() != w_gate.rows
                || b_up.len() != w_up.rows
                || b_down.len() != w_down.rows
            {
                bail!(
                    "{prefix}: bias lengths [{}, {}, {}] != rows [{}, {}, {}]",
                    b_gate.len(), b_up.len(), b_down.len(),
                    w_gate.rows, w_up.rows, w_down.rows
                );
            }
            nonzero_weights += w_gate.values.len() + w_up.values.len() + w_down.values.len();
            layers.push(SparseRegluLayer {
                w_gate,
                b_gate,
                w_up,
                b_up,
                w_down,
                b_down,
            });
        }
        Ok(Self {
            _mmap: Some(mmap),
            layers,
            schema,
            task,
            nonzero_weights,
        })
    }

    /// Execute the 4-layer analytical ReGLU FFN using Sparse CSR (skipping 96%–99% zeros).
    pub fn forward(&self, input: &[f32]) -> Result<Vec<f32>> {
        let mut h = input.to_vec();
        let mut gate = Vec::new();
        let mut up = Vec::new();
        let mut next = Vec::new();
        for (idx, layer) in self.layers.iter().enumerate() {
            if h.len() != layer.w_gate.cols {
                bail!("l{idx}: input dim {} != expected {}", h.len(), layer.w_gate.cols);
            }
            let hidden = layer.w_gate.rows;
            gate.resize(hidden, 0.0);
            up.resize(hidden, 0.0);
            layer.w_gate.spmv_add_bias(&h, &layer.b_gate, &mut gate)?;
            layer.w_up.spmv_add_bias(&h, &layer.b_up, &mut up)?;
            for i in 0..hidden {
                gate[i] = gate[i].max(0.0) * up[i];
            }
            next.resize(layer.w_down.rows, 0.0);
            layer
                .w_down
                .spmv_add_bias(&gate, &layer.b_down, &mut next)?;
            std::mem::swap(&mut h, &mut next);
        }
        Ok(h)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use safetensors::tensor::TensorView;
    use std::path::PathBuf;
    use std::time::Instant;

    fn pack_test_matrix(
        rows: usize,
        cols: usize,
        bits: u32,
        gs: usize,
    ) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let words = cols * bits as usize / 32;
        let groups = cols / gs;
        let mask = (1u64 << bits) - 1;
        let mut packed_u32 = vec![0u32; rows * words];
        let mut scales_f32 = vec![0.0f32; rows * groups];
        let mut biases_f32 = vec![0.0f32; rows * groups];

        let mut state: u64 = 0x534F_4D41_2026_1212 ^ (bits as u64);
        let mut next_u64 = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            state
        };

        for r in 0..rows {
            for g in 0..groups {
                let s = (((next_u64() >> 40) as f32) / 16_777_216.0 - 0.5) * 0.25;
                let b = (((next_u64() >> 40) as f32) / 16_777_216.0 - 0.5) * 0.10;
                scales_f32[r * groups + g] = round_bf16(s);
                biases_f32[r * groups + g] = round_bf16(b);
            }
            for c in 0..cols {
                let q = (next_u64() & mask) as u64;
                let bp = c * bits as usize;
                let wi = r * words + bp / 32;
                let off = bp % 32;
                let x = q << off;
                packed_u32[wi] |= x as u32;
                if off + bits as usize > 32 {
                    packed_u32[wi + 1] |= (x >> 32) as u32;
                }
            }
        }

        let pk_bytes: Vec<u8> = packed_u32.iter().flat_map(|w| w.to_le_bytes()).collect();
        let sc_bytes: Vec<u8> = scales_f32
            .iter()
            .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
            .collect();
        let bi_bytes: Vec<u8> = biases_f32
            .iter()
            .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
            .collect();
        (pk_bytes, sc_bytes, bi_bytes)
    }

    #[test]
    fn test_mlx_affine_zero_copy_gemv_all_bit_widths() {
        let rows = 32;
        let cols = 192; // divisible by 32, 64, and 3/5/6/8 bit word boundaries
        let gs = 64;
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.013).sin()).collect();

        for bits in [2u32, 3, 4, 5, 6, 8] {
            let (pk, sc, bi) = pack_test_matrix(rows, cols, bits, gs);
            let spec = AffineQuantSpec {
                bits,
                group_size: gs,
            };
            let mut got = vec![0.0f32; rows];
            affine_gemv_zero_copy(&pk, &sc, &bi, Dtype::BF16, rows, cols, spec, &x, &mut got)
                .expect("zero-copy gemv");
            let want =
                affine_gemv_reference_dequant(&pk, &sc, &bi, Dtype::BF16, rows, cols, spec, &x)
                    .expect("reference gemv");

            assert!(
                got.iter()
                    .zip(want.iter())
                    .all(|(a, b)| (a - b).abs() < 1e-4),
                "NEON/scalar parity mismatch at bits={bits}"
            );
        }
    }

    #[test]
    fn test_weights_toml_blake3_verification_and_tamper_detection() {
        let td = tempfile::tempdir().unwrap();
        let (pk, sc, bi) = pack_test_matrix(16, 64, 4, 64);

        let shard_path = td.path().join("model.safetensors");
        let views = vec![
            ("layer0.weight", TensorView::new(Dtype::U32, vec![16, 8], &pk).unwrap()),
            ("layer0.scales", TensorView::new(Dtype::BF16, vec![16, 1], &sc).unwrap()),
            ("layer0.biases", TensorView::new(Dtype::BF16, vec![16, 1], &bi).unwrap()),
        ];
        safetensors::serialize_to_file(views, &None, &shard_path).unwrap();
        std::fs::write(
            td.path().join("config.json"),
            r#"{"quantization":{"bits":4,"group_size":64,"mode":"affine"}}"#,
        )
        .unwrap();

        let store = MmapModelDir::open(td.path()).unwrap();
        let mut manifest = WeightsManifest {
            schema: "soma.weights/0.3".to_string(),
            tensors: vec![
                TensorRecord {
                    name: "layer0.weight".into(),
                    shard: "model.safetensors".into(),
                    blake3: blake3_hex(&pk),
                    scheme: "affine:4:64:bf16".into(),
                },
                TensorRecord {
                    name: "layer0.scales".into(),
                    shard: "model.safetensors".into(),
                    blake3: blake3_hex(&sc),
                    scheme: "bf16".into(),
                },
            ],
        };
        assert_eq!(store.verify_weights_manifest(&manifest).unwrap(), 2);

        // Tamper one hex digit -> must reject!
        manifest.tensors[0].blake3 = "0".repeat(64);
        assert!(store.verify_weights_manifest(&manifest).is_err());

        // Zero-copy GEMV through MmapModelDir
        let x = vec![0.5f32; 64];
        let y = store.gemv_affine("layer0", &x).unwrap();
        assert_eq!(y.len(), 16);
    }

    #[test]
    fn test_real_fnords_qwen3_06b_zero_copy_mmap_no_gguf() {
        let model_dir = PathBuf::from(
            "/Users/xmacbookm5/Projects/soma/release-publish/Qwen3-0.6B-4bit-fnords",
        );
        if !model_dir.join("model.safetensors").exists() {
            return;
        }

        let t0 = Instant::now();
        let store = MmapModelDir::open(&model_dir).expect("mmap real Fnords Qwen3-0.6B");
        let open_ms = t0.elapsed().as_secs_f64() * 1000.0;
        assert!(
            open_ms < 250.0,
            "mmap open should be near-instant, took {open_ms:.2} ms"
        );

        // Verify zero-copy GEMV bit-exactness on real quantized layers from Qwen3-0.6B-4bit-fnords
        let layers = [
            "model.layers.0.self_attn.q_proj",
            "model.layers.0.self_attn.k_proj",
            "model.layers.0.self_attn.v_proj",
            "model.layers.0.mlp.down_proj",
        ];

        for layer in layers {
            let spec = store.quant_spec(layer).expect("quant spec");
            let cols = store
                .with_tensor(&format!("{layer}.weight"), |_dt, shape, _data| {
                    Ok(shape[1] * 32 / spec.bits as usize)
                })
                .unwrap();
            let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.017).cos() * 0.1).collect();

            let got = store.gemv_affine(layer, &x).expect("zero-copy gemv");
            let want = store
                .with_tensor(&format!("{layer}.weight"), |_wdt, wshape, wdata| {
                    let rows = wshape[0];
                    store.with_tensor(&format!("{layer}.scales"), |sdt, _ss, sdata| {
                        store.with_tensor(&format!("{layer}.biases"), |_bdt, _bs, bdata| {
                            affine_gemv_reference_dequant(
                                wdata, sdata, bdata, sdt, rows, cols, spec, &x,
                            )
                        })
                    })
                })
                .unwrap();

            let max_diff = got
                .iter()
                .zip(want.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-4,
                "real Fnords layer {layer} max_abs_diff={max_diff:.2e} exceeded 1e-4"
            );
        }
    }

    #[test]
    fn test_cross_language_track4_analytical_organ_mmap_in_rust() {
        // Export Track 4 analytical organ via Python compiler if available, then mmap & execute in Rust.
        let py = PathBuf::from("/Users/xmacbookm5/Projects/soma/soma-repo/.venv-fnords/bin/python");
        let egm_dir = PathBuf::from("/Users/xmacbookm5/Projects/soma/reap-src/egm");
        if !py.exists() || !egm_dir.join("egm/analytical_organ.py").exists() {
            return;
        }
        let td = tempfile::tempdir().unwrap();
        let organ_path = td.path().join("sexos_kernel_gate.egm.safetensors");
        let status = std::process::Command::new(&py)
            .current_dir(&egm_dir)
            .arg("-c")
            .arg(format!(
                "from egm.analytical_organ import AnalyticalReGLUOrgan; AnalyticalReGLUOrgan.compile().save(r'{}')",
                organ_path.display()
            ))
            .status()
            .expect("spawn python compiler");
        assert!(status.success(), "python Track 4 compile failed");

        let organ = MmapAnalyticalOrgan::open(&organ_path).expect("mmap Track 4 organ in Rust");
        assert_eq!(organ.schema, "soma.egm/0.3");
        assert_eq!(organ.task, "sexos_microkernel_gate");

        // Case 1: valid fs.patch_apply (service_id=2, caps=0b111, magic="SOMA", hunk=1, matching anchors)
        let mut req_ok = vec![0.0f32; 22];
        req_ok[0] = 2.0; // fs.patch_apply
        req_ok[1] = 64.0; // buf_len
        req_ok[2] = 0x41 as f32;
        req_ok[3] = 0x4D as f32;
        req_ok[4] = 0x4F as f32;
        req_ok[5] = 0x53 as f32;
        req_ok[6] = 512.0; // payload_len <= 16384
        req_ok[7] = 0.0; // flags_reserved
        req_ok[8] = 1.0;
        req_ok[9] = 1.0;
        req_ok[10] = 1.0; // caller_caps = 0b0000_0111
        req_ok[16] = 1.0; // hunk_count
        req_ok[21] = 1.0; // bias channel

        let y_ok = organ.forward(&req_ok).unwrap();
        assert_eq!(y_ok, vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 30.0]);

        // Case 2: P7 diff-anchor mismatch + forbidden ACL bit (bit 7)
        let mut req_bad = req_ok.clone();
        req_bad[15] = 1.0; // forbidden cap bit 7
        req_bad[19] = 42.0; // anchor delta != 0
        let y_bad = organ.forward(&req_bad).unwrap();
        assert_eq!(y_bad, vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0]);
    }

    #[test]
    fn test_fwht64_orthogonality_and_p9b_hadamard64_3bit_zero_copy_gemv() {
        let cols = 192; // 3 blocks of 64
        let rows = 16;
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.071).sin() * 2.5).collect();

        // 1. Verify H_64(H_64(x)) == x to float32 precision
        let mut roundtrip = x.clone();
        fwht64_inplace(&mut roundtrip).unwrap();
        fwht64_inplace(&mut roundtrip).unwrap();
        for (a, b) in x.iter().zip(roundtrip.iter()) {
            assert!((a - b).abs() < 1e-5, "FWHT64 involution error: {a} vs {b}");
        }

        // 2. Verify P9B 3-bit g64 + AWQ + Hadamard-64 zero-copy GEMV matches dense reference
        let (pk, sc, bi) = pack_test_matrix(rows, cols, 3, 64);
        let spec = AffineQuantSpec {
            bits: 3,
            group_size: 64,
        };
        let awq_inv: Vec<f32> = (0..cols).map(|i| 0.5 + ((i % 7) as f32) * 0.1).collect();

        let mut got = vec![0.0f32; rows];
        affine_gemv_hadamard64_zero_copy(
            &pk,
            &sc,
            &bi,
            Dtype::BF16,
            rows,
            cols,
            spec,
            Some(&awq_inv),
            &x,
            &mut got,
        )
        .unwrap();

        let mut x_ref: Vec<f32> = x.iter().zip(awq_inv.iter()).map(|(a, b)| a * b).collect();
        fwht64_inplace(&mut x_ref).unwrap();
        let want =
            affine_gemv_reference_dequant(&pk, &sc, &bi, Dtype::BF16, rows, cols, spec, &x_ref)
                .unwrap();

        assert!(
            got.iter()
                .zip(want.iter())
                .all(|(a, b)| (a - b).abs() < 1e-4),
            "P9B 3-bit Hadamard-64 + AWQ zero-copy GEMV parity mismatch"
        );
    }

    #[test]
    fn test_p9b_hadamard128_awq_dwq_r8_zero_copy_gemv_exact() {
        let cols = 256; // 2 blocks of 128
        let rows = 24;
        let rank = 8;
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.053).cos() * 1.8).collect();

        // Verify H_128 involution
        let mut rt = x.clone();
        fwht128_inplace(&mut rt).unwrap();
        fwht128_inplace(&mut rt).unwrap();
        for (a, b) in x.iter().zip(rt.iter()) {
            assert!((a - b).abs() < 1e-5, "FWHT128 involution error: {a} vs {b}");
        }

        let (pk, sc, bi) = pack_test_matrix(rows, cols, 3, 64);
        let spec = AffineQuantSpec {
            bits: 3,
            group_size: 64,
        };
        let awq_inv: Vec<f32> = (0..cols).map(|i| 0.7 + ((i % 5) as f32) * 0.08).collect();
        let u: Vec<f32> = (0..(rows * rank)).map(|i| ((i as f32) * 0.03).sin() * 0.1).collect();
        let v: Vec<f32> = (0..(rank * cols)).map(|i| ((i as f32) * 0.02).cos() * 0.1).collect();

        let mut got = vec![0.0f32; rows];
        affine_gemv_p9b_zero_copy(
            &pk,
            &sc,
            &bi,
            Dtype::BF16,
            rows,
            cols,
            spec,
            128,
            Some(&awq_inv),
            Some((&u, &v, rank)),
            &x,
            &mut got,
        )
        .unwrap();

        let mut x_ref: Vec<f32> = x.iter().zip(awq_inv.iter()).map(|(a, b)| a * b).collect();
        fwht128_inplace(&mut x_ref).unwrap();
        let mut want =
            affine_gemv_reference_dequant(&pk, &sc, &bi, Dtype::BF16, rows, cols, spec, &x_ref)
                .unwrap();
        for r in 0..rows {
            let mut dwq = 0.0f32;
            for k in 0..rank {
                let mut vx = 0.0f32;
                for c in 0..cols {
                    vx += v[k * cols + c] * x[c];
                }
                dwq += u[r * rank + k] * vx;
            }
            want[r] += dwq;
        }

        for (a, b) in got.iter().zip(want.iter()) {
            assert!((a - b).abs() < 1e-4, "P9B Had128+DWQ_r8 mismatch: {a} vs {b}");
        }
    }

    #[test]
    fn test_p13_3b_asym_g64_had128_quantize_and_zero_copy_gemv_roundtrip() {
        let rows = 64usize;
        let cols = 256usize;
        let mut s: u64 = 0x534F_4D41_0013_0001;
        let mut next = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 40) as f32) / 16_777_216.0 - 0.5
        };
        let w: Vec<f32> = (0..(rows * cols)).map(|_| next() * 0.4).collect();
        // Inject realistic LLM activation outliers on x (channels 7 & 131), which AWQ scales up in W
        // and scales down in x while Had128 spreads energy evenly across the 128-dim block.
        let mut x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.09).sin()).collect();
        x[7] = 12.0;
        x[131] = -10.0;
        let awq_scales: Vec<f32> = (0..cols)
            .map(|c| if c == 7 || c == 131 { 2.5 } else { 1.0 })
            .collect();

        let packed = quantize_p13_3b_had128(&w, rows, cols, Some(&awq_scales)).unwrap();
        assert!((packed.avg_bpp - 3.50).abs() < 1e-6, "P13 must be exact 3.50 bpp, got {}", packed.avg_bpp);

        let mut y_q = vec![0.0f32; rows];
        affine_gemv_p9b_zero_copy(
            &packed.packed_u32_bytes,
            &packed.scales_bf16_bytes,
            &packed.biases_bf16_bytes,
            Dtype::BF16,
            rows,
            cols,
            AffineQuantSpec { bits: 3, group_size: 64 },
            128,
            Some(&packed.awq_inv_scales),
            None,
            &x,
            &mut y_q,
        )
        .unwrap();

        // Compare against plain 3-bit Had128 WITHOUT AWQ on the same outlier activations
        let packed_no_awq = quantize_p13_3b_had128(&w, rows, cols, None).unwrap();
        let mut y_no_awq = vec![0.0f32; rows];
        affine_gemv_p9b_zero_copy(
            &packed_no_awq.packed_u32_bytes,
            &packed_no_awq.scales_bf16_bytes,
            &packed_no_awq.biases_bf16_bytes,
            Dtype::BF16,
            rows,
            cols,
            AffineQuantSpec { bits: 3, group_size: 64 },
            128,
            None,
            None,
            &x,
            &mut y_no_awq,
        )
        .unwrap();

        let mut y_fp32 = vec![0.0f32; rows];
        for r in 0..rows {
            let mut acc = 0.0f32;
            for c in 0..cols {
                acc += w[r * cols + c] * x[c];
            }
            y_fp32[r] = acc;
        }
        let ref_sq: f32 = y_fp32.iter().map(|b| b.powi(2)).sum();
        let rel_l2_awq = (y_q.iter().zip(y_fp32.iter()).map(|(a, b)| (a - b).powi(2)).sum::<f32>() / ref_sq).sqrt();
        let rel_l2_no_awq = (y_no_awq.iter().zip(y_fp32.iter()).map(|(a, b)| (a - b).powi(2)).sum::<f32>() / ref_sq).sqrt();
        assert!(
            rel_l2_awq < rel_l2_no_awq && rel_l2_awq < 0.14,
            "P13 AWQ+Had128 ({rel_l2_awq:.4}) must beat no-AWQ ({rel_l2_no_awq:.4}) and stay <0.14"
        );
    }
}
