// SPDX-License-Identifier: Apache-2.0
//! With the `mlx` feature, quantization goes through MLX's own kernels (`mx.quantize`,
//! `mx.dequantize`) on MLX's default device, so output matches Python on the same device:
//! Metal on a Mac, CPU elsewhere. The pure-Rust kernels in `affine` match MLX's CPU kernels
//! bit for bit but not Metal's, which round a little differently.
//! `FNORDS_QUANT_BACKEND=rust` forces the pure-Rust path.

use super::io::Tensor;
use super::Params;
use anyhow::{bail, Result};
use mlx_rs::ops::{self, DequantizeOptions, QuantizeOptions};
use mlx_rs::{Array, Dtype};

pub fn enabled() -> bool {
    std::env::var("FNORDS_QUANT_BACKEND").map(|v| v != "rust").unwrap_or(true)
}

fn dt(d: safetensors::Dtype) -> Result<Dtype> {
    Ok(match d {
        safetensors::Dtype::BF16 => Dtype::Bfloat16,
        safetensors::Dtype::F16 => Dtype::Float16,
        safetensors::Dtype::F32 => Dtype::Float32,
        d => bail!("unsupported float dtype {d:?}"),
    })
}

fn shape_i32(s: &[usize]) -> Vec<i32> {
    s.iter().map(|&d| d as i32).collect()
}

pub fn to_mlx(t: &Tensor) -> Result<Array> {
    if t.dtype == safetensors::Dtype::U32 {
        return Ok(Array::from_slice(&t.to_u32()?, &shape_i32(&t.shape)));
    }
    Ok(Array::from_slice(&t.to_f32()?, &shape_i32(&t.shape)).as_dtype(dt(t.dtype)?)?)
}

/// A float array as a tensor of `dtype` (values are already representable in it).
pub fn float_tensor(a: &Array, dtype: safetensors::Dtype) -> Result<Tensor> {
    let f = a.as_dtype(Dtype::Float32)?.reshape(&[-1])?;
    f.eval()?;
    Tensor::from_f32(f.as_slice::<f32>(), dtype, a.shape().iter().map(|&d| d as usize).collect())
}

fn u32_tensor(a: &Array) -> Result<Tensor> {
    let f = a.reshape(&[-1])?;
    f.eval()?;
    Ok(Tensor::from_u32(f.as_slice::<u32>(), a.shape().iter().map(|&d| d as usize).collect()))
}

fn qopts(p: Params) -> QuantizeOptions {
    QuantizeOptions { group_size: Some(p.group_size as i32), bits: Some(p.bits as i32), ..Default::default() }
}

fn dopts(p: Params) -> DequantizeOptions {
    DequantizeOptions { group_size: Some(p.group_size as i32), bits: Some(p.bits as i32), ..Default::default() }
}

fn qdq_arr(w: &Array, p: Params) -> Result<Array> {
    let (q, s, b) = ops::quantize(w, qopts(p))?;
    Ok(ops::dequantize(&q, &s, b.as_ref(), dopts(p))?.as_dtype(w.dtype())?)
}

/// (codes, scales, biases), as `mx.quantize` returns them.
pub fn quantize(t: &Tensor, p: Params) -> Result<(Tensor, Tensor, Tensor)> {
    let (q, s, b) = ops::quantize(&to_mlx(t)?, qopts(p))?;
    let b = b.ok_or_else(|| anyhow::anyhow!("affine quantize returned no biases"))?;
    Ok((u32_tensor(&q)?, float_tensor(&s, t.dtype)?, float_tensor(&b, t.dtype)?))
}

/// `mx.dequantize(...).astype(bfloat16)`.
pub fn dequantize_bf16(pk: &Tensor, s: &Tensor, b: Option<&Tensor>, p: Params) -> Result<Tensor> {
    let b = b.map(to_mlx).transpose()?;
    let w = ops::dequantize(&to_mlx(pk)?, &to_mlx(s)?, b.as_ref(), dopts(p))?.as_dtype(Dtype::Bfloat16)?;
    float_tensor(&w, safetensors::Dtype::BF16)
}

/// `_qdq` in plan_bits, values as f32.
pub fn qdq(t: &Tensor, p: Params) -> Result<Vec<f32>> {
    let a = qdq_arr(&to_mlx(t)?, p)?.as_dtype(Dtype::Float32)?.reshape(&[-1])?;
    a.eval()?;
    Ok(a.as_slice::<f32>().to_vec())
}

/// plan_bits' `((g / n) * (W_low - W_high)).astype(float32).sum() / (size / 1e6)`, in MLX.
pub fn sensitivity(t: &Tensor, g: &Tensor, n: usize, low: Params, high: Params) -> Result<f64> {
    let w = to_mlx(t)?;
    let g = to_mlx(g)?.divide(Array::from_int(n as i32))?;
    let d = qdq_arr(&w, low)?.subtract(qdq_arr(&w, high)?)?;
    let s = g.multiply(d)?.as_dtype(Dtype::Float32)?.sum(None)?;
    s.eval()?;
    Ok(s.try_item_cast::<f32>()? as f64 / (t.numel() as f64 / 1e6))
}
