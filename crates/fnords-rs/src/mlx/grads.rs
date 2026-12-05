// SPDX-License-Identifier: Apache-2.0
//! The gradient pass of `plan_bits` on mlx-rs: with every plannable layer at its low-bit
//! (quantize-dequantize) weights, sum d(distill loss vs the teacher dump)/d(weight) over the
//! first `num_batches` train batches, as `plan_bits.py` does (temperature 1, accumulated in
//! the weights' dtype).

use super::data;
use super::dwq::distill_loss;
use super::model::{Model, Overrides};
use super::teacher::Teacher;
use crate::mlxq::io;
use crate::stage::Context;
use crate::stages::plan_bits::DistillGrads;
use anyhow::{anyhow, bail, Result};
use mlx_rs::error::Exception;
use mlx_rs::{Array, Dtype};
use serde_json::Value;
use std::path::Path;

pub struct MlxGrads;

fn to_mlx(t: &io::Tensor) -> Result<Array> {
    let dt = match t.dtype {
        safetensors::Dtype::BF16 => Dtype::Bfloat16,
        safetensors::Dtype::F16 => Dtype::Float16,
        safetensors::Dtype::F32 => Dtype::Float32,
        d => bail!("unsupported weight dtype {d:?}"),
    };
    let shape: Vec<i32> = t.shape.iter().map(|&d| d as i32).collect();
    // Exact: every bf16/f16 value is an f32.
    Ok(Array::from_slice(&t.to_f32()?, &shape).as_dtype(dt)?)
}

fn from_mlx(a: &Array, dtype: safetensors::Dtype) -> Result<io::Tensor> {
    // Gradients can be strided views (e.g. of a transpose): flatten makes a dense copy.
    let f = a.as_dtype(Dtype::Float32)?.reshape(&[-1])?;
    f.eval()?;
    let shape = a.shape().iter().map(|&d| d as usize).collect();
    io::Tensor::from_f32(f.as_slice::<f32>(), dtype, shape)
}

impl DistillGrads for MlxGrads {
    fn grads(&self, ctx: &Context, model: &Path, low: &io::Weights, teacher: &Value, num_batches: u32) -> Result<(io::Weights, usize)> {
        super::limit_cache();
        let m = Model::load(model)?;
        let s = super::calibration(ctx, model)?;
        let d = &ctx.recipe.data;
        let seed = ctx.recipe.seed;
        let targets = teacher["targets"].as_str().ok_or_else(|| anyhow!("plan_bits: needs a teacher_dump before it"))?;
        let t = Teacher::open(targets)?;
        t.check(&data::fingerprint(&s.train, &s.valid, d, seed))?;

        let names: Vec<&String> = low.keys().collect(); // sorted (BTreeMap)
        let params: Vec<Array> = low.values().map(to_mlx).collect::<Result<_>>()?;
        let k = names.len();
        let loss_fn = |a: &[Array]| -> std::result::Result<Vec<Array>, Exception> {
            let o: Overrides = names.iter().map(|n| n.as_str()).zip(a[..k].iter()).collect();
            let logits = m.forward(&o, &a[k]).map_err(|e| Exception::custom(e.to_string()))?;
            Ok(vec![distill_loss(&logits, &a[k + 1], &a[k + 2], &a[k + 3], 1.0)?])
        };
        let argnums: Vec<i32> = (0..k as i32).collect();
        let mut vg = mlx_rs::transforms::value_and_grad_with_argnums(loss_fn, &argnums[..]);

        let mut accum: Option<Vec<Array>> = None;
        let mut n = 0;
        for (i, b) in data::batches(&s.train, d.batch_size as usize, d.max_seq_length as usize, seed)?.iter().enumerate() {
            if i >= num_batches as usize {
                break;
            }
            let (tl, ids) = t.get("train", i)?;
            let mut args = params.clone();
            args.extend([b.inputs(), tl, ids, b.mask()]);
            let (_, g) = vg(&args)?;
            accum = Some(match accum {
                None => g,
                Some(a) => a.iter().zip(&g).map(|(x, y)| x.add(y)).collect::<std::result::Result<_, _>>()?,
            });
            mlx_rs::transforms::eval(accum.as_ref().unwrap().iter())?;
            n += 1;
        }
        let accum = accum.ok_or_else(|| anyhow!("plan_bits: no train batches"))?;
        let mut out = io::Weights::new();
        for ((name, t), g) in low.iter().zip(&accum) {
            out.insert(name.clone(), from_mlx(g, t.dtype)?);
        }
        Ok((out, n))
    }
}
