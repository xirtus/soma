//! `rotate`, ported from `mlx_recover/stages/rotate.py`: a random Hadamard rotation of the
//! residual stream (and optionally of each value head) folded into the weights before low-bit
//! quantization, QuaRot / SpinQuant style. The rotated model computes the same function in the
//! same architecture; see the Python module for the derivation.
//!
//! Pure Rust (a fast Walsh-Hadamard transform in f32), so it runs without the MLX feature. Only
//! power-of-two sizes are supported here; Python also takes mlx's 12/20/28 * 2^k sizes. Output
//! matches the Python stage to within one bf16 rounding step (summation order differs from
//! mlx's kernel); `tests/rotate.rs` checks this against a fixture written by Python.

use crate::mlxq::io::{self, Tensor, Weights};
use crate::recipe::StageConfig;
use crate::stage::{Context, Plan, Stage};
use anyhow::{anyhow, bail, Context as _, Result};
use rayon::prelude::*;
use safetensors::Dtype;
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::path::Path;

pub const SUPPORTED: [&str; 4] = ["llama", "mistral", "qwen2", "qwen3"];
const STREAM_RESIDUAL: u64 = 1;
const STREAM_HEADS: u64 = 2;

/// `n` random +-1 from SplitMix64, the same sequence as `rotate.signs` in Python.
pub fn signs(n: usize, seed: u64, stream: u64) -> Vec<f32> {
    let mut state = seed ^ stream.wrapping_mul(0xD1B54A32D192ED03);
    (0..n)
        .map(|_| {
            state = state.wrapping_add(0x9E3779B97F4A7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
            z ^= z >> 31;
            if z >> 63 == 1 { -1.0 } else { 1.0 }
        })
        .collect()
}

/// In place: `v <- (v * s) H / sqrt(n)` (Sylvester order, as `mx.hadamard_transform`).
pub fn rotate_vec(v: &mut [f32], s: &[f32]) {
    let n = v.len();
    debug_assert!(n.is_power_of_two() && s.len() == n);
    for (x, g) in v.iter_mut().zip(s) {
        *x *= g;
    }
    let mut h = 1;
    while h < n {
        for i in (0..n).step_by(2 * h) {
            for j in i..i + h {
                let (a, b) = (v[j], v[j + h]);
                v[j] = a + b;
                v[j + h] = a - b;
            }
        }
        h *= 2;
    }
    let scale = 1.0 / (n as f32).sqrt();
    v.iter_mut().for_each(|x| *x *= scale);
}

/// `W Q`: rotate every length-`n` run along the last axis of a row-major buffer.
fn rot_in(w: &mut [f32], s: &[f32]) {
    w.par_chunks_mut(s.len()).for_each(|r| rotate_vec(r, s));
}

fn transpose(w: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut t = vec![0.0; w.len()];
    for r in 0..rows {
        for c in 0..cols {
            t[c * rows + r] = w[r * cols + c];
        }
    }
    t
}

/// `Q^T W` for a (rows, cols) matrix: rotate the row axis.
fn rot_out(w: &mut Vec<f32>, rows: usize, cols: usize, s: &[f32]) {
    let mut t = transpose(w, rows, cols);
    rot_in(&mut t, s);
    *w = transpose(&t, cols, rows);
}

fn cfg_usize(config: &Map<String, Value>, k: &str) -> Option<usize> {
    config.get(k).and_then(Value::as_u64).map(|x| x as usize)
}

struct F32 {
    dtype: Dtype,
    shape: Vec<usize>,
    v: Vec<f32>,
}

/// Rotate an MLX/HF weight map in place. Returns the info the stage records.
pub fn rotate_weights(w: &mut Weights, config: &mut Map<String, Value>, seed: u64, heads: bool) -> Result<Value> {
    let mt = config.get("model_type").and_then(Value::as_str).unwrap_or("");
    if !SUPPORTED.contains(&mt) {
        bail!("rotate: model_type {mt:?} is not supported (supported: {SUPPORTED:?})");
    }
    if config.contains_key("quantization") {
        bail!("rotate: the model is already quantized; rotate the float model, then quantize");
    }
    let hidden = cfg_usize(config, "hidden_size").context("hidden_size")?;
    let n_layers = cfg_usize(config, "num_hidden_layers").context("num_hidden_layers")?;
    let n_heads = cfg_usize(config, "num_attention_heads").context("num_attention_heads")?;
    let n_kv = cfg_usize(config, "num_key_value_heads").unwrap_or(n_heads);
    let head_dim = cfg_usize(config, "head_dim").unwrap_or(hidden / n_heads);
    if !hidden.is_power_of_two() {
        bail!("rotate: hidden_size {hidden} is not a power of two (the Rust port supports only those; the Python stage also takes 12/20/28 * 2^k)");
    }
    let heads = heads && head_dim.is_power_of_two();

    let emb_key = "model.embed_tokens.weight";
    let dtype = w.get(emb_key).ok_or_else(|| anyhow!("rotate: no {emb_key}"))?.dtype;
    let tied = config.get("tie_word_embeddings").and_then(Value::as_bool).unwrap_or(false) || !w.contains_key("lm_head.weight");
    if tied {
        w.remove("lm_head.weight");
    }
    let mut f: BTreeMap<String, F32> = BTreeMap::new();
    for (k, t) in w.iter() {
        if matches!(t.dtype, Dtype::F32 | Dtype::BF16 | Dtype::F16) {
            f.insert(k.clone(), F32 { dtype: t.dtype, shape: t.shape.clone(), v: t.to_f32()? });
        }
    }
    if tied {
        let e = &f[emb_key];
        let copy = F32 { dtype, shape: e.shape.clone(), v: e.v.clone() };
        f.insert("lm_head.weight".into(), copy);
    }
    let s1 = signs(hidden, seed, STREAM_RESIDUAL);
    let s2 = signs(head_dim, seed, STREAM_HEADS);
    let get = |f: &BTreeMap<String, F32>, k: &str| -> Result<()> {
        if f.contains_key(k) { Ok(()) } else { Err(anyhow!("rotate: missing tensor {k}")) }
    };

    let fold = |f: &mut BTreeMap<String, F32>, norm: &str, readers: &[String]| -> Result<()> {
        let nk = format!("{norm}.weight");
        get(f, &nk)?;
        let g = f[&nk].v.clone();
        for r in readers {
            let rk = format!("{r}.weight");
            get(f, &rk)?;
            let t = f.get_mut(&rk).unwrap();
            t.v.par_chunks_mut(g.len()).for_each(|row| row.iter_mut().zip(&g).for_each(|(x, s)| *x *= s));
        }
        f.get_mut(&nk).unwrap().v.iter_mut().for_each(|x| *x = 1.0);
        Ok(())
    };

    fold(&mut f, "model.norm", &["lm_head".to_string()])?;
    for i in 0..n_layers {
        let attn = format!("model.layers.{i}.self_attn");
        let mlp = format!("model.layers.{i}.mlp");
        let qkv: Vec<String> = ["q_proj", "k_proj", "v_proj"].iter().map(|p| format!("{attn}.{p}")).collect();
        let gu: Vec<String> = ["gate_proj", "up_proj"].iter().map(|p| format!("{mlp}.{p}")).collect();
        fold(&mut f, &format!("model.layers.{i}.input_layernorm"), &qkv)?;
        fold(&mut f, &format!("model.layers.{i}.post_attention_layernorm"), &gu)?;
        if heads {
            let vk = format!("{attn}.v_proj.weight");
            get(&f, &vk)?;
            let v = f.get_mut(&vk).unwrap();
            if v.shape != [n_kv * head_dim, hidden] {
                bail!("rotate: {vk} has shape {:?}, expected [{}, {hidden}]", v.shape, n_kv * head_dim);
            }
            // Rows of each head: (d, hidden) blocks, rotated along d.
            v.v.par_chunks_mut(head_dim * hidden).for_each(|blk| {
                let mut b = blk.to_vec();
                rot_out(&mut b, head_dim, hidden, &s2);
                blk.copy_from_slice(&b);
            });
            if let Some(b) = f.get_mut(&format!("{attn}.v_proj.bias")) {
                rot_in(&mut b.v, &s2);
            }
            let ok = format!("{attn}.o_proj.weight");
            get(&f, &ok)?;
            rot_in(&mut f.get_mut(&ok).unwrap().v, &s2); // columns of each head: runs of d
        }
        for r in qkv.iter().chain(&gu) {
            rot_in(&mut f.get_mut(&format!("{r}.weight")).unwrap().v, &s1);
        }
        for wk in [format!("{attn}.o_proj"), format!("{mlp}.down_proj")] {
            let key = format!("{wk}.weight");
            get(&f, &key)?;
            let t = f.get_mut(&key).unwrap();
            let (rows, cols) = (t.shape[0], t.shape[1]);
            rot_out(&mut t.v, rows, cols, &s1);
            if let Some(b) = f.get_mut(&format!("{wk}.bias")) {
                rot_in(&mut b.v, &s1);
            }
        }
    }
    rot_in(&mut f.get_mut(emb_key).unwrap().v, &s1);
    rot_in(&mut f.get_mut("lm_head.weight").unwrap().v, &s1);

    for (k, t) in f {
        w.insert(k, Tensor::from_f32(&t.v, t.dtype, t.shape)?);
    }
    config.insert("tie_word_embeddings".into(), json!(false));
    Ok(json!({"hidden_size": hidden, "head_dim": head_dim, "heads_rotated": heads, "untied": tied}))
}

/// Rotate the model folder `src` into `<dst>/model`.
pub fn rotate_dir(src: &Path, dst: &Path, seed: u64, heads: bool) -> Result<Value> {
    if !src.is_dir() {
        bail!("rotate: {} is not a local model folder (download it first)", src.display());
    }
    let (mut w, mut config) = io::load_model(src)?;
    let info = rotate_weights(&mut w, &mut config, seed, heads)?;
    let model = dst.join("model");
    let total: u64 = w.values().map(|t| t.numel() as u64).sum();
    io::save_dir(&model, &w, &config, total)?;
    io::copy_aux(src, &model)?;
    let mut rec = info.as_object().cloned().unwrap();
    rec.insert("seed".into(), json!(seed));
    rec.insert("kind".into(), json!("hadamard"));
    std::fs::write(dst.join("rotation.json"), serde_json::to_string_pretty(&rec)?)?;
    rec.remove("kind");
    rec.insert("model".into(), json!(model.to_string_lossy()));
    Ok(Value::Object(rec))
}

pub struct RotateStage;

impl Stage for RotateStage {
    fn run(&self, ctx: &mut Context, plan: &Plan) -> Result<Value> {
        let StageConfig::Rotate(cfg) = &plan.stage else { bail!("not a rotate stage") };
        let seed = cfg.seed.unwrap_or(ctx.recipe.seed) as u64;
        let src = ctx.model_path(&plan.model);
        let dst = ctx.stage_dir(&plan.id)?;
        rotate_dir(&src, &dst, seed, cfg.heads)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hadamard_is_orthonormal_and_sylvester() {
        let n = 8;
        let ones = vec![1.0; n];
        let mut rows = vec![];
        for i in 0..n {
            let mut e = vec![0.0; n];
            e[i] = 1.0;
            rotate_vec(&mut e, &ones);
            rows.push(e);
        }
        for i in 0..n {
            for j in 0..n {
                let want = if (i & j).count_ones() % 2 == 0 { 1.0 } else { -1.0 } / (n as f32).sqrt();
                assert!((rows[i][j] - want).abs() < 1e-6);
            }
        }
        // Rotating twice with the same signs (H symmetric): v Q Q^T = v when undone by hand.
        let s = signs(n, 7, 1);
        let mut v: Vec<f32> = (0..n).map(|x| x as f32 - 3.5).collect();
        let orig = v.clone();
        rotate_vec(&mut v, &s);
        rotate_vec(&mut v, &ones); // v Q H/sqrt(n) = v diag(s)
        for i in 0..n {
            assert!((v[i] * s[i] - orig[i]).abs() < 1e-5);
        }
    }

    #[test]
    fn signs_match_python() {
        // python -c "from mlx_recover.stages.rotate import signs; print(signs(12, 123, 1))"
        let want = [-1, 1, -1, -1, 1, 1, 1, -1, 1, 1, 1, -1];
        let got: Vec<i32> = signs(12, 123, 1).iter().map(|x| *x as i32).collect();
        assert_eq!(got, want);
    }
}
