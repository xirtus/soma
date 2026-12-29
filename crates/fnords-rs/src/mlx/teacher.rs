// SPDX-License-Identifier: Apache-2.0
//! Disk-backed teacher top-k logits. Same layout as `mlx_lm.dwq --target-dir` and the
//! Python `teacher_dump` stage: `<dir>/{valid,test,train}/<i:010>.safetensors` holding
//! `logits` (top-k values) and `indices` (their token ids), plus `index.json`.

use super::chunk;
use super::data::{batches, Row};
use super::model::{Model, Overrides};
use anyhow::{anyhow, bail, Result};
use mlx_rs::ops::argpartition_axis;
use mlx_rs::ops::indexing::{take_along_axis, IndexOp};
use mlx_rs::{Array, Dtype};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

pub fn parse_dtype(s: &str) -> Result<Dtype> {
    Ok(match s {
        "float16" => Dtype::Float16,
        "bfloat16" => Dtype::Bfloat16,
        "float32" => Dtype::Float32,
        _ => bail!("teacher_dump dtype {s:?}: use float16, bfloat16 or float32"),
    })
}

/// Top-k (values, ids) of `logits` along the last axis.
pub fn top_k(logits: &Array, k: i32) -> Result<(Array, Array)> {
    let v = *logits.shape().last().unwrap();
    let k = k.min(v);
    let idx = argpartition_axis(logits, v - k, -1)?;
    let idx = idx.index((mlx_rs::ops::indexing::Ellipsis, (v - k)..));
    let top = take_along_axis(logits, &idx, -1)?;
    Ok((top, idx))
}

/// Run `model` over every split and write its top-k logits. Returns the `index.json` contents.
#[allow(clippy::too_many_arguments)]
pub fn dump(
    model: &Model,
    splits: &[(&str, &[Row])],
    batch_size: usize,
    max_seq_length: usize,
    seed: i64,
    k: i32,
    dtype: &str,
    out: &Path,
    log: &dyn Fn(&str),
) -> Result<Value> {
    let dt = parse_dtype(dtype)?;
    let none = Overrides::new();
    if out.exists() {
        std::fs::remove_dir_all(out)?;
    }
    std::fs::create_dir_all(out)?;
    let mut counts = serde_json::Map::new();
    let mut k_used = k;
    for (split, data) in splits {
        if data.is_empty() {
            continue;
        }
        let dir = out.join(split);
        std::fs::create_dir_all(&dir)?;
        let bs = batches(data, batch_size, max_seq_length, seed)?;
        let t0 = std::time::Instant::now();
        for (i, b) in bs.iter().enumerate() {
            let x = b.inputs();
            let h = mlx_rs::stop_gradient(&model.hidden(&none, &x)?)?;
            k_used = head_top_k(model, &h, k, dt, &dir.join(format!("{i:010}.safetensors")))?;
        }
        log(&format!("teacher_dump: {split}: {} batches in {:.1}s", bs.len(), t0.elapsed().as_secs_f64()));
        counts.insert(split.to_string(), json!(bs.len()));
    }
    Ok(json!({"top_k": k_used, "dtype": dtype, "batches": counts}))
}

/// Top-k of `model.head(h)` for hidden states `h` `[B, T, H]`, a chunk of tokens at a time
/// (`chunk::logit_chunk`), saved as one `[B, T, k]` dump file. Returns k.
fn head_top_k(model: &Model, h: &Array, k: i32, dt: Dtype, path: &Path) -> Result<i32> {
    let none = Overrides::new();
    let (b, t) = (h.shape()[0], h.shape()[1]);
    let hf = chunk::flat(h)?;
    hf.eval()?;
    let (mut tops, mut idxs) = (Vec::new(), Vec::new());
    for (a, e) in chunk::spans(hf.shape()[0]) {
        let logits = model.head(&none, &chunk::rows(&hf, a, e))?;
        let (top, idx) = top_k(&logits, k)?;
        let top = top.as_dtype(dt)?;
        mlx_rs::transforms::eval([&top, &idx])?;
        tops.push(top);
        idxs.push(idx);
    }
    let kk = *tops[0].shape().last().unwrap();
    let top = mlx_rs::ops::concatenate(&tops, 0)?.reshape(&[b, t, kk])?;
    let idx = mlx_rs::ops::concatenate(&idxs, 0)?.reshape(&[b, t, kk])?;
    mlx_rs::transforms::eval([&top, &idx])?;
    Array::save_safetensors([("logits", &top), ("indices", &idx)], None, path).map_err(|e| anyhow!("save teacher batch: {e}"))?;
    Ok(kk)
}

/// Whether to dump layerwise: `FNORDS_LAYERWISE` = 1 / 0 / auto (default; on when the weights
/// in `dir` exceed `FNORDS_LAYERWISE_GB`, default 4).
pub fn use_layerwise(dir: &Path) -> bool {
    match std::env::var("FNORDS_LAYERWISE").unwrap_or_default().to_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => true,
        "0" | "false" | "no" | "off" => false,
        _ => {
            let gb: f64 = std::env::var("FNORDS_LAYERWISE_GB").ok().and_then(|s| s.parse().ok()).unwrap_or(4.0);
            let bytes: u64 = std::fs::read_dir(dir)
                .map(|rd| {
                    rd.filter_map(|e| e.ok())
                        .filter(|e| e.path().extension().is_some_and(|x| x == "safetensors"))
                        .filter_map(|e| e.metadata().ok().map(|m| m.len()))
                        .sum()
                })
                .unwrap_or(0);
            bytes as f64 > gb * (1u64 << 30) as f64
        }
    }
}

/// `dump`, with one transformer block resident at a time: every batch's hidden state goes
/// through block 0 and is written to `scratch`, then block 1, and so on; each block's weights
/// are dropped once used. Writes the same files as `dump`.
#[allow(clippy::too_many_arguments)]
pub fn dump_layerwise(
    mut model: Model,
    splits: &[(&str, &[Row])],
    batch_size: usize,
    max_seq_length: usize,
    seed: i64,
    k: i32,
    dtype: &str,
    out: &Path,
    scratch: &Path,
    log: &dyn Fn(&str),
) -> Result<Value> {
    let dt = parse_dtype(dtype)?;
    let none = Overrides::new();
    if out.exists() {
        std::fs::remove_dir_all(out)?;
    }
    std::fs::create_dir_all(out)?;
    std::fs::create_dir_all(scratch)?;
    let mut files: Vec<(String, usize, PathBuf)> = Vec::new();
    for (split, data) in splits {
        if data.is_empty() {
            continue;
        }
        for (i, b) in batches(data, batch_size, max_seq_length, seed)?.iter().enumerate() {
            let h = model.embed_tokens(&none, &b.inputs())?;
            let f = scratch.join(format!("{split}-{i:010}.safetensors"));
            Array::save_safetensors([("h", &h)], None, &f).map_err(|e| anyhow!("save scratch: {e}"))?;
            files.push((split.to_string(), i, f));
        }
    }
    let t0 = std::time::Instant::now();
    for l in 0..model.cfg.layers {
        for (_, _, f) in &files {
            let h = load_h(f)?;
            let h = model.block(&none, l, &h)?;
            h.eval()?;
            Array::save_safetensors([("h", &h)], None, f).map_err(|e| anyhow!("save scratch: {e}"))?;
        }
        model.drop_under(&format!("model.layers.{l}"));
        let _ = mlx_rs::memory::clear_cache();
    }
    log(&format!("teacher_dump: layerwise: {} blocks over {} batches in {:.1}s", model.cfg.layers, files.len(), t0.elapsed().as_secs_f64()));
    let mut counts = serde_json::Map::new();
    let mut k_used = k;
    for (split, i, f) in &files {
        let dir = out.join(split);
        std::fs::create_dir_all(&dir)?;
        let h = model.final_norm(&none, &load_h(f)?)?;
        k_used = head_top_k(&model, &h, k, dt, &dir.join(format!("{i:010}.safetensors")))?;
        let c = counts.entry(split.clone()).or_insert(json!(0));
        *c = json!(c.as_u64().unwrap_or(0) + 1);
    }
    std::fs::remove_dir_all(scratch).ok();
    Ok(json!({"top_k": k_used, "dtype": dtype, "batches": counts}))
}

fn load_h(f: &Path) -> Result<Array> {
    let mut t = Array::load_safetensors(f).map_err(|e| anyhow!("{}: {e}", f.display()))?;
    t.remove("h").ok_or_else(|| anyhow!("{}: no h", f.display()))
}

/// Reader for a dump written by either implementation.
pub struct Teacher {
    pub path: PathBuf,
    pub meta: Value,
}

impl Teacher {
    pub fn open(path: impl Into<PathBuf>) -> Result<Teacher> {
        let path = path.into();
        let meta = serde_json::from_str(&std::fs::read_to_string(path.join("index.json"))?)?;
        Ok(Teacher { path, meta })
    }

    pub fn check(&self, fingerprint: &str) -> Result<()> {
        if self.meta["fingerprint"].as_str() != Some(fingerprint) {
            bail!(
                "teacher dump at {} was computed on different calibration batches \
                 (data, batch_size, max_seq_length or seed changed); re-run teacher_dump",
                self.path.display()
            );
        }
        Ok(())
    }

    /// (top-k logits, token ids) of batch `i` of `split`.
    pub fn get(&self, split: &str, i: usize) -> Result<(Array, Array)> {
        let f = self.path.join(split).join(format!("{i:010}.safetensors"));
        let mut t = Array::load_safetensors(&f).map_err(|e| anyhow!("{}: {e}", f.display()))?;
        let l = t.remove("logits").ok_or_else(|| anyhow!("{}: no logits", f.display()))?;
        let i = t.remove("indices").ok_or_else(|| anyhow!("{}: no indices", f.display()))?;
        Ok((l, i))
    }
}

/// Python `json.dumps(v, indent=1)` layout, for index.json.
pub fn write_json(path: &Path, v: &Value) -> Result<()> {
    let mut buf = Vec::new();
    let fmt = serde_json::ser::PrettyFormatter::with_indent(b" ");
    let mut ser = serde_json::Serializer::with_formatter(&mut buf, fmt);
    serde::Serialize::serialize(v, &mut ser)?;
    std::fs::write(path, buf)?;
    Ok(())
}
