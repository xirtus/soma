// SPDX-License-Identifier: Apache-2.0
//! Disk-backed teacher top-k logits. Same layout as `mlx_lm.dwq --target-dir` and the
//! Python `teacher_dump` stage: `<dir>/{valid,test,train}/<i:010>.safetensors` holding
//! `logits` (top-k values) and `indices` (their token ids), plus `index.json`.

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
            let logits = mlx_rs::stop_gradient(model.forward(&none, &b.inputs())?)?;
            let (top, idx) = top_k(&logits, k)?;
            k_used = *top.shape().last().unwrap();
            let top = top.as_dtype(dt)?;
            mlx_rs::transforms::eval([&top, &idx])?;
            Array::save_safetensors([("logits", &top), ("indices", &idx)], None, dir.join(format!("{i:010}.safetensors")))
                .map_err(|e| anyhow!("save teacher batch: {e}"))?;
        }
        log(&format!("teacher_dump: {split}: {} batches in {:.1}s", bs.len(), t0.elapsed().as_secs_f64()));
        counts.insert(split.to_string(), json!(bs.len()));
    }
    Ok(json!({"top_k": k_used, "dtype": dtype, "batches": counts}))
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
