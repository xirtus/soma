// SPDX-License-Identifier: Apache-2.0
//! Calibration data, batching and the dump fingerprint, byte-compatible with
//! `mlx_recover.data` and `mlx_lm.tuner.trainer.iterate_batches`.

use super::rng::Mt19937;
use crate::recipe::DataConfig;
use anyhow::{anyhow, bail, Context as _, Result};
use mlx_rs::Array;
use sha2::{Digest, Sha256};
use std::io::BufRead;
use std::path::{Path, PathBuf};

/// One calibration row: token ids and the prompt offset (always 0 here, as in Python).
pub type Row = (Vec<u32>, usize);

pub struct Splits {
    pub train: Vec<Row>,
    pub valid: Vec<Row>,
    pub test: Vec<Row>,
}

/// A Hub repo id (`Qwen/Qwen3-0.6B`) resolves to its cached snapshot; a path stays a path.
pub fn resolve_model_path(p: &str) -> Result<PathBuf> {
    let path = PathBuf::from(p);
    if path.exists() {
        return Ok(path);
    }
    let hub = std::env::var("HF_HUB_CACHE").map(PathBuf::from).unwrap_or_else(|_| {
        let home = std::env::var("HF_HOME").map(PathBuf::from).unwrap_or_else(|_| {
            PathBuf::from(std::env::var("HOME").unwrap_or_default()).join(".cache/huggingface")
        });
        home.join("hub")
    });
    let repo = hub.join(format!("models--{}", p.replace('/', "--")));
    let rev = std::fs::read_to_string(repo.join("refs/main"))
        .with_context(|| format!("{p} is neither a folder nor in the Hugging Face cache ({})", repo.display()))?;
    Ok(repo.join("snapshots").join(rev.trim()))
}

pub fn load_tokenizer(model: &Path) -> Result<tokenizers::Tokenizer> {
    tokenizers::Tokenizer::from_file(model.join("tokenizer.json")).map_err(|e| anyhow!("tokenizer: {e}"))
}

/// `load_calibration`: same rows, same shuffle, same split sizes.
pub fn load_calibration(cfg: &DataConfig, tok: &tokenizers::Tokenizer, seed: i64) -> Result<Splits> {
    let path = cfg.path.as_ref().ok_or_else(|| anyhow!("data.hf is not supported in Rust yet; run `fnords calib` and set data.path"))?;
    let want = (cfg.num_samples + cfg.num_valid + cfg.num_test) as usize;
    let max_len = cfg.max_seq_length as usize;
    let mut rows: Vec<Row> = Vec::new();
    let f = std::io::BufReader::new(std::fs::File::open(path).with_context(|| format!("calibration data {path}"))?);
    for line in f.lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let row: serde_json::Value = serde_json::from_str(&line)?;
        let text = match row.get("text").and_then(|t| t.as_str()) {
            Some(t) => t,
            None if row.get("messages").is_some() => bail!("chat rows (`messages`) need a chat template; not supported in Rust yet"),
            None => bail!("calibration row has neither `text` nor `messages`"),
        };
        let enc = tok.encode(text, true).map_err(|e| anyhow!("tokenize: {e}"))?;
        let mut ids = enc.get_ids().to_vec();
        ids.truncate(max_len);
        if ids.len() >= 2 {
            rows.push((ids, 0));
        }
        if rows.len() >= want * 2 {
            break;
        }
    }
    let bs = cfg.batch_size as usize;
    if rows.len() < 2 * bs {
        bail!("calibration data has {} usable rows; need at least {}", rows.len(), 2 * bs);
    }
    let perm = Mt19937::new(seed as u32).permutation(rows.len());
    let whole = |n: usize| n - n % bs;
    let n_valid = bs.max(whole((cfg.num_valid as usize).min(rows.len() / 2)));
    let spare = rows.len() as i64 - n_valid as i64 - bs as i64;
    let n_test = whole(((cfg.num_test as i64).min(spare.div_euclid(2))).max(0) as usize);
    let pick = |r: std::ops::Range<usize>| -> Vec<Row> { perm[r.start.min(perm.len())..r.end.min(perm.len())].iter().map(|&i| rows[i].clone()).collect() };
    let valid = pick(0..n_valid);
    let test = pick(n_valid..n_valid + n_test);
    let train = pick(n_valid + n_test..n_valid + n_test + cfg.num_samples as usize);
    Ok(Splits { train, valid, test })
}

/// `load_heldout`: the first `num_test` usable rows of `data.heldout` (whole batches), in file order.
pub fn load_heldout(cfg: &DataConfig, tok: &tokenizers::Tokenizer) -> Result<Vec<Row>> {
    let Some(path) = &cfg.heldout else { return Ok(vec![]) };
    let mut rows: Vec<Row> = Vec::new();
    let f = std::io::BufReader::new(std::fs::File::open(path).with_context(|| format!("data.heldout {path}"))?);
    for line in f.lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let row: serde_json::Value = serde_json::from_str(&line)?;
        let text = row.get("text").and_then(|t| t.as_str()).ok_or_else(|| anyhow!("data.heldout rows need `text` in Rust"))?;
        let mut ids = tok.encode(text, true).map_err(|e| anyhow!("tokenize: {e}"))?.get_ids().to_vec();
        ids.truncate(cfg.max_seq_length as usize);
        if ids.len() >= 2 {
            rows.push((ids, 0));
        }
        if rows.len() >= cfg.num_test as usize {
            break;
        }
    }
    let n = rows.len() - rows.len() % cfg.batch_size as usize;
    rows.truncate(n);
    if rows.is_empty() {
        bail!("data.heldout {path} has fewer than {} usable rows", cfg.batch_size);
    }
    Ok(rows)
}

/// `heldout_fingerprint`: identifies the held-out rows a teacher dump covered.
pub fn heldout_fingerprint(rows: &[Row]) -> String {
    let mut h = Sha256::new();
    for (toks, _) in rows {
        for t in toks {
            h.update((*t as i32).to_le_bytes());
        }
    }
    let hex: String = h.finalize().iter().map(|b| format!("{b:02x}")).collect();
    hex[..16].to_string()
}

/// `fingerprint`: identifies the batches a teacher dump was computed on.
pub fn fingerprint(train: &[Row], valid: &[Row], cfg: &DataConfig, seed: i64) -> String {
    let mut h = Sha256::new();
    h.update(format!("[{}, {}, {}, {}]", cfg.batch_size, cfg.max_seq_length, seed, cfg.num_test).as_bytes());
    for split in [train, valid] {
        for (toks, _) in split {
            for t in toks {
                h.update((*t as i32).to_le_bytes());
            }
        }
        h.update(b"|");
    }
    let hex: String = h.finalize().iter().map(|b| format!("{b:02x}")).collect();
    hex[..16].to_string()
}

/// One padded batch: `tokens` is `[B, W]` int32, `lengths[b]` the real length of row `b`.
pub struct Batch {
    pub tokens: Vec<i32>,
    pub width: usize,
    pub lengths: Vec<usize>,
}

impl Batch {
    pub fn rows(&self) -> usize {
        self.lengths.len()
    }
    /// Inputs `tokens[:, :-1]`.
    pub fn inputs(&self) -> Array {
        let w = self.width - 1;
        let v: Vec<i32> = self.tokens.chunks(self.width).flat_map(|r| r[..w].iter().copied()).collect();
        Array::from_slice(&v, &[self.rows() as i32, w as i32])
    }
    /// Targets `tokens[:, 1:]`.
    pub fn targets(&self) -> Array {
        let v: Vec<i32> = self.tokens.chunks(self.width).flat_map(|r| r[1..].iter().copied()).collect();
        Array::from_slice(&v, &[self.rows() as i32, (self.width - 1) as i32])
    }
    /// `token_mask`: real prediction positions of the inputs, as float32 `[B, W-1]`.
    pub fn mask(&self) -> Array {
        let n = self.width - 1;
        let v: Vec<f32> = self.lengths.iter().flat_map(|&l| (1..=n).map(move |j| if j < l { 1.0 } else { 0.0 })).collect();
        Array::from_slice(&v, &[self.rows() as i32, n as i32])
    }
}

/// `iterate_batches(data, batch_size, max_seq_length, seed=seed)` (one pass, no loop).
pub fn batches(data: &[Row], batch_size: usize, max_seq_length: usize, seed: i64) -> Result<Vec<Batch>> {
    if data.len() < batch_size {
        bail!("dataset must have at least batch_size={batch_size} examples but only has {}", data.len());
    }
    let mut idx: Vec<usize> = (0..data.len()).collect();
    idx.sort_by_key(|&i| data[i].0.len()); // stable, like Python's sorted
    let groups: Vec<&[usize]> = (0..=data.len() - batch_size).step_by(batch_size).map(|i| &idx[i..i + batch_size]).collect();
    let order = Mt19937::new(seed as u32).permutation(groups.len());
    let mut out = Vec::with_capacity(groups.len());
    for g in order {
        let rows: Vec<&Vec<u32>> = groups[g].iter().map(|&j| &data[j].0).collect();
        let longest = rows.iter().map(|r| r.len()).max().unwrap();
        let width = (1 + 32 * longest.div_ceil(32)).min(max_seq_length);
        let mut tokens = vec![0i32; batch_size * width];
        let mut lengths = Vec::with_capacity(batch_size);
        for (b, r) in rows.iter().enumerate() {
            let l = r.len().min(max_seq_length);
            for (t, &id) in r[..l].iter().enumerate() {
                tokens[b * width + t] = id as i32;
            }
            lengths.push(l);
        }
        out.push(Batch { tokens, width, lengths });
    }
    Ok(out)
}
