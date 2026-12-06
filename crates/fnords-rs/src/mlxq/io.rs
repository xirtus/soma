//! Safetensors I/O laid out the way `mlx_lm` reads and writes it: a model directory with
//! `config.json`, one `model.safetensors` (or `model-0000i-of-0000n.safetensors` shards plus an
//! index), metadata `{"format": "mlx"}`, quantized layers as `<path>.weight` (u32 codes),
//! `<path>.scales` and `<path>.biases`.

use anyhow::{bail, Context, Result};
use half::{bf16, f16};
use safetensors::{tensor::TensorView, Dtype, SafeTensors};
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

#[derive(Clone, Debug)]
pub struct Tensor {
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    pub data: Vec<u8>,
}

impl Tensor {
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    pub fn to_f32(&self) -> Result<Vec<f32>> {
        let d = &self.data;
        Ok(match self.dtype {
            Dtype::F32 => d.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
            Dtype::BF16 => d.chunks_exact(2).map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32()).collect(),
            Dtype::F16 => d.chunks_exact(2).map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32()).collect(),
            other => bail!("not a float tensor: {other:?}"),
        })
    }

    pub fn from_f32(v: &[f32], dtype: Dtype, shape: Vec<usize>) -> Result<Tensor> {
        let data = match dtype {
            Dtype::F32 => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            Dtype::BF16 => v.iter().flat_map(|x| bf16::from_f32(*x).to_le_bytes()).collect(),
            Dtype::F16 => v.iter().flat_map(|x| f16::from_f32(*x).to_le_bytes()).collect(),
            other => bail!("cannot store floats as {other:?}"),
        };
        Ok(Tensor { dtype, shape, data })
    }

    pub fn from_u32(v: &[u32], shape: Vec<usize>) -> Tensor {
        Tensor { dtype: Dtype::U32, shape, data: v.iter().flat_map(|x| x.to_le_bytes()).collect() }
    }

    pub fn to_u32(&self) -> Result<Vec<u32>> {
        if self.dtype != Dtype::U32 {
            bail!("expected u32 codes, got {:?}", self.dtype);
        }
        Ok(self.data.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect())
    }
}

/// The rounding function for a float dtype (identity for f32).
pub fn rounder(dtype: Dtype) -> fn(f32) -> f32 {
    match dtype {
        Dtype::BF16 => |x| bf16::from_f32(x).to_f32(),
        Dtype::F16 => |x| f16::from_f32(x).to_f32(),
        _ => |x| x,
    }
}

/// Round f32 values to what `dtype` stores (round-to-nearest-even), keeping them as f32.
pub fn round_to(v: &mut [f32], dtype: Dtype) {
    match dtype {
        Dtype::BF16 => v.iter_mut().for_each(|x| *x = bf16::from_f32(*x).to_f32()),
        Dtype::F16 => v.iter_mut().for_each(|x| *x = f16::from_f32(*x).to_f32()),
        _ => {}
    }
}

/// Ordered tensor map (sorted by name, as mlx_lm's index is).
pub type Weights = BTreeMap<String, Tensor>;

pub fn load_dir(dir: &Path) -> Result<Weights> {
    let mut files: Vec<_> = fs::read_dir(dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "safetensors"))
        .collect();
    files.sort();
    if files.is_empty() {
        bail!("no .safetensors in {}", dir.display());
    }
    let mut out = Weights::new();
    for f in files {
        let file = fs::File::open(&f)?;
        let mm = unsafe { memmap2::Mmap::map(&file)? };
        let st = SafeTensors::deserialize(&mm).with_context(|| format!("reading {}", f.display()))?;
        for (name, view) in st.tensors() {
            out.insert(
                name,
                Tensor { dtype: view.dtype(), shape: view.shape().to_vec(), data: view.data().to_vec() },
            );
        }
    }
    Ok(out)
}

pub fn read_config(dir: &Path) -> Result<Map<String, Value>> {
    let v: Value = serde_json::from_str(&fs::read_to_string(dir.join("config.json"))?)?;
    v.as_object().cloned().context("config.json is not an object")
}

/// A model's tensors as `mlx_lm.load` sees them, plus its config. Like mlx-lm's `sanitize`, a
/// checkpoint with tied embeddings loses its (unused) `lm_head` tensors: HF Qwen3-0.6B ships
/// one, and quantizing it would leave tensors mlx-lm refuses to load.
pub fn load_model(dir: &Path) -> Result<(Weights, Map<String, Value>)> {
    let mut w = load_dir(dir)?;
    let config = read_config(dir)?;
    if config.get("tie_word_embeddings").and_then(|v| v.as_bool()) == Some(true) {
        w.retain(|k, _| !k.starts_with("lm_head."));
    }
    Ok((w, config))
}

const MAX_SHARD: usize = 5 << 30;

/// Write weights + config like `mlx_lm.utils.save_model` / `save_config`.
pub fn save_dir(dir: &Path, w: &Weights, config: &Map<String, Value>, total_parameters: u64) -> Result<()> {
    fs::create_dir_all(dir)?;
    // Shard in name order with mlx_lm's 5 GB rule.
    let mut shards: Vec<Vec<&String>> = vec![];
    let mut size = 0;
    for (k, t) in w {
        if shards.is_empty() || size + t.data.len() > MAX_SHARD {
            shards.push(vec![]);
            size = 0;
        }
        shards.last_mut().unwrap().push(k);
        size += t.data.len();
    }
    let n = shards.len();
    let mut weight_map = Map::new();
    let meta: std::collections::HashMap<String, String> = [("format".to_string(), "mlx".to_string())].into();
    for (i, names) in shards.iter().enumerate() {
        let fname = if n > 1 { format!("model-{:05}-of-{:05}.safetensors", i + 1, n) } else { "model.safetensors".into() };
        let views: Vec<(String, TensorView)> = names
            .iter()
            .map(|k| {
                let t = &w[*k];
                Ok(((*k).clone(), TensorView::new(t.dtype, t.shape.clone(), &t.data)?))
            })
            .collect::<Result<_>>()?;
        safetensors::serialize_to_file(views, &Some(meta.clone()), &dir.join(&fname))?;
        for k in names {
            weight_map.insert((*k).clone(), json!(fname));
        }
    }
    let total: usize = w.values().map(|t| t.data.len()).sum();
    let index = json!({"metadata": {"total_size": total, "total_parameters": total_parameters}, "weight_map": weight_map});
    fs::write(dir.join("model.safetensors.index.json"), serde_json::to_string_pretty(&index)?)?;

    let mut cfg = config.clone();
    cfg.remove("_name_or_path");
    cfg.remove("vision_config");
    if let Some(q) = cfg.get("quantization").cloned() {
        cfg.insert("quantization_config".into(), q);
    }
    let sorted: BTreeMap<_, _> = cfg.into_iter().collect();
    fs::write(dir.join("config.json"), serde_json::to_string_pretty(&sorted)?)?;
    Ok(())
}

/// Copy tokenizer and other non-weight files (what `tokenizer.save_pretrained` + mlx_lm copy).
pub fn copy_aux(src: &Path, dst: &Path) -> Result<()> {
    for e in fs::read_dir(src)? {
        let p = e?.path();
        let name = p.file_name().unwrap().to_string_lossy().to_string();
        let skip = name.ends_with(".safetensors") || name == "config.json" || name == "model.safetensors.index.json";
        if p.is_file() && !skip {
            fs::copy(&p, dst.join(&name))?;
        }
    }
    Ok(())
}
