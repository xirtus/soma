//! `quantize_mixed`: per-layer affine quantization driven by bit rules and an optional measured
//! plan, producing a directory stock `mlx_lm.load` (and Zebra) can read.

use super::affine as quant;
use super::io::{round_to, rounder, Tensor, Weights};
use super::Params;
use anyhow::{bail, Result};
use safetensors::Dtype;
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;

fn is_float(d: Dtype) -> bool {
    matches!(d, Dtype::F32 | Dtype::F16 | Dtype::BF16)
}

/// Modules `mlx_lm` would quantize (those with `to_quantized`), told apart by tensor layout:
/// `nn.Linear` / `nn.Embedding` (2-D weight) and `SwitchLinear` (3-D, stacked experts).
/// Expects MLX tensor names, i.e. a model already in mlx_lm layout (HF dense models already are).
pub fn quantizable(w: &Weights) -> Vec<String> {
    w.iter()
        .filter_map(|(k, t)| {
            let p = k.strip_suffix(".weight")?;
            let ok = is_float(t.dtype)
                && (t.shape.len() == 2
                    || (t.shape.len() == 3 && (p.contains("switch_mlp") || p.contains("experts"))));
            (ok && !w.contains_key(&format!("{p}.scales"))).then(|| p.to_string())
        })
        .collect()
}

/// Quantize then dequantize, in the weight's dtype (`_qdq` in plan_bits).
pub fn qdq(t: &Tensor, p: Params) -> Result<Vec<f32>> {
    if !quant::BITS.contains(&p.bits) {
        bail!("unsupported bits {} (expected one of {:?})", p.bits, quant::BITS);
    }
    if p.group_size == 0 {
        bail!("group_size must be > 0");
    }
    #[cfg(feature = "mlx")]
    if super::mlxk::enabled() {
        return super::mlxk::qdq(t, p);
    }
    let cols = *t.shape.last().ok_or_else(|| anyhow::anyhow!("cannot quantize a scalar tensor"))?;
    if cols == 0 || cols % p.group_size != 0 || (cols * p.bits as usize) % 32 != 0 {
        bail!("cannot quantize {cols} columns with bits {} and group_size {}", p.bits, p.group_size);
    }
    let (pk, mut s, mut b) = quant::quantize(&t.to_f32()?, cols, p.bits, p.group_size);
    round_to(&mut s, t.dtype);
    round_to(&mut b, t.dtype);
    Ok(quant::dequantize(&pk, &s, &b, cols, p.bits, p.group_size, rounder(t.dtype)))
}

/// Replace `<path>.weight` by its codes and add `.scales` / `.biases` in the weight's dtype.
pub fn quantize_layer(w: &mut Weights, path: &str, p: Params) -> Result<()> {
    let key = format!("{path}.weight");
    let t = w.remove(&key).ok_or_else(|| anyhow::anyhow!("{path}: missing weight"))?;
    if !quant::BITS.contains(&p.bits) || p.group_size == 0 {
        w.insert(key, t);
        bail!("invalid quantization params for {path}: bits={} group_size={}", p.bits, p.group_size);
    }
    let cols = match t.shape.last().copied() {
        Some(c) => c,
        None => {
            w.insert(key, t);
            bail!("{path}: cannot quantize a scalar tensor");
        }
    };
    if cols == 0 || cols % p.group_size != 0 || (cols * p.bits as usize) % 32 != 0 {
        w.insert(key, t);
        bail!("{path}: {cols} columns cannot be quantized with bits {} and group_size {}", p.bits, p.group_size);
    }
    #[cfg(feature = "mlx")]
    if super::mlxk::enabled() {
        let (q, s, b) = super::mlxk::quantize(&t, p)?;
        w.insert(key, q);
        w.insert(format!("{path}.scales"), s);
        w.insert(format!("{path}.biases"), b);
        return Ok(());
    }
    let (pk, s, b) = quant::quantize(&t.to_f32()?, cols, p.bits, p.group_size);
    let lead = &t.shape[..t.shape.len() - 1];
    let shape = |last: usize| lead.iter().copied().chain([last]).collect::<Vec<_>>();
    w.insert(key, Tensor::from_u32(&pk, shape(cols * p.bits as usize / 32)));
    w.insert(format!("{path}.scales"), Tensor::from_f32(&s, t.dtype, shape(cols / p.group_size))?);
    w.insert(format!("{path}.biases"), Tensor::from_f32(&b, t.dtype, shape(cols / p.group_size))?);
    Ok(())
}

/// Dequantize a quantized layer back to a bf16 weight (`dequantize_where_rules_differ`).
pub fn dequantize_layer(w: &mut Weights, path: &str, p: Params) -> Result<()> {
    if !quant::BITS.contains(&p.bits) || p.group_size == 0 {
        bail!("invalid quantization params for {path}: bits={} group_size={}", p.bits, p.group_size);
    }
    let pk = w.remove(&format!("{path}.weight")).ok_or_else(|| anyhow::anyhow!("{path}: missing weight"))?;
    let s = w.remove(&format!("{path}.scales")).ok_or_else(|| anyhow::anyhow!("{path}: missing scales"))?;
    let b = w.remove(&format!("{path}.biases"));
    #[cfg(feature = "mlx")]
    if super::mlxk::enabled() {
        let t = super::mlxk::dequantize_bf16(&pk, &s, b.as_ref(), p)?;
        w.insert(format!("{path}.weight"), t);
        return Ok(());
    }
    let cols = pk.shape.last().ok_or_else(|| anyhow::anyhow!("{path}: cannot dequantize a scalar tensor"))? * 32 / p.bits as usize;
    let out_dtype = s.dtype;
    let sv = s.to_f32()?;
    let bv = match b {
        Some(b) => b.to_f32()?,
        None => vec![0.0; sv.len()],
    };
    // Output keeps the scales' dtype, as the Python stage now does.
    let mut out = quant::dequantize(&pk.to_u32()?, &sv, &bv, cols, p.bits, p.group_size, rounder(out_dtype));
    round_to(&mut out, out_dtype);
    let mut shape = pk.shape.clone();
    *shape.last_mut().unwrap() = cols;
    w.insert(format!("{path}.weight"), Tensor::from_f32(&out, out_dtype, shape)?);
    Ok(())
}

fn layer_params(q: &Map<String, Value>, path: &str) -> Params {
    let src = q.get(path).and_then(|v| v.as_object()).unwrap_or(q);
    Params {
        bits: src.get("bits").and_then(|v| v.as_u64()).unwrap_or(4) as u32,
        group_size: src.get("group_size").and_then(|v| v.as_u64()).unwrap_or(64) as usize,
    }
}

pub struct Report {
    pub quant_map: BTreeMap<String, Params>,
    pub bits_per_weight: f64,
    pub total_parameters: u64,
    pub requantized: Vec<String>,
}

/// How `quantize_mixed` picks each layer's precision.
pub struct Settings<'a> {
    pub default_bits: u32,
    pub group_size: usize,
    pub requantize: bool,
    /// `QuantizeMixed.resolve` (wrapped by `with_bit_plan` when a plan is set). None = keep float.
    pub resolve: &'a dyn Fn(&str) -> Option<Params>,
}

pub fn run(w: &mut Weights, config: &mut Map<String, Value>, cfg: &Settings) -> Result<Report> {
    if !quant::BITS.contains(&cfg.default_bits) {
        bail!("default_bits {} is not one of {:?}", cfg.default_bits, quant::BITS);
    }
    if cfg.group_size == 0 {
        bail!("group_size must be > 0");
    }
    let had_quantization_config = config.contains_key("quantization_config");
    let mut requantized = vec![];
    let existing = config
        .get("quantization")
        .and_then(|v| v.as_object())
        .or_else(|| config.get("quantization_config").and_then(|v| v.as_object()))
        .cloned();
    let mut qcfg = match existing {
        Some(mut q) => {
            if !cfg.requantize {
                bail!("model is already quantized. Use a float model, or set requantize to re-quantize the layers whose rules ask for a different precision.");
            }
            let paths: Vec<String> =
                w.keys().filter_map(|k| k.strip_suffix(".scales").map(String::from)).collect();
            for p in paths {
                let cur = layer_params(&q, &p);
                let mode_affine = q.get(&p).and_then(|v| v.get("mode")).or(q.get("mode")).and_then(|v| v.as_str()).unwrap_or("affine") == "affine";
                match (cfg.resolve)(&p) {
                    Some(want) if !(want == cur && mode_affine) => {
                        dequantize_layer(w, &p, cur)?;
                        q.remove(&p);
                        requantized.push(p);
                    }
                    None => {
                        dequantize_layer(w, &p, cur)?;
                        q.remove(&p);
                        requantized.push(p);
                    }
                    _ => {}
                }
            }
            if requantized.is_empty() {
                bail!("requantize is set but no rule differs from the current precision");
            }
            q
        }
        None => {
            let mut q = Map::new();
            q.insert("group_size".into(), json!(cfg.group_size));
            q.insert("bits".into(), json!(cfg.default_bits));
            q.insert("mode".into(), json!("affine"));
            q
        }
    };

    for p in quantizable(w) {
        let Some(params) = (cfg.resolve)(&p) else { continue };
        if !quant::BITS.contains(&params.bits) {
            bail!("{p}: unsupported bits {}", params.bits);
        }
        if params.group_size == 0 {
            bail!("{p}: group_size must be > 0");
        }
        let Some(cols) = w[&format!("{p}.weight")].shape.last().copied() else {
            continue;
        };
        if cols == 0 || cols % params.group_size != 0 {
            continue;
        }
        if (cols * params.bits as usize) % 32 != 0 {
            continue;
        }
        quantize_layer(w, &p, params)?;
        qcfg.insert(p.clone(), json!({"bits": params.bits, "group_size": params.group_size, "mode": "affine"}));
    }
    config.insert("quantization".into(), Value::Object(qcfg.clone()));
    if had_quantization_config || config.contains_key("quantization_config") {
        config.insert("quantization_config".into(), Value::Object(qcfg.clone()));
    }

    // quant_map + bits per weight, as mlx_lm's compute_bits_per_weight counts them.
    let mut quant_map = BTreeMap::new();
    let (mut bytes, mut params) = (0u64, 0u64);
    for (k, t) in w.iter() {
        bytes += t.data.len() as u64;
        let path = k.strip_suffix(".weight");
        match path.filter(|p| w.contains_key(&format!("{p}.scales"))) {
            Some(p) => {
                let lp = layer_params(&qcfg, p);
                quant_map.insert(p.to_string(), lp);
                params += t.numel() as u64 * 32 / lp.bits as u64;
            }
            None if k.ends_with(".scales") || k.ends_with(".biases") && w.contains_key(&k.replace(".biases", ".scales")) => {}
            None => params += t.numel() as u64,
        }
    }
    let bits_per_weight = if params > 0 { bytes as f64 * 8.0 / params as f64 } else { 0.0 };
    Ok(Report { quant_map, bits_per_weight, total_parameters: params, requantized })
}
