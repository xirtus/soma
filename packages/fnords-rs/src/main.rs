//! fnords-lora: the Fnords `recover_lora` stage in Rust on mlx-rs.
//!
//! Trains LoRA adapters on the low-bit linears of an MLX quantized model against a disk-backed
//! top-k teacher dump, on batches exported by `scripts/export_batches.py`, and writes the adapter
//! in stock mlx-lm format plus a report.json comparable with `scripts/bench_python.py`'s.

mod loss;
mod model;

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{bail, Context};
use clap::Parser;
use mlx_rs::error::Exception;
use mlx_rs::ops::indexing::IndexOp;
use mlx_rs::transforms::{eval, value_and_grad_with_argnums};
use mlx_rs::{memory, random, Array};
use serde_json::json;

use model::{Lora, Model};

#[derive(Parser, Debug, Clone)]
#[command(
    version,
    about = "Selective LoRA recovery against a teacher dump (Rust port of Fnords recover_lora)"
)]
struct Args {
    /// MLX quantized model dir (config.json + model*.safetensors)
    #[arg(long)]
    model: PathBuf,
    /// Exported batches dir (scripts/export_batches.py): {train,valid}/{i:010d}.safetensors
    #[arg(long)]
    batches: PathBuf,
    /// Teacher dump targets dir (teacher_dump stage): {train,valid}/{i:010d}.safetensors + index.json
    #[arg(long)]
    teacher: PathBuf,
    /// Output dir; the adapter goes to <out>/adapter
    #[arg(long)]
    out: PathBuf,
    #[arg(long, default_value_t = 8)]
    rank: i32,
    #[arg(long, default_value_t = 2.0)]
    scale: f32,
    #[arg(long, default_value_t = 0.0)]
    dropout: f32,
    #[arg(long, default_value_t = 2e-5)]
    lr: f32,
    #[arg(long, default_value_t = 1)]
    epochs: usize,
    /// Only quantized layers with bits <= this get an adapter
    #[arg(long, default_value_t = 3)]
    max_bits: i32,
    /// Glob(s) on module paths (fnmatch semantics); default "*"
    #[arg(long = "match", num_args = 1.., default_values_t = vec!["*".to_string()])]
    matches: Vec<String>,
    /// Distillation temperature (the Python RecoverLora stage defaults to 2.0)
    #[arg(long, default_value_t = 2.0)]
    temperature: f32,
    #[arg(long, default_value_t = 0.0)]
    ce_weight: f32,
    #[arg(long, default_value_t = 123)]
    seed: u64,
    /// Keep the adapter even if validation KL got worse
    #[arg(long)]
    keep_if_worse: bool,
    #[arg(long)]
    report: PathBuf,
    /// Start from these LoRA weights (adapters.safetensors layout) instead of a fresh init. The
    /// fresh init is always written to <out>/adapter_init.safetensors, so passing that file to
    /// bench_python.py --init-adapter gives both implementations the same starting point.
    #[arg(long)]
    init_adapter: Option<PathBuf>,
}

/// Python's `fnmatch.fnmatchcase`: `*`, `?`, `[seq]`, `[!seq]`; `*` also matches dots.
fn fnmatch(path: &str, pat: &str) -> bool {
    glob::Pattern::new(pat).map(|p| p.matches(path)).unwrap_or(false)
}

/// `recover_lora.select_targets`.
fn select_targets(model: &Model, max_bits: i32, globs: &[String]) -> Vec<String> {
    model
        .quant_map()
        .into_iter()
        .filter(|(p, q)| q.bits <= max_bits && globs.iter().any(|g| fnmatch(p, g)))
        .map(|(p, _)| p)
        .collect() // BTreeMap order == Python's sorted()
}

fn batch_files(dir: &Path, split: &str) -> anyhow::Result<Vec<(usize, PathBuf)>> {
    let d = dir.join(split);
    let mut v = Vec::new();
    for e in std::fs::read_dir(&d).with_context(|| format!("reading {}", d.display()))? {
        let p = e?.path();
        if p.extension().is_some_and(|x| x == "safetensors") {
            let i: usize = p
                .file_stem()
                .unwrap()
                .to_string_lossy()
                .parse()
                .context("batch file name")?;
            v.push((i, p));
        }
    }
    v.sort();
    Ok(v)
}

struct Batch {
    x: Array,
    y: Array,
    mask: Array,
    t_logits: Array,
    ids: Array,
}

fn load_batch(path: &Path, teacher: &Path, split: &str, i: usize) -> anyhow::Result<Batch> {
    let mut b = Array::load_safetensors(path)?;
    let tokens = b.remove("tokens").context("batch file without `tokens`")?;
    let lengths = b.remove("lengths").context("batch file without `lengths`")?;
    let tpath = teacher.join(split).join(format!("{i:010}.safetensors"));
    let mut t = Array::load_safetensors(&tpath).with_context(|| format!("loading {}", tpath.display()))?;
    let x = tokens.index((.., ..-1));
    let y = tokens.index((.., 1..));
    let mask = loss::token_mask(x.shape()[1], &lengths)?;
    Ok(Batch {
        x,
        y,
        mask,
        t_logits: t.remove("logits").context("teacher file without `logits`")?,
        ids: t.remove("indices").context("teacher file without `indices`")?,
    })
}

/// `ops.evaluate` over exported batches: ppl, KL vs teacher (T = 1), top-1 agreement.
fn evaluate(model: &Model, lora: &Lora, args: &Args, split: &str) -> anyhow::Result<serde_json::Value> {
    let (mut nll, mut ntok, mut kl, mut agree) = (0f64, 0f64, 0f64, 0f64);
    for (i, path) in batch_files(&args.batches, split)? {
        let b = load_batch(&path, &args.teacher, split, i)?;
        let logits = model.forward(&b.x, lora)?;
        let n = b.mask.sum(None)?;
        let ce = loss::ce_sum(&logits, &b.y, &b.mask)?;
        let klv = loss::distill_loss(&logits, &b.t_logits, &b.ids, &b.mask, 1.0)?.multiply(&n)?;
        let ag = loss::top1_agree(&logits, &b.t_logits, &b.ids, &b.mask)?;
        eval([&ce, &n, &klv, &ag])?;
        drop(logits);
        nll += ce.item_cast::<f32>() as f64;
        ntok += n.item_cast::<f32>() as f64;
        kl += klv.item_cast::<f32>() as f64;
        agree += ag.item_cast::<f32>() as f64;
    }
    if ntok == 0.0 {
        bail!("no {split} batches in {}", args.batches.display());
    }
    Ok(json!({
        "ppl": (nll / ntok).exp(),
        "tokens": ntok as i64,
        "kl": kl / ntok,
        "top1_agreement": agree / ntok,
    }))
}

/// mlx.optimizers.Adam with its defaults (betas 0.9/0.999, eps 1e-8, no bias correction).
struct Adam {
    lr: f32,
    m: Vec<Array>,
    v: Vec<Array>,
}

impl Adam {
    fn new(lr: f32, params: &[Array]) -> anyhow::Result<Self> {
        let z = |p: &Array| mlx_rs::ops::zeros_like(p);
        Ok(Adam {
            lr,
            m: params.iter().map(z).collect::<Result<_, _>>()?,
            v: params.iter().map(z).collect::<Result<_, _>>()?,
        })
    }

    fn update(&mut self, params: &mut [Array], grads: &[Array]) -> Result<(), Exception> {
        let (b1, b2, eps) = (0.9f32, 0.999f32, 1e-8f32);
        for (k, g) in grads.iter().enumerate() {
            let m = self.m[k]
                .multiply(Array::from_f32(b1))?
                .add(g.multiply(Array::from_f32(1.0 - b1))?)?;
            let v = self.v[k]
                .multiply(Array::from_f32(b2))?
                .add(g.square()?.multiply(Array::from_f32(1.0 - b2))?)?;
            let step = m
                .multiply(Array::from_f32(self.lr))?
                .divide(v.sqrt()?.add(Array::from_f32(eps))?)?;
            params[k] = params[k].subtract(&step)?;
            self.m[k] = m;
            self.v[k] = v;
        }
        Ok(())
    }
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    let t_start = Instant::now();

    // ops.limit_cache: cap MLX's buffer cache (FNORDS_CACHE_GB, default 1).
    let cache_gb: f64 = std::env::var("FNORDS_CACHE_GB")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1.0);
    memory::set_cache_limit((cache_gb * (1u64 << 30) as f64) as usize)?;
    random::seed(args.seed)?;

    let mut model = Model::load(&args.model)?;
    let meta = args.batches.join("meta.json");
    let index = args.teacher.join("index.json");
    if meta.exists() && index.exists() {
        let a: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&meta)?)?;
        let b: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&index)?)?;
        if a["fingerprint"] != b["fingerprint"] {
            bail!(
                "batches ({}) and teacher dump ({}) were computed on different calibration batches",
                a["fingerprint"],
                b["fingerprint"]
            );
        }
    }

    let targets = select_targets(&model, args.max_bits, &args.matches);
    if targets.is_empty() {
        bail!(
            "no quantized layers at or below {} bits match {:?}",
            args.max_bits,
            args.matches
        );
    }
    if targets.contains(&model.embed_tokens.path) {
        bail!(
            "{} is selected (quantized at <= {} bits) but LoRA on embeddings is not ported; exclude it with --match",
            model.embed_tokens.path,
            args.max_bits
        );
    }
    eprintln!(
        "[fnords-lora] {} model, {} LoRA targets",
        model.model_type,
        targets.len()
    );

    let t0 = Instant::now();
    let before = evaluate(&model, &Lora::NONE, &args, "valid")?;
    let eval_before_s = t0.elapsed().as_secs_f64();
    eprintln!("[fnords-lora] before: {before}");

    let mut params = model.attach_lora(&targets, args.rank)?;
    if let Some(init) = &args.init_adapter {
        let mut w = Array::load_safetensors(init).with_context(|| format!("loading {}", init.display()))?;
        for (i, t) in targets.iter().enumerate() {
            for (j, suffix) in ["lora_a", "lora_b"].iter().enumerate() {
                let key = format!("{t}.{suffix}");
                let a = w
                    .remove(&key)
                    .with_context(|| format!("{} has no {key}", init.display()))?;
                if a.shape() != params[2 * i + j].shape() {
                    bail!(
                        "{key}: shape {:?} != expected {:?}",
                        a.shape(),
                        params[2 * i + j].shape()
                    );
                }
                params[2 * i + j] = a.as_dtype(mlx_rs::Dtype::Float32)?;
            }
        }
    }
    eval(params.iter())?;
    let lora_names: Vec<String> = targets
        .iter()
        .flat_map(|t| [format!("{t}.lora_a"), format!("{t}.lora_b")])
        .collect();
    std::fs::create_dir_all(&args.out)?;
    Array::save_safetensors(
        lora_names.iter().zip(params.iter()),
        None,
        args.out.join("adapter_init.safetensors"),
    )?;
    let n_train: usize = params.iter().map(Array::size).sum();
    let n = params.len();

    let (scale, dropout, temperature, ce_weight) = (args.scale, args.dropout, args.temperature, args.ce_weight);
    let model_ref = &model;
    let loss_fn = move |a: &[Array]| -> Result<Vec<Array>, Exception> {
        let (p, rest) = a.split_at(n);
        let (x, y, t_logits, ids, mask) = (&rest[0], &rest[1], &rest[2], &rest[3], &rest[4]);
        let lora = Lora {
            params: p,
            scale,
            dropout,
            train: true,
        };
        let logits = model_ref.forward(x, &lora)?;
        let mut l = loss::distill_loss(&logits, t_logits, ids, mask, temperature)?;
        if ce_weight != 0.0 {
            let ce = loss::ce_sum(&logits, y, mask)?.divide(mask.sum(None)?)?;
            l = l.add(ce.multiply(Array::from_f32(ce_weight))?)?;
        }
        Ok(vec![l])
    };
    let argnums: Vec<i32> = (0..n as i32).collect();
    let mut grad_fn = value_and_grad_with_argnums(loss_fn, &argnums[..]);
    let mut opt = Adam::new(args.lr, &params)?;

    let mut losses = Vec::new();
    let mut step_times = Vec::new();
    let (mut real_tokens, mut padded_tokens) = (0f64, 0usize);
    memory::reset_peak_memory()?;
    let t0 = Instant::now();
    for _ in 0..args.epochs {
        for (i, path) in batch_files(&args.batches, "train")? {
            let ts = Instant::now();
            let b = load_batch(&path, &args.teacher, "train", i)?;
            let mut inputs = params.clone();
            inputs.extend([
                b.x.clone(),
                b.y.clone(),
                b.t_logits.clone(),
                b.ids.clone(),
                b.mask.clone(),
            ]);
            let (vals, grads) = grad_fn(&inputs)?;
            drop(inputs);
            opt.update(&mut params, &grads)?;
            drop(grads);
            let ntok = b.mask.sum(None)?;
            eval(params.iter().chain(&opt.m).chain(&opt.v).chain([&vals[0], &ntok]))?;
            let l = vals[0].item_cast::<f32>();
            losses.push(l);
            real_tokens += ntok.item_cast::<f32>() as f64;
            padded_tokens += b.x.size();
            step_times.push(ts.elapsed().as_secs_f64());
            if losses.len() % 10 == 0 {
                eprintln!("[fnords-lora] step {} loss {l:.5}", losses.len());
            }
        }
    }
    drop(grad_fn);
    let train_s = t0.elapsed().as_secs_f64();
    let peak_train = memory::peak_memory()?;

    let t0 = Instant::now();
    let lora = Lora {
        params: &params,
        scale: args.scale,
        dropout: args.dropout,
        train: false,
    };
    let after = evaluate(&model, &lora, &args, "valid")?;
    let eval_after_s = t0.elapsed().as_secs_f64();
    eprintln!("[fnords-lora] after: {after}");
    let (kl_before, kl_after) = (before["kl"].as_f64().unwrap(), after["kl"].as_f64().unwrap());
    let improved = kl_after < kl_before;

    let lora_cfg = json!({"rank": args.rank, "scale": args.scale, "dropout": args.dropout, "keys": targets});
    let mut adapter = serde_json::Value::Null;
    if improved || args.keep_if_worse {
        let dir = args.out.join("adapter");
        std::fs::create_dir_all(&dir)?;
        Array::save_safetensors(
            lora_names.iter().zip(params.iter()),
            None,
            dir.join("adapters.safetensors"),
        )?;
        std::fs::write(
            dir.join("adapter_config.json"),
            serde_json::to_string_pretty(
                &json!({"fine_tune_type": "lora", "num_layers": 0, "lora_parameters": lora_cfg}),
            )?,
        )?;
        adapter = json!(dir.to_string_lossy());
    } else {
        eprintln!("[warn] KL went {kl_before:.4} -> {kl_after:.4}; adapter discarded");
    }

    let steps = losses.len();
    let report = json!({
        "impl": "rust",
        "mlx_rs_version": "0.34.0",
        "platform": format!("{}-{}", std::env::consts::OS, std::env::consts::ARCH),
        "model": args.model,
        "config": {
            "rank": args.rank, "scale": args.scale, "dropout": args.dropout, "lr": args.lr,
            "epochs": args.epochs, "max_bits": args.max_bits, "match": args.matches,
            "temperature": args.temperature, "ce_weight": args.ce_weight, "seed": args.seed,
            "keep_if_worse": args.keep_if_worse, "init_adapter": args.init_adapter, "batches": args.batches, "teacher": args.teacher, "out": args.out,
        },
        "targets": targets.len(),
        "trainable_params": n_train,
        "steps": steps,
        "train_tokens": real_tokens as i64,
        "train_tokens_padded": padded_tokens,
        "train_time_s": train_s,
        "tokens_per_sec": if train_s > 0.0 { real_tokens / train_s } else { 0.0 },
        "mean_step_s": if steps > 0 { step_times.iter().sum::<f64>() / steps as f64 } else { 0.0 },
        "eval_before_s": eval_before_s,
        "eval_after_s": eval_after_s,
        "peak_memory_train_bytes": peak_train,
        "peak_memory_bytes": memory::peak_memory()?,
        "before": before,
        "after": after,
        "kl_before": kl_before,
        "kl_after": kl_after,
        "improved": improved,
        "adapter": adapter,
        "losses": losses,
        "wall_time_s": t_start.elapsed().as_secs_f64(),
    });
    if let Some(parent) = args.report.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(&args.report, serde_json::to_string_pretty(&report)?)?;
    eprintln!(
        "[fnords-lora] {steps} steps, {:.1} tok/s, peak {:.2} GB, KL {kl_before:.4} -> {kl_after:.4}",
        report["tokens_per_sec"].as_f64().unwrap(),
        peak_train as f64 / 1e9
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fnmatch_like_python() {
        assert!(fnmatch("model.layers.0.mlp.down_proj", "*"));
        assert!(fnmatch("model.layers.0.mlp.down_proj", "*.mlp.*"));
        assert!(!fnmatch("model.layers.0.self_attn.q_proj", "*.mlp.*"));
        assert!(fnmatch(
            "model.layers.12.self_attn.q_proj",
            "model.layers.1?.self_attn.*"
        ));
    }
}

/// mlx-rs seeds its default RNG state with macOS' `mach_approximate_time`. On a Linux dev box
/// (CPU-only `cargo build`/`cargo test`) that symbol doesn't exist; provide it. Never built on macOS.
#[cfg(not(target_os = "macos"))]
#[no_mangle]
pub extern "C" fn mach_approximate_time() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0)
}
