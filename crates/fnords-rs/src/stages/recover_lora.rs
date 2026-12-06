// SPDX-License-Identifier: Apache-2.0
//! `recover_lora`: selective LoRA on the low-bit layers against the teacher dump.
//! Never fused; the adapter ships beside the untouched base in mlx-lm format.

use crate::mlx::{self, data, dwq, lora, model::{Model, Overrides}, teacher::{self, Teacher}};
use crate::recipe::StageConfig;
use crate::stage::{Context, Plan, Stage};
use anyhow::{anyhow, bail, Result};
use serde_json::{json, Value};
use std::path::Path;

pub struct RecoverLora;

impl Stage for RecoverLora {
    fn run(&self, ctx: &mut Context, plan: &Plan) -> Result<Value> {
        let StageConfig::RecoverLora(cfg) = &plan.stage else { bail!("recover_lora: wrong config") };
        mlx::limit_cache();
        let src = mlx::model_dir(ctx, &plan.model)?;
        let mut model = Model::load(&src)?;
        let s = mlx::calibration(ctx, &src)?;
        let d = ctx.recipe.data.clone();
        let seed = ctx.recipe.seed;
        let tid = plan.teacher.as_deref().ok_or_else(|| anyhow!("recover_lora: no teacher_dump before this stage"))?;
        let targets_dir = ctx.result(tid)["targets"].as_str().ok_or_else(|| anyhow!("recover_lora: teacher {tid} has no targets"))?.to_string();
        let teacher = Teacher::open(targets_dir)?;
        teacher.check(&data::fingerprint(&s.train, &s.valid, &d, seed))?;

        let targets = lora::select_targets(&model, cfg.max_bits as i32, &cfg.match_)?;
        if targets.is_empty() {
            ctx.log(&format!("[warn] {}: no quantized layers at or below {} bits; nothing to train", plan.id, cfg.max_bits));
            return Ok(json!({"adapter": null, "targets": 0}));
        }
        // Fail before training, not at the package stage: a craft may only adapt the seven
        // projections (contract v0.2).
        let bad = crate::stages::package::non_projection(&targets);
        if !bad.is_empty() && ctx.plans.iter().any(|p| p.kind() == "package") {
            bail!("{}: LoRA would go on {:?}, which a craft may not adapt (CONTRACT.md v0.2 F). Add `match: [\"*_proj\"]` to this stage, or drop the package stage", plan.id, &bad[..bad.len().min(4)]);
        }
        if targets.iter().any(|t| t.ends_with("embed_tokens")) {
            bail!("recover_lora: the embedding is selected (<= {} bits) but LoRA on embeddings is not ported; exclude it with `match`", cfg.max_bits);
        }
        let (bs, ml) = (d.batch_size as usize, d.max_seq_length as usize);
        let none = Overrides::new();
        let _ = mlx_rs::memory::reset_peak_memory();
        let before = dwq::evaluate(&model, &none, &s.valid, bs, ml, seed, Some(&teacher), "valid")?;
        model.lora_scale = cfg.scale as f32;
        let mut init = lora::init_params(&model, &targets, cfg.rank as i32, seed as u64)?;
        // FNORDS_LORA_INIT=<adapters.safetensors layout>: start from saved matrices instead, so
        // this run and a Python run (which honours the same variable) share a starting point.
        let init_from = std::env::var("FNORDS_LORA_INIT").ok().filter(|v| !v.is_empty());
        if let Some(f) = &init_from {
            init = lora::load_init(Path::new(f), &init)?;
            ctx.log(&format!("{}: LoRA start loaded from {f}", plan.id));
        }
        let dir = ctx.stage_dir(&plan.id)?;
        lora::save(&init, &dir.join("adapter_init.safetensors"))?;
        let n_train: usize = init.iter().map(|(_, a)| a.size()).sum();
        let lcfg = lora::LoraConfig {
            epochs: cfg.epochs,
            learning_rate: cfg.learning_rate as f32,
            temperature: cfg.temperature as f32,
            ce_weight: cfg.ce_weight as f32,
            batch_size: bs,
            max_seq_length: ml,
            seed,
        };
        let log = |m: &str| ctx.log(m);
        let peak_eval = mlx_rs::memory::peak_memory().unwrap_or(0);
        model.lora_dropout = cfg.dropout as f32;
        let res = lora::train(&model, init, &s.train, &teacher, &lcfg, &log);
        model.lora_dropout = 0.0;
        let res = res?;
        // Per-step numbers, in the same file and schema as the Python stage writes.
        let steps = res.losses.len();
        let train_log = json!({
            "backend": "rust-mlx",
            "init_from": init_from,
            "steps": steps,
            "losses": res.losses,
            "step_seconds": res.step_seconds,
            "train_tokens": res.train_tokens,
            "train_seconds": res.seconds,
            "tokens_per_sec": if res.seconds > 0.0 { res.train_tokens as f64 / res.seconds } else { 0.0 },
            "peak_memory_train_bytes": res.peak_memory_bytes,
        });
        teacher::write_json(&dir.join("train_log.json"), &train_log)?;
        let o: Overrides = res.params.iter().map(|(k, a)| (k.as_str(), a)).collect();
        let after = dwq::evaluate(&model, &o, &s.valid, bs, ml, seed, Some(&teacher), "valid")?;
        let peak = mlx_rs::memory::peak_memory().unwrap_or(0).max(peak_eval).max(res.peak_memory_bytes as usize) as f64 / 1e9;
        let improved = after.kl < before.kl;
        let mut result = json!({
            "targets": targets.len(),
            "trainable_params": n_train,
            "kl_before": before.kl,
            "kl_after": after.kl,
            "improved": improved,
            "adapter": null,
            "train_seconds": res.seconds,
            "peak_memory_gb": peak,
            "backend": "rust-mlx",
        });
        if !improved && !cfg.keep_if_worse {
            ctx.log(&format!("[warn] {}: KL went {:.4} -> {:.4}; adapter discarded", plan.id, before.kl, after.kl));
            return Ok(result);
        }
        let out = dir.join("adapter");
        std::fs::create_dir_all(&out)?;
        lora::save(&res.params, &out.join("adapters.safetensors"))?;
        let lp = json!({"rank": cfg.rank, "scale": cfg.scale, "dropout": cfg.dropout, "keys": targets});
        teacher::write_json(&out.join("adapter_config.json"), &json!({"fine_tune_type": "lora", "num_layers": 0, "lora_parameters": lp}))?;
        result["adapter"] = json!(out.to_string_lossy());
        Ok(result)
    }
}
