// SPDX-License-Identifier: Apache-2.0
//! `recover_lora`: selective LoRA on the low-bit layers against the teacher dump.
//! Never fused; the adapter ships beside the untouched base in mlx-lm format.

use crate::mlx::{self, data, dwq, lora, model::{Model, Overrides}, teacher::{self, Teacher}};
use crate::recipe::StageConfig;
use crate::stage::{Context, Plan, Stage};
use anyhow::{anyhow, bail, Result};
use serde_json::{json, Value};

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
        if targets.iter().any(|t| t.ends_with("embed_tokens")) {
            bail!("recover_lora: the embedding is selected (<= {} bits) but LoRA on embeddings is not ported; exclude it with `match`", cfg.max_bits);
        }
        if cfg.dropout != 0.0 {
            bail!("recover_lora: dropout is not supported in the Rust backend yet");
        }
        let (bs, ml) = (d.batch_size as usize, d.max_seq_length as usize);
        let none = Overrides::new();
        let _ = mlx_rs::memory::reset_peak_memory();
        let before = dwq::evaluate(&model, &none, &s.valid, bs, ml, seed, Some(&teacher), "valid")?;
        model.lora_scale = cfg.scale as f32;
        let init = lora::init_params(&model, &targets, cfg.rank as i32, seed as u64)?;
        let n_train: usize = init.iter().map(|(_, a)| a.size()).sum();
        let lcfg = lora::LoraConfig {
            rank: cfg.rank as i32,
            scale: cfg.scale as f32,
            epochs: cfg.epochs,
            learning_rate: cfg.learning_rate as f32,
            temperature: cfg.temperature as f32,
            ce_weight: cfg.ce_weight as f32,
            batch_size: bs,
            max_seq_length: ml,
            seed,
        };
        let log = |m: &str| ctx.log(m);
        let res = lora::train(&model, init, &s.train, &teacher, &lcfg, &log)?;
        let o: Overrides = res.params.iter().map(|(k, a)| (k.as_str(), a)).collect();
        let after = dwq::evaluate(&model, &o, &s.valid, bs, ml, seed, Some(&teacher), "valid")?;
        let peak = mlx_rs::memory::peak_memory().unwrap_or(0) as f64 / 1e9;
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
        let out = ctx.stage_dir(&plan.id)?.join("adapter");
        std::fs::create_dir_all(&out)?;
        Array_save(&res.params, &out.join("adapters.safetensors"))?;
        let lp = json!({"rank": cfg.rank, "scale": cfg.scale, "dropout": cfg.dropout, "keys": targets});
        teacher::write_json(&out.join("adapter_config.json"), &json!({"fine_tune_type": "lora", "num_layers": 0, "lora_parameters": lp}))?;
        result["adapter"] = json!(out.to_string_lossy());
        Ok(result)
    }
}

#[allow(non_snake_case)]
fn Array_save(params: &[(String, mlx_rs::Array)], path: &std::path::Path) -> Result<()> {
    mlx_rs::Array::save_safetensors(params.iter().map(|(k, a)| (k.as_str(), a)), None, path).map_err(|e| anyhow!("save adapter: {e}"))
}
