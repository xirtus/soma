// SPDX-License-Identifier: Apache-2.0
//! `recover_dwq`: tune quantization scales and biases against the teacher dump.
//! Never hands a worse model downstream: if KL did not improve, the input is copied through.

use crate::mlx::{self, data, dwq, model::{Model, Overrides}, teacher::Teacher};
use crate::recipe::StageConfig;
use crate::stage::{Context, Plan, Stage};
use anyhow::{anyhow, bail, Result};
use mlx_rs::Dtype;
use serde_json::{json, Value};

pub struct RecoverDwq;

fn copy_dir(src: &std::path::Path, dst: &std::path::Path) -> Result<()> {
    std::fs::create_dir_all(dst)?;
    for e in std::fs::read_dir(src)? {
        let p = e?.path();
        if p.is_file() {
            std::fs::copy(&p, dst.join(p.file_name().unwrap()))?;
        }
    }
    Ok(())
}

impl Stage for RecoverDwq {
    fn run(&self, ctx: &mut Context, plan: &Plan) -> Result<Value> {
        let StageConfig::RecoverDwq(cfg) = &plan.stage else { bail!("recover_dwq: wrong config") };
        mlx::limit_cache();
        let src = mlx::model_dir(ctx, &plan.model)?;
        let model = Model::load(&src)?;
        if !model.is_quantized() {
            bail!("recover_dwq: {:?} is not quantized; run quantize_mixed first", plan.model);
        }
        let s = mlx::calibration(ctx, &src)?;
        let d = ctx.recipe.data.clone();
        let seed = ctx.recipe.seed;
        let tid = plan.teacher.as_deref().ok_or_else(|| anyhow!("recover_dwq: no teacher_dump before this stage"))?;
        let targets = ctx.result(tid)["targets"].as_str().ok_or_else(|| anyhow!("recover_dwq: teacher {tid} has no targets"))?.to_string();
        let teacher = Teacher::open(targets)?;
        teacher.check(&data::fingerprint(&s.train, &s.valid, &d, seed))?;
        if cfg.grad_checkpoint && !crate::mlx::chunk::grad_checkpoint_on() {
            ctx.log("[warn] recover_dwq: grad_checkpoint is set but FNORDS_GRAD_CHECKPOINT=0 turns it off");
        }
        let (bs, ml) = (d.batch_size as usize, d.max_seq_length as usize);
        let none = Overrides::new();
        let _ = mlx_rs::memory::reset_peak_memory();
        let before = dwq::evaluate(&model, &none, &s.valid, bs, ml, seed, Some(&teacher), "valid")?;
        let dcfg = dwq::DwqConfig {
            learning_rate: cfg.learning_rate as f32,
            temperature: cfg.temperature as f32,
            batch_size: bs,
            max_seq_length: ml,
            seed,
            dtype: Dtype::Bfloat16,
        };
        let log = |m: &str| ctx.log(m);
        let res = dwq::dwq_quantize(&model, &s.train, &s.valid, &teacher, &dcfg, &log)?;
        let cast: Vec<(String, mlx_rs::Array)> =
            res.params.iter().map(|(k, a)| Ok((k.clone(), a.as_dtype(Dtype::Bfloat16)?))).collect::<Result<_>>()?;
        let o: Overrides = cast.iter().map(|(k, a)| (k.as_str(), a)).collect();
        let after = dwq::evaluate(&model, &o, &s.valid, bs, ml, seed, Some(&teacher), "valid")?;
        let peak = mlx_rs::memory::peak_memory().unwrap_or(0) as f64 / 1e9;
        let out = ctx.stage_dir(&plan.id)?.join("model");
        let improved = after.kl < before.kl;
        let _ = std::fs::remove_dir_all(&out);
        if improved {
            model.save(&out, &res.params, Dtype::Bfloat16)?;
        } else {
            ctx.log(&format!("[warn] {}: KL went {:.4} -> {:.4}; keeping the input model", plan.id, before.kl, after.kl));
            copy_dir(&src, &out)?;
        }
        Ok(json!({
            "kl_before": before.kl,
            "kl_after": after.kl,
            "improved": improved,
            "model": out.to_string_lossy(),
            "ppl_before": before.ppl,
            "ppl_after": after.ppl,
            "top1_before": before.top1_agreement,
            "top1_after": after.top1_agreement,
            "train_tokens": res.train_tokens,
            "train_seconds": res.seconds,
            "peak_memory_gb": peak,
            "backend": "rust-mlx",
        }))
    }
}
