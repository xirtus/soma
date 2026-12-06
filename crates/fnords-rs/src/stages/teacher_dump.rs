// SPDX-License-Identifier: Apache-2.0
//! `teacher_dump`: write the teacher's top-k logits to disk so the teacher never
//! shares memory with a student. Same layout and index.json as the Python stage.

use crate::mlx::{self, data, model::Model, teacher};
use crate::recipe::StageConfig;
use crate::stage::{Context, Plan, Stage};
use anyhow::{bail, Result};
use serde_json::{json, Value};

pub struct TeacherDump;

impl Stage for TeacherDump {
    fn run(&self, ctx: &mut Context, plan: &Plan) -> Result<Value> {
        let StageConfig::TeacherDump(cfg) = &plan.stage else { bail!("teacher_dump: wrong config") };
        mlx::limit_cache();
        let dir = mlx::model_dir(ctx, &plan.model)?;
        let model = Model::load(&dir)?;
        let s = mlx::calibration(ctx, &dir)?;
        let d = &ctx.recipe.data;
        let out = ctx.stage_dir(&plan.id)?.join("targets");
        let scratch = ctx.stage_dir(&plan.id)?.join("scratch");
        let log = |m: &str| ctx.log(m);
        let held = mlx::heldout(ctx, &dir)?;
        let splits: [(&str, &[data::Row]); 4] = [("valid", &s.valid), ("test", &s.test), ("train", &s.train), ("heldout", &held)];
        let (bs, ml) = (d.batch_size as usize, d.max_seq_length as usize);
        let layerwise = teacher::use_layerwise(&dir);
        let mut meta = if layerwise {
            teacher::dump_layerwise(model, &splits, bs, ml, ctx.recipe.seed, cfg.top_k as i32, &cfg.dtype, &out, &scratch, &log)?
        } else {
            teacher::dump(&model, &splits, bs, ml, ctx.recipe.seed, cfg.top_k as i32, &cfg.dtype, &out, &log)?
        };
        let full = json!({
            "fingerprint": data::fingerprint(&s.train, &s.valid, d, ctx.recipe.seed),
            "top_k": meta["top_k"],
            "dtype": meta["dtype"],
            "batches": meta["batches"],
            "teacher": ctx.model_path(&plan.model).to_string_lossy(),
        });
        let mut full = full;
        if !held.is_empty() {
            full["heldout_fingerprint"] = json!(data::heldout_fingerprint(&held));
        }
        teacher::write_json(&out.join("index.json"), &full)?;
        meta = full;
        let mut r = json!({"targets": out.to_string_lossy(), "mode": if layerwise { "layerwise" } else { "whole" }});
        r.as_object_mut().unwrap().extend(meta.as_object().unwrap().clone());
        Ok(r)
    }
}
