// SPDX-License-Identifier: Apache-2.0
//! `backend::Measure` on the MLX backend: the gate's built-in metrics, as Python's
//! `validate_gate` computes them (held-out `test` split when there is one, else `valid`).

use super::{calibration, data, dwq, model::{Model, Overrides}, teacher::Teacher};
use crate::backend::Measure;
use crate::stage::{Context, Plan};
use anyhow::{anyhow, Result};
use serde_json::{json, Map, Value};
use std::path::Path;

pub struct MlxMeasure;

impl Measure for MlxMeasure {
    fn measure(&self, ctx: &Context, _plan: &Plan, model: &Path, adapter: Option<&Path>, teacher: Option<&Value>) -> Result<Map<String, Value>> {
        super::limit_cache();
        let dir = data::resolve_model_path(&model.to_string_lossy())?;
        let mut m = Model::load(&dir)?;
        if let Some(a) = adapter {
            m.load_adapter(a)?;
        }
        let s = calibration(ctx, &dir)?;
        let d = &ctx.recipe.data;
        let seed = ctx.recipe.seed;
        let t = match teacher {
            Some(v) => {
                let p = v["targets"].as_str().ok_or_else(|| anyhow!("teacher result has no targets"))?;
                let t = Teacher::open(p)?;
                t.check(&data::fingerprint(&s.train, &s.valid, d, seed))?;
                Some(t)
            }
            None => None,
        };
        let has_test = t.as_ref().map_or(true, |t| t.meta["batches"].get("test").and_then(|x| x.as_u64()).unwrap_or(0) > 0);
        let split = if !s.test.is_empty() && has_test { "test" } else { "valid" };
        let rows = if split == "test" { &s.test } else { &s.valid };
        let e = dwq::evaluate(&m, &Overrides::new(), rows, d.batch_size as usize, d.max_seq_length as usize, seed, t.as_ref(), split)?;
        let mut out = Map::new();
        out.insert("ppl".into(), json!(e.ppl));
        out.insert("tokens".into(), json!(e.tokens));
        if t.is_some() {
            out.insert("kl".into(), json!(e.kl));
            out.insert("top1_agreement".into(), json!(e.top1_agreement));
        }
        out.insert("bits_per_weight".into(), json!((m.bits_per_weight() * 1e4).round() / 1e4));
        out.insert("eval_split".into(), json!(split));
        let held = super::heldout(ctx, &dir)?;
        if !held.is_empty() {
            if let Some(t) = &t {
                if t.meta["heldout_fingerprint"].as_str() != Some(data::heldout_fingerprint(&held).as_str()) {
                    return Err(anyhow!("{}: the teacher was not dumped on these data.heldout rows; re-run it", _plan.id));
                }
            }
            let h = dwq::evaluate(&m, &Overrides::new(), &held, d.batch_size as usize, d.max_seq_length as usize, seed, t.as_ref(), "heldout")?;
            out.insert("heldout_ppl".into(), json!(h.ppl));
            out.insert("heldout_tokens".into(), json!(h.tokens));
            if t.is_some() {
                out.insert("heldout_kl".into(), json!(h.kl));
                out.insert("heldout_top1_agreement".into(), json!(h.top1_agreement));
            }
        }
        Ok(out)
    }
}
