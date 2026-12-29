//! `package`: emit a `<name>.craft/` bundle (soma.craft/0.2, see CONTRACT.md).
//!
//! A craft is the unfused adapter pinned to the exact quantized base it was trained on. The
//! quantized base is not a craft: its tree hash goes to `base.json` so it can be published and
//! referenced. When the covering gate ran the eval suite against a baseline gate that also ran
//! it, a self-attested receipt is written into the craft's `receipts/` (outside the craft hash).

use crate::contract::{self, content_hash, hash_bytes};
use crate::receipt::{build_receipt, ReceiptInput};
use crate::stage::{Context, Plan, Stage};
use crate::stages::gate::has_signal;
use crate::StageConfig;
use anyhow::{bail, Context as _, Result};
use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};

pub const TOOL: &str = concat!("fnords-rs ", env!("CARGO_PKG_VERSION"));

/// Every gate must have passed, and one must have measured exactly what we ship. Returns
/// the gates' summaries and the id of the covering gate.
fn gate_check(ctx: &Context, plan: &Plan, adapter: Option<&str>, allow_failed: bool) -> Result<(Vec<Value>, Option<String>)> {
    let mut gates = Vec::new();
    let mut covering = None;
    for p in ctx.plans.iter().filter(|p| p.kind() == "validate_gate") {
        let res = ctx.result(&p.id);
        let passed = res["passed"].as_bool().unwrap_or(false);
        let mut g = json!({"id": p.id, "model": p.model, "passed": passed});
        if let Some(m) = res["metrics"].as_object() {
            for (k, v) in m {
                g[k] = v.clone();
            }
        }
        gates.push(g);
        if passed && p.model == plan.model && res["adapter"].as_str() == adapter {
            covering = Some(p.id.clone());
        }
    }
    if allow_failed {
        return Ok((gates, covering));
    }
    let failed: Vec<&str> = gates.iter().filter(|g| g["passed"] != json!(true)).filter_map(|g| g["id"].as_str()).collect();
    if !failed.is_empty() {
        bail!("package: gates did not pass: {failed:?}");
    }
    if covering.is_none() {
        bail!("package: no validate_gate ran on the final model + adapter; add a validate_gate as the last stage before package");
    }
    Ok((gates, covering))
}

/// TOML has no null: drop nulls everywhere (Python's tomli_w would refuse them).
fn strip_nulls(v: &mut Value) {
    match v {
        Value::Object(o) => {
            o.retain(|_, x| !x.is_null());
            o.values_mut().for_each(strip_nulls);
        }
        Value::Array(a) => {
            a.retain(|x| !x.is_null());
            a.iter_mut().for_each(strip_nulls);
        }
        _ => {}
    }
}

fn copy_dir(src: &Path, dst: &Path) -> Result<()> {
    std::fs::create_dir_all(dst)?;
    for f in ["adapters.safetensors", "adapter_config.json"] {
        std::fs::copy(src.join(f), dst.join(f)).with_context(|| format!("copying {}", src.join(f).display()))?;
    }
    Ok(())
}

/// Module paths a craft may not adapt: contract v0.2 rule `lora-targets` allows only the
/// seven projections, so every runtime can serve the craft (Zebra refuses anything else).
pub fn non_projection(paths: &[String]) -> Vec<String> {
    paths.iter().filter(|p| !soma_core::contract::LORA_TARGETS.contains(&p.rsplit('.').next().unwrap_or(""))).cloned().collect()
}

pub struct PackageStage;

impl Stage for PackageStage {
    fn run(&self, ctx: &mut Context, plan: &Plan) -> Result<Value> {
        let StageConfig::Package(cfg) = &plan.stage else { bail!("not a package stage") };
        let recipe = &ctx.recipe;
        let model_dir = ctx.model_path(&plan.model);
        if plan.model == "base" || !model_dir.is_dir() {
            bail!("package: needs a model produced by this recipe (quantize_mixed or later)");
        }
        let adapter: Option<String> = plan.adapter.as_ref().and_then(|a| ctx.result(a)["adapter"].as_str().map(String::from));
        let (gates, covering) = gate_check(ctx, plan, adapter.as_deref(), cfg.allow_failed_gates)?;

        let config: Value = serde_json::from_str(&std::fs::read_to_string(model_dir.join("config.json"))?)?;
        let bpw = ctx.plans.iter().rev().filter(|p| p.kind() == "quantize_mixed").find_map(|p| ctx.result(&p.id)["bits_per_weight"].as_f64());
        let base = json!({
            "model_id": cfg.base_id.clone().unwrap_or_else(|| format!("local/{}-{}", recipe.name, plan.model)),
            "hash": contract::base_hash(&model_dir)?,
            "quantization": bpw.map(|b| format!("mlx-mixed-{b:.2}bpw")).unwrap_or_else(|| "mlx".into()),
        });
        let mut base_report = base.clone();
        base_report["path"] = json!(model_dir.to_string_lossy());
        base_report["upstream"] = json!(recipe.base);
        base_report["has_craft"] = json!(adapter.is_some());
        std::fs::write(ctx.workdir.join("base.json"), serde_json::to_string_pretty(&base_report)?)?;
        let Some(adapter) = adapter else {
            ctx.log(&format!("[info] {}: no adapter survived recovery, so there is no craft; wrote base.json only", plan.id));
            return Ok(json!({"craft": null, "base": base}));
        };

        let out = cfg.out.as_ref().map(PathBuf::from).unwrap_or_else(|| ctx.workdir.join(format!("{}.craft", cfg.name)));
        let _ = std::fs::remove_dir_all(&out);
        copy_dir(Path::new(&adapter), &out.join("adapters"))?;
        let recipe_doc = recipe.dump();
        std::fs::write(out.join("recipe.json"), serde_json::to_string_pretty(&recipe_doc)?)?;

        let acfg: Value = serde_json::from_str(&std::fs::read_to_string(out.join("adapters/adapter_config.json"))?)?;
        let lora = &acfg["lora_parameters"];
        let rank = lora["rank"].as_i64().context("adapter_config.json: lora_parameters.rank")?;
        let scale = lora["scale"].as_f64().context("adapter_config.json: lora_parameters.scale")?;
        let keys: Vec<String> = lora["keys"].as_array().context("adapter_config.json: lora_parameters.keys")?.iter().filter_map(|k| k.as_str().map(String::from)).collect();
        let bad = non_projection(&keys);
        if !bad.is_empty() {
            let more = if bad.len() > 4 { format!(" and {} more", bad.len() - 4) } else { String::new() };
            bail!(
                "package: the adapter targets {:?}{more}; a soma.craft/0.2 may only adapt {} (CONTRACT.md v0.2 F). Keep recover_lora on the transformer blocks, e.g. `match: [\"*_proj\"]`, and run it again",
                &bad[..bad.len().min(4)],
                soma_core::contract::LORA_TARGETS.join(", ")
            );
        }
        let files: Vec<Value> = contract::craft_files(&out)?
            .into_iter()
            .map(|(p, size, hash)| {
                let role = match p.as_str() {
                    "adapters/adapters.safetensors" => "weights",
                    "adapters/adapter_config.json" => "config",
                    _ => "doc",
                };
                json!({"path": p, "size": size, "hash": hash, "role": role})
            })
            .collect();
        let mut per_stage = Map::new();
        for p in ctx.plans.iter().filter(|p| !matches!(p.kind(), "validate_gate" | "package")) {
            if let Some(r) = ctx.entry(&p.id).and_then(|e| e["result"].as_object()) {
                let nums: Map<String, Value> = r.iter().filter(|(_, v)| v.is_number() || v.is_boolean()).map(|(k, v)| (k.clone(), v.clone())).collect();
                per_stage.insert(p.id.clone(), Value::Object(nums));
            }
        }
        let mut doc = json!({
            "schema": "soma.craft/0.2",
            "name": cfg.name,
            "version": cfg.version,
            "kind": "lora",
            "description": cfg.description.clone().unwrap_or_else(|| format!("Low-bit recovery adapter for {} ({})", recipe.base, base["quantization"].as_str().unwrap())),
            "license": cfg.license,
            "created_at": contract::now_utc(),
            "base": base,
            "adapter": {
                "format": "mlx-lora",
                "rank": rank,
                // mlx-lm multiplies the update by `scale`; alpha is the PEFT-style equivalent.
                "alpha": scale * rank as f64,
                "target_modules": keys,
                "layers": "selective",
                "fused": false,
            },
            "files": files,
            "provenance": {
                "method": "fnords-distill-recovery",
                "recipe_hash": hash_bytes(contract::canonical(&recipe_doc)?.as_bytes()),
                "data": recipe.data.hf.clone().unwrap_or_else(|| "local calibration text (not included)".into()),
                "tool": TOOL,
            },
            "ext": {"fnords": {
                "upstream_base": recipe.base,
                "model_type": config["model_type"].as_str().unwrap_or(""),
                "stages": per_stage,
                "gates": gates,
            }},
        });
        if let Some(a) = &cfg.author {
            doc["provenance"]["author"] = json!(a);
        }
        if !cfg.domains.is_empty() {
            doc["router"] = json!({"domains": cfg.domains});
        }
        strip_nulls(&mut doc);
        let text = toml::to_string(&doc).context("writing craft.toml")?;
        std::fs::write(out.join("craft.toml"), text)?;
        let base_hash = doc["base"]["hash"].as_str().unwrap().to_string();
        let craft_hash = contract::verify_craft(&out, &base_hash).context("the craft just written does not verify")?;
        // Hash what was parsed back, so the hash is the one every reader computes.
        debug_assert_eq!(craft_hash, content_hash(&doc).unwrap_or_default());

        let mut receipts = Vec::new();
        if let Some(gid) = &covering {
            if let Some(r) = self_receipt(ctx, gid, &doc, &craft_hash)? {
                let dir = out.join("receipts");
                std::fs::create_dir_all(&dir)?;
                let f = dir.join(format!("{}.self.json", r["suite"]["id"].as_str().unwrap_or("suite")));
                std::fs::write(&f, serde_json::to_string_pretty(&r)?)?;
                receipts.push(json!(f.to_string_lossy()));
            }
        }
        Ok(json!({"craft": out.to_string_lossy(), "craft_hash": craft_hash, "base": doc["base"], "receipts": receipts}))
    }
}

/// A self-attested receipt from the covering gate's suite report and its baseline gate's.
fn self_receipt(ctx: &Context, gate_id: &str, craft: &Value, craft_hash: &str) -> Result<Option<Value>> {
    let Some(gp) = ctx.plans.iter().find(|p| p.id == gate_id) else { return Ok(None) };
    let StageConfig::ValidateGate(g) = &gp.stage else { return Ok(None) };
    let (Some(suite), Some(bid)) = (&g.suite, &gp.baseline) else { return Ok(None) };
    let read = |id: &str| -> Option<Value> {
        let f = ctx.workdir.join("stages").join(id).join("eval_report.json");
        serde_json::from_str(&std::fs::read_to_string(f).ok()?).ok()
    };
    let (Some(cand), Some(base_rep)) = (read(gate_id), read(bid)) else { return Ok(None) };
    // A receipt carries the reports' own metrics; if every suite metric is 0 it attests nothing.
    let gate_metrics = |id: &str| ctx.result(id)["metrics"].as_object().cloned();
    let raw_metrics = |r: &Value| -> Map<String, Value> {
        r["metrics"].as_object().map(|m| m.iter().map(|(k, v)| (format!("suite/{k}"), v.clone())).collect()).unwrap_or_default()
    };
    let signal = match (gate_metrics(gate_id), gate_metrics(bid)) {
        (Some(c), Some(b)) => has_signal(&c, Some(&b)),
        _ => {
            let (c, b) = (raw_metrics(&cand), raw_metrics(&base_rep));
            has_signal(&c, Some(&b))
        }
    };
    if !signal {
        return Ok(None);
    }
    let r = build_receipt(ReceiptInput {
        subject: json!({"kind": "craft", "name": craft["name"], "version": craft["version"], "hash": craft_hash}),
        base: craft["base"].clone(),
        baseline_report: &base_rep,
        candidate_report: &cand,
        primary_metric: &suite.primary_metric,
        min_delta: suite.min_delta,
        max_regression: suite.max_regression,
        verifier_id: TOOL,
        level: "self",
        issued_at: contract::now_utc(),
        reproduce: Some(json!({"command": format!("fnords run recipe.json  # from this craft; recipe_hash {}", craft["provenance"]["recipe_hash"].as_str().unwrap_or(""))})),
    })?;
    Ok(Some(r))
}

#[cfg(test)]
mod tests {
    use super::non_projection;

    #[test]
    fn a_craft_may_only_adapt_the_seven_projections() {
        let ok: Vec<String> = ["model.layers.0.self_attn.q_proj", "model.layers.3.mlp.down_proj", "model.layers.1.mlp.switch_mlp.gate_proj", "q_proj"].iter().map(|s| s.to_string()).collect();
        assert!(non_projection(&ok).is_empty());
        let bad: Vec<String> = ["model.embed_tokens", "lm_head", "model.layers.0.mlp.gate"].iter().map(|s| s.to_string()).collect();
        assert_eq!(non_projection(&[ok, bad.clone()].concat()), bad);
    }
}
