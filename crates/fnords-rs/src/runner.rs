//! Resolve what each stage reads, resume finished work, write `state.json`.
//! Same plan, digests and state layout as the Python runner.

use crate::pyjson::digest;
use crate::recipe::Recipe;
use crate::stage::{Context, GateFailed, Plan, Registry};
use anyhow::{anyhow, bail, Context as _, Result};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Stage types that produce a model.
pub const MODEL_STAGES: [&str; 3] = ["quantize_mixed", "reap_prune", "recover_dwq"];

pub fn plan(recipe: &Recipe) -> Result<Vec<Plan>> {
    let mut plans: Vec<Plan> = Vec::new();
    let mut digests: HashMap<String, String> = HashMap::new();
    digests.insert("base".into(), digest(&json!([recipe.base, recipe.seed, serde_json::to_value(&recipe.data)?])));
    let mut kinds: HashMap<String, &'static str> = HashMap::new();
    let mut model_of: HashMap<String, String> = HashMap::new();
    let (mut cur_model, mut cur_teacher, mut cur_adapter) = ("base".to_string(), None::<String>, None::<String>);

    for s in &recipe.stages {
        let id = s.id().to_string();
        let model = s.input().map(String::from).unwrap_or_else(|| cur_model.clone());
        if model != "base" && !MODEL_STAGES.contains(&kinds[&model]) {
            bail!("stage {id:?}: input {model:?} does not produce a model");
        }
        let mut p = Plan { id: id.clone(), stage: s.clone(), model: model.clone(), teacher: None, adapter: None, baseline: None, digest: String::new() };
        if let Some(t) = s.teacher() {
            p.teacher = t.map(String::from).or_else(|| cur_teacher.clone());
            if p.teacher.is_none() && s.kind() != "validate_gate" {
                bail!("stage {id:?} needs a teacher_dump stage before it");
            }
            if let Some(t) = &p.teacher {
                if kinds.get(t) != Some(&"teacher_dump") {
                    bail!("stage {id:?}: teacher {t:?} is not a teacher_dump");
                }
            }
        }
        let auto_adapter = || cur_adapter.clone().filter(|a| model_of[a] == model);
        match s {
            crate::recipe::StageConfig::ValidateGate(g) => {
                p.adapter = match g.adapter.as_str() {
                    "auto" => auto_adapter(),
                    "none" => None,
                    a => {
                        if model_of[a] != model {
                            bail!("stage {id:?}: adapter {a:?} was trained on {:?}, not {model:?}", model_of[a]);
                        }
                        Some(a.to_string())
                    }
                };
                p.baseline = g.baseline.clone();
            }
            crate::recipe::StageConfig::Package(_) => p.adapter = auto_adapter(),
            _ => {}
        }
        if let Some(bp) = s.bit_plan() {
            if kinds.get(bp) != Some(&"plan_bits") {
                bail!("stage {id:?}: bit_plan {bp:?} is not a plan_bits stage");
            }
        }
        let mut deps: Vec<Value> = [Some(p.model.as_str()), p.teacher.as_deref(), p.adapter.as_deref(), p.baseline.as_deref(), s.bit_plan()]
            .into_iter()
            .flatten()
            .map(|d| Value::String(digests[d].clone()))
            .collect();
        if s.kind() == "package" {
            deps.extend(plans.iter().filter(|q| q.kind() == "validate_gate").map(|q| Value::String(digests[&q.id].clone())));
        }
        p.digest = digest(&json!([s.dump(), deps]));
        digests.insert(id.clone(), p.digest.clone());
        kinds.insert(id.clone(), s.kind());
        model_of.insert(id.clone(), model.clone());
        plans.push(p);

        match s.kind() {
            k if MODEL_STAGES.contains(&k) => {
                cur_model = id;
                cur_adapter = None;
            }
            "teacher_dump" => cur_teacher = Some(id),
            "recover_lora" => cur_adapter = Some(id),
            _ => {}
        }
    }
    Ok(plans)
}

pub fn workdir_of(recipe: &Recipe, workdir: Option<&Path>) -> PathBuf {
    workdir.map(Path::to_path_buf).or_else(|| recipe.workdir.as_ref().map(PathBuf::from)).unwrap_or_else(|| PathBuf::from(format!("runs/{}", recipe.name)))
}

pub fn load_state(workdir: &Path) -> Result<Value> {
    let f = workdir.join("state.json");
    if f.exists() {
        Ok(serde_json::from_str(&std::fs::read_to_string(f)?)?)
    } else {
        Ok(json!({"stages": {}}))
    }
}

pub fn save_state(ctx: &Context) -> Result<()> {
    std::fs::create_dir_all(&ctx.workdir)?;
    let tmp = ctx.workdir.join("state.json.tmp");
    std::fs::write(&tmp, serde_json::to_string_pretty(&ctx.state)?)?;
    std::fs::rename(tmp, ctx.workdir.join("state.json"))?;
    Ok(())
}

pub struct RunOptions<'a> {
    pub workdir: Option<&'a Path>,
    pub force: bool,
    pub until: Option<&'a str>,
    pub log: Box<dyn Fn(&str)>,
}

impl Default for RunOptions<'_> {
    fn default() -> Self {
        RunOptions { workdir: None, force: false, until: None, log: Box::new(|s| eprintln!("{s}")) }
    }
}

/// Run the recipe. Finished stages whose digest is unchanged are skipped.
/// Build `data.path` from `data.calib` when it does not exist yet; record what was used.
pub fn ensure_calibration(recipe: &Recipe, state: &mut Value, log: &dyn Fn(&str)) -> Result<()> {
    let d = &recipe.data;
    let Some(path) = &d.path else { return Ok(()) };
    let f = std::path::Path::new(path);
    if let Some(c) = &d.calib {
        if !f.exists() {
            log(&format!("[calib] building {path} ({})", c.kind));
            state["calib"] = crate::calib::build_from_config(c, f)?;
        }
    }
    if f.exists() {
        use sha2::Digest;
        let sha = format!("{:x}", sha2::Sha256::digest(std::fs::read(f)?));
        let heldout = match &d.heldout {
            Some(h) => {
                let bytes = std::fs::read(h).with_context(|| format!("data.heldout {h}"))?;
                Some(json!({"path": h, "sha256": format!("{:x}", sha2::Sha256::digest(&bytes))}))
            }
            None => None,
        };
        if !state["calib"].is_object() {
            state["calib"] = json!({});
        }
        // Stage digests cover the recipe, not the bytes of the calibration or held-out files.
        // Different rows make every earlier result stale, so none of it may be skipped or read as done.
        let before = state["calib"]["sha256"].as_str().map(str::to_owned);
        let before_heldout = state["calib"].get("heldout").cloned();
        let has_stages = state["stages"].as_object().is_some_and(|m| !m.is_empty());
        let calib_changed = before.is_some_and(|b| b != sha);
        let heldout_changed = match before_heldout {
            Some(v) => Some(&v) != heldout.as_ref(),
            None => heldout.is_some(),
        };
        if (calib_changed || heldout_changed) && has_stages {
            log(&format!("[calib] {path} or data.heldout changed since the last run: all stages run again"));
            state["stages"] = json!({});
        }
        state["calib"]["sha256"] = json!(sha);
        match &heldout {
            Some(v) => state["calib"]["heldout"] = v.clone(),
            None => {
                if let Some(obj) = state["calib"].as_object_mut() {
                    obj.remove("heldout");
                }
            }
        }
    }
    Ok(())
}

pub fn run(recipe: &Recipe, registry: &Registry, opts: RunOptions) -> Result<Context> {
    let workdir = workdir_of(recipe, opts.workdir);
    let plans = plan(recipe)?;
    if let Some(u) = opts.until {
        if !plans.iter().any(|p| p.id == u) {
            bail!("--until {u:?} is not a stage id");
        }
    }
    let mut state = load_state(&workdir)?;
    ensure_calibration(recipe, &mut state, &*opts.log)?;
    let mut ctx = Context { recipe: recipe.clone(), workdir, plans: plans.clone(), state, log: opts.log };
    ctx.state["recipe"] = json!(recipe.name);
    ctx.state["recipe_digest"] = json!(recipe.digest());

    for p in &plans {
        let prev = ctx.entry(&p.id);
        let done = prev.is_some_and(|e| e["digest"] == json!(p.digest) && e["status"] == json!("done"));
        if !opts.force && done {
            ctx.log(&format!("[skip] {} (unchanged)", p.id));
        } else {
            ctx.log(&format!("[run ] {} ({}) on model={}", p.id, p.kind(), p.model));
            let imp = registry.get(p.kind()).ok_or_else(|| {
                anyhow!("no implementation for stage type {:?} in this build (have: {:?})", p.kind(), registry.kinds())
            })?;
            ctx.state["stages"][&p.id] = json!({"stage": p.kind(), "digest": p.digest, "model": p.model, "status": "running"});
            let tic = Instant::now();
            let out = imp.run(&mut ctx, p);
            let secs = (tic.elapsed().as_secs_f64() * 100.0).round() / 100.0;
            let entry = &mut ctx.state["stages"][&p.id];
            entry["seconds"] = json!(secs);
            match &out {
                Ok(v) => {
                    entry["result"] = if v.is_null() { json!({}) } else { v.clone() };
                    entry["status"] = json!("done");
                }
                Err(e) if e.is::<GateFailed>() => {
                    entry["status"] = json!("gate_failed");
                    entry["error"] = json!(e.to_string());
                }
                Err(e) => {
                    entry["status"] = json!("error");
                    entry["error"] = json!(format!("{e:#}"));
                }
            }
            save_state(&ctx)?;
            out?;
        }
        if opts.until == Some(p.id.as_str()) {
            break;
        }
    }
    Ok(ctx)
}
