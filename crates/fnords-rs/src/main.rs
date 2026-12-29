//! `fnords`: declarative model refinery (Rust port of the Python CLI).

use anyhow::{bail, Context as _, Result};
use clap::{Parser, Subcommand};
use fnords::{runner, stages, GateFailed, Recipe};
use serde_json::{json, Value};
use std::path::PathBuf;
use std::process::ExitCode;

#[derive(Parser)]
#[command(name = "fnords", version, about = "Declarative model refinery: compress, recover, gate, package .craft")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Validate a recipe and show what each stage reads (no ML needed)
    Plan { recipe: PathBuf },
    /// Run a recipe, resuming finished stages
    Run {
        recipe: PathBuf,
        #[arg(long)]
        workdir: Option<PathBuf>,
        /// Re-run every stage
        #[arg(long)]
        force: bool,
        /// Stop after this stage id
        #[arg(long)]
        until: Option<String>,
    },
    /// Show per-stage status for a workdir
    Status {
        recipe: PathBuf,
        #[arg(long)]
        workdir: Option<PathBuf>,
        #[arg(short, long)]
        verbose: bool,
    },
    /// Table of every gate: size against quality, one row per branch
    Compare {
        recipe: PathBuf,
        #[arg(long)]
        workdir: Option<PathBuf>,
    },
    /// Verify a .craft folder (hashes, files, base); prints its hash
    Verify {
        craft: PathBuf,
        /// The base hash it must be pinned to (default: whatever craft.toml says)
        #[arg(long)]
        base: Option<String>,
    },
    /// Compose a receipt from a baseline and a candidate eval report
    Receipt {
        #[arg(long)]
        craft: PathBuf,
        #[arg(long)]
        baseline: PathBuf,
        #[arg(long)]
        candidate: PathBuf,
        #[arg(long, default_value = "pass_rate")]
        primary_metric: String,
        #[arg(long, default_value_t = 0.0)]
        min_delta: f64,
        #[arg(long, default_value_t = 0.05)]
        max_regression: f64,
        #[arg(long, default_value = "self")]
        level: String,
        /// Write into <craft>/receipts/ instead of stdout
        #[arg(long)]
        write: bool,
    },
    /// Build calibration text from local repositories (`repos`) or eval-shaped Rust (`code`)
    Calib {
        /// Directories to read (kind code: only for a repo share)
        sources: Vec<String>,
        #[arg(long)]
        out: PathBuf,
        #[arg(long, default_value = "repos", value_parser = ["repos", "code"])]
        kind: String,
        /// Glob on paths relative to a source root (repeatable)
        #[arg(long)]
        skip: Vec<String>,
        #[arg(long, default_value = "smoke", value_parser = ["smoke", "full"])]
        exclude_suite: String,
        #[arg(long, default_value_t = 100)]
        synth_per_family: u32,
        /// Shares for synth, task and repo rows
        #[arg(long, num_args = 3, default_values_t = [0.5, 0.5, 0.0])]
        mix: Vec<f64>,
        /// kind code: a data/calib_docs.py output to use instead of running it
        #[arg(long)]
        docs: Option<String>,
        /// .jsonl of {messages: [...]} rows to mix in (kind repos)
        #[arg(long)]
        chat: Option<PathBuf>,
        #[arg(long, default_value_t = 0.25)]
        chat_share: f64,
        #[arg(long, default_value_t = 2000)]
        max_rows: u32,
        #[arg(long, default_value_t = 1500)]
        chunk_chars: u32,
        #[arg(long, default_value_t = 0)]
        seed: u64,
    },
    /// Split a teacher into a verified .handbook and .craft training data
    Distillery {
        #[command(subcommand)]
        cmd: fnords::distillery::cli::Cmd,
    },
    /// Apply REAP pruning from a reap.json (`kept` per MoE layer), e.g. one the Python port measured
    ReapApply {
        model: PathBuf,
        reap_json: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
    /// Qwen4-style weight decentralizer: split a safetensors model into VRAM spine, Host RAM offload, and 4 KiB NVMe .lobe cartridges
    Decentralize {
        /// Path to source HuggingFace/MLX checkpoint directory containing .safetensors
        model: PathBuf,
        /// Output directory for vram_spine/, ram_offload/, nvme_lobes/, and decentralize.toml (required unless --dry-run)
        #[arg(long)]
        out: Option<PathBuf>,
        /// Optional VRAM budget in MiB for Tier 0 (active spine)
        #[arg(long)]
        vram_budget_mb: Option<u64>,
        /// Optional Host RAM budget in MiB for Tier 1 (lookup tables + warm experts)
        #[arg(long)]
        ram_budget_mb: Option<u64>,
        /// Override number of hot MoE experts per layer kept in VRAM
        #[arg(long)]
        hot_experts: Option<usize>,
        /// Override number of warm MoE experts per layer kept in Host RAM
        #[arg(long)]
        warm_experts: Option<usize>,
        /// Keep static lookup tables (embed_tokens / PLE / n-gram) in VRAM instead of offloading to Host RAM
        #[arg(long)]
        keep_lookups_in_vram: bool,
        /// Fraction (0.0..=1.0) of deepest dense MLP layers to offload from VRAM
        #[arg(long, default_value_t = 0.0)]
        offload_dense_mlp_ratio: f64,
        /// Optional Randomized SVD rank to split dense 2D MLP weights into Tier-0 low-rank VRAM cores + offloaded residuals
        #[arg(long)]
        svd_rank: Option<usize>,
        /// Bit-width for offloaded SVD residuals: 4 (Q4_GROUP64), 8 (Q8_ROW), or 16 (native FP)
        #[arg(long, default_value_t = 4)]
        svd_residual_bits: u8,
        /// Optional REAP saliency JSON mapping layer_id -> [score_per_expert]
        #[arg(long)]
        saliency: Option<PathBuf>,
        /// Plan and print VRAM/RAM/NVMe split without writing files
        #[arg(long)]
        dry_run: bool,
        /// Print machine-readable JSON output
        #[arg(long)]
        json: bool,
    },
    /// Cross-model lobe grafting: extract ΔW = W_target - W_base via Randomized SVD into a portable .lobe cartridge
    ExtractDelta {
        /// Base checkpoint directory (Tier-0 frozen spine)
        #[arg(long)]
        base: PathBuf,
        /// Specialized/fine-tuned checkpoint directory to extract capability from
        #[arg(long)]
        target: PathBuf,
        /// Output .lobe directory (writes delta.safetensors + lobe.json)
        #[arg(long)]
        out: PathBuf,
        /// Target SVD rank for each extracted ΔW matrix
        #[arg(long, default_value_t = 16)]
        rank: usize,
        /// Skip tensors whose Frobenius delta norm is below this threshold
        #[arg(long, default_value_t = 1e-4)]
        min_delta_norm: f64,
    },
    /// Surgical unlearning / fact patching: mask a specific cold (layer, expert) cluster in a decentralized bundle
    PatchLobe {
        /// Path to decentralized bundle directory containing decentralize.toml
        #[arg(long)]
        bundle: PathBuf,
        #[arg(long)]
        layer: usize,
        #[arg(long)]
        expert: usize,
    },
}

fn status_of(e: Option<&Value>, digest: &str) -> String {
    match e {
        None => "pending".into(),
        Some(e) if e["digest"].as_str() != Some(digest) => "stale".into(),
        Some(e) => e["status"].as_str().unwrap_or("?").into(),
    }
}

fn fmt(v: Option<f64>, prec: usize) -> String {
    v.map(|x| format!("{x:.prec$}")).unwrap_or_else(|| "-".into())
}

fn compare(recipe: &Recipe, workdir: Option<PathBuf>) -> Result<u8> {
    let wd = runner::workdir_of(recipe, workdir.as_deref());
    let state = runner::load_state(&wd)?;
    let st = &state["stages"];
    let plans = runner::plan(recipe)?;
    let cols = ["gate", "model", "adapter", "bpw", "MB", "ppl_ratio", "kl", "top1", "peak_GB"].map(String::from);
    let mut rows: Vec<[String; 9]> = Vec::new();
    for p in plans.iter().filter(|p| p.kind() == "validate_gate") {
        let Some(m) = st[&p.id]["result"]["metrics"].as_object() else { continue };
        let f = |k: &str| m.get(k).and_then(|v| v.as_f64());
        let peak = plans.iter().filter(|q| q.id == p.model || q.model == p.model).filter_map(|q| st[&q.id]["peak_memory_gb"].as_f64()).fold(0.0, f64::max);
        let ratio = f("ppl_ratio").or((p.baseline.is_none() && p.model == "base").then_some(1.0));
        let has_adapter = !st[&p.id]["result"]["adapter"].is_null();
        rows.push([
            p.id.clone(), p.model.clone(), if has_adapter { "yes" } else { "-" }.into(),
            fmt(f("bits_per_weight"), 2), fmt(f("weights_mb"), 0), fmt(ratio, 3), fmt(f("kl"), 4), fmt(f("top1_agreement"), 3),
            fmt((peak > 0.0).then_some(peak), 1),
        ]);
    }
    if rows.is_empty() {
        println!("no finished gates in {}", wd.display());
        return Ok(1);
    }
    let all: Vec<&[String; 9]> = std::iter::once(&cols).chain(rows.iter()).collect();
    let w: Vec<usize> = (0..9).map(|i| all.iter().map(|r| r[i].len()).max().unwrap()).collect();
    for r in all {
        let line: Vec<String> = r.iter().zip(&w).map(|(v, w)| format!("{v:<w$}")).collect();
        println!("{}", line.join("  ").trim_end());
    }
    Ok(0)
}

fn real_main() -> Result<u8> {
    match Cli::parse().cmd {
        Cmd::Plan { recipe } => {
            let r = Recipe::load(&recipe)?;
            println!("{}: base={}", r.name, r.base);
            for p in runner::plan(&r)? {
                let mut reads = vec![format!("model={}", p.model)];
                for (k, v) in [("teacher", &p.teacher), ("adapter", &p.adapter), ("baseline", &p.baseline)] {
                    if let Some(v) = v {
                        reads.push(format!("{k}={v}"));
                    }
                }
                println!("  {:<24} {:<16} {}", p.id, p.kind(), reads.join(" "));
            }
            Ok(0)
        }
        Cmd::Run { recipe, workdir, force, until } => {
            let r = Recipe::load(&recipe)?;
            let opts = runner::RunOptions { workdir: workdir.as_deref(), force, until: until.as_deref(), ..Default::default() };
            match runner::run(&r, &stages::registry(), opts) {
                Ok(_) => Ok(0),
                Err(e) if e.is::<GateFailed>() => {
                    eprintln!("[gate failed] {e}");
                    Ok(2)
                }
                Err(e) => {
                    eprintln!("[failed] {e:#}");
                    Ok(1)
                }
            }
        }
        Cmd::Status { recipe, workdir, verbose } => {
            let r = Recipe::load(&recipe)?;
            let state = runner::load_state(&runner::workdir_of(&r, workdir.as_deref()))?;
            for p in runner::plan(&r)? {
                let e = state["stages"].get(&p.id);
                println!("  {:<24} {}", p.id, status_of(e, &p.digest));
                if let (true, Some(res)) = (verbose, e.and_then(|e| e.get("result"))) {
                    println!("    {}", serde_json::to_string(res)?);
                }
            }
            Ok(0)
        }
        Cmd::Compare { recipe, workdir } => compare(&Recipe::load(&recipe)?, workdir),
        Cmd::Verify { craft, base } => {
            let doc: toml::Value = toml::from_str(&std::fs::read_to_string(craft.join("craft.toml"))?)?;
            let base = base.or_else(|| doc.get("base")?.get("hash")?.as_str().map(String::from)).context("craft.toml has no base.hash")?;
            println!("{}", fnords::contract::verify_craft(&craft, &base)?);
            Ok(0)
        }
        Cmd::Receipt { craft, baseline, candidate, primary_metric, min_delta, max_regression, level, write } => {
            let read = |p: &PathBuf| -> Result<Value> { Ok(serde_json::from_str(&std::fs::read_to_string(p)?)?) };
            let doc: toml::Value = toml::from_str(&std::fs::read_to_string(craft.join("craft.toml"))?)?;
            let doc: Value = serde_json::to_value(doc)?;
            let base_hash = doc["base"]["hash"].as_str().context("base.hash")?;
            let hash = fnords::contract::verify_craft(&craft, base_hash)?;
            let (b, c) = (read(&baseline)?, read(&candidate)?);
            let r = fnords::receipt::build_receipt(fnords::receipt::ReceiptInput {
                subject: json!({"kind": "craft", "name": doc["name"], "version": doc["version"], "hash": hash}),
                base: doc["base"].clone(),
                baseline_report: &b,
                candidate_report: &c,
                primary_metric: &primary_metric,
                min_delta,
                max_regression,
                verifier_id: stages::package::TOOL,
                level: &level,
                issued_at: fnords::contract::now_utc(),
                reproduce: None,
            })?;
            let text = serde_json::to_string_pretty(&r)?;
            if write {
                let dir = craft.join("receipts");
                std::fs::create_dir_all(&dir)?;
                let f = dir.join(format!("{}.{level}.json", r["suite"]["id"].as_str().unwrap_or("suite")));
                std::fs::write(&f, text)?;
                println!("{}", f.display());
            } else {
                println!("{text}");
            }
            Ok(if r["gate"]["passed"] == json!(true) { 0 } else { 2 })
        }
        Cmd::Calib { sources, out, kind, skip, exclude_suite, synth_per_family, mix, docs, chat, chat_share, max_rows, chunk_chars, seed } => {
            if mix.len() != 3 || mix.iter().any(|m| !m.is_finite() || *m < 0.0) || !mix.iter().sum::<f64>().is_finite() || mix.iter().sum::<f64>() <= 0.0 {
                bail!("calib: --mix needs three finite non-negative shares with a positive sum");
            }
            if !chat_share.is_finite() || !(0.0..=1.0).contains(&chat_share) {
                bail!("calib: --chat-share must be a finite number in [0, 1]");
            }
            if max_rows == 0 {
                bail!("calib: --max-rows must be > 0");
            }
            if chunk_chars == 0 {
                bail!("calib: --chunk-chars must be > 0");
            }
            let res = if kind == "code" {
                let cfg = fnords::recipe::CalibConfig {
                    kind,
                    repos: sources,
                    skip,
                    exclude_suite,
                    synth_per_family,
                    mix: ["synth", "task", "repo"].iter().map(|s| s.to_string()).zip(mix).collect(),
                    docs,
                    data_dir: None,
                    max_rows,
                    chunk_chars,
                    seed: seed as i64,
                    include_eval_sources: false,
                };
                cfg.check()?;
                fnords::calib::build_from_config(&cfg, &out)?
            } else {
                if sources.is_empty() {
                    bail!("calib: give the directories to read");
                }
                fnords::calib::build(&sources, &out, max_rows as usize, chunk_chars as usize, seed, chat.as_deref(), chat_share, &skip)?
            };
            println!("{}", serde_json::to_string_pretty(&res)?);
            Ok(0)
        }
        Cmd::Distillery { cmd } => fnords::distillery::cli::run(cmd),
        Cmd::ReapApply { model, reap_json, out } => {
            use fnords::stages::reap::*;
            let rj: Value = serde_json::from_str(&std::fs::read_to_string(&reap_json)?)?;
            let kept: Vec<Vec<usize>> = serde_json::from_value(rj["kept"].clone()).context("reap.json: kept")?;
            let cfg: Value = serde_json::from_str(&std::fs::read_to_string(model.join("config.json"))?)?;
            let n = CONFIG_KEYS.iter().find_map(|k| cfg[*k].as_u64()).context("config.json has no expert count")? as usize;
            let blocks = discover(&tensor_names(&model)?);
            if blocks.len() != kept.len() {
                bail!("reap.json has {} layers, the model {}", kept.len(), blocks.len());
            }
            let k = prune_model(&model, &out, &blocks, &kept, n)?;
            println!("{} MoE layers: {n} -> {k} experts, written to {}", blocks.len(), out.display());
            Ok(0)
        }
        Cmd::Decentralize {
            model,
            out,
            vram_budget_mb,
            ram_budget_mb,
            hot_experts,
            warm_experts,
            keep_lookups_in_vram,
            offload_dense_mlp_ratio,
            svd_rank,
            svd_residual_bits,
            saliency,
            dry_run,
            json: as_json,
        } => {
            use fnords::decentralize::*;
            let expert_saliency = match saliency {
                Some(ref p) => load_saliency_file(p)?,
                None => std::collections::HashMap::new(),
            };
            let cfg = DecentralizeConfig {
                vram_budget_mb,
                ram_budget_mb,
                hot_experts_per_layer: hot_experts,
                warm_experts_per_layer: warm_experts,
                offload_lookup_tables: !keep_lookups_in_vram,
                offload_dense_mlp_ratio,
                svd_rank,
                svd_residual_bits,
                expert_saliency,
            };
            cfg.check()?;
            if dry_run {
                let plan = plan_decentralization(&model, &cfg)?;
                if as_json {
                    println!("{}", serde_json::to_string_pretty(&plan)?);
                } else {
                    print!("{}", format_plan_summary(&plan));
                }
                return Ok(0);
            }
            let out_dir = out.context("--out <dir> is required unless --dry-run is set")?;
            let (plan, manifest) = decentralize_model(&model, &out_dir, &cfg)?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&json!({ "plan": plan, "manifest": manifest }))?);
            } else {
                print!("{}", format_plan_summary(&plan));
                println!(
                    "\nWrote decentralized bundle to {} ({} NVMe .lobe cartridges, manifest: decentralize.toml)",
                    out_dir.display(),
                    manifest.nvme_lobes.len()
                );
            }
            Ok(0)
        }
        Cmd::ExtractDelta { base, target, out, rank, min_delta_norm } => {
            if rank == 0 {
                bail!("--rank must be > 0");
            }
            if !min_delta_norm.is_finite() || min_delta_norm < 0.0 {
                bail!("--min-delta-norm must be finite and >= 0");
            }
            let report = fnords::svd_split::extract_delta_lobe(&base, &target, &out, rank, min_delta_norm)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
            Ok(0)
        }
        Cmd::PatchLobe { bundle, layer, expert } => {
            let n = fnords::decentralize::patch_lobe_mask_expert(&bundle, layer, expert)?;
            println!("Masked {n} block(s) for layer {layer}, expert {expert} in {} (re-hashed atomically)", bundle.display());
            Ok(0)
        }
    }
}

fn main() -> ExitCode {
    match real_main() {
        Ok(c) => ExitCode::from(c),
        Err(e) => {
            eprintln!("error: {e:#}");
            ExitCode::from(1)
        }
    }
}
