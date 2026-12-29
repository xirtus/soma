//! The coding eval suite as a gate: the real `evals/soma-eval run --smoke` (patch parsing, `cargo
//! test` of hidden tests, report) against a served model, the report's hash in the gate's metrics
//! and in the craft's receipt. A deliberately broken candidate must be rejected, a good one pass.
//!
//! The server is `packages/mlx-recover/tests/oracle_server.py`: it answers with each task's
//! reference solution unless the weights it serves are all zero (the Python twin of this test runs
//! a real tiny MLX model instead). Needs `python3` with `blake3`; skipped otherwise.

use anyhow::Result;
use fnords::contract::content_hash;
use fnords::stages::{gate::Gate, package::PackageStage};
use fnords::{runner, Context, Plan, Recipe, Registry};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::process::Command;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn python_ok() -> bool {
    let ok = Command::new("python3").args(["-c", "import blake3"]).output().is_ok_and(|o| o.status.success());
    if !ok {
        if std::env::var_os("CI").is_some() {
            panic!("python3 with blake3 is required in CI (install ./packages/soma-contract and blake3)");
        }
        eprintln!("python3 with blake3 not found; skipped the eval-suite gate test locally");
    }
    ok
}

fn write_model(dir: &Path, fill: u8) {
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("config.json"), r#"{"model_type": "qwen3", "quantization": {"bits": 4, "group_size": 64}}"#).unwrap();
    std::fs::write(dir.join("model.safetensors"), vec![fill; 4096]).unwrap();
}

/// Runs the recipe; `fill` is what the quantize stage writes (0 = a bug that wiped the weights).
fn run(t: &Path, port: u32, fill: u8) -> (Result<Context>, PathBuf) {
    let base = t.join("base-model");
    write_model(&base, 1);
    let oracle = root().join("packages/mlx-recover/tests/oracle_server.py");
    let server = json!(["python3", oracle, "{port}", "{model}"]);
    let suite = json!({"evals": "smoke", "server": server, "port": port, "startup_seconds": 60, "jobs": 4});
    let mut base_suite = suite.clone();
    base_suite["min_score"] = json!(0.5);
    let yaml = serde_json::to_string(&json!({
        "name": "eval-gate", "base": base, "data": {"path": "calib.jsonl"},
        "stages": [
            {"stage": "teacher_dump"},
            {"stage": "validate_gate", "id": "gate_base", "suite": base_suite},
            {"stage": "quantize_mixed", "id": "quantize", "default_bits": 4},
            {"stage": "recover_lora", "rank": 8, "scale": 2.0},
            {"stage": "validate_gate", "id": "gate_final", "baseline": "gate_base", "suite": suite},
            {"stage": "package", "name": "eval-gate", "license": "Apache-2.0"},
        ]
    }))
    .unwrap();
    let recipe = Recipe::from_yaml(&yaml).unwrap();
    let mut reg = Registry::new();
    reg.insert("teacher_dump", |ctx: &mut Context, p: &Plan| -> Result<Value> { Ok(json!({"targets": ctx.stage_dir(&p.id)?.to_string_lossy()})) });
    reg.insert("quantize_mixed", move |ctx: &mut Context, p: &Plan| -> Result<Value> {
        write_model(&ctx.stage_dir(&p.id)?.join("model"), fill);
        Ok(json!({"bits_per_weight": 4.5}))
    });
    reg.insert("recover_lora", |ctx: &mut Context, p: &Plan| -> Result<Value> {
        let d = ctx.stage_dir(&p.id)?.join("adapter");
        std::fs::create_dir_all(&d)?;
        std::fs::write(d.join("adapters.safetensors"), vec![7u8; 512])?;
        std::fs::write(d.join("adapter_config.json"), r#"{"lora_parameters": {"rank": 8, "scale": 2.0, "dropout": 0.0, "keys": ["mlp.down_proj"]}}"#)?;
        Ok(json!({"adapter": d.to_string_lossy()}))
    });
    reg.insert("validate_gate", Gate::default());
    reg.insert("package", PackageStage);
    let wd = t.join("run");
    let ctx = runner::run(&recipe, &reg, runner::RunOptions { workdir: Some(&wd), log: Box::new(|_| {}), ..Default::default() });
    (ctx, wd)
}

fn read(p: &Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap()
}

#[test]
fn good_candidate_passes_and_its_receipt_names_the_report() {
    if !python_ok() {
        return;
    }
    let tmp = tempfile::tempdir().unwrap();
    let (ctx, _) = run(tmp.path(), 18451, 2);
    let ctx = ctx.unwrap();
    let (base, fin) = (ctx.result("gate_base").clone(), ctx.result("gate_final").clone());
    assert_eq!(fin["passed"], json!(true), "{fin}");
    assert_eq!(fin["metrics"]["suite/pass_rate"], json!(1.0));
    assert_eq!(fin["metrics"]["suite_id"], json!("soma-coding-smoke"));
    let report = read(Path::new(fin["eval_report"].as_str().unwrap()));
    assert_eq!(fin["metrics"]["eval_report_hash"].as_str().unwrap(), content_hash(&report).unwrap());

    let pkg = ctx.result("package");
    let receipts = pkg["receipts"].as_array().unwrap();
    assert_eq!(receipts.len(), 1);
    let r = read(Path::new(receipts[0].as_str().unwrap()));
    assert_eq!(r["gate"]["passed"], json!(true));
    assert_eq!(r["subject"]["hash"], pkg["craft_hash"]);
    assert_eq!(r["results"]["candidate_report"], fin["metrics"]["eval_report_hash"]);
    assert_eq!(r["results"]["baseline_report"], base["metrics"]["eval_report_hash"]);
}

#[test]
fn broken_candidate_is_rejected_before_packaging() {
    if !python_ok() {
        return;
    }
    let tmp = tempfile::tempdir().unwrap();
    let (ctx, wd) = run(tmp.path(), 18452, 0);
    let err = ctx.err().expect("the gate must stop the run");
    assert!(err.is::<fnords::GateFailed>(), "{err:#}");
    assert!(err.to_string().contains("gate_final"), "{err}");
    let state = read(&wd.join("state.json"));
    let fin = &state["stages"]["gate_final"]["result"];
    assert_eq!(fin["passed"], json!(false));
    assert_eq!(fin["metrics"]["suite/pass_rate"], json!(0.0));
    assert!(fin["metrics"]["eval_report_hash"].as_str().unwrap().starts_with("blake3:"));
    assert_ne!(state["stages"]["package"]["status"], json!("done"));
}
