//! A whole recipe with fake model stages: gates, the eval suite against a served model,
//! .craft packaging and a receipt, then the Python contract verifier on the result.

use anyhow::Result;
use fnords::backend::Measure;
use fnords::stages::{gate::Gate, package::PackageStage};
use fnords::{runner, Context, Plan, Recipe, Registry};
use serde_json::{json, Map, Value};
use std::path::Path;
use std::process::Command;

struct FakeMeasure;

impl Measure for FakeMeasure {
    fn measure(&self, _: &Context, plan: &Plan, _: &Path, adapter: Option<&Path>, teacher: Option<&Value>) -> Result<Map<String, Value>> {
        let mut m = Map::new();
        let ppl = if plan.model == "base" { 10.0 } else if adapter.is_some() { 10.5 } else { 12.0 };
        m.insert("ppl".into(), json!(ppl));
        if teacher.is_some() {
            m.insert("kl".into(), json!(if adapter.is_some() { 0.05 } else { 0.2 }));
            m.insert("top1_agreement".into(), json!(0.9));
        }
        m.insert("eval_split".into(), json!("test"));
        Ok(m)
    }
}

fn write_model(dir: &Path, fill: u8) {
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("config.json"), r#"{"model_type": "qwen3", "quantization": {"bits": 4, "group_size": 64}}"#).unwrap();
    std::fs::write(dir.join("model.safetensors"), vec![fill; 4096]).unwrap();
}

const SERVER: &str = r#"
import http.server, socketserver, sys
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b'{"data": []}')
    def log_message(self, *a): pass
# TCPServer, not HTTPServer: HTTPServer calls getfqdn() on bind, which can stall for 30 s on macOS.
socketserver.TCPServer.allow_reuse_address = True
socketserver.TCPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
"#;

/// Writes an eval report; the pass rate depends on whether an adapter is served (argv[2]).
const SUITE: &str = r#"
import json, sys
out, model = sys.argv[1], sys.argv[2]
cand = "stages/quantize" in model
report = json.load(open(sys.argv[3]))
report["metrics"] = {"pass_rate": 0.70 if cand else 0.625, "general_pass_rate": 0.80 if cand else 0.81}
json.dump(report, open(out, "w"))
"#;

fn python() -> Option<String> {
    let ok = Command::new("python3").args(["-c", "import soma_contract"]).output().is_ok_and(|o| o.status.success());
    if !ok && std::env::var_os("CI").is_some() {
        panic!("python3 with soma_contract is required in CI (install ./packages/soma-contract)");
    }
    ok.then(|| "python3".to_string())
}

#[test]
fn recipe_to_verified_craft_with_receipt() {
    let tmp = tempfile::tempdir().unwrap();
    let t = tmp.path();
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let example = root.join("packages/soma-contract/examples/eval_report.candidate.json");
    std::fs::write(t.join("server.py"), SERVER).unwrap();
    std::fs::write(t.join("suite.py"), SUITE).unwrap();
    let base = t.join("base-model");
    write_model(&base, 1);
    std::env::set_var("FNORDS_SERVER", format!("python3 {} {{port}}", t.join("server.py").display()));

    let suite = json!({"cmd": ["python3", t.join("suite.py"), "{out}", "{model}", example], "port": 18089, "startup_seconds": 20});
    let mut base_suite = suite.clone();
    base_suite["min_score"] = json!(0.5);
    let yaml = serde_json::to_string(&json!({
        "name": "e2e", "base": base, "data": {"path": "calib.jsonl"},
        "stages": [
            {"stage": "teacher_dump"},
            {"stage": "validate_gate", "id": "gate_base", "suite": base_suite},
            {"stage": "quantize_mixed", "id": "quantize", "default_bits": 3},
            {"stage": "recover_lora", "rank": 8, "scale": 2.0},
            {"stage": "validate_gate", "id": "gate_final", "baseline": "gate_base", "max_ppl_ratio": 1.1, "max_kl": 0.1, "suite": suite},
            {"stage": "package", "name": "e2e-recover", "license": "Apache-2.0", "domains": ["general"]},
        ]
    }))
    .unwrap();
    let recipe = Recipe::from_yaml(&yaml).unwrap();

    let mut reg = Registry::new();
    reg.insert("teacher_dump", |ctx: &mut Context, p: &Plan| -> Result<Value> {
        Ok(json!({"targets": ctx.stage_dir(&p.id)?.to_string_lossy()}))
    });
    reg.insert("quantize_mixed", |ctx: &mut Context, p: &Plan| -> Result<Value> {
        write_model(&ctx.stage_dir(&p.id)?.join("model"), 2);
        Ok(json!({"bits_per_weight": 3.56}))
    });
    reg.insert("recover_lora", |ctx: &mut Context, p: &Plan| -> Result<Value> {
        let d = ctx.stage_dir(&p.id)?.join("adapter");
        std::fs::create_dir_all(&d)?;
        std::fs::write(d.join("adapters.safetensors"), vec![7u8; 512])?;
        std::fs::write(d.join("adapter_config.json"), r#"{"lora_parameters": {"rank": 8, "scale": 2.0, "dropout": 0.0, "keys": ["mlp.down_proj"]}}"#)?;
        Ok(json!({"adapter": d.to_string_lossy(), "kl_before": 0.2, "kl_after": 0.05}))
    });
    reg.insert("validate_gate", Gate { measure: Some(Box::new(FakeMeasure)) });
    reg.insert("package", PackageStage);

    let wd = t.join("run");
    let opts = || runner::RunOptions { workdir: Some(&wd), log: Box::new(|_| {}), ..Default::default() };
    let ctx = runner::run(&recipe, &reg, opts()).unwrap();
    let res = ctx.result("package").clone();
    let craft = Path::new(res["craft"].as_str().unwrap()).to_path_buf();
    // Contract v0.2, with the adapter's modules as the rule lora-targets wants them.
    let toml = std::fs::read_to_string(craft.join("craft.toml")).unwrap();
    assert!(toml.starts_with("schema = \"soma.craft/0.2\"") || toml.contains("\nschema = \"soma.craft/0.2\""), "{toml}");
    assert!(toml.contains("target_modules = [\"mlp.down_proj\"]"), "{toml}");
    assert_eq!(res["receipts"].as_array().unwrap().len(), 1);
    let gate = ctx.result("gate_final");
    assert_eq!(gate["passed"], json!(true), "{gate}");
    assert!((gate["metrics"]["ppl_ratio"].as_f64().unwrap() - 1.05).abs() < 1e-9);

    // Resume: nothing runs again.
    let calls = std::rc::Rc::new(std::cell::Cell::new(0));
    let c2 = calls.clone();
    let mut reg2 = Registry::new();
    for k in ["teacher_dump", "quantize_mixed", "recover_lora", "validate_gate", "package"] {
        let c = c2.clone();
        reg2.insert(k, move |_: &mut Context, _: &Plan| -> Result<Value> {
            c.set(c.get() + 1);
            Ok(json!({}))
        });
    }
    runner::run(&recipe, &reg2, opts()).unwrap();
    assert_eq!(calls.get(), 0);

    let Some(py) = python() else {
        eprintln!("soma_contract not importable; skipped the Python verifier check");
        return;
    };
    let base_hash = res["base"]["hash"].as_str().unwrap();
    let check = format!(
        r#"
import json, sys, pathlib, soma_contract as sc
d = pathlib.Path(sys.argv[1])
doc = sc.verify_craft_dir(d, base_hash=sys.argv[2])
h = sc.craft_hash(d)
assert h == sys.argv[3], (h, sys.argv[3])
assert doc["schema"] == "soma.craft/0.2", doc["schema"]
assert sc.tree_hash(sys.argv[4]) == sys.argv[2]
for f in (d / "receipts").glob("*.json"):
    r = json.loads(f.read_text())
    sc.check_receipt_matches(r, subject_hash=h, base_hash=sys.argv[2])
    assert r["gate"]["passed"], r
print("python verifier ok")
"#
    );
    let out = Command::new(py)
        .args(["-c", &check, craft.to_str().unwrap(), base_hash, res["craft_hash"].as_str().unwrap(), &wd.join("stages/quantize/model").to_string_lossy()])
        .output()
        .unwrap();
    assert!(out.status.success(), "{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
}

#[test]
fn gate_failure_is_recorded_and_stops() {
    let tmp = tempfile::tempdir().unwrap();
    let yaml = r#"
name: t
base: org/model
data: {path: calib.jsonl}
stages:
  - {stage: validate_gate, max_ppl: 5}
  - {stage: quantize_mixed}
"#;
    let recipe = Recipe::from_yaml(yaml).unwrap();
    let mut reg = Registry::new();
    reg.insert("validate_gate", Gate { measure: Some(Box::new(FakeMeasure)) });
    reg.insert("quantize_mixed", |_: &mut Context, _: &Plan| -> Result<Value> { panic!("must not run") });
    let err = runner::run(&recipe, &reg, runner::RunOptions { workdir: Some(tmp.path()), log: Box::new(|_| {}), ..Default::default() }).err().unwrap();
    assert!(err.is::<fnords::GateFailed>());
    let state: Value = serde_json::from_str(&std::fs::read_to_string(tmp.path().join("state.json")).unwrap()).unwrap();
    assert_eq!(state["stages"]["validate_gate"]["status"], json!("gate_failed"));
    assert_eq!(state["stages"]["validate_gate"]["result"]["metrics"]["ppl"], json!(10.0));
}
