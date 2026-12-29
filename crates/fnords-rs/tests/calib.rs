//! Calibration files must be byte-identical to Python's `mlx_recover.calib`
//! (fixture written by scripts/calib_fixtures.py).

use fnords::calib::{build, build_code, Doc};
use serde_json::Value;
use std::collections::BTreeMap;

fn hex(s: &str) -> Vec<u8> {
    (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect()
}

#[test]
fn calibration_matches_python() {
    let fx: Value = serde_json::from_str(include_str!("fixtures/calib.json")).unwrap();
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("src");
    for (rel, text) in fx["files"].as_object().unwrap() {
        let f = root.join(rel);
        std::fs::create_dir_all(f.parent().unwrap()).unwrap();
        std::fs::write(f, text.as_str().unwrap()).unwrap();
    }
    let bad = &fx["bad_utf8"];
    let f = root.join(bad["path"].as_str().unwrap());
    std::fs::create_dir_all(f.parent().unwrap()).unwrap();
    std::fs::write(f, hex(bad["hex"].as_str().unwrap())).unwrap();
    let docs: Vec<Doc> = fx["docs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|d| Doc { source: d["source"].as_str().unwrap().into(), text: d["text"].as_str().unwrap().into() })
        .collect();
    let src = vec![root.to_string_lossy().into_owned()];
    let strs = |v: &Value| -> Vec<String> { v.as_array().map(|a| a.iter().map(|x| x.as_str().unwrap().to_string()).collect()).unwrap_or_default() };
    for (i, c) in fx["cases"].as_array().unwrap().iter().enumerate() {
        let out = tmp.path().join(format!("out{i}.jsonl"));
        let (rows, chunk, seed) = (c["max_rows"].as_u64().unwrap() as usize, c["chunk_chars"].as_u64().unwrap() as usize, c["seed"].as_u64().unwrap());
        if c["kind"] == "repos" {
            build(&src, &out, rows, chunk, seed, None, 0.25, &strs(&c["skip"])).unwrap();
        } else {
            let mix: BTreeMap<String, f64> = c["mix"].as_object().unwrap().iter().map(|(k, v)| (k.clone(), v.as_f64().unwrap())).collect();
            build_code(&out, &docs, &src, &mix, rows, chunk, seed, &strs(&c["skip"])).unwrap();
        }
        let got = std::fs::read_to_string(&out).unwrap();
        assert!(got == c["expected"].as_str().unwrap(), "case {i} ({}) differs from Python", c["kind"]);
    }
}

#[test]
fn recipe_builds_missing_calibration() {
    use fnords::{runner, Recipe};
    let tmp = tempfile::tempdir().unwrap();
    let docs = tmp.path().join("docs.jsonl");
    let line = |s: &str, i: usize| {
        let text: String = (0..300).map(|j| format!("fn f{i}_{j}() {{}}\n")).collect();
        serde_json::json!({"source": s, "id": i.to_string(), "text": text}).to_string() + "\n"
    };
    std::fs::write(&docs, ["synth", "task", "synth", "task"].iter().enumerate().map(|(i, s)| line(s, i)).collect::<String>()).unwrap();
    let out = tmp.path().join("calib.jsonl");
    let yaml = format!(
        "name: t\nbase: b\ndata:\n  path: {}\n  calib: {{kind: code, docs: {}, max_rows: 12}}\nstages:\n  - {{stage: teacher_dump}}\n",
        out.display(),
        docs.display()
    );
    let r = Recipe::from_yaml(&yaml).unwrap();
    let mut state = serde_json::json!({"stages": {}});
    runner::ensure_calibration(&r, &mut state, &|_| {}).unwrap();
    assert_eq!(state["calib"]["rows"], 12);
    assert_eq!(std::fs::read_to_string(&out).unwrap().lines().count(), 12);
    assert!(Recipe::from_yaml("name: t\nbase: b\ndata: {path: x, calib: {kind: repos}}\nstages: []\n").is_err());
    assert!(Recipe::from_yaml("name: t\nbase: b\ndata: {path: x, calib: {kind: code, mix: {synth: 1, repo: 1}}}\nstages: []\n").is_err());
}

#[test]
fn changed_calibration_file_drops_earlier_stages() {
    use fnords::{runner, Recipe};
    let tmp = tempfile::tempdir().unwrap();
    let calib = tmp.path().join("calib.jsonl");
    std::fs::write(&calib, "{\"text\": \"one\"}\n").unwrap();
    let r = Recipe::from_yaml(&format!("name: t\nbase: b\ndata:\n  path: {}\nstages:\n  - {{stage: teacher_dump}}\n", calib.display())).unwrap();
    let mut state = serde_json::json!({"stages": {}});
    runner::ensure_calibration(&r, &mut state, &|_| {}).unwrap();
    state["stages"]["teacher_dump"] = serde_json::json!({"status": "done"});
    runner::ensure_calibration(&r, &mut state, &|_| {}).unwrap();
    assert_eq!(state["stages"]["teacher_dump"]["status"], "done"); // same bytes: kept
    std::fs::write(&calib, "{\"text\": \"two\"}\n").unwrap();
    runner::ensure_calibration(&r, &mut state, &|_| {}).unwrap();
    assert!(state["stages"].as_object().unwrap().is_empty());
}

#[test]
fn changed_heldout_file_drops_earlier_stages() {
    use fnords::{runner, Recipe};
    let tmp = tempfile::tempdir().unwrap();
    let calib = tmp.path().join("calib.jsonl");
    let heldout = tmp.path().join("heldout.jsonl");
    std::fs::write(&calib, "{\"text\": \"one\"}\n").unwrap();
    std::fs::write(&heldout, "{\"text\": \"held one\"}\n").unwrap();
    let r = Recipe::from_yaml(&format!(
        "name: t\nbase: b\ndata:\n  path: {}\n  heldout: {}\nstages:\n  - {{stage: teacher_dump}}\n",
        calib.display(),
        heldout.display()
    ))
    .unwrap();
    let mut state = serde_json::json!({"stages": {}});
    runner::ensure_calibration(&r, &mut state, &|_| {}).unwrap();
    state["stages"]["teacher_dump"] = serde_json::json!({"status": "done"});
    runner::ensure_calibration(&r, &mut state, &|_| {}).unwrap();
    assert_eq!(state["stages"]["teacher_dump"]["status"], "done");
    std::fs::write(&heldout, "{\"text\": \"held two\"}\n").unwrap();
    runner::ensure_calibration(&r, &mut state, &|_| {}).unwrap();
    assert!(state["stages"].as_object().unwrap().is_empty());
}
