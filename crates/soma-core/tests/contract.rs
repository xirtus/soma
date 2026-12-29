// SPDX-License-Identifier: Apache-2.0
//! The contract test vectors (packages/soma-contract/vectors), which the Python
//! `soma_contract` also runs: both sides accept the same documents and reject
//! the same ones for the same reason (`schema`, `version` or a v0.2 rule id).

use soma_core::bundle::{content_hash, verify_craft, verify_craft_opts};
use soma_core::contract::{self, check, sign_test_p, tolerance_ok, validate, MAX_SIGN_TEST_N};
use soma_core::host::Dir;
use soma_core::value::{parse_json, Value};
use std::path::{Path, PathBuf};

fn pkg() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../packages/soma-contract")
}

fn vectors() -> Vec<(String, Value)> {
    let mut out = Vec::new();
    for sub in ["valid", "invalid"] {
        let mut files: Vec<PathBuf> = std::fs::read_dir(pkg().join("vectors").join(sub)).unwrap().map(|e| e.unwrap().path()).filter(|p| p.extension().is_some_and(|e| e == "json")).collect();
        files.sort();
        for f in files {
            out.push((f.file_stem().unwrap().to_string_lossy().into_owned(), parse_json(&std::fs::read_to_string(&f).unwrap()).unwrap()));
        }
    }
    out
}

#[test]
fn vectors_agree_with_python() {
    let all = vectors();
    let mut failures = Vec::new();
    let (mut valid, mut invalid) = (0, 0);
    for (name, v) in &all {
        let expect = v.get("expect").unwrap().str().unwrap();
        let draft = v.get("allow_draft").unwrap().bool().unwrap();
        let doc = v.get("doc").unwrap();
        let got = check(doc, draft);
        if let (Ok((_, issues)), Some(want)) = (&got, v.get("rules").and_then(|r| r.arr())) {
            let mut have: Vec<&str> = issues.iter().map(|i| i.rule.as_str()).collect();
            have.sort();
            have.dedup();
            let want: Vec<&str> = want.iter().filter_map(|r| r.str()).collect();
            if have != want {
                failures.push(format!("{name}: Python found {want:?}, Rust {have:?}"));
            }
        }
        let ok = match (expect, &got) {
            ("version", Err(e)) => e.contains("unsupported") || e.contains("unknown"),
            ("version", Ok(_)) => false,
            (_, Err(e)) => {
                failures.push(format!("{name}: {e}"));
                continue;
            }
            ("valid", Ok((_, issues))) => {
                valid += 1;
                issues.is_empty() && validate(doc, draft).is_ok()
            }
            ("schema", Ok((_, issues))) => {
                invalid += 1;
                !issues.is_empty() && issues.iter().all(|i| i.rule == "schema")
            }
            (rule, Ok((_, issues))) => {
                invalid += 1;
                issues.iter().any(|i| i.rule == rule) && issues.iter().all(|i| i.rule != "schema")
            }
        };
        if !ok {
            failures.push(format!("{name}: expected {expect}, got {got:?}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    assert!(valid >= 10 && invalid >= 10, "{valid} valid, {invalid} invalid");
}

#[test]
fn every_schema_reads() {
    // A keyword soma-core does not know is an error, not a silent pass.
    for (ver, kind) in contract::SCHEMAS {
        let s = contract::schema(ver, kind).unwrap();
        let doc = Value::Obj(vec![("schema".into(), Value::Str(format!("soma.{kind}/{ver}")))]);
        contract::check(&doc, true).unwrap_or_else(|e| panic!("{kind} {ver}: {e}"));
        assert!(s.get("properties").is_some());
    }
}

#[test]
fn toml_vectors_validate() {
    for e in std::fs::read_dir(pkg().join("vectors/valid")).unwrap() {
        let p = e.unwrap().path();
        if p.extension().is_some_and(|x| x == "toml") {
            let doc = soma_core::toml::parse(&std::fs::read_to_string(&p).unwrap()).unwrap();
            validate(&doc, true).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
        }
    }
}

#[test]
fn organ_example_craft_verifies() {
    let ex = pkg().join("examples");
    let fs = Dir::new(&ex);
    let doc = soma_core::toml::parse(&std::fs::read_to_string(ex.join("struct-layout.craft/craft.toml")).unwrap()).unwrap();
    let hash = content_hash(&doc).unwrap();
    let base = doc.at(&["base", "hash"]).unwrap().str().unwrap();
    verify_craft_opts(&fs, "struct-layout.craft", &hash, base, true).unwrap();
    verify_craft(&fs, "struct-layout.craft", &hash, base).unwrap();
    assert_eq!(contract::DRAFT_VERSIONS, ["0.3"], "0.1 and 0.2 are frozen; 0.3 is a draft");
}

#[test]
fn existing_crafts_still_verify() {
    // Every craft on main (the demo bundle's) verifies as before, without drafts.
    let demo = pkg().join("examples/demo.soma");
    let b = soma_core::bundle::open(&Dir::new(&demo)).unwrap();
    assert!(!b.crafts.is_empty());
}

#[test]
fn overflow_guards_in_tolerance_and_sign_test() {
    assert!(tolerance_ok(0.3423265984407288, 0.625, 8, 2.0));
    assert!(!tolerance_ok(1.0, 0.625, 8, 1e200));
    assert!(!tolerance_ok(1.0, 0.5, 8, 1e160));
    assert!(!tolerance_ok(f64::INFINITY, 0.5, 8, 2.0));
    assert!(!tolerance_ok(1.0, 0.5, 0, 2.0));
    assert!(!tolerance_ok(1.0, f64::NAN, 8, 2.0));
    assert!(sign_test_p(u64::MAX, 1).is_nan());
    assert!(sign_test_p(MAX_SIGN_TEST_N + 1, 0).is_nan());
    // 2^63 rounds up from i64::MAX in f64 and must not be accepted as an integer.
    let receipt = parse_json(r#"{"schema":"soma.receipt/0.2","subject":{"kind":"craft","name":"a","version":"0.1.0","hash":"blake3:0000000000000000000000000000000000000000000000000000000000000000"},"base":{"model_id":"m","hash":"blake3:0000000000000000000000000000000000000000000000000000000000000000"},"suite":{"id":"s","version":"1","tasks":1},"results":{"primary_metric":"acc","baseline":{"acc":0.5},"candidate":{"acc":0.6}},"gate":{"passed":true,"policy":{"min_delta":0.05,"max_regression":0.01},"paired":{"wins":9223372036854775808.0,"losses":0,"ties":0,"p_value":0.0,"alpha":0.05}},"issued_at":"2026-12-06T09:00:00Z"}"#).unwrap();
    let (_, issues) = check(&receipt, false).unwrap();
    assert!(issues.iter().any(|i| i.rule == "paired-pvalue" || i.rule == "schema"), "{issues:?}");
}

#[test]
fn duplicate_craft_file_paths_violate_files_unique() {
    let all = vectors();
    let (_, v) = all.iter().find(|(n, _)| n == "v02-craft-organ").expect("v02-craft-organ vector");
    let mut doc = v.get("doc").unwrap().clone();
    let mut files = doc.get("files").and_then(|f| f.arr()).unwrap().to_vec();
    files.push(files[0].clone());
    doc.set("files", Value::Arr(files));
    let (_, issues) = check(&doc, false).unwrap();
    assert!(issues.iter().any(|i| i.rule == "files-unique"), "{issues:?}");
}

#[test]
fn sign_test_matches_python() {
    assert_eq!(sign_test_p(0, 0), 1.0);
    assert_eq!(sign_test_p(3, 0), 0.125);
    assert!((sign_test_p(9, 1) - 11.0 / 1024.0).abs() < 1e-15);
    let p = sign_test_p(1100, 1000);
    assert!(0.01 < p && p < 0.02);
    // Bit-identical to the p-value Python wrote into the vector.
    let v = vectors().into_iter().find(|(n, _)| n == "v02-receipt-paired").unwrap().1;
    assert_eq!(v.at(&["doc", "gate", "paired", "p_value"]).unwrap().num().unwrap(), sign_test_p(2, 1));
}
