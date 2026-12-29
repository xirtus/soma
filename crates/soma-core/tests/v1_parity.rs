// SPDX-License-Identifier: Apache-2.0
//! Cross-language v1.0 parity tests against the Python-generated golden fixture
//! (`packages/soma-contract/vectors/v1_golden.json`).

use soma_core::blake3::hash;
use soma_core::bundle::hash_string;
use soma_core::lineage::{compute_merkle_root, content_hash_v1, validate_lineage};
use soma_core::value::{parse_json, Value};
use std::path::PathBuf;

fn load_v1_golden() -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../packages/soma-contract/vectors/v1_golden.json");
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
    parse_json(&text)
        .unwrap_or_else(|e| panic!("failed to parse {}: {e}", path.display()))
}

#[test]
fn valid_vectors_match_content_hash_byte_for_byte() {
    let golden = load_v1_golden();
    let valid = golden
        .get("valid")
        .expect("v1_golden.json missing 'valid' object");

    for kind in ["world_model", "epigenetics", "rsi_ledger", "lineage"] {
        let entry = valid
            .get(kind)
            .unwrap_or_else(|| panic!("v1_golden.json missing valid.{kind}"));
        let doc = entry
            .get("doc")
            .unwrap_or_else(|| panic!("valid.{kind} missing doc"));
        let expected_canonical = entry
            .get("canonical_json")
            .and_then(Value::str)
            .unwrap_or_else(|| panic!("valid.{kind} missing canonical_json"));
        let expected_hash = entry
            .get("content_hash")
            .and_then(Value::str)
            .unwrap_or_else(|| panic!("valid.{kind} missing content_hash"));

        let actual_canonical = doc
            .canonical()
            .unwrap_or_else(|e| panic!("canonical() failed for {kind}: {e}"));
        assert_eq!(
            actual_canonical, expected_canonical,
            "canonical_json mismatch for valid.{kind}"
        );

        let actual_hash = content_hash_v1(doc)
            .unwrap_or_else(|e| panic!("content_hash_v1() failed for {kind}: {e}"));
        assert_eq!(
            actual_hash, expected_hash,
            "content_hash mismatch for valid.{kind}"
        );

        // Dropping top-level `signature` must leave content_hash_v1 unchanged.
        let mut signed = doc.clone();
        signed.set("signature", Value::Obj(vec![("alg".into(), Value::Str("ed25519".into()))]));
        let signed_hash = content_hash_v1(&signed)
            .unwrap_or_else(|e| panic!("content_hash_v1(signed) failed for {kind}: {e}"));
        assert_eq!(
            signed_hash, expected_hash,
            "content_hash_v1 must drop top-level signature for valid.{kind}"
        );
    }
}

#[test]
fn valid_lineage_validates_and_matches_merkle_root() {
    let golden = load_v1_golden();
    let entry = golden
        .at(&["valid", "lineage"])
        .expect("v1_golden.json missing valid.lineage");
    let doc = entry.get("doc").expect("valid.lineage missing doc");
    let expected_root = entry
        .get("merkle_root")
        .and_then(Value::str)
        .expect("valid.lineage missing merkle_root");

    validate_lineage(doc).expect("valid.lineage must pass validate_lineage");

    let actual_root = compute_merkle_root(doc).expect("compute_merkle_root must succeed");
    assert_eq!(
        actual_root, expected_root,
        "merkle_root mismatch for valid.lineage"
    );
}

#[test]
fn deep_lineage_chain_and_schema_constraints() {
    let golden = load_v1_golden();
    let base = golden.at(&["valid", "lineage", "doc"]).unwrap().clone();
    let mut crafts = Vec::new();
    let mut previous: Option<String> = None;
    for i in 0..10_000u32 {
        let h = hash_string(&hash(format!("craft-{i}").as_bytes()));
        let parents = previous.iter().cloned().map(Value::Str).collect::<Vec<_>>();
        crafts.push(Value::Obj(vec![
            ("name".into(), Value::Str(format!("craft-{i}"))),
            ("version".into(), Value::Str("0.1.0".into())),
            ("hash".into(), Value::Str(h.clone())),
            ("parents".into(), Value::Arr(parents)),
        ]));
        previous = Some(h);
    }
    let mut doc = base.clone();
    doc.set("crafts", Value::Arr(crafts));
    let root = compute_merkle_root(&doc).unwrap();
    doc.set("merkle_root", Value::Str(root));
    validate_lineage(&doc).unwrap();

    let mut unknown = base.clone();
    unknown.set("surprise", Value::Bool(true));
    assert!(validate_lineage(&unknown).is_err());

    let mut bad_version = base.clone();
    if let Some(Value::Arr(crafts)) = bad_version.get_mut("crafts") {
        crafts[0].set("version", Value::Str("1.2".into()));
    }
    assert!(validate_lineage(&bad_version).is_err());

    let mut bad_time = base.clone();
    bad_time.set("created_at", Value::Str("yesterday".into()));
    assert!(validate_lineage(&bad_time).is_err());

    let mut bad_ext = base.clone();
    bad_ext.set("ext", Value::Arr(Vec::new()));
    assert!(validate_lineage(&bad_ext).is_err());

    let mut bad_sig = base;
    bad_sig.set("signature", Value::Obj(vec![("alg".into(), Value::Str("ed25519".into()))]));
    assert!(validate_lineage(&bad_sig).is_err());
}

#[test]
fn invalid_lineage_vectors_rejected_fail_closed() {
    let golden = load_v1_golden();
    let invalid = golden
        .get("invalid")
        .and_then(Value::arr)
        .expect("v1_golden.json missing 'invalid' array");

    let expected_cases = [
        "lineage_broken_parent_hash",
        "lineage_cycle",
        "lineage_craft_cycle",
        "lineage_merkle_root_mismatch",
    ];
    let mut seen: Vec<&str> = Vec::new();

    for entry in invalid {
        let kind = entry.get("kind").and_then(Value::str).unwrap_or("");
        if kind != "lineage" {
            continue;
        }
        let name = entry
            .get("name")
            .and_then(Value::str)
            .expect("invalid entry missing name");
        let doc = entry.get("doc").expect("invalid entry missing doc");

        let res = validate_lineage(doc);
        assert!(
            res.is_err(),
            "invalid lineage vector '{name}' was unexpectedly accepted"
        );
        seen.push(name);
    }

    for case in expected_cases {
        assert!(
            seen.contains(&case),
            "expected invalid lineage vector '{case}' was not found in v1_golden.json"
        );
    }
}
