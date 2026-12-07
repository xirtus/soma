// SPDX-License-Identifier: Apache-2.0
//! Cross-language v1.0 parity tests against the Python-generated golden fixture
//! (`packages/soma-contract/vectors/v1_golden.json`).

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
