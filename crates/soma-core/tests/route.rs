// SPDX-License-Identifier: Apache-2.0
//! soma-core picks the same crafts as the Python harness's CraftRouter, on the
//! shared cases in tests/data/route_cases.json (which the Python router wrote).

use soma_core::bundle::Craft;
use soma_core::route::{cosine_similarity, route, route_with_vectors, score_with_vectors, MAX_ON_DEMAND};
use soma_core::value::{parse_json, Value};

fn strs(v: Option<&Value>) -> Vec<String> {
    v.and_then(|v| v.arr()).unwrap_or(&[]).iter().filter_map(|s| s.str()).map(String::from).collect()
}

#[test]
fn routes_like_the_python_harness() {
    let text = include_str!("data/route_cases.json");
    let doc = parse_json(text).unwrap();
    let crafts: Vec<Craft> = doc
        .get("crafts")
        .and_then(|c| c.arr())
        .unwrap()
        .iter()
        .map(|c| {
            let s = |k: &str| c.get(k).and_then(|v| v.str()).unwrap_or("").to_string();
            Craft {
                name: s("name"),
                version: "0.1.0".into(),
                kind: "lora".into(),
                hash: s("hash"),
                dir: String::new(),
                mount: s("mount"),
                weights: Vec::new(),
                domains: strs(c.get("domains")),
                keywords: strs(c.get("keywords")),
                exclusive_group: s("group"),
                receipts: Vec::new(),
                doc: Value::Null,
            }
        })
        .collect();
    let cases = doc.get("cases").and_then(|c| c.arr()).unwrap();
    assert!(cases.len() >= 10);
    for case in cases {
        let prompt = case.get("prompt").and_then(|p| p.str()).unwrap();
        let domains = strs(case.get("domains"));
        let doms: Vec<&str> = domains.iter().map(|s| s.as_str()).collect();
        let max = case.get("max_on_demand").and_then(|m| m.int()).unwrap() as usize;
        let got: Vec<String> = route(&crafts, prompt, &doms, max).into_iter().map(|p| p.name).collect();
        assert_eq!(got, strs(case.get("want")), "{prompt:?}");
    }
}

#[test]
fn a_pick_says_why_and_carries_the_hash_for_zebra() {
    let c = Craft {
        name: "rust-nostd".into(),
        version: "0.1.0".into(),
        kind: "lora".into(),
        hash: "blake3:aa".into(),
        dir: String::new(),
        mount: "on_demand".into(),
        weights: Vec::new(),
        domains: vec!["rust".into()],
        keywords: vec!["no_std".into(), "alloc".into()],
        exclusive_group: String::new(),
        receipts: Vec::new(),
        doc: Value::Null,
    };
    let p = route(std::slice::from_ref(&c), "no_std alloc in Rust", &[], MAX_ON_DEMAND);
    assert_eq!(p.len(), 1);
    assert_eq!((p[0].hash.as_str(), p[0].scale, p[0].score), ("blake3:aa", 1.0, 4.0));
    assert_eq!(p[0].why, r#"keyword "no_std", keyword "alloc", domain "rust""#);
    assert!(route(&[c], "nothing here", &[], MAX_ON_DEMAND).is_empty());
}

#[test]
fn trigger_vectors_add_cosine_similarity_like_the_harness() {
    assert!((cosine_similarity(&[1.0, 0.0], &[1.0, 0.0]) - 1.0).abs() < 1e-12);
    assert_eq!(cosine_similarity(&[1.0, 0.0], &[0.0, 1.0]), 0.0);
    assert_eq!(cosine_similarity(&[0.0, 0.0], &[1.0, 0.0]), 0.0);

    let craft = Craft {
        name: "rust-nostd".into(),
        version: "0.1.0".into(),
        kind: "lora".into(),
        hash: "blake3:aa".into(),
        dir: String::new(),
        mount: "on_demand".into(),
        weights: Vec::new(),
        domains: Vec::new(),
        keywords: Vec::new(),
        exclusive_group: String::new(),
        receipts: Vec::new(),
        doc: Value::Null,
    };
    let (score, hits) = score_with_vectors(&craft, "nothing", &[], Some(&[1.0, 0.0]), Some(&[1.0, 0.0]));
    assert!((score - 2.0).abs() < 1e-12);
    assert!(hits.iter().any(|h| h == "trigger_vec"));

    let picks = route_with_vectors(
        std::slice::from_ref(&craft),
        "nothing",
        &[],
        MAX_ON_DEMAND,
        Some(&[1.0, 0.0]),
        &[("rust-nostd", vec![1.0, 0.0])],
    );
    assert_eq!(picks.len(), 1);
    let miss = route_with_vectors(
        &[craft],
        "nothing",
        &[],
        MAX_ON_DEMAND,
        Some(&[1.0, 0.0]),
        &[],
    );
    assert!(miss.is_empty());
}

#[test]
fn trigger_vec_rejects_traversal_paths() {
    struct PanicFs;
    impl soma_core::bundle::Fs for PanicFs {
        fn read(&self, path: &str) -> Result<Vec<u8>, String> {
            panic!("trigger_vec must reject unsafe path before reading: {path}");
        }
        fn files(&self, _dir: &str) -> Result<Vec<String>, String> {
            Ok(Vec::new())
        }
    }
    for bad in ["../secret.json", "/etc/passwd", "a\\b.json", "./vec.json", ""] {
        let craft = Craft {
            name: "bad".into(),
            version: "0.1.0".into(),
            kind: "lora".into(),
            hash: "blake3:bb".into(),
            dir: "crafts/bad.craft".into(),
            mount: "on_demand".into(),
            weights: Vec::new(),
            domains: Vec::new(),
            keywords: Vec::new(),
            exclusive_group: String::new(),
            receipts: Vec::new(),
            doc: parse_json(&format!(r#"{{"router":{{"trigger_vec":"{}"}}}}"#, bad.replace('\\', "\\\\"))).unwrap(),
        };
        assert!(soma_core::route::trigger_vec(&PanicFs, &craft).is_none(), "{bad:?}");
    }
}
