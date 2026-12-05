//! Plans and digests must match the Python runner for every shipped recipe.

use fnords::{runner, Recipe};
use serde_json::Value;
use std::path::Path;

#[test]
fn plans_and_digests_match_python() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let fixture: Value = serde_json::from_str(include_str!("fixtures/python_plans.json")).unwrap();
    let obj = fixture.as_object().unwrap();
    assert!(obj.len() >= 5);
    for (file, want) in obj {
        let r = Recipe::load(root.join(file)).unwrap();
        assert_eq!(r.digest(), want["recipe_digest"].as_str().unwrap(), "{file}: recipe digest");
        let plans = runner::plan(&r).unwrap();
        let got: Vec<Value> = plans
            .iter()
            .map(|p| serde_json::json!([p.id, p.model, p.teacher, p.adapter, p.baseline, p.digest]))
            .collect();
        assert_eq!(Value::Array(got), want["plans"], "{file}: plans");
    }
}
