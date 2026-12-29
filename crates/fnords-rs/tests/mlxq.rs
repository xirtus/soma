//! MLX affine quantization parity against vectors produced by `mx.quantize` / `mx.dequantize`
//! (mlx 0.32.5, CPU) on a bf16 4x128 matrix with group_size 32, every bit width.

use fnords::mlxq::io::{self, Tensor, Weights};
use fnords::mlxq::{affine, mixed, plan, Params};
use safetensors::Dtype;
use serde_json::{json, Map};
use std::path::Path;

#[test]
fn quantize_and_dequantize_match_mlx() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let t = io::load_dir(&dir).unwrap();
    let w = t["w"].to_f32().unwrap();
    let round = io::rounder(t["w"].dtype);
    for bits in affine::BITS {
        let (pk, mut s, mut b) = affine::quantize(&w, 128, bits, 32);
        io::round_to(&mut s, t["w"].dtype);
        io::round_to(&mut b, t["w"].dtype);
        assert_eq!(pk, t[&format!("q{bits}")].to_u32().unwrap(), "codes, {bits} bits");
        assert_eq!(s, t[&format!("s{bits}")].to_f32().unwrap(), "scales, {bits} bits");
        assert_eq!(b, t[&format!("b{bits}")].to_f32().unwrap(), "biases, {bits} bits");
        let d = affine::dequantize(&pk, &s, &b, 128, bits, 32, round);
        assert_eq!(d, t[&format!("d{bits}")].to_f32().unwrap(), "dequantized, {bits} bits");
    }
}

#[test]
fn allocate_spends_budget_on_most_sensitive() {
    let rows = vec![
        plan::Row { path: "a".into(), size: 1000, sensitivity: 0.1 },
        plan::Row { path: "b".into(), size: 1000, sensitivity: 0.9 },
        plan::Row { path: "c".into(), size: 1000, sensitivity: -1.0 },
    ];
    let cfg = plan::PlanCfg {
        low: Params { bits: 3, group_size: 64 },
        high: Params { bits: 5, group_size: 64 },
        target_bpw: 4.2,
        pinned: vec![],
    };
    let (p, bpw) = plan::allocate(&rows, &cfg);
    assert_eq!(p["b"].bits, 5);
    assert_eq!(p["a"].bits, 3);
    assert_eq!(p["c"].bits, 3);
    assert!((bpw - (3.5 + 2.0 / 3.0)).abs() < 1e-12);
}

#[test]
fn mixed_reads_quantization_config_and_requantizes() {
    let mut config = Map::new();
    config.insert("quantization_config".into(), json!({"bits": 4, "group_size": 64, "mode": "affine"}));
    let mut w = Weights::new();
    // One 2x64 layer already quantized at 4 bits, group 64: 8 u32 words per row.
    w.insert("a.weight".into(), Tensor::from_u32(&vec![0u32; 16], vec![2, 8]));
    w.insert("a.scales".into(), Tensor::from_f32(&vec![0.1; 2], Dtype::F32, vec![2, 1]).unwrap());
    w.insert("a.biases".into(), Tensor::from_f32(&vec![0.0; 2], Dtype::F32, vec![2, 1]).unwrap());
    let resolve = |_: &str| Some(Params { bits: 4, group_size: 64 });
    let settings = mixed::Settings { default_bits: 4, group_size: 64, requantize: false, resolve: &resolve };
    let err = match mixed::run(&mut w, &mut config, &settings) {
        Ok(_) => panic!("already-quantized model should require requantize"),
        Err(e) => e,
    };
    assert!(err.to_string().contains("already quantized"), "{err}");

    let resolve = |_: &str| Some(Params { bits: 3, group_size: 32 });
    let settings = mixed::Settings { default_bits: 4, group_size: 64, requantize: true, resolve: &resolve };
    let rep = mixed::run(&mut w, &mut config, &settings).unwrap();
    assert_eq!(rep.requantized, vec!["a".to_string()]);
    let q = config.get("quantization").and_then(|v| v.as_object()).unwrap();
    let layer = q.get("a").and_then(|v| v.as_object()).unwrap();
    assert_eq!(layer.get("bits").and_then(|v| v.as_u64()), Some(3));
    assert_eq!(layer.get("group_size").and_then(|v| v.as_u64()), Some(32));
    assert_eq!(config.get("quantization_config"), config.get("quantization"));
    assert!(rep.bits_per_weight.is_finite() && rep.bits_per_weight > 0.0);
}

#[test]
fn mixed_resolves_rule_group_size_before_divisibility_check() {
    let mut config = Map::new();
    let weight = Tensor::from_f32(&vec![0.25f32; 2 * 32], Dtype::F32, vec![2, 32]).unwrap();
    let mut w = Weights::new();
    w.insert("a.weight".into(), weight);
    let resolve = |_: &str| Some(Params { bits: 4, group_size: 32 });
    let settings = mixed::Settings { default_bits: 4, group_size: 64, requantize: false, resolve: &resolve };
    let rep = mixed::run(&mut w, &mut config, &settings).unwrap();
    assert!(rep.quant_map.contains_key("a"));
    assert_eq!(w["a.weight"].dtype, Dtype::U32);
    assert_eq!(w["a.scales"].shape, vec![2, 1]);
}

#[test]
fn plan_handles_nan_sensitivity_and_zero_batches() {
    let rows = vec![
        plan::Row { path: "a".into(), size: 1000, sensitivity: f64::NAN },
        plan::Row { path: "b".into(), size: 1000, sensitivity: 0.9 },
    ];
    let cfg = plan::PlanCfg {
        low: Params { bits: 3, group_size: 64 },
        high: Params { bits: 5, group_size: 64 },
        target_bpw: 4.2,
        pinned: vec![],
    };
    let (p, bpw) = plan::allocate(&rows, &cfg);
    assert!(bpw.is_finite());
    assert!(p.contains_key("a") && p.contains_key("b"));

    let mut w = Weights::new();
    w.insert("a.weight".into(), Tensor::from_f32(&vec![0.1f32; 2 * 64], Dtype::F32, vec![2, 64]).unwrap());
    let grads = w.clone();
    let err = plan::sensitivity(&w, &grads, 0, &cfg).unwrap_err();
    assert!(err.to_string().contains("at least one batch"), "{err}");
}
