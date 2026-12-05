//! MLX affine quantization parity against vectors produced by `mx.quantize` / `mx.dequantize`
//! (mlx 0.32.5, CPU) on a bf16 4x128 matrix with group_size 32, every bit width.

use fnords::mlxq::{affine, io, plan, Params};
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
