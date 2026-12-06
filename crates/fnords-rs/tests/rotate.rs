//! The Rust `rotate` stage against the Python stage's output on a tiny Qwen3
//! (fixture: scripts/rotate_fixture.py).

use fnords::mlxq::io;
use fnords::stages::rotate::rotate_dir;
use std::path::Path;

#[test]
fn rotate_matches_python() {
    let fx = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/rotate");
    let tmp = tempfile::tempdir().unwrap();
    let info = rotate_dir(&fx.join("base"), tmp.path(), 123, true).unwrap();
    assert_eq!(info["untied"], true);
    assert_eq!(info["heads_rotated"], true);

    let (got, cfg) = io::load_model(&tmp.path().join("model")).unwrap();
    let (want, want_cfg) = io::load_model(&fx.join("python")).unwrap();
    assert_eq!(cfg["tie_word_embeddings"], false);
    assert_eq!(want_cfg["tie_word_embeddings"], false);
    assert_eq!(got.keys().collect::<Vec<_>>(), want.keys().collect::<Vec<_>>());
    let (mut n, mut exact) = (0usize, 0usize);
    for (k, w) in &want {
        let g = &got[k];
        assert_eq!((g.dtype, &g.shape), (w.dtype, &w.shape), "{k}");
        let (a, b) = (g.to_f32().unwrap(), w.to_f32().unwrap());
        for (x, y) in a.iter().zip(&b) {
            n += 1;
            if x == y {
                exact += 1;
            } else {
                // Different summation order than mlx's kernel: at most one bf16 step apart.
                let ulp = 2f32.powi(y.abs().max(1e-30).log2().floor() as i32 - 7);
                assert!((x - y).abs() <= ulp * 1.01, "{k}: {x} vs {y}");
            }
        }
    }
    assert!(exact as f64 / n as f64 > 0.95, "only {exact}/{n} values bit-identical");
}

#[test]
fn rotate_refuses_quantized_and_unknown_models() {
    let fx = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/rotate/base");
    let (mut w, mut cfg) = io::load_model(&fx).unwrap();
    cfg.insert("model_type".into(), "qwen3_moe".into());
    assert!(fnords::stages::rotate::rotate_weights(&mut w, &mut cfg, 1, true).is_err());
    cfg.insert("model_type".into(), "qwen3".into());
    cfg.insert("quantization".into(), serde_json::json!({"bits": 4, "group_size": 64}));
    assert!(fnords::stages::rotate::rotate_weights(&mut w, &mut cfg, 1, true).is_err());
}
