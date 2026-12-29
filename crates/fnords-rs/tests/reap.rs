//! REAP weight surgery on a synthetic MLX-quantized Granite-style MoE.

use fnords::stages::reap::{choose, discover, keep_count, prune_model, tensor_names};
use safetensors::tensor::TensorView;
use safetensors::{Dtype, SafeTensors};
use std::collections::HashMap;

fn tensor(rows: usize, row_len: usize, tag: u8) -> (Vec<usize>, Vec<u8>) {
    // Row i is filled with bytes (tag, i): lets the test see which expert landed where.
    let mut d = Vec::new();
    for i in 0..rows {
        for j in 0..row_len {
            d.push(if j % 2 == 0 { tag } else { i as u8 });
        }
    }
    (vec![rows, row_len / 4], d)
}

#[test]
fn prunes_router_and_experts_on_the_expert_axis() {
    let tmp = tempfile::tempdir().unwrap();
    let src = tmp.path().join("src");
    std::fs::create_dir_all(&src).unwrap();
    let n = 8;
    let mut owned: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
    for l in 0..2 {
        let b = format!("model.layers.{l}.block_sparse_moe");
        for p in ["gate", "up", "down"] {
            for (s, t) in [("weight", 1u8), ("scales", 2), ("biases", 3)] {
                let (sh, d) = tensor(n, 16, t);
                owned.push((format!("{b}.switch_mlp.{p}_proj.{s}"), vec![sh[0], 2, 2], d));
            }
        }
        let (sh, d) = tensor(n, 8, 9);
        owned.push((format!("{b}.router.layer.weight"), sh, d));
        let (sh, d) = tensor(4, 8, 5);
        owned.push((format!("model.layers.{l}.self_attn.q_proj.weight"), sh, d));
    }
    let views: Vec<(String, TensorView)> = owned.iter().map(|(k, s, d)| (k.clone(), TensorView::new(Dtype::U32, s.clone(), d).unwrap())).collect();
    let meta: HashMap<String, String> = [("format".to_string(), "mlx".to_string())].into();
    safetensors::serialize_to_file(views, &Some(meta), &src.join("model.safetensors")).unwrap();
    std::fs::write(src.join("config.json"), r#"{"model_type": "granitemoe", "num_local_experts": 8, "num_experts_per_tok": 2}"#).unwrap();
    std::fs::write(src.join("tokenizer.json"), "{}").unwrap();

    let blocks = discover(&tensor_names(&src).unwrap());
    assert_eq!(blocks.len(), 2);
    assert_eq!(blocks[0].0, "model.layers.0.block_sparse_moe.router.layer");
    assert_eq!(blocks[1].1.len(), 3);

    let n_keep = keep_count(8, 2, 0.25).unwrap();
    assert_eq!(n_keep, 6);
    assert!(keep_count(8, 7, 0.25).is_err());
    let sal0 = [0.1, 0.9, 0.0, 0.5, 0.5, 0.3, 0.8, 0.2];
    let keep0 = choose(&sal0, n_keep);
    assert_eq!(keep0, vec![1, 3, 4, 5, 6, 7]);
    let keep1 = vec![0, 1, 2, 3, 4, 5];

    let dst = tmp.path().join("dst");
    prune_model(&src, &dst, &blocks, &[keep0.clone(), keep1], n).unwrap();
    let bytes = std::fs::read(dst.join("model.safetensors")).unwrap();
    let st = SafeTensors::deserialize(&bytes).unwrap();
    let t = st.tensor("model.layers.0.block_sparse_moe.switch_mlp.down_proj.scales").unwrap();
    assert_eq!(t.shape()[0], 6);
    let rows: Vec<u8> = t.data().chunks(t.data().len() / 6).map(|r| r[1]).collect();
    assert_eq!(rows, keep0.iter().map(|&i| i as u8).collect::<Vec<_>>());
    assert!(t.data().chunks(2).all(|c| c[0] == 2));
    assert_eq!(st.tensor("model.layers.0.block_sparse_moe.router.layer.weight").unwrap().shape(), &[6, 2]);
    assert_eq!(st.tensor("model.layers.1.self_attn.q_proj.weight").unwrap().shape(), &[4, 2]);
    let cfg: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dst.join("config.json")).unwrap()).unwrap();
    assert_eq!(cfg["num_local_experts"], 6);
    assert!(dst.join("tokenizer.json").exists());
    let (_, m) = SafeTensors::read_metadata(&bytes).unwrap();
    assert_eq!(m.metadata().as_ref().unwrap()["format"], "mlx");
}

#[test]
fn keep_count_rounds_only_exact_half_to_even() {
    assert_eq!(keep_count(7, 0, 0.5).unwrap(), 3); // 3.5 -> 4 removed
    assert_eq!(keep_count(10, 0, 0.34999999999995).unwrap(), 7); // 3.4999999999995 -> 3 removed
    assert!(keep_count(8, 2, f64::NAN).is_err());
    assert!(keep_count(8, 2, -0.1).is_err());
}
