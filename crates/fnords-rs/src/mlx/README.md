# MLX backend (`--features mlx`)

Rust ports of the Fnords `teacher_dump` and `recover_dwq` stages on [mlx-rs] 0.34
(MLX 0.32). No Python at run time.

| file | what |
|---|---|
| `rng.rs` | numpy's legacy MT19937 `permutation`, bit-exact, so splits and batch order match Python |
| `data.rs` | `load_calibration`, `iterate_batches`, dump `fingerprint` (HF `tokenizers` for `{"text"}` rows) |
| `model.rs` | dense decoder (qwen3, qwen2, llama incl. llama3 rope) over the mlx-lm weight layout, affine-quantized or float, per-layer bits from `config["quantization"]`; tensors overridable per call |
| `teacher.rs` | top-k teacher dump + reader, same files and `index.json` as Python / `mlx_lm.dwq --target-dir` |
| `grads.rs` | `plan_bits` gradient pass (`DistillGrads`): distill-loss gradients at the low-bit weights, summed over `num_batches` |
| `dwq.rs` | `dwq_quantize` port (KL over teacher top-k, mlx Adam with bias correction), `evaluate` (ppl, KL, top-1) |

plan_bits parity (tiny random Qwen3 bf16, CPU, Python teacher dump): same bit plan and planned bpw as the Python stage; per-layer sensitivities within 1e-5 to 8e-3 relative (bf16 gradients).

Parity (tiny random Qwen3, CPU): `scripts/dwq_parity.sh`. Same fingerprint and top-k ids,
teacher logits within 3e-6, DWQ KL 0.0867 → 0.0717 vs Python 0.0712.

Notes
- Like mlx-lm, DWQ also trains every float tensor outside quantized modules (norm weights,
  unquantized layers), because mlx-lm loads models unfrozen. Kept for parity.
- The student's top-k log-softmax is computed in float32 (mlx-lm's Metal kernel does too;
  its CPU fallback uses bfloat16), so CPU step losses differ from Python by a few percent.
- `grad_checkpoint` is not implemented yet (warns and ignores). Chat rows (`messages`) and
  `data.hf` are not supported yet.
- Linux (CPU) builds need `scripts/patch-mlx-sys-linux.sh` once; macOS builds use Metal.

Drive it until the CLI lands: `cargo run --release --features mlx --example mlx_dwq -- run recipe.yaml`.

[mlx-rs]: https://github.com/oxideai/mlx-rs
