# MLX backend (`--features mlx`)

Rust ports of the Fnords `teacher_dump` and `recover_dwq` stages on [mlx-rs] 0.34
(MLX 0.32). No Python at run time.

| file | what |
|---|---|
| `rng.rs` | numpy's legacy MT19937 `permutation`, bit-exact, so splits and batch order match Python |
| `data.rs` | `load_calibration`, `iterate_batches`, dump `fingerprint` (HF `tokenizers` for `{"text"}` rows) |
| `model.rs` | dense decoder (qwen3, qwen2, llama incl. llama3 rope) over the mlx-lm weight layout, affine-quantized or float, per-layer bits from `config["quantization"]`; tensors overridable per call |
| `moe.rs` | MoE blocks for `model.rs` (Qwen3-MoE, Granite-MoE; `gather_mm` / `gather_qmm` like mlx-lm's `SwitchGLU`) and the REAP saliency probe (`backend::ExpertProbe`) for `reap_prune` |
| `teacher.rs` | top-k teacher dump + reader, same files and `index.json` as Python / `mlx_lm.dwq --target-dir` |
| `lora.rs` | selective LoRA (`recover_lora`): targets by bits + glob, mlx-lm init and Adam, unfused mlx-lm adapter output (Python `mlx_lm.load(adapter_path=)` loads it) |
| `measure.rs` | `backend::Measure` for `validate_gate` (ppl, KL, top-1, bits/weight on the test split, else valid); with or without a LoRA adapter |
| `dwq.rs` | `dwq_quantize` port (KL over teacher top-k, mlx Adam with bias correction), `evaluate` (ppl, KL, top-1) |

Parity (tiny random Qwen3, CPU): `scripts/dwq_parity.sh`. Same fingerprint and top-k ids,
teacher logits within 3e-6, DWQ KL 0.0867 → 0.0717 vs Python 0.0712, gate metrics equal to 1e-5; LoRA KL 0.0717 → 0.0617 vs Python 0.0712 → 0.0621 (random init differs, so not bit-exact).

Notes
- Like mlx-lm, DWQ also trains every float tensor outside quantized modules (norm weights,
  unquantized layers), because mlx-lm loads models unfrozen. Kept for parity.
- The student's top-k log-softmax is computed in float32 (mlx-lm's Metal kernel does too;
  its CPU fallback uses bfloat16), so CPU step losses differ from Python by a few percent.
- MoE: parity is `scripts/reap_parity.sh` (logits within 1e-6 of mlx-lm on tiny float models). MLX's CPU `gather_mm` only takes float32, so float16/bf16 float MoE weights run on Metal only (Python has the same limit); quantized experts are fine. No LoRA on expert (`switch_mlp`) layers.
- LoRA: no dropout, no LoRA on embeddings yet (both error out clearly).
- `grad_checkpoint` is not implemented yet (warns and ignores). Chat rows (`messages`) and
  `data.hf` are not supported yet.
- Linux (CPU) builds need `scripts/patch-mlx-sys-linux.sh` once; macOS builds use Metal.

Drive it until the CLI lands: `cargo run --release --features mlx --example mlx_dwq -- run recipe.yaml`.

[mlx-rs]: https://github.com/oxideai/mlx-rs
