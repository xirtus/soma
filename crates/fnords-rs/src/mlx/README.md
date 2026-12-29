# MLX backend (`--features mlx`)

Rust ports of the Fnords `teacher_dump`, `recover_dwq` and `recover_lora` stages on [mlx-rs] 0.34
(MLX 0.32). No Python at run time.

| file | what |
|---|---|
| `rng.rs` | numpy's legacy MT19937 `permutation`, bit-exact, so splits and batch order match Python |
| `data.rs` | `load_calibration`, `iterate_batches`, dump `fingerprint` (HF `tokenizers` for `{"text"}` rows) |
| `model.rs` | dense decoder (qwen3, qwen2, llama; default, linear and llama3 rope scaling) over the mlx-lm weight layout, affine-quantized or float, per-layer bits from `config["quantization"]`; tensors overridable per call |
| `moe.rs` | MoE blocks for `model.rs` (Qwen3-MoE, Granite-MoE; `gather_mm` / `gather_qmm` like mlx-lm's `SwitchGLU`) and the REAP saliency probe (`backend::ExpertProbe`) for `reap_prune` |
| `teacher.rs` | top-k teacher dump + reader, same files and `index.json` as Python / `mlx_lm.dwq --target-dir` |
| `grads.rs` | `plan_bits` gradient pass (`DistillGrads`): distill-loss gradients at the low-bit weights, summed over `num_batches` |
| `lora.rs` | selective LoRA (`recover_lora`): targets by bits + glob, mlx-lm init, Adam and dropout, optional CE term, shared start (`FNORDS_LORA_INIT`), unfused mlx-lm adapter output (Python `mlx_lm.load(adapter_path=)` loads it) |
| `measure.rs` | `backend::Measure` for `validate_gate` (ppl, KL, top-1, bits/weight on the test split, else valid); with or without a LoRA adapter |
| `../mlxq/mlxk.rs` | with this feature, `quantize_mixed` and `plan_bits` quantize through MLX's own kernels (device-exact vs Python, Metal included); `FNORDS_QUANT_BACKEND=rust` forces the pure-Rust kernels (bit-exact with MLX's CPU kernels) |
| `chunk.rs` | chunked, checkpointed output head and checkpointed blocks for training; chunked evaluation |
| `generate.rs` | the distillery's local teacher: chat template (minijinja), KV-cached generation, `mlx_lm` sampling (`argmax`, or seeded `categorical`); identical text to `mlx_lm.generate` on the tiny model (`scripts/distillery_teacher_parity.sh`) |
| `dwq.rs` | `dwq_quantize` port (KL over teacher top-k, mlx Adam with bias correction), `evaluate` (ppl, KL, top-1) |

plan_bits parity (tiny random Qwen3 bf16, CPU, Python teacher dump): same bit plan and planned bpw as the Python stage; per-layer sensitivities within 1e-5 to 8e-3 relative (bf16 gradients).

Parity (tiny random Qwen3, CPU): `scripts/dwq_parity.sh`. Same fingerprint and top-k ids,
teacher logits within 3e-6, DWQ KL 0.0867 → 0.0717 vs Python 0.0712, gate metrics equal to 1e-5.

LoRA parity (tiny random Llama with llama3 and linear rope, tiny Qwen3, CPU): `scripts/lora_parity.sh`.
Rust redoes Python's `recover_lora` on the same model, teacher dump and LoRA start. KL before and
after agree to 1e-6, every step's loss to under 3e-5 (relative; the script fails above 1e-4), also
with `ce_weight` and several `match` globs; the Rust adapter scores the same when stock mlx-lm
loads it.

## The one LoRA implementation

This is the only Rust `recover_lora`. The earlier standalone spike (`packages/fnords-rs`,
`fnords-lora`, PR 8) was folded in here: its shared-start trick, per-step log, dropout, linear
rope scaling and unit tests live in `lora.rs`, `model.rs` and `dwq.rs`. What was dropped and why:
`export_batches.py` (batching is ported bit-exactly in `data.rs`), `bench_python.py` (the Python
stage itself is the baseline now, see below) and `eval_adapter.py` (`validate_gate` loads adapters
on both sides).

Both stages, Python and Rust, write next to the adapter in `stages/<id>/`:
- `adapter_init.safetensors`: the LoRA matrices training started from;
- `train_log.json`: `losses` and `step_seconds` per step, `train_tokens` (real, unpadded),
  `train_seconds`, `tokens_per_sec`, `peak_memory_train_bytes`, `backend`, `init_from`.

Set `FNORDS_LORA_INIT=<adapter_init.safetensors>` and either side starts from those matrices
instead of a fresh draw (keys and shapes are checked). To compare speed or quality on a real
model, run the recipe in Python, copy the workdir, then redo the stage in Rust from Python's start:

```sh
fnords run recipe.yaml                       # Python (mlx_recover)
cp -r runs/x runs/x-rs
FNORDS_LORA_INIT=runs/x/stages/<id>/adapter_init.safetensors \
  cargo run --release --features mlx --example mlx_dwq -- run recipe.yaml --workdir runs/x-rs --redo <id>
```

Notes
- Like mlx-lm, DWQ also trains every float tensor outside quantized modules (norm weights,
  unquantized layers), because mlx-lm loads models unfrozen. Kept for parity.
- The student's top-k log-softmax is computed in float32 (mlx-lm's Metal kernel does too;
  its CPU fallback uses bfloat16), so CPU step losses differ from Python by a few percent.
- MoE: parity is `scripts/reap_parity.sh` (logits within 1e-6 of mlx-lm on tiny float models). MLX's CPU `gather_mm` only takes float32, so float16/bf16 float MoE weights run on Metal only (Python has the same limit); quantized experts are fine. No LoRA on expert (`switch_mlp`) layers.
- LoRA: no LoRA on embeddings yet (errors out clearly; exclude the embedding with `match`). A fresh
  init draws from a different random stream than Python's, hence `FNORDS_LORA_INIT`. Dropout masks
  differ from Python's for the same reason.
- Rope types other than default, linear and llama3 (yarn, longrope) are refused instead of
  silently running unscaled.
- Memory (`chunk.rs`): logits are made 256 tokens at a time (`FNORDS_LOGIT_CHUNK`), the head is
  checkpointed per chunk and every block is checkpointed in training (`FNORDS_GRAD_CHECKPOINT=0`
  turns blocks off; on regardless of the recipe's `grad_checkpoint`, but off while LoRA dropout
  is above 0, because a recomputed block would draw a new mask). `teacher_dump` can run one
  block at a time (`FNORDS_LAYERWISE=1|0|auto`, auto above `FNORDS_LAYERWISE_GB`, default 4).
- Chat rows (`messages`) and
  `data.hf` are not supported yet.
- mlx-sys is vendored and patched (`crates/third_party/mlx-sys`, see FNORDS-PATCHES.md): MLX 0.32.5
  instead of 0.32.2 (2x faster backward, now on par with Python), and Linux CPU builds work
  with just `libopenblas-dev liblapack-dev liblapacke-dev cmake`. macOS builds use Metal.
- Speed check: `mlx_dwq bench <model>` and its Python twin `scripts/bench_step.py <model>`.

Drive it until the CLI lands: `cargo run --release --features mlx --example mlx_dwq -- run recipe.yaml`.

[mlx-rs]: https://github.com/oxiglade/mlx-rs
