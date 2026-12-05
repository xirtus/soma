# fnords-lora (Rust, mlx-rs)

A Rust port of the Fnords `recover_lora` stage (`packages/mlx-recover/src/mlx_recover/stages/recover_lora.py`)
on [mlx-rs](https://github.com/oxiglade/mlx-rs) `0.34.0` (which builds MLX `v0.32.2` through mlx-c).

It does one thing: train LoRA adapters on the low-bit quantized linears of an MLX model against a
disk-backed top-k teacher dump, then evaluate before/after and save the adapter in stock mlx-lm
format. Everything else (calibration data, batching, teacher dump, quantization) stays in Python;
the Rust side reads exported batches, so batch `i` is bit-identical on both sides.

What matches the Python stage:

| | Python (`recover_lora.py` / `ops.py`) | Rust |
|---|---|---|
| targets | `select_targets`: quantized modules with `bits <= max_bits` matching any glob, sorted | same (fnmatch-style globs, sorted paths) |
| LoRA | mlx-lm `LoRALinear`: `y = base(x) + (scale * (dropout(x) @ a) @ b).astype(x.dtype)`, `a ~ U(±1/sqrt(in))` `[in, r]`, `b = 0` `[r, out]` | same |
| base | frozen `QuantizedLinear` (`quantized_matmul`, transpose) | same, per-layer bits/group_size from `config["quantization"][path]` |
| loss | `ops.distill_loss`: KL(teacher ‖ student) on teacher top-k ids, both log-softmaxed over k, `/T`, masked mean; `+ ce_weight * CE` | same |
| optimizer | `optim.Adam(lr)` (no bias correction) | same update rule, hand-written |
| eval | `ops.evaluate`: ppl, KL (T=1), top-1 agreement on `valid` | same formulas |
| output | `adapters.safetensors` (`<path>.lora_a/.lora_b`) + `adapter_config.json`, discarded if KL got worse | same |

Models: `model_type` `llama` (incl. `rope_scaling` type `llama3` and `linear`, tied or untied head,
optional q/k/v/o and MLP biases) and `qwen3` (q/k RMSNorm, tied or untied head). Embedding and
tied LM head may be quantized (gather + dequantize / `quantized_matmul` transposed).

## Verified so far (Linux, CPU, tiny random models)

`scripts/parity_tiny.py` builds a tiny Llama (llama3 rope scaling, quantized tied embedding) and a
tiny Qwen3 (untied 8-bit lm_head), runs the real `teacher_dump` + `quantize_mixed` stages (MLP at
3 bits), then trains with Python and Rust from the same LoRA init. Result on CPU:

* pre-training valid KL / ppl / top-1: identical to 6 significant digits (forward pass + loss parity);
* loss curves over 32 Adam steps: max relative difference 1.6e-5 (llama) / 3.6e-5 (qwen3);
* after-training KL identical; the Rust adapter loads with `mlx_lm.load(..., adapter_path=...)`
  and `eval_adapter.py` reproduces the Rust-reported valid KL exactly.
* `--ce-weight` and multiple `--match` globs also checked against Python.

Not verified here: Metal, real checkpoints (Llama 3.2 3B / Qwen3), speed and memory on the M5.

## Build (macOS, Apple Silicon)

Needs Xcode command line tools (`xcode-select --install`), CMake (`brew install cmake`) and Rust.

```sh
cd packages/fnords-rs
cargo build --release          # first build compiles MLX + Metal kernels (several minutes)
cargo test --release           # unit tests: KL loss, token mask, LoRA zero-init, llama3 freqs
```

## Compare against Python, end to end

From `packages/mlx-recover` with its venv active (`pip install -e '.[mlx]'`), and a finished
`fnords run` of a recipe that has `teacher_dump` and a `recover_lora` stage (e.g.
`recipes/local-llama3.2-3b-requant.yaml`; the model the LoRA stage trains on is the one before it,
here `recover_dwq`):

```sh
R=recipes/local-llama3.2-3b-requant.yaml
W=runs/local-llama3.2-3b-requant
M=$W/stages/recover_dwq/model          # input of recover_lora
T=$W/stages/teacher_dump/targets
RS=../fnords-rs
FLAGS="--rank 8 --scale 10 --lr 1e-4 --epochs 1 --max-bits 3 --temperature 2"   # = the recipe's recover_lora

# 0. sanity: tiny-model parity on Metal (seconds)
python $RS/scripts/parity_tiny.py --bin $RS/target/release/fnords-lora

# 1. the exact batches the stage sees (checks the teacher fingerprint)
python $RS/scripts/export_batches.py --recipe $R --model $M --out $W/batches --teacher $T

# 2. Rust (writes its LoRA init to $W/rs/adapter_init.safetensors)
$RS/target/release/fnords-lora --model $M --batches $W/batches --teacher $T --out $W/rs $FLAGS --report $W/rs/report.json

# 3. Python, same batches, same init
python $RS/scripts/bench_python.py --model $M --batches $W/batches --teacher $T --out $W/py $FLAGS \
    --init-adapter $W/rs/adapter_init.safetensors --report $W/py/report.json

# 4. one yardstick for both adapters: ops.evaluate on the held-out test split, via stock mlx-lm
python $RS/scripts/eval_adapter.py --recipe $R --model $M --teacher $T --out $W/eval_none.json
python $RS/scripts/eval_adapter.py --recipe $R --model $M --teacher $T --adapter $W/rs/adapter --out $W/eval_rs.json
python $RS/scripts/eval_adapter.py --recipe $R --model $M --teacher $T --adapter $W/py/adapter --out $W/eval_py.json
```

Run steps 2 and 3 one at a time with nothing else heavy open (16 GB). Both honour
`FNORDS_CACHE_GB` (MLX buffer-cache cap, default 1). If an adapter is discarded (KL got worse),
add `--keep-if-worse` to both to still score it.

Both `report.json`s share a schema: `train_time_s`, `tokens_per_sec` (real, unpadded tokens),
`mean_step_s`, `peak_memory_train_bytes` (peak after a reset just before training),
`peak_memory_bytes` (whole process), `before`/`after` metrics, `kl_before`/`kl_after`,
`losses` (per step), `wall_time_s`.

## CLI

```
fnords-lora --model DIR --batches DIR --teacher DIR --out DIR --report FILE
            [--rank 8] [--scale 2.0] [--dropout 0] [--lr 2e-5] [--epochs 1] [--max-bits 3]
            [--match GLOB...] [--temperature 2] [--ce-weight 0] [--seed 123]
            [--keep-if-worse] [--init-adapter FILE]
```

Defaults follow the smoke recipe's `recover_lora` line, except `--temperature`, which defaults to
the stage's own default (2.0). The adapter goes to `<out>/adapter/`.

## What's missing / honest caveats

* **Only `llama` and `qwen3`.** No MoE (`SwitchLinear`), no sliding-window layers, no yarn /
  longrope / dynamic rope, affine quantization only (no mxfp4/nvfp4).
* **No LoRA on embeddings.** If `model.embed_tokens` is quantized at `<= --max-bits`, the Python
  stage would wrap it in `LoRAEmbedding`; the Rust binary refuses and asks for a narrower `--match`.
* **Batching is not ported.** The Rust side needs `export_batches.py` (deliberately: identical
  batches is the point). Teacher dumps are read as-is.
* **Fresh LoRA init differs from Python's** (different RNG stream), so without `--init-adapter`
  the loss curves differ slightly; with it they match step for step.
* **No `mx.compile`, no gradient checkpointing.** Same as the Python stage, but it means activation
  memory for a 3B model at `batch_size 2 x 256` is whatever MLX's autodiff keeps.
* **KL kernel**: on Metal, mlx-lm's `kl_div_loss` uses a custom Metal kernel; Rust uses the plain
  op graph (`logsumexp`, `exp`, `sum`). Same math, tiny numeric differences possible.
* **Speed on Linux means nothing.** The Linux CPU build here is for correctness only.

### Linux dev build (not needed on the Mac)

mlx-sys 0.7 assumes macOS: it links `-framework Foundation`, and mlx-c only declares the
float16/bfloat16 accessors on ARM. To build and test on x86_64 Linux (CPU, OpenBLAS + LAPACKE),
a locally patched copy of mlx-sys was used through a cargo `[patch]` passed on the command line
(`cargo build --config <file with [patch.crates-io] mlx-sys = { path = ... }>`): link `stdc++`,
`lapacke`, `lapack`, `openblas` instead of the Apple frameworks, and stub the f16/bf16 accessors
(never called here). Nothing of that patch is in this repo. The crate itself only carries a
`#[cfg(not(target_os = "macos"))]` `mach_approximate_time` shim, because mlx-rs seeds its RNG
with that macOS symbol.
