# Soma Quickstart

Soma runs on Linux, macOS, and Windows (x86_64 and ARM64) on any CPU or GPU. Pick the track that matches what you want to do:

1. **[Pure-Rust core & CLI tools (any OS, no Python)](#1-pure-rust-core--cli-tools-any-os-no-python)** — build `soma-core`, `soma-runtime`, `fnords`, and `soma-hub`.
2. **[Create and verify a `.soma` bundle (any OS, any model server)](#2-create-and-verify-a-soma-bundle-any-os-any-model-server)** — manage epochs, run deterministic evals, and serve bundles against Zebra, llama.cpp, vLLM, Ollama, or any OpenAI-compatible server.
3. **[Optional: Compress and recover a model with Fnords (`mlx-recover`)](#3-optional-compress-and-recover-a-model-with-fnords-mlx-recover)** — quantize a model, run DWQ + unfused recovery LoRA, verify the `.craft`, and export it.

---

## 1. Pure-Rust core & CLI tools (any OS, no Python)

The Rust workspace (`soma-core`, `soma-runtime`, `fnords-rs`, `soma-hub`) builds on Linux, macOS, and Windows with no Python runtime dependency. `soma-core` is `#![no_std]` with no default dependencies so it can be linked directly into applications and OS kernels.

You need Rust 1.89+ (`curl https://sh.rustup.rs -sSf | sh`).

```sh
git clone https://github.com/xirtus/soma && cd soma
cargo build --release --workspace
```

This builds the following binaries in `target/release/`:

| Binary | Crate | Purpose |
|---|---|---|
| `soma-daemon` | `soma-runtime` | HTTP/SSE runtime server for a `.soma` bundle (currently uses a placeholder text generator until wired to an inference backend) |
| `soma-distill` | `soma-runtime` | Harvest verified traces into a compact 16 KB EGM memory file |
| `soma-solve` | `soma-runtime` | Candidate search with verifier-guided pruning |
| `soma-review` | `soma-runtime` | Inspect, approve, or drop staged candidates in a bundle |
| `soma-bench` | `soma-runtime` | Runtime microbenchmark suite |
| `soma-gauntlet` | `soma-runtime` | Deterministic verification checks emitting a `soma.eval_report/0.1` JSON report |
| `fnords` | `fnords-rs` | Declarative recipe runner, quality gates, `.craft` packager, receipts, and REAP MoE pruning |
| `fnords-quant` | `fnords-rs` | Standalone quantization sensitivity planner |
| `soma-hub` | `soma-hub` | Local/static community hub (`keygen`, `sign-craft`, `init`, `submit`, `serve`, `list`, `pull`) |

Quick verification:

```sh
cargo test -p soma-core --features std
./target/release/soma-bench --json | head -n 20
./target/release/fnords --help
./target/release/soma-hub --help
```

---

## 2. Create and verify a `.soma` bundle (any OS, any model server)

The Python contract library (`packages/soma-contract`) and bundle harness (`packages/soma-harness`) never load model weights themselves. They run on any CPU and talk to whatever OpenAI-compatible model server you point them at (`zebra`, `llama.cpp`, `vLLM`, `Ollama`, `mlx_lm.server`, or a remote API).

Requires Python 3.11+:

```sh
python3 -m venv .venv && source .venv/bin/activate
pip install -e packages/soma-contract -e packages/soma-harness
```

### 2.1 Verify an existing craft and initialize a bundle

```sh
# Recompute every file hash in the example craft and validate against CONTRACT.md
soma-contract verify-craft packages/soma-contract/examples/demo.soma/crafts/example@0.1.0.craft

# Initialize a new bundle pointing at any local base model directory
soma init my.soma --name my --base-id local/my-model --base-path /path/to/base-model-dir
soma status -C my.soma
```

A `.soma` bundle tracks immutable snapshots (`epochs/epoch_NNNN.toml`) behind one atomic pointer (`manifest.toml`). Promoting a craft writes a new epoch after comparing baseline vs. candidate against an external verifier; `soma rollback -C my.soma` flips `manifest.toml` back to the previous epoch without modifying any files in place.

See [`packages/soma-harness/README.md`](../packages/soma-harness/README.md) for configuring `models.toml`, running `soma promote`, `soma learn`, `soma tune`, and the nightly `soma work` / `soma sleep` loop.

### 2.2 Run the deterministic Rust coding evals

```sh
# Validate that every task fails on its broken baseline and passes on its reference fix
evals/soma-eval validate

# Score any OpenAI-compatible model endpoint
evals/soma-eval run --endpoint http://127.0.0.1:8080/v1 --model my-model --out report.json
```

See [`evals/README.md`](../evals/README.md) for details.

### 2.3 Sign and share a `.craft` with `soma-hub`

[`soma-hub`](../crates/soma-hub/README.md) is a single binary over a plain directory, not a hosted service. It takes a signed craft, re-measures it in a networkless sandbox, signs what it measured, and serves static files that clients verify before staging.

```sh
cargo build --release -p soma-hub
./target/release/soma-hub keygen ~/.soma/author.key
./target/release/soma-hub sign-craft path/to/my.craft --key ~/.soma/author.key
```

---

## 3. Optional: Compress and recover a model with Fnords (`mlx-recover`)

`packages/mlx-recover` runs declarative YAML compression and recovery recipes on top of MLX. GPU acceleration uses Metal on macOS; Linux supports the MLX CPU backend (`mlx[cpu]`) for tests and small runs. For NVIDIA CUDA / PyTorch workflows, produce a standard `safetensors` adapter directory and package/verify it with `soma-contract` or `fnords-rs`.

You need Python 3.11+ and about 6 GB of free disk for the `Qwen3-0.6B` release recipe.

### 3.1 Install

```sh
# macOS (Metal GPU):
pip install -e packages/soma-contract -e "packages/mlx-recover[mlx,hf,soma]" -e packages/soma-harness

# Linux (CPU-only, for tests and small models):
pip install "mlx[cpu]" mlx-lm && pip install -e packages/soma-contract -e "packages/mlx-recover[soma,dev]" -e packages/soma-harness
```

### 3.2 Run a compression + recovery recipe

```sh
cd packages/mlx-recover
fnords plan    recipes/release-qwen3-0.6b.yaml     # shows the stages; loads nothing
fnords run     recipes/release-qwen3-0.6b.yaml     # downloads Qwen/Qwen3-0.6B (1.5 GB) on first run
fnords compare recipes/release-qwen3-0.6b.yaml     # size against quality, one row per gate
```

The default recipe runs uniform 4-bit quantization, then DWQ (tunes quantization scales against the float model's outputs), then a small LoRA kept separate from the base weights. Calibration text comes from the first rows of `allenai/tulu-3-sft-mixture`. Any stage that regresses quality is discarded automatically, and finished stages are skipped on re-run.

Outputs under `runs/release-qwen3-0.6b/`:

| Path | What it is |
|---|---|
| `stages/u4_dwq/model/` | The 4-bit quantized base model folder. |
| `qwen3-0.6b-recover.craft/` | The unfused adapter as a `.craft`: manifest pins the base model's exact BLAKE3 hash, every file hash, recipe metadata, and gate metrics. |
| `base.json` | The 4-bit model's tree hash, which the craft is pinned to. |

For a larger model, use `recipes/release-qwen3-1.7b.yaml` (3.4 GB download; scoring the float model peaks around 12.7 GB RAM).

### 3.3 Serve and test the result

With [Zebra](https://github.com/xirtus/Zebra) (cross-platform Rust inference server that keeps the craft separate and lets each request choose whether to apply it):

```sh
git clone https://github.com/xirtus/Zebra ~/src/Zebra && (cd ~/src/Zebra && cargo build --release)
ZEBRA=~/src/Zebra/target/release/zebra
RUN=runs/release-qwen3-0.6b

$ZEBRA import $RUN/stages/u4_dwq/model qwen3-0.6b.gguf
$ZEBRA serve qwen3-0.6b.gguf --port 8080 --no-think --craft recover=$RUN/qwen3-0.6b-recover.craft

curl -s http://127.0.0.1:8080/v1/chat/completions -H 'content-type: application/json' -d '{
  "messages": [{"role": "user", "content": "Explain what a mutex is in two sentences."}],
  "crafts": ["recover"], "max_tokens": 120}'
```

Omit `"crafts"` and the same server answers with the bare 4-bit model.

Or directly with `mlx-lm`:

```sh
mlx_lm.generate --model $RUN/stages/u4_dwq/model --adapter-path $RUN/qwen3-0.6b-recover.craft/adapters \
  --prompt "Explain what a mutex is in two sentences."
```

### 3.4 Verify, bundle, and export

```sh
soma-contract verify-craft $RUN/qwen3-0.6b-recover.craft

soma init my.soma --name my --base-id local/qwen3-0.6b-4bit --base-path $RUN/stages/u4_dwq/model
soma status -C my.soma

fnords export recipes/release-qwen3-0.6b.yaml --repo-id YOU/Qwen3-0.6B-4bit-fnords --out publish
```

`fnords export` writes the quantized base with its model card first, then recomputes the base hash and re-pins the craft so the published model card is covered by `[base].hash`.

One honest limit: the coding gate in [`evals/`](../evals/README.md) is too hard for 0.6B or 1.7B models to pass reliably, so a recovery craft for models that small cannot be promoted on that suite. The nightly loop's first real run used Llama 3.2 3B with generated tasks.

---

## What was actually run

- **Pure-Rust workspace (`cargo build --release --workspace`, `soma-core` tests):** verified on Linux (`x86_64`, `aarch64`) and macOS (`arm64`) with zero Python runtime dependency.
- **`zebra import`, `zebra serve --craft`, `soma init` / `soma status`:** verified on Linux CPU-only with `mlx-community/Qwen3-0.6B-4bit`. (Adapters covering the embedding table are refused by Zebra, which is why the release recipes train layer projections only.)
- **Fnords `release-qwen3-0.6b` & `compare-qwen3-1.7b` recipes:** run with MLX on a 16 GB M5 laptop (raw outputs in `docs/macq/release-qwen3-0.6b/` and `docs/macq/fnords-compare-qwen3-1.7b-clean/`).
- **`fnords export`:** verified in the test suite on a tiny model.
- **`soma-hub` `keygen` and `sign-craft`:** verified on `packages/soma-contract/examples`. `soma-hub` currently accepts `soma.craft/0.1` documents (what Fnords writes) and does not yet accept `0.2` crafts written by the nightly loop.
- **Not yet run end-to-end:** a hub re-measuring a craft against a real model behind it, and a 0.6B/1.7B recovery craft passing `soma promote` on the full Rust eval suite.
