# Soma Quickstart

Soma runs across multiple hardware targets. Pick the track that matches your machine:

1. **[Pure-Rust Quickstart (Linux / macOS, x86-64 / ARM64)](#1-pure-rust-quickstart-linux--macos--x86-64--arm64)** — zero Python required.
2. **[Apple Silicon MLX Workshop](#2-apple-silicon-mlx-workshop-metal-gpu)** — compress a model, recover quality with DWQ/LoRA, verify a `.craft`, and chat with it on an Apple Silicon Mac (tested on a 16 GB M5 MacBook).
3. **[NVIDIA A100 / L4 / T4 CUDA / Colab Workshop](#3-nvidia-a100--l4--t4-cuda--colab-workshop)** — large-model PyTorch/CUDA quantization and living-spine sweeps (`colab-soma`).

See **[packaging/README.md](../packaging/README.md)** for prebuilt tarballs, `scripts/install.sh`, Arch Linux `PKGBUILD`s, and Debian/Ubuntu `.deb` packages.

---

## 1. Pure-Rust Quickstart (Linux / macOS, x86-64 / ARM64)

The core workspace (`soma-core`, `soma-runtime`, `fnords-rs`, `soma-hub`) has **zero Python runtime dependency** and builds on Linux and macOS (x86-64 and ARM64). `soma-core` itself is `#![no_std]` with no default dependencies (used on SexOS / Vegavis).

You need a Rust toolchain (`rust-version = 1.89`, install via `curl https://sh.rustup.rs -sSf | sh`).

```sh
git clone https://github.com/xirtus/soma && cd soma
cargo build --release --workspace
```

Built binaries under `target/release/`:

| Binary | Crate | Purpose |
|---|---|---|
| `soma-daemon` | `soma-runtime` | Native Rust online runtime HTTP/SSE server (note: currently ships with a placeholder `generate_fn` pending Zebra backend wiring) |
| `soma-distill` | `soma-runtime` | Harvest, verify, and crystallize 16 KB EGM organs from JSONL/Git traces |
| `soma-solve` | `soma-runtime` | System-2 test-time search with JEPA pruning |
| `soma-review` | `soma-runtime` | Inspect, approve, or drop staged foraging candidates |
| `soma-bench` | `soma-runtime` | Post-monolith runtime microbenchmark suite |
| `soma-gauntlet` | `soma-runtime` | Runtime verification gauntlet |
| `fnords` | `fnords-rs` | Declarative recipe runner, gates, `.craft` packaging, receipts, REAP pruning |
| `fnords-quant` | `fnords-rs` | Standalone quantization, sensitivity planning, and allocation CLI |
| `soma-hub` | `soma-hub` | Local federated craft hub (`keygen`, `sign-craft`, `init`, `submit`, `serve`, `pull`) |

Quick checks:

```sh
./target/release/soma-bench --json | head -n 20
./target/release/fnords --help
./target/release/soma-hub --help
cargo test -p soma-core --features std
```

---

## 2. Apple Silicon MLX Workshop (Metal GPU)

From a clone to a compressed model, a verified `.craft`, and a chat with it using MLX on Metal.
Everything here uses open weights and public data. On Linux, `mlx-recover` runs **CPU-only** for
automated tests (`pip install "mlx[cpu]" mlx-lm`), not fast GPU training.

You need Python 3.11 or newer, about 6 GB of free disk (tested on a 16 GB Apple M5 MacBook), and
for the Zebra steps a Rust toolchain (`curl https://sh.rustup.rs -sSf | sh`).

### 2.1 Install

```sh
git clone https://github.com/xirtus/soma && cd soma
python3 -m venv .venv && source .venv/bin/activate
pip install -e packages/soma-contract -e "packages/mlx-recover[mlx,hf,soma]" -e packages/soma-harness
```

### 2.2 Compress a model and win the quality back

```sh
cd packages/mlx-recover
fnords plan    recipes/release-qwen3-0.6b.yaml     # shows the stages; loads nothing
fnords run     recipes/release-qwen3-0.6b.yaml     # downloads Qwen/Qwen3-0.6B (1.5 GB) on first run
fnords compare recipes/release-qwen3-0.6b.yaml     # size against quality, one row per gate
```

The recipe is the one the measurements point to: uniform 4-bit, then DWQ (tunes the quantization
scales against the float model's outputs), then a small LoRA that is kept beside the weights and
never merged into them. Calibration text is the first rows of a public dataset
(`allenai/tulu-3-sft-mixture`), fetched once. A stage that makes things worse is thrown away by
itself, and a finished stage is skipped when you run again.

When it ends you have, under `runs/release-qwen3-0.6b/`:

| Path | What it is |
|---|---|
| `stages/u4_dwq/model/` | The 4-bit model, a plain MLX folder. |
| `qwen3-0.6b-recover.craft/` | The adapter as a `.craft`: its manifest names the exact hash of that 4-bit model, every file's hash, the recipe and each gate's numbers. |
| `base.json` | The 4-bit model's tree hash, which the craft is pinned to. |

For a better model on the same machine, use `recipes/release-qwen3-1.7b.yaml` (a 3.4 GB download;
close other large apps first, scoring the float model needs about 12 GB for a few minutes).

### 2.3 Talk to it

With stock mlx-lm, straight from the run folder:

```sh
RUN=runs/release-qwen3-0.6b
mlx_lm.generate --model $RUN/stages/u4_dwq/model --adapter-path $RUN/qwen3-0.6b-recover.craft/adapters \
  --prompt "Explain what a mutex is in two sentences."
```

Or with [Zebra](https://github.com/xirtus/Zebra), which keeps the craft separate and lets each
request choose whether to use it:

```sh
git clone https://github.com/xirtus/Zebra ~/src/Zebra && (cd ~/src/Zebra && cargo build --release)
ZEBRA=~/src/Zebra/target/release/zebra

$ZEBRA import $RUN/stages/u4_dwq/model qwen3-0.6b.gguf
$ZEBRA serve qwen3-0.6b.gguf --port 8080 --no-think --craft recover=$RUN/qwen3-0.6b-recover.craft

curl -s http://127.0.0.1:8080/v1/chat/completions -H 'content-type: application/json' -d '{
  "messages": [{"role": "user", "content": "Explain what a mutex is in two sentences."}],
  "crafts": ["recover"], "max_tokens": 120}'
```

Leave `"crafts"` out and the same server answers with the bare 4-bit model.

### 2.4 Check the craft like a stranger would

```sh
soma-contract verify-craft $RUN/qwen3-0.6b-recover.craft
```

This recomputes every hash from the files. Anyone who receives the craft can run the same check,
and the craft will only mount on the base whose hash it names.

### 2.5 Put it in a bundle that can roll back

```sh
soma init my.soma --name my --base-id local/qwen3-0.6b-4bit --base-path $RUN/stages/u4_dwq/model
soma status -C my.soma
```

A `.soma` bundle is a base plus the crafts that passed its gate, with an epoch history: promoting
a craft flips to a new epoch, `soma rollback` flips back, and nothing is edited in place. A craft
enters only through `soma promote`, which serves the base with and without the craft, runs a
verifier on both, and writes a receipt. See the [harness README](../packages/soma-harness/README.md)
for the gate and for `soma sleep`, the nightly loop that trains and gates a craft from a day of
verified work.

One honest limit: the gate that ships here is the Rust coding suite in [`evals/`](../evals/README.md),
and a 0.6B or 1.7B model solves almost none of it, so a recovery craft for a model this small
cannot be promoted on that suite. The nightly loop's first real run used Llama 3.2 3B and its own
generated tasks.

### 2.6 Share

The [hub](../crates/soma-hub/README.md) is a folder and a small program, not a service: it takes
a signed craft, measures it again in a sandbox with no network, signs what it measured, and
serves the result as static files that a client verifies before staging.

```sh
cargo build --release -p soma-hub
./target/release/soma-hub keygen ~/.soma/author.key
./target/release/soma-hub sign-craft $RUN/qwen3-0.6b-recover.craft --key ~/.soma/author.key
```

### 2.7 Publish a build

`fnords export` turns a finished run into two folders ready for Hugging Face: the 4-bit model with
a model card that carries the measured table, and the craft pinned to that model as published.

```sh
fnords export recipes/release-qwen3-0.6b.yaml --repo-id YOU/Qwen3-0.6B-4bit-fnords --out publish
hf upload YOU/Qwen3-0.6B-4bit-fnords       publish/Qwen3-0.6B-4bit-fnords
hf upload YOU/Qwen3-0.6B-4bit-fnords-craft publish/Qwen3-0.6B-4bit-fnords-craft
```

A craft names its base by a hash over every file of the base folder, the model card included.
That is why export writes the card first and only then pins the craft; a craft copied straight out
of the run folder would not match the model once a README is added to it.

---

## 3. NVIDIA A100 / L4 / T4 CUDA / Colab Workshop

`mlx-recover` targets Apple Silicon Metal (and Linux CPU-only tests). For NVIDIA GPUs, large-model
quantization, sensitivity allocation, and living-spine experiments were run via PyTorch/CUDA
workflows in the sibling `colab-soma` workspace (verified report JSONs under `colab-soma/reports/`):

- **NVIDIA A100-SXM4-80GB:** `Qwen2.5-Coder-3B`, `3B-Instruct`, `7B`, `7B-Instruct`, `14B`, and `32B`
  (`p22c`, `p24b`, `p29b`, `p29c`, `p30_7b`, `p31_14b`, `p50_7b`, `p51_32b`).
- **NVIDIA L4:** 23 report runs (including `m01_budgeted_think_qwen3_8b.json` on `Qwen3-8B` and
  `m02_sub2bit_self_healing_7b.json` on `Qwen2.5-Coder-7B`).
- **Tesla T4:** 8 report runs (including `p30_3b_macfit_fullstack.json` on `Qwen2.5-Coder-3B-Instruct`,
  `p50_3b_self_healing_living_spine.json` on `Qwen2.5-Coder-3B`, and `m05_online_living_agent_100stream.json`).

Verified A100 scaling snapshots:
- `p31_14b_sub3bpp_scaling.json` (`Qwen/Qwen2.5-Coder-14B`, peak VRAM `31.452 GB`): `FP16_Baseline`
  PPL `1.7265`, `GGUF_Q4_RTN_g64` (4.25 bpp) `1.8018`, `Fnords_3b_asym_g64_Had128_AWQ` (3.5 bpp)
  `1.7555`, `TCQ8_Mixed_3.00b` (2.939 bpp) `1.7583`, and `TCQ8_Mixed_2.75b` (2.678 bpp) `1.7802`.
- `p51_32b_sub3bpp_frontier.json` (`Qwen/Qwen2.5-Coder-32B`, peak VRAM `63.103 GB`, within 72 GB
  budget): `BF16_Baseline` PPL `1.7045`, `GGUF_Q4_RTN_g64` (4.25 bpp) `1.7291`,
  `Fnords_3b_asym_g64_Had128_AWQ` (3.5 bpp) `1.7377`, and `TCQ8_Mixed_3.00b` (2.94 bpp) `1.7519`.

The pure-Rust tools (`fnords`, `soma-hub`, `soma-distill`, `soma-solve`, `soma-review`) run
alongside any CUDA/PyTorch/OpenAI-compatible server with zero Python runtime dependency.

---

## What was actually run

- **Pure-Rust release workspace (`--workspace`, default features, no `--features mlx`):** builds and
  runs CLI verification on macOS ARM64 (Apple M5) and in CI on `ubuntu-24.04` (Linux x86-64) and
  `macos-latest`.
- **MLX workshop steps 2.1–2.3:** on a 16 GB M5 MacBook by `macq/release-qwen3-0.6b.sh` (output in
  `docs/macq/release-qwen3-0.6b/`).
- **NVIDIA CUDA/Colab sweeps:** PyTorch/CUDA runs on A100-SXM4-80GB, L4, and Tesla T4 recorded in
  `colab-soma/reports/`.
- **SexOS (`#![no_std]`):** `soma-core` builds with no default features and no external dependencies.
- `zebra import` and a chat with the result, and `soma init` / `soma status`: on Linux, CPU only,
  with `mlx-community/Qwen3-0.6B-4bit`.
- `fnords export`: in the test suite, on the tiny model.
- `zebra serve --craft` with an adapter trained by this recipe's stages on a short run (Linux, CPU):
  the server lists the craft and answers with and without it. An adapter that also covers the
  embedding table is refused by Zebra, which is why the release recipes train the layer projections only.
- The hub's `keygen` and `sign-craft`: on the example craft in `packages/soma-contract/examples`, and
  the signed craft still verifies. The hub signs and takes in `soma.craft/0.1` documents (what
  Fnords writes) and does not yet accept the 0.2 crafts the nightly loop writes.
- Not yet: a hub measuring a craft with a real model behind it, and a craft from this recipe
  passing `soma promote`.
