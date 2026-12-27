# soma

**A hardware-agnostic bundle format, verifier, and local toolkit for adapting open-weight models without mutating base weights.**

Soma runs on Linux, macOS, Windows, and embedded/OS targets (such as SexOS), on any CPU or GPU. The core format verifier, runtime CLI tools, recipe runner, and sharing hub are pure Rust with zero Python runtime dependency. Optional Python packages provide evaluation, adapter training loops, and research prototypes that work against any OpenAI-compatible model server (`zebra`, `llama.cpp`, `vLLM`, `Ollama`, `mlx_lm.server`, or remote APIs).

---

## What Soma Does

Standard local model setups overwrite checkpoints when fine-tuning, bake exact reference facts into neural weights, and give you no reliable way to test or undo a change.

Soma separates a model deployment into content-addressed parts inside a **`.soma` bundle** (defined in [`CONTRACT.md`](CONTRACT.md)):

- **Immutable base model:** Base weights stay read-only outside the bundle and are referenced by their BLAKE3 tree hash. Multiple bundles can share one copy on disk.
- **Pinned, unfused adapters (`.craft` / `.lobe`):** Learned capabilities ship as small directories containing `safetensors` + JSON metadata only (no executable code), cryptographically pinned to one exact base model hash.
- **Exact lookup tables (`.handbook`):** Reference specs, struct layouts, register maps, and project invariants live in BLAKE3-verified data files instead of being memorized into weights.
- **Verifier-gated epochs and atomic rollback:** Every bundle has an append-only history (`epochs/epoch_NNNN.toml`) behind one mutable pointer (`manifest.toml`). A candidate adapter only enters a new epoch after passing an external verifier (such as a compiler and hidden test suite) and recording a receipt. `soma rollback` flips `manifest.toml` back to any prior epoch atomically.

---

## Architecture Overview

<p align="center">
  <img src="docs/assets/soma-4tier-map.svg" alt="Soma bundle layout and system architecture" />
</p>

A `.soma` bundle on disk has a fixed, inspectable layout:

```text
my.soma/
├── manifest.toml                 # Atomic pointer to the active epoch (only mutable pointer)
├── epochs/
│   ├── epoch_0000.toml           # Append-only snapshots: base hash + crafts + handbooks + receipts
│   ├── epoch_0001.toml
│   └── journal.jsonl             # Log of every activation and rollback
├── crafts/
│   └── <name>@<version>.craft/   # Unfused adapters (safetensors + json, no code)
│       ├── craft.toml            # Declares base hash, every file's BLAKE3 hash, and provenance
│       ├── adapters/             # Adapter weights
│       └── receipts/*.json       # Verifier receipts (baseline vs. candidate scores)
├── handbooks/<name>.handbook/    # Exact reference tables (BLAKE3 tree-hashed)
├── identity/                     # Human-editable prompt/policy files
├── skills/                       # Procedural notes managed by the harness
├── experience/                   # Append-only interaction & verifier verdict logs
└── staging/                      # Candidates under test (never read by the live path)
```

### How the pieces connect

```mermaid
flowchart LR
    SRV["Model Server (any hardware)<br/>Zebra · llama.cpp · vLLM · Ollama · mlx_lm"] <-->|"OpenAI API + optional<br/>craft / adapter mount"| RUN["Runtime &amp; Harness<br/>soma-core · soma-runtime · soma-harness"]
    RUN -->|"Verify hashes, epochs,<br/>and atomic rollback"| BDL[".soma/ Bundle<br/>manifest.toml · epochs/ · crafts/ · handbooks/"]
    RUN -->|"Run candidate vs. baseline"| EVAL["Deterministic Verifiers<br/>evals/ (cargo test, QEMU, custom commands)"]
    EVAL -->|"Signed / hashed receipts"| BDL
    OFF["Offline Tools<br/>fnords · soma learn / sleep / tune · egm"] -->|"Produce candidate .craft<br/>and .handbook directories"| BDL
    HUB["soma-hub (static files)<br/>Sandboxed re-verification + Ed25519 receipts"] <-->|"submit / pull"| BDL
```

---

## Repository Map

Each directory is self-contained and has its own README explaining what is implemented and what is still experimental.

### Core Format & Pure-Rust Binaries (Cross-Platform, Zero Python)

| Directory | Purpose | Binaries / Library |
|---|---|---|
| [`CONTRACT.md`](CONTRACT.md) | Frozen v0.1 / v0.2 specification (plus v0.3 draft) for manifests, epochs, crafts, eval reports, receipts, BLAKE3 hashing, and Ed25519 signing. | Spec |
| [`crates/soma-core`](crates/soma-core/README.md) | `#![no_std]` (`alloc`) Rust implementation of the contract: opens and verifies `.soma` bundles, checks BLAKE3 hashes and Ed25519 signatures, manages epochs and atomic rollbacks, and routes crafts. Zero default dependencies so it embeds cleanly in OS kernels and apps. | `soma-core` library |
| [`crates/soma-runtime`](crates/soma-runtime/README.md) | Pure-Rust runtime library and CLI utilities: HTTP/SSE server skeleton, trace harvesting into compact associative memory (`engram`), candidate search/pruning, review queue, and microbenchmarks. | `soma-daemon`, `soma-distill`, `soma-solve`, `soma-review`, `soma-bench`, `soma-gauntlet` |
| [`crates/fnords-rs`](crates/fnords-rs/README.md) | Rust implementation of the Fnords recipe runner, quality gates, `.craft` packager, receipt builder, and REAP MoE expert pruning. Byte-identical plans and digests with the Python reference. | `fnords`, `fnords-quant` |
| [`crates/soma-hub`](crates/soma-hub/README.md) | Single-binary, static-file community hub for sharing signed `.craft` bundles. Re-verifies submissions in a networkless sandbox and publishes Ed25519 receipts (`canary → beta → stable`). | `soma-hub` |

### Python Packages, Evaluation & Research

| Directory | Purpose | Notes |
|---|---|---|
| [`packages/soma-contract`](packages/soma-contract/README.md) | Reference Python library, JSON Schemas (2020-12), cross-language test vectors, and `soma-contract` CLI (`validate`, `verify-craft`, `hash`). | Runs on any OS (Python 3.11+) |
| [`packages/soma-harness`](packages/soma-harness/README.md) | Bundle manager and training harness (`soma init`, `status`, `verify`, `promote`, `rollback`, `work`, `sleep`, `learn`, `tune`, `serve`, `audit`, `lineage`, `snapshot`). Never loads model weights itself — talks to any OpenAI-compatible server. | Runs on any OS (Python 3.11+) |
| [`packages/mlx-recover`](packages/mlx-recover/README.md) | **Fnords** declarative YAML pipeline for mixed-bit quantization, REAP MoE pruning, teacher logit distillation (DWQ), unfused recovery LoRA, and `.craft` export. | Optional MLX backend (Metal GPU on macOS; CPU backend on Linux for tests/small runs) |
| [`evals/`](evals/README.md) & [`data/`](data/README.md) | 48 deterministic Rust coding tasks (40 real bug fixes from SexOS + 8 generated struct-layout and wire-protocol tasks) verified by compiling and running hidden `cargo test --offline` suites, plus `eval_holdout.tsv` to prevent train/eval leakage. | Any OS with Python 3.11+ & Rust |
| [`egm/`](egm/README.md) | Experimental **Equilibrium Graph Machines** (typed factor graphs settled by energy minimization) and compact 16 KB holographic associative-memory modules. | NumPy (any CPU) + optional MLX backend |
| [`tools/craft_merge`](tools/craft_merge/README.md) | Standalone NumPy + `safetensors` tool for merging multiple LoRA `.craft` adapters trained on the same base (`ta`, `ties`, `dare`, `nu-*`). | Any OS with NumPy |

Related projects: [Zebra](https://github.com/xirtus/Zebra) (pure-Rust inference engine with per-request `.craft` mounting) and [Vegavis](https://github.com/xirtus/Vegavis) (application UI).

---

## Hardware Support

Soma does **not** require Apple hardware or any specific GPU vendor:

| Layer | Supported Platforms | Hardware Requirements |
|---|---|---|
| **Pure-Rust workspace** (`soma-core`, `soma-runtime`, `fnords-rs`, `soma-hub`) | Linux (`x86_64`, `aarch64`), macOS, Windows, SexOS (`#![no_std]`) | Any CPU. Zero Python dependency. |
| **Contract, Harness, Evals, Craft Merge** (`soma-contract`, `soma-harness`, `evals/`, `tools/craft_merge`) | Linux, macOS, Windows | Python 3.11+ on any CPU. Points at whichever local or remote model server you run (`zebra`, `vLLM`, `llama.cpp`, `Ollama`, `mlx_lm`, OpenAI-compatible APIs). |
| **EGM research code** (`egm/`) | Linux, macOS, Windows | NumPy on any CPU; optional MLX acceleration when installed. |
| **Fnords MLX trainer** (`packages/mlx-recover`) | macOS (Metal GPU) or Linux (`mlx[cpu]` for tests/small runs) | Optional. Only needed if you run MLX quantization/DWQ/LoRA locally; CUDA/PyTorch workflows can emit standard `soma.craft` directories directly via `soma-contract`. |

---

## What Works Today vs. What Is Experimental

Soma contains both production-tested plumbing and active research components. Here is the honest breakdown:

**Verified and tested in CI / local runs:**
- **Contract & cross-language parity:** `packages/soma-contract` and `crates/soma-core` agree byte-for-byte on BLAKE3 hashes, canonical JSON, Ed25519 signatures, epoch chains, and promotion/rollback rules (tested via shared vectors on both Linux and macOS).
- **Deterministic eval suite (`evals/`):** All 48 Rust tasks validate cleanly (baseline fails, reference solution passes) under `cargo test --offline`.
- **Model compression & recovery (`packages/mlx-recover` / `crates/fnords-rs`):** Uniform 4-bit + DWQ + unfused recovery LoRA on `Qwen3-1.7B` reaches **1.004×** float perplexity at **1,008 MB** (<1/3 float size, measured on a 16 GB M5 laptop in 36 min; raw logs in `docs/macq/fnords-compare-qwen3-1.7b-clean/`).
- **Nightly training & gating loop (`soma work` + `soma sleep`):** Proven end-to-end on real weights (`0/24 → 10/24 → 14/24` held-out Rust tasks across two cycles), with failed/overfit candidates automatically rejected by the gate.
- **Static craft hub (`soma-hub`):** `keygen`, `sign-craft`, `init`, `submit`, `serve`, `list`, and `pull` work end-to-end on `soma.craft/0.1` artifacts.
- **LoRA merging (`tools/craft_merge`):** Tested across 4-craft merges (including a documented negative result where 1 of 4 slices hit 85% vs. a 90% target — see [`tools/craft_merge/README.md`](tools/craft_merge/README.md)).

**Experimental / in progress:**
- **`soma-daemon` generation backend:** The Rust HTTP/SSE daemon (`crates/soma-runtime`) verifies bundles, routes crafts, and serves telemetry, but currently uses a placeholder text generator until wired directly to a live inference engine like Zebra.
- **`egm/` & associative memory:** Typed factor graphs and 16 KB holographic associative-memory banks are implemented and benchmarked on synthetic/structured tasks (e.g., 85% vs. 42% BiGRU on unseen nested-struct depth, 94.4% Sudoku-hard with 81k params on CPU, 97.7–100% recall on 600–1,500 stored triples in 16 KB), and are still being integrated into general end-to-end coding workflows.
- **Latent critic, fast-weight plasticity, and `soma.craft/0.3`:** Implemented in `packages/soma-harness` and `crates/soma-runtime` with unit and microbenchmark suites; large-scale real-model validation is ongoing.

<p align="center">
  <img src="docs/assets/soma-benchmarks.svg" alt="Selected measured subsystem benchmarks" />
</p>

See [`ROADMAP.md`](ROADMAP.md) for architecture notes and full experiment logs.

---

## Quickstart

For a full step-by-step walkthrough across CPU, local GPU, and remote servers, see **[`docs/QUICKSTART.md`](docs/QUICKSTART.md)**.

### 1. Build the pure-Rust tools (Linux, macOS, Windows — no Python needed)

Requires Rust 1.89+:

```sh
git clone https://github.com/xirtus/soma && cd soma
cargo build --release --workspace
```

This builds `soma-daemon`, `soma-distill`, `soma-solve`, `soma-review`, `soma-bench`, `soma-gauntlet`, `fnords`, `fnords-quant`, and `soma-hub` under `target/release/`.

```sh
# Verify the Rust core and contract tests
cargo test -p soma-core --features std

# Run the pure-Rust runtime microbenchmarks
./target/release/soma-bench --json | head -n 20

# Inspect CLI options
./target/release/fnords --help
./target/release/soma-hub --help
./target/release/soma-daemon --help
```

### 2. Install the Python contract & bundle harness (any OS, Python 3.11+)

```sh
python3 -m venv .venv && source .venv/bin/activate
pip install -e packages/soma-contract -e packages/soma-harness

# Verify the example .soma bundle and contract schemas
soma-contract verify-craft packages/soma-contract/examples/demo.soma/crafts/example@0.1.0.craft

# Initialize a new bundle pointing at any local base model directory
soma init my.soma --name my --base-id local/my-model --base-path /path/to/model-dir
soma status -C my.soma

# Start the local Soma HTTP server (points at your configured OpenAI-compatible model server)
soma serve -C my.soma --port 8088
```

### 3. Optional: Model compression & recovery with Fnords (`mlx-recover`)

If you want to run YAML quantization/DWQ/LoRA recipes via MLX:

```sh
# On macOS (Metal GPU):
pip install -e "packages/mlx-recover[mlx,hf,soma]"

# On Linux (CPU-only, for tests and small models):
pip install "mlx[cpu]" mlx-lm && pip install -e "packages/mlx-recover[soma,dev]"

# Preview a recipe without loading any weights
fnords plan packages/mlx-recover/recipes/release-qwen3-0.6b.yaml
```

---

## Licences

Licences are split by component, with a `LICENSE` file in each package:

- **Apache-2.0:** `CONTRACT.md`, `packages/soma-contract`, `crates/soma-core`, `crates/soma-runtime`, `crates/soma-hub`, `packages/mlx-recover`, `crates/fnords-rs`, `evals/` runner, `data/`, and `tools/macq`.
- **GPL-3.0-or-later:** `packages/soma-harness` and `egm/`.
- **Task data:** SexOS-derived tasks in `evals/tasks/public/` keep their original GPL licences; generated tasks are `CC0-1.0`.

See [`LICENSE.md`](LICENSE.md) for the full table.
