<div align="center">

# `soma`

### A Local, 4-Tier Living AI Organism & Verifier-Grounded RSI Stack for Apple Silicon

*Open-weight models that compress, reason in relational energy, adapt mid-session, dream counterfactually, and evolve through cryptographic epochs — on hardware you own.*

[![Contract v0.1/v0.2/v1.0](https://img.shields.io/badge/contract-v0.1%20%7C%20v0.2%20%7C%20v1.0-38bdf8?style=flat-square)](CONTRACT.md)
[![4-Tier Architecture](https://img.shields.io/badge/architecture-4--tier%20living%20AI-a78bfa?style=flat-square)](ROADMAP.md)
[![Composite RSI Index](https://img.shields.io/badge/Soma%20RSI%20Index-97.03%20%2F%20100-34d399?style=flat-square)](#measured-performance)
[![License](https://img.shields.io/badge/license-Apache--2.0%20%2F%20GPL--3.0-fbbf24?style=flat-square)](LICENSE.md)

[Architecture](#4-tier-living-architecture) · [How RSI Works](#the-closed-loop-rsi-engine) · [Benchmarks](#measured-performance) · [Repository Map](#repository-map) · [Quickstart](#quickstart) · [Roadmap](ROADMAP.md)

</div>

---

## Why `.soma` Exists

Frontier LLMs burn **80–90% of their weights** acting as a lossy encyclopedia, commit irreversibly left-to-right, and forget everything the moment a session ends.

**Soma** replaces the static binary monolith (`.gguf` / `.safetensors`) with a **versioned, content-addressed microkernel organism** (`.soma/`):

- **Exact facts never waste neural weights:** ABI layouts, hardware registers, and codebase symbols live in BLAKE3-verified `.handbook` tables and clamp directly onto reasoning as infinite-energy barriers ($E_{\text{hard}} = \infty$).
- **Capabilities travel like pull requests:** Improvements are small unfused weight deltas (`.craft`) and tiny relational energy solvers (`kind = "organ"`), pinned to an exact base hash and gated by deterministic verifiers (compilers, hidden tests, QEMU hardware probes).
- **Relativity over raw weight bloat:** Holographic Superposition Equilibrium Graph Machines (EGM) pack **1,500+ relational triples into 16 KB** (`609.5×` compression) with `97.7–100%` settled recall on Apple Silicon Metal GPU.
- **1 ms atomic & reversible rollback:** Every permanent upgrade flips `manifest.toml` atomically to a new immutable epoch. Because mutations are isolated in staging and **100% reversible in 1 millisecond**, Soma can explore bold, high-variance hypotheses aggressively without risking the live organism.

---

## 4-Tier Living Architecture

<p align="center">
  <img src="docs/assets/soma-4tier-map.svg" alt="Soma 4-Tier Living Microkernel Architecture" />
</p>

```mermaid
flowchart TB
    subgraph CP["Control Plane (crates/soma-core • no_std Rust + Python)"]
        M["manifest.toml<br/>Atomic Pointer"] --> E["epochs/epoch_NNNN.toml<br/>Merkle Lineage (1 ms Rollback)"]
        ID["identity/<br/>SOUL.md • HEARTBEAT.md"] --> EP["epigenetics/<br/>Sleep Protocol Genes"]
    end

    subgraph T3["Tier 3 — Live Plasticity & Relational Context (RW)"]
        FW["Titans FastWeightCortex<br/>(surprise + momentum + decay)"]
        RG["RelationalGraph<br/>(post-KV tension propagation)"]
        HM["Holographic Episodic Memory<br/>(active forgetting)"]
    end

    subgraph T2["Tier 2 — Demand-Paged .craft Organs & .handbook Clamps"]
        PG["CraftPager (LRU)<br/>router_trigger.vec"]
        OR["Holographic & EGM Organs<br/>(16 KB GGUF • Metal Kernel)"]
        HB[".handbook Truth Tables<br/>Hard Clamps (E = ∞)"]
    end

    subgraph T1["Tier 1 — Resident World-Model Critic (&lt;1 ms)"]
        CR["MlxWorldModelCritic<br/>(h_mid + text • Best-of-Auto)"]
        DR["CounterfactualDreamer<br/>&amp; Judge Optimizer (κ)"]
    end

    subgraph T0["Tier 0 — Frozen Immutable Spine (RO • Zero-Copy)"]
        SP["Fnords MLX Backbone<br/>Qwen3 0.6B/1.7B ↔ Kimi K3.1 185 GiB"]
        CD["Live Logit Co-Decoder<br/>(Handbook + EGM in-loop)"]
    end

    CP --> T3
    T3 <-->|"Residual Tap (h_mid)"| T0
    T1 <-->|"Simulate / Rerank"| T0
    T2 <-->|"Hard Clamps &amp; Unfused LoRA"| T0
```

---

## The Closed-Loop RSI Engine

Soma combines **Dream-RSI** (millisecond offline trajectory pre-screening), **SIM** (durable experiment ledger with an opaque locked confirmation split), **Dual-Loop Verifier Synthesis**, and **Intuition-to-Law Crystallization** so self-improvement compounds without reward-hacking or model collapse:

```mermaid
flowchart LR
    W["1. Wake &amp; Serve<br/>(soma serve • Best-of-Auto)"] -->|"Verdict / Compiler Error"| T["2. AutoTensionMiner<br/>&amp; Titans Fast-Weights"]
    T -->|"High Surprise / Tension"| D["3. Curiosity Daemon<br/>(HEARTBEAT.md • ZPD)"]
    D -->|"Offline Screen (&lt;50 ms)"| DR["4. Dream-RSI Screener<br/>(Rejects Regressions Early)"]
    DR -->|"Bounded Mutation"| SIM["5. SIM Dual-Split Gate<br/>Dev (Diagnostics) vs Locked (Opaque)"]
    SIM -->|"Pass Both Splits"| CR["6. Crystallizer &amp; Unlearn<br/>(.handbook / 16 KB Organ)"]
    SIM -->|"Overfit or Crash"| RB["Atomic Rollback<br/>(Logged to REPORT.md)"]
    CR -->|"Atomic Flip"| EP["7. New Epoch +<br/>ApexLM REPORT.md"]
    EP --> W
```

---

## How Tier 1 (RSI-JEPA World-Model Critic) Works With the LLM

Standard LLMs generate tokens blindly without simulating consequences before running slow tools (`cargo test`, Ghidra, QEMU). **Tier 1 (RSI-JEPA)** acts as the organism's **sub-millisecond mental wind tunnel**, working directly alongside the Tier 0 LLM Spine in four stages:

1. **Dual-Mode Latent Encoding (`critic.py` / `mlx_neural.py` / `mlx_hooks.py`):**
   - **Text mode (`WorldModelCritic` / `MlxWorldModelCritic`):** Encodes `(prompt, candidate_patch, handbook_hits)` into `(z_ctx, z_act)` in `~0.09 ms`.
   - **Residual-stream mode (`ResidualStreamTap`):** Taps the LLM's actual mid-layer hidden state `h_mid` (`(B, T, D)`) live inside `mlx_lm` (verified on `Qwen3-0.6B` & `Qwen3-1.7B` in **`0.257–0.287 ms`**) and predicts the latent outcome `P(z_ctx, z_act) -> z_outcome` directly from the Spine's internal state.
2. **Pre-Execution Simulation & `best_of="auto"` (`server_v2.py` / `epistemic_stream.py`):**
   - Predicts `pass_prob`, `failure_mode` (`clean`, `compile_error`, `test_failed`, `timeout`, `invariant_violation`), and `epistemic_surprise` (out-of-distribution Mahalanobis/cosine distance).
   - If candidate #1 has high `pass_prob` and low `epistemic_surprise`, `AdaptiveComputeGovernor` **early-exits in 1 pass**. If uncertain or touching a high-tension `RelationalGraph` node, it escalates to Best-of-N and prunes doomed candidates before paying for a single compiler or QEMU boot.
3. **Offline Dream-RSI Pre-Screening (`dream_rsi.py`):**
   - Before spending GPU minutes on a training run, `DreamRsiScreener` replays saved failure/win trajectories through the Critic in `<50 ms` to reject regressive dataset or prompt mutations offline.
4. **Reality Calibration (`soma sleep` & `rsi_index.py`):**
   - Every real compiler/QEMU verdict computes actual surprise `|passed - pass_prob|` (feeding Tier 3 Titans fast-weights), and `soma sleep` + `JudgeHarnessOptimizer` recalibrate the Critic against ground-truth verdicts to maximize Cohen's $\kappa$ on locked held-out splits.

```mermaid
sequenceDiagram
    participant U as User / IDE / Daemon
    participant LLM as Tier 0 LLM Spine (MLX)
    participant JEPA as Tier 1 RSI-JEPA Critic
    participant T3 as Tier 3 Fast-Weights & Graph
    participant VER as Reality (cargo / QEMU / Tests)

    U->>LLM: Prompt / Task
    LLM-->>JEPA: Candidate #1 + mid-layer hidden state h_mid
    JEPA->>JEPA: Predict P(z_ctx, z_act) -> pass_prob, failure_mode, surprise
    alt High confidence & calm RelationalGraph
        JEPA-->>U: Early-exit (1 pass, <0.3 ms critic overhead)
    else Low pass_prob, high surprise, or high-tension node
        JEPA->>LLM: Escalate to Best-of-N candidates
        LLM-->>JEPA: Candidates 2..N
        JEPA-->>U: Return highest-utility candidate (pruned before compile)
    end
    U->>VER: Run deterministic verifier
    VER-->>JEPA: Ground-truth verdict (pass / fail + error_log)
    JEPA->>T3: Surprise signal updates Titans fast-weights & RelationalGraph
    Note over JEPA,VER: Overnight soma sleep calibrates JEPA on (predicted, actual) pairs
```

---

## Measured Performance

<p align="center">
  <img src="docs/assets/soma-benchmarks.svg" alt="Measured Performance Across Soma Subsystems" />
</p>

### Highlight Benchmarks (Apple Silicon Metal GPU & 16 GB MacBook)

| Subsystem | Experiment / Configuration | Measured Result | Where |
|---|---|---|---|
| **Holographic EGM Density** | 1,500 relational triples in `(16, 512)` `float16` | **609.5× compression** (`16.0 KB`), **97.67% recall**, **367k q/s** (Metal GPU) | [`egm/holographic_scale.py`](egm/egm/holographic_scale.py) |
| **Multi-Hop Reasoning** | 200 × 3-hop chains (600 triples) in `16.0 KB` | **100.0%** 1/2/3-hop exact recall, **181k hops/s** | [`egm/holographic_multihop.py`](egm/egm/holographic_multihop.py) |
| **Codebase Crystallization** | Real Rust `crates/soma-core/src` (632 triples) | **16.0 KB** verified GGUF organ, **100.0% (632/632)** recall | [`soma/holographic_code.py`](packages/soma-harness/soma/holographic_code.py) |
| **Metal GPU EGM Kernel** | 256-var × 256 parallel restarts (40 steps) | **291,254 restarts/s** (**4.68×** vs CPU), `0.0` clamp error | [`egm/mlx_egm_kernel.py`](egm/egm/mlx_egm_kernel.py) |
| **Dual-Loop Autonomous RSI** | 3-round frontier synthesis on unseen MMIO/PKRU rules | Held-out accuracy **52.5% → 95.0%** (`AUROC 0.628 → 0.928`) | [`egm/co_decode.py`](egm/egm/co_decode.py) |
| **Fnords Model Refinery** | `Qwen3-1.7B` 4-bit + DWQ + unfused LoRA (`1008 MB`) | **1.002×** float perplexity (`<1/3` float size, 39 min) | [`packages/mlx-recover`](packages/mlx-recover/README.md) |
| **Lossless Corpus RSI** | Bit-exact compression vs `zlib(6)` on locked splits | **−17.05%** (Python source) / **−25.97%** (JSONL logs) | [`soma/compressor_rsi.py`](packages/soma-harness/soma/compressor_rsi.py) |
| **Live Residual Tap** | `Qwen3-0.6B-4bit` layer 14/28 (`[1, 14, 1024]`) | `MlxFastWeightCortex` live injection + **`0.257 ms`** critic | [`soma/mlx_hooks.py`](packages/soma-harness/soma/mlx_hooks.py) |
| **Grand 40-Wave Benchmark** | Live `soma benchmark` on `Device(gpu, 0)` (`0.30s`) | **97.03 / 100.00** Composite Soma RSI Index | [`soma/grand_benchmark.py`](packages/soma-harness/soma/grand_benchmark.py) |

---

## Repository Map

| Directory | Role | Key Modules & Entrypoints |
|---|---|---|
| [`packages/soma-contract`](packages/soma-contract) | Shared schemas, hashing & vectors | `v0.1` / `v0.2` (frozen), `v0.3` (draft), `v1.0` (`v1_types.py` + `v1_golden.json`) |
| [`crates/soma-core`](crates/soma-core/README.md) | `no_std` Rust runtime & parity | BLAKE3, Ed25519, epochs, `lineage.rs` (byte-identical to Python `v1_golden.json`) |
| [`packages/soma-harness`](packages/soma-harness/README.md) | 4-Tier Living AI Harness & CLI | `critic.py`, `plasticity.py`, `mlx_hooks.py`, `mlx_codec.py`, `server_v2.py`, `sim_rsi.py`, `dream_rsi.py`, `rsi_index.py`, `campaign.py`, `daemon.py`, `crystallize.py`, `refutation.py`, `swarm.py`, `guild_mesh.py`, `learn.py`, `tune.py`, `sleep.py` |
| [`egm/`](egm/README.md) | Equilibrium & Holographic Graph Machines | `organ.py`, `handbook_clamp.py`, `holographic.py`, `holographic_scale.py`, `holographic_multihop.py`, `symplectic_egm.py`, `mlx_egm_kernel.py`, `co_decode.py`, `meta_egm.py` |
| [`packages/mlx-recover`](packages/mlx-recover/README.md) & [`crates/fnords-rs`](crates/fnords-rs/README.md) | **Fnord's Model Agency** | Mixed-bit MLX quantization, REAP pruning, DWQ, Recover-LoRA, Distillery, `m5-ultra-kimi-k31-reap80.yaml`, and **`fnords ui`** web studio |
| [`crates/soma-hub`](crates/soma-hub/README.md) | Local Federated Craft Hub | Sandboxed reproduction, hidden rotating evals, Ed25519 receipts (`canary → beta → stable`) |
| [`evals/`](evals/README.md) & `data/` | Deterministic Verifier Suite | 48 SexOS/Rust tasks, **QEMU hardware verifier** (`verify.type = "qemu"`), sandboxing |
| [`tools/macq`](tools/macq/README.md) & `tools/craft_merge` | Automation & LoRA Merge Studies | Automated Mac benchmark runner & TIES/DARE/Net-Utility merge studies |

Related projects: [Zebra](https://github.com/xirtus/Zebra) (pure-Rust inference engine) and [Vegavis](https://github.com/xirtus/Vegavis) (application layer).

---

## Quickstart

**New to Soma?** Follow **[docs/QUICKSTART.md](docs/QUICKSTART.md)** to go from a fresh clone on a 16 GB Apple Silicon Mac to a compressed model, a verified `.craft`, and a chat session.

### Install

```sh
git clone https://github.com/xirtus/soma && cd soma
python3 -m venv .venv && source .venv/bin/activate          # Python 3.11+
pip install -e packages/soma-contract -e "packages/mlx-recover[mlx,hf,soma]" -e packages/soma-harness
```

*(On Linux CPU-only for tests, install `"mlx[cpu]" mlx-lm` first and omit the `[mlx]` extra. Rust crates build with `cargo build --release`.)*

### Explore the Living Stack

```sh
# 1. Run the 40-Wave Grand Benchmark & 4-Pillar RSI Scorecard (~0.3s on Apple Silicon)
soma benchmark

# 2. Run the end-to-end 4-Tier Living Organism Demo (Plasticity + Critic + .handbook + EGM Organ)
soma demo

# 3. Launch the Unified Living Server & Mind Console (OpenAI API + SSE + Best-of-Auto + Safety Audit)
soma serve -C my.soma --port 8088

# 4. Launch Fnord's Model Refinery Studio in your browser
fnords ui --recipes-dir packages/mlx-recover/recipes

# 5. Run autonomous curiosity & generate an ApexLM-style R&D report
soma daemon -C my.soma --max-cycles 5
soma report -C my.soma
```

---

## Licences

Split by part, with a `LICENSE` file in each package: the contract formats, Fnords, `soma-hub`, the eval runner, and `macq` are **Apache-2.0**; `soma-harness` and `egm` are **GPL-3.0-or-later**; SexOS-derived eval tasks retain their GPL licence. See [`LICENSE.md`](LICENSE.md).
