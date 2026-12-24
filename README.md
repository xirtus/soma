<div align="center">

# `soma`

### A Local, 4-Tier Living AI Body & Microkernel Encephalon for Linux, macOS, Apple Silicon, NVIDIA CUDA & SexOS

*Open-weight models that compress, reason in relational energy, adapt mid-session without blurring exact facts, dream against a frozen teacher, and evolve through cryptographic epochs — on hardware you own.*

[![Contract v0.1/v0.2/v1.0](https://img.shields.io/badge/contract-v0.1%20%7C%20v0.2%20%7C%20v1.0-38bdf8?style=flat-square)](CONTRACT.md)
[![4-Tier Architecture](https://img.shields.io/badge/architecture-body%20%2B%20encephalon-a78bfa?style=flat-square)](ROADMAP.md)
[![Composite RSI Index](https://img.shields.io/badge/Soma%20RSI%20Index-97.03%20%2F%20100-34d399?style=flat-square)](#measured-performance)
[![License](https://img.shields.io/badge/license-Apache--2.0%20%2F%20GPL--3.0-fbbf24?style=flat-square)](LICENSE.md)

[Downloads & Apps](#downloads-desktop-apps--packaging) · [Architecture](#soma-body--microkernel-encephalon) · [LeJEPA Critic](#1-world-model-critic-ema-free-lejepa) · [`.lobe` & 16 KB Engrams](#2-lobe-cartridges--16-kb-holographic-engrams) · [Live Plasticity & Sleep](#3-live-plasticity-context--sleep-consolidation) · [Benchmarks](#measured-performance) · [Repository Map](#repository-map) · [Quickstart](#quickstart)

</div>

---

## Downloads, Desktop Apps & Packaging

Everything lives in one place — prebuilt binaries, source installers, Arch & Debian packages, Windows zips, and two diegetic Liquid-Glass companion apps (styled with bundled OFL Geist Sans/Mono, localized in `en`, `es`, `ja`, `fr`, `de`, `zh`):

| Platform / Format | Where to Get It | Notes |
|---|---|---|
| **GitHub Releases** | [Releases (`v*`)](https://github.com/xirtus/soma/releases) · [Cloud Release Workflow](.github/workflows/release.yml) | Builds macOS, Linux, Windows, `.deb`, Arch `.pkg.tar.zst`, `vegavis-desktop`, `SomaBar`, and `SHA256SUMS` |
| **From Source (macOS / Linux)** | [`scripts/install.sh`](scripts/install.sh) · [`scripts/build-release.sh`](scripts/build-release.sh) | `cargo build --release --workspace` — 9 zero-Python binaries (`soma-daemon`, `soma-distill`, `soma-solve`, `soma-review`, `soma-bench`, `soma-gauntlet`, `fnords`, `fnords-quant`, `soma-hub`) |
| **Arch Linux (`PKGBUILD`)** | [`packaging/arch/soma`](packaging/arch/soma/PKGBUILD) · [`packaging/arch/soma-bin`](packaging/arch/soma-bin/PKGBUILD) | Source & AUR-ready prebuilt binary packages (`x86_64`, `aarch64`) |
| **Debian / Ubuntu (`.deb`)** | [`packaging/debian/build-deb.sh`](packaging/debian/build-deb.sh) · [`packaging/README.md`](packaging/README.md) | `amd64` & `arm64` `.deb` + optional `soma-daemon.service` user unit |
| **Windows (`x86_64` `.zip`)** | [`scripts/build-release.ps1`](scripts/build-release.ps1) | Built in CI on `windows-latest` with all 9 `.exe` binaries |
| **Desktop Studio + Mini Mode** | [`apps/vegavis-desktop`](apps/vegavis-desktop/README.md) | Cross-platform Rust (`eframe`/`egui` + `soma-core`) for **macOS, Linux & Windows** — frameless diegetic Liquid-Glass Spine/Lobe stage, 5-tile telemetry, glass faders, Mini Mode (`360×600`), 6 locales |
| **macOS Menu-Bar Companion** | [`apps/soma-bar-macos`](apps/soma-bar-macos/README.md) | Native SwiftUI `MenuBarExtra` popover — 1-click rig start/stop, copyable `API OUT`, crystal Spine orb, 3-tile sparklines, 6 locales |

Full install instructions: **[packaging/README.md](packaging/README.md)**.

---

## Why `.soma` Exists

Frontier LLMs burn **80–90% of their weights** acting as a lossy encyclopedia, commit irreversibly left-to-right, and forget everything the moment a session ends.

**Soma** splits the stack into an embodied **pure-Rust runtime body** (`soma-core` + `soma-runtime`) and a **versioned, content-addressed microkernel encephalon** (`.soma/`) composed of specialized **lobes** around a frozen Spine:

- **World-Model Critic (`RSI-JEPA` / EMA-Free LeJEPA):** A sub-millisecond mental wind tunnel trained with Sketched 1D Epps–Pulley SIGReg (zero lagging EMA copy) that taps `h_mid` + Logit-Lens Surprise before you ever pay for a compiler or QEMU boot.
- **`.lobe` Cartridges (Dynamic QLoRA + 16 KB EGM Engrams + `.handbook`):** Capabilities travel like pull requests — hot-swappable, disk-backed **Dynamic QLoRA** adapters, **16 KB Holographic EGM** cartridges packed with contrastive **Engrams** (`609.5×` compression, `97.7–100%` recall), and BLAKE3-verified **`.handbook`** tables clamped as infinite-energy barriers ($E_{\text{hard}} = \infty$). *(Backward-compatible with legacy `.craft` artifacts.)*
- **Live Plasticity & Context (EGM + `SpanArchive` + Sleep/Dream):** Live identifiers, file paths, and constraints stay exact in the **EGM working graph + sliding KV + BLAKE3 `SpanArchive`** (never smeared directly into neural weights), while overflow and overnight **Frozen-Teacher Sleep** compile verified **Engrams** into `.lobe` QLoRA adapters without self-writing collapse.
- **1 ms atomic & reversible rollback:** Every permanent upgrade flips `manifest.toml` atomically to a new immutable epoch. Because mutations are isolated in staging and **100% reversible in 1 millisecond**, Soma explores high-variance hypotheses aggressively without risking the live runtime.

---

## Soma Body + Microkernel Encephalon

The **Soma Body** (pure Rust, zero Python on the hot path) provides spinal reflexes (`#![no_std]` `soma-core`), autonomic homeostasis, `RealityVerifiers` sensors (`rustc`, `cargo`, QEMU, game ticks, Blender), verbatim disk memory (`SpanArchive`), and cryptographic epoch boundaries. Inside it lives the **`.soma/` Encephalon** and its four tiers:

<p align="center">
  <img src="docs/assets/soma-4tier-map.svg" alt="Soma Body and 4-Tier Microkernel Encephalon Architecture" />
</p>

```mermaid
flowchart TB
    subgraph BODY["Soma Body — Pure-Rust Runtime (soma-core #![no_std] + soma-runtime)"]
        CP["Control Plane &amp; Reflexes<br/>manifest.toml • 1 ms Atomic Rollback • FSM Clamps • Strata Pager"]
        HOM["Autonomic Homeostasis &amp; SleepGate<br/>Conflict-Aware Forgetting • Budgets • Synaptic Reset"]
        SEN["Sensors &amp; RealityVerifiers<br/>rustc • cargo • QEMU • Game Ticks • Blender • MCP Flight Recorder"]
        ARC["BLAKE3 SpanArchive (Disk)<br/>Exact Verbatim Spans &amp; Traces Outside Prompt Window"]
    end

    subgraph ENC[".soma/ Encephalon — Multi-Lobe Microkernel Brain"]
        subgraph T3["Tier 3 — Live Plasticity &amp; Continuum Memory (RW)"]
            WG["EGM Working Graph + Sliding KV<br/>(Exact Active State &amp; Instant Undo)"]
            TTT["Bounded In-Place TTT (down_proj)<br/>+ Eviction Micro-Sleep"]
            SL["Frozen-Teacher Sleep &amp; Stage-2 Dreaming<br/>(Compiles Verified Engrams → .lobe QLoRA)"]
        end

        subgraph T2["Tier 2 — Demand-Paged .lobe Cartridges &amp; .handbook Clamps"]
            PG["LobePager / Strata Router<br/>(Routed by EGM Subgraphs • .lobe / .craft)"]
            QL["Dynamic QLoRA .lobe<br/>(Hot-Swappable Unfused Adapters)"]
            EGM["16 KB Holographic EGM .lobe<br/>(Contrastive Engrams • 4096 × f32 • Metal GPU)"]
            HB[".handbook Truth Tables<br/>Hard Clamps (E = ∞)"]
        end

        subgraph T1["Tier 1 — World-Model Critic Lobe (&lt;0.3 ms)"]
            CR["EMA-Free LeJEPA Critic<br/>(Sketched Epps–Pulley SIGReg • h_mid Tap)"]
            LL["Logit-Lens Surprise &amp; System-2 Search<br/>(best_of=auto • soma-solve)"]
        end

        subgraph T0["Tier 0 — Frozen Immutable Spine (RO • Zero-Copy)"]
            SP["Immutable Backbone<br/>Qwen3 0.6B/1.7B • Soma-LT2-EGM • Kimi K3.1"]
            CD["Bicameral Diffusion-to-Causal Co-Decoder<br/>(Handbook + EGM in-loop)"]
        end
    end

    BODY <-->|"Reflexes, Verdicts &amp; Span Lookup"| ENC
    T3 <-->|"Residual Tap (h_mid) &amp; down_proj"| T0
    T1 <-->|"Simulate / Prune / Surprise"| T0
    T2 <-->|"Hard Clamps &amp; Unfused Lobes"| T0
```

---

## How Each Lobe Works

### 1. World-Model Critic (`RSI-JEPA` / EMA-Free LeJEPA)

Standard LLMs generate tokens blindly without simulating consequences before running slow tools (`cargo test`, Ghidra, QEMU). **Tier 1** acts as the encephalon's **sub-millisecond mental wind tunnel**, upgraded to true **EMA-free LeJEPA** (`lejepa_distill.py`):

- **Zero Lagging Target Copy (Sketched 1D Epps–Pulley SIGReg):** Instead of maintaining a slow EMA copy of the encoder to avoid representation collapse, a single shared encoder is regularized with random 1D unit-slice characteristic-function matching (`O(B · M · num_t)`), forcing isotropic Gaussian latents with zero EMA lag.
- **White-Box Open-Weight Distillation (`h_mid` + Logit-Lens Surprise):** Taps the Spine's live mid-layer hidden state `h_mid` (`0.257–0.287 ms` on `Qwen3-0.6B` / `1.7B`) via `ResidualStreamTap` and computes bounded symmetric Jensen–Shannon divergence between early and final layers (**Logit-Lens Surprise** $\in [0, 1]$) to flag high-surprise transitions for EGM and SleepGate.
- **Pre-Execution Pruning & System-2 Escalation:** Predicts `pass_prob`, `failure_mode`, and epistemic surprise. Calm, high-confidence steps **early-exit in 1 pass**; uncertain or high-tension steps escalate to `best_of="auto"` or Rust System-2 search (`soma-solve`), pruning doomed candidates before compiling.

```mermaid
sequenceDiagram
    participant U as User / IDE / Daemon
    participant LLM as Tier 0 Frozen Spine (MLX / Rust)
    participant JEPA as Tier 1 EMA-Free LeJEPA Lobe
    participant T3 as Tier 3 EGM &amp; SleepGate
    participant VER as Soma Body (RealityVerifiers)

    U->>LLM: Prompt / Task
    LLM-->>JEPA: Candidate #1 + mid-layer h_mid + early/final logits
    JEPA->>JEPA: SIGReg-grounded P(z_ctx, z_act) → pass_prob + Logit-Lens Surprise
    alt High pass_prob &amp; low surprise
        JEPA-->>U: Early-exit (1 pass, &lt;0.3 ms overhead)
    else Low pass_prob or high surprise
        JEPA->>LLM: Escalate to Best-of-N / soma-solve tree search
        LLM-->>JEPA: Candidates 2..N
        JEPA-->>U: Highest-utility candidate (pruned before compile)
    end
    U->>VER: Run deterministic RealityVerifier (cargo / QEMU / Blender)
    VER-->>JEPA: Ground-truth verdict + error log
    JEPA->>T3: Surprise updates EGM working graph &amp; SpanArchive
```

---

### 2. `.lobe` Cartridges & 16 KB Holographic Engrams

Instead of baking every codebase, domain skill, and hardware register into one monolithic checkpoint, **Tier 2** demand-pages three lightweight `.lobe` formats onto the frozen Spine (with full read compatibility for legacy `.craft` artifacts):

| `.lobe` Format | What It Stores | Why It Exists |
|---|---|---|
| **Dynamic QLoRA `.lobe`** | Hot-swappable, disk-backed unfused weight delta | Learned coding/domain skills routed by EGM subgraphs — dynamically allocated so it never exhausts a fixed MoE expert pool. |
| **16 KB Holographic EGM `.lobe`** | `4096 × float32` (`16,384 B`) block-sparse HRR Engram Bank | Packs **1,500+ contrastive Engrams** (cue + invariant + winning action − rejected trap) or open-weight attention edges into 16 KB with `97.7–100%` settled recall on Metal GPU. |
| **`.handbook` Truth Table** | BLAKE3-verified exact facts & invariants | Clamped at $E_{\text{hard}} = \infty$ during co-decoding so exact ABI offsets, symbols, and registers never waste neural capacity. |

#### How Contrastive Engrams Pack Into a 16 KB `.lobe`

```mermaid
flowchart LR
    IN["Distilled Traces &amp; Verdicts<br/>(Cue, Invariant, Win, −Rejected)<br/>or Open-Weight Attention Edges"] -->|"Dual-Key:<br/>Symbolic + h_mid"| BIND["Block-Sparse HRR (16 × 256)<br/>+w(C ⊛ I ⊛ Win) − α(C ⊛ Trap)<br/>+ Orthogonal Cleanup"]
    BIND -->|"Superpose<br/>1,500+ Engrams"| VEC["16 KB EGM .lobe<br/>4096 × float32<br/>(egm.safetensors)"]
    VEC -->|"Query Unbind +<br/>Metal Energy Settling"| CLAMP["Hard Clamp Barrier<br/>.handbook (E = ∞)<br/>291k restarts/s"]
    CLAMP --> OUT["Exact Multi-Hop Recall (181k hops/s)<br/>+ Subgraph Trigger → Dynamic QLoRA .lobe"]
```

---

### 3. Live Plasticity, Context & Sleep Consolidation

**Core Architectural Rule:** *Never burn live single-turn context straight into neural weights.* Weights are lossy statistical compressors — they blur exact port numbers, file paths, and schemas, cannot undo cleanly, and suffer **closed-loop self-writing collapse** if trained unchecked on their own rolling outputs.

Soma splits memory across three timescales (`continuum_memory.rs`, `span_archive.rs`, `engram.rs`, `inplace_ttt.py`, `sleep_dream_cycle.py`, `engram_distill.py`):

```mermaid
flowchart LR
    W["1. Wake (Exact State)<br/>EGM Working Graph +<br/>Sliding KV + BLAKE3 SpanArchive"] -->|"Failure / Conflict"| SG["SleepGate &amp; Reconsolidation<br/>Mark Engram Labile • Patch Trap<br/>(O(1), Zero Weight Smudge)"]
    W -->|"Window Overflow"| OV["2. Overflow (Bounded)<br/>Eviction Micro-Sleep +<br/>In-Place TTT (down_proj)"]
    OV -->|"ZPD-Weighted Engrams"| SL["3. Sleep &amp; Compositional Dream<br/>Anchored to Frozen Base Teacher<br/>+ Contrastive DPO &amp; Verifier Gate"]
    SL -->|"Verified Graduation"| QL["4. Consolidate &amp; Reset<br/>Commit → Dynamic .lobe QLoRA<br/>+ Synaptic Reset (1 ms Rollback)"]
    QL --> W
```

1. **Wake Phase (Exact & Reversible):** Active entities, constraints, and relations live as typed nodes in the **EGM working graph** paired with a small sliding KV window, while raw verbatim spans live outside the prompt in the disk-backed **BLAKE3 `SpanArchive`**. If a recalled engram fails a verifier, **`SleepGate`** marks it *labile*, records the failed action as a repulsive trap, and patches it in $O(1)$ without touching weights.
2. **Overflow Phase (Bounded Adaptation):** When context overflows, **Eviction Micro-Sleep** and bounded **In-Place TTT** (`down_proj` hooks) absorb structural patterns while keeping the frozen Spine untouched.
3. **Sleep & Compositional Dream Phase (Collapse-Proof Consolidation):** ZPD-prioritized engrams (`surprise × conflict × labile`) are replayed against a **frozen base teacher snapshot** using contrastive DPO (`chosen` vs. `rejected`) and **multi-engram compositional dreaming**, gated by `RealityVerifiers`, then compiled into a dynamic `.lobe` QLoRA cartridge followed by **Synaptic Reset**.

---

## Pure-Rust vs. Python/MLX & Multi-Hardware Support

Hot-path execution, harvesting, verification, 16 KB EGM serialization, and CLI tools run in **pure Rust** (`zero Python runtime dependency` on Linux, macOS, or SexOS). Offline GPU training and research sweeps run across multiple hardware backends:

| Hardware Target | Runtime / Stack | What Has Been Run |
|---|---|---|
| **Linux x86-64 / ARM64 CPU** | Pure Rust (`soma-core`, `soma-runtime`, `fnords-rs`, `soma-hub`) | Cross-platform workspace builds, CI test suites, `zebra serve --craft`, `soma init/status`, and `mlx-recover` CPU-only tests |
| **Apple M5 (16 GB MacBook, Metal / MLX)** | Pure Rust + Python/MLX (`mlx-recover`, `fnords`) | Local runtime, 4-bit/DWQ/LoRA recovery, `soma sleep`, Holographic EGM & LeJEPA benchmarks, Grand 40-Wave Benchmark |
| **NVIDIA A100-SXM4-80GB (Colab / CUDA)** | PyTorch / CUDA (`colab-soma` workflows) | Experiment sweeps across `Qwen2.5-Coder-3B`, `3B-Instruct`, `7B`, `7B-Instruct`, `14B`, and `32B` (`p22c`, `p24b`, `p29b`, `p29c`, `p30`, `p31`, `p50`, `p51`) |
| **NVIDIA L4 & Tesla T4 (Colab / CUDA)** | PyTorch / CUDA (`colab-soma` workflows) | 23 L4 report runs (e.g. `m01`, `m02`, `m03`, `m04` across `Qwen3-8B` / `Qwen2.5-Coder-7B`) and 8 T4 report runs (e.g. `m05`, `p30_3b`, `p50_3b`) |
| **SexOS** | Pure Rust `#![no_std]` (`soma-core`) | Dependency-free bundle/signature/epoch verification for embedded/OS integration (e.g. Vegavis) |

Python/MLX GPU training (`mlx-recover`) specifically targets **Apple Silicon Metal** (or **Linux CPU-only** for automated tests); CUDA/A100/L4/T4 experiments use separate PyTorch/CUDA workflows in `colab-soma`. The pure-Rust workspace builds cross-platform with zero Python runtime dependency.

| Layer | Runtime | Entrypoints |
|---|---|---|
| **Spinal Reflexes & Epoch Lineage** | Pure Rust `#![no_std]` (`crates/soma-core`) | `strata_pager.rs`, `egm_port.rs`, `capsule.rs`, `policy.rs`, `backend.rs` |
| **Awake Runtime, Sensors & Distillation Factory** | Pure Rust (`crates/soma-runtime`) | `soma-daemon`, `soma-distill`, `soma-solve`, `soma-review`, `soma-bench`, `soma-gauntlet`, `engram.rs`, `span_archive.rs`, `continuum_memory.rs`, `reality_verifiers.rs` |
| **Offline Refinery & Hub** | Pure Rust (`crates/fnords-rs`, `crates/soma-hub`) | `fnords`, `fnords-quant`, `soma-hub` |
| **Offline GPU Training & White-Box Distillation** | Python / MLX (`packages/mlx-recover`, Apple Metal / Linux CPU) | `lejepa_distill.py`, `engram_distill.py`, `sleep_dream_cycle.py`, `inplace_ttt.py`, `bicameral_mdlm.py`, `mlx_qr_soap.py`, `fnords ui` |

---

## Measured Performance

<p align="center">
  <img src="docs/assets/soma-benchmarks.svg" alt="Measured Performance Across Soma Subsystems" />
</p>

### Highlight Benchmarks (Multi-Hardware)

#### Apple M5 (16 GB MacBook, Metal GPU)

| Subsystem | Experiment / Configuration | Measured Result | Where |
|---|---|---|---|
| **Holographic EGM Density** | 1,500 relational triples in `(16, 512)` `float16` | **609.5× compression** (`16.0 KB`), **97.67% recall**, **367k q/s** (Metal GPU) | [`egm/holographic_scale.py`](egm/egm/holographic_scale.py) |
| **Multi-Hop Reasoning** | 200 × 3-hop chains (600 triples) in `16.0 KB` | **100.0%** 1/2/3-hop exact recall, **181k hops/s** | [`egm/holographic_multihop.py`](egm/egm/holographic_multihop.py) |
| **Codebase Crystallization** | Real Rust `crates/soma-core/src` (632 triples) | **16.0 KB** verified lobe, **100.0% (632/632)** recall | [`soma/holographic_code.py`](packages/soma-harness/soma/holographic_code.py) |
| **Metal GPU EGM Kernel** | 256-var × 256 parallel restarts (40 steps) | **291,254 restarts/s** (**4.68×** vs CPU), `0.0` clamp error | [`egm/mlx_egm_kernel.py`](egm/egm/mlx_egm_kernel.py) |
| **Dual-Loop Autonomous RSI** | 3-round frontier synthesis on unseen MMIO/PKRU rules | Held-out accuracy **52.5% → 95.0%** (`AUROC 0.628 → 0.928`) | [`egm/co_decode.py`](egm/egm/co_decode.py) |
| **Fnords Model Refinery** | `Qwen3-1.7B` 4-bit + DWQ + unfused LoRA (`1008 MB`) | **1.004×** float perplexity (`<1/3` float size, 36 min clean) | [`packages/mlx-recover`](packages/mlx-recover/README.md) |
| **Lossless Corpus RSI** | Bit-exact compression vs `zlib(6)` on locked splits | **−17.05%** (Python source) / **−25.97%** (JSONL logs) | [`soma/compressor_rsi.py`](packages/soma-harness/soma/compressor_rsi.py) |
| **Live Residual Tap & LeJEPA** | `Qwen3-0.6B-4bit` layer 14/28 (`[1, 14, 1024]`) | EMA-free SIGReg + **`0.257 ms`** critic + zero-backprop 16 KB EGM | [`lejepa_distill.py`](packages/mlx-recover/src/mlx_recover/lejepa_distill.py) |
| **Grand 40-Wave Benchmark** | Live `soma benchmark` on `Device(gpu, 0)` (`0.30s`) | **97.03 / 100.00** Composite Soma RSI Index | [`soma/grand_benchmark.py`](packages/soma-harness/soma/grand_benchmark.py) |

#### NVIDIA A100-SXM4-80GB & Tesla T4 (Colab / CUDA, PyTorch Reports in `colab-soma/reports/`)

| Report | Model | Device | Measured Snapshot |
|---|---|---|---|
| `p22c_tcq8_spinquant_3b_instruct.json` | `Qwen2.5-Coder-3B-Instruct` | A100-SXM4-80GB | Base PPL `1.8682`, GGUF Q4 PPL `4.205` (5 rows) |
| `p24b_theta_craft_scale_3b.json` | `Qwen2.5-Coder-3B` | A100-SXM4-80GB | Meta-spectral TTT & Procrustes transfer (`558.9 s`) |
| `p29b_hessian_mixed_tcq8_3b.json` | `Qwen2.5-Coder-3B` | A100-SXM4-80GB | Base PPL `1.7732`, Q4 PPL `50.6265`, Fnords 3.5b PPL `1.8443` |
| `p29c_hessian_mixed_tcq8_7b.json` | `Qwen2.5-Coder-7B` | A100-SXM4-80GB | Base PPL `1.7319`, Q4 PPL `1.7744`, Fnords 3.5b PPL `1.7508` |
| `p30_3b_macfit_fullstack.json` / `p30_7b_macfit_fullstack.json` | `Qwen2.5-Coder-3B-Instruct` / `7B-Instruct` | Tesla T4 / A100-SXM4-80GB | Full-stack quantized spine + `rustc` eval harnesses |
| `p31_14b_sub3bpp_scaling.json` | `Qwen2.5-Coder-14B` | A100-SXM4-80GB | Peak VRAM `31.452 GB`; Q4 (4.25 bpp) PPL `1.8018` vs `TCQ8_Mixed_3.00b` (2.939 bpp) `1.7583` & `TCQ8_Mixed_2.75b` (2.678 bpp) `1.7802` |
| `p50_3b_self_healing_living_spine.json` / `p50_7b_self_healing_living_spine.json` | `Qwen2.5-Coder-3B` / `7B` | Tesla T4 / A100-SXM4-80GB | Self-healing living spine (peak VRAM `9.06 GB` / `18.089 GB`) |
| `p51_32b_sub3bpp_frontier.json` | `Qwen2.5-Coder-32B` | A100-SXM4-80GB | Peak VRAM `63.103 GB` (within 72 GB budget); BF16 PPL `1.7045`, Q4 `1.7291`, Fnords 3.5b `1.7377`, `TCQ8_Mixed_3.00b` `1.7519` |

---

## Repository Map

| Directory | Role | Key Modules & Entrypoints |
|---|---|---|
| [`apps/vegavis-desktop`](apps/vegavis-desktop/README.md) | Cross-platform Desktop + Mini Tray | Rust `eframe`/`egui` + `soma-core`, Geist + Liquid Glass, 6 locales (macOS, Linux, Windows) |
| [`apps/soma-bar-macos`](apps/soma-bar-macos/README.md) | Native macOS Menu-Bar Companion | SwiftUI `MenuBarExtra`, Geist + `.ultraThinMaterial`/`.glassEffect`, 6 locales |
| [`packaging/`](packaging/README.md) & [`scripts/`](scripts/) | Distribution & Release Builders | `install.sh`, `build-release.sh`, `build-release.ps1`, Arch `PKGBUILD`, Debian `.deb` |
| [`crates/soma-core`](crates/soma-core/README.md) | `#![no_std]` Rust spinal core | BLAKE3, Ed25519, epochs, `strata_pager.rs`, `egm_port.rs`, `capsule.rs`, `policy.rs`, `backend.rs` |
| [`crates/soma-runtime`](crates/soma-runtime) | Pure-Rust awake body & CLI | `soma-daemon`, `soma-distill`, `soma-solve`, `soma-review`, `engram.rs`, `continuum_memory.rs`, `span_archive.rs`, `reality_verifiers.rs`, `kernel_ir.rs` |
| [`packages/mlx-recover`](packages/mlx-recover/README.md) & [`crates/fnords-rs`](crates/fnords-rs/README.md) | **Fnord's Model Agency** & MLX Trainers | `lejepa_distill.py`, `engram_distill.py`, `sleep_dream_cycle.py`, `inplace_ttt.py`, `bicameral_mdlm.py`, `mlx_qr_soap.py`, `fnords ui` |
| [`packages/soma-harness`](packages/soma-harness/README.md) | 4-Tier Living AI Harness & CLI | `critic.py`, `plasticity.py`, `mlx_hooks.py`, `server_v2.py`, `sim_rsi.py`, `dream_rsi.py`, `rsi_index.py`, `daemon.py`, `sleep.py` |
| [`egm/`](egm/README.md) | Equilibrium & Holographic Graph Machines | `organ.py`, `handbook_clamp.py`, `holographic.py`, `holographic_scale.py`, `holographic_multihop.py`, `mlx_egm_kernel.py`, `co_decode.py` |
| [`packages/soma-contract`](packages/soma-contract) | Shared schemas, hashing & vectors | `v0.1` / `v0.2` (frozen), `v0.3` (draft), `v1.0` (`v1_types.py` + `v1_golden.json`) |
| [`crates/soma-hub`](crates/soma-hub/README.md) | Local Federated Craft Hub | Sandboxed reproduction, hidden rotating evals, Ed25519 receipts (`canary → beta → stable`) |
| [`evals/`](evals/README.md) & `data/` | Deterministic Verifier Suite | 48 SexOS/Rust tasks, **QEMU hardware verifier** (`verify.type = "qemu"`), sandboxing |

Related projects: [Zebra](https://github.com/xirtus/Zebra) (pure-Rust inference engine) and [Vegavis](https://github.com/xirtus/Vegavis) (application layer).

---

## Quickstart

**New to Soma?** Follow **[docs/QUICKSTART.md](docs/QUICKSTART.md)** (pure-Rust cross-platform, Apple Silicon MLX, or NVIDIA CUDA/Colab workflows) and **[packaging/README.md](packaging/README.md)** (tarball, source, Arch Linux `PKGBUILD`, and Debian/Ubuntu `.deb` installs).

### Install

```sh
git clone https://github.com/xirtus/soma && cd soma

# Pure-Rust workspace (Linux / macOS, x86-64 / ARM64, zero Python required)
cargo build --release --workspace

# Optional: build release tarball (+ SHA256SUMS, and .deb if dpkg-deb is installed)
./scripts/build-release.sh

# Optional: Python/MLX offline trainers & Fnords Studio (Apple Silicon Metal, or Linux CPU tests)
python3 -m venv .venv && source .venv/bin/activate          # Python 3.11+
pip install -e packages/soma-contract -e "packages/mlx-recover[mlx,hf,soma]" -e packages/soma-harness
```

### Explore the Living Stack

```sh
# 1. Run the 40-Wave Grand Benchmark & 4-Pillar RSI Scorecard (~0.3s on Apple Silicon)
soma benchmark

# 2. Harvest Git/MCP traces & distill into a 16 KB EGM lobe (Pure Rust, zero Python)
soma-distill --repo . --out ./out.soma

# 3. Run System-2 verifier-guided tree search (Pure Rust)
soma-solve --task "fix lifetime invariant"

# 4. Launch the Unified Living Server & Mind Console (OpenAI API + SSE + Best-of-Auto + Integrity Audit)
soma serve -C my.soma --port 8088

# 5. Launch Fnord's Model Refinery Studio in your browser
fnords ui --recipes-dir packages/mlx-recover/recipes
```

---

## Licences

Split by part, with a `LICENSE` file in each package: the contract formats, Fnords, `soma-hub`, the eval runner, and `macq` are **Apache-2.0**; `soma-harness` and `egm` are **GPL-3.0-or-later**; SexOS-derived eval tasks retain their GPL licence. See [`LICENSE.md`](LICENSE.md).
