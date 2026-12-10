# Fnords Model Agency: From-Scratch `.soma` LLM Creation & Model Studio Report

> **Goal:** Upgrade `fnords` (`packages/mlx-recover/src/mlx_recover/refinery_ui.py` + `stages/`) from a post-hoc quantization refinery into a **full end-to-end Model Agency**: pull & adjust existing weights *or* design, tokenize, pretrain from scratch, post-train, and crystallize native `.soma` Spines and `.craft` organs on Apple Silicon (MLX) and SexOS/NVIDIA (CUDA/Zebra).

---

## 1. Where `fnords` Stands Today vs. Where It Should Go

Today, `fnords` already has a strong **weight-refinery pipeline**:
- `teacher_dump` → `reap_prune` → `plan_bits` → `quantize_mixed` → `recover_dwq` → `recover_lora` → `validate_gate` → `package` (`soma.craft/0.1–0.3`)
- Live web studio (`refinery_ui.py`) + `soma/trainers/mlx_lora.py` & `mlx_grpo.py`.

What's missing to make building `.soma` LLMs **effortless from scratch or from downloaded checkpoints**:

```mermaid
flowchart LR
  subgraph IN["1. Acquire or Birth Spine"]
    HUB["Model Hub Pull<br/>HF / Local / GGUF / MLX<br/>Auto-RAM Fit Check"]
    TOK["Tokenizer Lab<br/>Byte-Level BPE (Rust)<br/>Digit-split + .soma tokens"]
    ARCH["Scratch Forge<br/>Dense / Fine-Grained MoE<br/>GQA/MLA + QK-Norm + h_mid"]
  end

  subgraph PRE["2. Pretrain & Anneal"]
    OPT["Muon + AdamW Hybrid<br/>1.4x-2x faster, -40% RAM<br/>WSD LR Schedule"]
    REG["UFO Geometry Proxy<br/>Factored h_mid Activations"]
  end

  subgraph POST["3. Post-Train & Refine"]
    REF["Fnords Refinery<br/>REAP + Mixed-Bit + DWQ"]
    RL["SFT -> DPO/SimPO<br/>-> GRPO / CISPO (RLVR)"]
    RSI["Gradient-Free RSI<br/>WeightSurgeon + SELFWRITE<br/>+ Holographic .organ"]
  end

  subgraph SHIP["4. Ship to Live Runtime"]
    GATE["validate_gate + BLAKE3<br/>manifest.toml atomic flip"]
    RUN["soma-runtime (Rust)<br/>Zebra + Vegavis (<1ms)"]
  end

  HUB --> REF
  TOK --> ARCH --> OPT --> REG --> RL
  REF --> RL --> RSI --> GATE --> RUN
```

---

## 2. Best-in-Class Tokenization for `.soma` LLMs

Tokenization quietly accounts for 15–30% of effective compute and math/code quality. The Fnords **Tokenizer Lab** should standardize on:

1. **Byte-Level BPE (Rust-backed `tokenizers` / `rustbpe`, zero `<unk>`):**
   - Trainable in seconds on Apple Silicon / Linux via Rust (`tokenizers` is already in `crates/fnords-rs/Cargo.toml`).
2. **Pre-tokenization Regex Tuned for Code + Math:**
   - **Single-digit splitting** (`\p{N}` or 1-digit chunks, like Llama-3 / Qwen3) so arithmetic isn't fractured across arbitrary 3-digit merges.
   - **Indentation & whitespace preservation** (dedicated tokens for 2/4/8 spaces and tabs) so Python/Rust token counts drop ~20%.
3. **Scale-Matched Vocabulary Presets:**
   - **6,400–8,192** (`soma-nano-64M` / MiniMind-3 speedruns — tiny embedding table keeps >80% of params in reasoning layers).
   - **32,768–65,536** (`soma-300M` to `soma-3B` local daily drivers).
   - **151,936** (Qwen3-compatible drop-in vocab — lets you reuse existing Qwen3 teachers for DWQ distillation and `PlatosKey` alignment).
4. **First-Class `.soma` Control Tokens (Reserved at Init):**
   - `<|think|>`, `<|/think|>` (reasoning budget boundary)
   - `<|organ_call|>`, `<|organ_ret|>` (Tier 2 Holographic / `.craft` lookup boundary)
   - `<|handbook_lock|>` (triggers Tier 2 `HandbookClamper` hard `-inf` barrier)
   - `<|verify|>`, `<|rollback|>` (verifier & TT-RSI trace markers)

---

## 3. Best `.soma`-Native Model Architecture (2026 State of the Art)

Combine the cleanest patterns from **MiniMind-3**, **Qwen3**, **DeepSeek-V3**, and **Modded-NanoGPT** so every from-scratch model is **native to `.soma`'s 4 tiers and Zebra's Strata pager**:

| Component | Recommended Default | Why It Wins for `.soma`, `fnords`, and `Zebra` |
| :--- | :--- | :--- |
| **Attention** | **GQA** (small) / **MLA** (1B+ & long-context) + **QK-Norm** | QK-Norm stops attention logit spikes under high-LR **Muon**; MLA compresses KV cache 6–8×, compounding with `KVFetch`. |
| **Positional Encoding** | **RoPE + YaRN** (base `1M`) | Clean context extension from 4K pretrain → 64K+ inference without retraining. |
| **Norm & Activation** | **RMSNorm** (pre-norm) + **SwiGLU** | Fast fused Metal/CUDA kernels; zero bias bloat. |
| **FFN / Sparsity** | **Fine-Grained Aux-Loss-Free MoE** (e.g., 64 experts, top-4 active + 1 shared expert) | Same active FLOPs as a 64M–3B dense model with 3×–6× the knowledge capacity. Stored **4 KiB-aligned** so `strata_pager.rs` streams experts from NVMe at peak speed. |
| **Speedrun Upgrades** | **Value Residuals (ResFormer)** + **Zero-init output projections** + **Logit Soft-Capping** | Adopted from `modded-nanogpt`; accelerates convergence 15–25% with negligible code complexity. |
| **`.soma` Native Hooks** | **Dedicated `h_mid` Residual Tap Norm** at `L/2` + **UFO Compressibility Auxiliary Loss** | Makes Tier 1 `WorldModelCritic` / `RSI-JEPA` and `WeightSurgeon` (`2611.21885`) work out of the box on unentangled latents. |

### Ready-Made Fnords Architecture Presets
1. **`soma-nano-64M`** (Dense, 8 layers, `d=512`, vocab `6.4k`) — trains from scratch on a single MacBook M5 or RTX 3090 in **1–2 hours**; ideal for rapid RSI/tokenizer/optimizer experiments.
2. **`soma-moe-200M-A48M`** (Fine-grained MoE, 16 experts top-2 + 1 shared, `d=768`, vocab `32k`) — trains in **3–6 hours**; directly exercises `strata_pager.rs` and `Zebra` MoE serving.
3. **`soma-1.7B-dense` / `soma-3B-A600M-moe`** (M5 Ultra / multi-GPU workhorse) — Qwen3-vocab compatible, supports full SFT → GRPO/CISPO → `SELFWRITE` weight surgery.

---

## 4. Best Pretraining & Fine-Tuning Algorithms (Beyond AdamW)

### Pretraining Optimizer: **Muon + AdamW Hybrid (Default)**
Yes — **Muon** (*MomentUm Orthogonalized by Newton-Schulz*) paired with **AdamW** is the 2026 default winner over pure AdamW:
- **Parameter Split:**
  - **2D hidden weight matrices** (`q/k/v/o_proj`, `gate/up/down_proj`, MoE expert weights) → **Muon** (5-step Newton-Schulz / Polar Express orthogonalization of momentum, `lr ≈ 0.02`, `momentum = 0.95`, RMS-scaled by `sqrt(max(1, d_out / d_in))`).
  - **1D params** (`RMSNorm` scales, biases), **Embeddings**, **LM Head**, and **MoE Router Gates** → **AdamW** (`lr ≈ 3e-4`, `betas = (0.9, 0.95)`, `wd = 0.1`).
- **Why it's huge for Apple Silicon (MLX) & Single-GPU:**
  - **1.4×–2× fewer tokens** to reach the same validation loss as AdamW.
  - **~33–50% less optimizer memory** on hidden layers (no second-moment `v` tensor) — directly letting you fit larger batch sizes or bigger models in Unified RAM!
- **Alternative toggles in Fnords:**
  - **AdEMAMix** (drop-in for non-standard/recurrent/EGM layers or very long runs).
  - **AdamW** (strict baseline).

### Learning-Rate Schedule: **WSD (Warmup → Stable → Decay)**
- Replace fixed Cosine schedules with **WSD**: warm up for 1–2% of steps, hold a flat stable LR indefinitely (checkpointing anytime), and run a short 10–15% cooldown/annealing phase on high-quality math/code/verified data.
- Lets you **resume and extend any `.soma` Spine** without throwing away a finished cosine run.

### Post-Training & RSI Ladder (One Unified Fnords Pipeline)
| Stage | Algorithm | Role in `.soma` |
| :--- | :--- | :--- |
| **Stage 1: SFT + SEAL** | `Muon+AdamW` + `SealSelfEditPlanner` (`self_edit_rsi.py`) | Teaches instruction following, tool schemas, and `<|think|>` formatting. |
| **Stage 2: Preference** | **SimPO / DPO** | Fast reference-free alignment (SimPO drops the frozen reference model from RAM). |
| **Stage 3: Verifier RL** | **GRPO / CISPO (RLVR)** (`mlx_grpo.py`) | Verifier-grounded reasoning on real compiler/QEMU/math gates; **CISPO** clips importance weights instead of masking tokens, preventing MoE entropy collapse. |
| **Stage 4: Weight-Space RSI** | **WeightSurgeon + SELFWRITE + TT-RSI** | Gradient-free Tier 2 `.craft` organs + `16 KB` Holographic `.organ` facts, gated by `UFO` + `FisherSensitivityMask` + `RS-JEPA`, flipped atomically into `soma-runtime` in `<1 ms`. |

---

## 5. Upgrading `fnords ui` (`refinery_ui.py`) Into the Full Model Agency

Add four first-class studio tabs + REST endpoints to `packages/mlx-recover/src/mlx_recover/refinery_ui.py`:

1. **Hub & Pull (`/api/hub/inspect`, `/api/hub/pull`):** Paste any HuggingFace repo ID (e.g., `Qwen/Qwen3-1.7B`) or local path → auto-inspect parameter count, MoE vs. Dense, estimated Unified RAM at 4-bit/6-bit/8-bit vs. your host's `recommended_wired_ceiling_gb` → one-click download + auto-generate a Fnords recipe.
2. **Tokenizer Lab (`/api/tokenizer/train`, `/api/tokenizer/bench`):** Pick corpus + vocab preset + `.soma` special tokens → trains BPE in seconds and displays chars/token compression on Rust, Python, and math snippets.
3. **Scratch Forge (`/api/forge/presets`, `/api/forge/start`):** Pick `soma-nano-64M`, `soma-moe-200M-A48M`, or custom dims → select `Muon+AdamW` + `WSD` → live loss curve, tok/s, Unified RAM usage, and `UFO` geometry score.
4. **Post-Train & Ship (`/api/posttrain/run`, `/api/ship/flip`):** Chain `SFT` → `GRPO/CISPO` → `WeightSurgeon` → `validate_gate` → one-click atomic `manifest.toml` flip straight into live `crates/soma-runtime`!

---

## 6. Recommended Implementation Wave (3 Parallel Modules)

If you want to build this right now inside `packages/mlx-recover/src/mlx_recover/`, it splits cleanly into 3 zero-collision tracks:
1. **`mlx_muon.py` + `scratch_arch.py`** — Pure MLX **Muon + AdamW hybrid optimizer** (5-step Newton-Schulz on Metal GPU) + **WSD scheduler** + **MiniMind/Qwen3-aligned Dense & Fine-Grained MoE** model presets (`soma-nano-64M`, `soma-moe-200M-A48M`) with native `h_mid` tap.
2. **`tokenizer_lab.py` + `hub_pull.py`** — Fast BPE tokenizer trainer with `.soma` control tokens & compression benchmarker + HuggingFace/local model inspector & RAM-fit advisor.
3. **`refinery_ui.py` Studio Upgrade** — Wire the 4 new Agency tabs (**Hub & Pull**, **Tokenizer Lab**, **Scratch Forge**, **Post-Train & Ship**) + REST endpoints into `fnords ui`.
