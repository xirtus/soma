# Project Soma — Phase 10 Research & Wild-Bet Charter:
## Beyond Tokens/Sec: Time-to-Correct-Answer (`E[TTCA]`), Latent Looping ("Think Twice"), and Adaptive Cognitive Depth

**Date:** December 13, 2026  
**Scope:** Research synthesis & falsifiable Moonshot/Wild-Bet queue (`TTCA-M1` through `TTCA-M6`) integrating vertical latent reasoning (**RYS**, **Ouro/LoopLM**, **Huginn**, **Mixture-of-Recursions**, **Coconut/CODI**, **MELT/LLA**) with Project Soma's verified stack (`EpistemicChimeraGate`, `SpeculativeEarlyExitController`, `LoopBreaker`, `O1HybridKvHead` + KIVI, `KungFuCartridge4Bit`, `CoT-Proxy` sleep, and `0.5B → 3B` lossless speculative decoding).

---

## 1. The Math of Why Tokens/Sec (TPS) Is a Misleading Metric

Raw decode throughput ($v_{\text{tps}}$, tokens/second) measures **how fast a model writes**, not **how fast it solves a problem correctly**. In the era of reasoning models, optimizing raw $v_{\text{tps}}$ creates a classic *Speed Trap*: a fast stock model burns thousands of circular `<think>` tokens—or hits its context/length ceiling with no answer—while a vertically deeper ("Think Twice") model emits fewer tokens and solves the task reliably.

### 1.1 The True North-Star Metric: Expected Time-to-Correct-Answer (`E[TTCA]`)

For a task $x$ evaluated against a deterministic verifier (e.g., `rustc --test`, `exec()`, or exact math grader):

$$\mathbb{E}[\text{TTCA}(x)] = \frac{1}{p_{\text{pass}}(x)} \left( T_{\text{prefill}}(x) + \frac{\mathbb{E}[N_{\text{think}}(x) + N_{\text{ans}}(x)]}{v_{\text{tps}}(\bar{\rho})} \right)$$

Where:
- $p_{\text{pass}}(x) \in (0, 1]$ is the single-attempt verified pass probability (failure forces retries or yields $\infty$ wait time).
- $N_{\text{tok}}(x) = N_{\text{think}}(x) + N_{\text{ans}}(x)$ is the total tokens emitted before a verified answer.
- $\bar{\rho} = \mathbb{E}_t[\rho_t]$ is the **mean per-token vertical depth multiplier**. Repeating a middle block of $L_{\text{loop}}$ layers $k$ times out of $L$ total layers on a fraction $f_{\text{hard}}$ of tokens gives:

$$\bar{\rho} = 1 + f_{\text{hard}} \cdot (k - 1) \cdot \frac{L_{\text{loop}}}{L}$$

### 1.2 The Break-Even & Super-Linearity Law

Ignoring prefill (dominant in long reasoning traces), a deeper/looped model beats a fast stock model in wall-clock time whenever:

$$\frac{N_{\text{tok}}^{\text{loop}}}{N_{\text{tok}}^{\text{stock}}} < \frac{1}{\bar{\rho}} \cdot \frac{p_{\text{pass}}^{\text{loop}}}{p_{\text{pass}}^{\text{stock}}}$$

Look at the **two compounding multipliers** in concrete numbers:

| Regime | Vertical Depth Cost ($\bar{\rho}$) | Raw TPS | Median Tokens ($N_{\text{tok}}$) | Pass Rate ($p_{\text{pass}}$) | Expected Wait ($\mathbb{E}[\text{TTCA}]$) | Net Gain vs Stock |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stock Fast Model** | $1.00\times$ | `100 t/s` | `3,000 tok` | `40%` | `75.0 s` | `1.00×` (baseline) |
| **Uniform "Think Twice"** (loop 25% of layers on 100% of tokens) | $1.25\times$ | `80 t/s` (-20%) | `1,400 tok` (-53%) | `70%` | `25.0 s` | **`3.00×` faster** |
| **Soma Selective "Think Twice"** (loop 25% of layers on only 15% epistemic pivot tokens) | **`1.0375×`** | **`96.4 t/s`** (-3.6%) | `1,400 tok` (-53%) | `70%` | **`20.7 s`** | **`3.62×` faster** |
| **Easy Task (Uniform Loop vs Selective Loop)** | `1.25×` vs **`0.70×`** (early-exit) | `80` vs **`143 t/s`** | `80 tok` | `99%` | `1.01 s` vs **`0.57 s`** | **`1.77×` faster on easy too!** |

> [!IMPORTANT]
> **The Core Insight for Soma:** Uniform looping wins on *hard* tasks but pays an unnecessary tax on *easy* tasks. Soma already has sub-microsecond internal gating (`EpistemicChimeraGate`, `863 ns/tok`) and early-exit control (`SpeculativeEarlyExitController`), which turns the Easy-vs-Hard trade-off into a **strict Pareto dominance** across *both* regimes.

---

## 2. Frontier Landscape (2024–2026) & Post-Mortem of Soma's Prior `LK-M2` Kill

### 2.1 Key Research Pillars Behind "Think Twice" & Token Efficiency

1. **RYS ("Repeat Your Self", David Noel Ng / `dnhkng`):**
   - Training-free pointer looping of a contiguous middle layer block `[i, j)` in pretrained Transformers (`Qwen2-72B`, `Qwen3-4B`, `Qwen3.5-27B`).
   - **Three-Phase Neuroanatomy Law:** Early layers (`~0–15%`) encode surface tokens; **middle layers (`~20–60%`)** form a language-agnostic relational/reasoning core; late layers decode back to vocabulary. Repeating middle layers gives extra latent depth; repeating early/late layers breaks decoding.
   - **Circuit-Boundary Sensitivity:** Exhaustive sweeps (667+ configs on Qwen3-4B / Qwen3.5-27B) show `+5%` to `+15%` reasoning gains—and shorter answers—but shifting `[i, j)` by even *one layer* can flip the gain to a loss.
2. **Pretrained Looped Transformers (`Ouro` / ByteDance LoopLMs, `Huginn` 3.5B, `LoopFormer`):**
   - Passing hidden states through shared core blocks 2–4× matches dense models `3–4×` larger on math/code reasoning, while leaving closed-book factual memorization nearly flat—proving **recurrent depth is natively a logic/reasoning engine, not a fact database**.
3. **Adaptive Token-Level Depth (`Mixture-of-Recursions` / MoR, KAIST/Mila/Google):**
   - Lightweight per-token routers assign higher recursion depth to hard reasoning tokens and early-exit easy tokens (punctuation, boilerplate), using **recursion-wise KV caching** so exited tokens drop out of deeper attention loops.
4. **Loop-KV Compression (`MELT`, `LoopVQ`, `Looped Latent Attention` / LLA, `TALA`):**
   - Naive looping grows KV memory linearly with loop count $k$. `MELT` shares a single gated KV cache per layer across loops; `LLA` exploits low-rank K/V trajectories across iterations.
5. **Continuous Latent Thought & CoT Compression (`Coconut`, `CODI`, `SoftCoT`, `Latent Thought Flow`, `Heima`):**
   - Replaces lossy 1D verbal `<think>` tokens with continuous hidden-state feedback (enabling parallel BFS-like exploration in `d_model` space before emitting discrete tokens).
6. **Overthinking & Negative Flips (`When More Thinking Hurts`, `OckBench`, `HAB`):**
   - Reasoning models frequently produce the right answer early in `<think>` and then **flip Right → Wrong** by second-guessing themselves. Early-stopping when answer confidence stabilizes cuts both latency and error rate.

### 2.2 Why Soma's Earlier `LK-M2-r001` & `LK-M2-r002` Were `KILL`ed (Diagnostic Law #4)

Inspecting `looped-kv-proofs/moonshot/experiment_ledger.jsonl` reveals *exactly* why Soma's December 12 retroactive looping attempts (`LK-M2-r001`, `LK-M2-r002`) returned `KILL` (`Qwen3-0.6B` only moved `-0.248%` PPL):

1. **Wrong Metric (PPL Trap):** `LK-M2` gated on **static next-token Rust PPL**, which measures surface memorization/fluency. Ouro, Huginn, and RYS all prove looping barely moves static PPL while dramatically boosting multi-step reasoning `pass@1` and slashing reasoning token count.
2. **Wrong Anatomical Zone:** `LK-M2` looped `late_4L` (`[18..22]` on 24L `0.5B`, `[22..26]` on 28L `0.6B`)—inside the **late decoding zone**, rather than the `20%–60%` middle reasoning core!
3. **Unaligned Residual Frame:** Feeding `h_j` back into layer `i` of a non-looped model incurs a cross-layer rotational/scale gauge mismatch (the exact phenomenon Soma solved for KV deltas in `proof_d_procrustes_delta_kv.py`).

**Diagnostic Law #4 (The Vertical Reasoning Evaluation Law):** *Never evaluate latent depth / looping on static next-token PPL alone; always evaluate on verifier-gated multi-step `E[TTCA]` (pass rate × total tokens / speed) across middle reasoning blocks.*

---

## 3. Soma's Unfair Architectural Advantage

Every other lab treats looping, KV compression, early-exit, and continual weight consolidation as isolated research projects. Soma already has **six production Rust/Python primitives** that snap directly onto this problem:

| Existing Soma Subsystem | Verified Artifact / Module | Role in Phase 10 `TTCA` Architecture |
| :--- | :--- | :--- |
| **Layer-4 Epistemic Gate** | `chimera_gate.rs` (`863 ns/tok`) | Sub-microsecond trigger deciding which ~10–20% of tokens deserve a "Think Twice" middle loop. |
| **Speculative Early-Exit** | `speculative_exit.rs` (`cos + H(p)`) | Exits trivial syntax/boilerplate tokens early (`ρ < 1`), winning on easy tasks. |
| **Trajectory Loop-Breaker & Critic** | `loop_breaker.rs`, `critic.rs` (`logit_lens_jsd`) | Detects verbal overthinking/stagnation and injects `</think>` or orthogonal steering (`steering.rs`). |
| **`16×–112×` KIVI O(1)-KV** | `o1_hybrid_kv.rs` (`2.15 µs/tok`) | Compounds with MELT single-slot loop KV so deeper vertical passes cost **0× extra KV RAM**. |
| **Procrustes & `Q4_1` Cartridges** | `procrustes_transfer.rs` (`144.7 µs` fold) | Aligns `h_j → h_i` loop entry via a `<32 KB` Procrustes Loop-Bridge with `0.0000` repack loss. |
| **Lossless `0.5B → 3B` Spec Decode** | `suffix_spec.rs` (`66–77%` accept) | Amortizes looped-verifier FLOPs across a parallel draft batch on memory-bandwidth-bound Apple Silicon! |

---

## 4. Phase 10 Moonshot & Wild-Bet Queue (`TTCA-M1` – `TTCA-M6`)

All experiments obey Soma's Karpathy Autoresearch Charter: **frozen verifier**, **strict `KEEP | KILL` gate**, **multi-model escape rule** (≥2 distinct model families/generations), and **0.00 CU M5 MLX smoke test before Colab burst**.

### `TTCA-M1` (Foundational Gate): The `E[TTCA]` & Overthinking-Tax Verifier (`ttca_gate.py`)
- **Hypothesis:** Replacing static PPL and raw TPS with a deterministic multi-task `E[TTCA]` benchmark cleanly separates true reasoning efficiency from verbosity/speed illusions.
- **Design:**
  - Stratified 3-tier frozen task suite: **Easy** (syntax/one-step recall/arithmetic), **Medium** (multi-step Rust functions + GSM8K), **Hard** (algorithmic Rust `rustc --test` + MATH-500 / competition logic).
  - Logs per run: `pass@1`, `E[TTCA]` (wall-clock seconds per verified pass), `TPCS` (total tokens per correct solution), `overthinking_ratio` (tokens emitted *after* first correct candidate state), and `flip_rate` (Right→Wrong vs Wrong→Right).
- **`KEEP` Gate:** Deterministic (`<1%` variance on greedy), runs in `<= 300s` on M5/T4/L4, exposes at least a `2×` gap between raw TPS ranking and `E[TTCA]` ranking on `Qwen3-1.7B` vs `DeepSeek-R1-Distill-Qwen-1.5B`.

### `TTCA-M2` (Wild Bet #1): Bidirectional Epistemic Depth Governor ("Think Twice Only on Pivot Tokens")
- **Hypothesis:** Sweeping middle reasoning blocks `[i, j)` (20%–65% depth) under `ttca_gate.py` and gating Pass-2 execution via Soma's Layer-4 `EpistemicChimeraGate` (`s(h) >= τ_high`) while early-exiting easy tokens (`speculative_exit.rs`) achieves **Think-Twice reasoning accuracy + shorter CoT at `<5%` raw TPS overhead**.
- **Architecture:**
  ```mermaid
  flowchart LR
      In["Token h_t"] --> Early["Layers 0..4 (Encode)"]
      Early --> Gate{"EpistemicChimeraGate\n(863 ns/tok)"}
      Gate -->|"Easy (s < τ_low)"| Exit["1x Pass / Early-Exit\n(ρ <= 1.0)"]
      Gate -->|"Normal"| Mid1["Middle Core [i..j) x1"]
      Gate -->|"Hard Pivot (s >= τ_high)"| Loop["Middle Core [i..j) x2..3\n+ MELT Shared Loop-KV"]
      Mid1 --> Late["Late Layers (Decode)"]
      Loop --> Late
      Exit --> Late
  ```
- **KV Innovation:** Use **MELT-style shared per-layer KV** (overwrite/gate the single KV entry on Pass-2 rather than allocating duplicate loop KV) layered on top of Soma's `4×–7×` Causal-`ΔPPL` O(1)-KV + KIVI.
- **Multi-Model Escape:** Verify on `Qwen3-1.7B` (or `Qwen3-4B`) AND `Qwen2.5-Coder-3B` (plus `Qwen3.5-27B` / `14B` A100 reference).
- **`KEEP` Gate:** `>= 1.25×` better `E[TTCA]` on Hard tasks AND `<= 1.05×` latency regression on Easy tasks across ≥2 models, with **`0 MB` extra weight VRAM** and **`0%` extra KV growth**.

### `TTCA-M3` (Wild Bet #2): `<32 KB` Procrustes "Loop-Bridge Cartridge" (Zero-Pretrain LoopLM Conversion)
- **Hypothesis:** Raw RYS is fragile to single-layer shifts because `h_j` sits in a rotated/scaled basis relative to `h_i`. Fitting a closed-form **Orthogonal Procrustes / Rank-4 Null-Space Loop-Bridge** $G_{j \to i}$ plus a `d_model` loop-step embedding $e_k$ (`<32 KB` total, `0` base weight bloat, `0.0000` repack loss in `Q4_1`) turns *any* off-the-shelf static transformer into a stable multi-loop (`k = 2, 3, 4`) Ouro/Huginn-class reasoner in `<5 minutes` of sleep!
- **Why Wild Bet:** Eliminates trillion-token LoopLM pretraining. Ships as a standard `.soma_cart` (`SOMA4BC1`) file that hot-mounts onto Soma's `0.80 GB` or `1.55 GB` `Q4_1` spine in `<150 µs`.
- **Two-Stage Construction:**
  1. *Zero-backprop baseline (M5, `<1s`):* Closed-form Procrustes $R^* = \arg\min_{R^T R = I} \| H_j R - H_i \|_F$ + RMS scale gauge on 512 calibration tokens.
  2. *Null-Space STE polish (L4, `<5 min`):* 30-step `Q4_1` STE polish of $G_{j \to i}$ + $e_k$ on verified `rustc --test` / math traces, projected strictly orthogonal to Core activations (`max_core_leak = 0`).
- **`KEEP` Gate:** Pass-2 `pass@1` beats Pass-1 by `>= +10 pp` AND beats raw unbridged RYS by `>= +5 pp` on held-out Hard math/Rust tasks, with `<= +1.0%` Core PPL drift and `<64 KB` cartridge size.

### `TTCA-M4` (Wild Bet #3): "Verticalizing CoT-Proxy" — Trading 1,000 Verbal `<think>` Tokens for 2–4 Latent Loops
- **Hypothesis:** Integrating Soma's `a100-forge` **CoT-Proxy distillation (`arXiv:2611.33148`)** with **TTCA-M3 Loop-Bridge** (or 4–8 Coconut/CODI continuous latent thought steps between compressed summary sentences) shifts reasoning compute from the slow, discrete 1D text bottleneck into high-bandwidth continuous vertical passes.
- **Pipeline (`a100-forge/forge_queue.py` Stage 2b):**
  - Harvest verified frontier episodes from `docs/trajectories/episodes.jsonl` + Stage-1 teacher wins.
  - Train `Qwen3-4B-Thinking-2507` (and `Qwen3-1.7B`) with compressed `<think>` budgets (3×–5× fewer words, CoT-Proxy summaries) while enabling 2–3× looped middle-core passes (and testing continuous hidden-state feedback tokens `<|latent|>`).
  - Preserve generalization via frozen-reference KL self-replay + Compound Null-Space projection.
- **`KEEP` Gate:** `>= 50%` cut in median emitted tokens ($N_{\text{tok}}$) at equal-or-higher verified `pass@1` vs standard verbose Thinking CoT, delivering **`>= 1.8×` wall-clock `E[TTCA]` speedup**.

### `TTCA-M5` (Wild Bet #4): Online "Confidence Crystallization" & `</think>` Early-Halting (`loop_breaker.rs` v2)
- **Hypothesis:** A zero-extra-pass Pure-Rust monitor combining `critic.rs` (`logit_lens_jsd`) + `loop_breaker.rs` can detect the exact moment a model's internal answer has crystallized (or begun circular self-doubt) and either **force-emit `</think>`** (halting overthinking) or **fire 1 vertical Think-Twice loop + orthogonal steering nudge** (escaping a verbal spin without burning 10,000 tokens).
- **Signal:** Track sliding-window answer-candidate stability across reasoning paragraph boundaries (`\n\n` / discourse markers like `"Wait,"`, `"Let me double check"`):
  - If the same candidate answer/invariant stabilizes across 2 consecutive checkpoints AND logit-lens entropy $H(p_{\text{ans}}) \le \tau_{\text{cryst}}$ → **Force `</think>` immediately**.
  - If `loop_breaker.rs` detects semantic stagnation (`cos(h_mid) >= 0.97`) *without* crystallization → **Escalate to Pass-2 vertical loop + `steering.rs` orthogonal kick**.
- **`KEEP` Gate:** Cuts median `<think>` tokens by `>= 35%` on Easy+Medium tasks, eliminates `>= 80%` of length-cap timeouts, and cuts Right→Wrong negative flips by `>= 50%` on `DeepSeek-R1-Distill-Qwen-1.5B` and `Qwen3-4B-Thinking`.

### `TTCA-M6` (Wild Bet #5): Roofline-Breaking "Fast Draft, Deep Verify" (`0.5B` Stock Draft → Looped `3B` Verify)
- **Hypothesis:** Single-stream autoregressive decode on Apple Silicon (M5) and consumer GPUs is **memory-bandwidth bound**, not compute bound. Running a Think-Twice loop at batch size 1 pays a full weight-read penalty—**but verifying a speculative draft batch of $\gamma = 6..8$ tokens in parallel amortizes the looped middle-block compute under the hardware roofline!**
- **Mechanism:**
  1. `0.25 GB` `Q4_1` `0.5B` drafter (`P5-3_r002`) proposes $\gamma$ tokens at fast `1×` depth (guided by `EpistemicSpecController` + Ouroboros).
  2. `1.55 GB` `Q4_1` `3B` verifier runs **one parallel forward pass** over all $\gamma+1$ tokens, executing Pass-2 of the middle reasoning block **only on the subset of draft positions flagged by Layer-4 `EpistemicChimeraGate`** (Mixture-of-Recursions sparse batch verify!).
  3. Standard rejection sampling guarantees **`100%` bit-exact lossless output** identical to the full Think-Twice Looped `3B`—meaning the `3B` looped verifier rejects subtle reasoning blunders from the `0.5B` draft while preserving near-stock (or higher!) wall-clock TPS!
- **`KEEP` Gate:** `100%` bit-exact lossless match vs unspeculated Looped-`3B`, `>= 1.35×` higher wall-clock TPS than unspeculated Looped-`3B`, AND `>= 1.50×` better `E[TTCA]` than stock unlooped `3B` on M5 Metal / L4.

---

## 5. Recommended Execution Order (0.00 CU Local First → Colab Burst)

1. **Wave 1 (Local Apple M5, `0.00 CU`):**
   - Build frozen `ttca_gate.py` (`TTCA-M1`) and measure the baseline **TPS vs `E[TTCA]` divergence** on `Qwen3-1.7B` & `DeepSeek-R1-Distill-Qwen-1.5B`.
   - Run zero-weight-change middle-block RYS sweep + Procrustes Loop-Bridge (`TTCA-M2` / `TTCA-M3` Stage 1) on M5 MLX (`0.00 CU`).
   - Prototype `</think>` Confidence Crystallization halting (`TTCA-M5`) directly on top of `loop_breaker.rs` / `critic.rs`.
2. **Wave 2 (Colab L4 / T4):**
   - Run 30-step `Q4_1` Null-Space STE Loop-Bridge training (`TTCA-M3` Stage 2) and verify `<32 KB` `.soma_cart` cross-model portability (`Qwen2.5-Coder-3B` & `Qwen3-1.7B`).
   - Benchmark **Fast Draft, Deep Verify** (`TTCA-M6`: `0.5B` → Looped `3B` + `16×` KIVI O(1)-KV).
3. **Wave 3 (Colab A100-80GB via `a100-forge/run_a100_forge.sh`):**
   - Wire `TTCA-M4` (**Verticalized CoT-Proxy**) into `a100-forge/forge_queue.py` Stage 2 alongside `Qwen3-4B-Thinking-2507` + `docs/trajectories/cot_proxy_sft.jsonl`.
   - Run a `27B` / `14B` Looped Teacher harvest to distill Think-Twice compressed trajectories straight into Soma's `<1.8 GB` laptop spines!
