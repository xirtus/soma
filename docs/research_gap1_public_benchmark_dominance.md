# Gap 1: Public Benchmark Dominance in `< 2 GB` (`HumanEval+`, `MBPP+`, `LiveCodeBench`, `SWE-bench-Lite`)

> **Target Architecture:** Project SOMA (`0.80 GB` `1.5B` $\rightarrow$ `1.55 GB` `3B` `Q4_1`, `~62 KB` `1.58-bit` ternary 16-skill Super-Cartridges, `360-JEPA-C` visible-token transport, `O(1)` KV cache, `ProcrustesLoopBridge`, `NativeRYSController`, `EpistemicSpecController`)
> **Execution Target:** Single NVIDIA Tesla T4 (`16 GB` VRAM, `~320 GB/s` memory bandwidth)
> **Objective:** Move beyond *parity* to **measurable superiority** over static `7B–32B` (and frontier non-reasoning) models on `HumanEval+`, `MBPP+`, `LiveCodeBench`, and `SWE-bench-Lite`.

---

## 1. Executive Summary: The `< 2 GB` Capacity-vs-Search Inversion

Conventional wisdom assumes parameter count dictates coding intelligence. On a single **16 GB Tesla T4**, that assumption inverts:

- A static `32B` model (even quantized to `Q4`) consumes `~18–20 GB`—it **cannot fit** on a T4 without aggressive CPU offloading, collapsing token throughput and leaving zero headroom for parallel search or sandboxes.
- Even a `7B–14B` model consumes `4.5–9.0 GB` just for weights plus `O(N)` KV cache growth during long-horizon agentic rollouts.
- **SOMA (`0.80 GB` `1.5B` / `1.55 GB` `3B` `Q4_1` + `O(1)` KV cache + `~62 KB` Super-Cartridges)** leaves **`~14 GB` of T4 VRAM completely free**.

In 2024–2026 AI research, **how a model searches, verifies, and reasons in latent space at test time dominates static parameter count**. By converting SOMA's `~14 GB` VRAM surplus into **parallel test-time tree search, compiler-in-the-loop verification, `360-JEPA-C` latent planning, and `< 20 ms` Super-Cartridge hot-swapping**, a `< 2 GB` SOMA node can out-compute and out-score `7B–32B` static models on public benchmarks.

### Baseline Gap to Close (`Pass@1` Reference Targets)

| Model | Footprint | `HumanEval+` | `MBPP+` | `LiveCodeBench` |
| :--- | :--- | :---: | :---: | :---: |
| `Qwen2.5-Coder-1.5B-Instruct` | `~0.80 GB` (`Q4_1`) | `66.5%` | `59.4%` | `6.8%` |
| `Qwen2.5-Coder-3B-Instruct` | `~1.55 GB` (`Q4_1`) | `80.5%` | `62.4%` | `14.2%` |
| `DeepSeek-V3` (reference) | `671B` MoE | `86.6%` | `73.0%` | — |
| `Qwen2.5-Coder-32B-Instruct` | `~18–20 GB` (`Q4`) / `64 GB` (`FP16`) | `87.2%` | `77.0%` | — |

Closing the `+6.7 pp` (`HumanEval+`), `+14.6 pp` (`MBPP+`), and `+20–30+ pp` (`LiveCodeBench` / `SWE-bench-Lite`) gaps requires **systemic test-time dominance**, not larger base weights.

---

## 2. State-of-the-Art Synthesis (2024–2026: arXiv, Stanford, MIT, CMU, Rice, Harvard, Bristol, Yale, Oxford, Cambridge, IEEE)

### 2.1 Test-Time Compute & Verifier-Based Scaling
1. **CMU Theoretical Scaling Law (*Scaling Test-Time Compute Without Verification or RL is Suboptimal*, `arXiv:2502.12118`, Feb 2025):** Proves mathematically and empirically that **Verifier-Based (VB)** test-time scaling (guiding search with outcome/execution verifiers) scales asymptotically better than Verifier-Free (VF) trace distillation.
2. **$S^*$ (*Test Time Scaling for Code Generation*, UC Berkeley / NovaSky-AI, `arXiv:2502.14382`, EMNLP 2025):** Combines parallel sampling with sequential iterative refinement, then resolves ties using **adaptively generated distinguishing inputs** executed in a sandbox rather than noisy LLM-as-judge scoring. A `3B` model equipped with $S^*$ outperforms `GPT-4o-mini` on `LiveCodeBench`, and `32B` reaches `85.7%–86.7%` (rivaling `o1-high`).
3. **Stanford `s1` (*Simple Test-Time Scaling*, Muennighoff et al., Jan 2025):** Demonstrates that **Budget Forcing** (programmatically interrupting premature `<EOS>` with `"Wait"` to force self-verification) unlocks massive reasoning gains from minimal (`1,000`-trace) curated data.
4. **Google `TTEL` (*Test-Time Scaling via Error Localization*, `arXiv:2607.21453`, Jul 2026):** Performs **token-level credit assignment** on failed trajectories by comparing conditional token probabilities under environment feedback against a null-context baseline, truncating only the faulty suffix and branching from the valid prefix—dramatically improving the `LiveCodeBench` accuracy-vs-token Pareto frontier.
5. **Stanford & Oxford `CodeMonkeys` (2025):** Scales both serial edits and parallel trajectories on `SWE-bench Verified` (`57.4%` single-system, `66.2%` ensemble) by jointly generating and executing test scripts alongside codebase patches.
6. **CMU / Princeton / FAIR (*Scaling Test-Time Compute for Agentic Coding*, `arXiv:2604.16529`, Apr 2026):** Solves long-horizon agentic scaling via **Recursive Tournament Voting (RTV)** for parallel rollouts and **Agentic PDR (Parallel-Distill-Refine)** for sequential refinement.

### 2.2 Tree Search, Planning & Compiler-in-the-Loop Decoding
1. **`PlanSearch` (Scale AI, `arXiv:2409.03733`, ICLR 2025):** Searches over **natural-language plans and observations** rather than raw code tokens, preventing premature syntactic mode collapse and maximizing solution diversity on `LiveCodeBench`.
2. **`CodeTree` (Salesforce Research, `arXiv:2411.04329`, NAACL 2025):** Agent-guided tree search separating strategy generation, code synthesis, and execution-driven debugging.
3. **`Agentless` (`arXiv:2407.01489`) & `SWE-Search` (UCSB/CMU/Moatless):** `Agentless` proves a clean 3-stage pipeline (*Localization $\rightarrow$ Repair $\rightarrow$ Validation*) outperforms bloated open-ended agents on `SWE-bench-Lite`; `SWE-Search` adds MCTS + multi-agent debate.
4. **`CodeChemist` (ICML 2026):** Training-free test-time scaling via multi-temperature hedged sampling and **cross-lingual I/O test oracles** (using a high-resource reference implementation to test a target implementation).
5. **MIT / Stanford / CMU Compiler-in-the-Loop MCTS:** Couples LLM priors with live compiler IR/AST feedback at line/block boundaries, turning open-loop text prediction into closed-loop verified synthesis.

### 2.3 Latent-Space Planning & JEPA Reasoning
1. **`LLM-JEPA` (Huang et al., Sep 2025 / rev. Apr 2026):** Applies Yann LeCun's Joint-Embedding Predictive Architecture directly inside LLM embedding space over paired multi-view data (e.g., natural language spec $\leftrightarrow$ code/SQL), beating pure next-token prediction and resisting overfitting.
2. **`StepJEPA` (Nov 2026) & `JEPA-Reasoner` (Dec 2025 / rev. Jan 2026):** Decouples internal deductive reasoning from surface token generation. `StepJEPA` predicts *step-level* latent states with anti-collapse regularization (`SIGReg`) and adaptive halting, yielding `~3.2×` speedups and out-of-distribution depth extrapolation on small models.
3. **`COCONUT` (2024), `iCLP` (2025), & `LP2` (*Latent Projection for Latent Planning*, 2026):** Feed continuous hidden states back as thoughts and project latent world-model trajectories onto low-uncertainty subspaces to plan before committing to discrete tokens.
4. **Emergence of Latent Planning (`Hanna & Ameisen`, Apr 2026):** Shows models plot future semantic/algorithmic concepts internally before emitting tokens—a capability small models lack *unless* explicitly scaffolded by a JEPA predictor.

### 2.4 Sub-2-Bit Ternary Compression, Speculative Decoding & `O(1)` KV Cache
1. **`BitNet b1.58` & `bitnet.cpp` (2024–2025):** Constrains weights to `{-1, 0, +1}`, replacing FP16 matrix multiplies with additions and slashing memory bandwidth bottlenecks on edge hardware.
2. **`BITCOS` (*Breaking the 1.58-bit Barrier for Ternary LLMs*, `arXiv`, Sep 2026):** Observes that SOTA ternary models naturally contain **up to `51.5%` zeros**, enabling presence-bitmap + compacted-sign-vector layouts that compress ternary weights well below `1.58` bits/param.
3. **`BitNest` (*Bit-Nested Speculative Decoding*, `arXiv:2610.02800`, Oct 2026):** Stores a progressive-precision dual-plane representation (low-precision draft plane + refinement plane) in one physical weight layout for both weights and KV cache, achieving **`95.2%` speculative acceptance** with zero separate draft-model RAM overhead.
4. **`SparseSpec`, `QuantSpec`, `SpeCache` (2025–2026):** Combine compressed/quantized draft KV memories with speculative verification so long-context reasoning does not OOM.

---

## 3. Why SOMA's `< 62 KB` Super-Cartridges + `360-JEPA-C` Can Achieve *Superiority*

Static `7B–32B` models are **monolithic generalists trapped in `O(N)` KV caches**. SOMA flips every architectural axis via three sci-fi-grade mechanisms:

1. ***Ender's Game* Ansible Compression (`360-JEPA-C` + `< 62 KB` 16-Skill Super-Cartridges):**
   In *Ender's Game*, the ansible transmits pure command intent instantaneously across light-years without shipping physical mass. SOMA's `< 62 KB` `1.58-bit` ternary 16-skill Super-Cartridge is `~230,000×` smaller than a `14B` FP16 model, yet encodes 16 orthogonalized, teacher-distilled operational bases (`ΔW = Σ c_i D_i`) inside the spine's `V_core` null-space. Paired with `360-JEPA-C` visible-token transport and `O(1)` KV cache, SOMA transmits *compressed algorithmic state* across long-horizon reasoning without paying the quadratic memory tax.
2. ***Dune* Mentat Compression (`NativeRYSController` + `ProcrustesLoopBridge`):**
   Mentats do not memorize every fact in the universe; they run recursive, disciplined mental computations over compact axioms. SOMA's middle-core recurrence (`[10..18)` via `NativeRYSController`) + `40.19 KB` `ProcrustesLoopBridge` lets a `1.55 GB` `3B` spine iterate internally—simulating the effective depth of a `6B–12B` network on demand—while keeping static RAM under `2 GB`.
3. ***The Culture* Mind Subroutines ("Infinite Fun Space" on a T4):**
   Iain M. Banks's Minds simulate millions of scenarios in hyper-fast abstract "Infinite Fun Space" before taking a single physical action. Because SOMA uses only `1.55 GB` + `O(1)` KV, **14 GB of T4 VRAM is pure simulation headroom**: SOMA can run parallel `360-JEPA-C` latent rollouts, hot-swap `< 62 KB` skills via `HyperbolicCartridgePager` (`~156 µs/swap`), and execute compiler/test-oracle MCTS trees before emitting its final answer.

---

## 4. Eight Concrete T4-Testable Moonshots

All 8 moonshots fit within a **single 16 GB Tesla T4** (`1.55 GB` `3B Q4_1` or `0.80 GB` `1.5B Q4_1` + `O(1)` KV + `< 62 KB` Super-Cartridges) and include preregistered, deterministic **`KEEP` gates**.

### `DOM-M1` — Ansible-Folded `S*` + `TTEL` Distinguishing-Input Tree Search
- **Target Benchmarks:** `HumanEval+`, `MBPP+`, `LiveCodeBench`
- **Mechanism:** Combine `S*` (`arXiv:2502.14382`) parallel-plus-sequential scaling with `TTEL` (`arXiv:2607.21453`) error localization. When a candidate fails a public or self-generated edge test, use **SOMA's `EpistemicSpecController` (`0.5B` vs `3B` token-level divergence)** + compiler traceback to pinpoint the exact failing line/token, truncate only the faulty suffix, and branch from the valid prefix. Resolve ties among passing candidates by synthesizing **adaptive distinguishing inputs** and executing them in a local sandbox.
- **T4 Setup & `KEEP` Gate:** `3B Q4_1` (`1.55 GB`) + `< 62 KB` `Python-Algo` Super-Cartridge on T4 (`K=8` parallel + `2` repair rounds). **`KEEP`:** Beat `Qwen2.5-Coder-32B-Instruct` (`87.2%` `HumanEval+`, `77.0%` `MBPP+`) and achieve `>= 30%` `Pass@1` on `LiveCodeBench` (`+15.8 pp` over stock `3B`) within `< 12 s/problem`.

### `DOM-M2` — `360-JEPA-C` "Infinite Fun Space" Latent `PlanSearch`
- **Target Benchmarks:** `LiveCodeBench`, `HumanEval+`
- **Mechanism:** Standard `PlanSearch` (`arXiv:2409.03733`) wastes tokens generating diverse natural-language plans. Instead, run `PlanSearch` **inside `360-JEPA-C` continuous latent space** (following `StepJEPA` / `LP2`): roll out `N=24` latent plan trajectories in parallel (`< 100 ms` total on T4), prune redundant modes using pairwise cosine similarity (enforcing algorithmic diversity), score the top-6 with a `< 15 MB` JEPA plan-validity energy head, and decode only the top-4 distinct latent plans into Python/Rust tokens.
- **T4 Setup & `KEEP` Gate:** `3B Q4_1` + `360-JEPA-C` on T4 vs. matched-wall-clock Best-of-8 token-space `PlanSearch`. **`KEEP`:** `>= +6.0 pp` `Pass@1` on `LiveCodeBench` (hard/medium split) AND `>= 1.8×` higher AST structural diversity among candidates at equal or lower wall-clock latency.

### `DOM-M3` — Compiler-in-the-Loop `BitNest` Self-Speculative Constrained Decoding
- **Target Benchmarks:** `HumanEval+`, `MBPP+`
- **Mechanism:** Adapt `BitNest` (`arXiv:2610.02800`) + SOMA's `0.5B/3B` speculative pair with an **incremental AST/type-oracle gate** (`ast.parse` / `py_compile` / `rustc --emit=metadata`). Whenever a speculative draft block closes a statement or function signature, the sandboxed checker validates syntax and variable/type bindings in `< 2 ms`; invalid blocks are immediately vetoed and re-drafted *before* wasting `3B` target verification FLOPs.
- **T4 Setup & `KEEP` Gate:** `3B Q4_1` + `0.5B` drafter on T4. **`KEEP`:** Zero syntax/indentation/undefined-name errors across all `HumanEval+` / `MBPP+` outputs, `>= 1.7×` decode speedup over unassisted `3B`, and `>= +4.0 pp` `Pass@1` on `MBPP+`.

### `DOM-M4` — *Culture* Mind Skill-Chord MCTS for `SWE-bench-Lite`
- **Target Benchmarks:** `SWE-bench-Lite` (300 tasks)
- **Mechanism:** Implement `Agentless`-style 3-stage (*Localization $\rightarrow$ Patch $\rightarrow$ Validation*) as an MCTS tree where **every tree node dynamically hot-swaps a specialized skill** from the `< 62 KB` 16-skill Super-Cartridge via `HyperbolicCartridgePager` (`~156 µs/swap`, `0.00` cumulative drift):
  1. *Fault-Locator* skill scores candidate files/functions;
  2. *Edge-Fuzzer* skill writes a reproduction test script (`CodeMonkeys` style);
  3. *Minimal-Diff-Surgeon* skill emits candidate patches;
  4. *Invariant-Auditor* skill checks regression risk.
  SOMA's `O(1)` KV cache ensures multi-file repo context and multi-turn test logs never OOM on T4.
- **T4 Setup & `KEEP` Gate:** `3B Q4_1` + 16-skill `SWE` Super-Cartridge on T4 (`<= 12 GB` peak VRAM). **`KEEP`:** Beat single-pass `7B` baselines (`>= 22%` resolved on `SWE-bench-Lite` subset) with `0` OOMs across 32k+ token repo trajectories.

### `DOM-M5` — Mentat `RYS` Middle-Core Recurrence × Epistemic `s1` Budget Forcing
- **Target Benchmarks:** `LiveCodeBench`, `HumanEval+`
- **Mechanism:** Fuse SOMA's `NativeRYSController` (`[10..18)` recurrent middle-core looping) + `40.19 KB` `ProcrustesLoopBridge` with `s1`-style Budget Forcing—but trigger extra recurrence loops **selectively** when `EpistemicSpecController` detects high logit/draft disagreement. Easy problems exit in 1 pass; hard algorithmic problems loop `2–4×` through `[10..18)` before emitting each critical line.
- **T4 Setup & `KEEP` Gate:** `3B Q4_1` + `ProcrustesLoopBridge` on T4. **`KEEP`:** `>= +8.0 pp` `Pass@1` on `LiveCodeBench` over non-recurrent `3B`, with `< 1.4×` average latency overhead across the full benchmark (proving adaptive compute allocation).

### `DOM-M6` — `CodeChemist` Self-Play Cross-Oracle Verification via Dual Super-Cartridge Chords
- **Target Benchmarks:** `HumanEval+`, `LiveCodeBench`
- **Mechanism:** Inspired by `CodeChemist` (ICML 2026), activate two orthogonal skills from the 16-skill Super-Cartridge simultaneously:
  - **Skill A (*Brute-Force / Spec Oracle*):** Writes a dead-simple, obviously correct `O(2^N)` or `O(N^2)` reference solver + randomized property-test generator.
  - **Skill B (*Optimal Algorithmist*):** Writes the `O(N log N)` / DP / bitmask candidate.
  Execute both on `100` small-`N` randomized inputs in `< 150 ms` on T4 CPU; any discrepancy triggers `TTEL` localization and repair on Skill B.
- **T4 Setup & `KEEP` Gate:** `3B Q4_1` + dual-skill Super-Cartridge on T4. **`KEEP`:** Catch `>= 75%` of edge-case bugs that pass sample I/O but fail `HumanEval+` / `LiveCodeBench` hidden tests, pushing `HumanEval+` past `88%` (`> Qwen2.5-Coder-32B`).

### `DOM-M7` — `BITCOS` Zero-Sparse Ternary Packing + Ephemeral `DoRA` Test-Time Training (`TTT`)
- **Target Benchmarks:** `MBPP+`, `LiveCodeBench`
- **Mechanism:** Exploit `BITCOS` (`arXiv`, Sep 2026)—which leverages the `~51.5%` zero-sparsity in `1.58-bit` ternary weights—to pack **32+ orthogonal skills** (instead of 16) into `< 62 KB` using presence bitmaps + compacted sign vectors. On any novel problem family, run a **5-step ephemeral `DoRA` Test-Time Training (`TTT`)** update (`< 2 s` on T4) on the problem's specification + self-generated unit tests before final sampling, then discard the ephemeral delta.
- **T4 Setup & `KEEP` Gate:** `1.5B` or `3B` `Q4_1` + `BITCOS` Super-Cartridge on T4. **`KEEP`:** `>= 2.0×` skill density per KB at `<= 0.1%` Core PPL drift, plus `>= +5.0 pp` `Pass@1` from 5-step `TTT` on unseen `LiveCodeBench` problem templates.

### `DOM-M8` — Recursive Tournament Voting (`RTV`) + `CoT-Proxy` Sleep Distillation Flywheel
- **Target Benchmarks:** `SWE-bench-Lite`, `LiveCodeBench`
- **Mechanism:** Run CMU's **Recursive Tournament Voting** (`arXiv:2604.16529`) across `16` batched `1.55 GB` rollouts on T4 (paired-comparison tournaments with execution traces). Log every winning trajectory's compressed `CoT-Proxy` reasoning + `ΔW` into `episodes.jsonl`, and consolidate them into the `< 62 KB` `1.58-bit` ternary Super-Cartridge during `soma-sleep` with `V_core` null-space protection.
- **T4 Setup & `KEEP` Gate:** 5-cycle `RTV -> soma-sleep` loop on T4 over held-out `LiveCodeBench` / `SWE-bench-Lite` splits. **`KEEP`:** Single-shot (`Pass@1`, *without* RTV) score of the post-sleep `3B` improves by `>= +7.0 pp` across 5 sleep cycles with `<= 0.0%` regression on `HumanEval+` (zero catastrophic forgetting).

---

## 5. Three Crazy, High-Risk Wild-Bet Ideas

These are deliberately high-variance, paradigm-breaking bets designed for T4 experimentation once the core moonshots are running.

### `WILD-1` — Holographic Negative-Cartridge Interference (Mid-Inference Bug Lobotomy)
- **Sci-Fi Analogy:** *Dune* Mentat selective memory erasure + immunological negative selection.
- **The Wild Bet:** When a candidate solution fails a compiler/test check, do **not** just prompt the model *"try again"* (which wastes `O(1)` KV/context capacity and often repeats the same attractor). Instead, compute a rank-1/rank-2 gradient/activation delta $\Delta W_{\text{fail}}$ from the failing trace in `< 50 ms` on T4, project it orthogonal to `V_core`, and **subtract it directly from the `3B` spine** (`W - α ΔW_fail_perp`) for the next MCTS rollout. You literally *lobotomize the specific bug attractor* out of the weights mid-problem, then restore `W` once solved.
- **Risk:** High risk of destabilizing adjacent syntax if $\alpha$ is miscalibrated; requires strict `V_core` projection and instantaneous rollback if Core PPL spikes.

### `WILD-2` — Ansible Zero-Token World-Model Execution (`360-JEPA` Learned Interpreter)
- **Sci-Fi Analogy:** *The Culture* Mind running hyper-fast mental simulations before touching matter.
- **The Wild Bet:** Train `360-JEPA-C` as a **differentiable neural interpreter** that predicts the *post-execution state embedding* (`[PASS | FAIL_ASSERT | TIMEOUT | TYPE_ERR]` + abstract state hash) directly from a candidate code block's latent representation—**without spawning Python or `rustc`**. SOMA can then evaluate `500+` MCTS branches per second in pure GPU latent space, invoking real sandboxes only on the top-3 surviving branches.
- **Risk:** Goodharting / world-model hallucination on subtle off-by-one bugs; requires periodic calibration against real execution oracles.

### `WILD-3` — Thermodynamic Stochastic-Resonance `1.58-bit` Bit-Flip Annealing
- **Sci-Fi Analogy:** Quantum/simulated annealing across parallel *Ender* ansible channels.
- **The Wild Bet:** Standard temperature sampling only perturbs final output logits—leaving the model trapped in the same early algorithmic commitment. Instead, run `16` parallel workers on T4 and inject **decaying `1/f` pink noise / stochastic bit-flips** into the `1.58-bit` ternary Super-Cartridge gating coefficients (`{-1, 0, +1}`) during the first `20%` of generation (`T_anneal: 1.0 -> 0.0`). This physically shakes the `3B` spine into genuinely orthogonal algorithmic basins (e.g., DP vs. greedy vs. graph-flow) before annealing back to deterministic `T = 0` for clean syntax emission.
- **Risk:** Too much early bit-flipping destroys coherence; finding the narrow Stochastic Resonance "sweet spot" on `1.58-bit` ternary gates is nontrivial.
