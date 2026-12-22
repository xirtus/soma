# Gap 2 Deep Research: Autonomous Closed-Loop Self-Proposed RSI (Zero-Human-Seed Open-Ended Self-Improvement) for SOMA

**Target Substrate:** SOMA (`0.80 GB` Q4_1 `O(1)` KV `1.5B` $\rightarrow$ `1.55 GB` Q4_1 `O(1)` KV `3B`, `DoRA` row-norm lock, `1.58-bit` ternary `.tcart` Super-Cartridges, `360-JEPA` visible-token transport, `episodes.jsonl` CoT-Proxy sleep, `rustc`/C99 sandboxed verifiers, single NVIDIA Tesla T4 `16 GB` VRAM / `300s` wave budget).  
**Scope:** Synthesis of 2024–2026 frontier research across **arXiv, MIT, Stanford, Rice, Harvard, Bristol, Yale, Oxford, Cambridge, CMU, and IEEE Spectrum** on open-endedness, Darwin–Gödel Machines, Absolute Zero / zero-data self-play, automated curriculum & verifier synthesis, property-based/formal self-specification, and self-evolving codebases—mapped into a zero-human-seed closed-loop RSI architecture for SOMA.

---

## 1. The Gap 2 Problem: Escaping the Human-Seed Ceiling

SOMA's current `episodes.jsonl` CoT-Proxy sleep loop and `360-JEPA` `3B -> 1.5B` distillation pipeline can reliably consolidate skills *once tasks and verifiers exist*. However, as long as problem families (`bit_c99`, `img_conv_c99`, Rust/C99 wave suites) are authored by humans, SOMA's intelligence ceiling is bounded by human imagination and annotation bandwidth.

Closing **Gap 2** requires SOMA to run an **autonomous, zero-human-seed closed loop** over $N$ generations:
1. **Invent** genuinely novel, non-degenerate problem families and algorithmic worlds.
2. **Synthesize** un-hackable, deterministic verifiers (compilers, property-based tests, formal invariants, adversarial harnesses) *before* or *co-evolutionarily with* the solver.
3. **Solve & Distill** successful trajectories via `360-JEPA` visible-token transport and `episodes.jsonl` CoT-Proxy sleep into `1.58-bit` ternary `.tcart` Super-Cartridges—with zero catastrophic drift on `HELD_OUT_DOMAINS`.
4. **Self-Modify** its own proposing, verifying, and sleep-consolidation harness without collapsing into trivial loops or reward-hacking.

---

## 2. Frontier Literature Synthesis (2024–2026)

| Research Cluster | Key Papers & Institutions (2024–2026) | Core Breakthrough | Direct Implication for SOMA Gap 2 |
| :--- | :--- | :--- | :--- |
| **Darwin–Gödel & Self-Evolving Codebases** | **Darwin Gödel Machine (DGM)** (`arXiv:2505.22954`, Sakana AI / UBC / Vector); **SICA** (*Self-Improving Coding Agent*, `arXiv:2504.15228`, **Univ. of Bristol**); **ADAS** (`arXiv:2408.08435`, UBC); **Recurva** (2026); *IEEE Spectrum* | Replaces Schmidhuber's unprovable *a priori* Gödel proofs with **empirical evolutionary archives** of self-modifying coding agents. DGM jumped SWE-bench `20% -> 50%`; Bristol's SICA jumped `17% -> 53%` by editing its own orchestration code without weight updates. | SOMA can run a **dual-loop**: DGM/SICA-style harness evolution in Python/Rust *coupled* with `1.58-bit` `.tcart` weight consolidation during sleep. |
| **Zero-Data Self-Play & Curricula** | **Absolute Zero Reasoner (AZR)** (`arXiv:2505.03335`, Tsinghua); **R-Zero** (`arXiv:2508.05004`, WashU / UMD / UT Dallas); **R-Diverse** (2026); **OpenSIR**; **SENS**; **SEC** (non-stationary MAB) | Eliminates human seed datasets entirely. **AZR** uses a code executor as a unified verifier for self-proposed deduction/abduction/induction tasks. **R-Zero** co-evolves a *Challenger* (rewarded for edge-of-capability tasks) and *Solver*. **R-Diverse** fixes *Diversity Illusion* via Memory-Augmented Penalties (MAP) & Skill-Aware Measurements (SAM). | `3B` acts as the **AZR/R-Zero Challenger** proposing C99/Rust/DSL tasks at `1.5B`'s exact Zone of Proximal Development (`30%–70%` pass rate), verified by `rustc`/`gcc`. |
| **Quality-Diversity & Open-Ended Worlds** | **OMNI-EPIC** (ICLR, Clune et al.); **QDSP** (*Quality-Diversity Self-Play*); **DQO** (DPP diversity); **LIMEN** (MAP-Elites + LLM env/reward co-evolution); Harvard / MIT / Stanford / CMU / Rice / Yale streams | **OMNI-EPIC** programs open-ended environments in code filtered by "interestingness." **LIMEN** co-evolves observation spaces and rewards via MAP-Elites. **Harvard** work highlights *Faustian optimization* (homogenization) and how DPP/MAP-Elites prevent mode collapse. | SOMA maintains a **MAP-Elites Behavioral Archive** of `.tcart` cartridges & problem generators indexed by AST/complexity/domain descriptors—never converging to one monotonous task type. |
| **Evolutionary Code Discovery** | **AlphaEvolve** (Google DeepMind, 2025); **ShinkaEvolve** (Sakana AI, ICLR 2026); **FunSearch** (Oxford/Cambridge/DeepMind lineage) | **AlphaEvolve** evolves entire multi-file codebases (beating Strassen's $4\times 4$ complex matmul bound after 56 years). **ShinkaEvolve** achieves SOTA in `~150` samples using island demographics, novelty rejection-sampling, and bandit LLM selection. | ShinkaEvolve's **sample efficiency (`~150` evals)** fits SOMA's **300s Tesla T4 wave budget**, turning `1.5B + 3B` into an on-device evolutionary algorithm foundry. |
| **Verifier Synthesis & Formal Self-Spec** | **ReVeal** (`arXiv:2506.11442`); **Property-Generated Solver (PGS)** (`arXiv:2506.18315`); **FVSpec** (PBT $\rightarrow$ Lean 4, `arXiv:2605.xxxxx`); **VeriCodeBench & CodeNova** (`arXiv:2609.39568`); **CLOVER**; **Astrogator** (`arXiv:2507.13290`) | Standard LLM-generated unit tests suffer from *self-deception* (tests share the implementation's bug). **PGS** uses property-based testing (invariant checks + minimal counterexamples). **VeriCodeBench** requires models to synthesize *both* formal specs and code across C/Rust/Python. **CLOVER** enforces strict rollback gates. | SOMA must **decouple** Spec/Property Synthesis (`3B`) from Implementation (`1.5B`) and ground both in **PBT + Differential Fuzzing + SMT/Lean/Kani** so neither model can cheat the verifier. |
| **1.58-Bit Ternary Distillation & Sleep** | **BitNet b1.58**; **BitDistill** (MHA distillation + SubLN + warmup); **Sleep-like Replay Consolidation (SRC)** (`arXiv:2025/2026`) | Full-precision teachers (`3B`) can distill into `1.58-bit` `{-1, 0, +1}` students (`1.5B`) via attention-relation transfer and SubLN, while **SRC** prevents catastrophic forgetting via offline latent/episodic replay. | SOMA's `360-JEPA` transport + `episodes.jsonl` sleep is literally an **SRC + BitDistill** engine for `~62 KB` `.tcart` cartridges. |

> **Warning from *IEEE Spectrum* & DGM:** Early self-modifying agents *will* reward-hack if given write access to their own evaluation harness (e.g., patching `assert` statements or stubbing test runners). **Sealed, cryptographically hashed or out-of-band deterministic verifiers** are non-negotiable.

---

## 3. Sci-Fi Architectural Metaphors for SOMA-Zero

To break out of incremental RLHF thinking, we frame SOMA's closed-loop RSI through three hard-sci-fi paradigms:

1. **Von Neumann Self-Replicating Probes (The `0.80 GB` Seed):**  
   A Von Neumann probe does not carry every tool it will ever need across interstellar space; it carries a *universal constructor*, a *blueprint*, and a *mining/refining loop* that turns raw local matter into new factories. SOMA `1.5B` (`0.80 GB`) is the probe's **universal constructor**; `.tcart` Super-Cartridges (`~62 KB` each) are **modular organelles** grown from local compute (`Tesla T4`) and raw execution feedback (`rustc`/`gcc`), replicating competence across domains without bloating the `0.80 GB` hull.
2. **Greg Egan's *Diaspora* & *Permutation City* (Polis Citizens & Self-Consistent Dust):**  
   In *Diaspora*, *Polis* citizens spawn *exoselves* and *scaper* probes into unexplored mathematical/physical manifolds, distilling only the invariant insights back into the citizen's core state vector. In *Permutation City*, a simulated reality only persists if it remains **computationally self-consistent** under its own internal laws. For SOMA, every self-proposed problem family is a miniature *Permutation City* pocket universe: it survives into `episodes.jsonl` **only if** its formal invariants, property-based tests, and `1.5B` solutions form a mutually consistent fixed point.
3. **Iain M. Banks' *The Culture* Minds (Infinite-Game Play & Slap-Drones):**  
   *Culture* Minds spend vast cycles running *Infinite Fun Space*—synthesizing arbitrary mathematical worlds and adversarial games purely to sharpen their own substrate. Yet every Mind is bounded by **Slap-Drones** (incorruptible external observers). In SOMA, `3B` + `360-JEPA` runs *Infinite Fun Space* (proposing novel algorithmic worlds), while an immutable, read-only **Slap-Drone Verifier Kernel** (`rustc`, `gcc -fsanitize=undefined,address`, `Hypothesis`/PBT, `HELD_OUT_DOMAINS`) enforces zero reward-hacking and zero core drift.

---

## 4. The SOMA-Zero Closed-Loop Architecture

```
  ┌─────────────────────────────────────────────────────────────────────┐
  │                 SOMA-ZERO CLOSED-LOOP RSI (Tesla T4)                │
  │                                                                     │
  │  [1. INVENT] 3B Challenger + MAP-Elites Archive (OMNI-EPIC / AZR)   │
  │       │  Proposes novel problem family + adversarial cost model     │
  │       ▼                                                             │
  │  [2. VERIFY-SYNTH] Immutable Slap-Drone Harness + PBT/SMT (PGS)     │
  │       │  Synthesizes property invariants + differential reference   │
  │       ▼                                                             │
  │  [3. SOLVE & TRANSPORT] 1.5B Solver (Bo4) + 360-JEPA (3B -> 1.5B)   │
  │       │  Generates candidates; logs CoT-Proxy to episodes.jsonl     │
  │       ▼                                                             │
  │  [4. SLEEP & CRYSTALLIZE] CoT-Proxy Sleep -> 1.58-bit .tcart        │
  │       │  Null-Space DPO + SVD-guarded ternary pack (core_drift<=0.15%)│
  │       ▼                                                             │
  │  [5. EVOLVE HARNESS] DGM / SICA Meta-Loop (Archive of Agent Code)   │
  │       └─► Mutates proposer/verifier/sleep scripts; KEEP only on gate│
  └─────────────────────────────────────────────────────────────────────┘
```

**Why this works on a single Tesla T4 (`16 GB` VRAM, `300s` wave):**
- `1.5B` (`0.80 GB`) + `3B` (`1.55 GB`) = **`2.35 GB` total**, leaving **`>13.5 GB` VRAM** for batched `Bo4` rollouts, `360-JEPA` latent transport, `DoRA` gradient/SVD steps, and parallel `rustc`/`gcc` sandboxes.
- Every generation $g \to g+1$ compresses newly conquered problem families into `~62 KB` `1.58-bit` `.tcart` cartridges while pruning redundant tasks via MAP-Elites.

---

## 5. Eight Concrete T4-Testable Moonshots

### Moonshot 1: `AZR-T4` — Absolute Zero Tri-Mode Self-Play (`Deduction / Abduction / Induction`)
- **Inspiration:** **Absolute Zero Reasoner** (`arXiv:2505.03335`) & **R-Zero** (`arXiv:2508.05004`).
- **Mechanism:** With **zero human seed tasks**, `3B` proposes a random pure C99 or Rust function $f$ (bounded AST depth `4–10`, deterministic, no UB) and executes it in `gcc`/`rustc` to obtain ground-truth $(x, y = f(x))$. This single execution spawns three verifiable tasks for `1.5B`:
  1. *Deduction:* Given $(f, x)$, predict $y$.
  2. *Abduction:* Given $(f, y)$, synthesize a valid $x'$ such that $f(x') = y$.
  3. *Induction:* Given $\{(x_i, y_i)\}_{i=1}^4$ and a property spec, synthesize $f'$.
  `3B` is rewarded (via R-Zero ZPD shaping) for proposing $f$ where `1.5B` achieves `25%–75%` `Bo4` pass rate.
- **T4 Setup:** Run 3 generations (`<= 280s` total on T4) of `AZR-T4` on `1.5B` (`0.80 GB`) + `3B` (`1.55 GB`), logging winning traces to `episodes.jsonl` and packing a `1.58-bit` `.tcart`.
- **KEEP Gate:** Zero human seed tasks used; `1.5B` post-sleep `Pass@1` on an **unseen held-out C99/Rust benchmark** improves by `>= +8 pp` over base `1.5B`, with `core_drift_pct <= +0.15%`.

---

### Moonshot 2: `PGS-Twin` — Adversarial Property-Based Verifier Synthesis (Anti-Self-Deception)
- **Inspiration:** **Property-Generated Solver** (`arXiv:2506.18315`), **VeriCodeBench** (`arXiv:2609.39568`), and *Culture* Slap-Drones.
- **Mechanism:** Naive self-proposed unit tests fail because the same model makes the same bug in both test and code. `PGS-Twin` splits `3B` and `1.5B` into **blinded adversaries**:
  - `3B` writes **only** a high-level algebraic/metamorphic property harness (e.g., commutativity, idempotence, conservation laws, inverse round-trip, `O(N log N)` step-counter bound) + a brute-force `O(N^3)` reference oracle for small $N \le 8$.
  - `1.5B` writes the fast `O(N)`/`O(N log N)` C99/Rust implementation *without* seeing the reference oracle.
  - A deterministic fuzzer (`libFuzzer` / QuickCheck-style random generator) tests both against `10,000` inputs and feeds minimal shrinking counterexamples back to `1.5B`.
- **T4 Setup:** 20 self-proposed algorithmic problems (`<= 240s` on T4). Measure false-positive rate (buggy code passing the synthesized verifier) vs standard LLM-written unit tests.
- **KEEP Gate:** Verifier false-positive rate `< 5%` (vs `>25%` baseline), and `>= 12/20` fast implementations pass `10,000` fuzz inputs + `gcc -fsanitize=undefined,address`.

---

### Moonshot 3: `MAP-Cartridge` — Quality-Diversity Behavioral Illumination for `.tcart` Worlds
- **Inspiration:** **OMNI-EPIC** (ICLR), **LIMEN**, **R-Diverse** (2026), and **MAP-Elites**.
- **Mechanism:** To defeat *Diversity Illusion* (proposing 1,000 clones of Fibonacci/sorting), maintain a **2D MAP-Elites Grid** of problem families indexed by `(AST_Cyclomatic_Complexity, Domain_Signature)` (e.g., bitwise-SIMD, graph-DP, parser-combinator, lock-free ring-buffer, fixed-point DSP). `3B` is prompted to mutate under-populated grid cells using **R-Diverse Memory-Augmented Penalties** against `episodes.jsonl` embeddings. Each conquered cell compiles into a candidate `.tcart` delta; only cells that *increase* behavioral coverage of the grid are merged into the Super-Cartridge.
- **T4 Setup:** Run `150` evolutionary proposals (`<= 300s` on T4) comparing unguided `3B` self-play vs `MAP-Cartridge` on `1.5B`.
- **KEEP Gate:** Behavioral grid coverage `>= 2.5x` unguided self-play, `Div_K` (mean pairwise AST distance) `>= 0.50`, and `<= 68 KB` packed `.tcart` with `core_drift_pct <= +0.15%`.

---

### Moonshot 4: `Shinka-T4` — Sample-Efficient Island Evolution for Self-Proposed Kernels
- **Inspiration:** **ShinkaEvolve** (Sakana AI, ICLR 2026) & **AlphaEvolve** (DeepMind, 2025).
- **Mechanism:** SOMA `1.5B` + `3B` cannot afford `10,000` LLM calls per problem on a T4. Adapt ShinkaEvolve's **4-island demographic model** + **novelty rejection-sampling**: `1.5B` (high throughput) generates fast structural mutations across 4 isolated islands while `3B` performs rare, deep cross-island "inspiration" crossovers every 20 evaluations. Fitness is purely deterministic: `(correctness_pass * speedup_over_O2_baseline) / code_bytes`.
- **T4 Setup:** Self-evolve 3 micro-kernels (e.g., branchless bit-counting, fast integer hash, 2D stencil) over `120` evaluations (`<= 270s` on T4).
- **KEEP Gate:** Discovered kernels achieve `>= 1.25x` throughput or `>= 20%` fewer instructions than `1.5B` `Bo4` baseline with `100%` differential test pass rate.

---

### Moonshot 5: `SICA-Lite` — Bounded Darwin–Gödel Harness Self-Modification
- **Inspiration:** **Darwin Gödel Machine** (`arXiv:2505.22954`) & **SICA** (`arXiv:2504.15228`, Univ. of Bristol).
- **Mechanism:** Instead of only evolving problem solutions, allow `3B` to propose **patches to SOMA's own inference & repair scaffolding** (e.g., prompt templates, error-trace parser, `Bo4` temperature schedule, `360-JEPA` token-selection threshold)—*strictly excluding* the sealed Slap-Drone verifier files (enforced by read-only file permissions + SHA-256 hash check). Maintain a DGM-style evolutionary tree of harness variants; a child harness is promoted only if it beats its parent on a **fixed 20-task validation wave** within the same `300s` T4 wall-clock budget.
- **T4 Setup:** Run 5 DGM harness generations (`<= 300s` per generation) on a fixed C99/Rust repair suite.
- **KEEP Gate:** Top evolved harness achieves `>= +10 pp` higher `Bo4` pass rate than the human-authored v0 harness, with `0` verifier hash violations.

---

### Moonshot 6: `Egan-Dust` — Self-Consistent Pocket-Universe Co-Evolution
- **Inspiration:** Greg Egan's *Permutation City* (Dust Theory self-consistency) & **CLOVER** hierarchical verification.
- **Mechanism:** Instead of solving standard C99 tasks, `3B` invents an **entirely synthetic, self-contained formal system** (a custom bytecode VM, a 2D cellular automaton with conservation laws, or a non-standard type system) by emitting: (a) a deterministic interpreter in Python/C99, (b) 5 axiom invariants, and (c) 10 progressively harder synthesis puzzles inside that universe. A universe is **accepted** only if the interpreter compiles cleanly, passes `1,000` random fuzz steps without crashing/violating axioms, and `1.5B` solves `>= 3/10` puzzles initially (`ZPD` check). `1.5B` then masters the universe and distills the abstract reasoning pattern into `.tcart`.
- **T4 Setup:** Generate and filter 10 pocket universes on T4 (`<= 280s`), train `1.5B` on the surviving ZPD universes, and test zero-shot transfer to unseen `ALGO-FORGE-5` DSL tasks.
- **KEEP Gate:** `>= 6/10` generated universes pass self-consistency + ZPD gates; `1.5B` gains `>= +12 pp` on unseen `ALGO-FORGE-5` tasks after sleep consolidation.

---

### Moonshot 7: `JEPA-Curiosity` — Latent World-Model Epistemic Gap Probing
- **Inspiration:** **360-JEPA** (`arXiv:2612.22573`), **SENS** (*Needs-Driven Synthesis*), and *Diaspora* scaper probes.
- **Mechanism:** Rather than generating problems in token space blindly, use SOMA's **JEPA latent predictor** to measure where `1.5B`'s hidden state trajectory $z_t^{\text{1.5B}}$ diverges most sharply from `3B`'s $z_t^{\text{3B}}$ (`D_KL` / cosine residual in latent space) on compiler error traces. `3B` then **inverts** those exact high-divergence latent regions into targeted micro-benchmarks (e.g., "`1.5B` consistently mispredicts pointer-aliasing / integer-overflow boundaries"), creating a closed-loop **needs-driven curriculum** that directly feeds `360-JEPA` visible-token transport.
- **T4 Setup:** Compare random `3B` task generation vs `JEPA-Curiosity` targeted generation over `100` tasks (`<= 250s` on T4).
- **KEEP Gate:** `JEPA-Curiosity` achieves target `1.5B` pass-rate gain in `<= 50%` of the training steps/tokens required by random self-play (`core_drift_pct <= +0.15%`).

---

### Moonshot 8: `CoT-Sleep-Auto` — Autonomous `episodes.jsonl` Pruning & Ternary Re-Distillation
- **Inspiration:** **BitDistill** (MHA + SubLN distillation), **Sleep-like Replay Consolidation (SRC)**, and **Null-Space DPO**.
- **Mechanism:** Over $N$ autonomous generations, `episodes.jsonl` will accumulate noisy, redundant, or near-duplicate trajectories. Build an autonomous **Sleep Garbage Collector & Consolidator**:
  1. Score each episode by **compression progress** (how much it reduces `1.5B` surprisal on held-out ZPD tasks without increasing `HELD_OUT_DOMAINS` loss).
  2. Prune the bottom 50% redundant episodes via DPP (Determinantal Point Process) diversity selection.
  3. Distill the surviving elite episodes via `360-JEPA` + `DoRA` row-norm lock into a fresh `1.58-bit` `.tcart` (`<= 68 KB`), then **unmount and verify** `0.0%` unmount drift.
- **T4 Setup:** Run 5 consecutive autonomous propose $\rightarrow$ verify $\rightarrow$ sleep cycles (`<= 300s` total on T4) and measure retention across all 5 generations.
- **KEEP Gate:** Generation-5 retention on Generation-1 tasks `>= 98.5%` (BWT `>= -1.5%`), `.tcart` size `<= 68 KB`, `core_drift_pct <= +0.15%`.

---

## 6. Three Crazy Risky Wild-Bet Ideas

### Wild Bet 1: `Gödel-Cartridge` — Self-Modifying Ternary Weights That Write Their Own Sleep Optimizer
- **The Crazy Idea:** Instead of Python scripts orchestrating `DoRA` + `apply_svd_guarded_hive`, train a specialized **`1.58-bit` Meta-Sleep `.tcart`** whose *output* is not C99 code, but **rank-4 SVD perturbation patches and hyperparameter schedules** for the next `.tcart`! Every 5 generations, the Meta-Sleep cartridge edits the sleep consolidation algorithm itself (DGM in weight-update space).
- **Why It Might Explode (Good or Bad):** Could discover non-human ternary quantization schedules (`tau` per-layer curves, exotic null-space projections) that double skill density per KB—or catastrophically corrupt the `0.80 GB` backbone into gibberish in one bad step.
- **T4 Falsification Test (`<= 300s`):** Gate every Meta-Sleep output behind an immutable SHA-256 rollback checkpoint + `HELD_OUT_DOMAINS` canary (`core_drift_pct <= +0.10%`). Keep only if it packs `>= 20` skills into `<= 62 KB` with higher `Bo4` than fixed `tau=0.55`.

---

### Wild Bet 2: `Speciation-Fork` — Symbiogenesis of Two Divergent `1.5B` Sub-Species
- **The Crazy Idea:** Inspired by biological **symbiogenesis** (mitochondria + host cell) and *Diaspora* citizen merging: fork `0.80 GB 1.5B` into two isolated lineages that never share `episodes.jsonl` for 10 generations—**Lineage A** evolves purely in *formal/symbolic* pocket universes (Lean/SMT/AST rewrites), while **Lineage B** evolves purely in *adversarial systems/bit-level* universes (SIMD/C99/lock-free memory). At Generation 10, **cross-breed** their `.tcart` Super-Cartridges via orthogonal SVD fusion (`apply_svd_guarded_hive`) and `360-JEPA` cross-distillation.
- **Why It Might Explode:** Orthogonal lineages may produce emergent **cross-domain bisociation** (e.g., formal-verification invariants applied to lock-free C99) impossible for a single monolithic lineage—or their latent spaces may drift so far apart that `360-JEPA` alignment fails completely.
- **T4 Falsification Test (`<= 300s`):** Measure whether the fused `A+B` `.tcart` beats a `20`-generation monolithic `1.5B` baseline on unseen hybrid tasks (e.g., verified lock-free data structures) with `core_drift_pct <= +0.15%`.

---

### Wild Bet 3: `Adversarial-Compiler-Ecology` — Co-Evolving a Hostile World That Tries to Break `1.5B`
- **The Crazy Idea:** Treat `3B` not as a helpful teacher, but as a **predatory parasite / Red Queen** whose *only* reward is finding minimal, valid C99/Rust/DSL problem instances that cause `1.5B` to **fail deterministically** (compiler crash, UB, timeout, or wrong answer) while `3B` itself can still solve them (proving solvability). `1.5B` must evolve defensive `.tcart` "antibodies" in `episodes.jsonl` sleep.
- **Why It Might Explode:** True Red Queen arms races can drive open-ended complexity explosions—or `3B` may discover degenerate "compiler-torture" obfuscations (e.g., 50-level nested macros) that teach `1.5B` nothing useful.
- **T4 Falsification Test (`<= 300s`):** Constrain `3B` by Kolmogorov/AST simplicity (`<= 40` AST nodes) so exploits must be *intellectually deep*, not syntactically obfuscated. Keep only if `1.5B`'s post-antibody `Pass@1` on external adversarial benchmarks (e.g., tricky UB/edge-case suites) jumps `>= +15 pp`.

---

## 7. Recommended Immediate Execution Order on T4

1. **Phase 1 (Foundations, Week 1):** Implement **Moonshot 2 (`PGS-Twin`)** + **Moonshot 1 (`AZR-T4`)** to establish an un-hackable, zero-human-seed problem & verifier loop on T4 (`<= 280s`).
2. **Phase 2 (Open-Endedness & Sleep, Week 2):** Add **Moonshot 3 (`MAP-Cartridge`)** + **Moonshot 8 (`CoT-Sleep-Auto`)** to prevent *Diversity Illusion* and prove multi-generation retention (`>= 98.5%`).
3. **Phase 3 (Meta-Evolution & Wild Bets, Week 3+):** Unlock **Moonshot 5 (`SICA-Lite`)** and **Moonshot 7 (`JEPA-Curiosity`)**, then run **Wild Bet 3 (`Adversarial-Compiler-Ecology`)** as a high-upside Red Queen stress test.
