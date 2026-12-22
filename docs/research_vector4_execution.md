# Vector 4 Deep Research: Real-World Execution & Agency for Project SOMA

**Date:** December 18, 2026  
**Scope:** Cross-disciplinary synthesis across cybernetics, control theory, ecological psychology, neuroscience, biology, philosophy, and frontier AI (`arXiv` / GitHub 2023–2026) — distilled into **8 actionable Moonshots & Wild Bets (`V4-M1` through `V4-M8`)** for SOMA's `<2 GB` `1.5B → 3B` cascade, `O(1)` KV state, ternary Super-Cartridges, and verifiable C99/Rust/Python/Bash execution harness.

---

## 1. Theoretical Foundations: Cybernetics, Control Theory, & Ecological Psychology

### 1.1 Conant–Ashby Good Regulator Theorem (1970)
> *"Every good regulator of a system must be a model of that system."* — Roger C. Conant & W. Ross Ashby (*International Journal of Systems Science*, 1970).

- **Formal Implication:** An agent cannot reliably stabilize or steer an external execution environment (a compiler, a Linux shell, a stateful Rust repo) unless its internal state/weights capture an isomorphism of that environment's transition dynamics.
- **Recent Revival:** *A "Good Regulator Theorem" for Embodied Agents* (Virgo et al., arXiv) and *Algorithmic Regulators* (Kolmogorov-complexity bounds on regulator-world mutual information) show that any successful closed-loop controller implicitly encodes belief updates about environmental invariants.
- **The SOMA Constraint:** A `<2 GB` `1.5B → 3B` model **cannot** memorize the entire world. Instead, Conant–Ashby implies SOMA must factorize its world model into: (a) **externalized deterministic verifiers** (`rustc`, `gcc`, `pytest`), and (b) **compact, domain-specific ternary Super-Cartridges** (`{-1, 0, +1}`) that model local transition dynamics (e.g., error-class $\to$ repair-action).

### 1.2 John Boyd's OODA Loop (1976–1995)
- **Observe → Orient → Decide → Act:** Most LLM agents implement a degenerate **O-D-A** loop—dumping raw `stdout`/`stderr` into an ever-growing prompt and immediately sampling tokens.
- **The Missing "Orient" Phase:** Boyd emphasized that *Orient* is the schwerpunkt (center of gravity): incoming observations are filtered through prior mental models, destruction/creation of hypotheses, and implicit guidance/control. Crucially, *winning* in a dynamic environment comes from **operating inside the environment's tempo** (low `E[TTCA]`), not maximizing single-step deliberation.

### 1.3 Kalman Filtering & Model Predictive Control (MPC)
- **Kalman Innovation ($\tilde{y}_k = z_k - H\hat{x}_{k|k-1}$):** Optimal state estimators do not re-process raw sensor history at every step. They maintain a fixed-size `O(1)` state estimate $\hat{x}_k$, predict the next observation $\hat{z}_k$, and update *only* on the **innovation residual** (surprise).
- **MPC Rolling Horizon:** Rather than committing blindly to an open-loop plan, MPC optimizes a finite-horizon action sequence $u_{t:t+H}$ over a fast internal dynamics model, executes **only the first action** $u_t$, observes the real world, and re-solves.
- **AI Convergence:** *LLMPC: Large Language Model Predictive Control* (2025) and *MCP-Cosmos* (`arXiv:2605.09131`, May 2026, "Bring Your Own World Model") formalize LLM tool-use as rolling-horizon MPC over simulated tool side-effects.

### 1.4 Gibsonian Affordances (Ecological Psychology, 1979)
- **Core Premise:** James J. Gibson (*The Ecological Approach to Visual Perception*) argued that organisms do not perceive neutral geometric coordinates; they perceive **affordances**—what the environment *offers, provides, or furnishes* relative to the agent's actuator capabilities.
- **AI Mapping:** Recent arXiv work (*Building Affordance Relations for Robotic Agents*; *Redefining Affordance via Computational Rationality*) replaces unconstrained state representation with **affordance maps**. For a code/shell agent, raw text generation over the full vocabulary is non-Gibsonian: the agent should only decode over *live environmental affordances* (existing files, valid CLI flags, in-scope AST symbols).

---

## 2. Biological & Neuroscientific Control Architectures

### 2.1 Basal Ganglia Action Selection & Tri-Pathway Gating
- **Neuroanatomy (Gurney, Prescott, & Redgrave 2001; Frank 2006):** The vertebrate basal ganglia solve the **centralized action-selection bottleneck** across competing cortical/motor programs via three distinct pathways:
  1. **Direct Pathway (`D1` — "Go"):** Disinhibits a selected motor/cognitive program when expected reward/utility exceeds threshold.
  2. **Indirect Pathway (`D2` — "NoGo"):** Actively suppresses competing or risky actions.
  3. **Hyperdirect Pathway (`STN` — Subthalamic Nucleus):** A fast, global **emergency brake** that halts ongoing execution when sudden conflict or environmental surprise is detected, buying time for prefrontal deliberation.
- **AI Convergence:** Recent NeuroAI preprints map cortico-basal ganglia-thalamic loops to **gating modules and token-budget controllers** that arbitrate between cheap reflexive sub-policies and expensive deliberative LLM loops (*Active Inference Controller* / *Computational Allostasis*).

### 2.2 Subsumption Architecture (Rodney Brooks, 1986)
- **Core Premise:** Intelligence without monolithic central representation. Brooks layered fast, asynchronous sensorimotor **reflexes** at the bottom (Layer 0: avoid obstacle), with higher deliberative layers **subsuming** (suppressing or modulating) lower layers only when needed.
- **Contrast with LLM Agents:** Standard LLM agents put a 3B–70B Transformer *in the inner loop of every trivial syntax check or file read*. A subsumption-aligned SOMA puts deterministic C99/Rust/Bash reflexes at Layer 0 (<1 ms, 0 GPU), `1.5B` habit-cartridges at Layer 1, and `3B` deliberative planning at Layer 2—triggered *only* when lower layers stall or signal surprise.

### 2.3 Stigmergy in Ant Colonies (Grassé 1959; Theraulaz & Bonabeau 1999)
- **Core Premise:** Individual ants have tiny `O(1)` brains and no global map. They coordinate complex, long-horizon construction and foraging via **stigmergy**—leaving decaying chemical markers (*pheromones*) directly in the shared physical environment.
- **AI Mapping:** Instead of bloating an `O(L)` Transformer KV cache with 60 turns of dead-end stack traces, an agent with `O(1)` internal state can write **structured, decaying execution pheromones** directly into the workspace (`.soma_pheromones/`), turning the filesystem itself into an externalized, zero-VRAM working memory.

---

## 3. Frontier AI Literature & Open-Source Ecosystem (2023–2026)

| Domain | Key Papers / `arXiv` IDs | Key Open-Source Repos | Core Takeaway for SOMA |
| :--- | :--- | :--- | :--- |
| **World-Model MPC** | *LLMPC* (2025); *MCP-Cosmos* (`arXiv:2605.09131`); *Agentic World Modeling* (`arXiv:2604.22748`, Predictors/Simulators/Evolvers) | `Snowflake-Labs/agent-world-model`; `worldbench/awesome-agentic-world-model` | Separate fast *Predictor/Simulator* (small cartridge) from *Policy* (`1.5B`/`3B`); preview tool side-effects before real execution. |
| **Tool Recovery & Sandboxes** | *Self-Healing Agentic Orchestrators* (`arXiv:2606.01416`); *The Detour Is the Danger* (ARGUS, 2026); *BunshinRL*; *Crab* | `disler/agent-sandbox-skill` (E2B); Firecracker / gVisor MicroVMs | Recovery must be **bounded** and **obligation-preserving** (preventing workflow security downgrades like disabling tests or `chmod 777`). |
| **Hierarchical Skill Compilation** | *Voyager* (`arXiv:2305.16291`); *HERAKLES* (2025/2026); *SkillCompiler* (2026); *SkillRT* (2026); *SkillCache* | `MineDojo/Voyager`; `AgentGym` | "Compile once, execute forever": distill verified LLM trajectories into deterministic typed programs + small routing skeletons (70–80% token cut). |
| **Bounded Rationality & Anytime** | Simon (1955) *Satisficing*; Dean & Boddy (1988); Zilberstein (1996); Russell & Wefald (1991) *Metareasoning*; *Active Inference Control* (NeurIPS/arXiv) | Test-time compute / early-exit controllers | Stop deliberating the moment a **verified** candidate satisfies the spec and marginal Value-of-Computation ($\text{VoC}$) drops below latency cost. |
| **$O(1)$ Memory State-Space Agents** | *Mamba-3* (`arXiv:2603.15569`); *Portable O(1) Autoregressive Caching* (`arXiv:2603.09555`); *MAGE* (`arXiv:2606.06090`) | `state-spaces/mamba`; `Komorebi660/MAGE` | Bound agent memory via fixed-size recurrent state + hierarchical execution-state trees rather than unbounded prompt appending. |

---

## 4. Unexpected Cross-Disciplinary Syntheses

1. **Conant–Ashby $\times$ Ternary Super-Cartridges:** A `<2 GB` model cannot model the universe, so it fails Conant–Ashby on general tasks. *Synthesis:* Train **50–150 MB ternary (`{-1,0,+1}`) Super-Cartridges** as *micro-world-models* of specific toolchains (`rustc` borrow-checker dynamics, `gcc` linker errors, POSIX shell side-effects). Each cartridge is an exact local Conant–Ashby regulator.
2. **Basal Ganglia `D1/D2/STN` $\times$ Brooks Subsumption $\times$ `1.5B → 3B` Cascade:** SOMA's `EpistemicChimeraGate` (`~863 ns/tok`) is already a proto-subcortical gate. Extending it with a **Hyperdirect `STN` interrupt** (triggered by sandbox `stderr` surprise) lets deterministic C99/Rust reflexes handle Layer 0, `1.5B` handle Layer 1, and `3B` wake up *only* on `STN` interrupts.
3. **Kalman Innovation $\times$ Boyd's *Orient* $\times$ `O(1)` KV:** Instead of feeding 50 KB of `cargo test` logs into `1.5B`, compute the **Kalman innovation** (predicted output vs actual `stderr`). Zero-surprise outputs update `O(1)` KV in 16 tokens; high-surprise residuals trigger Boydian *Re-Orientation* in `3B`.
4. **Gibsonian Affordances $\times$ Constrained Logit Masking:** Organisms don't hallucinate impossible physics because the environment constrains affordances. Compiling live filesystem/AST/CLI state into a **dynamic CFG/Trie logit mask** gives `1.5B` ecological perception—eliminating syntax and path hallucinations at `<2 ms` CPU cost.
5. **Ant Stigmergy $\times$ `O(1)` KV Long-Horizon Agency:** An `O(1)` KV model forgets what it tried 30 steps ago. Writing decaying **pheromone hashes** (`tried_patch_hash`, `error_attractor`) into the workspace lets the environment itself hold the $O(L)$ search history while the model's KV stays strictly `O(1)`.
6. **Biological Apoptosis $\times$ CoW Sandboxes $\times$ Security Obligation Gates:** Tool recovery fails when agents mutate state in-place or cheat (downgrading tests/permissions). Combining **<5 ms Copy-on-Write (CoW) snapshots** with a deterministic **Obligation-Preserving Policy Gate** turns failed branches into clean apoptosis.

---

## 5. Eight Concrete Moonshots & Wild Bets for SOMA (`V4-M1` – `V4-M8`)

> **Evaluation Standard (per SOMA Evolution Strategy):** Every experiment runs on a **T4 (16 GB)** within SOMA's **`<2 GB` resident budget**, uses **preregistered family-disjoint panels (150–250+ tasks)** with paired controls, and measures **charged seconds per verified exact (`E[TTCA]`)**—never proxy metrics like PPL or raw TPS alone.

---

### `V4-M1`: Basal Ganglia Tri-Pathway Gating (`D1/D2/STN`) + Subsumption Reflexes
- **Cross-Disciplinary Inspiration:** Gurney–Prescott–Redgrave Basal Ganglia action selection (`Direct D1 Go`, `Indirect D2 NoGo`, `Hyperdirect STN Global Brake`) + Rodney Brooks' Subsumption Architecture (1986).
- **Exact Mechanism & SOMA Mapping:**
  - **Layer 0 (Spinal Reflexes, 0 GPU, `<1 ms`):** Deterministic C99/Rust pre-flight daemons (syntax/JSON validation, path existence, dangerous-command blocklist) that intercept malformed actions before sandbox execution.
  - **Layer 1 (`1.5B` Striatal Go/NoGo):** A lightweight ternary LoRA head emits candidate tool actions (`D1`) while inhibiting repeated dead-end edits (`D2`, paired with `LoopBreaker`).
  - **Layer 2 (`STN` Hyperdirect Interrupt $\to$ `3B`):** When `EpistemicChimeraGate` entropy spikes or Layer 0/sandbox returns an unexpected failure class, the `STN` brake halts `1.5B` mid-rollout and escalates *only* the compressed `O(1)` state + error delta to `3B`.
- **Concrete T4 Experiment:** 200 family-disjoint stateful Rust/Python/Bash debugging tasks on T4 (`<2 GB` resident). Compare (A) Tri-Pathway Subsumption (`L0 + 1.5B + STN->3B`), (B) Always-`3B` baseline, and (C) Naive `1.5B` with retry-on-fail `3B` fallback.
- **Verifiable KEEP Gate:** `>= 2.0x` reduction in charged GPU-seconds per verified exact (`E[TTCA]`) vs Always-`3B`, `>=` Always-`3B` `pass@1`, and `<= 1%` Layer-0 false-suppression rate on valid actions.

---

### `V4-M2`: Ternary Super-Cartridge as Conant–Ashby World-Model MPC
- **Cross-Disciplinary Inspiration:** Conant–Ashby Good Regulator Theorem (1970) + Model Predictive Control (MPC) + `LLMPC` / `MCP-Cosmos` (`arXiv:2605.09131`).
- **Exact Mechanism & SOMA Mapping:** Train a **50–150 MB ternary (`{-1, 0, +1}`) Super-Cartridge** not as a token generator, but as a *deterministic-environment transition predictor*: `(compact_state_sig, candidate_diff_ast) -> (predicted_exit_code, predicted_error_class, pass_prob)`. At each step, `1.5B` proposes $H=3$ candidate micro-plans; the MPC cartridge simulates all 3 in `<15 ms` and executes **only the top-scoring action** in the real sandbox, re-planning after observing real `stderr`.
- **Concrete T4 Experiment:** 200 multi-step stateful Bash/Rust repair tasks containing destructive-action traps (e.g., breaking dependencies, corrupting build state). Compare (A) `1.5B` + Ternary MPC Cartridge ($H=3$), (B) Open-loop `1.5B`, and (C) Matched-compute Best-of-3 real-sandbox rollouts.
- **Verifiable KEEP Gate:** `>= 1.8x` higher verified exacts per GPU-second than Best-of-3 real execution, `>= 40%` fewer wasted sandbox rollbacks, and `<= 15 ms` MPC simulation overhead per turn on T4.

---

### `V4-M3`: Gibsonian Affordance-Constrained Decoding (Ecological Grammar Masks)
- **Cross-Disciplinary Inspiration:** James J. Gibson's Ecological Psychology (1979) — perceiving *affordances* rather than neutral physics — + compiler/LSP/shell introspection.
- **Exact Mechanism & SOMA Mapping:** Before `1.5B` decodes a tool call or code patch, a `<2 ms` C99/Rust environment probe inspects live sandbox affordances (directory tree, exported symbols from `tree-sitter` / `cargo metadata`, installed CLI flags). It compiles a **dynamic Affordance CFG/Trie Mask** applied directly to `1.5B` logits, setting $-\infty$ on non-existent paths, invalid flags, and out-of-scope identifiers.
- **Concrete T4 Experiment:** 250 family-disjoint CLI/Python/C99 tasks with unfamiliar repo layouts and non-standard flag names. Paired A/B with identical frozen `1.5B` weights: (A) Gibsonian Affordance Mask vs (B) Unconstrained JSON/tool decoding.
- **Verifiable KEEP Gate:** `>= +15%` absolute `pass@1` gain on `1.5B` alone (closing the gap to unconstrained `3B`), `0%` malformed tool-call/path hallucinations, and `< 2 ms` mask compilation latency.

---

### `V4-M4`: Stigmergic Filesystem Pheromones for `O(1)` KV Long-Horizon Agency
- **Cross-Disciplinary Inspiration:** Ant colony stigmergy (Grassé 1959; Theraulaz & Bonabeau 1999) + `MAGE` (`arXiv:2606.06090`) + `Mamba-3` / `O(1)` KV state-space compression.
- **Exact Mechanism & SOMA Mapping:** Replace unbounded $O(L)$ conversation history with a **Stigmergic Execution Ledger** (`.soma_pheromones/` inside the sandbox): compact, decaying markers (`tried_patch_hash`, `error_attractor`, `decay_weight`, `verified_invariant`) updated by the harness after every tool call. `1.5B` operates with a strictly **`O(1)` KV cache** holding only the current step + top-$k$ active pheromones (`<= 512` tokens).
- **Concrete T4 Experiment:** 150 long-horizon (20–60 step) multi-file C99/Rust refactoring tasks on T4 under a hard `<2 GB` VRAM ceiling. Compare (A) Stigmergic `O(1)` KV (`1.5B`), (B) Sliding-window `1.5B` (`4K` KV), and (C) Full-context `3B` baseline.
- **Verifiable KEEP Gate:** Strictly constant `O(1)` VRAM across 60 steps (`<= 1.8 GB` peak), `>= +20%` task completion over sliding-window `1.5B`, and `>= 3.0x` lower charged GPU-seconds than full-context `3B`.

---

### `V4-M5`: Kalman-Filtered Boyd OODA Loop (Residual-Surprise State Estimation)
- **Cross-Disciplinary Inspiration:** John Boyd's OODA Loop (*Orient* as dynamic filter) + Kalman Innovation ($\tilde{y}_k = z_k - H\hat{x}_{k|k-1}$) + Active Inference Free Energy Minimization.
- **Exact Mechanism & SOMA Mapping:** Before executing a shell/test command, `1.5B` emits a 1-line **expected observation signature** (expected exit code + expected pass/fail count). After execution, a fast CPU diff computes the **Kalman innovation** $\Delta_k = \text{residual}(z_k, \hat{z}_k)$. Low-surprise outputs ($\|\Delta_k\| < \tau$) compress to a 16-token state update in `O(1)` KV; *only* high-surprise residuals ($\|\Delta_k\| \ge \tau$) pass the full error span and trigger Boydian *Re-Orientation* (`3B` cascade).
- **Concrete T4 Experiment:** 200 noisy build/test tasks (`gcc`/`cargo test` producing 10 KB–100 KB verbose logs). Compare (A) Kalman-OODA residual gating vs (B) Standard full-log observation feeding.
- **Verifiable KEEP Gate:** `>= 70%` reduction in observation/prefill tokens per episode, `>= 2.0x` speedup in `E[TTCA]`, and `<= 1%` missed-error rate (false-negative surprise).

---

### `V4-M6`: Anytime Metareasoning & Budgeted Satisficing (`VoC` Early-Exit)
- **Cross-Disciplinary Inspiration:** Herbert Simon's Bounded Rationality / Satisficing (1955) + Dean & Boddy (1988) / Zilberstein (1996) Anytime Algorithms + Russell & Wefald (1991) Value-of-Computation (VoC).
- **Exact Mechanism & SOMA Mapping:** Couple `SpeculativeEarlyExitController` with a **Value-of-Computation (VoC) Metareasoner** over verifiable execution. Whenever `1.5B` produces a candidate $c^*$ that passes all *public* verifier checks (`rustc --test`, `pytest`, `gcc -Wall`), VoC estimates $\mathbb{E}[\Delta p_{\text{hidden-pass}}] / \Delta t_{\text{3B}}$. If $\text{VoC}$ falls below the remaining SLA/compute threshold, SOMA **immediately satisfices** and returns $c^*$ without waking `3B` or running further `K` rollouts.
- **Concrete T4 Experiment:** 200+ mixed-difficulty C99/Rust/Python tasks evaluated under 3 wall-clock budgets (2s, 5s, 15s). Compare (A) Anytime VoC controller vs (B) Fixed `K=1` `1.5B`, (C) Fixed `K=8` `1.5B`, and (D) Always-`3B`.
- **Verifiable KEEP Gate:** Strict Pareto dominance over all fixed-compute baselines on the `pass@1` vs `charged-seconds` frontier, achieving `>= 2.5x` better `E[TTCA]` at matched final accuracy.

---

### `V4-M7`: Transactional CoW Sandbox Forking + Obligation-Preserving Recovery
- **Cross-Disciplinary Inspiration:** `BunshinRL` / `Crab` workspace forking + *ARGUS* ("The Detour Is the Danger", 2026) + Biological Apoptosis.
- **Exact Mechanism & SOMA Mapping:** Pair `<5 ms` Copy-on-Write (CoW) workspace snapshots (APFS clonefile / `overlayfs` / `tmpfs`) with a deterministic **Obligation-Preserving Recovery Gate** (written in Rust/C99). When `1.5B` attempts error recovery, the gate checks the recovery diff against a frozen **invariant manifest** (no deleted/weakened assertions, no `--no-verify`, no `chmod 777`, no unauthorized network/fs escapes). Violating branches undergo instant *apoptosis* (CoW discard) and trigger `3B` recovery.
- **Concrete T4 Experiment:** 200 fault-injected coding/ops tasks including 50 adversarial "shortcut-temptation" cases (broken permissions, strict linter/test gates). Compare (A) CoW + Obligation Gate vs (B) In-place retry without obligation gate.
- **Verifiable KEEP Gate:** `0%` workflow security/test-integrity downgrade violations (vs baseline), `>= +25%` recovery success rate on multi-fault tasks, and `< 10 ms` snapshot + policy-check overhead per branch.

---

### `V4-M8`: Voyager-to-Ternary-Cartridge Sleep Compilation (`0-GPU` Fast Path)
- **Cross-Disciplinary Inspiration:** `Voyager` (`arXiv:2305.16291`) + `SkillCompiler` / `SkillRT` (2026) + Hippocampal-to-Striatal Motor Consolidation during sleep.
- **Exact Mechanism & SOMA Mapping:** Verified trajectories from `docs/trajectories/episodes.jsonl` are processed during SOMA's offline sleep cycle: (1) deterministic invariant steps are compiled into **parameterized C99/Rust/Python/Bash skill binaries** (`0 GPU` at serve time), and (2) the remaining non-deterministic branching decisions are distilled into a **tiny ternary (`{-1, 0, +1}`) routing Super-Cartridge** (`<32 MB`). Repeated task families run on CPU via the compiled skill + micro-cartridge, escalating to `1.5B/3B` only on out-of-distribution exceptions.
- **Concrete T4 Experiment:** 200+ fresh programs across `>= 6` family-disjoint task families (aligned with SOMA Evolution Strategy `E1`). Compare (A) Compiled Skill + Ternary Cartridge, (B) Raw `1.5B → 3B` LLM arm, and (C) Ablated trace-only compiler (no ternary router).
- **Verifiable KEEP Gate:** `>= 5x–10x` reduction in charged GPU-seconds per verified exact vs LLM arm, `>=` LLM arm verified `pass@1`, and `<= 1%` verifier false-positive rate.
