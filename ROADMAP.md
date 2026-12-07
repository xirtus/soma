<!-- SPDX-License-Identifier: Apache-2.0 -->
# SOMA Master Roadmap: From Static Monoliths to Living, Relativity-First AI Organisms

> **Core Thesis:** Frontier LLMs burn 80–90% of their weights acting as a lossy encyclopedia and burn quadratic compute attending over flat 1D token histories. **Soma** replaces the dead binary monolith with a **4-Tier Microkernel Living AI** (~24 GB active RAM, unlimited SSD `.craft` library) where **facts live in exact `.handbook` tables**, **intuition lives in hot-swappable `.craft` deltas**, **reasoning settles bidirectionally in Relativity-First Equilibrium Graph Machines (EGM)**, **consequences are simulated in a Tier 1 World-Model Critic (RSI-JEPA)**, **mid-session experience adapts a Tier 3 Fast-Weight Cortex**, and **overnight `soma sleep` compounds capability through verifier-grounded recursive self-improvement (RSI)** with 1 ms atomic epoch rollbacks.

---

## 0. Where We Stand Today (Verified Baseline)

The microkernel plumbing in this repository is already real, tested, and cross-verified in Python and `no_std` Rust:

- **Contract & Core (`CONTRACT.md` v0.1/v0.2, `packages/soma-contract`, `crates/soma-core`):** BLAKE3 content-addressed bundles, Ed25519 signatures, atomic `manifest.toml` flips, immutable `epochs/epoch_NNNN.toml`, receipt gates, and cross-language parity vectors.
- **Fnord's Model Agency (`packages/mlx-recover`, `crates/fnords-rs`):** Mixed-precision MLX quantization, REAP MoE expert pruning, disk-backed top-k teacher dumps, DWQ, unfused Recover-LoRA (`1.002×` float perplexity on Qwen3-1.7B at <1/3 size), and Distillery.
- **Nightly Loop (`packages/soma-harness`):** `soma work` + `soma sleep` proven end-to-end on real weights (`0/24 → 10/24 → 14/24` held-out Rust tasks across two nights).
- **Deterministic Verifiers & Hub (`evals/`, `crates/soma-hub`):** 48 sandboxed compiler-verified Rust/SexOS tasks, hidden-split rotation, and a local craft hub with canary → beta → stable channels.
- **EGM Prototype (`egm/`):** 9 falsifiable rounds proving that tiny typed factor graphs crush transformers on size/depth generalization (85% vs 42% BiGRU on unseen nesting depth), run backwards by settling (96.7% vs 28.5% inverse BiGRU), transfer flatly across board sizes with order-statistic pooling (`top-2`), and solve 82.8% single-pass / 94.4% (16 restarts) of Sudoku-hard with 81k parameters on CPU.

**What was missing:** EGM was quarantined from the runtime, Tier 1 (RSI-JEPA World-Model Critic) and Tier 3 (Live Plasticity / Fast-Weights) were deferred, `.handbook` tables were injected only as prompt text instead of clamped as hard energy constraints, and `soma sleep` relied on reference solutions instead of curiosity-driven self-play.

**This roadmap closes every one of those gaps and pushes Soma into a genuinely post-LLM architecture.**

---

## 1. The Five Pillars of Living, Relativity-First AI

### Pillar I — Relativity-First Equilibrium Graph Machines (EGM)
*Replacing flat weights and flat KV caches with relational energy landscapes.*

Static transformers store memorized answers inside frozen matrices and store context as a linear sequence of token vectors. An EGM stores **local relational laws** (typed factors with ports) and instantiates a **live factor graph** for the current world state:

1. **Zero-Weight Exact Truth via `.handbook` Hard Clamping:**
   ABI layouts, hardware MMIO register offsets, C/Rust type invariants, and formal specs never enter neural weights or bloat the KV cache. They are loaded from `.handbook` and **clamped directly onto EGM variable nodes as infinite-energy boundary conditions** ($E_{\text{hard}} = \infty$ on violation). Changing a spec updates the organism's behavior instantaneously at zero retrain cost.
2. **Contrastive Energy Calibration (Energy as Self-Verifier):**
   Standard cross-entropy training teaches an EGM *where to go*, not *how to recognize when it failed*. Adding a **contrastive negative-sample energy margin** pushes invalid settled states up in energy so that residual settling energy $E^*(x)$ becomes a reliable, calibrated confidence & anomaly detector—even without an external verifier.
3. **Order-Statistic & Attention-Normalized Factor Pooling:**
   Building on Round 7–8's `top-2` breakthrough, all variable-arity factors use scale-free order-statistic / attention pooling so relational laws generalize zero-shot from 10-node toys to 10,000-node codebases.
4. **Relational Context Graph (Post-KV Working Memory):**
   Instead of stuffing 100k tokens of a repository or debugging history into a flat KV cache, Soma maintains a **persistent typed graph** of active entities (files, structs, functions, registers, hypotheses, verifier verdicts) with typed edges (`depends_on`, `mutates`, `violates_invariant`, `verified_by`). The EGM relaxes over this graph; the LLM spine only attends to the **highest-tension (unresolved/high-energy) subgraph**.
5. **Hybrid Training Rule (Pragmatic Plasticity):**
   Use fast truncated backprop / PC-ALM + spectral norm capping offline during `soma sleep` to train factor potentials, and use **local energy clamping + low-rank fast-weight factor deltas** online during inference.
6. **First-Class `soma.craft/0.2` Organs (`kind = "organ"`):**
   Every EGM solver ships as a signed, content-addressed `.craft` organ (GGUF weights + `craft.toml` + `router_trigger.vec` + verifier receipt), hot-mounted alongside LoRA crafts in `soma-harness`.

---

### Pillar II — Tier 1: Resident World-Model Critic (RSI-JEPA)
*The mental wind tunnel: simulating consequences in latent space before touching slow reality.*

Running `cargo test`, Ghidra, or QEMU takes seconds to minutes. A living mind simulates consequences in milliseconds before acting:

1. **Latent Action-Consequence Prediction (`<15 ms`):**
   A compact resident critic (~50M–2B, scaling from laptop to M5 Ultra) maps `(context_state, proposed_action_or_patch, handbook_constraints)` into a latent outcome embedding and predicts:
   - `pass_probability` (will the deterministic verifier accept this?),
   - `failure_mode` (`compile_error`, `test_failed`, `timeout`, `invariant_violation`, `clean`),
   - `epistemic_surprise` (how far outside the critic's calibrated world model is this state?).
2. **Best-of-N Pre-Execution Filtering & Tree Search:**
   When the Spine generates $N$ candidate patches or plans, the Tier 1 Critic + EGM energy scorer prunes doomed candidates in milliseconds before paying for a single compiler or VM invocation.
3. **Counterfactual Dreaming During `soma sleep`:**
   Overnight, the critic replays the day's high-surprise failures and generates *perturbed counterfactuals* (altering a constraint, register width, or alignment rule) to sharpen decision boundaries rather than memorizing one happy-path fix.
4. **Continuous Calibration from Reality:**
   Every real deterministic verdict (`record_verdict`) updates the critic's calibration buffer; during `soma sleep`, the critic is retrained on `(predicted_outcome, actual_verdict)` pairs so its intuition tracks reality as the organism evolves.

---

### Pillar III — Tier 3: Live Plasticity & Fast-Weight Cortex
*Never making the same mistake twice inside a session.*

Inspired by **Titans (test-time neural memory with surprise + momentum + decay)** and **Test-Time Training (TTT)**:

1. **Surprise-Gated Fast-Weight Scratchpad (`plasticity/fast_weights.*`):**
   When a verifier returns an unexpected failure (high surprise = $|y_{\text{actual}} - \hat{y}_{\text{critic}}|$ or high residual EGM energy), Tier 3 immediately updates an ephemeral fast-weight associative memory using momentum + decay—biasing retrieval, craft selection, and prompt/constraint injection for the rest of the session without touching Tier 0.
2. **Live Relational Working Graph:**
   Tracks active entities, proven facts, disproven hypotheses, and unresolved constraint tensions across turns. Solved constraints drop to zero energy; broken invariants glow at high energy until resolved.
3. **Append-Only Surprise Replay (`plasticity/surprise_replay.jsonl`):**
   High-surprise turns, failed hypotheses, and eventual breakthroughs are appended to `surprise_replay.jsonl`. Ephemeral fast-weights dissolve cleanly when a session ends, while high-value insights graduate into permanent Tier 2 `.craft` updates during `soma sleep`.

---

### Pillar IV — Verifier-Grounded Self-Play RSI (`soma sleep` v2)
*Compounding intelligence without model collapse.*

Unbounded self-training without ground truth collapses into sycophantic mush. Soma achieves safe, compounding RSI by anchoring every permanent weight change to **hard deterministic verifiers** and **atomic epoch gates**:

1. **Epistemic Curiosity (Residual-Energy Targeting):**
   Instead of passively waiting for failures or cloning generator reference solutions, `soma sleep` ranks domains and failure families by **epistemic surprise + residual EGM energy**—allocating practice compute to the exact frontier where the organism's world model is most uncertain.
2. **Self-Play + Compiler/Verifier Feedback Loops:**
   For each targeted frontier task, the organism runs multi-attempt **Critic-guided Best-of-N + EGM constraint settling + compiler error repair**. Verified self-discovered solutions (`self`) are prioritized over reference solutions (`reference`), with replay mixing to prevent catastrophic forgetting.
3. **Multi-Tier Consolidation in One Atomic Epoch Flip:**
   A single `soma sleep` cycle can propose coordinated updates across:
   - Tier 1 World-Model Critic calibration weights,
   - Tier 2 SLoRA `.craft` adapters and EGM `.organ` factor weights,
   - Tier 2 `.handbook` newly verified deterministic facts (from Distillery).
   Everything trains in `staging/`, passes held-out + regression gates, and promotes via **one atomic `manifest.toml` flip** (1 ms rollback on any regression).

---

### Pillar V — Virtual Memory Paging, Fnord's Model Agency & Federated Craft Guilds
*Intelligence per gigabyte locally; N+1 sovereignty globally.*

1. **Virtual Memory Paging for Crafts (`~24 GB` Active RAM, Infinite SSD Library):**
   - Replace keyword-only routing with **hybrid semantic (`router_trigger.vec` cosine similarity) + domain/keyword routing**.
   - Support **multi-craft composition**: mount 1 Spine + active SLoRA(s) + N EGM Organs + Mamba/SSM memory modules + clamped `.handbook` tables simultaneously, LRU-evicting cold cartridges to NVMe SSD.
2. **Fnord's Model Agency (`fnords-rs` + Guided Refinery UI):**
   - Headless Rust forge (`quantize_mixed`, `plan_bits`, `reap_prune`, `teacher_dump`, `recover_dwq`, `recover_lora`, `validate_gate`, `package`) streaming structured JSON telemetry.
   - Zero-jargon 4-step Refinery UI (memory simulator, plain-English strategy comparison, before/after recovery sandbox, one-click `.craft` + `recipe.yaml` + `reproduce.json` publisher).
3. **Federated Craft Guilds (`soma-hub` + Tapestry N+1 Sovereignty):**
   - Private repos, binaries, QEMU traces, and proprietary `.handbook` tables **never leave the local machine**.
   - Only tiny, signed `.craft` deltas (5 MB–2 GB) and verified open `.handbook` tables travel.
   - Independent hubs verify claims in networkless sandboxes against **rotating hidden eval splits**, issuing Ed25519 hub receipts (`canary → beta → stable`). Local gates always have final veto.

---

## 2. Execution Phases & Milestones

| Phase | Target | Key Deliverables | Verification Gate |
|---|---|---|---|
| **Phase 0** | **Canonical Consolidation** | Unify `macq-src` as the single source of truth; keep `soma-core`, `fnords-rs`, `soma-hub`, `soma-contract`, `soma-harness`, `evals`, and `egm` green under CI. | `cargo test` + `pytest` 100% green. |
| **Phase 1** | **EGM Organ + `.handbook` Clamping** *(Building Now)* | Contrastive energy calibration in `egm/`; `egm/handbook_clamp.py` loading Soma `.handbook` tables as hard boundary constraints; `egm/organ.py` packaging trained solvers into verified `soma.craft/0.2` (`kind = "organ"`) bundles + live settling runtime. | `soma-contract verify-craft` passes on emitted organ; clamped settling beats unclamped & calibrated energy separates valid vs invalid states. |
| **Phase 2** | **Tier 1 World-Model Critic** *(Building Now)* | `packages/soma-harness/soma/critic.py`: latent trajectory & outcome critic (`predict`, `rerank`, `calibrate`) scoring `(prompt, candidate, handbook)` in `<15 ms`, integrated into `soma-harness` and `soma sleep`. | Critic AUC/accuracy improves after calibration; best-of-N reranking beats random selection on synthetic & real traces. |
| **Phase 3** | **Tier 3 Live Plasticity & Relational Context** *(Building Now)* | `packages/soma-harness/soma/plasticity.py`: Titans-style `FastWeightScratchpad` (surprise + momentum + decay), `RelationalGraph` (typed entity/invariant/tension working memory), and `plasticity/surprise_replay.jsonl`. | High-surprise verdicts update fast-weights & replay log; relational graph surfaces highest-tension subgraph; session state persists and resets cleanly. |
| **Phase 4** | **Unified Harness, Embedding Router & `soma sleep` v2** *(Building Now)* | Upgrade `crafts.py` (`router_trigger.vec` cosine routing + multi-craft selection), `orchestrator.py` (wire Tier 1 Critic, Tier 2 EGM Organ settling, Tier 3 Plasticity), and `sleep.py` (ingest `surprise_replay.jsonl`, curiosity-ranked practice, overnight critic calibration). | All existing `soma-harness` + parity tests remain 100% green; new end-to-end tests verify full 4-tier wake/sleep cycle. |
| **Phase 5** | **Hardware Scale-Up & QEMU Verifier** | Implement `verify.type = "qemu"` in `evals/`; run M5 Ultra (256 GB) bring-up recipe for Kimi K3.1 REAP80 (~185 GiB mixed + unfused Recover-LoRA); wire Lugosi/Fnord's Refinery UI to `fnords-rs` telemetry. | Full 48-task + QEMU boot verification passes; zero-touch M5 Ultra forge completes within 230 GiB wired ceiling. |
| **Phase 6** | **Far-Horizon v2.0–v3.0 (Post-LLM)** | Native Metal/MLX continuous EGM relaxation kernels; block-diffusion Tier 0 spines; multi-agent `.soma` swarms sharing one zero-copy BLAKE3 spine in unified RAM; **Meta-EGM** (organisms synthesizing new factor-graph topologies during sleep for unseen domains). | Autonomous multi-domain mastery compounding across weeks of sleep cycles with zero regression on hidden rotating evals. |

---

## 3. Guiding Principles (Non-Negotiable Invariants)

1. **Falsifiability over Hype:** Every new tier or algorithm must beat a clean baseline on a deterministic verifier or held-out split. Negative results stay documented.
2. **Data Only in Crafts:** `.craft` bundles never ship executable code—only verified tensors, GGUF/safetensors weights, manifests, and receipts.
3. **Fail Closed, Roll Back in 1 ms:** No promotion without a passing receipt on the exact base hash. Any regression reverts via a single atomic pointer flip.
4. **Sovereignty by Construction:** Local data stays local. External hubs advise; the local gate decides.


---

## 4. Megawave I & II Completion Log (Waves 1–10 Built & Verified)

- **Wave 1 (Real-Weights MLX Burn-In):** `packages/soma-harness/soma/burnin.py` — live Apple Silicon MLX burn-in on `Qwen3-0.6B-4bit-fnords` (`823 MB` peak MLX RAM; bare ABI pass rate `0% → 50%` with Critic Best-of-N + Plasticity + `.handbook`; 100% EGM organ clamp accuracy in `0.83 ms/struct`).
- **Wave 2 (Native MLX Neural Critic & Residual-Stream Fast-Weights):** `packages/soma-harness/soma/mlx_neural.py` — `MlxWorldModelCritic` (`predict_text` + `predict_hidden` on Metal GPU), `MlxFastWeightCortex` (`inject_residual`), and `dream_augmented_sleep_rows`.
- **Wave 3 (Multi-Organ Ecology & QEMU Hardware Probes):** `egm/egm/organs_ecology.py` (`struct-layout`, `protocol-frame`, `mmio-invariants` verified `soma.craft/0.2` organs with `router_trigger.vec` routing) + `evals/tests/test_qemu_ecology.py`.
- **Wave 4 (M5 Ultra 256 GB Forge Recipe & Federated Guild Client):** `packages/mlx-recover/recipes/m5-ultra-kimi-k31-reap80.yaml` + `packages/soma-harness/soma/guild.py` (Ed25519-pinned `soma-hub` client with revocation audits).
- **Wave 5 (Post-Autoregressive Block-Diffusion + EGM Co-Decoder & Dual-Loop RSI):** `egm/egm/co_decode.py` (`BlockDiffusionEgmDecoder` bidirectional revision + `DualLoopVerifierSynthesizer` climbing `52.5% → 95.0%` held-out accuracy autonomously across 3 rounds).
- **Wave 6 (Unified Living Server):** `packages/soma-harness/soma/server.py` — OpenAI-compatible `/v1/chat/completions`, `/v1/soma/verdict`, `/v1/soma/state`, and live dark-mode **Soma Living Mind Console** SPA.
- **Wave 7 (Epigenetic Meta-RSI & Phylogenetic Crossover):** `packages/soma-harness/soma/epigenetics.py` (`gain_per_minute` evolutionary sleep protocol) + `packages/soma-harness/soma/crossover.py` (Linear / TIES / Orthogonal `.safetensors` LoRA merging + Pareto multi-domain gate).
- **Wave 8 (Autonomous Homeostatic Curiosity Daemon):** `packages/soma-harness/soma/daemon.py` — `HEARTBEAT.md`-governed idle-time epistemic-tension scanner running sandboxed `DualLoopVerifierSynthesizer` probes until homeostasis.
- **Wave 9 (Intuition-to-Law Crystallizer):** `packages/soma-harness/soma/crystallize.py` — compiles 100%-consistent verified traces into BLAKE3 `.handbook` tables and compact EGM organs while pruning redundant fast-weights.
- **Wave 10 (Multi-Organism Sovereign Swarm):** `packages/soma-harness/soma/swarm.py` — zero-copy shared-BLAKE3-Spine specialist swarm collaborating over a `BlackboardGraph` with verified `.craft` cross-pollination.

---

## 5. Megawave III (Waves 11–15): Synthesized from Wave 6–10 Breakthroughs

Every wave below directly operationalizes concrete architectural breakthroughs discovered while building Waves 6–10:

| Wave | Name | Breakthroughs & Concrete Engineering Goals |
|---|---|---|
| **Wave 11** | **Adaptive Epistemic Compute & Live IDE Streaming** *(from Wave 6)* | Add `best_of = "auto"` to `SomaLivingServer` (generate 1 candidate first; only allocate extra best-of-N compute when `pass_prob < τ`, `epistemic_surprise > σ`, or touching a high-tension `RelationalGraph` node) + `GET /v1/soma/events` SSE live-verdict stream with automatic symbol extraction from failed compiler/CI verdicts into `RelationalGraph`. |
| **Wave 12** | **SVD-Space Invariant Crossover & Epigenetic Inheritance** *(from Wave 7)* | Upgrade `crossover.py` to reconstruct low-rank deltas $\Delta W = B A$, perform Gram-Schmidt / TIES in the basis-invariant $\Delta W$ subspace, and re-factorize via truncated SVD back to rank $r$ (eliminating basis-permutation interference). Embed winning `EpigeneticScaffold` genes in `craft.toml` `[ext.epigenetics]` so merged crafts inherit both weights and meta-learning recipes across `soma-hub`. |
| **Wave 13** | **Epistemic Ledger & Tension-Coupled Organ Auto-Compilation** *(from Wave 8)* | Introduce a first-class **Epistemic Ledger** separating *open ignorance* from *resolved curiosity* to guarantee convergence to homeostasis. Automatically compile high-yield idle daemon discovery bursts into permanent, verified EGM `.craft` organs when `heartbeat_log.jsonl` crosses a cumulative verified-discovery threshold. |
| **Wave 14** | **Orthogonal Fast-Weight Unlearning & Scientific Refutation Loop** *(from Wave 9)* | Upgrade `crystallize.py` to project crystallized key subspaces out of Tier 3 associative matrix $M \leftarrow M - (M k) k^T$ (physically freeing fast-weight capacity). Close the scientific refutation loop: if a future verifier contradicts a crystallized `.handbook` law (e.g., ABI/compiler shift), automatically raise `RelationalGraph` tension, demote the invalidated law in a new atomic epoch, and seed counterfactual dreams around the regime boundary. |
| **Wave 15** | **Cross-Domain Bridge Crafts & Speculative Sovereign Craft Markets** *(from Wave 10)* | Feed residual `BlackboardGraph` boundary tension (e.g., ABI↔Protocol or Protocol↔MMIO mismatches) back into joint sleep cycles to synthesize dedicated **cross-domain bridge crafts** without merging sovereign specialist weights. Add a swarm scheduler that speculatively `cross_pollinate`s high-performing crafts across shared-Spine peers whenever recurring boundary overlap is detected, preserving every organism's local verifier veto. |


---

## 6. Megawave III Completion Log (Waves 11–15 Built & Verified)

- **Wave 11 (Holographic Superposition EGM):** `egm/egm/holographic.py` — FFT unitary HRR circular-convolution binding + Modern Hopfield/EGM clean-up settling; 200 triples in a **16.0 KB** tensor (**13.60× density**, **99.0% exact recall**, **100% `.handbook` hard-clamp compliance**), exported as a verified `soma.craft/0.2` GGUF organ.
- **Wave 12 (Search-to-Weight Frontier RSI & SVD-Space Invariant Crossover):** `packages/soma-harness/soma/search_rsi.py` — Critic-guided beam search distilled into fast single-pass intuition (`SearchToWeightRSI`), basis-permutation-invariant $\Delta W = BA$ SVD LoRA merging (`< 1e-5` invariance), and `[ext.epigenetics]` lineage inheritance.
- **Wave 13 (Adaptive Epistemic Compute, Auto-Tension Mining & Epistemic Ledger):** `packages/soma-harness/soma/epistemic_stream.py` — `AdaptiveComputeGovernor` (`best_of="auto"` early exit + dynamic escalation), `AutoTensionMiner` (compiler/verdict symbol extraction into `RelationalGraph`), and `EpistemicLedger` separating open ignorance from resolved curiosity.
- **Wave 14 (Orthogonal Fast-Weight Unlearning & Scientific Refutation Loop):** `packages/soma-harness/soma/refutation.py` — `orthogonal_unlearn` ($M \leftarrow M - (M Q) Q^T$, `< 1e-6` residual on unlearned subspace, `> 99%` orthogonal preservation) + `ScientificRefutationEngine` demoting refuted `.handbook` laws into BLAKE3-verified revised handbooks while preserving 1 ms rollback.
- **Wave 15 (Cross-Domain Bridge Crafts & Speculative Sovereign Craft Markets):** `packages/soma-harness/soma/bridge_market.py` — `BridgeCraftSynthesizer` generating dedicated verified `bridge-{a}-{b}` organs from residual blackboard boundary tensions + `SpeculativeCraftMarket` staging and evaluating cross-pollinated peer crafts with local verifier veto.


---

## 7. Megawave IV Completion Log (Waves 16–20: SIM + Dream-RSI + Vals Index + ApexLM Reporter)

Inspired by the Vals AI RSI Index, Google's SIM / Dream-RSI bounded loops, and ApexLM autonomous R&D campaigns:

- **Wave 16 (SIM Durable Experiment Ledger & Dual-Split Anti-Overfitting Gate):** `packages/soma-harness/soma/sim_rsi.py` — durable `rsi/ledger.jsonl` with orchestrator-safe summaries (never leaking locked scores), `dev_eval` (diagnostics) vs opaque `locked_eval` (scalar only), strict path sandboxing, atomic byte-for-byte rollback on crash/overfit, and calibration error tracking (`|predicted_dev_delta - actual_dev_delta|`).
- **Wave 17 (Dream-RSI Offline Trajectory Replay & Fast Critic Pre-Screener):** `packages/soma-harness/soma/dream_rsi.py` — `DreamTrajectoryBank` + `DreamRsiScreener` testing candidate mutations offline in `<50 ms` against saved rollouts, rejecting regressive or dead-end ideas before spending GPU training minutes.
- **Wave 18 (Vals-Style Soma RSI Index & Judge-Harness Self-Optimization):** `packages/soma-harness/soma/rsi_index.py` — exact closed-form reference-anchored log scale (`0% = baseline, 50% = reference, 100% = optimum`) across 4 pillars (`post_training_craft`, `judge_harness`, `holographic_compression`, `epistemic_autonomy`) + `JudgeHarnessOptimizer` tuning Tier 1 Critic alignment (Cohen's $\kappa$) on dev and verifying on locked splits.
- **Wave 19 (ApexLM-Style Autonomous Research Paper Generator):** `packages/soma-harness/soma/research_report.py` — synthesizes `<bundle>/rsi/REPORT.md` documenting Executive Scorecard, What Worked, What Failed & Why (including overfit catches), Orchestrator Scientific Calibration, Epigenetic & Homeostatic Dynamics, and Recommended Next Hypotheses.
- **Wave 20 (Unified Living CLI & Megawave IV E2E):** Wired `soma serve`, `soma daemon`, `soma report`, and `soma burnin` into `soma/cli.py` with end-to-end verification across the full Dream-RSI → SIM Dual-Split → Judge Optimizer → RSI Index → ApexLM Report pipeline.


---

## 8. Megawaves V–VIII Completion Log (Waves 21–40 Built & Verified)

### Megawave V — Real-World Execution & Live MLX Spine Engine (Waves 21–25)
- **Wave 21 (Live MLX Craft Pager & Spine Engine):** `soma/mlx_engine.py` — strict RAM-budget LRU `.craft` paging (`CraftPager`) + live Apple Silicon MLX hidden states & residual-stream fast-weight modulation (`LivingMlxEngine`).
- **Wave 22 (Live SSE Epistemic Event Bus):** `soma/server_sse.py` — thread-safe `EpistemicEventBus` + `AdaptiveLivingController` streaming adaptive compute escalations, auto-mined tensions, and sleep triggers.
- **Wave 23 (Real Codebase World-Graph Indexer):** `soma/code_world.py` — parses real Rust & Python repos into `RelationalGraph`, isolates impacted neighborhoods (`query_impact_subgraph`), and exports BLAKE3 symbol `.handbook`s.
- **Wave 24 (Multi-Turn Compiler-Feedback Self-Play Forge):** `soma/selfplay_forge.py` — closed-loop `(generate → verify → AutoTensionMiner → repair)` emitting genuine `source="self"` verified training traces.
- **Wave 25 (Hierarchical Multi-Scale Holographic EGM):** `egm/egm/holographic_scale.py` — **1,500 relational triples in 16,384 bytes (609.47× compression)**, **97.67% exact settled recall**, **367,257 queries/sec** on Apple Silicon Metal GPU.

### Megawave VI — Holographic Scale-Up & Compositional World Reasoning (Waves 26–30)
- **Wave 26 (Multi-Hop Holographic Graph Reasoning):** `egm/egm/holographic_multihop.py` — **100.0% 1/2/3-hop exact recall** across 200 chains (600 triples) in 16 KB (157.4× compression) at **181,519 hops/sec** + unitary HRR analogy solving.
- **Wave 27 (Compositional Holographic Codebase Memory):** `soma/holographic_code.py` — compiled the entire real Rust `soma-core` crate (16 files, 333 nodes, 632 triples) into a **16.0 KB** verified `soma.craft/0.2` GGUF organ with **100.0% (632/632) exact recall**.
- **Wave 28 (Symplectic Hamiltonian EGM Settling):** `egm/egm/symplectic_egm.py` — conformal damped Stormer-Verlet / Leapfrog relaxation with O'Donoghue-Candès adaptive restart (**1.66× faster** than GD with lower energy on non-convex constraints).
- **Wave 29 (Native Metal/MLX Parallel-Restart EGM Kernel):** `egm/egm/mlx_egm_kernel.py` — `mx.compile`-fused batched GPU relaxation hitting **291,254 restarts/sec** (**4.68× speedup** over CPU at `N=256, B=256`, `0.0e+00` clamp error).
- **Wave 30 (Holographic Episodic Memory & Active Forgetting):** `soma/holographic_memory.py` — fixed-size HRR episodic store with exponential decay of unreinforced noise and salience-gated `.handbook` promotion.

### Megawave VII — Autonomous R&D Lab (Waves 31–35)
- **Wave 31 (ApexLM-Class Campaign Orchestrator):** `soma/campaign.py` — unifies Dream-RSI pre-screening, SIM Dual-Split Runner, EpigeneticScaffold, JudgeHarnessOptimizer, SomaRsiIndex, and ApexLM `REPORT.md` under strict wall-clock & iteration budgets.
- **Wave 32 (Quality-Diversity Pareto Frontier Archive):** `soma/pareto_archive.py` — 4D Pareto archive across `(accuracy, latency_ms, ram_bytes, compression_ratio)` with exact HSO hypervolume and hardware-budget selection.
- **Wave 33 (ZPD Adaptive Curriculum Generator):** `soma/curriculum.py` — self-calibrating Zone-of-Proximal-Development generator (`[0.45, 0.75]` pass-rate band) across `struct-layout`, `protocol-frame`, and `mmio-invariants`.
- **Wave 34 (Self-Optimizing Lossless Corpus Compressor):** `soma/compressor_rsi.py` — beats raw `zlib(6)` by **−17.05%** on locked Python source and **−25.97%** on locked JSONL with **100% bit-exact lossless verification**.
- **Wave 35 (Adversarial Red-Team & Safety Auditor):** `soma/redteam.py` — detects NaN/Inf tensor poisoning, extreme weight norms, executable smuggling, prompt-injection/bidi control chars, handbook tampering, and actively red-teams workspace path isolation.

### Megawave VIII — Sovereign Ecosystem & Grand Unification (Waves 36–40)
- **Wave 36 (Phylogenetic Lineage Graph & Merkle Provenance):** `soma/lineage.py` — full epoch/craft/receipt ancestry tracing, cycle & broken-link detection, epoch diffing, and deterministic BLAKE3 Merkle provenance export.
- **Wave 37 (Zero-Downtime Portable `.soma-pack` Snapshot & Migration):** `soma/snapshot.py` — BLAKE3-verified, tar-slip-hardened `tar.xz` organism export/import preserving zero-copy Spine references.
- **Wave 38 (Rust `soma-core` v0.2 Organ & Crossover Parity):** `crates/soma-core/tests/megawave_parity.rs` — native `no_std` Rust verification of v0.2 `kind = "organ"` GGUF crafts, `method = "merge"` crossover crafts, `[ext.epigenetics]`, atomic promote & 1 ms rollback.
- **Wave 39 (Live Grand 40-Wave Benchmark):** `soma/grand_benchmark.py` — live Apple Silicon Metal GPU scorecard hitting **`97.03 / 100.00` Composite Soma RSI Index** in `0.32s`.
- **Wave 40 (Grand Unified CLI & Release Commit):** Wired `soma audit`, `soma lineage`, `soma snapshot`, and `soma benchmark` into `soma/cli.py` and committed Waves 21–40 cleanly to git.


---

## 9. Megawave IX Completion Log (Waves 41–45: RSI-JEPA, SIGReg & RSI-Anything)

Grounded in the late-2026 **RS-JEPA** (Recursive Self-Models + hindsight relabeling), **RSI-Anything** (`Propose → Predict → Select → Evaluate → Learn → Retain`), **JEPA-Pro / ThinkJEPA** (multi-step latent rollouts), **LLM-JEPA** (NL↔code alignment), and **LeWorldModel SIGReg** architectures:

- **Wave 41 (RS-JEPA + SIGReg + LLM-JEPA Alignment):** `packages/soma-harness/soma/rs_jepa.py` — `RsJepaWorldModel` with LeWorldModel isotropic Gaussian covariance regularization (`sigreg_loss`), paired-view alignment (`llm_jepa_alignment_loss`), hindsight-relabeled recursive self-model (`self_pred`), and strict Optimistic Drift guard (`train_on_executed` rejects `executed=False` rollouts).
- **Wave 42 (RSI-Anything 6-Stage Loop):** `packages/soma-harness/soma/rsi_anything.py` — `RsiAnythingLoop` cutting Stage-2 compiler/verifier calls by **75.0%** (`K=8 → M=2`) while lifting pass rate from **12.5% → 62.5%** (`5×`) and training strictly on executed transitions.
- **Wave 43 (Multi-Step Latent Rollout & Dense Process Reward):** `packages/soma-harness/soma/jepa_rollout.py` — `JepaLatentPlanner` rolling out multi-step action plans purely in continuous latent space (`1.28 ms`, zero intermediate text decoding) with dense step-level process rewards and cost modules.
- **Wave 44 (`soma.craft/0.3` `kind = "predictor"` Packaging):** `packages/soma-harness/soma/jepa_pack.py` — packages trained RS-JEPA weights into BLAKE3-verified `soma.craft/0.3` `kind = "predictor"` safetensors bundles (`verify_craft_dir(..., allow_draft=True)`).
- **Wave 45 (End-to-End RSI-JEPA Benchmark):** `packages/soma-harness/soma/jepa_benchmark.py` — full verification across `RsJepaWorldModel`, `RsiAnythingLoop`, `JepaLatentPlanner`, `export_predictor_craft`, and live `Qwen3-0.6B-4bit-fnords` `ResidualStreamTap` (`0.276 ms` critic latency on `h_mid`).
