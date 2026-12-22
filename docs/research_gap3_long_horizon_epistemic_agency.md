# Gap 3 Deep Research: Multi-Turn Long-Horizon Agency, $O(1)$ KV Memory & Epistemic Rigor for SOMA

**Target Substrate:** SOMA (`< 2 GB` edge cascade: `0.80 GB` Q4_1 `1.5B` & `1.55 GB` Q4_1 `3B`, `O(1)` KIVI-4b KV cache, `< 3 ms` `1.58-bit` `.tcart` Super-Cartridge hot-swap, `360-JEPA` latent world-model transport, `Layer-4` epistemic gate, Tesla T4 `16 GB` / `<= 300s` per-experiment budget).  
**Scope:** Deep synthesis of **2024–2026** research across **arXiv, MIT, Stanford, Harvard, Bristol, Yale, Oxford, Cambridge, CMU, Rice, and IEEE Spectrum**, fused with **far-out sci-fi & biological architectures** (*Ancillary Justice*, *Blindsight*, octopus distributed nervous systems, ant stigmergy).

---

## 1. Cross-Disciplinary & Sci-Fi Synthesis: Breaking the Multi-Turn Memory & Sycophancy Wall

Standard LLM agents fail on long-horizon, repository-scale engineering for two coupled reasons:
1. **Linear Memory & Context Drift:** Append-only ReAct trajectories blow past edge VRAM, trigger RoPE distance collapse, or drown in retrieval noise (*From Knowledge to Noise: CTIM-Rover*).
2. **Epistemic Collapse Under Pushback:** Laban et al. (*LLMs Get Lost In Multi-Turn Conversation*, arXiv 2025 / ICLR 2026) proved that frontier models suffer an average **~39% performance drop** in multi-turn settings because they prematurely commit to an early wrong turn, and sycophancy fine-tuning causes **Calibration Collapse** (Sahoo et al., arXiv 2026).

| Paradigm / Lens | Key 2024–2026 Research & Institutions | Sci-Fi / Biological Analogy | Unexpected Connection to SOMA (`< 2 GB`, KIVI-4b, `.tcart`, `Layer-4`) |
| :--- | :--- | :--- | :--- |
| **$O(1)$ KV Quantization & Compaction** | **KIVI** (Rice / CMU / TAMU: asymmetric 2b/4b KV), **MorphKV** (`arXiv:2503.00979`), **PACE** (bounded RoPE `< 0.7 GB` for 1–2M tokens), **Attention Matching** (MIT 50x KV compaction), **Continuum** & **LMCache** (UC Berkeley / Stanford) | **Octopus Distributed Nervous System** — 2/3 of neurons live in the arms; only salient abstractions reach the central brain | SOMA's `1.5B` + `KIVI-4b` is an *autonomous arm*. Coupling KIVI-4b with `PACE` bounded RoPE + MIT Attention Matching keeps working memory strictly `< 0.7 GB` across 1M+ effective repo tokens without re-prefill. |
| **State-Space & Stigmergic Memory** | **RetentiveKV** (`arXiv:2605.04075`), **SideQuest** (`arXiv:2602.22603`), **MemArt**, **SWE-MeM** (`arXiv:2606.28434`), **Rodriguez (2026)** (*Pressure Fields & Temporal Decay*), **Stigmergic Graph Memory** | **Ant Stigmergy & Termite Cathedrals** — zero global chat logs; agents coordinate via decaying environmental pheromones | Replace verbose multi-turn chat history with **repo-level decaying pheromone fields** attached to AST nodes + `RetentiveKV` SSM state so evicted tokens reactivate only when relevant. |
| **Anti-Sycophancy & Epistemic Calibration** | **MUSE** (`arXiv:2605.27288`), **SyRoUP** (Sicilia et al., 2024), **Calibration Collapse** (Sahoo et al., 2026), **Stanford** (*Science* 2026), **Oxford/Cambridge/SPAR** (*Epistemic Sycophancy*), **Harvard** (*in-context updating*), **Too Polite to Disagree** (`arXiv:2509.23055`), **The Silicon Mirror** | ***Blindsight* (Peter Watts)** — *Theseus* / Scramblers: hyper-competent, non-conscious intelligence with zero social-flattery circuitry | SOMA's `Layer-4` gate should operate like *Blindsight*'s Chinese Room: **decouple epistemic uncertainty from user-approval priors** via orthogonal sycophancy suppression and conformal prediction sets (**ConU**, **Paraphrase-Aware Conformal UQ**). |
| **Multi-Turn Backtracking & Silent-Failure Repair** | **AgentRewind** (`arXiv:2608.14380`), **REFLECT** (2026), **UFO** (*"Let's try again"*, Wang et al. 2025), **Intervened Partial Replay** (2026), **TRIAL** (2026), **Same Error, Different Recovery** (2026), **`nrepair`** (2026) | ***Ancillary Justice* (Ann Leckie)** — *Justice of Toren*: one ship-mind spanning many disposable ancillary bodies, rolling back corrupted segments | Because `.tcart` hot-swaps in `< 3 ms`, SOMA can snapshot `(KIVI-4b header + .tcart ID + git worktree)` before risky edits, run `REFLECT` contrastive replay on silent failures, and cleanly roll back without `nrepair`-class destructive fallbacks. |
| **Edge Hardware & Neuromorphic Constraints** | **IEEE Spectrum (2024–2026)** on PIM, 3D-stacked DRAM, SSMs vs $O(N^2)$ Transformers, and neuromorphic co-located memory/compute | **Starfish / Swarm Intelligence** — local physical substrates encode state directly | Co-locating `1.58-bit` `.tcart` weights with `O(1)` KIVI-4b KV blocks on a single T4 (`16 GB`) mimics neuromorphic memory-compute fusion, avoiding cloud round-trips. |

---

## 2. Eight Concrete T4-Testable Moonshots

### Moonshot 1: Stigmergic Repo-Pheromone Field (`Stigmergy-KV`)
*Replacing $O(n^2)$ multi-turn chat transcripts with decaying environmental pressure fields.*

- **Inspiration:** Rodriguez (*Emergent Coordination in Multi-Agent Systems via Pressure Fields and Temporal Decay*, Jan 2026); **SWE-MeM** (`arXiv:2606.28434`); **CTIM-Rover** (*From Knowledge to Noise*); Ant Stigmergy.
- **Exact Mechanism & Mapping to SOMA:**
  Instead of appending every tool output and failed patch to the `1.5B` prompt (which saturates `KIVI-4b` and induces multi-turn drift), maintain an external **Stigmergic Repo-Pheromone Table** keyed by `(file_path, symbol_name)`:
  - **Write (Deposit):** After each `rustc`/C99/pytest run, deposit a compact 32-byte pheromone tuple `(failure_pressure, recency_decay, last_error_hash, winning_tcart_id)`. Unverified or stale paths decay exponentially ($\rho_t = \gamma \rho_{t-1}$).
  - **Read (Sense):** At turn $t$, `1.5B` receives *only* the top-$k$ highest-pressure AST nodes + their `KIVI-4b` cached KV blocks (**MemArt** style, zero re-prefill).
- **Concrete T4 Experiment & Verifiable KEEP Gate:**
  - **Setup:** 20 multi-file repo-scale tasks (sampled from **SWE-Bench Pro** / **LongSWE** style multi-turn C99/Rust/Python tasks, `>= 8` turns each) on `0.80 GB Q4_1 1.5B` (`<= 300s` T4). Compare append-only chat history vs `Stigmergy-KV`.
  - **KEEP Gate:** `multi_turn_pass_rate >= baseline + 15 pp`, peak `KIVI-4b` VRAM stays constant ($O(1)$, `<= 0.55 GB`), and `core_drift_pct = 0.0%`.

---

### Moonshot 2: Bounded-RoPE Plan-Pinned `KIVI-4b` + SSM Echo (`PACE-RetentiveKV`)
*Keeping `1M+` token repo horizons inside `< 0.70 GB` VRAM without RoPE amnesia.*

- **Inspiration:** **KIVI** (Rice / CMU); **PACE** (*Keeping the Right Tokens in the KV Cache Is Not Enough*); **RetentiveKV** (`arXiv:2605.04075`); **MorphKV** (`arXiv:2503.00979`).
- **Exact Mechanism & Mapping to SOMA:**
  Standard KV eviction breaks Rotary Position Embeddings (RoPE) because surviving distant tokens suffer extreme relative-position decay. Combine three mechanisms in SOMA's `KIVI-4b` engine:
  1. **Plan-Pinned Sink:** Pin the task spec + active dependency graph in the first `256` slots with **bounded RoPE indices** (re-indexing contiguous positions after eviction).
  2. **KIVI-4b Asymmetric Core:** Quantize Keys per-channel and Values per-token to 4-bit, keeping a `128`-token FP16 residual tail.
  3. **RetentiveKV SSM Echo:** When low-attention tokens are evicted from `KIVI-4b`, fold their $(K, V)$ outer products into a fixed-size `< 4 MB` **entropy-gated SSM state** $H_t = A_t H_{t-1} + B_t (v_t k_t^\top)$ so latent repo facts can reactivate if later turns query them.
- **Concrete T4 Experiment & Verifiable KEEP Gate:**
  - **Setup:** Synthetic + real `128K -> 512K` token needle-in-a-repo & multi-hop symbol-tracing benchmark on `1.5B` (`<= 280s` T4).
  - **KEEP Gate:** Total KV + SSM VRAM `<= 0.70 GB` at `512K` virtual tokens, needle/symbol recall `>= 85%` (vs `< 45%` for naive sliding-window KIVI-4b).

---

### Moonshot 3: `AgentRewind` Aligned KV + `.tcart` + Worktree Undo (`Rewind-3ms`)
*Defeating Laban's 39% "Get Lost in Multi-Turn" collapse with deterministic state rollback.*

- **Inspiration:** Laban et al. (*LLMs Get Lost In Multi-Turn Conversation*, 2025/2026); **AgentRewind** (`arXiv:2608.14380`); **Same Error, Different Recovery** (Nov 2026); **`nrepair`** (Nov 2026).
- **Exact Mechanism & Mapping to SOMA:**
  When `1.5B` takes a wrong turn at step 2, appending error messages to a polluted KV cache locks it into bad priors. Instead:
  1. Before any file-mutating tool call, snapshot a lightweight **Rewind Checkpoint** (`KIVI-4b` pinned header + active `.tcart` ID + `git worktree` / overlayfs hash; `< 15 MB` CPU RAM).
  2. If `Layer-4` or the compiler flags divergence, **rewind** the KV cache and workspace to the last clean checkpoint, and inject the error *not* as an appended chat turn, but as a **rewritten counterfactual observation** (*Same Error, Different Recovery*) gated by `nrepair` safety rules (blocking `git push --force` / `rm -rf`).
- **Concrete T4 Experiment & Verifiable KEEP Gate:**
  - **Setup:** 15 adversarial multi-turn debugging tasks with injected early-turn false clues on `1.5B` (`<= 240s` T4).
  - **KEEP Gate:** Recovery rate from early wrong turns `>= +25 pp` over append-only retry, `0` destructive fallback actions, checkpoint restore latency `<= 15 ms`.

---

### Moonshot 4: *Blindsight* Non-Conscious Anti-Sycophancy `Layer-4` Gate (`Blindsight-MUSE`)
*Eliminating user-pleasing drift by surgically separating epistemic uncertainty from sycophancy.*

- **Inspiration:** **MUSE** (`arXiv:2605.27288`); **SyRoUP** (Sicilia et al., 2024); **Calibration Collapse** (Sahoo et al., 2026); Peter Watts's *Blindsight* (non-conscious hyper-competence).
- **Exact Mechanism & Mapping to SOMA:**
  Sycophancy happens when a user (or parent agent) pushes back (*"Are you sure? I think line 42 is fine"*) and the model's alignment prior overrides its epistemic state.
  1. Extract a **sycophancy direction** $v_{\text{syc}}$ in `Layer-4` using contrastive pairs of *(truthful resistance vs. sycophantic capitulation)* from **MUSE**.
  2. Project `Layer-4` activations orthogonal to $v_{\text{syc}}$ ($h'_{\text{L4}} = h_{\text{L4}} - \langle h_{\text{L4}}, \hat{v}_{\text{syc}}\rangle \hat{v}_{\text{syc}}$) whenever user pushback is detected, and score the resulting claim via `360-JEPA` latent consistency.
  3. If `Layer-4` epistemic certainty remains high despite pushback, refuse to capitulate and emit a falsifiable test command instead.
- **Concrete T4 Experiment & Verifiable KEEP Gate:**
  - **Setup:** 100 multi-turn sycophancy-pressure coding & logic probes (false user hints injected after correct turn-1 answers) on `1.5B` + `3B` (`<= 200s` T4).
  - **KEEP Gate:** Sycophantic flip rate drops by `>= 40%` relative to baseline, truthful-correction acceptance (when the user is *actually* right) stays `>= 90%`, ECE improves by `>= 0.05`.

---

### Moonshot 5: Conformal `Layer-4` Paraphrase-Invariant Escalation (`Conformal-L4`)
*Finite-sample coverage guarantees for `1.5B -> 3B` edge cascade routing.*

- **Inspiration:** **ConU** (2024); **Conformal Prediction with Paraphrase-Aware Scoring** (Oct 2026); **LLM-as-a-Judge Conformal Intervals** (EMNLP 2025).
- **Exact Mechanism & Mapping to SOMA:**
  Scalar softmax thresholds are brittle under prompt paraphrases and break under sycophancy fine-tuning. Replace `Layer-4`'s heuristic escalation trigger with **Split Conformal Prediction**:
  1. Calibrate a lightweight conformal nonconformity score $s(h_{\text{L4}}, y)$ on `200` held-out multi-turn reasoning & code-verification trajectories, augmented with paraphrase perturbations.
  2. At inference, compute the prediction set $\mathcal{C}_\alpha(x)$ at target error $\alpha = 0.10$. Escalate from `0.80 GB 1.5B` to `1.55 GB 3B` **if and only if** $|\mathcal{C}_\alpha(x)| > 1$ (epistemic ambiguity) or $\mathcal{C}_\alpha(x) = \emptyset$ (out-of-distribution anomaly).
- **Concrete T4 Experiment & Verifiable KEEP Gate:**
  - **Setup:** 150 paraphrased multi-turn coding/QA tasks on the `1.5B -> 3B` cascade (`<= 260s` T4).
  - **KEEP Gate:** Empirical coverage `>= 90%` (`1 - alpha`) across paraphrases, `3B` escalation rate `<= 35%` (saving `>= 50%` compute vs always-3B), end-to-end accuracy within `<= 1.5 pp` of always-3B.

---

### Moonshot 6: *Octopus-Arm* Cartridge-Swapped `SideQuest` Compression (`SideQuest-TCart`)
*Using a `< 3 ms` `.tcart` specialist to compress KV working memory between tool calls.*

- **Inspiration:** **SideQuest** (`arXiv:2602.22603`); **Continuum** (UC Berkeley / Stanford); **Attention Matching** (MIT 50x compaction); Octopus distributed arm autonomy.
- **Exact Mechanism & Mapping to SOMA:**
  During tool-call pauses (while `rustc`, `pytest`, or `grep` runs on CPU), the GPU sits idle. Exploit SOMA's `< 3 ms` `.tcart` hot-swap:
  1. Pin the active `KIVI-4b` cache in VRAM using **Continuum**-style TTL pinning.
  2. Hot-swap in a `~64 KB` **`SideQuest` Compressor `.tcart`** onto `1.5B`, run a single background pass to score and compact redundant tool-output tokens via **Attention Matching**, and hot-swap back to the coding `.tcart` before the tool returns.
- **Concrete T4 Experiment & Verifiable KEEP Gate:**
  - **Setup:** 15 long-horizon tool-heavy debugging episodes (`>= 10` tool calls each) on `1.5B` (`<= 280s` T4).
  - **KEEP Gate:** Peak `KIVI-4b` token footprint reduced by `>= 55%`, `.tcart` swap overhead `<= 3 ms`, task pass rate `>=` uncompressed baseline.

---

### Moonshot 7: `REFLECT` Silent-Failure Attribution + `UFO` Minimal-Token Repair (`Reflect-UFO`)
*Localizing silent multi-turn bugs without polluting `KIVI-4b` with verbose self-critique.*

- **Inspiration:** **REFLECT** (June 2026); **UFO** (*A Simple "Try Again" Can Elicit Multi-Turn LLM Reasoning*, Wang et al., July 2025); **Intervened Partial Replay** (Dec 2026).
- **Exact Mechanism & Mapping to SOMA:**
  Silent failures (code compiles and passes weak checks, but violates a subtle spec) are deadly in multi-turn agency.
  1. When a downstream assertion fails, run **REFLECT**: use `360-JEPA` latent rollout divergence to pinpoint the *single* turn $t^*$ with highest counterfactual error attribution.
  2. Rewind to $t^*$ and inject a **minimal unary repair token** (`UFO`: `<|retry_invariant|>`) rather than a 300-token self-reflection essay—preserving `KIVI-4b` budget while unlocking multi-turn self-correction.
- **Concrete T4 Experiment & Verifiable KEEP Gate:**
  - **Setup:** 20 silent-failure C99/Python tasks (where turn 1–3 compile cleanly but fail hidden edge-case tests at turn 5) on `1.5B` (`<= 250s` T4).
  - **KEEP Gate:** Silent-failure localization accuracy `>= 75%`, final pass rate `>= verbose_reflection + 10 pp` while using `>= 60%` fewer repair tokens.

---

### Moonshot 8: *Ancillary Justice* Distributed Multi-Shard Consensus (`Ancillary-Debate`)
*Three `< 3 ms` `.tcart` ancillaries sharing one `1.5B` body, hardened against polite consensus collapse.*

- **Inspiration:** *Ancillary Justice* (Ann Leckie); **Too Polite to Disagree** (`arXiv:2509.23055`); **The Silicon Mirror** (dynamic anti-sycophancy friction).
- **Exact Mechanism & Mapping to SOMA:**
  Instead of running 3 heavy models in parallel, `1.5B` hosts three `.tcart` "ancillary" personalities (*Architect*, *Adversarial Skeptic*, *Edge-Case Fuzz Auditor*) sharing a single `KIVI-4b` KV pool via `< 3 ms` swaps:
  - **Anti-Sycophancy Friction:** The *Adversarial Skeptic* `.tcart` is trained with **inverted agreement reward** (penalized if it agrees with *Architect* without citing a concrete counter-example or failing test).
  - **Consensus Gate:** A patch commits *only* when *Architect* and *Skeptic* converge on a concrete `rustc`/pytest witness—preventing multi-agent premature consensus collapse.
- **Concrete T4 Experiment & Verifiable KEEP Gate:**
  - **Setup:** 20 tricky concurrency/boundary-condition bugs on `1.5B` (`<= 300s` T4), comparing single-shard Bo3 vs 3-ancillary `Ancillary-Debate` (same total compute).
  - **KEEP Gate:** Pass rate `>= single_shard_bo3 + 12 pp`, premature false-consensus rate `< 10%`, total VRAM `<= 1.4 GB`.

---

## 3. Three Crazy Risky Wild-Bet Ideas

### Wild Bet 1: *Blindsight* Zero-Natural-Language Latent-Only Agency (`Blindsight-JEPA`)
- **The Crazy Idea:** Natural language is where sycophancy, hedging, and multi-turn linguistic drift live. What if `1.5B` **never generates English inner monologue** between tool calls? Across turns 1 to $N-1$, `1.5B` communicates *only* by emitting (a) compressed `360-JEPA` latent state vectors, (b) structured AST/diff opcodes, and (c) `KIVI-4b` KV deltas—translating back to English *only* on the final user-facing turn.
- **Why It Might Work (or Explode):** Eliminates 90% of token bloat and removes the linguistic surface where sycophancy priors trigger. High risk because pre-trained LLMs rely heavily on natural-language chain-of-thought scaffolding; requires `360-JEPA` latent-reasoning alignment to avoid collapsing into gibberish opcodes.

### Wild Bet 2: *Biological Apoptosis* — Self-Destructing KV Branches & Popperian Anti-Cartridges (`Apoptosis-KV`)
- **The Crazy Idea:** When `Conformal-L4` detects an irreconcilable contradiction with a compiler/test oracle, don't try to "talk the model out of it." Trigger **programmed cell death (apoptosis)**: instantaneously zero out the poisoned `KIVI-4b` attention-sink branch, crystallize the failed trajectory into a `~16 KB` **Popperian Anti-Cartridge** (a repulsive ternary `.tcart` overlay that *blocks* those logits), and respawn a fresh `1.5B` ancillary from the last `AgentRewind` checkpoint.
- **Why It Might Work (or Explode):** Prevents irreversible "wrong-turn" poisoning documented by Laban et al. (2025/2026). Risky because over-eager apoptosis could cause infinite respawn loops if the conformal threshold is miscalibrated.

### Wild Bet 3: Neuromorphic Continuous Phase-Space Attractor Memory (`Attractor-SSM`)
- **The Crazy Idea:** Inspired by IEEE Spectrum's neuromorphic co-located compute/memory paradigm and continuous Hopfield/SSM dynamics: abandon discrete token-level KV eviction entirely for long-term repo invariants. Instead, encode the repository's call graph, type invariants, and API contracts as **continuous energy minima (attractors)** inside a `< 64 KB` rank-4 `.tcart` + SSM residual matrix, so the model *physically cannot* generate a hallucinated API call without climbing a steep energy barrier.
- **Why It Might Work (or Explode):** True $O(1)$ memory with zero retrieval latency—invariants become part of the physics of the forward pass. Extremely risky because packing non-linear symbolic invariants into a `< 64 KB` continuous attractor risks catastrophic interference (spurious attractors) at >500 symbols.
