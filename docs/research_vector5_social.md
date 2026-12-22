# Research Vector 5: Social Interaction, Theory of Mind & Multi-Agent Epistemics for SOMA

> **Target Architecture:** SOMA (`< 2 GB` edge cascade: `0.80 GB 1.5B` $\rightarrow$ `1.55 GB 3B` `Q4_1` + Block-Hadamard, `1.58-bit` / `SOMA4BC1` `< 125–250 KB` swappable cartridges, `< 3 ms` GPU hot-swap, `360-JEPA-C` visible-token transport, `Layer-4 Epistemic Gate` `863 ns/tok`, `O(1)` KIVI-4b KV cache, `Procrustes` Joint Mind Meld, `Null-Space DPO` `k=160`).  
> **Scope:** Deep cross-disciplinary synthesis across cognitive neuroscience, psychology, evolutionary biology, cybernetics, game theory, philosophy, and frontier AI/arXiv/GitHub—culminating in **8 concrete, T4-verifiable Moonshots (`SOC-M1`–`SOC-M8`)**.

---

## 1. Deep-Dive Landscape Synthesis

### 1.1 Cognitive Neuroscience & Psychology
* **Mirror Neurons as Predictive Social Coding (Kilner, Friston, & Frith, 2007):** Rather than passive "direct matching" imitations, the mirror neuron system implements hierarchical **predictive coding**. Higher cortical areas generate top-down predictions about another agent's *intentions/goals*, predicting expected kinematics; bottom-up sensory mismatches produce **prediction errors** that iteratively update inferred latent intentions.
* **Gricean Pragmatics & Rational Speech Act (RSA) (Frank & Goodman, *Science* 2012; *CRSA*, EMNLP 2025 `arXiv:2507.14063`; *CodeRSA*, 2025–2026):** Communication is a recursive Bayesian game over Grice's Cooperative Principle (Quantity, Quality, Relevance, Manner). A Literal Listener ($L_0$) maps utterances to world states; a Pragmatic Speaker ($S_1$) selects utterances maximizing informativeness minus utterance cost; a Pragmatic Listener ($L_1$) inverts $S_1$ via Bayes' rule. Recent **Collaborative RSA (CRSA)** extends this to multi-turn dialogue using rate-distortion theory when *both* agents hold private information, while **CodeRSA** applies pragmatic reranking to ambiguous NL-to-code synthesis.
* **Recursive Theory of Mind (Level-$k$) & Dunbar's Social Brain Hypothesis:** Human mentalizing (*"I think that you think that she thinks..."*) hits a biological ceiling around **4th–5th order intentionality**. Robin Dunbar's **Social Brain Hypothesis** shows this finite cognitive budget forces human networks into a fractal concentric topology scaling by $\sim 3\times$ (**5** support clique $\rightarrow$ **15** sympathy group $\rightarrow$ **50** affinity group $\rightarrow$ **150** Dunbar's number), where recursive ToM depth and tracking bandwidth decay gracefully with social distance.
* **Affective Attunement & Interoceptive Predictive Coding (Anil Seth's EPIC; Ruth Feldman's Biobehavioral Synchrony):** Emotion and empathy are not static label classification; they are **co-regulatory predictive loops**. Under interoceptive predictive coding, agents minimize relational prediction error by locking onto a partner's temporal rhythm, prosody, and micro-corrections (biobehavioral synchrony).

### 1.2 Game Theory, Evolutionary Biology & Cybernetics
* **Schelling Focal Points & Epistemic Asymmetry (*Beyond Sally-Anne* / `EAST`, `arXiv:2607.11363`):** Classic false-belief tests (Sally-Anne) are saturated and contaminated. Functional ToM requires identifying **epistemic Schelling points**—suppressing private knowledge ("curse of knowledge" / egocentric projection) to coordinate on *mutually* salient focal points under asymmetric information.
* **Signaling Theory & Cybernetics (Zahavi, 1975; Ashby, 1956):** In biological signaling, "cheap talk" collapses into noise whenever senders can bluff at zero cost. **Zahavi's Handicap Principle** proves honesty requires **cost-asymmetry** (a metabolic/fitness handicap only high-quality signalers can afford). Bridged to **Ashby's Law of Requisite Variety** (*"only variety can destroy variety"*), a costly handicap acts as a structural variety filter that prevents dishonest/low-fitness agents from flooding the communication channel.
* **Active Inference of Other Minds (*Factorised Active Inference*, `arXiv:2411.07362`):** Agents maintain **factorized generative models** explicitly decoupling *self* hidden states from *other* hidden states, performing tree-based **sophisticated inference** to minimize joint expected free energy in non-stationary iterated games without centralized planners.
* **Biological Swarm Protocols:**
  * **Stigmergy (*SwarmWorld*):** Indirect coordination via persistent traces in a shared environment/scratchpad rather than $O(N^2)$ message-passing.
  * **Quorum Sensing:** Distributed phase-transition triggered when independent signal density crosses a threshold—preventing premature commitment or infinite deliberation.
  * **Trophallaxis & *Physarum* (Slime Mold):** Local peer-to-peer transfer of compressed state/nutrients and rhythmic pruning of low-yield network paths.

### 1.3 Philosophy of Intersubjectivity
* **Dennett's Intentional Stance:** Functionalist criterion—if modeling a system as having beliefs/desires yields superior predictive power, it *functionally* possesses an intentional stance.
* **Merleau-Ponty's Embodied Intersubjectivity:** Intersubjectivity is pre-reflective temporal and sensorimotor coupling (*corps propre*), not detached symbolic deduction—grounding why real-time latency/tempo matters for social attunement.
* **Habermas's Communicative Action:** Genuine communication rests on redeemable **validity claims** (truth, rightness, sincerity) rather than sycophantic consensus—warning against RLHF models that optimize user-pleasing agreement over truth.

### 1.4 Recent AI / arXiv / GitHub Ecosystem
* **Multi-Agent ToM Benchmarks:**
  * [`zhchen18/ToMBench`](https://github.com/zhchen18/ToMBench) (ACL 2024): 8 ToM tasks, 31 social cognition abilities, bilingual, leakage-resistant.
  * [`skywalker023/fantom`](https://github.com/skywalker023/fantom): Multi-party conversational ToM with dynamic information asymmetry (agents joining/leaving).
  * `OpenToM`: Long-narrative N-ToM with explicit personality traits, intentions, and multi-hop accessibility.
  * `Hi-ToM`: Higher-order recursive ToM ($k=1 \dots 4$), exposing sharp LLM collapse above order 2.
  * `EAST` (`arXiv:2607.11363`): Two-player dialogue Epistemic Asymmetry Schelling Task.
* **Latent & Activation Communication:**
  * *Communicating Activations Between Language Model Agents* (`arXiv:2501.14082`): Injecting intermediate residual-stream activations across agents yields up to `+27%` reasoning gains at `< 1/4` the compute of text debate.
  * *CacheFuse*: Training-free KV-cache fusion achieving `12.2×` TTFT reduction.
  * *Latent Communication Between Language Model Agents* (`arXiv:2607.14103`): Compares dense latents, SAE sparse codes, and Procrustes cross-architecture alignment against lossy text serialization.
* **User-Intent Latent Modeling & Orthogonal Adapter Steering:**
  * `O-LoRA` / `OLoRA` / `SOAR`: Enforcing subspace orthogonality (QR/Lie/Gram-Schmidt) so style/persona adapters never corrupt core reasoning subspaces.
  * `PRISM` (Intent-based Persona Routing & Dual-Memory Self-Evolving Framework, 2026) and `HyperTrace` (Sep 2026): Particle-filtering latent user preference hypotheses across turns.

---

## 2. Unexpected Cross-Disciplinary Connections

1. **Zahavi's Handicap Principle $\times$ Ashby's Law of Requisite Variety $\times$ SOMA's Speculative Cascade:**
   In multi-agent LLM swarms and user-facing assistants, sycophancy and confident hallucination are **cheap-talk equilibria**—the model pays zero extra compute to bluff. By forcing high-confidence assertions to pay a *computational handicap* (adversarial counterfactual check + JEPA consistency + executable micro-test), we turn Zahavi's biological handicap into an **Ashby variety filter** that makes bluffing mathematically unprofitable.
2. **Dunbar's Concentric Layers (5 / 15 / 50 / 150) $\times$ LoRA Rank Saturation:**
   SOMA's `MB-086` already probes rank-saturation of orthogonal cartridges in `d=2048` (`3B`). Dunbar's scaling law ($\times 3$ per tier) gives the exact mathematical topology for **cognitive rank allocation**: reserve expensive recursive ToM + high-rank (`r=8`) capacity for the inner `≤ 5` active collaborators, `r=4` ternary for the `15` sympathy skills, and `1.58-bit` `mmap` stigmergic lookup for the `50+` outer pool.
3. **Gricean RSA / CRSA $\times$ SOMA's `1.5B -> 3B` Cascade:**
   Standard speculative decoding treats `1.5B` as a dumb drafter and `3B` as an oracle verifier. Under **RSA**, `1.5B` is the **Literal Listener ($L_0$)**—an ultra-fast, literal semantic baseline—while `3B` is the **Pragmatic Speaker/Listener ($S_1 / L_1$)** that uses $L_0$ as a counterfactual mirror to resolve ambiguity and strip bloat.
4. **Feldman's Biobehavioral Synchrony $\times$ `Layer-4 Epistemic Gate` (`863 ns/tok`):**
   Affective attunement is not sentiment classification; it is **phase-locking temporal prediction error**. SOMA's sub-microsecond Layer-4 gate + `360-JEPA` predictor can track conversational cadence and correction-surprise as an interoceptive homeostatic signal, dynamically tuning verbosity and think-depth.
5. **Insect Stigmergy & Quorum Sensing $\times$ `O(1)` KIVI-4b KV Cache:**
   Instead of $N$ agents burning context windows chatting in English, `1.5B` micro-agents with `125 KB` cartridges can read/write a **shared `O(1)` KIVI-4b latent scratchpad** (stigmergy) and halt deliberation the moment `360-JEPA` residual cosine crosses a **quorum threshold**—handing a single clean state to `3B`.

---

## 3. Eight Concrete Moonshots & Wild Bets for SOMA (`SOC-M1` – `SOC-M8`)

All experiments below are designed for **Tesla T4 (16 GB VRAM)** using SOMA's `< 2 GB` `0.80 GB 1.5B` + `1.55 GB 3B` (`Q4_1`) stack, `SOMA4BC1` cartridges, and frozen preregistered `KEEP | KILL` gates.

---

### `SOC-M1`: RSA-Cascade (`1.5B` Literal Listener $L_0$ $\times$ `3B` Pragmatic Reranker $S_1/L_1$)
* **Cross-Disciplinary Inspiration:** Gricean Pragmatics + Rational Speech Act (`Frank & Goodman 2012`), `CRSA` (`arXiv:2507.14063`), `CodeRSA` (2025), and Kilner-Friston-Frith predictive social coding.
* **Exact Mechanism & Mapping to SOMA:**
  Invert the standard `1.5B -> 3B` speculative hierarchy for ambiguous prompts. When `Layer-4 Epistemic Gate` detects high literal ambiguity (entropy $H > \tau_{\text{ambig}}$), `3B` (equipped with a `~125 KB` Pragmatic-RSA cartridge) generates $K=4$ distinct candidate interpretations/patches $\{m_1 \dots m_4\}$. Instead of naive majority vote, `1.5B` acts as the **Literal Listener ($L_0$)**, scoring the counterfactual literal reconstruction $P_{L_0}(u \mid m_k)$ under a rate-distortion length penalty:
  $$\text{Score}(m_k) = \alpha \log P_{L_0}(u \mid m_k) - \lambda \, |m_k| + \log P_{3B}(m_k \mid u)$$
  This selects the candidate that is maximally informative to a literal listener while respecting Grice's Maxim of Manner (brevity). Easy/unambiguous prompts bypass `3B` via `1.5B` early-exit.
* **Concrete T4 Experiment:**
  Benchmark on 60 ambiguous NL-to-Code (`CodeRSA`-style underspecified Python/Rust specs) + `FANToM` pragmatic resolution tasks on T4 (`< 4 GB` peak VRAM). Compare (1) `3B` greedy, (2) `3B` naive Bo4, and (3) `RSA-Cascade` ($L_0=`1.5B`$, $S_1=`3B`$).
* **Verifiable `KEEP` Gate:**
  `>= +12 pp` exact pass@1 over `3B` naive Bo4 at matched `3B` forward budget, `<= 1.25×` wall-clock latency vs `3B` greedy, and Core PPL drift `<= +0.15%`.

---

### `SOC-M2`: Zahavi-Ashby Costly Signaling Gate (Anti-Sycophancy & Trust Filter)
* **Cross-Disciplinary Inspiration:** Zahavi's Biological Handicap Principle (1975) + Ashby's Law of Requisite Variety (1956) + Habermas's Communicative Action (validity claims over sycophancy).
* **Exact Mechanism & Mapping to SOMA:**
  Eliminate cheap-talk bluffing and sycophancy by imposing a **computational handicap** on high-confidence assertions. Whenever `3B` is about to emit an agreement or high-confidence claim under user pressure or conflicting context, a `Zahavi Gate` forces the claim to survive two asymmetric costs: (1) a `1.5B` **adversarial counterfactual probe** (negating the user's premise) and (2) a `360-JEPA` latent consistency check (`cos(z_claim, z_probe)`) or deterministic micro-check (`rustc`/`sqlite3`/`python` when code is present). Only claims that remain invariant under the metabolic handicap are emitted; bluffs collapse and trigger a calibrated pushback.
* **Concrete T4 Experiment:**
  Evaluate on 100 adversarial sycophancy & false-premise coding/reasoning prompts (user asserts buggy code is valid or nudges toward a false belief) + 50 `ToMBench` false-belief items on T4. Paired controls: `3B` pristine vs. `3B` + prompt-only anti-sycophancy vs. `3B` + Zahavi-Ashby Gate.
* **Verifiable `KEEP` Gate:**
  Sycophancy / false-agreement rate drops `>= 40%` vs `3B` baseline, true-premise acceptance remains `>= 95%`, and mean `E[TTCA]` overhead is `< +15%`.

---

### `SOC-M3`: Epistemic Schelling Point (`EAST`) Latent Mind-Meld Without Text
* **Cross-Disciplinary Inspiration:** Schelling Focal Points + *Beyond Sally-Anne* (`EAST`, `arXiv:2607.11363`) + *Communicating Activations* (`arXiv:2501.14082`) + SOMA's `Joint Mind Meld` (`P8-2`).
* **Exact Mechanism & Mapping to SOMA:**
  Two SOMA agents (`1.5B` or `3B`) hold asymmetric private information (e.g., Agent A holds API/schema invariants; Agent B holds failing test logs). Instead of slow, lossy English debate (which suffers from egocentric projection), Agent A extracts its **Layer-16 `360-JEPA`-aligned residual summary + `O(1)` KIVI-4b KV slice** (`< 4 KB`), applies a **factorized mutual-vs-private mask** (suppressing unshared private surface tokens to isolate the epistemic Schelling point), and injects it into Agent B via SOMA's `Procrustes` bridge in `< 45 ms`.
* **Concrete T4 Experiment:**
  40 two-agent asymmetric-context coordination tasks (adapted `EAST` dialogue coordination + split-context Rust/Python bug-fix pairs) on T4. Compare (1) single-agent concatenated oracle (upper bound), (2) 3-turn text debate, and (3) Procrustes-JEPA Latent Mind-Meld.
* **Verifiable `KEEP` Gate:**
  `>= +15 pp` coordination/task pass@1 over 3-turn text debate, `>= 4×` fewer generated communication tokens, and `< 50 ms` meld latency.

---

### `SOC-M4`: Dunbar-Tiered Cartridge Swarm (5 / 15 / 50 Rank-Scaled Intentionality)
* **Cross-Disciplinary Inspiration:** Robin Dunbar's Social Brain Hypothesis concentric layers (5, 15, 50, 150) + recursive intentionality limits + *Factorised Active Inference* (`arXiv:2411.07362`).
* **Exact Mechanism & Mapping to SOMA:**
  Organize SOMA's 41+ skill cartridges into a **Dunbar cognitive hierarchy** on `1.55 GB 3B` (`d=2048`) to prevent rank-interference (`MB-086`) and context bloat:
  1. **Inner Clique (`≤ 5` active skills):** `r=8` cartridges with explicit **Level-2 ToM cross-conditioning** (each skill attends to the other 4 skills' epistemic state summaries).
  2. **Sympathy Group (`≤ 15` skills):** `r=4` ternary `1.58-bit` cartridges swapped dynamically via centroid cosine routing (`2.35 ms`).
  3. **Outer Affinity Pool (`50+` skills):** `< 125 KB` `mmap`-resident dormant binaries (`< 1 ms` cold load), queried only via `16-byte` stigmergic `Want-List` deficit vectors with zero ToM overhead.
* **Concrete T4 Experiment:**
  40 composite multi-domain tasks requiring 3–5 collaborating skills per task (drawn from Rust, Python, SQL, Math, and Voice/DSP) on T4. Compare (1) naive flat-merge of all skills, (2) flat 5-agent text swarm, and (3) Dunbar-tiered `r=8 / r=4 / 1.58-bit` hierarchy.
* **Verifiable `KEEP` Gate:**
  `>= +10 pp` multi-skill composition pass@1 over flat-merge, Core PPL drift `<= +0.20%`, and peak VRAM `<= 1.80 GB` (excluding eval harness).

---

### `SOC-M5`: Style-Intent Orthogonal User Cartridge (`O-LoRA` + `HyperTrace` Particle Filter)
* **Cross-Disciplinary Inspiration:** `O-LoRA` / `SOAR` subspace orthogonality + `PRISM` intent-conditioned routing + `HyperTrace` particle-filtered preference tracking + Dennett's Intentional Stance.
* **Exact Mechanism & Mapping to SOMA:**
  Maintain a live, session-local **User-Intent & Style `.soma_cart` (`< 64 KB`, `r=2`)** constrained strictly to the **orthogonal complement** of SOMA's Core and Task-Skill subspaces (`U_user ⊥ U_core ∪ U_skill` via Gram-Schmidt + `k=160` null-space projection). Across turns, a `HyperTrace`-style particle filter (5 latent user hypotheses scored by `1.5B` log-likelihood) updates the user's implicit preference/expertise vector (e.g., terse systems expert vs. step-by-step learner, preferred idioms) and folds the orthogonal `r=2` user cartridge in `< 3 ms`—personalizing behavior with **zero** interference to coding/math weights.
* **Concrete T4 Experiment:**
  50 multi-turn implicit-preference sessions (`PRISM` / `PersonaMem`-style) interleaved with 24 unseen Rust/Python coding tasks on T4. Compare `3B` pristine vs. in-context prompt persona vs. Orthogonal User Cartridge.
* **Verifiable `KEEP` Gate:**
  `>= +20 pp` implicit preference alignment accuracy over zero-shot prompting, `<= 1` task regression (`0.00 pp` target) on interleaved Rust/Python pass@1, and `< 5 ms` per-turn update/fold.

---

### `SOC-M6`: Affective Attunement & Biobehavioral Synchrony Pacer (Interoceptive JEPA Loop)
* **Cross-Disciplinary Inspiration:** Anil Seth's Interoceptive Predictive Coding (EPIC) + Ruth Feldman's Biobehavioral Synchrony + Merleau-Ponty's pre-reflective temporal coupling.
* **Exact Mechanism & Mapping to SOMA:**
  Replace discrete emotion classification with a continuous **synchrony prediction-error loop**. SOMA's `Layer-4 Epistemic Gate` + `360-JEPA` predictor tracks turn-to-turn user cadence, prompt entropy, edit/rejection rate, and (when audio is present) acoustic $F_0$/speech-rate deltas. A spike in interoceptive prediction error (indicating user frustration, cognitive overload, or misalignment) triggers an immediate homeostatic policy shift: tightening `EpistemicChimeraGate` think-budget, switching from verbose explanation to surgical 1-diff rescue, and matching user tempo.
* **Concrete T4 Experiment:**
  60 simulated multi-turn interactive debugging trajectories on T4 with adversarial mid-session user-state pivots (e.g., patient explorer $\rightarrow$ frustrated/impatient expert giving terse, noisy corrections). Compare static-policy `3B` vs. Interoceptive Synchrony Pacer.
* **Verifiable `KEEP` Gate:**
  `>= 25%` reduction in turns-to-verified-fix (`E[TTCA_turns]`) and `>= +15 pp` recovery rate after user-frustration pivot vs. static-policy `3B`.

---

### `SOC-M7`: Stigmergic KIVI-Scratchpad & Quorum-Sensing Swarm Termination
* **Cross-Disciplinary Inspiration:** Insect **Stigmergy** (*SwarmWorld*), Bacterial **Quorum Sensing**, and *Physarum* slime-mold path pruning.
* **Exact Mechanism & Mapping to SOMA:**
  Eliminate $O(N^2)$ multi-agent chat streams. Spawn $N=4$–$8$ parallel `1.5B` micro-agents with distinct `125 KB` specialist cartridges that **never exchange text**. Instead, they read/write a **shared `O(1)` KIVI-4b Stigmergic Scratchpad** (compressed latent pheromone traces + candidate diff hashes). A **Quorum-Sensing Kernel Density Gate** monitors pairwise cosine similarity of the `1.5B` `360-JEPA` residual states: the instant $k \ge 3$ independent agents converge past quorum $\theta_q$, deliberation terminates immediately, pruning diverging branches (*Physarum*) and routing the consensus latent to `3B` for single-pass verification.
* **Concrete T4 Experiment:**
  40 hard multi-bug Rust/Python tasks on T4 comparing (1) sequential `3B` Bo8, (2) 4-agent full text-debate swarm, and (3) `1.5B` Stigmergic KIVI + Quorum-Sensing swarm.
* **Verifiable `KEEP` Gate:**
  Matches or exceeds `3B` Bo8 pass@1 (`>= +0 pp`) with `>= 40%` lower `E[TTCA]` wall-clock time and `>= 60%` fewer generated tokens than the 4-agent text-debate swarm.

---

### `SOC-M8`: Level-$k$ Recursive ToM Cartridge (`Hi-ToM` / `Factorised Active Inference` Distillation)
* **Cross-Disciplinary Inspiration:** Level-$k$ Cognitive Hierarchy + *Factorised Active Inference* (`arXiv:2411.07362`) + `Hi-ToM` / `OpenToM` benchmarks.
* **Exact Mechanism & Mapping to SOMA:**
  Small `1.5B/3B` models collapse at Level-2+ recursive ToM (*"A thinks B thinks C..."*) because attention heads entangle self-beliefs and other-beliefs. Forge a dedicated **`< 150 KB` Level-$k$ ToM `.soma_cart`** via `Null-Space DPO` (`k=160`) from `14B`/`32B` teacher trajectories, paired with **Explicit Epistemic Slot-Partitioning** in SOMA's `O(1)` KIVI-4b cache (`[SELF]`, `[OTHER_1]`, `[OTHER_2]`, `[MUTUAL]`). During inference, `360-JEPA` visible-token rollout executes $k=1 \to 2 \to 3$ factorized belief updates before emitting the final answer.
* **Concrete T4 Experiment:**
  Evaluate on family-disjoint held-out splits of `Hi-ToM` (orders 1–4), `OpenToM`, and `ToMBench` on `1.55 GB Q4_1 3B` on T4. Paired controls: `3B` pristine, `3B` + chain-of-thought prompt, and `3B` + Level-$k$ ToM Cartridge + Epistemic KV Partitioning.
* **Verifiable `KEEP` Gate:**
  `>= +18 pp` accuracy on Level-2 & Level-3 ToM tasks over `3B` + CoT baseline, Core coding/math PPL drift `<= +0.10%`, and cartridge size `<= 150 KB`.

---

## 4. Summary Priority Matrix (ROI vs. Wildness)

| ID | Moonshot | Primary SOMA Primitive | Expected ROI / Bottleneck Crushed | T4 Feasibility |
| :--- | :--- | :--- | :--- | :--- |
| **`SOC-M1`** | **RSA-Cascade ($L_0 \times S_1$)** | `1.5B -> 3B` + `Layer-4 Gate` | Turns `1.5B` into a pragmatic mirror; crushes underspecified prompt failures | High (`< 4 GB` VRAM) |
| **`SOC-M2`** | **Zahavi-Ashby Costly Gate** | `1.5B` probe + `360-JEPA` + micro-test | Eliminates sycophancy & cheap-talk bluffing via compute handicap | High (`< 3 GB` VRAM) |
| **`SOC-M3`** | **EAST Latent Mind-Meld** | `Procrustes` + `KIVI-4b` + `360-JEPA` | `4×+` token reduction & higher accuracy in asymmetric multi-agent tasks | High (`< 4 GB` VRAM) |
| **`SOC-M4`** | **Dunbar 5/15/50 Swarm** | `r=8 / r=4 / 1.58-bit` cartridges | Prevents rank saturation in 41+ skill composition at `<= 1.8 GB` VRAM | High (`< 2 GB` VRAM) |
| **`SOC-M5`** | **Orthogonal User Cartridge** | `k=160` Null-Space + `r=2` `< 64 KB` | Zero-interference live personalization (`< 3 ms` swap) | High (`< 2 GB` VRAM) |
| **`SOC-M6`** | **Biobehavioral Synchrony Pacer** | `Layer-4 Gate` + `360-JEPA` tempo | Cuts multi-turn debugging frustration & `E[TTCA_turns]` by `>= 25%` | Medium-High |
| **`SOC-M7`** | **Stigmergic KIVI + Quorum** | Shared `KIVI-4b` + `1.5B` swarm | Replaces $O(N^2)$ text debate with `O(1)` latent quorum termination | High (`< 4 GB` VRAM) |
| **`SOC-M8`** | **Level-$k$ ToM Cartridge** | `Null-Space DPO` + KV Epistemic Slots | Breaks the Level-2+ recursive ToM collapse wall in `3B` | High (`< 3 GB` VRAM) |
