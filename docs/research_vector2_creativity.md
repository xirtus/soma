# Vector 2: Creativity & Divergent Synthesis — Deep Research & SOMA Moonshots

**Date:** 2026-12-18  
**Target Architecture:** Project SOMA (`<2 GB` `1.5B → 3B` `Q4_1` / `1.58-bit` ternary spines, `.soma_cart` / `.craft` Super-Cartridges, Universal Skill Genome `ΔW = Σ c_i D_i`, `360-JEPA` latent space, Neural Chords, `EpistemicChimeraGate`, `CoT-Proxy` Sleep)  
**Methodological Standard:** Every moonshot below is constrained by SOMA's falsification discipline (`SOMA_EVOLUTION_STRATEGY_DEC15.md`): paired controls, family-disjoint held-out panels (`N >= 100–200`), exact/executable verifier gates (`rustc --test`, AST/math verifiers), and T4-feasible compute budgets—no 12-item saturation traps or proxy-only claims.

---

## 1. Cross-Disciplinary Literature Synthesis

### 1.1 Cognitive Science, Neuroscience, Cybernetics & Philosophy

| Pillar | Core Principle & Key References | Why Standard LLMs Fail Here | SOMA Architectural Leverage |
| :--- | :--- | :--- | :--- |
| **Koestler's *Bisociation*** | Arthur Koestler (*The Act of Creation*, 1964): creativity is the collision of two habitually incompatible "matrices of thought" at a shared structural pivot. Recent AI operationalizations (*Ground, Iterate, Trace*, arXiv; *From Theory to Protocol*, arXiv) formalize bisociation via structural de-labeling, ghost extraction, and collision matrices. | Autoregressive LLMs blend *surface* statistics within a single high-probability frame; naive prompting produces shallow wordplay rather than deep structural synthesis. | SOMA's **orthogonal subspace fusion** (`P11-1`: `19.7 ms` cross-domain polymath fusion) and **Universal Skill Genome** (`MB-111`) allow *algebraic bisociation* of distant skill matrices directly in weight space. |
| **Boden's Triad (*Combinatorial, Exploratory, Transformational*)** | Margaret Boden: *combinatorial* (novel juxtapositions), *exploratory* (mapping boundaries of fixed rules), and *transformational* (mutating/dropping axioms so previously unthinkable thoughts become thinkable; formalized via DAG/axiom-shift models on arXiv). | RLHF/SFT locks models into *exploratory* search inside a narrow "ChatGPTese" conceptual space; standard decoding cannot drop an entrenched axiom. | Ternary `{-1, 0, +1}` Super-Cartridges + `360-JEPA` concept-space interventions let SOMA temporarily *mask or invert* specific basis axioms (`α < 0` vaccine / subspace ablation) to induce transformational shifts. |
| **Gentner's *Structure-Mapping Theory (SME)*** | Dedre Gentner: true analogy transfers *deep relational/causal structure* while ignoring *surface/perceptual similarity* (*Semantic Structure-Mapping in LLM and Human Analogical Reasoning*, arXiv; *Enhancing Structural Mapping with LLM-derived Abstractions*, arXiv). | Small `1.5B–3B` models are easily seduced by "near disanalogies" (shared keywords, wrong causal graph). | `360-JEPA` predicts abstract latent dynamics rather than surface tokens, providing a natural substrate for relational invariance decoupled from lexical surface form. |
| **DMN vs. ECN Dynamic Switching** | Network neuroscience (multi-center fMRI & iEEG): creativity is predicted by **dynamic switching** between the *Default Mode Network* (DMN: spontaneous associative generation) and *Executive Control Network* (ECN: constraint checking), mediated by the *Salience Network* (anterior insula / dACC), following an **inverted-U** switching curve. | Standard LLM inference is stuck in one static regime (either low-temp rigid ECN or high-temp incoherent DMN). | SOMA already has `0.5B` draft + `3B` verifier + `EpistemicChimeraGate` + `LoopBreaker`—an exact cybernetic equivalent of DMN, ECN, and the Salience Network. |
| **Stochastic Resonance (SR)** | Physics/neuroscience (*Stochastic resonance neurons in ANNs*, arXiv; *On the stochastics of human and artificial creativity*, arXiv): in nonlinear bistable systems, an optimal level of **colored (1/f pink) noise** amplifies sub-threshold signals over activation barriers. | `Q4_1` quantization and greedy decoding crush weak, non-obvious associations inside deep attractor basins ("Artificial Hivemind" mode collapse). | Injecting calibrated `1/f` noise into `360-JEPA` latent states or early residual streams rescues sub-threshold relational signals without corrupting downstream token syntax. |
| **Ashby's *Homeostat* & *Requisite Variety*** | W. Ross Ashby (1948, 1956): *"Only variety can absorb variety"* ($V(R) \ge V(D)$). Ultrastable systems explore via internal reorganization when essential variables leave viable bounds. | Mode-collapsed RLHF models violate Requisite Variety: their internal behavioral repertoire is too small to match open-ended real-world problem variety. | Maintaining a diverse repertoire of orthogonal **Neural Chords** preserves $V(R)$ inside `<2 GB` RAM without needing `70B+` dense weights. |

### 1.2 Evolutionary Biology

- **Neutral Networks & Evolvability** (Schuster, Fontana, Wagner): Connected sets of genotypes with identical phenotypic fitness allow populations to drift silently across genotype space until reaching a high-evolvability portal. *Implication for SOMA:* Discrete ternary `{-1, 0, +1}` cartridges possess vast neutral plateaus where weights can mutate without hurting Core PPL or unit tests, accumulating latent structural diversity.
- **Exaptation** (Gould & Vrba, 1982): Co-opting a module evolved for one function for a radically new function, enabled by **modularity and degeneracy** (e.g., *Modular Neural Networks* & generative genomic bottlenecks on arXiv). *Implication for SOMA:* Skill cartridges forged for one domain (e.g., audio physical modeling DSP) can be exapted into another (e.g., numerical PDE solvers or lock-free ring buffers).
- **Punctuated Equilibria & Grokking** (Eldredge & Gould; *Grokking as First-Order / Dimensional Phase Transition*, Singular Learning Theory on arXiv): Long stasis punctuated by abrupt phase transitions when regularization/entropy pressure reorganizes internal geometry. *Implication for SOMA:* Creative breakthroughs are often phase transitions across attractor basins, not smooth gradient steps.
- **The Baldwin Effect** (Baldwin 1896; *Meta-Learning by the Baldwin Effect*, arXiv; *Baldwinian-PINNs*): Lifetime plasticity smooths rugged fitness landscapes so evolution can subsequently assimilate the learned bias into fixed heredity. *Implication for SOMA:* Ephemeral test-time training (`TTT`) discovers creative solutions at inference time, and `CoT-Proxy` Sleep assimilates the *discovery bias* into permanent ternary weights.

### 1.3 Recent AI / arXiv / GitHub (2024–2026)

- **Quality-Diversity (MAP-Elites & QDAIF):** *Illuminating the Prompt Space of LLMs with MAP-Elites* (2025), *LLMs as In-context AI Generators for Quality-Diversity* (2024), `pyribs`, and `YichenZW/awesome-llm-diversity` show how behavioral-niche archives prevent mode collapse and map diverse solution portfolios.
- **Evolutionary Coding Agents (AlphaEvolve & FunSearch):** *AlphaEvolve* (DeepMind, June 2025) pairs multi-LLM ensembles with **island population models** and programmatic evaluators to discover novel algorithms (e.g., `4×4` complex matmul in 48 scalar multiplications, beating Strassen after 56 years). *FunSearch* (Nature 2023 + 2025 open-source math/ECC/QML adaptations) proves small/mid LLMs + evolutionary islands + executable verifiers beat single-pass frontier prompting.
- **Latent-Space Steering & Sparse Features:** *Steering LLMs to Evaluate and Amplify Creativity* (NeurIPS), *CreativityNeuro* (weight-space steering beating activation steering on DAT and $N=720$ human evals), *Sparse Activation Steering (SAS / LF-Steering)* via SAEs, and *INNSteer* (non-linear invertible manifold steering).
- **Energy-Based & Diffusion-in-Latent-Space Decoding:** *Energy-Based Diffusion Language Models (EDLM)* (`arXiv:2410.21357`, ICLR 2025) operates at full-sequence level to close the gap with AR models; *Large Concept Models (LCM)* (`arXiv:2412.08821`, Meta) and *Dynamic LCM* (`arXiv:2512.24617`) model sequences in continuous concept space; *H-JEPA*, *V-JEPA 2*, and *360°-JEPA* perform hierarchical and ray-consistent prediction entirely in latent space.
- **Anti-Mode-Collapse RL:** *Understanding the Effects of RLHF on LLM Generalisation and Diversity* (ICLR 2024) proved standard RLHF crushes output diversity. *GFlowNet Fine-tuning for Diverse Correct Solutions* (`arXiv:2410.20147`), *Flow of Reasoning*, *DiverseGRPO* (`arXiv:2512.21514`), *Loss-Guided Auxiliary Agents for GFlowNets* (`arXiv:2505.15251`, AAAI 2026), and *Beyond Mode Collapse* (`arXiv:2609.38359`) replace $\arg\max$ reward collapse with **sampling proportional to reward** $P(\tau) \propto R(\tau)^\beta$.

---

## 2. Unexpected Cross-Disciplinary Connections

1. **Neutral Networks × Ternary `{-1, 0, +1}` Cartridges = Zero-Regression Silent Evolvability:** Continuous FP16 weights drift everywhere; discrete ternary cartridges have huge exact-equivalence classes on unit-test suites. SOMA can walk along a *neutral network* in ternary weight space at zero Core-PPL cost until it hits a mutation that unlocks a new algorithmic capability (*exaptation*).
2. **Stochastic Resonance (`1/f` Pink Noise) × `Q4_1` Quantization × `360-JEPA`:** Quantization acts like a hard threshold gate that kills weak, long-range associations. Adding calibrated `1/f` noise *in `360-JEPA` latent space* (before discrete token commitment) turns quantization from a creativity killer into a **bistable Stochastic Resonance amplifier**.
3. **Koestler Bisociation × Gentner Structure-Mapping × Neural Chords:** Playing two orthogonal skill cartridges simultaneously ($\mathbf{c} = \alpha \mathbf{e}_A + \beta \mathbf{e}_{B,\perp}$) is literally algebraic *bisociation*. Using `360-JEPA` to match *relational geometry* rather than surface tokens ensures the chord transfers Gentner-style causal structure instead of producing word salad.
4. **DMN–ECN Salience Switching × `0.5B → 3B` Speculative Loop:** Speculative decoding (`0.5B` draft → `3B` verify) is usually treated purely as a *speed* optimization. Reinterpreted through cognitive neuroscience, `0.5B` (with creativity steering) is the **DMN**, `3B` + `rustc` is the **ECN**, and `EpistemicChimeraGate` + `LoopBreaker` is the **Salience Network** regulating switching frequency along the inverted-U optimum.
5. **Ashby's Requisite Variety × GFlowNet over Neural Chords:** Running GFlowNet over raw tokens suffers from partition-function ($Z$) instability. Running GFlowNet over SOMA's **low-dimensional Universal Skill Genome chords** makes $Z$ tractable on a single T4 while guaranteeing $V(\text{Chords}) \ge V(\text{Task Variety})$.

---

## 3. Eight Concrete Moonshots & Wild Bets for SOMA

### `CREA-M1` — Bisociative Neural Chords (Orthogonal Cross-Domain Analogy)
- **Cross-Disciplinary Inspiration:** Koestler's *Bisociation* (1964); Gentner's *Structure-Mapping Theory* (*Semantic Structure-Mapping in LLM and Human Analogical Reasoning*, arXiv); SOMA `P11-1` (`19.7 ms` Cross-Domain Polymath Fusion) & `MB-111` Universal Skill Genome.
- **Exact Mechanism & SOMA Mapping:** Given a hard target task in Domain $A$ (e.g., Rust concurrency/scheduling), retrieve a distant Domain $B$ cartridge (e.g., DSP/acoustics or physics) whose `360-JEPA` relational graph shares high structural isomorphism with $A$. Form a **Bisociative Neural Chord** via Gram-Schmidt orthogonalization:
  $$\Delta W_{\text{bisoc}} = \alpha \Delta W_A + \beta \left(\Delta W_B - \frac{\langle \Delta W_B, \Delta W_A \rangle}{\|\Delta W_A\|^2} \Delta W_A\right)$$
  Fold $\Delta W_{\text{bisoc}}$ into `3B Q4_1` in `< 50 ms` (`0` backprop) so the model simultaneously holds Domain $A$'s syntax/verifiers and Domain $B$'s structural solution template.
- **Concrete T4 Experiment & Verifiable `KEEP` Gate:**
  - *Setup:* 100 family-disjoint **cross-domain algorithmic synthesis** tasks (e.g., lock-free ring buffers, cache eviction, adaptive filtering in Rust verified by `rustc --test`).
  - *Paired Controls:* (1) `3B Q4_1` CoT baseline; (2) `3B` + single-domain `.soma_cart`; (3) `3B` + random-domain chord; (4) `3B` + `360-JEPA`-matched Bisociative Chord (matched token budget).
  - *`KEEP` Gate:* Bisociative Chord beats **all** controls by `>= +8 pp` `pass@1` (`p < 0.05` paired McNemar), with `<= +0.5%` Core PPL drift and `< 50 ms` fold latency on T4.

### `CREA-M2` — Ternary Neutral-Network Drift & Exaptation Walk
- **Cross-Disciplinary Inspiration:** Schuster & Fontana *Neutral Networks & Evolvability*; Gould & Vrba *Exaptation* (1982); *Grokking / Singular Learning Theory* phase transitions.
- **Exact Mechanism & SOMA Mapping:** Represent a `.craft` / `.soma_cart` skill bank in `1.58-bit` ternary `{-1, 0, +1}` weights. During offline T4 cycles, run a Metropolis/evolutionary walk that proposes sparse ternary flips (`0 ↔ ±1`) *strictly gated by zero regression* on a Core-200 + existing-skill invariant suite (`ΔPPL <= 0.1%`, 100% pass on solved tests). This lets the cartridge drift silently across its **neutral network**, accumulating structural degeneracy until a single mutation *exapts* an existing circuit to solve a previously `0%`-pass problem family.
- **Concrete T4 Experiment & Verifiable `KEEP` Gate:**
  - *Setup:* 150 "stuck-plateau" Rust/math tasks where `3B` + standard SFT/RL (`8×` sampling) scores `0/150`. Run 4 parallel Neutral-Drift chains for `< 20 min` on T4.
  - *Paired Controls:* Equal-compute random restart SFT and `best-of-N` high-temperature sampling at matched T4 GPU-seconds.
  - *`KEEP` Gate:* Neutral-Drift discovers verified solutions (`rustc --test` / exact math) on `>= 15%` (`>= 23/150`) of previously `0%` tasks while maintaining `0` regressions on a fresh Core-500 panel.

### `CREA-M3` — DMN–ECN Salience Oscillator (`0.5B ↔ 3B` Cognitive Switching)
- **Cross-Disciplinary Inspiration:** Human *DMN–ECN dynamic switching* (inverted-U creativity curve, Salience Network); *CreativityNeuro* weight-space steering; Ashby's *Homeostat*.
- **Exact Mechanism & SOMA Mapping:** Repurpose SOMA's `<2 GB` dual-model stack (`0.5B` + `3B Q4_1`) from pure speed speculation into a **cognitive oscillator**:
  - **DMN Phase (`0.5B` + Creativity Weight-Steering):** Generates divergent, high-novelty conceptual fragments/sketches.
  - **ECN Phase (`3B Q4_1` + Verifier/AST Constraints):** Enforces strict type/logic/syntax coherence.
  - **Salience Gate (`EpistemicChimeraGate` + `LoopBreaker`):** Monitors `360-JEPA` trajectory entropy and switches DMN → ECN when novelty spikes, and ECN → DMN when `LoopBreaker` detects repetition/stagnation—tuning switching rate $f_{\text{switch}}$ to the inverted-U peak.
- **Concrete T4 Experiment & Verifiable `KEEP` Gate:**
  - *Setup:* 200 tasks (100 constrained-creative Rust/DSL synthesis + 100 multi-solution algorithmic puzzles) on T4.
  - *Paired Controls:* Fixed-temp `3B` (`T=0.2`, `T=0.9`), standard `0.5B → 3B` speculative decoding, and random-switching control at matched wall-clock latency.
  - *`KEEP` Gate:* Salience Oscillator beats all controls on **both** `Vendi Score` / distinct-solution diversity (`>= +30%`) AND `verified pass@8` (`>= +6 pp`) at `<= 1.1×` baseline wall-time.

### `CREA-M4` — Stochastic Resonance (`1/f` Pink Noise) in `360-JEPA` Latent Space
- **Cross-Disciplinary Inspiration:** *Stochastic Resonance Neurons in ANNs* (arXiv); *On the Stochastics of Human and Artificial Creativity* (arXiv); Boden's *Transformational Creativity*.
- **Exact Mechanism & SOMA Mapping:** When `EpistemicChimeraGate` detects high-confidence stagnation (model trapped in a wrong `Q4_1` attractor), inject calibrated **1/f pink noise** $\eta_{\text{pink}}(\sigma)$ into the `360-JEPA` latent state / early residual stream *before* token projection. Sub-threshold distant associations are lifted over the nonlinear decision boundary (classic Stochastic Resonance) while preserving downstream syntactic coherence.
- **Concrete T4 Experiment & Verifiable `KEEP` Gate:**
  - *Setup:* 120 "insight / non-obvious bug-fix" tasks where greedy `3B Q4_1` fails with high confidence (`P(wrong) > 0.8`). Sweep $\sigma \in \{0, 0.02, 0.05, 0.10, 0.15, 0.25\}$ comparing `1/f` pink noise vs. i.i.d. white Gaussian noise vs. standard softmax temperature scaling.
  - *`KEEP` Gate:* Observe a statistically significant inverted-U SR peak at $\sigma^* > 0$ where `1/f` pink noise beats $\sigma=0$, white noise, and softmax temperature by `>= +8 pp` `pass@1` (`p < 0.01`, McNemar's test) with `<= 2%` syntax-malformed outputs.

### `CREA-M5` — MAP-Elites Super-Cartridge Forge (`AlphaEvolve` Islands in `256 B` Genome Space)
- **Cross-Disciplinary Inspiration:** *MAP-Elites / QDAIF* (`pyribs`, *Illuminating the Prompt Space*, 2025); DeepMind *AlphaEvolve* (June 2025, island evolution); SOMA `MB-111` (`256 B` Universal Skill Genome).
- **Exact Mechanism & SOMA Mapping:** Replace single-objective SFT/RL distillation with a **MAP-Elites archive** over `256 B` Skill Genome vectors $\mathbf{c} \in \mathbb{R}^d$ (or ternary `{−1,0,+1}^d`), partitioned by a 3D behavioral grid: `[Algorithmic Paradigm × Runtime/Alloc Footprint × AST Structural Depth]`. Run `AlphaEvolve`-style diff mutations via `3B` + executable verifier across isolated islands on T4, then pack the top elite chords into a single `<2 MB` **Super-Cartridge** with a lightweight `360-JEPA` chord router.
- **Concrete T4 Experiment & Verifiable `KEEP` Gate:**
  - *Setup:* `< 4 GPU-hours` on T4 evolving Rust/math genome chords; evaluate on a 200-task family-disjoint panel spanning DP, bit-manipulation, state machines, and zero-alloc streaming.
  - *Paired Control:* Single-objective `Best-of-N` SFT/RL cartridge trained at identical total rollouts and byte budget (`<2 MB`).
  - *`KEEP` Gate:* MAP-Elites Super-Cartridge beats the single-objective control by `>= +10 pp` `pass@1` on unseen edge-case families AND achieves `>= 2.0×` higher QD-Score (verified behavioral niche coverage).

### `CREA-M6` — `360-JEPA` Energy-Based Latent Concept Diffusion
- **Cross-Disciplinary Inspiration:** *Energy-Based Diffusion Language Models (EDLM)* (`arXiv:2410.21357`, ICLR 2025); Meta *Large Concept Models (LCM)* (`arXiv:2412.08821`) & *Dynamic LCM* (`arXiv:2512.24617`); *360°-JEPA* latent prediction.
- **Exact Mechanism & SOMA Mapping:** Attach a `< 50 MB` **Latent Concept Diffusion + EBM** head inside `360-JEPA` space. Before emitting a single token, SOMA denoises a *parallel sequence of 4–16 concept vectors* (6 denoising steps), guided by an Energy-Based Model scoring global plan coherence + structural novelty. The winning latent concept trajectory then conditions `1.5B → 3B` autoregressive token decoding, preventing premature local-syntax commitment.
- **Concrete T4 Experiment & Verifiable `KEEP` Gate:**
  - *Setup:* Train/adapt the `< 50 MB` latent diffusion + EBM head on T4; evaluate on 150 multi-step planning and multi-function Rust architecture tasks where local greedy tokens lead to dead-ends.
  - *Paired Control:* `3B Q4_1` autoregressive CoT and `Best-of-4` CoT at matched T4 FLOPs/wall-time.
  - *`KEEP` Gate:* `360-JEPA` Latent Diffusion + `3B` beats `Best-of-4` AR CoT by `>= +7 pp` `pass@1` AND increases structural plan diversity (`>= +25%` AST-tree edit distance across samples) at matched wall-clock latency.

### `CREA-M7` — `GFlowNet-Chord` Anti-Mode-Collapse Policy
- **Cross-Disciplinary Inspiration:** *GFlowNet Fine-tuning for Diverse Correct Solutions* (`arXiv:2410.20147`); *DiverseGRPO* (`arXiv:2512.21514`); *Loss-Guided Auxiliary Agents* (`arXiv:2505.15251`, AAAI 2026); Ashby's *Law of Requisite Variety*.
- **Exact Mechanism & SOMA Mapping:** Instead of applying RL over high-dimensional token vocabularies (where partition-function $Z$ estimation is unstable), apply **GFlowNet Trajectory Balance** over **discrete Neural Chord sequences** (selecting which `.soma_cart` / `256 B` basis vectors compose for a problem). The router learns to sample chord trajectories strictly proportional to verifier reward $P(\tau) \propto R(\tau)^\beta$, preserving multiple distinct, valid reasoning pathways instead of collapsing to one.
- **Concrete T4 Experiment & Verifiable `KEEP` Gate:**
  - *Setup:* Train `3B` + Universal Skill Genome router on 500 verifiable multi-path Rust/math tasks on T4; evaluate on a 200-task family-disjoint held-out panel.
  - *Paired Controls:* `GRPO` and `PPO` trained on the exact same chord-routing action space and rollout budget.
  - *`KEEP` Gate:* `GFlowNet-Chord` matches or beats `GRPO` on `pass@1` (`>= -0.5 pp`) while beating `GRPO` on `pass@8` by `>= +8 pp` AND generating `>= 1.8×` more distinct verified algorithmic strategies (measured by AST/algorithmic cluster count).

### `CREA-M8` — Baldwinian Test-Time Plasticity → `CoT-Proxy` Sleep Assimilation
- **Cross-Disciplinary Inspiration:** *The Baldwin Effect* (*Meta-Learning by the Baldwin Effect*, arXiv; *Baldwinian-PINNs*); SOMA `CoT-Proxy` Sleep & `Neural Metabolism` (`MB-114`).
- **Exact Mechanism & SOMA Mapping:** Treat ephemeral Test-Time Training (`TTT` / 12-scalar `.craft` adaptation) as **lifetime phenotypic plasticity**. When `TTT` + a creative chord discovers a novel, verifier-passing solution on a hard task, log `(task, CoT-Proxy, ΔW_TTT)` to `episodes.jsonl`. During **Sleep**, instead of memorizing the specific answer, distill the *meta-initialization bias* (the structural shortcut that made `TTT` converge) into a permanent `1.58-bit` ternary Super-Cartridge—converting creative effort into zero-shot instinct across generations.
- **Concrete T4 Experiment & Verifiable `KEEP` Gate:**
  - *Setup:* 3-generation Baldwinian loop on T4 over 300 family-disjoint hard tasks (Gen 0 → Gen 1 → Gen 2), tested on a strictly unseen Gen-3 holdout (`N = 150`).
  - *Paired Control:* Standard non-Baldwinian SFT replay on the same solved episodes without meta-bias assimilation, at matched cartridge size (`< 500 KB`).
  - *`KEEP` Gate:* Gen-2 zero-shot `pass@1` (before `TTT`) improves by `>= +10 pp` over Gen-0, `TTT` convergence speed on Gen-3 tasks improves by `>= 2.0×` (fewer steps/tokens), and Core PPL drift remains `<= +0.5%`.

---

## 4. Prioritized Execution Matrix (T4-Ready)

| Rank | Moonshot | Primary Bottleneck Attacked | Est. T4 Effort | Expected ROI |
| :---: | :--- | :--- | :--- | :--- |
| **1** | `CREA-M5` (MAP-Elites Super-Cartridge Forge) | Mode collapse in single-objective distillation | 1–2 days (`<4h` GPU) | **Highest** — directly upgrades `.soma_cart` factory with `AlphaEvolve` + `pyribs` |
| **2** | `CREA-M1` (Bisociative Neural Chords) | Cross-domain creative transfer in `3B` | 1 day (`<1h` GPU) | **Highest** — zero-backprop, `<50 ms` algebraic bisociation |
| **3** | `CREA-M7` (`GFlowNet-Chord` Anti-Mode-Collapse) | `GRPO/PPO` diversity collapse on `pass@8` | 2 days (`<3h` GPU) | **High** — principled Ashby Requisite Variety over chord space |
| **4** | `CREA-M4` (Stochastic Resonance `1/f` Pink Noise) | `Q4_1` attractor traps / high-confidence errors | 0.5 day (`<1h` GPU) | **High** — zero-training inference intervention, trivial to falsify |
| **5** | `CREA-M3` (DMN–ECN Salience Oscillator) | Static decoding regime (`0.5B`/`3B` underused) | 1–2 days | **High** — turns existing speculative stack into cognitive switcher |
| **6** | `CREA-M8` (Baldwinian `TTT → Sleep` Assimilation) | Ephemeral `TTT` gains lost after session | 2–3 days | **Very High (Long-Term)** — compounds capability across generations |
| **7** | `CREA-M2` (Ternary Neutral-Network Drift) | Stuck `0%` plateaus without gradient signal | 1–2 days | **Wildcard** — zero-regression evolutionary exploration |
| **8** | `CREA-M6` (`360-JEPA` Latent Concept Diffusion) | Autoregressive premature commitment | 3–4 days | **Wildcard** — architectural leap toward non-AR planning |
