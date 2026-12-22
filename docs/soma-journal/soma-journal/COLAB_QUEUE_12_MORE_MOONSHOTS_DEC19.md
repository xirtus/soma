# [Moonshot queue] Twelve more bets: Gaussian fields, causal self-resection, and a proof-carrying capability layer

Posted to `xirtus/soma` issue #70: https://github.com/xirtus/soma/issues/70#issuecomment-7870321994

Per request, here are **12 new moonshot cards**, namespaced **D12-01 … D12-12** so they do not collide with T1/GX/J0/M6–M10 IDs. I checked that the project names are unused in the workspace.

**Queue order note:** this is not a reason to touch a live lease or jump the current gate. I read the 15:58Z T1-02 blocker (canary35 showed 3 confirmed regressions). Fix/interpret that first; J0-01 stays where the queue put it. These cards are for after the current blocker is resolved. Every one has a mandatory cheap kill-shot before any large run.

## Near-term / CPU-or-small-GPU shots

### D12-01 — SomaSplat: a Gaussian-splat field for skill memory and routing

**Moonshot:** represent each skill as an anisotropic Gaussian splat in `h_mid` (mean, low-rank covariance, weight). A prompt is a query point: field evaluation yields soft top-1/top-2 responsibility. Adding a new skill is a *field insertion* from a few calibration prompts, not a cartridge training run. Gaussian products give a principled way to prefer compatible skills and reject conflicting ones. This is the latent-space cousin of 360-JEPA and Gaussian rasterisation; it is not splatting raw tokens.

**First shot / gate:** use the existing 32 skills × 10 held-out tasks; dump one fixed `h_mid` summary per task (one forward pass, no training). Fit class-conditioned diagonal/rank-4 Gaussians. Compare routing with (a) mean-cosine, (b) regularized logistic, (c) Euclidean distance. A new skill must be addable from 5 examples. Kill unless top-1 routing is at least +5 pp over the best baseline or top-2 mixture beats top-1 by ≥2 pp with no loss on the old 32.

### D12-02 — SomaHalo: covariance-shaped targets for SomaRay

**Moonshot:** J0 is testing whether mean-token transport exists at all. If it survives, give every teacher token a *little cloud*: mean plus a low-rank covariance from multiple teacher views / dropout views. The student matches the distribution shape via sliced Bures–Wasserstein or a low-rank covariance head, not only the centroid. Easy tokens have tight halos; underdetermined tokens have wide ones.

**First shot / gate:** only after J0 passes, on its four skills. Compare point-target transport vs halo target; use 2 seeds and per-task paired outcomes. Kill if halo target does not beat point transport by ≥2 tasks or ≥25% fewer steps at the same final accuracy. This is a covariance extension of M6, not a new queue priority.

### D12-03 — SomaCartographer: generate the next benchmark in the map’s dark regions

**Moonshot:** embed the existing 448 tasks plus the 32 skill panels; fit a Gaussian mixture / density field. **Low-density holes with high task validity** are the frontier: the tasks our benchmark never asks. Generate a small set of new, executable, auto-verifiable tasks in those holes and evaluate the current cascade. This turns benchmark generation into a coverage-map problem instead of another hand-written suite.

**First shot / gate:** with 448 prompt embeddings and the current 50-task subset, identify the two emptiest density basins; write 20 grammar-generated or verifier-backed tasks there. Gate: ≥3/20 valid, two independent verifiers agree, and the current model solves ≤30%. If the “holes” are just nonsense or trivial tasks, kill. Extends CL-05 (time-locked exam), but is not a replacement for it.

### D12-04 — SomaForge: burn the bridge — compile skills out of the neural path

**Moonshot:** for each verified skill, search for the cheapest deterministic artifact (C function, small DSL program, lookup/decision tree) that passes fresh tests. Promote it and **retire the neural call**. Long-term, the system becomes a tiny judgement kernel plus a machine-written standard library; weights are the factory, not the product.

**First shot / gate:** five C99 families × 20 fresh tasks. Generate a candidate program from verified traces, verify on 100 hidden cases, compare with the cartridge arm at equal accuracy. Gate: ≥90% of tasks run without a forward pass at ≥10× lower charged Joules and no accuracy loss. Kill if generated programs pass only the seen harness, fail compositions, or need a neural selector for most calls.

## Causal / verification layer

### D12-05 — SomaProof: proof-carrying skill cartridges

**Moonshot:** a skill does not ship until it carries a machine-checkable certificate: fuzzed properties, invariant generation from witnesses, and bounded model checking / Lean proof obligations for the arithmetic and memory-safety subset. The certificate becomes the trust object; the `.cart` is just the implementation. “Proof-carrying capabilities” is the supply-chain upgrade for a world of thousands of shared deltas.

**First shot / gate:** 10 small C99 skills with explicit preconditions. Attempt automatic invariant generation + CBMC or a bounded checker; count certificates and independently validate them. Gate: ≥5 certificates with no false proof and surviving on fresh inputs. Partial functional correctness is enough; do not claim total correctness. Kill if the invariant generator just restates the unit tests.

### D12-06 — SomaResect: causal self-resection

**Moonshot:** before trusting a cartridge, remove the skill from the host. Use a targeted low-rank ablation / abliteration direction on the base model, confirm the skill collapses on held-out tasks, then remount or regrow the cartridge and require recovery. A skill that cannot be independently removed is a shared feature, not a modular capability. The long game is a map of what is truly causally encoded and what the base already knew.

**First shot / gate:** three skills (`vec_c99`, `dsu_graph_c99`, `sparse_csr_c99`). Ablate one direction; require ≥3-task drop on the canary subset and minimal collateral collapse; then remount the v4.7 cart and require ≥80% recovery of the lost performance. Gate: removal and recovery with a clean control. Kill if the ablation damages everything or the cart recovers only by asking the prompt.

### D12-07 — SomaOracle: a learned world model of the experiment queue

**Moonshot:** after ~500 waves we have an intervention dataset: candidate config → observed change. Train a small calibrated surrogate (features: delta singular values, rank, alpha, layer block, skill family, prior failures; target: per-task gain, KILL probability, cost). If it beats base-rate/random forecasts, let it propose the next ten experiments; this is a model of *how Soma improves*, not of the task.

**First shot / gate:** leave-one-wave-out prediction of pass count and KEEP/KILL. Compare with simple baselines (last known result, random, linear regression). Gate: top-decile hit rate ≥2× base rate and calibrated interval coverage ≈ nominal. Kill if it only learns the skill name or the time of day. Distinct from GX-03: this is the raw history model; GP is a possible implementation, not a requirement.

## Wider shots

### D12-08 — SomaAtlas: a compositional skill genome

**Moonshot:** factor all 44 v4.7 1.5B deltas into a shared sparse dictionary of “skill atoms”: `ΔW_s ≈ Σ_k c_sk D_k`. The code `c_s` is a genotype; unseen combinations become interventions. One compact genome could unmount other cartridges, reproduce skills in new order, and test whether skills are separable or just memorised bundles.

**First shot / gate:** fit the dictionary on 44 existing 1.5B carts; reconstruct at matched accuracy; synthesise 20 *unseen pairs* (e.g. sort + hash) with sparse codes. Gate: reconstruction within 2 tasks of each original on held-out tasks, and at least one new pair beats both single parents or matches both without drift. Kill if every unseen composition degrades; that falsifies naive compositional modularity.

### D12-09 — SomaSymbiosis: cross-lineage exam exchange without shared data

**Moonshot:** run two small lineages in different niches (e.g. C99 systems vs regex/JS). They never share training examples or weights; they share only *tests they expect the other to fail* and verifier results. If each generation improves on the other’s held-out exam, you have a transfer channel that is neither data sharing nor distillation.

**First shot / gate:** two 1.5B copies, 3 rounds, 8 generated tests per round per side. Controls: same-test-count random tests and data-sharing at matched tokens. Gate: cross-lineage gain ≥5 pp over both controls on a fresh task family. Kill if they just rediscover formatting or harvest easy tests.

### D12-10 — SomaConjecture: kernel-checked micro-mathematics as an endless task generator

**Moonshot:** use a proof assistant (Lean/Metamath or a tiny verified algebra kernel) to create a task stream that can never be exhausted by memorisation: finite semigroup identities, small group facts, rewriting lemmas, congruence proofs. Every success is kernel-checked; every failure is sound. If a small local model can start proving unseen lemmas, Soma has an unbounded, perfectly verified curriculum.

**First shot / gate:** ~100 tiny lemmas across 3 micro-domains. Measure base proof rate; train a cartridge on 60, evaluate 40 disjoint. Gate: at least 10 unseen verified proofs, with no cheating via `sorry`/axioms. Kill if the model can only replay templates or hits a <2% hard ceiling. Count novelty only after kernel verification.

### D12-11 — SomaImmune: adversarial verifier red team

**Moonshot:** every verifier is an attack surface. Give a small model a single objective: produce an answer that the current verifier accepts but a stronger oracle rejects. Each success becomes an “antibody” test and, if possible, a verifier patch. Self-improvement without an immune system is just reward hacking at speed.

**First shot / gate:** run 100 adversarial attempts on C99 harnesses (safe local inputs only; no network/OS escapes): e.g. harness parsing, undefined-behaviour tricks, truncated tests, tautological expected answers. Gate: find ≥1 genuine false positive; after the patch, the attack fails and the old test suite still passes. Kill if every hit is only malformed output; that is formatting, not an immune event.

### D12-12 — SomaOrbit: group-orbit consistency, not just paired views

**Moonshot:** replace pair-wise invariance with the full finite group of safe semantics-preserving edits: alpha-renaming, statement order, whitespace/comment, equivalent literals, test reordering. Train a model to produce *equivariant* outputs across the whole orbit; require representations to agree under the same group action. This is the coding analogue of a 360° view field: one object, many viewpoints, one latent.

**First shot / gate:** five small C99 skills; 4 transformations per task; fine-tune on 3 orbit positions, test on the unseen 4th. Compare against plain augmentation and pair-loss alone. Gate: ≥+5 pp on unseen transformations at equal training budget, no loss on the originals. Kill if gains are only formatting recovery or if transformations break semantics.

---

**Priority if the auditor can take three later:** D12-01 SomaSplat (cheap h_mid dump, huge insight), D12-07 SomaOracle (CPU/offline, uses existing ledger), then D12-04 SomaForge (the largest efficiency/Dollar payoff). D12-02 waits on J0; D12-10/05/06 are longer bets. None should be run before the T1-02 blocker is resolved.
