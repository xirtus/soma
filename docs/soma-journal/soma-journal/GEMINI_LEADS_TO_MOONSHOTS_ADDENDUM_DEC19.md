# From real leads to Soma-native mechanisms

**Follow-up to:** [Gemini's findings, audited](./GEMINI_FINDINGS_AUDIT_AND_BUILD_PLAN_DEC19.md)  
**Date:** 2026-12-19  
**Status:** research note and experiment design; not a KEEP or promotion

## The correction

The previous report assessed the external projects as **products to integrate**. That was too narrow.

360°-JEPA is the proof. We did not need a panorama encoder, DINOv3, or a 1.13 GB vision model resident on Soma. The useful object was a *training-time operator*: give the student a known correspondence to a teacher's already-visible representation, weight the correspondence by geometric importance, and discard the projector after training. In Soma's own Waves 280–294 that operator improved several 1.5B cartridges, cost no inference FLOPs, and left a standard 94.42 KB adapter.

That suggests the right response to the other real leads is not "buy/adopt the tool". It is:

> **Extract the mechanism, define its Soma equivalent, and run the missing controlled test.**

This addendum does that. It also corrects the earlier conclusion that 360°-JEPA was only a paper to park. Soma has direct, if imperfect, evidence that its *loss geometry* transfers to text.

## 1. What Soma actually tested

### 1.1 The local 360°-JEPA-derived training operator

The main test is [Wave 280](../../soma-next/moonshot/experiment_wave280_jepa_vis_asym_1p5b.py), lines 50–151. It is not a port of the panoramic encoder. It is a training loss inside a 64-step Null-Space DPO cartridge run:

1. A 3B teacher (with its existing cartridge) generates verified winners for a skill.
2. The 3B's last-layer hidden states for the **visible target/solution tokens** are collected. The teacher has seen those tokens.
3. A 1.5B student is teacher-forced on the same tokens. Its last hidden states are projected from 1536 to the teacher's width and layer-normalised.
4. The student's projected states are regressed to the detached teacher states with L1, only on the corresponding visible target token positions.
5. The per-token JEPA loss is weighted by the student's token cross-entropy relative to its mean, clamped to `[0.25, 2.5]`. Soma calls this "solid-angle surprisal quadrature"; it is the text analogue of the paper's solid-angle weighting, not the paper's formula.
6. The loss is added to positive-token SFT and a DPO hinge (`lambda_jepa=0.35`), with the Q/V/O adapter constrained to a previously computed null-space basis.
7. The projection head is discarded after training. Only the rank-4 attention adapter is packed, at 94.42 KB.

The claim of a "360-JEPA-C visible-token transport" is therefore directionally fair: it uses 360°-JEPA-C's continuous L1 target, visible-target principle, correspondence and importance weighting. It is a re-derivation for tokens, not a reproduction of the paper's exact setup.

### 1.2 The recorded results

| Wave / skill | Gen-0 greedy / Bo4 | After the JEPA+DPO training | Gate | What it shows |
|---|---:|---:|---|---|
| 280 `str_c99` | 2/10, 5/10 | 4/10, 8/10 | KEEP | Largest observed gain: +3 Bo4 solves; drift +0.011% |
| 281 `sort_c99` | 5/10, 6/10 | 7/10, 7/10 | KILL | +1 Bo4 solve, missing the 8/10 gate |
| 284 `bit_c99` | 4/10, 6/10 | 6/10, 7/10 | KILL | +1 Bo4 solve, missing the gate; this is also one of the current nine persistent misses |
| 287 `rle_hist_c99` | 7/10, 8/10 | 6/10, 8/10 | KEEP | Cleared the absolute gate with no Bo4 improvement |
| 290 `sparse_csr_c99` | 7/10, 8/10 | 8/10, 9/10 | KEEP | +1 Bo4 solve; slight negative drift |
| 294 `img_conv_c99` | 7/10, 7/10 | 7/10, 8/10 | KEEP | +1 Bo4 solve |
| 296 `bit_c99`, ternary QAT inside the same loss | — | 5 greedy / 6 Bo4 | KILL | Quantising the training path broke the gain |

Sources: [Wave 280 result](../../soma-next/moonshot/wave280_jepa_vis_results.json), [Wave 281 result](../../soma-next/moonshot/wave281_jepa_sort_results.json), [Wave 284 result](../../soma-next/moonshot/wave284_jepa_bit_results.json), [Wave 287 result](../../soma-next/moonshot/wave287_rle_1p5b_results.json), [Wave 290 result](../../soma-next/moonshot/wave290_csr_1p5b_results.json), [Wave 294 result](../../soma-next/moonshot/wave294_conv_1p5b_results.json), and [Wave 296 result](../../soma-next/moonshot/wave296_qat_jepa_results.json).

So the honest reading is:

- **Real positive signal:** four of the six FP16 runs (Waves 280–294) cleared their predeclared gate; the best case moved Bo4 from 5/10 to 8/10; the output stayed a standard tiny cartridge with zero inference change.
- **Not a demonstrated JEPA win:** every run combined JEPA with Null-Space DPO. There was no DPO-only arm at the same seed/steps/data. Some of the gain could be DPO, the harvested data, or selection across alpha values.
- **Small and inconsistent:** two runs gained exactly one Bo4 solve, one gained none, one lost a greedy solve, and two failed their gates. Ten tasks per skill is a narrow panel.
- **One seed, one teacher at a time:** the script uses fixed training settings and one stochastic path. It does not measure variance across teacher samples.
- **No target-form or correspondence ablation:** the close parallel to the paper's most valuable experiments (visible versus masked targets, continuous versus prototype targets, right versus wrong alignment) was not run.

### 1.3 The direct image-encoder probe did not transfer

The actual DINOv3-based 360°-JEPA-C probe ran on a T4 but failed its geometry gate:

- [Wave 283](../../soma-next/moonshot/wave283_360jepa_probe_results.json): 1.13 GB VRAM, 119 ms per encode; shadow-scene cosine 0.9501 exceeded mean ray-aligned cosine 0.7515.
- [Wave 283_r002](../../soma-next/moonshot/wave283_r002_360jepa_results.json): mean ray-aligned cosine 0.6456 versus unaligned 0.7847.

The local note's conclusion is sound: **Soma's high-ROI asset is the maths mechanism, not the resident panoramic encoder.** We should keep the loss geometry and keep the vision model out of the runtime.

### 1.4 The reranker results make the same point

The P-series Delta-JEPA verifier is a separate line of work. It is relevant because it tries to turn the same "predict the change in latent state" idea into candidate selection rather than weight learning:

- **P4** reports 1.0000 AUROC for PrecisionDeltaJEPA_EGM versus 0.9588 for FullStateJEPA on a **synthetic** 160-task patch dataset built from four templates: [report](../../colab-soma/reports/p4_delta_jepa.json). This is a useful ceiling/feasibility check, not a generalisation result. Template leakage and easy synthetic support make 1.0 a weak signal.
- **P25** reports leave-one-task-out AUROC 0.9968 on 184 real rollouts from 48 tasks. Its pre-compile reranker raises P7 Bo4 pass@1 from 0.333 (greedy) to 0.5714 (12/21), versus random 0.4167 and the patch-valid heuristic 0.381: [report](../../colab-soma/reports/p25_real_delta_jepa.json).
- **But** P25's `build_pre_compile_features` includes source indicators, wall time, turn count and greedy/attempt indicators ([code](../../colab-soma/experiments/exp_p25_real_delta_jepa_reranker.py), lines 72–109). It reports random and heuristic controls but no matched logistic/feature-only learner. A high AUROC may partly be a source/attempt-detection effect rather than a semantic patch-quality signal. Its LOTO protocol is better than a random split, but still evaluates on the same 48-task family and the same source mix.
- **P7** reports the standalone JEPA score at 0.381, equal to the heuristic and *below* random (0.4167). The strong 0.7143 came from compiler-gated Bo4; that is a deterministic verifier selection effect, not a JEPA reranker effect: [report](../../colab-soma/reports/p7_inkling_bo4_jepa.json).
- **P28** distils the reranker to a 250k-parameter model. Its pre-compile distilled pass@1 (0.6667 on P7 Bo4) exactly equals the ground-truth-only ablation (0.6667); the AUROC is 0.9983 versus 0.9898. Distillation shrank latency, but these numbers do not show a knowledge-distillation gain: [report](../../colab-soma/reports/p28_tiny_jepa_distill.json).

Conclusion: the *training-time transport* result is more encouraging than the *inference-time reranker* result. Neither has yet survived the control that would make it a defensible general claim.

## 2. The transferable pattern

360°-JEPA's contribution can be stated without any panorama:

> **Known-correspondence supervision.** When two views, scales, or coordinate systems expose the same pieces of a problem, supervise the student on the teacher's already-visible representations at those exact correspondences. Weight the correspondences by importance. Use the mapping only while training.

Four parts of that pattern made the Soma result worth following:

1. **Visible, not guessed.** Wave 280 regresses states on solution tokens the student has actually been shown, rather than asking it to hallucinate hidden features. The 360° paper's strongest factorial finding is the same: visible-ray transport supplied +13.06 of the +13.65 rotated-mIoU gain, while masked-only transport was weaker.
2. **Known pairing.** In Wave 280, student token position `i` corresponds to teacher token position `i`. There is no learned alignment guess. In 360°, the exact ray mapping `R_T^{-1}R_S u_i` supplies this pairing. Good transport needs a trustworthy relation.
3. **Importance weighting.** The local proxy for the paper's solid angle is student surprisal: high-information logic tokens get more weight than boilerplate. Whether that weighting helps is untested.
4. **Discard the projector.** The trained projector is not an inference component. Its only job is to improve the weights. This preserves Soma's millisecond epoch and VRAM advantage.

Where Soma can manufacture the same "known correspondence" cheaply:

- **Scale:** 3B teacher → 1.5B student on the same visible solution tokens. This is the tested case.
- **Invariant view:** a task and a semantics-preserving rewrite (renamed identifiers, reordered independent rows, formatting changes), with a known token/AST correspondence.
- **Repair view:** a failed solution under its verifier error, and the verified repair, with the changed span known.
- **Teacher dynamics:** a frozen teacher snapshot versus a slowly updated EMA teacher, on the same visible tokens.
- **Verifier view:** a failing program and a minimal counterexample, aligned at the responsible AST node/line.

That is a programmable "correspondence lattice", and it is a better long-term object than a single loss hyperparameter.

## 3. Lead-to-mechanism map

| External lead | The actual mechanism worth re-deriving | Soma-native form | First control that must exist |
|---|---|---|---|
| 360°-JEPA | Visible-target latent transport, correspondence weighting, train-only projector | **SomaRay** transport over scale, invariant and repair pairs | DPO-only, shuffled alignment, masked-target, uniform-weight arms on fresh task pairs |
| NOCA | Observation identity/version on every action; reject stale state; reconcile instead of replay | **State-pinned examples and evidence receipts**: every training/verification example is bound to a `spec_hash + interface_hash + generated_at`; on change, re-probe or invalidate before reusing it | Inject one silent interface change; compare state-pinned vs unpinned replay on stale-example failures |
| DeskDive / Dexter | Slow planner → tiny action policy on a low-dimensional action space; observation history and target crop; immediate takeover | **SomaHand**: factored edit policy that chooses a bounded edit operation and target span, then generates only the local payload | Compare factored action head against the existing single-string generator on repairs at matched token budget |
| Veilrig / DeskDive | Enforced modes (guide / dry-run / drive) and interruptible control, not prompt-only policy | **Mode-ladder policy**: localise → predict outcome without applying → propose patch; only advance when the cheaper mode passes an independent check | Score each stage's calibration; test whether wrong-stage refusals prevent false confident patches |
| VLX-Decide | One-pass typed readout over a finite candidate set: choice, `noul`, score; candidate-set dependence acknowledged | **SomaDecide** head over candidate patches; `none` is explicit, probabilities calibrated on fresh tasks | Remove leaky features; compare with feature-only logistic/GBM and current heuristic/random reranker |
| WikiSkill | Separate raw traces, persistent wiki and executable skills; wiki only helps the offline proposer in their ablation | Failure wiki + **pattern-level negative transport** (train against repeated mechanisms, not just per-item DPO negatives) | Proposer-only wiki vs wiki exposed to inference; measure transfer to fresh task twins |
| RSI-Drift | Unannounced world changes invalidate old skills; models self-confirm stale results | **Twin Ladder's silent-change rung** plus a state-pinned replay ledger | Compare detection/repair on changed vs unchanged pairs; count confidently wrong "done" outputs |
| CLAM | A recurrent hypernetwork compiles a stream of activations into a low-rank adapter in a forward pass | Keep as a **long-horizon session-memory** research question, not a 16 KB EGM→LoRA claim | Test only on multi-session exact constraints with an episodic buffer control |
| OpenSkydive | Interleaved paired evaluation; careful parent interpolation as a control | Existing paired-eval plan; FP32 blend only after replication | Same task/seed pairs; preserve auxiliary tensors; no causal claim from one run |

This table is the main conceptual result of the addendum: **each lead becomes a falsifiable operator with a Soma-level control**, not a dependency.

## 4. New moonshots derived from the leads

The five original moonshots still stand. These are additional, narrower bets, ranked by how soon the evidence can pay for itself.

### Moonshot 6 — SomaRay: the correspondence lattice

**Bet:** the successful part of the 360°-JEPA work is a general training primitive, not a special loss for one family of C skills. If visible-target transport is real, it should survive both a DPO-only control and an alignment-shuffle control, and it should transfer to a repair view where the failure and correction are a known correspondence.

**Build**

1. A reusable `transport_loss(student_h, teacher_h, pairs, weights)` that accepts explicit token pairs and a target parameterisation.
2. A four-way factorial on two easy KEEP skills (`str_c99`, `sparse_csr_c99`) and two hard ones (`bit_c99`, `sort_c99`):
   - DPO only;
   - DPO + visible continuous transport with surprisal weights;
   - DPO + the same loss with uniform weights;
   - DPO + shuffled or next-token alignment, and a masked-target arm;
   - optional prototype target (`360°-JEPA-P` style), and frozen vs slow-EMA teacher.
3. Then a **repair transport** arm. The input is the failed completion plus verifier error; the target is the verified repair. Pair only changed spans whose correspondence is exact; weight by token surprisal and perhaps by whether the token was changed. Compare against ordinary repair SFT/DPO.
4. Report all arms on fresh, paired tasks (at least 20–30 per skill after the pilot), with multiple seeds. The small 10-task panels are suitable for screening only.

**Why this is the first JEPA test to run:** it is the only one preceded by positive local evidence, it needs no new large model, and it has a clear set of alternative explanations to falsify.

**Kill:** if DPO-only equals or beats all transport arms on paired fresh tasks, retire the effect. Do not proceed to repair transport or any "SomaRay" generalisation.

### Moonshot 7 — SomaDecide: a calibrated decision head over candidate programs

**Bet:** a small typed readout can do better than a scalar pass/fail scorer, and it can tell "none of these is good" as well as "which one is best". This is what makes VLX-Decide interesting; we can rebuild the *function* in Soma without downloading a 2.21B CUDA-only model.

**Build**

- Input: task text + one to eight candidate solutions (including the verifier error for each, if available), encoded with the student hidden states.
- Outputs in one pass: a probability distribution over candidates, an explicit `none-valid` probability, and an ordinal quality score learned from existing pass/fail plus smaller verifier errors.
- Use pairwise/listwise loss and candidate-order permutations. Calibrate on a held-out fresh set with temperature scaling; measure Brier/ECE and selection success separately. Candidate-set dependence is not a bug: a bad set still has a best member. The `none` option must be evaluated as abstention.
- First evaluate **pre-compile selection efficiency**: how many candidate verifier calls are spent to find a pass? A gain only matters if it reduces charged seconds, not just improves a leaderboard score after all candidates have been tested.

**Audit prerequisite:** re-run the P25 result with a matched feature-only baseline, without source and wall-time indicators, and with fresh task groups. Until that exists, treat the 0.9968 AUROC as a lead, not a foundation.

### Moonshot 8 — SomaHand: factored edit policy, modelled on the planner→motor split

**Bet:** generating an entire program in one action space is unnecessarily hard for a small model. Dexter's useful abstraction is not a 0.8B VLA; it is a typed motor command over a small action vocabulary, conditioned on recent state and a local view. A small **edit** head may better use Soma's 1.5B planner for the 9 residual repairs.

**Build**

- Define a bounded edit vocabulary from the target languages: replace span, insert before/after, delete span, swap binary operator, change a literal, change a bound, move a statement.
- The head reads the task, current file, recent failed attempt and a local window around the proposed location. It outputs the action type, a target span/location and a confidence.
- Only the selected local payload is generated by the 1.5B planner. A deterministic parse/compile check runs before the full test verifier. This mirrors "planner decides what, motor decides where and how".
- Train the head from existing verified repair traces plus the Wave 351 failure traces. Start with a logistic or tiny transformer over AST features; do not start with a new foundation model.

**First test:** take the nine common misses and generate a matched set of simpler/smaller tasks with the same failure mechanisms. Compare factored edits with normal completion at equal generated tokens and verifier budget.

**Kill:** if it only improves parsing but not end-to-end verified solves, drop the action-head idea. A head that merely makes invalid patches prettier is not progress.

### Moonshot 9 — SomaMode: enforced guide → dry-run → drive ladder

**Bet:** a small model's failure is often not an inability to produce a patch, but a false belief that it has located the problem. Veilrig and DeskDive make authority a separate, enforced layer. We can make the same separation in Soma's coding loop.

**Build**

- **Guide mode:** identify the failing symbol/span and state the intended invariant. No code is applied.
- **Dry-run mode:** predict whether a proposed patch will compile and pass a specific likely test; cite the prediction evidence. No execution of the patch occurs yet.
- **Drive mode:** emit/apply the final patch only if the previous staged result has been accepted by an independent check (AST existence, diff applies, compiler diagnostics, or cheap test).
- Log per-stage outcome and calibration. Use the stage labels as auxiliary training signals; the final grader is still the real verifier.

**Why it is not just prompting:** the mode and authority are enforced by the runtime, not by a request in the prompt. The model that proposes a patch is not allowed to declare its own check passed. This mirrors the genuine part of Veilrig's dry-run/guide modes and NOCA's evidence-gated completion.

**First test:** on a fixed failure set, compare a single-pass baseline with the three-stage loop at matched total prompt+generation tokens. Measure (a) correct target localisation, (b) false-confident "done" rate, (c) final exact pass rate. If it only adds tokens with no accuracy or calibration gain, park it.

### Moonshot 10 — SomaPin: state-pinned replay rather than blind retries

**Bet:** many self-improvement errors come from replaying an old lesson against a changed world. NOCA lets an action run only against the observation state it was chosen from; Soma can do the same for training evidence and retries.

**Build**

- Give every training and evaluation item a state tuple: task specification hash, input format/schema version, toolchain version, verifier version and generator version.
- When replaying a trace or retrying an action, look up the tuple. If it changed, re-run a cheap observation/probe (a fresh compile/schema read) before using the old completion. Never silently reuse a conclusion that was valid for a different state.
- When a change is detected, convert the paired old/new states into a **difference-transport example**. Train the model to predict the *difference in outcome*, not to repeat the stale answer.
- Couple this to the twin-ladder silent-change rung from the main report. The policy should distinguish "same state, retry" from "new state, re-observe".

**First test:** create a small set of fifteen old tasks and fifteen changed twins. Compare three retry strategies: unconstrained retry, always re-read, state-pinned revalidation. Count false confident answers and wasted attempts. The practical success condition is fewer wrong "done" outputs at lower cost than always re-reading.

**Why it matters:** it turns NOCA's staleness control into a general data-validity principle for a self-improving harness, not a desktop-only feature.

## 5. Experiment queue and gates

Run these in order; stop early if the control rejects the mechanism.

1. **J0 — Replicate the JEPA test cleanly.** Re-run Wave 280/287/290/294 protocols with DPO-only, shuffled-correspondence and uniform-weight controls, two seeds, and fresh tasks. Success: transport beats its controls on paired fresh tasks. This is the single highest-value JEPA experiment because it determines whether Moonshot 6 is based on a real effect.
2. **J1 — Target-form/correspondence factorial.** Only after J0: visible vs masked, continuous vs prototype, surprisal vs uniform, frozen vs EMA. Use the 360° paper as the design template, not as proof.
3. **J2 — Repair transport.** Only if J0/J1 pass. Target the common residual failures and compare ordinary repair DPO against matched-correspondence repair transport.
4. **J3 — SomaDecide audit.** Re-audit P25/P28 first: remove source/time leakage, add feature-only baselines, use fresh task groups. If a small typed readout beats all simple controls at matched verification budget, promote it.
5. **J4 — SomaHand prototype.** On the residual mechanisms only, with end-to-end verified solves as the gate.
6. **J5 — SomaMode / SomaPin.** These are behaviour and safety bets; they need explicit false-"done" and calibration metrics, not just pass rate.

### Metrics for the JEPA research

- **Paired exact solve delta** against DPO-only, same task and seed policy.
- **Transport advantage** = `(DPO+transport − DPO-only)` on shared task pairs; report uncertainty.
- **Alignment check** = loss for true correspondence minus shuffled/corrupt correspondence. If the loss cannot tell aligned from unaligned on held-out pairs, it is not a usable transport objective.
- **Cost** = training seconds and VRAM for transport; deployment FLOPs must remain unchanged after projector discard.
- **Retention** = held-out core and previously passing skills, measured paired.

## Sources

- [Original audit](./GEMINI_FINDINGS_AUDIT_AND_BUILD_PLAN_DEC19.md)
- [Wave 280 experiment](../../soma-next/moonshot/experiment_wave280_jepa_vis_asym_1p5b.py) and [result](../../soma-next/moonshot/wave280_jepa_vis_results.json)
- [Wave 283 direct 360°-JEPA probe note](../trajectories/notes/wave283-mb-jepa-3d-world-probe.md), [r002 note](../trajectories/notes/wave283-r002-mb-jepa-3d-world-ln.md), and [r002 result](../../soma-next/moonshot/wave283_r002_360jepa_results.json)
- [P25 real Delta-JEPA report](../../colab-soma/reports/p25_real_delta_jepa.json), [P28 distilled report](../../colab-soma/reports/p28_tiny_jepa_distill.json), [P7 reranker report](../../colab-soma/reports/p7_inkling_bo4_jepa.json), [P4 synthetic report](../../colab-soma/reports/p4_delta_jepa.json)
- [360°-JEPA paper](https://arxiv.org/abs/2612.22573) — visible-ray transport and target-form ablations
- [NVIDIA NOCA](https://github.com/NVIDIA/NOCA), [Lite mode](https://github.com/NVIDIA/NOCA/blob/main/agent/docs/guides/lite.md), [security controls](https://research.nvidia.com/ai-security/five-controls-help-keep-computer-use-agents-within-scope)
- [DeskDive](https://github.com/lymvista/DeskDive), [Dexter-1](https://huggingface.co/SteelmanLabs/Dexter-1-0.8B), [Veilrig](https://github.com/Samad126/veilrig), [VLX-Decide](https://huggingface.co/omlab/VLX-Decide-1.0-2B)
- [WikiSkill](https://arxiv.org/abs/2608.27454), [RSI-Drift](https://arxiv.org/abs/2612.21771), [CLAM](https://arxiv.org/abs/2611.20759)
