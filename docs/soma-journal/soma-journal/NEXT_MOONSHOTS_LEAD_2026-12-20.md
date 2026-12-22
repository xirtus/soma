# NEXT_MOONSHOTS_LEAD — eight new candidate experiments after the v4.12 recovery gate

**Date:** 2026-12-20 (evening, ~20:00Z)
**Asked by:** lead, issue #70 queue re-sort (comment 2026-12-20T19:54Z)
**Status:** proposal only. **Nothing in this file has been run and no result is claimed.** No GPU/Colab session was touched and no existing file was modified; this is the only file written.

Read before writing: `docs/soma-journal/SOMA_CONSOLIDATED_HANDOFF.md`, `ROUND_58_STATE_SNAPSHOT.md`, `COLAB_QUEUE_12_MORE_MOONSHOTS_DEC19.md`, `COLAB_QUEUE_JEPA_LEAD_MOONSHOTS_NEXT.md`, issue #70 comments through the lead-takeover comment (#246), `soma-next/moonshot` post-13:00 files, `.soma/tier1/roster_v2.json`, `.soma/tier1/t1_02r_roster_v2_results.json`, `.soma/failure_wiki/patterns/*`, and five same-state v4.12 result JSONs.

---

## 0. Baseline used here

### 0.1 State at write time

- **v4.12 record (pre-loss):** 427/448 (355 Stage-1 + 72 Stage-2 rescues), 5.479 MB. Five pre-loss evaluations of the same 5.479 MB state, across protocol variants (original, post-patch verifier, corrected errata, two seeded), scored **427, 426, 423, 421, 427** → mean **424.8, sd 2.68**. Stage-1: 355/354/353/351/349 (mean 352.4, sd 2.41); Stage-2 rescues: 72/72/70/70/78 (mean 72.4, sd 3.29); corr(Stage-1, rescues) = **−0.59**; **23/44 skill totals and 32/44 Stage-1 arm counts changed** across five same-state runs. Treat this as the empirical "no capability change" envelope, not as independent seed noise (protocols differ among the five).
- **Corrected benchmark** (`T1-03` errata: `bit_crc8` expected 0x97; graph_bfs `max_t=420` + `<limits.h>`; patched verifier): v4.12 was **423/448** (353 + 70) at 1645.5 s. **v4.12R** (regenerated sort teacher) scored 424 and 422 on the original benchmark and **416** corrected → KILL, not kept.
- **Reconstructed v4.12** (Wave-326 sort teacher payload CRC 0x52C3A1E0 recovered; 44 skills, 89 verified members): **5,744,781 bytes**, SHA-256 `048ce0ea81baafda3239af165842a7dd6f97ce8fdc049cffe078897a66b632f7`. Corrected 448-task benchmark was **live on `soma-wave338-recovery` (L4) when this was written; its result had not landed**. Byte-for-byte identity with the lost original archive is unverified (original digest unavailable).
- **Headroom is real but saturating:** +12 extra samples at both stages → 435 (wave350, 1945.8 s; wave351 434, 1985.4 s); +48 extra → **435 again** (wave352, 2659.2 s, HEADROOM_FAIL). More same-weights sampling is not the last-mile.
- **Teacher protocol:** union **446/448** (14B → 32B rescues on the 13 residuals, W353–W357; 11/13 residuals); after T1-03 evaluator repairs **448/448 accounting only**, not a bundle. Teacher sweeps are stopped; 14B past ~16 samples and 32B past ~24 did not close 176/336 (both were evaluator defects).
- **Gate tooling:** roster_v2 sha `b907e22b…`, canary35 (35), frontier85 (85, includes residual13 and common_final7), residual13 = `[7,12,47,175,176,182,242,243,308,309,336,399,425]`. T1-02R same-checkpoint null control: **PASS** — canary 0 confirmed regressions (35 attempts), frontier 85 ties, 1999.5 s.
- **Verifier:** D12-11 showed old C99 verifier accepted **60/100** wrong candidates (exit/constructor). After sentinel + assert/trap/keyword-macro patches, candidate and harness are compiled as **separate TUs**; central sha `d89ac6e6…`; 7/7 unit tests, valid refs 10/10. Not a proof of universal immunity.
- **Budget:** ~4029 CU, L4 2.73 CU/hr; A100 80GB = capacity, not permission. One CU = 22.0 L4-minutes; 15 L4-min = 0.68 CU; 30 min = 1.37 CU.

### 0.2 Closed lines (do not reopen without a new mechanism)

| line | verdict | what is closed |
|---|---|---|
| J0-01 visible-token transport | KILL | transport vs DPO-only/shuffled; no lift (80 paired evals). JEPA training line closed |
| M7-01 P25 reranker leakage | AUDIT_KILL | P25 "0.9968" was source/time leakage; no semantic signal shown |
| D12-01 SomaSplat | KILL | Gaussian routing top-1 .78–.80 vs logistic .855/.898 |
| D12-06 SomaResect | KILL | one-direction layer-14 ablation not selective; dsu improved, sparse collateral |
| D12-07 SomaOracle | DATA_BLOCKED | ledger lacks pre-outcome config fields; not a KILL of the idea |
| D12-11 | completed attack→patch | verifier immune hardening (continued); not a capability line |
| teacher sweeps / extra sampling | stopped / plateau 435 | no more same-weights sampling or 14B/32B sweeps |
| failure-wiki dead patterns | seeded | `linear_alpha_blend_regression`, `single_skill_cart_swap_regression`, `seed_variance_unreplicated_gain`, `stage2_turn_extension_no_gain`, `14b_teacher_distill_no_net_gain` |

### 0.3 Measured cost ruler (L4 unless noted)

| operation | measured | L4-min | CU |
|---|---:|---:|---:|
| full 448 corrected v4.12 run (both stages) | 1645.5 s | 27.4 | **1.25** |
| Stage-1 only, 448 (1.5B, Bo4) | 701.1 s | 11.7 | 0.53 |
| Stage-2 only, 448 (3B turn loop) | 916.0 s | 15.3 | 0.69 |
| 448 headroom, +48 extras | 2659.2 s | 44.3 | 2.02 |
| paired canary35 + frontier85 null (two checkpoints) | 1999.5 s | 33.3 | **1.52** |
| one skill training wave + 10-task eval | 190–290 s | 3–5 | 0.14–0.22 |

Derived: ~0.96 s per Stage-1 generation in the corrected run (≈727 generations / 701 s). The paired 35+85 gate (1.52 CU) costs ~0.27 CU more than one full 448 run (1.25 CU). Use the **frontier85 paired confirm (~1.07 CU) instead of a full 448 rerun plus a second confirmation run** whenever possible.

---

## 1. Candidate cards (N1-01 … N1-08)

All IDs are new; none of `N1-*` appears in the journals or the issue thread. Every card states its cheapest falsifier first. "Full-run cost" means the cost of a proper confirmation, not the cost of the first shot.

### N1-01 — **SomaCross**: try the 43 arms the router did not pick

**Hypothesis / mechanism.** The cascade routes each task to one arm (TF-IDF + ridge on prompt text) and, on failure, escalates to the 3B model with *that same skill*. The 44 adapters are all low-rank deltas over the same 1.5B host, trained on overlapping C/Python/algorithmic tasks. A failed `bit_c99` task may be solvable with `hash_bloom_c99` or `crypto_c99`'s delta. That cross-arm coverage has never been measured. Build the 13 × 44 **arm×task matrix**: same prompt and `max_t`, each arm's `dora_w15` delta, **one greedy Stage-1 generation**, existing verifier, and count verified passes by non-routed arms on tasks the standard protocol misses. If there is signal, turn it into "Stage 1.5": after a verified Stage-1 failure, try the top-k alternative arms (ranked by TF-IDF similarity of the prompt to each arm's *training* prompts) before spending a 3B turn.

**Why it could matter.** This is a potential free +1..+5 on the residual core and, more generally, a test-time ensemble over artefacts that already exist. It also produces a 44 × 13 skill-transfer matrix — the first empirical skill graph worth routing on, and a direct input to any composition bet (N1-03/D12-08).

**Cheapest decisive kill-shot (L4, <15 min).** Residual13 × the 12 nearest alternative arms = 156 single greedy generations (≈ 150 s, 0.11 CU) using the benchmark's own `dora_w15` state and `verify`. If zero new solves, extend once to all 44 arms (572 generations, ≈ 9 min, 0.41 CU) before KILL. (Per-arm prompt batching as in the benchmark; no retries, no feedback.)

**Full-run cost.** Kill-shot 0.11–0.41 CU; if signal, a frontier85 paired confirm ≈ 1.07 CU; promoted policy evaluated on 448 ≈ 1.25 CU. Confirm readout via `shadow_gate` (wins/losses, exact McNemar, delta-LP, zero canary regressions).

**Exact success criterion (pre-registered).** ≥2 of residual13 newly pass via a non-routed arm on one greedy sample; AND on frontier85 the cross-arm policy yields wins−losses ≥ 3 with one-sided exact McNemar p ≤ 0.05 and **0** confirmed canary35 regressions. If 1 new solve only, report as information, no promotion.

**Independence from killed lines.** Different from D12-01 (a learned Gaussian router on `h_mid`; KILL) — no new classifier was trained and no `h_mid` is used; different from sampling plateaus (same weights/arm); not D12-06 weight surgery; not teacher sweeps; not alpha merging. Oracle-routing (choose the gold arm up front) gave only +3 Stage-1 / −3 total, but **fallback after a verified failure over all arms was never tested**.

**Reuse.** `experiment_wave338_soma_v412_corrected_benchmark.py` (`ARMS`, `ALPHA_15_MAP`, `dora_w15` construction, `eval_items`, `verify`), `soma_v2_engine.verify_c99_fenced`, `.soma/tier1/roster_v2.json` (`residual13`), `shadow_gate.py`, `tier1_eval_log.py`.

---

### N1-02 — **SomaGauge**: a null-calibrated gate and power table from the five same-state runs (no training, CPU)

**Hypothesis / mechanism.** The only null control (T1-02R) compares one checkpoint against itself and returned 85/85 ties: it proves determinism, **not** the false-KEEP rate for a statistically equivalent retrained candidate. Five pre-loss v4.12 evaluations of the same state moved the total by 421–427 (sd 2.68) and moved 23/44 skill totals. Use that empirical envelope (per-skill count vectors from the five result JSONs, plus the per-task arrays in wave350/351/352 for task-level flips) to (a) compute the false-KEEP probability of every historical threshold ("Stage-1 ≥ 354", "total ≥ 423", "beat champion by 1") under skill-block resampling/permutation; (b) compute the minimum detectable effect (MDE) for the 35/85 rosters and for 448; (c) propose a pre-registered rule with null FPR ≤ 5% and ≥80% power to detect the equivalent of +3 total; (d) quantify CU per true KEEP. Note the observed Stage-1/Stage-2 anti-correlation (−0.59): a Stage-1 threshold alone is the wrong gate.

**Why it could matter.** Every future KEEP/KILL rides on this. It explains why 426, 423, 424, 422 were called KEEP/KILL at different moments and would stop ~1.25-CU reruns chasing ±3 wobble. It converts the gate into an explicit power statement — the accept/reject criterion of the RSI loop — at zero GPU cost.

**Cheapest decisive kill-shot (CPU only, < 1 day).** A single script on the five result JSONs + roster_v2 + wave350/351/352 arrays. Success requires it to (i) reproduce the observed total sd 2.68 within ±0.3 by resampling 44 skill blocks, (ii) produce a rule with null FPR ≤ 5% (10k resamples) and ≥80% power for a +3 total-equivalent effect, (iii) flag **all five** same-state reruns as non-KEEPs. If no achievable statistic meets (ii)–(iii), that is the finding: report the power table and recommend 2-seed confirmation instead — kill the gate-redesign claim, keep the table.

**Full-run cost.** CPU, hours; no L4. Deliverable: a reusable threshold config/field list for `shadow_gate.py` and `tier1_eval_log.py`.

**Exact success criterion.** Rule accepted at the three numeric thresholds above; written down before any GPU run. Never fit a threshold on canary35 or frontier85 labels.

**Independence.** No weights changed; distinct from T1-02R (same-checkpoint determinism), distinct from CL-01 (BO4 sampling-noise audit, never run); not a rerun of any kill.

**Reuse.** the five `wave338_v412_*_results.json`; `v412_score_distribution_summary.json`; `.soma/tier1/roster_v2.json`; `wave350/351/352` per-task arrays; `shadow_gate.py` (exact McNemar, delta-LP, early abort); `tier1_eval_log.py` record schema.

---

### N1-03 — **SomaAngle**: do the 44 DoRA deltas live in separable subspaces? (CPU geometry, no training)

**Hypothesis / mechanism.** The cascade's 44 1.5B skill deltas are rank-4 low-rank updates (observed: 18 entries per teacher cart = 6 layers × 3 projections, rank 4, dims 1536/1536/256; the local `soma_v47_ternary_44skill.soma_cascade` is a gzip tar with 90 members including `1p5b_*.tcart`/`.soma_cart` and `manifest.json`). For each skill pair (s,t) compute the principal angles / canonical correlations between their per-layer column/row subspaces, aggregate to a 44×44 overlap matrix. Prediction: merge harm is a function of overlap (high overlap → interference/redundancy; near-orthogonal → safe additive composition); if true, the matrix is a cheap pre-screen for all 946 pairs and a direct prior for **D12-08 SomaAtlas** (the lead's mandatory next call if the gate fails). Then pick a low-overlap pair and test pure orthogonalized addition (no α sweep) with `apply_svd_guarded_hive`.

**Why it could matter.** Composition is how 44 skills become more than 44×10 tasks. The only composition gadget we have (linear alpha blend) is a dead region; a cheap geometry would tell us *which* pairs can merge (fixing the confound that α blending was killed for at fixed α, on a particular pair), explain the five seeded linear-alpha KILLs, and decide whether the shared-dictionary assumption behind D12-08 has any chance **before** a GPU run.

**Cheapest decisive kill-shot (CPU only, NumPy; < 1 day).** Parse the 44 1.5b cart payloads straight from the local gzipped cascade tar (stdlib tarfile + gzip; a pure-NumPy 4-bit unpack is ~40 lines — no torch needed). Compute the 44×44 angle matrix. Kill if the overlap is uniformly high (no usable pair separation), or if overlap does not order the existing labelled merge outcomes: **≥8 labelled pairs with leave-one-out AUC ≥ 0.8** for predicting retention. (If <8 labelled pairs exist, downgrade to reporting the geometry + the ten lowest-overlap pairs and run one cheap merge probe.)

**Full-run cost.** CPU < 1 day. Follow-up merge probe: 2 skills × 10 tasks × two cart configurations ≈ 1–3 min L4 (single-skill training waves run 190–290 s; a merge eval needs no training).

**Exact success criterion.** The overlap scalar predicts merge outcome with LOO AUC ≥ 0.8 on ≥8 labelled pairs, AND ≥10 of 946 pairs fall below a pre-set canonical-correlation cutoff; then one such pair merged by orthogonalized addition preserves both parents' own 10-task panels within 1 task (paired). Otherwise report the geometry as a negative result and stop the dictionary path.

**Independence from killed lines.** D12-06 killed a single activation-space ablation *direction* — this is weight-space geometry of low-rank DoRA subspaces; D12-01 killed an input-space Gaussian router; linear-alpha blending is dead as a *procedure*, this asks which pairs are mergeable and why. No training. D12-08 (whole dictionary) has not been run; this is its cheap pre-check, not a duplicate.

**Reuse.** cart loader format from `experiment_p11_1_cross_domain_polymath_fusion.load_soma_cart` (an equivalent NumPy reader is trivial); `apply_svd_guarded_hive`; `experiment_wave127_ternary_batched_15skill_cascade.pack_ternary_bytes`; `experiment_ledger.jsonl` merge receipts; D12-06 report; failure-wiki patterns; D12-08 card text.

---

### N1-04 — **SomaFuzz**: a second oracle — random-input differential fuzzing of accepted answers

**Hypothesis / mechanism.** After D12-11 we know the verifier is the weakest link. The only test each task enforces is its 1–3 hidden harness cases. For 3 families first (`bit_c99`, `sort_c99`, `vec_c99`) write a small independent Python reference from the prompt spec, and for every candidate the current cascade **passes**, run the compiled C function on N = 200 random + boundary inputs (type-aware generator) and compare with the Python reference. Count "accepted-but-wrong". This is a *generalisation* audit of the verifier (accepted answers may be harness-overfit), not an attack on its mechanics.

**Why it could matter.** If accepted answers fail random inputs, the "423/448 = 94.4%" number is inflated and the gate is measuring the wrong thing; a fuzz-verified metric becomes the new reward. If not, the benchmark's claim is much stronger. Either way this is the cheapest direct estimate of what the 448 number means.

**Cheapest decisive kill-shot (L4 < 15 min + CPU).** Collect accepted Stage-1 outputs for 3 skills × 10 tasks (greedy only, stage-1-only path: ~30 task generations ≈ 30–60 s), then CPU fuzz with the Python references. ≥1 accepted-but-wrong candidate → the gate has a real hole; expand. If 0 across 30 accepted candidates and 3 families, deprioritise (report as a positive generalisation statement for those families).

**Full-run cost.** 3 skills: ≤ 0.1 CU L4 + CPU hours. Full 448 Stage-1 collection (~0.53 CU, 11.7 min) + CPU fuzz; a fuzz-gated 448 pass adds one more 448 run (1.25 CU) only after the kill-shot hits.

**Exact success criterion.** At least one accepted answer fails the Python reference on ≥1 of 200 random inputs, while independent reference implementations pass the new gate ≥ 29/30 (no false rejection), and the new fuzz pass rate is reported separately from the harness pass rate. If the gap is zero on 3 families, no promotion, but record "harness-generalisation check passed".

**Independence from killed lines.** Not D12-11 (its attacks were programs designed to make the verifier accept; this samples inputs for *ordinary* accepted answers); not Oracle Mutation Coverage (mutants around one test — here random inputs vs a spec reference); not J0/M7/D12-01/06. Uses no training.

**Reuse.** `verify_c99_fenced` compile path + task tuples (`BIT_UNSEEN_10`, `SORT_UNSEEN_10`, `VEC_UNSEEN_10` and their harness strings); Stage-1 harness loop; `tier1_eval_log.py` record writer; hardened verifier regression suite `test_verify_c99_fixed.py`.

---

### N1-05 — **SomaDual** (wild bet, proof-carrying): C + independent Python reference + machine-checked agreement certificate (L4 < 15 min)

**Hypothesis / mechanism.** Ask the 1.5B for **two independent implementations of the same prompt spec** — the C function and a short pure-Python reference — plus a *certificate*: a table of K = 64 random inputs with both outputs. Our checker runs the C on those inputs and compares with the Python; disagreement rejects. The certificate is checked without trusting the candidate's own test harness, is cheap (CPU), and forces spec-level rather than one-harness correctness. This is the candidate-provided, machine-checkable "proof" cousin of D12-11's attack loop.

**Why it could matter.** It is a verification primitive that generalises beyond the hidden harness and gives a dense per-task certificate that can be used for training/rejection. If it works, every future KEEP can be certified instead of harness-passed.

**Cheapest decisive kill-shot (L4 < 15 min).** 2 skills (`bit_c99`, `vec_c99`) × 10 tasks, one prompt template, one greedy generation each. Check: (i) valid C and Python emitted in ≥ 8/20; (ii) harness-pass rate relative to the standard prompt does not fall by > 50% (format burden); (iii) does the dual certificate catch any harness-passing candidate? If the model cannot emit a valid dual output for ≥ 40% of tasks, KILL (format burden).

**Full-run cost.** 2-skill kill-shot ~0.05–0.1 CU. Full 448 dual-certified run ≈ 1.5–2× a standard 448 run (two languages to generate: ~2–2.5 CU).

**Exact success criterion.** ≥1 harness-passing candidate is rejected by the dual certificate, while ≥90% of harness-passing candidates are dual-certified; certified pass rate reported separately. ≥1 caught wrong-accept plus no false rejection of the known-good references.

**Independence.** Not D12-11 (no attack templates; candidate-supplied certificate); not D12-05 SomaProof (no solver/theorem prover, no invariant generator — pure differential agreement); no training.

**Reuse.** hardened C99 verifier compile path from `soma_v2_engine.verify_c99_fenced`; task tuples and prompt strings; `test_verify_c99_fixed.py`; Stage-1 loop.

---

### N1-06 — **SomaEcho**: test-time in-context teacher traces for the residual13 (no training)

**Hypothesis / mechanism.** The 14B/32B teacher *solved* 11 of residual13; the teacher outputs were to be frozen as distillation data, but the local receipts hold only metadata (`per_task` has skill/greedy/sampled/solved), so the raw text must be frozen or regenerated first. Use each verified teacher solution as a **one-shot in-context exemplar for the 1.5B on a different residual task of the same skill** (prompt = exemplar prompt + solution + target prompt). No weight change, so it avoids the dead `14b_teacher_distill_no_net_gain` region and the closed JEPA training line. If traces are unrecoverable, fall back to self-generated verified exemplars: run the 1.5B on the other 9 tasks of the same skill and use a verified success as the example.

**Why it could matter.** The known gap (1.5B/3B fail, 14B succeeds) is 11 tasks; a test-time bypass would raise the ceiling with zero training. It also tests whether the gap is capability or prompting/format.

**Cheapest decisive kill-shot (L4, < 5 min).** residual13, one exemplar per task (same skill, different task), single greedy Stage-1 generation, existing verifier. ≈ 13–13×2 generations ≈ 1–2 min. Success ≥2/13 newly pass. If 0 → drop the in-context route for teacher traces.

**Full-run cost.** ~0.05 CU kill-shot; if signal, frontier85 paired confirm ≈ 1.07 CU; optional 448 ≈ 1.25 CU. Data prerequisite: freeze the 11 traces (hash + prompt/output) — currently absent locally; do not spend GPU regenerating teacher sweeps for this.

**Exact success criterion.** ≥2 of residual13 pass with the exemplar prompt (verified), then on frontier85 wins−losses > 0 with one-sided McNemar p ≤ 0.05 and 0 canary35 regressions.

**Independence from killed lines.** No weight update (not teacher distillation, not JEPA); not sampling; not routing; not merge. Distinct from M9 SomaMode (no enforced ladder).

**Reuse.** `wave353–357` teacher receipts (metadata for target list); `experiment_wave338_soma_v412_corrected_benchmark.py` Stage-1 path; verifier; roster_v2; `tier1_eval_log.py`.

---

### N1-07 — **SomaNeedle** (best training bet): span-localized verifier-error DPO, with a whole-output DPO control

**Hypothesis / mechanism.** The current feedback loop hands the whole failure text back and resamples whole programs. A verifier error usually names the exact wrong value (`FAIL expected 0x97 got 0x95`). Convert it into a *minimal contrast*: identical prefix/logits, prefer the corrected literal/expression over the candidate's wrong token(s) (span-level DPO / token-advantage), restricted to the failing skill's cartridge, with a null-space guard on canary prompts. Positive continuations come from the verified teacher trace (or the 3B's verified success), **with a matched whole-output DPO control** to isolate the span mechanism from extra teacher data.

**Why it could matter.** It is a training signal at the granularity the verifier actually provides, and cheap (one skill ~5 min L4). If span-level credit beats whole-output DPO at equal steps, it changes how every future failure is turned into data (the RSI loop's inner gradient).

**Cheapest decisive kill-shot (L4, ~10–15 min).** First CPU: check whether the verifier error strings for the 11 residual tasks localize a literal/span (e.g. from the T1-03 residual audit / re-running one fast verifier pass). If <5 of 11 localize → no span signal, kill the mechanism. Then one skill: train span-DPO vs matched whole-output DPO at equal steps/params on 10-task panel; if span-DPO is not ≥2 tasks better than its control (same-skill panel), kill. 

**Full-run cost.** One skill wave 190–290 s (0.14–0.22 CU); eval frontier85 single ~5 min; a promoted candidate would need paired frontier85 (~1.07 CU) and optionally 448 (1.25 CU).

**Exact success criterion.** Span-DPO beats matched whole-output DPO by ≥2 tasks on the skill's held-out panel at equal steps and equal teacher data, with 0 confirmed canary35 regressions; then frontier85 wins−losses > 0 (p ≤ 0.05).

**Independence from killed lines.** No hidden-state transport (J0), no plain teacher-output distillation (`14b_teacher_distill_no_net_gain`), no alpha merge, no stage-2 turn extension. Distinct from M8 SomaHand (that is an inference-time edit policy; this is a training loss). Distinct from M9 SomaMode. If M8 runs first, this is its loss ablation.

**Reuse.** `distill_nullspace_dpo_cartridge` / `collect_wide_core_basis` imports already used by `experiment_wave161_sort_c99_rsi.py`; `apply_svd_guarded_hive`; failure-wiki citation gate; `tier1_eval_log.py`; `shadow_gate.py`; T1-03 residual audit + verifier error strings.

---

### N1-08 — **SomaWeave** (wild bet, compositional skill): chain existing skills into a 20-task composition panel and measure zero-shot composition

**Hypothesis / mechanism.** The 448 suite is 44 independent single-skill panels (10–16 tasks each) and is nearly saturated. It never asks whether the cascade can **compose** two of its skills: e.g. `sort_c99` → `rle_hist_c99`, `parse_lex_c99` → `graph_bfs_c99`, `bit_c99` → `crypto_c99`, `vec_c99` → `matrix_c99`, feeding one function's output into another's spec. Author 20 two-stage composition tasks (16 train-like + 4 sealed) with a harness that requires the composed result and is independently checked by the reference. Run the current cascade zero-shot (no new training). Measure: valid tasks, cascade pass rate, router choices, whether error is in part A, part B, or the join.

**Why it could matter.** If the cascade is at ~95% on 448 but ≤50% on compositions, the next capability frontier is defined and un-gamed — a direct target for D12-08/D12-04 and for any compositional skill idea. A "compositional skill" would be the only way to keep scaling past the existing benchmark. This does not replace Succession Benchmark (fresh-seed twins) — it changes the capability type, not the sample.

**Cheapest decisive kill-shot (L4, ≤ 5 min).** Write **4** composition tasks (one per pair), verify their reference composition passes, then run the v4.12 1.5B + 3B once on them (≤ 2 min). If ≥3/4 pass zero-shot, the suite is too easy → kill. If ≤1/4 passes, build out the 20.

**Full-run cost.** Authoring ~0.5–1 day CPU (prompts + harnesses from existing signatures/exports); measurement ~0.05–0.2 CU; a training follow-up would be the real cost (not part of the kill-shot).

**Exact success criterion.** Composed suite valid: independent reference passes all harnesses; current cascade solves ≤ 10/20; and (follow-up) a targeted composition intervention improves composed held-out by ≥3 tasks while canary35 / 448 has 0 regressions.

**Independence from killed lines.** No weight mathematics; not D12-06/01; not linear alpha merge; Succession Benchmark is a fresh-seed twin, this is a capability-type shift; not a sampling change; not a teacher sweep.

**Reuse.** task tuples + prompts/harness strings (`SORT_UNSEEN_10`, `RLE_UNSEEN_10`, `BIT`, `CRYPTO`, `LEX`, `GRAPH`, `MAT`…), `verify_c99_fenced`, Stage-1/Stage-2 loop; `tier1_eval_log.py`.

---

## 2. Summary matrix

| ID | name | kind | first-signal cost | full cost | key gate |
|---|---|---|---|---|---|
| N1-01 | SomaCross | no-training, L4 | ≤ 10 min, 0.11–0.41 CU | 85-pair 1.07 CU; 448 1.25 CU | ≥2/13 alt-arm solves → 85 wins−losses ≥3, p≤.05, 0 canary |
| N1-02 | SomaGauge | no-training, CPU | hours, 0 CU | 0 CU | null FPR ≤5%, power ≥80% @ +3, all 5 nulls fail gate |
| N1-03 | SomaAngle | no-training, CPU | <1 day, 0 CU | CPU; 1 merge probe 1–3 min | LOO AUC ≥.8 on ≥8 labelled pairs; ≥10 low-overlap pairs |
| N1-04 | SomaFuzz | measurement, CPU+L4 | 3 skills stage-1, ≤0.1 CU | 448 S1 0.53 CU + CPU | ≥1 accepted-but-wrong; refs still pass ≥29/30 |
| N1-05 | SomaDual | wild / proof-carrying | 2 skills, ≤0.1 CU | 2–2.5 CU (dual 448) | ≥1 harness-pass rejected by certificate; ≥90% certified |
| N1-06 | SomaEcho | no-training, L4 | ≤5 min | 85-pair 1.07 CU | ≥2/13 new solves → 85 confirm |
| N1-07 | SomaNeedle | training | CPU localisation +1 skill ~0.2 CU | 85-pair 1.07; 448 1.25 | span-DPO ≥2 tasks over matched control; 0 canary |
| N1-08 | SomaWeave | wild / compositional | author + ≤5 min | authoring day + tiny | ≤10/20 zero-shot; composed +3, 0 canary |

---

## 3. Top 3, ordered by value / cost

1. **N1-01 SomaCross.** Cheapest direct capability probe in the whole list (0.11 CU for the first shot), attacks exactly the residual13 the benchmark's last mile is made of, and produces a reusable 44×13 transfer matrix. Nothing in the killed list has tested a verified-failure-triggered cross-arm fallback. Do it whichever way the gate lands (on v4.12-reconstructed if it passes; on the intact v4.7 bundle if not).
2. **N1-02 SomaGauge.** CPU-only and protects every future KEEP. The five same-state runs already show ±3 wobble and a Stage-1/Stage-2 anti-correlation; turning that into a pre-registered, power-stated gate costs no GPU and makes the rest of this list interpretable. It is also the "no training" scoring/gate answer the lead asked for.
3. **N1-03 SomaAngle.** CPU-only, reads the 44 cartridges already sitting in the local gzipped cascade, and is the cheapest way to find out whether composition (the only way past 44×10) is even geometrically plausible. It is the mandatory pre-check for D12-08 SomaAtlas if the gate fails: spend an hour of NumPy before spending L4.

Next L4 spend only after these: **N1-04 SomaFuzz** (≤0.1 CU; tells us what the 423 number means), then **N1-06 SomaEcho** (≤0.05 CU), then **N1-05 SomaDual** (≤0.1 CU), then **N1-07 SomaNeedle** (training, the best non-cheap bet), then **N1-08 SomaWeave** (authoring effort).

---

## 4. Playbook (one page)

### If the v4.12 reconstruction **passes** its gate (corrected 448 inside the pre-registered bound / canary 0 regressions / frontier not negative)

1. **Same day, L4 ≤ 10 min:** run **N1-01 SomaCross** on residual13 with the recovered bundle. In parallel (CPU, free): **N1-02 SomaGauge** and **N1-03 SomaAngle**.
2. If SomaCross ≥2 new residual solves → **frontier85 paired confirm** (shadow_gate, ~1.07 CU). Only on a confirmed pass, add the "try k alt arms after a verified Stage-1 failure" step to the cascade (no retraining) and do **one** 448 run (1.25 CU) for the record.
3. If SomaCross fails → **N1-04 SomaFuzz** (≤0.1 CU) to re-check what the 95% number means, then **N1-06 SomaEcho**. Do **not** start N1-07 training until one cheap probe passes.
4. Do not rerun a full 448 to "look for" a pass, and do not re-open the killed blocks without a new mechanism.

### If the gate **fails** (reconstruction below its bound)

1. **Do not rerun the corrected benchmark for a friendlier sample.** v4.12R/regeneration stays closed; fall back to **v4.7**, and act on the lead's decision that **D12-08 SomaAtlas** is the mandatory next call.
2. **Before any D12-08 GPU spend, same day CPU:** **N1-03 SomaAngle** (is the dictionary assumption geometrically possible? are the deltas near-collinear?) and **N1-02 SomaGauge** (what would a KEEP even mean at this noise level?). If SomaAngle says the 44 deltas are near-collinear / overlap carries no merge signal, stop D12-08 before GPU.
3. **Gate-independent:** run **N1-01 SomaCross** on the intact v4.7 44-skill bundle (residual13 is from the same roster). It is inference-only and does not depend on v4.12.
4. Then **N1-04 SomaFuzz** to re-establish whether the "95%" instrument was ever trustworthy. Only after a cheap probe shows signal start **N1-07 SomaNeedle**.
5. No new teacher sweeps, no more same-weights sampling, no re-opening J0/M7/D12-01/D12-06.

### Budget sanity
4029 CU ≈ 1476 L4-hours — CU is not the binding constraint; L4 allocation, session lifetime and the ~±3 task measurement noise are. Persist cascade + receipts locally after every KEEP; prefer the frontier85 paired confirm (~1.07 CU) over another single 448 run plus a hoped-for seed; stop any line at its pre-registered number, not at a favourite score.

---

## 5. Deliberately not proposed here (already standing / killed)

- Already standing, **not** duplicated: Succession Benchmark / Twin Ladder (Moonshot 1), CORE retry escalator (2), Behavioural Superposition (3), Oracle Mutation Coverage (4), Counterexample Nursery (5), SomaRay repair (J1, after J0 which is KILL), M7–M10, GX-01/GX-02, G1-01 OOF heavy-tail allocation gate, D12-02…D12-05, D12-08…D12-12.
- Not proposed: another teacher sweep; another 12/48-extra sample sweep; another linear-alpha merge at a new alpha; another Gaussian `h_mid` router; another one-direction ablation; JEPA transport re-attribution; a new 2B critic; more full-448 reruns.
- N1-03/N1-04/N1-08 are intended to **de-risk or feed** the standing cards (D12-08, Oracle Mutation Coverage/Succession), not to replace them.

---

## 6. Evidence index (what this memo rests on)

- `docs/soma-journal/SOMA_CONSOLIDATED_HANDOFF.md`, `ROUND_58_STATE_SNAPSHOT.md`, `V412_SCORE_UNCERTAINTY.md`, `T1_03_*`, `D12_*`, `J0_01_CONTROL_REPORT.md`, `M7_01_P25_LEAKAGE_AUDIT.md`.
- issue #70 comments through 2026-12-20T19:54Z (#245/#246): 423 corrected, 446 union, 5-run mean 424.8±2.68, kills, 4029 CU / 2.73 CU/hr, reconstruction hash.
- `soma-next/moonshot/wave338_v412_corrected_results.json` (423, 1645.5 s, stage1 701.1 s, stage2 916.0 s), `wave338_v412_ternary_results.json` (427), `..._postpatch.json` (426), `..._seeded_results_run1/2.json` (421, 427), `wave338_v412R_corrected_results_run1.json` (416).
- `.soma/tier1/roster_v2.json` (sha `b907e22b…`, residual13 list), `.soma/tier1/t1_02r_roster_v2_results.json` (NULL_CONTROL_PASS, 1999.5 s, 85 ties).
- `.soma/failure_wiki/patterns/*` (5 seeded dead patterns), `soma-next/moonshot/failure_wiki.py`, `shadow_gate.py`, `tier1_eval_log.py`, `experiment_wave338_soma_v412_corrected_benchmark.py`, `soma_v2_engine.py`, `verify_c99_fixed.py`, `test_verify_c99_fixed.py`.
- `soma-next/moonshot/soma_v47_ternary_44skill.soma_cascade` (local gzip tar, 90 members incl. `manifest.json` and 44 `1p5b_*` carts), `soma-next/moonshot/teacher_carts/*` (14 carts, 18 rank-4 entries each, 6 layers × 3 projections; SOMA4BC1; CPU-parseable with NumPy only), `experiment_ledger.jsonl` (merge receipts).
- .soma/tier1/README.md; wave350/351/352 headroom result JSONs; issue #70 comment 14:06Z (queue order) and 16:12Z (D12 cards).

*No new result. All gates above are proposals to be pre-registered before the corresponding run.*
