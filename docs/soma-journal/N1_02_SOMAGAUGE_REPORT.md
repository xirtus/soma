# N1-02 SomaGauge — same-state noise, null calibration, and power (CPU only)

**Date:** 2026-12-20 · **Scope:** CPU only (no Colab/GPU; no existing file modified) ·
**Script:** `soma-next/moonshot/experiment_n1_02_soma_gauge.py` ·
**Results:** `soma-next/moonshot/n1_02_soma_gauge_results.json` ·
**Status:** analysis delivered; N1-02's gate-redesign success bar is **not met**.

## Bottom line

- **Observed:** the five same-state v4.12 totals are 421–427, mean **424.8**, sample sd **2.68**
  (Stage-1 352.4 ± 2.41; Stage-2 rescues 72.4 ± 3.29; corr(Stage-1, Stage-2) = **−0.59**).
  **23/44** total arm counts and **32/44** Stage-1 arm counts changed across the five runs.
  These five runs are protocol variants (original / post-patch / corrected / seeded×2), not
  independent seeds; the sd is an operational same-state envelope, not pure seed noise.
- **No resampling model reproduces the envelope cleanly.** i.i.d. task-binomial gives sd 4.69
  (+75%). Resampling the 44 skill blocks gives implied single-run sd 2.95–3.02: 0.27–0.33
  above 2.683, i.e. **borderline against the ±0.3 target** (bootstrap point estimate just
  inside, pooled sign-flip just outside). The observed envelope is narrower than every
  resampling model tried.
- **The historical thresholds are not gates.** Under a normal null calibrated to the observed
  five runs, a same-state run passes `total ≥ 423` with probability **~75–80%** (4/5 observed),
  `Stage-1 ≥ 354` with **~25–40%** (2/5 observed), and the historical joint gate with **~21–40%**.
- **Power is the blocker.** At 448 tasks under observed noise, a one-sided 5% total-score gate
  needs a difference of **≥7 tasks** vs a matched baseline but has only **~15–20% power** for a
  true +3; MDE₈₀ ≈ **9.4 tasks**. No simple total or Stage1/Stage2 statistic has FPR ≤ 5% and
  80% power at +3. **N1-02 criterion (ii) fails.**
- **Recommendation: do not adopt a total-score KEEP gate.** Use the observed band and the power
  table. A rule of "Δ ≥ 7 vs a matched same-verifier baseline" is a null-control only (it rejects
  all five same-state reruns); a +3 discovery claim needs pre-registered replication
  (~10 runs per arm, ≈25 CU at 448) or a much larger fresh holdout. The 448 is a development
  set, never a held-out generalization claim.

## 1. What data actually exists (audited)

| Item | Finding |
|---|---|
| Five baseline result JSONs | aggregate `stage1_breakdown` / `total_breakdown` only: 44 arms, sums = 427/426/423/421/427; Stage-1 355/354/353/351/349; Stage-2 72/72/70/70/78. `bundle_mb` 5.479, `sha256_verified` true, **no bundle sha, no per-task arrays**. |
| Arm sizes | from `.soma/tier1/failure_sets_v412_v415_v416.json` `arm_layout`: bug 16, rs_alg 12, 42 arms × 10 = 448. |
| Per-task arrays | exist only for wave350/351/352 (**headroom/extra-sampling protocol**): their baselines are Stage-1 347/358/363 and total 384/397/389, not 421–427; extra sampling recovers failures one-directionally (no new fails). Descriptive only, **not** same-state replicates. |
| roster_v2 | canary35 = 35, frontier85 = 85, residual13 = 13; canary ∩ frontier = 0, union = 120. Used only for roster sizes. |
| Excluded adjacent runs | deterministic 426, per-call 425/428 (these report `bundle_mb` 5.489), and reconstructed-bundle 416 (`bundle_sha256` edff888c…, different bytes). Not part of the five 5.479 MB baseline evaluations. |

The five runs recorded **2 KEEP / 3 KILL** verdicts; the original 427 is KEEP while seeded run2
427 is KILL. A total-only rule cannot reproduce the historical verdicts.

## 2. Observed five-run envelope

| run | Stage-1 | Stage-2 | total | recorded verdict |
|---|---:|---:|---:|---|
| original Wave338 | 355 | 72 | 427 | KEEP |
| post-patch verifier | 354 | 72 | 426 | KEEP |
| corrected benchmark (T1-03 errata) | 353 | 70 | 423 | KILL |
| top-level seeded run1 | 351 | 70 | 421 | KILL |
| top-level seeded run2 | 349 | 78 | 427 | KILL |

Total mean **424.8**, sd **2.683**, range 421–427; Stage-1 mean 352.4, sd 2.408; Stage-2 mean
72.4, sd 3.286; corr(Stage-1, Stage-2) **−0.594**. The sd has a χ² 95% CI of **1.61–7.71** and
leave-one-out values 1.89–3.00, with only 4 df.

**Per-arm variance.** Sum of per-arm sample variances = **9.10** (implied sd 3.02) versus
observed total variance **7.20** (sd 2.68): +1.90 of positive arm variance is offset by a net
negative cross-arm covariance sum of −1.90, i.e. the 44 arm counts are weakly negatively
correlated across runs. Mean per-arm sd is 0.31, max 1.095 (`graph_bfs_c99`).
An i.i.d. task binomial at p = 424.8/448 = 0.9482 would have variance 22.0 (sd 4.69) — 3× the
observed variance. **Observed: 23/44 total and 32/44 Stage-1 arm counts changed.**

Headroom arrays (descriptive): Stage-1 failures 101→57, 90→58, 85→45; recovered 44/32/40 with
0 new failures. Per-arm recovery rates among failing arms are strongly heterogeneous
(sd 0.39–0.41; χ²/df 1.35, 1.29, 1.40), so flips are arm-dependent — but this is a different,
one-directional protocol. Canary35 had 0 fails in all three headroom baselines (35/35, ceiling);
frontier85 had 71/60/55 Stage-1 fails and 17/16/16 final fails (68–69/85 pass, ≈80%).

## 3. Skill-block null calibration

For each of the 10 run pairs, take the 44 arm count differences (total). **Sign-flip**:
randomly ± each arm's delta and sum (20,000 draws per pair). **Block bootstrap**: resample the
44 centred deltas with replacement and sum. All seeds fixed (20261220).

| model (448 total) | implied single-run sd | sd of difference | reproduces 2.68 ± 0.3? |
|---|---:|---:|---|
| observed five runs | **2.683** | 3.795 | — (the target) |
| i.i.d. Binomial(448, 0.9482) | 4.690 | 6.633 | no (+75%) |
| 44-arm sign-flip permutation | 3.015 | 4.264 | no, +0.33 (marginal) |
| 44-arm centred bootstrap | 2.983 (pooled) / 2.95 (mean of pair sds) | 4.218 | **borderline** (+0.27–0.30) |
| sum of per-arm observed variances | 3.017 | 4.266 | ~sign-flip |
| naive resample of 44 arm rates, rescaled to 448 | 4.93 | — | **not a same-state null** (between-skill difficulty) |

**Answer: borderline at best, not a robust reproduction.** Block resampling lands 0.27–0.33
above 2.683; only the bootstrap point estimate is inside the ±0.3 window, the pooled sign-flip
is just outside. i.i.d. task-binomial is far off. A naive "resample the 44 skills" bootstrap
(4.93) is wrong for this question. On Stage-1 the failure is larger: observed sd 2.408, block
sign-flip implied 4.032, i.i.d. binomial 8.672. **Use the empirical five-run envelope as the
operational null, with its wide uncertainty; do not treat any resampling sd as a fitted truth.**

## 4. False-positive probability of historical thresholds

*Derived* — Gaussian calibrated to observed mean/sd (no continuity correction); "empirical" is
the exact 5-run frequency (n = 5, no precision).

| rule (candidate run, same state) | empirical | Gaussian (observed) | i.i.d. binomial |
|---|---:|---:|---:|
| total ≥ 423 | **4/5 (.80)** | .749 | .697 |
| total ≥ 426 | 3/5 (.60) | .327 | .453 |
| total ≥ 427 | 2/5 (.40) | .206 | .369 |
| total ≥ 428 ("beat champion by 1") | 0/5 | .117 | .290 |
| total ≥ 430 | 0/5 | .026 | .158 |
| Stage-1 ≥ 354 | **2/5 (.40)** | .253 | .454 |
| Stage-1 ≥ 355 | 1/5 (.20) | .140 | .408 |
| joint: Stage-1 ≥ 354 and total ≥ 423 | 2/5 (.40) | .208 (bivariate MC) | — |

For a difference D = candidate − same-state champion: Gaussian P(D≥1) = 39.6%, block sign-flip
40.7%, binomial 44.0% (observed pairs 6/10); P(D≥3) = 21.5% / 24.1% / 32.6%; P(D≥7) = 3.3% /
5.0% / 14.6%. Against a champion of 427, P(candidate ≥ 427) = 20.6% (2/5 observed) and
P(candidate ≥ 428) = 11.7% (0/5). Against the five-run mean, P(candidate ≥ mean) = 50%.
**"≥ 423", "≥ champion" and "Stage-1 ≥ 354" are not usable gates; the same-state FPR is
roughly 0.2–0.8.**

## 5. Power / MDE by roster size (derived)

One-sided α = .05, two independent same-state evaluations, D = candidate − matched baseline;
`sd(m) = sd(448)·√(m/448)`; `critΔ5 = 1.645·sd(D)`; `MDE80 = 2.486·sd(D)`;
`power(+3eq) = Φ((3m/448)/sd(D) − 1.645)` (the "+3 total-equivalent" effect = 3/448 = 0.67 pp).
**Rosters are not exchangeable subsets**: canary35 is 35/35 at baseline (ceiling), frontier85
≈80%, so the table is a design scaling, not a roster prediction.

| m | model | sd single | critΔ5 (tasks) | MDE80 (tasks) | MDE80 as 448-equiv | power at +3 total-equivalent |
|---:|---|---:|---:|---:|---:|---:|
| 448 | observed noise | 2.683 | 6.24 → **7** | 9.44 | 9.44 | **19.7%** (14.6% at integer 7) |
| 448 | i.i.d. binomial | 4.690 | 10.91 → 11 | 16.49 | 16.49 | 11.7% |
| 448 | block sign-flip | 3.015 | 7.01 → 8 | 10.60 | 10.60 | 17.3% |
| 120 | observed noise | 1.389 | 3.23 → 4 | 4.88 | 18.23 | 10.8% |
| 120 | i.i.d. binomial | 2.427 | 5.65 → 6 | 8.54 | 31.87 | 7.9% |
| 120 | block sign-flip | 1.561 | 3.63 → 4 | 5.49 | 20.49 | 10.0% |
| 85 | observed noise | 1.169 | 2.72 → 3 | 4.11 | 21.66 | 9.7% |
| 85 | i.i.d. binomial | 2.043 | 4.75 → 5 | 7.18 | 37.86 | 7.4% |
| 85 | block sign-flip | 1.313 | 3.06 → 4 | 4.62 | 24.34 | 9.0% |
| 35 | observed noise | 0.750 | 1.75 → 2 | 2.64 | 33.76 | 7.7% |
| 35 | i.i.d. binomial | 1.311 | 3.05 → 4 | 4.61 | 59.01 | 6.4% |
| 35 | block sign-flip | 0.843 | 1.96 → 2 | 2.96 | 37.94 | 7.4% |

At 448 under observed noise the achievable integer gate is Δ ≥ 7 (normal size 3.3%, power at +3
14.6%; the unrounded critical boundary gives 19.7%). Under block sign-flip it is Δ ≥ 8. No
model reaches 80% power at +3. A 50/50-style Stage1+Stage2 contrast does not rescue this
(variance-minimising weight .596 on Stage-1 gives single-run sd 1.25 but only 17–26% power for a
split +3 total gain). To reach 80% at +3 under observed noise requires averaging **~10 runs per
arm** (sd(D) = 2.683√(2/k) ≤ 1.207; 20 runs ≈ 25 CU at 1.25 CU per 448 run), or a fresh holdout of
**~4,400 tasks** at the same per-task rate. A fresh matched candidate+baseline pair costs
≈2.5 CU → at 19.6% power, ≈12.8 CU per true KEEP and ≈0.26 false KEEPs per true KEEP
(illustrative arithmetic, not billing). Absolute +3 tasks on the 35/85/120 rosters would
have 88/57/45% power under this scaling, but that is a 8.6%/3.5%/2.5% relative gain, not the
"+3 on 448" equivalent — use the last column.

## 6. Recommendation: a pre-registered rule and what it cannot do

**No validated accept/reject rule can be derived from this evidence.** The card's bar:
(i) block resampling ±0.3 → **borderline (not robust)**; (ii) FPR ≤ 5% and ≥ 80% power at +3 →
**fail**; (iii) all five same-state reruns non-KEEP → **pass** (a 5% Δ ≥ 7 total gate would reject
all five; max deviation from the mean is +2.2). So do not claim a gate redesign.

What a pre-registered protocol should say instead:

1. **No bare total threshold.** Retire `total ≥ 423`, `≥ champion` and `Stage-1 ≥ 354`. Compare
   only with a matched baseline run using the same verifier sha, benchmark script sha, task set
   and protocol; record those hashes. Never use the 427 record as champion.
2. **Null-control screen (provisional).** Pre-register one-sided α = .05, Δ = candidate total −
   matched baseline mean **≥ 7** (observed-noise model; use ≥ 8 if you adopt the block sign-flip
   null). Report the block sign-flip p and the CI. It has only ~15–20% power at +3: it is a
   guardrail, not a discovery test, and no single run in 421–427 may be called a change.
3. **Do not gate on Stage-1 alone.** Stage-1/Stage-2 anti-correlate (r = −0.59); Stage-1 ≥ 354
   has ~25–40% same-state FPR and a Stage-1 gain can be an unchanged total.
4. **canary35 zero regressions is a safety guardrail, not gain evidence** (35/35 at baseline).
   Never fit thresholds on canary35 or frontier85 labels.
5. **For a +3 discovery claim:** pre-register the effect, null model, α, power/MDE and the number
   of repeated runs. Under observed noise that is ~10 runs per arm (≈25 CU) at 448, or a fresh
   sealed holdout of ~4,400 tasks (rough √ scaling), or a pre-registered paired design. The 448 is
   a **development set**; a KEEP there is not held-out generalization.
6. Report the observed Δ, its CI, the null sd estimate (ideally ≥5 same-state control runs), α,
   power, MDE, and verifier/benchmark/bundle sha next to every score.

**Limitations.** Five runs only (sd CI 1.61–7.71); the five mix protocol variants and were not
independent seeds; no per-task arrays exist for them, so no paired McNemar analysis is possible;
the headroom per-task arrays are a different, one-directional protocol; no resampling model
reproduces sd 2.68 robustly; the power table's √ scaling assumes exchangeable task-level noise
and does not fit the selected rosters (canary is at ceiling, frontier ≈80%); historical thresholds
were inspected post hoc with no multiplicity control; the 448 is development-only.

## 7. Reproduce / provenance

```
cd /Users/xmacbookm5/Projects/soma
python3 soma-next/moonshot/experiment_n1_02_soma_gauge.py
```

`SEED = 20261220`; 20,000 permutations and 20,000 bootstrap draws per run pair; stdlib only;
deterministic output; script sha256 `48789e50…` (full below); results sha256
`30cb93b6…`.

```
48789e50098282a6f1660f358f069cd6aba51de718a4ccc08586e90b5cdb3c76  soma-next/moonshot/experiment_n1_02_soma_gauge.py
30cb93b6309d76b6496eb6f801c1ab29f478543ba4524a43280640f9f750a7c0  soma-next/moonshot/n1_02_soma_gauge_results.json
ff9c0ca2b5b99b2ef337cc24e703e80f0b30122eaeb90b93dc600f1c5368089c  soma-next/moonshot/wave338_v412_ternary_results.json
37359845fda19f57c9406e0faa6c311b5786f3ee195125e14bb8895e1b369d07  soma-next/moonshot/wave338_v412_ternary_results_postpatch.json
f9e456fe2ea97c32c52faede87f7a74568226702629160665f4de6680887009d  soma-next/moonshot/wave338_v412_corrected_results.json
8a0664f4eac5e8a48d0354b454d8f9d6e94e32fc31aa6a51b480c678dc0e7d7d  soma-next/moonshot/wave338_v412_seeded_results_run1.json
13e27bc3de75bf912f5410a43e6cbb2195352ba155dd5425688edb918e6dcd58  soma-next/moonshot/wave338_v412_seeded_results_run2.json
cc5942619ccb3fcdb83aaf057c559c9e905a223e17e04c66f9bd6bbd6090173e  soma-next/moonshot/wave350_headroom_results.json
1d06fdb2c609381d6d8e6b81ab0dd7ebeb75516be25941c5c1ee2060589421eb  soma-next/moonshot/wave351_headroom_replication_results.json
e1c61c2d83581fe9346e27a91469b2f385fbcd1091335c3ae9358d51142ab5ca  soma-next/moonshot/wave352_headroom_48_results.json
05d1d4960d2ad2718d1aa5c1419eb1708bc4b1fdb26bc73f343c447998b88c5a  .soma/tier1/failure_sets_v412_v415_v416.json
cfc34ffccd06c9dffe29a31628179865d3e80dc2a4ad0c62a5f201645bed18a1  .soma/tier1/roster_v2.json
4e862fe6ec6f8418a167741cf3ac83b52e5ba5272465ae36c79aeca04b92ce81  soma-next/moonshot/v412_score_distribution_summary.json
```

Everything in the JSON is labelled observed vs derived by section
(`observed_envelope`, `arm_level`, `null_calibration`, `false_positive_probabilities`,
`power_mde_table`, `recommended_rule`, `success_criteria_verdict`, `limitations`).
The `arm_level.per_arm` array carries all 44 arms' five-run Stage-1/Stage-2/total counts.
