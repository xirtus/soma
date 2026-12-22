# N1-01 SomaCross frontier85 confirmation — independent design/code review

**Date:** 2026-12-20 · **Scope:** pre-result design/code only. I did not touch Colab/L4, the running
confirmation, or any existing file; this note is new.

**Artifacts:** D = [design](/Users/xmacbookm5/Projects/soma/docs/soma-journal/N1_01_SOMACROSS_CONFIRM_DESIGN.md)
· S = [confirmation script](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/experiment_n1_01_somacross_confirm.py)
· R = [pilot result/erratum](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/n1_01_somacross_results.json).
The log's `N101C_CONFIRM_SHA` equals current S SHA-256 (`4eb784d9…c0ff4`), so the launched code is
the reviewed code.

## 0. Bottom line

1. **The fresh baseline and additive candidate are implemented correctly**; the nine arms exactly
   equal the non-standard pilot-passing arms, with no frontier85/canary-label use found. Only the
   untouched-72 analysis is clean confirmation. A full85-only pass is contaminated by
   pilot-selected residual13 tasks and must not be promoted.
2. **The exact McNemar arithmetic is right; its null model is not.** Candidate pass is literally
   `baseline_pass OR fallback_pass`, so losses are structurally zero. The p is a pre-registered
   gate statistic on the right discordant pairs, not a calibrated 5% test of “no incremental
   benefit.”
3. **Audit raw alternative-arm wins before promotion.** `verify(arm, raw, target)` selects the
   verifier by *arm*, not task. The target/harness is task-correct and all are C arms, so there is
   no inherent semantic mismatch; but wrappers differ in strictness. The pilot retained only
   hashes, so its wins cannot now be re-audited; confirmation stores raw text.

## 1. Freeze, leakage, post-hoc freedom

* **The list equals the pilot pass set.** S:60–68, 481–488 equals R `per_arm` non-standard arms
  with a pass: proto/dsc/simd_swar/parse_lex (176), bit_c99 (243), vec/crypto/endian_pack/pid_ctrl
  (308). `graph_bfs_c99` is correctly excluded as the standard routed arm. Excluding the task's
  standard arm is a deterministic router function, not a label. `--policy tfidf_topk` exists
  (S:398–409), but the log records `policy=pilot_arms`; it is a negative control, not a post-hoc
  option.
* **“Frozen” is post-pilot, not a priori, and has no independent timestamp.** The list is defined
  from the completed 13×44 matrix (D:37–46), superseding an interim five-arm list. Local mtimes
  place R at 15:47:54 and D at 15:51:46, immediately before launch; the erratum was folded in after
  the fact (R lead_erratum; D:48–51). No signed/committed pre-registration predates the pilot. It
  can still be a legitimate pre-confirm rule fitted on residual13, provided untouched72 labels
  were never used — the code shows no sign they were.
* **Full85 is not clean confirmation.** D:75–89 concedes residual13 ⊂ frontier85. With zero losses
  p≤.05 needs ≥5 wins: .03125 for 5–0, .0625 for 4–0, .125 for 3–0 (S:130–138). Three in-sample
  wins alone fail, but three in-sample plus two fresh wins pass: that is
  `PASS_CARD_GATE_FULL85__NOT_INDEPENDENT` (S:801–803), not independent, not promotable.
* **Untouched72 is the right defensive analysis.** S:785–795 requires w−l≥3 and p≤.05 on the 72
  and `wins_outside_residual13 ≥ 2`; the latter is redundant with zero losses (the rule already
  needs ≥5 wins). The 72 is not a random sample — residual13 may be a selected hard subset — but
  is the best available held-out test. A short/aborted 72 is not complete (S:791–793).
* **Early abort is valid futility, not optional stopping toward significance.** S:709–715, 141–149
  stop only when even all remaining wins cannot reach both thresholds. There is no early-success
  stop; `card_met` requires all 85 (S:780–783). Inherited FrontierTracker loss aborts only reduce
  power. Thus not all 85 are always evaluated: after 81 with zero wins only four remain, so the
  gate is unattainable. All 35 canary ids are attempted first unless a crash. The w−l≥3 clause is
  effectively redundant: for w+l≤85 I find no pair with p≤.05 and w−l<3.

## 2. Fresh baseline, candidate, and “win”

* **The baseline faithfully reproduces T1-02R `stage1_one`.** S:504–536 seeds torch/CUDA, sets the
  standard arm, does one greedy then (only on failure) one three-sample generate at T=.55,
  top-p=.92, same max_t/prompt/target/verifier/feedback, pass=any. Frontier seeds
  `20261219+task_id`, canary `910000+task_id*10+attempt` (S:51–52, 655, 685), matching T1-02R
  (`experiment_t1_02r_roster_v2.py`:458,487). Old verifier-era `champion_pass` is never the
  baseline; the optional diff (S:749–774) is informational. Retention-only difference: T1-02R
  stored `err[:500]`, this stores 12,000 chars; feedback uses the same uncut error.
* **A win requires baseline fail and candidate pass** (S:553–570, 687–688). Baseline pass is always
  candidate pass, hence a tie. A 336 routed pass cannot be a win: fresh baseline pass is a tie;
  fresh baseline fail gets no graph_bfs retry because it is not in the nine. Likewise
  176/243/308 become ties if the fresh baseline passes.
* **Losses are impossible by construction.** S:556–563 starts `cpass = bool(bpass)` and only flips
  false→true. D:101, “losses can only appear from nondeterminism,” is wrong: candidate pass is not
  re-run. D:112–113 “0 confirmed regressions” is therefore a misnomer: `evaluate_canary`
  (S:653–662) sees only candidate pass/fail; candidate fail always implies baseline fail. Canary
  is an absolute coverage/infrastructure check, not relative noninferiority — it cannot detect
  harm because no replacement action exists.
* **Stage-2 is untested.** Stage-1-only is appropriate (D:18–20, S:16–18), but “an additive
  Stage-1 policy cannot remove a later standard Stage-2 rescue” is too strong: an alt pass stops
  before Stage-2 (already successful); if all alts fail, extra greedy generations advance RNG
  before the supposedly unchanged Stage-2 rescue unless it re-seeds. The script never runs that
  path. This is an end-to-end validation obligation, not a gate defect; label the claim unverified.

## 3. Statistics and stopping

S:130–138 exactly matches `shadow_gate.mcnemar_one_sided_p`: only discordant pairs enter, ties are
excluded, tail = `P(Binomial(wins+losses, 1/2) ≥ wins)`. Thresholds are consistently p≤.05, not
legacy 0.10 or the ΔLP branch (S:611–618, 826–835); ΔLP=0 is honest (not measured).

The flaw is the null, not the arithmetic. McNemar makes a discordant pair equally likely to
favour either method. Here candidate = baseline OR fallback, so losses have probability zero; under
“fallback adds nothing” the discordant count is zero, not fair coin flips. The 5–0 tail .03125 is
therefore not a valid p for no benefit. It is a pre-specified decision statistic, so the verdict
may use it; do not call it a calibrated 5% test of improvement. Primary evidence should be the
held-out response, with raw counts and confidence interval.

Early aborts are non-binding futilities and cannot inflate type-I error. `KILL_EARLY` means failure
to certify, not evidence of no effect, and must not be rescued by re-running or switching to the
72 subset.

## 4. Evidence and verifier risk

* **Stored evidence is good but lacks per-task input binding.** Records include arm/router/gold
  arm/seed/max_t, baseline flag and greedy+sample details (pass/error/text/full-text SHA),
  alternative attempts (arm/pass/error/text/text-SHA/seed/outcome), and all canary attempts
  (S:517–570, 694–740). **Missing:** per-task prompt/system/target SHA-256. Only a global
  `eval_items` fingerprint (S:610) binds benchmark text. Add these hashes (or an audited join to
  the frozen benchmark) to the final report. Text is clipped at 12,000 chars but `text_sha256`
  covers the full raw output. `safe_verify` catches verify exceptions; generate exceptions are
  not caught per task and abort the run (availability, not silent pass).
* **The pilot cannot now be audited.** R `matrix` keeps only `gen_sha256`, `gen_chars`,
  `verify_error`; winning raw outputs were not saved. Confirmation saves them.
* **Verifier dispatch is by arm, not task** (benchmark:115–117). crypto/endian_pack/simd_swar/
  parse_lex/pid_ctrl use hardened `verify_c99_fenced` (nonce after harness main; bans
  exit/abort/constructors/asm and most preprocessor directives), while proto/dsc/bit_c99 reach
  legacy `run_c_test` (exit code only; no nonce/bans) and vec_c99 legacy `run_vec_c_test`.
  
  | task | canonical standard arm | claimed alt arms and wrapper used |
  |---|---|---|
  | 176 | bit_c99 → legacy | proto,dsc → legacy; simd_swar,parse_lex → hardened |
  | 243 | matrix_c99 → hardened | bit_c99 → **legacy** |
  | 308 | math_int_c99 → hardened | vec_c99 → **legacy**; crypto,endian_pack,pid_ctrl → hardened |

  The `target` is unchanged and task-specific: an honest C output that compiles and passes its
  harness genuinely solved the task under any of these arms. But a win accepted only by the weaker
  legacy wrapper is not comparable to the task's canonical verifier: early `exit(0)`, a
  constructor/atexit, embedded asm, or a fence/format difference could pass legacy and fail
  hardened. That is a false-positive risk, not a semantic-target mismatch. On 176 the proto and
  dsc qualifying outputs have the **same** SHA-256 (`f14665cd…`); they are not independent
  solutions, and task-level counting correctly counts 176 once.
* **Required audit before counting an alt win:** re-run the saved raw through
  `B.verify(task_standard_arm, raw, target)` (standard arm == gold arm on the frontier per the
  launch log), plus the hardened verifier where legacy differs; inspect raw for
  exit/constructor/asm/harness overrides or hard-coded expectations. Do this for every new
  untouched72 win and for the in-sample wins so the full85 secondary count is meaningful. If any
  win fails canonical verification, remove it from both win sets, recompute, and do not promote on
  that result. This is material because current pilot evidence is only an exit code and hash.

## 5. Verdict map and corrections

Let C = determinism ok ∧ canary35 complete with zero candidate misses ∧ full85 complete with no
abort; G = w−l≥3 ∧ p≤.05; T = untouched72 complete ∧ same rule (≥5 wins with zero losses).

| observed | label | action |
|---|---|---|
| C ∧ G ∧ T | independent PASS (`…INDEPENDENT…`, S:801–803), **only after raw audit re-passes every counted alt win** | promote; 72 primary, 85 secondary; report all attempts |
| C ∧ G ∧ ¬T | `PASS_CARD_GATE_FULL85__NOT_INDEPENDENT` | **not confirmation**; do not promote (likely if the 3 in-sample wins supply the margin) |
| C ∧ ¬G, 85 complete | `KILL_INSUFFICIENT_EVIDENCE` | KILL; no post-hoc subset/arm rescue |
| C ∧ ¬G ∧ T | script says KILL; under the declared rule this is **ambiguous/not a pass** | exploratory signal only |
| early futility abort | `KILL_EARLY__…` | KILL by rule; not proof of no effect |
| canary failure | `KILL_CANARY_REGRESSION` | KILL; absolute coverage, not paired regression |
| determinism failure / crash / non-futility incomplete | `ABORT_DETERMINISM` / `INCOMPLETE` | technically invalid; no scientific verdict |

Post-run corrections, without touching the running job: (a) label full85-only non-confirmatory,
make 72 primary; (b) correct D:100–102 loss language and canary “regression” language, and add the
exact-McNemar exchangeability limitation; (c) S:802's string still says
“INDEPENDENT_IF_SUBSET_MET…” when true — cosmetic, but misleading; (d) add per-task input hashes
and the canonical-verifier audit table to the report; (e) do not call the Stage-2 noninterference
claim proved without an end-to-end test. The p arithmetic, seed formulas, list membership,
baseline protocol and futility logic otherwise check out.
