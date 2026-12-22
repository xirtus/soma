# N1-01 SomaCross — frontier85 paired confirmation design + review

**Date:** 2026-12-20 (evening) · **Status:** implementation/design only — **no GPU run yet**;
the running SomaCross pilot session was not touched. No existing file was modified.

**Script:** `soma-next/moonshot/experiment_n1_01_somacross_confirm.py`
**Reuses:** the pilot's unmodified helper module (`experiment_n1_01_somacross_pilot.py`),
`experiment_wave338_soma_v412_corrected_benchmark.py`, `soma_v2_engine.py` (d89ac6e6),
`shadow_gate.py`, `tier1_eval_log.py`, `.soma/tier1/roster_v2.json` and the v4.7 cascade +
`teacher_carts/` in the moonshot directory.
**Inputs never parsed for policy:** frontier85 / canary35 labels.

## 0. Bottom line

The confirmation asks whether a **fixed** cross-arm fallback, selected from the 13-task
pilot alone, generalises to the T1-02R gated roster. It runs a fresh **same-run matched
baseline** and the **candidate** on canary35 + frontier85, paired per task by the T1-02R
seed formula. Readout is **Stage-1-only** (as T1-02R's champion/candidate Stage-1 pass);
no 3B / Stage-2 call is made. Stage-2 is unchanged in production, so an additive Stage-1
policy cannot remove a later standard Stage-2 rescue.

**Pre-registered gate (N1-01 card):** canary35 0 confirmed regressions; frontier85
`wins − losses ≥ 3` **and** exact one-sided McNemar p ≤ 0.05. This is stricter than the
legacy `shadow_gate` defaults (p ≤ 0.10 OR mean ΔLP ≥ +0.15 nats; ΔLP is 0.0 here by
construction and is not invented). We use the card rule for the verdict and record the
legacy `promote` field only as context.

## 1. The policy (frozen from the pilot only)

**Candidate policy `pilot_arms` (default):** after the standard Stage-1 protocol fails
for a task (verified failure of the greedy + 3 feedback retries), try one greedy
generation with each arm in a **fixed list**, excluding that task's standard router arm,
first success stops. Each alternative uses that arm's benchmark-exact DoRA state, the
task's own `max_t`, `do_sample=False`, and the existing `verify(arm, raw, target)`.
No feedback, no retry, no sampling for alternative arms.

The frozen list is the set of arms that solved at least one residual13 task in the
completed 13 × 44 pilot (non-standard arms only), in `ARM_ORDER` order:

`PILOT_SOLVER_ARMS = ["proto", "dsc", "bit_c99", "vec_c99", "crypto_c99", "endian_pack_c99", "simd_swar_c99", "parse_lex_c99", "pid_ctrl_c99"]`

(final pilot map: 176 ← proto, dsc, simd_swar_c99, parse_lex_c99; 243 ← bit_c99;
308 ← vec_c99, crypto_c99, endian_pack_c99, pid_ctrl_c99). This is the **final** list
(lead-confirmed after the 44-arm pilot completed); the earlier interim 5-arm list is
superseded. It is derived **only** from the pilot residual13 log (`pass=1` cells, non-standard
arms); no frontier85 or canary35 label was used beyond the pilot tasks themselves (see §1.2).

**Pilot erratum (recorded, not counted):** pilot task 336 was a **routed-arm pass**
(`graph_bfs_c99`, `nonrouted=0`) — the standard router arm passed it in the exact-state
single greedy. It is NOT a new solve. The confirm uses a fresh baseline, so any such task
is a baseline pass/tie (or loss), never a candidate win.

### 1.1 Why not the proposed TF-IDF top-k? (pilot-evidence negative result)

Before fixing the policy we reconstructed the benchmark's 3 TF-IDF blocks (360 train /
448 eval items; CPU sklearn, benchmark imported with stubbed torch) and ranked non-routed
arms by their similarity to an arm's training prompts. The observed pilot winning arms
are **not** near the top under any natural variant:

| task | winning arm(s) | mean cosine to arm training prompts (rank) | best of sys/word/char/combined variants |
|---:|---|---:|---:|
| 176 | proto | 20 | 3 |
| 176 | dsc | 29 | 20 |
| 243 | bit_c99 | 28 | 25 |
| 308 | vec_c99 | 21 | 12 |
| 308 | crypto_c99 | 20 | 6 |

(A TF-IDF-only ridge score ranking also leaves these at ranks 6, 7, 23, 19, 7.) So a small
top-k similarity policy would have retrieved none of the observed wins. The
`--policy tfidf_topk --tfidf-k 3` option is kept for completeness (mean cosine over each
arm's training prompts of `F.normalize(concat(1.5×sys_char, 1.5×usr_word, 1.2×usr_char))`)
but is **not** the pre-registered primary. This negative result is worth reporting on its
own. (`--policy pilot_arms` is the default.)

### 1.2 Leakage caveat: frontier85 contains residual13

`frontier85 ⊃ residual13`. The 3 pilot-solved tasks are therefore inside the frontier
gate: they will be "wins" of the pilot-derived policy. They are **in-sample** and cannot
count as independent evidence. Concretely, with zero losses, the exact one-sided McNemar
gate p ≤ 0.05 needs **≥ 5 wins** (4 wins gives p = 0.0625) — the 3 known wins alone fail it.
The script reports:

* the formal full-frontier85 card gate (comparable to T1-02R);
* `frontier85 \ residual13` (**72 untouched tasks**) with its own wins/losses/exact p;
* `wins_outside_residual13` and `in_sample_residual13_wins`.

A PASS is called **independent** only if the full85 card gate is met, the untouched-72
subset itself meets the same rule, and there are ≥ 2 wins outside residual13. Otherwise a
full85 pass is recorded as `PASS_CARD_GATE_FULL85__NOT_INDEPENDENT` (do not promote).

## 2. Matched baseline and candidate

* **Baseline (fresh, same run):** the T1-02R `stage1_one` for the standard router arm
  `ARMS[pred15[idx]]`: `torch.manual_seed(seed)`, greedy, then if it fails the 3-sample
  feedback branch at temperature 0.55, top_p 0.92, same prompt/target/`max_t`, same
  `verify`. Seeds: frontier `20261219 + idx`; canary `910000 + idx*10 + attempt`
  (exactly T1-02R).
* **Candidate:** `baseline_pass OR` (only after a verified baseline failure) a greedy
  generation for each arm in the frozen list (excluding that task's standard arm),
  stopping at first pass. Candidate is a superset of baseline ⇒ losses are structurally 0
  (they can only appear from nondeterminism; any loss is still fed to `FrontierTracker`).
* **Readout:** Stage-1-only, same as T1-02R. No Stage-2/3B in the gate; the standard
  Stage-2 remainder is not removed in production.
* **Do not reuse old champion_pass:** T1-02R's baseline was produced with an older
  verifier and without the T1-03 corrections (e.g. its `GRAPH_UNSEEN_10` max_t=280, no
  bit-CRC `0x97u` errata). The fresh baseline uses the current engine d89ac6e6 and the
  corrected benchmark `eval_items`. `--t1-02r-records` is optional and used **only** to
  report how many old champion_pass values differ; it never supplies the baseline.

## 3. Gate arithmetic, early abort, outputs

* `shadow_gate.evaluate_canary(canary_ids, run_candidate)` — 2-of-3 retry; **0 confirmed
  regressions** required, else KILL before frontier.
* `shadow_gate.FrontierTracker()` over the 85 frontier ids in roster order, paired
  `(champion_pass=baseline_pass, candidate_pass=candidate_pass, delta_lp=0.0)`. Its
  default early-futility rules are kept: `(losses ≥ 4 and wins == 0)` or
  `(evaluated ≥ 25 and losses − wins ≥ 5)`. Because the candidate is a superset these
  loss-direction aborts cannot normally fire.
* Added mechanical futility stop: after each frontier task, if even **all remaining**
  tasks as wins cannot reach the card gate, stop as `KILL_EARLY__impossible_card_gate`
  (with zero losses: need ≥ 5 wins; if `wins + remaining < 5`, stop).
* Phase 0: two 5-prompt logit-checksum passes via
  `shadow_gate.run_determinism_checksum_from_model`; mismatch aborts before canary.
* Verdict uses the card rule only. If canary fails → `KILL_CANARY_REGRESSION`. If the
  frontier is complete and p≤.05 and wins−losses≥3 → `PASS_CARD_GATE_FULL85...`; if
  short → `KILL_INSUFFICIENT_EVIDENCE`. No promotion claim is made before the gate.
* Output JSON contains: provenance (benchmark/engine/v47/teachers/recovery bundle sha,
  manifest sha, policy list, `eval_items` fingerprint), determinism, canary summary +
  per-attempt details, frontier summary + per-task records (baseline details incl. greedy
  and 3 sample pieces; alternative-arm attempts with arm/pass/sha/error/text), exact
  gate numbers and the leakage-free subset, and `task_records_sha256`. It is rewritten
  after every frontier task (resumable evidence, not resumable compute).
  A `tier1_eval_log` task-records JSONL is written next to the JSON (120 records).
* Default dry-run without `--yes-run-gpu` does only the stdlib input/roster/policy
  checks (and item validation if torch/sklearn exist); it loads no model.

## 4. Exact proposed Colab L4 command

Put the contents of `soma-next/moonshot/` (benchmark + ~60 siblings, `soma_v2_engine.py`,
`shadow_gate.py`, `tier1_eval_log.py`, the pilot helper script, `soma_v47_ternary_44skill.soma_cascade`,
`teacher_carts/`) flat in `/content/`, add `roster_v2.json` (and optionally the old
`t1_02r_task_records.jsonl` only for the baseline-diff report). `blake3` is needed by
`shadow_gate` (present in the T1-02R environment).

```bash
# dry-run preflight (no GPU work)
python -u /content/experiment_n1_01_somacross_confirm.py \
  --roster /content/roster_v2.json

# actual L4 confirmation
python -u /content/experiment_n1_01_somacross_confirm.py \
  --roster /content/roster_v2.json \
  --recovery-dir /content/n1_01c_recovery \
  --t1-02r-records /content/t1_02r_task_records.jsonl \
  --out /content/n1_01_somacross_confirm_results.json \
  --yes-run-gpu
```

If the repo tree is synced instead, run from `/content/soma`; defaults resolve the v47
bundle / teacher_carts / engine next to the benchmark and the roster under `.soma/tier1/`.

**Expected runtime (honest, from the live pilot):** the pilot is tracking ~65–70 s per
13-cell arm (~5 s per greedy generation+verify; it was ~1674 s at arm 25, not the card's
~9 min total). Baseline: 120 Stage-1 calls; T1-02R's 205 calls took 1999.5 s ⇒ ~19–20 min.
Candidate: T1-02R baseline fails 63/85 frontier (22 pass); the 9-arm list has 9
standard-arm exclusions among those ⇒ at most **558** extra greedy calls, ~5 s each ⇒
~46 min. Total ≈ **65–70 min** (≈ 3.0–3.2 CU at 2.73 CU/hr, plus startup), before any
early abort or first-success breaks (the 3 known tasks stop at attempts 1/3/4 of the
frozen order). (The T1-02R anchor itself was 33.3 min / 1.52 CU; the live pilot measured
~5 s per greedy+verify, so the card's 1.07 CU estimate is optimistic.) The early stops can
only reduce this. If the fresh baseline passes more tasks the fallback work falls
proportionally. Bump the budget for a full-448 follow-up only after a gate PASS (not part
of this script).

## 5. Pre-registered acceptance, in one table

| Check | Requirement |
|---|---:|
| determinism (2×5-prompt checksum) | equal |
| canary35 confirmed regressions | 0 (2-of-3 retry) |
| frontier85 wins − losses | ≥ 3 |
| exact one-sided McNemar p on frontier85 | ≤ 0.05 |
| frontier85 complete | yes (or recorded early abort) |
| independent extra (reported) | untouched-72 subset meets same rule **and** wins outside residual13 ≥ 2 |

## 6. Files not modified / not run

The running pilot/Colab session was not touched; no GPU was used; no existing file was
changed. New files are `experiment_n1_01_somacross_confirm.py` and this design note.
The pilot helper module is imported read-only. No promotion is claimed until the
confirmation actually passes the gate above.
