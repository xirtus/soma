# N1-01 SomaCross — full-448 promotion validation design + review

**Date:** 2026-12-20 (late evening) · **Status:** implementation/design only — **no GPU run was
performed**. The Colab/L4 session was not touched; no existing file was modified.

**Script:** `soma-next/moonshot/experiment_n1_01_somacross_full448.py`
**Reuses read-only:** the pilot helper module, the confirm module (frozen arm list),
`experiment_wave338_soma_v412_corrected_benchmark.py`, `soma_v2_engine.py` (d89ac6e6),
`.soma/tier1/roster_v2.json`, the v4.7 cascade + `teacher_carts/`, and the confirmation receipt
`n1_01_somacross_confirm_results.json`.

## 0. Bottom line

The confirmation passed **after the lead's canonical-verifier audit**: raw 9 wins → 8 canonical-
valid wins after excluding task 243 (candidate leaves Sobel border `gx[0]` uninitialized; the
legacy single-TU `bit_c99` verifier accepted it, the canonical isolated `matrix_c99`
`verify_c99_fenced` returns `missing_accept_nonce_or_nonzero_exit`). Post-audit:
full85 8W/0L p = 0.00390625; untouched72 7W/0L p = 0.0078125; PASS holds. 8 valid wins:
185, 234, 300, 308, 332, 346, 353, 406 (308 is the only in-sample residual13 win; the other 7
are from the untouched 72).

This script is the **promotion validation on all 448**, not another significance test. It runs a
fresh, same-run, matched **baseline** with the benchmark's full Stage-1 + Stage-2 protocol, and
the additive SomaCross **candidate**, **all accept decisions through the CANONICAL task verifier**:

```
canonical_verify(tid, raw) = B.verify(B.ARMS[eval_items[tid][0]], raw, eval_items[tid][3])
```

The alt-arm verifier path (`B.verify(alt_arm, raw, target)`) is **never** used for a gate
decision again. It was the source of the 243 false win (and is weaker than the task's
canonical verifier for several arms: proto/dsc/bit_c99/vec_c99 reach legacy wrappers).

## 1. Policy (unchanged from the confirmed one)

* **Candidate is additive.** After the standard **Stage-1** protocol fails a task
  (canonical-verified greedy + 3 feedback retries), try the frozen 9-arm list, in order:
  `proto, dsc, bit_c99, vec_c99, crypto_c99, endian_pack_c99, simd_swar_c99, parse_lex_c99,
  pid_ctrl_c99`; each one greedy generation at the task's `max_t`, `do_sample=False`, **canonical
  verify**, first success stops; exclude the task's standard router arm. This is exactly the
  confirmation policy except canonical verification throughout. The frozen list is the final
  pilot winner list, not the TF-IDF top-k policy (that negative result stands).
* **After a failed fallback, the standard Stage-2 remainder is preserved.** In this run the
  baseline's own Stage-2 result is reused for the paired comparison: candidate pass =
  `baseline_total_pass OR alt_pass`. The fallback is not allowed to remove a baseline pass.
* **Errata folded in.** (i) 243 is excluded from the canonical-win list and from any promotion
  evidence; the full-448 run must not count a win to an alt-arm verifier. (ii) Pilot task 336
  was a routed-arm/standard pass (`graph_bfs_c99`), not a new solve. (iii) 308 is in-sample
  residual13 (confirmed); 185/234/300/332/346/353/406 are the 7 untouched-72 wins.
* **Readout:** full-448 **cascade total** (Stage-1 + Stage-2), plus explicit Stage-1.5 count
  (alt rescues after a Stage-1 failure), Stage-1 total, per-arm breakdowns, and wins outside
  residual13.

## 2. Matched baseline on all 448 — what is reusable, what is not

| Source | What it gives | Use |
|---|---|---|
| confirm fresh baseline | per-task baseline on only the 120 roster tasks (T1-02R per-task seed protocol) | **not** enough for all 448; only a roster check |
| 416 receipt `wave338_v412_reconstructed_corrected_results.json` | aggregate only: 344 S1 + 72 S2 = 416 | sanity anchor only, **no per-task arrays → cannot pair** |
| 427 receipt `...matched_verifier_results_remote.json` | aggregate only: 356 S1 + 71 S2 = 427; measured 1641.7 s | hardened sanity anchor; **no per-task arrays → cannot pair** |
| **chosen: fresh all-448 baseline in this run** | per-task baseline flags for every task, same run/engine/verifier | **primary paired comparator** |

Why a fresh baseline: the old aggregate receipts have no per-task flags (cannot form discordant
pairs or per-task losses), and the confirmation baseline covers only 120 tasks with the T1-02R
per-task-seeded protocol (not the benchmark's batched protocol). `champion_pass` from T1-02R is
not used (older verifier; it differs on 7 tasks).

**Baseline protocol (matches the 416/427 benchmark where possible):** the benchmark's own
arm-grouped **batched** Stage-1 (lines 449–500: `by_arm15`, `max_t = max(...)` per arm batch,
greedy with `do_sample=False`, then the 3-sample feedback branch at T=0.55, top-p=0.92), followed
by the benchmark's **Stage-2** 3B four-turn loop (lines 503–571, including the 3B ridge router
W3, the bug+cot delta, per-turn temperatures, and `num_return_sequences`). The benchmark does not
set a per-task seed; this run also uses no per-task seed for the baseline. Every baseline accept
uses the canonical task verifier instead of `verify(routed_arm)`; where
`router_arm != dataset_arm` (recorded, expected to be a handful incl. task 94 on canary) the old
routed-arm verdict is also recorded for comparison only — **canonical decides**.
The script records its fresh baseline aggregate alongside 416/427; a small delta from 427 is
expected (fresh nondeterminism, canonical verifier), and is reported, not hidden.

**Fallback order.** After baseline Stage-1 (not after Stage 2), for every Stage-1 failure the
script tries the 9-arm list as single-prompt greedy calls (batch=1, task's own `max_t`, seed
`20261219 + task_id` re-used from the confirm frontier formula; greedy is sampling-independent).
The RNG state is saved before the fallback and restored before the baseline Stage-2 loop, so the
fallback does not perturb the baseline 3B protocol. The baseline Stage-2 result is then re-used
for every task whose fallback fails.

## 3. Pre-registered promotion decision rule

**The confirmation canonical audit is the sole inferential test.** This 448 run is an
accounting/validation step and does not create a new independent significance claim (the 448
contains the confirmation roster; no fresh holdout exists). We will report the paired 448 table
and an exact one-sided McNemar value **descriptively**, not as a second p-value to lean on.

**PROMOTE iff all of:**
1. Confirm canonical audit PASS is present: 8 valid wins, 243 excluded; untouched72 7W/0L
   p=0.0078125; full85 8W/0L p=0.00390625; canary35 0 confirmed regressions (already achieved).
2. Full-448 baseline **and** candidate are complete under canonical verification.
3. `candidate_total > baseline_total` (equivalently net total wins ≥ 1).
4. Candidate losses = 0 (candidate is baseline OR alt by construction; any loss is a protocol
   failure → do not promote).
5. Every added pass passed the canonical verifier (by construction/stored text), and at least
   one net win lies **outside** residual13 (no promotion on in-sample residual13 alone).
6. Static/errata checks: 243 never counted; 336 not reported as a new solve; all 8 confirmation
   wins re-verified canonically (the script records the canonical audit and confirms task 243 is
   in the excluded list).

**Do not require a new McNemar as a gate** — with `candidate = baseline OR alt`, losses are 0 by
construction, so the exact one-sided p is a decision statistic on the same dev data, not a
calibrated null. A fresh holdout is not available at this stage; the honest claim is
"canonical-verified on the 448 and the untouched72", never a generalisation claim.
`PROMOTE_FULL448_CANONICAL_VALIDATED` is printed only when all conditions hold;
"DO_NOT_PROMOTE…" otherwise. No canary rerun is needed: confirm had 35/35 baseline passes so
no alt arm was used on canary (the 0 confirmed regressions is unambiguous and canonical-safe).

## 4. Full-448 accounting that must be reported

For all 448: baseline Stage-1 ok, Stage-2 rescued, baseline total; candidate Stage-1 ok
(= baseline S1 + alt rescues), candidate total; `delta_total`; exact paired 2×2:
`both_pass`, `baseline_only` (loss = 0), `candidate_only` (wins), `both_fail`. Also:

* `stage1_5_rescues` (alt passes after a Stage-1 failure), and how many are **net** total wins
  (baseline total fail → candidate pass) versus **total-neutral** (baseline Stage-2 would
  have rescued; alt only makes it faster / Stage-1.5).
* `net_wins_outside_residual13` and `stage1_5_rescues_outside_residual13` (report both).
* per-dataset-arm breakdowns for baseline Stage-1, baseline total, candidate Stage-1,
  candidate total; per-alt-arm attempt/pass counts.
* the 8 canonical confirmation wins and the 243 erratum; the full canonical audit placed in
  `confirmation` (from `gate.lead_postrun_canonical_verifier_audit`).
* every per-task record: task id, dataset arm, standard router arm (and equality),
  prompt/system/target sha256, max_t, baseline greedy/sample pieces + pass flags, baseline S2
  pass/turn, alt attempts (arm, pass, canonical error, text sha, clipped text), candidate flags,
  win/stage1.5 flags. Written to the result JSON and a `.details.jsonl`.
* `losses` reported explicitly (expected 0), plus `routed_arm_verifier_verdict_diffs` when the
  old routed-arm dispatch would disagree with canonical (never decisive).
* `reference_aggregate_receipts` (416/427) and fresh-baseline-vs-427 deltas as sanity info.

## 5. Expected runtime and cost (honest)

From the actual receipts (L4; 2.73 CU/hr; 1 CU = 22.0 L4-min):

| Piece | Basis | Time |
|---|---:|---:|
| Baseline Stage-1 + Stage-2 + setup | 427 matched receipt: 1641.7 s (stage1 657.7 + stage2 894.9) | ≈ 27.4 min (1.25 CU) |
| Setup/rebuild/router/prepare_cascade | confirm/run startup comparable (~1–2 min) | ≈ 1–2 min |
| Candidate fallback | ≈ 92 baseline Stage-1 fails × ~8 attempted arms ⇒ ~730 greedy calls; measured ≈5 s/call | ≈ 60 min (≈2.7 CU) |
| **Total** | | **≈ 90–100 min, ≈ 4.1–4.6 CU** |

The alt attempt count is an estimate because the fresh baseline's exact Stage-1-fail set is not
known until run time (427 receipt: 356 S1 → 92 fail; confirmation measured 56/85 fail → 442
attempts → ~7.9 attempts per failed task). If the fresh baseline fails fewer, the fallback shrinks proportionally.
There is **no cheaper shortcut that preserves the confirmed policy**: testing the 9 arms only on
the ~21 baseline total failures would give the total delta but not the Stage-1.5 accounting of
the confirmed policy. There is no early-success stop; the result JSON is checkpointed after each
phase. Budget a full ~1.5–2 h L4 session; run only after the confirm canonical audit is ratified.

## 6. Exact command (Colab L4, after confirm PASS is accepted)

Put the same flat set as the confirmation (benchmark + ~60 siblings, `soma_v2_engine.py`,
`shadow_gate.py`, `tier1_eval_log.py`, the pilot helper, `experiment_n1_01_somacross_confirm.py`,
the new `experiment_n1_01_somacross_full448.py`, v47 cascade + `teacher_carts/`, roster) plus
`n1_01_somacross_confirm_results.json` (for the canonical-audit prerequisite). Then:

```bash
python3 -u /content/experiment_n1_01_somacross_full448.py \
  --roster /content/roster_v2.json \
  --recovery-dir /content/n1_01f_recovery \
  --confirm-results /content/n1_01_somacross_confirm_results.json \
  --out /content/n1_01_somacross_full448_results.json \
  --yes-run-gpu
```

Dry run: omit `--yes-run-gpu` (validates inputs, prints the frozen list, canonical verifier,
confirmation audit and expected cost; loads no model). Defaults resolve the v47
bundle/teacher_carts/engine next to the benchmark and the confirm receipt beside the out path.
The script refuses without torch/CUDA, and refuses unless the engine sha256 starts with
`d89ac6e6` and (for a PASS) the confirmation canonical audit is 8 wins with 243 excluded.

## 7. Review — limitations and unresolved points

1. **No fresh holdout.** The 448 includes the confirmation tasks and residual13 (the pilot
   selection set); this is a promotion-accounting run, not a new significance test. The only
   defensible claim is canonical-verified performance on this 448 + the untouched72. Report
   the 8 confirmation wins and 243 erratum; do not call it generalization.
2. **Candidate superset ⇒ structural 0 losses.** The 448 exact McNemar p is one-sided on the
   same data and is reported descriptively; do not lean on it as calibrated evidence. The
   promotion rule above uses candidate total vs baseline (and no loss/net win outside residual13)
   rather than a new p-value.
3. **Baseline protocol difference vs 427.** The fresh baseline uses benchmark batched Stage-1 +
   Stage-2 but **canonical** task verification rather than `verify(routed_arm)`. Where the router
   arm and the dataset arm differ (count recorded; task 94 on the canary is the known example)
   the routed-arm verdict is recorded only for comparison; canonical decides. The fresh baseline
   is unseeded like the benchmark, so its aggregate is a sample, not expected to equal 427
   exactly. The 416/427 receipts are aggregate-only (no per-task arrays), so they are sanity
   anchors, not the paired baseline.
4. **Legacy verifier hazard.** proto/dsc/bit_c99/vec_c99 reach legacy wrapped verifiers via the
   alt-arm dispatch; the canonical dataset verifier is the only accept authority for every
   candidate win and every baseline pass. 243 was exactly this failure mode (legacy accepted a
   border-uninitialized Sobel solution). `routed_arm_verifier_verdict_diffs` are
   non-authoritative diagnostics.
5. **Runtime estimate.** 4.1–4.6 CU / 90–100 min is derived from the actual 427 run time and the
   confirmation's measured ~5 s/greedy call; the exact Stage-1-fail count is unknown until run
   time. If the L4 session budget is shorter, reduce only by a pre-registered scope change (e.g.
   test alt only on baseline total failures) — not by silently skipping tasks.
6. **No GPU run here.** Only `py_compile` and a dry-run preflight were executed on CPU. The
   confirm canonical audit is read from the receipt; the script fails closed if it is absent.
