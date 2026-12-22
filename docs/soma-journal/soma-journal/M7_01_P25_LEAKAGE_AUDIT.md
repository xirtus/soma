# M7-01 — P25 leakage audit: feature-only baselines match the Δ‑JEPA reranker

**Verdict: AUDIT_KILL_P25_AS_SOMADECIDE_FOUNDATION.** Do not promote P25's
0.9968 LOTO AUC as evidence for a semantic candidate reranker, and do not
start the small SomaDecide head on this evidence. No GPU training was needed.

## Dataset / exact inputs

- `colab-soma/reports/{p7_inkling_bo4_jepa.json, p11_smoke_2turn_repair.json,
  p12_full48_2turn_repair.json, p12_selfplay_wins.jsonl}` via the original
  P25 loader → **184 rollouts, 48 unique task IDs, 91 passed**.
- Sources: p12_selfplay_wins 21/21 passed, p7_bo4 35/84, p11_smoke 14/31,
  p12_full 21/48. Mean `sec`: 28.19 (pass) vs 83.62 (fail).
- Original feature vector: 16 columns: 5 text/patch/length + `temp`, `turns`,
  `sec_log`, `is_greedy`, 3 kind one-hots, 4 source one-hots.

## Results (same 184 records; logistic baselines use LOTO by task, standardize-in-fold)

| model / feature set | LOTO AUROC (pass) | family-held-out AUROC (23 families) |
|---|---:|---:|
| P25 semantic, original 16 features | **0.9968** (reproduced) | 0.9298 |
| P25 semantic, leak-free 8 structural features | **0.9929** | 0.9264 |
| logistic, metadata only (source/temp/turns/sec/greedy) | 0.8815 | 0.8619 |
| logistic, clean structural 8 (no source/time/attempt) | **0.9843** | 0.9259 |
| logistic, all original 16 features | **0.9987** | 0.9341 |

Clean structural feature set = `has_diff`, `is_search_replace`,
`is_fenced_rust`, `diff_len_log`, `prompt_len_log`, kind one-hots. It excludes
source, temp, turns, sec and is_greedy.

BoN selection on the P7 Bo4 groups (21 groups, greedy pass1 0.3333, random
0.4167, heuristic 0.3810, oracle 0.7143):

- P25 original: 0.5714
- P25 leak-free: **0.6667**
- logistic all-16: 0.6190
- logistic clean-8: 0.5714

So the leak-free semantic model does not clearly beat cheap feature baselines:
LOTO AUC +0.0086 over clean logistic, family-held-out AUC −0.0077 vs all-pre
logistic (about equal), and the BoN difference is 1–2 of 21 groups. The
headline 0.9968 is **fully matched by a 16-feature logistic regression
(0.9987)**. Any semantic "win" is not established.

## What this means for SomaDecide (M7)

- Do not deploy VLX-shaped head on this basis.
- The next required step (a calibrated choice/none-valid/score head and
  verification-order policy at matched budget) is not justified yet.
- If revisited: obtain truly fresh task families, drop source/time/attempt
  features, and require the semantic model to beat the clean feature-only
  logistic/GBM baseline on paired groups — not just report AUROC.
- "Fresh task groups" available here are leave-one-crate-family-out
  (`task_id.rsplit('-',1)[0]`, 23 families); no genuinely new task set exists
  in the artifact. Both semantic and feature baselines fall ~0.93 there.

## Artifacts

- `colab-soma/experiments/exp_m7_01_p25_audit_baselines.py` — LOTO logistic + feature set audit.
- `colab-soma/experiments/exp_m7_02_p25_semantic_audit.py` — P25 leak-free semantic rerun.
- `colab-soma/reports/m7_01_p25_audit_baselines.json`
- `colab-soma/reports/m7_01_semantic_audit.json`
- `colab-soma/reports/m7_01_p25_audit_summary.json`
- `colab-soma/reports/p25_audit_groupcv.json` (the family-held-out logistic numbers are recorded in the summary)
