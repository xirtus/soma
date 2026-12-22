# 2026-12-20T07-10-00Z_v412_score_uncertainty

- **Timestamp:** `2026-12-20T07:10:00Z`
- **Teacher:** `deepseek/deepseek-flash` (`cot_access=summary`, `effort=high`)
- **Domain:** `soma-cascade-eval`
- **Verifier:** `PASS` via `v4.12 uncertainty analysis` (repaired=False)

## Task
Quantify v4.12 run-to-run score distribution from five pre-loss same-state evaluations.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Collect totals and Stage1 counts, compute mean/sd, report.
**Action:**
```
Wrote v412_score_distribution_summary.json and V412_SCORE_UNCERTAINTY.md; posted issue70 comment 7887125783.
```
**Observation:**
```
Totals 427,426,423,421,427 -> mean424.8 sd2.68 range421-427; Stage1 352.4 sd2.41.
```

## Verifier Notes
427 is top of observed range; few-task deltas are noise.
