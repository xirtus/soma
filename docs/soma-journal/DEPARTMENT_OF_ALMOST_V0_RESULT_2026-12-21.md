# Department of Almost v0 — result (2026-12-21 ~07:38Z, T4)

**Decision: KILL (no lift over plain prompt).**
30-task frozen C panel (bit/vec/sort/matrix/math_int×5 + 185 ringbuf + 421 rle + 300,318,389)
× 3 prompt arms × 4 samples = 360 samples; 6,462 SomaFuzz oracle cases; Qwen2.5-Coder-1.5B
plain, run_id doa_f0160206325b1606. T4 wall 3275.0 s (generation 1438.0 s, scoring 1828.4 s).

| arm | task-any almost | task-any screened almost | task-any clean | task-any harness ok | almost samples |
|---|---:|---:|---:|---:|---:|
| plain | 11/30 | 11 | 18 | 25 | 29/120 |
| almost_blind | 8/30 | 8 | 18 | 21 | 15/120 |
| almost_harness (harness shown) | **12/30** | **12** | 19 | 23 | 25/120 |

- Lift vs plain = **1 task** (needed ≥4), one-sided McNemar p=0.5; almost_harness ≥10 GO
  threshold met, screened share 1.0, but `kill_no_lift` fired → **KILL**.
- 12/12 almost answers were mechanically screened (not obvious gaming); "screen" didn't filter.
- Interpretation: harness-revealed prompting barely changes the rate of harness-passing wrong
  answers; the plain prompt already induces them at 11/30 tasks. No case for Department of
  Almost as a generator at this budget. Do not tune on this panel.
- Files: `experiment_department_of_almost_v0.py`, `department_of_almost_v0_results.json`,
  design `DEPARTMENT_OF_ALMOST_V0_DESIGN_2026-12-21.md`, preflight doc; result report here.
