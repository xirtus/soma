# 2026-12-19T14-08-10Z_wave354_teacher_rescue_rep1

- **Timestamp:** `2026-12-19T14:08:10Z`
- **Teacher:** `deepseek/deepseek-flash` (`cot_access=summary`, `effort=high`)
- **Domain:** `soma-rsi-cascade`
- **Verifier:** `PASS` via `replicate Wave 353 teacher rescue solve count on the same 13 residuals; compare 4/13 vs 5/13` (repaired=False)

## Task
Wave 354: replicate the Wave 353 14B teacher third-tier rescue on the same 13 Wave-352 residual tasks (greedy + 4 samples each, exact verifiers).

## Context
Repo: /Users/xmacbookm5/Projects/soma; Colab deepseek-gpu-rsi L4. Wave352 expanded budget = 403 Stage1, 435 total, 13 residual. Wave353 teacher rescue solved 5/13 -> 440. Replication needed to test stability.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Repeat Wave 353's teacher-only rescue exactly on the same 13 residuals (only labels/paths changed) to test whether the 5 solved tasks reproduce.
**Action:**
```
Copied experiment_wave353_teacher_rescue_14b.py to experiment_wave354_teacher_rescue_rep1.py (path/id changes only), launched via soma_colab_runner.py.
```
**Observation:**
```
14B teacher solved 4/13: idx7 bug (sampled), idx12 bug (greedy), idx47 sql (sampled), idx308 math_int (sampled). idx425 rle_hist solved in Wave353 but not here. Potential total 435+4=439/448. elapsed 357.83s. Solved set is subset of Wave353 solved set; 4 solved ids identical.
```

## Verifier Notes
Replication supports teacher-tier rescue at 439-440/448. 4 common solves (7,12,47,308), plus 425 in run1 only. So use range 439-440; not a guaranteed single-run 440.
