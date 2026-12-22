# 2026-12-16T16-31-00Z_wave44_multigen_sql_python_rsi

- **Timestamp:** `2026-12-16T16-31-00Z`
- **Teacher:** `google/gemini-3-pro` (`cot_access=summary`, `effort=high`)
- **Domain:** `soma-rsi-sql-python`
- **Verifier:** `PASS` via `echo '!python3 -u /content/experiment_wave44_multigen_sql_python_rsi.py' | ~/.local/bin/colab exec -s soma-gpu-rsi --timeout 1800` (repaired=False)

## Task
Evaluate 2-gen monotone ZeroRegressionMountGuard SQL + Python self-play RSI in one 124 KB cartridge on 1.55 GB Q4_1 3B (Wave 44 / MB-204).

## Context
Repo: xirtus/soma, Colab Tesla T4 (soma-gpu-rsi)

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Harvested 15/16 in Gen 1 and 16/16 in Gen 2 across SQL_TRAIN_8 + PY_TRAIN_8 with zero human labels.
**Action:**
```
Run experiment_wave44_multigen_sql_python_rsi.py on Colab Tesla T4 (soma-gpu-rsi)
```
**Observation:**
```
Gen1: Harvest=15/16, Canary=4/4, Drift=+0.2349%, SQL=7/10, Py=4/10. Gen2: Harvest=16/16, Canary=0/4 -> auto-rolled back by ZeroRegressionMountGuard. Verdict: KILL against >=8/10 SQL & >=8/10 Py gate.
```

## Verifier Notes
Execution and JSON download succeeded; ZeroRegressionMountGuard prevented Gen2 regression, holding 7/10 SQL and 4/10 Py (KILL).
