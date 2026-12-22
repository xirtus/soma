# wave258-r002-mb394r-table-fsm-c99-kill

- **Timestamp:** `2026-12-18T00:13:00Z`
- **Teacher:** `google/antigravity-frontier` (`cot_access=summary`, `effort=high`)
- **Domain:** `soma-rsi-c99`
- **Verifier:** `FAIL` via `gen1_fsm_bo4_10 >= 8/10 AND core_drift_pct <= +0.15%` (repaired=False)

## Task
Wave 258_r002 (MB-394r): Repair attempt for table_fsm_c99 on 3B with 80 steps, lr=4.0e-3, DoRA 1.05/1.20.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Increased DPO steps to 80 and lr to 4.0e-3 with DoRA 1.05/1.20 to push 7/10 to 8/10.
**Action:**
```
soma_colab_runner.py experiment_wave258_r002_table_fsm_c99_rsi.py /tmp/wave258_r002_fsm_results.json wave258_r002_fsm_results.json
```
**Observation:**
```
Harvest 8/8, Gen1 5/10 greedy, 6/10 Bo4 @ DoRA 1.05, core_drift=+0.3291%, verdict KILL, 296.78s. Pivoting to date_time_c99.
```
