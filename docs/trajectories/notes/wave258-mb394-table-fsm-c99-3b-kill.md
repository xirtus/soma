# wave258-mb394-table-fsm-c99-3b-kill

- **Timestamp:** `2026-12-18T00:07:00Z`
- **Teacher:** `google/antigravity-frontier` (`cot_access=summary`, `effort=high`)
- **Domain:** `soma-rsi-c99`
- **Verifier:** `FAIL` via `gen1_fsm_bo4_10 >= 8/10 AND core_drift_pct <= +0.15%` (repaired=False)

## Task
Wave 258 (MB-394): Zero-teacher RSI for Skill #37 table_fsm_c99 on 1.55 GB Q4_1 3B + DoRA.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Harvested 8/8 FSM_TRAIN_8 winners and ran 64-step null-space DPO on 3B with DoRA alpha 0.75/0.95.
**Action:**
```
soma_colab_runner.py experiment_wave258_table_fsm_c99_rsi.py /tmp/wave258_fsm_results.json wave258_fsm_results.json
```
**Observation:**
```
Harvest 8/8, Gen0 5/6 -> Gen1 5/7 @ DoRA 0.95, core_drift=-0.0390%, 124.42 KB, verdict KILL (1 task shy of 8/10), 291.36s.
```
