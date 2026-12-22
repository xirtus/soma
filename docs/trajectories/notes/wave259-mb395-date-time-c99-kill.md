# wave259-mb395-date-time-c99-kill

- **Timestamp:** `2026-12-18T00:18:00Z`
- **Teacher:** `google/antigravity-frontier` (`cot_access=summary`, `effort=high`)
- **Domain:** `soma-rsi-c99`
- **Verifier:** `FAIL` via `gen1_dt_bo4_10 >= 8/10 AND core_drift_pct <= +0.15%` (repaired=False)

## Task
Wave 259 (MB-395): Zero-teacher RSI for Skill #37 candidate date_time_c99 on 1.55 GB Q4_1 3B + DoRA.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Harvested 5/8 DT_TRAIN_8 winners and ran 64-step null-space DPO on 3B.
**Action:**
```
soma_colab_runner.py experiment_wave259_date_time_c99_rsi.py /tmp/wave259_dt_results.json wave259_dt_results.json
```
**Observation:**
```
Harvest 5/8, Gen0 4/5 -> Gen1 6/6 @ DoRA 0.95, core_drift=+0.0181%, 124.42 KB, verdict KILL, 266.42s. Pivoting to dsp_filter_c99.
```
