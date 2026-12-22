# wave285-mb419-trig-lut-c99-kill

- **Timestamp:** `2026-12-18T04:50:00Z`
- **Teacher:** `google/antigravity-frontier` (`cot_access=summary`, `effort=high`)
- **Domain:** `soma-rsi-c99`
- **Verifier:** `FAIL` via `gen1_trig_bo4_10 >= 8/10 AND core_drift_pct <= +0.15%` (repaired=False)

## Task
Wave 285 (MB-419): Zero-teacher RSI for Skill #42 candidate trig_lut_c99 on 1.55 GB Q4_1 3B + DoRA.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Harvested 4/8 TRIG_TRAIN_8 winners and ran 64-step null-space DPO on 3B.
**Action:**
```
soma_colab_runner.py experiment_wave285_trig_lut_c99_rsi.py /tmp/wave285_trig_results.json wave285_trig_results.json
```
**Observation:**
```
Harvest 4/8, Gen0 5/7 -> Gen1 5/7 @ DoRA 0.45, core_drift=-0.0274%, verdict KILL (1 shy of 8/10), 344.77s. Pivoting to rle_hist_c99.
```
