# wave292-mb426-utf8-varint-c99-kill

- **Timestamp:** `2026-12-18T06:21:00Z`
- **Teacher:** `google/antigravity-frontier` (`cot_access=summary`, `effort=high`)
- **Domain:** `soma-rsi-c99`
- **Verifier:** `FAIL` via `gen1_utf8_bo4_10 >= 8/10 AND core_drift_pct <= +0.15%` (repaired=False)

## Task
Wave 292 (MB-426): Zero-teacher RSI for Skill #44 candidate utf8_varint_c99 on 1.55 GB Q4_1 3B + DoRA.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Harvested 4/8 UTF8_TRAIN_8 winners and ran 64-step null-space DPO on 3B.
**Action:**
```
soma_colab_runner.py experiment_wave292_utf8_varint_c99_rsi.py /tmp/wave292_utf8_results.json wave292_utf8_results.json
```
**Observation:**
```
Harvest 4/8, Gen0 6/7 -> Gen1 5/7 @ DoRA 0.95, core_drift=-0.2728%, verdict KILL (1 shy of 8/10), 332.77s. Pivoting to img_conv_c99.
```
