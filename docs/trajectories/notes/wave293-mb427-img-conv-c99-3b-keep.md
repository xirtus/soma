# wave293-mb427-img-conv-c99-3b-keep

- **Timestamp:** `2026-12-18T06:27:00Z`
- **Teacher:** `google/antigravity-frontier` (`cot_access=summary`, `effort=high`)
- **Domain:** `soma-rsi-c99`
- **Verifier:** `PASS` via `gen1_conv_bo4_10 >= 8/10 AND core_drift_pct <= +0.15%` (repaired=False)

## Task
Wave 293 (MB-427): Zero-teacher RSI for Skill #44 img_conv_c99 on 1.55 GB Q4_1 3B + DoRA.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Harvested 7/8 CONV_TRAIN_8 winners and ran 64-step null-space DPO on 3B with DoRA 0.95.
**Action:**
```
soma_colab_runner.py experiment_wave293_img_conv_c99_rsi.py /tmp/wave293_conv_results.json wave293_conv_results.json
```
**Observation:**
```
Harvest 7/8, Gen0 8/8 -> Gen1 8/10 greedy / 9/10 Bo4 @ DoRA 0.95, core_drift=+0.0560%, 124.42 KB (0x93C50458), verdict KEEP, 293.04s.
```
