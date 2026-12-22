# wave268-mb404-poly-rat-c99-kill

- **Timestamp:** `2026-12-18T01:50:00Z`
- **Teacher:** `google/antigravity-frontier` (`cot_access=summary`, `effort=high`)
- **Domain:** `soma-rsi-c99`
- **Verifier:** `FAIL` via `gen1_poly_bo4_10 >= 8/10 AND core_drift_pct <= +0.15%` (repaired=False)

## Task
Wave 268 (MB-404): Zero-teacher RSI for Skill #39 candidate poly_rat_c99 on 1.55 GB Q4_1 3B + DoRA.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Harvested 4/8 poly_rat_c99 winners and ran 64-step null-space DPO across DoRA 0.45/0.75/0.95.
**Action:**
```
soma_colab_runner.py experiment_wave268_poly_rat_c99_rsi.py /tmp/wave268_poly_results.json wave268_poly_results.json
```
**Observation:**
```
Harvest 4/8, Gen0 5/5 -> Gen1 5/5 @ DoRA 0.95, core_drift=+0.0121%, verdict KILL, 337.62s. Pivoting to queue_stack_c99.
```
