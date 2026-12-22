# wave280-mb-jepa-vis-asym-1p5b-keep

- **Timestamp:** `2026-12-18T03:59:00Z`
- **Teacher:** `google/antigravity-frontier` (`cot_access=summary`, `effort=high`)
- **Domain:** `soma-jepa-rsi`
- **Verifier:** `PASS` via `gen1_str_bo4_10 >= 8/10 AND core_drift_pct <= +0.15%` (repaired=False)

## Task
Wave 280 (MB_JEPA_VIS_ASYM): 360-JEPA-C visible-token 3B->1.5B latent transport + surprisal quadrature alongside Null-Space DPO on str_c99.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Aligned train_jepa_vis_dpo_cartridge to mb043 null-space projection (q/v/o_proj) and trained 1.5B str_c99 with 3B teacher LN(H_3B) visible-token L1 weighted by token surprisal quadrature w_i.
**Action:**
```
soma_colab_runner.py experiment_wave280_jepa_vis_asym_1p5b.py /tmp/wave280_jepa_vis_results.json wave280_jepa_vis_results.json
```
**Observation:**
```
Harvest 8/8, Gen0 2/5 -> Gen1 4/10 greedy / 8/10 Bo4 (+30pp) @ DoRA 0.95, core_drift=+0.0110%, 94.42 KB (0xE97B4773), verdict KEEP, 259.82s.
```
