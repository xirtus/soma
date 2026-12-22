# wave284-mb418-jepa-vis-bit-c99-1p5b-kill

- **Timestamp:** `2026-12-18T04:44:00Z`
- **Teacher:** `google/antigravity-frontier` (`cot_access=summary`, `effort=high`)
- **Domain:** `soma-jepa-rsi`
- **Verifier:** `FAIL` via `gen1_bit_bo4_10 >= 8/10 AND core_drift_pct <= +0.15%` (repaired=False)

## Task
Wave 284 (MB-418): Apply 360-JEPA-C visible-token 3B->1.5B transport + surprisal quadrature to bit_c99 on 1.5B.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Harvested 8/8 winners from 3B+bit_c99 and ran 64-step Null-Space DPO + 360-JEPA-C visible-token transport on 1.5B.
**Action:**
```
soma_colab_runner.py experiment_wave284_jepa_vis_bit_c99_1p5b.py /tmp/wave284_jepa_bit_results.json wave284_jepa_bit_results.json
```
**Observation:**
```
Harvest 8/8, Gen0 4/6 -> Gen1 6/10 greedy (+20pp) / 7/10 Bo4 (+10pp) @ DoRA 0.55, core_drift=+0.0407%, 94.42 KB, verdict KILL (1 shy of 8/10 Bo4 gate), 257.49s.
```
