# wave253-r002-fh-dora-sweep-kill

- **Timestamp:** `2026-12-18T05:21:00Z`
- **Teacher:** `google/gemini-3.1-pro` (`cot_access=summary`, `effort=high`)
- **Domain:** `fenwick_heap_c99`
- **Verifier:** `FAIL` via `cat soma-next/moonshot/wave253_r002_fh_results.json` (repaired=False)

## Task
Wave 253_r002: 60s DoRA alpha sweep [0.55, 0.85, 1.05] on saved 3B fenwick_heap_c99 cartridge.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Sweep DoRA alpha on /tmp/rsi-fhc99-gen1-r4.soma_cart.
**Action:**
```
python3 soma-next/moonshot/soma_colab_runner.py soma-next/moonshot/experiment_wave253_r002_fh_dora_sweep.py /tmp/wave253_r002_fh_results.json soma-next/moonshot/wave253_r002_fh_results.json
```
**Observation:**
```
KILL: best_dora_alpha=0.55, core_drift_pct=+0.1049%, gen1_greedy_10=7, gen1_fh_bo4_10=7, elapsed_s=128.38s.
```
