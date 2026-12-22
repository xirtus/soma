# wave253-mb389-fenwick-heap-c99-kill

- **Timestamp:** `2026-12-18T05:18:00Z`
- **Teacher:** `google/gemini-3.1-pro` (`cot_access=summary`, `effort=high`)
- **Domain:** `fenwick_heap_c99`
- **Verifier:** `FAIL` via `cat soma-next/moonshot/wave253_fh_results.json` (repaired=False)

## Task
MB-389 Wave 253: Zero-teacher RSI for Skill #36 fenwick_heap_c99 on 1.55 GB Q4_1 3B.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Harvest 7/8 FH_TRAIN_8 winners, distill rank=4 cartridge (124.42 KB), and sweep DoRA alpha [0.75, 0.95].
**Action:**
```
python3 soma-next/moonshot/soma_colab_runner.py soma-next/moonshot/experiment_wave253_fenwick_heap_c99_rsi.py /tmp/wave253_fh_results.json soma-next/moonshot/wave253_fh_results.json
```
**Observation:**
```
KILL by 1 task: harvested_8=7, cart_kb=124.42 (0xABD84CD2), gen0_greedy=5 -> gen1_greedy=7 (+2!) & gen1_fh_bo4_10=7 @ DoRA=0.75 with core_drift_pct=+0.1261%, elapsed_s=285.03s. Launching 60s DoRA sweep Wave 253_r002.
```
