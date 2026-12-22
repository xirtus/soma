# wave238-r002-mbpp-frontier120-dora-trim-keep

- **Timestamp:** `2026-12-18T01:45:00Z`
- **Teacher:** `google/gemini-3.1-pro` (`cot_access=summary`, `effort=high`)
- **Domain:** `mbpp_frontier_120`
- **Verifier:** `PASS` via `cat soma-next/moonshot/wave238_r002_results.json` (repaired=False)

## Task
Wave 238_r002: DoRA alpha=0.35 trim repair on /tmp/rsi-mbpp-frontier120-1p5b-r8.soma_cart over 257 MBPP-sanitized test tasks.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Trim DoRA alpha from 0.45 to 0.35 on the saved 188.55 KB mbpp-frontier120 cartridge to satisfy core_drift_pct <= +0.15%.
**Action:**
```
python3 soma-next/moonshot/soma_colab_runner.py soma-next/moonshot/experiment_wave238_r002_dora_trim.py /tmp/wave238_r002_results.json soma-next/moonshot/wave238_r002_results.json
```
**Observation:**
```
KEEP: best_dora_alpha=0.35, core_drift_pct=+0.0512% (3.2x lower!), greedy_ok=148/257, bo4_rescued=36 -> bo4_ok=184/257 (71.60% on 0.80 GB 1.5B alone, +13 over Wave 193's 171/257, +40 over Base Q4 1.5B!), elapsed_s=249.12s.
```
