# wave238-moonshot18-mbpp-full-frontier-kill

- **Timestamp:** `2026-12-18T01:40:00Z`
- **Teacher:** `google/gemini-3.1-pro` (`cot_access=summary`, `effort=high`)
- **Domain:** `mbpp_frontier_120`
- **Verifier:** `FAIL` via `cat soma-next/moonshot/wave238_mbpp_full_frontier_results.json` (repaired=False)

## Task
Moonshot #18 Wave 238: Scan all 120 mbpp-train tasks for 1.5B=FAIL / 3B=PASS frontier triples, distill rank=8 cartridge, and evaluate on 257 MBPP-sanitized test tasks.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Harvest 31 strict frontier triples from 120 mbpp-train tasks, distill rank=8 cartridge (188.55 KB), and evaluate on 257 MBPP-sanitized test tasks.
**Action:**
```
python3 soma-next/moonshot/soma_colab_runner.py soma-next/moonshot/experiment_wave238_mbpp_full_frontier_120.py /tmp/wave238_mbpp_full_frontier_results.json soma-next/moonshot/wave238_mbpp_full_frontier_results.json
```
**Observation:**
```
KILL by 0.0146% drift only: bo4_ok=181/257 (70.43% on 0.80 GB 1.5B alone!, +10 over Wave 193's 171/257), core_drift_pct=+0.1646% @ DoRA=0.45, elapsed_s=639.55s. Launching Wave 238_r002 DoRA=0.35 trim repair.
```
