# wave220-r002-mb380-graph-bfs-c99-keep

- **Timestamp:** `2026-12-18T03:33:30Z`
- **Teacher:** `google/gemini-3.1-pro` (`cot_access=summary`, `effort=high`)
- **Domain:** `graph_bfs_c99`
- **Verifier:** `PASS` via `cat soma-next/moonshot/wave220_r002_graph_results.json` (repaired=False)

## Task
MB-380 Wave 220_r002: Zero-teacher RSI for Skill #33 graph_bfs_c99 on 1.55 GB Q4_1 3B at max_new_tokens=300.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Increase max_new_tokens from 220 to 300 and steps to 72 to avoid truncating BFS/Kahn C99 functions.
**Action:**
```
python3 soma-next/moonshot/soma_colab_runner.py soma-next/moonshot/experiment_wave220_graph_bfs_c99_rsi.py /tmp/wave220_graph_results.json soma-next/moonshot/wave220_r002_graph_results.json
```
**Observation:**
```
KEEP: harvested_8=6, cart_kb=124.42 (0xD2731A7F), gen0=7/7 -> gen1_greedy_10=8 & gen1_graph_bo4_10=8 @ DoRA=0.95 with core_drift_pct=+0.1139%, elapsed_s=299.85s.
```
