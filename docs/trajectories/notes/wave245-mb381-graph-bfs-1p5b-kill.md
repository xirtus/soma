# wave245-mb381-graph-bfs-1p5b-kill

- **Timestamp:** `2026-12-18T03:39:00Z`
- **Teacher:** `google/gemini-3.1-pro` (`cot_access=summary`, `effort=high`)
- **Domain:** `graph_bfs_c99`
- **Verifier:** `FAIL` via `cat soma-next/moonshot/wave245_graph_1p5b_results.json` (repaired=False)

## Task
MB-381 Wave 245: Distill 3B graph_bfs_c99 into 0.80 GB Q4 1.5B with DoRA SVD-guarded merge.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Harvest 6/8 winners from 3B+cart, distill rank=4 1.5B cartridge, and sweep DoRA alpha [0.45, 0.65, 0.85].
**Action:**
```
python3 soma-next/moonshot/soma_colab_runner.py soma-next/moonshot/experiment_wave245_fast_1p5b_graph_distill.py /tmp/wave245_graph_1p5b_results.json soma-next/moonshot/wave245_graph_1p5b_results.json
```
**Observation:**
```
KILL by 1 task: cart_kb=94.42 (0x6C352E74), gen0=4/4 -> gen1_greedy_10=6 & gen1_graph_bo4_10=7 (+30pp!) @ DoRA=0.65 with core_drift_pct=+0.1159%, elapsed_s=270.21s. Launching 60s DoRA sweep Wave 245_r002.
```
