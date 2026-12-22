# wave220-mb380-graph-bfs-c99-kill

- **Timestamp:** `2026-12-18T03:28:00Z`
- **Teacher:** `google/gemini-3.1-pro` (`cot_access=summary`, `effort=high`)
- **Domain:** `graph_bfs_c99`
- **Verifier:** `FAIL` via `cat soma-next/moonshot/wave220_graph_results.json` (repaired=False)

## Task
MB-380 Wave 220: Zero-teacher RSI for Skill #33 graph_bfs_c99 on 1.55 GB Q4_1 3B.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Harvest GRAPH_TRAIN_8 at max_new_tokens=220, distill rank=4 cartridge, and sweep DoRA alpha [0.75, 0.95].
**Action:**
```
python3 soma-next/moonshot/soma_colab_runner.py soma-next/moonshot/experiment_wave220_graph_bfs_c99_rsi.py /tmp/wave220_graph_results.json soma-next/moonshot/wave220_graph_results.json
```
**Observation:**
```
KILL by 1 task: harvested_8=5, cart_kb=124.42 (0xB9240A36), gen0_bo4_10=7 -> gen1_graph_bo4_10=7 @ DoRA=0.95 with -0.1732% Core healing, elapsed_s=248.73s. Retrying with max_new_tokens=300 and alpha=1.15 in Wave 220_r002.
```
