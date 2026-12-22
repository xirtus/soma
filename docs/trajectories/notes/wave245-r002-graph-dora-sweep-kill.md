# wave245-r002-graph-dora-sweep-kill

- **Timestamp:** `2026-12-18T03:41:00Z`
- **Teacher:** `google/gemini-3.1-pro` (`cot_access=summary`, `effort=high`)
- **Domain:** `graph_bfs_c99`
- **Verifier:** `FAIL` via `cat soma-next/moonshot/wave245_r002_graph_1p5b_results.json` (repaired=False)

## Task
Wave 245_r002: 60s DoRA alpha sweep [0.55, 0.72, 0.78] on saved 1.5B graph_bfs_c99 cartridge.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Sweep DoRA alpha on saved /tmp/rsi-graphc99-1p5b-gen1-r4.soma_cart without re-distilling.
**Action:**
```
python3 soma-next/moonshot/soma_colab_runner.py soma-next/moonshot/experiment_wave245_r002_graph_dora_sweep.py /tmp/wave245_r002_graph_1p5b_results.json soma-next/moonshot/wave245_r002_graph_1p5b_results.json
```
**Observation:**
```
KILL by 1 task: best_dora_alpha=0.78, core_drift_pct=+0.1161%, gen1_greedy_10=6, gen1_graph_bo4_10=7 (+30pp over Gen-0 4/10), elapsed_s=97.0s. Proceeding to pack SOMA v3.5-Ternary (33 skills / 338 tasks).
```
