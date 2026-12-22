# 2026-12-19T03-42-33Z_wave330_bigteacher_graph_bfs_distill

- **Timestamp:** `2026-12-19T03:42:33Z`
- **Teacher:** `deepseek/deepseek-flash` (`cot_access=summary`, `effort=high`)
- **Domain:** `colab-eval`
- **Verifier:** `FAIL` via `wave330_bigteach_graph_bfs_results.json: gen1_graph_bo4_10 >= 8/10 AND core_drift_pct <= +0.15%` (repaired=False)

## Task
Wave 330: 14B-teacher (NF4) to 1.5B graph_bfs_c99 distillation. Compare against the v4.7 graph_bfs_c99 1.5B cartridge at DoRA alpha 0.78, harvest GRAPH_TRAIN_8 with verify_c99_fenced, distill a rank-4 QERA null-space cartridge at max_new_tokens=300, and sweep DoRA for the 8/10 and +0.15% drift gate.

## Context
Repo: /Users/xmacbookm5/Projects/soma; Colab deepseek-gpu-rsi L4 after A100 HTTP 503. v4.7 graph_bfs_c99: stage1 7/10 total 8/10; prior Wave 245 1.5B distill plateaued at 7/10.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Graph BFS is the remaining weak C99 arm (7/8) with a failed prior 1.5B distill at 7/10. Retry with the 14B teacher on the robust fenced verifier and the graph-specific 300-token budget and alpha 0.78 baseline.
**Action:**
```
Generated experiment_wave330_bigteacher_graph_bfs_distill.py from the bit-teacher template; verified alpha 0.78 by importing the v4.7 packer on the L4, and launched via soma_colab_runner.py.
```
**Observation:**
```
14B teacher GRAPH_UNSEEN_10 greedy=7/10 Bo4=7/10; harvested 7/8 GRAPH_TRAIN_8 winners. v4.7 graph_bfs baseline greedy=5/10 Bo4=7/10 at alpha 0.78, drift=-0.1042%. Sweep: 0.35 5/7 (-0.0335%); 0.45 5/5 (-0.0668%); 0.65 5/6 (-0.0733%); 0.85 6/6 (-0.1258%); 1.25 6/6 (-0.0647%). Best new arm 7/10 Bo4, same as baseline, below 8/10 gate: KILL. elapsed 347.04s; cart 94.42 KB.
```

## Verifier Notes
KILL: 14B teacher 7/7, harvest 7/8, best Student 7/10 Bo4 at alpha 0.35 with -0.0335% drift. No gain over v4.7 baseline. v4.7 remains gate-qualified champion.
