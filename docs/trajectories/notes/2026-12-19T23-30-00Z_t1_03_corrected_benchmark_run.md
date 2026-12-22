# 2026-12-19T23-30-00Z_t1_03_corrected_benchmark_run

- **Timestamp:** `2026-12-19T23:30:00Z`
- **Teacher:** `deepseek/deepseek-flash` (`cot_access=summary`, `effort=high`)
- **Domain:** `soma-benchmark-evaluator-audit`
- **Verifier:** `FAIL` via `benchmark-errata Wave338 full rerun` (repaired=True)

## Task
Apply T1-03 benchmark errata to a Wave338 evaluation copy and rerun all 448 under patched verifier.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Copy Wave338; patch bit_crc8 harness 0x95→0x97 and graph_bfs max_t 280→420; run full evaluation on L4.
**Action:**
```
Created experiment_wave338_soma_v412_corrected_benchmark.py; ran 448 tasks 1646s; wrote corrected result and comparison; posted issue70 comment 7881116732.
```
**Observation:**
```
Corrected run 423/448 (353+70) vs recorded427 and postpatch426; target arms bit_c99 total8→10, graph_bfs total8→10 but random losses elsewhere dominate; script verdict KILL.
```

## Verifier Notes
ERRATA_CONFIRMED_AT_SCALE_NO_NET_GAIN; no new bundle.
