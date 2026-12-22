# 2026-12-16T15-27-00Z_wave34_polymath_3b_to_0p8gb_1p5b_edge

- **Timestamp:** `2026-12-16T15-27-00Z`
- **Teacher:** `google/gemini-3-pro` (`cot_access=summary`, `effort=high`)
- **Domain:** `soma-rsi-edge-distill`
- **Verifier:** `PASS` via `echo '!python3 -u /content/experiment_wave34_polymath_3b_to_0p8gb_1p5b_edge.py' | ~/.local/bin/colab exec -s soma-gpu-rsi --timeout 1800` (repaired=False)

## Task
Distill 3B+CoTProxy polymath self-play (RSI_TRAIN_16 + ALGO_TRAIN_8) into a single 94.4 KB cartridge on 0.80 GB Q4_1 1.5B (Wave 34 / MB-194).

## Context
Repo: xirtus/soma, Colab Tesla T4 (soma-gpu-rsi)

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** 3B+CoTProxy harvested 18/24 tasks with zero human labels, then distilled into 94.42 KB (0xBC87A198) on 0.80 GB Q4_1 1.5B using k=96 wide null-space DPO.
**Action:**
```
Run experiment_wave34_polymath_3b_to_0p8gb_1p5b_edge.py on Colab Tesla T4 (soma-gpu-rsi)
```
**Observation:**
```
0.80 GB Q4_1 1.5B jumped 0/16 -> 11/16 (68.8%) unseen bugs and 0/12 -> 4/12 (33.3%) unseen from-scratch algorithms, with +0.5190% Core PPL drift (445.14s). Verdict: KILL against >=5/12 algo and <=+0.30% drift gate.
```

## Verifier Notes
Execution and JSON download succeeded; 0.80 GB 1.5B gained both 11/16 bugs and 4/12 algorithms from 94.42 KB cartridge, but missed 5/12 algo and +0.30% drift gate (KILL).
