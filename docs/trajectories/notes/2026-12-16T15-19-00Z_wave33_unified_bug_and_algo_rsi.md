# 2026-12-16T15-19-00Z_wave33_unified_bug_and_algo_rsi

- **Timestamp:** `2026-12-16T15-19-00Z`
- **Teacher:** `google/gemini-3-pro` (`cot_access=summary`, `effort=high`)
- **Domain:** `soma-rsi-polymath`
- **Verifier:** `PASS` via `echo '!python3 -u /content/experiment_wave33_unified_bug_and_algo_rsi.py' | ~/.local/bin/colab exec -s soma-gpu-rsi --timeout 1800` (repaired=True)

## Task
Evaluate unified 24-task zero-teacher self-play (16 Rust bug fixes + 8 from-scratch Rust algorithms) + CoT-Proxy on 1.55 GB Q4_1 3B (Wave 33 / MB-193).

## Context
Repo: xirtus/soma, Colab Tesla T4 (soma-gpu-rsi)

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Initial run hit ValueError unpacking 2-tuple ALGO_TRAIN_8; patched both wave33 and wave34 scripts to index (-2, -1) cleanly.
**Action:**
```
Patch tuple unpacking in experiment_wave33_unified_bug_and_algo_rsi.py and run on Colab Tesla T4 (soma-gpu-rsi)
```
**Observation:**
```
Harvested 21/24 tasks (0 human labels). Polymath_Gen1 hit 10/12 (83.3%) unseen algorithms and 9/16 (56.2%) unseen bugs at -0.0499% Core PPL healing (canary 5/5). Gen2 regressed on canary (0/5) and was auto-rolled back by ZeroRegressionMountGuard. Fusing cot-proxy-frontier-r4.soma_cart lifted bugs 9/16 -> 11/16 (-0.5472% Core healing) but compressed algorithms 10/12 -> 7/12 (58.3%), logging KILL on the combined >=13/16 & >=8/12 gate.
```

## Verifier Notes
Script completed and downloaded wave33_polymath_rsi_results.json; Polymath_Gen1 set a new 10/12 (83.3%) algorithm RSI record, while combined +CoT-Proxy arm scored 11/16 bugs, 7/12 algo (KILL).
