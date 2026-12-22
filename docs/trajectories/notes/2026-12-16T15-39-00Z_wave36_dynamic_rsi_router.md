# 2026-12-16T15-39-00Z_wave36_dynamic_rsi_router

- **Timestamp:** `2026-12-16T15-39-00Z`
- **Teacher:** `google/gemini-3-pro` (`cot_access=summary`, `effort=high`)
- **Domain:** `soma-rsi-router`
- **Verifier:** `PASS` via `echo '!python3 -u /content/experiment_wave36_dynamic_rsi_router_and_awq_ttca.py' | ~/.local/bin/colab exec -s soma-gpu-rsi --timeout 1800` (repaired=False)

## Task
Verify zero-parameter embedding-centroid cartridge router hot-swapping between Rust Bug-Fix ([RSI + CoT-Proxy]) and Algorithm ([Polymath_Gen1]) cartridges on 1.55 GB Q4_1 3B (Wave 36 / MB-196).

## Context
Repo: xirtus/soma, Colab Tesla T4 (soma-gpu-rsi)

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Precomputed orthogonal weight deltas for Bug-Fix ([rsi-monotone-gen1-r4, cot-proxy-frontier-r4]) and Algorithm ([rsi-polymath-gen1-r4]) and routed prompts via input-embedding cosine centroids.
**Action:**
```
Run experiment_wave36_dynamic_rsi_router_and_awq_ttca.py on Colab Tesla T4 (soma-gpu-rsi)
```
**Observation:**
```
Router achieved 28/28 (100%) accuracy with 2.35 ms mean hot-swap latency, 10/12 (83.3%) unseen algorithms, and 10/16 (62.5%) unseen bug fixes (129.65s). Verdict: KILL (missed >=12/16 bugs gate using monotone-gen1 on T4 fp16).
```

## Verifier Notes
28/28 routing accuracy, 2.35 ms swap, 10/12 algo, 10/16 bugs; KILL on >=12/16 bugs threshold.
