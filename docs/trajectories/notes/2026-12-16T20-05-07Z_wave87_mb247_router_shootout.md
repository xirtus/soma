# 2026-12-16T20-05-07Z_wave87_mb247_router_shootout

- **Timestamp:** `2026-12-16T20:05:07Z`
- **Teacher:** `google/gemini-antigravity` (`cot_access=summary`, `effort=high`)
- **Domain:** `edge_routing`
- **Verifier:** `FAIL` via `python3 -u /content/experiment_wave87_router_representation_shootout.py` (repaired=False)

## Task
MB-247: Compare InputEmbed, LastHiddenState, CharNgram TF-IDF, and Hybrid Ridge routers across 11 skills (118 unseen tasks).

## Context
Repo: xirtus/soma, dir: soma-next/moonshot, GPU: Colab Tesla T4 (soma-gpu-rsi)

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Benchmark 4 zero-backprop feature representations for closed-form Ridge routing across 11 skills.
**Action:**
```
python3 -u /content/experiment_wave87_router_representation_shootout.py
```
**Observation:**
```
KILL (vs >=117/118 gate): InputEmbed=113/118, HiddenState=114/118, CharNgram TF-IDF=114/118, Hybrid=114/118. All 4 errors in HiddenState/TF-IDF/Hybrid are c99 bit-op tasks (idx 88,89,94,96) routing to proto; 100% accuracy across all other 10 domains (including regex 10/10), elapsed_s=25.75.
```

## Verifier Notes
Wave 87 KILL: Confirmed 114/118 ceiling due to genuine task-semantic overlap (C99 bit-ops in C_UNSEEN_10 vs proto); 100% on all other 10 skills.
