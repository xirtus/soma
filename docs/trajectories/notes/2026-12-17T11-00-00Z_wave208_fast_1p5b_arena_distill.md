# 2026-12-17T11-00-00Z_wave208_fast_1p5b_arena_distill

- **Timestamp:** `2026-12-17T11-00-00Z`
- **Teacher:** `google/gemini-3.1-pro` (`cot_access=summary`, `effort=n/a`)
- **Domain:** `colab-eval`
- **Verifier:** `PASS` via `python3 soma-next/moonshot/soma_colab_runner.py soma-next/moonshot/experiment_wave208_fast_1p5b_arena_distill.py /tmp/wave208_arena_1p5b_results.json soma-next/moonshot/wave208_arena_1p5b_results.json` (repaired=False)

## Task
MB-368: Fast cached+batched 3B->1.5B distillation of Skill #30 arena_alloc_c99 onto QERA-healed 0.80 GB 1.5B

## Context
Repo: xirtus/soma, module: soma-next/moonshot/experiment_wave208_fast_1p5b_arena_distill.py, hardware: Tesla T4

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Harvested 8/8 from 3B+arena_alloc_c99 and distilled /tmp/rsi-arenac99-1p5b-gen1-r4.soma_cart (94.42 KB, 0x3BE326A4) onto QERA-healed 1.5B.
**Action:**
```
soma_colab_runner.py experiment_wave208_fast_1p5b_arena_distill.py /tmp/wave208_arena_1p5b_results.json soma-next/moonshot/wave208_arena_1p5b_results.json
```
**Observation:**
```
Harvest=8/8, Gen0=5/10 -> Gen1=7/10 greedy & 9/10 Bo4 @ DoRA=0.45, core_drift=-0.0319% (Core healing), elapsed=185.23s, verdict=KEEP
```

## Verifier Notes
KEEP: 9/10 Bo4 (7/10 greedy) at DoRA alpha=0.45 with -0.0319% Core healing in 185.23s on Tesla T4.
