# 2026-12-17T10-55-00Z_wave207_arena_alloc_c99_rsi

- **Timestamp:** `2026-12-17T10-55-00Z`
- **Teacher:** `google/gemini-3.1-pro` (`cot_access=summary`, `effort=n/a`)
- **Domain:** `colab-eval`
- **Verifier:** `PASS` via `python3 soma-next/moonshot/soma_colab_runner.py soma-next/moonshot/experiment_wave207_arena_alloc_c99_rsi.py /tmp/wave207_arena_results.json soma-next/moonshot/wave207_arena_results.json` (repaired=False)

## Task
MB-367: Zero-teacher Skill #30 arena_alloc_c99 RSI on 1.55 GB Q4_1 3B + DoRA using cached+batched soma_v2_engine.py

## Context
Repo: xirtus/soma, module: soma-next/moonshot/experiment_wave207_arena_alloc_c99_rsi.py, hardware: Tesla T4

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Harvested 8/8 and distilled /tmp/rsi-arenac99-gen1-r4.soma_cart (124.42 KB, 0x4063AA35) on cached Q4 3B.
**Action:**
```
soma_colab_runner.py experiment_wave207_arena_alloc_c99_rsi.py /tmp/wave207_arena_results.json soma-next/moonshot/wave207_arena_results.json
```
**Observation:**
```
Harvest=8/8, Gen1=9/10 greedy & 9/10 Bo4 @ DoRA=0.75, core_drift=-0.1368% (Core healing), elapsed=230.7s, verdict=KEEP
```

## Verifier Notes
KEEP: 9/10 greedy & Bo4 at DoRA alpha=0.75 with -0.1368% Core healing in 230.7s on Tesla T4.
