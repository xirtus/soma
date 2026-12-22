# 2026-12-17T06-28-00Z_wave182_fast_1p5b_stats_distill

- **Timestamp:** `2026-12-17T06:28:00Z`
- **Teacher:** `google/gemini-3.1-pro` (`cot_access=summary`, `effort=n/a`)
- **Domain:** `colab-eval`
- **Verifier:** `PASS` via `python3 soma-next/moonshot/soma_colab_runner.py soma-next/moonshot/experiment_wave182_fast_1p5b_stats_distill.py /tmp/wave182_stats_1p5b_results.json soma-next/moonshot/wave182_stats_1p5b_results.json` (repaired=False)

## Task
MB-342: Fast cached+batched 3B->1.5B distillation of Skill #25 stats_prob_c99 onto QERA-healed 0.80 GB 1.5B

## Context
Repo: xirtus/soma, module: soma-next/moonshot/experiment_wave182_fast_1p5b_stats_distill.py, hardware: Tesla T4

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Distilled 3B+stats_prob_c99 cartridge onto QERA-healed 1.5B using soma_v2_engine.py cached+batched pipeline.
**Action:**
```
soma_colab_runner.py experiment_wave182_fast_1p5b_stats_distill.py /tmp/wave182_stats_1p5b_results.json soma-next/moonshot/wave182_stats_1p5b_results.json
```
**Observation:**
```
Harvest=8/8, cart=94.42 KB (0x05D21E19), Gen1=10/10 greedy & 10/10 Bo4 @ DoRA=0.75, core_drift=+0.1749% (> +0.15% gate), elapsed=183.6s, verdict=KILL
```

## Verifier Notes
10/10 greedy & Bo4 achieved, but +0.1749% drift exceeded +0.15% gate at alpha=0.75; triggering Wave 182_r002 DoRA alpha trim.
