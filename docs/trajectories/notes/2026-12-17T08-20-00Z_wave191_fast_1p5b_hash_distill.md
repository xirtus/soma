# 2026-12-17T08-20-00Z_wave191_fast_1p5b_hash_distill

- **Timestamp:** `2026-12-17T08-20-00Z`
- **Teacher:** `google/gemini-3.1-pro` (`cot_access=summary`, `effort=n/a`)
- **Domain:** `colab-eval`
- **Verifier:** `PASS` via `python3 soma-next/moonshot/soma_colab_runner.py soma-next/moonshot/experiment_wave191_fast_1p5b_hash_distill.py /tmp/wave191_hash_1p5b_results.json soma-next/moonshot/wave191_hash_1p5b_results.json` (repaired=False)

## Task
MB-351: Fast cached+batched 3B->1.5B distillation of Skill #26 hash_bloom_c99 onto QERA-healed 0.80 GB 1.5B

## Context
Repo: xirtus/soma, module: soma-next/moonshot/experiment_wave191_fast_1p5b_hash_distill.py, hardware: Tesla T4

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Harvested 8/8 from 3B+hash_bloom_c99 and distilled 1.5B cartridge onto QERA-healed 1.5B using soma_v2_engine.py.
**Action:**
```
soma_colab_runner.py experiment_wave191_fast_1p5b_hash_distill.py /tmp/wave191_hash_1p5b_results.json soma-next/moonshot/wave191_hash_1p5b_results.json
```
**Observation:**
```
Harvest=8/8, cart=94.42 KB (0x18DB5F74), Gen0=6/10 greedy (8/10 Bo4) -> Gen1=8/10 greedy & 8/10 Bo4 @ DoRA=0.55, core_drift=+0.0737%, elapsed=220.38s, verdict=KEEP
```

## Verifier Notes
KEEP: 8/10 greedy & Bo4 at DoRA alpha=0.55 with +0.0737% drift in 220.38s on Tesla T4.
