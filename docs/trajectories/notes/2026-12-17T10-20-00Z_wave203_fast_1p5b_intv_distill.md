# 2026-12-17T10-20-00Z_wave203_fast_1p5b_intv_distill

- **Timestamp:** `2026-12-17T10-20-00Z`
- **Teacher:** `google/gemini-3.1-pro` (`cot_access=summary`, `effort=n/a`)
- **Domain:** `colab-eval`
- **Verifier:** `PASS` via `python3 soma-next/moonshot/soma_colab_runner.py soma-next/moonshot/experiment_wave203_fast_1p5b_intv_distill.py /tmp/wave203_intv_1p5b_results.json soma-next/moonshot/wave203_intv_1p5b_results.json` (repaired=False)

## Task
MB-363: Fast cached+batched 3B->1.5B distillation of Skill #29 interval_sched_c99 onto QERA-healed 0.80 GB 1.5B

## Context
Repo: xirtus/soma, module: soma-next/moonshot/experiment_wave203_fast_1p5b_intv_distill.py, hardware: Tesla T4

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Harvested 7/8 from 3B+interval_sched_c99 and distilled /tmp/rsi-intvc99-1p5b-gen1-r4.soma_cart (94.42 KB, 0x3EA88984) onto QERA-healed 1.5B.
**Action:**
```
soma_colab_runner.py experiment_wave203_fast_1p5b_intv_distill.py /tmp/wave203_intv_1p5b_results.json soma-next/moonshot/wave203_intv_1p5b_results.json
```
**Observation:**
```
Harvest=7/8, Gen1=7/10 greedy & 8/10 Bo4 @ DoRA=0.45, core_drift=+0.1107%, elapsed=232.69s, verdict=KEEP
```

## Verifier Notes
KEEP: 8/10 Bo4 at DoRA alpha=0.45 with +0.1107% drift in 232.69s on Tesla T4.
