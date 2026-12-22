# 2026-12-17T11-42-00Z_wave214_fast_1p5b_mi_distill

- **Timestamp:** `2026-12-17T11-42-00Z`
- **Teacher:** `google/gemini-3.1-pro` (`cot_access=summary`, `effort=n/a`)
- **Domain:** `colab-eval`
- **Verifier:** `PASS` via `python3 soma-next/moonshot/soma_colab_runner.py soma-next/moonshot/experiment_wave214_fast_1p5b_mi_distill.py /tmp/wave214_mi_1p5b_results.json soma-next/moonshot/wave214_mi_1p5b_results.json` (repaired=False)

## Task
MB-374: Fast cached+batched 3B->1.5B distillation of Skill #31 math_int_c99 onto QERA-healed 0.80 GB 1.5B

## Context
Repo: xirtus/soma, module: soma-next/moonshot/experiment_wave214_fast_1p5b_mi_distill.py, hardware: Tesla T4

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Harvested 8/8 and distilled /tmp/rsi-mic99-1p5b-gen1-r4.soma_cart (94.42 KB, 0x8D1EE452). Lifted 1.5B greedy 4/10 -> 6/10 and Bo4 6/10 -> 7/10 at DoRA=0.65 with -0.1308% Core healing.
**Action:**
```
soma_colab_runner.py experiment_wave214_fast_1p5b_mi_distill.py /tmp/wave214_mi_1p5b_results.json soma-next/moonshot/wave214_mi_1p5b_results.json
```
**Observation:**
```
Harvest=8/8, Gen0=4/6 -> Gen1=6/7 @ DoRA=0.65, core_drift=-0.1308% (Core healing), elapsed=235.67s, verdict=KILL
```

## Verifier Notes
7/10 Bo4 with -0.1308% Core healing; launching 60s Wave 214_r002 DoRA gain boost [1.05, 1.25].
