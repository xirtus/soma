# 2026-12-18T17-17-00Z_wave308_micropsi_neuromodulatory_bus

- **Timestamp:** `2026-12-18T17-17-00Z`
- **Teacher:** `google/gemini-4-hydrogen` (`cot_access=summary`, `effort=high`)
- **Domain:** `colab-eval`
- **Verifier:** `FAIL` via `soma_colab_runner experiment_wave308_micropsi_neuromodulatory_bus.py` (repaired=False)

## Task
Wave 308 (EMO-M1): Test MicroPsi 6D Neuromodulatory Cascade (Always-1.5B vs Always-3B+PinkSR vs EMO-M1 Cascade) on 40 unseen C99 tasks with nvidia-smi Joule metering.

## Context
Repo: xirtus/soma, Colab Tesla T4 (soma-gpu-rsi)

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Evaluated 1.5B Bo4 -> escalate failures to 3B+PinkSR against Always-1.5B and Always-3B+PinkSR on BIT+SORT+DSU+ARENA (40 tasks).
**Action:**
```
python3 soma-next/moonshot/soma_colab_runner.py soma-next/moonshot/experiment_wave308_micropsi_neuromodulatory_bus.py /tmp/wave308_emo_bus_results.json soma-next/moonshot/wave308_emo_bus_results.json
```
**Observation:**
```
EMO-M1 Cascade hit 34/40 (85.0%) Bo4 vs Always-3B+PinkSR 31/40 (77.5%) and Always-1.5B 28/40 (70.0%), but burned 11270.2 J vs 6411.6 J (-75.8% savings -> KILL) because 1.5B wasted Bo4 rollouts on hard tasks before escalating and 3B ran small per-arm batches.
```

## Verifier Notes
Accuracy jumped +7.5 pp over Always-3B (34 vs 31/40), but Bo4-before-escalate doubled energy. Repaired in wave308_r002 via Damasio greedy-only somatic early-abort.
