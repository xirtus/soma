# 2026-12-17T00-40-00Z_wave125_mb285_quarot_hadamard_q4

- **Timestamp:** `2026-12-17T00-40-00Z`
- **Teacher:** `google/gemini-antigravity` (`cot_access=summary`, `effort=high`)
- **Domain:** `quarot_hadamard_q4`
- **Verifier:** `FAIL` via `python3 -u /content/experiment_wave125_quarot_hadamard_q4.py` (repaired=False)

## Task
MB-285 (Wall #1 Moonshot #9): QuaRot 64x64 Walsh-Hadamard incoherent rotation before group-64 Q4_1 quantization on 0.80 GB 1.5B.

## Context
Repo: xirtus/soma, dir: soma-next/moonshot, GPU: Colab Tesla T4 (soma-gpu-rsi)

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Rotate each 64-element weight group by orthonormal H_64 before Q4_1 quantization, then evaluate MSE, Core PPL on HELD_OUT_DOMAINS, and DSC_UNSEEN_10 with DoRA 1.65x.
**Action:**
```
python3 -u /content/experiment_wave125_quarot_hadamard_q4.py
```
**Observation:**
```
KILL on MSE>=10% gate (+7.19%), HUGE PPL WIN: Core PPL dropped from 1.8420 -> 1.8138 (-1.5353% Core healing, 4x stronger than QERA!), DSC=7/10 at DoRA 1.65x, elapsed_s=50.5.
```

## Verifier Notes
Wave 125 KILL only on MSE>=10% (+7.19%); Core PPL improved by -1.5353% (1.8420 -> 1.8138) in 50.5s. Next wave stacks QuaRot + QERA + MP-Bulk + DoRA.
