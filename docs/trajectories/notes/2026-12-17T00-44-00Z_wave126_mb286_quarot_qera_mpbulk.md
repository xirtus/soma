# 2026-12-17T00-44-00Z_wave126_mb286_quarot_qera_mpbulk

- **Timestamp:** `2026-12-17T00-44-00Z`
- **Teacher:** `google/gemini-antigravity` (`cot_access=summary`, `effort=high`)
- **Domain:** `quarot_qera_mpbulk_1p5b`
- **Verifier:** `FAIL` via `python3 -u /content/experiment_wave126_quarot_qera_mpbulk_1p5b.py` (repaired=False)

## Task
MB-286: Grand stack of QuaRot H_64 + QERA + MP-Bulk [32:48] LoRA-XS + DoRA on 0.80 GB 1.5B dsc.

## Context
Repo: xirtus/soma, dir: soma-next/moonshot, GPU: Colab Tesla T4 (soma-gpu-rsi)

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Stack QuaRot H_64 Q4_1, QERA rank-8 residual absorption, MP-Bulk [32:48] LoRA-XS (84 KB), and DoRA row-norm lock on DSC_UNSEEN_10.
**Action:**
```
python3 -u /content/experiment_wave126_quarot_qera_mpbulk_1p5b.py
```
**Observation:**
```
KILL: Harvested 8/8 (100%!), QuaRot PPL=1.8138, QuaRot+QERA=1.8169 (-1.3636% vs Raw Q4_1), but MP-Bulk after QuaRot+QERA scored 5/10 (+0.0043% drift), elapsed_s=217.3.
```

## Verifier Notes
Wave 126 KILL: QuaRot alone (1.8138) outperformed QuaRot+QERA (1.8169); Wave 120 QERA+MP-Bulk (8/10 at -0.5658% healing) remains the cleanest MP-Bulk stack.
