# 2026-12-17T00-22-00Z_wave121_r003_mp_bulk_awk_drift

- **Timestamp:** `2026-12-17T00-22-00Z`
- **Teacher:** `google/gemini-antigravity` (`cot_access=summary`, `effort=high`)
- **Domain:** `mp_bulk_loraxs_1p5b`
- **Verifier:** `FAIL` via `python3 -u /content/experiment_wave121_r003_mp_bulk_awk_drift_fix.py` (repaired=False)

## Task
MB-281_r003: Deeper MP-Bulk [64:80] + L2 + low-alpha [0.35, 0.50, 0.65] on 0.80 GB 1.5B awk.

## Context
Repo: xirtus/soma, dir: soma-next/moonshot, GPU: Colab Tesla T4 (soma-gpu-rsi)

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Move SVD window to [64:80] with weight_decay=0.10, lr=2.5e-3, and sweep alpha in [0.35, 0.50, 0.65].
**Action:**
```
python3 -u /content/experiment_wave121_r003_mp_bulk_awk_drift_fix.py
```
**Observation:**
```
KILL: Drift healed (-0.0522% at 0.35, -0.0138% at 0.50, +0.0423% at 0.65), but [64:80] capped AWK at 6/10 vs [32:48]'s 9/10, elapsed_s=120.5.
```

## Verifier Notes
Wave 121_r003 KILL: [64:80] healed drift to -0.0138% but lost capacity vs MP-edge [32:48] (6/10 vs 9/10).
