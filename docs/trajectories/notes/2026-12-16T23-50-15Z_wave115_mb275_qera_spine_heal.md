# 2026-12-16T23-50-15Z_wave115_mb275_qera_spine_heal

- **Timestamp:** `2026-12-16T23-50-15Z`
- **Teacher:** `google/gemini-antigravity` (`cot_access=summary`, `effort=high`)
- **Domain:** `qera_spine_heal_1p5b`
- **Verifier:** `FAIL` via `python3 -u /content/experiment_wave115_qera_spine_heal_1p5b_dsc.py` (repaired=False)

## Task
MB-275 (Wall #1 Moonshot #1): QERA closed-form 4-bit spine residual absorption (arXiv:2410.06040) + DoRA on 0.80 GB Q4_1 1.5B dsc.

## Context
Repo: xirtus/soma, dir: soma-next/moonshot, GPU: Colab Tesla T4 (soma-gpu-rsi)

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Reconstruct rank-8 Q4_1 quantization residual weighted by Core RMS activation scales on HELD_OUT_DOMAINS, then evaluate Wave 107 dsc cartridge with DoRA row-norm lock at alpha in [1.20, 1.50, 1.75].
**Action:**
```
python3 -u /content/experiment_wave115_qera_spine_heal_1p5b_dsc.py
```
**Observation:**
```
KILL (vs >=8/10 gate): QERA healed Raw Q4_1 Core PPL from 1.8420 -> 1.8353 (-0.3671%!). With DoRA, alpha=1.20 hit 7/10 at -0.2021% drift, 1.50 hit 7/10 at -0.0858% drift, 1.75 hit 7/10 at +0.0485% drift, elapsed_s=120.2.
```

## Verifier Notes
Wave 115 KILL (7/10 vs 8/10 gate): QERA delivered -0.3671% Core PPL healing and lifted 1.20x DoRA from 6/10 -> 7/10 at -0.2021% drift; next wave distills fresh on QERA-healed spine + In-Loop AlphaEdit.
