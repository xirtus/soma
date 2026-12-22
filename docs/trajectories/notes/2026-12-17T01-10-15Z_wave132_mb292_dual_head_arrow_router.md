# 2026-12-17T01-10-15Z_wave132_mb292_dual_head_arrow_router

- **Timestamp:** `2026-12-17T01-10-15Z`
- **Teacher:** `google/gemini-antigravity` (`cot_access=summary`, `effort=high`)
- **Domain:** `ood_routing_15skill`
- **Verifier:** `FAIL` via `python3 -u soma_colab_runner.py experiment_wave132_dual_head_arrow_router.py ...` (repaired=False)

## Task
MB-292: Margin-gated Dual-Head Router (Clean Ridge + OOD Contrastive Arrow-SVD) across 158 clean + 75 noisy OOD prompts.

## Context
Repo: xirtus/soma, dir: soma-next/moonshot, GPU: Colab Tesla T4 (soma-gpu-rsi)

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Keep Clean TF-IDF + Ridge separate from OOD Contrastive + Arrow-SVD head and gate via top1-top2 margin tau_m in [0.25, 0.35, 0.45].
**Action:**
```
python3 -u soma_colab_runner.py experiment_wave132_dual_head_arrow_router.py /tmp/wave132_dual_router_results.json wave132_dual_router_results.json
```
**Observation:**
```
KILL by 0.06pp (94.94% vs 95.0% gate): tau_m=0.25 preserved exact 94.94% Clean parity while jumping OOD 77.3% -> 88.0% (+10.7pp, max_share=10.67%), elapsed_s=8.25.
```

## Verifier Notes
Wave 132 KILL by 0.06pp: Dual-Head Margin Gate solved OOD (+10.7pp to 88.0%) with zero clean regression (94.94%).
