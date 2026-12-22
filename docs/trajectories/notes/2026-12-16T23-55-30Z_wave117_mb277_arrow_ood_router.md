# 2026-12-16T23-55-30Z_wave117_mb277_arrow_ood_router

- **Timestamp:** `2026-12-16T23-55-30Z`
- **Teacher:** `google/gemini-antigravity` (`cot_access=summary`, `effort=high`)
- **Domain:** `ood_routing_15skill`
- **Verifier:** `FAIL` via `python3 -u /content/experiment_wave117_arrow_svd_ood_router.py` (repaired=False)

## Task
MB-277 (Wall #4 Moonshots #41+#44): Arrow-SVD + Contrastive Ridge OOD Router across 158 clean + 75 noisy OOD prompts.

## Context
Repo: xirtus/soma, dir: soma-next/moonshot, GPU: Colab Tesla T4 (soma-gpu-rsi)

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Compare Baseline Hybrid Ridge vs Contrastive-augmented Ridge + 0.25 Arrow-SVD parameter alignment on 158 clean and 75 noisy generic-system-prompt OOD tasks.
**Action:**
```
python3 -u /content/experiment_wave117_arrow_svd_ood_router.py
```
**Observation:**
```
KILL (clean gate): Noisy OOD jumped 77.3% -> 88.0% (+10.7pp, max_share dropped 16.0% -> 10.7%), while Clean 158 dipped 94.9% -> 92.4% (<96% gate) due to lam=0.01 and 0.25 Arrow weight, elapsed_s=7.5.
```

## Verifier Notes
Wave 117 KILL on clean gate (92.4% vs 96%); huge +10.7pp OOD gain (77.3% -> 88.0%). Launching Wave 117_r002.
