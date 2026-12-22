# 2026-12-18T19-04-00Z_wave312_dual_cluster_32skill_super_cart

- **Timestamp:** `2026-12-18T19-04-00Z`
- **Teacher:** `google/gemini-4-hydrogen` (`cot_access=summary`, `effort=high`)
- **Domain:** `colab-eval`
- **Verifier:** `FAIL` via `soma_colab_runner experiment_wave312_dual_cluster_32skill_super_cart.py` (repaired=False)

## Task
Wave 312: Test Dual-Cluster 2x62KB (120.4 KB total) 1.58-bit ternary Super-Cartridges across all 32 skills (320 unseen tasks) on 1.5B Q4_1.

## Context
Repo: xirtus/soma, Colab Tesla T4 (soma-gpu-rsi)

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Split Wave 300's 32 heterogeneous skills into Cluster A (16 C99-Systems, 59.36 KB) and Cluster B (16 Multi-Lang/DSL, 61.04 KB) to eliminate cross-domain interference.
**Action:**
```
python3 soma-next/moonshot/soma_colab_runner.py soma-next/moonshot/experiment_wave312_dual_cluster_32skill_super_cart.py /tmp/wave312_dual_cluster_results.json soma-next/moonshot/wave312_dual_cluster_results.json
```
**Observation:**
```
512.92s: 262/320 (81.88%) Bo4 (up from 257/320 in W300) in 120.4 KB total (3.76 KB/skill); max Core drift dropped 100x from +0.2412% -> +0.0024% (Cluster A +0.0024%, Cluster B -0.0508% Core healing); awk jumped 3/10 -> 9/10 Bo4. Marked KILL by 2 tasks against 264/320 threshold on 1.5B alone.
```

## Verifier Notes
Core drift completely solved (+0.2412% -> +0.0024% / -0.0508% healing) and +5 tasks over W300 (262 vs 257/320); missed 264/320 gate by 2 tasks on 1.5B alone.
