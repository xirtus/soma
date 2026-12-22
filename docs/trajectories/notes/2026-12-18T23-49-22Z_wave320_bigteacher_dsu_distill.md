# 2026-12-18T23-49-22Z_wave320_bigteacher_dsu_distill

- **Timestamp:** `2026-12-18T23:49:22Z`
- **Teacher:** `deepseek/deepseek-flash` (`cot_access=summary`, `effort=high`)
- **Domain:** `colab-eval`
- **Verifier:** `PASS` via `wave320_bigteach_dsu_results.json: gen1_dsu_bo4_10 >= 8/10 AND core_drift_pct <= +0.15%` (repaired=False)

## Task
Wave 320: 14B-teacher (NF4) to 1.5B distillation for dsu_graph_c99. Harvest the 14B teacher's verified DSU_TRAIN_8 winners, distill a rank-4 QERA-healed null-space cartridge, compare against the v4.7 DSU 1.5B cartridge, and sweep DoRA alpha for the 8/10 and +0.15% drift keep gate.

## Context
Repo: /Users/xmacbookm5/Projects/soma; Colab dedicated session deepseek-gpu-rsi, NVIDIA L4 22.03 GB. The v4.7 ternary 44-skill cascade supplied the existing DSU 1.5B cartridge baseline.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Followed the Wave 319 big-model scaling curve into a teacher-distillation test. The 14B model was already strong on DSU (Wave 319 Bo4 10/10), while the v4.7 1.5B DSU arm was weak, so it was the best target for a bigger-model knowledge transfer.
**Action:**
```
Wrote soma-next/moonshot/experiment_wave320_bigteacher_dsu_distill.py; loaded Qwen2.5-Coder-14B-Instruct NF4, evaluated DSU_UNSEEN_10, harvested DSU_TRAIN_8, loaded the 1.5B student with qera_heal_attn, extracted the v4.7 1.5B DSU cartridge, reset to base, distilled with distill_nullspace_dpo_cartridge, and swept DoRA alpha.
```
**Observation:**
```
14B teacher DSU_UNSEEN_10 greedy=8/10 Bo4=9/10; harvested 8/8 teachers; existing v4.7 DSU cartridge baseline greedy=5/10 Bo4=5/10 at alpha=0.35, drift=-0.2969%.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Measure the teacher-distilled cartridge across trim/boost DoRA alpha values and enforce the keep gate.
**Action:**
```
soma_colab_runner.py experiment_wave320_bigteacher_dsu_distill.py /tmp/wave320_bigteach_dsu_results.json wave320_bigteach_dsu_results.json
```
**Observation:**
```
Sweep: 0.35 7/10 greedy, 8/10 Bo4, -0.0383%; 0.45 7/10, 8/10, -0.0543%; 0.65 7/10, 7/10, -0.0488%; 0.85 7/10, 9/10, +0.0367%. KEEP at alpha=0.85 in 304.31s; new cartridge 94.42 KB CRC32=0x771E06A2.
```

## Verifier Notes
KEEP with 9/10 Bo4 and +0.0367% drift at DoRA alpha 0.85, versus 5/10 Bo4 for the v4.7 DSU 1.5B cartridge baseline. 14B teacher harvested all 8/8 DSU_TRAIN_8 winners. The run stopped after the 0.85 pass, so 1.25 was not evaluated.
