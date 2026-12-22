# 2026-12-16T18-27-00Z_wave70_0p8gb_1p5b_6skill_router

- **Timestamp:** `2026-12-16T18-27-00Z`
- **Teacher:** `google/gemini-3-pro` (`cot_access=summary`, `effort=high`)
- **Domain:** `soma-rsi-edge-6skill-router`
- **Verifier:** `PASS` via `echo '!python3 -u /content/experiment_wave70_0p8gb_1p5b_6skill_router.py' | ~/.local/bin/colab exec -s soma-gpu-rsi --timeout 1800` (repaired=False)

## Task
Evaluate sub-1 GB (0.80 GB Q4_1 1.5B) 6-skill dynamic router and 3-turn agentic loop across 66 unseen tasks (Wave 70 / MB-230).

## Context
Repo: xirtus/soma, Colab Tesla T4 (soma-gpu-rsi)

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Mounted six 94.42 KB cartridges (566.5 KB total) on 0.80 GB Q4_1 1.5B and ran Turn-1 greedy + Turn-3 execution-feedback repair across 66 unseen tasks.
**Action:**
```
Run experiment_wave70_0p8gb_1p5b_6skill_router.py on Colab Tesla T4 (soma-gpu-rsi)
```
**Observation:**
```
Router=65/66 (98.5%), Swap=1.39 ms, Turn1=50/66 (75.8%) -> Turn3=52/66 (78.8%) in 96 calls (153.52s): Bugs=12/16, JSON=10/10, SQL=7/10, Regex=6/10, Bash=7/10, C99=10/10. Verdict: KILL by 1 task against >=53/66 gate.
```

## Verifier Notes
Execution and JSON download succeeded; 52/66 (78.8%) in <1 GB RAM, missing >=53/66 by 1.
