# 2026-12-18T13-56-00Z_wave300_super_cart_32skill

- **Timestamp:** `2026-12-18T13:56:00Z`
- **Teacher:** `google/gemini-4-hydrogen` (`cot_access=summary`, `effort=high`)
- **Domain:** `colab-eval`
- **Verifier:** `FAIL` via `soma_colab_runner experiment_wave300_super_cart_32skill.py` (repaired=False)

## Task
Wave 300 (MB_SUPER_CART_32SKILL): Test scaling limit of rank-4 1.58-bit ternary Super-Cartridge fusion from 16 skills (W299) to 32 heterogeneous skills on SOMA 3B Q4_1.

## Context
Repo: xirtus/soma, Colab Tesla T4 (soma-gpu-rsi)

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** After rank-4 1.58-bit ternary Super-Cartridge held 131/160 (81.88%) Bo4 at 16 C99 skills (W299) with -0.4170% Core healing, test whether a single ~62 KB rank-4 cartridge can absorb 32 heterogeneous skills across C99, Rust, Python, SQL, JSON, Bash, Awk, Math, and Regex.
**Action:**
```
python3 soma-next/moonshot/soma_colab_runner.py soma-next/moonshot/experiment_wave300_super_cart_32skill.py /tmp/wave300_super_32_results.json soma-next/moonshot/wave300_super_32_results.json
```
**Observation:**
```
257/320 (80.31%) Bo4, 225/320 (70.31%) greedy, 61.92 KB (1.94 KB/skill), alpha=0.65, +0.2412% Core drift in 1702.48s -> KILL. C99/systems/proto/json/rs_alg stayed 9-10/10 while awk (3/10), math (3/10), regex (5/10), py_alg (6/10) suffered rank-4 interference.
```

## Verifier Notes
Wave 300 completed cleanly on T4 (1702.48s); KILL verdict recorded due to +0.2412% Core drift and heterogeneous DSL interference.
