# 2026-12-16T23-40-00Z_wave112_mb272_speculative_pld_ising

- **Timestamp:** `2026-12-16T23-40-00Z`
- **Teacher:** `google/gemini-antigravity` (`cot_access=summary`, `effort=high`)
- **Domain:** `inference_speedup`
- **Verifier:** `FAIL` via `python3 -u /content/experiment_wave112_speculative_pld_ising_speed.py` (repaired=False)

## Task
MB-272 (Wall #3 Moonshots #26+#27+#31): Benchmark Ising-EAT, Prompt-Lookup (PLD-10), and 1.5B->3B Speculative Drafting on 30 tasks on T4.

## Context
Repo: xirtus/soma, dir: soma-next/moonshot, GPU: Colab Tesla T4 (soma-gpu-rsi)

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Compare 1.5B Base vs Ising-EAT, and 3B Base vs PLD-10 vs 1.5B-drafted Speculative Decoding on 30 c99/dsc/py_alg tasks in HF eager PyTorch.
**Action:**
```
python3 -u /content/experiment_wave112_speculative_pld_ising_speed.py
```
**Observation:**
```
KILL (<1.25x gate): 1.5B Base=26.37 tok/s (111.4s), Ising-EAT=26.81 tok/s (108.9s, 1.02x), 3B Base=21.45 tok/s (155.16s), 3B PLD-10=25.07 tok/s (132.91s, 1.17x, 24/30 parity), 3B Spec-1.5B=20.03 tok/s (166.34s, 0.93x). Proved HF eager Python dispatch overhead makes 1.5B only 1.23x faster than 3B, bottlenecking speculative decoding.
```

## Verifier Notes
Wave 112 KILL: PLD-10 gave 1.17x free speedup on 3B with exact 24/30 parity, while Spec-1.5B was 0.93x due to HF eager dispatch overhead.
