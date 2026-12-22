# 2026-12-16T17-10-00Z_wave47_reset_base_3gen_rust_rsi

- **Timestamp:** `2026-12-16T17-10-00Z`
- **Teacher:** `google/gemini-3-pro` (`cot_access=summary`, `effort=high`)
- **Domain:** `soma-rsi-rust-reset-base`
- **Verifier:** `PASS` via `echo '!python3 -u /content/experiment_wave47_reset_base_3gen_rust_rsi.py' | ~/.local/bin/colab exec -s soma-gpu-rsi --timeout 1800` (repaired=False)

## Task
Verify 3-gen Reset-To-Base monotone Rust bug-fix RSI on 1.55 GB Q4_1 3B (Wave 47 / MB-207).

## Context
Repo: xirtus/soma, Colab Tesla T4 (soma-gpu-rsi)

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Applied Wave 46 Reset-To-Base fix across 3 generations of RSI_TRAIN_16 self-play (0 human labels, scale=0.72, lr=3.0e-3).
**Action:**
```
Run experiment_wave47_reset_base_3gen_rust_rsi.py on Colab Tesla T4 (soma-gpu-rsi)
```
**Observation:**
```
Zero rollbacks across all 3 generations! Gen0=0/16 -> Gen1=10/16 (+0.0543%) -> Gen2=10/16 (-0.3687% healing) -> Gen3=10/16 (-0.1875% healing), Rollbacks=0. Verdict: KILL against >=12/16 gate.
```

## Verifier Notes
Reset-To-Base eliminated all rollbacks across 3 generations (0/16 -> 10/16, -0.1875% Core healing).
