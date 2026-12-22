# 2026-12-16T16-16-00Z_wave42_persistent_kv_speculative_speedup

- **Timestamp:** `2026-12-16T16-16-00Z`
- **Teacher:** `google/gemini-3-pro` (`cot_access=summary`, `effort=high`)
- **Domain:** `soma-rsi-speculative-kv`
- **Verifier:** `PASS` via `echo '!python3 -u /content/experiment_wave42_persistent_kv_speculative_speedup.py' | ~/.local/bin/colab exec -s soma-gpu-rsi --timeout 1800` (repaired=True)

## Task
Verify persistent DynamicCache KV-cache speculative decoding (0.80 GB 1.5B-RSI -> 1.55 GB 3B 4-Skill Router) across 16 stratified tasks (Wave 42 / MB-202).

## Context
Repo: xirtus/soma, Colab Tesla T4 (soma-gpu-rsi)

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Initial run hit ValueError in DynamicCache.crop() requiring negative token count; patched crop(-r3) and crop(-r15) and re-ran cleanly.
**Action:**
```
Patch DynamicCache.crop negative offset and run experiment_wave42_persistent_kv_speculative_speedup.py on Colab Tesla T4
```
**Observation:**
```
BitExact=16/16 (100%), Accept=81.28%, 3B Forwards=1094->207 (-81.08%), Wall=50.7s->53.2s (0.95x). Diagnosed Python eager kernel-launch overhead on 1.5B's 1050 sequential draft passes; logged KILL on >=1.50x T4 wall speedup gate.
```

## Verifier Notes
DynamicCache.crop repaired and wave42_persistent_kv_results.json downloaded; 16/16 bit-exact and -81.08% 3B forwards confirmed, while eager PyTorch launch overhead gave 0.95x wall time (KILL).
