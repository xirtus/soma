# 2026-12-19T05-42-49Z_wave334_deterministic_stage1_v49

- **Timestamp:** `2026-12-19T05:42:49Z`
- **Teacher:** `deepseek/deepseek-flash` (`cot_access=summary`, `effort=high`)
- **Domain:** `soma-rsi-cascade`
- **Verifier:** `FAIL` via `determinism test: two identical seeded deterministic Stage-1 runs should have identical Stage-1 totals` (repaired=False)

## Task
Wave 334: deterministic Stage-1-only reproducibility test of SOMA v4.9 at seed 20261219. Enable CUBLAS_WORKSPACE_CONFIG=:4096:8, torch.use_deterministic_algorithms(True), cuDNN deterministic, TF32 off, and flash/mem-efficient SDP disabled; run the exact same script twice and compare.

## Context
Repo: /Users/xmacbookm5/Projects/soma; Colab deepseek-gpu-rsi L4. With torch.manual_seed only, v4.9 Stage1 gave 356 in Stage1-only (Wave331) and 347 in full cascade (Wave333) at the same seed, showing incomplete determinism.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** The prior seeded runs differed 356 vs 347 despite identical pre-Stage-1 code. Enable the standard deterministic CUDA/PyTorch switches and run the same v4.9 Stage-1 evaluator twice at seed 20261219 to see if reproducibility is achieved.
**Action:**
```
Generated experiment_wave334_deterministic_stage1_v49.py from the Wave 331 seeded v4.9 Stage-1 script. Added CUBLAS_WORKSPACE_CONFIG before torch import, torch.use_deterministic_algorithms(True), cuDNN deterministic=True/benchmark=False, TF32 disabled, flash_sdp=False, mem_efficient_sdp=False. Ran the script twice on the same L4.
```
**Observation:**
```
Run1: 353/448 (78.79%), sort_c99=7, stage1_s=849.0s. Run2: 354/448 (79.02%), sort_c99=8, stage1_s=814.2s. Per-domain differences are broad (sed 10->9, ringbuf 8->6, str 5->6, sort 7->8, crypto 9->8, stats 10->9, arena 9->7, etc.). Deterministic settings did not make the evaluation bit-reproducible; variance narrowed to 1 total task from 8-9, but per-domain reshuffling remains.
```

## Verifier Notes
REPRODUCIBILITY FAILURE: run1 353 vs run2 354 at same seed/settings. torch.use_deterministic_algorithms(True) plus cuBLAS/cuDNN/TF32/SDP restrictions does not eliminate nondeterminism in this cascade. Per-domain breakdowns reshuffle widely even when total is close. Single-run keep-gate comparisons remain unreliable; need repeated-run means/margins or a genuinely deterministic evaluator. No champion change.
