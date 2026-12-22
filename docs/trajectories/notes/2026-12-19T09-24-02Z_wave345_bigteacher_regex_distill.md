# 2026-12-19T09-24-02Z_wave345_bigteacher_regex_distill

- **Timestamp:** `2026-12-19T09:24:02Z`
- **Teacher:** `deepseek/deepseek-flash` (`cot_access=summary`, `effort=high`)
- **Domain:** `colab-eval`
- **Verifier:** `FAIL` via `wave345_bigteach_regex_results.json: gen1_regex_bo4_10 >= 8/10 AND core_drift_pct <= +0.15%` (repaired=False)

## Task
Wave 345: 14B-teacher (NF4) to 1.5B regex distillation. Compare the v4.7 regex cartridge at alpha 1.0, harvest REGEX_TRAIN_8 via a tuple-converted, fence-tolerant run_regex_test verifier, distill a rank-4 QERA cartridge at 96 tokens, and sweep DoRA for the 8/10 and +0.15% drift gate.

## Context
Repo: /Users/xmacbookm5/Projects/soma; Colab deepseek-gpu-rsi L4. v4.12 champion 355/427. v4.7 regex stage1 6 total 10; prior 1.5B (wave62) 0->6 KEEP. v4.7 regex alpha defaults to 1.0, its cart was restored from v4.7 tcart at /tmp/rsi-regex-1p5b-gen1-r4.soma_cart.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** After ringbuf KILL, try the highest-headroom remaining non-C arm: regex (6/10 stage1). Convert its 3-tuple tasks to verifier-friendly 2-tuples, add fenced-block stripping around run_regex_test, and use 96 tokens/alpha1.0 before the DoRA sweep.
**Action:**
```
Generated experiment_wave345_bigteacher_regex_distill.py with REGEX constants, tuple wrappers, verify_regex_fenced, max_new_tokens=96, alpha 1.0; pointed baseline at the restored /tmp/rsi-regex-1p5b-gen1-r4.soma_cart; fixed copied labels and launched via soma_colab_runner.py.
```
**Observation:**
```
14B teacher REGEX_UNSEEN_10 greedy=7/10 Bo4=8/10; harvested 8/8 REGEX_TRAIN_8 winners. v4.7 regex baseline greedy=6/10 Bo4=6/10 at alpha1.0, drift=+0.1678%. Sweep: 0.35 4/5 (+0.0485%); 0.45 3/5 (+0.0884%); 0.65 3/4 (+0.1931%); 0.85 3/5 (+0.2049%); 1.25 4/4 (+0.2839%). Best new arm 5/10 Bo4 (alpha0.35), below baseline and 8/10 gate: KILL. CRC32 0x67C3452E; elapsed 96.18s.
```

## Verifier Notes
KILL: teacher 7/8, harvest 8/8, but best new student 4/5 Bo4 at alpha0.35, below baseline 6/6. No promotion; v4.12 remains champion.
