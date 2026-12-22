# 2026-12-19T09-20-47Z_wave344_bigteacher_ringbuf_distill

- **Timestamp:** `2026-12-19T09:20:47Z`
- **Teacher:** `deepseek/deepseek-flash` (`cot_access=summary`, `effort=high`)
- **Domain:** `colab-eval`
- **Verifier:** `FAIL` via `wave344_bigteach_ringbuf_results.json: gen1_ring_bo4_10 >= 8/10 AND core_drift_pct <= +0.15%` (repaired=False)

## Task
Wave 344: 14B-teacher (NF4) to 1.5B ringbuf_c99 distillation. Compare against the v4.7 ringbuf_c99 cartridge at default DoRA alpha 1.0, harvest RING_TRAIN_8 with the fence-tolerant run_ring_c_test, distill a rank-4 QERA cartridge at 240 tokens, and sweep DoRA for the 8/10 and +0.15% drift gate.

## Context
Repo: /Users/xmacbookm5/Projects/soma; Colab deepseek-gpu-rsi L4. v4.12 champion 355/427. v4.7 ringbuf_c99 stage1 6, total 9; prior 3B teacher 8/10, prior 1.5B 7/10 KEEP (Wave 152).

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Remaining weak ringbuf_c99 (6/9 in v4.12, prior 1.5B 7/10) has headroom. Run the 14B-teacher recipe using its own fence-tolerant run_ring_c_test and 240-token budget, baseline alpha 1.0.
**Action:**
```
Generated experiment_wave344_bigteacher_ringbuf_distill.py from the rle teacher template with RING constants and /tmp/rsi-ringbuf-14bteacher-1p5b-gen1-r4.soma_cart; fixed copied labels; launched via soma_colab_runner.py.
```
**Observation:**
```
14B teacher RING_UNSEEN_10 greedy=8/10 Bo4=8/10; harvested 6/8 RING_TRAIN_8 winners. v4.7 ringbuf baseline greedy=8/10 Bo4=8/10 at alpha1.0, drift=-0.0107%. Sweep: 0.35 3/4 (-0.1591%); 0.45 3/5 (-0.1586%); 0.65 3/4 (-0.2391%); 0.85 4/7 (-0.1649%); 1.25 5/6 (-0.4869%). Best new arm 7/10 Bo4 at 0.85, below baseline and the 8/10 gate: KILL. CRC32 0xF64C15DE; elapsed 305.23s.
```

## Verifier Notes
KILL: teacher 8/8, harvest 6/8, best student 7/10 Bo4 at alpha0.85 (baseline 8/10). No promotion; v4.12 remains champion.
