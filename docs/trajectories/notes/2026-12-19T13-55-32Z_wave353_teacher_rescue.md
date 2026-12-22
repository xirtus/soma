# 2026-12-19T13-55-32Z_wave353_teacher_rescue

- **Timestamp:** `2026-12-19T13:55:32Z`
- **Teacher:** `deepseek/deepseek-flash` (`cot_access=summary`, `effort=high`)
- **Domain:** `soma-rsi-cascade`
- **Verifier:** `PASS` via `Wave353 teacher rescue >=5 of 13 Wave352 residuals -> total >=440/448; exact verifier per task` (repaired=False)

## Task
Wave 353: third-tier 14B teacher rescue for Wave 352's 13 residual tasks. Load Qwen2.5-Coder-14B-Instruct in NF4, run greedy plus 4 sampled completions on each residual task with the exact skill system/user prompt and verifier, and count newly solved tasks over the 435/448 expanded-budget baseline.

## Context
Repo: /Users/xmacbookm5/Projects/soma; Colab deepseek-gpu-rsi L4. Wave350/351 12-extra samples = 391/435 and 390/434. Wave352 48-extra samples = 403/435, leaving 13 residual IDs: [7,12,47,175,176,182,242,243,308,309,336,399,425]. These IDs map (gold ARMS label via eval_items) to bug2, sql1, bit_c992, ringbuf1, matrix2, math_int2, graph_bfs1, color_pixel1, rle_hist1. (Earlier index->skill mapping was wrong.)

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** After sampling plateaued at 435, use the 14B teacher as an inference-time third tier only on the residual failures. This uses a larger model without changing the cascade weights; budget = greedy + 4 samples per task.
**Action:**
```
Generated experiment_wave353_teacher_rescue_14b.py from Wave352 by inserting an early branch after eval_items construction. It loads only the 14B NF4 teacher and the task data, and evaluates the Wave352 residual 13 with verify(). Launched via soma_colab_runner.py.
```
**Observation:**
```
Teacher solved 5 of 13: idx7 bug (sampled), idx12 bug (greedy), idx47 sql (sampled), idx308 math_int (sampled), idx425 rle_hist (sampled). 8 still fail: idx175,176 bit;182 ringbuf;242,243 matrix;309 math_int;336 graph_bfs;399 color_pixel. Teacher elapsed 346.29s. Potential cascade total = 435 + 5 = 440/448 (98.2%), hitting the Wave352 stretch gate 440.
```

## Verifier Notes
STRETCH_PASS: 5 of 13 residual tasks solved by 14B teacher rescue, potential total 440/448. New inference protocol uses v4.12 bundle + 48 extra small samples on failures + 14B teacher as third tier. Needs confirmation/repeat and cost accounting; not a new bundle.
