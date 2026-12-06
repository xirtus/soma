# REAP on Granite 3.1 1B-A400M: quality after pruning, and where the time goes

Commit ca6242c, Sun Dec  6 00:15:00 CST 2026.
Python: mlx 0.32.5 mlx-lm 0.32.2
Rust build: 832s.
Python run: exit 0 in 71s, peak 3.0 GB.
Rust run (gates and REAP stages): exit 0 in 40s, peak 2.6 GB.

## Quality (held-out split)

| model | bits/weight | perplexity py / rs | ratio to unpruned float | KL vs unpruned float py / rs | top-1 agreement py / rs |
|---|---|---|---|---|---|
| float, 32 experts | 16.0 | 8.933 / 8.933 | 1.000 | 0.0000 / 0.0000 | 1.0000 / 1.0000 |
| float, 24 experts | 16.0 | 12.600 / 12.600 | 1.410 | 0.3573 / 0.3573 | 0.7482 / 0.7482 |
| 4-bit, 32 experts | 4.6536 | 9.984 / 9.984 | 1.118 | 0.1410 / 0.1410 | 0.8317 / 0.8317 |
| 4-bit, 24 experts | 4.6979 | 15.389 / 15.389 | 1.723 | 0.5330 / 0.5330 | 0.6875 / 0.6875 |

Split: test, 13589 tokens.

## Experts kept

| stage | experts | layers with the same kept set | saliency max rel diff | smallest keep/drop margin (rel) | never routed py/rs | pruned weights |
|---|---|---|---|---|---|---|
| reap | 32 to 24 | 24 of 24 | 0.0e+00 | 5.3e-05 | 0/0 | identical |
| reap_q4 | 32 to 24 | 24 of 24 | 0.0e+00 | 1.4e-05 | 0/0 | identical |

## Time per phase, seconds

| stage | side | whole stage | model load | calibration data | forward passes | write pruned model |
|---|---|---|---|---|---|---|
| reap | Python | 13.84 | 0.5 | 0.0 | 11.6 | 1.8 |
| reap | Rust | 14.71 | 0.0 | 0.8 | 10.8 | 3.1 |
| reap_q4 | Python | 12.43 | 0.5 | 0.0 | 11.4 | 0.5 |
| reap_q4 | Rust | 12.33 | 0.0 | 0.8 | 10.7 | 0.8 |

| gate | seconds py / rs |
|---|---|
| gate_base | 2.84 / 3.51 |
| gate_reap | 2.73 / 3.13 |
| gate_q4 | 2.69 / 3.06 |
| gate_reap_q4 | 2.8 / 3.04 |

OK: Rust and Python agree.
