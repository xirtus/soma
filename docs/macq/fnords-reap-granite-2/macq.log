# REAP on Granite 3.1 1B-A400M: quality after pruning, and where the time goes

Commit 381ab61, Sat Dec  5 23:40:36 CST 2026.
Python: mlx 0.32.5 mlx-lm 0.32.2
Rust build: 810s.
Python run: exit 0 in 72s, peak 2.9 GB.
Rust run (gates and REAP stages): exit 0 in 43s, peak 3.5 GB.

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
| reap | Python | 13.33 | 0.5 | 0.0 | 11.2 | 1.7 |
| reap | Rust | 17.0 | 0.0 | 0.8 | 10.0 | 6.1 |
| reap_q4 | Python | 11.97 | 0.5 | 0.0 | 10.9 | 0.6 |
| reap_q4 | Rust | 11.56 | 0.0 | 0.9 | 9.8 | 0.8 |

| gate | seconds py / rs |
|---|---|
| gate_base | 3.21 / 4.05 |
| gate_reap | 3.26 / 4.15 |
| gate_q4 | 3.39 / 2.89 |
| gate_reap_q4 | 2.69 / 3.1 |

OK: Rust and Python agree.
