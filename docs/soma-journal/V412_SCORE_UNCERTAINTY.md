# v4.12 score uncertainty from repeated evaluations

Five pre-session-loss evaluations of the v4.12 state (bundle 5.479 MB):

| run | Stage1 | +stage2 | total |
|---|---:|---:|---:|
| original Wave338 | 355 | 72 | 427 |
| postpatch verifier | 354 | 72 | 426 |
| corrected benchmark | 353 | 70 | 423 |
| top-level seed run1 | 351 | 70 | 421 |
| top-level seed run2 | 349 | 78 | 427 |

Total mean **424.8**, sample sd **2.68**, range 421–427; Stage1 mean 352.4 sd 2.41. The reported 427 is the top of the range, not a stable point estimate. Differences of a few tasks between candidate protocols are within this run-to-run noise.
