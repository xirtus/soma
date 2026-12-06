# REAP on Granite 3.1 1B-A400M, Python vs Rust on Metal

Commit 9ca0d90, Sat Dec  5 22:28:42 CST 2026.
Python: mlx 0.32.5 mlx-lm 0.32.2
Downloaded and converted ibm-granite/granite-3.1-1b-a400m-instruct in 313s.
Model folder: 2.5G on disk, granitemoe 24 layers, 32 experts, top 8.
Calibration rows: 1500.
Python run: exit 0 in 35s, peak 3.0 GB.
Rust build: 910s.
Rust run (two reap stages): exit 0 in 40s, peak 2.8 GB.

| stage | experts | layers with the same kept set | experts that differ | saliency max rel diff | smallest keep/drop margin (rel) | never routed py/rs | pruned weights | seconds py/rs |
|---|---|---|---|---|---|---|---|---|
| reap | 32 to 24 | 24 of 24 | 0 | 0.0e+00 | 1.7e-05 | 0/0 | identical | 16.74/24.81 |
| reap_q4 | 32 to 24 | 24 of 24 | 0 | 0.0e+00 | 4.9e-05 | 0/0 | identical | 12.53/14.98 |

OK: Rust and Python agree.
