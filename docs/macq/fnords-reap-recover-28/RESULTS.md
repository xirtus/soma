# Recovery after REAP pruning on Granite 3.1 1B-A400M: 28 experts at the best rate, and a second seed

Commit 2234f49, Sun Dec  6 07:37:53 CST 2026.
Python: mlx 0.32.5 mlx-lm 0.32.2
Rust build: 108s.
Recipe a, Python (all stages): exit 0 in 432s, peak 2.7 GB.
Recipe a, Rust (recovery stages and their gates): exit 0 in 353s, peak 0.8 GB.
Recipe a scratch before cleanup: 774M.
Recipe b, Python (all stages): exit 0 in 663s, peak 2.7 GB.
Recipe b, Rust (recovery stages and their gates): exit 0 in 550s, peak 0.7 GB.
Recipe b scratch before cleanup: 672M.

## A. 28 experts, seed 123: quality on the held-out split (ratio = perplexity / unpruned float perplexity)

| model | bits/weight | Python: ppl | ratio | KL | top-1 | Rust: ppl | ratio | KL | top-1 |
|---|---|---|---|---|---|---|---|---|---|
| float, 32 experts (teacher) | 16.0 | 8.733 | 1.000 | 0.0000 | 1.0000 | - | - | - | - |
| 4-bit, 32 experts | 4.6536 | 9.737 | 1.115 | 0.1298 | 0.8346 | - | - | - | - |
| 4-bit, 28 experts (pruned, no recovery) | 4.6729 | 11.094 | 1.270 | 0.2672 | 0.7698 | - | - | - | - |
| 28 experts + DWQ 5.0e-6 | 4.6729 | 9.394 | 1.076 | 0.1214 | 0.8398 | 9.393 | 1.076 | 0.1211 | 0.8384 |
| 28 experts + DWQ 5.0e-6 + LoRA on attention | 4.7474 | 9.333 | 1.069 | 0.1146 | 0.8426 | 9.349 | 1.071 | 0.1144 | 0.8432 |

Split: test, 13301 tokens.

| stage | side | seconds | KL on valid before | after | kept |
|---|---|---|---|---|---|
| dwq_lo | Python | 183.99 | 0.2611 | 0.1191 | yes |
| dwq_lo | Rust | 185.97 | 0.2611 | 0.1178 | yes |
| lora | Python | 159.15 | 0.1191 | 0.1111 | yes |
| lora | Rust | 158.76 | 0.1178 | 0.1096 | yes |

## B. 24 experts, seed 124: quality on the held-out split (ratio = perplexity / unpruned float perplexity)

| model | bits/weight | Python: ppl | ratio | KL | top-1 | Rust: ppl | ratio | KL | top-1 |
|---|---|---|---|---|---|---|---|---|---|
| float, 32 experts (teacher) | 16.0 | 10.994 | 1.000 | 0.0000 | 1.0000 | - | - | - | - |
| 4-bit, 32 experts | 4.6536 | 12.429 | 1.131 | 0.1423 | 0.8240 | - | - | - | - |
| 4-bit, 24 experts (pruned, no recovery) | 4.6979 | 17.336 | 1.577 | 0.4709 | 0.6831 | - | - | - | - |
| 24 experts + DWQ 2.0e-5 | 4.6979 | 14.676 | 1.335 | 0.2670 | 0.7552 | 17.336 | 1.577 | 0.4709 | 0.6831 |
| 24 experts + DWQ 2.0e-5, repeated | 4.6979 | 15.832 | 1.440 | 0.3151 | 0.7370 | 14.759 | 1.342 | 0.2661 | 0.7519 |
| 24 experts + DWQ 5.0e-6 | 4.6979 | 12.725 | 1.158 | 0.1897 | 0.7946 | 12.765 | 1.161 | 0.1898 | 0.7928 |

Split: test, 14255 tokens.

| stage | side | seconds | KL on valid before | after | kept |
|---|---|---|---|---|---|
| dwq_hi | Python | 186.58 | 0.4040 | 0.2715 | yes |
| dwq_hi | Rust | 185.1 | 0.4040 | 0.4754 | no (input passed through) |
| dwq_hi2 | Python | 187.12 | 0.4040 | 0.3174 | yes |
| dwq_hi2 | Rust | 181.94 | 0.4040 | 0.2665 | yes |
| dwq_lo | Python | 187.73 | 0.4040 | 0.1779 | yes |
| dwq_lo | Rust | 171.61 | 0.4040 | 0.1792 | yes |

## B. Training loss during DWQ (average since the last report)

| step | DWQ 2.0e-5: Python | Rust | DWQ 2.0e-5 repeated: Python | Rust | DWQ 5.0e-6: Python | Rust |
|---|---|---|---|---|---|---|
| 20 | 0.1909 | 0.1928 | 0.1908 | 0.1931 | 0.1449 | 0.1429 |
| 40 | 0.1517 | 0.1463 | 0.1588 | 0.1469 | 0.1035 | 0.1002 |
| 60 | 0.1457 | 0.1587 | 0.1482 | 0.1462 | 0.0996 | 0.0978 |
| 80 | 0.1243 | 0.1398 | 0.1264 | 0.1250 | 0.0864 | 0.0873 |
| 100 | 0.1247 | 0.1344 | 0.1283 | 0.1267 | 0.0904 | 0.0913 |
| 120 | 0.1257 | 0.1668 | 0.1418 | 0.1233 | 0.0880 | 0.0844 |
