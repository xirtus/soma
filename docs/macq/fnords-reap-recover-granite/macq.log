# Recovery after REAP pruning on Granite 3.1 1B-A400M

Commit 9551135, Sun Dec  6 02:20:23 CST 2026.
Python: mlx 0.32.5 mlx-lm 0.32.2
Rust build: 93s.
Python run (all stages): exit 0 in 750s, peak 2.7 GB.
Rust run (recovery stages and their gates): exit 0 in 506s, peak 0.7 GB.

## Quality on the held-out split (ratio = perplexity / unpruned float perplexity)

| model | bits/weight | Python: ppl | ratio | KL | top-1 | Rust: ppl | ratio | KL | top-1 |
|---|---|---|---|---|---|---|---|---|---|
| float, 32 experts (teacher) | 16.0 | 8.733 | 1.000 | 0.0000 | 1.0000 | - | - | - | - |
| 4-bit, 32 experts | 4.6536 | 9.737 | 1.115 | 0.1298 | 0.8346 | - | - | - | - |
| 4-bit, 32 experts + DWQ | 4.6536 | 8.963 | 1.026 | 0.0624 | 0.8819 | - | - | - | - |
| 4-bit, 24 experts (pruned, no recovery) | 4.6979 | 13.640 | 1.562 | 0.4550 | 0.7079 | - | - | - | - |
| pruned + DWQ, low learning rate | 4.6979 | 10.287 | 1.178 | 0.2071 | 0.7919 | 10.292 | 1.178 | 0.2073 | 0.7917 |
| pruned + DWQ, high learning rate | 4.6979 | 10.070 | 1.153 | 0.1745 | 0.8076 | 10.116 | 1.158 | 0.1792 | 0.8045 |
| pruned + DWQ (high) + LoRA on attention | 4.7832 | 9.974 | 1.142 | 0.1650 | 0.8138 | 10.016 | 1.147 | 0.1684 | 0.8107 |

Split: test, 13301 tokens.

## How much of the pruning loss comes back

Pruning loss = perplexity of the pruned 4-bit model minus the unpruned 4-bit model after DWQ.

| recovery | side | share of the pruning loss recovered |
|---|---|---|
| pruned + DWQ, low learning rate | Python | 72% |
| pruned + DWQ, low learning rate | Rust | 72% |
| pruned + DWQ, high learning rate | Python | 76% |
| pruned + DWQ, high learning rate | Rust | 75% |
| pruned + DWQ (high) + LoRA on attention | Python | 78% |
| pruned + DWQ (high) + LoRA on attention | Rust | 77% |

## Recovery stages

| stage | side | seconds | KL on valid before | after | kept |
|---|---|---|---|---|---|
| dwq_q4 | Python | 177.79 | 0.1259 | 0.0597 | yes |
| dwq_reap | Python | 169.71 | 0.4167 | 0.1914 | yes |
| dwq_reap | Rust | 179.17 | 0.4167 | 0.1912 | yes |
| dwq_reap_hi | Python | 170.96 | 0.4167 | 0.1601 | yes |
| dwq_reap_hi | Rust | 170.05 | 0.4167 | 0.1615 | yes |
| lora_reap | Python | 148.38 | 0.1601 | 0.1510 | yes |
| lora_reap | Rust | 147.0 | 0.1615 | 0.1529 | yes |

Python peak footprint per stage, GB: teacher_dump 4.26, gate_base 4.26, q4 4.26, gate_q4 4.26, dwq_q4 4.26, gate_dwq_q4 4.26, reap_q4 4.26, gate_reap_q4 4.26, dwq_reap 4.26, gate_dwq_reap 4.26, dwq_reap_hi 4.26, gate_dwq_reap_hi 4.26, lora_reap 4.26, gate_lora_reap 4.26.
