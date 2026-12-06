# Recovery after REAP pruning on Granite 3.1 1B-A400M: tuning sweep

Commit a88fe29, Sun Dec  6 06:15:54 CST 2026.
Python: mlx 0.32.5 mlx-lm 0.32.2
Rust build: 101s.
Python run (all stages): exit 0 in 1640s, peak 2.7 GB.
Rust run (recovery stages and their gates): exit 0 in 1365s, peak 0.8 GB.
Scratch left before cleanup: 1.3G.

## Quality on the held-out split (ratio = perplexity / unpruned float perplexity)

| model | bits/weight | Python: ppl | ratio | KL | top-1 | Rust: ppl | ratio | KL | top-1 |
|---|---|---|---|---|---|---|---|---|---|
| float, 32 experts (teacher) | 16.0 | 8.733 | 1.000 | 0.0000 | 1.0000 | - | - | - | - |
| 4-bit, 32 experts | 4.6536 | 9.737 | 1.115 | 0.1298 | 0.8346 | - | - | - | - |
| 4-bit, 32 experts + DWQ 2.0e-5 | 4.6536 | 9.737 | 1.115 | 0.1298 | 0.8346 | - | - | - | - |
| 4-bit, 24 experts (pruned, no recovery) | 4.6979 | 13.640 | 1.562 | 0.4550 | 0.7079 | - | - | - | - |
| 24 experts + DWQ 2.0e-5 | 4.6979 | 11.873 | 1.359 | 0.2667 | 0.7620 | 13.721 | 1.571 | 0.3512 | 0.7325 |
| 24 experts + DWQ 6.0e-5 | 4.6979 | 13.640 | 1.562 | 0.4550 | 0.7079 | 13.640 | 1.562 | 0.4550 | 0.7079 |
| 24 experts + DWQ 2.0e-5, two passes | 4.6979 | 11.713 | 1.341 | 0.2813 | 0.7602 | 13.721 | 1.571 | 0.3512 | 0.7325 |
| 24 experts + two passes + LoRA on attention | 4.7832 | 11.780 | 1.349 | 0.2571 | 0.7686 | 12.296 | 1.408 | 0.2826 | 0.7557 |
| 4-bit, 28 experts (pruned, no recovery) | 4.6729 | 11.094 | 1.270 | 0.2672 | 0.7698 | - | - | - | - |
| 28 experts + DWQ 2.0e-5 | 4.6729 | 10.571 | 1.210 | 0.2118 | 0.7885 | 10.666 | 1.221 | 0.2165 | 0.7825 |
| 28 experts + DWQ 6.0e-5 | 4.6729 | 11.094 | 1.270 | 0.2672 | 0.7698 | 11.094 | 1.270 | 0.2672 | 0.7698 |
| 28 experts + DWQ 2.0e-5, two passes | 4.6729 | 10.571 | 1.210 | 0.2118 | 0.7885 | 10.666 | 1.221 | 0.2165 | 0.7825 |
| 28 experts + two passes + LoRA on attention | 4.7474 | 10.485 | 1.201 | 0.2031 | 0.7941 | 10.513 | 1.204 | 0.2002 | 0.7941 |

Split: test, 13301 tokens.

## How much of the pruning loss comes back

Pruning loss = perplexity of the pruned 4-bit model minus the unpruned 4-bit model after DWQ.

| recovery | side | share of the pruning loss recovered |
|---|---|---|
| 24 experts + DWQ 2.0e-5 | Python | 45% |
| 24 experts + DWQ 2.0e-5 | Rust | -2% |
| 24 experts + DWQ 6.0e-5 | Python | 0% |
| 24 experts + DWQ 6.0e-5 | Rust | -0% |
| 24 experts + DWQ 2.0e-5, two passes | Python | 49% |
| 24 experts + DWQ 2.0e-5, two passes | Rust | -2% |
| 24 experts + two passes + LoRA on attention | Python | 48% |
| 24 experts + two passes + LoRA on attention | Rust | 34% |
| 28 experts + DWQ 2.0e-5 | Python | 39% |
| 28 experts + DWQ 2.0e-5 | Rust | 32% |
| 28 experts + DWQ 6.0e-5 | Python | 0% |
| 28 experts + DWQ 6.0e-5 | Rust | 0% |
| 28 experts + DWQ 2.0e-5, two passes | Python | 39% |
| 28 experts + DWQ 2.0e-5, two passes | Rust | 32% |
| 28 experts + two passes + LoRA on attention | Python | 45% |
| 28 experts + two passes + LoRA on attention | Rust | 43% |

## Recovery stages

| stage | side | seconds | KL on valid before | after | kept |
|---|---|---|---|---|---|
| dwq_q4 | Python | 171.87 | 0.1259 | 0.1729 | no (input passed through) |
| dwq24_a | Python | 169.91 | 0.4167 | 0.2437 | yes |
| dwq24_a | Rust | 169.89 | 0.4167 | 0.2904 | yes |
| dwq24_b | Python | 171.34 | 0.4167 | 1.0823 | no (input passed through) |
| dwq24_b | Rust | 170.43 | 0.4167 | 1.0342 | no (input passed through) |
| dwq24_a2 | Python | 171.54 | 0.2437 | 0.2417 | yes |
| dwq24_a2 | Rust | 170.69 | 0.2904 | 0.3780 | no (input passed through) |
| lora24 | Python | 146.79 | 0.2417 | 0.2228 | yes |
| lora24 | Rust | 145.17 | 0.2904 | 0.2527 | yes |
| dwq28_a | Python | 173.25 | 0.2611 | 0.1951 | yes |
| dwq28_a | Rust | 172.25 | 0.2611 | 0.1984 | yes |
| dwq28_b | Python | 173.37 | 0.2611 | 2.2693 | no (input passed through) |
| dwq28_b | Rust | 173.16 | 0.2611 | 1.0310 | no (input passed through) |
| dwq28_a2 | Python | 173.75 | 0.1951 | 0.2247 | no (input passed through) |
| dwq28_a2 | Rust | 175.91 | 0.1984 | 0.2152 | no (input passed through) |
| lora28 | Python | 147.88 | 0.1951 | 0.1819 | yes |
| lora28 | Rust | 158.15 | 0.1984 | 0.1798 | yes |
