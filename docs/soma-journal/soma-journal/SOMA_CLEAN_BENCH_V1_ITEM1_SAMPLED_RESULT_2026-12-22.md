# Soma Clean Bench v1 — Item 1: sampled pass (Qwen3-1.7B fp16, T=0.8, seeds 1–4)

- Dev suite hash blake3:62572767d1846fb93ef6de824fef34f03f1b3cd49fad68f1980b76115a9435be; 32 tasks; Qwen/Qwen3-1.7B rev 70d244cc… fp16, thinking off, T=0.8, seeds 1–4, max_tokens 2048, samples1, timeout300, sandbox none. Exploratory; no claim.
- Per-seed passes: seed1 3/32 (9.375%), seed2 8/32 (25.0%), seed3 3/32 (9.375%), seed4 4/32 (12.5%). Total 18/128=14.0625%.
- Per-task passes/4 distribution: 0×24, 1×3, 2×2, 3×1, 4×2; union 8/32 passed at least once.

| task | passes /4 | seeds |
|---|---:|---|
| cb1-dev-01-digit-sum | 0 | — |
| cb1-dev-02-rle | 4 | 1,2,3,4 |
| cb1-dev-03-second-largest | 0 | — |
| cb1-dev-04-balanced | 2 | 2,4 |
| cb1-dev-05-rotate | 4 | 1,2,3,4 |
| cb1-dev-06-floor-mean | 0 | — |
| cb1-dev-07-caesar | 0 | — |
| cb1-dev-09-parse-kv | 0 | — |
| cb1-dev-10-gcd-all | 1 | 2 |
| cb1-dev-11-first-index | 0 | — |
| cb1-dev-12-top-word | 0 | — |
| cb1-dev-13-sum-fits | 0 | — |
| cb1-dev-14-roman | 0 | — |
| cb1-dev-15-transpose | 2 | 1,2 |
| cb1-dev-17-spiral | 0 | — |
| cb1-dev-19-hamming | 0 | — |
| cb1-dev-20-ipv4 | 0 | — |
| cb1-dev-21-base64 | 0 | — |
| cb1-dev-22-adler32 | 0 | — |
| cb1-dev-23-snake | 0 | — |
| cb1-dev-24-max-subarray | 1 | 2 |
| cb1-dev-25-dedup-first | 3 | 2,3,4 |
| cb1-dev-26-palindrome | 1 | 2 |
| cb1-dev-27-collatz | 0 | — |
| cb1-dev-28-pascal | 0 | — |
| cb1-dev-29-days-in-month | 0 | — |
| cb1-dev-30-reverse-bits | 0 | — |
| cb1-dev-31-ranges | 0 | — |
| cb1-dev-32-window-max | 0 | — |
| cb1-dev-33-cancel-pairs | 0 | — |
| cb1-dev-34-glob | 0 | — |
| cb1-dev-35-group-bits | 0 | — |

Reports: docs/soma-journal/SOMA_CLEAN_BENCH_V1_ITEM1_SAMPLED_SEED{1..4}_REPORT_2026-12-22.json; combined tarball (report JSONs + transcripts): docs/soma-journal/SOMA_CLEAN_BENCH_V1_ITEM1_SAMPLED_SEEDS1-4_2026-12-22.tar.gz.
