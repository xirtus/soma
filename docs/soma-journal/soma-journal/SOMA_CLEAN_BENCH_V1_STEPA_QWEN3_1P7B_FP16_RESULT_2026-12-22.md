# Soma Clean Bench v1 — Step A calibration (Qwen3-1.7B fp16, Amendment 1)

- Run: 2026-12-22 12:03:53Z → 12:12:32Z (8m39s), T4, Qwen/Qwen3-1.7B rev 70d244cc…, fp16, enable_thinking=False, greedy temp 0 seed 0, max_tokens 2048, samples 1, request-timeout 300, `--sandbox none` (Amendment 1).
- Suite: evals/tasks/clean-v1-dev at 149190e; hash blake3:62572767d1846fb93ef6de824fef34f03f1b3cd49fad68f1980b76115a9435be; 32 tasks.
- **7/32 = 21.875%** → below the pre-registered 30–70% band (10–22/32) → **STOP**. No held-out step B. No claim.
- Failures: 9 compile_error, 15 test_failed, 1 timeout. Passes: cb1-dev-02-rle, cb1-dev-04-balanced, cb1-dev-05-rotate, cb1-dev-10-gcd-all, cb1-dev-15-transpose, cb1-dev-24-max-subarray, cb1-dev-25-dedup-first.
- Weight SHA-256: model-00001-of-00002.safetensors 169ad53ec313c3a34b06c0809216e4fc072cce444a5d4ff2b59690d064130ed5; model-00002-of-00002.safetensors 912becff8d60672aa8628ef08c05898d9adf17c2ad4ae3caf99b065622fdeff9. rustc 1.75.0, cargo 1.75.0.
- Transcripts tarball and report in docs/soma-journal/. Must retest/suite v1.1 per protocol; held-out untouched.

| task | outcome | seconds |
|---|---|---:|
| cb1-dev-01-digit-sum | compile_error | 4.16 |
| cb1-dev-02-rle | PASS | 2.60 |
| cb1-dev-03-second-largest | test_failed | 1.04 |
| cb1-dev-04-balanced | PASS | 1.19 |
| cb1-dev-05-rotate | PASS | 0.92 |
| cb1-dev-06-floor-mean | test_failed | 0.89 |
| cb1-dev-07-caesar | test_failed | 0.98 |
| cb1-dev-09-parse-kv | test_failed | 1.08 |
| cb1-dev-10-gcd-all | PASS | 0.90 |
| cb1-dev-11-first-index | compile_error | 0.23 |
| cb1-dev-12-top-word | compile_error | 0.19 |
| cb1-dev-13-sum-fits | test_failed | 0.87 |
| cb1-dev-14-roman | compile_error | 0.16 |
| cb1-dev-15-transpose | PASS | 1.30 |
| cb1-dev-17-spiral | test_failed | 108.70 |
| cb1-dev-19-hamming | test_failed | 2.60 |
| cb1-dev-20-ipv4 | test_failed | 1.86 |
| cb1-dev-21-base64 | test_failed | 0.95 |
| cb1-dev-22-adler32 | compile_error | 0.21 |
| cb1-dev-23-snake | test_failed | 0.92 |
| cb1-dev-24-max-subarray | PASS | 1.01 |
| cb1-dev-25-dedup-first | PASS | 1.18 |
| cb1-dev-26-palindrome | compile_error | 0.17 |
| cb1-dev-27-collatz | test_failed | 1.37 |
| cb1-dev-28-pascal | compile_error | 0.17 |
| cb1-dev-29-days-in-month | compile_error | 0.37 |
| cb1-dev-30-reverse-bits | test_failed | 0.86 |
| cb1-dev-31-ranges | test_failed | 1.09 |
| cb1-dev-32-window-max | test_failed | 1.04 |
| cb1-dev-33-cancel-pairs | timeout | 120.09 |
| cb1-dev-34-glob | compile_error | 0.18 |
| cb1-dev-35-group-bits | test_failed | 0.95 |

## Failure breakdown (transcripts)
- 9 compile errors: E0308 mismatched types ×4, E0277 trait bound ×2, E0283 ×1, E0282 ×1, other ×1.
- 15 test_failed, 1 timeout. 7 passes: rle, balanced, rotate, gcd-all, transpose, max-subarray, dedup-first.
- Compare: previous NF4 4/32 used the pre-swap suite and invalid weights → not comparable.
