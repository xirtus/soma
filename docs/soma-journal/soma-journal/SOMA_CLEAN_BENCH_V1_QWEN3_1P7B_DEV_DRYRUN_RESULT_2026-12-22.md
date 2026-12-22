# Qwen3-1.7B x Soma Clean Bench v1 dev diagnostic — 4/32 (sandbox-none; protocol-invalid)

After T4 unshare-EPERM blocked the pre-registered `--sandbox linux` dry run, ran the recorded
fallback addendum: same Qwen/Qwen3-1.7B rev 70d244cc NF4 4-bit, temp 0, seed 0, max_tokens 2048,
samples 1, 32 dev tasks, **--sandbox none**. Server healthy; runner completed.

- **4/32 = 12.5% pass** (passed: cb1-dev-02-rle, -11-first-index, -15-transpose, -26-palindrome).
- Failures: **19 compile_error, 9 test_failed**.
- The runner's `check_dev_report.py` **REJECTS** the report because sandbox is `none`/network=true
  (required unshare+landlock). So **not a valid pre-registered dev dry run**; it is an informal,
  reduced-confine diagnostic only. Do not use as capability/benchmark claim; no hidden split.
- Pre-registered linux-sandbox dry run remains blocked; result file
  `SOMA_CLEAN_BENCH_V1_QWEN3_1P7B_DEV_DRYRUN_REPORT_2026-12-22.json`.
- T4 kernel restarted after server; keepalive89 restored.

## Transcript spot-check (failure cause)

cb1-dev-01-digit-sum: model reply is a valid fenced Rust implementation; compile log shows
`u64 % u32` / `/= u32` type errors and returning u64 for u32 — a real model error, not a harness
parsing problem. So the 4/32 dev diagnostic is mostly Qwen3-1.7B NF4 code-quality failure
(19 compile_error, 9 test_failed). Still protocol-invalid because sandbox=none; no claim.

Compile-error clustering (19): E0308 mismatched types ×8; E0425 unresolved name ×3;
E0412 unknown type ×2; E0433 path/module ×2; E0384 immutable assignment ×1; E0609 field ×1;
E0277 trait bound ×1; other ×1. Test_failed: 9 (balanced, collatz, caesar, sum-fits, adler32,
second-largest, next-perm, hamming, rotate).
