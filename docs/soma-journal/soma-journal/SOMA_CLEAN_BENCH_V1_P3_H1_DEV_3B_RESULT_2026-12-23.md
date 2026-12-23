# Clean Bench v1 — P3 H1 preflight, dev-only (Qwen2.5-Coder-3B-Instruct)

**Status: exploratory dev validation, completed 2026-12-23 01:56Z. NOT a capability claim.**

- This is not the held-out H1 arm and cannot trigger the KEEP/KILL gate.
- Model: `Qwen/Qwen2.5-Coder-3B-Instruct@488639f1ff808d1d3d0ba301aef8c11461451ec5`, fp16, T4.
- Dev suite: 32 tasks, `blake3:62572767d1846fb93ef6de824fef34f03f1b3cd49fad68f1980b76115a9435be`.
- Greedy, temp 0, seed 0, max_tokens 2048, timeout 300, sandbox none, Rust 1.75.0.
- The H1 serving wrapper prepends the protocol's exact H1 preamble to the user message only.

| arm | dev greedy passes |
|---|---:|
| existing greedy baseline | 11/32 |
| H1 preamble | 10/32 |

H1-only task: `cb1-dev-26-palindrome`; baseline-only tasks: `cb1-dev-14-roman`,
`cb1-dev-24-max-subarray`. Net −1. The dev has no confirmatory power; the H1 gate remains defined
on the held-out split and no KEEP/KILL is issued.

Artifacts: `SOMA_CLEAN_BENCH_V1_P3_H1_DEV_3B_REPORT_2026-12-23.json` and
`SOMA_CLEAN_BENCH_V1_P3_H1_DEV_3B_2026-12-23.tar.gz` (report, 32 transcripts, healthz, logs).
