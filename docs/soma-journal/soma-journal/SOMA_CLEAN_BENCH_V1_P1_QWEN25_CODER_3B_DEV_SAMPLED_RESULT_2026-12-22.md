# Soma Clean Bench v1 — P1 dev calibration for Qwen2.5-Coder-3B-Instruct

**Status:** dev-only calibration, completed 2026-12-22. **Not a capability claim.**

- Protocol: `clean-bench/v1` at `15d6abd` (Amendment 2 selected the 3B spine; held-out not touched).
- Model: `Qwen/Qwen2.5-Coder-3B-Instruct`, revision
  `488639f1ff808d1d3d0ba301aef8c11461451ec5`, fp16 on Tesla T4.
- Dev suite: 32 tasks, `blake3:62572767d1846fb93ef6de824fef34f03f1b3cd49fad68f1980b76115a9435be`.
- Settings: temperature 0.8, seeds 1–4, `<thinking>` off, max_tokens 2048, samples 1, jobs 1,
  request-timeout 300, `--sandbox none`, same prompt/parser/verifier as the greedy spine scan.
- Window: 22:45:22Z → 23:01:39Z (16m17s) on `soma-t4-lead`.

| pass | passed | failures |
|---|---:|---|
| greedy (existing spine scan) | 11/32 (34.4%) | — |
| seed 1 | 9/32 (28.1%) | compile_error 14, test_failed 9 |
| seed 2 | 4/32 (12.5%) | compile_error 16, test_failed 11, apply_failed 1 |
| seed 3 | 10/32 (31.2%) | compile_error 12, test_failed 10 |
| seed 4 | 8/32 (25.0%) | compile_error 13, test_failed 11 |

The four sampled passes total 31/128 (24.2%). Together with the greedy pass they provide the
160 dev answers to fit the M-S2 Disagreement Organ threshold on dev only. Distinct dev tasks
passed by at least one of the four sampled passes: 15/32; union of all five passes: 16/32.
These are exploratory dev numbers and are not comparable to a held-out capability score.

Reports: `SOMA_CLEAN_BENCH_V1_P1_QWEN25_CODER_3B_SEED{1..4}_REPORT_2026-12-22.json`.
Bundle (reports + 32 raw transcripts per seed + server log + command): 
`SOMA_CLEAN_BENCH_V1_P1_3B_DEV_SAMPLED_2026-12-22.tar.gz` (sha256
`7aaa305429b346afec4ad2b6f0f01b190b831dd28a1b64b2cb3ce8d09b8ed903`).

Runner: `scripts/qwen3_cleanbench/run_p1_dev_sampled_3b.sh`.
