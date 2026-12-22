# HumanEvalFix-Rust baseline calibration — 3 seeds complete (official upstream assembly)

Qwen2.5-Coder-7B-Instruct 4-bit, frozen 164 prompts, raw completion (no chat template),
do_sample=True T=.2 top_p=.95 top_k=0, max_new_tokens=512, seeds 0/1/2, one sample/task.
All scored with official upstream assembly (remove_last_block) using frozen scorer.

| seed | passed | pass@1 | test_failure | compile_error | timeout |
|---|---:|---:|---:|---:|---:|
| 0 | 40/164 | 24.39% | 118 | 5 | 1 |
| 1 | 42/164 | 25.61% | 117 | 4 | 1 |
| 2 | 42/164 | 25.61% | 114 | 7 | 1 |
| **pooled** | **124/492** | **25.20%** | 349 | 16 | 3 |

- Per-seed Wilson 95% CI: seed0 [18.45%,31.50%]; seed1/2 [19.54%,32.79%].
- This is a descriptive **baseline only** (no Soma arm). No capability claim.
- Caveats: official Rust/32 test is flaky; official upstream assembly drops helper funcs for
  Rust/137/145 (see freeze diagnostics). All 164 primary tasks retained.
- Files: `HUMANEVALFIX_RUST_BASELINE_SEED{0,1,2}_RAW_UPSTREAM_SCORE_2026-12-22.json`;
  predictions in `.soma-colab-runtime/wave338-recovery/`.
