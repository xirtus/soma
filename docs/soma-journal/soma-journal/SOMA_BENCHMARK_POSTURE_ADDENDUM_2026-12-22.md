# Benchmark posture addendum — HumanEvalFix-Rust baseline now exists (2026-12-22)

Updates `SOMA_BENCHMARK_POSTURE_2026-12-21.md` (no claim was open there and none is now).

**New public baseline:** HumanEvalFix-Rust (bigcode/humanevalpack rust, 164 tasks, pinned rev
9a41762f…). Qwen2.5-Coder-7B-Instruct 4-bit, frozen prompt, raw completion, T=.2/top_p=.95,
max_new_tokens 512, seeds 0/1/2. Scored with official upstream assembly:
**40/164, 42/164, 42/164 → pooled 124/492 = 25.20%**; Wilson 95% CI [21.57%, 29.22%].
Per-task: 31 tasks pass all 3 seeds; 50 ever pass; 114 never. 349 test_failure, 16
compile_error, 3 timeout.

**Still not a 1:1 Soma comparison:** no Soma arm is defined. A contrast requires one frozen
Soma toggle + same checkpoint/prompt/seed budget (or budget-matched pipeline) and pre-reg.
Baseline caveats: official Rust/32 test flaky; upstream remove_last_block drops helper
functions Rust/137,145; single small 7B 4-bit model, one host. Report
`HUMANEVALFIX_RUST_BASELINE_3SEED_RESULT_2026-12-22.md`.
