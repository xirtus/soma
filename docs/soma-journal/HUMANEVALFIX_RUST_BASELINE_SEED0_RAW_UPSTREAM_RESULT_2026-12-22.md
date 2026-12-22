# HumanEvalFix-Rust seed0 baseline — official upstream assembly: 40/164 (24.4%)

Correction to the earlier 0/164: that score used local `--assembly direct` (no official
post-processing). The official evaluator applies `remove_last_block` to the continuation
then reattaches `prompt_base`; our `score.py --assembly upstream` reproduces that.

- Run: Qwen2.5-Coder-7B-Instruct 4-bit, raw frozen prompt, seed 0, T=.2/top_p=.95,
  max_new_tokens 512; 164 tasks, 5279.2 s.
- Official upstream assembly: **40 passed / 164 = 24.39%**; Wilson 95% CI [18.45%, 31.50%].
  Status: 118 test_failure, 40 passed, 5 compile_error, 1 timeout.
- This is a descriptive baseline calibration (not a Soma arm, not a capability claim).
- Caveats: official test Rust/32 is flaky (its test uses randomized Newton iteration);
  upstream assembly also drops helper functions Rust/137/145. Keep all 164 primary.
- Local direct-assembly diagnostic (0/164) is NOT the official metric; do not cite it as a score.
