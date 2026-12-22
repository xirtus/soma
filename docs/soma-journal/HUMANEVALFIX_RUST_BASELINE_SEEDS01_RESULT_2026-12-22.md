# HumanEvalFix-Rust baseline — seed0 40/164 + seed1 42/164 (official assembly)

Same frozen prompts/scorer/Qwen7B 4bit/T=.2/top_p=.95/max_new_tokens 512, raw completion.
- seed0: 40 passed/164 = 24.39%, Wilson 95% CI [18.45%, 31.50%]; statuses 118 test_fail,
  5 compile_error, 1 timeout.
- seed1: 42 passed/164 = 25.61%; statuses 117 test_fail, 4 compile_error, 1 timeout.
- 2-seed mean pass@1 = 25.0% (82/328 pooled); descriptive baseline calibration only.
No Soma arm, no capability claim. Caveats: Rust/32 flaky official test; upstream assembly
drops helper functions for Rust/137/145. Files: ..._SEED0_RAW_UPSTREAM_SCORE...json and
..._SEED1_RAW_UPSTREAM_SCORE...json; predictions in .soma-colab-runtime/wave338-recovery/.
