# HumanEvalFix-Rust seed1 baseline — official upstream assembly: 42/164 (25.6%)

Descriptive baseline calibration; **not a Soma arm and not a capability claim**.

- Run: Qwen2.5-Coder-7B-Instruct 4-bit NF4, raw frozen prompt (no chat template), seed 1,
  T=.2 / top_p=.95, max_new_tokens 512, 164 tasks, generation wall 5322.2 s
  (`HEP_BASE_DONE total_elapsed=5322.2`, completed ~01:49Z on 2026-12-22).
- Watchdog downloaded the predictions (`humanevalfix_rust_baseline_seed1_raw_predictions.jsonl`,
  sha256 3953399fe915fb47feeba939c8eab2f0096a16f29e73dbaf75c93525c15d349f; 164 rows) and ran the
  frozen local scorer with the **official upstream `remove_last_block` assembly**:
  `python3 scripts/humanevalfix_pilot/score.py --predictions ... --out ... --assembly upstream
  --timeout 300` (scored 02:14:38Z).
- **Official upstream assembly: 42 passed / 164 = 25.61%**; Wilson 95% CI [19.54%, 32.79%].
  Status: 117 test_failure, 42 passed, 4 compile_error, 1 timeout.
- Score JSON: `HUMANEVALFIX_RUST_BASELINE_SEED1_RAW_UPSTREAM_SCORE_2026-12-22.json`
  (sha256 434e214f29fe36c004c604abe968bfe14d1b30aad8389e6970edac6f58e5d90d).
- Prior seed0 raw upstream: 40/164 = 24.39%, Wilson [18.45%, 31.50%]. Same frozen prompts/tests/
  scorer/model/settings; seeds differ. Both are descriptive baselines only.
- Caveats: official test Rust/32 is flaky (randomized Newton iteration); upstream assembly drops
  helper functions Rust/137/145. Keep all 164 primary; no exclusions, no retries, no rescoring
  on other assembly.
