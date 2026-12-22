# HumanEvalFix-Rust baseline — seed0 chat-template calibration FAILURE (0/164, all compile_error)

Run: Qwen2.5-Coder-7B-Instruct 4-bit, wrapper = Qwen chat template (single user message =
frozen prompt), seed 0, T=.2/top_p=.95, max_new_tokens 512. 164 generated (5241.5 s).
Scored with frozen scorer: **0/164 passes, 164 compile_error**.
Cause: all 164 generations start with prose ("The bug in ..."), all 164 contain ``` fences,
83 hit the 512-token cap. The frozen prompt is a raw code continuation ending inside the
function signature; the chat template elicits an explanation+code-block instead of a continuation.
This is a prompt-wrapper calibration failure, not evidence about model capability.

Files: predictions `.soma-colab-runtime/wave338-recovery/humanevalfix_rust_baseline_seed0_predictions.jsonl`;
score `docs/soma-journal/HUMANEVALFIX_RUST_BASELINE_SEED0_SCORE_2026-12-21.json`.
**Next (separate pre-reg): raw-completion wrapper, same frozen prompt/model/settings.**
