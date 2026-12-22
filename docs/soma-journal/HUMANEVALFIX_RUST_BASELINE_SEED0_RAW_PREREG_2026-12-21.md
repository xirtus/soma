# HumanEvalFix-Rust baseline calibration — seed0 RAW completion (separate pre-reg)

Post-outcome correction of wrapper after the chat-template seed0 calibration failed 0/164
(prose + code fences; all 164). This is a NEW calibration variant, not a claim or retry of a
score; it keeps the same frozen dataset/prompt/model/settings.

- Frozen prompt: exact `humanevalfixtests-rust` file (SHA 73a7a95c…) — **NO chat template**:
  tokenize `prompt` exactly and let the model continue from its final `{` (raw completion).
  No system message, no prefix/suffix.
- Qwen/Qwen2.5-Coder-7B-Instruct rev c03e6d…, 4-bit NF4; transformers 5.24.1; torch 2.14.1;
  T4; do_sample=True T=.2, top_p=.95, top_k=0, repetition_penalty=1.0, max_new_tokens=512,
  seed 0 (torch.manual_seed once), one sample per task, 164 tasks.
- Same frozen scorer `--assembly direct --timeout 300`, all 164; no exclusions.
- No Soma arm; descriptive calibration only. Report pass@1, all statuses, hashes.
