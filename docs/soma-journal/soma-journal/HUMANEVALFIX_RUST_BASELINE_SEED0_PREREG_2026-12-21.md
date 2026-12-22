# HumanEvalFix-Rust baseline calibration — seed 0 pre-registration (frozen 2026-12-21)

FIRST SLICE of the draft's 3-seed baseline plan. NO Soma arm, NO treatment effect, NO claim.
Baseline-only descriptive calibration of the frozen prompt/scorer.

- Dataset: bigcode/humanevalpack rust config, rev 9a41762f73a8cb23bb5811b73d5aab164efcf378,
  frozen prompt file SHA 73a7a95cc82f576944721a8c20fcd5b946e5a8577818b696aeb2f2ebde0e35d7.
- Model: Qwen/Qwen2.5-Coder-7B-Instruct, revision c03e6d358207e414f1eca0bb1891e29f1db0e242
  (same tokenizer); 4-bit NF4, bitsandbytes 0.51.0, compute float16; transformers 5.24.1;
  torch 2.14.1+cu130; Colab T4 15GB.
- Prompt wrapper: single user message = frozen prompt, then
  tokenizer.apply_chat_template(..., add_generation_prompt=True, tokenize=False); NO system
  message, no other prefix/suffix. 164 tasks; no exclusions.
- Decoding (fixed): do_sample=True, temperature=0.2, top_p=0.95, top_k=0, repetition_penalty=1.0,
  max_new_tokens=512, stop at EOS; seed 0 via torch.manual_seed; one sample per task.
- Scoring: scripts/humanevalfix_pilot/score.py --assembly direct --timeout 300; all 164.
  Official Rust/32 flaky-test caveat retained; secondary 163-task sensitivity descriptive.
- Output: predictions JSONL of {task_id, generation} (raw continuation, no cleanup) +
  {task_id, seed, prompt_sha256, gen_seconds, tokens}; results JSON. Report every status.
- GO condition: completion of 164 scored rows + hashes; no numerical threshold; descriptive only.
  A Soma contrast still requires a separate pre-generation amendment with a named component.
