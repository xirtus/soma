# HumanEvalFix-Rust baseline calibration — seed 1 (separate pre-reg)

Second seed of the draft 3-seed baseline plan (seed 0 raw official-assembly baseline =
40/164). Same frozen prompts/tests/scorer/model/settings as seed0 raw:
- Qwen2.5-Coder-7B-Instruct 4-bit, revision c03e6d…, 164 frozen prompts (SHA 73a7a95c…),
  no chat template (raw completion), do_sample=True T=.2 top_p=.95 top_k=0, repetition_penalty=1.0,
  max_new_tokens=512, seed 1 via torch.manual_seed(1), one sample per task.
- score.py --assembly upstream (official remove_last_block) --timeout 300, all 164.
- No Soma arm; descriptive baseline only. Report all statuses + Wilson CI.
