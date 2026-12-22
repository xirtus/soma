# HumanEvalFix-Rust baseline calibration — seed 2 (separate pre-reg)

Third seed of the draft 3-seed baseline: same frozen prompts/tests/scorer/model/settings.
- Qwen2.5-Coder-7B-Instruct 4-bit rev c03e6d…; 164 frozen prompts (SHA 73a7a95c…);
  raw completion, no chat template; T=.2 top_p=.95 top_k=0; max_new_tokens=512;
  seed 2 (torch.manual_seed(2)); one sample/task.
- score.py --assembly upstream --timeout 300 all 164. No Soma arm; descriptive only.
