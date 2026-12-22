# Soma verifier-gate G3 freeze — exact repair prompt and extra-seed rule (2026-12-22)

Freezes the previously approved harness-policy arm (not a Soma craft; not a claim).
Baseline: 3-seed Qwen7B 4bit official-assembly 40/42/42 = 124/492 (25.20%).
Initial failures needing a second sample: seed0 124, seed1 122, seed2 122 (368 pairs).
Initial passes: both arms CORRECT, no second generation.

## Arm A (control)
Fresh raw completion from the original frozen prompt; no feedback.
Extra seed: call torch.manual_seed(10) and torch.cuda.manual_seed_all(10) immediately
before EACH second generation (same for A and B, every task and seed). Settings unchanged
(T=.2, top_p=.95, top_k=0, repetition_penalty=1.0, max_new_tokens=512).

## Arm B (Soma verifier-gate repair)
Send exactly this repair prompt (no chat template; raw completion), with feedback = the
baseline score's error_excerpt truncated to the first 4000 chars:
---8<---BEGIN TEMPLATE (sha256 a8d97dd39291b0e47b8db6fe9782c606b03c49479fd35f5e2006196dfd1e4b3a)---8<---
{prompt}

--- Previous attempt ---
{generation}

--- Official feedback ---
{feedback}

Fix the code. Return only the corrected code for the original task, continuing exactly from the end of the original prompt below.

{prompt}
---8<---END TEMPLATE---8<---
Then treat the model's new continuation exactly as a candidate generation for the original
prompt (score.py official upstream assembly). Initial CORRECT stays CORRECT for both arms.

Final correctness: initial pass OR (A's resample passes) for A; initial pass OR (B's repair
passes) for B. One second sample max per initial failure per arm. All 164x3 paired outcomes
reported; timeouts included; no retry/no tuning. Primary: per-task/seed paired difference
(B−A), McNemar, paired bootstrap CI. Descriptive only; no capability claim.
