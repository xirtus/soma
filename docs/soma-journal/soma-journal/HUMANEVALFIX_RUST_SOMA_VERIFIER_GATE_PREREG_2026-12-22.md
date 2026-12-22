# HumanEvalFix-Rust Soma verifier-gate arm — pre-registration (DRAFT 2, not run)

Operator: this is a harness-policy arm, not an existing Soma craft and not a claim.
Baseline: 3-seed official-assembly Qwen7B 4bit: 40/42/42 → 124/492 = 25.20%.

## Shared initial sample (both arms)
Existing frozen baseline generations for seeds 0,1,2 (164 tasks each). All 164 tasks.
If the official initial score passes, task is CORRECT for both arms and no second sample.

## Second sample for initial failures (both arms; same extra seed)
- Extra seed: torch.manual_seed(10) for every repair/second generation (same for A and B).
- Settings identical: temperature .2, top_p .95, top_k 0, repetition_penalty 1.0,
  max_new_tokens 512; official upstream assembly; score.py --timeout 300.

### Arm A — raw resample control
New raw completion from the original frozen prompt with no feedback, using extra seed 10.
Final correctness = initial CORRECT OR new sample CORRECT (best-of-two).

### Arm B — Soma verifier-gate repair
One repair turn. Prompt = (original frozen prompt) + separator + the initial generation
(draft) + the official scoring feedback for that task: compile stderr (if compile_error)
or the first failing-test report, truncated to at most 4000 characters, then a fixed
instruction: "Fix the code. Return only the corrected code." Extra seed 10; same settings.
Final correctness = initial CORRECT OR repair output CORRECT. Only the repaired answer's
official score counts (no best-of-both beyond the common initial sample).

## Frozen feedback and scoring details to freeze at launch
- Feedback is taken only from the frozen baseline score JSON `error_excerpt` (first 4000
  chars), never from hidden extra tests beyond the official tests already in the prompt.
- Both arms get exactly one second generation per initial failure. No retries, no further
  feedback, no prompt tuning. All 164×3 paired outcomes reported, including timeouts.
- Primary: paired per-task difference (B − A) over 492 task×seed pairs; report per-seed,
  McNemar, paired bootstrap CI. Descriptive only; no capability claim.
- Exact prompt template and seed offsets must be SHA-frozen before the first prompt. No run yet.
