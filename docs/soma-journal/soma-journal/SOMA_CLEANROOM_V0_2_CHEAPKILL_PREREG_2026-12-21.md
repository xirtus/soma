# SomaCleanroom v0.2 cheap-kill — pre-registration (2026-12-21)

Operator reopening basis: goal-round instruction 21 repeats the continue-experiment objective
after the readiness packet; recorded as the operator's decision to reopen the closed capability
programme for this one pre-registered screen. (G0 old close-out STOP remains in the ledger; this
is an explicit operator reopening, not a claim that the old ledger produced a positive claim.)

- Seed: SomaCleanroom v0.2 frozen (task SHA 2d034a7b…; audit PASS_WITH_CAVEATS). **No edits.**
- Candidate (G1): Qwen2.5-Coder-1.5B-Instruct (provider HF model id; not author deepseek-flash).
- Screen (fixed order): scr_floor_mod_i32, scr_merge_intervals, scr_schedule_max_profit,
  scr_edit_distance. Only public prompt + signature + minimal system message delivered.
- Settings (G3): greedy do_sample=False; max_new_tokens=1200; one response per task; no retry;
  all 4 prompts delivered at T0; 20-minute monotonic wall clock for the whole screen.
- Threshold: continue only if **at least 3 of 4** are final `CORRECT` (strict C99+UBSan,
  no counterexample over the stated domain). Incomplete/timeout = not correct.
- G2: reviewers `ck-reviewer-a`, `ck-reviewer-b`, adjudicator `ck-adjudicator`; anchors:
  original 8 (4 positive reference bodies, 4 one-line near-reference mutants) per protocol.
  Each reviewer must classify anchors 8/8 before candidate verdicts count.
- G4a/b: candidate has not seen the seed; prompts only; references/tests stay operator-side.
- If <3/4 correct: STOP; only report cheap-kill not passed; no capability claim. If pass: may
  proceed to remaining 12 with a separate 90-min run; no claim without fresh replication.
