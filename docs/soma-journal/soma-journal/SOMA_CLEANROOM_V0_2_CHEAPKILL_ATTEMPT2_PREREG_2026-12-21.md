# SomaCleanroom v0.2 cheap-kill — attempt 2 pre-registration

Attempt 1 (Qwen2.5-Coder-1.5B, greedy, 1200 tokens) is retained: **1/4 CORRECT → STOP**
(floor correct; merge/schedule/edit strict-C99 compile failures; reviewers + anchors 8/8).
This is a separately registered attempt; it does not discard attempt 1.

- Same frozen SomaCleanroom v0.2 seed/protocol (no edits). Same fixed screen order and 20-min
  single clock, one attempt per task, threshold ≥3/4, same anchors (8: 4 refs +4 mutants).
- Candidate (G1): Qwen2.5-Coder-3B-Instruct (HF; not author deepseek-flash); cached on T4.
- Settings: greedy do_sample=False; max_new_tokens=1200; same public prompts+minimal system
  message as attempt 1; 4 prompts at T0; generation uses only prompt+signature.
- Reviewers pre-registered: ck2-reviewer-a, ck2-reviewer-b (new blind reviewers; same 12-item
  packet construction, new shuffle/opaque IDs; adjudicator only if disagreement/uncertain).
- PASS (≥3/4 CORRECT) permits the separate remaining-12 90-min run (not this round), no claim.
  Fail again → STOP; no remaining-12, no capability claim.
- G4a: Qwen 3B has not seen the SomaCleanroom seed/prompts (no prior use).
