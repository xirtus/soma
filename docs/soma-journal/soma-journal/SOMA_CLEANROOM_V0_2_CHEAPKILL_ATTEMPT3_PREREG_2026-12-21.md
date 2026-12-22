# SomaCleanroom v0.2 cheap-kill — attempt 3 (final scaling test) pre-registration

Attempt 1 (Qwen2.5-Coder-1.5B): 1/4 CORRECT → STOP, retained.
Attempt 2 (Qwen2.5-Coder-3B): 1/4 CORRECT → STOP, retained.
Strategist recommendation: one final scaling test, same frozen seed and screen; no prompt change.
If <3/4 → close this line (no re-prompt, no further candidate on this screen).

- Same frozen SomaCleanroom v0.2 seed/protocol; same 4 tasks/order, same 20-min clock,
  threshold ≥3/4, same anchors (8: 4 refs + 4 mutants) and same blind-review structure.
- Candidate (G1): **Qwen/Qwen2.5-Coder-7B-Instruct**, 4-bit NF4 (bitsandbytes), greedy
  do_sample=False, max_new_tokens=1200, same system message and public prompts as attempts 1–2.
- Four prompts at T0; 1 attempt per task; strict C99+UBSan correctness verdict by blind
  reviewers CK3-A and CK3-B; new shuffle/opaque IDs; adjudicator only if disagreement.
- Before load: record bitsandbytes/transformers versions and quantization mode; after the run
  clear model references + torch.cuda.empty_cache (avoid OOM leak seen after 3B attempt).
- PASS ≥3/4 only permits the separate remaining-12 90-min run; no capability claim here.
  <3/4 → close the line.
