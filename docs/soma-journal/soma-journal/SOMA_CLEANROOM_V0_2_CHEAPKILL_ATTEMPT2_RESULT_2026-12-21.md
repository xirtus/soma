# SomaCleanroom v0.2 cheap-kill — attempt 2 (Qwen2.5-Coder-3B): **STOP (1/4)**

Separately pre-registered attempt 2, retained attempt 1 (1.5B, 1/4 STOP). Same frozen seed,
same 4-screen, 20-min clock, greedy, max_new_tokens 1200. Candidate Qwen2.5-Coder-3B-Instruct.
T0 15:02:53Z; generation wall **83.4 s**; responses 795/965/1345/1195 chars.
Blind reviewers CK2-A and CK2-B: **both anchors 8/8**, both agree exactly on candidates:

| task | verdict | both reviewers see |
|---|---|---|
| scr_floor_mod_i32 | **CORRECT** | — |
| scr_merge_intervals | WRONG | compile fail + semantic errors (sort/merge endpoint) |
| scr_schedule_max_profit | WRONG | compile fail (Job tag/compare/fmax) + endpoint `<` bug |
| scr_edit_distance | WRONG | compile fail (fmin missing) + substitution cost inverted |

**1/4 CORRECT < 3/4 → STOP.** No adjudicator needed (unanimous); remaining 12 tasks not run;
no capability claim. Attempt 1 retained. No truncation (all fences closed). T4 driver had
stalled on the paused keepalive24 exec and auto-resumes when its timeout returns.
