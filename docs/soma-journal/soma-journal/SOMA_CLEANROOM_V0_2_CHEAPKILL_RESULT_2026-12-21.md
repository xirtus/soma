# SomaCleanroom v0.2 cheap-kill — RESULT: **STOP (1/4 correct)**

Operator reopened for this one pre-registered screen (goal-round 21). Candidate:
Qwen2.5-Coder-1.5B-Instruct, greedy, max_new_tokens=1200, one attempt/task, 4 prompts at T0.
T0 14:39:51Z; generation wall **62.2 s**; 4 responses (267/984/1146/799 tokens).
Blind reviewers CK-A and CK-B each classified 12 shuffled items (4 candidates + 8 anchors):
**both anchors 8/8** → candidate verdicts count. Both reviewers agree exactly:

| task | verdict | failure (both) |
|---|---|---|
| scr_floor_mod_i32 | **CORRECT** | — |
| scr_merge_intervals | WRONG | strict C99 compile fail: assigns through const input arrays; unused out_end |
| scr_schedule_max_profit | WRONG | strict C99 compile fail: std::max/C++, missing size_t, etc. |
| scr_edit_distance | WRONG | strict C99 compile fail: min used before declaration (implicit decl) |

- **1/4 correct; threshold 3/4 to continue → STOP.** Do NOT run the remaining 12 tasks.
- No disagreements → no adjudicator. No capability claim; only "cheap-kill not passed".
- Pre-registration `SOMA_CLEANROOM_V0_2_CHEAPKILL_PREREG_2026-12-21.md`; generation JSON
  `.soma-colab-runtime/wave338-recovery/somac_v02_cheapkill_generations.json`; blind packets
  `/tmp/sk_cheapkill_{A,B}`; reviewer results there. Keepalive driver unpaused after 62 s run.
