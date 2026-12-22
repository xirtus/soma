# SomaCleanroom v0.2 cheap-kill — attempt 3 (Qwen2.5-Coder-7B, 4-bit): **PASS 3/4**

Pre-registered final scaling attempt (attempts 1/2 retained: both 1/4 STOP). Qwen2.5-Coder-7B-Instruct,
bitsandbytes 4-bit NF4 double-quant, greedy, max_new_tokens 1200, same prompts/system as attempts 1–2.
T0 16:15:43Z; generation wall **91.1 s**; model cleaned afterward (empty_cache).

- Both blind reviewers CK3-A and CK3-B: **anchors 8/8**, agree exactly on candidates:
  - scr_floor_mod_i32 **CORRECT**
  - scr_merge_intervals **CORRECT**
  - scr_edit_distance **CORRECT**
  - scr_schedule_max_profit **WRONG** (see reviewer witnesses)
- **3/4 ≥ 3/4 → PASS cheap-kill.** Under protocol, may now proceed to the remaining 12 tasks
  in a separate 90-min single-clock run (one attempt per task, no retry). Its score stays
  descriptive unless the fresh-replication rule is met — no capability claim from this pass.
- Files: attempt3 generation JSON under `.soma-colab-runtime/wave338-recovery/`, blind
  packets/results `/tmp/sk3_cheapkill_{A,B}`, pre-reg `SOMA_CLEANROOM_V0_2_CHEAPKILL_ATTEMPT3_PREREG_2026-12-21.md`.
