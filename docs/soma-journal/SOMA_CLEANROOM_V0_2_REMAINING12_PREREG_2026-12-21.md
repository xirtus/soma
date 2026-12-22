# SomaCleanroom v0.2 — remaining-12 run pre-registration (after cheap-kill PASS attempt 3)

Attempt 3 (Qwen2.5-Coder-7B-Instruct 4-bit NF4, greedy) passed the 4-task cheap-kill 3/4
(both reviewers anchors 8/8). Under SomaCleanroom v0.2 §3, this permits the remaining 12
tasks in a separate run.

- Same frozen seed v0.2, same candidate/settings (Qwen2.5-Coder-7B-Instruct 4-bit NF4,
  greedy, max_new_tokens 1200, same system message), all 12 prompts at T0, one attempt per
  task, 90-minute single clock, no retry.
- 12 tasks (fixed order): scr_count_bits_upto, scr_count_primes_leq, scr_count_subarray_sum,
  scr_matrix_chain_min_ops, scr_zero_matrix, scr_min_swaps_perm, scr_max_product_subarray,
  scr_min_path_sum, scr_pow_mod_u64, scr_count_inversions, scr_lps_length, scr_coin_change_min.
- Blind review: two fresh reviewers (ck4-reviewer-a/b), new shuffle, same 12? here full 16
  candidate items (screen 4 + remaining 12) or 12 only — protocol: score full run after pass.
  Final score is descriptive until fresh-replication rule §6 is met; no capability claim.
- Model cleanup after generation; then restore keepalive driver.
