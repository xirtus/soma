# SomaCleanroom v0.2 — remaining-12 run (after cheap-kill PASS): **8/16 descriptive**

Candidate Qwen2.5-Coder-7B-Instruct 4-bit NF4, same settings/system as attempt 3. All 12
remaining prompts at T0; generation wall **185.5 s** (90-min clock), model cleaned after.

- Blind reviewers CK4-A and CK4-B: **anchors 8/8 both**, **unanimous** on all 12:
  - CORRECT: scr_count_inversions, scr_min_path_sum, scr_count_subarray_sum,
    scr_max_product_subarray, scr_count_primes_leq (5/12)
  - WRONG: scr_coin_change_min, scr_zero_matrix, scr_min_swaps_perm,
    scr_matrix_chain_min_ops, scr_lps_length, scr_pow_mod_u64, scr_count_bits_upto (7/12)
- **Full 16-task score = 8/16 (50%)** = 3/4 screen + 5/12 remaining. Both reviewers
  unanimous; no adjudicator. Strict C99/sanitizer and run/budget records retained.
- **Descriptive only — no capability claim.** Protocol requires a fresh replication (same
  frozen hashes, fresh candidate sample, newly selected reviewer panel, same pre-registered
  gates, claim rule frozen before replication) before any promotion. Do not reuse this run
  as confirmation.
