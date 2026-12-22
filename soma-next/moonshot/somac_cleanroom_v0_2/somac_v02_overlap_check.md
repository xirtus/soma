# SomaCleanroom v0.2 — full old-bank overlap check (author-run)

**Scope:** all 16 active v0.2 tasks against the ten old Soma task-bank JSON files named by the v0 and v0.1 audits, including all 40 `cl02_fresh_tasks.json` records (including `cl02_fresh_dev_qs_03 / max_hist_rect_area_i64`).

Scanned: **506** records, **391** distinct prompts, **40** cl02 records. Exact prompt matches: **0**; exact entry-symbol matches: **0**; semantic duplicate tasks after source review: **0**.

This is an author-run retrieval + source-review screen, not a model-independent audit; it must be re-audited. Lexical containment is only a retrieval aid and cannot prove semantic novelty.

| task | review | max 5-gram containment | nearest topically adjacent old task(s) |
|---|---|---:|---|
| `scr_floor_mod_i32` | DISTINCT | 0.0000 | `SB-15/base :: sbi_18fc_ceil_div`; `SB-23/base :: sbi_009e_floor_avg` |
| `scr_count_bits_upto` | DISTINCT | 0.0135 | `SX0-09/base :: scc_cbc2_popcount64` |
| `scr_count_primes_leq` | DISTINCT | 0.0000 | `SX1-02/base :: scc_18bc_is_prime_u32`; `SX2-16/base :: scv2_45c0_is_prime_u32` |
| `scr_merge_intervals` | DISTINCT | 0.0000 | `cl02_fresh_sealed_qs_05 :: merge_sorted_i32` |
| `scr_count_subarray_sum` | DISTINCT | 0.0286 | `cl02_fresh_sealed_qs_02 :: sum_subarray_min_i64`; `cl02_fresh_dev_qs_09 :: trapped_water_i64` |
| `scr_matrix_chain_min_ops` | DISTINCT | 0.0000 | none found (matrix-chain identity absent) |
| `scr_zero_matrix` | DISTINCT | 0.0160 | `SX1-21/invariant :: scc_712c_matrix_prefix_sum_i64`; `SX1-23/base :: scc_e90d_rotate90_cw_i32` |
| `scr_min_swaps_perm` | DISTINCT | 0.0125 | `SX0-08/base :: scc_eb63_sort_i32` |
| `scr_max_product_subarray` | DISTINCT | 0.0110 | `cl02_fresh_sealed_qs_02 :: sum_subarray_min_i64`; `cl02_fresh_dev_qs_09 :: trapped_water_i64` |
| `scr_min_path_sum` | DISTINCT | 0.0208 | `SXG-03/base :: ccgf_eb96_grid_path_len`; `SXG-04/base :: ccgf_d27d_path_distance_vertices` |
| `scr_schedule_max_profit` | DISTINCT | 0.0000 | none found (matrix-chain identity absent) |
| `scr_edit_distance` | DISTINCT | 0.0000 | none found (matrix-chain identity absent) |
| `scr_pow_mod_u64` | DISTINCT | 0.0000 | none found (matrix-chain identity absent) |
| `scr_count_inversions` | DISTINCT | 0.0145 | none found (matrix-chain identity absent) |
| `scr_lps_length` | DISTINCT | 0.0412 | `SX0-02/base :: scc_3bda_palindrome_check` |
| `scr_coin_change_min` | DISTINCT | 0.0135 | none found (matrix-chain identity absent) |

**B-01 closure:** `scr_histogram_max_rectangle` is absent from the active 16 and retired in `retired_tasks_from_v01`; its old match `cl02_fresh_dev_qs_03 / max_hist_rect_area_i64` appears in this scan. The replacement `scr_matrix_chain_min_ops` had no exact or retrieved same-identity match. The prompt's previous wrong wording (N-01) is gone with the retired prompt.

**Limits:** 5-word shingle containment is lexical, not semantic proof; author review is `deepseek-flash` same-model source review; only the ten named files were covered; no candidate/model/GPU run and G0 remains STOP.
