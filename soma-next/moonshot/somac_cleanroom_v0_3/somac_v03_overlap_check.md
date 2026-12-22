# SomaCleanroom v0.3 — full overlap check vs prior task banks (author-run)

**Scope:** all 16 active `sc3_` tasks against the ten old Soma task-bank JSON files (`506` records, `391` distinct prompts, `40` cl02 records) and the three prior clean-room task banks (v0, v0.1, v0.2; `48` records, `24` distinct prompts). Total **554 records / 415 distinct prompts**.

**Result:** exact prompt matches **0**; exact entry-symbol matches **0**; author-review semantic duplicates **0/16**; prior clean-room task IDs reused **0**. Maximum prompt 5-gram containment **0.1370**; maximum code 5-gram containment **0.1360**.

This is an author-run lexical retrieval + source review, not a model-independent audit; it must be re-audited. Lexical containment is only a retrieval aid and cannot prove semantic novelty.

| task | review | max 5-gram containment | nearest topically adjacent prior task(s) |
|---|---|---:|---|
| `sc3_mex_positive_i64` | DISTINCT | 0.0941 | `scc_c679_count_threshold_i32`; `sbz_e273_distinct_sorted_i32` |
| `sc3_max_chunks_sorted_i32` | DISTINCT | 0.0707 | `cl02_fresh_sealed_qs_05 :: merge_sorted_i32`; `SX0-08/base :: scc_eb63_sort_i32`; `sbz_79a3_prefix_nondec_i32` |
| `sc3_lis_strict_len_i32` | DISTINCT | 0.1370 | `sbz_cf8b_longest_equal_run_u8`; `sbz_79a3_prefix_nondec_i32`; `scc_3bda_palindrome_check` |
| `sc3_product_except_self_i64` | DISTINCT | 0.0476 | `cl02_fresh_dev_vec_01 :: vec_dot_i64`; `scc_9394_sum_sq_i32`; `scc_0f3e_matvec_i32` |
| `sc3_count_triangles_u8` | DISTINCT | 0.0978 | `ccgf_f240_largest_component_size`; `ccgf_3897_count_directed_edges`; `scc_3c8d_has_cycle_directed` |
| `sc3_utf8_validate` | DISTINCT | 0.0658 | `sbv_2bac_varint_decode_u32`; `sbv_009d_varint_zigzag_encode`; `cl02_fresh_sealed_qs_07 :: apply_backspaces` |
| `sc3_valid_sudoku_9x9` | DISTINCT | 0.0119 | `scc_3101_checkerboard_fill_u8`; `ccgf_c06d_count_open_regions`; `scc_712c_prefix_sum_2d_i64` |
| `sc3_house_robber_i64` | DISTINCT | 0.1139 | `cl02_fresh_sealed_qs_02 :: sum_subarray_min_i64`; `cl02_fresh_dev_qs_09 :: trapped_water_i64`; `scr_max_product_subarray (v0.2)` |
| `sc3_burst_balloons_i64` | DISTINCT | 0.0640 | `scr_matrix_chain_min_ops (v0.2)`; `cl02_fresh_sealed_qs_02 :: sum_subarray_min_i64` |
| `sc3_euler_totient_u32` | DISTINCT | 0.0400 | `scc_18bc_is_prime_u32`; `scr_count_primes_leq (v0.2)`; `scc_3974_sum_multiples_below_u64` |
| `sc3_conway_next_generation` | DISTINCT | 0.0254 | `ccgf_c06d_count_open_regions`; `scc_be56_flood_fill_area_u8`; `ccgf_eb96_grid_path_len` |
| `sc3_next_permutation_i32` | DISTINCT | 0.0508 | `SX0-08/base :: scc_eb63_sort_i32`; `cl02_fresh_sealed_qs_06 :: stack_perm_ok_i32`; `vec_rotate_left_i32` |
| `sc3_min_jumps_i32` | DISTINCT | 0.0854 | `ccgf_d27d_shortest_dist`; `ccgf_8eb0_bfs_layer_count`; `ccgf_eb96_grid_path_len` |
| `sc3_russian_doll_max` | DISTINCT | 0.0787 | `cl02_fresh_dev_qs_03 :: max_hist_rect_area_i64`; `scc_312a_boundary_sum_i32`; `sbz_5022_range_i32` |
| `sc3_matrix_multiply_i32` | DISTINCT | 0.0420 | `scc_0f3e_matvec_i32`; `mat_add_i32`; `mat_scale_i32`; `scc_712c_prefix_sum_2d_i64` |
| `sc3_longest_common_prefix` | DISTINCT | 0.0400 | `cl02_fresh_dev_qs_08 :: longest_balanced_span_len`; `scc_3bda_palindrome_check`; `cl02_fresh_sealed_qs_07 :: apply_backspaces` |

**Per-task source review (author judgement):**

- `sc3_mex_positive_i64` — Distinct. Smallest positive integer absent from an int64 array (bounded answer [1,n+1]). No old mex/first-missing-positive task or symbol was found; old presence-like tasks are counts/thresholds of a value, not a missing-integer search.
- `sc3_max_chunks_sorted_i32` — Distinct. Maximum number of contiguous chunks such that sorting each chunk separately makes the whole array sorted; the duplicates-allowed partition objective is not an old sort, merge, inversion-count or sorted-prefix-length task. Adjacent retrieval is lexical only.
- `sc3_lis_strict_len_i32` — Distinct. Longest strictly increasing subsequence length (index order, not contiguous). Old corpus has longest equal run / nondecreasing prefix / whole-string palindrome, none of which is an increasing subsequence length.
- `sc3_product_except_self_i64` — Distinct. For each i the product of all other elements, with the n=1 empty product 1 and zero-aware cases. Old code has sum-of-squares, dot products, matvec and sums, but no product-except-self / prefix-product output task, and no zero-aware division variant.
- `sc3_count_triangles_u8` — Distinct. Count unordered 3-cycles (triangles) in an undirected adjacency matrix. Old graph tasks count edges, degrees, reachability, components, bipartiteness and cycles existence by directed DFS, but no triangle counting.
- `sc3_utf8_validate` — Distinct. Validate one byte sequence as shortest-form UTF-8 with no surrogates or values above U+10FFFF. No old UTF-8/Unicode validation task; adjacent old byte-format helpers are varint decoding/encoding, which have unrelated format and output.
- `sc3_valid_sudoku_9x9` — Distinct. Check a partially filled 9x9 Sudoku grid for duplicate non-zero values in rows, columns and 3x3 boxes. Old grid/matrix tasks are sums, transforms, flood fill, checkerboard fill or region counts; no Sudoku/constraint-duplicate-check task exists.
- `sc3_house_robber_i64` — Distinct. Maximum-weight subset of indices with no two consecutive (weighted independent set on a path). Old subarray tasks are sum-min, rain water and max-product; none chooses non-adjacent elements or has this rolling recurrence.
- `sc3_burst_balloons_i64` — Distinct. Maximum coins over all burst orders with the nearest-remaining-neighbour product and sentinel 1. No old bank task uses interval DP or this burst-order objective. v0.2 matrix-chain is the nearest prior interval-DP identity but has a different signature, cost formula and state; not the same problem.
- `sc3_euler_totient_u32` — Distinct. Euler's totient phi(n) (count of k in 1..n coprime to n). Old number-theory tasks are primality booleans, prime counting, sums of multiples, isqrt and digit sums; there is no totient/coprime-count task, although prime-factor loops are topically adjacent.
- `sc3_conway_next_generation` — Distinct. One simultaneous Game-of-Life step with 8-neighbour counting and survival rules. Old grid tasks are flood fill/region counts, shortest grid path, checkerboard fill, matrix transforms and rotation; none implements a cellular-automaton transition.
- `sc3_next_permutation_i32` — Distinct. Next lexicographic multiset permutation in place with ascending wrap and a return flag. Old tasks sort, rotate arrays, validate a stack permutation or select kth; none produces the next permutation of a multiset.
- `sc3_min_jumps_i32` — Distinct. Minimum number of jumps in a 1-D array where index i reaches up to i+a[i]. Old shortest-path/BFS tasks are on explicit adjacency matrices or grids; no jump-game / minimum-jumps array task exists.
- `sc3_russian_doll_max` — Distinct. Maximum strictly nested 2-D envelope chain (sort + strict LIS on the second dimension). Old tasks include histograms/rectangles and matrix work but no nesting/chain DP; 2-D geometry words are only lexical overlap.
- `sc3_matrix_multiply_i32` — Distinct. Full int32 matrix product C=A*B for rectangular m x k and k x n matrices. Old matrix tasks are matrix-vector multiply, add, scale, row/column sums, prefix sums, diagonal difference, rotation and Frobenius sums; no matrix-matrix product exists.
- `sc3_longest_common_prefix` — Distinct. Longest common prefix of an array of NUL-terminated strings, written to a caller buffer. Old string tasks are palindrome check, balanced span, backspace handling, adjacent duplicate removal and bracket matching; none computes an LCP over an array of words.

**Counts.** Records by bank: `succession_v0_tasks.json`=48, `succession_v01_tasks.json`=96, `succession_v02_tasks.json`=136, `cl02_fresh_tasks.json`=40, `cc_graph_fresh_tasks.json`=40, `somaboundary_v0_tasks.json`=120, `somawitness_v0_trial_tasks.json`=5, `somawitness_v0_1_trial_tasks.json`=5, `somasynth_v0_1_fresh_tasks.json`=10, `somasynth_v0_2_tasks.json`=6, `somac_v0_tasks.json`=16, `somac_v01_tasks.json`=16, `somac_v02_tasks.json`=16.

**Limits:** 5-word shingle containment is lexical, not semantic proof; the review is `deepseek-flash` same-model source review; only the named old-bank and prior clean-room JSON files were covered; the v0.2 task record includes its own retired histogram history, which is retained only as prior identity overlap evidence and is not reused. No candidate/model/GPU run; G0 remains STOP.
