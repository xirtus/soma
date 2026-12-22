# SomaCleanroom v0.2 — Qwen2.5-Coder-7B 4-bit greedy: root-cause analysis of 8 wrong answers (CPU only)

Source: attempt3 greedy output scored by blind CK3/CK4 reviewers (anchors 8/8 both). 8/16 correct.
No GPU probe; no new candidate; this is post-hoc analysis of a closed descriptive result.

| wrong task | root-cause class | details |
|---|---|---|
| scr_schedule_max_profit | strict-C99 compile | writes through `const int64_t *` parameters; 6 read-only-assignment errors |
| scr_coin_change_min | strict-C99 compile | missing `<stdlib.h>` (calloc/free undeclared) + 3 sign-compare errors |
| scr_zero_matrix | strict-C99 compile | uses `size_t` with only `<stdint.h>` included (missing `<stddef.h>`) |
| scr_min_swaps_perm | uninitialized state | `visited[n]` VLA never initialized; [1,0] returns 0 vs 1 |
| scr_matrix_chain_min_ops | uninitialized state | `dp[i][i]` uninitialized; n=3 4500 → 12265222190 |
| scr_lps_length | uninitialized state | len=2 branch reads `dp[start+1][end-1]` below diagonal; "aa" → 4.3e9 |
| scr_pow_mod_u64 | boundary/overflow | result init 1 not 1%mod (0,0,1 → 1); base not reduced → wrap on squaring |
| scr_count_bits_upto | boundary/loop wrap | `for (uint32_t x=0; x<=n; ++x)` infinite at n=UINT32_MAX |

Classes: **strict-C99 compile/portability 3; uninitialized data 3; boundary/wrap 2**.
A possible target (hypothesis only): a C-hygiene preflight rubric (compile with strict flags,
initialize state, validate boundary/termination) might address 6/8. **No mechanism claim and no
GPU probe on this seed**; per strategist, any such target first needs a fresh-seed kill and a
pre-registered design. The 8/16 result remains unreplicated; no capability claim.
