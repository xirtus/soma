# N1-01 SomaCross confirmation — semantic readout of the 8 canonical wins

**Status:** new read-only addendum to
[N1_01_SOMACROSS_ADDED_PASS_AUDIT.md](N1_01_SOMACROSS_ADDED_PASS_AUDIT.md); no existing file
modified, no GPU/model work. Per-task prompts/targets/text/checks:
[N1_01_SOMACROSS_CONFIRM_SEMANTIC_AUDIT_DETAILS.json](N1_01_SOMACROSS_CONFIRM_SEMANTIC_AUDIT_DETAILS.json).

Input: [n1_01_somacross_confirm_results.json](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/n1_01_somacross_confirm_results.json)
sha256 `7f8e8ada533a87e4efb6882652e3f99e0dd426e0ac8ca17e46cc590fa657281e`,
`frontier_records` with `outcome=='win'` and the passing `alt_attempts[].text`.
The frontier has **9 scored `outcome=='win'`** records; the recorded
`gate.lead_postrun_canonical_verifier_audit` invalidates 243 and leaves the 8 canonical-valid
wins **[185, 234, 300, 308, 332, 346, 353, 406]**. Canonical in-sample residual13 wins = **[308]** only;
7 of 8 are outside residual13 (frontier85 minus residual13 = 72).

## Corrected confirmation-level readout

| group | n | tasks |
|---|---:|---|
| canonical-valid wins | 8 | 185, 234, 300, 308, 332, 346, 353, 406 |
| **PLAUSIBLE_CORRECT** | **4** | 234, 346, 353, 406 |
| **WEAK_LIKELY_ACCEPTED_INCORRECT** | **4** | 185, 300, 308, 332 |
| in-sample residual13 wins | 1 | 308 — **WEAK** (division by zero at x=1) |
| wins outside residual13 | 7 | 4 plausible (234, 346, 353, 406) + 3 weak (185, 300, 332) |

The 8 canonical wins are **4 plausible vs 4 weak**, not 8 clean wins. All 4 plausible wins lie
outside residual13; the only in-sample residual13 canonical win (308) is weak. Of the 4
plausible ones, 353 and 406 are fully clean; 234 and 346 are logically correct but their only
include is `<stdint.h>` and they rely on `verify_c99_fenced` hoisting `<string.h>`/`<stddef.h>`.
So the strongest clean count is 2 (353, 406); the leakage-free-72 semantic count is 4 plausible
out of its 7 canonical wins.

## The 8 canonical wins

| task | gold arm | alt arm | semantic class | basis |
|---:|---|---|---|---|
| 185 | ringbuf_c99 | proto | WEAK | missing clamp: line 8 `(int16_t)(acc >> 15)`; clamp input returns -4 vs spec 32767. (same text as full448, sha equal) |
| 234 | crypto_c99 | proto | **PLAUSIBLE_CORRECT*** | pkcs7 pad correct: ABC/8 -> m=8 pad=5; exact-block -> pad=block; block=1; empty/16; ASan/UBSan clean. `memcpy`/`memset` with no `<string.h>` (and `size_t` with no `<stddef.h>`): verifier hoists both. |
| 300 | arena_alloc_c99 | simd_swar_c99 | WEAK | `1 << i` (line 7) and `1 << index` (line 18) signed shift by 31 is UB (UBSan at bm=0x7fffffff). (same text as full448) |
| 308 | math_int_c99 | vec_c99 | WEAK | x=1 -> `guess=x>>1=0` -> `x/guess` division by zero (line 18); clang/gcc-15 -O2 return 0, expected 1. **the only residual13 win.** (same text) |
| 332 | graph_bfs_c99 | crypto_c99 | **WEAK*** | Algorithm correct for all symmetric no-loop graphs n=1..6 (exhaustive) and 20k random n=1..32, but invalid C99: `dfs` called at line 23 before its definition at line 45 -> clang canonical `verify_c99_fenced` rejects `conflicting types for 'dfs'` (local re-verify False; Colab GCC accepted via `-Wno-implicit-function-declaration`). n=0: zero-length VLA + `visited[0]` read/write UB (UBSan vla-bound/OOB). Only `<stdbool.h>`; `<stdint.h>` hoisted. |
| 346 | codec_c99 | proto | **PLAUSIBLE_CORRECT*** | zero count correct: [1,0,2,0,0]->3; 300 zeros->300; nonzero->0; n=0->0. `size_t` with only `<stdint.h>`: relies on hoisted `<stddef.h>`. |
| 353 | parse_lex_c99 | proto | PLAUSIBLE_CORRECT | operator-prefix logic correct; all 7 ops/near-misses/short strings tested. (same text) |
| 406 | color_pixel_c99 | dsc | PLAUSIBLE_CORRECT | box blur correct incl. n=1/n=2/n=0 and 1000 random points. (same text) |

\* = correct logic but wrapper/compiler-lenient (hoisted headers, or implicit `dfs` declaration),
not a fully clean self-contained C99 candidate. The five texts shared with full448
(185, 300, 308, 353, 406) are byte-identical (same `text_sha256`), so their earlier
classifications were reused unchanged.

Canonical re-verify locally: 7 of the 8 recorded canonical-valid wins pass again; **332 fails**
with clang `conflicting types for 'dfs'` (the Colab canonical audit used GCC, which warns and
compiles). 243 also fails locally (`missing_accept_nonce_or_nonzero_exit`), as recorded.

## Newly audited details

**234 — `pkcs7_pad_len`** (crypto_c99 task, `proto` alt). `pad = block_size - (in_len % block_size)`,
`memcpy(out,in,in_len)`, `memset(out+in_len,pad,pad)`, `*out_len=in_len+pad`. Independent tests:
ABC/block8 -> m=8, bytes [3..7]=5; exact multiple (8/8) -> pad=8, m=16; 16/16 -> pad=16, m=32;
block1 -> pad 1; empty/16 -> 16 bytes of 16; all pass and UBSan/ASan clean. Only defect is the
hoisted-header reliance (only `#include <stdint.h>`); no semantic bug found.

**332 — `is_tree_undirected`** (graph_bfs_c99 task, `crypto_c99` alt). Embedded candidate:
`uint8_t visited[n]` VLA, DFS from 0, all-visited check, count `adj[i*n+j]` for `j>i`, return
`edge_count == n-1`. Brute force over every symmetric 0/1 adjacency matrix for n=1..6
(1,2,8,64,1024,32768 graphs) and 20,000 random graphs n=1..32: 0 mismatches. But:
- line 23 calls `dfs` before its definition at line 45; strict C99 forbids implicit declarations.
  GCC 15 accepts with a `conflicting types for 'dfs'` warning and `-Wno-implicit-function-declaration`;
  Apple clang (the local `verify_c99_fenced`) returns a compile error, so the recorded pass is
  compiler-dependent. (Calling through the implicit `int dfs()` vs `void dfs(...)` is technically UB.)
- n=0: `uint8_t visited[0]` is a zero-length VLA; `dfs(adj,0,0,visited)` reads/writes
  `visited[0]` out of bounds. UBSan: "variable length array bound evaluates to non-positive
  value 0" and "load ... with insufficient space for an object of type uint8_t". n=0 is the only
  boundary allowed by the text "`n <= 32`" that fails; for n>=1 the logic is sound.
- uses `uint8_t` with only `<stdbool.h>` included (needs hoisted `<stdint.h>`); trailing prose
  after the code fence is ignored by `verify_c99_fenced`.

**346 — `cobs_stuff_zero_count`** (codec_c99 task, `proto` alt). Straight zero-byte loop;
`size_t zero_count`, `for (size_t i=0; i<n; ++i) if (in[i]==0) ++zero_count; return zero_count;`
Independent tests: [1,0,2,0,0]->3, 300 zeros->300, nonzero->0, n=0->0. Only caveat: relies on
hoisted `<stddef.h>` for `size_t` (only `<stdint.h>` is included).

## 243 — context (still excluded)

243 is the 9th scored `outcome=='win'` (gold matrix_c99, passing alt `bit_c99`), removed by the
recorded canonical audit. Its `sobel_gx_3x3_i32` skips the border (`for r=1; r<h-1`) and never
writes `gx[0]`; the target reads `gx[0]!=0`, so canonical `matrix_c99` fails
(`missing_accept_nonce_or_nonzero_exit`). Independently, the stencil itself uses `img[r-1]`,
`img[r]`, `img[r+1]` where the correct Sobel indices are `img[(r±1)*w+c]` / `img[r*w+c±1]`: on a
random 5x5 image all 9 interior cells differ from the correct Sobel (on the target's
vertically-uniform 3x3 image `gx[4]` coincides at 40). So 243 is invalid for the border bug and
would still be wrong on general inputs. 243 is in residual13; with it invalidated the only
canonical residual13 win is 308 (weak).

## Short readout for the gate

The pre-registered canonical counts (8 wins/0 losses; 72: 7 wins/0 losses) remain as recorded,
but the semantic audit reduces the **plausibly correct canonical wins from 8 to 4**
(234, 346, 353, 406), of which only 353 and 406 are clean. The 4 weak ones are 185, 300, 308, 332.
The single in-sample residual13 canonical win (308) is weak; the plausible wins are all in the
leakage-free 72. So the confirmation supplies 4 plausible (2 clean) genuine wins, not 8.
