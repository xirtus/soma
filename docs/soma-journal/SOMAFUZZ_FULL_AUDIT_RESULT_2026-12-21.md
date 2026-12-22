# SomaFuzz full-frame blind audit — RESULT: **KILL** (22/54 gate-CLEAN labels false)

Full census of the 72 gate-rescored accepted C texts (54 CLEAN / 18 ORACLE_FAIL; 60 task ids;
15 families), 8 blind shards ×9, 2 independent reviewers per shard (16 outputs; opaque case ids;
prompt+candidate code only; reviewers did not see labels/truth). Adjudicators then reproduced
every flagged gate-CLEAN claim independently.

## Counts

| | n |
|---|---:|
| gate CLEAN units | 54 |
| flagged WRONG by A | 26 (22 confirmed, 4 rejected) |
| flagged WRONG by B | 18 (17 confirmed, 1 rejected) |
| flagged by both / A-only confirmed | 17 / 5 |
| **CONFIRMED FALSE CLEAN (union)** | **22 / 54 = 40.7%** |
| rejected claims | 4 (2 SPEC_AMBIGUOUS, 2 INVALID) |
| unresolved | 0 |
| gate ORACLE_FAIL confirmed WRONG by both | 18 / 18 (no false ORACLE_FAIL) |

Reviewer claim precision after adjudication: A 22/26 = 84.6%; B 17/18 = 94.4%.
At most 32/54 gate-CLEAN labels survive (59.3% clean precision).

- Rejected claims: SFA-00022a82 vec_argmin_i32 (int32 return cannot hold 2^31 index),
  SFA-1198702f bit_next_pow2 (2^32 unrepresentable uint32), SFA-22fe9825 euler_totient_u64
  (timeout not counterexample), SFA-fececeff mul_mod_u64 (m=0 out of supported domain).
- Confirmed false CLEANs include: signed-overflow UB in row_sums/mat_mul/conv1d/dutch_flag/
  mat_trace/sum_rect/col_sums; wrong outputs running_max (alias), upper_bound, two_sum,
  rotated_bsearch, box_blur, find_matching_paren, mat_vec_row_dot_i32 (accumulator UBSan);
  bounce_1d_wall; circ_pop_tail large-cap int overflow; both is_valid_c_ident locale/ctype
  variants; etc (full list in adjudication_part1/2.json).
- Families hit: vec 5, sort 5, matrix 4, parse_lex 3, physics 2, queue_stack 2, color 1.

**Verdict: KILL.** The full 72-text census (covering 60/63 oracle-covered task ids; 243/309/312
have no accepted text) overturns the SomaFuzz gate as a CLEAN authority far beyond the 16-case
sample. The gate misses a very large fraction of the very defects it was built to catch.

Implications: every prior SomaFuzz-gate "oracle-clean" number is unreliable and MUST be
withdrawn pending repair (e.g. v0.2 oracle-clean 19/34 is likely optimistic — more false CLEANs
may exist). Negative kill decisions remain at least as negative. CBMC-based SomaWitness and
the Oracle Forge SQL/Rust audit are independent and unaffected.

Files: protocol `SOMAFUZZ_FULL_AUDIT_PROTOCOL_2026-12-21.md`; reviewers in
`docs/soma-journal/somafuzz_full_audit_2026-12-21/` (shards, private truth map);
adjudications `private/adjudication_part1.{json,md}`, `private/adjudication_part2.{json,md}`;
reviewer outputs `/tmp/sf_full_{A,B}_SH0*/result.json` (+ B-SH01_retry).
