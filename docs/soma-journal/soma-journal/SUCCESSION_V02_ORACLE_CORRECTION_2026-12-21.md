# Succession v0.2 — oracle audit correction (2026-12-21 ~04:40Z)

**v0.2 harness FreshScore 24/34 = 70.6% is not oracle-clean. Under the oracle-clean gate,
v0.2 hits the kill-shot.**

SomaFuzz v0.2 audited all 79 accepted C answers (all 120 C tasks had prompt-derived oracles):
**66 CLEAN, 11 VALUE_WRONG, 2 TIMEOUT**, 0 sanitizer/crash. Per family clean/pass:
math 4/14 (8 wrong, 2 timeout), matrix 17/17, graph_bfs 6/6, color 16/16, ringbuf **11/11**,
rle_hist **12/15**. 16 SQL/Rust accepts out of scope. 218/218 + 74/74 selftests.
Report `SOMAFUZZ_V02_AUDIT_2026-12-21.md`; script/results `experiment_somafuzz_v02_audit.py`,
`somafuzz_v02_audit_results.json`.

## Corrected accounting
- Official (harness) FreshScore: 24/34 = 70.6% (below 80% pre-registered throughput anyway).
- C base accepted 20: **16 CLEAN**, 3 VALUE_WRONG (math 2, rle 1), 1 TIMEOUT (math). By family
  clean base: math 1/4, matrix 4, graph 2, color 4, ringbuf 2, rle 3.
- 4 non-C base accepts (SQL 2, bug_rust 2) have **no oracle** (UNVERIFIED, not clean).
- Therefore clean-verified FreshScore: 16/34 = 47.1% (UNVERIFIED counted not clean); even treating
  all 4 unverified non-C as clean gives **at most 20/34 = 58.8%**.
- Pre-registered oracle-clean gate: ≥24/30 = 80% for a capability claim; **kill <20/30 = 66.7%**.
  The maximum 58.8% is below the kill floor. **v0.2: KILL under oracle-clean scoring; the
  residual generalisation direction is closed unless a new mechanism is introduced.**
  (Harness-only 24/34 remains a replication of v0.1's harness 70.8%, not capability evidence.)

## Caveats
- Reference sanity 117/120 (not 120/120): SX2-01 base/invariant/coverage references fail 7/116
  cases at total==UINT32_MAX (uint32 `(total+1u)/2u` wraps). This is an arithmetic-boundary
  defect/ambiguity in the reference/spec, tracked separately; candidate SX2-01 is wrong via
  signed int on 32/116 cases (all >INT_MAX) regardless.
- 63/66 clean answers have ASan/UBSan; 3 graph answers (SX2-31 base/invariant/coverage) are
  GCC-only implicit `dfs` declarations.
- No post-hoc score edit; official harness result is unchanged.
- This audit does not cover SQL/Rust. No additional oracle labels were invented.
