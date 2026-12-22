# Oracle Forge — SQL/Rust oracle audit of the 16 remaining v0.2 accepted answers

**13/16 CLEAN, 3 VALUE_WRONG, 0 timeout, 0 compile-fail.** SQL 5/8 clean; bug_rust 8/8 clean.
All three wrong answers are **SX2-25 base/coverage/silent_change**: `GROUP BY t.tag` merges
distinct same-tag teams (43/221, 42/221, 29/221 mismatches; witness: two teams tag X one
member each → expected [], got [('X', 2)]). No wrong on non-duplicate-tag cases.

- Validated controls: 16/16 v0.2 refs and 16/16 v0.1 refs CLEAN, 16/16 stubs rejected,
  8/8 buggy Rust sources caught, 54 same-author correction controls clean, 382/382 selftests.
- Caveats: same-author controls not blinded independent refs; finite corpora; all-NULL SQL
  SUM ambiguity and i32 doubling overflow excluded.
- **Combined v0.2 oracle-clean accounting:** 79/95 accepted answers CLEAN (C 66/79, SQL/Rust
  13/16); oracle-clean FreshScore **19/34 = 55.9%** (Invariant 21/34, Coverage 20/34, Silent
  19/34). Still below the 66.7% kill floor → v0.2 KILL stands.
- Report `ORACLE_FORGE_SQLRUST_V0_2026-12-21.md`; script
  `experiment_oracle_forge_sqlrust_v0.py`; results `oracle_forge_sqlrust_v0_results.json`.
