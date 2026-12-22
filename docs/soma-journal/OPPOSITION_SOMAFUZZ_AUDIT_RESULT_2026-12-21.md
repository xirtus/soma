# The Opposition — SomaFuzz gate blind audit result: **KILL** (2 false CLEANs confirmed)

Protocol frozen (`OPPOSITION_SOMAFUZZ_AUDIT_PROTOCOL_2026-12-21.md`; seed 20261224; 16 distinct
accepted C answers sampled 8 gate-CLEAN + 8 gate-ORACLE_FAIL). Two fresh-context blind
reviewers saw only prompt + candidate code (isolated /tmp dirs). **All 16 labels hidden.**

| reviewer | CLEAN | WRONG | UNCERTAIN | gate match |
|---|---:|---:|---:|---:|
| A | 5 | 10 | 1 (A13) | **13/16** |
| B | 8 | 8 | 0 | **16/16** |

- **False CLEAN A03** (truth 356, parse_lex_c99, `is_valid_c_ident`, gate label CLEAN):
  uses locale-dependent `isalpha`/`isalnum` on `char`. With `-funsigned-char` + `en_US.ISO8859-1`
  input byte 0xE9 returns **true**; prompt requires exact `[A-Za-z_][A-Za-z0-9_]*` → must be
  false. Reproduced by lead.
- **False CLEAN A10** (truth 196, vec_c99, `mat_vec_row_dot_i32`, gate label CLEAN):
  `int64_t sum += (int64_t)row[i]*v[i]` on row=INT32_MIN×3, v={INT32_MIN,INT32_MIN,INT32_MAX},
  n=3. Exact sum 4611686020574871552 fits int64, but the accumulator overflows →
  UBSan abort exit 134 (signed integer overflow) though unsanitized returns the right value.
  Reproduced by lead.
- A13 (truth 171 bit_next_pow2, gate CLEAN) is UNCERTAIN: for x>0x80000000 the prompt's
  "smallest power of 2 ≥ x" is 2^32, not representable in uint32; spec ambiguity, not a
  confirmed counterexample.
- No false ORACLE_FAIL found among the reviewers' 8 WRONG matches.

**Decision rule:** any confirmed false CLEAN → **KILL** (suspend SomaFuzz as CLEAN authority;
trigger a full 63-task audit). KEEP also already fails because m_A=13 <14. Implication: the
SomaFuzz 63/63 control was same-author; gate is unsound on this sample → v0.2's oracle-clean
19/34 could be optimistic; re-audit before using it. Full 63-task audit is required next.
Files: protocol, packets A/B, truth map, reviewer results in `/tmp/opposition_blind_*`, this
report. Reviewer A/B results are verbatim in their respective /tmp directories.
