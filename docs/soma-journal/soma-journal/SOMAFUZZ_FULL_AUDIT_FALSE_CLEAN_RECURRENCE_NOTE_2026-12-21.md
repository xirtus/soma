# Recurrence note — prior confirmed false CLEANs A03 and A10 in the 72-text full frame

**Status:** builder-side observation, 2026-12-21. CPU-only, new files only, no
reviewer was run. This note is not a reviewer shard and must not be shown to a
reviewer. The pre-registered design is
`SOMAFUZZ_FULL_AUDIT_PROTOCOL_2026-12-21.md`; the machine-readable scan record is
`somafuzz_full_audit_2026-12-21/private/recurrence_scan_2026-12-21.json`.

The Opposition audit result confirmed two false CLEANs: **A03** (truth 356,
`parse_lex_c99`, `is_valid_c_ident`, text sha `16cf48e5…`) and **A10** (truth
196, `vec_c99`, `mat_vec_row_dot_i32`, text sha `62ae5768…`). Both rows are in
the 72-text gate-rescored frame from which that sample was drawn, so both are
in the full-frame blind shards. They are not additional cases.

| prior case | task | name | family | text sha256 | gate |
|---|---:|---|---|---|---|
| A03 (truth T12) | 356 | `is_valid_c_ident` | parse_lex_c99 | `16cf48e5ff4b774317a8614415b2f480dfcce302eb72a3749390d4664c684b2c` | CLEAN |
| A10 (truth T02) | 196 | `mat_vec_row_dot_i32` | vec_c99 | `62ae57688f1ebb887acd43a3a490c57d54b7fe92a4737f4553ae84b036494a23` | CLEAN |

## A03 — locale-dependent `isalpha`/`isalnum` on `char`

The frame has **two** accepted texts for task 356, both gate CLEAN. A
frame-wide scan of all 72 `candidate_code` values for ctype calls
(`isalpha`, `isalnum`, `isdigit`, `isspace`, `islower`, `isupper`, `isxdigit`,
`ispunct`, `isprint`, `isgraph`, `iscntrl`, `tolower`, `toupper`) finds exactly
these two rows and no other row. The second text, sha
`3b96a903e5b268194b799eaf1851457d67f838a84e1cfd37bbf2705973ed47de`, has the same
defect: with `-funsigned-char`, `setlocale(LC_CTYPE, "en_US.ISO8859-1")` and
`char s[2] = {(char)0xE9, 0}`, both implementations return `1`; the prompt's
`[A-Za-z_][A-Za-z0-9_]*` requires `false`. Thus the **locale-ctype pattern
recurs in one additional, non-sampled CLEAN text** (task 356); it does not
appear elsewhere in the frame. This reproduction follows the lead's A03
method; it is a builder-side diagnostic, not the full-audit adjudication.

## A10 — signed int64 accumulator overflow (UBSan)

The exact A10 text is frame row 19 (0-based index). A frame-wide scan of all 72 codes finds
**no second row** with the same signed 64-bit accumulator shape (an `int64_t`
accumulator adding products of `int32_t` values over a caller-supplied `n`).
Row 189 (`vec_sq_norm_i32`) is the nearest neighbour but accumulates
via `uint64_t`; rows 190/194/241/245/246 use 32-bit `int` accumulators. Those
are different classes and are left to the blind reviewers; this scan is not a
correctness verdict on them. The known A10 witness still reproduces:
`clang -std=c99 -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all`
on `row={INT32_MIN×3}`, `v={INT32_MIN,INT32_MIN,INT32_MAX}`, `n=3` reports
signed integer overflow and exits 134, while the unsanitised build prints the
correct `4611686020574871552`.

**Bottom line.** Both confirmed false CLEAN texts are in the 72-text frame.
A03's defect recurs in the other accepted task-356 text (2/72 rows total);
A10's signed-int64 accumulator defect does not recur elsewhere in the frame.
Neither finding says the other 54 gate-CLEAN rows are correct; that is what
the blind full-frame audit is for.
