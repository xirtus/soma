# SomaFuzz v0 — independent-oracle differential audit of accepted C answers (N1-04)

**Date:** 2026-12-21. **Status:** new CPU-only result, first v0 measurement.
No model was called, no Colab/GPU was used, and no existing file was modified.
New files only: this report,
[experiment_somafuzz_v0.py](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/experiment_somafuzz_v0.py),
and
[somafuzz_v0_results.json](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/somafuzz_v0_results.json).

**Bottom line (all counts are observed on the stated finite corpus, not proofs):**

| scope | accepted answers audited | value-wrong | crash | sanitizer-only | timeout | clean |
|---|---:|---:|---:|---:|---:|---:|
| core 5 families — `bit_c99`, `vec_c99`, `sort_c99`, `matrix_c99`, `math_int_c99` | **47** | **7** | 1 | 2 | 2 | 35 |
| other 13 C alt-pass task families | 25 | 5 | 0 | 1 | 0 | 19 |
| **all audited** | **72** | **12** | 1 | 3 | 2 | 54 |

- **Core 5 families: 8/47 accepted answers fail behaviourally** (7 wrong values + 1 crash on
  `n=0`); 2 more pass all values but trigger UBSan, 2 time out at a boundary, 35 are clean.
  `value-wrong` alone is 7/47 (14.9%).
- **All audited C answers: 12/72 value-wrong; 15/72 including the crash and two 30-s
  timeouts; 18/72 if sanitizer-only candidates are also counted as non-clean.**
- All **14/14 C alt passes** of the 22-pass SomaCross run are covered: 4 known weak passes
  reproduce (`185`, `300`, `308`, `421`), the other 10 alt candidates are clean.
  The remaining 8 alt passes are non-C (Rust/Python/SQL/regex) and were not audited.
- Every failing candidate has a concrete witness in the results JSON. This is a
  *generalisation* audit, not a verifier attack and not a new benchmark score.
- Not measured: the N1-04 false-rejection control ("independent reference implementations
  pass the new gate ≥29/30"). The 105 oracle spot checks pass, but no independent C
  reference implementations were run. Do not treat SomaFuzz-v0 as a validated replacement
  gate yet.

## What was read and what was not changed

Read-only inputs:

- [n1_01_somacross_full448_results.json](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/n1_01_somacross_full448_results.json)
  (`sha256 e07fd96c3ce44fd36f236326d09f1f8cb38c413c69f2b7ec22070557cf84b164` at run time) —
  448 records with `baseline_stage1` (greedy + feedback), `baseline_stage2.pieces`,
  `alt_attempts` and candidate texts.
- Core prompts: the five original task modules (`experiment_wave147_bit_c99_rsi.py`,
  `experiment_wave155_vec_c99_rsi.py`, `experiment_wave161_sort_c99_rsi.py`,
  `experiment_wave176_matrix_c99_rsi.py`, `experiment_wave213_math_int_c99_rsi.py`),
  loaded by **AST literal extraction only** (no torch import).
- Prompt/target for the other C alt-pass tasks:
  [N1_01_SOMACROSS_ADDED_PASS_AUDIT_DETAILS.json](/Users/xmacbookm5/Projects/soma/docs/soma-journal/N1_01_SOMACROSS_ADDED_PASS_AUDIT_DETAILS.json).

The task harnesses are never compiled, read or called by the oracle. They were only used
beforehand to choose which accepted candidate texts exist in the result JSON. The five
prompts are used as the specification; the oracle code is written from the prompt text.

## Method (what was actually checked)

1. **Accepted-answer extraction.** For every record, all candidate texts marked
   `pass: true` are collected: `baseline_stage1.greedy`, `baseline_stage1.feedback[*]`,
   `baseline_stage2.pieces[*]`, and `alt_attempts[*]`. (A passing text is often not the
   greedy text of stage 1 — e.g. task 168's accepted answer is `stage1.sample3[2]`.) That
   gives 72 accepted texts on 60 tasks: 58 baseline + 14 alt; in the core 5 families,
   47 texts (46 baseline + the one alt pass 308) on all 47 tasks that have an accepted
   answer.
2. **Independent Python oracle per task.** 63 task oracles were written from the prompt
   specification: all 50 core-family tasks (10 each) plus the 13 other C alt-pass tasks.
   Oracles are not the original harness. Three of the 50 core tasks have no accepted
   answer in this run (`243`, `309`, `312`); their oracles exist but are unexercised.
3. **Type-aware inputs.** Each task gets a hand-written boundary set (0, ±1, `INT32_MIN/MAX`,
   `UINT32_MAX`, `UINT64_MAX`, powers of two, `2^31/2^63` boundaries, perfect squares ±1,
   empty/singleton/all-equal/duplicate arrays, zero dimensions, all-255 bytes, 255/256/257
   zero runs, etc.) plus deterministic random cases (seed `20261221`), up to 200 random
   cases per task after de-duplication. In total **60 task corpora / 13,084 distinct
   cases = 1,743 boundary + 11,341 random**; applied to all accepted texts this is
   **15,670 candidate-case comparisons**. Corpora range from 9 to 490 cases per task.
4. **Isolated compilation + generic driver.** Candidate extraction imitates the hardened
   `verify_c99_fenced`: take the first fenced block (`split('```')[1]`, tolerating an
   unterminated opening fence), strip `#include` lines, prepend the nine base headers,
   compile with `-Dmain=__soma_candidate_main` as its **own translation unit**.
   A generated driver TU contains only the prompt's prototype, a token reader and the
   per-task call/print block; it links against the candidate object. Every case prints a
   begin marker and a result line; an end-of-input check catches any argument-token
   order mismatch in the driver (none remained in the final run).
   Builds: `clang` Apple 21.0.0 `-std=c99 -O2 -Wno-implicit-function-declaration`;
   `gcc-15` 15.2.0 at the same flags; and `clang -std=c99 -O1 -g
   -fsanitize=address,undefined -fno-sanitize-recover=all`.
   A per-run timeout of 30 s is used for every mode.
5. **Verdicts.**
   - `VALUE_WRONG` — ≥1 parsed output differs from the oracle (in either `-O2` value build).
   - `CRASH_OR_INCOMPLETE` — nonzero exit/signal or missing results, without a value match.
   - `TIMEOUT` — 30 s exceeded before the corpus completed (not counted as value-wrong).
   - `SANITIZER_ONLY` — all compared values match but UBSan/ASan reports a runtime error.
   - `CLEAN` — every compared value matches in both value builds and the sanitizer build
     is report-free.
   - `COMPILE_FAIL` — no candidate was uncompilable in the final run (0/72).
6. **Domain filters (kept deliberately narrow, to avoid oracle overreach).**
   - `bit_next_pow2`: only `x <= 0x80000000` (no uint32 power of two ≥ x exists above it).
   - `biquad_df1_q15` (`185`): skip inputs whose prompt-level `int32_t acc` already
     overflows; `bounce_1d_wall` (`386`): exclude `vel == INT32_MIN` (prompt-level `-vel`
     negation overflow); modulus arguments > 0; `fib_u64` n ≤ 92; `ncr_u64` n ≤ 67;
     `avgpool2x2` rectangular/even dimensions as the non-overlapping 2×2 blocks imply.
   - For sum/product tasks, random inputs keep int32/int64 intermediates inside range. The
     only deliberate overflow-boundary cases are the ones listed as findings below
     (`238`, `242`, `311`, `313`) and `0xFFFFFFFF/0` bounds.
   - A `check` that raises is reported as `ORACLE_ERROR` and never counted as a candidate
     failure (none remained in the final run).

## Findings — core 5 families (47 accepted answers)

**Value-wrong (7).** `origin` is whether the accepted answer was baseline or the alt pass.

| task | family | function | origin | witness (input → oracle vs candidate) |
|---:|---|---|---|---|
| 175 | `bit_c99` | `bit_interleave16` | baseline | `(x=0, y=65535)` → expected `0xAAAAAAAA` (2863311530), got `0xAAAA` (43690); 272/281 cases fail |
| 211 | `sort_c99` | `max_heap_build_i32` | baseline | `[1,2,3,4,5]` → got `[5,1,3,4,2]`, heap violation parent 1 (1 < child 4); 117/206 fail; multiset was preserved |
| 238 | `matrix_c99` | `mat3x3_det_i32` | baseline | diag matrix with 1,000,000 and 1 off-diagonals → expected `999999999997000002`, got `-1489618622` (int32 intermediates overflow); 1/209 |
| 242 | `matrix_c99` | `avgpool2x2_i32` | baseline | 2×2 all `INT32_MAX` → expected `2147483647`, got `-1` (`int32 sum` overflows); 1/166 |
| 308 | `math_int_c99` | `isqrt_u32` | alt `vec_c99` | `x=1` → expected 1, got 0; UBSan `division by zero`; 1/225 |
| 311 | `math_int_c99` | `pow_mod_u64` | baseline | random `a=11716673516778935780, e=4299279139029174601, m=1702…` → expected `811862432599821860`, got `620732748073088250` (uint64 multiply overflows); 173/211 fail |
| 313 | `math_int_c99` | `ncr_u64` | baseline | `(67,33)` → expected `14226520737620288370`, got `8829174638479413` (mul-before-div overflow); 12/203 |

Short reading:

- **175** loops `i < 16`, so it only reaches the low 8 bits of each 16-bit input. The
  harness only checks `(3,0)`, `(0,3)`, `(1,1)` (all low bits), so this is a clean logic gap.
- **211** recursively calls `max_heap_build_i32(h, largest)` after one sift; that rebuilds
  a prefix rather than sifting down. The property oracle checks multiset + parent ≥ child.
- **238/242/313/311** are overflow-class failures: the prompt's return/argument widths
  admit values whose mathematically correct result fits the promised return type, but the
  candidate's intermediate arithmetic overflows. They count here as boundary failures;
  they are the four of the seven that depend on an overflow-class boundary input.
- **308** and **185** (below) were already identified by the N1-01 semantic audit and
  are reproduced independently here.

**Crash (1).** `210 selection_sort_i32` (baseline) — `for (size_t i = 0; i < n - 1; ++i)`
with `n = 0` wraps `n-1` to `SIZE_MAX`. On the empty-array case both `-O2` builds exit
with signal 11 at case 0; the sanitizer build reports a pointer-index overflow
(`pointer index expression ... overflowed`). This is a wrong/crashing empty-input answer,
counted separately from `VALUE_WRONG`.

**Sanitizer-only (2).** Values matched the oracle on all cases, but:
- `172 bit_rotr32` (baseline): `r=0` evaluates `x << (32 - 0)` → UBSan
  `shift exponent 32 is too large for 32-bit type 'uint32_t'` (case 0).
- `173 bit_set_range` (baseline): `mask |= (1 << i)` with `i=31` → UBSan
  `left shift of 1 by 31 places cannot be represented in type 'int'`.

**Timeout (2, not counted as value-wrong).**
- `315 count_divisors_u32` (baseline) stops after 8 answered cases at case index 8
  (`n = 0xFFFFFFFF`): `i * i` overflows uint32 and the loop never terminates; the
  sanitizer run reaches the same case and reports `division by zero`.
- `316 is_perfect_square_u64` (baseline) stops after 15 answered cases at case index 15
  (`x = UINT64_MAX`): the linear `while (root*root <= x) root++` search is not a
  bounded-time implementation for 64-bit inputs. The first 15 cases (including
  `(2^32-1)^2`, `±1`) were answered without a mismatch.
- For contrast, `317 euler_totient_u64` answered all 220 cases (including `2^61-1`) in
  both value builds and the sanitizer build within the 30-s budget, so it is `CLEAN` here.

**Clean: 35/47.** `168,169,170,171,174,176,177,188,189,190,191,192,193,194,195,196,197,
208,209,212,213,214,215,216,217,239,240,241,244,245,246,247,310,314,317`.
Not value-flagged: `209 count_occurrences_sorted_i32` passes all outputs, but after a
binary search it linearly scans the equal run, so its worst case is O(n) despite the
prompt's "using O(log n) binary search". Complexity was not part of the pass criterion.

## Other 13 C alt-pass tasks (25 accepted texts: 13 alt + 12 baseline)

To cover **all 14 C alt passes** (the 14th is 308, in `math_int_c99` above), the 13
remaining C families in the 22 alt passes were also given oracles. On those tasks the
baseline accepted text exists too (12 of 13; not 185), so both accepted texts were audited:
25 candidates on 13 tasks.

| task | family | alt candidate | baseline candidate |
|---:|---|---|---|
| 185 | `ringbuf_c99` | **VALUE_WRONG** (missing clamp; expected 32767 got −4) | no baseline pass |
| 267 | `hash_bloom_c99` | clean | clean |
| 300 | `arena_alloc_c99` | **SANITIZER_ONLY** (`1 << 31` signed shift UB) | clean |
| 318 | `simd_swar_c99` | clean | clean |
| 321 | `simd_swar_c99` | clean | clean |
| 353 | `parse_lex_c99` | clean | clean |
| 355 | `parse_lex_c99` | clean | clean |
| 356 | `parse_lex_c99` | clean | clean |
| 386 | `physics_sim_c99` | clean | clean |
| 389 | `queue_stack_c99` | clean | clean |
| 406 | `color_pixel_c99` | clean | **VALUE_WRONG** (`uint8_t sum` wraps; `[255,255,255]` → expected `[255,255,255]`, got `[127,84,127]`; 193/207) |
| 421 | `rle_hist_c99` | **VALUE_WRONG** | **VALUE_WRONG** (run >255; 7/215 each: 256 zeros → `m=2 [0,0]`, decode fails; 257 → `[0,1]`) |
| 437 | `sparse_csr_c99` | clean | **VALUE_WRONG** (`nrows=0, row_ptr=[0], col_idx=[]` → expected 0, got −1; 1/178) |

- Extra totals: 25 accepted = 5 value-wrong + 1 sanitizer-only + 19 clean.
- New baseline-accepted answers that fail: **406**, **437** (and the baseline `421` twin
  of an already-known alt weak pass). These are *not* alt passes — they are baseline
  accepted answers on tasks that also had an alt pass.
- The 4 alt weak passes from the N1-01 semantic audit reproduce exactly: 185 (missing
  clamp), 300 (UB only), 308 (isqrt(1)), 421 (run>255). The remaining 10 alt passes
  (267,318,321,353,355,356,386,389,406,437) are clean on this corpus.
- Alt-pass coverage: **14/14 C alt passes**; 8 alt passes are not C and are out of scope
  (17,26 Rust; 35,156,218,224 Python; 47 SQL; 68 regex). No claim is made about them.

## What this does and does not say about N1-04 / the 448 number

- The N1-04 kill-shot condition "≥1 accepted answer fails an independent Python reference
  on generated inputs" is **met**: 12 of 72 accepted C texts produce a wrong value on
  inputs that satisfy the prompt's stated preconditions. Even inside only the 5 core
  families, 7/47 do. The 423/448 harness score is therefore not a spec-correctness score
  for these C families; it is a lower-bound-measure of harness pass rate.
- This is a **generalisation** audit (accepted answers on new inputs), not a verifier
  attack. No score is changed post hoc; original harnesses/eval items/result JSONs were
  not edited.
- What would make SomaFuzz-v0 a gate is not done here: the N1-04 card also asks for an
  independent-reference false-rejection check (≥29/30). `--selftest` only runs 105
  oracle spot assertions (all pass); there are no independent C reference
  implementations in this run. **Treat this as a measurement, not a replacement gate.**
- Scope is 63 task oracles (50 core + 13 extra); the other 385 tasks/families (Rust,
  Python, SQL, and other C task families outside the alt-pass set) are unaudited by
  SomaFuzz v0. All 22 alt passes were not audited end-to-end; only the 14 C ones are.

## Limitations / honest caveats

- Finite corpus, not a proof. A `CLEAN` verdict is "no mismatch on these 130–490 cases,
  no sanitizer report", not correctness. A failure count is a lower bound (we stop the
  corpus on timeout / crash at the first bad case).
- **Timeouts are not value-wrong.** 315 and 316 only answered 8 and 15 cases; there could
  be value mismatches later. 317's `CLEAN` is under this machine's 30-s budget.
- Domain restrictions above exclude a few prompt-level ambiguous/overflowing inputs
  (e.g. `bit_next_pow2` for x > 2^31, `185` where the prompt's own acc overflows).
  The overflow-boundary findings 238/242/311/313 are real on those inputs but are the
  kind of edge that a "normal-domain" reviewer might set apart from the 3 non-overflow
  logic findings (175,211,308). The results JSON keeps both counts separable by task.
- Only two value compilers (`clang` 21.0.0 and `gcc-15` 15.2.0) and Apple-clang
  ASan/UBSan; GCC sanitizer coverage was not available. The sanitizer build is
  `-O1`, not `-O2`.
- No complexity checks (e.g. 209 passes output but is O(n) worst-case after its binary
  search). No stdout/no-UB/locale/format-leniency audit beyond the extracted code.
- 63 oracles are hand-written from prompt text and checked by 105 spot assertions plus
  the reviewed run above; an oracle bug would change a verdict. Two driver token-order
  bugs (191,196,244), an out-of-int32 hi generator bug (193) and a descending-array
  generator bug (209) were found and fixed before the final run; the final run has no
  unconsumed-token / oracle-error flags and every failing witness was checked by hand.

## Reproduce

```bash
cd /Users/xmacbookm5/Projects/soma
python3 soma-next/moonshot/experiment_somafuzz_v0.py --selftest          # 105/105
python3 soma-next/moonshot/experiment_somafuzz_v0.py --n-random 200 \
    --out soma-next/moonshot/somafuzz_v0_results.json
# final run: 72 candidates, 3 build modes, seeded rng, 260.8 s on this host
```

Useful flags: `--only-core5`, `--only-task N` (repeatable), `--no-gcc15`,
`--timeout 30`, `--keep-tmp DIR`. The script writes only to the `--out` path and a
temporary directory; it never modifies the results JSON or any harness.

**Files / hashes (this run).**

| file | sha256 |
|---|---|
| `soma-next/moonshot/experiment_somafuzz_v0.py` | `eedc364fcf731deb0b4ac6955e54e451878f401f9c67b180ef980917a513e1ab` |
| `soma-next/moonshot/somafuzz_v0_results.json` | `a79b15b051e00dbcd56c917797d8b8cd5da83b063062e2bbff2f5df43351c983` |
| source `n1_01_somacross_full448_results.json` | `e07fd96c3ce44fd36f236326d09f1f8cb38c413c69f2b7ec22070557cf84b164` |

The results JSON schema `soma.somafuzz.v0/1` contains per-task corpora sizes, per-mode
compile/run states, verdicts, up to five witness examples per candidate, sanitizer
reports, and aggregate counts (`core5`, `extra_c_alt_families`, `all_audited`,
`by_family`).

*No new model capability claim; nothing was promoted; the frozen 448 score is untouched.*
