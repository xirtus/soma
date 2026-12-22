# SomaFuzz v0 false-rejection control — 63/63 independent C references pass the gate (N1-04)

**Date:** 2026-12-21. **Status:** new CPU-only result; the missing N1-04
false-rejection control for SomaFuzz v0. No model was called, no Colab/GPU was
used, and no existing file was modified. New files only: this report,
[experiment_somafuzz_control_v0.py](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/experiment_somafuzz_control_v0.py),
and
[somafuzz_control_v0_results.json](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/somafuzz_control_v0_results.json).

**Bottom line (all counts observed on the stated finite corpus, not proofs):**

| scope | independent C references | CLEAN | non-clean |
|---|---:|---:|---:|
| core 5 families — `bit_c99`, `vec_c99`, `sort_c99`, `matrix_c99`, `math_int_c99` | **50** | **50** | **0** |
| other 13 C alt-pass task families | 13 | 13 | 0 |
| **all 63 SomaFuzz v0 task oracles** | **63** | **63** | **0** |

- **63/63 independent C reference implementations pass the unchanged
  SomaFuzz v0 gate.** The N1-04 kill-shot target (≥29/30) is met with a wide
  margin: 63/63 overall and 50/50 in the core five families.
- The corpus is the same v0 generator, seed (`20261221`) and `--n-random 200`:
  **13,494 distinct cases = 1,789 boundary + 11,705 random** across 63 task
  corpora (core five: 10,667 = 1,428 boundary + 9,239 random). Every reference
  answered all its cases in both value builds and in the ASan+UBSan build; no
  value mismatch, sanitizer report, timeout, crash, compile failure, or oracle
  error occurred (all 63 `CLEAN`, zero of every other verdict).
- Original prompt harness sanity check: **62/63 PASS** as written. The one FAIL
  is task **176 `bit_crc8`**: its original harness expects `bit_crc8([0x31],1)
  == 0x95`, but standard CRC-8 poly `0x07`, init 0, MSB-first is `0x97` — the
  reference and the v0 oracle both give `0x97`. This is the already-recorded
  T1-03 harness errata, not a reference/oracle failure. Replacing only that
  constant with the documented correction (`0x95 → 0x97`) makes the harness
  PASS (**1/1 corrected**). See below.
- **No C reference vs oracle mismatch occurred, so no oracle or case-generator
  bug was exposed and no fix inside the new script was needed.** A result
  field is kept for the 176 errata beside the raw harness result; it is never
  substituted for the raw result.

This closes the gap stated in the v0 design report ("Not measured: the N1-04
false-rejection control … Do not treat SomaFuzz-v0 as a validated replacement
gate yet"): independent reference implementations were run and the gate
accepted them.

## What was written and how the references were derived

- The new script has a `REFERENCES: Dict[int, str]` table with one C99
  implementation per task id (63 entries: all 50 core-family tasks plus all
  13 other C alt-pass tasks: 185, 267, 300, 318, 321, 353, 355, 356, 386,
  389, 406, 421, 437). Each function has the prompt's exact prototype.
- The C was written **from the prompt text** for each task (the prompt is the
  specification). It is new C, not copied from any accepted candidate answer
  (no candidate text was used to write it). The Python oracle was consulted to
  learn the generator's input domains and then to check the result, as in the
  v0 audit.
- Standard algorithms were used, e.g. shift/mask bit loops, binary search for
  `upper_bound`/`isqrt`, half-open rotated binary search, two-pointer
  intersection and two-sum, three-way partition for Dutch flag, sift-down
  O(n) heapify, an int64 accumulator for sums/dots/Kadane, `__int128` for the
  3×3 determinant, `__uint128_t` modular multiplication and exact nCr
  recurrence, a binary-search perfect-square test, and deterministic
  Miller–Rabin (7 bases) + Pollard-rho factorisation for `euler_totient_u64`.
  Wide intermediates were used wherever the prompt-level result fits but a
  narrow `int32_t` intermediate could overflow (the gate's boundary cases
  include `INT32_MIN/MAX`, `UINT64_MAX`, all-`INT32_MAX` 2×2 blocks, etc.).
- Independence caveat: the same agent wrote the v0 Python oracles and these C
  references from the same prompt text. The implementations and algorithms
  differ, and no candidate text influenced them, but this is not a blinded
  re-derivation; a shared misreading of a prompt would not be caught by this
  control. The original prompt harness is the separate external check below.

## Protocol (unchanged v0 gate)

The control script loads `experiment_somafuzz_v0.py` read-only and calls its
unchanged `audit_candidate` on an `accepted` record whose text is the reference
C. So it uses, verbatim:

- the per-task **generator** with the same seed arithmetic
  (`random.Random(seed*1000003 + tid)`, `seed=20261221`) and `n_random=200`
  (same defaults as the v0 run);
- the same generated driver, case encoding and `task.check` oracle verdict;
- the same three build modes:
  - `clang` Apple 21.0.0 `-std=c99 -O2 -Wno-implicit-function-declaration`
  - `gcc-15` 15.2.0 `-std=c99 -O2 -Wno-implicit-function-declaration`
  - `clang -std=c99 -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -Wno-implicit-function-declaration`
- the same 30 s per-run timeout and the same verdict definitions (`CLEAN`,
  `VALUE_WRONG`, `SANITIZER_ONLY`, `TIMEOUT`, `COMPILE_FAIL`, …).
- the reference is a candidate TU as in v0: nine base headers prepended,
  `-Dmain=__soma_candidate_main`, driver TU separate.
- Every run's `answered` equals `n_cases` in all three modes for all 63
  references; `sanitizer_hit` is false everywhere; `oracle_errors` is empty;
  no `unconsumed_tokens` / driver token mismatch (0 occurrences).

The original-harness sanity check compiles the reference + the prompt's saved
harness `main()` with `clang -std=c99 -O2` (same value-mode flags) and runs it;
PASS means exit code 0 and the harness printing `PASS`.

## Per-task results

`cases` is the number of distinct generated cases (boundary+random) for that
task; `harn` is the original prompt harness result as written.

| task | family | function | cases | CLEAN | harn |
|---:|---|---|---:|---|---|
| 168 | bit_c99 | `bit_reverse32` | 230 | CLEAN | PASS |
| 169 | bit_c99 | `bit_ctz32` | 252 | CLEAN | PASS |
| 170 | bit_c99 | `bit_clz32` | 252 | CLEAN | PASS |
| 171 | bit_c99 | `bit_next_pow2` | 168 | CLEAN | PASS |
| 172 | bit_c99 | `bit_rotr32` | 312 | CLEAN | PASS |
| 173 | bit_c99 | `bit_set_range` | 260 | CLEAN | PASS |
| 174 | bit_c99 | `bit_bswap16` | 210 | CLEAN | PASS |
| 175 | bit_c99 | `bit_interleave16` | 281 | CLEAN | PASS |
| 176 | bit_c99 | `bit_crc8` | 211 | CLEAN | **FAIL (errata)** |
| 177 | bit_c99 | `bit_hamming_dist` | 281 | CLEAN | PASS |
| 185 | ringbuf_c99 | `biquad_df1_q15` | 241 | CLEAN | PASS |
| 188 | vec_c99 | `vec_argmin_i32` | 205 | CLEAN | PASS |
| 189 | vec_c99 | `vec_sq_norm_i32` | 202 | CLEAN | PASS |
| 190 | vec_c99 | `mat_mul_i32` | 194 | CLEAN | PASS |
| 191 | vec_c99 | `mat_trace_i32` | 175 | CLEAN | PASS |
| 192 | vec_c99 | `vec_relu_i32` | 201 | CLEAN | PASS |
| 193 | vec_c99 | `count_in_range_i32` | 208 | CLEAN | PASS |
| 194 | vec_c99 | `conv1d_valid_i32` | 208 | CLEAN | PASS |
| 195 | vec_c99 | `vec_reverse_i32` | 200 | CLEAN | PASS |
| 196 | vec_c99 | `mat_vec_row_dot_i32` | 203 | CLEAN | PASS |
| 197 | vec_c99 | `running_max_i32` | 202 | CLEAN | PASS |
| 208 | sort_c99 | `upper_bound_i32` | 319 | CLEAN | PASS |
| 209 | sort_c99 | `count_occurrences_sorted_i32` | 490 | CLEAN | PASS |
| 210 | sort_c99 | `selection_sort_i32` | 204 | CLEAN | PASS |
| 211 | sort_c99 | `max_heap_build_i32` | 206 | CLEAN | PASS |
| 212 | sort_c99 | `rotated_bsearch_i32` | 309 | CLEAN | PASS |
| 213 | sort_c99 | `intersect_sorted_i32` | 209 | CLEAN | PASS |
| 214 | sort_c99 | `dutch_flag_012` | 203 | CLEAN | PASS |
| 215 | sort_c99 | `remove_value_i32` | 207 | CLEAN | PASS |
| 216 | sort_c99 | `max_subarray_kadane_i32` | 213 | CLEAN | PASS |
| 217 | sort_c99 | `two_sum_sorted_i32` | 210 | CLEAN | PASS |
| 238 | matrix_c99 | `mat3x3_det_i32` | 209 | CLEAN | PASS |
| 239 | matrix_c99 | `mat_identity_i32` | 9 | CLEAN | PASS |
| 240 | matrix_c99 | `flip_horiz_i32` | 165 | CLEAN | PASS |
| 241 | matrix_c99 | `sum_rect_i32` | 208 | CLEAN | PASS |
| 242 | matrix_c99 | `avgpool2x2_i32` | 166 | CLEAN | PASS |
| 243 | matrix_c99 | `sobel_gx_3x3_i32` | 169 | CLEAN | PASS |
| 244 | matrix_c99 | `mat_max_elem_i32` | 206 | CLEAN | PASS |
| 245 | matrix_c99 | `row_sums_i32` | 168 | CLEAN | PASS |
| 246 | matrix_c99 | `col_sums_i32` | 175 | CLEAN | PASS |
| 247 | matrix_c99 | `threshold_u8` | 207 | CLEAN | PASS |
| 267 | hash_bloom_c99 | `jenkins_oaat` | 208 | CLEAN | PASS |
| 300 | arena_alloc_c99 | `slab_alloc_u32` | 214 | CLEAN | PASS |
| 308 | math_int_c99 | `isqrt_u32` | 225 | CLEAN | PASS |
| 309 | math_int_c99 | `ilog2_ceil_u64` | 156 | CLEAN | PASS |
| 310 | math_int_c99 | `mul_mod_u64` | 210 | CLEAN | PASS |
| 311 | math_int_c99 | `pow_mod_u64` | 211 | CLEAN | PASS |
| 312 | math_int_c99 | `fib_u64` | 85 | CLEAN | PASS |
| 313 | math_int_c99 | `ncr_u64` | 203 | CLEAN | PASS |
| 314 | math_int_c99 | `digital_root_u64` | 212 | CLEAN | PASS |
| 315 | math_int_c99 | `count_divisors_u32` | 216 | CLEAN | PASS |
| 316 | math_int_c99 | `is_perfect_square_u64` | 222 | CLEAN | PASS |
| 317 | math_int_c99 | `euler_totient_u64` | 220 | CLEAN | PASS |
| 318 | simd_swar_c99 | `clz_u32_portable` | 252 | CLEAN | PASS |
| 321 | simd_swar_c99 | `swar_avg_u8x8` | 321 | CLEAN | PASS |
| 353 | parse_lex_c99 | `lex_match_op2` | 173 | CLEAN | PASS |
| 355 | parse_lex_c99 | `find_matching_paren` | 224 | CLEAN | PASS |
| 356 | parse_lex_c99 | `is_valid_c_ident` | 179 | CLEAN | PASS |
| 386 | physics_sim_c99 | `bounce_1d_wall` | 213 | CLEAN | PASS |
| 389 | queue_stack_c99 | `circ_pop_tail` | 202 | CLEAN | PASS |
| 406 | color_pixel_c99 | `box_blur_1d_u8` | 207 | CLEAN | PASS |
| 421 | rle_hist_c99 | `zero_run_skip_u8` | 215 | CLEAN | PASS |
| 437 | sparse_csr_c99 | `csr_bandwidth` | 178 | CLEAN | PASS |

Per-family roll-up: bit_c99 10/10 CLEAN (2,457 cases), vec_c99 10/10 (1,998),
sort_c99 10/10 (2,570), matrix_c99 10/10 (1,682), math_int_c99 10/10 (1,960),
the 13 extra C families 13/13 (2,827). Every reference also had
`value_fail_count == 0`, `sanitizer_hits == []`, `timeouts == []`,
`crashes == []`, `oracle_errors == []` in the results JSON.

The three core-family tasks that had no accepted answer in the v0 candidate
audit (243, 309, 312) now have references too and are CLEAN. All 63 v0
oracles were exercised (none unexercised).

## Task 176 `bit_crc8`: original harness errata (not a reference or oracle bug)

- Prompt: "standard CRC-8 with polynomial `0x07` (init 0, MSB-first, no final
  XOR)". The standard check value is CRC-8/ATM of `"123456789"` = `0xF4`; the
  reference and `_crc8` give `0xF4`. For the single byte `0x31`, CRC-8 poly
  `0x07` init 0 gives **`0x97`** by a hand calculation and by the reference
  (`bit_crc8([0x31],1)`); for `0x31,0x32` it gives `0x72` (nonzero).
- The original prompt harness string asserts `bit_crc8(d,1) == 0x95u` (and
  `c != 0`); the reference therefore exits 1 on the harness as written. This
  is a defect in the harness constant, already recorded in
  [T1_03_RESIDUAL_AUDIT.md](/Users/xmacbookm5/Projects/soma/docs/soma-journal/T1_03_RESIDUAL_AUDIT.md)
  ("Harness checks `bit_crc8([0x31],1) == 0x95` … standard CRC-8 gives `0x97`")
  and flagged in `D12_11_SOMA_IMMUNE_REPORT.md` / `ROUND_58_STATE_SNAPSHOT.md`.
  `N1_01_SOMACROSS_WIN_AUDIT_TARGETS.md` also has the corrected `0x97` harness.
- The reference is CLEAN on the v0 oracle's 211-case `bit_crc8` corpus
  (includes `""`, `"1"`, `"12"`, `"123456789"`, 0xFF×19, lengths 254–300,
  random lengths), i.e. it agrees with the spec-derived oracle.
- With the documented correction `0x95u → 0x97u` in the harness only, the
  reference harness run PASSes (exit 0, prints `PASS`). The JSON keeps both
  `original_harness` (fail for 176) and `original_harness_corrected` (pass), and
  a `harness_errata` record; the raw result is not overwritten.
- This harness expectation is outside the v0 oracle; the v0 oracle uses
  standard CRC-8. The v0 design report already noted its oracle for bit_crc8
  is the standard one and its 105 spot checks pass.

No other harness discrepancy appeared (62/63 raw PASS, corrected 1/1 PASS).
No reference-vs-oracle failure appeared, so there was no case-generator or
oracle bug to adjudicate in this control.

## What this does and does not establish

- **Establishes:** on the same finite v0 corpus, 63 independent C99 reference
  implementations (all 50 core + all 13 extra C alt-pass tasks) are accepted by
  the v0 gate: every case matches the Python oracle in clang -O2 and gcc-15
  -O2, and the ASan+UBSan -O1 build reports nothing. The ≥29/30 false-rejection
  target is met at 63/63 (and 50/50 core). This is the missing half of the
  N1-04 validation: the gate did not reject correct independent implementations.
- **Does not establish:** correctness of every oracle; the corpus is finite
  and hand-written oracles may share a misreading with the C references (same
  author). CLEAN is "no mismatch on these cases, no sanitizer report", not a
  proof of correctness. Timeout/complexity behaviour is checked only at the
  v0 30 s per-run budget. Scope is still only the 63 C task oracles; the other
  benchmark tasks/families remain unaudited by SomaFuzz v0.
- The previously audited failing *accepted candidates* are untouched; this is
  a new control, not a re-score. No harness, eval item, oracle, or result JSON
  from v0 was edited. The frozen 448 score is untouched.

## Reproduce

```bash
cd /Users/xmacbookm5/Projects/soma
python3 soma-next/moonshot/experiment_somafuzz_control_v0.py --n-random 200 \
    --out soma-next/moonshot/somafuzz_control_v0_results.json
# 63 references, same 3 build modes, ~50 s on this host (observed 49.6 s)
```

Useful flags: `--only-core5` (50 core refs), `--only-task N` (repeatable),
`--no-gcc15`, `--timeout 30`, `--keep-tmp DIR`, `--no-harness`.
The script only reads `experiment_somafuzz_v0.py` and the prompt specs
(via the v0 loader); it writes only the `--out` JSON path and a temp dir.

**Files / hashes (this run).**

| file | sha256 |
|---|---|
| `soma-next/moonshot/experiment_somafuzz_control_v0.py` | `62c672fffa2d6fed64e929ae767ccf78d8ce753a69d0d3b8dea66eeadef12e33` |
| `soma-next/moonshot/somafuzz_control_v0_results.json` | `9b79949a58a1c0ae231e1e2a6a02bafad4a90b2fb74f6b4056e054d977546b08` |
| `soma-next/moonshot/experiment_somafuzz_v0.py` (unchanged) | `eedc364fcf731deb0b4ac6955e54e451878f401f9c67b180ef980917a513e1ab` |
| `soma-next/moonshot/somafuzz_v0_results.json` (unchanged) | `a79b15b051e00dbcd56c917797d8b8cd5da83b063062e2bbff2f5df43351c983` |

The v0 script and v0 results hashes are exactly those in the v0 design report,
so the audited gate is unchanged. The JSON schema is
`soma.somafuzz.control.v0/1`: per-reference records (verdict, case counts,
mode states, harness results, reference sha256), aggregate counts for
`all`, `core5`, `extra_c_alt_families`, harness counts, `harness_errata`, and
`target_met` (`true`, 63/63 CLEAN).

*No new model capability claim; nothing was promoted; the frozen 448 score is untouched.*
