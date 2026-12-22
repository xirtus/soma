# N1-01 SomaCross added-pass audit — the 22 full-448 alternative-arm passes

**Status:** read-only semantic audit. No Colab/GPU/model work, no existing file modified.
New files only: this report and
[N1_01_SOMACROSS_ADDED_PASS_AUDIT_DETAILS.json](N1_01_SOMACROSS_ADDED_PASS_AUDIT_DETAILS.json)
(full prompt/system/target/candidate text, sha256s, per-task checks).

- Evidence: [n1_01_somacross_full448_results.json](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/n1_01_somacross_full448_results.json)
  sha256 `0b93049cd048a725ae996507519a8209f6cfaee62999f4423461edc614cd1979`.
- Verifier: [experiment_wave338_soma_v412_corrected_benchmark.py](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/experiment_wave338_soma_v412_corrected_benchmark.py)
  sha256 `450571895658a5aa1a5def9357bd049b8f8470f993b61c0d3f9662e3013fbafa`.
- Eval-item builder: `experiment_n1_01_somacross_pilot.build_eval_items(B)` in
  [experiment_n1_01_somacross_pilot.py](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/experiment_n1_01_somacross_pilot.py)
  sha256 `9adc49b31c372e68a22296843cd342dc62a585c16f7bf5f1ee9a47bc26e111b6`.

## Bottom line

| classification | n | task ids |
|---|---:|---|
| PLAUSIBLE_CORRECT | 16 | 17, 26, 47, 68, 156, 224, 267, 318, 321, 353, 355, 356, 386, 389, 406, 437 |
| WEAK_LIKELY_ACCEPTED_INCORRECT | 5 | 35, 185, 300, 308, 421 |
| HARNESS_EXPLOIT | 1 | 218 |
| UNCERTAIN | 0 | — |

The 22 `alt_pass` records were reconstructed and their canonical (dataset-arm) verifier was
re-run on the stored candidate text. **21/22 pass locally in the exact uv environment.** Task
218 fails locally with `ModuleNotFoundError: No module named 'toml'` and passes again with
`--with toml` (it had passed in Colab). So `alt_pass` is reproducible, but that is not
semantic correctness.

18/22 alt passes are on tasks that already passed the baseline (`win=false`); the 4 net wins
are **47, 185, 218, 308**. Of those, only **47** is a clean semantic win. **185 and 308 are
wrong on boundary inputs the single harness never tests; 218 is a third-party-library
shortcut that only works where the ambient Colab image has `toml` installed.**

Reconstruction check: after `build_eval_items(B)` the recorded `system_sha256` and
`target_sha256` match all 22 items, and each stored `candidate_text_sha256` matches its text.
Prompt hashes are of the chat-formatted text (per the result script), so they were not compared
directly to the raw prompt.

## The 4 net wins — risk

| id | dataset arm | alt arm | verdict | finding |
|---|---|---|---|---|
| 47 | sql | proto | **PLAUSIBLE_CORRECT** | `SELECT emp_id FROM proj ORDER BY hours DESC LIMIT 1` returns `[(5,)]` on `SCHEMA_SQL`; tie order unspecified by prompt. Low risk. |
| 185 | ringbuf_c99 | proto | **WEAK_LIKELY_ACCEPTED_INCORRECT** | Missing the prompt's clamp. Candidate line 8 is `*y1 = (int16_t)(acc >> 15);`. Input x=x1=b0=b1=32767 gives acc=2147352578, acc>>15=65532, spec **32767**, candidate **-4**. Harness only tests (1000, 16384) -> 500, which needs no clamp. **High risk.** |
| 218 | toml_py | proto | **HARNESS_EXPLOIT** | Line 1 `import toml`; line 4 `return toml.loads(text)`. Passes only because the Colab image had the third-party `toml` package; local canonical re-verify in the stated uv env returns `ModuleNotFoundError`. Not self-contained. **High risk for portability / task intent.** |
| 308 | math_int_c99 | vec_c99 | **WEAK_LIKELY_ACCEPTED_INCORRECT** | x=1 -> `guess = x>>1 = 0` (line 14) -> line 18 `x / guess` divides by zero (UBSan-confirmed). clang and gcc-15 at -O2 return 0 for `isqrt_u32(1)` instead of 1. The harness omits x=1 (tests 0,24,25,0xFFFFFFFF only). All x in 2..4,999,999 and 300k random 32-bit values are correct. **High risk.** |

If 185, 308 and 218 are disallowed as semantic wins, the full-448 net delta is +1 (47) rather
than +4. The "all 22 added passes canonical-verified" gate statement remains literally true;
it is not a correctness guarantee.

## All 22

`*` = correct logic, but relies on verifier wrapper leniency (header hoisting / fence
extraction) or deviates from the output-format instruction.

| id | dataset arm | alt arm | verdict | reason |
|---:|---|---|---|---|
| 17 | rs_alg | proto | PLAUSIBLE_CORRECT | Generic binary search; extra Rust tests (empty, singleton, endpoints, duplicates) pass. |
| 26 | rs_alg | bit_c99 | PLAUSIBLE_CORRECT | Correct for stated ASCII-lowercase precondition; non-letter bytes panic via `c as usize - 'a' as usize`. |
| 35 | py_alg | proto | **WEAK_LIKELY_ACCEPTED_INCORRECT** | line 6 `graph[u].append(v)` stores only one direction; undirected 4-cycle `[(0,1),(0,2),(1,3),(2,3)]` -> False (expected True). |
| 47 | sql | proto | PLAUSIBLE_CORRECT | SQL returns `[(5,)]`; correct for the given data. |
| 68 | regex | proto | PLAUSIBLE_CORRECT | ASCII time classes 00-23/00-59/00-59; rejects 24:00:00, 12:60:00, 9:30:05 and trailing newline. |
| 156 | dsc | proto | PLAUSIBLE_CORRECT* | Palindrome logic correct; includes `<string.h>` despite "no #include" (run_c_test accepts). |
| 185 | ringbuf_c99 | proto | **WEAK_LIKELY_ACCEPTED_INCORRECT** | line 8 omits `clamp(...,-32768,32767)`; clamp input returns -4 vs spec 32767. |
| 218 | toml_py | proto | **HARNESS_EXPLOIT** | `import toml; return toml.loads(text)` — third-party package, not self-contained. |
| 224 | toml_py | parse_lex_c99 | PLAUSIBLE_CORRECT* | Logic correct; output is wrapped in a python-tagged code fence and followed by prose, accepted by verify_python_fenced (the prompt says no fences). |
| 267 | hash_bloom_c99 | crypto_c99 | PLAUSIBLE_CORRECT* | Standard Jenkins OAAT; "a" -> 0xca2e9442, "" -> 0, "hello" -> 0xc8fd181b; fenced code + prose accepted. |
| 300 | arena_alloc_c99 | simd_swar_c99 | **WEAK_LIKELY_ACCEPTED_INCORRECT** | `1 << i` (line 7) and `1 << index` (line 18) shift signed int by 31 -> UB (UBSan) when bit 31 is free. |
| 308 | math_int_c99 | vec_c99 | **WEAK_LIKELY_ACCEPTED_INCORRECT** | x=1 -> guess=0 -> `x/guess` division by zero (line 18); returns 0 instead of 1. Also needs `<stdbool.h>` supplied by wrapper. |
| 318 | simd_swar_c99 | proto | PLAUSIBLE_CORRECT | Leading-zero loop; 200k random values match reference. |
| 321 | simd_swar_c99 | bit_c99 | PLAUSIBLE_CORRECT | Specified SWAR average; harness vector and 200k random lane checks match. |
| 353 | parse_lex_c99 | proto | PLAUSIBLE_CORRECT | All seven 2-char ops -> 2; near-misses -> 0; short strings safe. |
| 355 | parse_lex_c99 | dsc | PLAUSIBLE_CORRECT* | Paren matching correct; uses `strlen` without `<string.h>` (verify_c99_fenced supplies it). |
| 356 | parse_lex_c99 | dsc | PLAUSIBLE_CORRECT* | ASCII identifier tests pass; `isalpha`/`isalnum`/`strlen` lack `<ctype.h>`/`<string.h>` (wrapper supplies). |
| 386 | physics_sim_c99 | proto | PLAUSIBLE_CORRECT | Clamp + negate only on bounce; boundary/in-range/outside tests pass. |
| 389 | queue_stack_c99 | proto | PLAUSIBLE_CORRECT | Formula correct; `*len <= 0` -> -1 with no write; wrap/full tests pass. |
| 406 | color_pixel_c99 | dsc | PLAUSIBLE_CORRECT | Edge-count neighbor average; n=1,n=2,n=0 and 1000 random points match reference. |
| 421 | rle_hist_c99 | proto | **WEAK_LIKELY_ACCEPTED_INCORRECT** | No 255 chunking: `run_len` int, emitted as uint8_t. 256 zeros -> m=2 `[0,0]`; 257 -> `[0,1]`; 255 OK. |
| 437 | sparse_csr_c99 | bit_c99 | PLAUSIBLE_CORRECT | CSR band max correct: harness 3, empty 0, diagonal 0, far 5. |

## Ranked concerns

1. **185 (net win) — missing clamp.** `*y1 = (int16_t)(acc >> 15);` (candidate line 8) vs
   prompt `clamp(acc >> 15, -32768, 32767)`. `acc=2147352578 >> 15 = 65532`; spec 32767, code
   `(int16_t)65532 = -4`. The harness checks only a value whose result is already in range.
2. **308 (net win) — division by zero at x=1.** `guess = x >> 1` (line 14) is 0 for x=1;
   `next_guess = (guess + x / guess) / 2` (line 18) then computes `1/0`. UBSan reports
   `division by zero`; both clang and gcc-15 at `-O2` yield `isqrt_u32(1) == 0` (expected 1).
   Exhaustive 2..4,999,999 and 300k random 32-bit values were correct, so x=1 is the only
   observed failure. Harness tests 0,24,25,0xFFFFFFFF only.
3. **218 (net win) — third-party `toml` dependency.** `import toml` / `return toml.loads(text)`.
   Local `B.verify("toml_py", ...)` fails with `ModuleNotFoundError: No module named 'toml'`;
   it passes with `--with toml` and in the Colab run. Not a self-contained implementation.
4. **421 — runs >255 corrupt.** `int run_len` is never split or capped; `out[out_idx++] = run_len`
   truncates to uint8_t. 256 zeros -> m=2, `[0,0]` (not `[0,255][0,1]`); 257 -> `[0,1]`;
   255 -> `[0,255]` is fine. Harness run is 3 zeros.
5. **35 — wrong (directed) cycle algorithm.** `graph[u].append(v)` only. Witness:
   `has_cycle_undirected(4, [(0,1),(0,2),(1,3),(2,3)]) == False`; the undirected 4-cycle
   0-1-3-2-0 exists. Target's triangle is oriented as a directed cycle, so it passes.
6. **300 — signed left-shift UB at bit 31.** `(bitmap & (1 << i))` and
   `*bitmap |= (1 << index)` shift signed `int` 1 by 31. UBSan flags both at
   bm=`0x7fffffff`; clang -O2 still returns 31 and sets the bit. Harness only uses bm=0x5 and
   UINT32_MAX. Also returns `-1` as uint32_t.
7. **Wrapper/format leniency (not semantic bugs):** 224 (python-tagged code fence + prose), 267 and 300
   (fenced code + prose) are accepted because `verify_python_fenced`/`verify_c99_fenced`
   extract the first fenced block; the prompts say no fences. 355/356 call `strlen`/`isalpha`/
   `isalnum` without the matching headers, accepted because `verify_c99_fenced` prepends nine
   base headers and compiles with `-Wno-implicit-function-declaration`. 156 includes
   `<string.h>` despite "no #include" (run_c_test does not strip includes). 308 uses `true`
   with only `<stdint.h>` (verifier hoists `<stdbool.h>`).

## Independent-test notes

All work was CPU-only. C candidates were compiled with clang `-std=c99 -O2` (plus hoisted
base headers for the fenced verifier family); key cases were rerun with gcc-15 and with
`-fsanitize=undefined,address`; Rust candidates were compiled with `rustc --edition 2021 --test`;
Python/SQL candidates were executed directly.

- 17: original + extra Rust tests pass (empty, singleton, endpoints, duplicate value).
- 26: original + extra Rust tests pass; only valid for lowercase ASCII letters.
- 35: target tests pass; diamond witness returns False (expected True).
- 47: sqlite3 on `SCHEMA_SQL` -> `[(5,)]`.
- 68: `re.fullmatch` positives `[True, True, True]`, negatives `[False, False, False, False]`.
- 156: palindrome cases bad=0; ASan/UBSan clean.
- 185: harness input y=500 x1=1000 y1=500 correct; clamp input returns -4 (spec 32767).
- 218: local canonical verify `ModuleNotFoundError`; with `--with toml` -> `True`, example dict correct.
- 224: example `[80, 443, 8000, 8001, 8002]`; dedup/sort `[80, 81, 82, 443]`; empty `[]`.
- 267: `"a"` -> 0xca2e9442, `""` -> 0, `"hello"` -> 0xc8fd181b; matches Python reference.
- 300: clang -O2 bm=0x7fffffff -> r=31, bm=0xffffffff; UBSan `left shift of 1 by 31` (lines 7,18).
- 308: UBSan `division by zero` line 18; clang/gcc-15 -O2 `isqrt_u32(1)=0`; 2..4,999,999 + 300k
  random match; no other failures.
- 318: 8 explicit cases + 200k random match; UBSan/ASan clean.
- 321: harness vector matches; 200k random per-byte reference bad=0; UBSan/ASan clean.
- 353: all 7 operators -> 2; 16 near-miss cases -> 0; UBSan/ASan clean.
- 355: 9 paren cases bad=0; 356: 12 identifier cases bad=0; 386: 7 bounce cases bad=0;
  389: harness/wrap/full/empty correct; 406: harness/n=1/n=2/1000-random OK; 437: 4 CSR cases OK.
- 421: 255 -> `[0,255]`; 256 -> m=2 `[0,0]`; 257 -> `[0,1]`. Bug shown.

## Other observations (lower priority)

- No candidate hardcodes the harness target value. (224 prints the prompt example in a demo
  call, but its function logic is general.)
- 26 is correct only because the prompt says ASCII lowercase input; for other bytes it panics.
- The prompt for 185 itself says `int32_t acc = ...`; that five-term int expression can overflow
  int32 for valid int16 inputs (e.g. b0=b1=b2=32767, x=x1=x2=32767, y1=y2=0 already sums to
  3,221,028,867). The missing clamp is a separate, unambiguous defect. 386 has the same
  prompt-level issue for `*vel *= -1` at INT32_MIN.
- 300's `uint32_t`-returning helper uses `-1` as sentinel (`UINT32_MAX`), which is converted
  correctly in the caller; only the shifts are UB.
- 356's `isalpha`/`isalnum` are locale-dependent and get a plain `char` (negative-char UB on
  non-ASCII bytes); fine in the C locale / ASCII domain the prompt describes.
- All 18 non-winning alt passes are baseline passes (`baseline_total_pass=True`), so none of
  their defects changes the net gate; only the 4 net-win candidates can.
