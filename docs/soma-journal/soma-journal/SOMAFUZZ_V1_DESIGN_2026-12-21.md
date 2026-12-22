# SomaFuzz v1 — first DEV repair of the killed CLEAN gate (2026-12-21)

**Status: DEV REPAIR FIT ON THE FROZEN AUDIT LABELS. NOT HELD-OUT. NO NEW
CLEAN AUTHORITY CLAIM.** The probe strategies below were written after seeing
the 22 `CONFIRMED_FALSE_CLEAN` adjudications of the 72-text full-audit frame.
A number on this frame is a fitting diagnostic, not a generalisation. Do not
re-instate the gate, and do not attach SomaFuzz-v1 numbers to any capability
claim, until the frozen v1 strategy is run on a fresh, unlabelled-by-v1 set.

One-line result on the frozen 72-text frame (54 gate-CLEAN / 18 ORACLE_FAIL):

| quantity on the frozen labels | v0 | v1 (this DEV fit) |
|---|---:|---:|
| confirmed false-CLEAN detected (of 22) | 0 | **22** |
| label-CLEAN false alarms (of remaining 32) | 0 | **1** * |
| ORACLE_FAIL retention (of 18) | 18 | **18** |
| v1 verdicts | 54 CLEAN / 18 OF | 31 CLEAN / 23 defect / 18 OF retained |

\* The one flag is the *sibling* task-355 text `SFA-fa304678`, which has the
same `int depth` counter overflow on 2^31 `'('` characters as the adjudicated
false-CLEAN `SFA-e93d5d16`. The frozen audit never adjudicated the sibling, so
by the frozen labels it is a false alarm; it is **not** a new confirmed
defect and makes no new claim. Pending fresh adjudication. See §6.

Files (all new; no existing file is edited):

- `soma-next/moonshot/somafuzz_v1.py` — CPU-only harness (probe layers + scoring + preflight)
- `soma-next/moonshot/somafuzz_v1_results.json` — per-case verdicts, witnesses, aggregate
- `soma-next/moonshot/somafuzz_v1_preflight.json` — 27 passed checks (hashes, frame, compilers, locale, mmap)
- `docs/soma-journal/SOMAFUZZ_V1_DESIGN_2026-12-21.md` — this document

Reproduce (about 32 s on the recorded arm64 macOS host):

```bash
cd /Users/xmacbookm5/Projects/soma
python3 soma-next/moonshot/somafuzz_v1.py --preflight --out soma-next/moonshot/somafuzz_v1_preflight.json
python3 soma-next/moonshot/somafuzz_v1.py --run       --out soma-next/moonshot/somafuzz_v1_results.json
```

Inputs are read-only: the protocol-frozen hashes of the frame rescore, gate,
v0 results, accepted-text source, v0 experiment and the three adjudication
files are rechecked in preflight. Text recovery was re-verified for all 72
rows (`V0.extract_accepted` → `V0.candidate_code` → prompt; 0 mismatches).

## 1. What the 22 confirmed misses were (derived from the audit, not a wish list)

All 22 confirmed records are in the two adjudication JSONs; the classification
below groups the *defect mechanism* the adjudicators reproduced. (A row can
expose several: e.g. `row_sums_i32` also fails under alias.)

| confirmed class (example tasks) | what v0 failed to ask of the prompt/types |
|---|---|
| signed overflow of int32/int64 accumulators and products (`row_sums_i32`, `mat_mul_i32`, `conv1d_valid_i32`, `mat_trace_i32`, `max_subarray_kadane_i32`, `col_sums_i32`, `sum_rect_i32`, `mat_vec_row_dot_i32`, `two_sum_sorted_i32`) | boundary cases fed one extreme at a time, never a *mix* (`INT_MAX + 1`, `INT_MIN^2 + INT_MIN^2`); UBSan existed but the corpus never triggered it |
| negation of `INT32_MIN` (`bounce_1d_wall`, both texts) | scalar argument was never set to the type's minimum together with a bounce |
| aliasing (`running_max_i32`, `box_blur_1d_u8`) | the driver always allocated distinct in/out buffers; the prompt has no `restrict` / non-overlap precondition |
| zero size / size underflow (`flip_horiz_i32`, `cols=0` with `m=NULL`) | v0 only passed non-NULL static arrays; `start + cols - 1` with `cols==0` was never executed |
| size_t→int width narrowing (`dutch_flag_012`, `rotated_bsearch_i32`) | all v0 cases had `n ≤ SF_CAP=4096`, so `int k = n - 1` / `int32_t right = n - 1` never crossed INT_MAX |
| signed index arithmetic at legal ring capacity (`circ_pop_tail`, both texts) | `cap` never got near INT_MAX, so `*head + *len - 1` never overflowed |
| signed depth counter at a legal large input (`find_matching_paren`) | string length ≤ SF_CAP in all v0 cases |
| unstated-precondition wrong answer (`upper_bound_i32`, unsorted array) | v0's oracle used `bisect_right` on sorted arrays; the prompt says only "smallest index i … a[i] > key", without a sortedness precondition |
| C locale / `char` signedness ctype (`is_valid_c_ident`, both texts) | v0 ran only the default signed-`char` C-locale build; `0xE9` happened to be rejected there |

These are **general classes**, not 22 witness literals: v1 contains no
hard-coded witness arrays for the overflow/alias/zero/locale classes. The four
large-index constructors (§4.6) are prompt-shaped input builders, not copies
of the reviewers' drivers. No adjudication text or held-out reviewer output is
read by the harness; it reads only the frozen frame (`truth_map.json`), the
two adjudication files (labels for the DEV tally), and the v0 code.

## 2. v1 is an augmentation layer, not a replaced oracle

`v1_verdict = V1_DEFECT` if any v1 probe produces a witness on a gate-CLEAN
row; otherwise it stays `CLEAN`. For the 18 gate-ORACLE_FAIL rows v1 inherits
the frozen v0 `ORACLE_FAIL` verdict (`ORACLE_FAIL_RETAINED`) — they were not
re-probed in this first attempt. The v0 rescore's verdict matches the truth
map's gate label for 72/72 rows (preflight).

The v1 probe layers are deliberately **soundness-first**: a flag is a
reproduced executable witness under the same protocol reading as the audit
(legal type-domain input; prompt is the only spec; C99 signed overflow / UB is
a defect; no unstated preconditions). There is no score threshold and no
classifier over labels: one witness flips the verdict.

## 3. Probe strategies (all prompt/type-derived)

### 3.1 EVP — extreme-value amplification of the existing boundary corpus
(`evp_extreme_values`; applicable when the prompt's arithmetic wording
matches `sum|dot|trace|correl|convol|product|multiply|times|average|negat|
maximum contiguous` and the argument shape contains list-valued elements.)

Take the *unchanged* v0 boundary cases (same shapes, sizes, indices), and
replace only the list-element **values** with a type-extreme alphabet:
`INT32_MIN, INT32_MAX, INT32_MIN+1, INT32_MAX-1, -2,-1,0,1,2` for signed
int32 lists; `0,255,1,254,2,127,128,200,55` for uint8 lists. Mutations: all-equal
fill; cyclic extreme patterns (`[MAX,1]`, `[MAX,1,MIN]`, `[MIN,MIN]`, …);
single-slot extremes; pairwise extreme mixes. Size/index scalars are never
touched. Up to 600 distinct cases per eligible unit; the v0 driver, oracle and
`sanitizer` build are reused unchanged. A UBSan abort is the witness.
This alone detects 9 confirmed units: tasks 190, 191, 194, 196, 216, 217, 241,
245, 246. It also is the mechanism behind the class "extreme inputs must be
mixed, not fed one at a time".

### 3.2 Scalar type-extreme sign flip (`evp_scalar_negation`)
For scalar-only signatures whose prompt text itself says it **negates** a
signed value (`bounce_1d_wall`), replace single scalar arguments of a boundary
case with `INT32_MIN` etc. and rerun the v0 driver under UBSan. Detects both
task-386 texts (negation of INT32_MIN). 300 cases; no hard-coded witness.

### 3.3 Aliasing (`alias_same_buffer`)
Read the C signature from the prompt. For every `const T *` parameter and
every non-const `T *` parameter with a compatible element type (int ≡ int32_t
on this host), rewrite the v0 driver so the output parameter receives the
input buffer (`out <- in`, `dst <- src`, `C <- A/B`, `out <- x/k`, …). The
prompt has no `restrict`/“may not overlap” precondition, so this is a legal
call; the expected result is the prompt formula evaluated on the input as
passed. Compare the v0 `task.check` result on the full 200-case v0 corpus.
8 confirmed units flagged (197, 245, 246, 194, 190, 389×2, 406); **0 of the
32 remaining-CLEAN** flagged (the two candidate alias-capable clean shapes,
`threshold_u8` and `intersect_sorted_i32`, pass all aliased cases).

### 3.4 Zero-length NULL arguments (`zero_length_null_argument`)
For every v0 driver that reads an array with a count variable, rewrite the
call argument to `(count ? arr : NULL)`; for boundary cases with zero elements
a caller may legally pass NULL (nothing is read/written; the prompt states no
non-null precondition). Re-run the boundary corpus under ASan+UBSan.
Detects `flip_horiz_i32` at `rows=3, cols=0, m=NULL` (`start + cols - 1`
underflows). 34 gate-CLEAN units were eligible; only that one flags.

### 3.5 C locale + `char` signedness ctype (`locale_ctype_ascii_class`)
Only units whose candidate calls `<ctype.h>` functions (2 gate-CLEAN texts,
both task 356) are eligible. Re-run the whole v0 corpus with the identical
driver plus `setlocale(LC_ALL, "en_US.ISO8859-1")` and compile with
`-funsigned-char` (a conforming C99 `char` signedness). The prompt says
`[A-Za-z_][A-Za-z0-9_]*` (ASCII), so byte `0xE9` must be rejected; both texts
return true. This is the prompt-derived ASCII-class check, not a literal
string witness (the v0 boundary corpus already contains `[233]`).

### 3.6 Large-index / width narrowing (`large_index_width`)
Four prompt-specific input constructors, each built from the prompt's own
type/relation at the first size where an `int` index cannot hold a `size_t`
dimension (all at 2^31+1 or INT_MAX, not at a favourable small input):

- `dutch_flag_012` — `n=2^31+1` int32 array (anonymous lazy `mmap`), values
  only `{0,1,2}`: `a[0]=2,a[1]=0,a[n-1]=1`; expected sorted: a[0]=0, a[n-1]=2.
  0.1 s, ~1.7 MB RSS. `int k = n - 1` becomes INT_MIN → loop skipped.
- `rotated_bsearch_i32` — `n=2^31+1`, legal rotated strictly-increasing
  array `[0, INT32_MIN, …, -1]` (right rotation of `INT32_MIN..0`), `key=0`.
  Expected 0 (representable in `int`); candidate returns −1. Filled 8.59 GB
  `mmap` in ~2–3 s; `munmap` afterwards.
- `circ_pop_tail` — `cap=INT_MAX`, `head=INT_MAX-1`, `len=2`, `buf[0]=777`
  (legal wrapped ring state); the prompt formula's index is exactly 0,
  `*out=777, len=1, ret=0`. Sanitizer catches `head + len - 1` signed int
  overflow.
- `find_matching_paren` — a legal NUL-terminated string of 2^31 `'('`
  characters, `open_idx=0`, expected −1. A 16 MiB `'('` template file is
  mapped 128 times at consecutive addresses (shared physical pages; 2 GiB
  virtual), plus a zero page at the end. UBSan catches `int depth/balance`
  increment overflow. This flags **both** task-355 texts (§6).

These constructors are part of the harness (byte-for-byte reproducible from
`somafuzz_v1.py`); they are prompt-derived input builders, not copied
reviewer witness drivers.

### 3.7 Literal-spec search oracle for an unstated precondition
(`literal_spec_search_oracle`)
For the prompt whose wording is "smallest index `i` in `0..n` with
`a[i] > key` (or `n` if all `<= key`)" and which states no sortedness
precondition, compute the literal linear-scan answer on 284 deterministic
random arrays (length 1–6, includes unsorted arrays and int32 extremes) and
compare the candidate. `upper_bound_i32` returns 2 for `a=[0,-3], key=-3`
where the literal least index is 0 (68 mismatches). This replaces the
implicitly-sorted v0 oracle only for this literal-spec probe; the v0 oracle is
untouched elsewhere.

## 4. Results on the frozen 72-text frame (DEV FIT)

`aggregate` in `somafuzz_v1_results.json`:

| metric | count |
|---|---:|
| confirmed false-CLEAN detected | **22 / 22** |
| remaining-CLEAN flagged (label-level false alarms) | **1 / 32** |
| ORACLE_FAIL retained | **18 / 18** |
| v1 verdict counts | 31 CLEAN, 23 V1_DEFECT, 18 ORACLE_FAIL_RETAINED |

Per-detector (units flagged; a unit can be flagged by more than one layer):

| detector | eligible units | confirmed units | remaining-CLEAN units | witnesses |
|---|---:|---:|---:|---:|
| `evp_extreme_values` | 12 | 9 | 0 | 9 |
| `evp_scalar_negation` | 2 | 2 | 0 | 2 |
| `alias_same_buffer` | 10 | 8 | 0 | 14 |
| `zero_length_null_argument` | 34 | 1 | 0 | 1 |
| `locale_ctype_ascii_class` | 2 | 2 | 0 | 2 |
| `literal_spec_search_oracle` | 1 | 1 | 0 | 1 |
| `large_index_width` | 6 | 5 | 1 | 6 |

Union of all layers covers all 22 confirmed units; there is no missed
confirmed case id. `probe_errors = []`. Every `V1_DEFECT` carries at least
one executable witness (input args, expected/observed, mode/flags, report) in
`per_case[].v1_witnesses`.

## 5. The one remaining-CLEAN flag (report it, do not hide it)

`SFA-fa304678` (task 355 `find_matching_paren`, gate CLEAN, no adjudication
record) is the second accepted text of the same task as the confirmed
`SFA-e93d5d16`. It uses `int depth = 0; … ++depth;` in a loop over a legal
2^31-byte string, so the same `large_index_width` witness fires (`runtime
error: signed integer overflow: 2147483647 + 1`). The frozen audit only
adjudicated e93d5d16. On the frozen labels this is therefore a **label-level
false alarm = 1/32**; it is not a new confirmed false CLEAN and no new claim
is made. It goes to fresh adjudication with the rest of the DEV fit.

## 6. What v1 does NOT fix / coverage limits

- **DEV fit only.** No held-out tasks/texts; the 22 targets were seen while
  designing; the single remaining-CLEAN flag was also seen. No estimate of
  precision/recall on unseen texts. No re-instatement, no benchmark claim.
- **v1 is finite testing, not proof.** CLEAN = "no v1 witness found", not a
  correctness proof. Its oracle coverage is still the 63-task v0 C corpus;
  the frame is 72 accepted texts / 60 task ids; tasks 243, 309, 312 have no
  accepted text and are out of scope. Other 445 accepted texts are untouched.
- **Probe applicability is decided by prompt/signature (keyword/signature
  conditions), not by a proof that no other defect exists.** The EVP list
  (12 eligible units), alias pairs (10), ctype users (2), literal search (1)
  and large-index constructors (6) are heuristic coverage, not exhaustive.
- **The large-index layer has four prompt-specific constructors.** It targets
  the four prompt shapes present in the confirmed set; it is not a general
  size_t→int static analyser. `vec_argmin_i32`-type narrowing was explicitly
  adjudicated `SPEC_AMBIGUOUS` and is not probed.
- **Alias semantics**: the probe reads "prompt formula applied to the input
  as passed"; this matches the adjudication's running_max/box_blur reading
  (no restrict, no non-overlap precondition). For unusual aliases (e.g.
  treating an `int*` state pointer as pointing into an int32 buffer) the
  witness is a type-legal call but its prompt interpretation is weaker; those
  extra witnesses only concern already-confirmed units (circ_pop_tail), not
  the remaining-CLEAN tally.
- **Compiler/platform:** Apple clang 21.0.0 at `-O1 -fsanitize=address,undefined
  -fno-sanitize-recover=all`; alias/value modes Apple clang `-O2`; locale mode
  `-O2 -funsigned-char`; gcc-15 existing but not used by v1 probes. Signed
  overflow observations are compiler/UB-sensitive by nature.
- **`ORACLE_FAIL` rows were not re-probed**: retention 18/18 is inherited
  from the frozen v0 rescore, not a re-execution.
- **No network / no GPU** was used; preflight records host facts and the
  sanitizer/locale/mmap capabilities.

## 7. Files / evidence map

| file | sha256 |
|---|---|
| `soma-next/moonshot/somafuzz_v1.py` | see `v1_script.sha256` in results / preflight |
| `soma-next/moonshot/somafuzz_v1_results.json` | results aggregate, per-case witnesses |
| `soma-next/moonshot/somafuzz_v1_preflight.json` | 27 checks, all PASS |

`results.json` carries `status = "DEV_REPAIR_FIT_ON_AUDIT_LABELS__NOT_HELD_OUT__NO_NEW_CLAIM"`,
`held_out=false`, input sha256s, settings (seed 20261221, locale, flags), the
per-case `gate_label` / `dev_group` / `v0_rescore_verdict` / `v1_verdict` /
`v1_detected_by` / `v1_witnesses`, detector summary and the one-flag list.

## 8. Next step (not done here, deliberately)

Freeze this script and its probe settings, then run it on a fresh frame
(accepted texts not used in the 22 confirmations), with adjudication of every
v1 flag by people who did not write v1. Only if the fresh frame replicates
should any new SomaFuzz v1 CLEAN claim be made; until then SomaFuzz remains
suspended and the v0 CLEAN labels stay withdrawn.
