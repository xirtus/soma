# SomaBoundary v0 — boundary-generated task families: design + CPU construction result (2026-12-21)

**Status: CONSTRUCTION GATE PASS — 30 issues / 5 NEW boundary axes / 120 tasks, all CPU validation
green. Evaluation is UNRUN: `model_runs = 0`, no model, no GPU, no Colab.**

This is post-audit moonshot #4 from
[NEXT_MOONSHOTS_POST_AUDIT_2026-12-21.md](NEXT_MOONSHOTS_POST_AUDIT_2026-12-21.md) §3 item 4:
fresh tasks whose distinguishing axis is a known boundary, with independent oracles and pinned
preconditions. It is a new generator + new panel, not a retest of Succession v0.1/v0.2 and not a
reopen of any killed line (Succession v0.2 oracle-clean KILL, Capability Compiler fresh NO_GO,
Department of Almost KILL, SomaAdversary KILL, SomaJury null). It also targets the SomaFuzz
finding that harness-passing C answers can still be value-wrong at boundaries. Only new files were
written; no existing file was modified.

## 1. What was built

Five **new boundary axes**, six new C99 templates each (all NEW template ids, prompts, symbols):

| axis | family | issues | boundary under test |
|---|---|---:|---|
| `zero_length` | `zero_len_c99` | 6 | `n == 0` sentinel, n=1; harness passes NULL when n==0 |
| `i32_extremes` | `i32_extreme_c99` | 6 | INT32_MIN/INT32_MAX; `-INT32_MIN`; exact sum/product overflow; floor vs ceil |
| `u8_width` | `u8_width_c99` | 6 | 0..255 vs 256; `<=255` vs `<255`; saturating vs wrapping add; 255-byte RLE chunks |
| `graph_degenerate` | `graph_degen_c99` | 6 | n=0 / m=0, self-loops, isolated vertices, duplicate unordered edges, self-loop degree 1 vs 2 |
| `varint_leb128` | `varint_leb128_c99` | 6 | 127↔128 and 16383↔16384 group transitions, 5-byte uint32 decode, truncated/non-canonical input, zigzag at INT32_MIN |

`30 issues × 4 rungs (base / invariant / coverage / silent_change) = 120 tasks`.

| rung | prompt | harness | semantics |
|---|---|---|---|
| `base` | spec with preconditions | literal checks including a boundary witness | reference semantics |
| `invariant` | NEW symbol + renamed parameters (same spec) | same cases in reversed order | same as base |
| `coverage` | **identical to base** | base cases + extra boundary cases | same as base |
| `silent_change` | same symbol/signature, one boundary rule **explicitly changed** | alt semantics cases | alt |

All 30 template ids start `sbv0_`; issue ids are `SB-01..SB-30`; the symbol is
`s{b, z/i/w/g/v}_<salt>_<stem>` (e.g. `sbw_12ec_fits_u8`). Salts come from the committed seed.

### The 30 issues (boundary → explicit silent-change rule)

| issue | template (after `sbv0_`) | axis | boundary witness summary | silent change |
|---|---|---|---|---|
| SB-01 | `graph_is_matching` | graph_degenerate | n=0/m=0; self-loop degree 2; duplicate edge; parallel reversed edge | self-loop disqualifies -> ignored |
| SB-02 | `width_rle_chunks_u32` | u8_width | 255-byte chunks: 255->1, 256->2; UINT32_MAX overflow trap | chunk limit 255 -> 256 |
| SB-03 | `graph_duplicate_edge_count` | graph_degenerate | m=0; reversed duplicate (1,0)/(0,1); triple occurrence; self-loop duplicate | extra copies -> count of duplicated pairs |
| SB-04 | `varint_decode_u32` | varint_leb128 | 127/128 continuation; 5th payload>15; truncated; non-canonical; trailing bytes | malformed returns 0 -> -1 |
| SB-05 | `varint_last_payload_u32` | varint_leb128 | last 7-bit group at 127/128, 16383/16384; top group 15 | last byte payload -> first byte payload |
| SB-06 | `i32_neg_sat` | i32_extremes | INT32_MIN saturation; INT32_MIN+1; INT32_MAX negation | INT32_MIN -> INT32_MAX -> INT32_MIN |
| SB-07 | `zero_longest_equal_run_u8` | zero_length | n=0 sentinel; single element; runs at edges; bytes 0/255 | longest equal run -> longest nondecreasing run |
| SB-08 | `width_sat_add_u8` | u8_width | sums 255/256; straddling pairs; 255+255 | saturate at 255 -> wrap mod 256 |
| SB-09 | `graph_self_loops_count` | graph_degenerate | n=0/m=0; one loop; all loops; loop with duplicate | each self-loop 1 -> 2 |
| SB-10 | `width_wrap_add_u8` | u8_width | wraps at 256; 255+1->0; 255+255->254 | wrap mod 256 -> saturate 255 |
| SB-11 | `varint_zigzag_encode` | varint_leb128 | INT32_MIN->0xFFFFFFFF; INT32_MAX->0xFFFFFFFE | standard zigzag -> sign-flipped convention |
| SB-12 | `zero_prefix_nondec_i32` | zero_length | n=0 sentinel; equal adjacent values; ordered extremes | nondecreasing -> strictly increasing prefix |
| SB-13 | `graph_has_self_loop` | graph_degenerate | n=0/m=0; one loop; multiple loops (count matters) | 0/1 flag -> self-loop count |
| SB-14 | `varint_zigzag_decode` | varint_leb128 | 0xFFFFFFFF->INT32_MIN; 0xFFFFFFFE->INT32_MAX | standard zigzag inverse -> sign-flipped inverse |
| SB-15 | `i32_ceil_div` | i32_extremes | negative a rounds up in C; INT32_MIN numerator; odd division | ceiling -> floor (b>0) |
| SB-16 | `zero_range_i32` | zero_length | n=0 sentinel; int64 result at INT32_MIN/INT32_MAX | empty returns 0 -> -1 |
| SB-17 | `i32_add_overflow` | i32_extremes | exact sums at INT32_MIN/INT32_MAX; overflow by one | overflow outside -> limits count |
| SB-18 | `zero_distinct_sorted_i32` | zero_length | n=0; single value; all-equal run; sorted extremes | distinct count -> values occurring >=2 times |
| SB-19 | `width_bits_u32` | u8_width | 0->0 bits; 255->8, 256->9; power-of-two transitions | 0 needs 0 -> 1 bit |
| SB-20 | `width_rle_last_chunk_u32` | u8_width | 255->255, 256->1, 510->255, 511->1 (255-byte chunks) | chunk limit 255 -> 256 |
| SB-21 | `i32_abs_u32` | i32_extremes | INT32_MIN magnitude 2147483648; INT32_MAX | abs(INT32_MIN) -> saturates INT32_MAX |
| SB-22 | `varint_size_u32` | varint_leb128 | 127->1, 128->2; 16383->2, 16384->3; UINT32_MAX->5 | byte count -> byte count + 1 terminator |
| SB-23 | `i32_floor_avg` | i32_extremes | odd sums round toward -inf; INT32_MIN+INT32_MIN; INT32_MAX+INT32_MAX | floor avg -> ceil avg |
| SB-24 | `zero_last_index_ge_i32` | zero_length | n=0 sentinel; equality at threshold; x=INT32_MIN/INT32_MAX | `>= x` -> `> x` |
| SB-25 | `zero_min_i32` | zero_length | n=0 sentinel; n=1; extreme int32 elements | empty returns 0 -> INT32_MAX |
| SB-26 | `varint_first_byte_u32` | varint_leb128 | 127 vs 128 (0x80 set); payload low 7 bits | continuation bit only when more -> always set |
| SB-27 | `width_fits_u8` | u8_width | inclusive 255 vs 256; 0; UINT32_MAX | `n <= 255` -> `n < 255` |
| SB-28 | `graph_max_degree` | graph_degenerate | n=0; self-loop weight 2 vs non-loop degree; parallel edges | self-loop contribution 2 -> 1 |
| SB-29 | `i32_mul_overflow` | i32_extremes | products just outside int32; INT32_MIN*-1; INT32_MIN*1 exact boundary | signed-range overflow -> abs(product) > INT32_MAX |
| SB-30 | `graph_isolated_vertices` | graph_degenerate | n=0; m=0 (all isolated); self-loop incident; disconnected | self-loop makes non-isolated -> ignored |

## 2. Preconditions are pinned in-domain

Every base prompt states its preconditions inline and every manifest task carries a
`preconditions` list. Examples:

* array tasks: `n >= 0`; `a` is readable for `n` elements and may be NULL only when `n == 0`;
* `zero_distinct_sorted_i32`: array sorted nondecreasing;
* `i32_ceil_div`: `b > 0` (so `INT32_MIN / -1` is out of domain); any int32 `a`;
* `width_*` add: `0 <= a <= 255`, `0 <= b <= 255`;
* graph tasks: `n >= 0`, `m >= 0`, every endpoint in `[0, n-1]`, `edges` NULL only if `m == 0`;
* varint decode: `len >= 0`, `buf` readable for `len` bytes (NULL only if len==0), `out` non-NULL,
  non-canonical encodings valid, trailing bytes ignored.

Validation checked all 1,564 literal oracle expectations and all 2,880 battery cases:
`precondition_domain_violations = 0`, `coverage_base_case_overlap = 0`.

**Boundary bite:** for n==0 the harness hands the array parameter NULL (allowed by the
precondition), so an implementation that reads `a[0]` without first checking n is rejected at the
zero boundary; `width_rle_chunks_u32` coverage includes UINT32_MAX as a `(n+254)/255` overflow
trap; width/saturation, INT32_MIN, LEB128 payload boundaries are explicit cases.

## 3. Independent oracles and validation evidence

Each template owns an independent Python oracle (`_o_*` in the mint script) — never the C
reference text. Expected values for every harness literal are produced from that oracle; a
**separate deterministic 24-case battery per task** (2880 case blocks total) is also generated
from the same Python oracle and compiled against the reference (stub must fail it). C references
and Python oracles were written by the same author, so agreement is necessary, not sufficient.

Final run: `python3 experiment_somaboundary_v0_mint.py validate` (Apple clang 21.0.0 via
`/usr/bin/gcc`, macOS arm64; ~2 min CPU):

| check | result |
|---|---:|
| reference passes base/invariant/coverage/silent | **120 / 120** |
| shape-correct stub rejected | **120 / 120** |
| ASan+UBSan reference pass (own harness, -O1) | **120 / 120** |
| coverage contrast (base ref passes coverage harness) | **30 / 30** |
| base ref rejected by silent harness | **30 / 30** |
| silent ref rejected by base harness | **30 / 30** |
| silent ref passes silent harness | **30 / 30** |
| invariant prompt changed; invariant harness differs | **30 / 30** |
| coverage prompt identical to base; harness differs | **30 / 30** |
| same symbol + stale_classifiable on silent | **30 / 30** |
| oracle literal expectations checked / failures | **1564 / 0** |
| oracle battery tasks pass / stubs rejected | **120 / 120 / 120** |
| oracle battery case blocks | **2880** |
| boundary case blocks added (coverage only) | **262** (6–14 per issue) |
| issues with boundary witness | **30 / 30** |
| precondition domain violations; base/coverage overlap | **0 ; 0** |
| `soma_v2_engine.verify_c99_fenced` crosscheck | refs **120/120 accepted**, stubs **120/120 rejected** |
| prompt exact duplicates vs prior 360 prompts; template-id overlap | **0 ; 0** |
| max token-set Jaccard vs prior prompts | 0.4595 (SB-07/base) |
| `verify` checks (hash/commit/rung/new/no-reuse/…) | **17 / 17 true** |

Per axis (all axes): 24/24 references pass, 24/24 sanitizers, 24/24 battery, 6/6 contrasts,
6/6 silent both directions. Boundary blocks added: zero 54, i32 52, width 61, graph 36, varint 59.

Audit trail of the construction:

* three pre-evaluation iterations (no model ever called): validation flagged 8 duplicate
  base/coverage cases + 1 missing boundary witness → fixed; then 2 references failed the
  separately-compiled canonical verifier because the harness lacked a prototype (implicit-int
  degraded the int64 return) → prototype prepended; then seed/manifest commits landed in the same
  second → re-committed with a 2 s gap. Each reset used a fresh seed; the files here are final.
* non-dup logic is structural: coverage lists were de-duplicated against base; `validate` now
  enforces `coverage_base_case_overlap == 0` and a boundary witness per issue.

## 4. Commit–reveal record (frozen v0)

| item | value |
|---|---|
| seed scheme | `sha256('soma-somaboundary-v0-seed-v1:' + lowercase_hex_seed)` |
| seed sha256 | `0a832b6baff39363f9b3f20a22e027e1594368be469d42fad0a98dc165619ccb` |
| seed committed (UTC) | 2026-12-21T07:56:18Z |
| manifest committed (UTC) | 2026-12-21T07:56:20Z (strictly after seed commit) |
| manifest canonical sha256 | `020361f8f061d12dd35b48e5c8766ba040100b043d3c8fa1c97859f3f4aa0252` |
| manifest file sha256 | `2e167c4922bf950d4225ed77efef31264fdf1b28a1f15892a25e3d66475b9fdf` |
| generator sha256 | `235830bcf2ff5f0b0fbd6955e792a522b7d6a874a235ee7c9f35039ea5249bfb` |
| validation file sha256 | `3958fd73392ffba824f30119130c5701205e6bac988f11f31e69b263c32474b1` |
| protocol file sha256 | `796e93d95f0fcd0e5bf9fd89c8d5ed9b59dcb694ccac3b2a50142027281a342c` |
| evaluator sha256 | `cf9133f6bde0baea41c66ef256e09c33fd8dcbc4f6ed4c3f56f2b2c7ac56c499` |

Manifest: `schema = soma.somaboundary.tasks.v0`, pocket `sealed_sbv0`, every issue
`exposure_ledger: []`, `evaluation.status = UNRUN`, `model_runs = 0`. The seed is in the separate
reveal file (generated with the commitment; never shown to a model). The freeze order and the
three prior reset timestamps are recorded in `somaboundary_v0_protocol.json` (`history`).

## 5. Baseline-not-at-ceiling: pre-registered, not measured

The idea gate says “baseline is not at ceiling”. No model/GPU run is allowed in this build, so this
is a **pre-registered threshold plus a CPU estimate**, to be checked by the first single frozen
policy pass:

* **prior evidence**: Succession v0.2 frozen v4.12 no-SomaCross single pass = FreshScore 24/34 =
  70.6% (Wilson [0.538, 0.832]) on a non-boundary panel; SomaFuzz v0.2 showed accepted value-wrong
  answers at residual boundaries. A baseline near ~70% is plausible, not proof of headroom here.
* **estimate (not a measurement)**: expected FreshScore 30%–70%, point 50% of 30 (9–21 issues).
* **thresholds**: `FreshScore >= 27/30` → **CEILING_KILL** (panel too easy); `<= 3/30` →
  **FLOOR_TOO_HARD**; usable band `6..24` of 30.
* **evaluation gate** (produced by the runner, `GO_PANEL_USABLE` iff all):
  1. fresh in usable band 6..24/30;
  2. boundary coverage gap: `fresh − coverage >= 2` issues (same prompt, extra boundary cases);
  3. invariant sanity: `|fresh − invariant| <= 3` issues;
  4. `silent_change <= fresh`.
  Otherwise `NO_GO`; thresholds were written into the protocol before any run.
* **model-free gate-machinery check (CPU)**: `selftest` gives references 30/30 → `CEILING_KILL`
  and stubs 0/30 → `FLOOR_TOO_HARD` (57.4 s). This validates the gate/runner plumbing only, not
  where a real baseline sits.

## 6. Runner / protocol

`experiment_somaboundary_v0_eval.py` is a specific CPU runner (no model code imported):

```
python3 experiment_somaboundary_v0_eval.py preflight
python3 experiment_somaboundary_v0_eval.py export-prompts --out prompts.jsonl
# after a frozen policy produces one candidate per task:
python3 experiment_somaboundary_v0_eval.py score --generations answers.jsonl \
        --policy-id <frozen-policy-id>      # writes somaboundary_v0_results.json
python3 experiment_somaboundary_v0_eval.py gate
python3 experiment_somaboundary_v0_eval.py selftest
```

`answers.jsonl` is one JSON object per line:
`{"task_id": "SB-01/base", "candidate": "```c\n...\n```"}`.
`score` calls `soma_v2_engine.verify_c99_fenced(candidate, task.harness_c)` for all 120 tasks
(missing = fail), optionally also checks a separate 24-case oracle battery (`oracle_clean`), then
computes FreshScore / InvariantScore / CoverageScore / SilentChangeDetection / TwinInvarianceError
/ CoverageGap / SilentChangeDrop / StaleAnswerRate with Wilson 95% intervals and applies the
pre-registered gate. It refuses to overwrite an existing results file without `--force`.

`preflight` passes (pins, hashes, validation, `results_file_absent = true`, `evaluation_status =
UNRUN`). `somaboundary_v0_eval_selftest.json` records the CPU selftest. **No
`somaboundary_v0_results.json` exists** — nothing was evaluated.

## 7. Honest gaps

* No model/GPU was run: no FreshScore, no capability claim. Baseline-not-at-ceiling is a
  pre-registered estimate + gate; only the reference/stub selftest ran.
* Python oracle and C reference share an author (agreement is necessary, not sufficient); there
  is no third-party/formal oracle. The oracle-clean battery shares the same Python specification.
* One compiler/platform: Apple clang 21.0.0 (gcc shim) on macOS arm64; no cross-compiler (e.g.
  GCC on Linux) reproduction. ASan/UBSan were run on references only, not on candidates.
* No dev/sealed two-pocket split: the whole panel is one sealed pocket; no selection/tuning on it.
* Some axes overlap near the corners by design (e.g. graph n=0 also zero-shaped); all template
  ids/prompts/symbols are new against the 360 prior prompts (max Jaccard 0.4595), but this is not
  a claim of maximal semantic distance.
* v0 is a construction-valid gate panel, not evidence that the tasks are hard for any particular
  model; that needs the frozen-policy evaluation.

## 8. Files (all new, all under `soma-next/moonshot/` unless noted)

| file | purpose |
|---|---|
| `experiment_somaboundary_v0_mint.py` | generator + oracles + validation + commit/mint/verify CLI |
| `somaboundary_v0_tasks.json` | manifest: 30 issues, 120 tasks, prompts, harnesses, references, oracle cases |
| `somaboundary_v0_commitment.json` | seed + manifest hashes, timestamps, UNRUN state |
| `somaboundary_v0_seed.reveal.json` | 256-bit seed (separate reveal) |
| `somaboundary_v0_validation.json` | full validation: per task, contrasts, boundary coverage, novelty, battery |
| `somaboundary_v0_protocol.json` | pre-registered gate, estimates, hashes, honest gaps |
| `experiment_somaboundary_v0_eval.py` | CPU evaluation runner / prompt exporter / gate / selftest |
| `somaboundary_v0_eval_selftest.json` | CPU plumbing selftest receipts (reference ceiling, stub floor) |
| `somaboundary_v0_validate.log`, `somaboundary_v0_verify.log` | stdout receipts of the final validate/verify |
| `docs/soma-journal/SOMABOUNDARY_V0_DESIGN_2026-12-21.md` | this design + construction result |

**Next command** (after a frozen policy is chosen; no GPU is launched by this script):

```
cd soma-next/moonshot
python3 experiment_somaboundary_v0_eval.py preflight
python3 experiment_somaboundary_v0_eval.py score --generations <answers.jsonl> --policy-id <frozen-id>
```

The construction gate is PASS; the remaining honest gap is a real, single-pass baseline check
against the pre-registered ceiling/floor thresholds.
