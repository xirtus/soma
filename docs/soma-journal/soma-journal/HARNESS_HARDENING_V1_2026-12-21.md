# Harness Hardening V1 — proposed boundary tests for the SomaCross weak accepts

**Status:** new proposal artifact, 2026-12-21. **No frozen 448-task harness, eval item, result
JSON, or score was edited.** Nothing here is a new model run or a new benchmark score.
CPU-only validation.

New files (this proposal):
- [harness_hardening_v1.py](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/harness_hardening_v1.py)
  — machine-readable proposal: 7 task records with the added harness, expected values,
  observed-candidate outcome, rejection mode, and an independent reference implementation.
- [harness_hardening_v1_selftest.py](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/harness_hardening_v1_selftest.py)
  — small CPU self-test (reads the audit details, compiles/runs in temp dirs only).
- this report.

**Read-only evidence:**
[N1_01_SOMACROSS_ADDED_PASS_AUDIT.md](/Users/xmacbookm5/Projects/soma/docs/soma-journal/N1_01_SOMACROSS_ADDED_PASS_AUDIT.md)
(sha256 `fcaa1ac4…`) and its
[DETAILS.json](/Users/xmacbookm5/Projects/soma/docs/soma-journal/N1_01_SOMACROSS_ADDED_PASS_AUDIT_DETAILS.json)
(`b5297439…`);
[N1_01_SOMACROSS_CONFIRM_SEMANTIC_AUDIT.md](/Users/xmacbookm5/Projects/soma/docs/soma-journal/N1_01_SOMACROSS_CONFIRM_SEMANTIC_AUDIT.md)
(`e6dcfc7a…`) and its
[DETAILS.json](/Users/xmacbookm5/Projects/soma/docs/soma-journal/N1_01_SOMACROSS_CONFIRM_SEMANTIC_AUDIT_DETAILS.json)
(`9b471551…`). Task ids are the 448-item eval ids of
`experiment_n1_01_somacross_pilot.build_eval_items(B)`.

## Bottom line — honest counts

The “5 + 1” full-448 audit cases are **35, 185, 300, 308, 421** (weak) and **218**
(harness exploit). **6/6 can be rejected by some proposed addition**, but not all by
value assertions:

| proposed gate | task ids | count |
|---|---|---:|
| **added output-value assertions alone** reject the observed candidate | 35, 185, 308, 421 | **4 / 6** |
| only **UBSan** rejects (extra outputs still pass) | 300 | 1 / 6 |
| only **stdlib-import isolation** rejects (value tests still pass) | 218 | 1 / 6 |
| **any proposed addition** rejects | all 6 | **6 / 6** |

Separately, the confirmation-only weak case **332** (not one of the 5 + 1) is
**1/1 hardened**: it is rejected by a **strict C99 compile** (implicit `dfs` declaration /
conflicting types) and its `n=0` zero-length-VLA access is rejected by **UBSan**. Its extra
value assertions alone still pass. Total covered: **7/7**, but this is *not* a score change.

The CPU self-test passed **42/42 checks** locally (GCC 15.2.0, Apple clang 21.0.0 UBSan,
Python 3.15.2); it verifies both directions: candidate rejected by the proposed gate,
independent spec-derived reference accepted, and the frozen original harness still accepts
the candidate.

## Per-task added tests and expected results

The exact proposed harness source is in
[harness_hardening_v1.py](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/harness_hardening_v1.py)
(`HARDENED_HARNESS_<id>`). Original harnesses are reproduced there byte-for-byte from the
audit details (asserted by the self-test).

### 185 — `ringbuf_c99` — missing `clamp(acc >> 15, -32768, 32767)`

- **Add positive clamp:** `x=x1=32767, b0=b1=32767, x2=y1=y2=a1=a2=0`.
  `acc = 2·32767·32767 = 2147352578` (fits int32), `acc>>15 = 65532`.
  **Expected `y=32767`** and `x1=x2=y1=32767, y2=0`.
  Observed candidate: `(int16_t)65532 = -4`.
- **Add negative clamp:** `x=x1=-32768, b0=b1=32767`.
  `acc = -2147418112`, `acc>>15 = -65532`. **Expected `y=-32768`**, delays `-32768`.
  Observed candidate: `(int16_t)(-65532) = 4`.
- Both inputs stay inside the prompt's own `int32_t acc` (no prompt-level overflow; beware
  that other valid int16 inputs do overflow the prompt's expression — separate issue).
- **Rejected by value assertions: yes.** Selftest: candidate hardened rc=2, reference rc=0.
- Independent reference: cast to int32 before multiply, clamp, update delays.

### 308 — `math_int_c99` — `isqrt_u32(1)` divides by zero (`guess = x>>1 = 0`)

Added assertions: `isqrt(1)=1, 2→1, 3→1, 4→2; 8→2, 9→3, 15→3, 16→4;
0x7FFFFFFF→46340, 0x80000000→46340, 0xFFFFFFFE→65535;
4294836225→65535, 4294836224→65534`.
Observed candidate `isqrt_u32(1) == 0`; UBSan also reports division by zero at line 18.
- **Rejected by value assertions: yes** (hardened candidate rc=2, reference rc=0).
- Reference: 0..65536 binary search with `(uint64_t)mid*mid`.

### 421 — `rle_hist_c99` — runs >255 are not chunked (uint8 truncation)

- 255 zeros → `m=2 [0,255]`;
- **256 zeros → `m=4 [0,255,0,1]`** (candidate: `m=2 [0,0]`);
- **257 zeros → `m=4 [0,255,0,2]`** (candidate: `m=2 [0,1]`);
- 510 → `m=4 [0,255,0,255]`; 511 → `m=6 [0,255,0,255,0,1]`;
- `[7] + 256 zeros + [9]` → `m=6 [7,0,255,0,1,9]`;
- `n=0` → `m=0`; `[1,2,3]` → verbatim.
- **Rejected by value assertions: yes** (candidate rc=3, reference rc=0).
- Chunking note: the harness expects the canonical greedy 255 split. If the spec is read
  to allow any partition into chunks ≤255, use a round-trip decoder instead; it also
  rejects `[0,0]` and accepts the reference. (The prompt only says “max run 255”.)

### 35 — `py_alg` — undirected adjacency only stores `u→v`

- **Add undirected 4-cycle:** `has_cycle_undirected(4, [(0,1),(0,2),(1,3),(2,3)]) is True`
  (candidate returns `False`); mirror orientation `[(0,1),(0,2),(3,1),(3,2)] is True`.
- Disconnected triangle with `n=5` → `True`; 5-vertex forest path → `False`; `n=0, n=1`
  empty → `False`.
- **Rejected by value assertions: yes** (candidate AssertionError; reference = union-find
  passes).
- Selftest also confirms the original two assertions are still accepted by the candidate.

### 300 — `arena_alloc_c99` — signed `1 << 31` UB

Added output vectors (also check the updated bitmap):
`0x7FFFFFFF → (31, 0xFFFFFFFF)`, `0xFFFFFFFE → (0, 0xFFFFFFFF)`,
`0x55555555 → (1, 0x55555557)`, `0xAAAAAAAA → (0, 0xAAAAAAAB)`, `0 → (0,1)`.
**The observed candidate returns the correct outputs on all of these** (Apple clang
`-O2`): it is only the UB that is wrong. With
`-fsanitize=undefined -fno-sanitize-recover=all` it aborts with
`left shift of 1 by 31 places cannot be represented in type 'int'` (rc=-6); the unsigned
reference passes cleanly.
- **Rejected by output assertions: NO. Rejected only by the UBSan gate: yes.**
- gcc-15's UBSan runtime library is not installed on this macOS host; the CPU self-test uses
  Apple clang for sanitizer runs (gcc-15 for the recorded-style compile checks).

### 218 — `toml_py` — `import toml` third-party exploit

- **Self-containment gate before the candidate executes:** AST check that top-level imports
  are in `sys.stdlib_module_names` (finds `toml`) **and** a runtime import guard that
  raises `ImportError("harness: non-stdlib import blocked: toml")` **and** an isolated
  interpreter (`python3 -I -S`). The proposed guard source is `IMPORT_GUARD_218`.
- Added value cases (after the gate): empty/comment-only → `{}`;
  `flag = false` → `{'flag': False}`; `name = "a#b" # trailing comment` → `{'name': 'a#b'}`;
  two tables with quoted string and `-7`; quoted `"true"` and `""`.
- The candidate **passes the original harness when an ambient `toml` exists** (simulated
  with a shim exposing `loads`); the value-only hardened harness also passes it there.
  Locally the original fails `ModuleNotFoundError: No module named 'toml'`, as audited.
  **Only the import gate rejects it** (rc=1 at the guard). The independent stdlib-only
  reference passes the guarded isolated run.
- **Rejected by output assertions: NO. Rejected by import isolation: yes.**

### 332 — `graph_bfs_c99` — `dfs` before declaration; `n=0` zero-length VLA (extra, confirmation-only)

- **Strict C99 compile:** harness now supplies the `is_tree_undirected` prototype itself;
  compile with `-std=c99 -pedantic-errors -Werror=implicit-function-declaration` (do not
  pass `-Wno-implicit-function-declaration`). Candidate fails under clang and gcc-15
  (`conflicting types for 'dfs'`); reference passes. The recorded Colab gcc-15 run
  accepted the old harness (`rc=0`); Apple clang rejects the old harness too (`rc!=0`).
- **`n=0` memory-safety replay:** run `is_tree_undirected(valid_ptr, 0)` under
  UBSan/ASan; candidate has `uint8_t visited[0]` and accesses `visited[0]` → clang UBSan
  `variable length array bound evaluates to non-positive value 0` (rc=-6). For this replay
  the self-test injects only the missing `void dfs(...)` prototype (the strict gate above
  already rejects the declaration-order defect; statements unchanged). Reference clean.
- Also adds `n=1`→True, 2-vertex edge→True, 2-vertex no-edge→False (existing target has
  3-vertex tree/cycle only).
- **Value assertions alone do NOT reject** (candidate rc=0 with gcc-15); the gate is
  strict compile + sanitizer.
- **`n=0` return value is not asserted**: the prompt's “connected and has `n-1` edges”
  reads as false for `n=0`, but empty-graph convention is ambiguous. Such a harness must
  at minimum require memory safety; the prompt should pin `n=0` (or say `n>=1`).
- This case is from the confirmation audit, **not** one of the 5 + 1 full-448 cases.

## References and evidence caveats

- **No official reference solution exists for these 448 task ids.** The benchmark eval items
  carry only prompt + harness; the `reference_solution_c` fields in
  `succession_v0_tasks.json` belong to a different 48-task family and are not usable here.
  All references in the module are **independent, spec-derived** (`reference_is_official:
  false`), used only to validate that each hardened harness accepts correct behaviour.
- Original harness texts in the module equal the audit details `target` strings exactly
  (asserted). Audit details SHA-256s match the module provenance.
- `185` has a **separate prompt-level overflow**: the stated `int32_t acc = b0*x + …`
  expression can overflow for some valid int16 inputs. The added clamp vectors avoid that
  overflow so this proposal does not silently mix the two defects.
- `332` `n=0` is inside its stated `n<=32` domain; the audit classifies its VLA access as
  UB. The hardened harness checks memory safety, not an ambiguous return value.
- `421` exact split output is a proposal convention; see chunking note above.

## General recommendation

1. **Do not change old scores post hoc.** The frozen 448 harnesses are a fixed policy; the
   old 427/448 etc. numbers are verifier-defined only. Any hardened-v1 pass/fail must be a
   separate, explicitly post-hoc score.
2. **Add a standard “boundary battery”** to future harnesses: `x=0, 1, max`; signed-overflow
   edges (`INT32_MIN/MAX`, shifts by 31, `-INT32_MIN`); `n=0` / empty; exact
   255/256 run boundaries; negative values; delay-state checks. Random differential tests
   should complement these hand vectors.
3. **Run C boundary checks with UBSan** (`-fsanitize=undefined -fno-sanitize-recover=all`)
   and **strict C99** (`-std=c99 -pedantic-errors -Werror=implicit-function-declaration`,
   harness-supplied prototypes). `300`, `308`, `332` prove value tests alone miss UB.
4. **Enforce self-containment for Python** before execution: AST stdlib-only import check +
   import guard + `python3 -I -S`. `218` proves value tests alone miss third-party deps.
5. **SomaFuzz next:** independent oracles / differential and property tests (round-trip
   decoders, reference models, random boundary generators) rather than single hand-picked
   vectors.
6. **Weak-harness accepts are a benchmark-level policy issue**: report SomaCross as
   verifier-exploratory, not a validated capability gain; do not promote on the old gates.

## Reproduce

```bash
cd /Users/xmacbookm5/Projects/soma
python3 soma-next/moonshot/harness_hardening_v1_selftest.py
```

The self-test is CPU-only and writes only to temp directories. It prints 42 check lines and
an explicit summary; a successful run ends `ALL CHECKS PASSED — proposal validated on CPU;
frozen harnesses untouched.` (read-only use of audit JSON).
