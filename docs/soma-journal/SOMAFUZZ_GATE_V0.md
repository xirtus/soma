# SomaFuzz v0 gate — reusable secondary acceptance gate for 63 C task oracles

**Date:** 2026-12-21. **Status:** new CPU-only gate packaging plus a batch
re-score. No model was called, no Colab/GPU was used, and no existing file was
modified.

New files only: this report,
[somafuzz_gate_v0.py](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/somafuzz_gate_v0.py),
and
[somafuzz_gate_v0_rescore.json](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/somafuzz_gate_v0_rescore.json).

## Bottom line

- [somafuzz_gate_v0.py](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/somafuzz_gate_v0.py)
  exposes `load_gate()` and `gate.check(task_id, answer_text) -> dict`. It runs
  the unchanged SomaFuzz v0 oracle corpus for the **63 covered C task ids of
  448** and, optionally, the original benchmark C harness verifier
  (`soma_v2_engine.verify_c99_fenced`, loaded verbatim without importing torch).
- **`clean` is True only when `harness_ok is True` AND `oracle_clean is True`.**
  Every other case has `clean=False`. A task with no oracle returns
  `verdict="UNVERIFIED_SEMANTICS"`, `clean=False`, `harness_ok=None`,
  `oracle_clean=None` — never clean.
- A CPU re-score of all **72 audited accepted texts** through this gate
  reproduces the saved v0 oracle verdicts exactly (72/72): **54 clean,
  18 oracle_fail, 0 harness_fail**. The 18 oracle failures are exactly the
  `harness_only_ok_but_oracle_fail` cases.

| gate outcome on the 72 audited accepted texts | n |
|---|---:|
| `CLEAN` — original harness pass AND oracle CLEAN | **54** |
| `ORACLE_FAIL` — harness OK but oracle not clean (`harness_only_ok_but_oracle_fail`) | **18** |
| `HARNESS_FAIL` | 0 |
| `HARNESS_UNVERIFIED` | 0 |
| `UNVERIFIED_SEMANTICS` | 0 |
| `OUT_OF_SCOPE` | 0 |

Oracle-fail detail: `VALUE_WRONG` **12**, `SANITIZER_ONLY` **3**, `TIMEOUT`
**2**, `CRASH_OR_INCOMPLETE` **1**. By scope: core five families 47 audited =
35 clean + 12 oracle-fail; the other 13 C task oracles 25 audited = 19 clean +
6 oracle-fail. All 72 original harness checks passed (`harness_ok` 72/72,
with the documented task-176 harness erratum applied). Saved v0 verdicts and
saved `value_fail_count`s both reproduce 72/72.

## API

```python
import sys
sys.path.insert(0, "soma-next/moonshot")   # or import from its package path
from somafuzz_gate_v0 import load_gate

gate = load_gate()          # seed 20261221, n_random 200, 30 s/run,
                            # clang -O2 + gcc-15 -O2 + clang ASan/UBSan (v0 defaults)
r = gate.check(175, answer_text)
r["verdict"]                # "ORACLE_FAIL"
r["harness_ok"]             # True
r["oracle_clean"]           # False
r["oracle_verdict"]         # "VALUE_WRONG"
r["clean"]                  # False
```

`gate.check(task_id, answer_text, verify_harness=True,
apply_harness_errata=True)` returns a JSON-serialisable dict:

| field | meaning |
|---|---|
| `verdict` | `CLEAN` / `ORACLE_FAIL` / `HARNESS_FAIL` / `HARNESS_UNVERIFIED` / `UNVERIFIED_SEMANTICS` / `OUT_OF_SCOPE` / `INVALID_TASK_ID` / `INVALID_ANSWER` / `GATE_UNAVAILABLE` |
| `clean` | `True` **iff** `harness_ok is True and oracle_clean is True`; never True otherwise |
| `harness_ok` | True/False from the original C verifier; `None` when not checked or no oracle |
| `harness_checked` | whether the original harness verifier was run |
| `oracle_clean`, `oracle_verdict` | whether / how the SomaFuzz oracle corpus passed (`CLEAN`, `VALUE_WRONG`, `SANITIZER_ONLY`, `TIMEOUT`, `CRASH_OR_INCOMPLETE`, `COMPILE_FAIL`, …) |
| `oracle` | compact audit details: `n_cases`, `n_boundary`, `n_random`, `value_fail_count`, `value_failure_examples`, sanitizer/timeouts/crashes, per-mode state |
| `family`, `name`, `n_cases` | task metadata and corpus size |
| `harness_error`, `harness_sha256`, `harness_errata_applied` | harness evidence; `text_sha256`, `seed`, `elapsed_s` |

`verify_harness=False` runs the oracle only and returns `verdict="HARNESS_UNVERIFIED"`
with `clean=False` (it is not an acceptance). `apply_harness_errata=False` uses
the raw prompt harness; for task 176 that gives `HARNESS_FAIL` even when the
oracle is clean, because the raw harness contains the known `0x95`→`0x97`
erratum and the canonical corrected benchmark eval item uses `0x97`. The gate
applies that single documented patch by default and always reports
`harness_errata_applied`. A module-level `check(...)` convenience uses a lazy
default gate. `gate.coverage()` reports the 63 task ids, families and corpus
sizes; `gate.covered(task_id)` tests membership.

Implementation notes: the gate imports the unchanged
[experiment_somafuzz_v0.py](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/experiment_somafuzz_v0.py)
for `build_all_tasks`, `load_prompt_specs`, `discover_modes`,
`cases_to_text`, `audit_candidate`, `extract_accepted` and the oracle
`task.check`; it does not duplicate the corpus generators or the task data.
It uses the v0 seed arithmetic `random.Random(seed*1000003 + tid)` and the
v0 build modes/verdict definitions. Generated corpora are cached per gate
instance; candidate compilation/run is not cached.

## How to integrate

1. **Oracle exists:** require **`harness_ok is True and oracle_clean is True`**
   (equivalently `verdict == "CLEAN"` and `clean is True`). Never accept on
   harness pass alone, and never map `None` to True.
   - `harness_ok is False` → reject (`HARNESS_FAIL`).
   - `harness_ok is True and oracle_clean is False` → reject/quarantine
     (`ORACLE_FAIL`); keep `oracle_verdict` and `oracle.value_failure_examples`
     as the witness for repair.
   - `verify_harness=False` → `HARNESS_UNVERIFIED`; not clean, not an acceptance.
2. **No oracle** (the other 385 task ids in 0..447, or any id outside 0..447):
   report **`UNVERIFIED_SEMANTICS`** (or `OUT_OF_SCOPE`), with `clean=False`.
   A harness pass on such a task stays provisional; do not relabel it clean.

```python
r = gate.check(task_id, answer_text)       # harness + oracle
accept = (r["harness_ok"] is True and r["oracle_clean"] is True)
if r["verdict"] == "UNVERIFIED_SEMANTICS":
    label = "UNVERIFIED_SEMANTICS"         # not clean
elif accept:
    label = "CLEAN"
```

This is a **secondary/diagnostic gate**, not a replacement for the original
harness or for the 448-task benchmark gate. It does not change the frozen
SomaCross results or any score.

## Scope limits (read these before using `clean`)

- **Coverage is 63/448 task oracles, C99 only:** the 50 core-family tasks
  (`bit_c99`, `vec_c99`, `sort_c99`, `matrix_c99`, `math_int_c99`) plus 13
  other C alt-pass task ids (`185, 267, 300, 318, 321, 353, 355, 356, 386,
  389, 406, 421, 437`), across 15 C families. Rust/Python/SQL/regex tasks
  and other C families are not covered. 60 of the 63 tasks had an accepted
  text in the v0 audit; tasks 243, 309, 312 have oracles but no accepted text
  there. Any other task id is `UNVERIFIED_SEMANTICS`.
- **Finite corpus, not a proof:** 13,494 distinct cases across the 63 tasks
  = 1,789 boundary + 11,705 random (seed `20261221`, `n_random=200`). A
  `CLEAN` verdict means no value mismatch against the hand-written Python
  oracle on these cases and no sanitizer report in the three v0 build modes.
  It is not a correctness proof; a failure is a concrete witness on a finite
  case list (a lower bound).
- **Timeouts are not value-wrong.** 315 and 316 stop at their first slow
  boundary case under the 30 s budget; a TIMEOUT verdict is non-clean but does
  not claim a value mismatch. Domain restrictions, oracle-author/control
  independence limits, and the absence of complexity checks are exactly those
  recorded in
  [SOMAFUZZ_V0_DESIGN_2026-12-21.md](/Users/xmacbookm5/Projects/soma/docs/soma-journal/SOMAFUZZ_V0_DESIGN_2026-12-21.md)
  and
  [SOMAFUZZ_CONTROL_V0.md](/Users/xmacbookm5/Projects/soma/docs/soma-journal/SOMAFUZZ_CONTROL_V0.md)
  (63/63 independent C references pass the unchanged v0 gate; same-author
  oracles remain a limitation).
- **Harness pass ≠ semantics clean; oracle clean ≠ proof of correctness.**
  The original verifier is the canonical `verify_c99_fenced` from
  [soma_v2_engine.py](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/soma_v2_engine.py)
  (identical function source, AST-loaded because the default CPU Python has
  no torch). Harness texts come from the v0 prompt-spec loader; the single
  task-176 erratum (`0x95u`→`0x97u`, see
  [T1_03_RESIDUAL_AUDIT.md](/Users/xmacbookm5/Projects/soma/docs/soma-journal/T1_03_RESIDUAL_AUDIT.md))
  is applied by default to match the corrected benchmark eval_items.
- **Not a full replacement gate.** No new benchmark score is claimed; the
  448-task frozen results are untouched.

## Batch re-score (72 audited accepted texts)

The v0 results file stores per-candidate `text_sha256` + source but not the
text. `load_audited_texts()` recovers the exact accepted text from
[n1_01_somacross_full448_results.json](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/n1_01_somacross_full448_results.json)
via `extract_accepted`, matching unique `(task_id, text_sha256)` pairs (72/72
unique matches), then calls `gate.check` with harness verification on each.
The summary JSON contains the per-candidate rows, `by_family`, `counts`,
scope/corpus sizes and input hashes.

| gate result | count |
|---|---:|
| audited accepted texts | 72 (60 tasks) |
| `clean` | 54 |
| `oracle_fail` (= `harness_only_ok_but_oracle_fail`) | 18 |
| `harness_fail` | 0 |
| `harness_ok` | 72 |
| saved v0 oracle verdict reproduced | 72/72 |

Failing candidates are the same 18 as the v0 design report: `VALUE_WRONG` 12
(175, 185, 211, 238, 242, 308, 311, 313, 406, 421 alt+baseline, 437),
`SANITIZER_ONLY` 3 (172, 173, 300 alt), `TIMEOUT` 2 (315, 316),
`CRASH_OR_INCOMPLETE` 1 (210). The two 421 candidates and the 300 pair share a
task id, so counts are by candidate text. No existing result was rewritten.

## Reproduction (CPU only, no model)

```bash
cd /Users/xmacbookm5/Projects/soma
python3 soma-next/moonshot/somafuzz_gate_v0.py --selftest
# oracle selftests 105/105; 63/448 task ids; 13,494 corpus cases;
# task 0 -> UNVERIFIED_SEMANTICS; task 448 -> OUT_OF_SCOPE
python3 soma-next/moonshot/somafuzz_gate_v0.py --smoke
# T168 CLEAN; T175 ORACLE_FAIL (harness_ok True, VALUE_WRONG);
# T176 CLEAN (corrected harness); T0 UNVERIFIED_SEMANTICS
python3 soma-next/moonshot/somafuzz_gate_v0.py --rescore \
    --out soma-next/moonshot/somafuzz_gate_v0_rescore.json
# 72 candidates, 313.6 s here; writes only the --out JSON (and temp dirs)
```

Also checked directly: `check(168, text, verify_harness=False)` returns
`HARNESS_UNVERIFIED` with `clean=False`, and `check(176, text,
apply_harness_errata=False)` returns `HARNESS_FAIL` while its oracle is CLEAN.
`--selftest` does no compilation; `--smoke` runs three real gate checks.

**Files / hashes.**

| file | sha256 |
|---|---|
| `soma-next/moonshot/somafuzz_gate_v0.py` (new) | `4d6f89ccff4a8ed617ad2569eeba29dfe26dbc43a792859e8342f8c4d13962e1` |
| `soma-next/moonshot/somafuzz_gate_v0_rescore.json` (new) | `951b668af4727fead28147e3d57cbc8f50f0679c3f48ef0cd7756151f8b8db3b` |
| `soma-next/moonshot/experiment_somafuzz_v0.py` (unchanged) | `eedc364fcf731deb0b4ac6955e54e451878f401f9c67b180ef980917a513e1ab` |
| `soma-next/moonshot/somafuzz_v0_results.json` (unchanged) | `a79b15b051e00dbcd56c917797d8b8cd5da83b063062e2bbff2f5df43351c983` |
| `soma-next/moonshot/n1_01_somacross_full448_results.json` (read only) | `e07fd96c3ce44fd36f236326d09f1f8cb38c413c69f2b7ec22070557cf84b164` |

*Diagnostic packaging only: no new model capability claim; the frozen 448
score is untouched.*
