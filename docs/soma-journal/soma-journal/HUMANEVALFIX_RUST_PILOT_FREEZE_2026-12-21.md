# HumanEvalFix-Rust pilot — dataset freeze, local scorer, CPU preflight

**2026-12-21. Status: UNRUN model comparison.** No LLM was called and no
generation exists. This note records a pinned dataset, the frozen prompt/test
fields, a local CPU scorer and its oracle preflight only. Nothing here is a
capability claim or a Soma result. Proposed follow-on:
[baseline-calibration pre-registration draft](HUMANEVALFIX_RUST_PILOT_PREREGISTRATION_2026-12-21.md)
(a DRAFT; not yet an active registration).

Frozen data: [`humanevalfix_rust_2026-12-21/`](humanevalfix_rust_2026-12-21/manifest.json)
· scripts: [`scripts/humanevalfix_pilot/`](../../scripts/humanevalfix_pilot/README.md).

## 1. Dataset pin (confirmed)

| item | value |
|---|---|
| dataset | `bigcode/humanevalpack`, config `rust`, split `test` |
| pinned revision | `9a41762f73a8cb23bb5811b73d5aab164efcf378` |
| revision last modified | `2025-08-19T20:35:51Z` |
| file | `rust/test-00000-of-00001.parquet` (168,464 bytes) |
| file SHA-256 | `02570ed6a11d8801d26a9aae0db87cdc0fc6f4a7eb68adb3a9e37fb4f752da57` |
| rows | **164** (`table.num_rows == 164`) |
| task_ids | `Rust/0` … `Rust/163` in order, no gaps or duplicates |
| task_id list SHA-256 | `d0dddb83b9c3acbabc00ca610e7bdd01849313484399707b9752b7ca27b0ccb8` |
| all-rows canonical JSON SHA-256 | `43ffb66c710d3c9915d70c71e9573a236ebbeb5d1ae1d2ce2de0093410ae873a` |

Source URL:
`https://huggingface.co/datasets/bigcode/humanevalpack/resolve/9a41762f73a8cb23bb5811b73d5aab164efcf378/rust/test-00000-of-00001.parquet`.
The verified Parquet is kept at
[`rust_test.parquet`](humanevalfix_rust_2026-12-21/rust_test.parquet) so the
freeze can be rebuilt offline. The full manifest, including per-column digests
and per-row prompt hashes, is
[`manifest.json`](humanevalfix_rust_2026-12-21/manifest.json) (SHA-256
`457790530454491209572490745cb487b15a0a4f3f65fc64b1176ac5c92a9255`).

## 2. The exact prompt and test fields

The Parquet has 15 string columns: `task_id, prompt, declaration,
canonical_solution, buggy_solution, bug_type, failure_symptoms, entry_point,
import, test_setup, test, example_test, signature, docstring, instruction`.
All 164 rows are populated except that `import` and `test_setup` are the empty
string in every row; `example_test` is the literal four-character string
`None` in every row. Read the dataset's `prompt` field carefully:

* **`prompt` (164 rows, 85,028 chars)** is the *docs* variant
  (`humanevalfixdocs-rust`). It starts `fn main(){}\n…`, carries the docstring
  plus the buggy declaration, and contains **no tests**. It is **not** the
  prompt frozen for this pilot.
* **`test` (164 rows, 98,440 chars)** is the official Rust test field. Every
  row starts with `#[cfg(test)]\nmod tests {` and contains at least one
  `#[test]` assertion. It is frozen verbatim in
  [`tests_rust.jsonl`](humanevalfix_rust_2026-12-21/tests_rust.jsonl)
  (SHA-256 `bf0f5757bf5b5f8f9991f580a9ff678391ae2c28e2857ab0d2496b2d13967fe7`).

The pilot prompt is the official **`humanevalfixtests-rust`** task with
`--prompt instruct` (`with_docs=False`), reconstructed from
`bigcode-project/bigcode-evaluation-harness` commit
`8fc5bae6479c4fbbb28c3f8b644f6a15b3f3b5bd` (source hashes in the manifest):

```
prompt_base = "fn main(){}\n" + declaration
instruction = "Fix bugs in " + entry_point + "."
context     = prompt_base + buggy_solution + "\n" + test
prompt      = (context + "\n" + instruction + "\n\n" + prompt_base).strip()
```

This is one string per task (buggy code, instruction, official tests, and the
declaration repeated), with no chat template added. Frozen prompt file:
[`prompts_humanevalfixtests_rust.jsonl`](humanevalfix_rust_2026-12-21/prompts_humanevalfixtests_rust.jsonl)
— 164 lines, 242,605 prompt chars, 273,961 bytes, SHA-256
`73a7a95cc82f576944721a8c20fcd5b946e5a8577818b696aeb2f2ebde0e35d7`.
The `canonical_solution`/`buggy_solution`/`declaration` fields used by the
preflight are frozen in
[`solutions_rust.jsonl`](humanevalfix_rust_2026-12-21/solutions_rust.jsonl)
(SHA-256 `f8ede52353c692c12a9ab8f8c243f0c39c0af90ff8bddd993c2dac90b06dd617`).

## 3. Local scorer

[`scripts/humanevalfix_pilot/score.py`](../../scripts/humanevalfix_pilot/score.py)
takes JSONL predictions
`{"task_id":"Rust/0","generation":"<continuation after the prompt>"}` (all 164
task_ids exactly once) and writes a per-task pass/fail JSON.

* Assembly (default `--assembly direct`):
  `prompt_base + generation.rstrip()` → the official Rust declaration backfill
  → `"\n\n" + test`. It **does not** apply upstream
  `HumanEvalFixBase.postprocess_generation`'s `remove_last_block` cut; that cut
  is available as `--assembly upstream` only for comparison (see §4).
* Compile/run: `rustc --edition=2021 --test -O --color=never` with the three
  official Cargo.toml crates exposed via `--extern`:
  `rand 0.4.6`, `regex 1.13.2`, `md5 0.7.0` (plus their locked transitive
  crates; SHA-256 of `rust_deps/Cargo.lock` =
  `5d5d93ccea910822b8854e70dc880884b938cb244fe3c2597fd150b42af94fc7`). Cargo
  only builds the rlibs once (`prepare_deps.sh`); scoring is rustc direct.
  `--test` is required so `#[cfg(test)] mod tests` is compiled and the libtest
  binary runs the official tests.
* pass = compile exit 0 **and** test binary exit 0. Compile error, assertion
  failure, crash, timeout (300 s per task + the official +1 s outer kill) and
  missing prediction are fails. No LLM judge. Not a security sandbox.
* Output records `status` (`passed`/`compile_error`/`test_failure`/`timeout`/
  `missing`), both return codes, timings and an error excerpt per task.

The official upstream path uses the same tests through the
`Muennighoff/code_eval_octopack` metric (revision
`fee8e8d8ff689a4489e153233778dd36f865e7aa`) and `cargo check` + `cargo test`.
This local rustc runner is an adaptation, not the upstream runner. Harness
file hashes and metric hashes are pinned in the manifest.

## 4. CPU preflight and the three canonical failures — diagnosed

All 164 tasks were scored with the canonical and buggy continuations.
`*_seconds` below are wall times; no model was run.

| run (JSON in this directory) | assembly | canonical | buggy |
|---|---|---:|---:|
| first run, `…PREFLIGHT…json` | direct (after fix) | **163/164** — Rust/32 timeout | **0/164** (162 test_failure, 2 timeout) |
| recheck, `…RECHECK…json` | direct | **164/164** (Rust/32 passed this run, 25.5 s) | — |
| archive, `…UPSTREAM_ASSEMBLY…json` | upstream cut | 161/164 | 0/164 |

So a canonical **164/164 was achieved on the direct-assembly recheck**, but it
is not a stable property: see Rust/32. The earlier full run took 635.7 s total
because Rust/32 waited out the 300 s timeout; the recheck's canonical pass took
25.5 s.

The three original failures are not one kind of problem
([`…DIAGNOSTICS…json`](HUMANEVALFIX_RUST_PILOT_DIAGNOSTICS_2026-12-21.json)):

* **Rust/137 (compile_error, ours / upstream helper omission).**
  `canonical_solution` defines `RtnType`, `Any_to_f64`, `original_type` after
  the repaired function closes. Upstream `remove_last_block` starts at brace
  depth 1 and cuts at the first depth-0 `}`, deleting those helpers →
  `E0425: cannot find function Any_to_f64`. The `direct` assembly keeps them
  and passes. Rust/145 is the same story (`sum_of_digits` cut). Fix: do not
  apply that cut in the local scorer.
* **Rust/32 (timeout, official-test defect).** The official test uses
  `rand::thread_rng()` and Newton iteration. The canonical binary alone, in a
  20-run probe with a 2 s probe timeout, **passed 8 / timed out 12**; an
  earlier probe also produced
  `assertion failed: poly(&coeffs, solution).abs() < 1e-3`. With the official
  300 s timeout those hangs count as fail. Do not exclude it post hoc: keep
  all 164 in the primary denominator and report the flake.

The upstream-assembly archive records the pre-fix view: canonical 161/164
(Rust/32 timeout, Rust/137 + Rust/145 compile_error), buggy 0/164 (159
test_failure, 3 timeout — Rust/32, 123, 156 — and the two same compile errors).
All derived files quoted above are in this journal directory; their SHA-256s
are in `SHA256SUMS`.

## 5. Environment caveats

Freeze: Python 3.12.13, pyarrow 21.0.0 (via `uv run --python 3.12`), rustc
1.96.0. Scorer/preflight: system `python3` 3.15.2, rustc 1.96.0, arm64 macOS
27.0.1. Cargo lock produced on 2026-12-21 with the latest semver-compatible
versions; the official Cargo.toml has no lock, so today's upstream run would
resolve the same latest versions. This is a single-host, single-platform,
ARM64 result; f64/f32 and random behaviour may differ elsewhere. The two
`timeout` buggy tasks are real fails, not exclusions.

**Contamination caveat.** HumanEvalPack is public, MIT-licensed and derived
from HumanEval; its paper is arXiv:2308.07124 (2023). Prompts, tests and
solutions are on the public internet and likely in pretraining corpora. No
contamination screen has been run here, and no result from this pilot should
be treated as a capability claim or as a clean 1:1 Soma comparison. The legacy
HumanEval wave numbers in the repo are a different task/config and remain
non-evidence.

## 6. Reproduce

```bash
cd /Users/xmacbookm5/Projects/soma
uv run --python 3.12 --with pyarrow==21.0.0 python scripts/humanevalfix_pilot/fetch_freeze.py
bash scripts/humanevalfix_pilot/prepare_deps.sh
python3 scripts/humanevalfix_pilot/preflight.py
python3 scripts/humanevalfix_pilot/diagnose.py
# score: python3 scripts/humanevalfix_pilot/score.py --predictions preds.jsonl --out results.json
```

**Not done here:** any model choice/run, any Soma arm, any Soma delta, any
comparison, any capability test. The pre-registration is a draft only.
