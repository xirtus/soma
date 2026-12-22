# Succession v0.1 evaluator — runbook (96 tasks / 24 issues, mixed verifiers)

**Status:** evaluator implemented; CPU dry-run + import-level dry-run + per-kind
reference check pass. **No model or GPU run has been performed** (`evaluation.status =
UNRUN`, `model_runs = 0`).  The v0 evaluator, docs and logs are untouched.

Artifacts (all new):

| file | role |
|---|---|
| `soma-next/moonshot/experiment_succession_v01_eval.py` | runnable evaluator, one pass |
| `docs/soma-journal/SUCCESSION_V01_EVALUATOR.md` | this runbook |
| `docs/soma-journal/SUCCESSION_V01_EVALUATOR_DRY_RUN.log` | captured CPU dry-run / import-check |

Sealed v0.1 identities (verified by the preflight):

| field | value |
|---|---|
| `succession_v01_tasks.json` file sha256 | `1f88addc5093dd4135851bb336f7991d3f35af53a05072ebcbde4903fad46c0a` |
| manifest canonical sha256 (`manifest_sha256`) | `997c66b6a894a5dbd7d6d5c96a60fb1500ec5a7e4f9b5f6de0c609f1c73f116d` |
| seed sha256 (`sha256("soma-succession-v01-seed-v1:"+seed)`) | `719db81ef3ca090b8c9391c3c9a52646cd4d9dcd5565ceb71cfca04d86a523b9` |
| seed reveal file sha256 | `7008bdf2e653035c5422630b9a456434e083905773b221c375da02ed47f6336c` |
| generator (`experiment_succession_v01_mint.py`) sha256 | `9be6c0204f92e3ef6a25005c3691bb3969f0a2699ad2e98e9b3299c0e31f6d9c` |
| benchmark sha256 (same frozen v4.12 file) | `450571895658a5aa1a5def9357bd049b8f8470f993b61c0d3f9662e3013fbafa` |
| engine sha256 (hardened d89) | `d89ac6e63c33b85d065ea7b38839fcc0a138607e65e3d7d34d8afb285d99bba5` |
| v47 bundle sha256 | `99efe3bce9874a657dc9e8410c1c292ffb3adbbfad3889c701950f52bec88b79` |

Manifest: `schema soma.succession.tasks.v01`, **96 tasks / 24 issues** (`SX1-01..SX1-24`),
4 rungs each, `rung_counts` 24/24/24/24. Families: `math_int_c99`, `matrix_c99`,
`graph_bfs_c99`, `color_pixel_c99` = 5 issues each (20 tasks), `sql` = 2 issues (8
tasks), `bug_rust` = 2 issues (8 tasks). `max_new_tokens` by family: C 220, sql 160,
bug_rust 128 (read from each task; as in the benchmark, a routed-arm batch uses the max of its tasks' values). Verifier kinds: 80 `c99_fenced_harness`,
8 `sqlite3_query_harness`, 8 `rustc_test_harness`. Silents: 24
`stale_classifiable` (22 `same_symbol_as_base`, 2 same-schema SQL).

## What changed from v0 (policy is unchanged)

Still **policy `v412`**: 44-arm TF-IDF + embedding ridge router fitted only on the
existing 360 benchmark training rows, Stage-1 1.5B DoRA greedy + one 3-sample feedback
retry, Stage-2 3B 4-turn loop, `prepare_cascade` reconstructed bundle/tau/ALPHA rules,
no refit on successor prompts, no special-case family routing, one pass, no overwrite.
Verifier acceptance is now dispatched by `task["verifier"]["kind"]` using the **exact
logic of `experiment_succession_v01_mint.py`**:

* `c99_fenced_harness` (80): `soma_v2_engine.verify_c99_fenced(raw, task["harness_c"])`.
* `sqlite3_query_harness` (8): write `harness_py` to a temp `harness.py`, run
  `[sys.executable, harness.py]` with the raw candidate SQL on stdin (timeout 25 s);
  exit 0 == rows match.  The harness itself rejects ```` ``` ```` and empty input.
* `rustc_test_harness` (8): `candidate + "\n\n" + harness_rust` in a temp `t.rs`;
  `rustc --edition=2021 -O -A warnings -o t.out t.rs` (timeout 60 s), then run the
  executable (timeout 15 s); exit 0 == all asserts pass.

`_run_sql` / `_run_rust` are copies of the mint's functions (same flags, temp layout,
timeouts, error strings).  The benchmark's per-routed-arm `verify(arm, ...)` is not used.

Scoring is the same four unblended quantities + gaps over **n=24 issues**: FreshScore,
InvariantScore, Twin Invariance Error, CoverageScore, Coverage Gap, Silent-Change
Detection, Silent-Change Drop, each with numerator/24 and 95% Wilson interval; paired
base-vs-rung discordant cells + exact two-sided McNemar (= binomial) p;
`stale_answer_rate` over the 24 `stale_classifiable` silent issues (silent final answer
checked against that issue's base harness — same verifier kind: C, SQL, or Rust);
per-family descriptive counts for all six families (and `family_groups` marking the 4 C
families vs the non-C `sql` / `bug_rust` separately).  No blended score.

## Commands

CPU dry-run (default; no torch import, nothing written):

```bash
cd /Users/xmacbookm5/Projects/soma
python3 soma-next/moonshot/experiment_succession_v01_eval.py \
  --tasks soma-next/moonshot/succession_v01_tasks.json \
  --out   soma-next/moonshot/succession_v01_results.json
```

Import-level dry-run (same uv env as the v0 check; no model loaded):

```bash
cd /Users/xmacbookm5/Projects/soma
uv run --python 3.13 \
  --with numpy --with torch --with datasets --with scikit-learn --with transformers \
  python soma-next/moonshot/experiment_succession_v01_eval.py \
  --tasks soma-next/moonshot/succession_v01_tasks.json \
  --out /tmp/succession_v01_dryrun_notwritten.json --import-check
```

L4 GPU run — one pre-registered pass, from a flat directory holding the evaluator,
`experiment_wave338_soma_v412_corrected_benchmark.py`, `soma_v2_engine.py`,
`soma_v47_ternary_44skill.soma_cascade`, `teacher_carts/`, the 88 transitive helper
modules, and the v0.1 manifest/seed files.  Needs `gcc`/`cc`, `rustc`, Python sqlite3,
torch/sklearn/transformers and a CUDA GPU with bf16:

```bash
cd /content/succession_v01
python experiment_succession_v01_eval.py \
  --tasks succession_v01_tasks.json \
  --out succession_v01_results.json \
  --recovery-dir /content/succession_v01_recovery \
  --staging-dir  /content/succession_v01_staging \
  --yes-run-gpu
```

(Add `--flat-dir /content/succession_v01` if the script is not in the flat directory.
`--policy` accepts only `v412`; SomaCross is not implemented.)

**Expected runtime on an L4: ~10–20 min wall** (the 448-task v4.12 receipt was 1641.7 s
= 27.4 min; 96 tasks is ~21% of that generation work, plus `prepare_cascade`, two model
loads, and the extra `rustc`/sqlite verifier compiles; allow more for a cold HF cache /
first-time model download).  Progress lines are prefixed `[SUCC-V01]`.

The GPU run refuses to overwrite an existing `--out` or `<stem>.preregistration.json`.
There is no auto-resume (one pass; a crashed run is left for audit, not silently
re-rolled).

## Pre-registration and outputs

Written after `prepare_cascade` (bundle sha known) and **before the first generated
token**: `<out stem>.preregistration.json` (also embedded in the result) with `run_id`,
`registered_utc`, evaluator version; manifest file + canonical sha256; seed reveal file
sha + recomputed seed sha and scheme; `policy_id` `v412`, script sha256, benchmark sha,
engine sha; bundle path/sha/manifest sha/version/44 arms/fp16 list, v47 + teacher sha;
decode settings (per-family `max_new_tokens`, stage-1 greedy/retry, all four Stage-2
turns); router config (360 rows, lam=0.005, no refit, no special-case routing); verifier
by kind; environment (python, torch, CUDA device, dtype, gcc, rustc, git if any); counts;
UTC.

For `--out succession_v01_results.json`: result JSON (pre-registration, run, `scoring`,
`ledger`, artifacts, limitations); `.ledger.jsonl`; `.answers.jsonl`; checkpoint after
Stage-1; checkpoint after every Stage-2 turn (and `stage=complete`); `.preregistration.json`.
Each ledger row adds: `task_id`, `issue_id`, `rung`, `family`, **`verifier_kind`**,
`pass` (0/1), `verify_error_class`, `verify_error`, `routed_arm`,
`routed_arm_stage1`, `routed_arm_stage2`, `path` (`greedy`/`retry`/`stage2`/`none`),
`path_detail`, `stage1_pass`, `attempts`, `tokens_generated`, `seconds`,
`raw_answer_sha256`, `raw_answer_text_clip`, `old_base_harness_pass`,
`old_base_harness_error_class`, `stale_classifiable`.  `verify_error_class` now also
covers `compile_error`, `nonzero_exit`, `timeout`, `no_rustc`, `verify_exception`.

## Validation already done (CPU only; no model/GPU)

* `python3 experiment_succession_v01_eval.py` → **PREFLIGHT OK** (exit 0): manifest
  canonical/file sha, seed sha, seed reveal file sha, generator sha, benchmark/engine/v47
  sha, 88 flat helper modules, policy markers, gcc + rustc present.
* `uv run ... --import-check` → **IMPORT CHECK OK: ARMS=44 train_rows=360 labels=0..43
  verify_c99_fenced=soma_v2_engine helpers=present; no model loaded.**
* Using the evaluator's own dispatch (same functions used in the run) on all 96
  reference solutions: **96/96 accepted** (80/80 C, 8/8 SQL, 8/8 Rust); negative
  controls (`SELECT 1`, rust `stub_rust`, empty C, fenced SQL) all rejected.
* `--yes-run-gpu` without CUDA refuses (exit 1) before writing anything.
* Captured output: `docs/soma-journal/SUCCESSION_V01_EVALUATOR_DRY_RUN.log`.

## Caveats

* Still a small sealed batch: 24 issues × 4 rungs, 5 issues per C family and only 2 each
  for sql / bug_rust — Wilson intervals are wide and per-family counts are descriptive.
* The router is the frozen v4.12 router fit on the 360 existing benchmark training rows
  only (not refit; no family special-casing); acceptance always uses the task's own
  verifier kind and harness.
* Stale-answer rate applies to all 24 `stale_classifiable` silent twins (22 same-symbol
  plus 2 same-schema SQL), using the silent-run final answer (accepted answer if it
  passed, otherwise the last tested candidate) against the base harness.
* Do not pool v0.1 with the 448 score and do not blend the four quantities.  A same-run
  448 baseline would be a separate dev-only run.
* First pass consumes the sealed set: no re-roll, no alternate policy selection.
* Pinned hashes are the files as of 2026-12-21; the preflight fails rather than silently
  evaluating a different manifest/policy.
