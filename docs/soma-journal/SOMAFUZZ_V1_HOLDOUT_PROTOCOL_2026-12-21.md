# SomaFuzz v1 — fresh holdout protocol (v0.2 accepted C answers; CPU only)

**Status: PRE-RUN PROTOCOL, FROZEN BEFORE THE SINGLE LABEL-FREE v1 RUN.**
No truth claim. No adjudication has been done. No CLEAN authority is reinstated
and no gate claim is made. Blind adjudication is left to the lead.

This implements the §8 holdout design of `SOMAFUZZ_V1_AUDIT_2026-12-21.md` for
the frozen `somafuzz_v1.py`, with one documented difference: the frame is the
**pre-existing Succession v0.2 accepted-C census** (79 rows) rather than a new
generation. It is fresh in the only sense checked here — hash-disjoint from the
72-text dev frame — and the whole 79-row census enters, unfiltered.

## 1. Frame and unit (pre-registered; no cherry-picking)

- Source frame: every row of `candidates[]` in
  `soma-next/moonshot/somafuzz_v02_audit_results.json` (schema
  `soma.somafuzz.v02_audit/1`, created 2026-12-21T04:39:07Z). That is the
  complete set of accepted C answers audited by v0.2: **79 units**.
- Unit: one accepted answer row, `(task_id, sha256(candidate_code))`.
  79 units, 79 distinct task ids, **63 distinct candidate-code hashes**, 60
  distinct prompt hashes, 63 distinct `(prompt, code)` pairs.
- **16 duplicate text groups**: the same prompt and the same candidate code
  occur for a `base` row and its `coverage` row (e.g. SX2-01/base ≡
  SX2-01/coverage). They are kept as 79 units because the v0.2 audit defines a
  unit per task row, but report both unit-level and distinct-text-cluster
  counts. No unit is dropped. Group list is in the dataset
  (`duplicate_text_groups`).
- No sampling, no filter on prior verdict, no filter on family. Families:
  matrix_c99 17, color_pixel_c99 16, rle_hist_c99 15, math_int_c99 14,
  ringbuf_c99 11, graph_bfs_c99 6.

### Auxiliary prior labels only

The v0.2 oracle audit verdicts are carried as an **auxiliary comparison only**:
`CLEAN 66 / VALUE_WRONG 11 / TIMEOUT 2`. They are **not ground truth** — the
older prompt-derived oracle may be wrong. They are joined only after the v1
probes have finished; no probe, filter, or frame rule reads them. Nothing in
this package confirms or refutes those old verdicts.

## 2. Hash-disjointness from the dev frame and from v0.1

Computed over the frozen `private/truth_map.json` (72 dev rows, sha below):

| comparison (same hash kind) | overlap |
|---|---:|
| holdout candidate-code sha256 (63 distinct) ∩ dev `candidate_code_sha256` | **0** |
| holdout prompt sha256 (60 distinct) ∩ dev `prompt_sha256` | **0** |
| holdout candidate-code sha256 ∩ dev raw `text_sha256` (cross) | 0 |
| holdout raw answer sha256 ∩ dev raw `text_sha256` | 0 |
| holdout candidate-code sha256 ∩ v0.1 52-row audit candidate-code | 0 |
| holdout prompt sha256 ∩ v0.1 prompt sha | 0 |

*Naming note.* The v0.2 audit stores `text_sha256 = sha256(candidate_code)`.
The dev truth map stores `text_sha256 = sha256(raw accepted text)` and
`candidate_code_sha256 = sha256(candidate_code)`. The primary code comparison
is therefore code-vs-code (0 above), and additionally every cross is 0. We
checked both to avoid a hash-kind mismatch. Prompt hashes are sha256 of the
prompt text (the task JSON `prompt_sha256` field, recomputed 79/79).

The v0.1 audit's 52 rows are hash-disjoint from the dev frame and from this
holdout, but they are **not** part of this frame (kept separate; use would be a
new pre-registered frame). "Fresh" here means exactly: outside the 72-text dev
frame by hash.

## 3. Prompts, entry specs, code recovery (all 79/79 verified)

- Candidate code recovered from
  `.soma-colab-runtime/wave338-recovery/succession_v02_results.answers.jsonl`
  (`final_raw`, `pass == 1`) with `experiment_somafuzz_v0.py::candidate_code`
  (the same fenced-block extraction and `#include` stripping the audit used).
  `sha256(code)` equals the audit row `text_sha256` and the dataset
  `candidate_code_sha256` for **all 79**. The answers `pass` and the ledger
  `pass` agree for all 79. The raw answer hash (`final_raw_sha256`) is kept
  as provenance.
- Prompt, signature, entry function come from
  `soma-next/moonshot/succession_v02_tasks.json` by `task_id` (all 79 task
  records exist). `sha256(prompt)` equals the task JSON `prompt_sha256` for
  all 79; `signature` equals the first backticked signature in the prompt for
  all 79; `entry_function` occurs in the prompt for all 79. The prompt is the
  spec; `harness_c` is never used by the oracle and is stored only as a hash.
- **FuzzTask-compatible adapter.** `somafuzz_v1_holdout_runner.py` imports the
  frozen `experiment_somafuzz_v02_audit.py` read-only and calls its
  `build_tasks(tasks_doc, 80)` — the prompt-derived oracles/generators/drivers
  that produced the v0.2 audit corpus (seed 20261221, n_rand=80). It wraps each
  `AuditTask` in a `HoldoutTask` exposing only what the frozen v1 probes read:
  `tid` (0..78 in frame order), `name` (entry function), `proto` (signature
  + `;`), `body` (v0.2 driver body), `gen()` → the frozen 79-task v0.2 corpus
  unchanged, `check()` → the prompt-derived v0.2 oracle. No prompt text or
  signature is rewritten. v1's prompt-parameter parser therefore sees the
  unmodified v0.2 signature wording; its applicability on these shapes is part
  of the holdout result, reported as per-detector eligible counts.

## 4. Frozen v1 (no tuning, no edits)

- `soma-next/moonshot/somafuzz_v1.py` sha256
  `acecc0588733f32c80f713aaad375a2858f5bd5b9420376e47e2fb08236e295e`
  (v1_version `1.0.0-dev`), unchanged.
- Settings inherited verbatim: seed 20261221; EVP cap 600; scalar-EVP cap 600;
  literal-search 284 cases; large-index timeout 420 s; other probe timeouts
  90 s; `clang_san` = `-std=c99 -O1 -g -fsanitize=address,undefined
  -fno-sanitize-recover=all`; alias `clang_O2` = `-std=c99 -O2
  -Wno-implicit-function-declaration`; locale chosen by
  `pick_latin1_locale()` (recorded in the results).
- Seven detector layers, unchanged and in the same order as v1 `run_frame`:
  `evp_extreme_values`, `evp_scalar_negation`, `alias_same_buffer`,
  `zero_length_null_argument`, `locale_ctype_ascii_class`,
  `literal_spec_search_oracle`, `large_index_width`.
- The runner imports the frozen module by path and calls the same seven probe
  functions; it does not call the dev `run_frame`/`load_frame`. No dev
  adjudication or gate label is read by the probe path (preflight reads the
  dev truth map only to compute hash intersections).

## 5. Order of operations and freeze (before any v1 probe on the holdout)

1. `--build-dataset`: derive `somafuzz_v1_holdout_dataset.json` from the frozen
   sources; source hashes checked.
2. `--preflight`: all hash/identity/spec/disjointness/oracle checks; write
   `somafuzz_v1_holdout_preflight.json` (expected `status=PASS`).
3. `--freeze`: write `somafuzz_v1_holdout_manifest.json` with sha256 of the
   protocol md, runner, dataset, preflight, frozen v1 and every input, plus a
   canonical `commitment_sha256`. **Written before the run.**
4. `--run`: verify the manifest hashes still match, then run **exactly once**
   on all 79 units. The run does not modify the manifest; `results` records the
   pre-run and post-run manifest hashes and `run_started_utc` (which must be
   after the manifest `created_utc`).
5. `somafuzz_v1_holdout_results.json` + `SOMAFUZZ_V1_HOLDOUT_RESULT_2026-12-21.md`.

Any post-freeze edit to the protocol, dataset, runner, preflight or v1 is a new
frame/version, not a rerun of this one. Do not rerun after seeing the results.

## 6. Reporting — flags, not truth

- Per unit: `v1_verdict ∈ {V1_DEFECT, CLEAN}` (identical semantics to the
  frozen v1: `V1_DEFECT` iff at least one probe returns an executable witness;
  `CLEAN` = no witness in seven finite layers, **not** correctness).
  `v1_detected_by`, the witness records, per-detector eligible counts and
  probe errors are kept.
- **`U1`**: used here as the blind-handoff name for an **unadjudicated v1
  witness flag**. `U1-001..` covers exactly the units whose `v1_verdict` is
  `V1_DEFECT` (`u1_flag=true`). It is not a truth label; the lead assigns
  meaning after blind adjudication.
- Required auxiliary cross-tab, reported but not interpreted as truth:
  `v1_verdict` × {prior CLEAN 66, prior VALUE_WRONG 11, prior TIMEOUT 2}; also
  flagged counts at 79-unit and 63-distinct-text-cluster levels, and by family.
- We will not write "confirmed false CLEAN", "fixed", "precision", "recall",
  or a gate verdict: the prior labels are an old oracle's opinion and no
  adjudication exists yet. No new CLEAN authority.
- Any change after results = new protocol/holdout; report as inconclusive/fail
  if needed, never reuse this frame for another tuning round.

## 7. Blind adjudication (left to the lead; not performed here)

For every `U1` flag and a pre-registered sample (preferably all) of v1-CLEAN
units, blind reviewers get only prompt + candidate code + the v1 witness
input/expected/observed plus the task signature, and must independently derive
legality, the prompt-derived expected result, and the verdict. Reviewers must
not see the v1 verdict/detector name or the prior v0.2 verdict. Use a third
adjudicator for disagreements. Do not adjudicate against the old oracle as if
it were truth.

## 8. Known limits (stated before the run)

- The frame is a pre-existing v0.2 accepted-answer census, not newly generated
  after v1: "fresh" means hash-disjoint from the 72-text dev frame only.
- 79 units but 63 distinct texts: 16 `base`/`coverage` pairs are byte-identical
  (same prompt+code). Both unit-level and cluster-level counts are reported.
- v1 was fitted with the 72 dev labels in view; this frame carries no
  adjudicated truth. v1 is finite testing; signed-overflow findings are
  compiler/UB-sensitive and host-specific.
- The prior v0.2 oracle-audit verdict is an auxiliary opinion; its CLEAN rows
  are not proven correct, its VALUE_WRONG/TIMEOUT rows not proven wrong.
- No adjudication, no ground truth, no gate reinstatement in this package.

## 9. Frozen input hashes (sha256)

```
acecc0588733f32c80f713aaad375a2858f5bd5b9420376e47e2fb08236e295e  somafuzz_v1.py
f671d389b38738035e7b1208a7de7d50edced860edeceed4c030b49845b1b393  succession_v02_tasks.json
6df41e87518ea4857f30e521acc439e01b9e46c2fb2612cf22cd20fb676e6ba0  succession_v02_results.answers.jsonl
f2795836f966e71d74a31748888e05a13e7257afa2e3a2a04a94c665e2af74e7  succession_v02_results.ledger.jsonl
5ce5b42d9cc696127c73876cf7705dc7f3047b5da8a1a0e4a32d140e50a91864  somafuzz_v02_audit_results.json
999412b130ca3f95f50ef1d26a56f130732a619ec4daa50c03ea2401d2546f86  somafuzz_v01_audit_results.json
1f88addc5093dd4135851bb336f7991d3f35af53a05072ebcbde4903fad46c0a  succession_v01_tasks.json
10590b472aa5e88604395f38e7350d60030d9050f51146a1a461072dd0c09fb2  experiment_somafuzz_v02_audit.py
cd46a7ba37cd2a681bb68e7ca87b8219aebe88011098f43515db3f10964e6c0e  experiment_somafuzz_v01_audit.py
eedc364fcf731deb0b4ac6955e54e451878f401f9c67b180ef980917a513e1ab  experiment_somafuzz_v0.py
a00c1db22a66da70018ef8c0e6c81a995c67132e497931a6a7d2604255a92bbb  somafuzz_full_audit_2026-12-21/private/truth_map.json
f9cb6870bd547eb80b0d2b6dcd64ded8e2f697f60617f16f3806e60c747e3f30  somafuzz_full_audit_2026-12-21/private/adjudication_part1.json
85eac19750266cc3fb2c6a114229eca2d0ec781ed3a383c973f62a162e3ba915  somafuzz_full_audit_2026-12-21/private/adjudication_part2.json
```

Runner `somafuzz_v1_holdout_runner.py` sha256
`170050bf122e9fb743e27989b0a3e3879f775fe1d30c17e0816908f24c9629a3`
(hashes of protocol md, runner, dataset, preflight and v1 are also frozen in
`somafuzz_v1_holdout_manifest.json`).

## 10. Files

- `docs/soma-journal/SOMAFUZZ_V1_HOLDOUT_PROTOCOL_2026-12-21.md` — this document.
- `soma-next/moonshot/somafuzz_v1_holdout_dataset.json` — 79-unit frame
  (prompt, code, signature, task refs, hashes, provenance, auxiliary prior
  verdict).
- `soma-next/moonshot/somafuzz_v1_holdout_manifest.json` — pre-run freeze.
- `soma-next/moonshot/somafuzz_v1_holdout_preflight.json` — preflight checks.
- `soma-next/moonshot/somafuzz_v1_holdout_runner.py` — build/preflight/freeze/run.
- `soma-next/moonshot/somafuzz_v1_holdout_results.json` — label-free results.
- `docs/soma-journal/SOMAFUZZ_V1_HOLDOUT_RESULT_2026-12-21.md` — short result note.
