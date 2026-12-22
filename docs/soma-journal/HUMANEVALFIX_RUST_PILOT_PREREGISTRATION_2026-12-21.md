# HumanEvalFix-Rust 1:1 pilot — baseline-calibration pre-registration (DRAFT)

**Status 2026-12-21: DRAFT, NOT AN ACTIVE REGISTRATION, UNRUN.**
No LLM generation has happened. This is the baseline-calibration half of the
pilot proposed in
[SOMA_BENCHMARK_POSTURE_2026-12-21.md](SOMA_BENCHMARK_POSTURE_2026-12-21.md).
It **does not define, name or invent a Soma arm**. Until the `[TO FIX]` fields
below are filled, the file hashed by the owner, and no change made after the
first token, no comparison is registered.

Frozen inputs are in
[`humanevalfix_rust_2026-12-21/`](humanevalfix_rust_2026-12-21/manifest.json);
the freeze, scorer and preflight evidence are in
[HUMANEVALFIX_RUST_PILOT_FREEZE_2026-12-21.md](HUMANEVALFIX_RUST_PILOT_FREEZE_2026-12-21.md).

## 1. What is calibrated; what is not claimed

The baseline calibration asks only: *what does the frozen base prompt + frozen
scorer produce on all 164 HumanEvalFix-Rust tasks for the registered sampling
plan?* It is descriptive infrastructure calibration, not a capability claim
and not a treatment effect. No Soma-vs-base contrast is pre-registered by this
draft. A Soma contrast would need a separate, pre-generation amendment that
declares the arm (§6) and a minimum effect; neither exists here.

Fixed inputs (already SHA-256 pinned; do not alter):

| input | frozen value |
|---|---|
| dataset | `bigcode/humanevalpack` rust config, split `test`, revision `9a41762f73a8cb23bb5811b73d5aab164efcf378` |
| source Parquet | 168,464 bytes, SHA-256 `02570ed6a11d8801d26a9aae0db87cdc0fc6f4a7eb68adb3a9e37fb4f752da57` |
| task count | 164 (`Rust/0`…`Rust/163`), no exclusions |
| frozen prompt | `humanevalfixtests-rust`, `--prompt instruct`, SHA-256 `73a7a95cc82f576944721a8c20fcd5b946e5a8577818b696aeb2f2ebde0e35d7` |
| frozen tests | raw dataset `test` field, SHA-256 `bf0f5757bf5b5f8f9991f580a9ff678391ae2c28e2857ab0d2496b2d13967fe7` |
| manifest | SHA-256 `457790530454491209572490745cb487b15a0a4f3f65fc64b1176ac5c92a9255` |

The prompt is the exact official `humanevalfixtests-rust` (with docs off)
template defined in the freeze note, including the buggy code and official
tests. The dataset's `prompt` column is the different docs variant and is not
used. **No chat template or instruction wrapper is added by default.** If the
chosen inference stack requires one, its exact prefix/suffix must be written
here, hashed and applied identically to every arm: `[TO FIX — or state
"none"]`.

## 2. Arm A — baseline (the only arm this draft defines)

One model checkpoint, single sample per task per seed, generated from the
frozen prompt. No Soma component, no sample selection, no retry, no test-loop
feedback.

| field | status |
|---|---|
| base model repo + checkpoint revision | `[TO FIX]` |
| tokenizer revision | `[TO FIX]` |
| precision / quantization | `[TO FIX]` |
| inference stack + commit | `[TO FIX]` |
| hardware, driver, other runtime settings | `[TO FIX]` |
| prompt wrapper / chat template | `[TO FIX — or "none"]` |

The posture names Qwen2.5-Coder-7B-Instruct 4-bit NF4 only as an example
candidate; **it is not selected here**. No model or GPU has been run.

**Proposed decoding (from the posture; must be frozen before the first
token):** temperature 0.2, top_p 0.95, max_new_tokens 512, sampling on.
Stop on tokenizer EOS; official Rust stop-word list is empty, so no extra stop
strings. Record every other sampler setting (`top_k`, repetition penalty, …)
as used. **Proposed seeds:** the three numeric seeds `[0, 1, 2]`; they must be
written to this file before any run and then used for every task. The
generation matrix is therefore **164 tasks × 3 seeds = 492 baseline
generations** (984 if a future two-arm comparison is registered).

Store every raw continuation verbatim (task_id, seed, text, token count, stop
reason, runtime settings, SHA-256 of the prediction file). No truncation
heuristics, code cleanup or manual repair beyond the scorer's fixed assembly.

## 3. Scoring (fixed)

Use
[`scripts/humanevalfix_pilot/score.py`](../../scripts/humanevalfix_pilot/score.py)
with its default `--assembly direct`, `--timeout 300`:

* `rustc --edition=2021 --test -O --color=never`, the official test field
  appended verbatim, and the three official Cargo.toml crates pinned by
  `rust_deps/Cargo.lock` (`rand 0.4.6`, `regex 1.13.2`, `md5 0.7.0`).
* `passed` iff compile exit 0 and the libtest binary exit 0. Compile error,
  assertion failure, crash, timeout or missing generation = fail. No LLM
  judge, no human adjudication, no retry on a failed score.
* **No `remove_last_block` cut in the default scorer** (the upstream cut drops
  Rust/137 and Rust/145 helper functions). `--assembly upstream` is diagnostic
  only. This local rustc runner is an adaptation of the official cargo
  metric, not the upstream runner.
* Score every task × seed once. Report all 164 task_ids, all statuses and all
  timeouts; no post-hoc exclusion.
* **Rust/32 is an official flaky test** (its test uses `rand::thread_rng()` and
  Newton iteration; canonical probe: 8 pass / 12 timeout in 20 runs). The
  primary baseline denominator stays **all 164**. A pre-declared secondary
  sensitivity may report the same statistics with Rust/32 removed (163
  tasks); it is descriptive only and never replaces the primary.

## 4. Analysis and stopping

Primary baseline output: per-seed pass@1 = passed/164 and the mean across the
three seeds, with a per-task pass count (0–3) and the full 164 × 3 pass/fail
matrix. Also report the status breakdown, token/call cost, the canonical
oracle ceiling and the gap to it, and every failure. A Wilson 95% interval per
seed is descriptive. No absolute baseline number is a capability claim.

Calibration succeeds only if all 492 rows have a status, the prediction and
result files have SHA-256s, and every registered output is reported. If not,
stop and report the failure rather than filling gaps. There is no pass
threshold for the baseline itself.

For any future two-arm comparison (after a separate pre-generation amendment):
paired per-task difference (treatment − baseline) averaged over seeds, paired
bootstrap 95% CI, McNemar, per-seed and per-task matrices, all runs including
timeouts. The posture's rule is: proceed to confirmation iff the 95% paired CI
is > 0 and a pre-registered minimum effect is met; otherwise STOP. **The
minimum effect is not set by this draft: `[TO FIX]`.** Do not promote from the
pilot.

## 5. What a Soma arm would have to be (not designed here)

This draft deliberately leaves the Soma arm blank: no name, prompt delta,
code, verifier, retry rule, extra-sample policy or sampling procedure is
defined. Before any Soma generation, its owner must file and hash:

1. **One declared toggle** — the exact Soma component (prompt delta and/or
   code/patch) with artifact SHA-256; a single declared difference from Arm A.
2. **Same base** — same checkpoint revision, tokenizer, precision,
   quantization and runtime. If a second model, extra samples, retries or a
   cascade is involved, it is *not* a same-base-model comparison: it becomes a
   compute-matched two-arm pipeline test with an equal sample/token/retry
   budget for the baseline, reported with cost per solve.
3. **Same inputs/budget** — same frozen prompt, tests, decoding, seed list,
   sample count per task and scoring pipeline; no test feedback, hints or
   retries the baseline lacks.
4. **Pre-registered before its first token** — the definition above plus the
   same analysis and go/kill rule, frozen by SHA-256; then all outputs kept
   and independently checked.

If no such Soma component exists, only the baseline calibration can run.

## 6. Freeze checklist (complete before any generation)

- [ ] model repo + revision · tokenizer revision · precision/quantization ·
      inference-stack commit · hardware
- [ ] exact prompt wrapper (or "none") · seeds · remaining sampler settings
- [ ] Soma definition (only if a contrast is intended) · minimum effect (only
      if a contrast is intended)
- [ ] run owner, independent verifier, UTC start time
- [ ] SHA-256 of this finalised file and the manifest recorded in the journal

**No LLM run, Soma arm, comparison or capability claim exists as of this
draft.** This file is a draft until the checklist is filled and its hash is
recorded before the first token.
