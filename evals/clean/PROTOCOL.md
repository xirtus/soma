# Clean Bench v1 run protocol (frozen 2026-12-22, before any model has seen either split)

This file is fixed before the first model run. A change after any result is known needs a dated
amendment below that says why, and the run it affects is reported under both versions.

## Suite

- Dev: `evals/tasks/clean-v1-dev`, 32 tasks. Calibration and debugging only; never a claim.
- Held-out: 64 tasks, sealed, suite hash
  `blake3:9b4622f21aa4141264ae74689c0e863a9a9d6fb1e39c53ad6ab6f4260880d1dd`.
  It is handed to the runner privately, not through a public channel. A report on a suite with any
  other hash does not count.
- Family-free held-out subset (no matching function family in the lanes' C99 banks on branch
  `lanes/dsh-2026-12-22`): `ho-01 ho-02 ho-03 ho-14 ho-20 ho-21 ho-23 ho-28 ho-31 ho-32 ho-34 ho-35 ho-44
  ho-45 ho-46 ho-48 ho-51 ho-54 ho-57 ho-61 ho-65 ho-66` (22 tasks).

## Model and decoding

- Spine: `Qwen/Qwen3-1.7B`, revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` (the one in M-S1
  receipt `MS1-20261215-01`), bf16, or fp16 on hardware without bf16. Record the weight hash.
- Thinking off, set on the serving side (for example `enable_thinking=False` in the server's
  chat-template arguments). One user turn built by `soma-eval`'s own prompt; record its version from
  the report, and check a few raw replies hold no `<think>` block.
- Greedy pass: temperature 0, seed 0, `--max-tokens 2048`, one answer per task.
- Sampled passes (for M-S2 below): temperature 0.8, seeds 1 to 4, same cap.
- Scoring: `soma-eval run` from branch `clean-bench/v1` or later, `--sandbox auto`. A pass needs all
  three hidden tests to run and pass. `forbidden`, `compile_error`, `timeout` and parse failures are
  fails.

## Step A: calibration (dev split only)

Greedy pass on the dev split. Gate: pass rate between 30% and 70% (10 to 22 of 32).
- Inside the band: go to step B.
- Outside it: report the number and stop. The suite gets easier or harder tasks in a new version
  (v1.1) before any held-out run. The held-out split is not touched.

## Step B: baseline (held-out)

Greedy pass plus the four sampled passes on the held-out split: 64 + 256 = 320 scored answers.
Report pass counts per pass, per task kind, and on the family-free subset. No claim attaches to the
baseline.

## Step C: arms, each against the step-B baseline on the same held-out split

1. **H1 Rust hygiene preamble** (the lanes' first choice, ported from SomaCleanroom v0.3 H1). The prompt
   gains exactly this text before the task, nothing else changes:

   > Before you answer, check: the code compiles on stable Rust 2021 with no external crates; the
   > signature is unchanged; every variable is initialised before use; empty inputs and the minimum and
   > maximum values of each integer type are handled; arithmetic that could overflow uses a wider type
   > or checked operations; and the answer is the whole `src/lib.rs`.

   KEEP if greedy H1 solves at least 5 more held-out tasks than greedy baseline, with exact one-sided
   McNemar p ≤ 0.05 on the paired task outcomes, and H1 is not worse on the family-free subset.
   Otherwise KILL.

2. **M-S2 Disagreement Organ** (Wave 1). Features from the greedy baseline answers: `h_mid` residual tap
   and logit-lens Jensen–Shannon surprise, as in `packages/soma-harness/soma/critic.py`. Fit on the 32
   dev tasks' answers from all five passes (160), choosing one threshold on dev alone. Then apply it,
   frozen, to the 320 held-out answers. Runs only if those 320 include at least 30 passes and at least
   30 fails. KEEP if it flags at least 50% of failing answers while flagging at most 10% of passing
   ones, grouped by task. Otherwise KILL.

Every arm writes a signed KEEP or KILL receipt (run id, spine revision and hash, suite hash, seeds,
hardware, compute time) and posts it on issue #70, KILLs included.

## Amendments

### Amendment 1 (2026-12-22, before any valid run)

Asked for by the lanes on issue #70, approved by Andreas. No model result on the current suite existed
when it was written; the only earlier number (4/32) was a 4-bit, unsandboxed diagnostic on the
pre-swap dev split and does not count.

- **Dev suite hash:** `blake3:62572767d1846fb93ef6de824fef34f03f1b3cd49fad68f1980b76115a9435be`
  (commit `149190e`). Reports on any other dev hash do not count for step A.
- **Weights:** the named revision in fp16 or bf16. Quantized weights (for example NF4) do not count.
- **Request timeout:** 300 s per request (`--request-timeout 300`).
- **Toolchain:** rustc/cargo 1.75.0 or later. Every dev and held-out reference passes, and every stub
  fails, under both 1.75.0 and current stable. Record the version in the report.
- **Sandbox on hosts without user namespaces or Landlock** (such as the Colab T4): `--sandbox none` is
  allowed for clean-bench suites only, because the `forbid_idents` gate in `verify.verify` runs for
  every answer whatever the sandbox. Conditions: the host holds no secrets on disk while scoring;
  every raw reply is kept (`--transcripts`) and published with the report so the run can be re-scored
  under a full sandbox; the report shows `sandbox: none` and cites this amendment. The 48 public
  tasks are not covered and still need a real sandbox.

### Amendment 2 (2026-12-22, after dev calibration, before any held-out answer)

The original spine, `Qwen/Qwen3-1.7B` revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, scored
7/32 (21.875%) on the dev split. That is below the 30–70% calibration band, so Step B was not run.
No held-out answer existed when this amendment was written.

The pre-registered dev scan already found two in-band small spines on the same dev suite hash and
settings. To avoid waiting for a new task set and without selecting on held-out outcomes, use
`Qwen/Qwen2.5-Coder-3B-Instruct` revision
`488639f1ff808d1d3d0ba301aef8c11461451ec5` as the spine for the v1 run. Its dev greedy score is
11/32 (34.375%), inside the band. `Qwen/Qwen3-4B` revision
`1cfa9a7208912126459214e8b04321603b3df60c` (dev 10/32 = 31.25%) is the fallback only. The original
1.7B calibration is retained in the record as a failed Step A, not erased or re-scored.

All other conditions above are unchanged. Before Step B, collect the four sampled dev passes for
the chosen spine (temperature 0.8, seeds 1–4) to form the 160-answer dev set used only to fit the
M-S2 threshold. That is a dev-only preparation and never a capability claim. The suite hashes
(dev `62572767…`, held-out `9b4622f2…`) and the held-out split are unchanged by this amendment.
