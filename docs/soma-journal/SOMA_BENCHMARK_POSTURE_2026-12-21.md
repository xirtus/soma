# Soma benchmark posture — 2026-12-21

**Colleague's question:** *Do we have a report of Soma on popular benchmarks comparing to base models 1:1?*

**Answer: No — no credible public-benchmark 1:1 comparison exists yet.** What we have is
two custom Soma task sets with raw, verifier-defined numbers (neither a public benchmark,
neither a capability claim), a withdrawn measurement gate, and legacy public-benchmark
wave runs that are not 1:1 and are not credible.

Chart: [SOMA_BENCHMARK_POSTURE_2026-12-21.svg](SOMA_BENCHMARK_POSTURE_2026-12-21.svg) ·
machine-readable data: [SOMA_BENCHMARK_POSTURE_2026-12-21.json](SOMA_BENCHMARK_POSTURE_2026-12-21.json)

![Soma benchmark posture — chart](SOMA_BENCHMARK_POSTURE_2026-12-21.svg)

**State at the 2026-12-21 handoff.** The frozen claim ledger (12:52Z) records capability
measurement as **closed**: no capability claim passes its original pre-registered gate,
and the independent stop/go audit returned `PASS_NO_CAPABILITY_CLAIM`. The post-freeze
reopening was limited to the pre-registered SomaCleanroom v0.2 cheap-kill line (1.5B,
3B and 7B attempts); it closed negative and the capability programme stays closed. A SomaCleanroom v0.3 hygiene draft
exists and is **UNRUN** — it is not a result.

---

## 1. What exists today

### 1.1 The quotable record — raw verifier numbers, not capability claims

| Item | What it is | Size | Status today |
|---|---|---:|---|
| **Succession v0.2** | custom "Twin Ladder" task set (rungs: base / invariant / coverage / silent_change; 8 families) | **136 tasks = 34 issues × 4 rungs** | raw harness FreshScore only; ledger R05; **NOT_PROMOTED** |
| **Succession v0.1** | predecessor Twin Ladder | 96 tasks = 24 issues × 4 rungs | raw harness only; oracle-clean withdrawn |
| **Succession v0** | first easy version | 48 tasks = 12 issues × 4 rungs | saturated; not evidence |
| **SomaCleanroom v0.2** | audited clean-room C99 task set (`PASS_WITH_CAVEATS`); fixed 4-task cheap-kill screen | **16 C99 tasks** | one 7B greedy 8/16, **descriptive only**; pre-registered replication failed; closed negative |

**Succession v0.2 — what the number is.** First pass `FreshScore 24/34 = 70.6%`
(Wilson 95% [0.538, 0.832]); Invariant 25/34, Coverage 24/34, Silent-Change 22/34;
95/136 tasks pass; one frozen v4.12 pass, no SomaCross; 894.1 s. Seven same-state runs:
**24, 25, 26, 24, 24, 26, 25 of 34 = 70.6–76.5%** (mean 24.86, sd 0.90 task) — run-to-run
harness variation is about one task. The post-audit gate assumed n=30 and required
≥24/30 = 80%; applied to the 34 issues, 24/34 is below it → **NOT_PROMOTED**. These are
**verifier-defined** numbers: what the test harness returned on its own tests. They are
**not** an independent semantic verdict and **not** a capability claim — ledger item R05
says exactly this.

**SomaCleanroom v0.2 — what the number is.** 16 C99 tasks; seed audit
`SEED_AUDIT_PASS_WITH_CAVEATS` (manifest 16/16, strict C99+UBSan, 95/95 declared
expectations, 3,566 property and 10,303 value assertions). Qwen2.5-Coder-1.5B greedy
1/4 → STOP; 3B greedy 1/4 → STOP; **Qwen2.5-Coder-7B-Instruct 4-bit NF4 greedy:
3/4 screen → 5/12 remaining → 8/16 (50%)**, descriptive only. The pre-registered fresh
replication (same tasks, T=0.2, top_p=0.95, seed 20261235) scored **0/4** on the
cheap-kill screen → **FAIL**; the remaining 12 were not run and the claim is closed.
8/16 is one unreplicated sample; the 8 wrong answers were 3 strict-C99 compile,
3 uninitialised-state and 2 boundary/wrap failures. Audit caveats include same-model
author/audit, finite tests, one platform, partial oracle independence — a seed can be
admissible without being a capability result.

**Succession v0.1 / v0.** v0.1's first harness pass was `FreshScore 17/24 = 70.8%`
(same status class: raw harness only). v0's 12/12 = 100% on all four rungs is a
saturated ceiling on 12 easy issues — not evidence.

### 1.2 Withdrawn — do not cite as evidence

- **The SomaFuzz CLEAN gate is withdrawn.** The 72-text label-blind audit found
  **22/54 gate-CLEAN labels false (40.7%)**. On a fresh v1 holdout, only **6/16 flags
  were valid** and **9/16 sampled v1-CLEAN texts were actually WRONG** (56%). Both
  gates are dead. The 63/63 false-rejection control was same-author, not independent.
  Do not pool the rates: 22/54 is a dev text census; 9/16 is a selected v1-CLEAN
  holdout sample.
- **Consequence: all SomaFuzz-gate-derived `oracle-clean` numbers are withdrawn.**
  Named examples: Succession v0.2 oracle-clean 16/34 (47.1%) and later 19/34 (55.9%);
  v0.1 oracle-clean; Capability Compiler oracle-clean; the SomaFuzz 63/63 control claim.
  They appear here only as withdrawal traceability — **never quote them as evidence**.
- Also withdrawn or killed in the ledger: Capability Compiler, Department of Almost,
  SomaBoundary, SomaJury, SomaAdversary, CL-02 fresh, counterexample repair pilot,
  SomaWitness prompt-repair, SomaSynth, the SomaCross promotion claim. Keepalive and
  same-state repeats are **NON-EVIDENCE** (variance diagnostics only).

---

## 2. Public-benchmark search — verified

Before this report existed, a search of `docs/soma-journal/` for
`HumanEval|MBPP|BigCodeBench|LiveCodeBench|GSM8K` found only planning/reference mentions
in two files (the Skill Factory curation plan and the TTCA moonshot notes) — no results.
Widening to the whole repo confirms **no BigCodeBench, LiveCodeBench or GSM8K result
exists**. No post-closeout public-benchmark run was found.

But the search is not empty. Earlier **legacy Soma wave experiments (2026-12-17/18)**
did run **HumanEval**, **HumanEval+** (EvalPlus) and **MBPP-sanitized**. They survive as
16 trajectory notes and 18 aggregate result JSONs under `docs/trajectories/notes/` and
`soma-next/moonshot/` — outside the journal and outside the frozen ledger. No per-task
outputs were found; only aggregate JSON.

| Legacy headline (internal wave label) | Base arm | SOMA arm quoted | Wave |
|---|---:|---:|---|
| HumanEval, 164 | 86/164 (52.4%) greedy | **150/164 (91.5%)** cascade | wave188 |
| MBPP-sanitized, 257 | 144/257 (56.0%) greedy | **213/257 (82.9%)** cascade | wave193 |
| HumanEval+, 164 | 72/164 (43.9%) greedy | **127/164 (77.4%)** cascade | wave233 / 243 |
| HumanEval, 164 | 85/164 (51.8%) greedy | 109/164 (66.5%) arm C | wave305 |

**These are not a credible 1:1 comparison.**

- **Unequal budget.** The quoted SOMA arm is a 1.5B Bo4 arm (up to 4 samples with
  feedback) plus a **1.5B→3B cascade** (up to 1 + 3×3 = 10 3B samples per remaining
  failure); the base is **one** greedy sample. The wave188 script itself shows
  `num_return_sequences=3`, temperature-0.55 retries, then a 4-turn 3B loop. That is a
  compute-regime comparison, not base-vs-Soma.
- **Single run, no seeds, no pre-registration record, no independent audit, no
  per-task receipts.** Only aggregate JSON was written. KEEP/KILL were self-declared
  wave labels in the experiment script; they are not claims in the ledger.
- **Matched single-shot arms do exist**, but are single-run and unaudited: HumanEval
  86→92/164 (1.5B greedy), MBPP-sanitized 144→144/257, HumanEval+ 72→75/164. That is
  the only like-for-like contrast the repo has, and it is not credible evidence.
- These waves **predate the Dec 20–21 verifier hardening and semantic audits** and were
  never rescored. They are not among the ledger's survivors (R01–R06); treat them as
  historical, not as evidence.

Full inventory: [Appendix A](#appendix-a--legacy-wave-inventory).

---

## 3. What a fair 1:1 experiment needs

A claim-bearing comparison must be **pre-registered, same-base, budget-matched,
multi-seed, executable-test, per-task**.

1. **Pre-register before generation**: benchmark name + version + hash + split, primary
   metric (pass@1), N tasks, seed list, exact prompt strings, decoding (T, top_p,
   max_new_tokens, stop), arm definitions, analysis, success/kill threshold. Store
   SHA-256. No "we'll analyse later".
2. **Same base model in both arms**: one checkpoint revision, tokenizer,
   quantization/precision and runtime. If the proposed Soma uses a second model or
   extra samples, that is a resource-level comparison and needs a **budget-matched
   baseline** (same samples/tokens/retries); do not label it "same base model".
3. **Same tasks**: the whole frozen benchmark split (or a pre-registered random subset
   drawn with a fixed seed). No post-hoc exclusions; report n and reasons.
4. **Same prompt and harness**: the official prompt template and scoring harness for
   both arms; the only difference is one declared, hashed Soma component. Never give
   the treatment extra test feedback, retries or hints the baseline lacks.
5. **Same budget**: equal sample/token/retry budget for the primary contrast; report
   cost per solved task.
6. **Same seeds, multiple seeds**: one pre-registered seed list used for both arms and
   all tasks; report per seed (e.g. 3–5 seeds at T>0; greedy may be an extra run).
7. **Public benchmark with executable tests**: official tests, sandboxed execution,
   pass/fail from the harness — no LLM judge, no self-grading, no oracle-clean label.
8. **Report per-task pass/fail** (every task × seed), all generations, all runs
   including failures/timeouts; pass@1 with paired CI, effect size, token/call cost;
   report negative results.
9. **No cherry-picking**: no best-of-N seed/run/prompt/model selection, no excluding
   hard tasks, no multiple-comparison mining; report every pre-registered contrast.
10. **Independent check**: someone who did not author the benchmark/harness runs or
    verifies scoring; archive code and receipts; contamination screen (public release
    date, prompt overlap, prior use in Soma prompt design).

What does *not* count: "best of 4 vs greedy", "cascade vs one shot", "we tried several
runs and picked the best", "harness says pass", "same task text but a different prompt".

---

## 4. Candidate public benchmarks

Public facts below are from the public dataset/harness documentation (accessed
2026-12-21). Local toolchain present: `gcc`/`clang`, `rustc 1.96.0`, `python3 3.15.2`.

| Option | Size / languages | Tests | Fit with our toolchain | Main risk |
|---|---|---|---|---|
| **HumanEvalFix** (HumanEvalPack) | 164 bug-fix tasks in each of 6 languages: python, cpp, go, java, js, rust (python+rust = 328) | official `test`; default prompt gives buggy code + tests (a docstring-only variant exists) | **highest**: rustc + Python available, tiny, CPU scoring cheap; no C config | HumanEval-derived (public since 2023) → contamination; prompt includes tests; no C |
| **BigCodeBench** | 1,140 tasks (Complete/Instruct), 139 libraries, ~5.6 tests/task; Hard = 148 | unit tests; official harness (Docker recommended) | low–medium: Python only; heavy dependency environment | Python-only; setup/env flakiness; expensive full run |
| **LiveCodeBench** | e.g. release_v6 = 1,055 problems (May 2023–Apr 2025; pinned releases v1…v6); code generation, self-repair, test-output and execution scenarios | official checker; pass@1 / pass@5; release-date windows for contamination control | medium: Python only in official harness; runner env; harder contest problems | possible floor for 7B; time-limit noise; no Rust/C in the official harness |

Also cheap, but not shortlisted: **HumanEval+ (164)** and **MBPP+ (399)** (EvalPlus,
stronger tests, Python only) — the old legacy runs used these; heavily contaminated
and old. Good for a quick harness sanity check, not a headline.

**Verdict for the first test:** HumanEvalFix (Rust config) — cheapest, full official
public task set, uses our rustc path, 164 tasks is small. LiveCodeBench has the best
contamination story for a later confirmatory run; BigCodeBench is the realistic
library-composition option once the dependency environment exists.

---

## 5. Minimal low-cost pilot — HumanEvalFix-Rust, 164 tasks

**Proposal only — UNRUN.**

- **Benchmark:** HumanEvalPack `rust` config (HumanEvalFix), all **164** tasks, pinned
  dataset revision + SHA. Official prompt: buggy code + tests (the standard
  `humanevalfixtests` variant; both arms get the same prompt).
- **Arms (one declared Soma toggle):** A = base checkpoint, official prompt, no Soma
  component. B = same checkpoint, same prompt, same decoding, plus one frozen Soma
  component (exact prompt delta / code hash recorded in the pre-registration).
  *If "Soma" as shipped includes the 1.5B→3B cascade or extra samples, this becomes a
  compute-matched two-arm pipeline test (equal sample/token budget), not "same base
  model vs Soma".*
- **Model:** one checkpoint both arms, e.g. Qwen2.5-Coder-7B-Instruct 4-bit NF4 (the
  SomaCleanroom v0.2 candidate), revision pinned. No model or GPU run here.
- **Decoding / seeds:** T=0.2, top_p=0.95, max_new_tokens=512, same both arms; three
  pre-registered seeds, same seed list both arms. **164 × 2 arms × 3 seeds = 984
  generations.**
- **Scoring:** official test code; `rustc --edition=2021 -O`; run the executable;
  exit 0 on all asserts = pass; compile/run fail or timeout = fail. No LLM judge.
- **Primary outcome / stats:** paired per-task pass@1 difference (Soma − baseline),
  averaged across seeds; paired bootstrap 95% CI and McNemar; per-seed and per-task
  matrix reported. (An illustrative simulation puts ~80% power at a ~+7pp paired
  effect for 164 tasks × 3 seeds under a Beta(2,2) task-difficulty model; underpowered
  for <5pp. Not a guarantee.)
- **Pre-registration:** dataset revision + SHA, exact prompts/hash, model revision,
  decoding, seeds, analysis and go/kill rule frozen before the first token.
- **Go/kill screen:** pilot is a screen only. Proceed to confirmation iff the 95%
  paired CI for (Soma − baseline) is > 0 and the pre-registered minimum effect is met.
  Otherwise STOP and report. Do not promote from the pilot.
- **Budget:** rough order 1–5 T4-hours at 7B 4-bit (Cleanroom: 91.1 s + 185.5 s for
  16 tasks → ~17 s/task → 984 × 17 s ≈ 4.7 h; **not measured**); CPU test scoring
  negligible.
- **CPU preflight first (0 CU):** download/hash dataset; confirm 164 rows; compile
  `canonical_solution` and run its tests; confirm `buggy_solution` fails; verify prompt
  lengths and the rustc harness. (The Succession evaluator already contains a
  `_run_rust` harness pattern.)

---

## 6. Communicating this honestly

**One-paragraph answer (safe):** "No credible public-benchmark 1:1 comparison exists
yet. On our custom Succession v0.2 task set (136 tasks / 34 issues) the raw harness
returned FreshScore 24/34 (70.6%); that is verifier-defined, not semantic, below our
80% gate and not a capability claim. SomaCleanroom v0.2 (16 audited C99 tasks) gave
one 7B 4-bit greedy sample of 8/16, descriptive only; the pre-registered replication
failed 0/4. Legacy HumanEval/MBPP wave numbers exist but are not a 1:1 comparison."

| Do not say | Why | Say instead |
|---|---|---|
| "Soma scores 91.46% on HumanEval" | legacy wave188 cascade arm vs one greedy base sample; single run, unaudited | "Legacy wave numbers exist but are not a 1:1 comparison." |
| "Soma reaches 70.6% on Succession v0.2" (unqualified) | harness/verifier-defined, below the 80% gate, not semantic | "on our custom task set the raw harness returned 24/34 (70.6%) — verifier-defined, not a capability claim" |
| "oracle-clean 19/34" (or 16/34) | SomaFuzz gate withdrawn | "withdrawn; do not cite" |
| "SomaCleanroom v0.2 proves capability" | 8/16 descriptive; replication 0/4 FAIL | "one unreplicated greedy sample; the pre-registered replication failed" |
| "Soma beats its base model by +X pp" | no credible 1:1 comparison exists | "a fair, pre-registered, same-base, budget-matched test is the next step" |

**Where claims stand (2026-12-21):** ledger frozen 12:52Z → capability measurement
closed, no capability claim passes its original gate, stop/go `PASS_NO_CAPABILITY_CLAIM`.
The post-freeze reopening was limited to the pre-registered SomaCleanroom v0.2
cheap-kill line → closed negative at 17:10Z → capability programme stays closed. Keepalive repeats
are non-evidence. A v0.3 hygiene draft exists **UNRUN**.

---

## Appendix A — legacy wave inventory

All rows are legacy (Dec 17–18), aggregate-only, single run, no per-task outputs found,
no pre-registration record, no independent audit. `verdict` is the internal wave
label, not a claim. Base and SOMA figures are fractions correct on the stated n.
Full numbers: data JSON → `legacy_public_benchmark_runs.runs`; raw files are in
`soma-next/moonshot/`.

| wave | benchmark (n) | headline (base → best SOMA arm) | internal verdict |
|---|---:|---:|---|
| 188 | HumanEval (164) | 86 → 150 | KEEP |
| 193 | MBPP-sanitized (257) | 144 → 213 | KEEP |
| 222 | HumanEval (164) | greedy 82 → Bo4 124 | KILL |
| 228 | MBPP-sanitized (257) | — → hybrid Bo4 174 | KILL |
| 233 | HumanEval+ (164) | 72 → 102 | KEEP |
| 234 | HumanEval+ (164) | — → cascade 126 | KILL |
| 236 | MBPP distillation | no full-benchmark score | KILL |
| 237 | MBPP-sanitized (257) | 148 → 175 | KILL |
| 238 | MBPP-sanitized (257) | 147 → 181 | KILL |
| 238_r002 | MBPP-sanitized (257) | 148 → 184 | KEEP |
| 239 | MBPP-sanitized (257) | 181 → 214 | KILL |
| 243 | HumanEval+ (164) | 99 → 127 | KILL |
| 303 | HumanEval[0:60] (60) | 46 → 52 | KEEP |
| 305 | HumanEval (164) | 85 → 109 | KILL |
| 309 | HumanEval[60:120] (60) | 23 → 34 | KILL |
| 310 | HumanEval[60:120] (60) | 23 → 38 | KILL |
| 313 | 100-task selective-accuracy suite | base acc 69.0% → selective 77.1% | KEEP |
| 314 | HumanEval[0:80] (80) | 50 → 65 (Bo4) / 58 (arm C) | KILL |

Trajectory notes: `docs/trajectories/notes/` (16 files mentioning HumanEval/MBPP).
Result JSONs (18): `wave188_humaneval_results.json`, `wave193_mbpp_results.json`,
`wave222_chord_results.json`, `wave228_mbpp_hybrid_results.json`,
`wave233_humaneval_plus_results.json`, `wave234_humaneval_plus_cascade_results.json`,
`wave236_mbpp_frontier_results.json`, `wave237_mbpp_frontier_eval_results.json`,
`wave238_mbpp_full_frontier_results.json`, `wave238_r002_results.json`,
`wave239_mbpp_cascade_results.json`, `wave243_humaneval_plus_selftest_results.json`,
`wave303_bug_lobotomy_results.json`, `wave305_humaneval164_results.json`,
`wave309_debate_results.json`, `wave310_lobotomy_bo4_results.json`,
`wave313_conformal_results.json`, `wave314_margin_cascade_results.json` — all under
`soma-next/moonshot/`.

---

## Sources

- [SOMA_CLAIM_LEDGER_FROZEN_2026-12-21.md](SOMA_CLAIM_LEDGER_FROZEN_2026-12-21.md) — R05, withdrawal list, reopen conditions
- [SOMA_CLOSEOUT_2026-12-21.md](SOMA_CLOSEOUT_2026-12-21.md) · [SOMA_CLOSEOUT_STOPGO_AUDIT_2026-12-21.md](SOMA_CLOSEOUT_STOPGO_AUDIT_2026-12-21.md)
- [SUCCESSION_V02_RESULT_2026-12-21.md](SUCCESSION_V02_RESULT_2026-12-21.md) · [SUCCESSION_V02_RERUN_VARIANCE_2026-12-21.md](SUCCESSION_V02_RERUN_VARIANCE_2026-12-21.md) · [SUCCESSION_V02_ORACLE_CORRECTION_2026-12-21.md](SUCCESSION_V02_ORACLE_CORRECTION_2026-12-21.md)
- [SUCCESSION_V01_RESULT_2026-12-21.md](SUCCESSION_V01_RESULT_2026-12-21.md) · [SUCCESSION_V0_RESULT_2026-12-21.md](SUCCESSION_V0_RESULT_2026-12-21.md)
- [SOMA_CLEANROOM_V0_2_REMAINING12_RESULT_2026-12-21.md](SOMA_CLEANROOM_V0_2_REMAINING12_RESULT_2026-12-21.md) · [SOMA_CLEANROOM_V0_2_REPLICATION_RESULT_2026-12-21.md](SOMA_CLEANROOM_V0_2_REPLICATION_RESULT_2026-12-21.md) · [SOMA_CLEANROOM_V0_2_CHEAPKILL_ATTEMPT3_RESULT_2026-12-21.md](SOMA_CLEANROOM_V0_2_CHEAPKILL_ATTEMPT3_RESULT_2026-12-21.md) · [SOMACLEANROOM_V0_2_AUDIT_RESULT_2026-12-21.md](SOMACLEANROOM_V0_2_AUDIT_RESULT_2026-12-21.md) · [SOMA_CLEANROOM_V0_2_FAILURE_ANALYSIS_2026-12-21.md](SOMA_CLEANROOM_V0_2_FAILURE_ANALYSIS_2026-12-21.md)
- [SOMA_CONSOLIDATED_HANDOFF.md](SOMA_CONSOLIDATED_HANDOFF.md) — latest state, 12:52Z–17:20Z
- Legacy: [wave188 note](../../docs/trajectories/notes/2026-12-17T07-58-00Z_wave188_humaneval_showdown.md) · [wave193 note](../../docs/trajectories/notes/2026-12-17T08-52-00Z_wave193_mbpp_showdown.md) · [wave305 note](../../docs/trajectories/notes/2026-12-18T16-28-00Z_wave305_full_humaneval164_pareto.md) · [wave243 note](../../docs/trajectories/notes/wave243-moonshot23-humaneval-plus-selftest-kill.md)
- External benchmark facts (accessed 2026-12-21): [HumanEvalPack dataset](https://huggingface.co/datasets/bigcode/humanevalpack) · [BigCodeBench README](https://github.com/bigcode-project/bigcodebench) · [LiveCodeBench README](https://github.com/LiveCodeBench/LiveCodeBench) · [BigCode evaluation harness docs](https://github.com/bigcode-project/bigcode-evaluation-harness/blob/main/docs/README.md)
