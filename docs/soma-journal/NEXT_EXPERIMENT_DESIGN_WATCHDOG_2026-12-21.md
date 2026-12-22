# NEXT EXPERIMENT DESIGN — SomaExact: a sealed, total-domain, exact-equivalence panel

**Date:** 2026-12-21 ~13:00Z (written after the SomaFuzz v1 holdout FAIL at 12:47Z and the
12:52Z close-out). **Status: DESIGN ONLY — UNRUN.** No model was called, no GPU/Colab session
was touched, no keepalive driver was read or altered, no issue comment was made, and no
existing file was edited. Two new files were created besides this one: a throwaway CPU
preflight script and its receipt (§5).

This design meets the close-out's reopen conditions
([`SOMA_CLAIM_LEDGER_FROZEN_2026-12-21.md`](/Users/xmacbookm5/Projects/soma/docs/soma-journal/SOMA_CLAIM_LEDGER_FROZEN_2026-12-21.md)
§"Reopen conditions"): independently authored spec, pre-registered blind adjudication, a cheap
kill that can actually fail, **no SomaFuzz gate**, and a fresh replication.

---

## 1. One-paragraph proposal, and why it differs from the killed lines

**SomaExact** is a one-shot capability readout on 30 freshly authored, sealed C tasks whose
*entire* legal input domain is explicit, finite and enumerable (65,536–262,144 tuples per
task). Grading is **exhaustive equality**: a submission is `EXACT_CLEAN` iff, compiled as C11
with ASan+UBSan, it returns the independently authored reference's value for **every** tuple
in the stated domain, within a 120 s budget, with no sanitizer report. Prompts, Python
references and an independent C reference are authored by parties other than the solver;
the domain, prompts, references and grading harness are frozen and hashed before any token;
the frozen solver gets exactly one greedy attempt per task. Score = `EXACT_CLEAN / 30`, no
partial credit. This is different from every killed line because the oracle is *complete by
construction rather than statistical*: unlike SomaFuzz v0/v1/holdout there is no sampled
corpus, probe set or mutation score to miss a defect — a wrong answer has an enumerated
legal witness and a correct answer cannot pass by luck; unlike SomaWitness the model is not
asked to write proofs or annotations (the failed interface: 0/5 accepted after prompt repair);
unlike SomaSynth the contracts are neither solver-authored nor answer-revealing (the
separate auditor transcribed a body from the contract alone and CBMC accepted it on 10/10
v0.1 tasks and 6/6 v0.2 tasks; the line was closed); unlike SomaAdversary,
SomaJury, counterexample repair, the Capability Compiler graph, Department of Almost and
SomaBoundary there is no fuzzer, ensemble, repair loop or panel heuristic in the grading
path; and unlike Succession v0.1/v0.2, CL-02, SomaBoundary and SomaSynth, the tasks are
new (new seed, new prompts, new function names) and the numeric gate below is fixed before
any token.

### Why this is the best untried shot given the record

- **The fatal late failure was the instrument, not the prompt.** The 72-text blind audit found
  **22/54 SomaFuzz gate-CLEAN labels false (40.7%)**; the v1 repair kept only **6/16 flags valid**
  and **9/16** sampled v1-CLEAN texts were actually wrong. All SomaFuzz-derived oracle-clean
  numbers are withdrawn. Any further "another prompt/panel/gate tweak" is uninterpretable
  until an oracle that cannot miss defects exists. SomaExact does not borrow the failed
  instrument: for a finite enumerated domain, exhaustive equality *is* a complete
  specification check — no sampling error term remains.
- **It uses only what survived.** What survived is formal checking (CBMC discharged the
  SomaWitness references and rejected the known defects); what failed there was forcing the
  model to write annotations (0/5 accepted). SomaExact removes that interface: the checker is
  automatic because the domain is finite. Baseline harness numbers (v0.2 24–26/34 across
  same-state reruns) are explicitly *not* semantic and are not a floor to beat by tuning —
  the only comparable bar is pre-registered below.
- **It is cheap enough to fail.** The preflight (§5) shows a 65,536-input exhaustive check
  compiles and runs in about 0.1–0.25 s per candidate on CPU; one T4 generation of 30 tasks is
  about 3–5 min → roughly 0.1–0.15 CU. Building and auditing the task set is the real cost
  (≤ ~1 CPU-day); no GPU spend is needed for authoring.
- **It also answers the quantitative question behind the whole kill record.** On the *same*
  answers SomaExact computes a seeded 64-case sampled-battery verdict; the gap
  `SAMPLED_PASS − EXACT_CLEAN` measures, on new tasks, how much a sampled gate overstates
  semantic capability. The preflight already exhibits the mechanism: a 64-case seeded random
  battery missed 4 of 6 designed mutants that exhaustive checking rejected (the single-input
  boundary mutants).
- **Alternatives considered and rejected.** More SomaFuzz repair → v1 already failed a fresh
  holdout (precision 6/16, 9/16 CLEAN wrong); more SomaWitness prompt repair → 0/5 then line
  closed; another synthesis/contract line → SomaSynth closed for self-answering contracts;
  LLM-reviewer-as-gate → precision looked high (A 84.6%, B 94.4%) but recall is unmeasured
  and it still needs a gold label; re-scoring consumed panels → not fresh evidence and
  forbidden by the ledger; another Succession variant → v0.2 is consumed and its harness
  score is not semantic. SomaExact is the only proposal that is both new and referee-repairing.

---

## 2. Exact protocol

### 2.1 Fresh seed commitment

| item | value |
|---|---|
| seed `s` (screen, 30 tasks) | `20261227` |
| seed commitment | `sha256("somaexact-seed-v1:20261227") = e44f4d56e5dd6b882b6dbb56d562983325af194b2d9fca514bbf794f231cd256` |
| seed `r` (replication, 30 tasks) | `20261228` |
| seed commitment | `sha256("somaexact-seed-v1:20261228") = 14180d1ae9843702fb296c2479452a51236c756b3302ac56f4dacc877c1499c2` |

A grep of `docs/soma-journal` before these files existed found no use of 20261227/20261228
by any prior Soma experiment. `s` fixes task order and the sampled-battery draw; `r` is only
revealed/used if the screen reaches the pre-registered replication clause (§3). The
commitment is announced (issue #70, by the lead) with the manifest hash below before the first
token; no post-run edit.

### 2.2 Task panel — source, freshness, authorship

- **n = 30 screen tasks** (`SXE-01` … `SXE-30`), one function each, one attempt each. A
  replication set of 30 new tasks (`SXE-31` … `SXE-60`, seed `r`) is minted only if §3 says so.
- **Authorship is distributed and independent of the solver.** Author A writes prompts and
  Python references; Author B works **from the prompt alone** and writes the independent C
  reference (never sees A's reference); neither sees solver outputs or labels from this or
  any prior experiment. The solving policy (v4.12/current frozen checkpoint) is never an
  author or reviewer. If only one model family is available, authors are separate fresh
  contexts and the limitation is recorded verbatim; a different-family reviewer is used if
  one exists.
- **Freshness.** All 30 prompts are newly written; the two preflight toys (`popcount16`,
  `clamp_scaled`) are *not* panel tasks and are excluded. No task, prompt, function name or
  seed is reused from Succession v0.1/v0.2, SomaFuzz dev or holdout, SomaBoundary, SomaSynth
  or SomaJury. An automated novelty screen against those prompt corpora must report: no
  exact prompt-hash match, no shared function name, max 8-token shingle containment < 0.20.
- **Domain (the whole point).** Each prompt states a total function, the exact C signature,
  and a finite domain D, e.g. `uint16_t f(uint16_t x)` evaluated on all 65,536 values, or
  `int16_t g(int8_t x, uint8_t k)` evaluated on all 65,536 pairs, or all arrays of length
  ≤4 over a 4-symbol alphabet (with the argument encoding stated explicitly). **|D| ≤
  262,144** per task. Semantics are fully defined under C11: unsigned/wrapping types or signed
  ranges with preconditions ensuring no signed overflow; no floats, locale/ctype, time,
  randomness, implementation-defined libraries, allocation, or unbounded pointers; inputs are
  passed as length + bounded arrays and outputs are compared as exact values. Domain
  description and an index→tuple enumeration are generated from the same canonical descriptor;
  `domain_enum_sha256` is its hash. A prompt that leaves any of this ambiguous is dropped
  before freezing, not patched later.
- **Delivered solver payload:** `prompt_md`, `signature`, `domain_description`, fixed
  system prompt. No references, no mutants, no tests, no prior outputs.

### 2.3 Frozen solver and run

- Frozen checkpoint = the current Soma solver used by the Succession v0.2 pass (v4.12;
  same weights hash), **greedy**, same system-prompt family, `max_new_tokens = 220` for C,
  temperature 0, no tools, no execution feedback, no retry, no SomaCross. One attempt per task.
  Token/decoding config and checkpoint hash are in the manifest.
- The model output is extracted and compiled as one C11 translation unit against the frozen
  exhaustive driver for that task. Compile command:
  `cc -std=c11 -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all`.
  Any sanitizer report, compile error, timeout (>120 s), missing/incorrect function, or any
  single-domain mismatch → task not clean (0). If the driver exits 0 after `n == domain_size`
  comparisons → `EXACT_CLEAN` (1). Outcome recorded as a 30-row table: task id, candidate
  sha256, exit code, first mismatch (if any), runtime.
- No same-state repeats: one deterministic greedy pass, n = 30. There is no noise to average.

### 2.4 Arms and scoring

- **Arm E (primary, n=30):** exhaustive-domain grading as above. Primary statistic
  `EXACT_CLEAN / 30`.
- **Arm S (secondary comparator, same candidates, zero extra generation):** a frozen sampled
  driver over 64 uniform-random tuples in D (per-task seed = `20261227` + task index) plus a
  fixed corner list (domain minima/maxima). `SAMPLED_PASS` iff all its cases match and no
  sanitizer report. This reproduces the failure mode of sampled gates on new tasks and is
  reported as a 2×2 table (`SAMPLED_PASS × EXACT_CLEAN`) and `leniency_gap =
  SAMPLED_PASS − EXACT_CLEAN` in percentage points. **Arm S never decides the gate.**
- Reported also: per-family descriptive counts, compile rate, timeout count, first-mismatch
  distribution, Wilson 95% CI for EXACT_CLEAN. No partial credit, no ad-hoc exclusions.

### 2.5 Independent verification / audit (all before or after, never mixed)

- **Reference validity gate (V1–V6, §3.1) before any model call:** Python vs independent C
  reference agree on **all** |D| tuples per task; both run clean under ASan/UBSan for all
  inputs; mutant suite 90/90 rejected; two blind reviewers accept all 30 prompt/reference
  pairs with no unresolved objection; freshness/novelty checks pass; no answer leakage into
  the solver payload.
- **Blind spec review:** two independent reviewers see only prompt + signature + domain +
  reference (C and Python), never solver outputs, labels, the other review, or the gate
  thresholds. A `WRONG` claim must include an in-domain tuple and expected-vs-actual. A third
  adjudicator reproduces every claim. Confirmed oracle defects, ambiguity and rejected
  claims are recorded in the manifest; an ambiguous task is dropped before freeze.
- **Post-run independent re-grade:** a second operator re-runs the frozen grader from the
  manifest on archived outputs and must reproduce all 30 verdicts exactly (30/30);
  disagreement suspends the result. The scoring code, task manifest, answer archive and
  results each get a SHA-256; these and the manifest hash are the only claim evidence.

### 2.6 Frozen files / hashes (before first token)

New files expected (all new paths; no existing file edited; `DURABLE_ARTIFACTS_MANIFEST.json`
is not touched):

| file | content |
|---|---|
| `somaexact_tasks_20261227.json` | prompts, signatures, domains, references, mutants, `domain_enum_sha256`, `domain_size`, author ids |
| `somaexact_manifest_20261227.json` | seed commitments, all SHA-256s, V1–V6 results, solver checkpoint/config hash, gate text |
| `somaexact_oracle_20261227.py` | exhaustive grader + sampled comparator |
| `somaexact_mint_20261227.py` | canonical domain enumeration / hashing |
| `somaexact_answers_20261227.jsonl` | solver outputs (written after run) |
| `somaexact_results_20261227.json` | verdicts, 2×2 table, CI, receipt hashes |

Frozen now (existing, NEW from this work):
- `soma-next/moonshot/somaexact_preflight_2026-12-21.py` — sha256
  `015d607d96d547f8aba34dfc44b103cd556724efad4ecf29a81cd6e428c93604`
- `docs/soma-journal/SOMAEXACT_PREFLIGHT_RECEIPT_2026-12-21.json` — sha256
  `5f07c7158db2d5fcc55bfa3ebf41f0bab140defc6f995546b817a20eca7eaa9d`
- this design doc — path fixed; its hash goes into the manifest at freeze.

Before the first token the lead announces in issue #70 the manifest file sha256 and the seed
commitments above; every later hash check is recorded. No timeout may be changed, no task may
be dropped after seeing an answer.

---

## 3. Pre-registered numeric KEEP/GO gate and KILL shot

**These numbers are fixed now, before the panel exists, and may not be changed.**

### 3.1 Panel validity gate (must all pass before any model call; otherwise ABORT, no claim)

| id | check | required |
|---|---|---:|
| V1 | Python reference vs independent C reference, agreement on **every** domain tuple (sum over tasks) | 30/30 tasks |
| V2 | C reference + exhaustive driver pass clean under ASan/UBSan within 120 s | 30/30 |
| V3 | hand-designed mutants (≥3 per task, ≥90 total, each task has ≥1 single-input/≤2-input boundary mutant) rejected by the exhaustive oracle | ≥90/90 |
| V4 | two blind reviewers accept prompt ↔ reference for all tasks; third adjudicator resolves; zero ambiguity | 30/30, 0 unresolved |
| V5 | freshness/novelty screen vs prior Soma corpora (exact-hash 0; shared function name 0; 8-token shingle containment < 0.20) | pass |
| V6 | solver-visible payload contains no reference/tests/mutants (leak check) | 30/30 |

If any V check fails: **no model run**; the task set is invalid. Repair may happen only
before freeze, or re-mint with a new seed — never lower V or amend the primary gate.

### 3.2 Primary gate (n = 30 screen tasks, one pass)

| outcome (EXACT_CLEAN) | decision |
|---|---|
| **≥ 24 / 30 (80.0%; Wilson 95% lower ≈ 0.627)** | **GO to the pre-registered replication**: mint 30 new tasks under the same protocol with seed `20261228`; a capability claim requires the replication also ≥24/30. The screen alone is not a claim. |
| 20–23 / 30 (66.7–76.7%) | **NOT_PROMOTED / inconclusive**: no capability claim. Exactly one pre-registered replication at the same gate (new seed, n=30) may be run; if it misses, close. No tuning, no third panel. |
| **≤ 19 / 30 (<20/30; ≤63.3%)** | **KILL**: close this direction ("total-domain exact-equivalence C capability") and do not mint another panel from this family. |

**KILL shot:** the screen scoring `< 20/30` closes the line permanently; a replication
`< 24/30` also closes the claim. A screen or replication `≥ 28/30` is treated as saturated:
passes the gate but is retired as a validation set (no generalisation claim; only a fresh,
pre-registered harder panel could buy one). No post-hoc threshold, no swapped task, no
selective re-run, no same-seed retry.

**Secondary diagnostic (pre-registered, never a gate):** with the same 30 answers,
`leniency_gap = SAMPLED_PASS/30 − EXACT_CLEAN/30`. If the seeded 64-case sampled battery
accepts ≥ 20 pp more tasks than the exhaustive oracle (i.e. sampled passes where exact
fails), that is recorded as direct evidence that sampled acceptance overstates semantic
capability on this new family; if the gap is 0, sampling happened to be adequate here (it
would not validate prior SomaFuzz labels). This diagnostic cannot turn a miss into a pass.

---

## 4. Estimated CU cost and wall time on T4

| stage | estimate |
|---|---|
| authoring 30 tasks + independent C references + ≥90 mutants | ~0.5–1 CPU-day of agent/human time, **0 CU** |
| V1–V6 validation (all-domain Python/C agreement, sanitizer runs, blind review) | ~2–5 CPU-hours wall, **0 CU** (preflight whole run 6.73 s; a 65,536-input exhaustive candidate check 0.09–0.25 s + 0.10–0.18 s compile) |
| one T4 generation, 30 tasks | Succession v0.2 did 136 tasks in 894.1 s → 6.57 s/task → **≈ 197 s generation** + ~60–120 s load/startup → **≈ 5–6 min wall** |
| T4 CU at the recorded 1.32 CU/h warm rate | **≈ 0.11–0.13 CU per panel**; ≤ **0.3 CU** including a replication |
| total wall | ~1 CPU-day authoring dominated; GPU clock < 10 min per panel |

No Colab session was touched to obtain these numbers; they are arithmetic from the recorded
Succession v0.2 receipt (136 tasks / 894.1 s) and the recorded T4 rate. The keepalive driver
is not part of this design and must not be edited or killed for it.

---

## 5. Implementation gaps, exact next step, and the CPU preflight receipt

**Gaps (nothing exists yet except the preflight):** no SomaExact task panel, no
`somaexact_mint`/`somaexact_oracle`/manifest, no blind-review packets, no evaluator wrapper
around the frozen solver, no answers, no results. The design fixes the specification; the
authoring/validation is the remaining work.

**Exact next step (in order):**
1. Freeze this document's SHA-256 and the preflight hashes; record them in a new manifest.
2. Appoint authors A/B and the independent verifier/reviewers (not the solver; fresh contexts).
3. Author 30 prompts + Python references + independent C references + ≥3 mutants each,
   respecting §2.2 domain limits and no-UB rules; generate canonical domains and hashes.
4. Run V1–V6 (§3.1); fix only before freeze (ambiguous task → drop); publish the manifest
   SHA-256 + seed commitments to issue #70 **before any token**.
5. One frozen T4 pass (the lead schedules; do not disturb keepalive), archive answers, run
   Arm E and Arm S, re-grade independently (30/30 agreement required).
6. Apply §3.2 mechanically; record outcome, hashes, and the 2×2 leniency table.

### Preflight (new script + new receipt, executed 2026-12-21T12:57Z)

- Script: [`somaexact_preflight_2026-12-21.py`](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/somaexact_preflight_2026-12-21.py)
  (sha256 `015d607d96d547f8aba34dfc44b103cd556724efad4ecf29a81cd6e428c93604`)
- Receipt: [`SOMAEXACT_PREFLIGHT_RECEIPT_2026-12-21.json`](/Users/xmacbookm5/Projects/soma/docs/soma-journal/SOMAEXACT_PREFLIGHT_RECEIPT_2026-12-21.json)
  (sha256 `5f07c7158db2d5fcc55bfa3ebf41f0bab140defc6f995546b817a20eca7eaa9d`)
- **Status PASS**, `created_utc 2026-12-21T12:57:19Z`, Apple clang 21.0.0 `-O1
  -fsanitize=address,undefined -fno-sanitize-recover=all`. It used two **throwaway toy specs
  only** (popcount over all 65,536 uint16 values; clamp(x·k, −1000, 1000) over all 65,536
  int8×uint8 pairs); they are explicitly **not** SomaExact panel tasks.

| preflight check | result |
|---|---:|
| Python reference == C reference on every input (both toys) | 2/2 tasks, 65,536/65,536 each |
| correct C candidate accepted by exhaustive check | 2/2 |
| designed mutants rejected by exhaustive check | 6/6 |
| seeded 64-case random battery (`seed 20261227`) accepts mutants the exhaustive check rejects | **4/6** (the single-input boundary mutants) |
| exhaustive per-candidate runtime / compile time | 0.088–0.251 s / 0.101–0.182 s |
| whole preflight wall time | 6.73 s, 0 CU |

The last row is the exact failure mode this design removes: the sampled battery missed
mutants that exhaustive enumeration caught, while the exhaustive check itself cost ~0.1–0.25 s
per candidate. This is a mechanics receipt only; it is not an experiment result and creates no
capability claim.

### Known limits (must be stated in any report)

- Authors and solver may share a model family; "independent" here means separate fresh
  contexts and no access to solver outputs, not model independence — disclose it.
- A finite-domain microtask result generalises only to that family, not to arbitrary C.
- Correctness of a label still rests on prompt↔reference agreement; that is why V4 is blind
  and adjudicated, and any confirmed mismatch voids the panel rather than being argued away.
- Domains ≤262,144 tuples keep the oracle cheap but also bound task difficulty; ≥28/30
  saturation is pre-registered as retire-the-panel, not a claim.
- No part of this design uses SomaFuzz, SomaWitness annotation prompts, SomaSynth contracts,
  Succession/CL-02/SomaBoundary panels, or any keepalive run as evidence.

---

## 6. Files created by this work (all new; no existing file modified)

1. this file — `docs/soma-journal/NEXT_EXPERIMENT_DESIGN_WATCHDOG_2026-12-21.md`
2. `soma-next/moonshot/somaexact_preflight_2026-12-21.py`
3. `docs/soma-journal/SOMAEXACT_PREFLIGHT_RECEIPT_2026-12-21.json`

Nothing else was written. `DURABLE_ARTIFACTS_MANIFEST.json`, the handoff, issue comments and
all frozen/existing result files were left untouched. No model, GPU, Colab, network or
keepalive action occurred.
