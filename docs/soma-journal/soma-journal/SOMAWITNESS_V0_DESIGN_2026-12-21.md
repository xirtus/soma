# SomaWitness v0 — proof-carrying acceptance with a trusted checker

**Date:** 2026-12-21. **Status:** new CPU-only design + prototype. No model was called,
no GPU/Colab session was touched, no existing file was modified. This is *not* a capability
result and *not* a benchmark score.

New files (all this run):
- this design note;
- [`experiment_somawitness_v0.py`](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/experiment_somawitness_v0.py)
  — the panel, the annotated C references, the annotation reader, the CBMC driver, the probe;
- [`somawitness_v0_results.json`](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/somawitness_v0_results.json)
  — machine-readable run receipt;
- [`somawitness_v0_preflight.log`](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/somawitness_v0_preflight.log)
  — probe + per-task verdict log;
- [`somawitness_v0_protocol.json`](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/somawitness_v0_protocol.json)
  — the proposed gate for the next step (frozen before any model call).

**One host change:** CBMC 6.11.0 was installed from the Homebrew arm64 bottle (`brew install cbmc`,
14.3 s, no dependencies, 44 files / 167.1 MB). This is the trusted external checker; nothing in
this repository re-implements a checker. Frama-C has no Homebrew formula; ESBMC and KLEE are
bottled but were **not** installed. `z3` 5.3.3 and the Python `z3` module were already present.

## Bottom line

- **The mechanism works on small instances.** CBMC 6.11.0 discharged 5 of the 10 spec-derived
  annotated references (W01–W05) for all inputs satisfying their preconditions:
  `isqrt_u16` 14/14 properties, `biquad_q15_value` 30/30, `slab_alloc_u32` 102/102,
  `sum_multiples_below_u64` 5/5, `dot2_i32_exact` 10/10 (0 failures; 0.02–18.8 s per proof).
  These are *proofs over the stated preconditions*, not spot tests.
- **It rejects the known-bad defects, not just their inputs.** A clamp-omitted 185 mutant fails
  the postcondition (`biquad_q15_value.postcondition.1`, 1 of 29 properties); the observed 308
  Newton candidate at `x = 1` fails with division-by-zero. The original 300 candidate is rejected
  for carrying no loop invariant (annotation incomplete), not by a value counterexample.
- **Five of the ten panel tasks are not yet ready:** the literal 32-bit `isqrt_u32` proof
  (308/SX2-20) timed out at 300 s on both SAT and SMT2 backends; W07–W10 are design-only. So the
  pre-conditions for a model trial are *not* met. **No model trial was run: there is no
  annotation-success rate and no claim that a model can supply ≥4/10 verifiable annotations.**
- **Why still worth a next CPU day:** the checked subset is exactly where the audits found
  overflow/UB/clamp defects, and the obligations are arbitrary-input, not a larger finite corpus.

## 0. Context read (and what this is not)

Read-only inputs: [NEXT_MOONSHOTS_POST_AUDIT_2026-12-21.md](/Users/xmacbookm5/Projects/soma/docs/soma-journal/NEXT_MOONSHOTS_POST_AUDIT_2026-12-21.md)
§3 item 1; the [Model Specializer report](/Users/xmacbookm5/Projects/soma/.soma-colab-runtime/issue70_model_specializer_report_2026-12-21.md);
[SOMAFUZZ_V01_AUDIT](/Users/xmacbookm5/Projects/soma/docs/soma-journal/SOMAFUZZ_V01_AUDIT_2026-12-21.md),
[SOMAFUZZ_V02_AUDIT](/Users/xmacbookm5/Projects/soma/docs/soma-journal/SOMAFUZZ_V02_AUDIT_2026-12-21.md);
[HARNESS_HARDENING_V1](/Users/xmacbookm5/Projects/soma/docs/soma-journal/HARNESS_HARDENING_V1_2026-12-21.md) and the
[N1_01 audit details JSON](/Users/xmacbookm5/Projects/soma/docs/soma-journal/N1_01_SOMACROSS_ADDED_PASS_AUDIT_DETAILS.json);
[SUCCESSION_V02_ORACLE_CORRECTION](/Users/xmacbookm5/Projects/soma/docs/soma-journal/SUCCESSION_V02_ORACLE_CORRECTION_2026-12-21.md),
[CAPABILITY_COMPILER_GRAPH_FRESH_RESULT](/Users/xmacbookm5/Projects/soma/docs/soma-journal/CAPABILITY_COMPILER_GRAPH_FRESH_RESULT_2026-12-21.md),
[DEPARTMENT_OF_ALMOST_V0_RESULT](/Users/xmacbookm5/Projects/soma/docs/soma-journal/DEPARTMENT_OF_ALMOST_V0_RESULT_2026-12-21.md),
[SOMABOUNDARY_V0_RESULT](/Users/xmacbookm5/Projects/soma/docs/soma-journal/SOMABOUNDARY_V0_RESULT_2026-12-21.md).

The retired lines stay retired. v0.2 is a KILL under oracle-clean scoring (at most 20/34 = 58.8%
< 66.7% floor); CC fresh is NO_GO; Department of Almost is KILL (12/30 vs 11/30, p=0.5);
SomaBoundary is NO_GO. SomaFuzz found 8/52 accepted v0.1 C answers value-wrong and 11/79
accepted v0.2 C answers wrong (plus 2 timeouts), but it is a finite corpus and was never a gate.
Hardening v1 is a 7-case, spec-derived proposal (value assertions reject 185 and 308; UBSan
rejects 300; strict C99 + UBSan reject 332).

**SomaWitness differs from all of those by requiring a machine-checkable proof rather than a
sample.** It does not reopen a killed training/eval line and makes no claim about the old 448
scores. Its nearest relative is the unrun D12-05 bounded-verification idea noted in the
moonshot doc.

## 1. Mechanism — proof-carrying acceptance for a bounded-C subset

### 1.1 The bounded-C subset (v0)

A task in the subset is a pure, single-function C99 problem with: fixed-width integers;
no floating point, no `malloc`/`free`, no recursion, no variadic tricks; all arithmetic
well-defined under the stated precondition; all loops carrying a candidate-written invariant
(and a decreases clause where termination is claimed); pointer arguments only with an explicit
`is_fresh` / separation precondition and an `assigns` frame. W01–W05 obey this. The subset is
deliberately small so the checker's obligations have a clear meaning; it is not "all of C".

### 1.2 What the candidate must submit

The candidate's answer is *code plus witness*, not code plus examples:

1. the C function body;
2. a precondition (`__CPROVER_requires`) and postcondition (`__CPROVER_ensures`) expressed over
   the program variables;
3. for **every** loop, at least one loop invariant (`__CPROVER_loop_invariant`) and, where used,
   a variant (`__CPROVER_decreases`);
4. for pointer writes, an `assigns` frame and memory predicates.

For v0 the **postcondition is fixed by the task**, not invented by the candidate: it is authored
by the analyst from the prompt (the "spec-derived reference" contract in `experiment_somawitness_v0.py`).
The candidate may strengthen it (an `ensures` that implies the fixed one) but not weaken it.
A candidate that writes `ensures(1)` therefore does not pass the acceptance relation.
The open question of comparing a candidate-authored contract against the official predicate is
left to v0.1; for now the official contract is attached to the candidate body mechanically.

### 1.3 What the trusted checker does

For each function, with CBMC 6.11.0:

```
goto-cc -o f.gb f.c
goto-instrument --apply-loop-contracts f.gb f_loop.gb        # only if a loop invariant is present
goto-instrument --enforce-contract FN f_loop.gb f_enf.gb
cbmc f_enf.gb --function FN [--smt2]
```

`--enforce-contract` assumes the precondition, executes the body, asserts the postcondition and
the generated freedom-from-UB / pointer / frame properties for **arbitrary nondet inputs**.
`--apply-loop-contracts` replaces the loop by an arbitrary-iteration abstraction and asserts the
invariant's base case, preservation, and the decreases clause. Acceptance requires
`VERIFICATION SUCCESSFUL`, i.e. every reported property is `SUCCESS`; one `FAILURE` is a
counterexample and a rejection. A candidate with missing loops invariant is
`ANNOTATION_INCOMPLETE` (rejected as a proof, *not* called wrong).

The annotation reader (`annotation_report` in the script) performs only the presence check;
it discharges nothing. It is the checker-neutral part the pilot expects to port to ACSL
(Frama-C/WP) if another checker is later installed.

**Trust boundary.** "Discharged" means exactly: CBMC 6.11.0 (plus its internal solver, or Z3 via
`--smt2`) accepted these obligations under these contracts. It is not a proof of the
natural-language prompt, and CBMC's own soundness is assumed (version pinned in the receipt).
The analyst-authored references could still encode a misreading of the prompt; that risk is
unchanged from the audit and is stated here rather than hidden.

### 1.4 Why this is not a wider boundary battery

The SomaFuzz/Hardening approach checks a chosen list of inputs. Any such list can miss a witness
(`isqrt_u32(1)` was missed; `x = 4294967291` was missed by the prime trial loop, etc.). The
postcondition checked here is universally quantified over every input satisfying the
precondition (all 2^16 `isqrt16` inputs, every in-precondition 185 value tuple, every
32-bit bitmap, every in-domain `(bound,k)`), so the proof is insensitive to which witness was
picked. It also makes explicit which inputs are excluded (preconditions), removing the
"ambiguous precondition" failure mode of the boundary families.

## 2. The 10-task panel

| ID | function | origin bad | annotated reference status |
|---|---|---|---|
| W01 | `isqrt16` | 308 / SX2-20 `isqrt_u32`, scaled to u16 | **DISCHARGED** 14/14, 0.67 s, SAT |
| W02 | `biquad_q15_value` | 185 ringbuf biquad clamp (value form) | **DISCHARGED** 30/30, 15.70 s, SMT2 |
| W03 | `slab_alloc_u32` | 300 arena_alloc signed shift / lowest zero bit | **DISCHARGED** 102/102, 0.08 s, SAT |
| W04 | `sum_multiples_below_u64` | SX1-09 / SX2-03 sum of multiples | **DISCHARGED** 5/5, 0.02 s, SMT2 |
| W05 | `dot2_i32_exact` | SX1-10 matvec int32 accumulate (sanitizer-only) | **DISCHARGED** 10/10, 18.75 s, SMT2 |
| W06 | `isqrt_u32` | 308 / SX2-20 literal task | contract + invariants written; **TIMEOUT** (300 s, SAT & SMT2) |
| W07 | `is_prime_u32` | SX1-02 / SX2-16 is_prime | design only: needs quantified divisibility postcondition |
| W08 | `rle_hist_lower_median_u8` | SX2-01 (signed-int accumulator) | design only: needs array frame + 64-bit accumulator contract |
| W09 | `rle_encode_runs_u8` | 421 run chunking | design only: needs pointer/array frame contract |
| W10 | `collatz_steps_u32` | SX1-16 / SX2-19 collatz | design only: termination needs a bounded domain or a different argument |

Notes on the panel:

- W01 is a scaled analog, not the literal 448 task. The literal W06 contract is in the script and
  did not finish. `isqrt16` exists to show that the *loop-invariant* flow itself discharges; it
  does not replace W06 in any claim.
- W02 is the value-only form of 185 (drops the four delay-state pointers). It isolates the
  missing-clamp obligation. It does **not** claim the verbatim 185 signature was proved.
- W03's contract uses `__CPROVER_is_fresh`, `__CPROVER_assigns` and `__CPROVER_old`; the post
  condition pins the lowest-zero index, the new bitmap, and the full-bitmap `-1` case.
- W04, W05 state explicit arithmetic-domain preconditions that codify the prompt's informal
  "the tested results fit" language (bound ≤ 2^32−1; operands |a|,|x| ≤ 100000). These are
  spec choices, not hidden assumptions; they are written in the source and in the receipt.

## 3. What was actually run (all 2026-12-21, CPU, this host)

### 3.1 Probe

Before installing: no `cbmc`, `frama-c`, `esbmc`, `klee`, Boogie or Why3 anywhere on PATH;
`z3` 5.3.3 and Python `z3` were available; clang 21 and gcc-15 present. `brew info` showed
`cbmc 6.11.0 (bottled)` with **no dependencies** and an `arm64_golden_gate` bottle;
`frama-c` has no Homebrew formula; ESBMC 8.9 and KLEE 3.3 are bottled but pull dependencies
and were not installed. Installing CBMC was a one-command 14.3 s pour, so it was done;
the probe section of the receipt records the exact binaries/versions.

### 3.2 Result receipt (final run, 60 s per-call timeout)

| record | verdict | properties | wall |
|---|---|---|---:|
| W01 reference | DISCHARGED | 14/14 | 0.67 s |
| W02 reference | DISCHARGED | 30/30 | 15.70 s |
| W03 reference | DISCHARGED | 102/102 | 0.08 s |
| W04 reference | DISCHARGED | 5/5 | 0.02 s |
| W05 reference | DISCHARGED | 10/10 | 18.75 s |
| W06 reference | TIMEOUT | – | 60 s (also 300 s in the first run) |
| W07–W10 | DESIGN_ONLY | – | – |
| R185 clamp-omitted mutant | REJECTED | 1 of 29 failed: `biquad_q15_value.postcondition.1` | 14.44 s |
| R308 observed 308 candidate at x=1 | REJECTED | 1 of 1 failed: `isqrt_u32.division-by-zero.1` | 0.01 s |

Reproduce (needs the CBMC toolchain on PATH; writes only the given --out/--log):

```bash
cd /Users/xmacbookm5/Projects/soma
python3 soma-next/moonshot/experiment_somawitness_v0.py --probe
python3 soma-next/moonshot/experiment_somawitness_v0.py --run --timeout 60 \
  --out soma-next/moonshot/somawitness_v0_results.json \
  --log soma-next/moonshot/somawitness_v0_preflight.log
```

Supplementary manual observations (not in the receipt): the value-only variant whose body keeps the
185 candidate's int32 accumulator and missing clamp was also rejected (`postcondition.1` plus
signed-overflow properties on its int32 accumulator); a 32-bit `isqrt_u32` reference with uint64 products (first variant) also timed out.
Those runs are not claimed as results beyond the timeout.

### 3.3 Blockers and failures (honest)

1. **W06 `isqrt_u32` did not discharge.** The 32-bit binary-search contract with three loop
   invariants and a decreases clause ran >3 min with the default SAT backend and >3 min with
   `--smt2` (Z3). A variant using only 32-bit products in the invariants (`lo*lo <= x`,
   `hi == 65535 || (hi+1)^2 > x`) was also tried: >120 s SAT, >120 s SMT2. This is a
   solver/automation limit on one 32-bit quadratic invariant; it is recorded as OPEN, not as
   a proof or as a cost claim. It is exactly the "annotation burden removes most solves"
   risk the gate is meant to measure.
2. **A pointer-form 185 contract** (four `__CPROVER_is_fresh` pointers, `__CPROVER_old(*x1)` in
   the ensures) did not finish in >60 s and was abandoned for the value-form W02. The value
   form is what is discharged; the pointer/aliasing version is future work.
3. **`--smt2` aborted on W03** (`convert_expr should not be applied to unsupported expression`,
   object_size from `is_fresh`), so pointer contracts used the SAT backend there. A task may
   therefore need a backend choice; both backends are trusted CBMC configurations.
4. **CBMC 6.11 did not flag** the `1 << i` signed-shift UB of the 300 candidate in our bounded
   harness (`VERIFICATION SUCCESSFUL` with bitmap 0x80000000, where i reaches 31); the earlier UBSan rejection of 300
   stands. So do not use CBMC's default overflow checks as the only rejection route for 300:
   the old candidate cannot be contract-checked until it supplies loop invariants, and it
   supplies none (annotation-incomplete rejection). This is a concrete argument for making
   the annotations part of acceptance rather than trusting UB checks.
5. **No model trial.** W07–W10 have no annotated reference yet. No annotation-success rate,
   no false-rejection rate, no token cost, no comparison arm.

## 4. Proposed gate for the next step (frozen; see `somawitness_v0_protocol.json`)

**Ready-to-trial gate (must pass before any model call):**

- G1: CBMC 6.11.0 discharges **all 10** spec-derived annotated references
  (`VERIFICATION SUCCESSFUL`, zero failed properties). Today: 5 discharged, 1 timeout, 4 design-only
  → **not met**.
- G2: the same checker rejects the two named bads: the 185 clamp defect and the 308
  `isqrt_u32` div0 (today R185/R308 are reproduced; also record annotation-incomplete for 300).
  → met for 185/308.
- G3: the official reference contract for each task is frozen in the receipt before the model
  call; spec changes are a new task version.

**Model gate (one attempt per task, 10 tasks, no manual proof edits):**

- accept a task only when the model's own submitted contract + loop invariants are complete and
  CBMC returns `VERIFICATION SUCCESSFUL` (the task's fixed postcondition must be implied);
- **GO if ≥4/10 tasks pass**; report the per-task verdict, failed property class, annotation
  size, tokens, and wall time;
- **KILL if** any accepted task needs a human-edited proof; or the witness arm
  (contract + loop invariants requested) solves <4/10; or annotation burden removes most solves
  — operationalised as witness-arm accepted count < 1/3 of the matched plain-prompt solves on
  the same 10 tasks (measure both arms, same model, same budget).
- A timeout is NOT a rejection of the candidate's claim and not a pass: count it separately.

**Cost estimate:** 0.5–2 CPU-days for the pilot (10 references + one 10-task annotation attempt).
No GPU is needed for the checker; a small local model for the annotation attempt may be run on
CPU, which is a separate decision from this design.

## 5. Limitations

- Proofs are relative to analyst-authored contracts and CBMC's trust assumptions; a contract
  misreading is not caught. "Trusted checker proves spec-derived references" means the analyst
  references are themselves in the checked language, and their postconditions were written from
  the prompts.
- Three of the five discharged tasks were simplified from the literal bad (value-only 185,
  scaled 16-bit isqrt, quantified/posited preconditions for sum_multiples/dot2). The panel is
  a mechanism prototype, not a finished benchmark.
- No soundness/completeness theorem for the bounded-C subset is claimed beyond the CBMC run;
  in particular loop-contract instrumentation is a recent CBMC feature (version pinned) and
  we only report its results, not independently recheck its trust base.
- No model and no GPU; the "≥4/10 with one attempt" gate is a proposal, not a result.
- Nothing here is a new score on the 448 set or a reopening of a killed line.

## 6. Artifact hashes (sha256)

| file | sha256 |
|---|---|
| `soma-next/moonshot/experiment_somawitness_v0.py` | `d908f5a02bde80f86efbbd925c9f6d8a7f05f61039c97b43c33d9359ab7d3ca7` |
| `soma-next/moonshot/somawitness_v0_results.json` | `2035aab0ded96ee332d20333c4428938e82211d349f86ab8d375f81f9daa99f9` |
| `soma-next/moonshot/somawitness_v0_preflight.log` | `6cbc1feecb7601c29d5bcb0d322db418700f7807db873fbc2a9583ad2bf08d97` |
| `soma-next/moonshot/somawitness_v0_protocol.json` | `4e2172b4eebebaa46da1eafe8ab4b6d706cd28bb7bfce69f84a566122f8c3761` |

`experiment_somawitness_v0.py` is self-contained (stdlib only) and writes only the `--out`
and `--log` paths it is given; the CBMC run itself uses a temporary directory.

---

## 7. Continuation (2026-12-21 ~09:10 UTC): trial runner + W06–W10

After the first delivery the lead asked to (a) try the remaining W06–W10 references and
(b) build the one-attempt model-trial runner + protocol. No GPU/model was run here.

### 7.1 W06–W10: still not discharged

- **W06 `isqrt_u32` — still OPEN / TIMEOUT.** Extra attempts after the first 300 s timeout:
  the 32-bit-product invariant variant (`lo*lo <= x`, `hi == 65535 || (hi+1)^2 > x`) with
  `--smt2` ran **>900 s** (killed at the timeout); the same variant with SAT was >120 s in
  two runs; a plain harness with `--unwind 20 --unwinding-assertions` (bounded check of the
  binary search, no loop contracts) also timed out at 120 s. No counterexample was found and
  no discharge: W06 remains OPEN. The contract and invariants are in
  `experiment_somawitness_v0.py` (S_ISQRT32).
- **W07 `is_prime_u32` — attempted and TIMEOUT (>90 s, SMT2).** I wrote a quantified contract
  (`__CPROVER_forall` divisibility postcondition + `__CPROVER_exists` composite witness) and a
  naive trial-division loop invariant `forall k in [2,d): n % k != 0` with `__CPROVER_decreases(n-d)`.
  `goto-instrument` accepted the annotations; CBMC with `--smt2` did not finish in 90 s (quantified
  VCs). Not discharged.
- **W08–W10 are still design-only** and were not attempted: array-frame conditions for the two
  rle tasks (SX2-01, 421) and termination for `collatz_steps_u32` (SX1-16/SX2-19) are each
  substantially more than a small loop invariant. No fabricated annotations.

**Consequence for the trial:** only the 5 tasks whose references actually discharged
(W01–W05) are in scope. The task JSON sets `scope = discharged_subset` and
`gate_claim_allowed = false`. **No ≥4/10 gate claim is made**; acceptance count is reported
descriptively as accepted/5. The full 10-task gate is recorded in the protocol for later.

### 7.2 The one-attempt trial runner

New files this continuation:
- [`experiment_somawitness_v0_trial.py`](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/experiment_somawitness_v0_trial.py)
  — `--dry-run` (default), `--yes-run-gpu`, `--score-only`; flat staging via `--flat-dir`.
- [`somawitness_v0_trial_tasks.json`](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/somawitness_v0_trial_tasks.json)
  — frozen 5-task set: task prompt, frozen skeleton (signature + requires/ensures), prefix/suffix,
  reference body (self-test only), prompt sha256, backend.
- [`somawitness_v0_trial_protocol.json`](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/somawitness_v0_trial_protocol.json)
  — frozen protocol/gate/scope/hashes.
- [`somawitness_v0_trial_preflight.json`](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/somawitness_v0_trial_preflight.json)
  — CPU dry-run receipt (`--check-references` re-discharged all 5 references).

Design of the pass (all frozen before the first token):

- **Model:** `Qwen/Qwen2.5-Coder-1.5B-Instruct`, bf16, CUDA device 0 (same small model family
  the Department of Almost pilot used; no adapter, no training).
- **One attempt:** one greedy completion per task (`do_sample=false`, `num_return_sequences=1`,
  `max_new_tokens=800`), no feedback, no retry, no sampling. Seed rule
  `gseed = seed*1000003 + task_index*97`, seed default 20261221.
- **Prompt:** the system prompt asks for a complete C file only; the user prompt gives the task
  prompt + the frozen skeleton. The model replaces the `__SOMAWITNESS_BODY__` marker with its
  implementation and adds `__CPROVER_loop_invariant(...)` (and optional `__CPROVER_decreases(...)`)
  clauses. The given `__CPROVER_requires` / `__CPROVER_ensures` / signature are frozen.
- **Preregistration before tokens:** `--yes-run-gpu` loads only the tokenizer, renders all chat
  prompts, records chat prompt sha256/token counts, then writes
  `<out-without-.json>.preregistration.json` (exclusive create, refuses overwrite) BEFORE the
  model is loaded or any token is generated. It contains scope, gate, tasks file hash,
  canonical task hash, model, decode, seed, prompt hashes, scoring rules, environment, argv and
  a `run_id = swt_<first16 of canonical sha>`. Then `.generation.json`, then the result JSON.
- **Contract integrity:** the candidate must reproduce the official prefix verbatim (whitespace
  normalised) to be used as-is; otherwise its function body is spliced into the official
  prefix+suffix. Candidate-written pre/postconditions therefore can never weaken the fixed
  requirement. A loop with no `__CPROVER_loop_invariant` → `ANNOTATION_INCOMPLETE` (rejected as
  a proof, not called wrong).
- **Checker:** the same CBMC 6.11.0 pipeline (goto-cc → optional --apply-loop-contracts →
  --enforce-contract → cbmc, backend per task: W01/W03 SAT, W02/W04/W05 SMT2). `ACCEPTED` iff
  `VERIFICATION SUCCESSFUL` and `properties_failed == 0`. `TIMEOUT` is counted separately.
- **GPU/CPU split:** `--dry-run` is stdlib-only and never imports torch. `--yes-run-gpu` imports
  torch/transformers only in that branch. CBMC may be absent on the T4; then the generation is
  saved and `--score-only --generation <...>.generation.json --out <results.json>` scores it on
  a CPU host that has CBMC (this host does). `--score-only` never imports a model.
- **Gate:** the full panel rule (n=10) is GO iff ≥4/10 accepted, kill otherwise / on human-edited
  proof / on annotation burden. For this 5-task scope `gate_claim_allowed=false` →
  `decision: DESCRIPTIVE_ONLY`; summary reports `accepted/5` and the verdict histogram.

### 7.3 What the dry-run actually verified (no model)

- `--dry-run --check-references` passed with 0 problems; the five references were re-discharged
  through the trial runner's own CBMC path (see `somawitness_v0_trial_preflight.json`).
- Scoring self-tests (not in the receipt; local scratch): reference texts used as a fake
  generation scored 5/5 ACCEPTED via `--score-only`; a W02 clamp-omitted mutant was REJECTED
  (`biquad_q15_value.postcondition.1`); a W01 loop without invariant was ANNOTATION_INCOMPLETE;
  a candidate file that only supplied the body (no official prefix) was spliced and ACCEPTED (W04).
- No GPU, no model, no annotation-success rate. The ≥4/10 gate remains untested.

### 7.4 Flat T4 staging and commands

Copy these four files flat into one directory (e.g. `/content/somawitness_v0/`):
`experiment_somawitness_v0_trial.py`, `somawitness_v0_trial_tasks.json`,
`experiment_somawitness_v0.py` (needed only by `--check-references`),
`somawitness_v0_results.json` (provenance for the discharged subset).

```bash
python3 experiment_somawitness_v0_trial.py --dry-run --flat-dir .          # no torch import
python3 experiment_somawitness_v0_trial.py --yes-run-gpu \
  --out /content/somawitness_v0/somawitness_v0_trial_results.json           # ONE attempt, prereg first
# if cbmc is absent on the T4 (it returns 3 after saving .generation.json), score on this CPU host:
python3 experiment_somawitness_v0_trial.py --score-only --flat-dir . \
  --generation somawitness_v0_trial_results.generation.json \
  --out somawitness_v0_trial_results.json
```

### 7.5 Continuation hashes (sha256)

| file | sha256 |
|---|---|
| `soma-next/moonshot/experiment_somawitness_v0_trial.py` | `5527ee79784b685a586c62a3b67dd8109dfbb972f85d95666a3ec83a74db141b` |
| `soma-next/moonshot/somawitness_v0_trial_tasks.json` | `cf0f3ec78d7769925347da55e5dd0a317c7dc6799caff1b2a9f3860ec929543d` |
| `soma-next/moonshot/somawitness_v0_trial_protocol.json` | `edc5ccfe06b42a73410852fa5d7fc4c5bc80cca10b2a71db7f4ff784b1e13fb3` |
| `soma-next/moonshot/somawitness_v0_trial_preflight.json` | `ee96aec9dcfe89b51135b936d20160b5c3b3400c40805990066628bd2108bf9e` |

The hashes of the delivered v0 artifacts are in §6; the trial protocol's `files` block carries
the exact hashes of the runner, tasks, preflight, main script and first-run receipt as frozen.
