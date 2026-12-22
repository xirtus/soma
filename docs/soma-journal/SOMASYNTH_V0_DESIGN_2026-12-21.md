# SomaSynth v0 — contract-first CEGIS synthesis probe (2026-12-21, CPU)

**Status:** new mechanism probe, priority 3 of the post-kill moonshot memo. No LLM, no GPU,
no Colab session, no existing file modified. Scope is the **three loop-free** SomaWitness
contracts W02/W04/W05 only; W01/W03 are loop-bearing and were **not attempted**.

New files (all this run):
- this design note;
- [`experiment_somasynth_v0.py`](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/experiment_somasynth_v0.py)
  — the synthesizer: sketch families, CEGIS loop, Z3 equivalence check, C emitter,
  spec-oracle boundary harness, and CBMC scoring through the frozen SomaWitness trial scorer;
- [`somasynth_v0_results.json`](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/somasynth_v0_results.json)
  — machine-readable receipt (all counts/timings/bodies below).

Read-only inputs: [the post-kill moonshot memo](/Users/xmacbookm5/Projects/soma/docs/soma-journal/NEXT_MOONSHOTS_POST_KILLS_2026-12-21.md)
(priority 3 = SomaSynth), [SomaWitness v0 design](/Users/xmacbookm5/Projects/soma/docs/soma-journal/SOMAWITNESS_V0_DESIGN_2026-12-21.md),
[SomaWitness v0 result](/Users/xmacbookm5/Projects/soma/docs/soma-journal/SOMAWITNESS_V0_RESULT_2026-12-21.md),
[`somawitness_v0_trial_tasks.json`](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/somawitness_v0_trial_tasks.json)
(frozen W01–W05 contract prefix/suffix), and
[`experiment_somawitness_v0_trial.py`](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/experiment_somawitness_v0_trial.py)
(frozen CBMC scorer). The boundary vectors are adapted from the
[Harness Hardening v1](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/harness_hardening_v1.py)
lineage (185 clamp, 308 isqrt edges, 300 slab bitmap edges) and re-labelled through an
independent Python oracle.

## Bottom line

- **3/3 loop-free contracts synthesized end-to-end and independently verified**, within a
  600 s per-task budget: W02 `biquad_q15_value`, W04 `sum_multiples_below_u64`, W05
  `dot2_i32_exact`.
- CBMC 6.11.0, through the **same frozen scorer** as the SomaWitness trial: `ACCEPTED` for all
  three, zero failed properties (30/30, 5/5, 10/10), contract taken from the candidate
  **verbatim** (`contract_source = candidate_verbatim`), no candidate-written annotation.
- Spec-oracle boundary+random C harness (clang 21, UBSan): **75 / 82 / 81 vectors PASS**.
- **Gate met in its loop-free branch:** 3/3 loop-free (`≥2/3`) and 3/5 overall (`≥2/5`),
  no manual per-input patch, no manual invariant authoring. `gate_met = true`, decision
  `GATE_MET_LOOP_FREE`.
- **Honest scope:** the sketch families are hand-written and the solver fills their holes.
  This is contract-guided completion within a supplied grammar, **not open-ended program
  discovery** and not a capability/benchmark claim. W01/W03 were not attempted; they are
  not failures and they are not counted as solved.

## 1. Mechanism — invert the loop: the contract is the generator's oracle

SomaWitness generated C text and then asked CBMC whether it was correct. SomaSynth fixes
the contract first and makes the frozen postcondition the objective of a solver:

1. **Sketch family.** For one task, a small parametric family of C bodies is instantiated:
   a finite grid of unit coefficients / shifts / clamp switch (W02), a closed-form
   normal-form grid (W04), or a bilinear coefficient vector solved by Z3 (W05). The hole is
   the parameter tuple; all family members are legal C in the frozen contract's vocabulary.
2. **Finite-test pruning.** A tiny initial test set (one seed input per task) is labelled by
   an **independent Python spec oracle** written from the prompt wording. Candidates whose
   value disagrees are dropped.
3. **Full-input Z3 equivalence.** For a surviving candidate, Z3 checks
   `precondition ∧ (candidate != frozen_postcondition)` — a quantifier-free BitVector
   formula (`QF_BV`, 64-bit 2's-complement, unsigned `UDiv` for W04, arithmetic shift for
   W02). **UNSAT = equal to the contract for every in-precondition input**; SAT yields a
   concrete counterexample input.
4. **CEGIS feedback.** Counterexamples are appended to the test set and the family is
   filtered again; rounds repeat until a candidate is UNSAT-proven or the budget is spent.
5. **Emit + solve-independent check.** The parameter tuple is mechanically rendered to a C
   body, spliced into the **frozen** `prefix` + `body` + `suffix`, and scored with
   `experiment_somawitness_v0_trial.score_one` (goto-cc → `--enforce-contract` → `cbmc`
   with the task's frozen backend: `--smt2` for W02/W04/W05). Only
   `VERIFICATION SUCCESSFUL` with `properties_failed == 0` is accepted.
6. **Spec-oracle boundary harness.** Separately, the emitted C is compiled with
   `clang -std=c99 -O1 -Wall -Wextra -fsanitize=undefined -fno-sanitize-recover=all`
   against named boundary vectors (SomaWitness/Harness-Hardening lineage) plus 64 random
   in-precondition vectors, expected values from the Python oracle.

The synthesizer reads only `task['prefix']`, `task['suffix']`, `task['fn']` and the contract.
`task['reference_body']` is read **only after synthesis** for a text comparison; it was not
an input to any search. `manual_per_input_patches = 0` in every record.

## 2. What was actually run (2026-12-21, this host, CPU)

Versions in the receipt: Python 3.15.2, Z3 5.3.3 (python module + `/opt/homebrew/bin/z3`),
CBMC 6.11.0 / goto-cc / goto-instrument, Apple clang 21.0.0. Seed 20261221. Single run.

| task | contract | family | initial tests | CEGIS rounds | cex fed back | Z3 checks (sat/unsat/unknown) | synth wall | CBMC | CBMC wall | boundary |
|---|---|---|---:|---:|---:|---|---:|---|---:|---|
| W02 | `biquad_q15_value` | 5 unit coeffs over signed product basis × shift 0..31 × clamp15 on/off (15,552) | 1 | 2 | 12 | 13 (12/1/0) | **15.767 s** | ACCEPTED 30/30 | 16.327 s | PASS 75/75 |
| W04 | `sum_multiples_below_u64` | `n=(bound+A)/(k+B); q=n*(n+C)/D; q*M` over A∈{-1,0,1}, B∈{0,1}, C∈{0,1,2}, D∈{1,2,4}, M∈{k,n,bound,1,2} (270) | 1 | 1 | 0 | 2 (1/1/0) | **1.019 s** | ACCEPTED 5/5 | 0.028 s | PASS 82/82 |
| W05 | `dot2_i32_exact` | `c0*a0x0+c1*a0x1+c2*a1x0+c3*a1x1+c4`, ci∈[-2,2] (3,125; Z3 solves coefficients on tests) | 1 | 1 | 0 | 1 (0/1/0) | **0.034 s** | ACCEPTED 10/10 | 21.284 s | PASS 81/81 |
| W01 | `isqrt16` | — | — | — | — | — | — | NOT ATTEMPTED (loop-bearing) | — | — |
| W03 | `slab_alloc_u32` | — | — | — | — | — | — | NOT ATTEMPTED (loop-bearing) | — | — |

Total script wall: **55.6 s** (includes CBMC proofs and two harness compiles/runs).
Per-check Z3 timeout was `min(60 s, remaining budget)`; there were **0 unknown/timeout**
checks. The 600 s per-task budget was never approached. `z3_unknown = 0` for all tasks.

### Synthesized bodies (verbatim from the receipt)

W02 (params: coefficients `[1,1,1,1,1]`, shift `15`, clamp15 on):
```c
  int64_t acc64 = ((int64_t)b0 * x) + ((int64_t)b1 * x1) + ((int64_t)b2 * x2) - ((int64_t)a1 * y1) - ((int64_t)a2 * y2);
  int32_t acc = (int32_t)acc64;
  int32_t v = acc >> 15;
  return clamp15(v);
```

W04 (params: A=-1, B=0, C=1, D=2, M=k):
```c
  uint64_t n = (bound - 1ULL) / k;
  uint64_t t = n * (n + 1ULL);
  uint64_t q = t / 2ULL;
  return q * k;
```

W05 (params: coefficients `[1,0,0,1,0]`):
```c
  int64_t t = ((int64_t)a0 * x0) + ((int64_t)a1 * x1);
  return (int32_t)t;
```

### What the CEGIS feedback did

- **W02** really used the loop. One seed vector (the hardened-185 original
  `x=1000, b0=16384 → 500`) leaves 162 of 15,552 candidates. Round 1 checked 12 of them:
  12 Z3 SAT counterexamples, fed back. Round 2 filtered to **one** survivor, which Z3
  proved UNSAT. This is the clearest CEGIS trace: 13 checks, 12 counterexamples, 15.72 s
  of Z3 time.
- **W04** round 1 had 12 candidates surviving test `(10,3)`. Candidate
  `(-1,0,0,1,'2')` was refuted by Z3 (SAT, 1 cex), then `(-1,0,1,2,'k')` was proven UNSAT
  in the same round (the loop checks up to 12 survivors per round).
- **W05** the single random seed (`w05_random`) plus Z3 parameter solving gave one
  coefficient vector that was already UNSAT-verified on the first check (no counterexample
  needed); the loop is the same code path.

## 3. Exact synthesis vs the manual reference

- **Exact synthesis (solver-derived): 3** — W02, W04, W05.
- **Manual per-input patches: 0.** No hard-coded input→output case; all three bodies are
  rendered from solver output (coefficients, shift, grid tuple).
- **Manual reference baseline (from SomaWitness, not a new run): 5/5 DISCHARGED** — the
  four existing W01–W05 references (W01/W03 included) already discharged through CBMC.
  Reference body text was **not** read by the synthesis path. After the fact, no emitted
  body equals its reference body after whitespace normalisation (formatting/local names
  differ), though W02/W04/W05 are the same mathematics.
- **Loop-bearing W01/W03: NOT ATTEMPTED**, not solved, not counted; v0 has no
  loop-invariant synthesis. The gate's loop-free branch is the one claimed.

## 4. Gate

The post-kill memo's SomaSynth gate: *≥2/5 (or ≥2/3 loop-free) verified implementations
within a fixed 10–30 minute budget per task, no manual edits; do not buy GPU time for it.*
This run used a fixed **600 s/task** budget and **met the loop-free branch: 3/3**, overall
**3/5**. The gate was taken from the memo, not separately preregistered in a protocol file
(a limitation). Decision in the receipt: `GATE_MET_LOOP_FREE` → expand to a fresh 10-spec
set (not done here). This is a mechanism probe, not a capability score.

## 5. Limits (honest)

1. **Sketch burden is the main limit.** Each task's family was hand-written. W02's
   "5 unit coefficients + shift + clamp15 switch", W05's bilinear coefficient family and
   W04's normal form are contract-informed. The solver fills holes; it does not invent an
   algorithm. The claim is *contract-guided completion within a given grammar*, not
   general program synthesis. A generic bottom-up expression enumerator (informal scratch
   run, not part of the receipt) reached a size-9 frontier of 67,693 distinct test-behaviour
   classes without reaching the W04 closed form's size-17 AST — so a generic engine was not
   obtained here.
2. **Only the loop-free 3 of 5 contracts were attempted.** W01/W03 need inductive loop
   invariants; v0 has no invariant-synthesis component and makes no claim about them.
3. **Trust boundary inherited from SomaWitness.** Contracts are analyst-authored
   references from the prompts; a prompt misreading is not re-audited. Z3 and CBMC are
   trusted oracles. "UNSAT" means equals the frozen postcondition in the encoded BV model
   (W02 signed right shift is the same arithmetic-shift reading the frozen reference uses).
4. **Boundary vectors are supplementary, not a proof of the prompt.** They are adapted from
   the Harness-Hardening v1 lineage and labelled by an independent Python oracle; the 3
   CBMC proofs are the acceptance evidence.
5. **Single deterministic seed, single run.** No repeat-variance study; small integer
   domains for coefficients/shift/grid are fixed a priori.
6. **No fresh 10-spec expansion, no LLM, no GPU.** Only these tiny contracts.

## 6. Reproduce

```bash
cd /Users/xmacbookm5/Projects/soma
python3 soma-next/moonshot/experiment_somasynth_v0.py \
  --out soma-next/moonshot/somasynth_v0_results.json \
  --budget-s 600 --cbmc-timeout 120
```

Requires `cbmc`, `goto-cc`, `goto-instrument` (6.11.0) and z3 on PATH, and the two frozen
SomaWitness files next to the script. Writes only `--out`; CBMC and harness work happen in
a temporary directory. A quick slice is `--only W05 --out /tmp/x.json`.

## 7. Artifact hashes (sha256)

| file | sha256 |
|---|---|
| `soma-next/moonshot/experiment_somasynth_v0.py` | `bdf0f868f6276c66e1a21e500cff8ee66b9593357f39f0372749e5f05f46f0ee` |
| `soma-next/moonshot/somasynth_v0_results.json` | `f717e25ca28a1611beebbf3de8e19c30281df9bf2c2f6e0312c7bab755c50a06` |
| `soma-next/moonshot/somawitness_v0_trial_tasks.json` (read-only input) | `cf0f3ec78d7769925347da55e5dd0a317c7dc6799caff1b2a9f3860ec929543d` |
| `soma-next/moonshot/experiment_somawitness_v0_trial.py` (read-only input) | `5527ee79784b685a586c62a3b67dd8109dfbb972f85d95666a3ec83a74db141b` |

The contract prefixes were re-hashed by the script and matched all five
`prefix_sha256` fields in the frozen task file (`contract_prefix_integrity`, all `ok`).
