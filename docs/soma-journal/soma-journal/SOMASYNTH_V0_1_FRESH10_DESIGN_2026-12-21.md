# SomaSynth v0.1 — preregistered fresh-10 expansion + exploratory loop add-on (2026-12-21, CPU)

**Status:** follow-up to [SomaSynth v0](/Users/xmacbookm5/Projects/soma/docs/soma-journal/SOMASYNTH_V0_DESIGN_2026-12-21.md).
New mechanism probe only: no LLM, no GPU, no Colab, no existing file modified. Ten **new**
contracts F01–F10 (no W01–W05 contract is reused for the claim). A separate, clearly
labelled **exploratory** loop-invariant sweep for W01/W03 is reported at the end and is
**not** part of the fresh-10 gate.

New files (all this run):
- this design note;
- [`somasynth_v0_1_fresh_tasks.json`](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/somasynth_v0_1_fresh_tasks.json)
  — the 10 fresh contracts (prefix/suffix + reference body);
- [`experiment_somasynth_v0_1_fresh.py`](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/experiment_somasynth_v0_1_fresh.py)
  — fresh families, Z3 QF_BV equivalence checks, CEGIS, oracle boundary harness, validation,
  sealed-protocol check, run;
- [`somasynth_v0_1_reference_validation.json`](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/somasynth_v0_1_reference_validation.json)
  — pre-seal reference/oracle validation receipt;
- [`somasynth_v0_1_protocol.json`](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/somasynth_v0_1_protocol.json)
  — the sealed preregistration (hashes, seed, gate, families, disclosure);
- [`somasynth_v0_1_results.json`](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/somasynth_v0_1_results.json)
  — the sealed fresh-10 run receipt;
- [`experiment_somasynth_v0_1_loop_explore.py`](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/experiment_somasynth_v0_1_loop_explore.py)
  and [`somasynth_v0_1_loop_explore_results.json`](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/somasynth_v0_1_loop_explore_results.json)
  — the exploratory loop-bearing add-on (not in the claim).

Read-only inputs: the [v0 design](/Users/xmacbookm5/Projects/soma/docs/soma-journal/SOMASYNTH_V0_DESIGN_2026-12-21.md),
[`somawitness_v0_trial_tasks.json`](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/somawitness_v0_trial_tasks.json) (read only by the loop add-on),
[`experiment_somawitness_v0_trial.py`](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/experiment_somawitness_v0_trial.py) (frozen CBMC scorer).

## Bottom line

- **Sealed fresh-10 run: 10/10 `SYNTHESIZED_CBMC_VERIFIED`; gate GO** (`≥4/10`, fixed before
  the run). Seed `20261222`, fixed **600 s/task budget** (unused: the whole sealed run took
  **4.65 s**). No manual per-input patch, no manual body edit.
- Every task: CBMC 6.11.0 via the **same frozen SomaWitness scorer** returned `ACCEPTED`
  with `properties_failed == 0`; the independent oracle boundary+random C harness with
  UBSan **PASS**ed (762 vectors total, 122 named + 640 random).
- Pre-seal oracle validation: **10/10 reference bodies CBMC-ACCEPTED**, **10/10 oracle
  boundary PASS**, **10/10 trivial `return 0;` mutants CBMC-REJECTED** (and their boundary
  harnesses FAIL).
- **Disclosure:** the protocol was sealed after a pre-seal 60 s/task pipeline smoke had
  already produced 10/10. This is therefore a **frozen-protocol confirmation, not a blinded
  prediction**. Two pipeline bugs were fixed before sealing (see §5). No gate, seed, task or
  family was changed after the seal.
- **Exploratory loop add-on (not in the gate):** hand-written loop sketches for W01/W03 with
  invariant atoms taken from the SomaWitness reference annotations were accepted by CBMC
  **only with the full atom sets**; no proper non-empty subset was accepted. This is
  invariant-candidate completion, not automatic invariant synthesis.
- **Scope caveat, unchanged:** sketch families are hand-written and tasks were authored in
  the same project. This measures contract-guided completion within a supplied grammar,
  not open-ended program synthesis, not a capability score.

## 1. The fresh 10 specs (F01–F10)

All are loop-free, pure, single-function C99 contracts in the SomaWitness style
(`__CPROVER_requires` / `__CPROVER_ensures`; `prefix` is frozen and hashed). Reference
bodies exist only for oracle validation and are **never read by the synthesis path**.

| id | function | prompt-level spec | reference body |
|---|---|---|---|
| F01 | `clamp_i32` | clamp x to [lo,hi], precondition lo≤hi | if-chain |
| F02 | `max3_i32` | largest of a,b,c | `imax3(imax3(a,b),c)` |
| F03 | `median3_i32` | median of a,b,c (contract: element, ≥2 inputs ≤ it, ≥2 inputs ≥ it) | 3-step sorting network |
| F04 | `signum_i32` | 1 / 0 / −1 by sign | `(x>0)-(x<0)` |
| F05 | `sat_add_i32` | a+b saturated to int32 range | int64 sum + two thresholds |
| F06 | `abs_diff_u32` | |a−b| as uint32 | `a>=b ? a-b : b-a` |
| F07 | `avg_floor_u32` | floor((a+b)/2) without overflow | `(a&b)+((a^b)>>1)` |
| F08 | `swap16_u32` | exchange the 16-bit halves | `(x>>16)∣(x<<16)` |
| F09 | `clamp_i32_to_i16` | clamp int32 into int16 range | ternary clamp |
| F10 | `align_down_8_u32` | x rounded down to a multiple of 8 | `x & ~7u` |

**Pre-seal validation (before the sealed run).** `--validate` wrote a receipt: all 10
reference bodies CBMC-ACCEPTED (via the frozen scorer, 10/10), all 10 compiled reference
boundary harnesses PASS (clang 21, `-fsanitize=undefined -fno-sanitize-recover=all`), and
all 10 `return 0;` mutants were REJECTED by CBMC and FAILed their boundary harnesses.
This also checks that the Python oracle agrees with the compiled reference on the vectors,
and that every vector satisfies its precondition. `validation_ok = true`.

## 2. Mechanism (same contract-first CEGIS, new families)

For each fresh contract the pipeline is: finite hand-written **sketch family** → prune by
**independent Python oracle** on a single seed test → for surviving candidates, Z3 proves
`pre ∧ (candidate ≠ frozen_postcondition)` UNSAT over all in-precondition inputs
(QF_BV: signed comparisons for int types, `U*` for uint32, `LShR`, 64-bit sign-extension)
→ SAT gives a counterexample fed back to the tests (CEGIS) → emit C → **frozen CBMC
scorer** → **oracle boundary harness**. Only `ACCEPTED` + `properties_failed==0` + boundary
PASS is counted; timeout/unknown never counts.

| id | hand-written family (sizes fixed in the sealed protocol) | size | init. tests | CEGIS rounds | cex fed back | Z3 checks sat/unsat/unk | synth s | CBMC props | CBMC s | boundary |
|---|---|---:|---:|---:|---:|---|---:|---|---:|---:|
| F01 | nested ternary: 10 comparisons × values {x,lo,hi} | 2700 | 1 | 2 | 12 | 12/1/0 | 0.118 | 4/4 | 0.055 | PASS 77 |
| F02 | imax3/imin3 trees over permutations of a,b,c | 48 | 1 | 1 | 0 | 0/1/0 | 0.074 | 8/8 | 0.021 | PASS 74 |
| F03 | 3 compare-exchanges over 6 ordered pairs + final index | 648 | 1 | 2 | 12 | 12/1/0 | 0.269 | 3/3 | 0.675 | PASS 76 |
| F04 | nested ternary: 6 sign predicates × values {−1,0,1} | 972 | 1 | 1 | 0 | 10/1/0 | 0.029 | 3/3 | 0.008 | PASS 75 |
| F05 | int64 sum + upper/lower threshold grid (36) | 36 | 1 | 2 | 12 | 12/1/0 | 0.057 | 5/5 | 0.017 | PASS 77 |
| F06 | 4 comparisons → a−b or b−a | 16 | 1 | 1 | 0 | 1/1/0 | 0.031 | 1/1 | 0.029 | PASS 76 |
| F07 | bitwise average identities (158 shifts/forms) | 158 | 1 | 1 | 0 | 0/1/0 | 0.019 | 1/1 | 0.015 | PASS 76 |
| F08 | `(x>>K) OP (x<<L)`, OP∈{∣,^,+}, K,L 0..31 | 3072 | 1 | 1 | 0 | 0/1/0 | 0.006 | 1/1 | 0.008 | PASS 75 |
| F09 | i16 clamp thresholds grid (36) | 36 | 1 | 1 | 0 | 2/1/0 | 0.033 | 1/1 | 0.010 | PASS 76 |
| F10 | mask / shift / rem / submask alignment forms | 88 | 1 | 1 | 0 | 2/1/0 | 0.027 | 4/4 | 0.013 | PASS 80 |

Totals: **61 Z3 checks (51 SAT counterexamples, 10 UNSAT proofs, 0 unknown)**, 36
counterexamples fed back, **synthesis wall 0.663 s**, CBMC wall 0.851 s, script wall
**4.65 s**; boundary vectors **762** (122 named + 640 random). All ten `candidate_body`
records had `contract_source = candidate_verbatim`; `manual_per_input_patches=0`.

Selected synthesised bodies (all `ACCEPTED` by CBMC):

```c
/* F07 */ return (a & b) + ((a ^ b) >> 1);
/* F08 */ return (x >> 16) | (x << 16);
/* F10 */ return x & 0xFFFFFFF8u;
/* F03 (order-4 network from the 648-candidate family) */
  if (v0 > v1) { ... }  if (v0 > v2) { ... }  if (v1 > v2) { ... }  return v1;
```

After-the-fact text comparison: 5/10 bodies equal the reference body after whitespace
normalisation (F02,F05,F06,F07,F08); the other 5 are semantically the same mathematics in
different rendering/local names (F01,F03,F04,F09,F10). The reference body was not input.

## 3. Pre-registration and gate

- Protocol file sealed at `2026-12-21T09:55Z` **before** the sealed run; the run refuses to
  start unless the sha256 of the fresh tasks file, this script and the validation receipt
  match the sealed values (`protocol_hash_checks` all true in the results).
- **Seed 20261222**, per-task 600 s budget, CBMC timeout 120 s, ≤12 Z3 checks/round, single
  deterministic pass, no retry / family search after sealing.
- **Gate (fixed in the protocol):** GO iff **≥4 of 10** fresh contracts are
  `SYNTHESIZED_CBMC_VERIFIED` within the fixed budget, no manual patch/edit and the sealed
  hashes intact; else KILL. Result: **10/10 → `GO_FRESH10`, gate_met=true**.
- Protocol also records the family definitions/sizes, acceptance definition, and the
  disclosure below.

**Pre-seal disclosure (important for interpreting the "preregistered" label).** During
development, a 60 s/task smoke with a dummy protocol produced 10/10 after two bugs were
fixed (below). That smoke is not the claim and its output was discarded, but it was seen
before the seal; the sealed 600 s/task run is a **frozen-protocol confirmation, not a
blind prediction**. Its force is that no task, family, seed or threshold changed afterwards.

Two bugs found and fixed **before** sealing (all hashes after the fixes):
1. F03's original median contract was too weak (any input passed "≥ one, ≤ one"). It was
   strengthened to "an input, at least two inputs ≤ it, at least two inputs ≥ it"; the
   crafted weak candidate that had been CBMC-ACCEPTED was then rejected.
2. F06's Z3 condition used signed comparison for the `uint32_t` C comparison, so no
   candidate could verify. Fixed to unsigned `UGE/UGT/ULE/ULT`. (Found by the smoke.)

## 4. Limits (unchanged honesty)

1. **Hand-written sketch families.** These ten families were written by the same process
   that chose the tasks; they were informed by the contracts. This is contract-guided
   completion in a supplied grammar, **not** open-ended program synthesis. The 10/10 says
   the mechanism closes these ten supplied grammars, nothing more.
2. **Pre-registration not blind** (see §3). Single seed, single run, no variance study.
3. **Trust boundary.** Z3 QF_BV and CBMC 6.11.0 are trusted oracles; contracts are
   analyst-authored and prompt fidelity is inherited from them (not re-audited).
4. **Only these tiny loop-free contracts.** No fresh-set generalisation claim, no LLM
   comparison, no capability or benchmark score, no GPU.
5. Boundary vectors are from a named-edge + random harness labelled by the Python oracle;
   the full-input CBMC proof is the acceptance evidence.

## 5. Exploratory loop-bearing add-on (NOT part of the fresh-10 gate)

`experiment_somasynth_v0_1_loop_explore.py` takes the frozen W01/W03 trial tasks and a
**hand-written loop sketch** (annotations stripped): W01 binary search `lo/hi`; W03
bit-scan `i`/`b`. Search variable = a non-empty subset of invariant atoms from the
SomaWitness reference annotations (4 atoms W01, 3 atoms W03), plus with/without the
reference `__CPROVER_decreases`. Acceptance = the same frozen CBMC scorer.

| task | full atom set + decreases | full atom set, no decreases | proper subsets swept | proper-subset outcome |
|---|---|---|---|---|
| W01 `isqrt16` | ACCEPTED 14/14, 1.537 s | ACCEPTED 13/13, 1.673 s | 14 (all) | 0 accepted, 8 REJECTED, 6 TIMEOUT @20 s |
| W03 `slab_alloc_u32` | ACCEPTED 102/102, 0.114 s | ACCEPTED 101/101, 0.144 s | 6 (all) | 0 accepted, 6 REJECTED |

So the invariant-candidate **completion** works for both loop-bearing contracts when the
full atom set is offered, and no proper subset was accepted inside the budget. This is a
feasibility look only: bodies are hand-written sketches, atoms are the reference's own
annotations, W01's TIMEOUTs are not refutations, and nothing here enters the 10-task gate
or any claim. It is a pointer to the next mechanism (invariant synthesis), not a result.

## 6. Reproduce

```bash
cd /Users/xmacbookm5/Projects/soma
# (validation receipt + protocol + results are already sealed; do not rewrite them in place)
python3 soma-next/moonshot/experiment_somasynth_v0_1_fresh.py --validate --validation-out /tmp/val.json   # pre-seal re-check only
python3 soma-next/moonshot/experiment_somasynth_v0_1_fresh.py --run          # checks sealed hashes, writes results
python3 soma-next/moonshot/experiment_somasynth_v0_1_loop_explore.py --cbmc-timeout 20 --budget-s 300
```

`--validate` writes the validation receipt and would change its sealed hash; only the
existing sealed receipt (hash below) is the one the protocol refers to. `--run` requires
Z3, CBMC 6.11.0, the frozen SomaWitness scorer and the fresh task file.

## 7. Artifact hashes (sha256)

| file | sha256 |
|---|---|
| `somasynth_v0_1_fresh_tasks.json` | `72d8da36c5e04e830a1c10a6af9fee2bebb3c9e35d7786bc4aab14e1643f97f0` |
| `experiment_somasynth_v0_1_fresh.py` | `387e39e23a799834d992574aa183b3caa92c8b396e00ab2734d6a8705985d454` |
| `somasynth_v0_1_reference_validation.json` | `6a8f1bf2415c66103f4303f1fb5ddf967daec45898eeb90ea57b0949bcb1c4f5` |
| `somasynth_v0_1_protocol.json` | `6d018a437bbf1243682958f91bf581f51f2e125c3e7e086e2cbaa8675eeecd00` |
| `somasynth_v0_1_results.json` | `5a4720e29555c04df3dad0c8c41321e84b5c08d781cb9c7c32efb8d4c49c408a` |
| `experiment_somasynth_v0_1_loop_explore.py` | `22ef966313234fa679c6536ab1aa29cb7b35bf6306cf79dfb493fd5ad02c1f1e` |
| `somasynth_v0_1_loop_explore_results.json` | `da237a1ca53e3628a7d3ffe31e334d537a9396f02ed694d0185735327c98ec5a` |

The sealed protocol stores these same hashes for tasks/script/validation (and for the
frozen `experiment_somawitness_v0_trial.py` scorer, `5527ee79…`), and the sealed run's
`protocol_hash_checks` are all true.
