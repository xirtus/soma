# SomaSynth v0.2 — REPAIR: non-answer-revealing contracts + transcription control (2026-12-21, CPU)

**Status:** repair attempt after the v0.1 audit. **The v0.1 capability/GO claim is withdrawn.**
This is a new, separate feasibility probe: no LLM, no GPU, no Colab, new files only, and
**no v0.1 task/result is reused as evidence**. The new claim is at most: on six fresh
declarative contracts that survive a mandatory postcondition-transcription control, a
hand-written sketch-family CEGIS loop can complete implementations — not a capability claim.

New files (this run):
- [`somasynth_v0_2_tasks.json`](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/somasynth_v0_2_tasks.json)
  — six fresh tasks V01–V06 (NL spec first, relational/quantified contracts, reference body);
- [`experiment_somasynth_v0_2.py`](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/experiment_somasynth_v0_2.py)
  — families, Z3 QF_BV checks, CEGIS, oracle boundary harness, validation, transcription
  control, sealed-protocol run;
- [`somasynth_v0_2_protocol.json`](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/somasynth_v0_2_protocol.json)
  — the protocol (with amendment record, see §4);
- [`somasynth_v0_2_reference_validation.json`](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/somasynth_v0_2_reference_validation.json);
- [`somasynth_v0_2_transcription_control.json`](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/somasynth_v0_2_transcription_control.json);
- [`somasynth_v0_2_results.json`](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/somasynth_v0_2_results.json);
- this note.

## Bottom line

- **REPAIR_FEASIBLE** by the sealed rule: **6/6** fresh tasks `SYNTHESIZED_CBMC_VERIFIED`
  (threshold ≥3/6, fixed before the synthesis run), **transcription control 0 accepted**
  from 5 harvested candidates, validation ok.
- All six: CBMC 6.11.0 via the frozen SomaWitness scorer `ACCEPTED` with 0 failed
  properties; independent Python-oracle boundary+64-random C harness (UBSan) PASS (469
  vectors); seed **20261223**; 600 s/task budget; whole synthesis run **3.82 s**.
- **The contracts do not contain a `return_value == <answer expression>` equality.** They
  are relational / quantified characterisations (ordering + divisibility/minimality,
  64-bit inequalities, `exists k: x == 2^k`, sortedness + permutation of old values,
  a forall over bytes, order + membership).
- **Mandatory anti-triviality control FAILS as required: 0 accepted.** A syntactic
  postcondition-transcription probe harvested only 5 candidate bodies (V03: `return 0;`,
  `return 1;`; V06: `return a;`, `return b;`, `return c;`), all CBMC-REJECTED; the other
  four contracts yielded no literal transcription candidate.
- **Honest seal chronology:** protocol, tasks and script were written and sealed **before
  any validation/control/synthesis run** (no pre-seal smoke). A post-seal *validation*
  bug (1-arg compile-shim macro vs `__CPROVER_assigns(*a,*b,*c)`) made V04's reference
  boundary harness fail to compile; we fixed the macro to variadic **before any synthesis
  run**, recorded a protocol amendment (script hash only), and re-validated. Gate, tasks,
  families and seed were never changed. This is a post-seal script hash amendment and is
  disclosed. See §4.
- Scope caveat: sketch families are hand-written; tasks, contracts and families were
  authored in the same process. This is **contract-guided completion**, not open-ended
  synthesis and not a capability score.

## 1. Repair design: NL spec first, non-answer-revealing contract

Each task was written as a natural-language spec first (`nl_spec` field), then a CBMC
contract expressing how the answer is *characterised*, not how to compute it. No
`__CPROVER_ensures(__CPROVER_return_value == <expression>)` is present. Six new functions:

| id | function | natural-language spec (short) | contract characterisation (not an answer expression) |
|---|---|---|---|
| V01 | `align_up_8_u32` | smallest multiple of 8 ≥ x, x ≤ 2^32−8 | ret ≥ x; ret % 8 == 0; ret−x < 8 |
| V02 | `avg_ceil_u32` | ceil((a+b)/2) without overflow | 64-bit: 2·ret ≥ a+b and 2·ret < a+b+2; ret ≤ 2^32−1 |
| V03 | `is_pow2_u32` | 1 iff x is a power of two | ret∈{0,1}; ret==1 ⟺ (x≠0 ∧ **∃k<32: x==2^k**) |
| V04 | `sort3_i32` | sort three distinct int32 objects in place | `*a≤*b≤*c`; the final triple is a **permutation of `__CPROVER_old`** values; `assigns` frame |
| V05 | `reverse_bytes_u32` | reverse the four bytes | **∀i<4**: byte i of ret == byte 3−i of x |
| V06 | `max3_u32` | maximum of three uint32 values | ret ≥ a,b,c; ret ∈ {a,b,c} |

(V01/V02/V04/V06 are not direct identities; V03 uses `__CPROVER_exists`, V05
`__CPROVER_forall`; V04 is a pointer/frame contract. Reference bodies exist only for
oracle validation and are never read by the synthesis path.)

## 2. Mandatory anti-triviality control — postcondition transcription

`--control` implements, from the frozen ensures text only, the auditor-style syntactic
probe:

1. for every top-level `||` disjunct `__CPROVER_return_value == EXPR` → emit
   `return (EXPR);` (this is the v0.1 leak: there it produced the literal answer);
2. for every clause `COND ==> __CPROVER_return_value == EXPR` (non-quantified) → emit
   `if (COND) return (EXPR);`.

It compiles each harvested body into `prefix + body + suffix` and sends it to the same
frozen CBMC scorer. No oracle and no search is involved. **The control passes only when
`accepted_total == 0`**, and the protocol requires that for any GO.

Result (receipt): **5 candidates across 2 of 6 tasks, 0 ACCEPTED**.
V03 → `return 0;` and `return 1;` (both REJECTED); V06 → `return a;`, `return b;`,
`return c;` (all REJECTED). V01/V02/V04/V05 yield **no** usable literal candidate.

Honest scope of the control: it is a *syntactic* transcription probe (our reconstruction
of the auditor's probe; not a bit-identical copy). It does not prove that no
postcondition-only synthesis is possible in principle — a sufficiently strong solver can
turn a complete functional characterisation into code, which is what contract-based
synthesis is. It does show that the v0.1 leak (literal answer RHS) is gone and that the
obvious copy-the-postcondition attack fails 0/6 here.

## 3. What ran (sealed run)

`--validate` (pre-run): 6/6 reference bodies CBMC-ACCEPTED (property totals 3,3,3,208,3,8,
0 failed); 6/6 oracle boundary harness PASS (469 vectors = 85 named + 384 random);
6/6 trivial wrong mutants (`return 0;`; V04 empty body) CBMC-REJECTED and boundary FAIL.
`validation_ok = true`.

Sealed synthesis run (first synthesis execution of V01–V06):

| id | family (hand-written) | size | init | rounds | cex fed | Z3 sat/unsat/unk | synth s | CBMC props | CBMC s | boundary |
|---|---|---:|---:|---:|---:|---|---:|---|---:|---|
| V01 | alignment forms: `(x+C)&maskK`, `((x+C)>>K)<<K`, `((x+C)/D)*D`, rem forms | 250 | 1 | 2 | 12 | 12/1/0 | 0.170 | 3/3 | 0.014 | PASS 82 |
| V02 | ceil-average bit identities, K over 0..31 | 128 | 1 | 1 | 0 | 0/1/0 | 0.065 | 3/3 | 0.041 | PASS 80 |
| V03 | 10 power-of-two condition templates `? 1 : 0` | 10 | 1 | 1 | 0 | 0/1/0 | 0.008 | 3/3 | 0.034 | PASS 80 |
| V04 | 3 compare-exchanges over 6 ordered pairs of 3 locals, writeback | 216 | 1 | 1 | 0 | 1/1/0 | 0.062 | 208/208 | 0.193 | PASS 78 |
| V05 | 24 assignments of the 4 source bytes to the 4 output byte positions | 24 | 1 | 1 | 0 | 0/1/0 | 0.004 | 3/3 | 0.029 | PASS 75 |
| V06 | umax3/umin3 expression trees over permutations | 48 | 1 | 1 | 0 | 0/1/0 | 0.039 | 8/8 | 0.046 | PASS 74 |

Totals: **19 Z3 checks (13 SAT counterexamples, 6 UNSAT proofs, 0 unknown), 12
counterexamples fed back, synthesis wall 0.348 s, CBMC wall 0.357 s, run 3.82 s**; 469
boundary vectors. `contract_source = candidate_verbatim` for all six.

Machine-derived bodies (verbatim):

```c
/* V01 */ return (x + 7u) & 0xFFFFFFF8u;
/* V02 */ return (a | b) - ((a ^ b) >> 1);
/* V03 */ return (x != 0u) && ((x & (x - 1u)) == 0u) ? 1 : 0;
/* V04 */ 3 compare-exchanges: (0,1) (0,2) (1,2) on x0,x1,x2=*a,*b,*c, then *a=x0,*b=x1,*c=x2
/* V05 */ return (((x>>0)&0xFFu)<<24) | (((x>>8)&0xFFu)<<16) | (((x>>16)&0xFFu)<<8) | (((x>>24)&0xFFu)<<0);
/* V06 */ return umax3(umax3(a, b), c);
```

After-the-fact text comparison: V02 and V06 equal the reference body after whitespace
normalisation; the others are equivalent mathematics rendered differently. Reference
bodies were not synthesis inputs; `manual_per_input_patches = 0`.

## 4. Seal chronology, amendment, and what "preregistered" means here

- **Before the seal (authoring only):** NL specs → contracts → reference bodies; CBMC was
  used to confirm the reference bodies discharge their contracts (contract validity). No
  synthesis family outcome, no CEGIS run, no oracle-boundary validation, no transcription
  control, and no smoke was run.
- **Seal:** `somasynth_v0_2_protocol.json` written (`sealed_utc` before the stages below),
  fixing seed 20261223, 600 s/task, gate (zero accepted transcription candidates; ≥3/6
  verified; validation ok), family definitions/sizes, acceptance rules and task/script
  hashes.
- **After seal, before synthesis:** ran `--validate`. First attempt gave
  `validation_ok=false` because V04's reference boundary harness did not compile: the
  compile shim defined `__CPROVER_assigns(x)` with one argument, while V04 has
  `__CPROVER_assigns(*a, *b, *c)`. **Fix:** changed the compile shim macros to variadic.
  This changed the script hash only. A protocol `amendments` record was added (script
  sha256 before/after, reason, stage), then validation was re-run and passed (6/6,6/6,6/6).
  No synthesis run existed when this fix was made. Gate/tasks/families/seed unchanged.
  This is a disclosed post-seal script amendment; a strict reading may discount the
  "untouched after seal" property.
- **Then (first synthesis execution):** `--control` (0 accepted), then `--run` (6/6
  verified). The run verifies the amended script sha256 against the protocol.

## 5. Gate and decision

Sealed gate: **GO_REPAIR (REPAIR_FEASIBLE) iff** (a) transcription control accepted_total
== 0, (b) ≥3 of 6 tasks SYNTHESIZED_CBMC_VERIFIED in the fixed 600 s/task budget, (c)
validation ok. Result: (a) 0, (b) 6/6, (c) true → **REPAIR_FEASIBLE**.
This is a feasibility verdict for the repair mechanism, **not** a capability claim; the
v0.1 GO is withdrawn.

## 6. Limits

1. **Hand-written sketch families, co-authored tasks.** Families were written knowing the
   tasks/contracts. 6/6 says the loop closes these supplied grammars; it does not show
   algorithm discovery or generalisation. This is contract-guided completion only.
2. **Contract style is a human choice.** Relational/quantified characterisations avoid the
   v0.1 transcription leak; they do not make synthesis easy in general. Other contracts
   may be under- or over-constrained; prompt fidelity is inherited from the analyst.
3. **The transcription control is syntactic.** It stops copy-the-ensures-RHS attacks; it
   cannot rule out all postcondition-only derivations.
4. **Post-seal validation-bug amendment** (§4): disclosed, only the compile shim was
   changed, no synthesis outcome existed before it. A strict preregistration audit may
   hold this against the "sealed before any run" claim.
5. **Tiny loop-free tasks only**, single deterministic seed, single run, no variance
   study; Z3/CBMC are trusted oracles. No LLM, GPU, capability or benchmark score.

## 7. Reproduce

```bash
cd /Users/xmacbookm5/Projects/soma
python3 soma-next/moonshot/experiment_somasynth_v0_2.py --validate
python3 soma-next/moonshot/experiment_somasynth_v0_2.py --control
python3 soma-next/moonshot/experiment_somasynth_v0_2.py --run
```

`--run` refuses unless the task and script sha256 match the amended sealed protocol.
(The first `--validate` after the seal is described in §4; `--validate` writes the
validation receipt which the results reference by sha256.)

## 8. Hashes (sha256)

| file | sha256 |
|---|---|
| `somasynth_v0_2_tasks.json` | `f9a3a7ec5a5ff748a7177230ac5a20401452ef3d082d0114894b4b77a10c2fb3` |
| `experiment_somasynth_v0_2.py` (amended, before synthesis) | `9366a7ff06ba719e35d2f93b8f08bc90e843b091f9ee8cb3aecdb642df11b33b` |
| `somasynth_v0_2_protocol.json` (amended) | `af22e5dda59811b6322bbc613dcf0f8e82dc9ef261ae753a2c2da7d15b82029e` |
| `somasynth_v0_2_reference_validation.json` | `291d1752c266ff98bd92b7875ecfced53f372ade11b69abe3102a9ad0582a89a` |
| `somasynth_v0_2_transcription_control.json` | `bfa9f141359a12becb81dc9e9b9adc7f30078754d20c607e66347e81321dc0fc` |
| `somasynth_v0_2_results.json` | `0c309daac2c2a84efebf3dc160b4c33d7d87f15e3796625d290ee27bdbd81d2b` |

The protocol's `files` block carries tasks sha256 and the amended script sha256 plus the
`amendments` record (old script hash `7138140c…`, new `9366a7ff…`).
