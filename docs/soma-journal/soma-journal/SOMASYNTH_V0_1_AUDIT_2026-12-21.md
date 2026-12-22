# SomaSynth v0.1 fresh-10 GO — independent audit (2026-12-21, CPU)

**Verdict: CONFIRMED_WITH_CAVEATS.**

The sealed 10/10 `GO_FRESH10` outcome reproduces exactly and the artifact hashes are
intact. But the GO is a **post-smoke frozen confirmation**, not independent
preregistration, and the ten contracts largely **state the answer** (an audit
transcription probe got 10/10 without using any sketch family). The narrow claim is
true; it is not evidence of synthesis discovery or capability.

No existing file was modified and no GPU was used. Reproduction wrote only under
`/tmp/somasynth_audit/`. New files: this memo and
[the evidence JSON](/Users/xmacbookm5/Projects/soma/docs/soma-journal/SOMASYNTH_V0_1_AUDIT_2026-12-21.json).

## 1. Deterministic reproduction

I ran the sealed run with the output redirected to a temp path:

```
python3 soma-next/moonshot/experiment_somasynth_v0_1_fresh.py --run --out /tmp/somasynth_audit/repro_results.json
```

- `protocol_hash_checks` were all true; result was **10/10
  `SYNTHESIZED_CBMC_VERIFIED`**, `gate_met=true`, `decision=GO_FRESH10`.
- Every decision-relevant field matched the sealed JSON exactly: candidate body,
  `candidate_body_sha256`, selected params, CEGIS rounds, Z3 sat/unsat/unknown counts,
  survivor counts, CBMC verdict/property counts, boundary status/vector counts.
- Only wall-clock fields differ: total **5.83 s vs 4.65 s sealed**; synthesis sum
  0.776 s vs 0.663 s; CBMC sum 0.957 s vs 0.851 s. Normal timing noise.
- Recomputed totals: **61 Z3 calls = 51 SAT + 10 UNSAT + 0 unknown**, 36
  counterexamples fed back, **31 CBMC properties, 0 failed**, 10/10 ACCEPTED,
  **762 boundary vectors = 122 named + 640 random**, all 10 boundary harnesses PASS.
  `cbmc.steps` all rc 0 / not timed out; candidate `manual_per_input_patches` all 0.
- W01/W03 loop add-on reproduction: identical verdict sequence (see §7).

**Seed note.** `cegis()` creates `rng = random.Random(SEED + 1000 + task)` at
[fresh.py:1113](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/experiment_somasynth_v0_1_fresh.py#L1113)
but never uses it; the synthesis is deterministic enumeration, and
`boundary_vectors` uses the module SEED constant rather than `protocol["seed"]`.
Seed 20261222 is therefore nominal for synthesis; determinism comes from candidate
ordering, not the seed.

## 2. Hashes and receipts

All design-table sha256 values match the actual files, and the protocol's four
`files[*].sha256` match. Recomputed (all exact):

| file | sha256 |
|---|---|
| `somasynth_v0_1_fresh_tasks.json` | `72d8da36c5e04e830a1c10a6af9fee2bebb3c9e35d7786bc4aab14e1643f97f0` |
| `experiment_somasynth_v0_1_fresh.py` | `387e39e23a799834d992574aa183b3caa92c8b396e00ab2734d6a8705985d454` |
| `somasynth_v0_1_reference_validation.json` | `6a8f1bf2415c66103f4303f1fb5ddf967daec45898eeb90ea57b0949bcb1c4f5` |
| `somasynth_v0_1_protocol.json` | `6d018a437bbf1243682958f91bf581f51f2e125c3e7e086e2cbaa8675eeecd00` |
| `somasynth_v0_1_results.json` | `5a4720e29555c04df3dad0c8c41321e84b5c08d781cb9c7c32efb8d4c49c408a` |
| `experiment_somasynth_v0_1_loop_explore.py` | `22ef966313234fa679c6536ab1aa29cb7b35bf6306cf79dfb493fd5ad02c1f1e` |
| `somasynth_v0_1_loop_explore_results.json` | `da237a1ca53e3628a7d3ffe31e334d537a9396f02ed694d0185735327c98ec5a` |
| frozen `experiment_somawitness_v0_trial.py` | `5527ee79784b685a586c62a3b67dd8109dfbb972f85d95666a3ec83a74db141b` |

- All 10 `prefix_sha256` recompute correctly. All 10 `candidate_body_sha256` and
  `candidate_source_sha256` (prefix + `"\n"` + body + `"\n"` + suffix) recompute.
- All 10 `cbmc.contract_source == "candidate_verbatim"`; all 10
  `contract_source_check == "prefix_verbatim"`. `body_equals_reference_body_after_ws_norm`
  is true for exactly **F02,F05,F06,F07,F08 (5/10)**, as reported.
- The `prefix_verbatim` check is `t["prefix"] in full`, where `full` was just built
  from that prefix — it proves the contract was not weakened, but it is a tautology,
  not an independent check.
- Validation receipt: all 10 reference bodies ACCEPTED (0 failed properties), all 10
  reference boundary harnesses PASS, all 10 `return 0;` mutants REJECTED and their
  boundary harnesses FAIL, all prefix hashes OK, all vectors in precondition.
  `validation_ok=true`.
- **Timestamp anomaly:** `fresh_tasks.json.created_utc` says
  `2026-12-21T10:05:00Z`, i.e. **after** the `sealed_utc 09:55:35.878129Z` and after the
  results (`09:55:43.438980Z`), although the file mtime is `09:54:58Z` (before).
  The internal creation field is therefore unreliable; the hash is the evidence that
  matters. Also `manual_per_input_patches=0` is hard-coded
  ([fresh.py:1222](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/experiment_somasynth_v0_1_fresh.py#L1222)),
  not a measured counter — code review found no patch mechanism.

## 3. Leak / hard-coding review

- `cegis(tid, spec, ...)` ([fresh.py:1110](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/experiment_somasynth_v0_1_fresh.py#L1110-L1164))
  receives only the per-task spec (candidate list, eval/emit/verify); it does not
  receive the task dict. `reference_body` appears only at
  [fresh.py:1043](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/experiment_somasynth_v0_1_fresh.py#L1043)
  (`--validate`) and
  [fresh.py:1226](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/experiment_somasynth_v0_1_fresh.py#L1220-L1228)
  (post-hoc whitespace text comparison). The synthesis path never reads it. Confirmed
  by grepping all uses.
- No selected answer bodies/literals are hard-coded in the synthesis script; emits are
  uniform per-family templates over enumerated parameters. No per-input patch table.
- Caveat: the "independent Python spec oracle" (`ORACLES`,
  [fresh.py:122](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/experiment_somasynth_v0_1_fresh.py#L122-L178))
  is itself a hand-written implementation of every answer, e.g. `oracle_F01` is the
  clamp branch, `oracle_F03` is `sorted(t)[1]`, `oracle_F07` is `((a+b)//2)&MASK32`,
  `oracle_F10` is `x - x%8`. So the script contains full solution semantics
  regardless of `reference_body`; "independent" means "not copied from reference body",
  not "solution not otherwise present".

## 4. "Protocol sealed after the 60 s smoke" — what the GO really is

The protocol itself discloses a pre-seal smoke at 60 s/task that had already produced
10/10 (4.39 s); the smoke output was discarded and no smoke artifact remains. I found
no independent trace of it. Timeline is consistent with the disclosure: validation
created `09:55:17.994Z`, protocol sealed `09:55:35.878Z`, results `09:55:43.439Z`
(script mtime 09:55:07Z; task mtime 09:54:58Z).

Two pre-seal edits are disclosed: F03's median contract was strengthened (the earlier
weak contract admitted a bogus candidate); F06's Z3 comparison was fixed from signed
to unsigned (`UGE/UGT/ULE/ULT`, now in the code). No prior version is retained to
verify either edit. After the seal the hashes are unchanged and the re-run matches.

**Assessment: this is post-smoke confirmation only, not a meaningful independent
preregistered test.** The success (10/10) was already known before the seal; the same
tasks/script/families/seed were reused; only the budget changed (60 s → 600 s). Sealing
prevents post-hoc cherry-picking and makes the official run reproducible, but supplies
no new evidence about whether this mechanism would succeed on unseen work. With an
observed 10/10 smoke and a fixed ≥4/10 gate, the gate decision carried effectively
zero risk. The honest label is "frozen-protocol confirmation".

## 5. Weakness probe: the contracts are the answer; the families are contract-derived

I wrote **one** body per task by transcribing its postcondition, then scored it with
the frozen CBMC scorer and the boundary harness in a temp dir. Result: **10/10 CBMC
ACCEPTED (0 failed properties), 10/10 boundary PASS, all `candidate_verbatim`** — with
no sketch family and no CEGIS. Bodies and full outputs are in the audit JSON.

- Six postcondition RHS are already a C expression equal to the answer:
  - F05: `rv == ((int64_t)a+(int64_t)b > 2147483647LL ? 2147483647 : (... < -2147483648LL ? -2147483648 : (int32_t)(...)))`
  - F06: `rv == (a >= b ? a - b : b - a)` — the reference body
  - F07: `rv == (uint32_t)(((uint64_t)a + (uint64_t)b) >> 1)`
  - F08: `rv == (uint32_t)((x >> 16) | (x << 16))` — the reference body
  - F09: `rv == (x > 32767 ? (int16_t)32767 : (x < -32768 ? (int16_t)-32768 : (int16_t)x))` — the reference body
  - F10: `rv == x - (x % 8u)` plus `%8==0`, `<=x`, `x-rv<8` — a one-line answer
- F01 and F04 are complete case tables (`x<lo`, `x>hi`, in-range; and x>0/x<0/x==0 →
  1/-1/0); F02/F03 are full characterizations (max: ≥ all + is an input; median: is an
  input + at least two ≤ it and two ≥ it). All four are trivial to write from the
  ensures alone, as my probe shows.
- The family literals are the contract's own predicates/thresholds: F01's 10 guard
  predicates, F04's 6 sign predicates and {-1,0,1}, F05/F09's endpoint grids,
  F10's `x - x%K` form. Tasks and families were authored by the same process from the
  same contract, so the family is **not an independent search space**; it embeds the
  intended answer shape.
- Search is minimal: selected solution ranks in its enumeration are F02 **1/48**,
  F06 2/16, F07 2/158, F10 3/88, F05 and F09 15/36, F03 50/648, F01 106/2700,
  F04 119/972, F08 529/3072 (F08 has the largest family: 3 ops × 32 × 32).

**Honest value.** The CEGIS loop is real and works for these supplied grammars: an
unbounded Z3 QF_BV equivalence check over all in-precondition inputs (not just test
samples) plus an independent frozen CBMC proof and a UBSan boundary harness. It is
reproducible and has no reference-body leak. **Red flags:** with self-answering
contracts, co-authored families, textbook microfunctions and a ≥4/10 threshold, the
result mostly measures that "the answer is in the hand-written family and the contract
already writes it down". Calling the 10/10 "synthesis" would overstate it; the design
note's caveats are accurate but understate how decisive the self-answering contract
issue is.

## 6. Novelty of F01–F10 vs W01–W05 and each other

All ten are distinct function names/specs: no name overlaps the W set, no fresh prefix
equals a W prefix, no prompt is a substring of a W prompt. Similarity is low once the
shared CPROVER boilerplate is ignored: max F-vs-W prompt token Jaccard 0.250 (F04/W01),
max difference ratio on prompt+prefix 0.309 (F10/W01); the contract token Jaccard is
inflated to 0.556 (F10/W01) by the common template. Within F, highest prompt Jaccard
is F02–F03 0.692 (same 3-int32-arg wording for max vs median); contract Jaccard max is
0.643 (F01–F03). So they are **new instances, not substantively new kinds of task**:
ten elementary loop-free microfunctions (clamp, max3, median3, signum, saturating
add, abs-diff, average, byte swap, clamp to i16, align-down). "Fresh" is true only
relative to W01–W05.

## 7. Loop exploratory add-on (W01/W03) — reproduced, correctly labelled

I re-ran the loop script to a temp output: verdict sequence matched the sealed JSON for
both tasks. **W01**: full 4-atom set + decreases ACCEPTED 14/14; full set without
decreases ACCEPTED 13/13; all **14** non-empty proper subsets tested → **0 accepted,
8 REJECTED, 6 TIMEOUT** (20 s each). **W03**: full set + decreases ACCEPTED 102/102;
without ACCEPTED 101/101; all **6** proper subsets tested → **0 accepted, 6 REJECTED**.
`proper_subset_accepted` is null for both; full atom set is the only accepted set.

The atoms are exactly the reference annotations: W01's 4 atoms are the reference's
three invariants with the conjunction `lo <= hi && hi <= 255u` split into two; W03's 3
are verbatim. `SKETCH` bodies equal the reference bodies after removing annotation
lines (one blank line difference only). So this is invariant-**candidate completion**
using reference-derived annotations with hand-written reference-stripped bodies — not
automatic invariant synthesis. The "no proper subset accepted" claim is conditional on
the 20 s CBMC timeout (W01's 6 TIMEOUTs are not refutations); the design note says so.
Nothing here is in the fresh-10 gate.

## 8. Red-flag summary

1. Sealed only after a 60 s smoke had already seen 10/10 — not independent/blind.
2. 6/10 contracts contain a C expression equal to the answer; the other 4 fully
   determine it (audit transcription probe: 10/10 ACCEPTED, no families used).
3. Families are contract-derived and co-authored with the tasks; solution often the
   first few candidates.
4. Tasks are elementary textbook functions; novelty is template-level only.
5. `fresh_tasks.json.created_utc` postdates the seal (metadata inconsistency).
6. Seed isn't consumed by CEGIS; `manual_per_input_patches=0` is hard-coded.
7. W01/W03 exploratory only: labels/atoms/sketch are reference-derived; timeouts are
   not refutations.

**Verdict: CONFIRMED_WITH_CAVEATS** — the declared, hash-sealed 10/10 gate outcome is
real and reproducible; the substantive scientific value is a small, post-hoc
confirmation of a supplied-grammar completion mechanism on self-answering contracts.
