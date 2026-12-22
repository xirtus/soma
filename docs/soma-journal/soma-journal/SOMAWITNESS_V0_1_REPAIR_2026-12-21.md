# SomaWitness v0.1 — annotation-prompt repair after the v0 dev trial (1/5)

**Date:** 2026-12-21 (~09:25Z). **Status:** new CPU-only repair iteration. No model was
called, no GPU/Colab touched, no existing file modified (all new files). **NOT a gate claim:
scope is the same 5-task discharged subset, explicitly a dev retry after inspecting failures.**
Descriptive only: accepted/5, no ≥4/10 claim, no generalisation claim.

v0 trial result (run_id `swt_6240b60b97f2e21f`, obtained by the lead, read here):
**1/5 accepted** — W05 `dot2_i32_exact` accepted; W01 `/` W03 `ANNOTATION_INCOMPLETE`;
W02 `/` W04 `COMPILE_ERROR`.

New files this turn:
- [`experiment_somawitness_v0_1_trial.py`](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/experiment_somawitness_v0_1_trial.py) — `--dry-run` / `--yes-run-gpu` / `--score-only`; prereg before tokens; imports the v0 CBMC scoring code **unchanged**.
- [`somawitness_v0_1_trial_tasks.json`](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/somawitness_v0_1_trial_tasks.json) — same 5 frozen tasks, new prompt/skeleton/task hints.
- [`somawitness_v0_1_trial_protocol.json`](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/somawitness_v0_1_trial_protocol.json) — frozen protocol, attribution limits, hashes.
- [`somawitness_v0_1_trial_preflight.json`](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/somawitness_v0_1_trial_preflight.json) — CPU dry-run (`--check-references` all 5 DISCHARGED).
- [`somawitness_v0_1_failure_analysis.json`](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/somawitness_v0_1_failure_analysis.json) — per-task failure evidence and diagnostic repairs.
- this note.

## 1. What actually failed in the v0 trial

Read: `somawitness_v0_trial_results.json`, `somawitness_v0_trial_results.generation.json`.
All five raw answers were inspected (the v0 prompt/skeleton is unchanged and remains in
`somawitness_v0_trial_tasks.json`).

| task | v0 verdict | evidence in the generated answer | root cause |
|---|---|---|---|
| W01 isqrt_u16 | ANNOTATION_INCOMPLETE | `while (x >= y*y) { y++; }` has **0** `__CPROVER_loop_invariant` | loop exists, no invariant written |
| W02 biquad_q15_value | COMPILE_ERROR | `__CPROVER_loop_invariant(...)` + `__CPROVER_decreases(acc)` written **inside a loop-free body** just before `return` → syntax error at `__CPROVER_loop_invariant` | invariant placement (no loop exists); also `int32_t acc = b0*x + ...` can overflow |
| W03 slab_alloc_u32 | ANNOTATION_INCOMPLETE | `for (i=0;i<32;i++)` has **0** invariant; also scans `mask` from `0x80000000` downward and returns the loop counter `i` instead of the bit index (for `*bitmap==1` it sets bit 31 and returns 0, expected index 1) | missing invariant **and** semantic misread (MSB-first, index vs mask) |
| W04 sum_multiples_below_u64 | COMPILE_ERROR | `__CPROVER_loop_invariant(sum <= bound); __CPROVER_decreases(bound - sum);` written **inside the for body** after `sum += i*k` → syntax error | invariant placement; the stated invariant/decreases are also mathematically wrong |
| W05 dot2_i32_exact | ACCEPTED | loop-free int64 accumulation; CBMC 10/10 properties, 0 failed | — |

So 4 of 5 failures involve the **annotation slot/placement protocol**: two simply omitted
loop invariants, two wrote the clauses where the parser does not allow them. W03 also has a
wrong algorithm, W02 a likely int32 overflow. The checker never got a chance to judge W02/W04.

### 1.1 Diagnostic repairs (not counted as trial results)

Manually, keeping the candidate implementation and the official contract:

- **W01**: adding `__CPROVER_loop_invariant(y <= 256)`,
  `__CPROVER_loop_invariant(y == 0 || (y-1)^2 <= x)` and `__CPROVER_decreases(256 - y)` —
  no code change — makes CBMC **ACCEPTED, 14/14 properties, 0 failed**. The generated
  implementation was otherwise correct.
- **W02**: removing the two misplaced loop lines and accumulating in `int64_t` before the
  cast makes CBMC **ACCEPTED, 30/30 properties, 0 failed**. (Only removing the lines while
  keeping int32 accumulation: a 120 s CBMC run TIMEOUT, no counterexample found.)

W03/W04 were not repaired: both also have content errors beyond the annotation slot (W03's
index semantics; W04's invariant `sum <= bound` is false and its decreases is not a measure).

**Implication:** for at least W01 (and W02 modulo int64), the v0 prompt's annotation
instructions were the proximate blocker, not the checker nor an unprovable candidate.

## 2. v0.1 prompt / skeleton changes

Only the annotation-communication layer changed; the task prompt text and the frozen
contract (signature + every `__CPROVER_requires` / `__CPROVER_ensures`, byte-identical
prefix to v0) are the same. Changes, all visible in `somawitness_v0_1_trial_tasks.json`:

1. **Explicit slots.** System prompt names `FROZEN SLOTS` (#includes, signature, requires,
   ensures), `YOUR SLOT` (body) and the loop-invariant placement rule:
   the `__CPROVER_loop_invariant(...)` clause goes **immediately after the loop header and
   before its opening brace**; a clause inside the body is a syntax error; a loop with no
   clause is incomplete; **if you write no loop, write no loop annotation at all**.
   Skeleton now has a `/* ===== BODY SLOT ===== ... */` comment before the
   `__SOMAWITNESS_BODY__` marker.
2. **Tiny worked example** (CBMC-verified before use: `sum_to`, 12/12 properties, 0 failed):
   `for (uint32_t i=0; i<n; i++) __CPROVER_loop_invariant(i<=n) __CPROVER_loop_invariant(s==i*(i+1)/2) __CPROVER_decreases(n-i) { s += i+1u; }`. Illustration only, not part of the answer.
3. **Self-check list**: frozen lines unchanged; marker replaced; every loop has its
   invariant after the header before the brace; no loops → no invariant lines; invariant
   true/preserved/strong enough; no UB (overflow, shifts, division, bounds, uninit); no extra
   functions/includes/floats/malloc/recursion; one C file, no fences.
4. **Per-task hint** (short, task-specific):
   - W01: loop expected; the loop MUST carry an invariant (loop without it = incomplete proof).
   - W02: loop-free task → write NO loop annotations; accumulate in int64_t.
   - W03: loop + invariant required; "lowest 0 bit" = smallest index i, scan upward from bit 0,
     return the index and set `1u << i` (not a mask; use unsigned 1u).
   - W04: loop-free closed form allowed; if you write a loop it needs a correct invariant
     (partial sum is NOT <= bound); else no loop annotations.
   - W05: loop-free → no loop annotations; int64_t accumulation.

Unchanged on purpose: model (Qwen2.5-Coder-1.5B-Instruct, bf16, device 0), greedy
(`do_sample=false`) one attempt, `max_new_tokens=800`, seed rule, CBMC timeout 120 s,
official-contract splice/verbatim detection, annotation-completeness rule, CBMC parse and
accept criterion (`VERIFICATION SUCCESSFUL` + 0 failed properties), timeout separate.
The v0.1 runner **imports `score_generation`/`score_one` from
`experiment_somawitness_v0_trial.py` unchanged** — only the prompt/skeleton/tasks and labels differ.

New preregistration (new seed default 20261222; run_id `swt01_<sha16>`), written before the
first token; the JSON states `trial_kind: dev_retry`, `dev_retry_of: swt_6240b60b97f2e21f`,
`fresh_tasks: false`, `gate_claim_allowed: false`, and lists the v0 verdicts. Outputs
refuse to overwrite.

## 3. Attribution: what this can and cannot show

- **Possible (paired dev contrast).** Same 5 tasks, same model, greedy decoding
  (deterministic), same scoring code; the prompt/skeleton/task-hint bundle is the only changed
  variable. If accepted/5 rises, that change is attributable to the prompt repair **on these
  dev tasks**.
- **Not possible.** (a) Generalisation — the prompt was written after inspecting these very
  failures, so this is a dev retry on reused tasks, not a fresh panel. (b) Component-level
  attribution — worked example, self-check list, placement wording and task hints changed
  together; separating them needs ablations. (c) Sampling variance — one greedy attempt has
  none. (d) No gate/capability claim: 5-task discharged subset, gate_claim_allowed=false.
- The diagnostic repairs above are **manual analysis only**, not counted in any trial score.

## 4. CPU preflight actually performed (no model)

- `--dry-run --check-references` → 0 problems; all 5 references re-DISCHARGED
  (W01 14/14, W02 30/30, W03 102/102, W04 5/5, W05 10/10); prompt/skeleton checks (slots,
  worked example, self-check list present; hashes match) pass.
- Rescoring the **v0 generation** under the v0.1 task file with the unchanged scorer reproduces
  v0's exact verdicts (W05 ACCEPTED, W01/W03 ANNOTATION_INCOMPLETE, W02/W04 COMPILE_ERROR) —
  the checker/splice behaviour did not change.
- The worked example discharges via CBMC: 12/12 properties, 0 failed.
- No GPU/model call, no annotation-success rate claimed.

## 5. Flat T4 staging + commands

Copy flat into e.g. `/content/somawitness_v01/`:
`experiment_somawitness_v0_1_trial.py`, `somawitness_v0_1_trial_tasks.json`,
`experiment_somawitness_v0_trial.py` (imported unchanged for scoring),
`experiment_somawitness_v0.py` (only `--check-references`), `somawitness_v0_results.json`,
`somawitness_v0_1_failure_analysis.json`.

```bash
python3 experiment_somawitness_v0_1_trial.py --dry-run --flat-dir .
python3 experiment_somawitness_v0_1_trial.py --yes-run-gpu \
  --out /content/somawitness_v01/somawitness_v0_1_trial_results.json
# if CBMC is absent on the T4 (returns 3 after saving .generation.json):
python3 experiment_somawitness_v0_1_trial.py --score-only --flat-dir . \
  --generation somawitness_v0_1_trial_results.generation.json \
  --out somawitness_v0_1_trial_results.json
```

## 6. Hashes (sha256)

| file | sha256 |
|---|---|
| `experiment_somawitness_v0_1_trial.py` | `f32cdc2b0d8bf402a894be77371923c41f95bc9a2eacb20f5371524224380ddf` |
| `somawitness_v0_1_trial_tasks.json` | `59c9dc1dbea5995510420780022b2f98d099baf58f96111d2511e766d7bfa98c` |
| `somawitness_v0_1_trial_preflight.json` | `60916d0e76a86699e6c353558d2430674cad855ecee4def71734a21a556b94de` |
| `somawitness_v0_1_failure_analysis.json` | `e67f1dd0b515b5b4803874a37f5f87bb2ddda7748ed24fb593416d0c492771c9` |
| `somawitness_v0_1_trial_protocol.json` | `a72d738c916bc0b43edfd5f02c2154b92ef22182351dc5b53532a26608d6d1d8` |

Unchanged v0 hashes are recorded in the v0 design note and in the protocol `files` block.
