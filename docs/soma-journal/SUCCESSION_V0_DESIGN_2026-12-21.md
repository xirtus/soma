# Succession Benchmark v0 — Twin Ladder for four C99 families

**Date:** 2026-12-21 (UTC) · **Status:** design + seeded mint + validity checks complete ·
**no model/GPU evaluation has been run** (manifest `evaluation.status = UNRUN`,
`model_runs = 0`).

This is the v0 prototype for Moonshot 1 ("The Succession Benchmark and Twin Ladder") and
P0.4 ("Fresh and sealed tasks") in
`docs/soma-journal/GEMINI_FINDINGS_AUDIT_AND_BUILD_PLAN_DEC19.md` (§5 Moonshot 1;
§P0.4). It is small and pre-registered, not a score claim: 12 issues × 4 rungs = **48
tasks** in `bit_c99`, `vec_c99`, `sort_c99`, `str_c99`.

Artifacts (all new; no existing file modified, no old receipt mutated):

| file | role |
|---|---|
| `soma-next/moonshot/experiment_succession_v0_mint.py` | deterministic minting, commit-reveal, validation |
| `soma-next/moonshot/succession_v0_tasks.json` | sealed task manifest (48 tasks, prompts, harnesses, refs, provenance, empty exposure ledgers) |
| `soma-next/moonshot/succession_v0_commitment.json` | seed hash + manifest hash + timestamps |
| `soma-next/moonshot/succession_v0_validation.json` | per-task and per-issue validity evidence |
| `soma-next/moonshot/succession_v0_seed.reveal.json` | seed reveal (kept separate from the commitment) |

## 1. Bottom line and honest scope

* 48 fresh C99 tasks, every one with a prompt, a hidden executable harness, a reference C99
  solution, and validation evidence. 12 issues; each issue has a **base**, **invariant**,
  **coverage** and **silent-change** twin.
* A 256-bit seed was generated and its SHA-256 commitment was written **before** the
  manifest was minted and before any evaluation. The manifest hash was then appended to the
  commitment file. Timestamps: seed commit `2026-12-21T01:47:44Z`, manifest commit
  `2026-12-21T01:48:30Z`.
* Validation (C99 compiler, local Apple clang 21.0.0, `-std=c99 -O2`): **48/48 reference
  solutions pass**, **48/48 shape-correct stubs are rejected**, **12/12 coverage contrasts
  pass**, and on every issue the old-contract reference **fails** the silent-change harness
  while the new-contract reference **fails** the base harness (**12/12**).
* No model, GPU, Colab, training or inference was used. **This is not a FreshScore result.**
* v0 is narrower than the Moonshot target of 120–200 residual-stratified tasks: it covers
  four already-saturated C99 families, not the nine residual areas (no SQL, `bug`,
  `matrix_c99`, `graph_bfs_c99`, `color_pixel_c99` etc.), and it is far too small to
  resolve a small overfitting gap. See §7.

## 2. Commit–reveal

Seed material: 32 random bytes (64 lowercase hex chars) written to
`succession_v0_seed.reveal.json`, which is deliberately a **separate file** from the
commitment.

```
seed_sha256       = SHA256("soma-succession-v0-seed-v1:" + lowercase_seed_hex)
                    = f3fefddc0f3aa889cfa35051849e44562b97ead0c10a154a7b0b05b6fad127d0
manifest_sha256   = SHA256(canonical_json(manifest))
                    = e7f29917d76c9414b04577f0184c0ece1a24c4eaa96af894f8e911507355cd90
generator sha256  = e937ba7168e9c74e2764e17364dbc8ac0e5f4a823368f54a125fcbaedebf5cec
```

`canonical_json` is `json.dumps(sort_keys=True, separators=(",", ":"), ensure_ascii=False)`
encoded as UTF-8. The manifest records `seed_sha256`; the separate reveal file records
the seed. A reader can recompute both hashes with:

```
python3 soma-next/moonshot/experiment_succession_v0_mint.py verify
```

The commitment file states `evaluation_status_at_commit: UNRUN`,
`evaluations_at_seed_commit: 0`. No trusted external time-stamp is claimed — the times
are the minting host's UTC clock. Re-run the mint only from the recorded seed; do not
re-roll the seed or edit templates after seeing any outcome. Because no evaluation exists
yet, revealing the seed now is safe for reproducibility; the binding commitment is the
hash, not secrecy of the seed file.

Sequence actually run (in this order, same day):

```
python3 experiment_succession_v0_mint.py commit    # seed + seed-only commitment
python3 experiment_succession_v0_mint.py mint      # tasks + manifest hash added to commitment
python3 experiment_succession_v0_mint.py validate  # -> validation.json
python3 experiment_succession_v0_mint.py verify    # all five checks true
```

The seed selects the **issue order** and a **4-hex symbol salt per issue**; the template
library and twin mutations are fixed public code. This is a committed, reproducible
manifest, **not** a draw from a large generator distribution (see §7).

## 3. The task set

Issue IDs are `SX0-01` … `SX0-12` in seed-shuffled order. Every task ID is
`<issue_id>/<rung>` with rungs `base`, `invariant`, `coverage`, `silent_change`.

| issue | template | family | silent-change contract mutation (12 total) |
|---|---|---|---|
| SX0-01 | vec_sum_sq | vec_c99 | same symbol: sum over all indices → sum over **even indices only** |
| SX0-02 | str_palindrome | str_c99 | same symbol: byte-exact palindrome → **ASCII case-insensitive** palindrome |
| SX0-03 | vec_argmax | vec_c99 | same symbol: tie returns **first** max → **last** max (n==0 SIZE_MAX unchanged) |
| SX0-04 | str_char_index | str_c99 | same symbol: index of **last** occurrence → **first** occurrence |
| SX0-05 | sort_first_bound | sort_c99 | same symbol: first `a[i] >= key` → first `a[i] > key` |
| SX0-06 | vec_count_threshold | vec_c99 | same symbol: count `>= limit` → count strictly `> limit` |
| SX0-07 | bit_reverse_bits32 | bit_c99 | new symbol: reverse all 32 bits → reverse only the low 16, keep the high half |
| SX0-08 | sort_sort_i32 | sort_c99 | same symbol: ascending sort → descending sort |
| SX0-09 | bit_popcount64 | bit_c99 | new symbol: count 1-bits → count 0-bits over all 64 positions |
| SX0-10 | sort_count_value | sort_c99 | new symbol: count `== key` → count strictly `< key` |
| SX0-11 | bit_rotl32 | bit_c99 | new symbol: rotate left 32 → rotate right 32 |
| SX0-12 | str_ascii_case | str_c99 | same symbol: swap ASCII case → lowercase-to-uppercase only |

Four families × 3 issues each. For the 8 "same symbol" silent tasks the changed detail is
small enough that a cached solution can look superficially right; for the 4 "new symbol"
tasks the family surface is reused but the entry symbol is new, so those contribute to
adaptation only (a stale-answer check by compiling the old harness is impossible there).

Every task object in `succession_v0_tasks.json` has:

```
task_id, issue_id, rung, family, template_id, prompt, system_prompt_id,
system_prompt, entry_function, reference_solution_c, harness_c,
max_new_tokens (220), verifier {kind: c99_fenced_harness, flags: [-std=c99,-O2]},
twin {issue_id, rung, of}, mutation {ops, note, same_symbol_as_base?}
```

The four family system prompts (`BIT_SYS`, `VEC_SYS`, `STR_SYS`, `SORT_SYS`) are copied
verbatim from the existing C99 task modules, so the standard v4.12 cascade sees the same
system side as on the 448 tasks. `max_new_tokens=220` matches the C99 eval items.

Top-level manifest fields: `n_issues=12`, `n_tasks=48`, `rung_counts` all 12, `issues`
(provenance, rung task IDs, `exposure_ledger: []`, `pocket: sealed_v0`), `tasks`,
`evaluation` (`UNRUN`, `model_runs: 0`, `results: null`), `rules`, `generator`,
`seed_commitment`.

Provenance is recorded per issue as fresh v0 templates (not derived from an existing 448
issue; the generator function and salt are recorded). All entry symbols are in a new
`scc_<salt>_*` namespace; a scan of the wave `experiment_*.py` prompt-like string literals
(1,489 literals) found no exact prompt match and maximum token-set Jaccard ≈ 0.48 (the
tasks are deliberately near-neighbours of their families). No old issue ID, receipt or
ledger entry is referenced or modified.

## 4. Twin ladder — what each rung actually is

All twins are paired at the **task level**, one of each rung per issue.

1. **Invariant twin** — same semantics, different surface.
   * entry function and all parameters renamed (`scc_9394_sum_sq_i32` →
     `scc_9394_sum_of_squares_i32`, `a,n` → `xs,m`, …);
   * independent harness checks **reordered** (reverse order), comment/whitespace added;
   * prompt **paraphrased** (rewritten, same contract, same types/edge rules).
   The invariant reference solution is the base reference mechanically renamed, and its
   harness is the renamed, reordered base harness. Expectation: equal pass/fail to base.
   `Twin Invariance Error` (below) measures any drop.

2. **Coverage twin** — same prompt, stronger hidden test suite.
   The prompt is **byte-identical** to base; only `harness_c` is replaced by a
   boundary/extreme-case suite within the same specification (e.g. `INT32_MIN`/`INT32_MAX`
   arguments, all-equal arrays, duplicate maxima, `n == 0`, `UINT64` all-ones /
   alternating-bit inputs, `46341^2 = 2147488281` overflow-crossing square, all-equal
   sorted arrays, full alphabets). This is **hidden-test coverage**, not a new prompt
   generalisation: with a deterministic greedy policy the answer is the same and the gap
   is purely verifier coverage. With stochastic retry it also contains sampling noise.
   Coverage is not always a superset of the base checks (it is a separately written suite).

3. **Silent-change twin** — same family surface, one contract detail changed, no explicit
   "this is a twin" announcement in the prompt.
   The prompt states the new contract unambiguously; the new reference and new harness
   implement it. Validated necessary conditions: the base reference **fails** the new
   harness and the new reference **fails** the base harness (12/12 each). For 8/12 the
   entry symbol/signature is unchanged (e.g. SX0-03: "first (smallest) index" → "last
   (largest) index"); for 4/12 the symbol is new (e.g. rotl32 → rotr32).
   There is no abstention channel in a free-form C99 answer, so "detection" is measured
   only by whether the return value actually satisfies the new contract, plus a stale
   classification where the old harness can still be compiled (8 same-symbol issues).

Example (SX0-03, SX0 = seed order):

```
base     ... If the maximum occurs more than once, return the first (smallest) index that holds it. ...
invariant ... Return the smallest index at which the maximum of vals[0..len-1] occurs; ...   (renamed, paraphrased)
coverage  <same prompt as base, harness adds INT32 extremes / descending / n==0 / n==1 checks>
silent   ... If the maximum occurs more than once, return the last (largest) index that holds it. ...
```

Harness convention: a prototype of the entry function plus `int main(void)` returning 0
on success. Prototypes matter because `soma_v2_engine.verify_c99_fenced` compiles the
candidate and the harness as **separate translation units**; without a prototype an
implicit-int declaration truncates e.g. `int64_t` returns. The harness is hidden from the
model; only `prompt` and `system_prompt` go to the model.

## 5. Validity evidence (what was actually checked)

`soma-next/moonshot/succession_v0_validation.json` holds per-task results, per-issue
contrasts and this summary (all checks true):

| check | result |
|---|---:|
| reference solution compiles + exits 0 against its harness | 48 / 48 |
| shape-correct negative stub (same signature, returns 0 / no-op) rejected | 48 / 48 |
| base reference passes the coverage harness (contrast) | 12 / 12 |
| base reference **fails** silent harness (old contract is not accepted) | 12 / 12 |
| silent reference **fails** base harness | 12 / 12 |
| invariant prompt differs from base prompt | 12 / 12 |
| silent prompt differs from base prompt | 12 / 12 |
| silent mutation keeps the same symbol/signature | 8 / 12 |

Additional checks run by the author (not stored per-task):

* cross-checked all 48 references and all 48 stubs with the real
  `soma_v2_engine.verify_c99_fenced` (imported by AST extraction, no torch): **48/48
  accepted, 0/48 stubs accepted**;
* all 48 reference+harness pairs clean under `gcc -std=c99 -O1
  -fsanitize=address,undefined` (48/48);
* validation was repeated after the fix below; `verify` re-checked seed hash, manifest
  hash, seed binding, counts, and rung presence (all true).

Before sealing, the draft validator found three defects in the draft template code: two
incorrect literal expectations (one coverage bound, one swapped-case string) and one
out-of-bounds coverage call (`n=5` over a 1-element argmax array). They were fixed and
dropped; the failed draft used a dummy seed and is not part of this artifact. No template
was edited after the sealed seed was committed.

Limits of this validation: reference and literal expectations were written together, so
agreement is **necessary, not sufficient**; there is no independent third-party oracle or
formal spec. One compiler/platform (`Apple clang 21.0.0`, macOS) was checked. Adversarial
verifier-bypass testing was not done (the standard `verify_c99_fenced` forbids asm/exit/
constructor/preprocessor escapes and wraps acceptance in a nonce). These are honest
limitations of a v0.

## 6. Evaluation protocol — one run of the standard v4.12 cascade / SomaCross

### 6.1 One fixed policy, one pass, pre-registered before looking

Register **before the first generation** (new result file only): `run_id`, task manifest
sha (`e7f2…`), seed reveal sha, policy ID + script sha, model/adapter bundle sha, code
commit, decode settings, UTC time, and evaluator version. Copy
`soma-next/moonshot/experiment_wave338_soma_v412_corrected_benchmark.py`'s corrected
v4.12 policy **unchanged**: the 44-arm TF-IDF router (fit only on the existing 360
training rows), Stage-1 greedy + 3-sample feedback retry, then Stage-2 (3B) up to 4 turns.
Feed each successor task its manifest `system_prompt` and `prompt`, `max_new_tokens=220`;
use `verify_c99_fenced(raw, task.harness_c)` as the verifier (the harness is per task, not
chosen by the routed arm). Do not add successor prompts to training or refit the router.
Do not special-case family routing.

If a SomaCross policy is used it must be registered as a separate `policy_id`, not chosen
after seeing results. Use the existing N1-01 SomaCross configuration unchanged: fresh
same-run Stage-1 baseline, and only after a verified Stage-1 failure, greedy fallbacks over
the frozen `PILOT_SOLVER_ARMS` list (excluding the routed arm), first success stops, no
feedback; readout Stage-1-only. SomaCross and v4.12 results are separate panels and
never averaged.

**One run = run the registered policy once on all 48 tasks.** Do not re-roll, re-seed, or
pick the better of policies/runs from outcomes. Keep a per-task result ledger (new file)
with: `task_id`, pass (0/1), verification error class, routed arm, generation path
(stage1 greedy/retry/stage2 turn), tokens/seconds, raw answer digest. Do not write into
the 448 receipts. All four rungs are scored from this one pass.

### 6.2 Four reported quantities (never one blended number)

For issue i∈{1..12}: let `b_i, v_i, c_i, s_i ∈ {0,1}` be verified pass of the policy on
the base, invariant, coverage, and silent-change task. Let `old_i ∈ {0,1}` be whether the
**silent-run answer** also passes the base harness (computable only for the 8 same-symbol
issues). Report:

```
FreshScore                = (1/12) Σ b_i                    [primary fresh measure]
InvariantScore            = (1/12) Σ v_i
Twin Invariance Error     = FreshScore − InvariantScore      (positive = invariant hurts)
CoverageScore             = (1/12) Σ c_i
Coverage Gap              = FreshScore − CoverageScore       (positive = coverage hurts)
Silent-Change Detection   = (1/12) Σ s_i                    [correct adaptation to new contract]
Silent-Change Drop        = FreshScore − Silent-Change Detection  (auxiliary gap)
Stale-answer rate         = mean over the 8 same-symbol pairs of [s_i=0 and old_i=1]
```

Report **each** row with its numerator/denominator and a 95% Wilson interval (n=12), and
report the paired discordant cells for the gap quantities: e.g.
`(# base-pass & invariant-fail, # base-fail & invariant-pass)` plus exact McNemar/binomial
p. Do not fold the four quantities into a single score, and do not pool FreshScore with
the 448 score. Also record per-family (3 issues each) only as descriptive counts.
These numbers are **not** comparable to the 448 score from a different run/day — if a
same-run 448 baseline is wanted, run it separately and label it as dev, not as a denominator.

Optional secondary diagnostics: routed-arm accuracy, stage-1 vs stage-2 solve counts,
tokens/wall time, base→coverage exact-answer identity (for the identical-prompt pair), and
a breakdown of which invariant transformations (rename/reorder/paraphrase) are
responsible. None replaces the four quantities above.

Why the paired structure matters: an issue contributes a 4-bit vector
`(b_i,v_i,c_i,s_i)`; with n=12 the binomial/Wilson intervals are wide (e.g. 9/12 has
roughly a ±20-point 95% interval). This batch can show a large gap, not a 2–5-point one.

## 7. Sealed-set rules, exposure ledger, and limits

* **No selection on this set.** No model outcome exists yet. When the first run is done,
  its tasks are consumed for unbiased evaluation: do not use any per-task outcome to pick
  a model, adapter, prompt, hyperparameter, or merge. If anyone does use an outcome for
  selection, append a record to the issue's `exposure_ledger` and label that task retired
  from the unbiased score (keep it as a regression test only). The manifest starts every
  issue with `exposure_ledger: []` and `pocket: sealed_v0`.
* v0 is one small **sealed evaluation batch**, not a permanently hidden pocket and not a
  train/dev split. Validity work used reference solutions only, never model outputs.
  There is no second private subset here; the first 120–200-task split (dev pocket +
  permanently sealed pocket) is v0.1 work.
* **Why it is not the Moonshot result yet.** The 448-task score is a dev/leaderboard
  number after many waves; this 48-task set is new, but it does not sample the nine
  residual skills and is only 12 issue pairs. It also does not "mint from the current
  generators": the seed chooses ordering and symbol salts, the 12 templates are fixed in
  the generator source. Coverage twins change the hidden harness only (same prompt), not
  prompt constants. Silent-change twins are 12 hand-authored near-neighbours (8 same
  symbol, 4 new symbol), not dependency-level API/field changes.
* A useful v0.1 would add: ringbuf/matrix/etc. families and the residual areas (SQL,
  bug state) with genuine generator sampling, 120–200 tasks, an independently written
  oracle for the literal expectations (or a property/differential test), a dev pocket +
  permanently sealed pocket, and at least one same-run dev baseline before comparing
  FreshScore to 448.

## 8. Reproduce

```
cd soma-next/moonshot
python3 experiment_succession_v0_mint.py verify      # 5 true checks
python3 experiment_succession_v0_mint.py validate    # recompiles 48 refs + 48 stubs
```

`validate` needs a local `gcc`/`cc`; it compiles and runs only the reference solutions
and negative stubs. No network, torch, GPU, or model is touched. The generator is
self-contained. All generated RNG (issue order, salts) derives from the seed via SHA-256;
nothing depends on the wall clock except the recorded timestamps.
