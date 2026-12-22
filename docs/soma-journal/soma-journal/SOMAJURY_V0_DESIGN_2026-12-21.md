# SomaJury v0 — independent-arbiter skill ensemble (pre-registered design, development pilot)

**Date:** 2026-12-21. **Status:** design + CPU preflight only — **no model was called, no GPU/Colab
session was touched, no existing file was modified.** New files: this design,
[experiment_somajury_v0.py](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/experiment_somajury_v0.py),
[somajury_v0_protocol.json](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/somajury_v0_protocol.json),
[somajury_v0_preflight.log](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/somajury_v0_preflight.log).

**Moonshot:** post-audit idea #3 in
[NEXT_MOONSHOTS_POST_AUDIT_2026-12-21.md](/Users/xmacbookm5/Projects/soma/docs/soma-journal/NEXT_MOONSHOTS_POST_AUDIT_2026-12-21.md)
section 3 item 3. This is a *pre-registration*: the gate, panel, arms, battery seed,
budgets and scoring below are frozen in the script before the single `--yes-run-gpu` pass.

**Bottom line.** On a frozen 69-task **hard** C panel (28 Succession v0.1 + 41 Succession
v0.2 tasks that the frozen v4.12 cascade failed), generate **two independent implementations
from two different skill cartridges** for every task. The checker then runs both on a
**checker-chosen, sealed** input battery (SomaFuzz boundary cases + 24 fresh-seed random cases
per corpus). A result is accepted only when **at least one candidate passes that task's
canonical C99 harness, BOTH candidates are oracle-clean on the sealed battery, and their
outputs agree on every battery case.** A harness pass alone is never a win. The same
candidates are scored against an independent full SomaFuzz audit corpus: oracle-clean solve
or false accept. The gate compares against the best single arm (1 sample) and an equal-budget
feedback retry of the same arm (up to 2 samples), and also against a one-arm *same-gate*
control that isolates whether the second arm adds anything.

**This is an exploratory development pilot on consumed tasks. No generalisation claim is
possible from it.** Passing the dev gate only unlocks a required fresh replication (§8).

## 1. What is new (and what this is not)

The killed SomaCross line used a frozen 9-arm list as **fallback candidates** after a
baseline Stage-1 failure; any alt-arm candidate that passed the canonical harness could be
accepted, and the post-run audit reduced the claimed gains to one clean full-448 net win
(task 47). SomaJury changes the **acceptance authority and the role of the arms**:

- the two arms are **mutual checkers**, not a list of candidates to try until one passes:
  both candidates of the pre-declared pair must be clean on the same checker-chosen sealed
  inputs and must produce identical outputs there;
- **a same-harness pass alone never counts as a win** — the sealed battery agreement is a
  required, additional condition (with the oracle verdict on that battery);
- there is **no fallback ordering and no selection by harness outcome**; the arm pair is
  fixed per issue kind before generation and the same two arms are always used;
- the checker's inputs are **sealed** (selected by a frozen seed, committed before any token
  is generated, never placed in a prompt).

It is not SomaFuzz (a one-off audit of saved answers), not SomaAdversary (falsification
budget lift), not another same-harness resample, and it does not train weights or modify the
frozen harness.

## 2. Frozen dev panel (consumed → exploratory only)

`panel` = **69 C tasks** = every C task in Succession v0.1 or v0.2 whose frozen v4.12 ledger
row has `pass == 0` (`succession_v01_results.ledger.jsonl`,
`succession_v02_results.ledger.jsonl`). These are the tasks the standard v4.12 pipeline
(routed-arm Stage-1 + Stage-2 3B) **did not solve**.

| cohort | C tasks in manifest | accepted by v4.12 | **hard selected** |
|---|---:|---:|---:|
| v01 | 80 | 52 | **28** |
| v02 | 120 | 79 | **41** |
| total | 200 | 131 | **69** |

By family: `graph_bfs_c99` 28, `math_int_c99` 13, `ringbuf_c99` 9, `color_pixel_c99` 8,
`matrix_c99` 6, `rle_hist_c99` 5. By rung: base 17, invariant 15, coverage 18,
silent_change 19.

**Frozen identities** (sha256): panel canonical sha256
`23238a31506cd297e8d39850000fd21358e76f35ea73017aef1f8a9d5dd86d2c`; frame (cohort, task_id,
prompt, system_prompt, harness_c) sha256
`c99f445439b4d631ef13364ceed08e35db1329b3ab6d53a60cd570fc73042667`.
Task manifests / ledgers:
`succession_v01_tasks.json` = `1f88addc…d46c0a`,
`succession_v02_tasks.json` = `f671d389…b1b393`,
v01 ledger = `c9a7e3ec…64b60a`, v02 ledger = `f2795836…af74e7` (full values in
`somajury_v0_protocol.json` / the preflight log).

**Development only.** The whole panel was already used by the SomaFuzz v0.1/v0.2 audits
(so its oracles, tasks and outcomes are public to this lab) and v0.1/v0.2 themselves are
consumed. Nothing in this document is a capability claim; only §8 (fresh tasks) could
support one. No v0.1/v0.2 result or manifest is changed.

## 3. Arms: two different skill cartridges per issue kind

Frozen lookup, chosen a priori for semantic relatedness / diversity (no outcome tuning; arm
A is the family specialist — the arm the v4.12 router uses for that family — arm B is a
semantically adjacent partner). The mapping is by **oracle kind**, because the v0.1 family
label does not always match the task (e.g. `boundary_sum` is a matrix border sum in
`matrix_c99`).

| oracle kind(s) | arm A | arm B |
|---|---|---|
| is_prime, sum_multiples, collatz, digit_sum, isqrt | `math_int_c99` | `bit_c99` |
| matvec, diag_skew, prefix_sum, rotate, **boundary_sum** | `matrix_c99` | `vec_c99` |
| has_cycle, count_reachable, flood_fill, bfs_farthest, count_components | `graph_bfs_c99` | `dsu_graph_c99` |
| pack_rgb565, alpha_blend, add_rgb888, checkerboard, luma | `color_pixel_c99` | `img_conv_c99` |
| ringbuf_oldest_k_sum, ringbuf_count_ge, ringbuf_push_evict, ringbuf_rotate, ringbuf_at | `ringbuf_c99` | `queue_stack_c99` |
| rle_encode_runs, rle_decode_runs, rle_longest_run | `rle_hist_c99` | `codec_c99` |
| hist_lower_median, hist_count_ge | `rle_hist_c99` | `stats_prob_c99` |

The hard panel actually uses **12 arms**: `math_int_c99, bit_c99, matrix_c99, vec_c99,
graph_bfs_c99, dsu_graph_c99, color_pixel_c99, img_conv_c99, ringbuf_c99, queue_stack_c99,
rle_hist_c99, codec_c99` (no histogram-kind task is in the hard panel; `stats_prob_c99` is in
the frozen table for a fresh replication). Arm A and arm B are always disjoint in the table.

**Independence, honestly.** The two arms are different skill cartridges but share the same
frozen 1.5B host, the same prompt and decoding settings; there is **no shared context, no
feedback and no candidate visibility between arms** (generation-level independence only).
Correlated errors are exactly what the companion diagnostics measure and what the kill
condition is about.

## 4. Generation protocol (frozen; v4.12 Stage-1 state via existing tooling)

Reuse, read-only, exactly the v4.12 Stage-1 state used by
[experiment_succession_v02_eval.py](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/experiment_succession_v02_eval.py):

- `benchmark.prepare_cascade(recovery_dir, staging_dir)` → the reconstructed bundle
  `soma_v412_reconstructed_ternary_44skill.soma_cascade`; verified by sha256 at run time.
- Host `Qwen/Qwen2.5-Coder-1.5B-Instruct`; `benchmark.quantize_spine_asym_4bit_inplace(m15,64)`;
  `O1MaskWrapper(sink=4, win=128)` on all but `{0,4,8,12,16,20,24,n_layers-1}`; per-arm DoRA
  carts from `prepare_cascade` (`fp16 arms raw`, ternary tau 0.9, `simd_swar_c99` tau 0.55,
  `ALPHA_15_MAP`, SVD-orthogonal) — the identical loading/apply code as the v0.2 evaluator.
- **No router**: the arm pair is fixed by the table in §3.
- Prompt: task `system_prompt` + `prompt` via the same chat template as v0.2.
- **Sampling** (fresh, not greedy): `do_sample=True, temperature=0.55, top_p=0.92,
  num_return_sequences=1, max_new_tokens=task.max_new_tokens` (220 for every C task).
  Greedy would deterministically recreate the same failed specialist candidate that the
  v0.2 run already produced on these hard tasks; 0.55/0.92 is the v4.12 Stage-1 retry
  temperature.
- **attempt 1**: one sample per arm per task → the arm-A candidate `cA` and arm-B candidate
  `cB` (2 generations/task).
- **attempt 2 (retry control only)**: for each arm whose attempt-1 candidate failed the
  canonical harness, one further sample from the same arm with the prompt +
  `FEEDBACK_TAIL(harness error)` (the v0.2 feedback template), same T/top_p, n=1.
  No cross-arm context.
- Seed schedule: `torch.manual_seed(20261221 + 1000*attempt + index(arm in B.ARMS))`
  before each arm-group generation call; task order is the frozen panel order. All seeds,
  token counts and candidate hashes are written to the results JSON.

**Budget.** `single_arm` = 1 generation. `retry` = up to 2 generations on one arm (retry
only after a harness failure). `SomaJury` = the two attempt-1 candidates (2 generations
total, one per arm — no extra generation). The retry control has the same maximum budget
as the jury; sticking to "retry only on failure" makes it slightly cheaper in expectation
(conservative for the jury comparison), and is reported.

## 5. Checker-chosen sealed battery and the oracle

**Battery** per `(cohort, issue_id, variant)` corpus (`variant = silent` for
`silent_change`, else `normal`; 40 corpora for the 69 tasks):

```
cases = make_cases(kind, variant,
                   random.Random("somajury-v0-seal|20261221|<issue>|<variant>"), 24)
```

i.e. the SomaFuzz generator's deterministic **boundary block** plus **24 fresh random
cases** — a new seed, not the published audit seed. The battery is built by the checker,
never included in any prompt, and committed by hash before the first generated token:
**battery sha256 `f586b2e60f716fd0d6ea9af8e2c28143d03a2b33b300762d12c21d212970b226`**
(manifest over all 40 corpora, canonical JSON). Sizes: 40 corpora / **3,422 distinct cases**
(2,491 boundary + 931 fresh random) / **5,949 task-total case uses**.

**Evaluation corpus (the scoring metric only).** The published SomaFuzz corpus for the same
tasks: `make_cases(kind, variant, random.Random("20261221:<issue>:<variant>"), 80)` (the
exact seed and `n_rand=80` of the v0.1/v0.2 audits): 5,596 distinct cases / 9,705 task-total.

**Overlap, disclosed.** The generator boundary block is deterministic, so **2,497 of the
3,422 distinct battery inputs (≈73%) also occur in the published audit corpus**; the 931
fresh random inputs do not (6 random args happen to coincide). The full published corpus
remains the scoring metric, and an accepted candidate can still be non-clean there
(false accept). On a fresh replication the battery must be built from the mint's independent
oracle and be disjoint from its scoring corpus.

**Validity.** Every battery case is passed to the SomaFuzz prompt-spec oracle during
preflight (0 ORACLE_ERROR; the build raises otherwise). `--battery-reference-check` runs all
69 panel `reference_solution_c` texts through the same battery: **69/69 CLEAN** (run on this
host; 0 false rejections on the reference block; see preflight log). The official
`harness_c` is never used by the oracle.

**Battery verdicts (SomaFuzz-compatible).** Three isolated compile modes:
`clang -std=c99 -O2`, `gcc-15 -std=c99 -O2`, `clang -O1 -fsanitize=address,undefined
-fno-sanitize-recover=all`; 10 s timeout per mode; candidate extraction and driver are the
SomaFuzz v0/v0.1 ones (`experiment_somafuzz_v0.py`). Verdict precedence
`VALUE_WRONG > TIMEOUT > CRASH_OR_INCOMPLETE > SANITIZER_ONLY > CLEAN`; a mode is
"complete" only if it compiled, exited 0, answered every case, did not time out and left no
driver tokens unconsumed; value modes are `clang_O2` and `gcc15_O2`.

**Agreement** `agree` = both candidates complete **both value modes** on the battery and
their per-case output tuples are identical (sha256 signature of the full output vector per
mode; both modes compared). **Battery oracle-clean** = the battery verdict is `CLEAN`
(value-correct in both value builds, no sanitizer report).

## 6. SomaJury acceptance and the pre-registered gate

Primary acceptance (**SJ-O**), used by condition `jury`:

```
accept  iff  (harness(cA) or harness(cB))          # canonical task verify_c99_fenced
        and  battery_oracle_clean(cA)
        and  battery_oracle_clean(cB)               # ⇒ their battery outputs agree
        and  agree(cA, cB)                          # explicit equality on every battery case
accepted candidate = cA if harness(cA) else cB       # frozen tie rule: arm A if both pass
```

A same-harness pass alone is never a win. Note that the harness is the **canonical**
`soma_v2_engine.verify_c99_fenced(raw, harness_c)`; an arm-specific legacy verifier is never
used. The official harness outcome is recorded for every candidate but is not the new
authority on its own.

**Comparators and diagnostics (same panel, same candidates):**

| id | candidates / budget | acceptance rule | role |
|---|---|---|---|
| `single_A`, `single_B` | arm A / arm B, 1 sample | canonical harness pass | **best single arm** (the better of the two is `B1`) |
| `retry_A`, `retry_B` | same arm, ≤2 samples (greedy → feedback retry) | either sample passes harness | **equal-budget retry control** (`B2`) |
| `jury` | cA + cB (2 samples) | SJ-O above | **primary** |
| `samegate_A/B` | one arm, 1 sample | harness pass **and** its battery oracle-clean | diagnostic: same sealed gate, one arm; isolates the second arm |
| `jury_agree_only` | cA + cB | harness pass (either) **and** agree, no oracle expectations | diagnostic: agreement alone (works without an oracle) |
| `jury_no_harness` | cA + cB | both battery oracle-clean and agree, harness not required | diagnostic |

**Scoring.** For every accepted candidate of every condition, run the **full published
SomaFuzz corpus audit** (the same evaluator as the v0.2 audit) and count

- **oracle-clean solve** = accepted AND full-audit verdict `CLEAN`;
- **false accept** = accepted AND full-audit verdict != `CLEAN`
  (VALUE_WRONG / TIMEOUT / CRASH_OR_INCOMPLETE / SANITIZER_ONLY / COMPILE_FAIL / token mismatch).

**Pre-registered gate, all clauses must hold (no post-hoc changes):**

1. `clean(jury) > clean(single_A)` and `clean(jury) > clean(single_B)`
   — beats the best single arm (one sample, harness gate).
2. `clean(jury) > clean(retry_A)` and `clean(jury) > clean(retry_B)`
   — beats the equal-budget retry control of either arm.
3. `clean(jury) > clean(samegate_A)` and `clean(jury) > clean(samegate_B)`
   — the two-arm jury beats a **one-arm sealed-battery gate**; if it does not, the gain is
   attributable to the oracle battery, not to mutual checking → no-go.
4. `false_accept(jury) <= min(false_accept(single_A), false_accept(single_B),
   false_accept(retry_A), false_accept(retry_B))` — no extra false accepts (in fact no more
   than the best comparator; if every baseline has 0, the jury must have 0).

If all four hold → **`PASS_TO_FRESH_REPLICATION`** (unlock the fresh replication, still no
claim). Otherwise → **`KILL_NO_GO` for SomaJury v0 at this budget**; do not spend fresh-task
CU on the same recipe.

**Descriptive (not gate) statistics**, reported in the result JSON: per-condition accepted /
clean / false-accept counts and verdict counts; Wilson 95% intervals; per-cohort and
per-family breakdowns; exact **one-sided McNemar** on clean-solve discordances for
`jury` vs the best single arm, the best retry, and the best same-gate single arm; battery
clean/fail 2×2 for the two arms (`both / only A / only B / neither`),
`P(B fails | A fails)`, `P(B fails | A clean)`, `P(both fail | any fail)`; number of
agree-but-not-clean cases; the number of single-arm false accepts the jury rejects.

**Kill reading ("errors correlated / agreement adds nothing").** If the jury does not
strictly beat both controls, or the one-arm same-gate control matches it, the mechanism is
killed for v0 at this budget. The battery 2×2 / conditional-failure numbers say whether the
two arms' errors are strongly correlated. No arm, pair, temperature, threshold or seed is
retuned on the outcome.

## 7. Expected cost

Budget is estimated from the recorded v0.2 run (Stage-1 136 tasks 238.0 s on the T4 L4;
measured rate 2.73 CU/h). Per task: 2 first samples (always) + ≤2 retry samples; battery
evaluation on 2 candidates; full audit only on the unique accepted candidates. Roughly
0.4–0.8 CU (≈10–17 min of L4): ~138 first samples + ≤138 retries + ~138 small battery
compiles + accepted candidate audits + ~1–2 min model/bundle preparation. Exact token
counts, seconds per stage and the environment are written to the result JSON; stop after
the one pass (no re-roll, no re-run).

## 8. Fresh replication requirement (no claim without it)

A dev PASS only unlocks this; it is not a result.

- ≥**30 fresh oracle-labelled C tasks** newly minted (new seed, new issues; no v0.1/v0.2 task
  text copied), frozen manifest with a new hash **before** generation.
- Same frozen protocol and gate; the checker's sealed battery must be built **at mint time**
  from the mint's independent prompt-spec oracle (disjoint from the scoring corpus), seed
  and battery hash committed in the manifest; sealed from the model.
- Fresh gate = same four clauses, plus `clean(jury) − max(clean best single, clean best
  retry) ≥ 3` and an exact one-sided McNemar p ≤ 0.05 for the primary comparison; no extra
  false accepts. If the same-gate one-arm control matches the jury, no ensemble claim.
- Until then: **exploratory dev pilot only; no generalisation claim.**

## 9. Limitations kept in view

- Consumed panel (69 tasks, hard: 28 graph / 13 math; skewed), small; no inferential claim.
- The 24 fresh random battery cases per corpus are new, but the battery boundary block
  overlaps the published audit corpus boundary inputs (2,497 args; §5). The full published
  corpus is the scoring metric; false accepts remain possible off-battery.
- Arms share the same host and prompt: independence is generation-level only; error
  correlation is measured, not assumed away.
- One sampling temperature/protocol per arm (chosen a priori), one candidate per arm; GPU
  nondeterminism possible; seeds are logged, no re-roll.
- The oracle is the same prompt-spec SomaFuzz oracle used by the audits, not a new formal
  verifier; the old harness is weak (SomaFuzz found accepted-but-wrong answers).
- The retry control only spends its second generation after a harness failure (≤ the jury's
  nominal budget) → conservative for the jury comparison.
- The dev gate is a point comparison on a small panel; McNemar p-values are descriptive.

## 10. Reproduce / stage

```bash
cd /Users/xmacbookm5/Projects/soma

# CPU (pure stdlib + compilers; no torch, no model)
python3 soma-next/moonshot/experiment_somajury_v0.py --selftest          # 32/32
python3 soma-next/moonshot/experiment_somajury_v0.py --dry-run           # PREFLIGHT_OK
python3 soma-next/moonshot/experiment_somajury_v0.py --dry-run --json    # machine-readable
python3 soma-next/moonshot/experiment_somajury_v0.py --write-protocol \
        soma-next/moonshot/somajury_v0_protocol.json
python3 soma-next/moonshot/experiment_somajury_v0.py --battery-reference-check  # 69/69 CLEAN

# T4 (flat sibling staging; only on the GPU host, one pass, --yes-run-gpu required)
python3 experiment_somajury_v0.py --yes-run-gpu --flat-dir . \
        --out somajury_v0_results.json --prereg somajury_v0_prereg.json \
        --recovery-dir /content/somajury_v0_recovery --staging-dir /content/somajury_v0_staging
# flags: --out --prereg --flat-dir --recovery-dir --staging-dir --keep-tmp --limit (refcheck)
```

**T4 staging (flat siblings).** Copy beside the script (or pass `--flat-dir`): the script,
`succession_v01_tasks.json`, `succession_v02_tasks.json`,
`succession_v01_results.ledger.jsonl`, `succession_v02_results.ledger.jsonl` (the ledger is
looked up at `../../.soma-colab-runtime/wave338-recovery/…`, falling back to the flat
sibling), `experiment_somafuzz_v0.py`, `experiment_somafuzz_v01_audit.py`,
`experiment_somafuzz_v02_audit.py`, `experiment_wave338_soma_v412_corrected_benchmark.py`,
`soma_v2_engine.py`, plus the same benchmark/cascade inputs the v0.2 evaluator needs
(its flat payload). `prepare_cascade(recovery_dir, staging_dir)` is given the `/content`
dirs as in the v0.2 launcher. Without `--yes-run-gpu` nothing is loaded or generated.
`--yes-run-gpu` refuses if `--out` or `--prereg` already exists (one pass, no re-roll) and
writes the pre-registration (protocol + battery hash + panel hash + script sha) before the
first token.

**Frozen constants in the script** (checked in preflight and again on the GPU):
panel sha `23238a31…86d2c`, battery sha `f586b2e6…70b226`, 69 tasks, 5,949 battery task-cases,
9,705 eval task-cases; input file hashes; 44-arm list; arm pair table; seal seed template.

**Result JSON** (`soma.somajury.v0/1`) contains: preregistration copy, run/environment,
`gate_checks`, `gate_pass`, `gate_verdict`, per-condition counts and task-id lists,
`comparisons` (best single/retry arm, McNemar), `diagnostics` (battery 2×2, conditionals,
agreement counts), all 69 task flag rows (harness flags, battery verdicts, accepted keys),
the accepted-candidate full audit records, all generation attempts with texts/hashes/tokens,
and limitations. A separate `--prereg` JSON is written before any generation.

## Files / hashes (design-time, no GPU run)

| file | sha256 |
|---|---|
| `soma-next/moonshot/experiment_somajury_v0.py` | `89ca969aedc76655ac25670550aa9fd425bc38e3934ea5775d3cd08fd1ecbe7a` |
| `soma-next/moonshot/somajury_v0_protocol.json` | `de8ed46cf168d152a4c3bc050ca1b319ba7174ab697e17d50c1e0861d78732c0` |
| `soma-next/moonshot/somajury_v0_preflight.log` | `80345a8c66e7dbd830a0803bb34c8a6cc2797e58763ab09702e874543dccb8dd` |

Preflight results on this macOS host: selftest **32/32**; SomaFuzz oracle selftests
**218/218 + 74/74**; dry-run **PREFLIGHT_OK** (69 tasks, 40 corpora, battery sha
`f586b2e6…70b226`, 5,949 battery task-cases, 9,705 eval task-cases); battery reference check
**69/69 CLEAN** (0 false rejection on the reference block, 0 NOT CLEAN).

*No model capability claim; frozen harnesses/scores are untouched; this is a design and CPU
preflight for a not-yet-run exploratory development pilot.*
