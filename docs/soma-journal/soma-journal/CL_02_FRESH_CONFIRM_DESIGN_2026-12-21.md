# CL-02 — fresh-panel, fixed-dose confirmation (pre-registration)

**Date:** 2026-12-21 (written before any fresh-panel outcome was seen)
**Status:** **pre-registered; NOT RUN on GPU** — CPU preflight + synthetic dry-run only. No model
download, no inference, no CL-02-fresh outcome exists.
**Priority:** post-audit `NEXT_MOONSHOTS_POST_AUDIT_2026-12-21.md` §5 ("fresh-panel, fixed-dose
CL-02 confirmation only", estimated <1 CU).
**Script:** [experiment_cl_02_fresh_confirm.py](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/experiment_cl_02_fresh_confirm.py)
**Tasks (committed):** [cl02_fresh_tasks.json](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/cl02_fresh_tasks.json)
**Manifest / seed commitment:** [cl02_fresh_manifest.json](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/cl02_fresh_manifest.json)
**CPU preflight evidence:** [cl02_fresh_cpu_preflight.json](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/cl02_fresh_cpu_preflight.json)

## 1. What is being confirmed

The only post-audit dose signal with a measured effect is the reused-panel `queue_stack_c99 ↔
vec_c99` adjacency from [CL_02_SG_DOSE_RESULT_2026-12-21.md](/Users/xmacbookm5/Projects/soma/docs/soma-journal/CL_02_SG_DOSE_RESULT_2026-12-21.md)
(script [experiment_cl_02_sg_dose_02.py](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/experiment_cl_02_sg_dose_02.py),
result [cl_02_sg_dose_02_results.json](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/cl_02_sg_dose_02_results.json),
sha256 `32c9c3c3…3ba30b6c`). On the **reused** `*_UNSEEN_10` panels, n=10 per cell, greedy:

| direction | α=.35 | α=.65 | α=1.05 | avg | worst |
|---|---:|---:|---:|---:|---:|
| queue_stack → vec | +2 | +2 | +3 | +2.333 | +2 |
| vec → queue_stack | +1 | +1 | +1 | +1.000 | +1 |

Both directions passed the old dose gate (dose-average > 0, no negative dose) on reused panels.
`cycle_claimed` was false: the old protocol required a fresh panel before calling it a cycle, the
panels were reused, and the old verifier/semantic-harness weakness applies.

**Question (only this):** at a single fixed dose α=.65, do both directions still show more wins
than losses with **zero task-level losses** on fresh, semantically validated panels — first on
`dev`, then, only if that gate passes, on a separate `sealed` replication — using the current
hardened verifier?

This is a confirmation/falsification test of one adjacency, not an alpha sweep, not a new cycle
search. No other dose, skill, self-cell, panel or question is in scope.

## 2. Fresh panels (committed before any outcome)

- **2 splits** — `dev` and `sealed` — each with **10 tasks per skill** for exactly
  `queue_stack_c99` and `vec_c99`. **2 splits × 2 skills × 10 = 40 fresh tasks.**
- Every task is new: **new prompt, new symbol, new harness, new constants**. None of the 40
  symbols, prompts or harnesses occurs in the old `QS_UNSEEN_10` / `VEC_UNSEEN_10` (nor in
  `QS_TRAIN_8` / `VEC_TRAIN_8`); the preflight checks all three tests explicitly.
  The old panels are never evaluated again in this experiment.
- Task JSON fields per task: `task_id, split, skill, symbol, prompt, harness,
  reference_solution, oracle_cases, task_sha256`.
- **Seeds (committed):** `task_generation_seed = 20261221`, `oracle_case_seed = 20261221`,
  `greedy_decode_seed = 20261218` (the same constant as CL-02; greedy decoding consumes no RNG).
  Tasks and oracle expectations are authored deterministically from the prompt specs; 20261221
  is the committed authoring/oracle-check seed and 20261218 is the committed decode seed.
- **Commitment digests** (sha256):
  - task file (62,946 B) `47bbe0507ae0a6264e24ce5dadbfe8b68f31ae148346d9ccaea5175411544381`
  - manifest `6c207d5407fb1ae80ff9ec5941cf5a147858e7b11ce09dc07ce922b53aa02ba7`
  - `dev` split digest `a02ebc50947fc1ae959b7c32872575f2d569da642a129518c0113b86bc1348ea`
  - `sealed` split digest `e81dd8cf421224fc430aaf4c6f2153ed7a2b79f569655934437a0a9bb2af5fa4`
  - script `b831d287934ff973c129761d2ebc971b59bde2406093bdfd1688785ba4e42512`
  - CPU preflight JSON `aefb4c76d0d340076c13098b4d9506b5d57ebb3cfdf45869ea7f02b06d34d3f6`

### 2.1 Semantic validation of the 40 tasks (what "validated" means here)

For every task, an **independent prompt-spec oracle** (expected outputs written from the prompt
text, kept as the `oracle_cases` field; 115 cases total) is encoded as assertions in the C
harness. The committed **reference solution** (a 3–29-line C99 function derived from the prompt,
not from the harness) was then compiled and run through the real verifier, and:

- 40/40 reference solutions pass the **current hardened** `verify_c99_fenced`;
- 40/40 reference solutions also pass the old pre-T1-03 snapshot except two (`rpn_eval_i32`,
  `eval_prefix_i32`) which use `strtol` — the old snapshot does not include `<stdlib.h>`;
  therefore scoring uses the current hardened engine only;
- 40/40 trivial stubs (a candidate that does not define the requested symbol) fail;
- 40/40 have ≥2 oracle cases; every prompt is distinct from the old panels' prompts;
- all 40 symbols are unique and collide with none of the old QS/VEC training+unseen prompts.

This is prompt-oracle + reference-solution validation, **not** a SomaFuzz or oracle-clean score
(§5). The harnesses are deterministic C tests; a `PASS` at the hardened `verify_c99_fenced`
acceptance means the candidate compiled in its own TU after header hoisting, then the harness
returned 0 and the random acceptance nonce was printed.

Task symbols (all new):

- **dev / queue_stack_c99:** `ring_keep_last_i32`, `prev_smaller_index_i32`,
  `max_hist_rect_area_i64`, `rpn_eval_i32`, `min_stack_push`, `heap_build_max_i32`,
  `heap_extract_max_i32`, `longest_balanced_span_len`, `trapped_water_i64`,
  `daily_warmer_wait_i32`
- **dev / vec_c99:** `vec_dot_i64`, `mat_add_i32`, `mat_col_sum_i64`, `vec_scale_clamp_i32`,
  `vec_max_abs_i64`, `vec_diff_i32`, `vec_rotate_left_i32`, `mat_scale_i32`, `moving_avg_i32`,
  `vec_count_above_i32`
- **sealed / queue_stack_c99:** `ring_read_k_i32`, `sum_subarray_min_i64`,
  `matched_bracket_pairs`, `kth_smallest_i32`, `merge_sorted_i32`, `stack_perm_ok_i32`,
  `apply_backspaces`, `next_greater_circular_i32`, `remove_adjacent_duplicates`, `eval_prefix_i32`
- **sealed / vec_c99:** `vec_cumsum_i64`, `mat_frobenius_sq_i64`, `vec_prefix_min_i32`,
  `mat_row_sum_i64`, `vec_concat_i32`, `vec_lerp_i32`, `vec_compress_nonzero_i32`,
  `mat_upper_tri_sum_i64`, `vec_partition_negatives_i32`, `vec_min_max_i32`

## 3. Fixed-dose protocol (identical on dev and sealed)

- **Host exactly as CL-02:** `Qwen/Qwen2.5-Coder-1.5B-Instruct`; bf16 on capability ≥8 else fp16;
  `quantize_spine_asym_4bit_inplace(host, 64)` (Q4_1, group 64); `O1MaskWrapper(layer, sink=4,
  win=128, enabled=(i not in {0,4,8,12,16,20,24,n_layers-1}))`; all params frozen; bare-host
  baseline = no cartridge, no adapter.
- **Cascade state unchanged from CL-02:** pinned **v4.7** cascade
  [soma_v47_ternary_44skill.soma_cascade](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/soma_v47_ternary_44skill.soma_cascade)
  sha256 `99efe3bce9874a657dc9e8410c1c292ffb3adbbfad3889c701950f52bec88b79`, 5,743,793 B;
  the two active members match the old pinned member digests (`queue_stack_c99` `.tcart`
  `f71ee71c…f70ca39`, `vec_c99` `.tcart` `ef317b9e…0f28c1`). Default resolution order is the
  same as CL-02: `--cascade`, then `CL02_CASCADE`, then repo copy, then `/tmp` copy. Non-pinned
  cascades are a labelled sensitivity only (script warns).
- **α = 0.65 ONLY** (no other alpha is a CLI option). Per direction: copy base weights back
  (`reset_weights`), `apply_svd_guarded_hive(host, base_weights, [prior_cart], orthogonal=True)`,
  `orth = mounted − base`, `apply_dora_weights(host, base_weights, row_norms, orth, alpha=0.65)`.
  Same mounting sequence as CL-02 §2.2.
- **Only the two skills and both cross directions:** `queue_stack → vec`, `vec → queue_stack`.
  No self-cells, no other pair, no other skill. No merged super-cartridge, no target training.
- **Per split task accounting:**
  - bare-host baseline evaluated on the two target panels: 2 × 10 = 20 greedy evals;
  - two cross-direction mounted cells at α=.65: 2 × 10 = 20 greedy evals;
  - **40 greedy evals per split; 80 for dev + sealed** (dev 40 + sealed 40).
  - Order: baseline (queue panel then vec panel) → direction 1 (queue→vec) → direction 2
    (vec→queue).
- **Decoding:** greedy only (`do_sample=False`), `max_new_tokens=220`, one batched generation
  over the 10-task panel, left padding, `padding_side="left"`, `pad_token_id=eos_token_id`,
  seed 20261218 set at start and before each direction. No Bo4, no feedback, no repeat seeds, no
  early stop. Decoded text is scored once.
- **System prompts:** the same `QS_SYS` / `VEC_SYS` strings as CL-02 (recorded in the result);
  task prompts are the fresh ones from the committed JSON.

## 4. Verification: current hardened `verify_c99_fenced` for BOTH skills (documented sensitivity)

This run uses **current hardened** [soma_v2_engine.py](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/soma_v2_engine.py)
sha256 `d89ac6e63c33b85d065ea7b38839fcc0a138607e65e3d7d34d8afb285d99bba5`, function
`verify_c99_fenced`, for **both** `queue_stack_c99` and `vec_c99`.

CL-02's W300-time routing was mixed: queue_stack/sparse/dsu used the pre-T1-03 snapshot
([soma_v2_engine.py.pre_t1_03](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/soma_v2_engine.py.pre_t1_03),
sha `2e6ead6b…5ee404f7`) and `vec_c99` used the gcc-only `run_vec_c_test`
([experiment_wave155_vec_c99_rsi.py](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/experiment_wave155_vec_c99_rsi.py),
sha `60eb6ec2…a371671`). **CL-02-fresh deliberately changes both routes to the current hardened
`verify_c99_fenced`.**

What the hardened verifier adds over the old snapshot (T1-03/D12-11): unterminated opening fence
accepted, `<stdlib.h>`/`<limits.h>` base headers added, candidate and harness compiled as
separate translation units with `-Dmain=__soma_candidate_main` / `#define main
__soma_harness_main`, candidate constructors/`exit`/`exit`/`abort`/asm/syscall/assert-override
and non-numeric preprocessor directives rejected, and a random acceptance nonce printed only
after the harness's `main` returns 0. (The old snapshot has no such nonce: see the preflight
`cl02_fresh_cpu_preflight.json`.)

**This is a verifier-era sensitivity, not a same-verifier replication.** Absolute pass rates are
not comparable to CL-02's numbers (different tasks anyway) and the two results must not be pooled.
The preflight records both old verifier digests (unused for scoring) and the current one used.

## 5. Oracle-clean scoring: unavailable → harness-clean reported separately

The post-audit gate says "oracle-clean scoring". SomaFuzz v0/v0-gate oracle coverage is **63
SomaCross task ids (168–437)**; its `vec_c99` coverage is ids **188–197 = exactly the old
`VEC_UNSEEN_10`**, and its `queue_stack_c99` ids are old tasks too. **None of the 40 new
`cl02_fresh_*` tasks is oracle-covered** (preflight `fresh_task_ids_covered: []`,
`oracle_covered_fresh_tasks: 0`).

Pre-registered handling: **oracle-clean scoring is UNAVAILABLE for these fresh tasks.** We
therefore report **harness-clean** (`verify_c99_fenced` at d89ac6e6) separately and mark
`oracle_clean: null` everywhere. We never call the result oracle-clean. The confirmation verdict
string ends in `__HARNESS_CLEAN_ONLY`. The prompt-oracle/reference-solution validation of §2.1 is
task authoring validation, not a per-answer oracle gate and not a SomaFuzz score.

## 6. Pre-registered gate

For direction `p → t` on one split, with the bare-host baseline booleans `b[t]` and mounted
booleans `g[p→t]` on the same 10-task target panel:

```
W = { i : b[t][i] = false and g[i] = true }      # wins / gains (task-level)
L = { i : b[t][i] = true  and g[i] = false }     # losses (task-level regressions)
wins = |W|, losses = |L|, delta = wins − losses
direction passes  ⇔  wins > losses  AND  losses == 0
```

- **Dev gate (D):** both directions pass on the fresh `dev` panel.
- **Sealed gate (S):** both directions pass on the fresh `sealed` panel (same rule).
- **Confirmation (pre-registered):** D ∧ S — both directions show more wins than losses with
  zero task-level losses on dev, and both directions repeat on the sealed replication.
- Verdicts: `DEV_GATE_PASS__AWAITING_SEALED_REPLICATION`;
  `SEALED_GATE_PASS__FRESH_CYCLE_CONFIRMED__HARNESS_CLEAN_ONLY`;
  `DEV_GATE_FAIL__CYCLE_CLAIM_CLOSED`; `SEALED_GATE_FAIL__CYCLE_CLAIM_CLOSED`.
- `cycle_claimed` is true only after the sealed pass; the claim scope is **harness-clean only, no
  SomaFuzz oracle coverage**.
- No p-value, no confidence interval, no best-alpha selection, no post-hoc task dropping. All
  gains and losses are reported by index; the direction statistics are descriptive.

**Kill-shot (report, pre-registered):** if either direction disappears (wins = 0 / delta ≤ 0) or
is negative on `dev`, close the cycle claim and **do not run sealed**. If any task-level
regression (any `losses > 0`, even when net delta is positive) appears on the sealed panel, or a
direction disappears/is negative there, close the cycle claim. There is no retry, no re-split, no
extra alpha, no new panel after an outcome.

## 7. Sealed split: separate, one-time, dev-gated

- `--split sealed` **refuses to run without `--dev-result PATH`** proving the dev gate passed.
  The proof file is checked for: `dry_run:false`, `split:"dev"`, the same committed task digest,
  α=.65, the current engine digest, the same cascade digest, and the gate is **recomputed from
  the raw booleans** (a spoofed summary flag fails). It also refuses if the dev gate did not pass.
- Sealed is **one-time**: the script refuses if the sealed `--out` already exists, and writes a
  `<out>.sealed_once_lock` marker (created before the GPU run, left in place). Re-running sealed
  is refused. Both dev and sealed GPU outputs also refuse to overwrite an existing output.
- Same protocol on both splits (§3); the sealed panel is untouched until the dev gate passes.

## 8. CPU preflight / dry-run already performed (no GPU)

- `--preflight` → exit 0, `required_checks_all_pass: true` (see
  [cl02_fresh_cpu_preflight.json](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/cl02_fresh_cpu_preflight.json)).
  It checks: task/manifest/split sha commitments; 40 counts (10 per skill per split); unique ids
  and symbols; distinctness from old panels; oracle cases/reference presence; current engine sha
  `d89ac6e6…`; old snapshot sha `2e6ead6b…`; v4.7 cascade pinned `99efe3bc…` and both active
  member digests; gcc/cc present; **40/40 references pass current hardened**; **40/40 stubs
  fail**; old-snapshot references 38/40 (2 `strtol` failures — old snapshot lacks `<stdlib.h>`);
  SomaFuzz oracle coverage recorded unavailable (63 ids, 0 of the fresh tasks).
  It also records: local torch/transformers not installed, host model not in local HF cache.
- `--dry-run --split dev` and `--dry-run --split sealed` → **SELF-TEST PASS (25 checks)** each
  (synthetic booleans; no torch/model). Checks cover: alpha count one / .65 only; two skills only;
  two cross directions; 40 tasks; 10 per skill per split; 40 evals per split / 80 total; no
  oracle-clean scoring; distinct symbols; gate pass with both positive zero-loss; fail on a
  disappeared or negative direction; **fail on wins>losses with one loss**; delta arithmetic;
  sealed pass after dev pass confirms; any sealed task-level loss closes the claim; sealed
  without dev pass is invalid.
- **NOT done:** no GPU, no torch/model import, no HF download, no inference, no fresh outcome.
  Only new files were created; no existing file was modified.

## 9. Commands and expected runtime (all from repo root)

```bash
# CPU preflight (commitments, distinctness, 40 refs + 40 stubs vs hardened verifier)
python3 soma-next/moonshot/experiment_cl_02_fresh_confirm.py --preflight

# CPU synthetic self-test (gate arithmetic; no torch/GPU/model)
python3 soma-next/moonshot/experiment_cl_02_fresh_confirm.py --dry-run --split dev

# GPU dev (40 greedy evals = 20 baseline + 20 directional; pre-registered gate)
python -u soma-next/moonshot/experiment_cl_02_fresh_confirm.py --yes-run-gpu \
    --split dev --out /tmp/cl_02_fresh_dev_results.json

# GPU sealed replication — ONLY if dev gate passed; one-time; same protocol
python -u soma-next/moonshot/experiment_cl_02_fresh_confirm.py --yes-run-gpu \
    --split sealed --dev-result /tmp/cl_02_fresh_dev_results.json \
    --out /tmp/cl_02_fresh_sealed_results.json
```

Optional `--cascade PATH` (pinned v4.7 default). `--split` defaults to `dev`. `--yes-run-gpu` is
the only GPU opt-in (no `--run` alias); without a mode the script prints usage and exits 2.
Sealed without `--dev-result`, or after a failed dev gate, exits before any GPU work.

**Expected time:** CL-02 measured **495.3 s** on an L4 for 480 dose evals + 40 baselines
(8.77 s mean per 10-task greedy panel; baseline panels ~9–10 s). This run is only 4 panels per
split (2 baselines + 2 directional) → **≈35 s of greedy compute per split**, plus host
load/download. Estimate **~1–2 min per split on an L4 once the model is cached**, **~2–5 min
total for dev + sealed** including load; the post-audit ticket budgets **<1 CU**. Actual times
are written to `elapsed_s`.

## 10. Interpretation limits fixed in advance

- Fresh tasks are newly authored by this CLI/CPU preflight; difficulty may differ from the reused
  `*_UNSEEN_10` panels. The old +2/+1 deltas are NOT a prediction and this is not a sample from
  the old panel distribution. A null result is a valid falsification.
- Greedy only, one deterministic decode per task/cell, single seed; n=10 tasks per skill per
  split, so one task = 10 points. No p-values/CIs pre-registered.
- **Verifier-era change** (§4): current hardened `verify_c99_fenced` for both skills, replacing
  CL-02's W300 snapshot + gcc `run_vec_c_test` routing. This is a sensitivity, not a
  same-verifier replication. Do not pool the two results; do not compare absolute pass counts.
- **No oracle-clean scoring** (§5): SomaFuzz has no oracle for these fresh tasks. The result is
  harness-clean only; the claim is limited to the recorded host, task digests, v4.7 cascade,
  current engine hash, greedy decoding and α=.65.
- This is a zero-shot adjacency measurement (mount prior, no target training), not tuition.
- No other alpha, skill, self-cell, panel, retry or re-split is allowed after seeing outcomes.
