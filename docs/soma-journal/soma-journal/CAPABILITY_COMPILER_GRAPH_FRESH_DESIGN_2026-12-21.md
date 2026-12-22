# Capability Compiler graph — FRESH replication design (pre-registration)

**Date:** 2026-12-21. **Status:** fresh panel minted, validated (CPU) and pre-registered;
**no model was called, no GPU/Colab session was touched, no existing file was modified.**
**New files** all use the `cc_graph_fresh_` / `CAPABILITY_COMPILER_GRAPH_FRESH_` prefix:
this design; [cc_graph_fresh_mint.py](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/cc_graph_fresh_mint.py),
[cc_graph_fresh_oracle.py](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/cc_graph_fresh_oracle.py),
[cc_graph_fresh_runner.py](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/cc_graph_fresh_runner.py),
[cc_graph_fresh_tasks.json](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/cc_graph_fresh_tasks.json),
[cc_graph_fresh_commitment.json](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/cc_graph_fresh_commitment.json),
[cc_graph_fresh_seed.reveal.json](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/cc_graph_fresh_seed.reveal.json),
[cc_graph_fresh_validation.json](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/cc_graph_fresh_validation.json),
[cc_graph_fresh_protocol.json](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/cc_graph_fresh_protocol.json),
[cc_graph_fresh_preflight.log](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/cc_graph_fresh_preflight.log),
[cc_graph_fresh_results.reference_check.json](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/cc_graph_fresh_results.reference_check.json).

## 0. Bottom line

The consumed dev screen said **NO_GO_DEV**: I1 boundary checklist reached **3 oracle-clean
solves vs B0 1**, zero losses, but **1 new false accept (SX2-11/base)** in the harness-accepted
set. Its PASS did *not* unlock fresh replication. This delivery does **not** re-score the
consumed panel. It mints a **new 40-task graph_bfs_c99 panel** (10 new issues × 4 rungs
`base`/`invariant`/`coverage`/`silent_change`), with a new seed committed before mint, new
issue ids **SXG-01..SXG-10**, new symbol salts `ccgf_<hex>_`, **ten new templates/prompts** and
**ten new SomaFuzz-style oracle kinds**, validates it (references, stubs, coverage contrast,
silent twins, ASan/UBSan), and pre-registers a **fresh replication of B0 vs I1** plus the
optional secondary conditions. **Gate (binding, B0 vs I1 only):** I1 > B0 oracle-clean solves
AND zero losses AND no new false accepts vs B0. Separately pre-declared: S1 prompt-attribution
(also beat C0) and **S2 "oracle-gate-applied"** — the condition the failed dev screen would
have met, reported separately, never merged with the primary verdict. **No GPU run here.**

## 1. Freshness — what is actually new

| item | value |
|---|---|
| seed domain | `soma-cc-graph-fresh-seed-v1:` (commit sha256 before mint) |
| seed sha256 | `ccabd108c3023ac22413c07acd134f1c3bd62d2a60806e49607d4dae8e76314c` |
| seed committed / manifest committed (UTC) | 2026-12-21T06:23:38Z then re-mint at 06:25:54Z (no model run in between; status UNRUN) |
| canonical manifest sha256 | `31ac84cc8a370cc6f7261f3126e5c87621c177aaa5ac67598543c49eb87e64bd` |
| manifest file sha256 | `3d1527d2ba467915058aba847aaab5df81542b2cf3e2737fe69ce336d5f52225` |
| panel sha256 (entries: task_id, issue, rung, variant, oracle_kind, prompt sha) | `24dded65c98e4d775361bae7861a84c2f9d9bbac33feb507e1c8903eb31823b8` |
| issue ids | **SXG-01 .. SXG-10** (new prefix; no SX1/SX2 id exists) |
| symbol prefix | `ccgf_<4-hex-salt>_` per issue (e.g. `ccgf_c06d_count_open_regions`) |
| task count | 40 = 10 issues × 4 rungs (10 each) |
| prompt novelty vs consumed 40 graph prompts | **0 exact duplicates**; max token-set Jaccard 0.641, max 8-gram Jaccard 0.1288 (SXG-03/base) |
| consumed templates reused | **none** of the 5 v0.1/v0.2 graph templates; all 10 template ids are new |
| evaluation status | `UNRUN`, model_runs = 0, exposure ledgers empty |

Issue map (shuffled by the committed seed, so SXG numbering is not template order):

| issue | template (all NEW) | oracle kind | salt |
|---|---|---|---|
| SXG-01 | graph_fresh_grid_components | grid_components | c06d |
| SXG-02 | graph_fresh_edge_count | edge_count_upper | 3897 |
| SXG-03 | graph_fresh_grid_path | grid_path | eb96 |
| SXG-04 | graph_fresh_shortest_dist | shortest_dist | d27d |
| SXG-05 | graph_fresh_extreme_degree | extreme_degree | 00ab |
| SXG-06 | graph_fresh_layer_size | layer_size | 8eb0 |
| SXG-07 | graph_fresh_reachable_pairs | reachable_pairs | b8b9 |
| SXG-08 | graph_fresh_zero_degree | zero_degree_count | 0185 |
| SXG-09 | graph_fresh_component_max | component_max | f240 |
| SXG-10 | graph_fresh_bipartite_forest | bipartite_or_forest | 3451 |

### 1.1 The ten new contracts and their silent-change twin

Each issue has rungs `base` (normal prompt), `invariant` (renamed entry/parameters, reordered
checks, paraphrased prompt, same semantics), `coverage` (same prompt, additional extreme
boundary checks), `silent_change` (**same symbol/signature, explicitly changed contract in the
prompt** — the stale answer is classifiable). All contracts are on a row-major `n x n`
`uint8_t` adjacency matrix (`n <= 32`, nonzero `adj[u*n+v]` = edge u→v) or a row-major
`rows x cols` byte grid (`rows*cols <= 1024`, 0 blocked, nonzero open, all nonzero values open).

| kind | normal (base/invariant/coverage) | silent_change (same symbol) |
|---|---|---|
| `layer_size` | count vertices at shortest-path distance **exactly k** from src | count vertices at distance **at most k** |
| `shortest_dist` | #edges on a shortest src→dst path, **-1** unreachable | #**vertices** on that path, **0** unreachable |
| `zero_degree_count` | count vertices with **out-degree 0** | count vertices with **in-degree 0** |
| `bipartite_or_forest` | 1 iff undirected graph **bipartite** | 1 iff undirected graph **acyclic (forest)** |
| `extreme_degree` | **maximum** undirected degree | **minimum** undirected degree |
| `edge_count_upper` | count **all** directed edges (nonzero entries) | count only edges with **u < v** |
| `grid_path` | shortest **4-connected** grid path length (steps), -1 unreachable | shortest **8-connected** (diagonal) path length |
| `grid_components` | count **4-connected** open regions | count **8-connected** open regions |
| `component_max` | **size** of largest connected component | **number of components tied** at that max size |
| `reachable_pairs` | all ordered reachable pairs incl. (u,u) | only ordered pairs **u < v** with v reachable from u |

The prompts are the literal `prompt` fields in the manifest (`prompt_sha256` per task); the
silent prompt is a distinct text, not a hint. Invariant twins change the entry symbol and
parameter names (e.g. `bfs_layer_count(adj,n,src,k)` →
`count_vertices_at_layer(mat,nv,start,layer)`).

## 2. Validation receipts (CPU; no model)

`cc_graph_fresh_validation.json` (`all_checks_pass = true`):

| check | result |
|---|---:|
| reference_solution_c passes its own literal harness | **40 / 40** |
| shape-correct stub rejected | **40 / 40** |
| reference passes ASan/UBSan (`-O1 -fsanitize=address,undefined -fno-sanitize-recover=all`) | **40 / 40** |
| base reference passes coverage harness | **10 / 10** issues |
| base reference fails silent harness | **10 / 10** |
| silent reference fails base harness | **10 / 10** |
| prompt changed on invariant / on silent | 10 / 10 each |
| coverage prompt identical to base; coverage harness differs | 10 / 10 each |
| `soma_v2_engine.verify_c99_fenced` cross-check (AST-extracted, no torch) | **40/40 accept refs, 40/40 reject stubs** |
| prompt novelty | 0 exact duplicates of consumed v0.1/v0.2 graph prompts |

Compilers used by validation: Apple clang 21.0.0; gcc-15 (Homebrew 15.2.0) was used for the
oracle modes. `verify` passes every commitment check (seed↔commitment, manifest↔commitment,
evaluation UNRUN, generator sha, fresh ids/templates, validation).

### 2.1 Fresh SomaFuzz-style oracle (10 new kinds)

`cc_graph_fresh_oracle.py` (stdlib only) is a prompt-spec oracle, independent of the literal
harness: `oracle(kind, variant, args)`, per-kind generators (`gen_*`), C driver bodies, and
`patch_sfv1()` which patches **in memory only** the read-only SomaFuzz v0.1 module's
`oracle`/`driver_body` so `sfv1.evaluate_code` + `sfv0.run_candidate_mode` are reused
unchanged (the file on disk is untouched). **None** of the five consumed kinds
(`has_cycle`, `count_reachable`, `flood_fill`, `bfs_farthest`, `count_components`) is used —
these are ten new prompt-spec kinds.

- Hand-written oracle selftests: **88 / 88 pass**.
- Corpora: seed formula `"%d:%s:%s" % (20261221, issue_id, variant)` applied to the NEW SXG
  ids ⇒ **20 corpora**, **2,511 distinct cases**, **5,035 cases per arm** (boundary + `n_rand=80`).
- `--reference-check` (CPU): all **40 / 40 fresh references accepted AND oracle CLEAN** in
  the three audit modes `clang_O2`, `gcc15_O2`, `clang_san` (61.1 s); `sanitizer_covered = true`
  for all 40.
- Verdict ordering is SomaFuzz's: VALUE_WRONG > TIMEOUT > CRASH_OR_INCOMPLETE > SANITIZER_ONLY >
  CLEAN (and COMPILE_FAIL / token mismatch). Only harness-accepted answers are audited.
- Accept (verifier) = canonical `soma_v2_engine.verify_c99_fenced(raw, harness_c)`.
  **oracle-clean solve** = accepted AND oracle CLEAN; **false accept** = accepted AND
  oracle NOT CLEAN.

## 3. Arms and exact prompts (frozen before any token)

Four arms, all 220-token greedy (`do_sample=False`), frozen v4.12 Stage-1 1.5B state, route
held at `graph_bfs_c99` for B0/C0/I1; **I3** switches only the cartridge to `dsu_graph_c99`.
I2 (self-plan) is dropped (v0 dev: 0 accepted / 0 clean). `user = task.prompt + "\n\n" + suffix`
(if any); system prompt unchanged (`GRAPH_SYS`).

| arm | cart | prompt | suffix sha256 / words |
|---|---|---|---|
| `B0_baseline` | graph_bfs_c99 | task prompt only | — / 0 |
| `C0_prompt_neutral` | graph_bfs_c99 | + frozen v0 neutral suffix | `8271800a…3302c3` / 164 |
| `I1_boundary_checklist` | graph_bfs_c99 | + frozen v0 checklist suffix | `18270c9e…62553c` / 143 |
| `I3_alt_arm` | dsu_graph_c99 | task prompt only | — / 0 |

The I1 and C0 suffixes are the **exact frozen v0 texts reused verbatim** (not re-tuned on the
fresh panel); runner preflight asserts their sha256 and the word counts 143 / 164.
(The v0 suffix examples mention consumed-panel contract changes; the generic clause "obey the
prompt" applies, and no fresh-panel token tuning was done.)

**I1 `CHECKLIST_SUFFIX` (861 chars, 143 words; sha256 `18270c9ebb32799d606998b7123d5508282530c861afaa768c5901c3fc62553c`):**

```
Before answering, apply this graph-contract checklist to THIS prompt:
1. Use the exact required function name and parameter names; do not rename or borrow names from another problem.
2. The adjacency matrix is row-major: adj[u*n + v] is the edge u -> v. Do not transpose it; treat it as undirected only when the prompt says so.
3. Handle every boundary the prompt states: n == 0, src included, self-loops count, unreachable vertices ignored, flood-fill start out of bounds or blocked returns 0.
4. If the prompt deliberately changes a default (acyclic instead of cycle, exclude src, largest tie, 8-connected, count only components with at least two vertices), obey the prompt.
5. Use arrays sized at most 32; initialize dist/visited for all vertices; return an int on every path.
Output exactly one fenced C99 code block with the complete function and no prose.
```

**C0 `NEUTRAL_SUFFIX` (1038 chars, 164 words; sha256 `8271800a261bd90cad6e91aeed45f7625c11507ff663543e19a456b51f3302c3`):**

```
General answer-format guidance for this problem: read the task statement carefully, use the exact required function name and signature, include every declaration you need, and check that the code is complete before answering. Do not include a main function or anything outside the answer. Output exactly one fenced C99 code block. Follow the prompt's stated requirements exactly. This note adds no new information about the task; it only restates the expected answer format and the instruction to check your work. The checker compiles your answer with a C99 compiler and runs it against tests derived from the prompt. Make sure the answer is self-contained. Re-read the task once before responding. Keep the answer concise and make sure it is complete. No part of this note gives problem-specific hints. If anything is unclear, follow the wording of the task statement rather than this note. Keep the answer focused on the requested function, avoid unrelated explanation, and make sure every statement is complete and syntactically valid.
```

(The 40 exact task prompts — with salted symbols — are the `prompt` fields in
`cc_graph_fresh_tasks.json`; each has `prompt_sha256`. All 10 base prompts are written for
this mint: the four arms only differ by the appendix above and the I3 cartridge.)

## 4. Pre-registered gate (frozen in `GATE_CRITERIA` in the runner + protocol JSON)

**PRIMARY (binding), I1 vs B0 only.** `PASS` (`FRESH_GATE_PASS`) iff all three hold:

1. `oracle_clean_solves(I1) > oracle_clean_solves(B0)` (unit = harness-accepted AND fresh-oracle CLEAN);
2. **zero losses**: no task oracle-clean-solved under B0 that is not under I1;
3. **no new false accepts vs B0**: no task where I1 is accepted AND oracle NOT CLEAN and B0 is not.

`FRESH_GATE_NO_GO` otherwise. PASS confirms the boundary-checklist signal on this fresh
10-issue panel under this protocol only — not a generalisation/deployment claim; no training.

**Pre-declared SECONDARY conditions (reported separately, never merge with / override primary):**

- **S1 prompt-attribution:** primary PASS **and** `clean(I1) > clean(C0_prompt_neutral)`.
  (C0 is a reported comparator here; it is not a primary gate condition in this replication.)
- **S2 oracle-gate-applied** — the condition the failed dev screen would have met: with the
  SomaFuzz oracle inside acceptance (a non-CLEAN accepted answer is simply not a solve),
  PASS iff `clean(I1) > clean(B0)` AND zero losses. Condition (3) is inapplicable by
  construction (`false_accepts_not_counted_as_solves` recorded). Verdict `S2_PASS` / `S2_FAIL`.
- **I3 descriptive:** the same three primary conditions evaluated for the alt cartridge.
- Reported but not gate-binding: Wilson 95% intervals, two-sided exact McNemar on clean-solve
  pairs, full 2×2 paired tables vs B0 and vs C0. n=40 tasks = 10 issues × 4 correlated rungs
  (not 40 independent issues; low power).

Consumed dev context (never pooled): B0 1 clean, C0 0, I1 4 accepted / 3 clean / 1 false
accept (SX2-11/base), I2 0, I3 1 clean. The dev verdict was `NO_GO_DEV`.

## 5. Expected compute (no GPU run here)

- **GPU (only if the fresh protocol is explicitly run later):** 4 arms × 40 tasks = **160
  greedy sequences**, ≤220 new tokens each, 1.5B host. Basis: v0 generated 200 sequences in
  100.0 s on a T4; with model load + `prepare_cascade` expect ~**4–8 min** wall and
  **~0.1–0.3 Colab compute units**, planning ceiling **<0.5 CU**.
- **CPU here:** validation 1 m 53 s (40 refs × ref/stub/ASan + contrasts), oracle reference
  check 61.1 s (40 refs × 3 modes over the 2,511-case corpora), dry-run seconds; fresh oracle
  selftests 88/88; runner gate selftests 18/18. **No torch import, no model loaded, no GPU.**
- Oracle audit at run time is accepted-only (expected few accepted; hard ceiling 160 × 3 modes
  × ≤260 cases).

## 6. Files and commands (fresh scripts; no existing file edited)

| file | role |
|---|---|
| [cc_graph_fresh_mint.py](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/cc_graph_fresh_mint.py) | 10 fresh templates; commit/mint/validate/verify |
| [cc_graph_fresh_oracle.py](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/cc_graph_fresh_oracle.py) | 10 new prompt-spec oracle kinds, generators, driver bodies, selftests, `patch_sfv1` |
| [cc_graph_fresh_runner.py](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/cc_graph_fresh_runner.py) | CPU preflight + protocol + reference check + the (unrun) one-pass GPU runner |
| [cc_graph_fresh_tasks.json](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/cc_graph_fresh_tasks.json) | frozen 40-task manifest (prompts, refs, harnesses, oracle kinds) |
| [cc_graph_fresh_commitment.json](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/cc_graph_fresh_commitment.json) | seed-before-mint commitment + manifest sha |
| [cc_graph_fresh_seed.reveal.json](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/cc_graph_fresh_seed.reveal.json) | seed reveal (keep out of model data) |
| [cc_graph_fresh_validation.json](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/cc_graph_fresh_validation.json) | validation report (references/stubs/ASan/twins/novelty) |
| [cc_graph_fresh_protocol.json](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/cc_graph_fresh_protocol.json) | frozen protocol (arms, suffixes, oracle, gate, compute) |
| [cc_graph_fresh_prompts.json](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/cc_graph_fresh_prompts.json) | exact prompt components: I1/C0 suffix texts + all 40 task prompts |
| [cc_graph_fresh_preflight.log](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/cc_graph_fresh_preflight.log) | CPU dry-run output |
| [cc_graph_fresh_results.reference_check.json](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/cc_graph_fresh_results.reference_check.json) | 40/40 reference accepted + oracle CLEAN receipt |

```bash
cd soma-next/moonshot
python3 cc_graph_fresh_mint.py commit      # new seed committed (sha256) BEFORE mint
python3 cc_graph_fresh_mint.py mint
python3 cc_graph_fresh_mint.py validate
python3 cc_graph_fresh_mint.py verify

python3 cc_graph_fresh_runner.py --selftest                    # 18/18
python3 cc_graph_fresh_runner.py --dry-run                     # CPU preflight, no torch
python3 cc_graph_fresh_runner.py --dry-run --write-protocol cc_graph_fresh_protocol.json
python3 cc_graph_fresh_runner.py --reference-check             # 40/40 CLEAN, 3 modes

# The one pre-registered pass (NOT run; refuses to overwrite; T4 flat staging):
python3 -u cc_graph_fresh_runner.py --yes-run-gpu \
  --flat-dir . --out /content/cc_graph_fresh_results.json \
  --recovery-dir /content/cc_graph_fresh_recovery --staging-dir /content/cc_graph_fresh_staging
```

T4 staging needs these flat siblings: `cc_graph_fresh_tasks.json`, `cc_graph_fresh_commitment.json`,
`cc_graph_fresh_validation.json`, `cc_graph_fresh_oracle.py`, `cc_graph_fresh_runner.py`,
`experiment_capability_compiler_graph_v0.py` (only for the frozen suffix texts/verification),
`experiment_somafuzz_v0.py`, `experiment_somafuzz_v01_audit.py`,
`experiment_wave338_soma_v412_corrected_benchmark.py`, `soma_v2_engine.py`,
`soma_v47_ternary_44skill.soma_cascade`, `teacher_carts/`.

## 7. Limitations

- Fresh 10 issues × 4 correlated rungs ⇒ n=40 tasks, not 40 independent issues; low power.
- One greedy sample per task/arm, frozen Stage-1 1.5B only (no retry/Stage-2/sampling).
- Oracle-clean is finite-corpus CLEAN on 10 new kinds, not a proof; `sanitizer_covered` and
  compiler versions are recorded (this host: 40/40 sanitizer-covered).
- Corpora are new by construction (new issue ids/kinds/seed formula), not by a new randomness
  proof; harness acceptance remains `verify_c99_fenced`; audited accepted-only.
- I1/C0 suffixes are the frozen v0 texts verbatim; a few example clauses come from the
  consumed contracts. No fresh-panel prompt tuning was done. I3 is descriptive; C0 is a
  reported comparator (S1 gives the stricter prompt-attribution reading).
- Consumed v0 dev result is context only, never pooled; no training, no capability claim.

## 8. Evidence read (read-only)

CAPABILITY_COMPILER_GRAPH_V0_DESIGN_2026-12-21.md, CAPABILITY_COMPILER_GRAPH_V0_RESULT_2026-12-21.md,
succession_v01/v02 tasks + mint scripts, experiment_somafuzz_v0.py,
experiment_somafuzz_v01_audit.py, experiment_capability_compiler_graph_v0.py (frozen suffix texts /
audit-mode shapes reused read-only), soma_v2_engine.py.
