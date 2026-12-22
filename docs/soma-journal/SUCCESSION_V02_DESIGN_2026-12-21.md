# Succession Benchmark v0.2 — fresh oracle-labelled Twin Ladder (136 tasks, 34 issues, 8 families)

**Date:** 2026-12-21 (UTC) · **Status:** sealed, validated, **UNRUN** (`evaluation.status = UNRUN`,
`model_runs = 0`) · no model, GPU, Colab session or network service was touched.

This is the v0.2 successor to Succession v0.1, written for post-audit priority 3 in
[`NEXT_MOONSHOTS_POST_AUDIT_2026-12-21.md`](/Users/xmacbookm5/Projects/soma/docs/soma-journal/NEXT_MOONSHOTS_POST_AUDIT_2026-12-21.md).
All artifacts are NEW files; no v0 / v0.1 file was modified. The v0.1 evaluator was **not**
modified or copied in the workspace — a repin recipe was exercised only on a `/tmp` copy (§8).

## 1. Bottom line

* **136 fresh tasks = 34 issues × 4 rungs** (`base`, `invariant`, `coverage`, `silent_change`),
  issue ids `SX2-01 … SX2-34`, one `sealed_v02` pocket, `exposure_ledger: []` on every issue.
  This clears the ≥30 issues / ≥120 tasks floor by 4 issues / 16 tasks.
* **Eight families**, including the two previously missing residual buckets:
  `ringbuf_c99` (5 issues, anchor 182) and `rle_hist_c99` (5 issues, anchor 425), plus
  `graph_bfs_c99` (kept), `math_int_c99`, `matrix_c99`, `color_pixel_c99`, `sql`, `bug_rust`.
* **Residual coverage:** v0.2 alone covers **8/9 residual skill buckets and 11/13 residual13
  task domains**; only `bit_c99` (anchors 175, 176, covered by v0) is not re-minted. v0 ∪ v0.2
  covers **9/9 buckets and 13/13 anchors**.
* **Validity (`succession_v02_validation.json`, `all_checks_pass: true`):** 136/136 references
  pass, 136/136 shape-correct stubs are rejected, 34/34 coverage contrasts pass, 34/34 silent
  twins fail in both directions, 120/120 C references pass an ASan/UBSan sweep, 120/120 C
  references are accepted and 120/120 C stubs rejected by the real
  `soma_v2_engine.verify_c99_fenced`, and **40/40 new-family tasks pass an independent Python
  oracle + randomised boundary battery (1,244 case blocks)**.
* **Honest limits (§7):** the independent oracle covers the 10 new ringbuf/rle_hist templates
  only (not the six re-minted v0.1 families), oracle and reference share an author, one
  compiler/platform, no dev/sealed pocket split, no `bit_c99` re-mint, no evaluation result.
* **Prompt novelty:** 0 exact prompt matches against the corpus (744 files / 14,752 literals
  plus v0 and v0.1 prompts). The 20 v0.1 C templates and 2 Rust templates are re-instantiated
  with a new seed, new `scv2_` salt prefix and new prompts containing the salted symbol; their
  wording otherwise stays close to v0.1 (88/136 prompts have token-set Jaccard ≥ 0.90; max
  0.9661 at `SX2-28/base`). **The 10 new ringbuf/rle_hist templates and 2 new SQL templates are
  genuinely new; v0.1's symbol-free SQL prompts were NOT reused.**

## 2. Files and sealed hashes

All files are new (only these six paths plus this doc):

| file | role |
|---|---|
| this `SUCCESSION_V02_DESIGN_2026-12-21.md` | design + results-of-authoring record |
| [experiment_succession_v02_mint.py](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/experiment_succession_v02_mint.py) | deterministic mint, commit–reveal, validation, verify (imports v0.1 read-only) |
| [succession_v02_tasks.json](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/succession_v02_tasks.json) | sealed manifest: 34 issues / 136 tasks |
| [succession_v02_commitment.json](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/succession_v02_commitment.json) | seed hash, manifest hash, commit timestamps, UNRUN / model_runs 0 |
| [succession_v02_validation.json](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/succession_v02_validation.json) | per-task / per-issue / per-family validity + oracle battery + sanitizer + novelty |
| [succession_v02_seed.reveal.json](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/succession_v02_seed.reveal.json) | seed reveal, separate from the commitment |

```
seed_hex (reveal file only)   7502ed7ff53058bff244dcddf2b91fc947ae61d259189694d09a841847bbaa95
seed_sha256                   138cadf4657b53488022c9a23e667efba28b07ea957faee1d5e93dc1a8c8db10
seed_scheme                   sha256('soma-succession-v02-seed-v1:' + lowercase_hex_seed)
manifest_sha256 (canonical)   e3280d398a92383fe0618bbeec42c04aa0a81ee23fcc7ebf5f840acdb536a267
tasks file sha256             f671d389b38738035e7b1208a7de7d50edced860edeceed4c030b49845b1b393
generator sha256              1a70c7109ecf98c6f2e3bfbed969d03259cafccc5216795b4a93646da0ab7cd3
commitment file sha256       981df4d4b5f37618cdd52e5889e61cb82c72ee0e6d596c9edc8cbc02a6022f21
validation file sha256        452da887ab44fe0ef347e855e29c1d5271f4d22bca7dcb0d2bb6261cffb37b65
seed reveal file sha256       580dbabb947c39bb15f962e381d3ab5a8e2ac127c5082a77feec990329eadc1c
mint_version                  succession-v02-mint/1.0.0
spec_version                  succession-v0.2-design-2026-12-21
manifest schema               soma.succession.tasks.v01   (same field structure as v0.1; only
                              spec_version / pocket / seed domain / counts differ — intentional so
                              the v0.1 evaluator can be repinned, not rewritten)
```

`manifest_sha256 = SHA256(canonical_json(manifest))`, `canonical_json = json.dumps(sort_keys=True,
separators=(",", ":"), ensure_ascii=False).lower`; the file sha is over the pretty-printed file.

## 3. Commit–reveal (seed committed before minting)

Sequence actually run, in order (UTC 2026-12-21):

```
python3 experiment_succession_v02_mint.py commit     # 04:08:05Z  fresh 256-bit seed, hash only in commitment
python3 experiment_succession_v02_mint.py mint       # 04:08:08Z  136 tasks; manifest hash bound into commitment
python3 experiment_succession_v02_mint.py validate   # 04:10:35Z  all checks pass
python3 experiment_succession_v02_mint.py verify     # 17/17 checks true
python3 experiment_succession_v02_mint.py reveal     # seed printed; matches commitment
```

* The commitment was written **before** the manifest existed: at the moment of the seed
  commitment `manifest_sha256` was `null`, `manifest_committed_at_utc` was `null`,
  `n_issues`/`n_tasks` were `null`, `evaluation_status: UNRUN`,
  `evaluation_status_at_commit: UNRUN`, `evaluations_at_seed_commit: 0`, `model_runs: 0`.
* Host nanosecond mtimes confirm the order: seed/commitment file mtime `1797826085438970519`
  vs manifest file `1797826088645208256` (~3.21 s later). Timestamps in the commitment:
  `seed_committed_at_utc = 2026-12-21T04:08:05Z`, `manifest_committed_at_utc = 2026-12-21T04:08:08Z`.
* **New domain tags** (nothing shared with v0/v0.1): seed domain
  `soma-succession-v02-seed-v1:`, RNG domain `soma-succession-v02-rng-v1:`, salt prefix
  `scv2_<salt>_`, issue prefix `SX2-`.
* The seed is revealed in the separate `succession_v02_seed.reveal.json` (written at commit,
  like v0.1). The binding commitment is the hash; there was no outcome of any kind when the
  seed was chosen/committed. **Do not re-run `commit` or `mint` on these paths** (mint refuses
  when a manifest hash is already bound; it would also rewrite `created_at_utc`).
* `evaluation.status = UNRUN`, `evaluation.model_runs = 0`; all 34 issues have
  `exposure_ledger: []` and `pocket: sealed_v02`; no results/preregistration file exists.

## 4. Exact counts by family and rung

| family | issues | base | invariant | coverage | silent_change | tasks |
|---|---:|---:|---:|---:|---:|---:|
| `math_int_c99` | 5 | 5 | 5 | 5 | 5 | 20 |
| `matrix_c99` | 5 | 5 | 5 | 5 | 5 | 20 |
| `graph_bfs_c99` | 5 | 5 | 5 | 5 | 5 | 20 |
| `color_pixel_c99` | 5 | 5 | 5 | 5 | 5 | 20 |
| `sql` | 2 | 2 | 2 | 2 | 2 | 8 |
| `bug_rust` | 2 | 2 | 2 | 2 | 2 | 8 |
| `ringbuf_c99` | 5 | 5 | 5 | 5 | 5 | 20 |
| `rle_hist_c99` | 5 | 5 | 5 | 5 | 5 | 20 |
| **total** | **34** | **34** | **34** | **34** | **34** | **136** |

Verifier kinds: `c99_fenced_harness` 120 tasks (30 C issues), `sqlite3_query_harness` 8,
`rustc_test_harness` 8. All 34 silent rungs are `stale_classifiable`
(32 same-symbol C/Rust + 2 same-schema SQL). `max_new_tokens`: C families 220, sql 160,
bug_rust 128. System prompts: the six v0.1 ids (`MI_SYS`, `MAT_SYS`, `GRAPH_SYS`, `PIX_SYS`,
`SQL_SYS`, `RSI_RUST_SYS`) plus verbatim module prompts `RING_SYS` (wave150) and `RLE_SYS` (wave286).

### Issue → template map

| issue | family | template | issue | family | template |
|---|---|---|---|---|---|
| SX2-01 | rle_hist_c99 | rlev2_lower_median | SX2-18 | matrix_c99 | mat_prefix_sum_2d_i64 |
| SX2-02 | rle_hist_c99 | rlev2_count_ge | SX2-19 | math_int_c99 | math_collatz_steps_u32 |
| SX2-03 | math_int_c99 | math_sum_multiples_below_u64 | SX2-20 | math_int_c99 | math_isqrt_u64 |
| SX2-04 | color_pixel_c99 | pix_add_rgb888_sat | SX2-21 | color_pixel_c99 | pix_checkerboard_fill_u8 |
| SX2-05 | matrix_c99 | mat_boundary_sum_i32 | SX2-22 | sql | v02_sql_lab_units |
| SX2-06 | rle_hist_c99 | rlev2_encode_runs | SX2-23 | ringbuf_c99 | rbv2_count_ge |
| SX2-07 | bug_rust | bug_extend_doubled | SX2-24 | matrix_c99 | mat_rotate90_cw_i32 |
| SX2-08 | graph_bfs_c99 | graph_bfs_farthest_vertex | SX2-25 | sql | v02_sql_team_having |
| SX2-09 | rle_hist_c99 | rlev2_longest_run | SX2-26 | bug_rust | bug_running_best |
| SX2-10 | color_pixel_c99 | pix_luma_gray_u8 | SX2-27 | ringbuf_c99 | rbv2_push_evict |
| SX2-11 | graph_bfs_c99 | graph_count_reachable | SX2-28 | graph_bfs_c99 | graph_flood_fill_area_u8 |
| SX2-12 | ringbuf_c99 | rbv2_oldest_k_sum | SX2-29 | color_pixel_c99 | pix_alpha_blend_u8 |
| SX2-13 | rle_hist_c99 | rlev2_decode_runs | SX2-30 | ringbuf_c99 | rbv2_rotate |
| SX2-14 | matrix_c99 | mat_diag_skew_i32 | SX2-31 | graph_bfs_c99 | graph_count_components_undirected |
| SX2-15 | color_pixel_c99 | pix_pack_rgb565 | SX2-32 | math_int_c99 | math_digit_sum_u64 |
| SX2-16 | math_int_c99 | math_is_prime_u32 | SX2-33 | ringbuf_c99 | rbv2_at |
| SX2-17 | matrix_c99 | mat_vec_mul_i32 | SX2-34 | graph_bfs_c99 | graph_has_cycle_directed |

## 5. What is reused and what is new

**Re-minted v0.1 templates (new seed / salt / issue ids, NOT edited in v0.1):** the five math,
five matrix, five graph (`graph_bfs_c99` kept), five color-pixel C templates and the two Rust
bug templates. Their check harnesses and reference C/Rust bodies are the v0.1 templates under
new `scv2_<salt>_` symbols; the coverage/silent/invariant mechanics are identical. 0 exact
prompt matches (every prompt except SQL includes the salted entry symbol). Token-set Jaccard
vs the prior corpus: max 0.9661 (`SX2-28/base`), 88/136 prompts ≥ 0.90 — these are re-salted
twins, not newly worded prompts. `oracle_label = v01_template_literal_checks_only`.

**NEW v0.2 templates (all authored for this mint; new symbols/constants/schemas):**

| template id | family | contract | silent-change twin (same symbol) |
|---|---|---|---|
| `rbv2_push_evict` | ringbuf_c99 | circular-FIFO append; return 1 if stored, 0 if oldest evicted | return the evicted value, or UINT32_MAX when not full |
| `rbv2_at` | ringbuf_c99 | i-th element from oldest (UINT32_MAX out of range) | i-th from newest |
| `rbv2_oldest_k_sum` | ringbuf_c99 | uint64 sum of oldest min(k,count) | sum of newest min(k,count) |
| `rbv2_rotate` | ringbuf_c99 | rotate queue left by one (oldest→back) | rotate right by one (newest→front) |
| `rbv2_count_ge` | ringbuf_c99 | count elements ≥ threshold | count elements > threshold |
| `rlev2_encode_runs` | rle_hist_c99 | runs → `[count, byte]` pairs, runs split at 255 | pair order `[byte, count]` |
| `rlev2_decode_runs` | rle_hist_c99 | decode `[count, byte]` pairs | decode `[byte, count]` |
| `rlev2_longest_run` | rle_hist_c99 | longest maximal equal-byte run | total number of maximal runs |
| `rlev2_lower_median` | rle_hist_c99 | smallest byte with cumulative ≥ (total+1)/2 | cumulative strictly > total/2 |
| `rlev2_count_ge` | rle_hist_c99 | count bytes ≥ threshold | count bytes > threshold |
| `v02_sql_team_having` | sql | teams JOIN members, HAVING COUNT(*) ≥ 2, tag + count | HAVING COUNT(*) > 2 (new schema/data) |
| `v02_sql_lab_units` | sql | every lab name + COALESCE(SUM(units),0), LEFT JOIN | only labs with ≥1 run (drops DELTA) |

The ten ringbuf/rle_hist templates carry `oracle_label = independent_python_oracle_v02` and
`oracle_model` (e.g. `ringbuf.push_evict`) on every task. The two new SQL templates carry
`oracle_label = sqlite3_executed_literals_v02` (expected rows computed by executing the
reference queries on sqlite3 at mint time; the hidden harness executes the candidate query on
an in-memory sqlite3 copy of the same schema). `oracle_provenance` in the manifest records all
three label classes.

## 6. Validation evidence (all on the sealed manifest)

`soma-next/moonshot/succession_v02_validation.json` — `all_checks_pass: true`,
`manifest_sha256 = e3280d39…`, created 2026-12-21T04:10:35Z. Tools: `gcc` = Apple clang
21.0.0 on macOS arm64, rustc 1.96.0, Python sqlite3 3.54.1.

| check | result |
|---|---:|
| reference solution passes its own harness | **136 / 136** |
| shape-correct negative stub rejected | **136 / 136** |
| original buggy Rust starter rejected | 8 / 8 |
| coverage contrast: base reference passes coverage harness | 34 / 34 |
| base reference fails silent harness | 34 / 34 |
| silent reference fails base harness | 34 / 34 |
| invariant prompt differs / silent prompt differs | 34 / 34 each |
| coverage prompt byte-identical to base / coverage harness differs | 34 / 34 each |
| stale-classifiable silent rung | 34 (32 same symbol + 2 same schema) |
| real `soma_v2_engine.verify_c99_fenced`: C references accepted | 120 / 120 |
| real `verify_c99_fenced`: C stubs rejected | 120 / 120 |
| per-task ASan/UBSan (`-std=c99 -O1 -fsanitize=address,undefined`) reference sweep | 120 / 120 |
| independent Python oracle battery: new-family tasks pass | 40 / 40 |
| battery rejects shape-correct stub for those tasks | 40 / 40 |
| oracle battery case blocks / expected-value checks | 1,244 blocks (24 randomised cases + fixed boundaries per template) |
| exact prompt matches in corpus (744 files, 14,752 literals + v0/v0.1 prompts) | 0 |
| max token-set Jaccard vs corpus | 0.9661 (`SX2-28/base`) |

**Oracle battery (new in v0.2).** For each of the 10 new templates, all four rungs (40 tasks)
the Python simulator (the same kind of model used to author the literals, but a separate code
path from the C reference) generated a deterministic random + boundary battery, emitted as a
fresh C harness, compiled with the reference and run. Expectations were produced only by the
Python model — never by running the C reference. The per-task results are in
`validation.oracle_battery.per_task[tid]` (`battery_blocks`, `passes`,
`stub_rejected_by_battery`, `oracle_model`, `semantics`); the per-template seed label is
`soma-succession-v02-oracle-battery-v1:`. The battery is a validation-time check only; it does
**not** replace the task's hidden harness or prompt.

**Extra per-task test.** Every C99 task's reference was additionally compiled with its own
harness under ASan/UBSan at `-O1` and run; per-task results are
`validation.per_task[tid]["sanitizer_passes"]`.

**Repin smoke.** A copy of the v0.1 evaluator in `/tmp`, patched only by the script in §8, had
its `_validate_manifest` called on `succession_v02_tasks.json` and returned **0 problems**
(34 issues / 136 tasks; kinds 120 / 8 / 8). The v0.1 evaluator itself and all v0.1 files are
byte-identical to before this task (e.g. v0.1 manifest sha `997c66b6…`, generator sha
`9be6c020…`, validation sha `4a674ed5…`).

## 7. Honest gaps and limits

1. **Independent oracle coverage is partial.** The Python oracle + boundary battery covers the
   two NEW families (`ringbuf_c99`, `rle_hist_c99`, 10 templates, 40 tasks). The six
   re-minted v0.1 families (math, matrix, graph, color, sql, bug_rust) have no new independent
   oracle audit in v0.2; they rest on their v0.1 literal checks plus the v0.2 compiler, stub,
   contrast, `verify_c99_fenced` and ASan/UBSan checks. (SQL expected rows are executed on
   sqlite3 at mint time, but the reference query is the author's own.)
2. **Same-author oracle.** Python models and C references were written by the same author;
   agreement is necessary, not sufficient. No third-party or formal oracle was used.
3. **Prompt freshness is partly reuse.** 22 of 34 templates are the v0.1 C/Rust templates
   re-instantiated with new salted symbols (0 exact matches; max Jaccard 0.9661). Only the 10
   ringbuf/rle templates and 2 SQL templates are new prompts/schemas. If strict wording
   novelty is required, treat the re-minted 24 as twins, not new templates.
4. **Residual coverage is 8/9 buckets by itself.** `bit_c99` (anchors 175, 176) is covered by v0,
   not re-minted here. There is no random sample of solved (non-residual) skill families.
5. **One pocket.** All 136 tasks are `sealed_v02`; there is no dev pocket / two-pocket split.
6. **One platform.** Apple clang 21 on macOS arm64, rustc 1.96.0, Python sqlite3 3.54.1 only.
7. **No evaluation.** `evaluation.status = UNRUN`, `model_runs = 0`; no FreshScore exists for
   this manifest and no model/GPU/Colab was touched.
8. **No target outcome or selection.** Template list/seed were fixed before any evaluation;
   there is no outcome to select on. `exposure_ledger` is `[]` on all 34 issues.

## 8. Repin the evaluator and run on L4 (separate adaptation task)

`experiment_succession_v01_eval.py` is untouched. A repinned copy is a separate task; the
following recipe was tested only on a `/tmp` copy (its `_validate_manifest` returned 0 problems
on this manifest and `python3 -m py_compile` passed). Put the new evaluator beside the manifest
(e.g. `soma-next/moonshot/experiment_succession_v02_eval.py` for a CPU dry run).

```bash
cd /Users/xmacbookm5/Projects/soma/soma-next/moonshot
cp experiment_succession_v01_eval.py experiment_succession_v02_eval.py

# Save the repin script below as /tmp/succession_v02_repin_eval.py, then:
python3 /tmp/succession_v02_repin_eval.py \
    experiment_succession_v01_eval.py experiment_succession_v02_eval.py
python3 -m py_compile experiment_succession_v02_eval.py
```

```python
# /tmp/succession_v02_repin_eval.py  (reads v01 eval; writes a NEW v02 eval; edits no v01 file)
from pathlib import Path
import re, sys
s = Path(sys.argv[1]).read_text()

def set_assign(s, name, lit):
    pat = re.compile(r'^' + re.escape(name) + r' = [^\n]*\n(?:[ \t]+[^\n]*\n)*', re.M)
    assert pat.search(s), name
    return pat.sub(lambda m: name + ' = ' + lit + '\n', s, count=1)

vals = {
 'EVALUATOR_VERSION': '"succession-v02-eval/1.0.0"',
 'SCHEMA': '"soma.succession.v02.eval/1"',
 'PREREG_SCHEMA': '"soma.succession.v02.preregistration/1"',
 'EXPERIMENT': '"succession-v02-eval"',
 'TASKS_FILENAME': '"succession_v02_tasks.json"',
 'SEED_REVEAL_FILENAME': '"succession_v02_seed.reveal.json"',
 'COMMITMENT_FILENAME': '"succession_v02_commitment.json"',
 'MINT_FILENAME': '"experiment_succession_v02_mint.py"',
 'RESULTS_FILENAME': '"succession_v02_results.json"',
 'EXPECTED_MANIFEST_FILE_SHA256': '"f671d389b38738035e7b1208a7de7d50edced860edeceed4c030b49845b1b393"',
 'EXPECTED_MANIFEST_CANONICAL_SHA256': '"e3280d398a92383fe0618bbeec42c04aa0a81ee23fcc7ebf5f840acdb536a267"',
 'EXPECTED_SEED_SHA256': '"138cadf4657b53488022c9a23e667efba28b07ea957faee1d5e93dc1a8c8db10"',
 'EXPECTED_GENERATOR_SHA256': '"1a70c7109ecf98c6f2e3bfbed969d03259cafccc5216795b4a93646da0ab7cd3"',
 'EXPECTED_SEED_REVEAL_FILE_SHA256': '"580dbabb947c39bb15f962e381d3ab5a8e2ac127c5082a77feec990329eadc1c"',
 'EXPECTED_N_TASKS': '136',
 'EXPECTED_N_ISSUES': '34',
 'EXPECTED_RUNG_COUNTS': '{"base": 34, "invariant": 34, "coverage": 34, "silent_change": 34}',
 'EXPECTED_FAMILY_TASK_COUNTS': '{"math_int_c99": 20, "matrix_c99": 20, "graph_bfs_c99": 20, "color_pixel_c99": 20, "sql": 8, "bug_rust": 8, "ringbuf_c99": 20, "rle_hist_c99": 20}',
 'EXPECTED_FAMILY_ISSUE_COUNTS': '{"math_int_c99": 5, "matrix_c99": 5, "graph_bfs_c99": 5, "color_pixel_c99": 5, "sql": 2, "bug_rust": 2, "ringbuf_c99": 5, "rle_hist_c99": 5}',
 'EXPECTED_KIND_TASK_COUNTS': '{"c99_fenced_harness": 120, "sqlite3_query_harness": 8, "rustc_test_harness": 8}',
 'EXPECTED_MAX_NEW_TOKENS_BY_FAMILY': '{"math_int_c99": 220, "matrix_c99": 220, "graph_bfs_c99": 220, "color_pixel_c99": 220, "sql": 160, "bug_rust": 128, "ringbuf_c99": 220, "rle_hist_c99": 220}',
 'EXPECTED_SYSTEM_PROMPT_ID_BY_FAMILY': '{"math_int_c99": "MI_SYS", "matrix_c99": "MAT_SYS", "graph_bfs_c99": "GRAPH_SYS", "color_pixel_c99": "PIX_SYS", "sql": "SQL_SYS", "bug_rust": "RSI_RUST_SYS", "ringbuf_c99": "RING_SYS", "rle_hist_c99": "RLE_SYS"}',
 'EXPECTED_ISSUE_KIND_BY_FAMILY': '{"math_int_c99": "c99", "matrix_c99": "c99", "graph_bfs_c99": "c99", "color_pixel_c99": "c99", "sql": "sqlite", "bug_rust": "rust", "ringbuf_c99": "c99", "rle_hist_c99": "c99"}',
 'EXPECTED_STALE_CLASSIFIABLE': '34',
 'EXPECTED_SAME_SYMBOL_SILENT': '32',
 'EXPECTED_SAME_SCHEMA_SILENT': '2',
 'SEED_SCHEME': '"soma-succession-v02-seed-v1:"',
}
for k, v in vals.items():
    s = set_assign(s, k, v)

reps = [
 ('if "succession-v0.1" not in str(m.get("spec_version", "")):',
  'if "succession-v0.2" not in str(m.get("spec_version", "")):'),
 ('rules.get("pocket") != "sealed_v01"', 'rules.get("pocket") != "sealed_v02"'),
 ('rules.pocket != sealed_v01', 'rules.pocket != sealed_v02'),
 ('"v01-seed" not in str(sc.get("scheme", ""))', '"v02-seed" not in str(sc.get("scheme", ""))'),
 ('expected_issue_ids = [f"SX1-{i:02d}" for i in range(1, EXPECTED_N_ISSUES + 1)]',
  'expected_issue_ids = [f"SX2-{i:02d}" for i in range(1, EXPECTED_N_ISSUES + 1)]'),
 ('issue order/ids are not SX1-01..SX1-24', 'issue order/ids are not SX2-01..SX2-34'),
 ('i.get("pocket") != "sealed_v01"', 'i.get("pocket") != "sealed_v02"'),
 ('pocket != sealed_v01', 'pocket != sealed_v02'),
 ('"twins + 2 same-schema SQL twins = 24 applicable issues"',
  '"twins + 2 same-schema SQL twins = 34 applicable issues"'),
 ('"Each quantity is a separate mean over the 24 issues (n=24); never blended."',
  '"Each quantity is a separate mean over the 34 issues (n=34); never blended."'),
 ('"v0.1 is still small (24 issues x 4 rungs); Wilson intervals are wide and per-family counts are descriptive only (5 issues per C family; 2 for sql and bug_rust)."',
  '"v0.2 has 34 issues x 4 rungs; Wilson intervals are wide and per-family counts are descriptive only (5 issues per C family; 2 for sql and bug_rust)."'),
 ('applicable to all 24 stale_classifiable silent twins (22 same-symbol plus 2 same-schema SQL).',
  'applicable to all 34 stale_classifiable silent twins (32 same-symbol plus 2 same-schema SQL).'),
 ("\"Verifier dispatch follows task['verifier']['kind']: 80 c99_fenced_harness, 8 sqlite3_query_harness, 8 rustc_test_harness. No per-routed-arm verifier is used.\"",
  "\"Verifier dispatch follows task['verifier']['kind']: 120 c99_fenced_harness, 8 sqlite3_query_harness, 8 rustc_test_harness. No per-routed-arm verifier is used.\""),
]
for a, b in reps:
    assert a in s, a
    s = s.replace(a, b)
s = (s.replace('succession_v01', 'succession_v02')
      .replace('succession-v01', 'succession-v02')
      .replace('SUCC-V01', 'SUCC-V02'))
Path(sys.argv[2]).write_text(s)
print("repinned ->", sys.argv[2])
```

CPU dry run (no model, no torch):

```bash
cd /Users/xmacbookm5/Projects/soma/soma-next/moonshot
python3 experiment_succession_v02_eval.py \
  --tasks succession_v02_tasks.json \
  --out /tmp/succession_v02_dryrun_notwritten.json
```

Import-level dry run (same uv env as v0.1, no model loaded):

```bash
uv run --python 3.13 \
  --with numpy --with torch --with datasets --with scikit-learn --with transformers \
  python /Users/xmacbookm5/Projects/soma/soma-next/moonshot/experiment_succession_v02_eval.py \
  --tasks /Users/xmacbookm5/Projects/soma/soma-next/moonshot/succession_v02_tasks.json \
  --out /tmp/succession_v02_dryrun_notwritten.json --import-check
```

L4 GPU run — one pre-registered pass (requires the semantic-gate CPU steps first; the lead
should confirm the current hardened v4.12 protocol before launching). The flat directory
`/content/succession_v02` must hold the repinned evaluator, the unchanged
`experiment_wave338_soma_v412_corrected_benchmark.py`, `soma_v2_engine.py` (hardened d89 prefix),
`soma_v47_ternary_44skill.soma_cascade`, `teacher_carts/`, the same 88 transitive helper
modules as v0.1, and `succession_v02_tasks.json` + `succession_v02_seed.reveal.json` +
`succession_v02_commitment.json`:

```bash
cd /content/succession_v02
python experiment_succession_v02_eval.py \
  --tasks succession_v02_tasks.json \
  --out succession_v02_results.json \
  --recovery-dir /content/succession_v02_recovery \
  --staging-dir /content/succession_v02_staging \
  --policy v412 \
  --yes-run-gpu
```

(Add `--flat-dir /content/succession_v02` if the script is not in that directory.) There is no
auto-resume and the evaluator refuses to overwrite an existing `--out` /
`<stem>.preregistration.json`. Expected wall time from the v0.1 96-task 534.3 s: roughly
0.7–1.0 ks (12–17 min), ~0.5–0.8 CU at the 2.73 CU/h L4 rate. Pre-registered capability gate
(post-audit §3): oracle-clean FreshScore ≥24/30 (80%); <20/30 closes this direction; ≥28/30
means the set is too easy and should be retired as validation.

## 9. Reproduce this artifact locally (no model, no GPU)

```bash
cd /Users/xmacbookm5/Projects/soma/soma-next/moonshot
python3 -B experiment_succession_v02_mint.py verify     # 17/17 true (includes timestamps, hashes, UNRUN)
python3 -B experiment_succession_v02_mint.py validate   # ~2m25s; rewrites only the validation JSON
```

`verify` checks: seed↔commitment, manifest↔commitment, seed binding, n_tasks, ≥30 issues /
≥120 tasks, all rungs, UNRUN / model_runs 0, empty ledgers, `pocket=sealed_v02`, new + v0.1
families present, generator sha, validation↔manifest sha, oracle battery all pass, sanitizer
all pass, no exact prompt reuse, seed-commit time ≤ manifest-commit time.

`validate` needs local `gcc`/`cc`, `rustc` and Python's built-in sqlite3; it compiles/runs only
reference solutions, synthetic negative controls and oracle batteries. Use `-B` to avoid creating
`__pycache__` files. Do **not** re-run `commit` or `mint` on the sealed paths.

## 10. New files (complete list)

1. `docs/soma-journal/SUCCESSION_V02_DESIGN_2026-12-21.md` (this file)
2. `soma-next/moonshot/experiment_succession_v02_mint.py`
3. `soma-next/moonshot/succession_v02_tasks.json`
4. `soma-next/moonshot/succession_v02_commitment.json`
5. `soma-next/moonshot/succession_v02_validation.json`
6. `soma-next/moonshot/succession_v02_seed.reveal.json`

No existing file was modified (v0, v0.1 mint/eval, v0.1 manifests/validation/commitment, old
receipts and exposure ledgers were read only). No Colab/GPU work was done.
