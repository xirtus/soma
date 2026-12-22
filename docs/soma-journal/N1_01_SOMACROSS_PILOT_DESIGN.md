# N1-01 SomaCross pilot — design + review

**Date:** 2026-12-20 · **Status:** implementation/design only — **no GPU or Colab run was
performed**. The live matched-verifier benchmark run was not touched and no existing file was
modified.

**Script:** `soma-next/moonshot/experiment_n1_01_somacross_pilot.py`
**Inputs (unchanged):** `soma-next/moonshot/experiment_wave338_soma_v412_corrected_benchmark.py`,
`.soma/tier1/roster_v2.json`, `soma-next/moonshot/soma_v2_engine.py`, and (siblings of the
benchmark) `soma_v47_ternary_44skill.soma_cascade` + `teacher_carts/` (3 files).
The reconstructed v4.12 bundle is an **output** of `benchmark.prepare_cascade`, not an input.

## 0. One paragraph

After a verified Stage-1 failure, try all 44 arms on the 13 residual tasks. For every
(task × arm) cell: mount that arm's 1.5B DoRA state, run **one** greedy generation at the
task's benchmark `max_t`, run the existing benchmark verifier; no retries, no feedback, no
sampling, no Stage-2 / 3B call. This yields a 13 × 44 verified outcome matrix and the
pre-registered pilot gate: **≥2 / 13 residual tasks newly solved by a non-routed arm**.

## 1. Pre-registered gate (from NEXT_MOONSHOTS_LEAD card N1-01)

| Readout | Threshold |
|---|---:|
| Newly solved tasks (routed-arm greedy fails AND some arm ≠ standard routed arm passes, 1 greedy sample) | **≥ 2 / 13** |
| If exactly 1 new solve | information only, no promotion |
| If 0 new solves | KILL |
| Confirmation — **not run in this pilot** (frontier85) | wins−losses ≥ 3 **and** one-sided exact McNemar p ≤ 0.05 |
| Confirmation — canary35 | 0 confirmed regressions |

The pilot prints these numbers and does not promote anything beyond the pilot gate. A pilot
pass means "proceed to the paired frontier85 confirm", not KEEP.

## 2. What is replicated exactly

`eval_items` and `train_items` are rebuilt with the benchmark's own (imported) constants and
`verify`; the benchmark file is never edited. An offline AST comparison at build time showed the
pilot's `build_eval_items` / `build_train_items` expressions are **AST-identical** to
benchmark lines 298–389 after removing the `B.` namespace prefix (855 and 1011 AST nodes).
Runtime guards assert `len(eval_items)==448`, `len(train_items)==360`,
`list(benchmark.ARMS)==ARM_ORDER`, and that the eval labels follow the UNSEEN-block layout.

The 13 residual ids are exactly `roster_v2.sets.residual13` (order preserved):

| task_id | dataset arm | UNSEEN block | max_t |
|---:|---|---|---:|
| 7, 12 | bug | RSI_UNSEEN_16[7,12] | 128 |
| 47 | sql | SQL_UNSEEN_10[9] | 160 |
| 175, 176 | bit_c99 | BIT_UNSEEN_10[7,8] | 220 |
| 182 | ringbuf_c99 | RING_UNSEEN_10[4] | 220 |
| 242, 243 | matrix_c99 | MAT_UNSEEN_10[4,5] | 220 |
| 308, 309 | math_int_c99 | MI_UNSEEN_10[0,1] | 220 |
| 336 | graph_bfs_c99 | GRAPH_UNSEEN_10[8] | 420 |
| 399 | color_pixel_c99 | PIX_UNSEEN_10[1] | 220 |
| 425 | rle_hist_c99 | RLE_UNSEEN_10[7] | 220 |

Other benchmark details copied verbatim in behaviour:

* `HOST_1P5B = Qwen/Qwen2.5-Coder-1.5B-Instruct`; tokenizer left padding, pad=eos;
  `AutoModelForCausalLM.from_pretrained(..., dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})`
  with `dtype = bfloat16 if capability major ≥ 8 else float16`; `.eval()`;
  `quantize_spine_asym_4bit_inplace(m15, 64)`;
  `O1MaskWrapper(layer, sink=4, win=128, enabled=(i not in {0,4,8,12,16,20,24,n15-1}))`.
* The full TF-IDF + embedding ridge router (benchmark lines 391–427): char_wb(3,5) system,
  word(1,2) user, char_wb(3,5) user, mean-pooled host embedding, `F.normalize`, Ridge
  `lam=0.005`, `pred15 = (Xev_15 @ W15).argmax(1)`.
  **`standard_router_arm = ARMS[pred15[task_id]]` is recomputed.** `roster_v2.arm_map` is the
  *dataset/gold* arm (it equals `ARMS[eval_items[tid][0]]` for all 13), **not** a router
  prediction; the pilot records both and the agreement over all available arm_map entries (125 ids).
* Per-arm DoRA state (benchmark lines 437–447): `bw15` = quantized host attention weights at the
  18 cart keys, `rn15` row norms, then for each arm
  `apply_svd_guarded_hive(m15, bw15, [cart], orthogonal=True)` and
  `dora = rn15 * F.normalize(bw15 + alpha * (current − bw15), dim=1, eps=1e-8)` with
  `alpha = ALPHA_15_MAP.get(arm, 1.0)`. The pilot computes this per arm and immediately runs
  its 13 cells (same formula; saves storing 44 states).
* Verifier: benchmark `verify(arm, raw, target)` (C99 arms → `soma_v2_engine.verify_c99_fenced`;
  the older arms keep their own Rust/Python/SQLite/etc verifier). The pilot asserts
  `benchmark.verify_c99_fenced is soma_v2_engine.verify_c99_fenced` and records the engine
  `sha256`. It refuses to run unless the sha256 starts with **`d89ac6e6`** (configurable with
  `--expected-engine-sha-prefix ''` to override deliberately). The T1-03 errata are live because
  the benchmark module is imported (checked: `BIT_UNSEEN_10[8]` contains `0x97u`, not `0x95u`).

**Cartridge state = the exact benchmark Stage-1 state (lead review fix).** The pilot calls the
benchmark's own `prepare_cascade(output_dir, fresh_staging_dir)` exactly as benchmark `main`
does in `--recovery-dir` mode. It verifies the v4.7 cascade (`99efe3bc…`) and the three
`teacher_carts/` files, restores the 44 fp16 1.5B source carts into the staging `p15_map`
(unpack v4.7 tcart → `pack_soma_cart`), and writes the reconstructed v4.12 bundle. It then
builds `carts15` with the **identical expressions** as benchmark lines 429–436:

  `fp16 arm` → `load_soma_cart(p, device)[0]`;
  `ternary arm` → `pack_ternary_bytes(load_soma_cart(p, device)[0], tau=0.9)[1]`,
  **`simd_swar_c99` (only) at `tau=0.55`**.

That is the benchmark's Stage-1 cart state, not the bundle's tau=0.55 `.tcart` bytes. A per-arm
load failure is recorded and its 13 cells get a `cart_load_error` row instead of aborting the
run. The 3B members are never read. The reproduced bundle sha256 (informational; gzip mtime can
change the container hash) and manifest sha256 (expected `13f39844…755759c`) are recorded.

## 3. Protocol, output, progress

* Loop order: arm (44, `ARMS` order) → residual task (13, roster order). 572 single-prompt
  greedy generations, `max_new_tokens = eval_items[tid][4]`, `do_sample=False`, no feedback.
  13 × 44 = 572 `verify` calls. No retries/samples/3B.
* Seeding: benchmark's Stage-1 greedy path uses no sampling; the pilot sets
  `random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)` with
  `--seed 0` (recorded). Deterministic greedy.
* Row as it goes: `arm 03/44 ... | task 175 max_t=220 | pass=0 | nonrouted=1 | 1.2s | err…`.
* Output JSON (also rewritten after each arm as a partial checkpoint) contains:
  `matrix` (572 rows: `task_id, arm, standard_router_arm, routed_arm_pass, arm_pass,
  gen_sha256, verify_error, max_t, prompt_sha256, target_sha256, system_sha256,
  prompt_source, target_source, gold_arm_from_roster_arm_map, is_standard_router_arm,
  row_status, elapsed_s, newly_solved_by_this_arm`), `per_task` (passing arms, non-routed passing arms, newly_solved),
  `per_arm` (n_pass, newly-solved count), `gates` (threshold numbers + verdict),
  `provenance` (benchmark/roster/engine/v47/teachers/recovery bundle sha256, manifest sha,
  alpha map, fingerprints), `errors` / `unresolved`, `checks`, `router`.
  `routed_arm_pass` means the standard router arm's single greedy pass **in this pilot** (not the
  benchmark's Bo4 outcome). `verify_error` is capped at 2000 chars (flag `verify_error_truncated`).
* Guard: no `--yes-run-gpu` → **DRY RUN** (stdlib+manifest checks; attempts benchmark import to
  validate items if torch/sklearn exist; exits 0 without loading a model). With it, the script
  requires `torch.cuda.is_available()` and the engine sha prefix before any model load.
  `--help` documents `--recovery-dir/--roster/--benchmark/--engine/--out/--seed`.

## 4. Proposed Colab L4 command line

Put the pilot **and every sibling module it needs flat in one directory** (the benchmark imports
~60 modules; `soma_v2_engine.py` is in that same `soma-next/moonshot` directory) — e.g. copy the
contents of `soma-next/moonshot/` into `/content/`. This must include `soma_v47_ternary_44skill.soma_cascade`
(sha256 `99efe3bc…`) and its `teacher_carts/` directory (3 files) next to the benchmark, because
`prepare_cascade` reads them there. Add the roster. No reconstructed bundle needs to be uploaded.

```bash
# dry-run preflight (no GPU work)
python -u /content/experiment_n1_01_somacross_pilot.py \
  --roster /content/roster_v2.json

# actual L4 run (~0.4 CU; 572 greedy calls + one prepare_cascade restore/pack)
python -u /content/experiment_n1_01_somacross_pilot.py \
  --roster /content/roster_v2.json \
  --recovery-dir /content/n1_01_recovery \
  --out /content/n1_01_somacross_results.json \
  --yes-run-gpu
```

If the repo tree is synced instead, run from `/content/soma`:
`python -u soma-next/moonshot/experiment_n1_01_somacross_pilot.py --recovery-dir /content/n1_01_recovery --out /content/n1_01_somacross_results.json --yes-run-gpu`
(defaults resolve the v47 bundle + teacher_carts next to the benchmark, the roster under
`.soma/tier1/`, and the engine next to the script). `--recovery-dir` is optional (a fresh temp dir
is used and removed). `ensure_rustc()` is called exactly as the benchmark does (needed for residual
tasks 7 and 12). Estimated: ~9–12 min for 572 calls at the benchmark's ~0.96 s/Stage-1 generation,
+ router/DoRA + `prepare_cascade` restore/pack; the card's L4 envelope is 0.41 CU / ~9 min.

## 5. Review — risks, limitations, and why they are handled

1. **Exact benchmark cart state (lead review fix).** The first draft loaded the reconstructed
   bundle's tau=0.55 `.tcart` members directly; that would have mixed two different cart states
   and was rejected. The script now calls `benchmark.prepare_cascade(...)` (fresh staging dir) and
   rebuilds `carts15` with benchmark lines 429–436 (`tau=0.9`, except simd_swar_c99 0.55), so the
   routed-arm greedy pass/fail step is comparable to the benchmark's Stage-1 greedy step.
   Runtime logs check the prepared manifest (`13f39844…`), `fp16_arms` equality, and the
   generated bundle sha. If `routed_arm_pass` is still >0 for any residual task, the pilot flags
   that as a gate issue (do not silently treat it as "newly solved").
2. **`arm_map` is not the router.** The roster's `arm_map` exactly equals the dataset arm
   (`ARMS[eval_items[tid][0]]`) for all 125 mapped ids. It is recorded as
   `gold_arm_from_roster_arm_map`; `standard_router_arm` is always the recomputed `pred15`.
   Expect disagreement; the pilot logs the agreement count over all available arm_map entries (125 ids).
3. **Eval-item equality was checked statically, not by execution.** On this local CPU box
   torch/sklearn/transformers are absent, so the import check stops at `ModuleNotFoundError:
   torch` (see preflight log). Mitigations: exact AST equality of both item builders against the
   benchmark, runtime length/label/order assertions, a 448-item and residual13 fingerprint in
   the JSON, and `B.verify`/`ALPHA_15_MAP` taken directly from the imported benchmark. If the
   GPU dry run prints a validation problem, stop and do not pass `--yes-run-gpu`.
4. **Alpha map coverage.** `ALPHA_15_MAP` has 26 keys; **18 arms are absent and deliberately
   use the benchmark's `.get(arm, 1.0)` default**: bug, rs_alg, py_alg, sql, json, math, regex,
   bash, c99, awk, proto, graph_dp, num_c, sed, dsc, repo_edit, bit_c99, ringbuf_c99. The actual
   per-arm alpha values used are recorded in `provenance.alpha_values`.
5. **Batching difference.** The benchmark batches tasks per arm and uses
   `max_t = max(eval_items[i][4] for i in arm batch)`. The card asks for one greedy generation
   at *the task's* `max_t`; the pilot uses batch=1 and the task's own `max_t`. Greedy decode is
   deterministic and padding-independent in expectation, but not guaranteed bit-equal to
   batched kernels. This is a deliberate deviation and is recorded.
6. **No retries/no feedback/no 3B.** A routed-arm "fail" here is the one greedy sample; the
   benchmark's Stage-1 Bo4 feedback branch (3 sampled retries) is not reproduced. The pilot
   reports 572 verifies and sets `stage2_3b_calls = 0` by construction.
7. **Cost/robustness.** Per-arm DORA is computed on the fly (not 44 stored); a load/DoRA/
   generation exception is caught per arm/cell and written to `errors`/`unresolved`; the result
   is checkpointed after each arm. The v4.7 bundle, teacher-cart and engine sha gates fail closed
   before the model is loaded. If the live matched-verifier run is still using the old engine
   `7b1d…`, this pilot intentionally refuses (expected `d89ac6e6…`).

## 6. Files not modified / not run

`experiment_wave338_soma_v412_corrected_benchmark.py`, `soma_v2_engine.py`, the roster, the v4.7
bundle, teacher_carts and all prior results were read only. No Colab/GPU was used; no generation
was executed. The only new files are the pilot script, this note, and an optional local preflight
log.
