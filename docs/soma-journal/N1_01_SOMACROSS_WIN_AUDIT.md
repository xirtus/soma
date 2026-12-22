# N1-01 SomaCross win audit — verifier-provenance check of the 10 passing cells

**Status:** script authored, **dry-run + syntax check only on CPU; no GPU run performed here.**
No existing file was modified; the live confirmation run and Colab were not touched.

- Script: [experiment_n1_01_somacross_win_audit.py](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/experiment_n1_01_somacross_win_audit.py)
- Readable prompt/target side file (static, pre-GPU): [N1_01_SOMACROSS_WIN_AUDIT_TARGETS.md](/Users/xmacbookm5/Projects/soma/docs/soma-journal/N1_01_SOMACROSS_WIN_AUDIT_TARGETS.md)
- Evidence read only: [n1_01_somacross_results.json](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/n1_01_somacross_results.json)
  (sha256 `fc487799a731fe09d0307c155ad9f948bc33a8782e0716c414966f206a0bbf8b`),
  [experiment_n1_01_somacross_pilot.py](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/experiment_n1_01_somacross_pilot.py)
  (sha256 `9adc49b31c372e68a22296843cd342dc62a585c16f7bf5f1ee9a47bc26e111b6`).

## 1. The problem

The pilot called `B.verify(alt_arm, raw, target)`. The benchmark's `verify` dispatches on **arm
name** (benchmark:115–118), not on the task's dataset arm. The pilot saved only
`gen_sha256`/`gen_chars` (no raw text), so after the fact the passing cells could not be
re-audited from the JSON alone. The audit re-runs the 10 `arm_pass=True` cells (9 newly-solved
cells plus the routed 336/graph_bfs_c99 pass — the pilot matrix has exactly these 10) and sends
each reproduced raw output through **both**:

```
alt:     B.verify(arm, raw, target)                        # the pilot's call
dataset: B.verify(B.ARMS[eval_items[tid][0]], raw, target)  # task's original arm verifier
```

The dataset arm is re-derived at runtime from `eval_items[tid][0]` / `B.ARMS` (checked against
the pilot's recorded dataset arm and `max_t`); it is not inferred from the router.

## 2. Static finding: 4 of 10 passing cells are cross-family

Verifier families were re-derived **without torch** by following the literal `verify` dispatch
chain in the benchmark source (26 files, each file's sha recorded; the dry run asserts the
terminal names match the known map).

| task | alt arm | dataset arm | alt verifier | dataset verifier | cross-family |
|---|---|---|---|---|---|
| 176 | `proto` | `bit_c99` | `run_c_test` | `run_c_test` | no |
| 176 | `dsc` | `bit_c99` | `run_c_test` | `run_c_test` | no |
| 176 | `simd_swar_c99` | `bit_c99` | `verify_c99_fenced` | `run_c_test` | **YES** |
| 176 | `parse_lex_c99` | `bit_c99` | `verify_c99_fenced` | `run_c_test` | **YES** |
| 243 | `bit_c99` | `matrix_c99` | `run_c_test` | `verify_c99_fenced` | **YES** |
| 308 | `vec_c99` | `math_int_c99` | `run_vec_c_test` | `verify_c99_fenced` | **YES** |
| 308 | `crypto_c99` | `math_int_c99` | `verify_c99_fenced` | `verify_c99_fenced` | no |
| 308 | `endian_pack_c99` | `math_int_c99` | `verify_c99_fenced` | `verify_c99_fenced` | no |
| 308 | `pid_ctrl_c99` | `math_int_c99` | `verify_c99_fenced` | `verify_c99_fenced` | no |
| 336 | `graph_bfs_c99` | `graph_bfs_c99` | `verify_c99_fenced` | `verify_c99_fenced` | no |

Families differ in strictness, not in the target: `run_c_test` rejects a ``` fence and accepts on
exit code 0 only; `run_vec_c_test` strips `#include` lines and accepts on exit code 0 only;
`verify_c99_fenced` extracts a fenced block, bans exit/abort/constructor/asm/preprocessor
escapes, renames both `main`s, hoists includes and requires a random accept nonce after the
harness main returns 0. `proto`/`dsc` and `bit_c99` all reach the same legacy `run_c_test`.
The 6 same-family cells are mechanically the same verifier call on the same arguments. The 4
cross-family cells above are the real audit question. (Also note 176 `proto` and `dsc` have the
same pilot gen_sha256 `f14665cd…`, i.e. one solution, not two — the pilot already counts tasks.)

## 3. What the script does

For each of the 10 cells, one deterministic greedy generation, reusing the pilot's own helpers:

- **Cart state/tau**: `benchmark.prepare_cascade(output_dir, fresh temp staging_dir)` →
  `pilot.load_recovery_carts(B, p15_map, fp16_arms_prep, device)` (fp16 arms direct; ternary
  `pack_ternary_bytes(..., tau=0.9)` except `simd_swar_c99` tau 0.55). No 3B member is read.
- **Weights**: same `B.ALPHA_15_MAP` scale, `B.apply_svd_guarded_hive(m15, bw15, [arm_cart],
  orthogonal=True)` and the pilot's own DoRA row-norm formula; weights copied exactly as pilot.
- **Model**: Qwen/Qwen2.5-Coder-1.5B-Instruct, same dtype rule, `quantize_spine_asym_4bit_inplace(m15, 64)`,
  same `O1MaskWrapper` layers. No router fit (not needed; dataset arm is known).
- **Generation**: `tok([ev_txt[tid]], return_tensors="pt", padding=True)`, chat template with
  `add_generation_prompt=True`, `max_new_tokens=eval_items[tid][4]`, `do_sample=False`,
  `pad_token_id=tok.eos_token_id`, batch=1, `tok.decode(out[0][in_len:], skip_special_tokens=True)`.
- **Seed semantics**: same as pilot — `random.seed(0)`, `torch.manual_seed(0)`,
  `torch.cuda.manual_seed_all(0)` once before the model build; no per-cell reseed. (Greedy.)
- **Raw saved**: full `raw_text` in the results JSON, clipped at `--max-raw-chars` (default
  24 000); full `gen_sha256`/`gen_chars` always recorded. Side file also shows the raw.
- **Reproducibility assertion**: `sha256(raw)` (and `len(raw)`) compared with the pilot row's
  `gen_sha256`/`gen_chars`. Mismatch is recorded as `REPRODUCIBILITY_FAIL`; the script exits 3.
- **Both verdicts**: alt-arm and dataset-arm `B.verify(...)` rerun on the same `raw` + target;
  `verdicts_agree = (alt_ok == ds_ok)`. Outcome labels: `BOTH_VERIFIERS_PASS`,
  `ALT_PASS_DATASET_FAIL` (verifier-provenance artifact), `ALT_FAIL_DATASET_PASS`,
  `BOTH_VERIFIERS_FAIL`, `REPRODUCIBILITY_FAIL`.
- **Side file**: exact system + user prompt, exact target/harness string (with T1-03
  `0x95u→0x97u` errata applied for task 176), verifier families, and (after the GPU run)
  reproduced raw and both verdicts. Static hashes were checked against the pilot: for tasks
  176 (BIT_UNSEEN_10[8]), 243 (MAT_UNSEEN_10[5]), 308 (MI_UNSEEN_10[0]) and 336
  (GRAPH_UNSEEN_10[8]) the system/user/target hashes all match the pilot's recorded values.

No 3B, no Stage-2, no full benchmark, no retries/feedback. 10 generation calls total
(sum of `max_t` = 2 400 new tokens max). Same-family verdicts are identical by construction;
cross-family agreement can only be established empirically **on the reproduced raw**.

## 4. Exact commands

**CPU dry run** (completed here; this is the default when `--yes-run-gpu` is absent):

```bash
cd /Users/xmacbookm5/Projects/soma
python3 -B soma-next/moonshot/experiment_n1_01_somacross_win_audit.py \
  --pilot-results soma-next/moonshot/n1_01_somacross_results.json \
  --benchmark soma-next/moonshot/experiment_wave338_soma_v412_corrected_benchmark.py \
  --engine soma-next/moonshot/soma_v2_engine.py \
  --roster .soma/tier1/roster_v2.json
```

Add `--dry-run-write-side-file --side-out docs/soma-journal/N1_01_SOMACROSS_WIN_AUDIT_TARGETS.md`
to write the static prompt/target side file without GPU (this was done). The dry run prints the
cell table, the dispatch chain check, the static prompt/target hash checks and all input-hash
comparisons; it never imports torch, never imports the benchmark, and never writes the results
JSON. Its exit code is 0 if the input checks pass.

**GPU audit** (on the CUDA host, with the same file layout as the pilot: the benchmark needs its
`soma_v47_ternary_44skill.soma_cascade` and `teacher_carts/` beside it; `roster_v2.json` beside
the scripts). Explicit, new output paths (do not reuse pilot/confirm result paths):

```bash
cd /tmp/soma-n101-yz79p7z9
python3 -u experiment_n1_01_somacross_win_audit.py \
  --pilot-results n1_01_somacross_results.json \
  --pilot-script experiment_n1_01_somacross_pilot.py \
  --benchmark experiment_wave338_soma_v412_corrected_benchmark.py \
  --engine soma_v2_engine.py \
  --roster roster_v2.json \
  --recovery-dir /tmp/soma-n101-yz79p7z9/recovery_win_audit \
  --out /content/n1_01_somacross_win_audit_results.json \
  --side-out /content/n1_01_somacross_win_audit_prompts.md \
  --yes-run-gpu
```

The script requires CUDA and the d89ac6e6 engine prefix; it refuses to run without them.
It refuses to write `--out`/`--side-out` over the pilot results. Output JSON is
`soma.n1_01.somacross-win-audit/1` with per-cell raw text, hashes, both verdicts/errors,
agreement flags, outcome, family map and summary; the side markdown is rewritten with raw and
verdicts.

**Expected runtime (same L4 as the pilot):** ~10 generation calls, roughly 1.5–3 minutes
including model load + `prepare_cascade`. Basis: pilot `elapsed_s=3139.3`, `loop_s=3111.3` for
572 generations (pre-loop ≈28 s) and the 10 passing rows' own `elapsed_s` sum to 72.1 s
(generation + verification). The audit adds one extra verifier call per cell and one model
load. No long benchmark loop. (Budget expectation: ~10–20 generations; it is exactly 10.)

## 5. What this can and cannot show about verifier equivalence

- **It can** tell, for each reproduced cell, whether `B.verify(alt_arm, raw, target)` and
  `B.verify(dataset_arm, raw, target)` agree on *that exact raw* — i.e. whether the pilot's
  accepted pass is also accepted by the task's own dataset-arm verifier. A cell with
  `alt=True, dataset=False` is a verifier-provenance artifact and must not be counted.
  This is the only way to re-check the pilot wins, because the pilot kept no raw text.
- **It cannot** prove the two verifier families are equivalent in general. Agreement on one
  raw is just agreement on that raw. For the 6 same-family cells the two calls reach the same
  terminal function with the same `raw` and `target` (identical by construction); for the 4
  cross-family cells the result is empirical evidence about those particular outputs only.
  `run_c_test` / `run_vec_c_test` and `verify_c99_fenced` genuinely differ (fence handling,
  banned constructs, nonce, includes, main renaming), so a general equivalence claim would be
  false or would require a much larger differential audit (not this script).
- **If `gen_sha256` does not match**, the regenerated raw is not the pilot output: report
  reproducibility failure and draw no conclusion about the pilot's verdict from that raw.
  Greedy decoding is deterministic in expectation given identical bytes/dtype/batch=1, but
  bit-identical re-execution across driver/kernel versions is an assertion this run tests,
  not a guarantee.

## 6. Dry-run evidence (this session, no GPU / no torch)

- `compile()`/`ast.parse()` syntax check OK (script 1 376 lines; `python3 -B`; no pycache).
- Dry run exit 0 in ~1.3 s. It confirmed: pilot schema complete, 572 rows, **10 arm_pass rows,
  9 newly-solved, 1 routed (336)**; benchmark/engine/roster/v47 sha256s all equal the pilot's
  recorded provenance; v47 1.5B members 44/44 sha and 44/44 size verified; 3/3 teacher carts
  match; roster residual13 contains all four tasks; `verify` dispatch resolved (26 files) and
  matched the known family map; 4 cross-family cells; static system/user/target hash checks
  all True for tasks 176/243/308/336 (T1-03 errata applied to 176).
- `--yes-run-gpu` correctly refused on this CPU host (`torch` not installed); nothing ran.
- **No GPU audit result exists yet.** The side file is the static exposure; run the GPU command
  above to fill the raw/verdict columns. In particular the pilot's accepted wins are still
  uncertified by the dataset-arm verifier until that run happens.
