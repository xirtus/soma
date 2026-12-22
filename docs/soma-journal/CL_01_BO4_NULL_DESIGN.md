# CL-01 — BO4_NULL_01: repeatability / decision-noise audit (pre-registration)

**Date:** 2026-12-20 (pre-registered before any CL-01 outcome was seen)  
**Status:** **pre-registered; NOT RUN** (no GPU, no model download, no inference performed while writing this).  
**Queue ticket:** `docs/soma-journal/COLAB_QUEUE_SKILL_GRAPH_NEXT.md` lines 30–55 (CL-01,
"do first").  
**Script:** `soma-next/moonshot/experiment_cl_01_bo4_null_01.py`  
**Default output JSON:** `/tmp/cl_01_bo4_null_01_results.json`

## 1. Question

How much of a reported BO4 gain/loss on a 10-task panel is just a fresh-seed
lottery under the *same* frozen weights?

This matters because the skill-graph probe observed the same frozen DSU host at
5/10 BO4 before witness harvesting and 8/10 BO4 afterwards, with no weight
change and an unchanged greedy 4/10. A two-task single-run swing may therefore
be measurement noise. The gate below was fixed in the queue before this audit.

## 2. The frozen host: exact state, provenance, local availability

### Exact state

The host is the **bare** `Qwen/Qwen2.5-Coder-1.5B-Instruct`, built in-script
exactly as in `experiment_wave300_super_cart_32skill.py` lines 137–147 (the
same recipe in `skill_graph_probe_v0.py` lines 191–201 and
`skill_graph_tuition_pilot.py` lines 66–75):

1. `AutoTokenizer.from_pretrained("Qwen/Qwen2.5-Coder-1.5B-Instruct")`.
2. `AutoModelForCausalLM.from_pretrained(HOST, dtype=dtype, low_cpu_mem_usage=True,
   device_map={"": 0})`, with
   `dtype = bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else float16`.
   `host.eval()`, all `requires_grad_(False)`.
3. `quantize_spine_asym_4bit_inplace(host, 64)` — the repo's "Q4_1" recipe:
   `quantize_asym_q4_g64` (16-level affine, group size 64, shrink search over
   {1.0, 0.96, 0.92}) applied in place to every 2-D parameter whose second dim
   is divisible by 64 and whose name contains neither `embed` nor `lm_head`.
4. `O1MaskWrapper(layer, sink=4, win=128, enabled=(i not in full))` for every
   layer `i`, where `full = {0, 4, 8, 12, 16, 20, 24, n_layers - 1}`.

**No cartridge, LoRA/adapter, merged super-cartridge, or trained checkpoint is
mounted for CL-01.** W300's own headline run merged 32 skill cartridges into a
super-cartridge, but CL-01's ticket says to reuse the *frozen host* plus the
*eval path*; the alarm being audited was measured on the bare host
(`skill_graph_tuition_pilot.py` baseline / zero-shot-before-training). Loading
a cartridge here would change the question and is not done.

The script itself performs all model loading. It only imports existing repo
task constants/helpers:

- `DSU_SYS`, `DSU_UNSEEN_10` from `experiment_wave275_dsu_graph_c99_rsi.py`
- `QS_SYS`, `QS_UNSEEN_10` from `experiment_wave269_queue_stack_c99_rsi.py`
- `O1MaskWrapper`, `quantize_spine_asym_4bit_inplace` from
  `experiment_p7_1_rustc_cartridge_export.py`

### Local availability (checked, not assumed)

- **Host weights are not cached locally.** `--state-check` reports
  `host_model_local_cache_found: false` (checked
  `~/.cache/huggingface/hub/models--Qwen--Qwen2.5-Coder-1.5B-Instruct`; the
  cache directory does not exist). The local Python 3.15.2 has neither
  `torch` nor `transformers`, so no local GPU run was attempted. On Colab the
  script must download the model from the Hub (no revision was pinned by W300;
  the script records `config._commit_hash` and tokenizer commit hash after
  loading). The script also requires a `gcc`/`cc` on `PATH` for the verifier.
- **No bundle is needed** for CL-01. The local
  `soma_v47_ternary_44skill.soma_cascade` exists (5.5 MB, contains
  `1p5b_dsu_graph_c99.soma_cart` and `1p5b_queue_stack_c99.tcart`) and is
  explicitly **not** mounted.
- Task-source files and both verifier files are present (see preflight JSON).

### Why the W300-time verifier, not today's hardened verifier

The code path for these two arms in W300 is
`verify_44(arm, raw, target) -> verify_c99_fenced(raw, target)`. The engine's
verifier has since been hardened (T1-03 and D12-11: nonce, forbidden
constructor/exit/asm/preprocessor rules, separate TUs). The pre-T1-03 snapshot
`soma_v2_engine.py.pre_t1_03` (sha256 `2e6ead6b…404f7`) is byte-identical to
the verifier in force when W300 and the tuition pilot ran; today's
`soma_v2_engine.py` is sha256 `d89ac6e6…9bba5`.

**Primary scoring is pre-registered as the W300-time snapshot**, so that this
noise audit changes the seed only and does not silently confound noise with
four later verifier-hardening rounds. The selected verifier path and sha256 are
recorded in the output JSON. A separate sensitivity run with
`--verifier current` is allowed (`--out` must be changed) and must be reported
as a different scoring rule, not pooled with the primary. The default
`--verifier w300` fails loudly if the snapshot is missing; it never silently
substitutes the current verifier.

### Eval path (W300, inline; not `eval_tasks_batched`)

The script reimplements `experiment_wave300_super_cart_32skill.py:69–125`
(`eval_arm_tasks`) per seed, returning the per-task arrays in addition to the
totals:

1. Order: **`DSU_UNSEEN_10` first, then `queue_stack_c99 UNSEEN_10`**.
2. For each panel: format all 10 prompts with `apply_chat_template` from the
   panel's system prompt and user prompt; tokenizer `padding_side="left"`;
   `pad_token_id = eos_token_id` if absent.
3. Greedy batch: `model.generate(..., max_new_tokens=220, do_sample=False,
   pad_token_id=eos_token_id)`. Decode `skip_special_tokens=True`, verify with
   the pinned `verify_c99_fenced(raw, harness)`.
4. Bo4: take only the greedy-failed tasks, generate **3** samples with
   `do_sample=True, temperature=0.72, top_p=0.92, num_return_sequences=3`
   (`max_new_tokens=220`), verify samples in `out_s[j*3+k]` order, stop at the
   first pass. Bo4 passes a task if greedy passed **or** any of the 3 samples
   passed. Greedy-only passes are not resampled.
5. No early stop: all 20 seeds × both panels are always run.

`soma_v2_engine.eval_tasks_batched` is **not** used: in both the snapshot and
the current engine it uses `temperature=0.55`, while the queue explicitly
specifies W300's `temperature=0.72`. **Known ticket ambiguity:** the original
5→8 BO4 alarm was produced by `skill_graph_tuition_pilot.py` through
`eval_tasks_batched` at 0.55, not through W300's 0.72 inline path. This
pre-registration follows the ticket's explicit W300/0.72 instruction. A
separate 0.55 run would be needed to replicate the alarm's original
temperature path exactly; that is outside this audit.

## 3. Seeds, recording, and statistics (pre-registered)

### Seeds

20 fresh integer seeds, generated once with
`random.Random(20261220).sample(range(1, 2**31 - 1), 20)` and hardcoded:

```
1304797486, 192787458, 1149745061, 2049454160, 204016648,
622763151, 2146365482, 830877061, 1195197034, 631001812,
486207006, 1210339744, 759582540, 1300243243, 1916453168,
33370286, 1294980868, 350533080, 1164433271, 51911614
```

They are distinct and do not include the earlier probe seed 20261218. For
seed `s`, the script sets `torch.manual_seed(s)` and
`torch.cuda.manual_seed_all(s)` at the start of that repeat, then executes
DSU → queue_stack (both include their own greedy step). Greedy is run in every
seed and checked for constancy; the per-seed Bo4 totals therefore come from 20
independent seeded repeats of the exact eval path.

### Recorded per seed

`records[i]` stores the seed, per-panel `greedy` (10 booleans), `greedy_total`,
`bo4` (10 booleans), `bo4_total`, `bo4_pass_at` (0 = greedy pass, 1–3 = first
passing sample, `null` = failure), `samples_tried_per_task`, pooled Bo4 total,
and elapsed seconds. The JSON also stores task-source sha256 hashes, verifier
sha256, host commit hashes, GPU/dtype/library versions, and elapsed time.

### Pre-registered summaries (per 10-task panel; n = 20 seeds)

- **Mean, SD** of the 20 per-seed Bo4 totals; SD is the sample SD with
  `ddof=1`. Also median, min, max, histogram over 0..10.
- **95% interval.** Primary: empirical 2.5%–97.5% quantile interval of the 20
  per-seed totals (linear interpolation; the "what one fresh run may look
  like" interval). Also reported: a t-based 95% CI for the mean
  (`t_{0.975,19}=2.093`) and the normal mean ± 1.96·SD interval.
- **Per-task pass frequencies**: count/20 for Bo4 for each of the 10 task
  positions; greedy counts are included too. Per-seed totals are retained, so
  any alternative re-analysis can use the full 20 × 10 matrix.
- **P(two identical arms differ by ≥2 tasks).** Two identical arms = two
  independent fresh-seed runs of the same frozen weights on the same panel.
  Primary estimator: with-replacement ordered pairs from the empirical
  20-total distribution (`count(|T_i−T_j| ≥ 2) / 20²`). Secondary:
  Poisson-binomial over independent tasks using the observed per-task
  marginal pass frequencies; also a normal approximation. All three are
  stored, the empirical one is primary. The same quantities are shown for the
  pooled 20-task total for description only.

### Pre-registered gate

Let `SD[p]` be the sample SD (`ddof=1`) of the 20 per-seed Bo4 totals on
10-task panel `p`.

```
ALARM_CONFIRMED  iff  max(SD[dsu_graph_c99], SD[queue_stack_c99]) >= 1.5 tasks
ALARM_RETIRED    otherwise
```

If **ALARM_CONFIRMED**: mark single-run 10-task BO4 deltas **< 2 tasks**
UNINFORMATIVE and require a repeat-seed or paired-test rule for future KEEPs.
If **ALARM_RETIRED** (both panel SDs < 1.5): retire the specific single-run
alarm for this host/panel/verifier; this does not assert that BO4 is
deterministic. Per-panel `SD >= 1.5` flags and the SD values are both stored.
The pooled 20-task SD is descriptive and is **not** used for the gate. This
`max` mapping is pre-registered because the ticket says "if SD ≥1.5" without
naming a panel and the protocol pre-registers both panels; it is the
conservative mapping.

## 4. Command lines, runtime/cost, progress output

On a CUDA/L4 machine with a repo checkout and `gcc`, run from the repo root:

```bash
python -u soma-next/moonshot/experiment_cl_01_bo4_null_01.py \
  --out /tmp/cl_01_bo4_null_01_results.json
```

Optional current-verifier sensitivity (different scoring rule; keep separate):

```bash
python -u soma-next/moonshot/experiment_cl_01_bo4_null_01.py --verifier current \
  --out /tmp/cl_01_bo4_null_01_results_current_verifier.json
```

CPU-only syntax/self-test and state check (already run, see §6):

```bash
python3 soma-next/moonshot/experiment_cl_01_bo4_null_01.py --dry-run \
  --out /tmp/cl_01_bo4_null_01_dryrun.json
python3 soma-next/moonshot/experiment_cl_01_bo4_null_01.py --state-check
```

**Expected runtime/cost:** the queue's planning figure is **~10 min on an L4,
~0.5 CU** (the audit's hour→CU rate is 2.73 CU/hr, and 10 min ≈ 0.46 CU).
This is quoted from the queue, not measured for CL-01. The run is 400
task-panel evaluations (20 seeds × 2 panels × 10 tasks = 400 greedy
generations + up to 3 sampled completions only for greedy failures), plus the
1.5B model download/load and gcc verification. Treat ~10–20 min as a planning
range and record actual `elapsed_s`. Local dry-run does no GPU work.

The script writes its JSON only at the end. It prints unbuffered progress lines
so Remote/Colab exec sees activity (one per panel start and one per panel
finish, plus setup and summary), e.g.:

```
[CL01] seed 01/20 id=1304797486 START (elapsed=12.3s)
[CL01] seed 01/20 id=1304797486 dsu_graph_c99 begin (greedy -> Bo4 x3 only on greedy failures)
[CL01] seed 01/20 id=1304797486 dsu_graph_c99 greedy=4/10 bo4=5/10 pass_at=[...] elapsed=41.0s
[CL01] seed 01/20 id=1304797486 queue_stack_c99 begin (greedy -> Bo4 x3 only on greedy failures)
[CL01] seed 01/20 id=1304797486 queue_stack_c99 greedy=6/10 bo4=7/10 pass_at=[...] elapsed=69.4s
[CL01] seed 01/20 id=1304797486 DONE dsu=5/10 qs=7/10 pooled=12/20 elapsed=69.5s
[CL01] GATE: ALARM_CONFIRMED|ALARM_RETIRED | ...
[CL01] WROTE /tmp/cl_01_bo4_null_01_results.json (...)
```

(The numbers above are illustrative formatting, not results.)

## 5. Optional KEEP/KILL (5 seeds) — BLOCKED; not implemented

The natural recent small candidate pair is the wave-326 big-teacher sort
regeneration:

- **KEEP** `wave326_sort_regen_results_recovered3_keep.json`: verdict KEEP,
  crc32 `0xAE4928AE`, best alpha 1.25, gen1 sort Bo4 8/10.
  Its cartridge survives locally:
  `soma-next/moonshot/teacher_carts/rsi-sortc99-14bteacher-1p5b-gen1-r4.keep_20261220.soma_cart`
  (96,688 bytes; `--state-check` recomputes crc32 `0xAE4928AE`).
- **KILL** `wave326_sort_regen_results_attempt4_kill.json` (crc32 `0x718AC47A`)
  and `wave326_sort_regen_results_attempt5_kill.json` (crc32 `0x7E1EEF5F`):
  **neither cartridge exists** in the workspace or the `.soma-colab-runtime`
  bundle listings (a scan of all local `.soma_cart` files found only the KEEP
  crc; the wave-326/336 archive contains only teacher carts, not these
  regeneration cartridges). They were apparently only in Colab `/tmp`.
- Even for the KEEP, wave-326 ran on a **QERA-healed** 1.5B host
  (`qera_heal_attn`, script line 127) and evaluated `SORT_UNSEEN_10` with
  `run_str_c_test` (lines 146, 174), not the frozen CL-01 host or W300 C99
  eval path. Re-scoring the pair needs the missing KILL state and a different
  host/path.

Therefore the optional 5-seed "one recent KEEP + one KILL" block is
**BLOCKED**; no state was fabricated and no optional results are included.
`--state-check` / the output's `optional_keep_kill` records the evidence.
The newest v4.12 44-skill `wave338_*` 427-KEEP / 416-KILL outcomes are
448-task full-cascade runs (about 27 min each, and not a *small* pair), so
five fresh seeds per arm would not be the cheap optional check the queue
describes either.

## 6. What was checked locally (no GPU run)

- `python3 -m py_compile soma-next/moonshot/experiment_cl_01_bo4_null_01.py`
  → **OK** (Python 3.15.2).
- `python3 ... --dry-run --out /tmp/cl_01_bo4_null_01_dryrun.json` →
  **SELF-TEST PASS (15 checks)** on synthetic data with **no torch/GPU/model**;
  validated seed count/distinctness, both task lists = 10 via AST, histogram
  sums, frequency/mean/P bounds, degenerate SD=0/P=0 case, and preflight.
- `--state-check` → host HF cache `false`; `torch`/`transformers` installed
  locally `false`; `soma_v2_engine.py.pre_t1_03` present and sha256 matches
  `2e6ead6b…`; current engine matches `d89ac6e6…`; task lengths 10/10;
  optional KEEP cart crc matches but KILL crcs absent.
- The W300-adapted eval helper was also exercised with a fake torch/tok/model
  on one synthetic panel: greedy/Bo4 lists, `bo4_pass_at` (0/1–3/null), and
  `samples_tried_per_task` matched the expected pattern.
- **Not done:** no GPU, no Hugging Face download, no model inference, no CL-01
  outcome. No existing files were modified; the only new files are the script
  and this design doc.

## 7. Interpretation limits fixed in advance

- These are reused probe panels, not a fresh holdout; this is a noise audit,
  not a new skill claim.
- The verdict is about the frozen host, these two 10-task panels, and the
  selected verifier at the recorded hashes. Do not generalize a <1.5 SD to
  other models, panels, decoding settings, or verifiers.
- The rule is about single-run 10-task BO4 deltas smaller than 2 tasks. It
  does not excuse a 2-task or larger result by itself (paired tests / repeats
  still apply) and does not make greedy differences uninformative.
- If ALARM_CONFIRMED, future single-run BO4 KEEPs below 2 tasks must use a
  repeat-seed or paired-test rule; if ALARM_RETIRED, only this alarm is
  retired, not BO4 measurement practice in general.
