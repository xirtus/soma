# Succession v0 evaluator — runbook and pre-registration

**Status:** evaluator implemented, CPU dry-run + import-level dry-run pass. **No model or
GPU run has been performed** (`evaluation.status = UNRUN`, `model_runs = 0`).

Artifacts (all new; no existing file modified):

| file | role |
|---|---|
| `soma-next/moonshot/experiment_succession_v0_eval.py` | the runnable evaluator (one pass) |
| `docs/soma-journal/SUCCESSION_V0_EVALUATOR.md` | this runbook |
| `docs/soma-journal/SUCCESSION_V0_EVALUATOR_DRY_RUN.log` | captured CPU dry-run / import-check output |

Design basis: `docs/soma-journal/SUCCESSION_V0_DESIGN_2026-12-21.md` §6. Tasks:
`soma-next/moonshot/succession_v0_tasks.json` (canonical sha256
`e7f29917d76c9414b04577f0184c0ece1a24c4eaa96af894f8e911507355cd90`; file sha256
`80b42f9190f66eb6bb6fe72a5df3b1487ca5b0ac394ae1955b032ffdc2995077`).

## 1. What the evaluator does

With `--yes-run-gpu` it runs **one pre-registered pass** of the frozen wave-338 v4.12
cascade over the 48 sealed tasks; without it, it is a pure CPU dry-run.

Policy `v412` (matches
`experiment_wave338_soma_v412_corrected_benchmark.py`, unmodified; benchmark sha256
`450571895658a5aa1a5def9357bd049b8f8470f993b61c0d3f9662e3013fbafa`):

1. **44-arm router** (`len(B.ARMS) == 44`): three TF-IDF vectorizers
   (`char_wb` 3–5 on the system prompt; `word` 1–2 + `char_wb` 3–5 on the user prompt)
   plus the mean sentence embedding from the 1.5B input embedding, concatenated with
   weights 1.0 / 1.5 / 1.5 / 1.2 and L2-normalised; closed-form ridge `lam=0.005`.
   **Fit only on the existing 360 benchmark training rows** (`build_train_items`, copied
   verbatim from the benchmark). Successor prompts are transformed, never fit.
2. **Stage-1 (Qwen2.5-Coder-1.5B-Instruct)**: `quantize_spine_asym_4bit_inplace(model, 64)`,
   `O1MaskWrapper(sink=4, win=128)` on every layer except the benchmark's full set
   `{0,4,8,12,16,20,24,n_layers-1}`. Carts and DoRA state come from the benchmark's
   `prepare_cascade(recovery_dir, staging_dir)` reconstructed v4.12 state: fp16 arms raw,
   ternary tau=0.9 (`simd_swar_c99` tau=0.55), `ALPHA_15_MAP` scales,
   `apply_svd_guarded_hive(..., orthogonal=True)` per arm. Greedy decode
   (`do_sample=False`), then **one** 3-sample feedback retry for greedy failures
   (`temperature=0.55, top_p=0.92, num_return_sequences=3`), first pass stops.
3. **Stage-2 (Qwen2.5-Coder-3B-Instruct)**: same 4-bit + O1Mask host, per-arm
   SVD-orthogonal cart deltas (`"bug"` uses `[bug, cot]`), 3B router refit on the same
   360 rows. Up to 4 turns over the Stage-1 failures: turn 1 greedy, turn 2 3-sample on
   feedback (`temp=0.60`), turn 3 3-sample on the original prompt (`temp=0.78`), turn 4
   3-sample on feedback (`temp=0.88`), `top_p=0.92` throughout, first pass per turn stops.
4. **Verifier**: every attempt is judged by
   `soma_v2_engine.verify_c99_fenced(raw, task["harness_c"])` (current hardened engine
   sha256 `d89ac6e63c33b85d065ea7b38839fcc0a138607e65e3d7d34d8afb285d99bba5`), i.e. the
   task's own harness. The benchmark's per-routed-arm `verify(arm, ...)` is **not** used.
5. No router refit on successor prompts, no family special-case routing, no re-roll.
   `torch.set_grad_enabled(False)` is set at the top of the GPU path and all weight
   edits/generation run under `torch.no_grad()` (the benchmark's own pattern).

The evaluator imports the benchmark helpers from a **flat sibling directory**
(default: the directory containing the evaluator; override with `--flat-dir`). It must
contain, all flat:

* `experiment_succession_v0_eval.py`, `experiment_wave338_soma_v412_corrected_benchmark.py`,
  `soma_v2_engine.py`;
* `soma_v47_ternary_44skill.soma_cascade` (sha256 `99efe3bc…`);
* `teacher_carts/` with the three 14B-teacher carts
  (`rsi-dsuc99-…`, `rsi-rlec99-…`, `rsi-sortc99-14bteacher-1p5b-gen1-r4.soma_cart`);
* the 88 transitive local helper modules the benchmark imports (85 `experiment_*.py` plus
  `eval_gate.py`, `omni_gate.py`, `soma_v2_engine.py`);
* `succession_v0_tasks.json`, `succession_v0_seed.reveal.json` (and optionally
  `succession_v0_commitment.json`).

The preflight walks the benchmark's import graph with `ast` (stdlib only) and fails if
any of the 88 local modules is missing, and also checks the benchmark's policy markers
(`version="soma-v4.12-ternary"`, `tau=0.55`, `lam=0.005`, the 3-sample retry and the
4-turn loop) plus all hashes below.

## 2. Commands

### CPU dry-run (no torch needed; default when `--yes-run-gpu` is absent)

```bash
cd /Users/xmacbookm5/Projects/soma
python3 soma-next/moonshot/experiment_succession_v0_eval.py \
  --tasks soma-next/moonshot/succession_v0_tasks.json \
  --out   soma-next/moonshot/succession_v0_results.json
```

Exit 0 = preflight OK; nothing is loaded or written. It checks: manifest schema/counts
(48 tasks, 12 issues, 12 per rung, 4 families, 8 same-symbol silent twins,
prompt-identity invariants, twin/exposure fields), canonical manifest sha, seed-reveal
sha vs the commitment, benchmark/engine/v47/teacher-cart sha256, the flat import
closure, benchmark policy markers, and that a C compiler exists.

### Import-level dry-run (the CPU box has no torch by default)

```bash
cd /Users/xmacbookm5/Projects/soma
uv run --python 3.13 \
  --with numpy --with torch --with datasets --with scikit-learn --with transformers \
  python soma-next/moonshot/experiment_succession_v0_eval.py \
  --tasks soma-next/moonshot/succession_v0_tasks.json \
  --out /tmp/succession_v0_dryrun_notwritten.json --import-check
```

This additionally imports the benchmark + `soma_v2_engine` and asserts
`len(B.ARMS)==44`, `build_train_items(B)` has 360 rows with labels 0..43,
`B.verify_c99_fenced is soma_v2_engine.verify_c99_fenced`, and that the helper
attributes the evaluator uses exist. **No model is loaded.**

### L4 GPU run (exactly one pass)

Stage the flat directory (e.g. `/content/succession_v0`), then from it:

```bash
cd /content/succession_v0
python experiment_succession_v0_eval.py \
  --tasks succession_v0_tasks.json \
  --out succession_v0_results.json \
  --recovery-dir /content/succession_v0_recovery \
  --staging-dir  /content/succession_v0_staging \
  --yes-run-gpu
```

(If the script lives elsewhere, add `--flat-dir /content/succession_v0`. Needs one CUDA
GPU with bf16 — L4 is fine — plus the GPU stack above and a `gcc`/`cc`);
Qwen2.5-Coder-1.5B-Instruct and Qwen2.5-Coder-3B-Instruct are downloaded from the HF
cache on first use. `--recovery-dir`/`--staging-dir` are optional (temp dirs otherwise).

**Expected runtime:** budget **~8–15 min on an L4** (the earlier 448-task v4.12 receipt
is 1641.7 s wall: stage1 657.7 s + stage2 894.9 s; scaling to 48 tasks gives roughly a
third of that generation work, plus `prepare_cascade`, two model loads and verifier
compiles; the rest of the window is load/setup variance). First-time model download is
extra. Progress lines are prefixed `[SUCC-V0]`.

The run **refuses to overwrite** an existing `--out` or `--preregistration` file. One
run is the registered policy on all 48 tasks; do not re-roll, re-seed, or re-run after
looking at outcomes. There is no auto-resume: a crashed run leaves its pre-registration
and whatever checkpoints were written for audit and must be reported, not silently rerun.

## 3. Pre-registration (written before the first generated token)

`<out stem>.preregistration.json` (and embedded as `result["preregistration"]`) records:
`run_id`, `registered_utc`, evaluator version; **task manifest** file sha256 +
canonical sha256; **seed reveal** file sha256 + recomputed seed sha256; **policy_id**
(`v412`) and **script sha256**; **benchmark sha256**; **engine sha256**; **bundle**:
v47 input sha, teacher-cart shas, reconstructed bundle path + sha256 + manifest
canonical sha256, fp16 arm list; **decode settings** (stage-1 greedy/retry and all four
Stage-2 turns); router config (`fit_rows=360`, `lam=0.005`, TF-IDF settings,
`refit_on_successor_prompts=false`, `special_case_family_routing=false`); environment
(python, torch, CUDA device, dtype, hostname, git commit if any); counts; UTC time.
It is written after `prepare_cascade` (so the bundle sha is known) and before the
tokenizer/model load and before the first `generate(...)` call.

## 4. Outputs

For `--out succession_v0_results.json`:

| file | contents |
|---|---|
| `succession_v0_results.json` | pre-registration, run block, `scoring`, `ledger`, artifacts, limitations |
| `succession_v0_results.preregistration.json` | the pre-registration record (written first) |
| `succession_v0_results.ledger.jsonl` | one JSON line per task (same 48 records as `result["ledger"]`) |
| `succession_v0_results.answers.jsonl` | per task: final raw answer + every attempt (raw, arm, pass, error, tokens, seconds) |
| `succession_v0_results.checkpoint_stage1.json` | Stage-1 checkpoint (before the 3B load) |
| `succession_v0_results.checkpoint_stage2.json` | rewritten after every Stage-2 turn, then `stage=complete` |

Each **ledger** record has: `task_id`, `issue_id`, `rung`, `family`, `pass` (0/1),
`verify_error_class`, `verify_error` (clipped), `routed_arm`,
`routed_arm_stage1`, `routed_arm_stage2`, `path` (`greedy` / `retry` / `stage2` /
`none`), `path_detail` (`stage1_greedy`, `stage1_retry_sampleN`,
`stage2_turnN_sampleK`, `exhausted`), `stage1_pass`, `attempts`,
`tokens_generated`, `seconds`, `raw_answer_sha256`, `raw_answer_text_clip` (2400
chars), and for same-symbol silent tasks `old_base_harness_pass` /
`old_base_harness_error_class`. `verify_error_class` is one of `none`,
`no_c_compiler`, `forbidden_exit_or_constructor`, `forbidden_asm_or_syscall`,
`forbidden_assert_override`, `forbidden_preprocessor_directive`,
`missing_accept_nonce_or_nonzero_exit`, `compile_error`, `verify_exception`, `other`.
`seconds` is the task's share of its batched generation time plus its own verifier
time (approximate attribution). `routed_arm` is the arm actually used for the accepted
attempt (Stage-1 arm for greedy/retry, Stage-2 arm for rescues); both router decisions
are also recorded. `old_base_harness_pass` (silent final answer checked against the
base harness, same-symbol only) uses the accepted answer if the silent task passed,
else the last tested candidate.

## 5. Scoring (never blended)

For issue *i* let `b_i, v_i, c_i, s_i ∈ {0,1}` be the verified pass on base / invariant /
coverage / silent_change. Let `old_i` = the silent-run final answer also passes the
base harness (computed only for the 8 `mutation.same_symbol_as_base == true` issues).

```
FreshScore              = (1/12) Σ b_i                       (primary fresh measure)
InvariantScore          = (1/12) Σ v_i
Twin Invariance Error   = FreshScore − InvariantScore         (positive = invariant hurts)
CoverageScore           = (1/12) Σ c_i
Coverage Gap            = FreshScore − CoverageScore          (positive = coverage hurts)
Silent-Change Detection = (1/12) Σ s_i
Silent-Change Drop      = FreshScore − Silent-Change Detection
Stale-answer rate       = mean over the 8 same-symbol pairs of [s_i=0 and old_i=1]
```

`scoring.quantities` holds each of FreshScore, InvariantScore, CoverageScore,
Silent-Change Detection as `{numerator, denominator (12), value, wilson_95}` (Wilson
score interval, z=1.959963984540054, n=12). `scoring.gaps` holds the three differences
(value + integer numerator/12; no interval is claimed for differences).
`scoring.paired_base_vs` holds, for each rung vs base: both_pass, both_fail,
base_pass_other_fail, base_fail_other_pass, n_discordant, delta and the **exact
two-sided McNemar (= binomial on discordant pairs) p**. `scoring.stale_answer_rate` is
over the 8 same-symbol silent tasks (`numerator/8`, Wilson interval, old-pass count,
stale issue ids). `scoring.per_family_descriptive` gives 3-issue counts per family
(descriptive only). `scoring.stage_diagnostics` gives Stage-1 vs Stage-2 solve counts,
path counts, routed-arm counts, total seconds/tokens and base→coverage identical-answer
count. There is no blended score.

## 6. Validation already performed (CPU only; no model, no GPU)

* `python3 experiment_succession_v0_eval.py` (default dry-run) → **PREFLIGHT OK**
  (exit 0). Manifest canonical sha `e7f29917…`, seed sha recomputed `f3fefdd…`,
  benchmark `45057189…`, engine `d89ac6e6…`, v47 `99efe3bc…`; 88 flat sibling modules
  resolved; 44 arms and 360 train rows not yet imported (checked by `--import-check`).
* `uv run --python 3.13 --with numpy --with torch --with datasets --with scikit-learn
  --with transformers python … --import-check` → **IMPORT CHECK OK: ARMS=44
  train_rows=360 labels=0..43 verify_c99_fenced=soma_v2_engine helpers=present; no
  model loaded.**
* Separate CPU check through the same hardened engine:
  `soma_v2_engine.verify_c99_fenced(task["reference_solution_c"],
  task["harness_c"])` accepts **48/48** reference solutions (and rejects a trivial
  wrong answer). This confirms the harness/verifier wiring, not a model result.
* `--yes-run-gpu` on a CPU-only box refuses (exit 1) before writing anything.
* Full output: `docs/soma-journal/SUCCESSION_V0_EVALUATOR_DRY_RUN.log`.

## 7. Honest caveats

* **v0 is small**: 12 issues × 4 rungs. Wilson 95% intervals are wide (e.g. 9/12 is
  roughly [0.47, 0.91]); per-family counts are descriptive (3 issues each).
* The four families (`bit_c99`, `vec_c99`, `sort_c99`, `str_c99`) are already-saturated
  C99 families, not the nine residual areas; this is not the Moonshot target.
* The router is the **frozen v4.12 router fit only on the 360 existing benchmark
  training rows** — not refit, no special-case family routing. Routed arms can be
  arbitrary family arms; the acceptance harness is always the task's own harness.
* No same-run 448 baseline was run: do **not** compare FreshScore to the 448 score or
  pool them. Report the four quantities separately; never blend them.
* The first run consumes the sealed set. No re-roll / alternates. Any outcome-driven
  selection would require an `exposure_ledger` entry and retirement from the unbiased
  score.
* 4 of 12 silent twins use a new symbol; the base harness cannot be compiled/checked
  for them, so the stale-answer denominator is 8, not 12.
* Two-sided exact McNemar p with n=12 is coarse; it is a descriptive paired test.
* SomaCross is **not implemented** here: only the single pre-registered `v412` policy
  is registered (`--policy v412`); adding SomaCross would need its own `policy_id`
  and a separate panel, never averaged with v4.12.
* Pinned hashes are the files as of 2026-12-21. If the benchmark/engine changes, the
  preflight fails instead of silently evaluating a different policy.
