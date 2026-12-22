# SomaBoundary v0 — frozen v4.12 Stage-1 GPU baseline runner + CPU preflight (2026-12-21)

**Status: RUNNER BUILT; CPU PREFLIGHT PASS (81 checks, 0 problems); GPU RUN NOT STARTED.**
SomaBoundary v0 is still `evaluation.status = UNRUN`, `model_runs = 0`; there is no
`somaboundary_v0_results.json` and **no baseline FreshScore exists**. Nothing here is a
capability claim. Only new files were written; no existing file was modified.

## 1. What was added

| file | purpose |
|---|---|
| `soma-next/moonshot/experiment_somaboundary_v0_run.py` | the missing generation half: CPU `preflight` + one frozen-policy GPU pass producing the evaluator's `generations` JSONL, preregistration, ledger, attempts, checkpoint, run record |
| `soma-next/moonshot/somaboundary_v0_runner_protocol.json` | new runner protocol: policy choice + gate reading + pins + T4 commands |
| `soma-next/moonshot/somaboundary_v0_runner_staging_manifest.json` | exact flat-directory staging list; pins the 88 transitive local helper modules and the 3 teacher carts |
| `soma-next/moonshot/somaboundary_v0_runner_preflight.json` | CPU preflight receipt from this session (81 checks, all true) |
| `docs/soma-journal/SOMABOUNDARY_V0_RUNNER_2026-12-21.md` | this file |

New-file sha256 (at write time):

| file | sha256 |
|---|---|
| `experiment_somaboundary_v0_run.py` | `097601549f2ebaa9787c6d6f6a100b516b2167a5f44cc04186d670808c7d0406` |
| `somaboundary_v0_runner_staging_manifest.json` | `25586beda5c52b50d03f92105b7a103373bd1ed02bdd33fc84f8099a2d8233fc` |
| `somaboundary_v0_runner_protocol.json` | `8b66f01c32710498a5787a9e1d4073fee61854c1d797ed7794488f210e1f5a0d` |
| `somaboundary_v0_runner_preflight.json` | `bd0e03367690b61a4186b3ef36c60a93176697b24b4fa9ef34f22c5ce6dcb7f0` |

## 2. Policy decision — Stage-1 only, policy_id `v412-stage1`

**Chosen: the exact Stage-1 head of the frozen v4.12 cascade, with the Stage-2
(Qwen2.5-Coder-3B-Instruct, 4-turn) escalation disabled.** No new sampling settings were
invented: the numeric settings are the ones already frozen in
`experiment_succession_v02_eval.py` for policy `v412`.

* **Router**: 44 arms; TF-IDF `char_wb` 3–5 on the system prompt; word 1–2 + `char_wb` 3–5
  on the user prompt; normalized mean 1.5B input embedding; weights sys 1.5 / word 1.5 /
  char 1.2 / embedding 1.0; closed-form ridge, `lam=0.005`, **fit only on the existing 360
  benchmark training rows** (`build_train_items` copied verbatim), never on SomaBoundary
  prompts; no family special-case routing.
* **Stage-1 host**: `Qwen/Qwen2.5-Coder-1.5B-Instruct`,
  `quantize_spine_asym_4bit_inplace(model, 64)`, `O1MaskWrapper(sink=4, win=128)` on all
  but the benchmark's full layers (`{0,4,8,12,16,20,24,n_layers-1}`), per-arm
  SVD-orthogonal DoRA carts from `benchmark.prepare_cascade`'s reconstructed v4.12
  staging state (fp16 arms raw; ternary `tau=0.90`, `simd_swar_c99` `tau=0.55`;
  `ALPHA_15_MAP` scales).
* **Decode**: manifest `system_prompt` + `prompt` through
  `tokenizer.apply_chat_template(..., add_generation_prompt=True)`, left padding; greedy
  (`do_sample=False`) for every task; for a greedy failure only, **one** 3-sample feedback
  retry (`do_sample=True, temperature=0.55, top_p=0.92, num_return_sequences=3`, feedback
  tail identical to the frozen text); first passing sample stops. `max_new_tokens` is each
  task's own value: **320 for all 120 tasks** (Succession used 220 for its C families).
* **Not run**: Stage-2 (3B), SomaCross, other policies. No re-roll, no refit, no
  seeds/tuning on the sealed set.

Why Stage-1 only: it is the cheap, fixed 1.5B reference point (one model load, no second
3B model or 4-turn loop) and an appropriate probe of the pre-registered *panel-usability*
gate. Choosing the full cascade would have made the first baseline the strongest policy
and would have mixed a 3B feedback loop into a panel whose axes are fresh. **It is a
frozen prefix, not the full cascade, so it is not directly comparable to the prior
Succession v0.2 Full-cascade FreshScore 24/34 = 70.6%.** For calibration only: on the
Succession v0.2 ledger, Stage-1-only would have been base 17/34, invariant 19/34,
coverage 15/34, silent_change 16/34 — a different panel; not a prediction for this one.
We kept the frozen Stage-1 retry block because dropping it would define a weaker new
policy with no protocol precedent; only Stage-2 is dropped.

`v412-stage1` is a new policy id registered in the new runner protocol **before any
baseline token**. The original SomaBoundary protocol fixed the thresholds and the
one-policy/one-pass rule but did not name a policy; this file and
`somaboundary_v0_runner_protocol.json` supply that missing detail without changing any
threshold. No RNG seed is set (the frozen v4.12 protocol also set none) — retry sampling
is stochastic (Succession's same-state reruns varied by ~1–2 of 136 tasks).

## 3. How the pre-registered gate applies to the base rungs

`experiment_somaboundary_v0_eval.py score` computes this; the runner never scores.

* Denominator is **30 issues, not 120 tasks**. With
  `b_i, v_i, c_i, s_i ∈ {0,1}` the pass of the one policy on issue i's four tasks:
  **`FreshScore = (1/30) Σ b_i` = the number of `/base` tasks that pass.** Only the 30
  `base` rungs enter the `6..24/30` usable-band check. It is not a mean over rungs and
  not the total pass count out of 120. `InvariantScore`, `CoverageScore`,
  `SilentChangeDetection` are separate k/30 scores and are never blended.
* **Usable band**: `6 <= fresh_passes <= 24` (necessary, not sufficient).
  All four `compute_gate` conditions must hold for `GO_PANEL_USABLE`:
  1. `fresh_in_usable_band_6_to_24` — `6 <= k["base"] <= 24`;
  2. `boundary_coverage_gap_at_least_2` — `k["base"] - k["coverage"] >= 2`;
  3. `invariant_abs_diff_le_3` — `abs(k["base"] - k["invariant"]) <= 3`;
  4. `silent_change_no_better_than_base` — `k["silent_change"] <= k["base"]`.
* **Verdict order in the evaluator** (important edge cases):
  `fresh >= 27 → CEILING_KILL`; `fresh <= 3 → FLOOR_TOO_HARD`; else all four conditions
  true → `GO_PANEL_USABLE`; else `NO_GO`. Therefore **fresh = 25 or 26 is `NO_GO`** (in
  neither the usable band nor the ceiling-kill threshold), and fresh = 4 or 5 is also
  `NO_GO`.
* `GO_PANEL_USABLE` means *the panel is usable for a capability experiment* — it is not
  a pass by the model and not a capability claim. The optional `oracle_clean` 24-case
  battery (default ON) is reported separately and is **not** part of the gate; leave it
  enabled. `StaleAnswerRate` and the paired-discordant diagnostics are descriptive.
* The runner writes no verdict; the evaluator `score` writes
  `somaboundary_v0_results.json` (schema `soma.somaboundary.v0.results/1`) and `gate`
  prints it. (The design's wording "gate produced by the runner" means the
  generation+scoring pipeline; in the frozen code the gate function is in the evaluator.)

## 4. What the runner writes (and what the evaluator reads)

After `run --yes-run-gpu` succeeds, with `--out /content/somaboundary_v0_generations.jsonl`:

| artifact | content |
|---|---|
| `…generations.preregistration.json` | **written before the tokenizer/model load and before the first token**: run_id, UTC time, policy choice/settings, manifest pins/counts, benchmark/engine/bundle pins, environment, gate reading |
| `…generations.jsonl` | exactly the evaluator input: one object per task, in manifest order: `{"task_id": "SB-01/base", "candidate": "```c\n…\n```"}` (only these two keys) |
| `…generations.ledger.jsonl` | one row per task: pass, path (`greedy`/`retry`/`none`), routed arm, attempts, tokens, seconds, answer sha256 |
| `…generations.attempts.jsonl` | one row per generated attempt (raw text, sha, pass, error class, tokens) |
| `…generations.checkpoint_stage1.json` | Stage-1 result arrays and routes (`stage1_done`) |
| `…generations.run.json` | run record: timestamps including `first_token_utc`, elapsed, counts, output hashes, next commands |

The runner refuses to overwrite any of these and has no auto-resume; a crash leaves the
pre-registration and any checkpoints for audit (it must not be silently re-run). The
runner computes no verdict and writes no results file; `experiment_somaboundary_v0_eval.py
score` recomputes every harness check and the oracle-clean battery. A one-line specimen of
the exact two-key generation schema was passed through the evaluator's read-only
`_read_generations` and accepted (one task id -> str candidate).

## 5. Exact T4 commands (flat sibling directory)

Stage ONE flat directory (example `/content/somaboundary_v0`) containing every file in
`somaboundary_v0_runner_staging_manifest.json`: the SomaBoundary tasks/commitment/
validation/protocol/seed-reveal/selftest, the evaluator + both mint files (for the
verifier AST load), `soma_v2_engine.py`, the wave338 benchmark, the v4.47 input bundle,
`teacher_carts/` (3 pinned carts), the runner and the runner notes. The manifest lists
**88 transitive local helper `.py` modules** with sha256 (the same closure size as
Succession v0.2); T4 needs the same GPU stack (`numpy`, `torch`, `datasets`,
`scikit-learn`, `transformers`), `gcc`/`cc`, and a CUDA GPU.

```bash
cd /content/somaboundary_v0

# CPU checks first — no model, no GPU
python -B experiment_somaboundary_v0_run.py preflight \
    --json-out /content/somaboundary_v0/somaboundary_v0_runner_preflight_t4.json
python -B experiment_somaboundary_v0_run.py preflight --import-check   # ARMS=44, train_rows=360
python -B experiment_somaboundary_v0_eval.py preflight

# the ONE pre-registered GPU pass (refuses if any output exists; no --force)
python -B experiment_somaboundary_v0_run.py run --yes-run-gpu \
    --out /content/somaboundary_v0_generations.jsonl \
    --recovery-dir /content/somaboundary_v0_recovery \
    --staging-dir /content/somaboundary_v0_staging

# score with the existing frozen evaluator (oracle-clean battery left ON)
python -B experiment_somaboundary_v0_eval.py score \
    --generations /content/somaboundary_v0_generations.jsonl \
    --policy-id v412-stage1 --out somaboundary_v0_results.json
python -B experiment_somaboundary_v0_eval.py gate
```

`--policy-id` is recorded verbatim and the evaluator does **not** cross-check it against
the preregistration — pass `v412-stage1` exactly as in the prereg. Do not pass
`--no-oracle-battery`, and do not `--force`/re-run. `experiment_somaboundary_v0_eval.py`
resolves its manifest and helper files relative to its own file, so keep the flat layout.

## 6. Expected time (estimate, not measured on SomaBoundary)

Anchors on a T4: Succession v0.2 full cascade (136 tasks, 220-token C cap) **894.1 s**
(stage1 238.0 s + stage2 470.8 s); three same-state reruns ~743–894 s; Succession v0.1
96-task full cascade 534.3 s. SomaBoundary has 120 tasks with a 320-token cap: scaled
Stage-1 loop ≈ 305 s + ~100–250 s for `prepare_cascade`, one 1.5B load, router and DoRA
setup. **Estimate 360–720 s (6–12 min), point ~500 s, budget 15 min**, assuming cached
weights; first-time HuggingFace download is extra. No SomaBoundary GPU timing exists.
`score` is CPU-only and compiles the 120 harnesses plus the oracle-clean battery (the
evaluator's own 120-reference + 120-stub selftest took 57.4 s): budget another 1–3 min.

## 7. Hash pins validated by the CPU preflight

SomaBoundary v0 (from its protocol): manifest canonical `020361f8…aa0252`; manifest file
`2e167c49…9fdf`; seed sha `0a832b6b…9ccb`; generator/mint `235830bc…49bfb`; validation
file `3958fd73…74b1`; protocol file `796e93d9…342c`; evaluator `cf9133f6…c499`.
Other pinned files: commitment `fa87daae…d5ed`; seed reveal `8e029f65…ec21`; evaluator
selftest `205b02bb…eda8`; `experiment_succession_v01_mint.py` `9be6c020…1f6d9c`;
`soma_v2_engine.py` `d89ac6e6…9bba5`; wave338 benchmark `45057189…3fbafa`; v4.47 input
bundle `99efe3bc…8b79`; teacher carts `748e66ef…3c28`, `b975cbfe…7130`,
`7ca3e916…cdbac`. The full 64-hex values are in
`somaboundary_v0_runner_protocol.json` and `somaboundary_v0_runner_staging_manifest.json`.

## 8. CPU preflight actually run here (macOS arm64, Python 3.15.2, no torch)

```
python3 -B experiment_somaboundary_v0_run.py preflight \
    --json-out somaboundary_v0_runner_preflight.json
→ exit 0; [SBV0-RUN] preflight OK (81 checks, 0 problems); ok=true, run_ready=true
→ 88/88 helper modules present and hashes == staging manifest; count/structure/hash pins all true
→ artifact_absence: results_file_absent=true, generations_out_absent=true, preregistration_absent=true
→ environment.torch_spec_present=false (find_spec only; preflight never imports torch)
```

The frozen evaluator's own `python3 -B experiment_somaboundary_v0_eval.py preflight` also
returned `ok: true` with `evaluation_status: UNRUN`, `model_runs: 0`,
`results_file_absent: true`. `preflight --import-check` on this box failed cleanly with
`ModuleNotFoundError: No module named 'torch'` — expected, and **not** run as a model
pass; the T4 staging dir must make `--import-check` pass (ARMS=44, train_rows=360,
labels 0..43) before the GPU run. No GPU was touched, no weights downloaded, no
`somaboundary_v0_results.json`/generations file created.

## 9. Discrepancies, limits, and honest gaps

* **No baseline has been run.** SomaBoundary v0 has no FreshScore; this work is the
  runner and its CPU preflight only.
* The prior 24/34 = 70.6% is the **full cascade** on a different panel. `v412-stage1`
  (Stage-1 only) is not that policy; do not read its future FreshScore as a replication
  of 70.6%.
* `v412-stage1` is a newly named policy id (fixed here before any token); the original
  protocol's thresholds are unchanged. The thresholds were pre-registered earlier; the
  policy choice was not named in the original protocol.
* Gate edge cases: fresh 25 or 26 and fresh 4 or 5 are `NO_GO` (only 6..24 is the usable
  band; only <=3 and >=27 are the floor/ceiling verdicts). The `6..24` band is one
  condition, not a verdict by itself.
* `score --policy-id` is recorded verbatim; the evaluator does not verify that it matches
  the preregistration, so the operator must pass `v412-stage1` (and no other id).
* After a real run the frozen commitment/manifest still say `model_runs = 0` /
  `UNRUN` (we must not edit frozen files); the new preregistration, generations, ledger
  and run record are the run receipts. The evaluator's preflight will also report
  `results_file_absent = false` once `score` writes its results.
* Harness pass is not semantic truth: earlier SomaFuzz audits found harness-accepted
  value-wrong C answers at boundaries. The default `oracle_clean` 24-case battery is a
  separate report (the oracles share the C-reference author, so agreement is necessary
  not sufficient) and is **not** in the gate.
* No RNG seed is set (same as the frozen protocol), so the retry sampling is stochastic;
  one pass only, no re-roll. Succession's same-state reruns moved by ~1–2 / 136 tasks.
* The runner's Stage-1 in-loop pass counts are a preview only; the evaluator recomputes
  all 120 harness checks and the oracle-clean battery. Missing candidates would count
  as failures; the runner always emits 120 rows or aborts.
* `max_new_tokens=320` (manifest, all rungs) differs from Succession's 220 C setting:
  that is required by this manifest and does not change the router/model settings.
* Helper-module hashes are new pins (the upstream SomaBoundary protocol did not list the
  88 local imports); `soma_v2_engine.py`/benchmark/teacher carts are the v0.2 pins.
  The local CPU box lacks torch/transformers/sklearn, so the T4 `--import-check` has not
  been run. Staging must be one flat directory (the evaluator hardcodes filenames beside
  itself).
* The design text says "gate produced by the runner"; the frozen gate is in the
  evaluator (`compute_gate`), and the runner correctly writes no verdict.

**Next action (requires a T4; not done here):** stage the flat dir, run the preflight
commands above, then the one `run --yes-run-gpu` and the evaluator `score`/`gate`.
