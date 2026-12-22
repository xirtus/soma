# CL-02 — SG_DOSE_02: dose-robust transfer adjacency (pre-registration)

**Date:** 2026-12-20 (written before any CL-02 outcome was seen)  
**Status:** **pre-registered; NOT RUN on GPU** (no GPU inference, no model download,
no CL-02 outcome). Local CPU syntax / dry-run / state-check only.  
**Queue ticket:** `docs/soma-journal/COLAB_QUEUE_SKILL_GRAPH_NEXT.md` lines 56–76 (CL-02).  
**Script:** `soma-next/moonshot/experiment_cl_02_sg_dose_02.py`  
**Default output JSON:** `/tmp/cl_02_sg_dose_02_results.json`  
**Result-schema notes:** `docs/soma-journal/CL_02_SG_DOSE_RESULT_SCHEMA.md`

## 1. Question

The 8×8 skill-graph probe found only weak, single-dose positive edges around
`queue_stack`, `vec`, `dsu_graph`, `sparse_csr`. Uniform α=0.65 produced a
large vec collapse that per-skill v4.7 α removed (net +1 task). This ticket
asks: **do the positive edges / candidate cycles survive a dose sweep, or is
the adjacency another α artifact?**

The two candidate cycles of interest (fixed by the ticket) are
`queue_stack ↔ vec` and `queue_stack ↔ dsu_graph`. All other pairs are
reported as exploration. **All panels are reused; any positive is exploratory
and must reproduce on a fresh panel before it can be called a cycle.**

### What is being audited (exploratory history, not CL-02 data)

From `soma-next/moonshot/skill_graph_v0_results.json` (per-skill v4.7 α;
baseline greedy totals queue_stack 6, vec 7, sparse_csr 7, dsu_graph 4) and
`skill_graph_v0_uniform065_results.json` (uniform α=0.65). Rows = mounted
prior, columns = target, cells are greedy deltas in tasks /10.

| prior @ its v4.7 α | queue_stack | vec | sparse_csr | dsu_graph | v4.7 α |
|---|---:|---:|---:|---:|---:|
| queue_stack | 0 | **+3** | +1 | **+2** | 1.05 |
| vec | +1 | +3 | 0 | +1 | 1.05 |
| sparse_csr | +1 | −2 | +1 | +2 | 0.35 |
| dsu_graph | +1 | −1 | 0 | +1 | 0.35 |

At uniform α=0.65 the same 4×4 submatrix was
queue_stack `[+1, +2, +1, +2]`, vec `[+1, +3, +1, 0]`,
sparse_csr `[+3, −6, +2, +2]`, dsu_graph `[+1, −6, +1, +2]`
(rows in the same order). The uniform-0.65 vec collapse is the alarm.

## 2. Pre-registered protocol

### 2.1 Active set and the 48-cell arithmetic

Active set (fixed, ticket order): `queue_stack_c99`, `vec_c99`,
`sparse_csr_c99`, `dsu_graph_c99` (short names `queue_stack`, `vec`,
`sparse_csr`, `dsu_graph` in the ticket).

- 4 priors × 4 targets = **16 directed cells**.
- × 3 fixed **common** DoRA doses **α ∈ {0.35, 0.65, 1.05}** = **48 dose cells**.
- × 10 tasks per cell = **480 task evaluations** (greedy).
- Plus the **baseline**: the bare host evaluated once on each of the four
  target panels = 4 cells × 10 = **40 extra task evaluations**.
- **Total: 520 greedy task generations.**

The ticket says "baseline + all 16 directed pairs" and also "4×4×3 = 48
cells". With four skills the number of distinct off-diagonal ordered pairs
would only be 4×3 = 12, so the only reading that makes both numbers close is
the **full 4×4 grid including the four diagonal self-pairs** (a prior
evaluated on its own target). We pre-register that reading: all 16 directed
cells at all 3 doses. The four self-cells are reported (diagnostic) but are
never cycle candidates. There are six unordered distinct pairs; the ticket
names two as candidates of interest.

The ticket's 10-minute L4 estimate covers the 48 dose cells. Our baseline is
40 additional greedy evals (~8.3% more); still a ~10–15 minute planning
range (see §6).

### 2.2 Dose implementation (exact)

For prior skill `p` and common dose `a`, from the same bare-host weight
state each time:

1. copy `base_weights` back into the host (`reset_weights`);
2. `apply_svd_guarded_hive(host, base_weights, [carts[p]], orthogonal=True)`;
3. `orth[k] = current_weight[k] − base_weights[k]`;
4. `apply_dora_weights(host, base_weights, row_norms, orth, alpha=a)`.

This is the same mounting call sequence as `skill_graph_probe_v0.py` lines
233–240, except that `alpha` is the ticket's common `a` (not the per-skill
`ALPHA_15_MAP[p]`) and the same `a` is used for every prior and target in
that cell. `apply_svd_guarded_hive` / `apply_dora_weights` / `compute_row_norms`
are reused unchanged from the repo. No `alpha` is selected after outcomes;
all three are reported for every edge.

### 2.3 Host state (same W300 / probe host)

`Qwen/Qwen2.5-Coder-1.5B-Instruct` built exactly as
`experiment_wave300_super_cart_32skill.py` lines 137–147 (and
`skill_graph_probe_v0.py` lines 191–201):

1. `AutoTokenizer.from_pretrained(HOST_1P5B)`;
2. `AutoModelForCausalLM.from_pretrained(HOST, dtype=dtype,
   low_cpu_mem_usage=True, device_map={"": 0})`, `host.eval()`, all
   parameters `requires_grad_(False)`, with
   `dtype = bfloat16 if cuda capability major >= 8 else float16`;
3. `quantize_spine_asym_4bit_inplace(host, 64)` (Q4_1, group 64);
4. `O1MaskWrapper(layer, sink=4, win=128, enabled=(i not in full))` for every
   layer `i`, `full = {0, 4, 8, 12, 16, 20, 24, n_layers − 1}`.

Baseline = this host with **no cartridge and no adapter**. For dose cells the
host is the same, plus exactly **one** prior cartridge mounted by §2.2. No
merged super-cartridge and no target-specific training is used. (The 32-skill
W300 super-cartridge was scored in memory; this script does not reconstruct
or use it.)

### 2.4 Eval path: W300 greedy stage, greedy only

The ticket says **greedy first**. The script reproduces the greedy stage of
W300 `eval_arm_tasks` (`experiment_wave300_super_cart_32skill.py` lines
69–125), returning per-task booleans:

- format prompts with the panel's original `*_SYS` and task prompt via
  `apply_chat_template(..., tokenize=False, add_generation_prompt=True)`;
- tokenizer `padding_side="left"`, `pad_token_id = eos_token_id` if absent;
- one batched greedy `model.generate(..., max_new_tokens=220,
  do_sample=False, pad_token_id=eos_token_id)` over the 10 tasks;
- decode `skip_special_tokens=True`, verify with the W300-time verifier for
  that target skill (§5).

No BO4, no extra samples, no early stop, no alternate temperature. BO4 would
be a separate pre-registered extension (not this ticket's 480-eval budget).

### 2.5 Panels (reused, exploration only)

Each target uses its original 10-task panel and system prompt exactly as
`ARMS_16` in `experiment_wave299_super_cart_16skill.py`:

| skill | source | constants | n |
|---|---|---|---:|
| queue_stack_c99 | `experiment_wave269_queue_stack_c99_rsi.py` | `QS_SYS`, `QS_UNSEEN_10` | 10 |
| vec_c99 | `experiment_wave155_vec_c99_rsi.py` | `VEC_SYS`, `VEC_UNSEEN_10` | 10 |
| sparse_csr_c99 | `experiment_wave289_sparse_csr_c99_rsi.py` | `CSR_SYS`, `CSR_UNSEEN_10` | 10 |
| dsu_graph_c99 | `experiment_wave275_dsu_graph_c99_rsi.py` | `DSU_SYS`, `DSU_UNSEEN_10` | 10 |

These are the same `*_UNSEEN_10` panels used by the original probe and by
W300; they are **reused, exploratory panels**, not a fresh holdout. No fresh
panel exists in this script. A positive must be replicated on a fresh panel
(CL-05) before it is called a cycle; `cycle_claimed` is therefore `false`
by construction and every pair carries `fresh_panel_confirmed: false`.

Task-source files are present locally (state-check records SHA-256):

- wave269 queue_stack `f1dbb9e0…5d7cadc`
- wave155 vec `60eb6ec2…a371671`
- wave289 sparse_csr `4c0f2923…3db4c703`
- wave275 dsu_graph `0dfa8d89…8c26fd49`

### 2.6 Seeds / determinism / order

- **Seed: 20261218** (same as the original probe). Greedy decoding consumes no
  RNG; the run sets `torch.manual_seed(SEED)` and
  `torch.cuda.manual_seed_all(SEED)` at the start and before each prior's
  dose sweep. The seed is stored at top level and in every cell.
- **Order.** Baseline: target order as in the active-set tuple. Dose cells:
  for `prior` in active-set order → for `alpha` in (0.35, 0.65, 1.05) →
  for `target` in active-set order. 48 cells, always all run.
- Every cell stores its per-task 10 booleans, total, baseline total, delta,
  gain/loss task indices, seed and elapsed seconds.
- Verification (`verify_c99_fenced`, `run_vec_c_test`) is deterministic
  (gcc compile/run); greedy generation is deterministic on the fixed host.

## 3. Pre-registered statistics and gate

For prior `p`, target `t`, dose `α`:

```
delta(p→t, α)  = greedy_total(host + prior p at α, target t)
                 − greedy_total(bare host, target t)          # tasks, integer
dose-average   = mean( delta(p→t, 0.35), delta(p→t, 0.65), delta(p→t, 1.05) )
worst-dose     = min ( delta(p→t, 0.35), delta(p→t, 0.65), delta(p→t, 1.05) )
defeat doses   = { α : delta(p→t, α) < 0 }
```

All three per-dose deltas, dose-average delta, worst-dose delta, worst-dose
alpha(s) and defeat alphas are reported for **every** directed edge; no
best-α is selected and defeats are never hidden.

**Gate (pre-registered):** a candidate cycle counts **only if both directions
are positive in the dose average and not negative at any dose**. Formally a
direction passes iff `dose-average > 0` and `worst-dose >= 0`; an unordered
pair passes iff both directions pass. Zero does not fail a direction per se,
but the dose average must be strictly positive.

- `queue_stack_c99 ↔ vec_c99` and `queue_stack_c99 ↔ dsu_graph_c99` are the
  **pre-registered candidates of interest**. The other 4 unordered pairs are
  exploratory (all 6 are reported in `summary.pairs`); no pair is dropped
  after seeing outcomes.
- Verdict strings: `DOSE_GATE_PASS_ON_REUSED_PANELS__NOT_FRESH_CONFIRMED`
  or `DOSE_GATE_FAIL`. Gate pass is **not** a cycle claim: all panels are
  reused; fresh-panel replication (CL-05) is required before any strong
  claim. `summary.overall.cycle_claimed = false` and
  `fresh_panel_replication_performed = false` are written unconditionally.
- No p-values / significance tests or multiple-comparison correction are
  pre-registered for the gate. The gate is the ticket's fixed rule. Paired
  gain/loss task lists are stored for descriptive follow-up only.
- All 48 cells (including the 4 self-cells) are reported, with negative
  deltas. The ticket explicitly asks to report every dose, including defeats.

## 4. State availability: "is the 4-skill base state for the W300 eval path available?"

Checked locally with `--state-check` (pure stdlib; JSON stored at
`/tmp/cl_02_state_check.json` during this task). Exact answers:

### 4.1 Host weights

- `host_model_local_cache_found: false` (HF cache has no
  `models--Qwen--Qwen2.5-Coder-1.5B-Instruct` directory).
- Local Python 3.15.2 has neither `torch` nor `transformers`, so no local
  model load was attempted. On Colab the script downloads the model from the
  Hub unpinned (as W300/probe did) and records `config._commit_hash` and the
  tokenizer commit hash after loading.
- `gcc` exists locally (`/usr/bin/gcc`); the Colab GPU run needs `gcc`/`cc`
  on PATH for the vec verifier.

### 4.2 The four skill cartridges

**Primary: the v4.7 cascade.** `soma-next/moonshot/soma_v47_ternary_44skill.soma_cascade`
is present: **5,743,793 bytes**, SHA-256
`99efe3bce9874a657dc9e8410c1c292ffb3adbbfad3889c701950f52bec88b79`
(this is the v4.7 base cascade digest the Wave 338 recovery audit checked).
It contains all four 1.5B members, with exact sizes/digests:

| skill | member | loader | bytes | sha256 |
|---|---|---|---:|---|
| queue_stack_c99 | `1p5b_queue_stack_c99.tcart` | ternary | 64237 | `f71ee71c…f70ca39` |
| vec_c99 | `1p5b_vec_c99.tcart` | ternary | 65261 | `ef317b9e…0f28c1` |
| sparse_csr_c99 | `1p5b_sparse_csr_c99.soma_cart` | fp16 | 96688 | `ef4dc038…221b22` |
| dsu_graph_c99 | `1p5b_dsu_graph_c99.soma_cart` | fp16 | 96688 | `cb75915c…1d61b6` |

(full digests are in the JSON state-check and in `EXPECTED_CASCADE_MEMBERS`).
The original probe read `/tmp/soma_v47_ternary_44skill.soma_cascade`; that
local `/tmp` copy is **absent** today (`v47_tmp_copy.present=false`). The
script's default resolution order is: explicit `--cascade`, then env
`CL02_CASCADE`, then the repo copy, then the `/tmp` copy. The repo copy's
digest matches the v4.7 base hash; we assume it is the same state the probe
used (no historical archive digest of the `/tmp` file exists in the workspace).

**The reconstructed v4.12 cascade is present but NOT state-equivalent.**
`.soma-colab-runtime/wave338-recovery/soma_v412_reconstructed_ternary_44skill.soma_cascade`
(5,744,781 bytes, sha256 `048ce0ea…632f7`) has all four members but only
`sparse_csr_c99` is byte-identical to v4.7. Per the state-check comparison:

| skill | v4.7 member sha256 | v4.12 reconstructed sha256 | identical? |
|---|---|---|---|
| queue_stack_c99 | `f71ee71c…` | `713721ca…` | **no** (re-encoded .tcart) |
| vec_c99 | `ef317b9e…` | `45a2c830…` | **no** (re-encoded .tcart) |
| sparse_csr_c99 | `ef4dc038…` | `ef4dc038…` | yes |
| dsu_graph_c99 | `cb75915c…` | `748e66ef…` | **no** — this is the 14B teacher cart `rsi-dsuc99-14bteacher-1p5b-gen1-r4.soma_cart`, per the Wave 338 recovery audit |

The matched-repack v4.12 cascade (`…matched_remote_repack.soma_cascade`,
sha256 `a9517307…`) is also different (queue_stack/vec re-encoded, dsu teacher
cart, sparse fp16 same). The v4.12 re-encodes are dequantize→re-quantize
round-trips and the dsu member is a different trained artifact, so the
reconstructed cascade **is not used for the primary CL-02 run and must not be
pooled with it**. `--cascade` can point at it for a clearly labelled
sensitivity run only (the script records `pinned_v47_match=false` and prints
a warning).

**No portable 4-skill merged "base state" exists for this active set.**
Wave 297's 4-skill super-cartridge was `pid_ctrl_c99`, `dsp_filter_c99`,
`queue_stack_c99`, `sparse_csr_c99` — a different set — and W300's 32-skill
super-cartridge was scored in memory (only the score JSON is in the
workspace; no saved checkpoint). CL-02 therefore uses the bare W300 host as
base and mounts exactly one prior v4.7 cartridge per dose cell, like the
original probe. For context only, W300's merged-supercart scores on these
four arms (greedy/Bo4 out of 10) were queue_stack 8/9, vec 10/10, sparse 9/10,
dsu 6/8 — these are NOT a CL-02 baseline and are not used in any delta.

### 4.3 W300 eval path / verifier availability

`experiment_wave300_super_cart_32skill.py` / `ARMS_16` / task constants are
present. Verifier files are present and match their pinned hashes:
`soma_v2_engine.py.pre_t1_03` (`2e6ead6b…5ee404f7`, default),
`soma_v2_engine.py` (`d89ac6e6…5d99bba5`), and
`experiment_wave155_vec_c99_rsi.py` (`60eb6ec2…371671`). See §5.

## 5. Verifiers used (W300-time routing; recorded in output)

W300's `eval_arm_tasks` calls `verify_44(arm, raw, target)`. Tracing the
alias chain (`verify as verify_N…`) gives a **mixed** routing for the active
set, which the script reproduces explicitly and records:

- **queue_stack_c99, sparse_csr_c99, dsu_graph_c99** → W295 `verify` branch
  → `verify_c99_fenced(raw, target)`.
- **vec_c99** → not in the W295 c99 branch → `verify_35 → verify_34 →
  verify_33 → verify_32 → … → wave157 verify`, which special-cases
  `arm == "vec_c99"` → `run_vec_c_test` in
  `experiment_wave155_vec_c99_rsi.py`. This is a `gcc`/`cc -std=c99 -O2`
  compile-and-run harness (compile timeout 8 s, run timeout 4 s), **not**
  `verify_c99_fenced`.

Primary c99 scoring uses the **W300-time pre-T1-03 snapshot**
`soma_v2_engine.py.pre_t1_03` (sha256 `2e6ead6b…5ee404f7`), exactly as CL-01
does for the same W300 eval path, so the dose sweep is not silently confounded
with later verifier hardening. The vec branch is always `run_vec_c_test`
(its file hash is recorded; unchanged across `--verifier`). `--verifier
current` swaps only the c99 verifier to today's hardened engine
(`d89ac6e6…`) and is a separate sensitivity run (separate `--out`; never
pooled with primary).

The script records in `output["verifiers"]`: routing per skill, function
names, file paths, actual sha256, expected sha256, `matches_expected` flags,
the gcc path and compile/run timeouts. The first version of this design was
prepared by statically tracing the alias chain; it does not literally call
`verify_44` (that would import the whole chain and today's engine), it
dispatches by target skill to the two terminal functions above.

## 6. Command lines, expected runtime, output

All commands from the repo root. Actual interface: GPU execution is **opt-in
via `--yes-run-gpu`**; there is **no `--run` alias**. Without a mode or
`--yes-run-gpu` the script prints usage and exits 2.

```bash
# CPU state preflight (stdlib only; no torch / GPU)
python3 soma-next/moonshot/experiment_cl_02_sg_dose_02.py --state-check

# CPU synthetic self-test (no torch / no model / no inference)
python3 soma-next/moonshot/experiment_cl_02_sg_dose_02.py --dry-run \
    --out /tmp/cl_02_sg_dose_02_dryrun.json

# The actual GPU run (NOT RUN here; needs CUDA + torch + gcc):
python -u soma-next/moonshot/experiment_cl_02_sg_dose_02.py --yes-run-gpu \
    --out /tmp/cl_02_sg_dose_02_results.json

# Optional separate sensitivity (different scoring rule; do not pool):
python -u soma-next/moonshot/experiment_cl_02_sg_dose_02.py --yes-run-gpu \
    --verifier current --out /tmp/cl_02_sg_dose_02_results_current_verifier.json
```

Interface flags: `--state-check` | `--dry-run` | `--yes-run-gpu` (mutually
exclusive), `--out PATH`, `--cascade PATH` (default repo v4.7 copy, then
`/tmp` copy), `--verifier {w300,current}` (default `w300`).

**Expected runtime:** the queue's planning figure for the 48-cell (480-eval)
greedy pass is **~10 min on an L4, ~0.5 CU**; this script adds only 40
baseline greedy evals, so plan for roughly **~10–15 min plus model
download/load**. For calibration, the CL-01 run on an L4 took **749.8 s**
(20 seeds × 2 panels, 400 greedy evals **plus** Bo4 sampling); CL-02 has no
sampling. Actual elapsed time is written to `elapsed_s`.

Only one JSON is written at the end (atomic temp-replace). The script prints
unbuffered progress per baseline target and per cell (48 lines of
`[CL02] cell NN/48 prior=... alpha=... target=... greedy=.../10 baseline=.../10
delta=...`), then every directed edge's three dose deltas (including
defeats) and every pair's gate result. `--dry-run` also writes a JSON
(marked `"dry_run": true` and `"warning": "SYNTHETIC SELF-TEST DATA — NOT AN
EXPERIMENT RESULT"`).

## 7. What was checked locally (no GPU run)

- Syntax compile of `experiment_cl_02_sg_dose_02.py` → **OK** (Python 3.15.2,
  in-memory `compile`, no `.pyc` written).
- `--dry-run` → **SELF-TEST PASS (23 checks)** on synthetic data, no
  torch/GPU/model. Exercises: 4 skills / 3 exact alphas / 48 cells / 480 dose
  evals / 40 baseline evals; 16 edges (4 self) and 6 unordered pairs; 3 doses
  per edge; dose-average and worst-dose arithmetic; gains/losses = delta;
  planted passing cycle and planted defeat at 0.65 both behave correctly;
  gate requires both directions; exactly 2 pre-registered candidates;
  no fresh confirmation / no cycle claim.
- `--state-check` → values reported in §4: host cache absent, torch absent
  locally, gcc `/usr/bin/gcc`, four task lengths 10/10/10/10, all three
  verifier hashes match, v4.7 repo cascade present and pinned-match
  (`99efe3bc…`), `/tmp` v4.7 copy absent, v4.12 reconstructed present with
  3/4 active members different (sparse only identical).
- A fake-torch/tokenizer test of the greedy helper confirmed per-task
  booleans, left padding, 10 verifier calls and the W300 generate arguments.
- **Not done:** no GPU, no HF download, no model inference, no CL-02 result;
  no existing files were modified. Only the script + design doc + optional
  result-schema note were created.

## 8. Interpretation limits fixed in advance

- These are reused 10-task panels, not a fresh holdout. This is an
  exploratory dose sweep; the queue requires fresh-panel replication (CL-05)
  before calling a positive a cycle or making any strong claim.
- Greedy only, one deterministic decode per task/cell (single seed recorded).
  No BO4, no repeat seeds, no confidence interval pre-registered for the
  gate; a 1-task delta is coarse (10%).
- Δ is a **zero-shot adjacency** measurement (mount prior, no target
  training), not tuition / learning cost.
- The verdict is conditional on the recorded host, task-source, cascade and
  verifier hashes, greedy decoding, and the pre-registered α values. Do not
  generalize to other models/panels/decoding/verifiers.
- The gate is the ticket's fixed rule; no other statistic (e.g. best α,
  after-the-fact tests) may be substituted after outcomes are seen. All
  doses and all pairs are reported, and defeats are part of the record.

## 9. Output schema (short)

See `docs/soma-journal/CL_02_SG_DOSE_RESULT_SCHEMA.md`. Top level of a GPU
result: `experiment`, `schema` = `soma.cl02.sg_dose_02.v1`, `dry_run:false`,
`status`, `created_utc`, `host`, `host_revision`, `seed`, `device`, `protocol`,
`verifiers`, `cascade`, `host_state`, `preflight`, `baseline`, `cells` (48
entries with per-task `greedy[10]`, `greedy_total`, `delta`, gains/losses and
`seed`), `summary` (`edges`, `pairs`, `pre_registered_candidates`, `overall`),
`elapsed_s`, `notes`. The per-edge `by_alpha[*].delta` and
`defeat_alphas` are the full per-dose record. `summary.pairs[*].gate` is the
pre-registered gate; `verdict` is the pass/fail label defined in §3.
