# Soma Clean Bench v1 — Qwen3-1.7B dev-only harness dry run (PREREG, DRAFT, UNRUN)

**Status (2026-12-22): DRAFT, UNRUN. CPU design only.** No GPU was allocated, no Qwen
weights were downloaded or loaded, no endpoint was started, and no eval was executed while
writing this. The only executed work was read-only/CPU: reading the runner, `run --help`,
`list` + suite digest, hashing, and fetching the pinned HF `config.json` /
`tokenizer_config.json` / `generation_config.json` metadata. Network was used only for that
metadata, not for weights.

**This is a dev-only harness dry run, not a capability claim.** It tests whether the frozen
Soma Clean Bench v1 runner can talk to one pinned, quantized Qwen3-1.7B endpoint, score its
replies on `evals/tasks/clean-v1-dev`, and write a valid report. There is no capability
hypothesis, no gate threshold, no Soma arm, no training, and no model ranking. Even a clean
run cannot be cited as Qwen3-1.7B, Qwen3, or Soma capability evidence.

## 0. What the single readout is

| | |
|---|---|
| **Primary (harness) question** | Did the unchanged runner get an answer for all 32 dev tasks from the pinned Qwen3-1.7B NF4 server, verify each reply, and write a report with the frozen suite hash and full Linux sandbox? |
| **Secondary (descriptive only)** | The report's `metrics.pass_rate`, per-kind (all `implement`) and failure classes for this exact NF4 configuration. Diagnostic only. |
| **Decision threshold** | None. No `--min-pass-rate`. No pass/fail gate. |
| **Status after success** | `VALID DEV-ONLY HARNESS DRY RUN` (companion receipt `dev_only=true`, `capability_claim=false`). |
| **Forbidden uses** | Capability/benchmark claim, leaderboard or public/hidden split comparison, model-quality ranking, training/tuning, submitting to the hub as a normal split report. |

One pre-registered dev pass. If infrastructure forces a rerun, use a fresh output directory
and report every attempt; do not select the better pass rate.

## 1. Frozen inputs

- **Review tree:** `clean-bench-v1-review`, detached at
  `585e3c5311dddb6c10d87c645cc1dc87749b5ab1` (`origin/clean-bench/v1`, commit
  "evals: Soma Clean Bench v1 dev split and a verifier gate against fake test output").
- **Byte identity:** `scripts/qwen3_cleanbench/REVIEW_585E3C5_SHA256SUMS` — SHA-256 over all
  283 files under `evals/soma_evals/` and `evals/tasks/clean-v1-dev/` (no `__pycache__`).
  The wrapper verifies all 283 before doing anything.
- **Suite:** `evals/tasks/clean-v1-dev`, 32 tasks (`cb1-dev-01-digit-sum` …
  `cb1-dev-32-window-max`), all `kind = implement`, all `verify.type = cargo_test`,
  timeout 120 s, `cargo_args = ["--tests"]`, three expected tests each,
  `forbid_idents` on every task, editable file only `src/lib.rs`, no context files.
  Prompt sizes 1,104–1,378 characters (median 1,217); editable files 76–105 bytes.
  **Suite hash: `blake3:847d3bd684931897da19661be1c844e20cb2523d225537e86d1ff330cb2d47e3`.**
- **Runner:** `soma_evals` 0.1.0, prompt format `soma.eval.prompt/v1`, schema
  `soma.eval_report/0.1`. `evals/soma_evals/{client,runner,report,prompt,verify}.py` and all
  tasks are unmodified and covered by the manifest.
- **No subset:** no `--task`, no `--smoke`. All 32 prompts are well under the 12,000-char
  `--smoke` limit, so `--smoke` would add nothing and would only change the suite id to
  `soma-coding-smoke`. `--suite-dir` alone keeps `suite.id = "soma-coding"`.
- **Prompt:** exactly `soma_evals.prompt.build_messages(task)`; unchanged system message and
  file contents. No extra instructions, no hints, no tools, no few-shot examples.
- **Scoring:** unchanged `patch.parse_reply` → `verify.verify` → `cargo test --offline`
  in a fresh copy with hidden tests and the forbidden-identifier gate. `--samples 1`: a
  task passes iff its single reply passes.

Context: the handoff records `soma-eval validate --suite-dir evals/tasks/clean-v1-dev
--jobs 4` as 32/32 valid and the independent mutant check at 242 total / 214 compiled /
206 killed / 8 (likely equivalent) survivors. Those checks were not repeated for this
prereg; they are not part of this dry run's readout.

## 2. Frozen model, quantization, and serving

- **Model:** `Qwen/Qwen3-1.7B` (the post-trained instruction checkpoint), HF revision
  **`70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`** (last modified 2025-07-26), license
  Apache-2.0. `Qwen3ForCausalLM`, config `max_position_embeddings = 40960`, 28 layers,
  16 query / 8 KV heads, tied embeddings, vocab 151,936.
- **Served id (returned in every response):**
  `Qwen/Qwen3-1.7B@70d244cc86ccca08cf5af4e1e306ecf908b1ad5e+bitsandbytes-4bit-nf4`.
  This is what `report.ext.soma_evals.served_model` must equal.
- **Quantization, fixed:** `bitsandbytes`, `load_in_4bit=True`,
  `bnb_4bit_quant_type="nf4"`, `bnb_4bit_use_double_quant=True`,
  `bnb_4bit_compute_dtype=torch.float16`, `bnb_4bit_quant_storage=torch.uint8`,
  `torch_dtype=torch.float16`, `device_map={"": 0}`, `attn_implementation="sdpa"`.
  No adapters, no weight merging, no unquantized comparison. Results apply to **this NF4
  configuration only**, not to BF16/FP16 Qwen3-1.7B.
- **Server:** `scripts/qwen3_cleanbench/serve_qwen3_1p7b.py`, one FastAPI/uvicorn process, one
  model load, GPU request handling serialized behind one lock. Binds `127.0.0.1:8123` by
  default, no API key. Implements `POST /v1/chat/completions` (the only route
  `soma_evals.client.chat` uses), `GET /healthz`, `GET /v1/models`.
- **Chat template, fixed:** `tokenizer.apply_chat_template(messages, tokenize=False,
  add_generation_prompt=True, enable_thinking=False)`. The pinned template contains the
  `enable_thinking is false` branch (empty `<think>` block in the prompt); default Qwen3
  thinking mode is therefore not used. The shim's only postprocessing is decode with
  `skip_special_tokens=True` and, as defence in depth, removal of a leading *complete*
  `<think>…</think>` block. It never edits or extracts code from the reply.
- **Strict request contract:** only `temperature=0.0`, `seed=0`, `max_tokens=2048`,
  `stream=false`, `n=1` are accepted (`--no-enforce-protocol` / `--allow-sampling` exist
  for other work, but are not this protocol). Anything else gets HTTP 400, the runner ends
  with an endpoint error, exits non-zero and writes no report.
- **Why not vLLM:** this is 32 short prompts, so throughput is not needed. vLLM adds a large
  install/version surface on a Colab T4 (sm75 attention-backend compatibility), and the
  stock OpenAI route cannot use this client's request shape to set the Qwen3
  `enable_thinking` template flag. The small shim makes the template choice, quantization
  settings, served-model identity and health metadata explicit.
- **Why not BF16/FP16:** the pre-registered object is a 4-bit T4-serving harness;
  bitsandbytes NF4 with FP16 compute is the chosen quantized route (T4 has no fast BF16).

## 3. Frozen eval protocol (exact `soma-eval run` invocation)

From the review worktree root, with the server above listening on loopback port 8123:

```bash
python3 -m evals.soma_evals run \
  --suite-dir evals/tasks/clean-v1-dev \
  --endpoint http://127.0.0.1:8123/v1 \
  --model Qwen/Qwen3-1.7B \
  --out /content/soma-cleanbench-qwen3-1p7b-dev-20261222/report.json \
  --temperature 0.0 \
  --seed 0 \
  --max-tokens 2048 \
  --samples 1 \
  --jobs 1 \
  --request-timeout 1800 \
  --sandbox linux \
  --transcripts /content/soma-cleanbench-qwen3-1p7b-dev-20261222/transcripts
```

| Setting | Frozen value | Why / note |
|---|---|---|
| model request name | `Qwen/Qwen3-1.7B` | server accepts it and returns the provenance-decorated served id |
| temperature | **0.0** | `do_sample=false`, greedy; one answer per task |
| seed | **0** | runner sends `seed + k` per sample; with `samples=1` it is always 0. Recorded in report; inert under greedy |
| max_tokens | **2048** | covers a full `src/lib.rs` reply after thinking is disabled; prompt + 2048 ≤ 40960 cap; reaching the cap is a normal `no_patch`/other failure, not infra |
| samples | **1** | one reply per task; no best-of-N, no resampling, no repair turn |
| jobs | **1** | strict serial order; one in-flight request, no interleaved CUDA work |
| request-timeout | **1800 s** | unchanged runner per-request timeout |
| retry | runner `_chat_retry`, 3 identical attempts on `EndpointError` | no prompt feedback; any endpoint error remaining → non-zero exit, no report, not a 0% score |
| sandbox | **`linux`** (not `auto`, not `none`) | must resolve to `unshare-net+landlock`, `network=false`, `writes=workdir`; abort otherwise |
| split label | default (no `--split`) | with `--suite-dir`, runner records `visibility="public"` — see §6 |
| min pass rate | not passed | no gate |
| output | fresh `OUT_DIR/report.json` + `OUT_DIR/transcripts/` | transcripts never enter the report |

No other flags. The exact command is written by the wrapper to `OUT_DIR/command.txt`;
`OUT_DIR/versions.txt`, `healthz.json`, `suite_list.txt`, `server.log`, `run.stdout`,
`run.stderr` and `chat_ping.json` are kept beside it.

### T4 orchestration wrapper (starts the server, preflights, runs, checks)

Staging (after copying the review worktree at 585e3c5 and
`scripts/qwen3_cleanbench/` to the T4):

```bash
cd /content/clean-bench-v1-review
export SOMA_REVIEW_DIR=$PWD
export SOMA_DRYRUN_OUT=/content/soma-cleanbench-qwen3-1p7b-dev-20261222
bash /content/soma-scripts/qwen3_cleanbench/run_cleanbench_v1_dev_dryrun.sh
# checks only, no model load / generation:
SOMA_PREFLIGHT_ONLY=1 bash /content/soma-scripts/qwen3_cleanbench/run_cleanbench_v1_dev_dryrun.sh
```

The wrapper: (1) verifies all 283 manifest hashes and HEAD if git is present; (2) runs
`list` and checks the 32-task digest; (3) checks Python ≥3.11, `blake3`, torch/CUDA,
transformers, bitsandbytes, accelerate, FastAPI, uvicorn, cargo and rustc; (4) requires the
GPU name to contain T4 and capability (7,5); (5) requires `unshare -rn true` and
`verify.sandbox("linux")` to be exactly `unshare-net+landlock`, network false, writes
workdir; (6) refuses a non-empty `OUT_DIR`; (7) starts the server, waits for `/healthz`,
checks model/revision/quantization/`enable_thinking=false`; (8) sends one non-eval
`client.chat` ping ("Reply with exactly: OK"); (9) runs the exact command above; (10)
requires exit 0 + report and runs `check_dev_report.py`, which writes
`DEV_ONLY_RECEIPT.json`. Any failure aborts; the `--sandbox none` fallback is forbidden.

Suggested T4 setup (not performed here): `python -m pip install blake3 'transformers>=4.51'
accelerate bitsandbytes fastapi uvicorn` (torch CUDA is expected from the image), Rust via
rustup, and optionally `python -m pip install -e packages/soma-contract` so
`soma-eval`'s schema check is not skipped.

## 4. Preflight gates before any generation

1. Manifest (283 files) matches; suite `list` prints exactly
   `32 tasks, suite hash blake3:847d…47e3`.
2. `python -m evals.soma_evals run --help` succeeds and imports `blake3` (Python ≥3.11);
   cargo and rustc exist.
3. CUDA T4 visible; spec supports bitsandbytes NF4; server loads the *pinned* snapshot.
4. Server `/healthz` agrees on model id, revision, served id, quantization, thinking off.
5. `unshare -rn true` and the Landlock probe both pass; the resolved sandbox is exactly the
   frozen one. If not, **stop**; do not quietly use `auto`/`none`.
6. A fresh `OUT_DIR`; no existing report is overwritten. Server is loopback only, no key.

## 5. Validity, stop rules, readout

After the run, `check_dev_report.py` accepts only if:

- `schema == "soma.eval_report/0.1"`, `suite.id == "soma-coding"`,
  `suite.version == "0.1.0"`, `suite.hash == 847d…47e3`, `suite.tasks == 32`, 32 unique
  `cb1-dev-*` rows, prompt format v1, runner 0.1.0;
- `target.model == "Qwen/Qwen3-1.7B"`; `target.sampling == {temperature: 0.0, seed: 0,
  max_tokens: 2048, samples: 1}`;
- `environment.sandbox == {kind: "unshare-net+landlock", network: false}` and
  `ext.soma_evals.sandbox_writes == "workdir"`;
- `ext.soma_evals.served_model == ["Qwen/Qwen3-1.7B@70d244…+bitsandbytes-4bit-nf4"]`;
- `ext.soma_evals.total == 32`, `passed` in range, and **no `endpoint_error` or
  `infra_error`** outcomes.

If any check fails, or if `soma-eval` exits non-zero, there is **no valid readout** (the
runner deliberately writes no report on endpoint failure). Fix infra and rerun into a fresh
`OUT_DIR`; report all attempts. If a valid run has a report, report its pass rate and
failure classes as diagnostics, with the explicit label **dev-only harness dry run, not a
capability claim**. Do not tune prompts, seeds, quantization or task selection after seeing
it.

## 6. Runner label caveat (must be carried with every copy)

`soma-eval` has only `--split public|hidden` and no dev visibility
(`evals/soma_evals/__main__.py`: `meta = {... "visibility": a.split}`; default `a.split =
"public"`). Therefore this `--suite-dir` run writes `suite.id = "soma-coding"` and
`suite.visibility = "public"` even though it is a dev split. That is a **runner labelling
limitation**, not a publication or claim. Do not edit the report to add fields. The binding
dev identity is the dev suite hash plus the companion `DEV_ONLY_RECEIPT.json`
(`dev_only=true`, `capability_claim=false`) and this prereg. Never present the report as a
public- or hidden-split score or compare it to a different suite hash.

## 7. Blockers / unresolved before the run

1. **T4 sandbox support is unmeasured.** No journal evidence found for unprivileged
   `unshare -rn` or Landlock on the Colab T4. Both must pass the preflight, or the run
   aborts. Without full `unshare-net+landlock` (writes=workdir), this protocol does not run.
2. **T4 environment is not pinned.** A fresh Colab T4 may lack a Rust toolchain (previous
   sessions had to install rustc), blake3 and the serving packages. Installing is expected;
   versions actually used must be recorded in `versions.txt`.
3. **bitsandbytes NF4 on T4 (sm75, FP16 compute) is unverified here.** If the load or
   kernels fail, stop; changing quantization/serving invalidates this protocol.
4. **`soma_contract` is not installed in the review venv** (checked), so `soma-eval`
   writes the report without schema validation (it prints "not schema-checked"). Install
   `packages/soma-contract` on T4 if schema validation is required; record whether it ran.
5. **Report visibility cannot say `dev`** (public|hidden only): use the companion receipt
   and the dev suite hash, never publish as a normal split score.
6. **Qwen3 thinking default.** The pinned template supports `enable_thinking=False`;
   the shim forces it. A transformers/template mismatch must fail preflight, not silently
   change the protocol.
7. **Git metadata may not survive staging.** The wrapper then relies on the SHA-256
   manifest and suite digest (same tree identity) and says so in its log.

## 8. Rough estimate (no GPU used to measure)

- Model snapshot ~4 GB BF16 on disk (first download ~1–5 min in Colab; load ~1–3 min).
- NF4 greedy generation on T4: assume ~20–40 tok/s batch-1; 32 tasks × ~200–800 output
  tokens ≈ ~5–20 min; worst case 32 × 2048 tokens ≈ ~30–55 min.
- 32 fresh dependency-free `cargo test` builds serially: ~3–15 min (host vCPUs vary).
- **~15–45 min wall after setup; allow up to ~60 min; one T4 session slot; setup/installs
  another ~5–15 min once.** These are estimates, not measurements.

## 9. Files (new; existing code untouched)

| file | role |
|---|---|
| [SOMA_CLEAN_BENCH_V1_QWEN3_1P7B_DEV_DRYRUN_PREREG_2026-12-22.md](/Users/xmacbookm5/Projects/soma/docs/soma-journal/SOMA_CLEAN_BENCH_V1_QWEN3_1P7B_DEV_DRYRUN_PREREG_2026-12-22.md) | this prereg |
| [SOMA_CLEAN_BENCH_V1_QWEN3_1P7B_DEV_DRYRUN_PROTOCOL_2026-12-22.json](/Users/xmacbookm5/Projects/soma/docs/soma-journal/SOMA_CLEAN_BENCH_V1_QWEN3_1P7B_DEV_DRYRUN_PROTOCOL_2026-12-22.json) | machine-readable frozen protocol |
| [qwen3_cleanbench_protocol.py](/Users/xmacbookm5/Projects/soma/scripts/qwen3_cleanbench/qwen3_cleanbench_protocol.py) | frozen constants + pure request/response helpers + self-test |
| [serve_qwen3_1p7b.py](/Users/xmacbookm5/Projects/soma/scripts/qwen3_cleanbench/serve_qwen3_1p7b.py) | T4-only OpenAI-compatible Qwen3-1.7B NF4 shim |
| [run_cleanbench_v1_dev_dryrun.sh](/Users/xmacbookm5/Projects/soma/scripts/qwen3_cleanbench/run_cleanbench_v1_dev_dryrun.sh) | preflight → server → exact eval → receipt wrapper |
| [check_dev_report.py](/Users/xmacbookm5/Projects/soma/scripts/qwen3_cleanbench/check_dev_report.py) | post-run validity checks + `DEV_ONLY_RECEIPT.json` |
| [REVIEW_585E3C5_SHA256SUMS](/Users/xmacbookm5/Projects/soma/scripts/qwen3_cleanbench/REVIEW_585E3C5_SHA256SUMS) | SHA-256 manifest of the frozen 283 review files |
| [README.md](/Users/xmacbookm5/Projects/soma/scripts/qwen3_cleanbench/README.md) | staging + commands + non-claims |
