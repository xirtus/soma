# Qwen3-1.7B × Soma Clean Bench v1 dev-only dry-run kit (UNRUN)

Design/status: **DRAFT, UNRUN, CPU-only design.** No GPU, weights, server or eval were
touched while producing these files. This kit is a **dev-only harness dry run** on
`evals/tasks/clean-v1-dev` at commit `585e3c5`; it is **not a capability claim** and must
never be presented as a public/hidden split score.

Preregistration (read first):
[docs/soma-journal/SOMA_CLEAN_BENCH_V1_QWEN3_1P7B_DEV_DRYRUN_PREREG_2026-12-22.md](/Users/xmacbookm5/Projects/soma/docs/soma-journal/SOMA_CLEAN_BENCH_V1_QWEN3_1P7B_DEV_DRYRUN_PREREG_2026-12-22.md)
and its [protocol JSON](/Users/xmacbookm5/Projects/soma/docs/soma-journal/SOMA_CLEAN_BENCH_V1_QWEN3_1P7B_DEV_DRYRUN_PROTOCOL_2026-12-22.json).

## Files

| file | role |
|---|---|
| `qwen3_cleanbench_protocol.py` | frozen constants, pure request validation, self-test; never imports torch on import |
| `serve_qwen3_1p7b.py` | T4-only FastAPI/uvicorn OpenAI-compatible `/v1/chat/completions` shim around the pinned HF snapshot, bitsandbytes NF4, `enable_thinking=False`, greedy |
| `run_cleanbench_v1_dev_dryrun.sh` | fail-closed orchestration: manifest + digest + deps + T4 + sandbox → server → `/healthz` → ping → exact `soma-eval run` → receipt |
| `check_dev_report.py` | validates report invariants and writes `DEV_ONLY_RECEIPT.json`; never edits `report.json` |
| `REVIEW_585E3C5_SHA256SUMS` | SHA-256 of the 283 frozen `evals/soma_evals/` + `evals/tasks/clean-v1-dev/` files |

## Pin (frozen)

- Reviewer tree: `clean-bench-v1-review` at
  `585e3c5311dddb6c10d87c645cc1dc87749b5ab1`; dev suite hash
  `blake3:847d3bd684931897da19661be1c844e20cb2523d225537e86d1ff330cb2d47e3` (32 tasks).
- Model: `Qwen/Qwen3-1.7B`, HF revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`,
  bitsandbytes 4-bit NF4, double quant, FP16 compute, SDPA, device cuda:0.
- Sampling: temperature 0.0 (greedy), seed 0, max_tokens 2048, samples 1, jobs 1,
  request-timeout 1800 s, `--sandbox linux` (must resolve to `unshare-net+landlock`,
  network false, writes workdir).
- Endpoint: `http://127.0.0.1:8123/v1`; response `model` is
  `Qwen/Qwen3-1.7B@70d244cc86ccca08cf5af4e1e306ecf908b1ad5e+bitsandbytes-4bit-nf4`,
  recorded as `ext.soma_evals.served_model`.

## Staging on the T4

The T4 is expected to be a Colab T4. Nothing below was run here.

```bash
# 1. review tree at 585e3c5 (use git archive/clone so the 283 files are exact)
git -C /Users/xmacbookm5/Projects/soma/soma-repo archive \
  origin/clean-bench/v1 --prefix=clean-bench-v1-review/ \
  | ssh <t4> 'tar -x -C /content'
# or copy clean-bench-v1-review from the Mac; copy this script directory too
#    -> /content/soma-scripts/qwen3_cleanbench

# 2. on the T4, in the Colab kernel env:
python3 -m pip install 'transformers>=4.51' accelerate bitsandbytes fastapi uvicorn blake3
# torch+CUDA is expected from the image; verify torch.cuda.is_available().
# Rust:
curl https://sh.rustup.rs -sSf | sh -s -- -y --profile minimal && . "$HOME/.cargo/env"
# Optional, so soma-eval schema-checks the report instead of skipping it:
python3 -m pip install -e /content/clean-bench-v1-review/packages/soma-contract

# 3. preflight only first (no server, no model load—packages are imported only)
cd /content/clean-bench-v1-review
SOMA_REVIEW_DIR=$PWD SOMA_PREFLIGHT_ONLY=1 \
  bash /content/soma-scripts/qwen3_cleanbench/run_cleanbench_v1_dev_dryrun.sh

# 4. the single pre-registered dev run
SOMA_REVIEW_DIR=$PWD \
SOMA_DRYRUN_OUT=/content/soma-cleanbench-qwen3-1p7b-dev-20261222 \
  bash /content/soma-scripts/qwen3_cleanbench/run_cleanbench_v1_dev_dryrun.sh
```

The wrapper refuses to overwrite a non-empty `OUT_DIR`; use a fresh directory per attempt.
The default endpoint path can be changed with `SOMA_PORT`. The preflight-only path runs
`list`, manifest checks, dependency imports, GPU check and the sandbox probes, then exits
without loading the model.

## Manual equivalent (two terminals)

Server:

```bash
CUDA_VISIBLE_DEVICES=0 python3 /content/soma-scripts/qwen3_cleanbench/serve_qwen3_1p7b.py \
  --host 127.0.0.1 --port 8123
```

Eval, from `/content/clean-bench-v1-review`:

```bash
python3 -m evals.soma_evals run \
  --suite-dir evals/tasks/clean-v1-dev \
  --endpoint http://127.0.0.1:8123/v1 \
  --model Qwen/Qwen3-1.7B \
  --out /content/soma-cleanbench-qwen3-1p7b-dev-20261222/report.json \
  --temperature 0.0 --seed 0 --max-tokens 2048 --samples 1 \
  --jobs 1 --request-timeout 1800 --sandbox linux \
  --transcripts /content/soma-cleanbench-qwen3-1p7b-dev-20261222/transcripts
python3 /content/soma-scripts/qwen3_cleanbench/check_dev_report.py \
  --report /content/soma-cleanbench-qwen3-1p7b-dev-20261222/report.json \
  --receipt /content/soma-cleanbench-qwen3-1p7b-dev-20261222/DEV_ONLY_RECEIPT.json
```

## CPU-only checks (safe to run anywhere; no torch needed)

```bash
python3 scripts/qwen3_cleanbench/qwen3_cleanbench_protocol.py      # pure protocol self-test
python3 scripts/qwen3_cleanbench/serve_qwen3_1p7b.py --self-test  # same; imports no torch
python3 scripts/qwen3_cleanbench/serve_qwen3_1p7b.py --help
bash -n scripts/qwen3_cleanbench/run_cleanbench_v1_dev_dryrun.sh
```

## Report identity caveat (important)

`soma-eval` only knows `--split public|hidden`; with `--suite-dir` and default flags it writes
`suite.id = "soma-coding"` and `suite.visibility = "public"` even for this dev split. That is
a runner labelling limitation. Do not edit the report; the companion `DEV_ONLY_RECEIPT.json`
(`dev_only=true`, `capability_claim=false`) plus the dev suite hash are the dev-only
identity. The run is valid only if the checker passes and there are no endpoint/infra
failures. Pass rate is a diagnostic, never a capability claim.
