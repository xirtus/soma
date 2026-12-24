# mlx-recover (Fnords)

A headless, declarative model refinery targeting **Apple Silicon Metal** for fast local GPU runs (and **Linux CPU-only** for tests). A YAML recipe drives a chain of stages that shrink an MLX model, win back the quality that was lost, prove it with gates, and emit an unfused adapter as a `.craft` bundle (see [`CONTRACT.md`](../../CONTRACT.md)).

For cross-platform recipe execution, gates, `.craft` packaging, receipts, and REAP pruning with zero Python dependency, see [`crates/fnords-rs`](../../crates/fnords-rs/README.md). For NVIDIA CUDA (A100-SXM4-80GB, L4, Tesla T4) large-model quantization sweeps (`Qwen2.5-Coder-3B` through `32B`), see the PyTorch/CUDA workflows in `colab-soma`.

```
fnords plan   recipes/granite-1b-a400m-reap.yaml   # validate, show what each stage reads (no MLX needed)
fnords run    recipes/granite-1b-a400m-reap.yaml   # run; finished stages are skipped on re-run
fnords status recipes/granite-1b-a400m-reap.yaml -v  # per-stage status and metrics
```

`recipes/release-qwen3-0.6b.yaml` and `release-qwen3-1.7b.yaml` are the default recipe on public inputs
only; start from those ([quickstart](../../docs/QUICKSTART.md)). `fnords export <recipe> --repo-id YOU/NAME --out DIR`
writes a finished run as two publishable folders: the quantized base with a model card, and the craft
re-pinned to the base as published (the card is part of the base's tree hash).

Other commands: `fnords calib <dirs> --out calib.jsonl` builds calibration text from your own
repositories (nothing leaves the machine), and `fnords compare <recipe>` prints one row per gate
(size, perplexity ratio, KL, agreement, peak memory) so branches of a recipe can be judged
against each other.

## Always compare against plain 4-bit

A recipe is only a win if it beats uniform 4-bit (with DWQ) at equal or smaller size. The first
hand-written recipe here did not: on Qwen3-0.6B it reached perplexity ratio 1.15 at 5.25 bits per
weight after DWQ and LoRA, while plain 4-bit plus DWQ reached 1.06 at 4.5 bits. The cause was
bit placement by guesswork (8-bit embeddings, every MLP at 3 bits). `recipes/compare-qwen3-0.6b.yaml`
runs the baselines and the sensitivity-planned variants off one teacher dump; copy its shape.

Measured with that recipe (Qwen3-0.6B, 16 GB MacBook, held-out test split, 1500 calibration rows;
24 stages in 15 minutes, peak RSS 2.3 GiB; raw output in `docs/macq/fnords-compare-qwen3-0.6b/`):

| Variant | bits/weight | MB | ppl ratio | KL | top-1 |
|---|---|---|---|---|---|
| uniform 4-bit | 4.50 | 336 | 1.132 | 0.202 | 0.797 |
| uniform 4-bit + DWQ | 4.50 | 336 | **1.052** | 0.126 | 0.839 |
| planned 3/5-bit | 4.50 | 335 | 1.197 | 0.289 | 0.750 |
| planned 3/5-bit + DWQ | 4.50 | 335 | 1.085 | 0.172 | 0.812 |
| planned 3/4-bit + DWQ | 4.00 | 298 | **1.152** | 0.252 | 0.773 |
| planned 3/4-bit + DWQ + LoRA | 4.15 | 309 | 1.107 | 0.210 | 0.793 |
| uniform 3-bit (group 32) + DWQ | 4.00 | 298 | 1.332 | 0.426 | 0.707 |
| uniform 3-bit + DWQ | 3.50 | 261 | 1.597 | 0.613 | 0.655 |
| uniform 4-bit + DWQ + LoRA | 4.84 | 361 | **1.031** | 0.104 | 0.850 |
| planned 3/5-bit, embeddings at 4 + DWQ | 4.50 | 336 | 1.081 | 0.184 | 0.805 |
| planned 3/4-bit, embeddings at 4 + DWQ | 4.13 | 308 | 1.150 | 0.258 | 0.772 |
| planned 3/4-bit, embeddings at 4 + DWQ + LoRA | 4.26 | 318 | 1.107 | 0.221 | 0.789 |

What this says for a model of this size:

- At 4.5 bits the measured plan loses to plain 4-bit, and pinning the embedding table at 4 bits
  does not change that (1.081 against 1.085). First-order sensitivity is not a good enough signal
  to beat uniform 4-bit here.
- Below 4.5 bits the plan wins clearly: at the same 298 MB the planned mix reaches 1.15 where
  uniform 3-bit reaches 1.33.
- The best quality is plain 4-bit + DWQ + an unfused LoRA on every quantized layer: 1.031 for
  25 MB of adapter. Sizes with LoRA count the adapter.

The second block of rows comes from the "round 2" stages (`docs/macq/fnords-compare-qwen3-0.6b-r2/`).

The same comparison on Qwen3-1.7B (`recipes/compare-qwen3-1.7b.yaml`, 36 minutes on the same
MacBook, one process per stage, calibration without the eval sources; raw output in
`docs/macq/fnords-compare-qwen3-1.7b-clean/`) gives the same ranking, with every gap smaller:

| Variant | bits/weight | MB | ppl ratio | KL | top-1 |
|---|---|---|---|---|---|
| uniform 4-bit | 4.50 | 968 | 1.057 | 0.162 | 0.823 |
| uniform 4-bit + DWQ | 4.50 | 968 | 1.015 | 0.106 | 0.866 |
| uniform 4-bit + DWQ + LoRA | 4.69 | 1008 | **1.004** | 0.089 | 0.875 |
| planned 3/5-bit + DWQ | 4.50 | 968 | 1.056 | 0.153 | 0.842 |
| planned 3/4-bit + DWQ | 4.00 | 860 | 1.112 | 0.218 | 0.810 |
| planned 3/4-bit + DWQ + LoRA | 4.08 | 879 | 1.062 | 0.177 | 0.832 |
| uniform 3-bit (group 32) + DWQ | 4.00 | 861 | 1.215 | 0.356 | 0.762 |

So the default recipe is uniform 4-bit, then DWQ, then an unfused LoRA: on 1.7B that is within
0.4% of the float model's perplexity at under a third of its size. Use `plan_bits` only when the
target is below 4.5 bits per weight. Scoring the float model peaked at 12.7 GB, the quantized
stages at 6.5 to 7.2 GB.

Perplexity is not task quality. On the coding eval gate (thinking off, 21 smoke tasks) these clean
1.7B builds still fail on build rate: the float teacher builds 0.429 of the tasks, 4-bit + DWQ +
LoRA 0.333, and the planned 4.0-bit build + LoRA 0.095. Gate on a task suite before trusting a build.

The Qwen3-0.6B tables above calibrated on every repository on the machine, including the sources
the eval tasks come from. Their perplexity ranking stands (it is measured against the teacher on a
held-out split), but do not gate code loss on such builds. Keep eval sources out of calibration
with `fnords calib <dirs> --skip '<glob>'`, as `macq/fnords-compare-qwen3-1.7b-clean.sh` does and
audits.

## Scope

Fnords does the model surgery that general fine-tuning tools do not: per-layer mixed-bit MLX
quantization, MoE expert pruning, disk-backed teacher distillation, verifier gates and `.craft`
emission. It is not a fine-tuning UI, dataset builder, chat app or local API server. For ordinary
LoRA/SFT training, serving and model browsing use Unsloth Studio or `mlx_lm.lora` directly; the
adapter they produce can be gated and packaged here. Every stage is a thin layer over `mlx-lm`
(`quantize_model`, `dwq_quantize`, `linear_to_lora_layers`), not a reimplementation.

## Stages

| Stage | What it does |
|---|---|
| `quantize_mixed` | Quantizes with ordered per-layer rules (`match` glob or `re:` regex on the module path, `bits`, `group_size`, `skip`). First match wins. Writes `layer_bits.json`. |
| `plan_bits` | Measures each layer's sensitivity against the teacher dump and spends a size budget (`target_bpw`) on the layers that gain most. `quantize_mixed: {bit_plan: <id>}` then uses it. |
| `reap_prune` | REAP expert pruning for MoE models: saliency = mean of router probability times expert output norm over calibration tokens; the weakest experts and their router rows are removed. Works before or after quantization. |
| `teacher_dump` | Runs the float teacher once and stores top-k logits per batch on disk (same layout as `mlx_lm.dwq --target-dir`), so teacher and student never share memory. |
| `recover_dwq` | `mlx-lm` DWQ: tunes quantization scales and biases against the teacher dump. |
| `recover_lora` | Trains LoRA only on layers at or below `max_bits`, against the teacher dump. Never fused: the base stays byte-identical and the adapter loads with stock `mlx_lm.load(model, adapter_path=...)`. |
| `validate_gate` | Measures perplexity, KL and top-1 agreement with the teacher on a held-out split. `suite:` serves the model and runs a task suite under the shared verifier contract (see below). Missing a threshold stops the run. |
| `package` | Writes `<name>.craft/` (soma.craft/0.2) with the adapter, the recipe and all stage metrics, and `base.json` with the tree hash of the quantized base. Refuses unless a gate passed on exactly the model and adapter being shipped. When that gate ran the eval suite against a baseline gate that also ran it, writes a self-attested `receipts/<suite>.self.json` naming both reports' hashes. |

### Gating on the coding eval suite

```yaml
- {stage: validate_gate, id: gate_base, suite: {evals: smoke}}
# ... quantize, recover ...
- {stage: validate_gate, id: gate_final, baseline: gate_base, suite: {evals: smoke, min_delta: 0.0, max_regression: 0.05}}
```

`evals: smoke` (or `full`) runs `evals/soma-eval run --smoke --jobs 1 --max-tokens 2048` from this
repo (found by walking up from the working directory, or set `SOMA_EVALS=<repo>/evals`) against the
served model; needs cargo and `pip install blake3`. `cmd:` runs any other command that writes a
`soma.eval_report` instead. `server:` is `mlx_lm` (default, serves the adapter too), `zebra`
(`zebra serve <model>`, binary from `ZEBRA_BIN`; the model must be a file Zebra loads, and adapters
are not served yet) or an argv with `{model}` `{port}` `{adapter}`; `FNORDS_SERVER` overrides it.
The gate records `suite/<metric>`, `suite_hash` and `eval_report_hash` (the report's content hash,
the same value a receipt's `results.candidate_report` holds), so the craft's `ext.fnords.gates`
and its receipt both point at the exact report. A failed suite command or dead server is an error,
never a score of zero. Example: `recipes/eval-gate-qwen3-0.6b.yaml`.

`tests/test_eval_gate.py` checks this on the tiny model in CI: a candidate whose weights were wiped
is rejected and stops the run, a 4-bit candidate passes and is packaged with a receipt. The server
there is `tests/oracle_server.py`, which answers with each task's reference solution only when the
served weights match the base model's logits; everything after the answer (patch parsing,
`cargo test` of the hidden tests, the report) is the real runner. No model small enough for CI can
write these fixes, so the test proves the wiring, not a model's skill.

Safety rules built in: a recovery stage that makes KL worse passes its input through unchanged
(DWQ) or discards its adapter (LoRA); a threshold on a metric that was not measured fails; a
teacher dump is fingerprinted to the exact calibration batches and refuses to be used with others.

## Calibration sources (repo text is the default; code is opt-in)

`data.calib` builds `data.path` on the first run: `kind: repos` (text of your own repositories, the
default and the better choice so far) or `kind: code` (Rust shaped like the eval prompts from
`data/calib_docs.py`: generated tasks with answers, plus starting files of public tasks the gate does
not score; never a scored task, a task from the same crate, a solution or the hidden split), with an
optional `mix` of both. `data.heldout` names text no source sees; gates then report `heldout_kl` and
`heldout_ppl_ratio`. `suite: {run: false, code_nll: true}` measures the loss on the eval fixes
without serving or generating. Rust (`fnords calib`, fnords-rs) writes the same bytes.

Skip `evals/tasks/*` when calibrating on this repository: it holds the eval answers, and earlier
repo-text calibrations of it leaked the smoke tasks' reference solutions into code-loss numbers.

Measured on Qwen3-0.6B (recipes `calib-{repos,code,mix}-qwen3-0.6b.yaml`, raw data in
`docs/macq/f4-calib-qwen3-0.6b/`). Held-out set: Rust from crates/fnords-rs. The negative result:

| size | held-out KL repos / code / mix | code loss ratio repos / code / mix |
|---|---|---|
| u4 + DWQ (4.5 bpw) | **0.131** / 0.152 / 0.137 | 1.054 / 1.052 / **1.049** |
| u4 + DWQ + LoRA (4.84 bpw) | **0.106** / 0.130 / 0.113 | 1.040 / 1.041 / **1.033** |
| u3 g32 + DWQ (4.0 bpw) | **0.479** / 0.536 / 0.499 | 1.469 / **1.418** / 1.429 |

Code calibration fits its own distribution closely but transfers worse to other Rust. It only
clearly helps the eval-fix loss at 3 bits. The mix is the best compromise at 4 bits. One caveat:
the held-out Rust and the repo text come from the same repository, which favours repo text. A fairer
rerun would take held-out code from a repository none of the sources reads (for example Zebra's
`src/`, built with `fnords calib <zebra>/src --out heldout.jsonl`) and point `data.heldout` at it;
the three recipes need no other change.

## Distillery

`fnords distillery handbook|craft` splits an open-weight teacher into checked facts (a `.handbook`)
and distillation data for a `.craft` adapter. Spec, status and caveats: [docs/distillery.md](docs/distillery.md).

## Pruning and quantization are measured separately

They compound, so a single final number hides which one hurt. Put a `validate_gate` after
`reap_prune` (still float) and another after `quantize_mixed`, both with `baseline:` pointing at a
gate on the untouched model. `recipes/granite-1b-a400m-reap.yaml` does this; delete its `reap_prune` stage and re-run in a second
workdir for the quant-only number.

## Install

```
# Apple Silicon
pip install -e packages/soma-contract -e "packages/mlx-recover[mlx,hf,soma]"
# Linux, CPU only (tests)
pip install "mlx[cpu]" mlx-lm && pip install -e packages/soma-contract -e "packages/mlx-recover[soma,dev]"
pytest packages/mlx-recover
```

## What has and has not been run

Tested here (Linux, MLX CPU backend, mlx-lm 0.32.2): the whole pipeline end to end on a tiny random
Qwen3-MoE, including pruning, mixed bits, both recovery stages lowering KL, gate failure, resume,
and a `.craft` that passes `soma_contract.verify_craft_dir`. Those tests prove the mechanics only.

First run on real weights (16 GB M5 MacBook, mlx 0.32.5, all tests passing on Metal), with
`recipes/local-llama3.2-3b-requant.yaml`: Llama-3.2-3B 4-bit as base and teacher, MLPs re-quantized
from 4 to 3 bits. Measured against the 4-bit model on 3,910 held-out tokens:

| Step | bits/weight | perplexity ratio | KL | top-1 agreement |
|---|---|---|---|---|
| 4-bit base | 4.50 | 1.00 | 0 | 1.00 |
| MLPs to 3 bits | 3.84 | 1.26 | 0.279 | 0.755 |
| after DWQ | 3.84 | 1.07 | 0.161 | 0.810 |
| after LoRA | discarded: it raised KL to 0.217, so the adapter was dropped and DWQ's result stands |

That run took about 5 minutes and peaked at 12.9 GB with heavy swap during DWQ.

From a float base, with `recipes/smoke-qwen3-0.6b.yaml` (Qwen3-0.6B, MLPs at 3 bits, the rest at 4,
embeddings at 8), measured against the float model on 3,916 held-out tokens:

| Step | bits/weight | perplexity ratio | KL | top-1 agreement |
|---|---|---|---|---|
| float base | 16 | 1.00 | 0 | 1.00 |
| mixed 3/4/8-bit | 5.10 | 1.47 | 0.583 | 0.675 |
| after DWQ | 5.10 | 1.34 | 0.463 | 0.710 |
| after selective LoRA (unfused, 11 MB) | 5.25 | 1.15 | 0.318 | 0.754 |

Weights went from 1.50 GB to 380 MB. The emitted `.craft` passes `soma-contract verify-craft`.
About 4.5 minutes including the download. The 12.7 GB "peak" of both early runs was the
whole-process footprint (max RSS was only 2.6 GB): MLX's buffer cache was then uncapped and grows
toward the GPU working-set limit whatever the model size, which is why a 0.6B and a 3B model
showed the same figure. See "Memory" below.

The calibration set for both runs was 277 chunks of this repo's own files, so these are working
demonstrations, not benchmarks. LoRA helped with scale 2 and learning rate 2e-5, and hurt with
scale 10 and 1e-4. MoE pruning has not yet run on real weights.

| Recipe | Model | Float teacher | Notes |
|---|---|---|---|
| `recipes/local-llama3.2-3b-requant.yaml` | Llama-3.2-3B, already 4-bit MLX | ~2 GB | no float model needed: re-quantizes MLPs 4 to 3 bits against the 4-bit teacher |
| `recipes/smoke-qwen3-0.6b.yaml` | Qwen3-0.6B | ~1.2 GB | ten-minute smoke test |
| `recipes/granite-1b-a400m-reap.yaml` | Granite 3.1 1B-A400M (MoE, 32 experts) | ~2.7 GB | primary MoE target, every stage including REAP |
| `recipes/qwen3-1.7b.yaml` | Qwen3-1.7B | ~3.4 GB | primary dense target |
| `recipes/qwen3-4b.yaml` | Qwen3-4B | ~8 GB | stretch: close other apps |
| `recipes/later/qwen3-30b-a3b*.yaml` | Qwen3-30B-A3B | ~60 GB | waits for the 256 GB machine |

Only `teacher_dump` and a gate on `base` ever load the float model. A workdir is plain files, so a
teacher dump made on a bigger machine can be copied in and the rest run locally.

The bit rules, learning rates and gate thresholds in every recipe are first guesses, not
tuned values. Known limits: `reap_prune` supports Qwen3-MoE and Granite-MoE blocks
and removes the same number of experts per layer; quantization is affine mode only; `crafts are unsigned.

## Memory

Built to run on a 16 GB machine. What keeps the footprint down:

- **Buffer cache cap**: MLX keeps freed buffers for reuse; capped at 1 GB (`FNORDS_CACHE_GB`), and
  cleared between stages.
- **Chunked logits**: with a 150k vocabulary, 4 x 256 tokens of float32 logits are 0.6 GB per copy.
  Logits are made 256 tokens at a time (`FNORDS_LOGIT_CHUNK`, 0 = off) in gates, teacher dumps and
  training; in training the output head is checkpointed per chunk, so the backward pass recomputes
  one chunk instead of keeping all of them.
- **Checkpointed blocks**: training stages (DWQ, LoRA, plan_bits) recompute each transformer block in
  the backward pass instead of storing its activations (`FNORDS_GRAD_CHECKPOINT=0` turns it off;
  about a third slower, same results).
- **Layerwise teacher dump**: for a teacher that does not fit, `teacher_dump` keeps one block resident
  at a time and passes every batch's hidden state through scratch files
  (`FNORDS_LAYERWISE=1|0|auto`; auto when the weights exceed `FNORDS_LAYERWISE_GB`, default 4).
  Writes the same files as the whole-model dump.

These knobs change memory and speed, never the recipe digest. `state.json` records per stage the
MLX peak (`peak_memory_gb`, live arrays only) and the process maximum RSS; on macOS also the
current and lifetime-maximum process footprint (`footprint_gb`, `max_footprint_gb`), which is
what Activity Monitor and `/usr/bin/time -l` show.

## License

Apache-2.0. See [LICENSE](LICENSE).
