# mlx-recover (Fnords)

A headless, declarative model refinery for Apple Silicon. A YAML recipe drives a chain of stages
that shrink an MLX model, win back the quality that was lost, prove it with gates, and emit an
unfused adapter as a `.craft` bundle (see [`CONTRACT.md`](../../CONTRACT.md)).

```
fnords plan   recipes/granite-1b-a400m-reap.yaml   # validate, show what each stage reads (no MLX needed)
fnords run    recipes/granite-1b-a400m-reap.yaml   # run; finished stages are skipped on re-run
fnords status recipes/granite-1b-a400m-reap.yaml -v  # per-stage status and metrics
```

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
| `validate_gate` | Measures perplexity, KL and top-1 agreement with the teacher on a held-out split. `suite:` serves the model with `mlx_lm.server` and runs a task suite under the shared verifier contract (for example `evals/soma-eval run --smoke`). Missing a threshold stops the run. |
| `package` | Writes `<name>.craft/` (soma.craft/0.1) with the adapter, the recipe and all stage metrics, and `base.json` with the tree hash of the quantized base. Refuses unless a gate passed on exactly the model and adapter being shipped. |

Safety rules built in: a recovery stage that makes KL worse passes its input through unchanged
(DWQ) or discards its adapter (LoRA); a threshold on a metric that was not measured fails; a
teacher dump is fingerprinted to the exact calibration batches and refuses to be used with others.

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
