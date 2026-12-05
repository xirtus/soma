# mlx-recover (Fnords)

A headless, declarative model refinery for Apple Silicon. A YAML recipe drives a chain of stages
that shrink an MLX model, win back the quality that was lost, prove it with gates, and emit an
unfused adapter as a `.craft` bundle (see [`CONTRACT.md`](../../CONTRACT.md)).

```
fnords plan   recipes/qwen3-30b-a3b.yaml     # validate, show what each stage reads (no MLX needed)
fnords run    recipes/qwen3-30b-a3b.yaml     # run; finished stages are skipped on re-run
fnords status recipes/qwen3-30b-a3b.yaml -v  # per-stage status and metrics
```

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
| `reap_prune` | REAP expert pruning for MoE models: saliency = mean of router probability times expert output norm over calibration tokens; the weakest experts and their router rows are removed. Works before or after quantization. |
| `teacher_dump` | Runs the float teacher once and stores top-k logits per batch on disk (same layout as `mlx_lm.dwq --target-dir`), so teacher and student never share memory. |
| `recover_dwq` | `mlx-lm` DWQ: tunes quantization scales and biases against the teacher dump. |
| `recover_lora` | Trains LoRA only on layers at or below `max_bits`, against the teacher dump. Never fused: the base stays byte-identical and the adapter loads with stock `mlx_lm.load(model, adapter_path=...)`. |
| `validate_gate` | Measures perplexity, KL and top-1 agreement with the teacher, and optionally runs an external verifier (`eval_cmd`). Missing a threshold stops the run. |
| `package` | Writes `<name>.craft/` (soma.craft/0.1) with the adapter, the recipe and all stage metrics, and `base.json` with the tree hash of the quantized base. Refuses unless a gate passed on exactly the model and adapter being shipped. |

Safety rules built in: a recovery stage that makes KL worse passes its input through unchanged
(DWQ) or discards its adapter (LoRA); a threshold on a metric that was not measured fails; a
teacher dump is fingerprinted to the exact calibration batches and refuses to be used with others.

## Pruning and quantization are measured separately

They compound, so a single final number hides which one hurt. Put a `validate_gate` after
`reap_prune` (still float) and another after `quantize_mixed`, both with `baseline:` pointing at a
gate on the untouched model. `recipes/qwen3-30b-a3b-reap.yaml` does this; run it next to
`recipes/qwen3-30b-a3b.yaml` (no pruning) for the full prune-only / quant-only / both comparison.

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

Not yet run, needs the M5: anything on real weights. Do these in order.

1. `fnords run recipes/smoke-qwen3-0.6b.yaml` (about ten minutes, dense model).
2. `fnords run recipes/qwen3-30b-a3b.yaml` (hours; ~60 GB float teacher).
3. `fnords run recipes/qwen3-30b-a3b-reap.yaml`.

The bit rules, learning rates and gate thresholds in the Qwen3-30B recipes are first guesses, not
tuned values. Known limits: `reap_prune` supports Qwen3-MoE-shaped blocks (`gate` + `switch_mlp`)
and removes the same number of experts per layer; quantization is affine mode only; `eval_cmd` is
not yet wired to the shared eval suite; crafts are unsigned.
