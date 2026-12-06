---
license: apache-2.0
base_model: fnordsoma/Qwen3-0.6B-4bit-fnords
base_model_relation: adapter
library_name: mlx
pipeline_tag: text-generation
tags:
- mlx
- fnords
- soma
- lora
- craft
---
# Qwen3-0.6B-4bit-fnords-craft

A recovery adapter for [fnordsoma/Qwen3-0.6B-4bit-fnords](https://huggingface.co/fnordsoma/Qwen3-0.6B-4bit-fnords): a rank-8 LoRA trained
to match the float [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) on the layers that were
quantized. It is not merged into the weights. With it, the 4-bit model's perplexity ratio to the float
model is 1.071 (see the model's card for the full table).

The folder `qwen3-0.6b-recover.craft/` is a Soma `.craft` ([format](https://github.com/xirtus/soma/blob/main/CONTRACT.md)):
`craft.toml` lists every file with its hash, the recipe and each gate's numbers, and names the one
base it was built for.

| | |
|---|---|
| Craft hash | `blake3:57bbe3196d2092b0475daab532cf781a9b7eed58a18b93b322a30b02c0f2bf1d` |
| Base | [fnordsoma/Qwen3-0.6B-4bit-fnords](https://huggingface.co/fnordsoma/Qwen3-0.6B-4bit-fnords), tree hash `blake3:342e544f945d6b982a4838998a7b4b73c82d44af25e339f88a085142dea07587` |

## Use

```sh
pip install mlx-lm huggingface_hub
hf download fnordsoma/Qwen3-0.6B-4bit-fnords-craft --local-dir craft
mlx_lm.generate --model fnordsoma/Qwen3-0.6B-4bit-fnords --adapter-path craft/qwen3-0.6b-recover.craft/adapters --prompt "Explain what a mutex is in two sentences."
```

With [Zebra](https://github.com/xirtus/Zebra) the craft is mounted beside the model and each request
chooses whether to use it: `zebra serve MODEL.gguf --craft recover=craft/qwen3-0.6b-recover.craft`, then
`"crafts": ["recover"]` in the request.

## Verify

```sh
pip install "git+https://github.com/xirtus/soma#subdirectory=packages/soma-contract"
soma-contract verify-craft craft/qwen3-0.6b-recover.craft
```

This is a self-published craft: its numbers are the author's own measurements. No hub has
re-measured it yet.

Licence: Apache-2.0.
