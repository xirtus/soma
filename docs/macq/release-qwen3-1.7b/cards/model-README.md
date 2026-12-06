---
license: apache-2.0
base_model: Qwen/Qwen3-1.7B
base_model_relation: quantized
library_name: mlx
pipeline_tag: text-generation
tags:
- mlx
- fnords
- soma
---
# Qwen3-1.7B-4bit-fnords

[Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) at 4 bits per weight for Apple's MLX, with the
quantization scales tuned against the float model's outputs (DWQ). Built with
[Fnords](https://github.com/xirtus/soma/tree/main/packages/mlx-recover), from open weights and public data only.

```sh
pip install mlx-lm
mlx_lm.generate --model fnordsoma/Qwen3-1.7B-4bit-fnords --prompt "Explain what a mutex is in two sentences."
```

## Measured

Against the float model on held-out calibration text (allenai/tulu-3-sft-mixture); 1.000 is no loss.

| | bits/weight | MB | perplexity ratio | KL | top-1 agreement |
|---|---|---|---|---|---|
| float model (reference) | 16.00 |  | 1.000 | 0.000 | 1.000 |
| quantized only | 4.50 | 968 | 0.898 | 0.199 | 0.820 |
| **this model** (quantized + DWQ) | 4.50 | 968 | 0.967 | 0.145 | 0.859 |
| this model + the craft ([fnordsoma/Qwen3-1.7B-4bit-fnords-craft](https://huggingface.co/fnordsoma/Qwen3-1.7B-4bit-fnords-craft)) | 4.66 | 1003 | 0.978 | 0.131 | 0.871 |

Perplexity ratio measures closeness to the float model on text, not task quality.

## The craft

A small adapter trained against the same float outputs closes more of the gap. It is published apart from the weights, as a `.craft` pinned to exactly this model's files: [fnordsoma/Qwen3-1.7B-4bit-fnords-craft](https://huggingface.co/fnordsoma/Qwen3-1.7B-4bit-fnords-craft). The weights here stay unchanged whether you use it or not.

## Reproduce

```sh
git clone https://github.com/xirtus/soma && cd soma
pip install -e packages/soma-contract -e "packages/mlx-recover[mlx,hf,soma]"
cd packages/mlx-recover && fnords run recipes/release-qwen3-1.7b.yaml
```

The recipe is [`packages/mlx-recover/recipes/release-qwen3-1.7b.yaml`](https://github.com/xirtus/soma/blob/main/packages/mlx-recover/recipes/release-qwen3-1.7b.yaml) (digest `e4f988a89bd9ba4d`).
Quantized weights differ in a few low bits between machines, so a rebuild matches these numbers,
not necessarily these bytes.

## Identity

Soma crafts name their base by the tree hash of this folder (every file except dotfiles, this card
included). Compute it with `soma-contract hash <folder>` after downloading; the craft's `craft.toml`
states the value it expects.

Licence: Apache-2.0, the same as the upstream model.
