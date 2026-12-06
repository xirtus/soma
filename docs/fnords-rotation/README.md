# Hadamard rotation before low-bit quantization: negative result on Qwen3-0.6B

Workstream F6 (2026-12-06). Question: does a QuaRot/SpinQuant-style Hadamard rotation, folded into
the weights so inference is unchanged, lower the perplexity ratio and code loss ratio of Fnords'
uniform 3-bit and 4-bit quantization (MLX affine, group size 64) at equal bits per weight?

**Answer: no. It makes both worse at both bit widths, in every variant tried.** The gate failed, so
the PR that carries the `rotate` stage was closed without merging; the code stays on its branch.

## What was built

- `rotate` stage in Python (`mlx_recover/stages/rotate.py`) and Rust (`fnords-rs/src/stages/rotate.rs`,
  pure Rust, no MLX feature needed). RMSNorm scales are folded into the following linear layers,
  then the residual stream is rotated by `Q = diag(s) H / sqrt(n)` (random signs from SplitMix64,
  identical in both languages) and each value head by a `head_dim` Hadamard. Tied embeddings are
  untied (the output head needs the final norm's scale). Dense llama/mistral/qwen2/qwen3 only.
- Exactness: the rotated float Qwen3-0.6B matches the original (ppl 11.881 vs 11.886, KL 0.0001,
  top-1 agreement 99.4%; the residue is bf16 rounding of the rotated weights). Tests check the
  same on tiny random Qwen3/Qwen2 models (with q/k/v biases) to 1e-4.
- Rust/Python parity: `tests/rotate.rs` against a fixture written by `scripts/rotate_fixture.py`.

## Measurement

`packages/mlx-recover/scripts/rotate_rtn_check.py`, cloud CPU. Weights are quantized and
dequantized with `mx.quantize` (exactly what `quantize_mixed` stores), then run in torch float32,
because MLX's CPU backend on Linux is single-threaded (about 50x slower than torch on the same
machine). Perplexity and top-256 KL on 64 rows x 256 tokens of repo-text calibration
(`fnords calib` over Zebra, Vegavis, x9, Tailor); code loss on the reference fixes of the 6 shortest
smoke eval tasks, using `solution_nll.py`'s prompt and answer text. Plain 4-bit here gives ppl
ratio 1.136, matching the Mac's 1.132 for the same quantization, so the harness agrees with the
MLX pipeline.

| Variant | bits | ppl ratio | KL | top-1 | code loss ratio |
|---|---|---|---|---|---|
| plain | 4 | **1.136** | 0.208 | 0.799 | **1.132** |
| fold norms only | 4 | 1.478 | 0.527 | 0.678 | 1.486 |
| rotated (`rotate` stage) | 4 | 1.648 | 0.548 | 0.706 | 1.511 |
| plain | 3 | **2.64** | 1.10 | 0.547 | **2.60** |
| fold norms only | 3 | 29.0 | 2.96 | 0.279 | 6.00 |
| rotated (`rotate` stage) | 3 | 81.7 | 4.07 | 0.263 | 6.64 |

Raw rows: `qwen3-0.6b-rtn.json`. All variants are 4.5 (or 3.5) bits per weight; the rotated and
untied models store 156M more parameters (the separate output head), about +87 MB at 4 bits, so
at equal size they would look worse still.

Other variants (16 rows, `diagnostics-16rows.jsonl`), 4-bit KL against float:

| Variant | KL g64 | KL g128 |
|---|---|---|
| plain | 0.194 | 0.263 |
| fold only | 0.489 | |
| residual rotation only (no head rotation) | 0.506 | 0.552 |
| full rotation | | 0.634 |
| Hadamard blocks of 64 (aligned to quant groups) | 0.478 | |
| Hadamard blocks of 16 | 0.671 | |

Larger groups were the one place rotation was expected to pay (QuaRot quantizes per channel); at
group 128 it still loses (0.55-0.63 vs 0.26).

## Why

Quantizing one layer type at a time at 4 bits (rest float), KL against float:

| Layer type | plain | fold only | rotated |
|---|---|---|---|
| q/k/v | 0.058 | **0.333** | 0.236 |
| o_proj | 0.017 | 0.017 | 0.017 |
| gate/up | 0.066 | 0.062 | 0.075 |
| down_proj | 0.039 | 0.039 | **0.076** |
| embedding | 0.005 | 0.005 | 0.005 |
| output head | 0.016 | 0.018 | 0.020 |

1. **Folding the norm scales is the main cost, and rotation cannot work without it.** Qwen3's
   RMSNorm scales are very uneven (input norms range from -0.54 to 4.1 in a middle layer; the last
   post-attention norm has one channel at 192). Folded into q/k/v, a few large columns set the
   scale of every quantization group they sit in, so the other columns lose precision. Unfolded,
   the scale is applied in float at run time and costs nothing. Rotation recovers part of the fold
   damage on q/k/v (0.33 to 0.24) but not the 0.06 plain reaches.
2. **Group size 64 already isolates outliers.** Rotation helps per-channel quantization by
   spreading a few large weights over the whole row; with a separate scale every 64 weights, plain
   quantization keeps an outlier's damage inside its group, and rotation spreads it into all of
   them. Gate/up gain nothing; down_proj (whose output side carries the massive-activation
   channels) doubles its error.
3. RTN only. DWQ moved plain 4-bit from 1.13 to 1.05 on the Mac; it tunes group scales and cannot
   undo a 3x KL gap, so no Mac job was spent on it.

## What might still work (not done)

- Learned rotations (SpinQuant's Cayley-optimized `R1`) trained against the quantized loss, or
  GPTQ-style error compensation after rotation, both of which the published gains depend on.
- Rotation for per-channel or 2-bit regimes, or for activation quantization (not a Fnords target).
- Models with even RMSNorm scales (Llama-family) may behave differently; this was only measured
  on Qwen3-0.6B.
