# fnords quantization parity on Qwen3-0.6B (2062420, Sat Dec  5 23:56:17 CST 2026)
model: /Users/xmacbookm5/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca/
build: 976s

## quantize_mixed stage a
exit 0 in 20s
python: {'bits_per_weight': 4.5013, 'layers_by_bits': {'4': 197}, 'requantized_layers': 0, 'model': '/tmp/fnq_cmp_a/py/model'}
rust:   {'bits_per_weight': 4.5013, 'layers_by_bits': {'4': 197}, 'model': '/tmp/fnq_cmp_a/rs/model', 'requantized_layers': 0}
tensors: 704  differing: 0  bpw py 4.5013 rs 4.5013
max |logit diff| in mlx_lm: 0.0
tensors: 704  differing: 0  bpw py 4.5013 rs 4.5013
max |logit diff| in mlx_lm: 0.0
rust alone:  5.68 real 1.90 user 2.11 sys; 3017261056 maximum resident set size;

## quantize_mixed stage b
exit 0 in 15s
python: {'bits_per_weight': 5.1954, 'layers_by_bits': {'3': 36, '4': 104, '5': 1, '6': 28, '8': 28}, 'requantized_layers': 0, 'model': '/tmp/fnq_cmp_b/py/model'}
rust:   {'bits_per_weight': 5.1954, 'layers_by_bits': {'3': 36, '4': 104, '5': 1, '6': 28, '8': 28}, 'model': '/tmp/fnq_cmp_b/rs/model', 'requantized_layers': 0}
tensors: 704  differing: 0  bpw py 5.1954 rs 5.1954
max |logit diff| in mlx_lm: 0.0
tensors: 704  differing: 0  bpw py 5.1954 rs 5.1954
max |logit diff| in mlx_lm: 0.0
rust alone:  5.65 real 1.77 user 1.95 sys; 3017293824 maximum resident set size;

## quantize_mixed stage a-cpu
exit 1 in 42s
python: {'bits_per_weight': 4.5013, 'layers_by_bits': {'4': 197}, 'requantized_layers': 0, 'model': '/tmp/fnq_cmp_a-cpu/py/model'}
rust:   {'bits_per_weight': 4.5013, 'layers_by_bits': {'4': 197}, 'model': '/tmp/fnq_cmp_a-cpu/rs/model', 'requantized_layers': 0}
DIFF model.embed_tokens.scales mlx.core.bfloat16 1529/2430976
DIFF model.embed_tokens.weight mlx.core.uint32 261075/19447808
DIFF model.layers.0.mlp.down_proj.scales mlx.core.bfloat16 31/49152
DIFF model.layers.0.mlp.down_proj.weight mlx.core.uint32 5252/393216
DIFF model.layers.0.mlp.gate_proj.scales mlx.core.bfloat16 26/49152
DIFF model.layers.0.mlp.gate_proj.weight mlx.core.uint32 5155/393216
DIFF model.layers.0.mlp.up_proj.scales mlx.core.bfloat16 26/49152
DIFF model.layers.0.mlp.up_proj.weight mlx.core.uint32 5124/393216
DIFF model.layers.0.self_attn.k_proj.scales mlx.core.bfloat16 12/16384
DIFF model.layers.0.self_attn.k_proj.weight mlx.core.uint32 1812/131072
tensors: 704  differing: 394  bpw py 4.5013 rs 4.5013
max |logit diff| in mlx_lm: 0.8671875
rust alone:  5.50 real 1.88 user 2.00 sys; 3017277440 maximum resident set size;

## plan_bits (Python teacher dump; Python vs Rust gradients)
python exit 0
rust exit 0;  25.15 real 7.90 user 6.68 sys; 4118020096 maximum resident set size;
same plan: True  (0 of 197 layers differ)  planned_bpw py 4.4993 rs 4.4993
sensitivity rel diff: median 1.61e-03, max 1.03e-01
