# fnords quantization parity on Qwen3-0.6B (98ebabb, Sat Dec  5 21:22:22 CST 2026)
model: /Users/xmacbookm5/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca/
build: 844s

## quantize_mixed stage a
exit 1 in 19s
python: {'bits_per_weight': 4.5013, 'layers_by_bits': {'4': 197}, 'requantized_layers': 0, 'model': '/tmp/fnq_cmp_a/py/model'}
rust:   {'bits_per_weight': 4.5013, 'layers_by_bits': {'4': 197}, 'model': '/tmp/fnq_cmp_a/rs/model', 'requantized_layers': 0}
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
max |logit diff| in mlx_lm: 0.81640625
rust alone:  3.72 real 5.20 user 1.93 sys; 3017031680 maximum resident set size;

## quantize_mixed stage b
exit 1 in 13s
python: {'bits_per_weight': 5.1954, 'layers_by_bits': {'3': 36, '4': 104, '5': 1, '6': 28, '8': 28}, 'requantized_layers': 0, 'model': '/tmp/fnq_cmp_b/py/model'}
rust:   {'bits_per_weight': 5.1954, 'layers_by_bits': {'3': 36, '4': 104, '5': 1, '6': 28, '8': 28}, 'model': '/tmp/fnq_cmp_b/rs/model', 'requantized_layers': 0}
DIFF model.embed_tokens.scales mlx.core.bfloat16 2811/4861952
DIFF model.embed_tokens.weight mlx.core.uint32 310065/24309760
DIFF model.layers.0.mlp.down_proj.scales mlx.core.bfloat16 80/49152
DIFF model.layers.0.mlp.down_proj.weight mlx.core.uint32 7927/589824
DIFF model.layers.0.mlp.gate_proj.scales mlx.core.bfloat16 26/49152
DIFF model.layers.0.mlp.gate_proj.weight mlx.core.uint32 5155/393216
DIFF model.layers.0.mlp.up_proj.scales mlx.core.bfloat16 26/49152
DIFF model.layers.0.mlp.up_proj.weight mlx.core.uint32 5124/393216
DIFF model.layers.0.self_attn.k_proj.scales mlx.core.bfloat16 12/16384
DIFF model.layers.0.self_attn.k_proj.weight mlx.core.uint32 1812/131072
tensors: 704  differing: 394  bpw py 5.1954 rs 5.1954
max |logit diff| in mlx_lm: 0.5625
rust alone:  4.53 real 5.57 user 2.09 sys; 3017031680 maximum resident set size;

## quantize_mixed stage a-cpu
exit 0 in 39s
python: {'bits_per_weight': 4.5013, 'layers_by_bits': {'4': 197}, 'requantized_layers': 0, 'model': '/tmp/fnq_cmp_a-cpu/py/model'}
rust:   {'bits_per_weight': 4.5013, 'layers_by_bits': {'4': 197}, 'model': '/tmp/fnq_cmp_a-cpu/rs/model', 'requantized_layers': 0}
tensors: 704  differing: 0  bpw py 4.5013 rs 4.5013
max |logit diff| in mlx_lm: 0.0
tensors: 704  differing: 0  bpw py 4.5013 rs 4.5013
max |logit diff| in mlx_lm: 0.0
rust alone:  2.41 real 2.16 user 0.87 sys; 3017031680 maximum resident set size;

## plan_bits (Python teacher dump; Python vs Rust gradients)
python exit 0
rust exit 0;  34.85 real 80.30 user 9.67 sys; 6355648512 maximum resident set size;
same plan: False  (8 of 197 layers differ)  planned_bpw py 4.4993 rs 4.4993
sensitivity rel diff: median 8.49e-02, max 7.91e+00
  differs: model.layers.22.self_attn.o_proj {'bits': 5, 'group_size': 64} {'bits': 3, 'group_size': 64}
  differs: model.layers.21.mlp.down_proj {'bits': 5, 'group_size': 64} {'bits': 3, 'group_size': 64}
  differs: model.layers.18.mlp.up_proj {'bits': 3, 'group_size': 64} {'bits': 5, 'group_size': 64}
  differs: model.layers.12.self_attn.k_proj {'bits': 3, 'group_size': 64} {'bits': 5, 'group_size': 64}
  differs: model.layers.10.self_attn.q_proj {'bits': 3, 'group_size': 64} {'bits': 5, 'group_size': 64}
  differs: model.layers.7.self_attn.o_proj {'bits': 5, 'group_size': 64} {'bits': 3, 'group_size': 64}
  differs: model.layers.4.self_attn.o_proj {'bits': 5, 'group_size': 64} {'bits': 3, 'group_size': 64}
  differs: model.layers.3.mlp.gate_proj {'bits': 3, 'group_size': 64} {'bits': 5, 'group_size': 64}
