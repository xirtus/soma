# fnords quantization parity on Qwen3-0.6B (06a3953, Sat Dec  5 15:45:44 CST 2026)
model: /Users/xmacbookm5/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca/
build: 943s

## quantize_mixed stage a
exit 1 in 19s
python: {'bits_per_weight': 4.5013, 'layers_by_bits': {'4': 197}, 'requantized_layers': 0, 'model': '/tmp/fnq_cmp_a/py/model'}
rust:   {'bits_per_weight': 4.501, 'layers_by_bits': {'4': 198}, 'model': '/tmp/fnq_cmp_a/rs/model', 'requantized_layers': 0}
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
DIFF model.layers.0.self_attn.o_proj.scales mlx.core.bfloat16 25/32768
DIFF model.layers.0.self_attn.o_proj.weight mlx.core.uint32 3431/262144
DIFF model.layers.0.self_attn.q_proj.scales mlx.core.bfloat16 26/32768
DIFF model.layers.0.self_attn.q_proj.weight mlx.core.uint32 3554/262144
DIFF model.layers.0.self_attn.v_proj.scales mlx.core.bfloat16 10/16384
DIFF model.layers.0.self_attn.v_proj.weight mlx.core.uint32 1795/131072
DIFF model.layers.1.mlp.down_proj.scales mlx.core.bfloat16 26/49152
DIFF model.layers.1.mlp.down_proj.weight mlx.core.uint32 4885/393216
rust alone:  5.86 real 6.62 user 2.70 sys; 3016998912 maximum resident set size;

## quantize_mixed stage b
exit 1 in 14s
python: {'bits_per_weight': 5.1954, 'layers_by_bits': {'3': 36, '4': 104, '5': 1, '6': 28, '8': 28}, 'requantized_layers': 0, 'model': '/tmp/fnq_cmp_b/py/model'}
rust:   {'bits_per_weight': 5.0514, 'layers_by_bits': {'3': 36, '4': 105, '5': 1, '6': 28, '8': 28}, 'model': '/tmp/fnq_cmp_b/rs/model', 'requantized_layers': 0}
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
DIFF model.layers.0.self_attn.o_proj.scales mlx.core.bfloat16 25/32768
DIFF model.layers.0.self_attn.o_proj.weight mlx.core.uint32 3431/262144
DIFF model.layers.0.self_attn.q_proj.scales mlx.core.bfloat16 26/32768
DIFF model.layers.0.self_attn.q_proj.weight mlx.core.uint32 3554/262144
DIFF model.layers.0.self_attn.v_proj.scales mlx.core.bfloat16 32/16384
DIFF model.layers.0.self_attn.v_proj.weight mlx.core.uint32 3507/262144
DIFF model.layers.1.mlp.down_proj.scales mlx.core.bfloat16 83/49152
DIFF model.layers.1.mlp.down_proj.weight mlx.core.uint32 7537/589824
rust alone:  5.87 real 6.81 user 2.65 sys; 3017064448 maximum resident set size;

## plan_bits (Python teacher dump; Python vs Rust gradients)
python exit 0
rust exit 0;  52.83 real 80.69 user 11.13 sys; 6355353600 maximum resident set size;
same plan: False  (30 of 197 layers differ)  planned_bpw py 4.4993 rs 4.4990
sensitivity rel diff: median 8.06e-02, max 8.59e+00
  differs: model.layers.27.self_attn.q_proj {'bits': 3, 'group_size': 64} {'bits': 5, 'group_size': 64}
  differs: model.layers.26.mlp.up_proj {'bits': 3, 'group_size': 64} {'bits': 5, 'group_size': 64}
  differs: model.layers.25.mlp.up_proj {'bits': 3, 'group_size': 64} {'bits': 5, 'group_size': 64}
  differs: model.layers.25.mlp.gate_proj {'bits': 3, 'group_size': 64} {'bits': 5, 'group_size': 64}
  differs: model.layers.25.self_attn.q_proj {'bits': 3, 'group_size': 64} {'bits': 5, 'group_size': 64}
  differs: model.layers.24.mlp.down_proj {'bits': 3, 'group_size': 64} {'bits': 5, 'group_size': 64}
  differs: model.layers.24.self_attn.k_proj {'bits': 3, 'group_size': 64} {'bits': 5, 'group_size': 64}
  differs: model.layers.24.self_attn.q_proj {'bits': 3, 'group_size': 64} {'bits': 5, 'group_size': 64}
  differs: model.layers.23.mlp.up_proj {'bits': 3, 'group_size': 64} {'bits': 5, 'group_size': 64}
  differs: model.layers.23.mlp.down_proj {'bits': 3, 'group_size': 64} {'bits': 5, 'group_size': 64}
