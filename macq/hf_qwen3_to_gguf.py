# SPDX-License-Identifier: Apache-2.0
"""Convert a Hugging Face Qwen3 (dense) folder with float weights to a GGUF Zebra runs.
Weights keep their dtype (bf16 -> BF16, f16 -> F16, f32 -> F32); norms are F32."""
import json, sys, pathlib
import numpy as np, gguf
from safetensors.numpy import load_file
import mlx.core as mx

src, out = pathlib.Path(sys.argv[1]), sys.argv[2]
cfg = json.loads((src / "config.json").read_text())
assert cfg["model_type"] == "qwen3", cfg["model_type"]
w = gguf.GGUFWriter(out, "qwen3")
w.add_name(src.name)
w.add_block_count(cfg["num_hidden_layers"])
w.add_context_length(cfg.get("max_position_embeddings", 32768))
w.add_embedding_length(cfg["hidden_size"])
w.add_feed_forward_length(cfg["intermediate_size"])
w.add_head_count(cfg["num_attention_heads"])
w.add_head_count_kv(cfg["num_key_value_heads"])
hd = cfg.get("head_dim", cfg["hidden_size"] // cfg["num_attention_heads"])
w.add_key_length(hd); w.add_value_length(hd)
w.add_rope_freq_base(cfg.get("rope_theta", 1e6))
w.add_layer_norm_rms_eps(cfg["rms_norm_eps"])

tok = json.loads((src / "tokenizer.json").read_text())
tc = json.loads((src / "tokenizer_config.json").read_text())
vocab = tok["model"]["vocab"]
added = {a["content"]: a for a in tok["added_tokens"]}
n = cfg["vocab_size"]
toks = [f"[PAD{i}]" for i in range(n)]; types = [gguf.TokenType.UNUSED] * n
for t, i in vocab.items():
    toks[i] = t; types[i] = gguf.TokenType.NORMAL
for t, a in added.items():
    toks[a["id"]] = t
    types[a["id"]] = gguf.TokenType.CONTROL if a.get("special") else gguf.TokenType.USER_DEFINED
merges = tok["model"]["merges"]
merges = [m if isinstance(m, str) else " ".join(m) for m in merges]
w.add_tokenizer_model("gpt2"); w.add_tokenizer_pre("qwen2")
w.add_token_list(toks); w.add_token_types(types); w.add_token_merges(merges)
ids = {t: a["id"] for t, a in added.items()}
eos = tc.get("eos_token"); eos = eos["content"] if isinstance(eos, dict) else eos
w.add_eos_token_id(ids[eos]); w.add_pad_token_id(ids.get(tc.get("pad_token") or "<|endoftext|>", ids["<|endoftext|>"]))
w.add_bos_token_id(ids["<|endoftext|>"]); w.add_add_bos_token(False)
if tc.get("chat_template"): w.add_chat_template(tc["chat_template"])

ts = {}
for f in sorted(src.glob("*.safetensors")):
    ts.update(mx.load(str(f)))  # mlx reads bf16
def put(name, a, keep):
    if keep and a.dtype == mx.bfloat16:
        raw = np.array(a.view(mx.uint16)); w.add_tensor(name, raw, raw_shape=raw.shape, raw_dtype=gguf.GGMLQuantizationType.BF16)
    elif keep and a.dtype == mx.float16:
        w.add_tensor(name, np.array(a))
    else:
        w.add_tensor(name, np.array(a.astype(mx.float32)))
put("token_embd.weight", ts["model.embed_tokens.weight"], True)
put("output_norm.weight", ts["model.norm.weight"], False)
if "lm_head.weight" in ts and not cfg.get("tie_word_embeddings"):
    put("output.weight", ts["lm_head.weight"], True)
for l in range(cfg["num_hidden_layers"]):
    f, b = f"model.layers.{l}", f"blk.{l}"
    put(f"{b}.attn_norm.weight", ts[f"{f}.input_layernorm.weight"], False)
    put(f"{b}.ffn_norm.weight", ts[f"{f}.post_attention_layernorm.weight"], False)
    put(f"{b}.attn_q_norm.weight", ts[f"{f}.self_attn.q_norm.weight"], False)
    put(f"{b}.attn_k_norm.weight", ts[f"{f}.self_attn.k_norm.weight"], False)
    for a, g in [("self_attn.q_proj","attn_q"),("self_attn.k_proj","attn_k"),("self_attn.v_proj","attn_v"),("self_attn.o_proj","attn_output"),("mlp.gate_proj","ffn_gate"),("mlp.up_proj","ffn_up"),("mlp.down_proj","ffn_down")]:
        put(f"{b}.{g}.weight", ts[f"{f}.{a}.weight"], True)
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
print("wrote", out)
