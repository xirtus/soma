"""Fixtures: a tiny random Qwen3-MoE with a word-level tokenizer, small enough for CPU."""

import json
import random

import pytest

TINY_CONFIG = {
    "model_type": "qwen3_moe",
    "hidden_size": 64,
    "num_hidden_layers": 3,
    "intermediate_size": 128,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "num_experts": 8,
    "num_experts_per_tok": 2,
    "decoder_sparse_step": 1,
    "mlp_only_layers": [],
    "moe_intermediate_size": 64,
    "rms_norm_eps": 1e-6,
    "vocab_size": 128,
    "rope_theta": 10000.0,
    "tie_word_embeddings": False,
    "max_position_embeddings": 256,
    "norm_topk_prob": True,
    "eos_token_id": 1,
}


TINY_GRANITE = {
    "model_type": "granitemoe",
    "hidden_size": 64,
    "num_hidden_layers": 2,
    "intermediate_size": 64,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "rms_norm_eps": 1e-6,
    "vocab_size": 128,
    "logits_scaling": 1.0,
    "attention_multiplier": 0.25,
    "embedding_multiplier": 1.0,
    "residual_multiplier": 1.0,
    "max_position_embeddings": 256,
    "attention_bias": False,
    "rope_theta": 10000.0,
    "num_local_experts": 8,
    "num_experts_per_tok": 2,
    "tie_word_embeddings": True,
    "eos_token_id": 1,
}


def build_tiny_model(path, config=None):
    import importlib

    import mlx.core as mx
    from mlx.utils import tree_flatten
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    mx.random.seed(0)
    config = config or TINY_CONFIG
    arch = importlib.import_module(f"mlx_lm.models.{config['model_type']}")
    model = arch.Model(arch.ModelArgs.from_dict(config))
    path.mkdir(parents=True)
    mx.save_safetensors(str(path / "model.safetensors"), dict(tree_flatten(model.parameters())))
    (path / "config.json").write_text(json.dumps(config))

    vocab = {"<pad>": 0, "<eos>": 1, "<unk>": 2}
    vocab.update({f"w{i}": i + 3 for i in range(TINY_CONFIG["vocab_size"] - 3)})
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=tok, pad_token="<pad>", eos_token="<eos>", unk_token="<unk>"
    ).save_pretrained(str(path))
    return path


def write_corpus(path, n=240, seed=0):
    rng = random.Random(seed)
    with open(path, "w") as f:
        for _ in range(n):
            # Skewed word frequencies so the router has something to specialise on.
            words = [f"w{min(int(rng.expovariate(0.06)), 124)}" for _ in range(rng.randint(12, 40))]
            f.write(json.dumps({"text": " ".join(words)}) + "\n")
    return path


@pytest.fixture(scope="session")
def tiny(tmp_path_factory):
    pytest.importorskip("mlx.core")
    pytest.importorskip("mlx_lm")
    root = tmp_path_factory.mktemp("tiny")
    return {
        "model": str(build_tiny_model(root / "base")),
        "granite": str(build_tiny_model(root / "granite", TINY_GRANITE)),
        "data": str(write_corpus(root / "calib.jsonl")),
    }
