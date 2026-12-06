"""Write the Rust/Python parity fixture for the `rotate` stage.

    python crates/fnords-rs/scripts/rotate_fixture.py   # needs mlx, mlx-lm, mlx-recover

A tiny random Qwen3 (tied embeddings, bf16, RMSNorm scales not 1) goes to
tests/fixtures/rotate/base/, and the Python stage's output to tests/fixtures/rotate/python/.
`tests/rotate.rs` rotates base/ in Rust and compares. packages/mlx-recover/tests/test_rotate.py
checks that python/ is still what the Python stage writes.
"""
import json
from pathlib import Path

import mlx.core as mx

from mlx_recover.stages.rotate import rotate_weights

OUT = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "rotate"
SEED = 123
CONFIG = {
    "model_type": "qwen3", "hidden_size": 32, "num_hidden_layers": 2, "intermediate_size": 64,
    "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8, "rms_norm_eps": 1e-6,
    "vocab_size": 64, "rope_theta": 10000.0, "tie_word_embeddings": True, "max_position_embeddings": 128,
}


def base_weights() -> dict:
    import importlib
    from mlx.utils import tree_flatten

    mx.random.seed(0)
    arch = importlib.import_module("mlx_lm.models.qwen3")
    model = arch.Model(arch.ModelArgs.from_dict(CONFIG))
    w = dict(tree_flatten(model.parameters()))
    for k in w:  # norms are 1 at init: give them real scales so folding is tested
        if k.endswith("norm.weight"):
            w[k] = mx.random.uniform(0.5, 2.0, w[k].shape)
    return {k: v.astype(mx.bfloat16) for k, v in w.items()}


def write(dir: Path, weights: dict, config: dict) -> None:
    dir.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(dir / "model.safetensors"), weights, metadata={"format": "mlx"})
    (dir / "config.json").write_text(json.dumps(config, indent=1, sort_keys=True) + "\n")


def python_output(base: dict) -> tuple[dict, dict]:
    w, c, _ = rotate_weights(base, CONFIG, SEED, heads=True)
    return w, c


if __name__ == "__main__":
    base = base_weights()
    write(OUT / "base", base, CONFIG)
    w, c = python_output(dict(mx.load(str(OUT / "base" / "model.safetensors"))))
    write(OUT / "python", w, c)
    print("wrote", OUT)
