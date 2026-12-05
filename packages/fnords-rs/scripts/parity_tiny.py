"""End-to-end parity check on tiny random models (runs on CPU; seconds, not minutes).

For a tiny Llama (llama3 rope scaling, tied + quantized embedding) and a tiny Qwen3 (q/k norm,
untied quantized lm_head), this:

1. builds the float model + a word-level tokenizer, writes a calibration corpus and a recipe;
2. runs the real Fnords stages `teacher_dump` (on the float model) and `quantize_mixed`
   (mlp at 3 bits, rest 4, lm_head 8) via mlx_recover.runner;
3. exports the batches, then runs `bench_python.py` and the Rust `fnords-lora` on identical inputs;
4. checks that both report the same pre-training KL / ppl / top-1 (forward + loss parity) and that
   the Rust adapter loads in stock mlx-lm and scores via eval_adapter.py.

    python scripts/parity_tiny.py --bin target/release/fnords-lora [--work /tmp/fnords-parity]
"""

from __future__ import annotations

import argparse
import importlib
import json
import random
import subprocess
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent

BASE = {
    "hidden_size": 64,
    "num_hidden_layers": 2,
    "intermediate_size": 128,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "rms_norm_eps": 1e-6,
    "vocab_size": 128,
    "max_position_embeddings": 256,
    "eos_token_id": 1,
}
MODELS = {
    "llama": {
        **BASE,
        "model_type": "llama",
        "rope_theta": 500000.0,
        "rope_scaling": {
            "factor": 32.0,
            "high_freq_factor": 4.0,
            "low_freq_factor": 1.0,
            "original_max_position_embeddings": 64,
            "rope_type": "llama3",
        },
        "tie_word_embeddings": True,
    },
    "qwen3": {**BASE, "model_type": "qwen3", "head_dim": 16, "rope_theta": 1000000.0, "tie_word_embeddings": False},
}
QUANT = {
    "stage": "quantize_mixed",
    "default_bits": 4,
    "group_size": 32,
    "rules": [{"match": "lm_head", "bits": 8}, {"match": "*.mlp.*", "bits": 3}],
}


def build(path: Path, config: dict) -> None:
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    mx.random.seed(0)
    arch = importlib.import_module(f"mlx_lm.models.{config['model_type']}")
    model = arch.Model(arch.ModelArgs.from_dict(config))
    path.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(path / "model.safetensors"), dict(tree_flatten(model.parameters())))
    (path / "config.json").write_text(json.dumps(config))
    vocab = {"<pad>": 0, "<eos>": 1, "<unk>": 2}
    vocab.update({f"w{i}": i + 3 for i in range(config["vocab_size"] - 3)})
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=tok, pad_token="<pad>", eos_token="<eos>", unk_token="<unk>"
    ).save_pretrained(str(path))


def corpus(path: Path, n: int = 200) -> None:
    rng = random.Random(0)
    with open(path, "w") as f:
        for _ in range(n):
            words = [f"w{min(int(rng.expovariate(0.06)), 124)}" for _ in range(rng.randint(12, 40))]
            f.write(json.dumps({"text": " ".join(words)}) + "\n")


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True, help="path to the fnords-lora binary")
    ap.add_argument("--work", default="/tmp/fnords-parity")
    ap.add_argument("--only", choices=list(MODELS))
    args = ap.parse_args()

    from mlx_recover import runner
    from mlx_recover.recipe import Recipe

    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    corpus(work / "calib.jsonl")
    py = sys.executable
    flags = ["--rank", "4", "--scale", "2.0", "--lr", "1e-3", "--epochs", "2", "--max-bits", "3",
             "--temperature", "2", "--keep-if-worse"]
    failures = []
    for name, config in MODELS.items():
        if args.only and name != args.only:
            continue
        root = work / name
        build(root / "base", config)
        spec = {
            "name": f"parity-{name}",
            "base": str(root / "base"),
            "seed": 1,
            "data": {"path": str(work / "calib.jsonl"), "num_samples": 64, "num_valid": 16, "num_test": 8,
                     "max_seq_length": 48, "batch_size": 4},
            "stages": [{"stage": "teacher_dump", "top_k": 32}, QUANT],
        }
        (root / "recipe.yaml").write_text(yaml.safe_dump(spec))
        ctx = runner.run(Recipe.model_validate(spec), workdir=root / "run", log=lambda s: None)
        targets = ctx.result("teacher_dump")["targets"]
        qmodel = ctx.result("quantize_mixed")["model"]
        batches = root / "batches"
        run([py, str(HERE / "export_batches.py"), "--recipe", str(root / "recipe.yaml"),
             "--model", qmodel, "--out", str(batches), "--teacher", targets])
        common = ["--model", qmodel, "--batches", str(batches), "--teacher", targets]
        # Rust first: it writes its LoRA init, which Python then starts from, so the two loss
        # curves are comparable step by step.
        run([args.bin, *common, "--out", str(root / "rs"), *flags, "--report", str(root / "rs/report.json")])
        run([py, str(HERE / "bench_python.py"), *common, "--out", str(root / "py"), *flags,
             "--init-adapter", str(root / "rs/adapter_init.safetensors"), "--report", str(root / "py/report.json")])
        p = json.loads((root / "py/report.json").read_text())
        r = json.loads((root / "rs/report.json").read_text())
        print(f"\n== {name}: python vs rust")
        for k in ("targets", "trainable_params", "steps", "train_tokens"):
            print(f"  {k:18s} {p[k]!s:>14} {r[k]!s:>14}")
            if p[k] != r[k]:
                failures.append(f"{name}: {k} {p[k]} != {r[k]}")
        for k in ("kl", "ppl", "top1_agreement"):
            a, b = p["before"][k], r["before"][k]
            print(f"  before.{k:11s} {a:14.6f} {b:14.6f}")
            if abs(a - b) > 1e-3 * max(1.0, abs(a)):
                failures.append(f"{name}: before.{k} {a} != {b}")
        for k in ("kl", "ppl", "top1_agreement"):
            print(f"  after.{k:12s} {p['after'][k]:14.6f} {r['after'][k]:14.6f}")
        print(f"  first/last loss    {p['losses'][0]:.6f}/{p['losses'][-1]:.6f}  {r['losses'][0]:.6f}/{r['losses'][-1]:.6f}")
        drift = max(abs(a - b) / max(abs(a), 1e-12) for a, b in zip(p["losses"], r["losses"]))
        print(f"  max relative loss-curve difference: {drift:.2e}")
        if drift > 1e-2:
            failures.append(f"{name}: loss curves diverge (max rel diff {drift:.2e})")
        # The Rust adapter must load in stock mlx-lm and score with ops.evaluate.
        run([py, str(HERE / "eval_adapter.py"), "--recipe", str(root / "recipe.yaml"), "--model", qmodel,
             "--teacher", targets, "--adapter", str(root / "rs/adapter"), "--out", str(root / "rs/eval.json")])
        ev = json.loads((root / "rs/eval.json").read_text())
        run([py, str(HERE / "eval_adapter.py"), "--recipe", str(root / "recipe.yaml"), "--model", qmodel,
             "--teacher", targets, "--adapter", str(root / "rs/adapter"), "--split", "valid",
             "--out", str(root / "rs/eval_valid.json")])
        evv = json.loads((root / "rs/eval_valid.json").read_text())
        print(f"  rust adapter via mlx-lm: valid kl {evv['kl']:.6f} (rust said {r['after']['kl']:.6f}), test kl {ev['kl']:.6f}")
        if abs(evv["kl"] - r["after"]["kl"]) > 1e-3 * max(1.0, r["after"]["kl"]):
            failures.append(f"{name}: adapter reload valid kl {evv['kl']} != rust {r['after']['kl']}")
    if failures:
        print("\nFAIL\n  " + "\n  ".join(failures))
        raise SystemExit(1)
    print("\nOK")


if __name__ == "__main__":
    main()
