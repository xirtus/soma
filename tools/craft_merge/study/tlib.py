# SPDX-License-Identifier: Apache-2.0
"""Torch/CPU helpers for the study: tokenising rows, mlx-lora adapter I/O, applying adapters exactly.

The study trains and scores with PyTorch on CPU because MLX on Linux CPU is too slow (see
evals/reports/README.md). Crafts are written and read in the mlx-lm adapter format the rest of
Soma uses, so the merge tool and its outputs are the same on a Mac.
"""
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.numpy import load_file, save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

TARGETS = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
           "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]


def load_base(path, dtype=torch.float32):
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype)
    model.eval()
    return model, tok


def encode(tok, row):
    """(prompt ids, answer ids): the runner's chat prompt with thinking off, then the reference answer."""
    head = tok.apply_chat_template(row["messages"], add_generation_prompt=True, enable_thinking=False, tokenize=False)
    return tok.encode(head, add_special_tokens=False), tok.encode(row["answer"], add_special_tokens=False)


def export_peft_to_mlx(peft_model, out, rank, alpha, num_layers):
    """PEFT LoRA (A: r x in, B: out x r, scale alpha/r) -> mlx-lm adapters (lora_a: in x r, lora_b: r x out)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tensors = {}
    for name, p in peft_model.named_parameters():
        if "lora_A" not in name and "lora_B" not in name:
            continue
        # base_model.model.model.layers.3.self_attn.q_proj.lora_A.default.weight
        mod = name.split("base_model.model.", 1)[1].split(".lora_")[0]
        w = p.detach().float().numpy()
        if "lora_A" in name:
            tensors[f"{mod}.lora_a"] = np.ascontiguousarray(w.T)
        else:
            tensors[f"{mod}.lora_b"] = np.ascontiguousarray(w.T)
    save_file(tensors, str(out / "adapters.safetensors"))
    cfg = {"fine_tune_type": "lora", "num_layers": num_layers,
           "lora_parameters": {"rank": rank, "scale": alpha / rank, "dropout": 0.0, "keys": TARGETS}}
    (out / "adapter_config.json").write_text(json.dumps(cfg, indent=2) + "\n")


def adapter_deltas(adapter_dir):
    """{module path: dense delta (out x in), float32} for an mlx-lm adapter directory."""
    adapter_dir = Path(adapter_dir)
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text())
    scale = float(cfg["lora_parameters"].get("scale", 20.0))
    t = load_file(str(adapter_dir / "adapters.safetensors"))
    out = {}
    for k in t:
        if k.endswith(".lora_a"):
            m = k[: -len(".lora_a")]
            out[m] = scale * (t[k].astype(np.float32) @ t[m + ".lora_b"].astype(np.float32)).T
    return out


class Applied:
    """Context manager: add an adapter's dense deltas into the base weights, restore on exit."""

    def __init__(self, model, adapter_dir):
        self.model, self.dir, self.saved = model, adapter_dir, {}

    def __enter__(self):
        if self.dir is None:
            return self.model
        mods = dict(self.model.named_modules())
        for m, d in adapter_deltas(self.dir).items():
            lin = mods[m]
            self.saved[m] = lin.weight.data.clone()
            lin.weight.data += torch.from_numpy(d).to(lin.weight.dtype)
        return self.model

    def __exit__(self, *exc):
        mods = dict(self.model.named_modules())
        for m, w in self.saved.items():
            mods[m].weight.data = w
        self.saved = {}
