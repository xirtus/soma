#!/usr/bin/env python3
"""experiment_wave113_batched_cascade_speedup.py — Wave 113 Moonshot (`MB-273`):

Tests **Wall #3 Moonshot #33 (Ban `batch=1`: Arm-Grouped Batched Generation on T4)**
against Wave 112's `batch=1` baseline on the exact same `30` tasks (`c99` 10 + `dsc` 10 + `py_alg` 10):
  - `1.5B batch=10` (left-padded, 10 tasks/arm in parallel!) vs `1.5B batch=1` (`111.4s`)
  - `3B batch=10 + PLD` vs `3B batch=1` (`155.16s`)
  - Keep Gate: `>= 2.5x` speedup on `1.5B` or `3B` with `>= 95%` accuracy parity!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import List, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiment_mb079_r002_svd_guarded_10node_hive import apply_svd_guarded_hive  # noqa: E402
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    quantize_spine_asym_4bit_inplace,
)
from experiment_wave35_cross_lang_python_rust_rsi import PY_SYS, PY_UNSEEN_10, run_py_test  # noqa: E402
from experiment_wave68_c99_systems_rsi import C_SYS, C_UNSEEN_10, run_c_test  # noqa: E402
from experiment_wave106_embedded_ds_c99_rsi import DSC_SYS, DSC_UNSEEN_10  # noqa: E402


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 113 `MB-273` BATCH=10 ARM-GROUPED GENERATION SPEEDUP on {hw}")
    print("=" * 94, flush=True)

    HOST_1P5B = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(HOST_1P5B)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    def fmt(sys_p: str, usr_p: str) -> str:
        return tok.apply_chat_template([{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}], tokenize=False, add_generation_prompt=True)

    groups = [
        ("c99", C_SYS, C_UNSEEN_10, 160),
        ("dsc", DSC_SYS, DSC_UNSEEN_10, 160),
        ("py_alg", PY_SYS, PY_UNSEEN_10, 180),
    ]

    def verify(arm: str, raw: str, target) -> bool:
        if arm == "py_alg":
            return run_py_test(raw, target)[0]
        return run_c_test(raw, target)[0]

    def run_batched(model, carts: dict, label: str) -> dict:
        keys = sorted(set().union(*[c.keys() for c in carts.values()]))
        bw = {k: getattr(model.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in keys}
        deltas = {}
        for arm in carts:
            apply_svd_guarded_hive(model, bw, [carts[arm]], orthogonal=True)
            deltas[arm] = {k: getattr(model.model.layers[k[0]].layer.self_attn, k[1]).weight.detach() - bw[k] for k in keys}

        ok, toks_gen = 0, 0
        ts = time.time()
        with torch.no_grad():
            for arm, sys_p, items, max_t in groups:
                for k, dw in deltas[arm].items():
                    getattr(model.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(bw[k] + dw)
                prompts = [fmt(sys_p, p) for p, _h in items]
                enc = tok(prompts, return_tensors="pt", padding=True).to(device)
                in_len = enc["input_ids"].shape[1]
                out = model.generate(**enc, max_new_tokens=max_t, do_sample=False, pad_token_id=tok.eos_token_id)
                for row, (_p, tgt) in zip(out, items):
                    gen_ids = row[in_len:]
                    # count non-pad generated tokens
                    toks_gen += int((gen_ids != tok.pad_token_id).sum().item())
                    raw = tok.decode(gen_ids, skip_special_tokens=True)
                    if verify(arm, raw, tgt):
                        ok += 1
        dt = time.time() - ts
        res = {"ok": ok, "tokens": toks_gen, "s": round(dt, 2), "tok_s": round(toks_gen / dt, 2)}
        print(f"  [{label} batch=10] ok={ok}/30 | {toks_gen} toks | {dt:.2f}s ({res['tok_s']} tok/s)", flush=True)
        return res

    # 1.5B
    m15 = AutoModelForCausalLM.from_pretrained(HOST_1P5B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    m15.eval()
    quantize_spine_asym_4bit_inplace(m15, 64)
    n15 = len(m15.model.layers)
    full15 = {0, 4, 8, 12, 16, 20, 24, n15 - 1}
    for i in range(n15):
        m15.model.layers[i] = O1MaskWrapper(m15.model.layers[i], sink=4, win=128, enabled=(i not in full15))
    carts15 = {
        "c99": load_soma_cart("/tmp/rsi-c99-3b-to-1p5b-r4.soma_cart", device)[0],
        "dsc": load_soma_cart("/tmp/rsi-dsc-1p5b-gen1-r4.soma_cart", device)[0],
        "py_alg": load_soma_cart("/tmp/rsi-pyalg-1p5b-gen1-r4.soma_cart", device)[0],
    }
    r15 = run_batched(m15, carts15, "1.5B")
    del m15, carts15
    torch.cuda.empty_cache()

    # 3B
    m3 = AutoModelForCausalLM.from_pretrained(HOST_3B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    m3.eval()
    quantize_spine_asym_4bit_inplace(m3, 64)
    n3 = len(m3.model.layers)
    full3 = {0, 4, 8, 12, 16, 20, 24, 28, n3 - 1}
    for i in range(n3):
        m3.model.layers[i] = O1MaskWrapper(m3.model.layers[i], sink=4, win=128, enabled=(i not in full3))
    carts3 = {
        "c99": load_soma_cart("/tmp/rsi-c99-gen1-r4.soma_cart", device)[0],
        "dsc": load_soma_cart("/tmp/rsi-dsc-gen1-r4.soma_cart", device)[0],
        "py_alg": load_soma_cart("/tmp/rsi-cross-lang-py-rs-r4.soma_cart", device)[0],
    }
    r3 = run_batched(m3, carts3, "3B")

    sp15 = round(111.4 / max(0.01, r15["s"]), 2)
    sp3 = round(155.16 / max(0.01, r3["s"]), 2)
    keep = (sp15 >= 2.5 or sp3 >= 2.5) and (r15["ok"] >= 19) and (r3["ok"] >= 23)
    out = {
        "wave": "wave113_batched_cascade_speedup",
        "hardware": hw,
        "m15_batch10": r15,
        "m3_batch10": r3,
        "speedup_1p5b_vs_w112": sp15,
        "speedup_3b_vs_w112": sp3,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave113_batch_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 113 VERDICT: {out['verdict']} | 1.5B={sp15}x ({r15['s']}s, {r15['ok']}/30) | 3B={sp3}x ({r3['s']}s, {r3['ok']}/30) | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
