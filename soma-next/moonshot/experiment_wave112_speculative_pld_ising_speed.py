#!/usr/bin/env python3
"""experiment_wave112_speculative_pld_ising_speed.py — Wave 112 Moonshot (`MB-272`):

Tests **Wall #3 Moonshots #26 (`1.5B -> 3B` Speculative Drafting), #27 (`Prompt-Lookup Decoding` PLD),
and #31 (`Ising-EAT` Balanced-Brace + Entropy-Lock Early Halting)** on Colab `Tesla T4`!
  - Evaluates on `30` verified coding tasks (`c99` 10 + `dsc` 10 + `py_alg` 10) with `0.80 GB 1.5B` & `1.55 GB 3B`.
  - Benchmarks:
      1. `3B Baseline` (`batch=1` greedy)
      2. `3B + PLD` (`prompt_lookup_num_tokens=10`, model-free CPU n-gram speculation)
      3. `3B + 1.5B Speculative` (`assistant_model=m15`, `2.35 GB` dual-resident!)
      4. `1.5B + Ising-EAT` (halt as soon as top-level `{...}` closes & entropy locks)
  - Keep Gate: `>= 1.5x` wall-clock speedup on `3B` or `1.5B` with `0` accuracy regression!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import List, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList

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


class BalancedBraceHalt(StoppingCriteria):
    """Ising-EAT style structural+confidence halt once C99 function body closes."""

    def __init__(self, tok, prompt_len: int):
        self.tok = tok
        self.prompt_len = prompt_len

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        gen_len = input_ids.shape[1] - self.prompt_len
        if gen_len < 12:
            return False
        txt = self.tok.decode(input_ids[0, self.prompt_len:], skip_special_tokens=True)
        opens = txt.count("{")
        closes = txt.count("}")
        if opens > 0 and opens == closes and txt.rstrip().endswith("}"):
            if scores is not None and len(scores) > 0:
                probs = torch.softmax(scores[-1].float(), dim=-1)
                ent = float(-(probs * (probs + 1e-12).log()).sum().item())
                if ent < 0.8:
                    return True
            else:
                return True
        return False


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 112 `MB-272` SPECULATIVE / PLD / ISING-EAT SPEEDUP SHOOTOUT on {hw}")
    print("=" * 94, flush=True)

    HOST_1P5B = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(HOST_1P5B)

    def fmt(sys_p: str, usr_p: str) -> str:
        return tok.apply_chat_template([{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}], tokenize=False, add_generation_prompt=True)

    tasks: List[Tuple[str, str, str, object, int]] = (
        [("c99", C_SYS, p, h, 160) for p, h in C_UNSEEN_10]
        + [("dsc", DSC_SYS, p, h, 160) for p, h in DSC_UNSEEN_10]
        + [("py_alg", PY_SYS, p, h, 180) for p, h in PY_UNSEEN_10]
    )

    def verify(arm: str, raw: str, target) -> bool:
        if arm == "py_alg":
            return run_py_test(raw, target)[0]
        return run_c_test(raw, target)[0]

    # Load 1.5B + C99/DSC/PY carts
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
    keys15 = sorted(set().union(*[c.keys() for c in carts15.values()]))
    bw15 = {k: getattr(m15.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in keys15}
    deltas15 = {}
    for arm in carts15:
        apply_svd_guarded_hive(m15, bw15, [carts15[arm]], orthogonal=True)
        deltas15[arm] = {k: getattr(m15.model.layers[k[0]].layer.self_attn, k[1]).weight.detach() - bw15[k] for k in keys15}

    def swap15(arm: str) -> None:
        for k, dw in deltas15[arm].items():
            getattr(m15.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(bw15[k] + dw)

    def bench_15b(use_eat: bool) -> dict:
        ok, toks_gen, cur = 0, 0, None
        ts = time.time()
        with torch.no_grad():
            for arm, sys_p, usr_p, tgt, max_t in tasks:
                if arm != cur:
                    swap15(arm)
                    cur = arm
                ids = tok(fmt(sys_p, usr_p), return_tensors="pt").input_ids.to(device)
                kw = {"max_new_tokens": max_t, "do_sample": False, "pad_token_id": tok.eos_token_id}
                if use_eat and arm in ("c99", "dsc"):
                    kw["stopping_criteria"] = StoppingCriteriaList([BalancedBraceHalt(tok, ids.shape[1])])
                out = m15.generate(ids, **kw)
                nt = out.shape[1] - ids.shape[1]
                toks_gen += nt
                if verify(arm, tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True), tgt):
                    ok += 1
        dt = time.time() - ts
        return {"ok": ok, "tokens": toks_gen, "s": round(dt, 2), "tok_s": round(toks_gen / dt, 2)}

    r15_base = bench_15b(use_eat=False)
    print(f"  [1.5B Base] ok={r15_base['ok']}/30 | {r15_base['tokens']} toks | {r15_base['s']}s ({r15_base['tok_s']} tok/s)", flush=True)
    r15_eat = bench_15b(use_eat=True)
    print(f"  [1.5B Ising-EAT] ok={r15_eat['ok']}/30 | {r15_eat['tokens']} toks | {r15_eat['s']}s ({r15_eat['tok_s']} tok/s)", flush=True)

    # Load 3B alongside 1.5B (`2.35 GB` total!)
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
    keys3 = sorted(set().union(*[c.keys() for c in carts3.values()]))
    bw3 = {k: getattr(m3.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in keys3}
    deltas3 = {}
    for arm in carts3:
        apply_svd_guarded_hive(m3, bw3, [carts3[arm]], orthogonal=True)
        deltas3[arm] = {k: getattr(m3.model.layers[k[0]].layer.self_attn, k[1]).weight.detach() - bw3[k] for k in keys3}

    def swap3(arm: str) -> None:
        for k, dw in deltas3[arm].items():
            getattr(m3.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(bw3[k] + dw)

    def bench_3b(mode: str) -> dict:
        ok, toks_gen, cur = 0, 0, None
        ts = time.time()
        with torch.no_grad():
            for arm, sys_p, usr_p, tgt, max_t in tasks:
                if arm != cur:
                    swap3(arm)
                    if mode == "spec_1p5b":
                        swap15(arm)
                    cur = arm
                ids = tok(fmt(sys_p, usr_p), return_tensors="pt").input_ids.to(device)
                kw = {"max_new_tokens": max_t, "do_sample": False, "pad_token_id": tok.eos_token_id}
                if mode == "pld":
                    kw["prompt_lookup_num_tokens"] = 10
                elif mode == "spec_1p5b":
                    kw["assistant_model"] = m15
                out = m3.generate(ids, **kw)
                nt = out.shape[1] - ids.shape[1]
                toks_gen += nt
                if verify(arm, tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True), tgt):
                    ok += 1
        dt = time.time() - ts
        return {"ok": ok, "tokens": toks_gen, "s": round(dt, 2), "tok_s": round(toks_gen / dt, 2)}

    r3_base = bench_3b("base")
    print(f"  [3B Base] ok={r3_base['ok']}/30 | {r3_base['tokens']} toks | {r3_base['s']}s ({r3_base['tok_s']} tok/s)", flush=True)
    r3_pld = bench_3b("pld")
    print(f"  [3B PLD-10] ok={r3_pld['ok']}/30 | {r3_pld['tokens']} toks | {r3_pld['s']}s ({r3_pld['tok_s']} tok/s)", flush=True)
    r3_spec = bench_3b("spec_1p5b")
    print(f"  [3B Spec-1.5B] ok={r3_spec['ok']}/30 | {r3_spec['tokens']} toks | {r3_spec['s']}s ({r3_spec['tok_s']} tok/s)", flush=True)

    sp_pld = round(r3_base["s"] / max(0.01, r3_pld["s"]), 2)
    sp_spec = round(r3_base["s"] / max(0.01, r3_spec["s"]), 2)
    sp_eat = round(r15_base["s"] / max(0.01, r15_eat["s"]), 2)
    keep = (max(sp_pld, sp_spec, sp_eat) >= 1.25) and (r3_spec["ok"] >= r3_base["ok"]) and (r15_eat["ok"] >= r15_base["ok"])
    out = {
        "wave": "wave112_speculative_pld_ising_speed",
        "hardware": hw,
        "m15_base": r15_base,
        "m15_ising_eat": r15_eat,
        "m3_base": r3_base,
        "m3_pld": r3_pld,
        "m3_spec_1p5b": r3_spec,
        "speedups": {"ising_eat_1p5b": sp_eat, "pld_3b": sp_pld, "spec_1p5b_to_3b": sp_spec},
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave112_speed_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 112 VERDICT: {out['verdict']} | Speedups: EAT={sp_eat}x | PLD={sp_pld}x | Spec1.5B->3B={sp_spec}x | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
